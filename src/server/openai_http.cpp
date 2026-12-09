// OpenAI-compatible HTTP server for the Qwen3.8-27B engine.
// The full flag list is printed by --help.
#include <pthread.h>
#include <unistd.h>

#include <algorithm>
#include <charconv>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "src/engine/engine.hpp"
#include "src/server/routes.hpp"

namespace {

// SIGINT, SIGTERM and SIGHUP. main() blocks them before any thread starts, so
// every thread inherits the mask and only the sigwait() thread receives them.
sigset_t shutdown_signals() {
  sigset_t set;
  sigemptyset(&set);
  sigaddset(&set, SIGINT);
  sigaddset(&set, SIGTERM);
  sigaddset(&set, SIGHUP);
  return set;
}

// What a shutdown signal must stop. Null while the model loads: nothing needs a
// clean stop then, so the signal exits at once.
struct Serving {
  qwen38::server::Generator* generator = nullptr;
  httplib::Server* http = nullptr;
};
std::mutex g_serving_mutex;
Serving g_serving;

void set_serving(Serving serving) {
  std::lock_guard<std::mutex> lock(g_serving_mutex);
  g_serving = serving;
}

// The first signal cancels generation and stops the listener; a second one exits at once.
void watch_signals() {
  std::thread([] {
    const sigset_t set = shutdown_signals();
    int sig = 0;
    sigwait(&set, &sig);
    {
      std::lock_guard<std::mutex> lock(g_serving_mutex);
      if (!g_serving.http) {
        std::fprintf(stderr, "[server] %s before the server was ready: exiting now\n", strsignal(sig));
        _exit(128 + sig);
      }
      std::fprintf(stderr, "[server] %s: shutting down, send it again to exit at once\n", strsignal(sig));
      g_serving.generator->shut_down();
      g_serving.http->stop();
    }
    sigwait(&set, &sig);
    std::fprintf(stderr, "[server] %s again: exiting now\n", strsignal(sig));
    _exit(128 + sig);
  }).detach();
}

// Break text into whole words of at most `max` characters.
std::vector<std::string> wrap_text(const std::string& text, int max) {
  std::vector<std::string> lines;
  std::istringstream in(text);
  std::string line, word;
  while (in >> word) {
    if (line.empty())
      line = word;
    else if (static_cast<int>(line.size()) + 1 + static_cast<int>(word.size()) <= max)
      line += ' ' + word;
    else {
      lines.push_back(line);
      line = word;
    }
  }
  if (!line.empty()) lines.push_back(line);
  return lines;
}

// One flag and its description, as shown by --help and after an argument error.
struct HelpFlag {
  const char* spec;
  const char* desc;
};

void print_usage(std::FILE* out) {
  const HelpFlag flags[] = {
      {"--help", "Print this help and exit."},
      {"--host HOST", "Host to listen on. Default: 127.0.0.1."},
      {"--port PORT", "Port to listen on. Default: 8338."},
      {"--model-name NAME", "Model name returned by /v1/models. Default: Qwen/Qwen3.8-27B."},
      {"--repacked DIR", "Repacked weight directory. Default: repacked/<quant>."},
      {"--model-dir DIR", "Tokenizer and model-file directory. Default: model."},
      {"--reasoning LEVEL", "Default reasoning effort when a request sets none. off, low, medium or xhigh. Default: xhigh."},
      {"--max-context N",
       "KV cache positions held. Each costs 36 KiB of pinned host RAM (17 attention layers); the full 262144 window "
       "needs 9 GiB. Default: 262144."},
      {"--kv-window N",
       "Newest positions kept in VRAM per session (about 36 KiB each). Older ones are attended on the CPU. 0 auto-sizes "
       "to the maximum safe window for --max-sessions and available VRAM. Default: 0 (auto)."},
      {"--kv-sparse-budget N",
       "Cold positions attended per token and KV head. 0 attends every cold position (exact). Otherwise the CPU "
       "attends page 0, the newest partial page and the pages of the 16 positions with the highest score bound "
       "(Quest-style), up to this many. Default: 0 (exact)."},
      {"--prefill-batch N", "Prompt tokens per prefill pass, at most the KV window. Default: 2048."},
      {"--gpus N", "Number of GPUs to use: 0 = auto (2 when available), 1 = single-GPU hybrid, 2 = 2-GPU pipeline parallel. Default: 0."},
      {"--max-sessions N", "Concurrent session slots (1..4). 0 = auto (4 on 2-GPU, 1 on 1-GPU). Default: 0."},
      {"--use-disk-kv-checkpoints", "Save prefix checkpoints to disk and resume a prompt from the longest one that matches. Default: off."},
      {"--disk-kv-checkpoint-size SIZE",
       "Disk limit for the checkpoints. Bytes with an optional K, M, G or T suffix (powers of 1024). Needs "
       "--use-disk-kv-checkpoints. Default: 32G."},
      {"--ram-kv-checkpoint-size SIZE",
       "System-memory tier in front of the disk: the newest checkpoint data stays in RAM and a restore of it "
       "does no disk I/O. Data leaves the tier by LRU and stays on disk. Bytes with an optional K, M, G or T "
       "suffix (powers of 1024); 0 is disk only. Needs --use-disk-kv-checkpoints. Default: 4G."},
      {"--disk-kv-checkpoint-dir DIR",
       "Where the checkpoints go. Needs --use-disk-kv-checkpoints. Default: $XDG_CACHE_HOME/qwen38/kv-checkpoints, or "
       "~/.cache/qwen38/kv-checkpoints."},
  };
  int spec_w = 0;
  for (const HelpFlag& f : flags) spec_w = std::max(spec_w, static_cast<int>(std::strlen(f.spec)));
  const int desc_col = 2 + spec_w + 2;  // 2-space indent, spec, 2-space gap
  const int width = 80;
  std::fprintf(out, "usage: qwen38_server [options]\n\n");
  std::fprintf(out, "Serve Qwen3.8-27B over an OpenAI-compatible HTTP API.\n\nOptions:\n");
  for (const HelpFlag& f : flags) {
    const std::vector<std::string> lines = wrap_text(f.desc, width - desc_col);
    std::fprintf(out, "  %-*s  %s\n", spec_w, f.spec, lines.front().c_str());
    for (size_t i = 1; i < lines.size(); ++i) std::fprintf(out, "%*s%s\n", desc_col, "", lines[i].c_str());
  }
}

// An argument error: the complaint, then the usage, to stderr, exit 2.
[[noreturn]] void usage(const char* complaint) {
  std::fprintf(stderr, "%s\n", complaint);
  print_usage(stderr);
  std::exit(2);
}

// "32G" -> 32 << 30. Nothing may follow the suffix; zero is refused unless allowed.
std::optional<uint64_t> parse_size(const std::string& v, bool allow_zero = false) {
  uint64_t n = 0;
  const auto [end, ec] = std::from_chars(v.data(), v.data() + v.size(), n);
  if (ec != std::errc() || end == v.data()) return std::nullopt;
  const std::string suffix(end, v.data() + v.size());
  int shift = 0;
  if (suffix == "K")
    shift = 10;
  else if (suffix == "M")
    shift = 20;
  else if (suffix == "G")
    shift = 30;
  else if (suffix == "T")
    shift = 40;
  else if (!suffix.empty())
    return std::nullopt;
  if ((n == 0 && !allow_zero) || n > (UINT64_MAX >> shift)) return std::nullopt;
  return n << shift;
}

std::string default_checkpoint_dir() {
  if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg) return std::string(xdg) + "/qwen38/kv-checkpoints";
  if (const char* home = std::getenv("HOME"); home && *home) return std::string(home) + "/.cache/qwen38/kv-checkpoints";
  return ".qwen38-kv-checkpoints";
}

}  // namespace

int main(int argc, char** argv) {
  using namespace qwen38;
  std::string repacked = kRepackedDir, model_dir = "model", host = "127.0.0.1";
  int port = 8338;
  server::ServerConfig config;
  EngineOptions engine_options;
  bool use_disk_checkpoints = false;
  std::optional<uint64_t> checkpoint_size;
  std::optional<uint64_t> ram_size;
  std::optional<std::string> checkpoint_dir;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) usage(("missing value for " + arg).c_str());
      return argv[++i];
    };
    // The whole value must parse: "--kv-window 64k" is an error, not 64.
    auto number = [&](auto out) {
      const std::string v = value();
      const auto [end, ec] = std::from_chars(v.data(), v.data() + v.size(), out);
      if (ec != std::errc() || end != v.data() + v.size()) usage(std::string("bad number for ").append(arg).append(": ").append(v).c_str());
      return out;
    };
    if (arg == "--help") {
      print_usage(stdout);
      std::exit(0);
    } else if (arg == "--repacked")
      repacked = value();
    else if (arg == "--model-dir")
      model_dir = value();
    else if (arg == "--host")
      host = value();
    else if (arg == "--port")
      port = number(0);
    else if (arg == "--model-name")
      config.model_name = value();
    else if (arg == "--max-context")
      engine_options.max_context = number(0);
    else if (arg == "--kv-window")
      engine_options.kv_window = number(0);
    else if (arg == "--kv-sparse-budget")
      engine_options.kv_sparse_budget = number(0);
    else if (arg == "--prefill-batch")
      engine_options.prefill_batch = number(0);
    else if (arg == "--gpus")
      engine_options.gpus = number(0);
    else if (arg == "--max-sessions")
      engine_options.max_sessions = number(0);
    else if (arg == "--use-disk-kv-checkpoints")
      use_disk_checkpoints = true;
    else if (arg == "--disk-kv-checkpoint-size") {
      const std::string v = value();
      checkpoint_size = parse_size(v);
      if (!checkpoint_size) usage(("bad size for --disk-kv-checkpoint-size: " + v).c_str());
    } else if (arg == "--ram-kv-checkpoint-size") {
      const std::string v = value();
      ram_size = parse_size(v, true);
      if (!ram_size) usage(("bad size for --ram-kv-checkpoint-size: " + v).c_str());
    } else if (arg == "--disk-kv-checkpoint-dir")
      checkpoint_dir = value();
    else if (arg == "--reasoning") {
      const std::string v = value();
      if (v == "off")
        config.default_reasoning = chat::Reasoning::Off;
      else if (v == "low")
        config.default_reasoning = chat::Reasoning::Low;
      else if (v == "medium")
        config.default_reasoning = chat::Reasoning::Medium;
      else if (v == "xhigh")
        config.default_reasoning = chat::Reasoning::XHigh;
      else
        usage("--reasoning must be off, low, medium or xhigh");
    } else
      usage(("unknown argument " + arg).c_str());
  }
  if (port < 1 || port > 65535) usage("--port out of range");
  if (!use_disk_checkpoints && (checkpoint_size || ram_size || checkpoint_dir))
    usage("--disk-kv-checkpoint-size, --ram-kv-checkpoint-size and --disk-kv-checkpoint-dir need --use-disk-kv-checkpoints");

  const sigset_t signals = shutdown_signals();
  pthread_sigmask(SIG_BLOCK, &signals, nullptr);
  watch_signals();

  try {
    const auto tokenizer = Tokenizer::load(model_dir + "/tokenizer.json");
    if (use_disk_checkpoints) {
      DiskCheckpointOptions disk;
      disk.dir = checkpoint_dir.value_or(default_checkpoint_dir());
      if (checkpoint_size) disk.max_bytes = *checkpoint_size;
      if (ram_size) disk.ram_bytes = *ram_size;
      disk.boundary_token = tokenizer->added_token_id("<|im_end|>");
      engine_options.disk_checkpoints = disk;
    }
    const auto engine = Engine::load(repacked, engine_options);
    const EngineRuntimeInfo rt = engine->runtime_info();
    config.context_tokens = engine->max_prompt_tokens();
    config.max_context = rt.max_context;
    config.max_concurrent_sessions = rt.max_sessions;
    config.kv_window = rt.kv_window;
    config.kv_sparse_budget = rt.kv_sparse_budget;
    config.prefill_batch = rt.prefill_batch;
    config.vocab_size = rt.vocab_size;
    config.gpus = rt.gpus;
    config.mtp = rt.mtp;
    config.disk_checkpoints = rt.disk_checkpoints;
    config.created = static_cast<int64_t>(std::time(nullptr));
    server::ServerLog log;
    server::Generator generator(*engine, *tokenizer, log);

    httplib::Server http;
    http.set_payload_max_length(256u * 1024 * 1024);
    http.set_tcp_nodelay(true);
    http.set_read_timeout(60, 0);
    http.set_write_timeout(60, 0);
    server::register_routes(http, generator, config);

    if (!http.bind_to_port(host, port)) {
      std::fprintf(stderr, "fatal: cannot listen on %s:%d\n", host.c_str(), port);
      return 1;
    }
    // Registered after bind and before the accept loop, so a signal in between
    // closes the bound socket and listen_after_bind() returns at once.
    set_serving({&generator, &http});
    std::fprintf(stderr, "[server] %s listening on http://%s:%d (context %d tokens, default reasoning %d)\n", config.model_name.c_str(),
                 host.c_str(), port, config.context_tokens, static_cast<int>(config.default_reasoning));
    http.listen_after_bind();
    set_serving({});
    std::fprintf(stderr, "[server] stopped\n");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "fatal: %s\n", e.what());
    return 1;
  }
  return 0;
}
