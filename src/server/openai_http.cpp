// OpenAI-compatible HTTP server for the Qwen3.8-27B engine.
//   qwen38_server [--repacked DIR] [--model-dir DIR] [--host H] [--port P]
//                 [--model-name NAME] [--reasoning off|low|medium|xhigh]
//                 [--max-context N] [--kv-window N] [--kv-sparse-budget N] [--prefill-batch N]
//                 [--use-disk-kv-checkpoints [--disk-kv-checkpoint-size SIZE] [--disk-kv-checkpoint-dir DIR]]
#include <pthread.h>
#include <unistd.h>

#include <charconv>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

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

[[noreturn]] void usage(const char* complaint) {
  std::fprintf(stderr,
               "%s\nusage: qwen38_server [--repacked DIR] [--model-dir DIR] [--host H] [--port P] [--model-name NAME]\n"
               "                     [--reasoning off|low|medium|xhigh]\n"
               "                     [--max-context N] [--kv-window N] [--kv-sparse-budget N] [--prefill-batch N]\n"
               "                     [--use-disk-kv-checkpoints [--disk-kv-checkpoint-size SIZE] [--disk-kv-checkpoint-dir DIR]]\n"
               "                     SIZE is bytes with an optional K, M, G or T suffix (powers of 1024), default 32G\n",
               complaint);
  std::exit(2);
}

// "32G" -> 32 << 30. Nothing may follow the suffix; zero is refused.
std::optional<uint64_t> parse_size(const std::string& v) {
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
  if (n == 0 || n > (UINT64_MAX >> shift)) return std::nullopt;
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
    if (arg == "--repacked")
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
    else if (arg == "--use-disk-kv-checkpoints")
      use_disk_checkpoints = true;
    else if (arg == "--disk-kv-checkpoint-size") {
      const std::string v = value();
      checkpoint_size = parse_size(v);
      if (!checkpoint_size) usage(("bad size for --disk-kv-checkpoint-size: " + v).c_str());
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
  if (!use_disk_checkpoints && (checkpoint_size || checkpoint_dir))
    usage("--disk-kv-checkpoint-size and --disk-kv-checkpoint-dir need --use-disk-kv-checkpoints");

  const sigset_t signals = shutdown_signals();
  pthread_sigmask(SIG_BLOCK, &signals, nullptr);
  watch_signals();

  try {
    const auto tokenizer = Tokenizer::load(model_dir + "/tokenizer.json");
    if (use_disk_checkpoints) {
      DiskCheckpointOptions disk;
      disk.dir = checkpoint_dir.value_or(default_checkpoint_dir());
      if (checkpoint_size) disk.max_bytes = *checkpoint_size;
      disk.boundary_token = tokenizer->added_token_id("<|im_end|>");
      engine_options.disk_checkpoints = disk;
    }
    const auto engine = Engine::load(repacked, engine_options);
    config.context_tokens = engine->max_prompt_tokens();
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
