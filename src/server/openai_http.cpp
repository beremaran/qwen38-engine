// OpenAI-compatible HTTP server for the Qwen3.8-27B engine.
//   qwen38_server [--repacked DIR] [--model-dir DIR] [--host H] [--port P]
//                 [--model-name NAME] [--reasoning off|low|medium|xhigh] [--gate-factor F]
//                 [--max-context N] [--kv-window N] [--prefill-batch N] [--no-mtp]
#include <charconv>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "src/engine/engine.hpp"
#include "src/server/routes.hpp"

namespace {

httplib::Server* g_server = nullptr;

void on_signal(int) {
  if (g_server) g_server->stop();
}

[[noreturn]] void usage(const char* complaint) {
  std::fprintf(stderr,
               "%s\nusage: qwen38_server [--repacked DIR] [--model-dir DIR] [--host H] [--port P] [--model-name NAME]\n"
               "                     [--reasoning off|low|medium|xhigh] [--gate-factor F]   (F=0 runs every FFN neuron; 1.15 is the fast "
               "sparse mode)\n"
               "                     [--max-context N] [--kv-window N] [--prefill-batch N] [--no-mtp]\n",
               complaint);
  std::exit(2);
}

}  // namespace

int main(int argc, char** argv) {
  using namespace qwen38;
  std::string repacked = "repacked", model_dir = "model", host = "127.0.0.1";
  int port = 8338;
  server::ServerConfig config;
  // Eval default: run every cold FFN neuron. The sparse gate (--gate-factor 1.15) is faster
  // but made tool calling fail on a 291-token prompt in testing.
  EngineOptions engine_options;
  engine_options.gate_factor = 0.0f;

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
    else if (arg == "--gate-factor")
      engine_options.gate_factor = number(0.0f);
    else if (arg == "--max-context")
      engine_options.max_context = number(0);
    else if (arg == "--kv-window")
      engine_options.kv_window = number(0);
    else if (arg == "--prefill-batch")
      engine_options.prefill_batch = number(0);
    else if (arg == "--no-mtp")
      engine_options.mtp = false;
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

  try {
    const auto tokenizer = Tokenizer::load(model_dir + "/tokenizer.json");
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

    g_server = &http;
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::fprintf(stderr, "[server] %s listening on http://%s:%d (context %d tokens, default reasoning %d)\n", config.model_name.c_str(),
                 host.c_str(), port, config.context_tokens, static_cast<int>(config.default_reasoning));
    if (!http.listen(host, port)) {
      std::fprintf(stderr, "fatal: cannot listen on %s:%d\n", host.c_str(), port);
      return 1;
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "fatal: %s\n", e.what());
    return 1;
  }
  return 0;
}
