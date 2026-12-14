#include "src/server/routes.hpp"

#include <chrono>
#include <cstdio>
#include <ctime>
#include <memory>
#include <random>

#include "include/qwen38_common.hpp"
#include "src/server/chat_completions.hpp"
#include "src/server/responses.hpp"

namespace qwen38::server {

namespace {

std::string random_hex(const char* prefix) {
  static thread_local std::mt19937_64 rng{std::random_device{}()};
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%s%016llx%08llx", prefix, static_cast<unsigned long long>(rng()),
                static_cast<unsigned long long>(rng() & 0xffffffffu));
  return buf;
}

void send_error(httplib::Response& res, const ApiError& e) {
  res.status = e.status();
  res.set_content(dump_json(e.body()), "application/json");
}

void reject(httplib::Response& res, const RequestLog& log, const ApiError& e) {
  log.note(Stage::Rejected, strf("HTTP %d %s: %s", e.status(), e.code().c_str(), e.what()));
  send_error(res, e);
}

bool parse_body(const httplib::Request& req, httplib::Response& res, const RequestLog& log, Json& body) {
  body = Json::parse(req.body, nullptr, /*allow_exceptions=*/false);
  if (body.is_discarded()) {
    reject(res, log, ApiError(400, "invalid_json", "request body is not valid JSON"));
    return false;
  }
  return true;
}

// Writes an SSE comment every few seconds while the prompt is prefilled, so
// proxies and clients with read timeouts keep the connection open.
ProgressCallback prefill_keepalive(httplib::DataSink& sink) {
  auto last = std::make_shared<std::chrono::steady_clock::time_point>(std::chrono::steady_clock::now());
  return [&sink, last](int done, int total) {
    const auto now = std::chrono::steady_clock::now();
    if (now - *last < std::chrono::seconds(5)) return sink.is_writable();
    *last = now;
    const std::string comment = ": prefill " + std::to_string(done) + "/" + std::to_string(total) + "\n\n";
    return sink.write(comment.data(), comment.size());
  };
}

// Shared by both endpoints. `Encoder` supplies open/event/close for the stream.
template <typename MakeEncoder, typename BuildResponse>
void serve_generation(const httplib::Request& req, httplib::Response& res, Generator& generator, const RequestLog& log,
                      GenerationRequest parsed, const MakeEncoder& make_encoder, BuildResponse build_response) {
  auto plan = std::make_shared<PromptPlan>(generator.plan(std::move(parsed), log));

  if (!plan->request.stream) {
    const GenerationResult result = generator.run(*plan, nullptr, [&](int, int) { return !req.is_connection_closed(); });
    if (result.cancelled) return;
    res.set_content(dump_json(build_response(result)), "application/json");
    return;
  }

  res.set_header("Cache-Control", "no-cache");
  res.set_chunked_content_provider("text/event-stream", [&generator, plan, make_encoder](size_t, httplib::DataSink& sink) {
    auto encoder = make_encoder();
    auto write = [&](const std::string& bytes) { return bytes.empty() || sink.write(bytes.data(), bytes.size()); };
    if (write(encoder->open())) {
      const GenerationResult result =
          generator.run(*plan, [&](const StreamEvent& e) { return write(encoder->event(e)); }, prefill_keepalive(sink));
      if (!result.cancelled) write(encoder->close(result));
    }
    sink.done();
    return true;
  });
}

// Adapts ChatStreamEncoder to the open/event/close shape serve_generation expects.
struct ChatEncoderAdapter {
  ChatStreamEncoder encoder;
  std::string open() { return encoder.open(); }
  std::string event(const StreamEvent& e) { return encoder.event(e); }
  std::string close(const GenerationResult& r) { return encoder.close(r); }
};

}  // namespace

void register_routes(httplib::Server& server, Generator& generator, const ServerConfig& config) {
  server.Get("/health",
             [](const httplib::Request&, httplib::Response& res) { res.set_content("{\"status\":\"ok\"}", "application/json"); });

  auto build_model_json = [&config]() -> Json {
    auto reasoning_str = [](chat::Reasoning r) -> const char* {
      switch (r) {
        case chat::Reasoning::Off:
          return "off";
        case chat::Reasoning::Low:
          return "low";
        case chat::Reasoning::Medium:
          return "medium";
        case chat::Reasoning::XHigh:
          return "xhigh";
      }
      return "xhigh";
    };
    return Json{
        {"id", config.model_name},
        {"object", "model"},
        {"created", config.created},
        {"owned_by", "local"},
        {"root", config.model_name},
        {"max_model_len", config.context_tokens},
        {"context_length", config.context_tokens},
        {"context_window", config.context_tokens},
        {"max_completion_tokens", config.context_tokens},
        {"capabilities",
         {{"chat", true},
          {"responses", true},
          {"streaming", true},
          {"tools", true},
          {"tool_choice", Json::array({"auto", "none", "required", "function"})},
          {"response_format", Json::array({"text", "json_object", "json_schema"})},
          {"reasoning", true},
          {"reasoning_effort", Json::array({"none", "low", "medium", "xhigh"})},
          {"default_reasoning", reasoning_str(config.default_reasoning)},
          {"vision", false},
          {"input_modalities", Json::array({"text"})},
          {"output_modalities", Json::array({"text"})}}},
        {"architecture",
         {{"modality", "text->text"},
          {"input_modalities", Json::array({"text"})},
          {"output_modalities", Json::array({"text"})},
          {"n_layers", N_LAYERS},
          {"deltanet_layers", DELTANET_LAYERS},
          {"full_attention_layers", FULL_ATTN_LAYERS},
          {"hidden_size", D_MODEL},
          {"ffn_size", D_FFN},
          {"vocab_size", config.vocab_size},
          {"weight_quant", QWEN38_QUANT_NAME},
          {"kv_quant", "int8"}}},
        {"meta",
         {{"n_ctx_train", KV_MAX_POS},
          {"n_ctx", config.max_context},
          {"max_prompt_tokens", config.context_tokens},
          {"max_concurrent_sessions", config.max_concurrent_sessions},
          {"kv_window", config.kv_window},
          {"kv_sparse_budget", config.kv_sparse_budget},
          {"prefill_batch", config.prefill_batch},
          {"gpus", config.gpus},
          {"mtp", config.mtp},
          {"disk_checkpoints", config.disk_checkpoints}}},
        {"supported_parameters", Json::array({"temperature",
                                              "top_p",
                                              "top_k",
                                              "min_p",
                                              "presence_penalty",
                                              "repetition_penalty",
                                              "max_tokens",
                                              "max_completion_tokens",
                                              "stop",
                                              "seed",
                                              "stream",
                                              "stream_options",
                                              "tools",
                                              "tool_choice",
                                              "response_format",
                                              "reasoning_effort",
                                              "reasoning",
                                              "enable_thinking",
                                              "preserve_thinking",
                                              "chat_template_kwargs"})},
    };
  };

  server.Get("/v1/models", [build_model_json](const httplib::Request&, httplib::Response& res) {
    res.set_content(dump_json({{"object", "list"}, {"data", Json::array({build_model_json()})}}), "application/json");
  });

  server.Get(R"(/v1/models/(.+))", [&config, build_model_json](const httplib::Request& req, httplib::Response& res) {
    const std::string raw_id = req.matches.size() > 1 ? req.matches[1].str() : "";
    const std::string decoded_id = httplib::decode_path_component(raw_id);
    if (raw_id != config.model_name && decoded_id != config.model_name) {
      send_error(res, ApiError(404, "model_not_found", "model not found: " + decoded_id, "model"));
      return;
    }
    res.set_content(dump_json(build_model_json()), "application/json");
  });

  server.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
    const RequestLog log = generator.log().begin();
    log.note(Stage::Received, strf("POST /v1/chat/completions, %zu body bytes", req.body.size()));
    try {
      Json body;
      if (!parse_body(req, res, log, body)) return;
      GenerationRequest parsed = parse_chat_completions(body, config.default_reasoning);
      const std::string id = random_hex("chatcmpl-");
      const int64_t created = std::time(nullptr);
      const bool usage = parsed.include_usage;
      serve_generation(
          req, res, generator, log, std::move(parsed),
          [=, &config]() {
            return std::make_unique<ChatEncoderAdapter>(ChatEncoderAdapter{ChatStreamEncoder(id, created, config.model_name, usage)});
          },
          [&](const GenerationResult& r) { return chat_completion_response(r, id, created, config.model_name); });
    } catch (const ApiError& e) {
      reject(res, log, e);
    }
  });

  server.Post("/v1/responses", [&](const httplib::Request& req, httplib::Response& res) {
    const RequestLog log = generator.log().begin();
    log.note(Stage::Received, strf("POST /v1/responses, %zu body bytes", req.body.size()));
    try {
      Json body;
      if (!parse_body(req, res, log, body)) return;
      GenerationRequest parsed = parse_responses(body, config.default_reasoning);
      const std::string id = random_hex("resp_");
      const int64_t created = std::time(nullptr);
      serve_generation(
          req, res, generator, log, std::move(parsed),
          [=, &config]() { return std::make_unique<ResponsesEncoder>(body, config.model_name, id, created); },
          [&](const GenerationResult& r) { return ResponsesEncoder::build(body, config.model_name, id, created, r); });
    } catch (const ApiError& e) {
      reject(res, log, e);
    }
  });

  server.set_exception_handler([](const httplib::Request&, httplib::Response& res, std::exception_ptr ep) {
    try {
      std::rethrow_exception(std::move(ep));
    } catch (const std::exception& e) {
      send_error(res, ApiError(500, "internal_error", e.what()));
    } catch (...) {
      send_error(res, ApiError(500, "internal_error", "unknown error"));
    }
  });
}

}  // namespace qwen38::server
