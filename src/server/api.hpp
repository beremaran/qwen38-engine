#pragma once

#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/chat/chat.hpp"
#include "src/chat/output_parser.hpp"
#include "src/engine/sampler.hpp"
#include "src/server/stop_sequences.hpp"

namespace qwen38::server {

using chat::Json;

// A request the server rejects, with the HTTP status and OpenAI error fields.
class ApiError : public std::runtime_error {
 public:
  ApiError(int status, std::string code, const std::string& message, std::string param = "")
      : std::runtime_error(message), status_(status), code_(std::move(code)), param_(std::move(param)) {}
  int status() const { return status_; }
  const std::string& code() const { return code_; }
  Json body() const {
    return Json{{"error",
                 {{"message", what()},
                  {"type", status_ >= 500 ? "server_error" : "invalid_request_error"},
                  {"param", param_.empty() ? Json(nullptr) : Json(param_)},
                  {"code", code_}}}};
  }

 private:
  int status_;
  std::string code_;
  std::string param_;
};

// Never throws on invalid UTF-8; model output can hold stray bytes.
inline std::string dump_json(const Json& value) {
  return value.dump(-1, ' ', false, Json::error_handler_t::replace);
}

// What either wire format reduces to before generation starts.
struct GenerationRequest {
  chat::Conversation conversation;
  SamplingParams sampling;
  std::optional<int> max_output_tokens;
  StopSequences stop;  // chat completions only
  bool stream = false;
  bool include_usage = false;  // chat completions stream_options.include_usage
};

enum class FinishReason { Stop, Length, ToolCalls };

// The OpenAI finish_reason string.
inline const char* finish_name(FinishReason f) {
  switch (f) {
    case FinishReason::Length:
      return "length";
    case FinishReason::ToolCalls:
      return "tool_calls";
    case FinishReason::Stop:
      return "stop";
  }
  return "stop";
}

struct GenerationResult {
  std::string reasoning;
  std::string content;
  std::vector<chat::ToolCall> tool_calls;
  FinishReason finish = FinishReason::Stop;
  int prompt_tokens = 0;
  int cached_tokens = 0;
  int completion_tokens = 0;
  int reasoning_tokens = 0;
  bool cancelled = false;  // the client went away
};

struct StreamEvent {
  chat::OutputEvent::Kind kind = chat::OutputEvent::Kind::Content;
  std::string text;     // Reasoning and Content deltas
  chat::ToolCall call;  // finished tool call (id assigned)
};

}  // namespace qwen38::server
