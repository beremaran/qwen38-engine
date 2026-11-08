#pragma once

#include "src/server/api.hpp"

namespace qwen38::server {

// POST /v1/chat/completions: wire format <-> GenerationRequest. Throws ApiError.
GenerationRequest parse_chat_completions(const Json& body, chat::Reasoning server_default);

Json chat_completion_response(const GenerationResult& result, const std::string& id, int64_t created, const std::string& model);

// Server-sent events for stream=true. Each call returns bytes ready to write.
class ChatStreamEncoder {
 public:
  ChatStreamEncoder(std::string id, int64_t created, std::string model, bool include_usage)
      : id_(std::move(id)), created_(created), model_(std::move(model)), include_usage_(include_usage) {}
  std::string open();
  std::string event(const StreamEvent& event);
  std::string close(const GenerationResult& result);

 private:
  std::string chunk(Json delta, const Json& finish_reason, const Json* usage = nullptr) const;
  std::string id_;
  int64_t created_;
  std::string model_;
  bool include_usage_;
  int next_tool_index_ = 0;
};

}  // namespace qwen38::server
