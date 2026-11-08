#pragma once

#include "src/server/api.hpp"

namespace qwen38::server {

// POST /v1/responses: wire format <-> GenerationRequest. Throws ApiError.
GenerationRequest parse_responses(const Json& body, chat::Reasoning server_default);

// Builds the Responses event stream, and the final response object, from
// generation events. Streaming and non-streaming share it so their output
// items cannot drift apart.
class ResponsesEncoder {
 public:
  // `body` is the original request; its echoed fields are copied.
  ResponsesEncoder(const Json& body, std::string model, std::string id, int64_t created);

  std::string open();                          // response.created + response.in_progress
  std::string event(const StreamEvent& e);     // item and delta events
  std::string close(const GenerationResult&);  // closes the open item, then response.completed / incomplete

  const Json& final_response() const { return final_; }

  // Non-streaming: the whole result at once.
  static Json build(const Json& body, const std::string& model, const std::string& id, int64_t created, const GenerationResult& result);

 private:
  enum class Open { None, Reasoning, Message };

  std::string sse(const char* type, Json data);
  std::string close_open();
  Json response_object(const char* status) const;

  Json echo_;
  std::string model_;
  std::string id_;
  int64_t created_;
  int sequence_ = 0;
  Json output_ = Json::array();
  Open open_ = Open::None;
  std::string open_id_;
  std::string open_text_;
  Json final_;
};

}  // namespace qwen38::server
