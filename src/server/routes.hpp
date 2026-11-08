#pragma once

#include "src/server/generation.hpp"
#include "third_party/cpp-httplib/httplib.h"

namespace qwen38::server {

struct ServerConfig {
  std::string model_name = "qwen3.8-27b";
  chat::Reasoning default_reasoning = chat::Reasoning::XHigh;
  int context_tokens = 0;  // reported by /v1/models
};

// GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/responses.
// `generator` and `config` must outlive the server.
void register_routes(httplib::Server& server, Generator& generator, const ServerConfig& config);

}  // namespace qwen38::server
