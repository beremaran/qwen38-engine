#pragma once

#include "src/server/generation.hpp"
#include "third_party/cpp-httplib/httplib.h"

namespace qwen38::server {

struct ServerConfig {
  std::string model_name = "Qwen/Qwen3.8-27B";
  chat::Reasoning default_reasoning = chat::Reasoning::XHigh;
  int context_tokens = 0;  // max_prompt_tokens reported by /v1/models
  int max_context = 262144;
  int max_concurrent_sessions = 1;
  int kv_window = 0;
  int kv_sparse_budget = 0;
  int prefill_batch = 0;
  int vocab_size = 248077;
  int gpus = 1;
  bool mtp = true;
  bool disk_checkpoints = false;
  int64_t created = 0;  // server start unix timestamp
};

// GET /health, GET /v1/models, GET /v1/models/:id, POST /v1/chat/completions, POST /v1/responses.
// `generator` and `config` must outlive the server.
void register_routes(httplib::Server& server, Generator& generator, const ServerConfig& config);

}  // namespace qwen38::server
