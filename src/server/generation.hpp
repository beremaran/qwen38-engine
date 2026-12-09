#pragma once

#include <atomic>
#include <deque>
#include <functional>
#include <mutex>
#include <unordered_map>

#include "src/chat/output_parser.hpp"
#include "src/engine/backend.hpp"
#include "src/server/api.hpp"
#include "src/server/request_log.hpp"
#include "src/tokenizer/tokenizer.hpp"

namespace qwen38::server {

// Chat clients rarely send reasoning back. With preserved thinking, the model's
// own history then no longer matches the re-rendered prompt, which defeats the
// prefix cache and forces a full re-prefill each turn. This remembers the
// reasoning of finished turns, keyed by what the client does echo back.
class ReasoningMemory {
 public:
  explicit ReasoningMemory(size_t capacity = 4096) : capacity_(capacity) {}
  void remember(const std::string& content, const std::vector<chat::ToolCall>& calls, const std::string& reasoning);
  // Fills empty reasoning on assistant messages whose turn was remembered.
  // Returns how many messages it filled.
  int restore(chat::Conversation& conversation) const;

 private:
  static uint64_t key(const std::string& content, const std::vector<chat::ToolCall>& calls);
  size_t capacity_;
  std::unordered_map<uint64_t, std::string> by_key_;
  std::deque<uint64_t> order_;
};

// Return false from either callback when the client has gone away.
using EventCallback = std::function<bool(const StreamEvent&)>;
using ProgressCallback = std::function<bool(int done, int total)>;

// A request that passed every check that can fail before generation starts.
struct PromptPlan {
  GenerationRequest request;
  std::vector<int> prompt_ids;
  RequestLog log;
};

class Generator {
 public:
  Generator(InferenceBackend& backend, const Tokenizer& tokenizer, ServerLog& log) : backend_(backend), tokenizer_(tokenizer), log_(log) {}

  ServerLog& log() { return log_; }

  // Renders and tokenizes the prompt. Throws ApiError for requests that cannot
  // run (template rule broken, prompt too long), so a streaming caller can still
  // answer with a plain error status.
  PromptPlan plan(GenerationRequest request, RequestLog log);

  // Generates and logs the request's stages. Serializes callers: the backend holds one conversation state.
  GenerationResult run(const PromptPlan& plan, const EventCallback& on_event, const ProgressCallback& on_progress);

  int max_prompt_tokens() const { return backend_.max_prompt_tokens(); }

  // Cancels the running request at its next token or prefill chunk, and makes
  // every later run() return cancelled at once. Safe from any thread; one-way.
  void shut_down() { shutting_down_.store(true); }

 private:
  const char* why_cancelled() const { return shutting_down_.load() ? "server shut down" : "client left"; }
  GenerationResult run_locked(const PromptPlan& plan, const EventCallback& on_event, const ProgressCallback& on_progress);
  GenerationResult run_concurrent(const PromptPlan& plan, const EventCallback& on_event, const ProgressCallback& on_progress);

  std::mutex memory_mutex_;
  std::mutex mutex_;
  InferenceBackend& backend_;
  const Tokenizer& tokenizer_;
  ServerLog& log_;
  std::atomic<bool> shutting_down_{false};
  std::atomic<uint64_t> running_id_{0};  // the request that holds mutex_; a hint for the queued line
  ReasoningMemory memory_;
};

}  // namespace qwen38::server
