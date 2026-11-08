#pragma once

#include <deque>
#include <functional>
#include <mutex>
#include <unordered_map>

#include "src/chat/output_parser.hpp"
#include "src/engine/backend.hpp"
#include "src/server/api.hpp"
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
  void restore(chat::Conversation& conversation) const;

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
};

class Generator {
 public:
  Generator(InferenceBackend& backend, const Tokenizer& tokenizer) : backend_(backend), tokenizer_(tokenizer) {}

  // Renders and tokenizes the prompt. Throws ApiError for requests that cannot
  // run (template rule broken, prompt too long), so a streaming caller can still
  // answer with a plain error status.
  PromptPlan plan(GenerationRequest request);

  // Generates. Serializes callers: the backend holds one conversation state.
  GenerationResult run(const PromptPlan& plan, const EventCallback& on_event, const ProgressCallback& on_progress);

  int max_prompt_tokens() const { return backend_.max_prompt_tokens(); }

 private:
  std::mutex memory_mutex_;
  std::mutex mutex_;
  InferenceBackend& backend_;
  const Tokenizer& tokenizer_;
  ReasoningMemory memory_;
};

}  // namespace qwen38::server
