#include "src/server/generation.hpp"

#include <climits>
#include <cstdio>
#include <random>

#include "src/chat/text.hpp"

namespace qwen38::server {

uint64_t ReasoningMemory::key(const std::string& content, const std::vector<chat::ToolCall>& calls) {
  std::string material = chat::py_strip(content);
  for (const chat::ToolCall& call : calls) material += '\x1e' + call.name + '\x1f' + chat::py_json_dumps(call.arguments);
  uint64_t hash = 1469598103934665603ull;  // FNV-1a
  for (unsigned char c : material) hash = (hash ^ c) * 1099511628211ull;
  return hash;
}

void ReasoningMemory::remember(const std::string& content, const std::vector<chat::ToolCall>& calls, const std::string& reasoning) {
  if (reasoning.empty() || capacity_ == 0) return;
  const uint64_t k = key(content, calls);
  if (by_key_.emplace(k, reasoning).second) {
    order_.push_back(k);
    if (order_.size() > capacity_) {
      by_key_.erase(order_.front());
      order_.pop_front();
    }
  } else {
    by_key_[k] = reasoning;
  }
}

void ReasoningMemory::restore(chat::Conversation& conversation) const {
  for (chat::Message& m : conversation.messages) {
    if (m.role != chat::Role::Assistant || !chat::py_strip(m.reasoning).empty()) continue;
    const auto it = by_key_.find(key(m.content, m.tool_calls));
    if (it != by_key_.end()) m.reasoning = it->second;
  }
}

namespace {

std::string make_call_id() {
  static thread_local std::mt19937_64 rng{std::random_device{}()};
  char buf[32];
  std::snprintf(buf, sizeof(buf), "call_%016llx", static_cast<unsigned long long>(rng()));
  return buf;
}

}  // namespace

PromptPlan Generator::plan(GenerationRequest request) {
  {
    std::lock_guard<std::mutex> lock(memory_mutex_);
    memory_.restore(request.conversation);
  }
  std::string prompt;
  try {
    prompt = chat::render_prompt(request.conversation);
  } catch (const chat::TemplateError& e) {
    throw ApiError(400, "invalid_conversation", e.what(), "messages");
  }
  std::vector<int> ids = tokenizer_.encode(prompt);
  if (static_cast<int>(ids.size()) > backend_.max_prompt_tokens()) {
    throw ApiError(400, "context_length_exceeded",
                   "This model's maximum prompt length is " + std::to_string(backend_.max_prompt_tokens()) +
                       " tokens. However, your messages resulted in " + std::to_string(ids.size()) + " tokens.",
                   "messages");
  }
  return {std::move(request), std::move(ids)};
}

GenerationResult Generator::run(const PromptPlan& plan, const EventCallback& on_event, const ProgressCallback& on_progress) {
  std::lock_guard<std::mutex> lock(mutex_);
  const GenerationRequest& request = plan.request;
  const std::vector<int>& ids = plan.prompt_ids;

  GenerationResult result;
  result.prompt_tokens = static_cast<int>(ids.size());

  const PrepareResult prepared = backend_.prepare(ids, [&](int done, int total) { return !on_progress || on_progress(done, total); });
  result.cached_tokens = prepared.reused_tokens;
  if (!prepared.completed) {
    result.cancelled = true;
    return result;
  }

  const int im_end = tokenizer_.added_token_id("<|im_end|>");
  const int end_of_text = tokenizer_.added_token_id("<|endoftext|>");
  chat::OutputParser parser(tokenizer_, request.conversation.reasoning, request.conversation.tools);
  std::vector<chat::OutputEvent> events;

  auto deliver = [&](std::vector<chat::OutputEvent>& batch) {
    for (chat::OutputEvent& ev : batch) {
      StreamEvent out;
      out.kind = ev.kind;
      if (ev.kind == chat::OutputEvent::Kind::ToolCall) {
        out.call = {make_call_id(), ev.call.name, ev.call.arguments};
        result.tool_calls.push_back(out.call);
      } else {
        out.text = std::move(ev.text);
        (ev.kind == chat::OutputEvent::Kind::Reasoning ? result.reasoning : result.content) += out.text;
      }
      if (on_event && !on_event(out)) result.cancelled = true;
    }
    batch.clear();
  };

  const EndReason end = backend_.generate(request.max_output_tokens.value_or(INT_MAX), request.sampling, [&](int token) {
    if (token == im_end || token == end_of_text) return Flow::Stop;
    ++result.completion_tokens;
    parser.feed(token, events);
    deliver(events);
    return result.cancelled ? Flow::Stop : Flow::Continue;
  });
  parser.finish(events);
  deliver(events);
  result.reasoning_tokens = parser.reasoning_tokens();

  if (end == EndReason::MaxTokens || end == EndReason::ContextFull) {
    result.finish = FinishReason::Length;
  } else if (!result.tool_calls.empty()) {
    result.finish = FinishReason::ToolCalls;
  }
  if (!result.cancelled) {
    std::lock_guard<std::mutex> memory_lock(memory_mutex_);
    memory_.remember(result.content, result.tool_calls, result.reasoning);
  }
  return result;
}

}  // namespace qwen38::server
