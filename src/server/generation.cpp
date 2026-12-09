#include "src/server/generation.hpp"

#include <chrono>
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

int ReasoningMemory::restore(chat::Conversation& conversation) const {
  int restored = 0;
  for (chat::Message& m : conversation.messages) {
    if (m.role != chat::Role::Assistant || !chat::py_strip(m.reasoning).empty()) continue;
    const auto it = by_key_.find(key(m.content, m.tool_calls));
    if (it == by_key_.end()) continue;
    m.reasoning = it->second;
    ++restored;
  }
  return restored;
}

namespace {

std::string make_call_id() {
  static thread_local std::mt19937_64 rng{std::random_device{}()};
  char buf[32];
  std::snprintf(buf, sizeof(buf), "call_%016llx", static_cast<unsigned long long>(rng()));
  return buf;
}

const char* reasoning_name(chat::Reasoning r) {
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
  return "?";
}

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point t) {
  return std::chrono::duration<double>(Clock::now() - t).count();
}

// Where a prefill or decode stands since its last progress line.
struct ProgressWindow {
  Clock::time_point start = Clock::now();
  long long tokens = 0;  // count at the last line
  bool due(std::chrono::milliseconds interval) const { return Clock::now() - start >= interval; }
  void reset(long long now_tokens) {
    start = Clock::now();
    tokens = now_tokens;
  }
};

// ", 2.10 tokens/step, drafts accepted 55%" for the steps in `delta`; empty when no step ran.
std::string draft_text(const DecodeStats& delta) {
  if (delta.steps <= 0 || delta.drafts_proposed <= 0) return "";
  return strf(", %.2f tokens/step, drafts accepted %.0f%%", 1.0 + static_cast<double>(delta.drafts_accepted) / delta.steps,
              100.0 * delta.drafts_accepted / delta.drafts_proposed);
}

std::string cache_line(const PrefixMatch& match, int prompt_tokens) {
  const int prefill = prompt_tokens - 1 - match.reused_tokens();
  if (match.from_disk()) {
    if (match.disk_ram)
      return strf("RAM  restoring %d of %d prompt tokens from a checkpoint in system memory (%.0f%%), prefilling %d", match.disk_tokens,
                  prompt_tokens, 100.0 * match.disk_tokens / prompt_tokens, prefill);
    return strf("DISK restoring %d of %d prompt tokens from a disk checkpoint (%.0f%%), prefilling %d", match.disk_tokens, prompt_tokens,
                100.0 * match.disk_tokens / prompt_tokens, prefill);
  }
  if (match.reusable) {
    return strf("HIT  reusing %d of %d prompt tokens (%.0f%%), prefilling %d", match.reused_tokens(), prompt_tokens,
                100.0 * match.reused_tokens() / prompt_tokens, prefill);
  }
  if (match.state_tokens == 0) return strf("COLD no earlier state, prefilling %d tokens", prefill);
  return strf("MISS earlier state held %d tokens but only the first %d match this prompt, prefilling all %d", match.state_tokens,
              match.common_tokens, prefill);
}

}  // namespace

PromptPlan Generator::plan(GenerationRequest request, RequestLog log) {
  const auto started = Clock::now();
  int restored = 0;
  {
    std::lock_guard<std::mutex> lock(memory_mutex_);
    restored = memory_.restore(request.conversation);
  }
  std::vector<int> ids;
  try {
    ids = chat::render_prompt(request.conversation).encode(tokenizer_);
  } catch (const chat::TemplateError& e) {
    throw ApiError(400, "invalid_conversation", e.what(), "messages");
  }
  if (static_cast<int>(ids.size()) > backend_.max_prompt_tokens()) {
    throw ApiError(400, "context_length_exceeded",
                   "This model's maximum prompt length is " + std::to_string(backend_.max_prompt_tokens()) +
                       " tokens. However, your messages resulted in " + std::to_string(ids.size()) + " tokens.",
                   "messages");
  }
  const auto& conversation = request.conversation;
  log.note(Stage::Tokenized,
           strf("%zu prompt tokens in %.0f ms | %zu messages, %zu tools, reasoning %s, %s, max output %s, restored reasoning on %d turns",
                ids.size(), 1000.0 * seconds_since(started), conversation.messages.size(), conversation.tools.size(),
                reasoning_name(conversation.reasoning), request.stream ? "streaming" : "blocking",
                request.max_output_tokens ? std::to_string(*request.max_output_tokens).c_str() : "unlimited", restored));
  return {std::move(request), std::move(ids), log};
}

GenerationResult Generator::run(const PromptPlan& plan, const EventCallback& on_event, const ProgressCallback& on_progress) {
  const RequestLog& log = plan.log;

  if (backend_.supports_concurrent()) {
    if (shutting_down_.load()) {
      log.note(Stage::Cancelled, "server is shutting down, the request did not start");
      GenerationResult result;
      result.cancelled = true;
      return result;
    }
    try {
      return run_concurrent(plan, on_event, on_progress);
    } catch (const std::exception& e) {
      log.note(Stage::Failed, strf("after %.1f s: %s", log.elapsed_seconds(), e.what()));
      throw;
    }
  }

  std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
  if (!lock.owns_lock()) {
    const auto queued_at = Clock::now();
    log.note(Stage::Queued, strf("waiting for req#%llu to finish, the engine runs one request at a time",
                                 static_cast<unsigned long long>(running_id_.load())));
    lock.lock();
    log.note(Stage::Queued, strf("engine is free after %.1f s", seconds_since(queued_at)));
  }
  running_id_ = log.id();
  if (shutting_down_.load()) {
    log.note(Stage::Cancelled, "server is shutting down, the request did not start");
    GenerationResult result;
    result.cancelled = true;
    return result;
  }

  try {
    return run_locked(plan, on_event, on_progress);
  } catch (const std::exception& e) {
    log.note(Stage::Failed, strf("after %.1f s: %s", log.elapsed_seconds(), e.what()));
    throw;
  }
}

GenerationResult Generator::run_locked(const PromptPlan& plan, const EventCallback& on_event, const ProgressCallback& on_progress) {
  const GenerationRequest& request = plan.request;
  const std::vector<int>& ids = plan.prompt_ids;
  const RequestLog& log = plan.log;
  const auto interval = log.progress_interval();

  GenerationResult result;
  result.prompt_tokens = static_cast<int>(ids.size());

  log.note(Stage::Cache, cache_line(backend_.match_prefix(ids), result.prompt_tokens));

  const auto prefill_started = Clock::now();
  ProgressWindow prefill_window;
  const PrepareResult prepared = backend_.prepare(ids, [&](int done, int total) {
    if (prefill_window.due(interval)) {
      const double window_seconds = seconds_since(prefill_window.start);
      const auto rate = tokens_per_second(done - prefill_window.tokens, window_seconds);
      log.note(Stage::Prefill, strf("%d/%d tokens (%.0f%%), %s tok/s%s", done, total, 100.0 * done / total,
                                    rate_text(done - prefill_window.tokens, window_seconds).c_str(),
                                    rate && *rate > 0 ? strf(", about %.0f s left", (total - done) / *rate).c_str() : ""));
      prefill_window.reset(done);
    }
    return !shutting_down_.load() && (!on_progress || on_progress(done, total));
  });
  const double prefill_seconds = seconds_since(prefill_started);
  result.cached_tokens = prepared.reused_tokens;
  if (!prepared.completed) {
    result.cancelled = true;
    log.note(Stage::Cancelled,
             strf("%s during prefill after %d tokens, %.1f s", why_cancelled(), prepared.prefilled_tokens, log.elapsed_seconds()));
    return result;
  }
  if (prepared.prefilled_tokens > 0) {
    const std::string restore =
        prepared.restored ? strf(", restore of %d tokens took %.2f ms", prepared.reused_tokens, prepared.restore_ns / 1e6) : "";
    log.note(Stage::Prefill, strf("done: %d tokens in %.1f s, %s tok/s%s", prepared.prefilled_tokens, prefill_seconds,
                                  rate_text(prepared.prefilled_tokens, prefill_seconds).c_str(), restore.c_str()));
  } else if (prepared.restored) {
    log.note(Stage::Prefill,
             strf("done: restored %d tokens from a checkpoint in %.2f ms, no prefill", prepared.reused_tokens, prepared.restore_ns / 1e6));
  }

  const int im_end = tokenizer_.added_token_id("<|im_end|>");
  const int end_of_text = tokenizer_.added_token_id("<|endoftext|>");
  chat::OutputParser parser(tokenizer_, request.conversation.reasoning, request.conversation.tools);
  std::vector<chat::OutputEvent> events;
  StopMatcher stop(request.stop);

  auto emit = [&](chat::OutputEvent& ev) {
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
  };
  // Answer text held back as a possible stop-sequence start is sent once other output
  // shows that the answer text has ended.
  auto emit_held = [&] {
    chat::OutputEvent held;
    held.kind = chat::OutputEvent::Kind::Content;
    held.text = stop.flush();
    if (!held.text.empty()) emit(held);
  };
  auto deliver = [&](std::vector<chat::OutputEvent>& batch) {
    for (chat::OutputEvent& ev : batch) {
      if (stop.stopped()) break;  // nothing after a stop sequence reaches the client
      if (ev.kind != chat::OutputEvent::Kind::Content) {
        emit_held();
      } else if (!request.stop.empty()) {
        ev.text = stop.feed(ev.text);
        if (ev.text.empty()) continue;
      }
      emit(ev);
    }
    batch.clear();
  };

  const auto decode_started = Clock::now();
  const DecodeStats decode_stats_before = backend_.decode_stats();
  DecodeStats decode_stats_at_line = decode_stats_before;
  ProgressWindow decode_window;
  const EndReason end = backend_.generate(request.max_output_tokens.value_or(INT_MAX), request.sampling, [&](int token) {
    // A tool call ends only at </tool_call>. An end token inside one is the model
    // quoting it (an edit of code that holds "<|im_end|>"), so it stays in the text.
    if ((token == im_end || token == end_of_text) && !parser.in_tool_call()) return Flow::Stop;
    ++result.completion_tokens;
    parser.feed(token, events);
    deliver(events);
    if (result.completion_tokens == 1) {
      log.note(Stage::Decode, strf("first token after %.1f s in the request", log.elapsed_seconds()));
      decode_window.reset(1);
    } else if (decode_window.due(interval)) {
      const DecodeStats now = backend_.decode_stats();
      log.note(Stage::Decode, strf("%d tokens so far (%d thinking), %s tok/s%s", result.completion_tokens, parser.reasoning_tokens(),
                                   rate_text(result.completion_tokens - decode_window.tokens, seconds_since(decode_window.start)).c_str(),
                                   draft_text(now.since(decode_stats_at_line)).c_str()));
      decode_window.reset(result.completion_tokens);
      decode_stats_at_line = now;
    }
    if (shutting_down_.load()) result.cancelled = true;
    return result.cancelled || stop.stopped() ? Flow::Stop : Flow::Continue;
  });
  const double decode_seconds = seconds_since(decode_started);
  parser.finish(events);
  deliver(events);
  emit_held();
  result.reasoning_tokens = parser.reasoning_tokens();

  if (stop.stopped()) {
    result.finish = FinishReason::Stop;
  } else if (end == EndReason::MaxTokens || end == EndReason::ContextFull) {
    result.finish = FinishReason::Length;
  } else if (!result.tool_calls.empty()) {
    result.finish = FinishReason::ToolCalls;
  }
  if (!result.cancelled) {
    {
      std::lock_guard<std::mutex> memory_lock(memory_mutex_);
      memory_.remember(result.content, result.tool_calls, result.reasoning);
    }
    log.note(
        Stage::Done,
        strf("%s%s | prompt %d (cached %d) | output %d (thinking %d) | prefill %s tok/s | decode %s tok/s%s | total %.1f s",
             finish_name(result.finish), end == EndReason::ContextFull ? " (context full)" : "", result.prompt_tokens, result.cached_tokens,
             result.completion_tokens, result.reasoning_tokens, rate_text(prepared.prefilled_tokens, prefill_seconds).c_str(),
             rate_text(result.completion_tokens, decode_seconds).c_str(),
             draft_text(backend_.decode_stats().since(decode_stats_before)).c_str(), log.elapsed_seconds()));
  } else {
    log.note(Stage::Cancelled,
             strf("%s during decode after %d tokens, %.1f s", why_cancelled(), result.completion_tokens, log.elapsed_seconds()));
  }
  return result;
}

GenerationResult Generator::run_concurrent(const PromptPlan& plan, const EventCallback& on_event, const ProgressCallback& on_progress) {
  const GenerationRequest& request = plan.request;
  const std::vector<int>& ids = plan.prompt_ids;
  const RequestLog& log = plan.log;
  const auto interval = log.progress_interval();

  GenerationResult result;
  result.prompt_tokens = static_cast<int>(ids.size());

  const int im_end = tokenizer_.added_token_id("<|im_end|>");
  const int end_of_text = tokenizer_.added_token_id("<|endoftext|>");
  chat::OutputParser parser(tokenizer_, request.conversation.reasoning, request.conversation.tools);
  std::vector<chat::OutputEvent> events;
  StopMatcher stop(request.stop);

  auto emit = [&](chat::OutputEvent& ev) {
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
  };
  auto emit_held = [&] {
    chat::OutputEvent held;
    held.kind = chat::OutputEvent::Kind::Content;
    held.text = stop.flush();
    if (!held.text.empty()) emit(held);
  };
  auto deliver = [&](std::vector<chat::OutputEvent>& batch) {
    for (chat::OutputEvent& ev : batch) {
      if (stop.stopped()) break;
      if (ev.kind != chat::OutputEvent::Kind::Content) {
        emit_held();
      } else if (!request.stop.empty()) {
        ev.text = stop.feed(ev.text);
        if (ev.text.empty()) continue;
      }
      emit(ev);
    }
    batch.clear();
  };

  ProgressWindow prefill_window;
  ProgressWindow decode_window;
  ConcurrentCallbacks cb;
  cb.on_match = [&](const PrefixMatch& m) {
    log.note(Stage::Cache, cache_line(m, result.prompt_tokens));
    prefill_window.reset(0);
  };
  cb.on_prefill = [&](int done, int total) {
    if (prefill_window.due(interval)) {
      const double window_seconds = seconds_since(prefill_window.start);
      const auto rate = tokens_per_second(done - prefill_window.tokens, window_seconds);
      log.note(Stage::Prefill, strf("%d/%d tokens (%.0f%%), %s tok/s%s", done, total, 100.0 * done / total,
                                    rate_text(done - prefill_window.tokens, window_seconds).c_str(),
                                    rate && *rate > 0 ? strf(", about %.0f s left", (total - done) / *rate).c_str() : ""));
      prefill_window.reset(done);
    }
    return !shutting_down_.load() && (!on_progress || on_progress(done, total));
  };
  cb.on_prepared = [&](const PrepareResult& prepared, double prefill_seconds) {
    result.cached_tokens = prepared.reused_tokens;
    if (!prepared.completed) {
      result.cancelled = true;
      log.note(Stage::Cancelled,
               strf("%s during prefill after %d tokens, %.1f s", why_cancelled(), prepared.prefilled_tokens, log.elapsed_seconds()));
      return;
    }
    if (prepared.prefilled_tokens > 0) {
      const std::string restore =
          prepared.restored ? strf(", restore of %d tokens took %.2f ms", prepared.reused_tokens, prepared.restore_ns / 1e6) : "";
      log.note(Stage::Prefill, strf("done: %d tokens in %.1f s, %s tok/s%s", prepared.prefilled_tokens, prefill_seconds,
                                    rate_text(prepared.prefilled_tokens, prefill_seconds).c_str(), restore.c_str()));
    } else if (prepared.restored) {
      log.note(Stage::Prefill,
               strf("done: restored %d tokens from a checkpoint in %.2f ms, no prefill", prepared.reused_tokens, prepared.restore_ns / 1e6));
    }
  };
  cb.on_token = [&](int token) {
    if ((token == im_end || token == end_of_text) && !parser.in_tool_call()) return Flow::Stop;
    ++result.completion_tokens;
    parser.feed(token, events);
    deliver(events);
    if (result.completion_tokens == 1) {
      log.note(Stage::Decode, strf("first token after %.1f s in the request", log.elapsed_seconds()));
      decode_window.reset(1);
    } else if (decode_window.due(interval)) {
      log.note(Stage::Decode, strf("%d tokens so far (%d thinking), %s tok/s", result.completion_tokens, parser.reasoning_tokens(),
                                   rate_text(result.completion_tokens - decode_window.tokens, seconds_since(decode_window.start)).c_str()));
      decode_window.reset(result.completion_tokens);
    }
    if (shutting_down_.load()) result.cancelled = true;
    return result.cancelled || stop.stopped() ? Flow::Stop : Flow::Continue;
  };

  const ConcurrentOutcome out = backend_.run_concurrent(ids, request.max_output_tokens.value_or(INT_MAX), request.sampling, cb);
  if (!out.prepared.completed) {
    result.cancelled = true;
    return result;
  }

  parser.finish(events);
  deliver(events);
  emit_held();
  result.reasoning_tokens = parser.reasoning_tokens();

  if (stop.stopped()) {
    result.finish = FinishReason::Stop;
  } else if (out.end == EndReason::MaxTokens || out.end == EndReason::ContextFull) {
    result.finish = FinishReason::Length;
  } else if (!result.tool_calls.empty()) {
    result.finish = FinishReason::ToolCalls;
  }
  if (!result.cancelled) {
    {
      std::lock_guard<std::mutex> memory_lock(memory_mutex_);
      memory_.remember(result.content, result.tool_calls, result.reasoning);
    }
    log.note(Stage::Done,
             strf("%s%s | prompt %d (cached %d) | output %d (thinking %d) | prefill %s tok/s | decode %s tok/s%s | total %.1f s",
                  finish_name(result.finish), out.end == EndReason::ContextFull ? " (context full)" : "", result.prompt_tokens,
                  result.cached_tokens, result.completion_tokens, result.reasoning_tokens,
                  rate_text(out.prepared.prefilled_tokens, out.prefill_seconds).c_str(),
                  rate_text(result.completion_tokens, out.decode_seconds).c_str(), draft_text(out.decode_stats).c_str(),
                  log.elapsed_seconds()));
  } else {
    log.note(Stage::Cancelled,
             strf("%s during decode after %d tokens, %.1f s", why_cancelled(), result.completion_tokens, log.elapsed_seconds()));
  }
  return result;
}

}  // namespace qwen38::server
