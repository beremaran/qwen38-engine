#pragma once

#include "src/server/api.hpp"

namespace qwen38::server {

// Reasoning-related fields as clients send them. Absent fields stay nullopt.
struct ReasoningFields {
  std::optional<std::string> effort;  // reasoning_effort
  std::optional<bool> enable_thinking;
  std::optional<bool> preserve_thinking;
};

// Throws ApiError for an unknown effort. Supported values: xhigh, medium, low,
// and none (turns thinking off). enable_thinking=false always wins.
void apply_reasoning(const ReasoningFields& fields, chat::Conversation& conversation, chat::Reasoning server_default);

// Reads effort / enable_thinking / preserve_thinking from the top level of
// `body` and from `chat_template_kwargs` (which wins).
ReasoningFields reasoning_fields_from_body(const Json& body);

// Model-card sampling: thinking and instruct modes differ.
SamplingParams default_sampling(chat::Reasoning reasoning);

// Applies temperature, top_p, top_k, min_p, presence_penalty, repetition_penalty
// and seed from `body`, then validates. Throws ApiError.
void apply_sampling_overrides(const Json& body, SamplingParams& sampling);

// Reads chat completions `stop` (absent, null, a string, or an array of strings). Throws
// ApiError for a wrong type, an empty string in an array, or more than StopSequences::kMax.
// "" and [] mean none.
StopSequences parse_stop(const Json& body);

// Validates `response_format` (Chat Completions, flat=false) or `text.format`
// (Responses API, flat=true). Supports 'text', 'json_object', and 'json_schema'.
// Returns a system directive to append, or nullopt for 'text'. Throws ApiError.
std::optional<std::string> parse_response_format(const Json& format, const char* param_path, bool flat);

// Rejects fields the engine cannot honor (n > 1, logprobs, frequency_penalty, ...).
void reject_unsupported(const Json& body);

}  // namespace qwen38::server
