#include "src/server/responses.hpp"

#include <cstdio>
#include <random>

#include "src/server/request_options.hpp"
#include "src/server/wire.hpp"

namespace qwen38::server {

namespace {

using chat::Message;
using chat::Role;

std::string random_id(const char* prefix) {
  static thread_local std::mt19937_64 rng{std::random_device{}()};
  char buf[48];
  std::snprintf(buf, sizeof(buf), "%s_%016llx%08llx", prefix, static_cast<unsigned long long>(rng()),
                static_cast<unsigned long long>(rng() & 0xffffffffu));
  return buf;
}

std::string reasoning_item_text(const Json& item) {
  std::string out;
  for (const char* field : {"content", "summary"}) {
    if (!item.contains(field) || !item[field].is_array()) continue;
    for (const Json& part : item[field]) {
      if (part.is_object() && part.contains("text") && part["text"].is_string()) out += part["text"].get<std::string>();
    }
    if (!out.empty()) break;
  }
  return out;
}

class InputBuilder {
 public:
  explicit InputBuilder(std::vector<Message>& messages) : messages_(messages) {}

  void add(const Json& item, const std::string& where) {
    if (!item.is_object()) throw ApiError(400, "invalid_type", "input items must be objects", where);
    const std::string type = item.value("type", item.contains("role") ? "message" : "");
    if (type == "message")
      add_message(item, where);
    else if (type == "reasoning")
      pending_reasoning_ = reasoning_item_text(item);
    else if (type == "function_call")
      add_function_call(item, where);
    else if (type == "function_call_output") {
      Message m;
      m.role = Role::Tool;
      m.content = content_to_text(item.contains("output") ? item["output"] : Json(nullptr), where + ".output");
      messages_.push_back(std::move(m));
    } else {
      throw ApiError(400, "unsupported_value", "unsupported input item type '" + type + "'", where);
    }
  }

 private:
  Message& new_assistant() {
    Message m;
    m.role = Role::Assistant;
    m.reasoning = std::move(pending_reasoning_);
    pending_reasoning_.clear();
    messages_.push_back(std::move(m));
    return messages_.back();
  }

  void add_message(const Json& item, const std::string& where) {
    const std::string role = item.value("role", "");
    Message m;
    if (role == "user")
      m.role = Role::User;
    else if (role == "system" || role == "developer")
      m.role = Role::System;
    else if (role == "assistant")
      m.role = Role::Assistant;
    else
      throw ApiError(400, "invalid_value", "unsupported message role '" + role + "'", where + ".role");
    m.content = content_to_text(item.contains("content") ? item["content"] : Json(nullptr), where + ".content");
    if (m.role == Role::Assistant) {
      m.reasoning = std::move(pending_reasoning_);
      pending_reasoning_.clear();
    }
    messages_.push_back(std::move(m));
  }

  void add_function_call(const Json& item, const std::string& where) {
    if (!item.contains("name") || !item["name"].is_string()) throw ApiError(400, "invalid_value", "function_call needs a name", where);
    Message& assistant = (!messages_.empty() && messages_.back().role == Role::Assistant) ? messages_.back() : new_assistant();
    chat::ToolCall call;
    call.id = item.value("call_id", "");
    call.name = item["name"].get<std::string>();
    call.arguments = parse_arguments(item.contains("arguments") ? item["arguments"] : Json(nullptr), where + ".arguments");
    assistant.tool_calls.push_back(std::move(call));
  }

  std::vector<Message>& messages_;
  std::string pending_reasoning_;
};

Json usage_json(const GenerationResult& r) {
  return Json{{"input_tokens", r.prompt_tokens},
              {"input_tokens_details", {{"cached_tokens", r.cached_tokens}}},
              {"output_tokens", r.completion_tokens},
              {"output_tokens_details", {{"reasoning_tokens", r.reasoning_tokens}}},
              {"total_tokens", r.prompt_tokens + r.completion_tokens}};
}

}  // namespace

GenerationRequest parse_responses(const Json& body, chat::Reasoning server_default) {
  if (!body.is_object()) throw ApiError(400, "invalid_type", "request body must be a JSON object");
  reject_unsupported(body);
  if (body.contains("stop") && !body["stop"].is_null()) {
    throw ApiError(400, "unsupported_value", "the Responses API has no stop field; use /v1/chat/completions", "stop");
  }
  if (body.contains("previous_response_id") && !body["previous_response_id"].is_null()) {
    throw ApiError(400, "unsupported_value", "previous_response_id is not supported; send the full input each time",
                   "previous_response_id");
  }
  if (body.contains("text") && body["text"].is_object() && body["text"].contains("format") &&
      body["text"]["format"].is_object()) {
    const std::string fmt = body["text"]["format"].value("type", "text");
    if (fmt != "text" && fmt != "json_object") {
      throw ApiError(400, "unsupported_value", "only text and json_object output formats are supported", "text.format");
    }
  }

  GenerationRequest req;
  if (body.contains("instructions") && body["instructions"].is_string() && !body["instructions"].get<std::string>().empty()) {
    Message system;
    system.role = Role::System;
    system.content = body["instructions"].get<std::string>();
    req.conversation.messages.push_back(std::move(system));
  }
  if (!body.contains("input")) throw ApiError(400, "invalid_value", "input is required", "input");
  const Json& input = body["input"];
  if (input.is_string()) {
    Message user;
    user.role = Role::User;
    user.content = input.get<std::string>();
    req.conversation.messages.push_back(std::move(user));
  } else if (input.is_array()) {
    InputBuilder builder(req.conversation.messages);
    for (size_t i = 0; i < input.size(); ++i) builder.add(input[i], "input[" + std::to_string(i) + "]");
  } else {
    throw ApiError(400, "invalid_type", "input must be a string or an array", "input");
  }
  merge_leading_system_messages(req.conversation.messages);
  if (req.conversation.messages.empty()) throw ApiError(400, "invalid_value", "input is empty", "input");

  req.conversation.tools = parse_tools(body, "tools", /*flat=*/true);
  auto append_system_directive = [&](const std::string& directive) {
    if (!req.conversation.messages.empty() && req.conversation.messages[0].role == Role::System) {
      if (!req.conversation.messages[0].content.empty()) req.conversation.messages[0].content += "\n\n";
      req.conversation.messages[0].content += directive;
    } else {
      Message sys;
      sys.role = Role::System;
      sys.content = directive;
      req.conversation.messages.insert(req.conversation.messages.begin(), std::move(sys));
    }
  };
  if (body.contains("tool_choice") && !body["tool_choice"].is_null()) {
    const Json& choice = body["tool_choice"];
    if (choice == "none") {
      req.conversation.tools.clear();
    } else if (choice == "required") {
      if (req.conversation.tools.empty())
        throw ApiError(400, "invalid_value", "tool_choice 'required' requires at least one tool", "tool_choice");
      append_system_directive("You MUST call one of the provided functions to answer the user's request.");
    } else if (choice.is_object() && choice.value("type", "") == "function" && choice.contains("name") && choice["name"].is_string()) {
      const std::string want = choice["name"].get<std::string>();
      std::vector<Json> filtered;
      for (const Json& t : req.conversation.tools) {
        if (t.contains("function") && t["function"].is_object() && t["function"].value("name", "") == want) filtered.push_back(t);
      }
      if (filtered.empty()) throw ApiError(400, "invalid_value", "tool_choice function '" + want + "' is not in tools", "tool_choice");
      req.conversation.tools = std::move(filtered);
      append_system_directive("You MUST call the function '" + want + "' to answer the user's request.");
    } else if (choice != "auto") {
      throw ApiError(400, "unsupported_value", "tool_choice must be 'auto', 'none', 'required', or a named function", "tool_choice");
    }
  }
  if (body.contains("text") && body["text"].is_object() && body["text"].contains("format") &&
      body["text"]["format"].is_object() && body["text"]["format"].value("type", "text") == "json_object") {
    append_system_directive("Respond ONLY with a valid JSON object and no other text.");
  }

  ReasoningFields fields = reasoning_fields_from_body(body);
  if (body.contains("reasoning") && body["reasoning"].is_object() && body["reasoning"].contains("effort") &&
      body["reasoning"]["effort"].is_string()) {
    fields.effort = body["reasoning"]["effort"].get<std::string>();
  }
  apply_reasoning(fields, req.conversation, server_default);
  req.sampling = default_sampling(req.conversation.reasoning);
  apply_sampling_overrides(body, req.sampling);

  if (body.contains("max_output_tokens") && !body["max_output_tokens"].is_null()) {
    req.max_output_tokens = parse_token_limit(body["max_output_tokens"], "max_output_tokens");
  }
  req.stream = body.value("stream", false);
  return req;
}

ResponsesEncoder::ResponsesEncoder(const Json& body, std::string model, std::string id, int64_t created)
    : model_(std::move(model)), id_(std::move(id)), created_(created) {
  echo_ = Json::object();
  for (const char* key :
       {"instructions", "tools", "tool_choice", "temperature", "top_p", "max_output_tokens", "parallel_tool_calls", "metadata"}) {
    if (body.contains(key)) echo_[key] = body[key];
  }
}

std::string ResponsesEncoder::sse(const char* type, Json data) {
  data["type"] = type;
  data["sequence_number"] = sequence_++;
  return std::string("event: ") + type + "\ndata: " + dump_json(data) + "\n\n";
}

Json ResponsesEncoder::response_object(const char* status) const {
  Json r = echo_;
  r["id"] = id_;
  r["object"] = "response";
  r["created_at"] = created_;
  r["status"] = status;
  r["model"] = model_;
  r["output"] = output_;
  r["error"] = nullptr;
  r["incomplete_details"] = nullptr;
  r["previous_response_id"] = nullptr;
  r["store"] = false;
  r["usage"] = nullptr;
  return r;
}

std::string ResponsesEncoder::open() {
  Json skeleton = response_object("in_progress");
  skeleton["output"] = Json::array();
  std::string out = sse("response.created", {{"response", skeleton}});
  out += sse("response.in_progress", {{"response", skeleton}});
  return out;
}

std::string ResponsesEncoder::close_open() {
  if (open_ == Open::None) return "";
  const int index = static_cast<int>(output_.size());
  std::string out;
  Json item;
  if (open_ == Open::Reasoning) {
    out +=
        sse("response.reasoning_text.done", {{"item_id", open_id_}, {"output_index", index}, {"content_index", 0}, {"text", open_text_}});
    item = {{"id", open_id_},
            {"type", "reasoning"},
            {"summary", Json::array()},
            {"content", Json::array({{{"type", "reasoning_text"}, {"text", open_text_}}})}};
  } else {
    const Json part = {{"type", "output_text"}, {"text", open_text_}, {"annotations", Json::array()}};
    out += sse("response.output_text.done",
               {{"item_id", open_id_}, {"output_index", index}, {"content_index", 0}, {"text", open_text_}, {"logprobs", Json::array()}});
    out += sse("response.content_part.done", {{"item_id", open_id_}, {"output_index", index}, {"content_index", 0}, {"part", part}});
    item = {{"id", open_id_}, {"type", "message"}, {"status", "completed"}, {"role", "assistant"}, {"content", Json::array({part})}};
  }
  out += sse("response.output_item.done", {{"output_index", index}, {"item", item}});
  output_.push_back(item);
  open_ = Open::None;
  open_text_.clear();
  return out;
}

std::string ResponsesEncoder::event(const StreamEvent& e) {
  using Kind = chat::OutputEvent::Kind;
  std::string out;
  if (e.kind == Kind::ToolCall) {
    out += close_open();
    const int index = static_cast<int>(output_.size());
    const std::string item_id = random_id("fc");
    const std::string args = dump_json(e.call.arguments);
    Json item = {{"id", item_id},        {"type", "function_call"}, {"status", "in_progress"},
                 {"call_id", e.call.id}, {"name", e.call.name},     {"arguments", ""}};
    out += sse("response.output_item.added", {{"output_index", index}, {"item", item}});
    out += sse("response.function_call_arguments.delta", {{"item_id", item_id}, {"output_index", index}, {"delta", args}});
    out += sse("response.function_call_arguments.done",
               {{"item_id", item_id}, {"output_index", index}, {"name", e.call.name}, {"arguments", args}});
    item["status"] = "completed";
    item["arguments"] = args;
    out += sse("response.output_item.done", {{"output_index", index}, {"item", item}});
    output_.push_back(item);
    return out;
  }

  const Open want = e.kind == Kind::Reasoning ? Open::Reasoning : Open::Message;
  if (open_ != want) {
    out += close_open();
    const int index = static_cast<int>(output_.size());
    open_ = want;
    open_id_ = random_id(want == Open::Reasoning ? "rs" : "msg");
    if (want == Open::Reasoning) {
      out += sse("response.output_item.added",
                 {{"output_index", index}, {"item", {{"id", open_id_}, {"type", "reasoning"}, {"summary", Json::array()}}}});
    } else {
      out += sse("response.output_item.added",
                 {{"output_index", index},
                  {"item",
                   {{"id", open_id_}, {"type", "message"}, {"status", "in_progress"}, {"role", "assistant"}, {"content", Json::array()}}}});
      out += sse("response.content_part.added", {{"item_id", open_id_},
                                                 {"output_index", index},
                                                 {"content_index", 0},
                                                 {"part", {{"type", "output_text"}, {"text", ""}, {"annotations", Json::array()}}}});
    }
  }
  open_text_ += e.text;
  const int index = static_cast<int>(output_.size());
  if (want == Open::Reasoning) {
    out += sse("response.reasoning_text.delta", {{"item_id", open_id_}, {"output_index", index}, {"content_index", 0}, {"delta", e.text}});
  } else {
    out += sse("response.output_text.delta",
               {{"item_id", open_id_}, {"output_index", index}, {"content_index", 0}, {"delta", e.text}, {"logprobs", Json::array()}});
  }
  return out;
}

std::string ResponsesEncoder::close(const GenerationResult& r) {
  std::string out = close_open();
  const bool incomplete = r.finish == FinishReason::Length;
  final_ = response_object(incomplete ? "incomplete" : "completed");
  final_["usage"] = usage_json(r);
  if (incomplete) final_["incomplete_details"] = {{"reason", "max_output_tokens"}};
  out += sse(incomplete ? "response.incomplete" : "response.completed", {{"response", final_}});
  return out;
}

Json ResponsesEncoder::build(const Json& body, const std::string& model, const std::string& id, int64_t created,
                             const GenerationResult& r) {
  ResponsesEncoder enc(body, model, id, created);
  using Kind = chat::OutputEvent::Kind;
  if (!r.reasoning.empty()) enc.event({Kind::Reasoning, r.reasoning, {}});
  if (!r.content.empty()) enc.event({Kind::Content, r.content, {}});
  for (const auto& call : r.tool_calls) enc.event({Kind::ToolCall, "", call});
  enc.close(r);
  return enc.final_response();
}

}  // namespace qwen38::server
