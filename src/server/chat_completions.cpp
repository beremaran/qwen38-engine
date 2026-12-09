#include "src/server/chat_completions.hpp"

#include "src/server/request_options.hpp"
#include "src/server/wire.hpp"

namespace qwen38::server {

namespace {

using chat::Message;
using chat::Role;

Role parse_role(const std::string& role, const std::string& where) {
  if (role == "system" || role == "developer") return Role::System;
  if (role == "user") return Role::User;
  if (role == "assistant") return Role::Assistant;
  if (role == "tool") return Role::Tool;
  throw ApiError(400, "invalid_value", "unsupported message role '" + role + "'", where);
}

chat::ToolCall parse_tool_call(const Json& call, const std::string& where) {
  if (!call.is_object() || !call.contains("function") || !call["function"].is_object() || !call["function"].contains("name") ||
      !call["function"]["name"].is_string()) {
    throw ApiError(400, "invalid_value", "tool call needs function.name", where);
  }
  if (call.contains("type") && call["type"] != "function")
    throw ApiError(400, "invalid_value", "only function tool calls are supported", where);
  chat::ToolCall out;
  out.id = call.value("id", "");
  out.name = call["function"]["name"].get<std::string>();
  out.arguments = parse_arguments(call["function"].contains("arguments") ? call["function"]["arguments"] : Json(nullptr), where);
  return out;
}

Message parse_message(const Json& m, size_t index) {
  const std::string where = "messages[" + std::to_string(index) + "]";
  if (!m.is_object() || !m.contains("role") || !m["role"].is_string()) throw ApiError(400, "invalid_value", "message needs a role", where);
  Message out;
  out.role = parse_role(m["role"].get<std::string>(), where + ".role");
  out.content = content_to_text(m.contains("content") ? m["content"] : Json(nullptr), where + ".content");
  if (out.role == Role::Assistant) {
    for (const char* field : {"reasoning_content", "reasoning"}) {
      if (m.contains(field) && m[field].is_string() && out.reasoning.empty()) out.reasoning = m[field].get<std::string>();
    }
    if (m.contains("tool_calls") && !m["tool_calls"].is_null()) {
      if (!m["tool_calls"].is_array()) throw ApiError(400, "invalid_type", "tool_calls must be an array", where + ".tool_calls");
      for (size_t i = 0; i < m["tool_calls"].size(); ++i) {
        out.tool_calls.push_back(parse_tool_call(m["tool_calls"][i], where + ".tool_calls[" + std::to_string(i) + "]"));
      }
    }
  }
  return out;
}

Json usage_json(const GenerationResult& r) {
  return Json{{"prompt_tokens", r.prompt_tokens},
              {"completion_tokens", r.completion_tokens},
              {"total_tokens", r.prompt_tokens + r.completion_tokens},
              {"prompt_tokens_details", {{"cached_tokens", r.cached_tokens}}},
              {"completion_tokens_details", {{"reasoning_tokens", r.reasoning_tokens}}}};
}

Json tool_call_json(const chat::ToolCall& call, int index = -1) {
  Json out = {{"id", call.id}, {"type", "function"}, {"function", {{"name", call.name}, {"arguments", dump_json(call.arguments)}}}};
  if (index >= 0) out["index"] = index;
  return out;
}

}  // namespace

GenerationRequest parse_chat_completions(const Json& body, chat::Reasoning server_default) {
  if (!body.is_object()) throw ApiError(400, "invalid_type", "request body must be a JSON object");
  reject_unsupported(body);
  if (!body.contains("messages") || !body["messages"].is_array() || body["messages"].empty()) {
    throw ApiError(400, "invalid_value", "messages must be a non-empty array", "messages");
  }

  GenerationRequest req;
  for (size_t i = 0; i < body["messages"].size(); ++i) req.conversation.messages.push_back(parse_message(body["messages"][i], i));
  merge_leading_system_messages(req.conversation.messages);

  req.conversation.tools = parse_tools(body, "tools", /*flat=*/false);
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
    } else if (choice.is_object() && choice.value("type", "") == "function" && choice.contains("function") &&
               choice["function"].is_object() && choice["function"].contains("name") && choice["function"]["name"].is_string()) {
      const std::string want = choice["function"]["name"].get<std::string>();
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
  if (body.contains("response_format") && !body["response_format"].is_null()) {
    if (const auto directive = parse_response_format(body["response_format"], "response_format", /*flat=*/false)) {
      append_system_directive(*directive);
    }
  }

  apply_reasoning(reasoning_fields_from_body(body), req.conversation, server_default);
  req.sampling = default_sampling(req.conversation.reasoning);
  apply_sampling_overrides(body, req.sampling);

  for (const char* key : {"max_completion_tokens", "max_tokens"}) {
    if (!req.max_output_tokens && body.contains(key) && !body[key].is_null()) req.max_output_tokens = parse_token_limit(body[key], key);
  }
  req.stop = parse_stop(body);
  req.stream = body.value("stream", false);
  if (body.contains("stream_options") && body["stream_options"].is_object())
    req.include_usage = body["stream_options"].value("include_usage", false);
  return req;
}

Json chat_completion_response(const GenerationResult& r, const std::string& id, int64_t created, const std::string& model) {
  Json message = {{"role", "assistant"}, {"content", r.content.empty() && !r.tool_calls.empty() ? Json(nullptr) : Json(r.content)}};
  if (!r.reasoning.empty()) message["reasoning_content"] = r.reasoning;
  if (!r.tool_calls.empty()) {
    message["tool_calls"] = Json::array();
    for (const auto& call : r.tool_calls) message["tool_calls"].push_back(tool_call_json(call));
  }
  return Json{{"id", id},
              {"object", "chat.completion"},
              {"created", created},
              {"model", model},
              {"choices", Json::array({{{"index", 0}, {"message", message}, {"finish_reason", finish_name(r.finish)}}})},
              {"usage", usage_json(r)}};
}

std::string ChatStreamEncoder::chunk(Json delta, const Json& finish_reason, const Json* usage) const {
  Json choices = Json::array();
  if (!usage) choices.push_back({{"index", 0}, {"delta", std::move(delta)}, {"finish_reason", finish_reason}});
  Json body = {{"id", id_}, {"object", "chat.completion.chunk"}, {"created", created_}, {"model", model_}, {"choices", choices}};
  if (usage) body["usage"] = *usage;
  return "data: " + dump_json(body) + "\n\n";
}

std::string ChatStreamEncoder::open() {
  return chunk({{"role", "assistant"}, {"content", ""}}, nullptr);
}

std::string ChatStreamEncoder::event(const StreamEvent& e) {
  using Kind = chat::OutputEvent::Kind;
  if (e.kind == Kind::Reasoning) return chunk({{"reasoning_content", e.text}}, nullptr);
  if (e.kind == Kind::Content) return chunk({{"content", e.text}}, nullptr);
  return chunk({{"tool_calls", Json::array({tool_call_json(e.call, next_tool_index_++)})}}, nullptr);
}

std::string ChatStreamEncoder::close(const GenerationResult& r) {
  std::string out = chunk(Json::object(), finish_name(r.finish));
  if (include_usage_) {
    const Json usage = usage_json(r);
    out += chunk(Json::object(), nullptr, &usage);
  }
  return out + "data: [DONE]\n\n";
}

}  // namespace qwen38::server
