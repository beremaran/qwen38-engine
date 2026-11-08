#pragma once

// Test-only loader for the fixture shape: messages with reasoning_content and
// tool_calls[].function.arguments as an object.
#include "src/chat/chat.hpp"

namespace qwen38_test {

inline qwen38::chat::Conversation conversation_from_fixture(const qwen38::chat::Json& fx) {
  using namespace qwen38::chat;
  Conversation conv;
  const std::string r = fx.at("reasoning").get<std::string>();
  conv.reasoning = r == "off" ? Reasoning::Off : r == "low" ? Reasoning::Low : r == "medium" ? Reasoning::Medium : Reasoning::XHigh;
  conv.preserve_thinking = fx.at("preserve_thinking").get<bool>();
  for (const auto& t : fx.at("tools")) conv.tools.push_back(t);
  for (const auto& m : fx.at("messages")) {
    Message msg;
    const std::string role = m.at("role").get<std::string>();
    msg.role = role == "system" ? Role::System : role == "user" ? Role::User : role == "assistant" ? Role::Assistant : Role::Tool;
    msg.content = m.at("content").get<std::string>();
    if (m.contains("reasoning_content")) msg.reasoning = m["reasoning_content"].get<std::string>();
    if (m.contains("tool_calls")) {
      for (const auto& c : m["tool_calls"]) {
        ToolCall call;
        call.id = c.at("id").get<std::string>();
        call.name = c.at("function").at("name").get<std::string>();
        call.arguments = c.at("function").at("arguments");
        msg.tool_calls.push_back(std::move(call));
      }
    }
    conv.messages.push_back(std::move(msg));
  }
  return conv;
}

}  // namespace qwen38_test
