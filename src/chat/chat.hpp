#pragma once

#include <stdexcept>
#include <string>
#include <vector>

#include "third_party/nlohmann/json.hpp"

namespace qwen38::chat {

// ordered_json keeps object keys in insertion order, which the prompt needs:
// tool schemas are printed exactly as the client sent them.
using Json = nlohmann::ordered_json;

enum class Role { System, User, Assistant, Tool };

struct ToolCall {
  std::string id;
  std::string name;
  Json arguments = Json::object();  // always an object
};

struct Message {
  Role role = Role::User;
  std::string content;
  std::string reasoning;             // assistant only
  std::vector<ToolCall> tool_calls;  // assistant only
};

// The four legal reasoning settings. "Thinking off with an effort" cannot be stated.
enum class Reasoning { Off, Low, Medium, XHigh };

struct Conversation {
  std::vector<Message> messages;
  std::vector<Json> tools;  // OpenAI shape: {"type":"function","function":{...}}
  Reasoning reasoning = Reasoning::XHigh;
  // When false, thinking blocks of turns before the last user query are dropped.
  bool preserve_thinking = true;
};

// The conversation breaks a rule of the model's chat template.
class TemplateError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// Renders the model's chat template with add_generation_prompt on. The result
// ends where the model starts writing.
std::string render_prompt(const Conversation& conversation);

}  // namespace qwen38::chat
