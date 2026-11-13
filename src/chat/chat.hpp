#pragma once

#include <stdexcept>
#include <string>
#include <vector>

#include "src/tokenizer/tokenizer.hpp"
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

// A rendered prompt. Control text comes from the template and may hold added
// tokens such as <|im_end|>. Data text comes from the request (messages, tool
// calls, tool schemas) and always encodes as plain text, so a message that
// quotes "<|im_end|>" cannot end a turn in the model's view.
class Prompt {
 public:
  Prompt& operator+=(const std::string& control) {
    text_ += control;
    return *this;
  }
  void data(const std::string& text);

  // The text the Jinja template prints.
  const std::string& text() const { return text_; }
  std::vector<int> encode(const Tokenizer& tokenizer) const { return tokenizer.encode(text_, data_); }

 private:
  std::string text_;
  std::vector<ByteRange> data_;  // sorted, disjoint, not adjacent
};

// Renders the model's chat template with add_generation_prompt on. The result
// ends where the model starts writing.
Prompt render_prompt(const Conversation& conversation);

}  // namespace qwen38::chat
