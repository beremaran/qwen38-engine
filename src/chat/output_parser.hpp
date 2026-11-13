#pragma once

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "src/chat/chat.hpp"
#include "src/tokenizer/tokenizer.hpp"

namespace qwen38::chat {

struct ParsedToolCall {
  std::string name;
  Json arguments = Json::object();
};

struct OutputEvent {
  enum class Kind { Reasoning, Content, ToolCall };
  Kind kind = Kind::Content;
  std::string text;     // Reasoning and Content: a text delta
  ParsedToolCall call;  // ToolCall: a finished call
};

// Parameter types per tool, used to decide which argument values are JSON.
class ToolSchemas {
 public:
  explicit ToolSchemas(const std::vector<Json>& tools);
  // Types a parameter may take; empty when the schema does not say.
  std::vector<std::string> parameter_types(const std::string& tool, const std::string& parameter) const;

 private:
  std::unordered_map<std::string, Json> properties_;
};

// Parses the body between <tool_call> and </tool_call>:
//   <function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n...</function>
// Returns nullopt when the body is malformed.
std::optional<ParsedToolCall> parse_tool_call_body(const std::string& body, const ToolSchemas& schemas);

// Turns generated token ids into reasoning text, content text and tool calls.
// The generation prompt already holds "<think>\n" (or a closed empty think block
// when reasoning is Off), so parsing starts inside the reasoning section unless
// reasoning is Off.
class OutputParser {
 public:
  OutputParser(const Tokenizer& tokenizer, Reasoning reasoning, const std::vector<Json>& tools);

  void feed(int token, std::vector<OutputEvent>& out);
  // Call once after the last token.
  void finish(std::vector<OutputEvent>& out);

  int reasoning_tokens() const { return reasoning_tokens_; }
  // Between <tool_call> and </tool_call>.
  bool in_tool_call() const { return section_ == Section::ToolCall; }

 private:
  enum class Section { Reasoning, Content, ToolCall };

  // Drops leading whitespace and holds trailing whitespace until text follows,
  // so the joined deltas equal the stripped text.
  struct TrimmedText {
    bool started = false;
    std::string held;
    std::string push(std::string text);
    void restart() {
      started = false;
      held.clear();
    }
  };

  void consume_text(std::string text, std::vector<OutputEvent>& out);
  void flush_pending_bytes(std::vector<OutputEvent>& out);

  const Tokenizer& tokenizer_;
  ToolSchemas schemas_;
  int think_end_;
  int tool_start_;
  int tool_end_;

  Section section_;
  TrimmedText reasoning_text_;
  TrimmedText content_text_;
  std::string tool_body_;
  std::string pending_bytes_;
  int reasoning_tokens_ = 0;
};

}  // namespace qwen38::chat
