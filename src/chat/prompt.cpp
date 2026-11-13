#include <algorithm>

#include "src/chat/chat.hpp"
#include "src/chat/text.hpp"

// Mirrors model/chat_template.jinja. Keep the two in step: tests/fixtures/prompt_golden.json
// holds output of the real template for the cases below.

namespace qwen38::chat {

namespace {

constexpr const char* kXHighInstructions =
    "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider "
    "plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
constexpr const char* kLowInstructions =
    "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without "
    "unnecessary elaboration.";

// The template adds nothing for medium effort.
std::string reasoning_instructions(Reasoning r) {
  switch (r) {
    case Reasoning::XHigh:
      return kXHighInstructions;
    case Reasoning::Low:
      return kLowInstructions;
    case Reasoning::Medium:
    case Reasoning::Off:
      return "";
  }
  return "";
}

constexpr const char* kToolsHeader = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
constexpr const char* kToolsFooter =
    "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n"
    "<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\n"
    "This is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n"
    "<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must "
    "be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional "
    "reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function "
    "call available, answer the question like normal with your current knowledge and do not tell the user about function "
    "calls\n</IMPORTANT>";

bool starts_with(const std::string& s, const char* prefix) {
  return s.rfind(prefix, 0) == 0;
}
bool ends_with(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// Index of the last user message that is not a wrapped tool response.
// Throws when there is none, like the template does.
int last_query_index(const std::vector<Message>& messages) {
  for (int i = static_cast<int>(messages.size()) - 1; i >= 0; --i) {
    if (messages[i].role != Role::User) continue;
    const std::string content = py_strip(messages[i].content);
    if (!(starts_with(content, "<tool_response>") && ends_with(content, "</tool_response>"))) return i;
  }
  throw TemplateError("No user query found in messages.");
}

void render_system(const Conversation& conv, Prompt& out) {
  const std::string reasoning = reasoning_instructions(conv.reasoning);
  const bool has_system = conv.messages[0].role == Role::System;
  const std::string system_content = has_system ? py_strip(conv.messages[0].content) : "";

  if (!conv.tools.empty()) {
    out += "<|im_start|>system\n";
    if (!reasoning.empty()) out += reasoning + "\n\n";
    out += kToolsHeader;
    for (const Json& tool : conv.tools) {
      out += "\n";
      out.data(py_json_dumps(tool));
    }
    out += kToolsFooter;
    if (!system_content.empty()) {
      out += "\n\n";
      out.data(system_content);
    }
    out += "<|im_end|>\n";
  } else if (!system_content.empty()) {
    out += "<|im_start|>system\n" + (reasoning.empty() ? "" : reasoning + "\n\n");
    out.data(system_content);
    out += "<|im_end|>\n";
  } else if (!reasoning.empty()) {
    out += "<|im_start|>system\n" + reasoning + "<|im_end|>\n";
  }
}

void render_assistant(const Message& m, bool with_thinking, Prompt& out) {
  const std::string content = py_strip(m.content);
  out += "<|im_start|>assistant\n";
  if (with_thinking) {
    out += "<think>\n";
    out.data(py_strip(m.reasoning));
    out += "\n</think>\n\n";
  }
  out.data(content);
  bool first = true;
  for (const ToolCall& call : m.tool_calls) {
    if (first) {
      out += content.empty() ? "<tool_call>\n<function=" : "\n\n<tool_call>\n<function=";
    } else {
      out += "\n<tool_call>\n<function=";
    }
    first = false;
    out.data(call.name);
    out += ">\n";
    for (const auto& [name, value] : call.arguments.items()) {
      out += "<parameter=";
      out.data(name);
      out += ">\n";
      out.data(value.is_string() ? value.get<std::string>() : py_json_dumps(value));
      out += "\n</parameter>\n";
    }
    out += "</function>\n</tool_call>";
  }
  out += "<|im_end|>\n";
}

}  // namespace

void Prompt::data(const std::string& text) {
  if (text.empty()) return;
  if (!data_.empty() && data_.back().end == text_.size()) {
    data_.back().end += text.size();
  } else {
    data_.push_back({text_.size(), text_.size() + text.size()});
  }
  text_ += text;
}

Prompt render_prompt(const Conversation& conv) {
  if (conv.messages.empty()) throw TemplateError("No messages provided.");
  const int query_index = last_query_index(conv.messages);

  Prompt out;
  render_system(conv, out);

  const auto& messages = conv.messages;
  for (size_t i = 0; i < messages.size(); ++i) {
    const Message& m = messages[i];
    switch (m.role) {
      case Role::System:
        if (i != 0) throw TemplateError("System message must be at the beginning.");
        break;
      case Role::User:
        out += "<|im_start|>user\n";
        out.data(py_strip(m.content));
        out += "<|im_end|>\n";
        break;
      case Role::Assistant:
        render_assistant(m, conv.preserve_thinking || static_cast<int>(i) > query_index, out);
        break;
      case Role::Tool: {
        if (i > 0 && messages[i - 1].role != Role::Tool) out += "<|im_start|>user";
        out += "\n<tool_response>\n";
        out.data(py_strip(m.content));
        out += "\n</tool_response>";
        const bool last = i + 1 == messages.size();
        if (last || messages[i + 1].role != Role::Tool) out += "<|im_end|>\n";
        break;
      }
    }
  }

  out += "<|im_start|>assistant\n";
  out += conv.reasoning == Reasoning::Off ? "<think>\n\n</think>\n\n" : "<think>\n";
  return out;
}

}  // namespace qwen38::chat
