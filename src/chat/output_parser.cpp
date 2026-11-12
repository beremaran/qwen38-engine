#include "src/chat/output_parser.hpp"

#include <algorithm>
#include <cctype>
#include <string_view>

#include "src/chat/text.hpp"

namespace qwen38::chat {

ToolSchemas::ToolSchemas(const std::vector<Json>& tools) {
  for (const Json& tool : tools) {
    const Json* fn = tool.contains("function") ? &tool["function"] : &tool;
    if (!fn->is_object() || !fn->contains("name") || !(*fn)["name"].is_string()) continue;
    Json props = Json::object();
    if (fn->contains("parameters") && (*fn)["parameters"].is_object() && (*fn)["parameters"].contains("properties") &&
        (*fn)["parameters"]["properties"].is_object()) {
      props = (*fn)["parameters"]["properties"];
    }
    properties_[(*fn)["name"].get<std::string>()] = std::move(props);
  }
}

std::vector<std::string> ToolSchemas::parameter_types(const std::string& tool, const std::string& parameter) const {
  const auto t = properties_.find(tool);
  if (t == properties_.end() || !t->second.contains(parameter)) return {};
  const Json& schema = t->second[parameter];
  if (!schema.is_object() || !schema.contains("type")) return {};
  const Json& type = schema["type"];
  if (type.is_string()) return {type.get<std::string>()};
  std::vector<std::string> types;
  if (type.is_array()) {
    for (const Json& item : type) {
      if (item.is_string()) types.push_back(item.get<std::string>());
    }
  }
  return types;
}

namespace {

bool equals_ignore_case(const std::string& text, const char* word) {
  const std::string_view w(word);
  if (text.size() != w.size()) return false;
  for (size_t i = 0; i < w.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(text[i])) != w[i]) return false;
  }
  return true;
}

bool matches_type(const Json& value, const std::string& type) {
  if (type == "boolean") return value.is_boolean();
  if (type == "null") return value.is_null();
  if (type == "integer") return value.is_number_integer();
  if (type == "number") return value.is_number();
  if (type == "object") return value.is_object();
  if (type == "array") return value.is_array();
  return true;  // "string" is handled by the caller; an unknown type name accepts any JSON
}

// Qwen writes strings raw and everything else as JSON. Only the schema can tell
// the two apart for values like 42 or true. The model may also write the Python
// spellings True, False and None, in any case. A value that fits no type of a
// non-string schema is an error: nullopt, never a string.
std::optional<Json> convert_value(const std::string& raw, const std::vector<std::string>& types) {
  const auto allows = [&](const char* type) { return std::find(types.begin(), types.end(), type) != types.end(); };
  if (raw == "null" && allows("null")) return nullptr;  // JSON null wins even when a string is allowed
  if (types.empty() || allows("string")) return raw;
  Json parsed;
  if (allows("boolean") && equals_ignore_case(raw, "true")) {
    parsed = true;
  } else if (allows("boolean") && equals_ignore_case(raw, "false")) {
    parsed = false;
  } else if (allows("null") && (equals_ignore_case(raw, "null") || equals_ignore_case(raw, "none"))) {
    parsed = nullptr;
  } else {
    parsed = Json::parse(raw, nullptr, /*allow_exceptions=*/false);
    if (parsed.is_discarded()) return std::nullopt;
  }
  const bool fits = std::any_of(types.begin(), types.end(), [&](const std::string& t) { return matches_type(parsed, t); });
  if (!fits) return std::nullopt;
  return parsed;
}

size_t skip_space(const std::string& text, size_t pos) {
  while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos])) != 0) ++pos;
  return pos;
}

}  // namespace

std::optional<ParsedToolCall> parse_tool_call_body(const std::string& body, const ToolSchemas& schemas) {
  static const std::string kFunction = "<function=";
  static const std::string kParameter = "<parameter=";
  static const std::string kParameterEnd = "</parameter>";
  static const std::string kFunctionEnd = "</function>";

  const size_t fn = body.find(kFunction);
  if (fn == std::string::npos) return std::nullopt;
  const size_t name_end = body.find('>', fn + kFunction.size());
  if (name_end == std::string::npos) return std::nullopt;

  ParsedToolCall call;
  call.name = body.substr(fn + kFunction.size(), name_end - fn - kFunction.size());
  if (call.name.empty()) return std::nullopt;

  size_t pos = skip_space(body, name_end + 1);
  while (body.compare(pos, kParameter.size(), kParameter) == 0) {
    const size_t key_end = body.find('>', pos + kParameter.size());
    if (key_end == std::string::npos) return std::nullopt;
    const std::string key = body.substr(pos + kParameter.size(), key_end - pos - kParameter.size());

    // An end tag counts only when blanks and then the next <parameter= or </function> follow it.
    // Any other </parameter> is part of the value. See "Tool-call parsing" in docs/server.md.
    size_t value_end = key_end;
    size_t next = std::string::npos;
    do {
      value_end = body.find(kParameterEnd, value_end + 1);
      if (value_end == std::string::npos) return std::nullopt;
      next = skip_space(body, value_end + kParameterEnd.size());
    } while (body.compare(next, kParameter.size(), kParameter) != 0 && body.compare(next, kFunctionEnd.size(), kFunctionEnd) != 0);

    std::string value = body.substr(key_end + 1, value_end - key_end - 1);
    if (!value.empty() && value.front() == '\n') value.erase(0, 1);
    if (!value.empty() && value.back() == '\n') value.pop_back();

    std::optional<Json> converted = convert_value(value, schemas.parameter_types(call.name, key));
    if (!converted) return std::nullopt;
    call.arguments[key] = std::move(*converted);
    pos = next;
  }
  if (body.compare(pos, kFunctionEnd.size(), kFunctionEnd) != 0) return std::nullopt;
  return call;
}

std::string OutputParser::TrimmedText::push(std::string text) {
  if (!started) {
    text.erase(0, leading_space_bytes(text));
    if (text.empty()) return "";
    started = true;
  }
  held += text;
  const size_t trailing = trailing_space_bytes(held);
  std::string emit = held.substr(0, held.size() - trailing);
  held = held.substr(held.size() - trailing);
  return emit;
}

OutputParser::OutputParser(const Tokenizer& tokenizer, Reasoning reasoning, const std::vector<Json>& tools)
    : tokenizer_(tokenizer),
      schemas_(tools),
      think_end_(tokenizer.added_token_id("</think>")),
      tool_start_(tokenizer.added_token_id("<tool_call>")),
      tool_end_(tokenizer.added_token_id("</tool_call>")),
      section_(reasoning == Reasoning::Off ? Section::Content : Section::Reasoning) {}

void OutputParser::consume_text(std::string text, std::vector<OutputEvent>& out) {
  if (text.empty()) return;
  if (section_ == Section::ToolCall) {
    tool_body_ += text;
    return;
  }
  const bool reasoning = section_ == Section::Reasoning;
  std::string delta = (reasoning ? reasoning_text_ : content_text_).push(std::move(text));
  if (delta.empty()) return;
  OutputEvent ev;
  ev.kind = reasoning ? OutputEvent::Kind::Reasoning : OutputEvent::Kind::Content;
  ev.text = std::move(delta);
  out.push_back(std::move(ev));
}

void OutputParser::flush_pending_bytes(std::vector<OutputEvent>& out) {
  std::string bytes = std::move(pending_bytes_);
  pending_bytes_.clear();
  consume_text(std::move(bytes), out);
}

void OutputParser::feed(int token, std::vector<OutputEvent>& out) {
  if (section_ == Section::Reasoning) ++reasoning_tokens_;

  if (token == think_end_ && section_ == Section::Reasoning) {
    flush_pending_bytes(out);
    reasoning_text_.held.clear();
    section_ = Section::Content;
    return;
  }
  if (token == tool_start_ && section_ != Section::ToolCall) {
    flush_pending_bytes(out);
    (section_ == Section::Reasoning ? reasoning_text_ : content_text_).held.clear();
    section_ = Section::ToolCall;
    tool_body_.clear();
    return;
  }
  if (token == tool_end_ && section_ == Section::ToolCall) {
    flush_pending_bytes(out);
    if (auto call = parse_tool_call_body(tool_body_, schemas_)) {
      OutputEvent ev;
      ev.kind = OutputEvent::Kind::ToolCall;
      ev.call = std::move(*call);
      out.push_back(std::move(ev));
    } else {
      section_ = Section::Content;
      consume_text("<tool_call>" + tool_body_ + "</tool_call>", out);
    }
    section_ = Section::Content;
    content_text_.restart();
    tool_body_.clear();
    return;
  }

  pending_bytes_ += tokenizer_.token_bytes(token);
  const size_t keep = complete_utf8_prefix(pending_bytes_);
  std::string ready = pending_bytes_.substr(0, keep);
  pending_bytes_.erase(0, keep);
  consume_text(std::move(ready), out);
}

void OutputParser::finish(std::vector<OutputEvent>& out) {
  flush_pending_bytes(out);
  if (section_ == Section::ToolCall) {
    // The call never closed. Show the text instead of losing it.
    section_ = Section::Content;
    content_text_.restart();
    consume_text("<tool_call>" + tool_body_, out);
    tool_body_.clear();
  }
  reasoning_text_.held.clear();
  content_text_.held.clear();
}

}  // namespace qwen38::chat
