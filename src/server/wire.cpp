#include "src/server/wire.hpp"

#include <cmath>

namespace qwen38::server {

std::string content_to_text(const Json& content, const std::string& where) {
  if (content.is_null()) return "";
  if (content.is_string()) return content.get<std::string>();
  if (!content.is_array()) throw ApiError(400, "invalid_type", "content must be a string or a list of text parts", where);
  std::string out;
  for (const Json& part : content) {
    const std::string type = part.is_object() ? part.value("type", "") : "";
    if ((type == "text" || type == "input_text" || type == "output_text") && part.contains("text") && part["text"].is_string()) {
      out += part["text"].get<std::string>();
    } else {
      throw ApiError(400, "unsupported_value", "unsupported content part type '" + type + "'; only text is supported", where);
    }
  }
  return out;
}

Json parse_arguments(const Json& arguments, const std::string& where) {
  if (arguments.is_null()) return Json::object();
  if (arguments.is_object()) return arguments;
  if (!arguments.is_string()) throw ApiError(400, "invalid_type", "tool call arguments must be a JSON string", where);
  const std::string text = arguments.get<std::string>();
  if (text.find_first_not_of(" \t\r\n") == std::string::npos) return Json::object();
  Json parsed = Json::parse(text, nullptr, /*allow_exceptions=*/false);
  if (parsed.is_discarded() || !parsed.is_object()) {
    throw ApiError(400, "invalid_value", "tool call arguments must be a JSON object encoded as a string", where);
  }
  return parsed;
}

std::vector<Json> parse_tools(const Json& body, const char* key, bool flat) {
  std::vector<Json> tools;
  if (!body.contains(key) || body[key].is_null()) return tools;
  if (!body[key].is_array()) throw ApiError(400, "invalid_type", std::string(key) + " must be an array", key);
  for (size_t i = 0; i < body[key].size(); ++i) {
    const Json& t = body[key][i];
    const std::string where = std::string(key) + "[" + std::to_string(i) + "]";
    if (!t.is_object() || t.value("type", "") != "function") {
      throw ApiError(400, "unsupported_value", "only tools of type 'function' are supported", where);
    }
    if (!flat) {
      if (!t.contains("function") || !t["function"].is_object() || !t["function"].contains("name") || !t["function"]["name"].is_string()) {
        throw ApiError(400, "invalid_value", "function tool needs function.name", where);
      }
      tools.push_back(t);
      continue;
    }
    if (!t.contains("name") || !t["name"].is_string()) throw ApiError(400, "invalid_value", "function tool needs a name", where);
    Json fn = Json::object();
    fn["name"] = t["name"];
    if (t.contains("description")) fn["description"] = t["description"];
    if (t.contains("parameters")) fn["parameters"] = t["parameters"];
    tools.push_back({{"type", "function"}, {"function", std::move(fn)}});
  }
  return tools;
}

int parse_token_limit(const Json& value, const std::string& where) {
  if (!value.is_number_integer() || value.get<long long>() < 1 || value.get<long long>() > 1000000000) {
    throw ApiError(400, "invalid_value", where + " must be a positive integer", where);
  }
  return static_cast<int>(value.get<long long>());
}

void merge_leading_system_messages(std::vector<chat::Message>& messages) {
  size_t leading = 0;
  while (leading < messages.size() && messages[leading].role == chat::Role::System) ++leading;
  if (leading < 2) return;
  std::string merged;
  for (size_t i = 0; i < leading; ++i) {
    if (messages[i].content.empty()) continue;
    if (!merged.empty()) merged += "\n\n";
    merged += messages[i].content;
  }
  messages.erase(messages.begin() + 1, messages.begin() + static_cast<long>(leading));
  messages[0].content = merged;
}

}  // namespace qwen38::server
