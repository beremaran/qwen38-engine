#pragma once

// Parsing helpers both wire formats share.

#include "src/server/api.hpp"

namespace qwen38::server {

// Message content as plain text. Accepts null, a string, or a list of text parts.
// Images and other part types are rejected.
std::string content_to_text(const Json& content, const std::string& where);

// Tool-call arguments as an object. Accepts a JSON string, an object, or null.
Json parse_arguments(const Json& arguments, const std::string& where);

// Reads body[key] as a list of function tools in chat shape. When `flat` is
// true each tool is the Responses shape {type,name,description,parameters}.
std::vector<Json> parse_tools(const Json& body, const char* key, bool flat);

// A positive integer token limit.
int parse_token_limit(const Json& value, const std::string& where);

// The template accepts one system message, first. Several leading ones merge.
void merge_leading_system_messages(std::vector<chat::Message>& messages);

}  // namespace qwen38::server
