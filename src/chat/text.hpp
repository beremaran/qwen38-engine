#pragma once

#include <string>

#include "src/chat/chat.hpp"

namespace qwen38::chat {

// Python str.strip() semantics (Unicode whitespace), which Jinja's `trim` uses.
std::string py_strip(const std::string& s);
size_t leading_space_bytes(const std::string& s);
size_t trailing_space_bytes(const std::string& s);

// Python json.dumps(x, ensure_ascii=False) output: ", " and ": " separators.
std::string py_json_dumps(const Json& value);

// Byte length of the longest prefix of `bytes` that does not end inside a
// UTF-8 sequence. Malformed bytes count as complete so a stream never stalls.
size_t complete_utf8_prefix(const std::string& bytes);

}  // namespace qwen38::chat
