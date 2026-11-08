#include "src/chat/text.hpp"

#include <cstdint>
#include <cstdio>

namespace qwen38::chat {

namespace {

bool is_py_space(uint32_t cp) {
  return (cp >= 0x09 && cp <= 0x0D) || (cp >= 0x1C && cp <= 0x20) || cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
         (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

// Decodes the code point starting at `pos`; returns its byte length (1 for malformed input).
size_t decode_at(const std::string& s, size_t pos, uint32_t& cp) {
  const auto b0 = static_cast<uint8_t>(s[pos]);
  size_t len = b0 < 0x80 ? 1 : (b0 >> 5) == 0x6 ? 2 : (b0 >> 4) == 0xE ? 3 : (b0 >> 3) == 0x1E ? 4 : 1;
  if (len == 1 || pos + len > s.size()) {
    cp = b0;
    return 1;
  }
  cp = b0 & (0xFF >> (len + 1));
  for (size_t i = 1; i < len; ++i) {
    const auto b = static_cast<uint8_t>(s[pos + i]);
    if ((b & 0xC0) != 0x80) {
      cp = b0;
      return 1;
    }
    cp = (cp << 6) | (b & 0x3F);
  }
  return len;
}

void dump_string(const std::string& s, std::string& out) {
  out.push_back('"');
  for (const char ch : s) {
    const auto c = static_cast<uint8_t>(ch);
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(ch);
        }
    }
  }
  out.push_back('"');
}

void dump(const Json& v, std::string& out) {
  if (v.is_object()) {
    out.push_back('{');
    bool first = true;
    for (const auto& [key, value] : v.items()) {
      if (!first) out += ", ";
      first = false;
      dump_string(key, out);
      out += ": ";
      dump(value, out);
    }
    out.push_back('}');
  } else if (v.is_array()) {
    out.push_back('[');
    bool first = true;
    for (const auto& item : v) {
      if (!first) out += ", ";
      first = false;
      dump(item, out);
    }
    out.push_back(']');
  } else if (v.is_string()) {
    dump_string(v.get<std::string>(), out);
  } else {
    out += v.dump();
  }
}

}  // namespace

size_t leading_space_bytes(const std::string& s) {
  size_t pos = 0;
  while (pos < s.size()) {
    uint32_t cp;
    const size_t len = decode_at(s, pos, cp);
    if (!is_py_space(cp)) break;
    pos += len;
  }
  return pos;
}

size_t trailing_space_bytes(const std::string& s) {
  size_t end = s.size();
  while (end > 0) {
    size_t start = end - 1;
    while (start > 0 && end - start < 4 && (static_cast<uint8_t>(s[start]) & 0xC0) == 0x80) --start;
    uint32_t cp;
    if (decode_at(s, start, cp) != end - start || !is_py_space(cp)) break;
    end = start;
  }
  return s.size() - end;
}

std::string py_strip(const std::string& s) {
  const size_t lead = leading_space_bytes(s);
  if (lead == s.size()) return "";
  const std::string rest = s.substr(lead);
  return rest.substr(0, rest.size() - trailing_space_bytes(rest));
}

std::string py_json_dumps(const Json& value) {
  std::string out;
  dump(value, out);
  return out;
}

size_t complete_utf8_prefix(const std::string& bytes) {
  const size_t n = bytes.size();
  for (size_t back = 1; back <= 3 && back <= n; ++back) {
    const auto b = static_cast<uint8_t>(bytes[n - back]);
    if ((b & 0xC0) == 0x80) continue;  // continuation byte, keep looking for its lead
    const size_t need = b >= 0xF0 && b < 0xF8 ? 4 : b >= 0xE0 ? 3 : b >= 0xC0 ? 2 : 1;
    return need > back && b >= 0xC0 ? n - back : n;
  }
  return n;
}

}  // namespace qwen38::chat
