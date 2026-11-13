#include "src/tokenizer/tokenizer.hpp"

#include <unicode/normalizer2.h>
#include <unicode/unistr.h>

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <queue>
#include <stdexcept>
#include <unordered_map>

#include "third_party/nlohmann/json.hpp"

namespace qwen38 {

namespace {

using json = nlohmann::json;

struct PcreCodeDeleter {
  void operator()(pcre2_code* p) const { pcre2_code_free(p); }
};
struct PcreMatchDataDeleter {
  void operator()(pcre2_match_data* p) const { pcre2_match_data_free(p); }
};
struct PcreJitStackDeleter {
  void operator()(pcre2_jit_stack* p) const { pcre2_jit_stack_free(p); }
};
struct PcreMatchContextDeleter {
  void operator()(pcre2_match_context* p) const { pcre2_match_context_free(p); }
};

void append_utf8(std::string& out, uint32_t cp) {
  if (cp < 0x80) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

// Reads one code point from well-formed UTF-8 and advances `pos`.
uint32_t next_code_point(const std::string& s, size_t& pos) {
  const auto b0 = static_cast<uint8_t>(s[pos]);
  size_t len = b0 < 0x80 ? 1 : b0 < 0xE0 ? 2 : b0 < 0xF0 ? 3 : 4;
  uint32_t cp = len == 1 ? b0 : b0 & (0xFF >> (len + 1));
  for (size_t i = 1; i < len && pos + i < s.size(); ++i) {
    cp = (cp << 6) | (static_cast<uint8_t>(s[pos + i]) & 0x3F);
  }
  pos += len;
  return cp;
}

// GPT-2 byte <-> printable code point table used by byte-level BPE.
std::array<uint32_t, 256> byte_to_code_point() {
  std::array<uint32_t, 256> table{};
  std::array<bool, 256> printable{};
  auto mark = [&](int lo, int hi) {
    for (int b = lo; b <= hi; ++b) printable[b] = true;
  };
  mark('!', '~');
  mark(0xA1, 0xAC);
  mark(0xAE, 0xFF);
  uint32_t extra = 0;
  for (int b = 0; b < 256; ++b) {
    table[b] = printable[b] ? static_cast<uint32_t>(b) : 256 + extra++;
  }
  return table;
}

struct MergeInfo {
  int rank;
  int merged_id;
};

uint64_t pair_key(int left, int right) {
  return (static_cast<uint64_t>(static_cast<uint32_t>(left)) << 32) | static_cast<uint32_t>(right);
}

struct AddedToken {
  std::string content;
  int id;
};

}  // namespace

struct Tokenizer::Impl {
  std::unordered_map<std::string, int> vocab;
  std::vector<std::string> id_to_bytes;
  std::array<int, 256> byte_symbol{};
  std::unordered_map<uint64_t, MergeInfo> merges;
  std::array<std::vector<AddedToken>, 256> added_by_first_byte;
  std::unordered_map<std::string, int> added_ids;

  std::unique_ptr<pcre2_code, PcreCodeDeleter> pre_tokenizer;
  std::unique_ptr<pcre2_match_data, PcreMatchDataDeleter> match_data;
  std::unique_ptr<pcre2_jit_stack, PcreJitStackDeleter> jit_stack;
  std::unique_ptr<pcre2_match_context, PcreMatchContextDeleter> match_context;

  void split_pieces(const std::string& text, std::vector<std::string>& pieces) const;
  void bpe(const std::string& piece, std::vector<int>& out) const;
  void encode_plain(const std::string& text, std::vector<int>& out) const;
};

namespace {

std::string nfc(const std::string& text) {
  const bool ascii = std::all_of(text.begin(), text.end(), [](char c) { return static_cast<uint8_t>(c) < 0x80; });
  if (ascii) return text;
  UErrorCode status = U_ZERO_ERROR;
  const icu::Normalizer2* normalizer = icu::Normalizer2::getNFCInstance(status);
  if (U_FAILURE(status)) throw std::runtime_error("ICU NFC normalizer unavailable");
  icu::UnicodeString normalized;
  normalizer->normalize(icu::UnicodeString::fromUTF8(text), normalized, status);
  if (U_FAILURE(status)) throw std::runtime_error("ICU NFC normalization failed");
  std::string out;
  normalized.toUTF8String(out);
  return out;
}

}  // namespace

void Tokenizer::Impl::split_pieces(const std::string& text, std::vector<std::string>& pieces) const {
  size_t cursor = 0;
  size_t gap_start = 0;
  while (cursor < text.size()) {
    const int rc = pcre2_jit_match(pre_tokenizer.get(), reinterpret_cast<PCRE2_SPTR>(text.data()), text.size(), cursor, PCRE2_NO_UTF_CHECK,
                                   match_data.get(), match_context.get());
    if (rc == PCRE2_ERROR_NOMATCH) break;
    if (rc < 0) throw std::runtime_error("pre-tokenizer regex failed with PCRE2 error " + std::to_string(rc));
    const PCRE2_SIZE* ov = pcre2_get_ovector_pointer(match_data.get());
    const size_t start = ov[0];
    const size_t end = ov[1];
    if (end == start) {
      size_t skip = start;
      next_code_point(text, skip);
      cursor = skip;
      continue;
    }
    if (start > gap_start) pieces.emplace_back(text, gap_start, start - gap_start);
    pieces.emplace_back(text, start, end - start);
    cursor = gap_start = end;
  }
  if (gap_start < text.size()) pieces.emplace_back(text, gap_start, text.size() - gap_start);
}

void Tokenizer::Impl::bpe(const std::string& piece, std::vector<int>& out) const {
  const size_t n = piece.size();
  std::vector<int> id(n);
  std::vector<int> prev(n), next(n);
  std::vector<bool> alive(n, true);
  for (size_t i = 0; i < n; ++i) {
    id[i] = byte_symbol[static_cast<uint8_t>(piece[i])];
    prev[i] = static_cast<int>(i) - 1;
    next[i] = i + 1 < n ? static_cast<int>(i + 1) : -1;
  }

  struct Candidate {
    int rank;
    int left;
    int left_id;
    int right_id;
    bool operator>(const Candidate& o) const { return rank != o.rank ? rank > o.rank : left > o.left; }
  };
  std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> heap;
  auto push_pair = [&](int left) {
    const int right = next[left];
    if (right < 0) return;
    auto it = merges.find(pair_key(id[left], id[right]));
    if (it != merges.end()) heap.push({it->second.rank, left, id[left], id[right]});
  };
  for (size_t i = 0; i + 1 < n; ++i) push_pair(static_cast<int>(i));

  while (!heap.empty()) {
    const Candidate top = heap.top();
    heap.pop();
    const int left = top.left;
    if (!alive[left]) continue;
    const int right = next[left];
    if (right < 0 || id[left] != top.left_id || id[right] != top.right_id) continue;
    id[left] = merges.at(pair_key(top.left_id, top.right_id)).merged_id;
    alive[right] = false;
    next[left] = next[right];
    if (next[right] >= 0) prev[next[right]] = left;
    if (prev[left] >= 0) push_pair(prev[left]);
    push_pair(left);
  }
  for (int i = 0; i >= 0 && i < static_cast<int>(n); i = next[i]) out.push_back(id[i]);
}

void Tokenizer::Impl::encode_plain(const std::string& text, std::vector<int>& out) const {
  if (text.empty()) return;
  std::vector<std::string> pieces;
  split_pieces(nfc(text), pieces);
  for (const std::string& piece : pieces) bpe(piece, out);
}

Tokenizer::Tokenizer(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Tokenizer::~Tokenizer() = default;

std::unique_ptr<Tokenizer> Tokenizer::load(const std::string& path) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("cannot open tokenizer file: " + path);
  json doc;
  try {
    doc = json::parse(file);
  } catch (const json::exception& e) {
    throw std::runtime_error("malformed tokenizer file " + path + ": " + e.what());
  }

  auto impl = std::make_unique<Impl>();
  try {
    const std::array<uint32_t, 256> byte_cp = byte_to_code_point();
    std::unordered_map<uint32_t, uint8_t> cp_to_byte;
    std::array<std::string, 256> byte_str;
    for (int b = 0; b < 256; ++b) {
      cp_to_byte[byte_cp[b]] = static_cast<uint8_t>(b);
      append_utf8(byte_str[b], byte_cp[b]);
    }

    int max_id = 0;
    for (const auto& [token, value] : doc.at("model").at("vocab").items()) {
      const int tid = value.get<int>();
      impl->vocab.emplace(token, tid);
      max_id = std::max(max_id, tid);
    }
    for (const auto& added : doc.at("added_tokens")) max_id = std::max(max_id, added.at("id").get<int>());
    impl->id_to_bytes.assign(static_cast<size_t>(max_id) + 1, std::string());

    for (const auto& [token, tid] : impl->vocab) {
      std::string bytes;
      for (size_t pos = 0; pos < token.size();) bytes.push_back(static_cast<char>(cp_to_byte.at(next_code_point(token, pos))));
      impl->id_to_bytes[tid] = std::move(bytes);
    }
    for (int b = 0; b < 256; ++b) impl->byte_symbol[b] = impl->vocab.at(byte_str[b]);

    int rank = 0;
    for (const auto& merge : doc.at("model").at("merges")) {
      const std::string line = merge.get<std::string>();
      const size_t space = line.find(' ');
      if (space == std::string::npos) throw std::runtime_error("merge without separator: " + line);
      const std::string left = line.substr(0, space);
      const std::string right = line.substr(space + 1);
      const auto l = impl->vocab.find(left);
      const auto r = impl->vocab.find(right);
      const auto m = impl->vocab.find(left + right);
      if (l == impl->vocab.end() || r == impl->vocab.end() || m == impl->vocab.end()) {
        throw std::runtime_error("merge refers to a token outside the vocab: " + line);
      }
      impl->merges.emplace(pair_key(l->second, r->second), MergeInfo{rank++, m->second});
    }

    for (const auto& added : doc.at("added_tokens")) {
      AddedToken token{added.at("content").get<std::string>(), added.at("id").get<int>()};
      if (token.content.empty()) throw std::runtime_error("empty added token");
      impl->id_to_bytes[token.id] = token.content;
      impl->added_ids.emplace(token.content, token.id);
      impl->added_by_first_byte[static_cast<uint8_t>(token.content[0])].push_back(std::move(token));
    }
    for (auto& bucket : impl->added_by_first_byte) {
      std::sort(bucket.begin(), bucket.end(), [](const AddedToken& a, const AddedToken& b) { return a.content.size() > b.content.size(); });
    }

    const std::string pattern = doc.at("pre_tokenizer").at("pretokenizers").at(0).at("pattern").at("Regex").get<std::string>();
    int error_code = 0;
    PCRE2_SIZE error_offset = 0;
    impl->pre_tokenizer.reset(pcre2_compile(reinterpret_cast<PCRE2_SPTR>(pattern.data()), pattern.size(), PCRE2_UTF | PCRE2_UCP,
                                            &error_code, &error_offset, nullptr));
    if (!impl->pre_tokenizer)
      throw std::runtime_error("pre-tokenizer regex does not compile (PCRE2 error " + std::to_string(error_code) + ")");
    if (pcre2_jit_compile(impl->pre_tokenizer.get(), PCRE2_JIT_COMPLETE) != 0) throw std::runtime_error("PCRE2 JIT unavailable");
    impl->match_data.reset(pcre2_match_data_create_from_pattern(impl->pre_tokenizer.get(), nullptr));
    impl->match_context.reset(pcre2_match_context_create(nullptr));
    impl->jit_stack.reset(pcre2_jit_stack_create(64 * 1024, 64 * 1024 * 1024, nullptr));
    pcre2_jit_stack_assign(impl->match_context.get(), nullptr, impl->jit_stack.get());
  } catch (const json::exception& e) {
    throw std::runtime_error("tokenizer file " + path + " lacks an expected field: " + e.what());
  } catch (const std::out_of_range& e) {
    throw std::runtime_error("tokenizer file " + path + " is inconsistent: " + e.what());
  }
  return std::unique_ptr<Tokenizer>(new Tokenizer(std::move(impl)));
}

std::vector<int> Tokenizer::encode(const std::string& text, const std::vector<ByteRange>& plain) const {
  std::vector<int> out;
  size_t plain_start = 0;
  size_t i = 0;
  auto next_plain = plain.begin();
  while (i < text.size()) {
    while (next_plain != plain.end() && next_plain->end <= i) ++next_plain;
    if (next_plain != plain.end() && next_plain->begin <= i) {
      i = next_plain->end;  // inside data text: no added token starts here
      continue;
    }
    const size_t room = next_plain == plain.end() ? text.size() - i : next_plain->begin - i;
    const AddedToken* hit = nullptr;
    for (const AddedToken& candidate : impl_->added_by_first_byte[static_cast<uint8_t>(text[i])]) {
      if (candidate.content.size() <= room && text.compare(i, candidate.content.size(), candidate.content) == 0) {
        hit = &candidate;
        break;
      }
    }
    if (!hit) {
      ++i;
      continue;
    }
    impl_->encode_plain(text.substr(plain_start, i - plain_start), out);
    out.push_back(hit->id);
    i += hit->content.size();
    plain_start = i;
  }
  impl_->encode_plain(text.substr(plain_start), out);
  return out;
}

const std::string& Tokenizer::token_bytes(int id) const {
  static const std::string kEmpty;
  if (id < 0 || static_cast<size_t>(id) >= impl_->id_to_bytes.size()) return kEmpty;
  return impl_->id_to_bytes[id];
}

int Tokenizer::added_token_id(const std::string& content) const {
  const auto it = impl_->added_ids.find(content);
  if (it == impl_->added_ids.end()) throw std::runtime_error("tokenizer has no added token " + content);
  return it->second;
}

}  // namespace qwen38
