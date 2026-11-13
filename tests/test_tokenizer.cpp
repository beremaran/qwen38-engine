#include <algorithm>
#include <cstdio>
#include <fstream>

#include "src/tokenizer/tokenizer.hpp"
#include "tests/check.hpp"
#include "third_party/nlohmann/json.hpp"

using qwen38::Tokenizer;

namespace {

bool is_ascii(const std::string& s) {
  for (char c : s) {
    if (static_cast<unsigned char>(c) >= 0x80) return false;
  }
  return true;
}

std::string first_difference(const std::vector<int>& got, const std::vector<int>& want) {
  size_t i = 0;
  while (i < got.size() && i < want.size() && got[i] == want[i]) ++i;
  return "first difference at index " + std::to_string(i) + " (got " + std::to_string(got.size()) + " ids, want " +
         std::to_string(want.size()) + ")";
}

}  // namespace

int main() {
  const char* kTokenizerPath = "model/tokenizer.json";
  if (!std::ifstream(kTokenizerPath)) {
    std::fprintf(stderr, "skip: %s not found\n", kTokenizerPath);
    return 77;
  }
  const auto tok = Tokenizer::load(kTokenizerPath);

  std::ifstream golden_file("tests/fixtures/tokenizer_golden.json");
  const auto golden = nlohmann::json::parse(golden_file);
  CHECK(golden.size() > 300);
  for (size_t i = 0; i < golden.size(); ++i) {
    const std::string text = golden[i].at("text").get<std::string>();
    const std::vector<int> want = golden[i].at("ids").get<std::vector<int>>();
    const std::vector<int> got = tok->encode(text);
    CHECK_MSG(got == want, "golden case " << i << ": " << first_difference(got, want));

    if (is_ascii(text)) {
      std::string joined;
      for (int id : got) joined += tok->token_bytes(id);
      CHECK_MSG(joined == text, "ascii round trip failed for golden case " << i);
    }
  }

  CHECK(tok->added_token_id("<think>") == 248068);
  CHECK(tok->added_token_id("<|im_end|>") == 248046);
  CHECK_THROWS(tok->added_token_id("<not-a-token>"));

  // Plain ranges: an added token is matched only where it overlaps none of them.
  {
    const std::string text = "a<|im_end|>b<|im_end|>";
    auto bytes = [&](const std::vector<int>& ids) {
      std::string s;
      for (int id : ids) s += tok->token_bytes(id);
      return s;
    };
    auto count = [](const std::vector<int>& ids) { return std::count(ids.begin(), ids.end(), 248046); };
    CHECK(count(tok->encode(text)) == 2);
    const auto inside = tok->encode(text, {{1, 11}});
    CHECK(count(inside) == 1 && inside.back() == 248046 && bytes(inside) == text);
    CHECK(count(tok->encode(text, {{5, 6}})) == 1);            // overlaps the token's middle byte
    CHECK(count(tok->encode(text, {{10, 11}})) == 1);          // overlaps its last byte
    CHECK(count(tok->encode(text, {{0, 1}, {11, 12}})) == 2);  // touching ranges do not block
    CHECK(count(tok->encode(text, {{0, text.size()}})) == 0);
    // The plain text between two control tokens is one BPE run, as without ranges.
    CHECK(tok->encode("<think>\nhello world\n</think>", {{8, 13}}) == tok->encode("<think>\nhello world\n</think>"));
  }

  CHECK(tok->token_bytes(-1).empty());
  CHECK(tok->token_bytes(10'000'000).empty());
  CHECK(tok->token_bytes(248068) == "<think>");

  CHECK_THROWS(Tokenizer::load("tests/fixtures/does-not-exist.json"));
  {
    const char* bad = "/tmp/qwen38_bad_tokenizer.json";
    std::ofstream(bad) << "{\"model\": {\"vocab\": {}}";
    CHECK_THROWS(Tokenizer::load(bad));
    std::ofstream(bad) << "{\"model\": {\"vocab\": {}, \"merges\": []}, \"added_tokens\": []}";
    CHECK_THROWS(Tokenizer::load(bad));
    std::remove(bad);
  }
  return qwen38_test::finish();
}
