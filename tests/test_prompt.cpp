#include <fstream>

#include "src/chat/chat.hpp"
#include "src/chat/text.hpp"
#include "tests/check.hpp"
#include "tests/conversation_json.hpp"

using namespace qwen38::chat;

namespace {

size_t first_diff(const std::string& a, const std::string& b) {
  size_t i = 0;
  while (i < a.size() && i < b.size() && a[i] == b[i]) ++i;
  return i;
}

}  // namespace

int main() {
  std::ifstream file("tests/fixtures/prompt_golden.json");
  const auto golden = Json::parse(file);
  CHECK(golden.size() >= 40);

  int errors_seen = 0;
  for (const auto& fx : golden) {
    const std::string name = fx.at("name").get<std::string>();
    const Conversation conv = qwen38_test::conversation_from_fixture(fx);
    if (fx.contains("error")) {
      ++errors_seen;
      try {
        render_prompt(conv);
        CHECK_MSG(false, name << ": expected TemplateError");
      } catch (const TemplateError& e) {
        CHECK_MSG(std::string(e.what()) == fx["error"].get<std::string>(), name << ": error text '" << e.what() << "'");
      }
      continue;
    }
    const std::string want = fx.at("prompt").get<std::string>();
    const std::string got = render_prompt(conv).text();
    CHECK_MSG(got == want, name << ": first difference at byte " << first_diff(got, want) << "\n--- got\n"
                                << got << "\n--- want\n"
                                << want);
  }
  CHECK(errors_seen == 5);

  // py_strip follows Python: Unicode spaces go, interior stays, all-space becomes empty.
  CHECK(py_strip("  a b 　\n") == "a b");
  CHECK(py_strip(" \t\n ").empty());
  CHECK(py_strip("").empty());
  CHECK(py_strip("\xff a \xff") == "\xff a \xff");  // malformed bytes are not whitespace

  // py_json_dumps matches json.dumps(ensure_ascii=False): spaced separators, key order kept, raw UTF-8.
  CHECK(py_json_dumps(Json::parse(R"({"b":[1,2,{"c":null}],"a":"é\n\u0001\"","d":true,"e":1.5})")) ==
        "{\"b\": [1, 2, {\"c\": null}], \"a\": \"é\\n\\u0001\\\"\", \"d\": true, \"e\": 1.5}");
  CHECK(py_json_dumps(Json::object()) == "{}");
  CHECK(py_json_dumps(Json::array()) == "[]");

  // complete_utf8_prefix never splits a sequence and never stalls on garbage.
  CHECK(complete_utf8_prefix("ab") == 2);
  CHECK(complete_utf8_prefix(std::string("a\xF0\x9F")) == 1);  // 😀 cut after 2 of 4 bytes
  CHECK(complete_utf8_prefix(std::string("a\xF0\x9F\x98\x80")) == 5);
  CHECK(complete_utf8_prefix(std::string("\xE2\x82")) == 0);          // € cut after 2 of 3
  CHECK(complete_utf8_prefix(std::string("\x80\x80\x80\x80")) == 4);  // stray continuation bytes
  CHECK(complete_utf8_prefix("") == 0);
  return qwen38_test::finish();
}
