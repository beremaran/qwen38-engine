#include <fstream>

#include "src/chat/output_parser.hpp"
#include "src/chat/text.hpp"
#include "tests/check.hpp"
#include "tests/conversation_json.hpp"

using namespace qwen38::chat;
using qwen38::Tokenizer;

namespace {

struct Parsed {
  std::string reasoning, content;
  std::vector<ParsedToolCall> calls;
};

Parsed run(const Tokenizer& tok, Reasoning mode, const std::vector<Json>& tools, const std::vector<int>& ids) {
  OutputParser parser(tok, mode, tools);
  std::vector<OutputEvent> events;
  for (int id : ids) parser.feed(id, events);
  parser.finish(events);
  Parsed p;
  for (const auto& e : events) {
    if (e.kind == OutputEvent::Kind::Reasoning)
      p.reasoning += e.text;
    else if (e.kind == OutputEvent::Kind::Content)
      p.content += e.text;
    else
      p.calls.push_back(e.call);
  }
  return p;
}

Parsed run_text(const Tokenizer& tok, Reasoning mode, const std::vector<Json>& tools, const std::string& text) {
  return run(tok, mode, tools, tok.encode(text));
}

const Json kBash = Json::parse(R"({"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{
  "cmd":{"type":"string"},"timeout":{"type":"integer"},"env":{"type":"object"},"flag":{"type":["boolean","null"]},"enabled":{"type":"boolean"},"ratio":{"type":"number"},"mode":{"type":["string","null"]}}}}})");

// A call with one parameter, written as the model writes it.
std::string one_call(const std::string& key, const std::string& value) {
  return "<tool_call>\n<function=bash>\n<parameter=" + key + ">\n" + value + "\n</parameter>\n</function>\n</tool_call>";
}

}  // namespace

int main() {
  const auto tok = Tokenizer::load("model/tokenizer.json");
  if (!tok) return 77;
  const std::vector<Json> tools = {kBash};

  // Reasoning, closing tag, content.
  {
    const Parsed p = run_text(*tok, Reasoning::XHigh, {}, "Let me think.\n</think>\n\nThe answer is 4.");
    CHECK(p.reasoning == "Let me think.");
    CHECK(p.content == "The answer is 4.");
    CHECK(p.calls.empty());
  }
  // Off mode starts in content.
  {
    const Parsed p = run_text(*tok, Reasoning::Off, {}, "\n\nDirect answer.\n");
    CHECK(p.reasoning.empty());
    CHECK(p.content == "Direct answer.");
  }
  // No closing tag (token budget hit mid-thought): everything is reasoning.
  {
    const Parsed p = run_text(*tok, Reasoning::Medium, {}, "still thinking  \n");
    CHECK(p.reasoning == "still thinking");
    CHECK(p.content.empty());
  }
  // Empty reasoning block.
  {
    const Parsed p = run_text(*tok, Reasoning::Low, {}, "\n</think>\n\nhi");
    CHECK(p.reasoning.empty() && p.content == "hi");
  }
  // A tool call with typed arguments.
  {
    const Parsed p =
        run_text(*tok, Reasoning::XHigh, tools,
                 "r\n</think>\n\nRunning it.\n\n<tool_call>\n<function=bash>\n<parameter=cmd>\nls -la\n</parameter>\n"
                 "<parameter=timeout>\n30\n</parameter>\n<parameter=env>\n{\"A\": \"1\"}\n</parameter>\n"
                 "<parameter=flag>\ntrue\n</parameter>\n<parameter=mode>\nnull\n</parameter>\n<parameter=extra>\n42\n</parameter>\n"
                 "</function>\n</tool_call>");
    CHECK(p.content == "Running it.");
    CHECK(p.calls.size() == 1);
    const Json& a = p.calls[0].arguments;
    CHECK(p.calls[0].name == "bash");
    CHECK(a["cmd"] == "ls -la");
    CHECK(a["timeout"] == 30);
    CHECK(a["env"] == Json::parse(R"({"A":"1"})"));
    CHECK(a["flag"] == true);
    CHECK(a["mode"].is_null());  // the schema allows null, so the text "null" is JSON null
    CHECK(a["extra"] == "42");   // not in the schema: text
  }
  // Two calls, nothing else.
  {
    const Parsed p = run_text(*tok, Reasoning::Off, tools,
                              "<tool_call>\n<function=bash>\n<parameter=cmd>\na\n</parameter>\n</function>\n</tool_call>\n"
                              "<tool_call>\n<function=bash>\n<parameter=cmd>\nb\n</parameter>\n</function>\n</tool_call>");
    CHECK(p.calls.size() == 2 && p.content.empty());
    CHECK(p.calls[1].arguments["cmd"] == "b");
  }
  // A string-only parameter keeps the literal text "null".
  {
    const Parsed p = run_text(*tok, Reasoning::Off, tools,
                              "<tool_call>\n<function=bash>\n<parameter=cmd>\nnull\n</parameter>\n</function>\n</tool_call>");
    CHECK(p.calls.size() == 1 && p.calls[0].arguments["cmd"] == "null");
  }
  // A value that does not fit a non-string schema type fails the call. It never becomes a string (#42).
  {
    for (const char* bad : {"soon", "1.5", "true", "[1]"}) {
      const Parsed p = run_text(*tok, Reasoning::Off, tools, one_call("timeout", bad));
      CHECK_MSG(p.calls.empty(), "integer accepted: " << bad);
      CHECK_MSG(p.content.find(bad) != std::string::npos, "call text lost for: " << bad);
    }
    for (const char* bad : {"maybe", "yes", "1", "0", "None", "\"false\"", "", "tru e"}) {
      const Parsed p = run_text(*tok, Reasoning::Off, tools, one_call("enabled", bad));
      CHECK_MSG(p.calls.empty(), "boolean accepted: '" << bad << "'");
    }
    const Parsed ratio = run_text(*tok, Reasoning::Off, tools, one_call("ratio", "2"));
    CHECK(ratio.calls.size() == 1 && ratio.calls[0].arguments["ratio"] == 2);
  }
  // Python spellings and JSON spellings of booleans and null, any case (#42).
  {
    for (const char* text : {"False", "false", "FALSE", "fAlSe"}) {
      const Parsed p = run_text(*tok, Reasoning::Off, tools, one_call("enabled", text));
      CHECK_MSG(p.calls.size() == 1 && p.calls[0].arguments["enabled"] == false, "not false: " << text);
      CHECK(p.calls.size() != 1 || p.calls[0].arguments["enabled"].is_boolean());
    }
    for (const char* text : {"True", "true", "TRUE"}) {
      const Parsed p = run_text(*tok, Reasoning::Off, tools, one_call("enabled", text));
      CHECK_MSG(p.calls.size() == 1 && p.calls[0].arguments["enabled"] == true, "not true: " << text);
    }
    // Boolean or null: both spellings of null work.
    for (const char* text : {"None", "none", "null", "NULL", "Null"}) {
      const Parsed p = run_text(*tok, Reasoning::Off, tools, one_call("flag", text));
      CHECK_MSG(p.calls.size() == 1 && p.calls[0].arguments["flag"].is_null(), "not null: " << text);
    }
    const Parsed flag = run_text(*tok, Reasoning::Off, tools, one_call("flag", "False"));
    CHECK(flag.calls.size() == 1 && flag.calls[0].arguments["flag"] == false);
    // Null only where the schema allows it: a boolean-only schema rejects null and None.
    for (const char* text : {"null", "None"}) {
      const Parsed p = run_text(*tok, Reasoning::Off, tools, one_call("enabled", text));
      CHECK_MSG(p.calls.empty(), "null accepted for boolean: " << text);
    }
    // A string parameter keeps the text of a Python spelling.
    const Parsed str = run_text(*tok, Reasoning::Off, tools, one_call("cmd", "False"));
    CHECK(str.calls.size() == 1 && str.calls[0].arguments["cmd"] == "False");
    const Parsed none_str = run_text(*tok, Reasoning::Off, tools, one_call("mode", "None"));
    CHECK(none_str.calls.size() == 1 && none_str.calls[0].arguments["mode"] == "None");
  }
  // A literal </parameter> in a string value survives (#43). An end tag counts only when
  // whitespace and then <parameter=...> or </function> follow it.
  {
    const std::vector<std::string> values = {
        "</parameter> tail",                        // at the start
        "head </parameter> tail",                   // in the middle
        "head </parameter>",                        // at the end
        "</parameter>",                             // the whole value
        "a </parameter> b </parameter> c",          // two tags
        "a </parameter></parameter> b",             // two tags side by side
        "a </parameter>\n</parameter>",             // a tag on the last line, then the real end tag
        "line one\n</parameter>\nline three",       // a tag alone on a line
        "a </function> b",                          // a literal call end tag
        "<parameter=x> </parameter> <function=y>",  // whole literal call markup
        "a </parameter> <parameter",                // a start tag that is not complete
        "multi\nline\n\nvalue </parameter>  \t x",  // blanks after the tag, then text
    };
    for (const std::string& value : values) {
      const Parsed p = run_text(*tok, Reasoning::Off, tools, one_call("cmd", value));
      CHECK_MSG(p.calls.size() == 1, "no call for: " << value << " | content: " << p.content);
      CHECK_MSG(p.calls.size() != 1 || p.calls[0].arguments["cmd"] == value,
                "value changed: " << value << " -> " << (p.calls.empty() ? "" : p.calls[0].arguments.dump()));
    }
    // A literal tag followed by a real next parameter, and a real call end.
    const Parsed two = run_text(*tok, Reasoning::Off, tools,
                                "<tool_call>\n<function=bash>\n<parameter=cmd>\nx </parameter> y\n</parameter>\n"
                                "<parameter=timeout>\n30\n</parameter>\n</function>\n</tool_call>");
    CHECK(two.calls.size() == 1 && two.calls[0].arguments["cmd"] == "x </parameter> y" && two.calls[0].arguments["timeout"] == 30);
    const Parsed last = run_text(*tok, Reasoning::Off, tools,
                                 "<tool_call>\n<function=bash>\n<parameter=timeout>\n30\n</parameter>\n"
                                 "<parameter=cmd>\nend </parameter>\n</parameter>\n</function>\n</tool_call>");
    CHECK(last.calls.size() == 1 && last.calls[0].arguments["cmd"] == "end </parameter>" && last.calls[0].arguments["timeout"] == 30);
    // An end tag that never gets a real follower: the call is malformed. It is not cut.
    const Parsed open = run_text(*tok, Reasoning::Off, tools,
                                 "<tool_call>\n<function=bash>\n<parameter=cmd>\nabc </parameter> more\n</function>\n</tool_call>");
    CHECK(open.calls.empty());
    CHECK(open.content.find("abc </parameter> more") != std::string::npos);
    // A literal </function> inside a value does not end the call early.
    const Parsed fn = run_text(*tok, Reasoning::Off, tools,
                               "<tool_call>\n<function=bash>\n<parameter=cmd>\na </function> b\n</parameter>\n"
                               "<parameter=timeout>\n5\n</parameter>\n</function>\n</tool_call>");
    CHECK(fn.calls.size() == 1 && fn.calls[0].arguments["cmd"] == "a </function> b" && fn.calls[0].arguments["timeout"] == 5);
  }
  // Streaming: one byte for each token, so a literal tag straddles every chunk boundary.
  // The call arrives once, whole, when </tool_call> arrives.
  {
    std::vector<int> byte_token(256, -1);
    for (int id = 0; id < 248077; ++id) {
      const std::string& bytes = tok->token_bytes(id);
      if (bytes.size() == 1 && byte_token[static_cast<unsigned char>(bytes[0])] < 0) byte_token[static_cast<unsigned char>(bytes[0])] = id;
    }
    const std::string body =
        "\n<function=bash>\n<parameter=cmd>\na </parameter> b </parameter>\n</parameter>\n"
        "<parameter=timeout>\n7\n</parameter>\n</function>\n";
    std::vector<int> ids = {tok->added_token_id("<tool_call>")};
    for (unsigned char byte : body) {
      CHECK(byte_token[byte] >= 0);
      ids.push_back(byte_token[byte]);
    }
    ids.push_back(tok->added_token_id("</tool_call>"));
    OutputParser parser(*tok, Reasoning::Off, tools);
    std::vector<OutputEvent> events;
    for (size_t i = 0; i < ids.size(); ++i) {
      parser.feed(ids[i], events);
      CHECK_MSG(events.empty() || i + 1 == ids.size(), "event before the call end at token " << i);
    }
    parser.finish(events);
    CHECK(events.size() == 1 && events[0].kind == OutputEvent::Kind::ToolCall);
    CHECK(events.size() == 1 && events[0].call.arguments["cmd"] == "a </parameter> b </parameter>");
    CHECK(events.size() == 1 && events[0].call.arguments["timeout"] == 7);
  }
  // Malformed and unterminated calls surface as content instead of vanishing.
  {
    const Parsed bad = run_text(*tok, Reasoning::Off, tools, "x <tool_call>\nnot a call\n</tool_call>");
    CHECK(bad.calls.empty());
    CHECK_MSG(bad.content.find("not a call") != std::string::npos, bad.content);
    const Parsed open = run_text(*tok, Reasoning::Off, tools, "<tool_call>\n<function=bash>\n<parameter=cmd>\nls");
    CHECK(open.calls.empty());
    CHECK(open.content.find("<function=bash>") != std::string::npos);
    const Parsed no_end =
        run_text(*tok, Reasoning::Off, tools, "<tool_call>\n<function=bash>\n<parameter=cmd>\nls\n</parameter>\n</tool_call>");
    CHECK(no_end.calls.empty());
  }
  // Multi-byte characters split across tokens arrive whole.
  {
    std::vector<int> byte_token(256, -1);
    for (int id = 0; id < 248077; ++id) {
      const std::string& bytes = tok->token_bytes(id);
      if (bytes.size() == 1 && byte_token[static_cast<unsigned char>(bytes[0])] < 0) byte_token[static_cast<unsigned char>(bytes[0])] = id;
    }
    const std::string text = "日本語 😀 é\u00a0end";
    std::vector<int> ids;
    for (unsigned char byte : text) {
      CHECK(byte_token[byte] >= 0);
      ids.push_back(byte_token[byte]);
    }
    const Parsed p = run(*tok, Reasoning::Off, {}, ids);
    CHECK_MSG(p.content == "日本語 😀 é\u00a0end", "got: " << p.content);
  }

  // Round trip: whatever the template writes for an assistant turn parses back to the same turn.
  {
    std::ifstream file("tests/fixtures/prompt_golden.json");
    const auto golden = Json::parse(file);
    int turns = 0;
    for (const auto& fx : golden) {
      if (fx.contains("error")) continue;
      const Conversation conv = qwen38_test::conversation_from_fixture(fx);
      for (const Message& m : conv.messages) {
        if (m.role != Role::Assistant || m.reasoning.empty()) continue;
        Conversation one = conv;
        one.messages = {Message{Role::User, "q", "", {}}, m};
        one.preserve_thinking = true;
        one.reasoning = Reasoning::XHigh;
        const std::string prompt = render_prompt(one).text();
        const size_t start = prompt.find("<|im_start|>assistant\n<think>\n", prompt.find("q<|im_end|>"));
        const size_t body = start + std::string("<|im_start|>assistant\n<think>\n").size();
        const size_t end = prompt.find("<|im_end|>", body);
        CHECK(start != std::string::npos && end != std::string::npos);
        const std::string generated = prompt.substr(body, end - body);

        const Parsed p = run_text(*tok, Reasoning::XHigh, conv.tools, generated);
        auto strip = [](const std::string& s) { return py_strip(s); };
        CHECK_MSG(p.reasoning == strip(m.reasoning), fx["name"] << ": reasoning '" << p.reasoning << "'");
        CHECK_MSG(p.content == strip(m.content), fx["name"] << ": content '" << p.content << "'");
        CHECK_MSG(p.calls.size() == m.tool_calls.size(), fx["name"] << ": call count " << p.calls.size());
        for (size_t i = 0; i < p.calls.size() && i < m.tool_calls.size(); ++i) {
          CHECK(p.calls[i].name == m.tool_calls[i].name);
          CHECK_MSG(p.calls[i].arguments == m.tool_calls[i].arguments, fx["name"] << ": args " << p.calls[i].arguments.dump());
        }
        ++turns;
      }
    }
    CHECK_MSG(turns >= 12, "only " << turns << " assistant turns round-tripped");
  }
  return qwen38_test::finish();
}
