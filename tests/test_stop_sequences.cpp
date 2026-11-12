// StopMatcher: the text before the first match and nothing after it, however the
// generated text is split into pieces.
#include <string>
#include <vector>

#include "src/server/stop_sequences.hpp"
#include "tests/check.hpp"

using qwen38::server::StopMatcher;
using qwen38::server::StopSequences;

namespace {

struct Outcome {
  std::string text;
  bool stopped;
};

Outcome run(const std::vector<std::string>& stops, const std::vector<std::string>& pieces) {
  const StopSequences seq(stops);
  StopMatcher m(seq);
  Outcome o{"", false};
  for (const std::string& p : pieces) o.text += m.feed(p);
  o.text += m.flush();
  o.stopped = m.stopped();
  return o;
}

// Every way to cut `text` into two or three pieces gives the same result as one piece.
void check_all_splits(const std::vector<std::string>& stops, const std::string& text, const std::string& want, bool want_stop) {
  const Outcome whole = run(stops, {text});
  CHECK_MSG(whole.text == want && whole.stopped == want_stop, "'" << text << "' whole: got '" << whole.text << "' stop " << whole.stopped);
  for (size_t i = 0; i <= text.size(); ++i) {
    for (size_t j = i; j <= text.size(); ++j) {
      const Outcome o = run(stops, {text.substr(0, i), text.substr(i, j - i), text.substr(j)});
      CHECK_MSG(o.text == want && o.stopped == want_stop,
                "'" << text << "' split at " << i << "," << j << ": got '" << o.text << "' stop " << o.stopped);
    }
  }
}

}  // namespace

int main() {
  // A match anywhere ends the text before it; the match is not returned.
  check_all_splits({"END"}, "abcENDdef", "abc", true);
  check_all_splits({"END"}, "ENDabc", "", true);
  check_all_splits({"END"}, "abcEND", "abc", true);
  // A partial match at the end is not a match: the held text comes back on flush.
  check_all_splits({"END"}, "abcEN", "abcEN", false);
  check_all_splits({"END"}, "abcE", "abcE", false);
  // A false start inside a later real match.
  check_all_splits({"ENDX"}, "aENDENDXb", "aEND", true);
  // Overlapping self-prefix: "aab" inside "aaab".
  check_all_splits({"aab"}, "xaaab", "xa", true);
  // Several sequences: the match that completes first wins, not the first listed and not
  // the one that starts first ("bc" ends before "abcd" does). A tie goes to the longer one.
  check_all_splits({"zz", "b"}, "abzz", "a", true);
  check_all_splits({"abcd", "bc"}, "xabcd", "xa", true);
  check_all_splits({"cd", "abcd"}, "xabcd", "x", true);
  // Multi-byte UTF-8 stop sequence, split inside its bytes.
  check_all_splits({"\xC3\xA9t\xC3\xA9"}, "un \xC3\xA9t\xC3\xA9 chaud", "un ", true);
  // A single-character sequence holds nothing back.
  {
    const StopSequences seq({"\n"});
    StopMatcher m(seq);
    CHECK(m.feed("abc") == "abc");
    CHECK(m.feed("d\ne") == "d");
    CHECK(m.stopped());
    CHECK(m.feed("more").empty());
    CHECK(m.flush().empty());
  }
  // Text that only looks like a prefix is released as soon as the next piece breaks it.
  {
    const StopSequences seq({"</answer>"});
    StopMatcher m(seq);
    CHECK(m.feed("x </ans") == "x ");
    CHECK(m.feed("wer>").empty());
    CHECK(m.stopped());
  }
  {
    const StopSequences seq({"</answer>"});
    StopMatcher m(seq);
    CHECK(m.feed("x </ans") == "x ");
    CHECK(m.feed("i") == "</ansi");
    CHECK(!m.stopped());
  }
  // No sequences: everything passes, nothing is held.
  check_all_splits({}, "abc", "abc", false);
  // Empty pieces change nothing.
  check_all_splits({"END"}, "", "", false);
  CHECK(run({"END"}, {"", "a", "", "END", ""}).text == "a");
  return qwen38_test::finish();
}
