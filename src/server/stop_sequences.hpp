#pragma once

#include <string>
#include <vector>

namespace qwen38::server {

// OpenAI `stop`: up to 4 non-empty strings (parse_stop in request_options.hpp checks them). The answer text ends before the match that
// completes first, and the match itself is not returned. Reasoning and tool calls are not searched.
class StopSequences {
 public:
  static constexpr size_t kMax = 4;

  StopSequences() = default;
  explicit StopSequences(std::vector<std::string> sequences);

  bool empty() const { return sequences_.empty(); }
  const std::vector<std::string>& sequences() const { return sequences_; }

 private:
  std::vector<std::string> sequences_;
};

// Streams answer text through a StopSequences. Text that could still be the start of
// a match is held back until the next piece shows whether it is one.
class StopMatcher {
 public:
  explicit StopMatcher(const StopSequences& stops) : stops_(stops) {}

  // Returns the text that is safe to send now. After a match it returns the text
  // before the match, and stopped() is true; later calls return "".
  std::string feed(const std::string& piece);
  // At the end of generation: the held-back text, which was not a match.
  std::string flush();
  bool stopped() const { return stopped_; }

 private:
  const StopSequences& stops_;
  std::string held_;
  bool stopped_ = false;
};

}  // namespace qwen38::server
