#include "src/server/stop_sequences.hpp"

#include <algorithm>

namespace qwen38::server {

StopSequences::StopSequences(std::vector<std::string> sequences) : sequences_(std::move(sequences)) {}

std::string StopMatcher::feed(const std::string& piece) {
  if (stopped_) return {};
  held_ += piece;
  // The match that completes first wins (as a token stream sees it), so the result does
  // not depend on how the text is cut into pieces. A tie goes to the longer match.
  size_t first = std::string::npos, first_end = std::string::npos;
  for (const std::string& s : stops_.sequences()) {
    const size_t at = held_.find(s);
    if (at == std::string::npos) continue;
    const size_t end = at + s.size();
    if (end < first_end || (end == first_end && at < first)) first = at, first_end = end;
  }
  if (first != std::string::npos) {
    stopped_ = true;
    std::string out = held_.substr(0, first);
    held_.clear();
    return out;
  }
  // Hold back the longest suffix that is a proper prefix of some sequence.
  size_t keep = 0;
  for (const std::string& s : stops_.sequences()) {
    for (size_t n = std::min(s.size() - 1, held_.size()); n > keep; --n) {
      if (held_.compare(held_.size() - n, n, s, 0, n) == 0) {
        keep = n;
        break;
      }
    }
  }
  std::string out = held_.substr(0, held_.size() - keep);
  held_.erase(0, held_.size() - keep);
  return out;
}

std::string StopMatcher::flush() {
  std::string out;
  out.swap(held_);
  return stopped_ ? std::string() : out;
}

}  // namespace qwen38::server
