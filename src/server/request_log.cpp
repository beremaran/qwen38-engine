#include "src/server/request_log.hpp"

#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <ctime>
#include <vector>

namespace qwen38::server {

namespace {

const char* stage_name(Stage stage) {
  switch (stage) {
    case Stage::Received:
      return "received";
    case Stage::Tokenized:
      return "tokenized";
    case Stage::Queued:
      return "queued";
    case Stage::Cache:
      return "cache";
    case Stage::Prefill:
      return "prefill";
    case Stage::Decode:
      return "decode";
    case Stage::Done:
      return "done";
    case Stage::Cancelled:
      return "cancelled";
    case Stage::Rejected:
      return "rejected";
    case Stage::Failed:
      return "failed";
  }
  return "?";
}

std::string clock_text() {
  const auto now = std::chrono::system_clock::now();
  const std::time_t secs = std::chrono::system_clock::to_time_t(now);
  const long millis = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() % 1000;
  std::tm local{};
  localtime_r(&secs, &local);
  return strf("%02d:%02d:%02d.%03ld", local.tm_hour, local.tm_min, local.tm_sec, millis);
}

}  // namespace

std::string strf(const char* format, ...) {
  va_list args;
  va_start(args, format);
  va_list again;
  va_copy(again, args);
  const int size = std::vsnprintf(nullptr, 0, format, args);
  va_end(args);
  std::vector<char> buf(size > 0 ? size + 1 : 1);
  if (size > 0) std::vsnprintf(buf.data(), buf.size(), format, again);
  va_end(again);
  return std::string(buf.data(), size > 0 ? size : 0);
}

LogSink stderr_sink() {
  return [](const std::string& line) { std::fprintf(stderr, "%s\n", line.c_str()); };
}

RequestLog ServerLog::begin() {
  return RequestLog(this, next_id_.fetch_add(1));
}

void ServerLog::write(uint64_t id, Stage stage, const std::string& text) {
  const std::string line =
      strf("%s req#%llu %-9s %s", clock_text().c_str(), static_cast<unsigned long long>(id), stage_name(stage), text.c_str());
  std::lock_guard<std::mutex> lock(mutex_);
  sink_(line);
}

std::optional<double> tokens_per_second(long long tokens, double seconds) {
  if (!(seconds > 0.0005) || tokens < 0) return std::nullopt;
  return tokens / seconds;
}

std::string rate_text(long long tokens, double seconds) {
  const auto rate = tokens_per_second(tokens, seconds);
  return rate ? strf("%.1f", *rate) : "-";
}

}  // namespace qwen38::server
