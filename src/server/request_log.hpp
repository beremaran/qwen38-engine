#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>

namespace qwen38::server {

// The stage a log line reports. Every request prints these in order, and may stop early.
enum class Stage { Received, Tokenized, Queued, Cache, Prefill, Decode, Done, Cancelled, Rejected, Failed };

// printf into a std::string.
std::string strf(const char* format, ...) __attribute__((format(printf, 1, 2)));

using LogSink = std::function<void(const std::string& line)>;

// Writes whole lines to stderr.
LogSink stderr_sink();

class RequestLog;

// Hands out request ids and serializes lines from the HTTP worker threads.
class ServerLog {
 public:
  explicit ServerLog(LogSink sink = stderr_sink(), std::chrono::milliseconds progress_interval = std::chrono::seconds(5))
      : sink_(std::move(sink)), progress_interval_(progress_interval) {}

  RequestLog begin();
  // How often a long prefill or decode prints a progress line.
  std::chrono::milliseconds progress_interval() const { return progress_interval_; }

 private:
  friend class RequestLog;
  void write(uint64_t id, Stage stage, const std::string& text);

  std::mutex mutex_;
  LogSink sink_;
  std::chrono::milliseconds progress_interval_;
  std::atomic<uint64_t> next_id_{1};
};

// One request's view of the log. Cheap to copy.
class RequestLog {
 public:
  uint64_t id() const { return id_; }
  void note(Stage stage, const std::string& text) const { log_->write(id_, stage, text); }
  double elapsed_seconds() const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count(); }
  std::chrono::milliseconds progress_interval() const { return log_->progress_interval(); }

 private:
  friend class ServerLog;
  RequestLog(ServerLog* log, uint64_t id) : log_(log), id_(id), start_(std::chrono::steady_clock::now()) {}

  ServerLog* log_;
  uint64_t id_;
  std::chrono::steady_clock::time_point start_;
};

// Tokens per second, or nullopt when the window is too short to measure.
std::optional<double> tokens_per_second(long long tokens, double seconds);
// The same as text; "-" when it cannot be measured, never inf or nan.
std::string rate_text(long long tokens, double seconds);

}  // namespace qwen38::server
