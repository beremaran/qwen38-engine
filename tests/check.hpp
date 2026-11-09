#pragma once

#include <cstdio>
#include <sstream>
#include <string>

namespace qwen38_test {

inline int& failures() {
  static int count = 0;
  return count;
}

inline int finish() {
  if (failures() != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", failures());
    return 1;
  }
  std::fprintf(stderr, "all checks passed\n");
  return 0;
}

}  // namespace qwen38_test

#define CHECK(cond)                                                                \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      std::fprintf(stderr, "%s:%d CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
      ++qwen38_test::failures();                                                   \
    }                                                                              \
  } while (0)

#define CHECK_MSG(cond, message)                                                                            \
  do {                                                                                                      \
    if (!(cond)) {                                                                                          \
      std::ostringstream os_;                                                                               \
      os_ << message; /* NOLINT(bugprone-macro-parentheses): message is a << chain */                       \
      std::fprintf(stderr, "%s:%d CHECK failed: %s\n  %s\n", __FILE__, __LINE__, #cond, os_.str().c_str()); \
      ++qwen38_test::failures();                                                                            \
    }                                                                                                       \
  } while (0)

#define CHECK_THROWS(expr)                                                               \
  do {                                                                                   \
    bool threw_ = false;                                                                 \
    try {                                                                                \
      (void)(expr);                                                                      \
    } catch (const std::exception&) {                                                    \
      threw_ = true;                                                                     \
    }                                                                                    \
    if (!threw_) {                                                                       \
      std::fprintf(stderr, "%s:%d expected exception: %s\n", __FILE__, __LINE__, #expr); \
      ++qwen38_test::failures();                                                         \
    }                                                                                    \
  } while (0)
