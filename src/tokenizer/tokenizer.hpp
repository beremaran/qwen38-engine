#pragma once

#include <memory>
#include <string>
#include <vector>

namespace qwen38 {

// Byte-level BPE tokenizer for Qwen, built from the model's own tokenizer.json.
// Encoding follows the same stages as the HF pipeline: added-token split,
// NFC, regex pre-tokenization, byte-level BPE.
struct ByteRange {
  size_t begin = 0;
  size_t end = 0;
};

class Tokenizer {
 public:
  // Throws std::runtime_error when the file is missing or malformed.
  static std::unique_ptr<Tokenizer> load(const std::string& tokenizer_json_path);
  ~Tokenizer();

  // No added token is matched where it would overlap a range of `plain`
  // (sorted, disjoint): that text encodes as ordinary BPE text.
  std::vector<int> encode(const std::string& utf8, const std::vector<ByteRange>& plain = {}) const;

  // Raw bytes one token prints as. Empty for ids that have no vocab entry.
  const std::string& token_bytes(int id) const;

  // Id of an added token such as "<think>". Throws when it does not exist.
  int added_token_id(const std::string& content) const;

 private:
  struct Impl;
  explicit Tokenizer(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace qwen38
