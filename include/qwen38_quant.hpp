#pragma once

namespace qwen38 {

// Where `make repack` writes the Q4_K weights and where the engine reads them.
constexpr const char* kRepackedDir = "repacked";

}  // namespace qwen38
