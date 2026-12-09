#pragma once

#if defined(QWEN38_QUANT_Q5_K)
#define QWEN38_QUANT_NAME "Q5_K"
#else
#define QWEN38_QUANT_NAME "Q4_K"
#endif

namespace qwen38 {

// Where `make repack` writes the weights and where the engine reads them.
constexpr const char* kRepackedDir = "repacked";

}  // namespace qwen38
