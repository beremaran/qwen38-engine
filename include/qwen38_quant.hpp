#pragma once

// The weight quant is fixed at build time (make QUANT=Q4_K). The build defines exactly
// one QWEN38_QUANT_<name>; see CMakeLists.txt.
#if defined(QWEN38_QUANT_Q5_K)
#define QWEN38_QUANT_NAME "Q5_K"
#elif defined(QWEN38_QUANT_Q4_K)
#define QWEN38_QUANT_NAME "Q4_K"
#else
#error "No weight quant selected: build with QUANT=Q4_K or QUANT=Q5_K"
#endif

namespace qwen38 {

// Weight files are made for one quant, so each quant has its own directory.
constexpr const char* kRepackedDir = "repacked/" QWEN38_QUANT_NAME;

}  // namespace qwen38
