# Benchmarks

All measurements below were recorded on the build & test machine:

| Item | Spec |
|---|---|
| **CPU** | AMD Ryzen 7 7800X3D (8 cores / 16 threads, AVX-512 + VNNI) |
| **GPUs** | 2× NVIDIA GeForce RTX 4070 Ti SUPER (16 GB each, `sm_89`) |
| **RAM** | 64 GB DDR5 |
| **OS / Toolchain** | Linux 7.0.0, GCC 15.2.0, CUDA 13.4, Driver 615.71.10 |
| **Model** | `Qwen/Qwen3.8-27B` |

## Fidelity vs BF16 reference

Evaluated on **60 WikiText-2 documents** against the BF16 reference (`tools/eval_nll`). The `imatrix` was calibrated on 65,408 tokens of mixed C++/CUDA/Markdown and WikiText-2 train text (`tools/compute_imatrix`).

| Configuration | Top-1 Agreement | Mean KL Divergence | ΔNLL vs BF16 | Auto `--kv-window` (4× 262k) |
|---|---:|---:|---:|---:|
| `Q4_K` baseline | `92.01%` | `0.0289` | `+0.02282` | `88,064` |
| Mixed `Q4_K` + `Q8_32` overlay + `imatrix` | `94.80% ± 0.31` | `0.01555 ± 0.00067` | `+0.01434` | `52,224` |
| **`Q5_K` + `Q8_32 lm_head` + `imatrix` (default)** | **`96.26% ± 0.27`** | **`0.00786 ± 0.00088`** | **`+0.00958`** | **`66,560`** |

Key takeaways:
- `Q5_K + Q8_32 lm_head + imatrix` reduces KL divergence vs BF16 by **3.7×** compared to `Q4_K` (`0.00786` vs `0.0289`) and improves Top-1 agreement by **+4.25 percentage points**.
- `Q8_32` `lm_head` alone achieves `cosine_sim = 0.999984` (`rel_L2 = 0.00569`) against BF16.

## Concurrent throughput (2× RTX 4070 Ti SUPER, 4 sessions, 262k context)

Measured with `--gpus 2 --max-sessions 4 --max-context 262144 --kv-window 0 --kv-sparse-budget 0` (exact cold attention, MTP speculative decoding enabled) across 4 simultaneous requests:

| Configuration | 4k Context Agg PP | 4k Context Agg TG | 35k Context Agg PP | 35k Context Agg TG |
|---|---:|---:|---:|---:|
| `Q4_K` baseline | `3,113 tok/s` | `178.2 tok/s` | `3,311 tok/s` | `131.4 tok/s` |
| Mixed `Q4_K` + `Q8_32` overlay + `imatrix` | `3,091 tok/s` | `174.2 tok/s` | `3,251 tok/s` | `112.8 tok/s` |
| **`Q5_K` + `Q8_32 lm_head` + `imatrix` (default)** | **`2,896 tok/s`** | **`169.3 tok/s`** | **`3,088 tok/s`** | **`121.5 tok/s`** |

`Q5_K + Q8_32 lm_head + imatrix` delivers 95% of `Q4_K`'s decode throughput at 4k context (and 92% at 35k context) while cutting KL divergence by 3.7× and keeping a 66,560-token VRAM KV window per session across all 4 concurrent 262k sessions.
