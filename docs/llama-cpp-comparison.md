# Comparison with llama.cpp

Measured on 2026-11-09. Machine: RTX 4070 Ti SUPER (16 GB), Ryzen 7 7800X3D, 64 GB DDR5.

## Result

At the full 262,144-token context, qwen38-engine decodes about 1.6× faster than the best llama.cpp configuration that we found. It prefills long prompts about 1.4× faster.

| Test | llama.cpp (best config) | qwen38-engine (dense FFN) | Engine advantage |
|---|---|---|---|
| Decode, 4 thinking prompts × 600 tokens | 10.1 tok/s (60% of drafts accepted) | 16.4 tok/s (47–65% of drafts accepted) | 1.6× |
| Prefill, 22,299-token prompt | 640 tok/s | 884 tok/s | 1.4× |
| Decode at 22k depth, 300 tokens | 8.0 tok/s | 14.1 tok/s | 1.8× |
| Total time of the 22k request | 72.3 s | 46.8 s | 1.5× |

## Setup

| Item | llama.cpp | qwen38-engine |
|---|---|---|
| Version | `reference-projects/llama.cpp` at 998200491, CUDA, sm_89 | commit 2962488 |
| Weights | Pure Q5_K, BF16 token embedding, made from `model/` (see below) | `repacked/Q5_K/` (Q5_K, BF16 embedding) |
| Context | `-c 262144` | 262,144 (`--kv-window 65536 --prefill-batch 2048`) |
| FFN | Dense | Dense (every neuron) |
| KV cache | q8_0 | int8, block 32 |
| Speculation | `--spec-type draft-mtp` (MTP layer in the GGUF) | Native MTP head |
| Slots | `-np 1` | One request at a time |

Both servers used the thinking-mode sampling from `model/README.md`: temperature 1.0, top_p 0.95, top_k 20, min_p 0. Both got the same prompts:

1. "Write a Python function that merges overlapping intervals. Explain the complexity."
2. "Explain how a B-tree insert works, step by step, with a small example."
3. "Write a Rust function that parses a CSV line with quoted fields. Handle escaped quotes."
4. "What are the trade-offs between optimistic and pessimistic locking in a database? Give examples."

The long prompt was the first 72 KB of `src/engine/*.cpp`, `src/server/*.cpp` and `src/cpu/*.cpp`, followed by "Summarize what this code does, file by file." (22,299 tokens).

Make the GGUF:

```
python convert_hf_to_gguf.py model --outtype bf16 --outfile qwen38-27b-bf16.gguf
llama-quantize --pure --output-tensor-type q5_K --token-embedding-type bf16 \
    qwen38-27b-bf16.gguf qwen38-27b-q5k.gguf Q5_K_S 16
```

The conversion takes about 10 minutes and the quantization about 6 minutes. The result is 19.5 GiB (5.99 BPW).

Best llama.cpp command:

```
llama-server -m qwen38-27b-q5k.gguf -c 262144 -np 1 -fa on --jinja -t 8 \
    -ctk q8_0 -ctv q8_0 -nkvo --spec-type draft-mtp --spec-draft-n-max 2
```

## llama.cpp configurations that we tried

All at 262,144 context with MTP on, on the 4 short prompts.

| Configuration | Placement | Decode |
|---|---|---|
| `--fit`, q8_0 KV | 27/66 layers on GPU, KV split between GPU and CPU | 7.1 tok/s |
| `--fit`, q8_0 KV, `-nkvo` | 43/66 layers on GPU, KV in host RAM | 9.2 tok/s |
| `-nkvo -ngl 99`, `-ot` FFN of layers 32–63 to CPU | Attention on GPU, half of the FFN on CPU | 8.3 tok/s |
| `-nkvo -ngl 99`, `-ot` FFN of layers 38–63 or 42–63 to CPU | — | Out of VRAM at load |
| **`--fit`, `-nkvo`, `--spec-draft-n-max 2`** | 43/66 layers on GPU | **10.1 tok/s** |
| `--fit`, `-nkvo`, `--spec-draft-n-max 1` | 43/66 layers on GPU | 9.2 tok/s |

With `-c 32768`, llama.cpp decodes at 12.9 tok/s, because the KV cache then fits in VRAM. This is not a fair comparison, because the engine holds 262,144 positions.

## Why the engine is faster

llama.cpp splits the work between the GPU and the CPU by whole layer (`-ngl`, `--fit`) or by whole tensor (`-ot`). The engine splits each FFN by neuron: 5632 "hot" neurons per layer are on the GPU, and the "cold" neurons are on the CPU. Both parts run at the same time in each layer. The engine also keeps only the newest KV positions in VRAM and attends to older positions on the CPU. So at 262k the attention weights and all layers stay on the GPU.

## Limits of this measurement

- The sample is small: 4 short prompts and 1 long prompt per configuration, with sampling on.
- The qemu VM and immich ran during all tests. They add about ±10% noise. A 1.6× gap is much larger than this noise. A gap under about 15% would not be.
- We did not compare output quality. Both use Q5_K, so we expect similar quality.
- We did not measure llama.cpp decode at 262k depth. The engine decodes at 2.54 tok/s at that depth (see `docs/server.md`).
- More llama.cpp tuning (`-t`, `-ub`, other `-ot` splits) could give a small gain. We do not expect it to close a 1.6× gap.
