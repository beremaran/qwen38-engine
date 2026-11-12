# Domain Docs

How the engineering skills should consume this repo's domain documentation when
exploring the codebase.

## Before exploring, read these

- **`GLOSSARY.md`** at the repo root, or
- **`docs/adr/`**: read ADRs that touch the area you are about to work in.

If either of these is missing, **proceed silently**. Do not flag the absence
and do not suggest creating it upfront. The `/domain-modeling` skill (reached
via `/grill-with-docs` and `/improve-codebase-architecture`) creates them
lazily when terms or decisions actually get resolved.

## File structure

Single-context repo:

```
/
├── GLOSSARY.md
├── docs/
│   ├── adr/
│   │   └── 0001-<decision>.md
│   ├── benchmarks.md
│   └── server.md
├── include/
└── src/
```

This repo is a single C++/CUDA target tree (Qwen3.8 inference engine). It has
one context, so one root `GLOSSARY.md` and one `docs/adr/` is the correct shape.

## Use the glossary's vocabulary

When your output names a domain concept (an issue title, a refactor proposal,
a hypothesis, a test name), use the term as defined in `GLOSSARY.md`. Do not
drift to a synonym the glossary explicitly avoids.

The engine already uses fixed terms in its docs and code. Examples you will
meet: **hot neurons** (FFN rows in VRAM), **cold neurons** (FFN rows in pinned
host RAM), **MTP head** (native multi-token-prediction head used for speculative
decoding), **quant** (build-time weight quant, e.g. `Q5_K`, `Q4_K`), **repack**
(weight repack + quantize step). If a term is not in the glossary yet, note it
for `/domain-modeling`.

## Flag ADR conflicts

If your output contradicts an existing ADR, surface it explicitly rather than
silently overriding:

> _Contradicts ADR-0001 (<decision>), but worth reopening because..._
