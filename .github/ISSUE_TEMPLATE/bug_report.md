---
name: Bug report
about: Something is wrong, crashes, or produces incorrect output
title: "[bug] "
labels: bug
assignees: ""
---

<!--
Thanks for taking the time to report a bug. Please fill in what you can;
delete sections that genuinely do not apply.
-->

## What happened

A clear description of the problem.

## Steps to reproduce

1. Command / request run (e.g. `bin/qwen38_server --host 127.0.0.1 --port 8338 ...`)
2. Input (prompt, flags, or config)
3. What you observed

## Expected behavior

What you expected to happen instead.

## Environment

This engine is hardware-sensitive, so please include:

- **GPU:** (e.g. 2x RTX 4070 Ti SUPER, `sm_89`)
- **CPU:** (e.g. Ryzen 7 7800X3D, AVX-512 + VNNI)
- **OS / kernel:** (e.g. Ubuntu, Linux 7.0.0-44-generic)
- **CUDA toolkit / driver:** (e.g. CUDA 13.4, driver 615.71.10)
- **Compiler:** (e.g. g++ 15.2.0)
- **Commit / build:** the commit hash or how you built it, and `QUANT` if relevant

## Logs / output

Paste any server output, stack trace, or `ctest` failure. If it is a fidelity or
throughput issue, include the relevant numbers from `docs/benchmarks.md`-style
runs.