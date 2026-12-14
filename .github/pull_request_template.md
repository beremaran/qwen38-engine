<!--
Thanks for contributing to qwen38-engine! See CONTRIBUTING.md for the ground
rules. Keep the PR focused on one logical change.
-->

## What does this change?

A short description of what you changed and why.

## Related issue

Closes #<!-- issue number, if any -->

## How was this tested?

- [ ] `make format` run (C++ and Python formatting clean)
- [ ] `make lint` clean (clang-tidy, ruff, shellcheck) — or explain why not
- [ ] `make test` (ctest) run — **or** note that you lack the target hardware
      (Zen 4 AVX-512 + `sm_89` CUDA) and which checks you could run instead
- [ ] Manual test described below (hardware, commands, observed result)

## Hardware

If you ran the build or GPU tests, note the machine (GPU, CPU, CUDA toolkit,
compiler). If you could not, say so.

## Checklist

- [ ] The change is focused; commits have descriptive messages
- [ ] Docs updated if behavior, flags, or deployment changed
      (`README.md`, `docs/`, `--help` text)
- [ ] `CHANGELOG.md` updated under `[Unreleased]` if this is user-visible
- [ ] No new heavy dependencies added to the C++/CUDA path