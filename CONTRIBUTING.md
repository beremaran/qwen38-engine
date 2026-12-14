# Contributing

Thanks for your interest in `qwen38-engine`. It is a specialized, single-model
C++17/CUDA inference engine, so contributions are most valuable when they touch
the parts that are hardware-independent (tooling, repacking, tokenizer, chat
templating, HTTP server, CPU kernels) or when they improve the CUDA path in a
way you can actually test on `sm_89` hardware.

## Ground rules

- **Keep changes focused.** One logical change per commit, with a message that
  explains *why*, not just *what*. This repository is developed trunk-based with
  small commits; detailed commit bodies are valued.
- **Match the surrounding style.** C++ follows [`.clang-format`](.clang-format);
  Python follows ruff (line length 120). Run the formatters before you push (see
  below) — CI checks formatting.
- **No new heavy dependencies.** The engine deliberately has no Python runtime
  or tensor framework. Adding one to the C++/CUDA path will be declined.
- **Test what you can.** If you have the target hardware, run the suite. If you
  don't, at least keep the static checks green and say so in your PR.

## Development environment

The full build and test suite require the target hardware described in the
[README](README.md#target-hardware):

- Linux, CUDA Toolkit, NVIDIA `sm_89` GPU(s), and a CPU with AVX-512 + VNNI.
  Binaries compiled for `znver4` will `SIGILL` elsewhere.

You can still contribute meaningfully without that hardware by working on the
formatting, linting, and Python-side tooling, all of which run anywhere.

### Tooling

| Tool | Purpose |
|---|---|
| CMake + a C++17 compiler + `nvcc` | Build the engine (`make`) |
| `clang-format` | C++ formatting |
| `clang-tidy` | C++ static analysis (needs a configured build) |
| `ruff` | Python lint + format |
| `shellcheck` | Lint the `systemd/` helper scripts |
| [uv](https://docs.astral.sh/uv/) | Python environment / dev dependencies |

## Common tasks

```sh
make            # configure + build everything (cmake -S . -B build && cmake --build)
make server     # build just the qwen38_server binary
make test       # build, then run the C++ test suite via ctest (needs GPU hardware)
make format     # auto-format C++ (clang-format) and Python (ruff)
make format-check  # fail if anything is unformatted (what CI runs)
make lint       # clang-tidy + ruff + shellcheck
```

The C++ tests are registered with CTest and run through `make test`. The Python
files under `tests/` (`test_soak_client.py`, `test_longctx_client.py`,
`test_toolcall_client.py`) are integration clients that expect a running server
on `127.0.0.1:8338`; start one with `make run` before running them by hand.

## Submitting a change

1. Fork and create a branch off `main`.
2. Make your change. Run `make format` and, if you have a configured build,
   `make lint`.
3. Push and open a pull request describing:
   - what changed and why,
   - how you tested it (and on what hardware),
   - any linked issue.
4. CI runs the hardware-independent checks (formatting, ruff, shellcheck). The
   CUDA build and GPU tests are not run on hosted runners; note in your PR if
   you could not run them locally.

Small docs and fix-up PRs are always welcome. For larger changes, open an issue
first so we can agree on the approach before you invest the effort.

## Code of conduct

This project adopts the [Contributor Covenant](CODE_OF_CONDUCT.md). Please read
it and act on it.