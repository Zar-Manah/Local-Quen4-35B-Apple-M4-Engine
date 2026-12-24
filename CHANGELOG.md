# Changelog

All notable changes to `Local-Quen4-35B-Apple-M4-Engine` are documented in this file.
This project follows [Semantic Versioning](https://semver.org/).

## [1.1.1] - 2026-12-24

### Added
- **Official `Qwen4-35B-A3B` Single-File `Q4_K_M` GGUF Compatibility (`lmstudio-community/Qwen4-35B-A3B-GGUF`):**
  - Parses `qwen4exp.nextn_predict_layers` and excludes unused trailing MTP `blk.N.*` layers from `n_layer` and hot RAM pinning/warming.
  - Quantizes Hyper-Connection activations on demand when `hc_*` / `output_hc_*` weights are stored as `Q4_K` / `Q6_K` (zero overhead when stored as `BF16` / `F32`).
  - Supports `F16` and `F32` (in addition to `BF16`) for `blk.1.ple_conv1d.weight`.

### Changed
- **Upstream-First Defaults & Documentation:** Switched `default_model_path()`, CLI help, `README.md`, `CONTRIBUTING.md`, and issue templates to point exclusively to official [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) and standard single-file `Qwen4-35B-A3B-Q4_K_M.gguf` ([`lmstudio-community/Qwen4-35B-A3B-GGUF`](https://huggingface.co/lmstudio-community/Qwen4-35B-A3B-GGUF)). Also documents why single-file `Q4_K_M` is used over split/mixed `Q8_0` shards.

## [1.1.0] - 2026-12-24

### Added
- **Clean Interactive Terminal Chat UI (`--chat`):**
  - Automatically clears the screen and scrollback (`\x1b[2J\x1b[3J\x1b[H`) and hides startup banners when launched in an interactive TTY, jumping straight to `You > `.
  - Zero-overhead ANSI role coloring (emitted once per section switch, never per token): bold default `You > `, muted gray `Thinking > `, calm slate blue `Answer > `, and muted red status/timing/tool diagnostics.
  - Automatic fallback when stdout/stderr is piped, `NO_COLOR` is set, or `TERM=dumb`; clean terminal color reset on `exit`, EOF, and `Ctrl+C`.
  - `/help` slash command inside `--chat` to display all interactive commands on demand.
- **Configurable `MCPU` in `Makefile`:** Defaults to `apple-m4` (identical flags for M4/M5) while allowing M1–M3 builds via `make MCPU=native -j8` with no file edits.
- **GitHub Project & CI Infrastructure:** macOS ARM64 CI workflow (`.github/workflows/ci.yml`), issue/PR templates, `CONTRIBUTING.md`, `SECURITY.md`, and `CHANGELOG.md`.

### Changed
- **Readable Turn Structure in `--chat`:** Replaced raw `<think>` / `</think>` display markers with side-by-side `Thinking > ` and `Answer > ` labels (omitting `Thinking > ` when `--no-think` or `/effort off` is active), trimmed leading display newlines, and added a blank separator line before `[prefill=... | decode=...]`.
- **Consistent Diagnostics Styling:** Styled `--chat` timing, tool output, and warning notices consistently in muted red (when stderr is an ANSI TTY).
- **Documentation & Benchmarks:** Added chat UI walkthrough, slash-command table, measured `--bench 512 64` numbers (`pp512=61.13 t/s | tg64=12.96 t/s`), and FAQ to `README.md`.

### Unchanged
- Core `qwen4exp` inference kernels, memory-pinning/NVMe streaming, thread pool, tokenizer, ChatML prompt template, prefix cache, built-in tool schemas (`291` fixed base tokens), and HTTP/SSE server remain unchanged.

## [1.0.0] - 2026-12-07

### Added
- Initial public release of `Local-Quen4-35B-Apple-M4-Engine` (`ggml`-free C++20 engine for `Qwen4-35B-A3B` / `qwen4exp` on 16 GB Apple Silicon M4 & M5 with zero swap).
- `mlock` hot backbone (`2.25 GiB`) + `MADV_RANDOM` / `F_RDAHEAD=0` NVMe streaming (`13.11 GiB` `Q5_0` PLE + `18.16 GiB` sparse experts) with 2-thread async prefetcher.
- Persistent hybrid `KV + DeltaNet + PLE` prefix cache, dynamic `4,096 -> 131,072` context allocation, built-in `--chat` agentic tools (`write_file`, `read_file`, `bash`), OpenAI-compatible HTTP/SSE `--server`, `--bench` / `--bench-long`, and `--verify-quant`.
