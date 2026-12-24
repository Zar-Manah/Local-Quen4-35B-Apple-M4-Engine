# Local-Quen4-35B-Apple-M4-Engine

[![CI](https://github.com/Zar-Manah/Local-Quen4-35B-Apple-M4-Engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Zar-Manah/Local-Quen4-35B-Apple-M4-Engine/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/Release-v1.1.1-brightgreen.svg)](https://github.com/Zar-Manah/Local-Quen4-35B-Apple-M4-Engine/releases/tag/v1.1.1)
[![Downloads](https://img.shields.io/github/downloads/Zar-Manah/Local-Quen4-35B-Apple-M4-Engine/total?color=informational)](https://github.com/Zar-Manah/Local-Quen4-35B-Apple-M4-Engine/releases)
[![Stars](https://img.shields.io/github/stars/Zar-Manah/Local-Quen4-35B-Apple-M4-Engine?style=flat)](https://github.com/Zar-Manah/Local-Quen4-35B-Apple-M4-Engine/stargazers)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Architecture](https://img.shields.io/badge/Model-Qwen4--35B--A3B%20(qwen4exp)-purple.svg)](https://huggingface.co/Qwen/Qwen4-35B-A3B)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-M4%20%26%20M5%20(M1--M3%20ready)-black.svg)](#apple-silicon-compatibility-m1-to-m5)
[![Made with Passion in Spain](https://img.shields.io/badge/Made%20with%20Passion%20in-Spain%20%F0%9F%87%AA%F0%9F%87%B8-red.svg)](https://github.com/Zar-Manah)

**[Quick Start](#quick-start) · [Clean Chat UI](#clean-terminal-chat-ui-v110) · [Benchmarks](#real-device-profile--benchmarks) · [Architecture](#under-the-hood-architecture) · [CLI & Commands](#cli-reference) · [FAQ](#faq) · [Security](#security--privacy)**

**Run `Qwen4-35B-A3B` (`36.01 GB` `Q4_K_M` MoE + Hyper-Connections + PLE + QSA) locally on a 16 GB unified-memory Apple Silicon M4 or M5 Mac — zero swap, zero Python, zero `ggml`, and an ultra-clean color-coded terminal chat UI.**

A `36.01 GB` `Q4_K_M` `Qwen4-35B-A3B` GGUF (`2.25 GiB` hot backbone + `13.11 GiB` `Q5_0` Per-Layer Embeddings + `18.16 GiB` sparse experts across 40 layers, 256 experts, top-8 routing) physically exceeds the entire 16 GB unified memory of base Apple Silicon M4 and M5 machines. Standard GPU/Metal runners (`MLX`, Metal `llama.cpp`) cannot fit a 36 GB model into 16 GB unified VRAM without OOM crashes or severe swap thrashing.

`Local-Quen4-35B-Apple-M4-Engine` solves this from first principles in standalone C++20: it pins only the `~2.25 GiB` active backbone in RAM (`mlock`), isolates the `13.11 GiB` PLE n-gram table and `18.16 GiB` sparse experts behind `MADV_RANDOM` + `F_RDAHEAD=0` NVMe `mmap`, and streams only the active slices asynchronously on demand with **`0.00 MB` swap** up to `131,072` default context (`4,096`-token dynamic KV growth; architecture supports `1M` GGUF positions).

---

## What's New in v1.1.1

* **Official `Qwen4-35B-A3B` Single-File `Q4_K_M` Compatibility:** Added `qwen4exp.nextn_predict_layers` exclusion (skipping unused trailing MTP `blk.40.*` tensors from compute and hot RAM pinning), on-demand Q8_K activation quantization for `Q4_K`/`Q6_K` Hyper-Connection projections, and `F16`/`F32` support for `blk.1.ple_conv1d.weight` — matching the official-weights single-file [`lmstudio-community/Qwen4-35B-A3B-GGUF`](https://huggingface.co/lmstudio-community/Qwen4-35B-A3B-GGUF) (`Qwen4-35B-A3B-Q4_K_M.gguf`).
* **Upstream-First Defaults:** `default_model_path()`, CLI help, docs, and templates now point exclusively to [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`Qwen4-35B-A3B-Q4_K_M.gguf`).

### Previously in v1.1.0

* **Distraction-Free Terminal Chat (`--chat`):** Automatically clears the terminal and scrollback (`\x1b[2J\x1b[3J\x1b[H`) and suppresses startup banners in interactive TTYs — opening straight on `You > `.
* **Zero-Clutter Role Labels:** Replaces raw `<think>` / `</think>` tags on screen with clean `Thinking > ` and `Answer > ` prefixes (skipping `Thinking > ` automatically with `--no-think` or `/effort off`), with blank-line separation before `[prefill=... | decode=...]`.
* **Zero-Cost ANSI Color Palette:** Emits color codes once per section switch (never per token), with zero extra RAM, threads, or decode latency — bold default `You > `, muted gray `Thinking > `, calm slate blue `Answer > `, and muted red status/timing/tool lines. Respects `NO_COLOR`, `TERM=dumb`, and piped stdout/stderr.
* **Built-in `/help` & `MCPU` Override:** Type `/help` inside `--chat` to list all slash commands; build for Apple M1–M3 with `make MCPU=native -j8` without editing `Makefile`.
* **Verified CI & Community Docs:** Added macOS ARM64 GitHub Actions CI, `CONTRIBUTING.md`, `SECURITY.md`, `CHANGELOG.md`, and issue/PR templates. See [CHANGELOG.md](CHANGELOG.md) for full details.

---

## Real-Device Profile & Benchmarks

Measured directly on **16 GB Apple Silicon M4** (4 P-cores + 6 E-cores, `qwen4exp` `Q4_K_M`, `36.01 GB`, `40` layers; `v1.1.1` also passes full header compatibility audit for `lmstudio-community/Qwen4-35B-A3B-GGUF` `Qwen4-35B-A3B-Q4_K_M.gguf`):

| Workload / Resource | Generic GPU / Metal Runners on 16 GB | `Local-Quen4-35B-Apple-M4-Engine` |
|---|---|---|
| **Model Footprint (`36.01 GB` GGUF)** | Exceeds 16 GB VRAM (OOM / heavy swap) | **`2.25 GiB` pinned hot + `31.28 GiB` streamed NVMe** |
| **macOS Swap (`vm.swapusage`)** | Heavy swap thrashing or abort | **`0.00 MB` used (`Swapins: 0, Swapouts: 0`)** |
| **Raw Benchmark (`--bench 512 64`)** | Fails to load / swaps heavily | **`61.13 t/s` prefill (`8.38 s`) / `12.96 t/s` decode (`77.16 ms/tok`)** |
| **Warm Prefix Cache Hit (`--chat` Turn/Tool)** | Re-prefills or crashes under pressure | **`19.74 t/s` prefill (`cached=6568`) / `15.41 t/s` decode** |
| **Model Load Time** | Slow VRAM allocation / OOM | **`0.24 s`** (4-thread hot backbone fault-in) |
| **Self-Test (`--verify-quant`)** | Generic fallback path | **`Q3_K/Q4_K/Q5_0/Q6_K/BF16/Q8_K/F16-GQA + MinP`: PASS** |

---

## Clean Terminal Chat UI (v1.1.0)

Running `--chat` in a terminal opens a clean, distraction-free session with visually distinct roles (zero overhead — colors are switched once per role boundary, never per token):

```text
You > Hey, how are you?

[prefilling 297 tokens (cached=0)...]

Thinking > The user is greeting me casually. I'll respond in a friendly way.

Answer > Hey! I'm doing great, thanks for asking 😊 How's it going with you?

Is there something I can help you with today, or just stopping by to say hi?

[prefill=297 (cached=0) 36.71 t/s | decode=54 10.98 t/s]

You >
```

| Role / Element | Color (ANSI TTY) | Notes |
|---|---|---|
| `You > ` + user input | Default terminal foreground (bold label) | Clean, native readability |
| `Thinking > ` + reasoning | Muted gray (`90`) | Omitted when `--no-think` / `/effort off` |
| `Answer > ` + final reply | Calm slate blue (`38;5;110`) | Separates response clearly from thought |
| `[prefill=...]`, `[tool ...]`, warnings | Muted red (`38;5;131`) | Blank line separated from the reply |

Set `NO_COLOR=1` (or pipe stdout) to disable ANSI escape codes and automatically keep standard plain-text output.

### Interactive Slash Commands

| Command | Action |
|---|---|
| `/help` | List all built-in slash commands |
| `/reset`, `/clear` | Clear conversation history and `KV + DeltaNet + PLE` prefix cache |
| `/think` | Enable reasoning (`effort = high`, default) |
| `/nothink` | Disable reasoning (`effort = off`) |
| `/effort <level>` | Set reasoning effort: `off`, `low`, `high`, or `xhigh` |
| `/tools on`, `/tools off` | Toggle local `write_file`, `read_file`, and `bash` tools |
| `/exit`, `/quit` *(or `exit`, `quit`)* | Exit cleanly and restore terminal colors |
| `Ctrl+C` | Safely interrupt the current reply while keeping the prefix cache intact |

---

## Apple Silicon Compatibility (M1 to M5)

| Chip Family | Support Status | Notes |
|---|---|---|
| **Apple M4** (Base / Pro / Max / Ultra) | **Native Prebuilt Ready** | Release binary target; `-mcpu=apple-m4`, ARM NEON `sdot`, Apple `Accelerate` AMX (`cblas_sgemm` + `vvexpf`), and P/E asymmetric work-stealing. |
| **Apple M5** (and newer M-series) | **Works Out of the Box (Even Faster)** | Runs the prebuilt ARM64 binary directly on 16 GB+ M5 systems where a 36 GB GGUF still exceeds unified RAM — scaling faster with M5 CPU, memory bandwidth, and NVMe throughput. |
| **Apple M1 / M2 / M3** | **Full Architectural Compatibility** | Build from source with `make MCPU=native -j8` (verified automatically by macOS ARM64 CI). |

---

## Quick Start

### Option 1 — Download Prebuilt Binary (`Apple M4 & M5`)

Download [`Local-Quen4-35B-Apple-M4-Engine-v1.1.1-macos-arm64.tar.gz`](https://github.com/Zar-Manah/Local-Quen4-35B-Apple-M4-Engine/releases/tag/v1.1.1) (`~224 KiB` archive with the standalone `~540 KiB` binary, `README.md`, `LICENSE`, and `CHANGELOG.md`), extract it, and verify:

```bash
tar -xzf Local-Quen4-35B-Apple-M4-Engine-v1.1.1-macos-arm64.tar.gz
./Local-Quen4-35B-Apple-M4-Engine --verify-quant
```

*(Optional checksum verification: `shasum -a 256 -c SHA256SUMS.txt`. If downloaded in a browser and Gatekeeper flags it, run `xattr -d com.apple.quarantine ./Local-Quen4-35B-Apple-M4-Engine` once.)*

### Option 2 — Build from Source (`M4 / M5`, or `M1–M3` via `MCPU=native`)

Requires macOS ARM64 with Apple Clang (`xcode-select --install`) and Apple `Accelerate`:

```bash
git clone https://github.com/Zar-Manah/Local-Quen4-35B-Apple-M4-Engine.git
cd Local-Quen4-35B-Apple-M4-Engine

# Apple M4 / M5:
make -j8

# Apple M1 / M2 / M3:
# make MCPU=native -j8

./Local-Quen4-35B-Apple-M4-Engine --verify-quant
```

Expected self-test output:
```text
Local-Quen4-35B-Apple-M4-Engine self-test (Q3_K, Q4_K, Q5_0, Q6_K, BF16, Q8_K, F16-GQA: PASS | JsonParser, ToolArgs, MinP/Penalties: PASS): PASS
```

### Download & Run Official `Qwen4-35B-A3B` (`qwen4exp` Single-File GGUF)

Download the standard single-file `Q4_K_M` quantization of official [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) from [`lmstudio-community/Qwen4-35B-A3B-GGUF`](https://huggingface.co/lmstudio-community/Qwen4-35B-A3B-GGUF) (`36.08 GB`, `Q4_K`/`Q6_K`/`Q5_0`/`BF16`/`F16`/`F32` tensors — 100% matched to our SIMD kernels):

```bash
# Download into ./models/ with Hugging Face CLI
hf download lmstudio-community/Qwen4-35B-A3B-GGUF Qwen4-35B-A3B-Q4_K_M.gguf --local-dir ./models

# Clean interactive agentic terminal chat (tools: write_file / read_file / bash + prefix cache)
./Local-Quen4-35B-Apple-M4-Engine -m ./models/Qwen4-35B-A3B-Q4_K_M.gguf --chat

# Chat-only mode (no local file/shell tools, minimal 22-token system prompt)
./Local-Quen4-35B-Apple-M4-Engine -m ./models/Qwen4-35B-A3B-Q4_K_M.gguf --chat --no-tools

# OpenAI-compatible HTTP/SSE server on 127.0.0.1:8080
./Local-Quen4-35B-Apple-M4-Engine -m ./models/Qwen4-35B-A3B-Q4_K_M.gguf --server --port 8080

# Deterministic prefill & decode micro-benchmark
./Local-Quen4-35B-Apple-M4-Engine -m ./models/Qwen4-35B-A3B-Q4_K_M.gguf --bench 512 64
```

*(If `-m` is omitted, the engine auto-discovers `Qwen4-35B-A3B-Q4_K_M.gguf` in `./`, `./models/`, and `$HOME/Models/`. Note: split multi-shard GGUFs and files using `Q8_0`/`Q4_0` tensor blocks such as `unsloth`'s sharded `UD-*` packs or `bartowski`'s `Q4_K_M` are not currently loaded directly — use a single-file `Q4_K`/`Q6_K`/`Q3_K` `qwen4exp` GGUF like `lmstudio-community/Qwen4-35B-A3B-GGUF`.)*

---

## Under the Hood: Architecture

Zero-dependency C++20 engine (`~540 KiB`, `ggml`-free, Python-free) built specifically for 16 GB Apple Silicon hybrid CPU + NVMe execution:

```mermaid
flowchart LR
    A[GGUF Model mmap] -->|Hot 2.25 GiB Backbone mlock| B[NEON SDOT + Accelerate AMX]
    A -->|13.11 GiB PLE Q5_0 + 18.16 GiB Experts| C[2-Thread Async NVMe Prefetcher + MADV_RANDOM]
    B --> D[4-Stream Hyper-Connections + Layer-1 PLE]
    D --> E[30 Gated DeltaNet Layers]
    D --> F[10 QSA Sparse Attention Layers]
    E --> G[256-Expert MoE Top-8 + Shared Expert]
    F --> G
    C --> G
    G -->|2-Barrier NEON SDOT / AMX| H[M4ThreadPool P/E Work-Stealing]
    H --> I[Clean Color-Coded Terminal Chat / OpenAI HTTP-SSE Server]
```

### Core Engineering Highlights

* **Zero-Swap Streaming (`36.01 GB` in `16 GB` RAM):** Pins only the `2.25 GiB` active backbone (`mlock`), keeps macOS unified GPU memory idle, and streams `13.11 GiB` of `Q5_0` PLE n-gram rows and `18.16 GiB` of sparse experts directly from NVMe (`MADV_RANDOM`, `F_RDAHEAD=0`) via a 2-thread non-blocking `AsyncExpertPrefetcher` (`MADV_WILLNEED` across `gate + up + down`).
* **Cooler Sustained Thermals on Fanless Apple Silicon:** Avoiding continuous Metal/GPU saturation and swap thrashing keeps heat and power draw substantially lower during extended sessions *(formal `powermetrics` comparison planned)*.
* **Exact `qwen4exp` Architecture:**
  * **4-Stream Hyper-Connections (`hc = 4`, `low_rank = 256`):** Grouped per-stream RMSNorm, SiLU gating, and `2 * sigmoid` injection.
  * **Per-Layer Embeddings (`PLE` at layer 1):** `16` n-gram hash heads (`Q5_0`), grouped key/query RMSNorm, signed-sqrt sigmoid gating, and dilated causal Conv1D (`kernel = 4`, `dilation = 3`).
  * **`30` Gated DeltaNet Recurrent Layers:** Native `sigmoid(z)` output gating, L2 Q/K normalization, Conv1D (`k = 4`), and a 2-pass L1-resident (`128x128` = `64 KB`) fused recurrence per value head.
  * **`10` QSA Sparse Full Attention Layers (`kpool = 4`):** Raw key mean-pooling → `index_k_norm` → partial NeoX `IMRoPE` (`sections = [11, 11, 10, 0]`, `n_rot = 64`), Lightning Indexer (`top_k = 2048` cells + unpooled tail), and 8-head batched F16 Flash-GQA decode + AMX prefill.
  * **256-Expert MoE + Gated Shared Expert:** 2-barrier fused ARM NEON `sdot` decode and block-outer multi-token GEMM / `Accelerate` AMX prefill.
* **Persistent Hybrid Prefix Cache (`KV + DeltaNet + PLE`):** Preserves exact `live_tokens` and recurrent/conv checkpoint snapshots across multi-turn chats, tool calls, and `Ctrl+C` interrupts in both `--chat` and `--server`.
* **Hardened Sampler & Parser:** Zero-allocation `top_k` min-heap sampler (`temp`, `top_k`, `top_p`, optional `min_p`, repetition/presence/frequency penalties), strict-EOF `JsonParser`, verbatim tool-argument preservation, and ChatML special-token isolation (`parse_special = false` on user/tool text).

---

## CLI Reference

| Flag | Default | Description |
|---|---|---|
| `-m, --model PATH` | auto-search | Path to `qwen4exp` GGUF file (`./`, `./models/`, `$HOME/Models/`) |
| `--chat` | off | Clean interactive terminal chat with prefix cache and `Ctrl+C` reply interrupt |
| `--tools` / `--no-tools` | `--tools` | Enable or disable local `write_file` / `read_file` / `bash` tools in `--chat` |
| `--server` | off | OpenAI-compatible `/v1/chat/completions` & `/v1/completions` HTTP/SSE server |
| `--host IP` / `--port N` | `127.0.0.1:8080` | Server bind address and port (`--separate-reasoning`, `--verbose`) |
| `-p, --prompt TEXT` | none | Single prompt completion (`--raw` skips ChatML template, `--dump-tokens` prints IDs) |
| `-t, --threads N` | `8` | Asymmetric P/E work-stealing compute worker threads |
| `--prefetch-threads N` | `2` | Async NVMe expert/PLE prefetcher threads (`0` or `--no-prefetch` disables) |
| `-c, --ctx, --ctx-size N` | `131072` | Maximum context length (allocates KV dynamically starting at `4096`) |
| `-n, --max-tokens N` | `-1` (unlimited) | Maximum generated tokens per turn |
| `--temp F` | `0.6` | Sampling temperature (`0` for greedy) |
| `--top-k N` / `--top-p F` / `--min-p F` | `20` / `0.95` / `0.0` | Top-k, nucleus top-p, and optional min-p filters |
| `--repeat-penalty F` | `1.0` | Repetition penalty (also `--presence-penalty`, `--frequency-penalty`, `--repeat-last-n 64`) |
| `--no-think` / `--effort LEVEL` | `high` | Reasoning control: `off`, `low`, `high`, or `xhigh` |
| `--checkpoints N` | `4` | Max in-RAM DeltaNet/PLE prefix checkpoints |
| `--no-warm` / `--no-mlock` | warm + mlock on | Disable startup hot-backbone fault-in or RAM pinning |
| `--bench [N_PP N_TG]` | `512 64` | Deterministic prefill/decode micro-benchmark (`--bench-long CTX` for sparse QSA) |
| `--verify-quant` | off | Built-in SIMD kernel, F16-GQA, `JsonParser`, tool-arg, and sampler self-test |

---

## FAQ

**Can a 36 GB `Qwen4-35B-A3B` model really run on a 16 GB Apple Silicon Mac?**  
Yes. Only `2.25 GiB` of hot backbone weights stay pinned in RAM (`mlock`). The remaining `31.28 GiB` (`Q5_0` PLE n-gram table + sparse MoE experts) stay on NVMe behind `MADV_RANDOM` + `F_RDAHEAD=0` `mmap` and are prefetched on demand, keeping macOS swap at `0.00 MB`.

**Does the new v1.1.0 colored terminal chat slow down generation?**  
No. ANSI escape codes are emitted once per role change (`You >`, `Thinking >`, `Answer >`, status line) — never per token — and rendered natively by the terminal emulator with zero extra RAM, threads, or compute. Measured `--bench 512 64` and `prefill=297` chat checks match `v1.0.0` token-for-token.

**Why does the first `--chat` turn prefill ~291 base tokens before my message?**  
With default `--tools` enabled, the fixed base prompt includes the ChatML header (`22` tokens) plus the `# Tools` block and JSON schemas for `write_file`, `read_file`, and `bash` (`269` tokens). Pass `--no-tools` (or `/tools off`) to drop the base prompt to just `22` tokens.

**Does it work on Apple M1, M2, M3, and M5?**  
Yes. M4 and M5 run the prebuilt release binary directly; M1–M3 build cleanly from source via `make MCPU=native -j8`.

**Is it compatible with OpenAI-API clients and GUIs?**  
Yes. Start `--server --port 8080` to expose `/v1/chat/completions` and `/v1/completions` over HTTP/SSE (add `--separate-reasoning` if your client expects `reasoning_content` separately from `content`).

---

## Security & Privacy

* **100% Local Execution:** Inference, tokenization, prefix caching, and terminal rendering run strictly on-device with zero cloud calls and zero telemetry. `--server` binds to `127.0.0.1` by default.
* **Safe ChatML Isolation & Optional Tools:** User messages and tool outputs are encoded with `parse_special = false` to prevent control-token injection. Local `--chat` tools (`write_file`, `read_file`, `bash`) can be disabled anytime with `--no-tools` or `/tools off`.
* **Clean Repository:** Zero hardcoded user paths, credentials, or device fingerprints. See [SECURITY.md](SECURITY.md).

---

## Contributing & Acknowledgements

* Contributions, benchmarks on M1–M5 hardware, and bug reports are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).
* **GGUF & Block Quantization Specification:** Built cleanly from scratch (`ggml`-free) implementing the open [GGUF](https://github.com/ggerganov/ggml) specification and `Q3_K` / `Q4_K` / `Q5_0` / `Q6_K` / `Q8_K` block formats designed by Georgi Gerganov and contributors.
* **Model Weights:** Official [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`qwen4exp`) and single-file standard GGUF [`lmstudio-community/Qwen4-35B-A3B-GGUF`](https://huggingface.co/lmstudio-community/Qwen4-35B-A3B-GGUF).

---

## License

The `Local-Quen4-35B-Apple-M4-Engine` source code and release binaries are licensed under the [MIT License](LICENSE). Model weights (`Qwen4-35B-A3B` and compatible GGUFs) are separate third-party artifacts governed by their respective upstream licenses.  
**Crafted with passion in Spain 🇪🇸 by [Zar-Manah](https://github.com/Zar-Manah).**
