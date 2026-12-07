# Local-Quen4-35B-Apple-M4-Engine

[![Made with Passion in Spain](https://img.shields.io/badge/Made%20with%20Passion%20in-Spain%20%F0%9F%87%AA%F0%9F%87%B8-red.svg)](https://github.com/Zar-Manah)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Release](https://img.shields.io/badge/Release-v1.0.0-brightgreen.svg)](https://github.com/Zar-Manah/Local-Quen4-35B-Apple-M4-Engine/releases/tag/v1.0.0)
[![Architecture](https://img.shields.io/badge/Model-Qwen4--35B--A3B%20(qwen4exp)-purple.svg)](https://huggingface.co/Qwen/Qwen4-35B-A3B)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-M4%20%26%20M5%20(M1--M3%20ready)-black.svg)](#apple-silicon-compatibility-m1-to-m5)

**The world's best engine for running `Qwen4-35B-A3B` (`qwen4exp` 35B MoE + Hyper-Connections + PLE + QSA) locally on 16 GB unified-memory Apple Silicon M4 & M5 devices using CPU & direct NVMe SSD streaming — running cleanly with zero swap where GPU/Metal runners cannot fit in RAM.**

A `36.01 GB` Q4_K_M `Qwen4-35B-A3B` GGUF (`2.25 GiB` hot backbone + `13.11 GiB` `Q5_0` Per-Layer Embeddings + `18.16 GiB` sparse experts across 40 layers, 256 experts, top-8 routing) physically exceeds the entire 16 GB unified memory of base Apple Silicon M4 and M5 machines. Standard GPU/Metal engines (`MLX`, Metal `llama.cpp`) cannot load a 36 GB model into 16 GB unified VRAM without immediate out-of-memory failures or catastrophic swap thrashing. `Local-Quen4-35B-Apple-M4-Engine` solves this directly from first principles: it pins only the `~2.25 GiB` active backbone in RAM (`mlock`), isolates the `13.11 GiB` PLE hash table and `18.16 GiB` sparse experts behind `MADV_RANDOM` + `F_RDAHEAD=0` NVMe `mmap`, and streams active slices asynchronously on demand with **`0.00 MB` swap** up to `131,072` default context (`4,096`-token dynamic KV growth, architecture supports `1M` GGUF positions).

---

## Real-Device Profile (`Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf`, 16 GB M4)

Measured directly on 16 GB Apple Silicon M4 running interactive `--chat` agentic tool-use sessions:

| Resource / Behavior | Generic GPU / Metal Runners on 16 GB | `Local-Quen4-35B-Apple-M4-Engine` |
|---|---|---|
| **Model Footprint (`36.01 GB` GGUF)** | Exceeds 16 GB VRAM (OOM / heavy swap) | **`2.25 GiB` pinned hot + `31.27 GiB` streamed NVMe** |
| **macOS Swap Usage (`vm.swapusage`)** | Heavy swap thrashing or abort | **`0.00 MB` swap (`Swapins: 0, Swapouts: 0`)** |
| **Warm Prefix Cache Hit (`--chat` Turn/Tool)** | Re-prefills or crashes under memory pressure | **`19.74 t/s` prefill (`cached=6568`) / `15.41 t/s` decode** |
| **Kernel & Sampler Verification (`--verify-quant`)** | Generic fallback path | **`Q3_K/Q4_K/Q5_0/Q6_K/BF16/Q8_K/F16-GQA + MinP`: PASS** |

---

## Apple Silicon Compatibility (M1 to M5)

| Chip Family | Support Status | Notes |
|---|---|---|
| **Apple M4** (Base / Pro / Max / Ultra) | **Native Prebuilt Ready** | Target of the release binary; compiled with `-mcpu=apple-m4`, ARM NEON `sdot`, Apple `Accelerate` AMX (`cblas_sgemm` + `vvexpf`), and P/E asymmetric work-stealing. |
| **Apple M5** (and newer M-series) | **Works Out of the Box (Even Faster)** | Runs the prebuilt ARM64 binary directly on 16 GB+ M5 systems where a 36 GB GGUF still cannot fit in unified RAM — scaling faster with M5 CPU, memory bandwidth, and NVMe throughput. |
| **Apple M1 / M2 / M3** | **Full Architectural Compatibility** | Replace `-mcpu=apple-m4` with `-mcpu=native` in [`Makefile`](Makefile) before running `make -j8`. |

---

## Why It Outperforms Generic Runners on 16 GB

* **Zero-Swap Streaming of a `36.01 GB` Model in `16 GB` RAM:** Pins only the `2.25 GiB` active backbone (`mlock`), keeps macOS unified GPU memory free, and pages `13.11 GiB` of `Q5_0` PLE n-gram tables and `18.16 GiB` of sparse experts directly from NVMe (`MADV_RANDOM`, `F_RDAHEAD=0`) using a 2-thread non-blocking `AsyncExpertPrefetcher` (`MADV_WILLNEED` across `gate + up + down`).
* **Cooler Sustained Thermals on Fanless Apple Silicon:** Unlike Metal/GPU runners that saturate unified GPU cores and memory bandwidth continuously (often heating fanless Apple Silicon systems rapidly even on smaller models), keeping the GPU idle while streaming sparse MoE slices with `0.00 MB` swap avoids sustained GPU power draw and swap-thrashing heat during long sessions *(formal `powermetrics` thermal comparison planned)*.
* **Exact `qwen4exp` Architecture Implementation (`ggml`-Free C++20):**
  * **4-Stream Hyper-Connections (`hc = 4`, `low_rank = 256`):** Grouped per-stream RMSNorm, SiLU gating, and `2 * sigmoid` stream injection.
  * **Per-Layer Embeddings (`PLE` at layer 1):** `16` n-gram hash heads (`Q5_0`), grouped key/query RMSNorm, signed-sqrt sigmoid gating, and dilated causal Conv1D (`kernel = 4`, `dilation = 3`).
  * **`30` Gated DeltaNet Recurrent Layers:** Native `sigmoid(z)` output gating (distinct from Qwen3.5's `silu(z)`), L2 Q/K normalization, Conv1D (`k = 4`), and a 2-pass L1-resident (`128x128` = `64 KB`) fused recurrence per value head.
  * **`10` QSA Sparse Full Attention Layers (`kpool = 4`):** Raw key mean-pooling -> `index_k_norm` -> partial NeoX `IMRoPE` (`sections = [11, 11, 10, 0]`, `n_rot = 64`), Lightning Indexer (`top_k = 2048` cells + unpooled tail), and 8-head batched F16 Flash-GQA decode + AMX prefill.
  * **256-Expert MoE + Gated Shared Expert:** 2-barrier fused ARM NEON `sdot` decode and block-outer multi-token GEMM / `Accelerate` AMX prefill.
* **Persistent Hybrid Prefix Cache (`KV + DeltaNet + PLE`):** Preserves exact `live_tokens` and recurrent/conv checkpoint snapshots across multi-turn chats, tool calls, and `Ctrl+C` interrupts in both `--chat` and `--server`.
* **Built-In Agentic Tool Loop & Hardened Sampler:** Zero-allocation `top_k` *min-heap* sampler (`temp`, `top_k`, `top_p`, optional `min_p`, repetition/presence/frequency penalties), value-owned strict-EOF `JsonParser`, verbatim string-payload preservation for `write_file`/`read_file`/`bash`, and ChatML special-token isolation (`parse_special = false` on user/tool text).

---

## Quick Start

### Option 1 — Download Prebuilt Binary (`Apple M4 & M5`)

Download [`Local-Quen4-35B-Apple-M4-Engine-v1.0.0-macos-arm64.tar.gz`](https://github.com/Zar-Manah/Local-Quen4-35B-Apple-M4-Engine/releases/tag/v1.0.0) (`~219 KiB` compressed archive containing the standalone `~540 KiB` binary, `README.md`, and `LICENSE`), extract it, and run the built-in self-test:

```bash
tar -xzf Local-Quen4-35B-Apple-M4-Engine-v1.0.0-macos-arm64.tar.gz
./Local-Quen4-35B-Apple-M4-Engine --verify-quant
```

*(If downloaded through a web browser and macOS Gatekeeper blocks execution, run `xattr -d com.apple.quarantine ./Local-Quen4-35B-Apple-M4-Engine` once.)*

### Option 2 — Build from Source (`Apple M4 / M5`, or `M1–M3` with `-mcpu=native`)

Requires macOS ARM64 with Apple Clang (`xcode-select --install`) and Apple `Accelerate`:

```bash
git clone https://github.com/Zar-Manah/Local-Quen4-35B-Apple-M4-Engine.git
cd Local-Quen4-35B-Apple-M4-Engine
# On Apple M1 / M2 / M3 Macs, replace -mcpu=apple-m4 -> -mcpu=native in Makefile first
make -j8
./Local-Quen4-35B-Apple-M4-Engine --verify-quant
```

Expected self-test output:
```text
Local-Quen4-35B-Apple-M4-Engine self-test (Q3_K, Q4_K, Q5_0, Q6_K, BF16, Q8_K, F16-GQA: PASS | JsonParser, ToolArgs, MinP/Penalties: PASS): PASS
```

### Download & Run a Compatible `qwen4exp` GGUF Model

Download `Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf` from Hugging Face ([`OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF); standard quantizations of the upstream [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) model are also available at [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)), or use any compatible `qwen4exp` GGUF file:

```bash
# Example download into ./models/ via Hugging Face CLI
hf download OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf --local-dir ./models

# Interactive agentic terminal chat (built-in write_file / read_file / bash tools + live prefix cache)
./Local-Quen4-35B-Apple-M4-Engine -m ./models/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf --chat

# OpenAI-compatible HTTP/SSE server on 127.0.0.1:8080
./Local-Quen4-35B-Apple-M4-Engine -m ./models/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf --server --port 8080

# Raw prefill & decode micro-benchmark
./Local-Quen4-35B-Apple-M4-Engine -m ./models/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf --bench 512 64
```

*(If `-m` is omitted, the engine automatically searches for `Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf` in `./`, `./models/`, and `$HOME/Models/`.)*

---

## Under the Hood: Architecture & CLI Reference

Built as a zero-dependency C++20 engine (`~540 KiB`, `ggml`-free, Python-free) tailored for Apple Silicon hybrid execution:

```mermaid
flowchart LR
    A[GGUF Model mmap] -->|Hot 2.25 GiB Backbone mlock| B[NEON + Accelerate AMX]
    A -->|13.11 GiB PLE Q5_0 + 18.16 GiB Experts| C[2-Thread Async NVMe Prefetcher + MADV_RANDOM]
    B --> D[4-Stream Hyper-Connections + Layer-1 PLE]
    D --> E[30 Gated DeltaNet Layers]
    D --> F[10 QSA Sparse Attention Layers]
    E --> G[256-Expert MoE Top-8 + Shared Expert]
    F --> G
    C --> G
    G -->|2-Barrier NEON SDOT / AMX| H[M4ThreadPool P/E Work-Stealing]
    H --> I[OpenAI HTTP/SSE Server / Agentic Terminal Chat]
```

### CLI Options

* `-m, --model PATH`: Path to `qwen4exp` GGUF file (auto-searches `./`, `./models/`, `$HOME/Models/`).
* `-t, --threads N`: Compute worker threads (default `8`).
* `--prefetch-threads N`: Async NVMe prefetcher threads (`0` disables, default `2`).
* `-c, --ctx, --ctx-size N`: Maximum context length (default `131072`, allocated dynamically from `4096`).
* `-n, --max-tokens N`: Maximum generated tokens (`-1` unlimited, default `-1`).
* `--temp F`: Sampling temperature (`0` for greedy, default `0.6`).
* `--top-k N` / `--top-p F` / `--min-p F`: Top-k (default `20`), nucleus top-p (default `0.95`), optional min-p (default `0.0`).
* `--repeat-penalty F` / `--presence-penalty F` / `--frequency-penalty F` / `--repeat-last-n N`: Optional sampling penalties over recent token window (`64`).
* `--chat` / `--tools` / `--no-tools`: Interactive terminal chat with local `write_file`, `read_file`, and `bash` tools, prefix caching, and safe `Ctrl+C` reply interrupt.
* `--server --host IP --port N`: OpenAI `/v1/chat/completions` and `/v1/completions` HTTP/SSE server (`--separate-reasoning`, `--verbose`).
* `--no-think` / `--effort LEVEL`: Thinking control (`off`, `low`, `high`, `xhigh`).
* `--checkpoints N`: Max in-RAM DeltaNet/PLE prefix checkpoints (default `4`).
* `--no-warm` / `--no-mlock` / `--mlock` / `--pin-hot` / `--no-prefetch`: Memory-pinning & prefetch controls.
* `--bench [N_PP N_TG]` / `--bench-long CTX`: Prefill/decode and long-context sparse QSA micro-benchmarks.
* `--verify-quant`: Run built-in SIMD kernel, JSON parser, tool-arg, and sampler self-test.

---

## Security & Privacy

* **100% Local Execution:** Inference, tokenization, prefix caching, and optional local `--chat` tools (`write_file`, `read_file`, `bash` — disable with `--no-tools`) execute strictly on-device with zero cloud calls and zero telemetry. `--server` binds to `127.0.0.1` by default.
* **Clean Repository:** Zero hardcoded user directories, credentials, or device fingerprints.

---

## Acknowledgements

* **GGUF & Block Quantization Specification:** Built cleanly from scratch (`ggml`-free) implementing the open [GGUF](https://github.com/ggerganov/ggml) specification and `Q3_K` / `Q4_K` / `Q5_0` / `Q6_K` / `Q8_K` block formats designed by Georgi Gerganov and contributors.
* **Model Weights:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`qwen4exp`), community GGUF [`OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF), and standard GGUFs [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).

---

## License

The `Local-Quen4-35B-Apple-M4-Engine` source code and release binaries are licensed under the [MIT License](LICENSE). Model weights (`Qwen4-35B-A3B` and compatible GGUFs) are separate third-party artifacts governed by their respective upstream licenses.  
**Crafted with passion in Spain 🇪🇸 by [Zar-Manah](https://github.com/Zar-Manah).**
