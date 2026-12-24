# Contributing

Thank you for helping improve `Local-Quen4-35B-Apple-M4-Engine`!

## Guiding Principles

1. **Zero-Swap 16 GB Budget First:** Changes must preserve the strict separation between the pinned hot backbone (`mlock`) and cold NVMe-streamed tensors (`MADV_RANDOM` + `F_RDAHEAD=0`).
2. **Zero External Dependencies:** Keep the engine pure C++20 targeting Apple Clang, ARM NEON, and Apple `Accelerate` (`ggml`-free, Python-free).
3. **Measurable, Zero-Regression Performance:** Any change affecting inference hot paths should include before/after numbers from `--bench 512 64` (and `--bench-long` when touching QSA sparse attention).
4. **Clean Terminal UX:** Avoid extra allocations or background threads in the interactive chat loop; respect `NO_COLOR`, `TERM=dumb`, and non-TTY pipes.

## Local Build & Verification

```bash
# Apple M4 / M5 (default)
make clean && make -j8

# Apple M1 / M2 / M3
make clean && make MCPU=native -j8

# Mandatory self-test (quantization kernels, F16-GQA, JsonParser, ToolArgs, MinP/Penalties)
./Local-Quen4-35B-Apple-M4-Engine --verify-quant
```

If you modify performance-critical paths and have a compatible `qwen4exp` GGUF locally, also run:

```bash
./Local-Quen4-35B-Apple-M4-Engine -m ./models/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf --bench 512 64
```

## Pull Requests

- Keep changes focused and write commit messages, code comments, and documentation in English.
- Ensure CI passes on macOS ARM64 before requesting review.
- Do not include hardcoded local paths, secrets, tokens, or personal device identifiers.
