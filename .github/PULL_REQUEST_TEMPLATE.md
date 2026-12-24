## Summary
Describe the change clearly and concisely.

## Checklist
- [ ] Clean build with zero warnings (`make -j8` or `make MCPU=native -j8`)
- [ ] Self-test passes (`./Local-Quen4-35B-Apple-M4-Engine --verify-quant`)
- [ ] Zero impact on `0.00 MB` swap / 16 GB unified-memory budget (or verified with `vm.swapusage`)
- [ ] Documentation updated (`README.md` / `CHANGELOG.md`) if user-facing behavior changed
- [ ] No hardcoded personal paths, credentials, or device fingerprints
