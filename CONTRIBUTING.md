# Contributing to CGRM-Audio

Thank you for your interest in contributing to **CGRM-Audio**, an open-source deterministic audio coprocessor maintained by **Xue Studios LLC** (`https://xuestudios.com`).

## Development Guidelines

1. **Zero external runtime dependencies:** Keep synthesis, FFT, WAV encoding, and spectrogram rendering 100% pure Rust (`float64`) without requiring FFmpeg, system audio drivers, or system fonts.
2. **Bit-exact determinism:** Repeated renders of the same `AudioSpec` must produce identical PCM `SHA-256` hashes across runs. When parallelizing with `rayon`, always combine outputs in a deterministic index order.
3. **Tests & zero warnings:** Before opening a Pull Request, ensure:
   ```bash
   cargo test
   cargo build --release
   ```
   pass cleanly with zero compiler warnings.
4. **No private or binary clutter:** Never commit local paths, secrets, API keys, or generated `.wav` artifacts outside curated `docs/assets/` previews.

## Pull Request Process

1. Fork the repository and create a focused feature/fix branch.
2. Add unit tests for every new DSP primitive, score syntax rule, or bug fix.
3. Use clear, conventional commit messages (`feat:`, `fix:`, `docs:`, `test:`).

## Licensing & Contributor Agreement

By submitting a Pull Request or other contribution to this repository, you agree that:

1. Your contribution is your original work (or you have the legal right to submit it).
2. Your contribution is licensed under the **Apache License, Version 2.0** (matching `LICENSE`).
3. You grant **Xue Studios LLC** a perpetual, worldwide, non-exclusive, irrevocable license to use, sublicense, distribute, and incorporate your contribution in both open-source releases and commercial/educational software products developed by Xue Studios LLC.
