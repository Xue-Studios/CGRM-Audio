# CGRM-Audio

> **Deterministic `float64` mathematical audio synthesis, symphonic multi-track score engine, acoustic physics DSL, and STFT spectrogram visualizer for LLMs.**

`CGRM-Audio` is a standalone, zero-eval, pure-Rust audio coprocessor built by **Xue Studios LLC** to plug cleanly into any local or cloud LLM pipeline (including `CGRM-Lab`, MCP servers, or standalone CLIs). Instead of running a multi-gigabyte diffusion audio model, an LLM emits a compact JSON score or acoustic formula (`~250–450` tokens), and `CGRM-Audio` compiles it deterministically in IEEE-754 `float64` into:

1. **Bit-exact stereo 16-bit PCM `.wav`** (the same `SHA-256` on every run).
2. **Dual-panel `1600×900` scientific `.png`** (Stereo Time-Domain Oscilloscope + Radix-2 FFT STFT Spectrogram).
3. **Acoustic Diagnostics JSON + `CGRM-Sci` SI Handoff** (`duration_s`, `peak_db`, `rms_db`, `dc_offset_l/r`, `dc_offset_warning`, `dominant_freq_hz`, `top_peaks_hz`, `spectral_centroid_hz`, `silence_pct`, `clipped_samples`, `stereo_corr`, `sha256`, `sci_handoff` with `Hz`, `m` wavelength in air, `dBFS`, `s`) acting as deterministic "ears" for text-only LLMs.
4. **v0.2.0 Spectral Purity & Resilient Parser:** Linear headroom normalization up to `4.0×` peak (eliminating phantom `tanh` odd harmonics in pure physics sine waves), soft-knee safety limiting for math singularities, bracket-aware chord tokenizer (`[C4, E4, G4]:2`, `[C4:2,E4:2]`, `[D2:2][F2:2]`), and automatic DC-offset detection.
5. **No silent changes:** An unknown engine, waveform or field, a value out of range or a variable without a value is an error that says what is allowed. `clipped_samples` counts every sample whose shape was cut, and `warnings` lists whatever was changed: a mix turned down, a score longer than `duration_s`, a division by zero in a formula.

---

## Visual Showcase (100% Pure-Rust Output)

### Sound Travel & Acoustic Doppler Pass-By (`f₀ = 440 Hz`, `v = 65 m/s`, `c = 343 m/s`)
Exact retarded time of a moving source, solved in closed form. Left (cyan) → Right (amber) stereo propagation and 4 harmonic S-curves, from `~543 Hz` as it approaches down to `~370 Hz` as it leaves:

![Sound Travel and Doppler Pass-By Spectrogram](docs/assets/doppler.png)

### Acoustic Beats (`440 + 444 Hz`) & 7-Step Fourier Harmonic Series
16 exact `4 Hz` interference beats (`0–4 s`) transitioning into a progressive 7-harmonic Fourier staircase (`220–1540 Hz`, `42.5 ms` CPU render):

![Acoustic Beats and Fourier Series Spectrogram](docs/assets/beats_harmonics.png)

### Multi-Track Chamber Symphony in D Minor (5 Layered Instruments + Schroeder Reverb)
Cello bass, 3-voice unison symphonic strings, FM celesta melody, Karplus-Strong plucked harp, and timpani (`14.79 s` stereo rendered in `84.3 ms`):

![Chamber Symphony in D Minor Spectrogram](docs/assets/symphony.png)

### Procedural `fbm` Rain & Karplus-Strong Plucked Harp
Continuous stereo fractal noise rain ambience layered with physical Karplus-Strong plucked strings (`11.50 s` rendered in `85.2 ms`):

![Procedural Rain and Karplus-Strong Harp Spectrogram](docs/assets/rain_harp.png)

---

## Architecture (2-Layer Hybrid)

1. **Symbolic Score & Patch JSON IR (`src/score.rs`)**
   - Compact Strudel/MML-inspired notation: `"D3:2 [D3,F3,A3]:4@0.65 ~:1 timpani:1"`, explicit Hz pitches (`"440Hz:2"`), multi-track time offsets (`start_beat`), stereo panning, and repeat counts.
2. **5 Pure-Math Deterministic Rust DSP Engines (`src/synth.rs`, `src/math_dsl.rs`)**
   - `subtractive`: Band-limited polyBLEP (`saw`/`square`/`tri`/`sine`) + 2-pole Chamberlin SVF resonant lowpass + 3-voice stereo unison detune (symphonic strings, cello, brass, pads).
   - `fm`: 2-operator FM synthesis with exponential index decay (electric piano, celesta, bells, warm bass).
   - `karplus`: Physical Karplus-Strong fractional-delay plucked string synthesis (concert harp, guitar, pizzicato).
   - `percussion`: Physical percussion models (`kick`, `snare`, `hihat`, `clap`, `tom`, `timpani`).
   - `math`: Zero-eval bounded `float64` formula compiler `t -> (l, r)` with deterministic `noise(x,y)` and `fbm(x,y)` for exact acoustic physics.

## Quick Start

```bash
cargo test
cargo build --release

# Render built-in presets (.wav + 1600x900 waveform/spectrogram .png + JSON diagnostics)
./target/release/cgrm-audio preset symphony --wav renders/symphony.wav --png renders/symphony.png
./target/release/cgrm-audio preset doppler --wav renders/doppler.wav --png renders/doppler.png
./target/release/cgrm-audio preset beats_harmonics --wav renders/beats_harmonics.wav --png renders/beats_harmonics.png
./target/release/cgrm-audio preset rain_harp --wav renders/rain_harp.wav --png renders/rain_harp.png

# Render custom LLM JSON spec
./target/release/cgrm-audio render --in examples/doppler.json --wav out.wav --png out.png

# Print compact LLM system prompt
./target/release/cgrm-audio spec
```

## Benchmarks & Determinism

- **Release binary:** `~694 KB` standalone pure Rust (`0` external audio, FFmpeg, or font dependencies).
- **Render speed (stereo `44.1 kHz / 16-bit PCM`, CPU):**
  - 5-track Chamber Symphony (`14.79 s` + Schroeder reverb): **`~84 ms`** (~175× faster than real time)
  - Exact Doppler Pass-By (`6.00 s`, 4 harmonic partials): **`~24 ms`** (~250× faster than real time)
  - Acoustic Beats + 7-step Fourier Series (`8.00 s`): **`~42 ms`**
- **Bit-exact reproducibility:** Identical `SHA-256` across repeated renders (`clipped_samples = 0`).
- **Small local LLM compatibility:** Zero-shot tested with 3B–7B local models emitting `~300–650` tokens of JSON IR.

## Governance, Security & License

- **License:** [Apache License, Version 2.0](LICENSE) — see [NOTICE](NOTICE).
- **Security:** See [SECURITY.md](SECURITY.md) (`security@xuestudios.com`).
- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

Copyright 2026 **Xue Studios LLC** ([xuestudios.com](https://xuestudios.com)).
