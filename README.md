# CGRM-Audio

> **Deterministic `float64` mathematical audio synthesis, symphonic multi-track score engine, acoustic physics DSL, and STFT spectrogram visualizer for LLMs.**

`CGRM-Audio` is a standalone, zero-eval, pure-Rust audio coprocessor designed to plug into LLM pipelines (including `CGRM-Lab`, MCP servers, or standalone CLIs). Instead of running a multi-gigabyte diffusion audio model, an LLM emits a compact JSON score or acoustic formula (`~250–450` tokens), and `CGRM-Audio` compiles it deterministically in IEEE-754 `float64` into:

1. **Bit-exact stereo 16-bit PCM `.wav`** (SHA-256 verified across runs and platforms).
2. **Dual-panel `1600×900` scientific `.png`** (Stereo Time-Domain Oscilloscope + Radix-2 FFT STFT Spectrogram).
3. **Acoustic Diagnostics JSON** (`duration_s`, `peak_db`, `rms_db`, `dominant_freq_hz`, `silence_pct`, `clipped_samples`, `stereo_corr`, `sha256`, `render_ms`) acting as deterministic "ears" for text-only LLMs.

## Architecture (2-Layer Hybrid)

1. **Symbolic Score & Patch JSON IR (`score.rs`)**
   - Compact Strudel/MML-inspired notation: `"D3:2 [D3,F3,A3]:4@0.65 ~:1 timpani:1"`, explicit Hz pitches (`"440Hz:2"`), multi-track time offsets (`start_beat`), stereo panning, and repeat counts.
2. **5 Pure-Math Deterministic Rust DSP Engines (`synth.rs`, `math_dsl.rs`)**
   - `subtractive`: Band-limited polyBLEP (`saw`/`square`/`tri`/`sine`) + 2-pole Chamberlin SVF resonant lowpass + 3-voice stereo unison detune (symphonic strings, cello, brass, pads).
   - `fm`: 2-operator FM synthesis with exponential index decay (electric piano, celesta, bells, warm bass).
   - `karplus`: Physical Karplus-Strong fractional-delay plucked string synthesis (concert harp, guitar, pizzicato).
   - `percussion`: Physical percussion models (`kick`, `snare`, `hihat`, `clap`, `timpani`).
   - `math`: Zero-eval bounded `float64` formula compiler `t -> (l, r)` with deterministic `noise(x,y)` and `fbm(x,y)` for exact acoustic physics (Doppler propagation, beating, Fourier harmonic series, procedural rain/ocean).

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

## License

MIT License — Xue Studios (`JXUE0`).
