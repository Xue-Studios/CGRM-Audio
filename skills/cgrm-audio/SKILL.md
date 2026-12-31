---
name: cgrm-audio
description: Compose deterministic float64 symphonic music, procedural soundscapes, and exact acoustic physics demonstrations (Doppler pass-by, beats, harmonics) using the CGRM-Audio JSON IR.
---

# CGRM-Audio Composition & Acoustics Skill

Use `cgrm-audio` to synthesize deterministic stereo `.wav` audio, `1600x900` time-domain waveform + STFT spectrogram `.png` diagrams, and acoustic FFT diagnostics from compact JSON.

## JSON Schema

```json
{
  "title": "Short English Title",
  "bpm": 96,
  "sample_rate": 44100,
  "duration_s": null,
  "reverb": 0.32,
  "tracks": [
    {
      "name": "strings",
      "synth": {
        "engine": "subtractive",
        "waveform": "saw",
        "cutoff_hz": 1900,
        "resonance": 0.9,
        "detune_cents": 12,
        "adsr": { "attack": 0.22, "decay": 0.3, "sustain": 0.8, "release": 0.7 }
      },
      "pattern": "[D3,F3,A3]:4@0.65 [Bb2,D3,F3]:4@0.6 [C3,E3,G3]:4@0.65 [A2,C#3,E3]:4@0.68",
      "start_beat": 0.0,
      "repeat": 1,
      "gain": 0.45,
      "pan": 0.15
    }
  ]
}
```

## Five Engines
- `subtractive`: `saw` / `square` / `tri` / `sine` + SVF filter + `detune_cents` unison -> orchestral strings, cello, brass, warm pads.
- `fm`: `fm_ratio`, `fm_index`, `fm_decay` -> electric piano, celesta, bells, bass.
- `karplus`: `cutoff_hz`, `damping` (`0.97..0.999`) -> acoustic harp, guitar, pizzicato.
- `percussion`: `kick`, `snare`, `hihat`, `clap`, `tom`, `timpani`. Drums go only here, and notes only in the other engines.
- `math`: safe `float64` formula in `"math_code"` computing stereo `l` and `r` from `t`, `dur`, `sr`, `pi`, `tau`, `sin`, `cos`, `exp`, `sqrt`, `hypot`, `clamp`, `mix`, `smoothstep`, `noise(x,y)`, `fbm(x,y)`. Always set `"duration_s"` when using only `math` tracks.

## Limits
- A chord needs brackets, `[C4,E4,G4]:2`. Without them, `C4,E4,G4:2` is three notes in a row, and `warnings` says so.
- Up to 60 s, 24 tracks, `bpm` 30 to 300, `sample_rate` 22050, 44100 or 48000, `repeat` 1 to 32. Outside them, and with a misspelt field, the answer is an error.
- In `math_code` every variable needs a value before it is used and names are case-sensitive. Nothing is kept between samples: write phases from `t` (`sin(tau * 440 * t)`), never `phi += ...`.
- In `math_code`, write every product with `*`, end with `l = ...; r = ...`, and write a range as `(1 < t) * (t < 2)`. `//` starts a comment. A tone that the file can't hold (above half the sample rate) is an error.
- Velocity goes from 0 to 1, `gain` from 0 to 2, `pan` from -1 to 1, `reverb` from 0 to 0.65. Without `reverb`, music gets 0.22 and a piece made only of formulas gets none, so that its levels are exact.

## Reading the report
- `warnings` first: what was turned down, cut, left out or could not be computed. Empty means that the sound is the one asked for.
- `dominant_freq_hz` is the strongest line of the spectrum. `dominant_source` says if it is a note that was played or a harmonic of one.
- `score_end_s` is where the last note ends. `duration_s` also holds its tail and the echo.
- `clipped_samples` above 0 means that the wave was cut: lower the amplitude.
