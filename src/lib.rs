//! CGRM-Audio: Deterministic pure-Rust mathematical audio synthesis,
//! symphonic composition engine, acoustic physics DSL, and STFT spectrogram renderer.

pub mod engine;
pub mod math_dsl;
pub mod score;
pub mod synth;
pub mod viz;

pub use engine::{render_audio, AudioDiagnostics, AudioSpec, RenderedAudio, TrackSpec};
pub use synth::{Adsr, SynthParams};
pub use viz::render_audio_viz_png;

/// Compact system prompt (<400 tokens) teaching any local or cloud LLM to emit
/// valid deterministic `CGRM-Audio` JSON compositions and acoustic physics demos.
pub const LLM_AUDIO_SYSTEM_PROMPT: &str = r#"You are a deterministic scientific audio composer & acoustic physicist using CGRM-Audio.
Output ONLY a valid JSON object matching this schema (no prose outside JSON):
{
  "title": "Short English Title",
  "bpm": 96,
  "sample_rate": 44100,
  "duration_s": null,
  "reverb": 0.30,
  "tracks": [
    {
      "name": "strings",
      "synth": {
        "engine": "subtractive",
        "waveform": "saw",
        "cutoff_hz": 1800,
        "resonance": 0.9,
        "detune_cents": 12,
        "adsr": {"attack": 0.18, "decay": 0.3, "sustain": 0.8, "release": 0.6}
      },
      "pattern": "[D3,F3,A3]:4@0.65 [Bb2,D3,F3]:4@0.6 [C3,E3,G3]:4@0.65 [A2,C#3,E3]:4@0.68",
      "start_beat": 0.0,
      "repeat": 1,
      "gain": 0.48,
      "pan": 0.0
    },
    {
      "name": "physics_demo",
      "synth": { "engine": "math" },
      "math_code": "s = 0.6 * sin(tau * 440 * t) * exp(-2 * t); l = s; r = s",
      "gain": 0.8,
      "pan": 0.0
    }
  ]
}
Engines:
- "subtractive": saw|square|tri|sine + polyBLEP + SVF filter + stereo unison (`detune_cents`) -> orchestral strings, brass, pads, bass.
- "fm": 2-op FM (`fm_ratio`, `fm_index`, `fm_decay`) -> electric piano, bells, marimba, harp.
- "karplus": physical plucked string (`cutoff_hz`, `damping` 0.97..0.999) -> acoustic harp, guitar, pizzicato.
- "percussion": pattern tokens `kick`, `snare`, `hihat`, `clap`, `tom`, `timpani`. Drums go only here, notes only in the other engines.
- "math": MUST include `"math_code"` string computing stereo `l` and `r` from `t`, `dur`, `sr`, `pi`, `tau`, `sin`, `cos`, `exp`, `sqrt`, `hypot`, `max`, `min`, `step`, `clamp`, `mix`, `smoothstep`, `noise(x,y)`, `fbm(x,y)`. Set `"duration_s"` when using math tracks.
Pattern tokens: `NOTE:BEATS@VEL` (`D4:1`, a chord is in BRACKETS with commas `[C3,Eb3,G3]:4@0.65`, a melody is separated by spaces `C4:1 E4:1`, rest `~:0.5`, Hz `440Hz:2`). BEATS and VEL go after the bracket of a chord; VEL is 0 to 1. `gain` 0 to 2, `pan` -1 to 1, `reverb` 0 to 0.65, `sustain` 0 to 1, times in seconds.
STRICT RULES:
1. Inside `"pattern"`, NEVER write prose descriptions (like "arpeggio" or "melody"). Write ONLY concrete note/chord/rest tokens (`[C3,Eb3,G3]:4@0.65`).
2. Inside `"math_code"`, audible tones MUST multiply the envelope by an oscillator (e.g. `sin(tau * 440 * t)`). For stereo panning, ALWAYS MULTIPLY `l = s * pan_l; r = s * pan_r` (NEVER add pan to `s`, which creates DC offset!). For a source passing at speed `v` and distance `d`, use the time the sound left it: `ts = t - t_pass; te = (c*c*ts - sqrt(c*c*v*v*ts*ts + (c*c - v*v)*d*d)) / (c*c - v*v); x = v*te; phi = tau * f0 * te`.
3. Every variable needs a value before it is used, and names are case-sensitive. Nothing is kept from one sample to the next: write phases from `t`, never `phi += ...`. Write every product with `*`, end with `l = ...; r = ...`, and join ranges as `(1 < t) * (t < 2)`. `//` starts a comment.
4. After rendering, read `warnings`: it says what was changed, cut or could not be computed."#;

pub fn list_presets() -> &'static [&'static str] {
    &["symphony", "doppler", "beats_harmonics", "rain_harp"]
}

/// Built-in deterministic showcase presets demonstrating symphonic layering,
/// sound propagation (Doppler), acoustic wave physics, and procedural ambience.
pub fn preset_spec(name: &str) -> Result<AudioSpec, String> {
    match name.to_ascii_lowercase().as_str() {
        "symphony" => Ok(AudioSpec {
            title: "CHAMBER SYMPHONY IN D MINOR (5-TRACK)".into(),
            bpm: 92.0,
            sample_rate: 44_100,
            duration_s: None,
            tuning_a4: 440.0,
            reverb: Some(0.36),
            tracks: vec![
                // Track 1: Deep Bowed Cello / Contrabass foundation (enters beat 0)
                TrackSpec {
                    name: "cello_bass".into(),
                    synth: SynthParams {
                        engine: "subtractive".into(),
                        waveform: "saw".into(),
                        cutoff_hz: 620.0,
                        resonance: 1.0,
                        detune_cents: 6.0,
                        adsr: Adsr { attack: 0.14, decay: 0.25, sustain: 0.82, release: 0.55 },
                        ..Default::default()
                    },
                    pattern: Some("D2:4@0.85 Bb1:4@0.8 G1:4@0.82 A1:4@0.88".into()),
                    math_code: None,
                    start_beat: 0.0,
                    repeat: 1,
                    gain: 0.55,
                    pan: -0.25,
                },
                // Track 2: Lush 3-Voice Unison Symphonic Strings Chords (enters beat 0)
                TrackSpec {
                    name: "symphonic_strings".into(),
                    synth: SynthParams {
                        engine: "subtractive".into(),
                        waveform: "saw".into(),
                        cutoff_hz: 2100.0,
                        resonance: 0.85,
                        detune_cents: 13.0,
                        adsr: Adsr { attack: 0.28, decay: 0.35, sustain: 0.78, release: 0.85 },
                        ..Default::default()
                    },
                    pattern: Some(
                        "[D3,F3,A3,D4]:4@0.65 [Bb2,D3,F3,Bb3]:4@0.62 [G2,Bb2,D3,G3]:4@0.65 [A2,C#3,E3,A3]:4@0.7"
                            .into(),
                    ),
                    math_code: None,
                    start_beat: 0.0,
                    repeat: 1,
                    gain: 0.42,
                    pan: 0.18,
                },
                // Track 3: Expressive FM Piano / Celesta Counter-Melody (enters beat 2)
                TrackSpec {
                    name: "fm_melody".into(),
                    synth: SynthParams {
                        engine: "fm".into(),
                        fm_ratio: 2.0,
                        fm_index: 2.2,
                        fm_decay: 3.4,
                        adsr: Adsr { attack: 0.008, decay: 0.28, sustain: 0.38, release: 0.65 },
                        ..Default::default()
                    },
                    pattern: Some(
                        "A4:1 F4:0.5 E4:0.5 D4:1 F4:1 G4:1 Bb4:1 A4:0.5 G4:0.5 F4:1 \
                         G4:1 Bb4:1 D5:1 C5:0.5 Bb4:0.5 A4:1 G4:0.5 F4:0.5 E4:1 A4:1 D5:2@0.95"
                            .into(),
                    ),
                    math_code: None,
                    start_beat: 2.0,
                    repeat: 1,
                    gain: 0.46,
                    pan: 0.32,
                },
                // Track 4: Plucked Harp Arpeggio (Karplus-Strong physical string, enters beat 0)
                TrackSpec {
                    name: "karplus_harp".into(),
                    synth: SynthParams {
                        engine: "karplus".into(),
                        cutoff_hz: 3600.0,
                        damping: 0.9968,
                        adsr: Adsr { attack: 0.004, decay: 0.2, sustain: 0.5, release: 0.75 },
                        ..Default::default()
                    },
                    pattern: Some(
                        "D4:0.5 F4:0.5 A4:0.5 D5:0.5 A4:0.5 F4:0.5 D4:0.5 A3:0.5 \
                         Bb3:0.5 D4:0.5 F4:0.5 Bb4:0.5 F4:0.5 D4:0.5 Bb3:0.5 F3:0.5 \
                         G3:0.5 Bb3:0.5 D4:0.5 G4:0.5 D4:0.5 Bb3:0.5 G3:0.5 D3:0.5 \
                         A3:0.5 C#4:0.5 E4:0.5 A4:0.5 E4:0.5 C#4:0.5 A3:0.5 E3:0.5"
                            .into(),
                    ),
                    math_code: None,
                    start_beat: 0.0,
                    repeat: 1,
                    gain: 0.34,
                    pan: -0.42,
                },
                // Track 5: Orchestral Timpani punctuation (enters beat 0)
                TrackSpec {
                    name: "timpani".into(),
                    synth: SynthParams { engine: "percussion".into(), ..Default::default() },
                    pattern: Some(
                        "timpani:3@0.85 timpani:1@0.55 timpani:3@0.8 timpani:1@0.5 \
                         timpani:2@0.82 timpani:2@0.65 timpani:2@0.88 timpani:2@0.95"
                            .into(),
                    ),
                    math_code: None,
                    start_beat: 0.0,
                    repeat: 1,
                    gain: 0.56,
                    pan: -0.1,
                },
            ],
        }),

        "doppler" => Ok(AudioSpec {
            title: "SOUND TRAVEL & DOPPLER PASS-BY (F0=440HZ V=65M/S C=343M/S)".into(),
            bpm: 100.0,
            sample_rate: 44_100,
            duration_s: Some(6.0),
            tuning_a4: 440.0,
            reverb: Some(0.05),
            tracks: vec![TrackSpec {
                name: "doppler_source".into(),
                synth: SynthParams { engine: "math".into(), ..Default::default() },
                pattern: None,
                // Exact retarded time: the sound heard at t left the source at te, with te + r(te)/c = t.
                // Source moves along x(t) = v*(t - 3.0) with v = 65 m/s, lateral offset d = 16 m, c = 343 m/s.
                // Heard frequency: f0 / (1 + v*x/(c*r)) at te -> from 543 Hz down to 370 Hz.
                // (Using r at t instead of te gives a moving listener: 523 Hz to 357 Hz.)
                // 3 harmonic partials (1f, 2f, 3f) make the S-shaped Doppler curve unmistakable in the spectrogram.
                math_code: Some(
                    "v = 65.0; d = 16.0; c = 343.0; \
                     ts = t - 3.0; \
                     te = (c * c * ts - sqrt(c * c * v * v * ts * ts + (c * c - v * v) * d * d)) / (c * c - v * v); \
                     x = v * te; \
                     r = hypot(x, d); \
                     phi = tau * 440.0 * te; \
                     att = (d / r) ** 0.72; \
                     horn = 0.62 * sin(phi) + 0.28 * sin(2.0 * phi) + 0.14 * sin(3.0 * phi) + 0.07 * sin(4.0 * phi); \
                     env = smoothstep(0.0, 0.25, t) * (1.0 - smoothstep(5.6, 6.0, t)); \
                     sig = horn * att * env * 0.95; \
                     pan = clamp(x / 70.0, -0.95, 0.95); \
                     l = sig * sqrt(0.5 * (1.0 - pan)); \
                     r = sig * sqrt(0.5 * (1.0 + pan))"
                        .into(),
                ),
                start_beat: 0.0,
                repeat: 1,
                gain: 1.0,
                pan: 0.0,
            }],
        }),

        "beats_harmonics" => Ok(AudioSpec {
            title: "ACOUSTIC BEATS (440+444HZ) & FOURIER HARMONIC SERIES".into(),
            bpm: 100.0,
            sample_rate: 44_100,
            duration_s: Some(8.0),
            tuning_a4: 440.0,
            reverb: Some(0.08),
            tracks: vec![TrackSpec {
                name: "wave_physics".into(),
                synth: SynthParams { engine: "math".into(), ..Default::default() },
                pattern: None,
                // 0..4s: Pure acoustic beating (440 Hz + 444 Hz -> 4 Hz amplitude beats clearly visible in waveform!)
                // 4..8s: Progressive Fourier harmonic staircase (220, 440, 660, 880, 1100, 1320, 1540 Hz)
                math_code: Some(
                    "g_beat = smoothstep(0.0, 0.15, t) * (1.0 - smoothstep(3.75, 4.0, t)); \
                     b_sig = 0.45 * (sin(tau * 440.0 * t) + sin(tau * 444.0 * t)); \
                     u = max(0.0, t - 4.0); \
                     g_f = smoothstep(3.95, 4.1, t) * (1.0 - smoothstep(7.75, 8.0, t)); \
                     h1 = sin(tau * 220.0 * t); \
                     h2 = 0.65 * sin(tau * 440.0 * t) * smoothstep(0.45, 0.6, u); \
                     h3 = 0.50 * sin(tau * 660.0 * t) * smoothstep(1.0, 1.15, u); \
                     h4 = 0.40 * sin(tau * 880.0 * t) * smoothstep(1.55, 1.7, u); \
                     h5 = 0.32 * sin(tau * 1100.0 * t) * smoothstep(2.1, 2.25, u); \
                     h6 = 0.25 * sin(tau * 1320.0 * t) * smoothstep(2.65, 2.8, u); \
                     h7 = 0.20 * sin(tau * 1540.0 * t) * smoothstep(3.15, 3.3, u); \
                     f_sig = 0.42 * (h1 + h2 + h3 + h4 + h5 + h6 + h7); \
                     l = g_beat * b_sig + g_f * f_sig; \
                     r = g_beat * (0.45 * (sin(tau * 440.0 * t) + sin(tau * 444.0 * t + 0.15))) + g_f * f_sig"
                        .into(),
                ),
                start_beat: 0.0,
                repeat: 1,
                gain: 0.95,
                pan: 0.0,
            }],
        }),

        "rain_harp" => Ok(AudioSpec {
            title: "PROCEDURAL FBM RAIN & KARPLUS-STRONG PLUCKED HARP".into(),
            bpm: 84.0,
            sample_rate: 44_100,
            duration_s: Some(11.5),
            tuning_a4: 440.0,
            reverb: Some(0.42),
            tracks: vec![
                // Track 1: Deterministic procedural fbm stereo rain ambience
                TrackSpec {
                    name: "fbm_rain".into(),
                    synth: SynthParams { engine: "math".into(), ..Default::default() },
                    pattern: None,
                    math_code: Some(
                        "env = smoothstep(0.0, 1.2, t) * (1.0 - smoothstep(10.0, 11.5, t)); \
                         swell = 0.65 + 0.35 * sin(0.6 * t); \
                         rl = (0.55 * noise(t * 2200.0, 1.3) + 0.45 * fbm(t * 680.0, 3.7)) * swell * env * 0.22; \
                         rr = (0.55 * noise(t * 2200.0, 9.1) + 0.45 * fbm(t * 680.0, 12.4)) * swell * env * 0.22; \
                         l = rl; r = rr"
                            .into(),
                    ),
                    start_beat: 0.0,
                    repeat: 1,
                    gain: 0.85,
                    pan: 0.0,
                },
                // Track 2: Karplus-Strong acoustic harp arpeggios
                TrackSpec {
                    name: "harp".into(),
                    synth: SynthParams {
                        engine: "karplus".into(),
                        cutoff_hz: 3200.0,
                        damping: 0.9972,
                        adsr: Adsr { attack: 0.004, decay: 0.2, sustain: 0.5, release: 0.9 },
                        ..Default::default()
                    },
                    pattern: Some(
                        "A3:0.5 E4:0.5 A4:0.5 B4:0.5 C5:0.5 B4:0.5 A4:0.5 E4:0.5 \
                         F3:0.5 C4:0.5 F4:0.5 G4:0.5 A4:0.5 G4:0.5 F4:0.5 C4:0.5 \
                         C3:0.5 G3:0.5 C4:0.5 E4:0.5 G4:0.5 E4:0.5 C4:0.5 G3:0.5 \
                         G3:0.5 D4:0.5 G4:0.5 B4:0.5 D5:0.5 B4:0.5 G4:0.5 D4:0.5"
                            .into(),
                    ),
                    math_code: None,
                    start_beat: 0.5,
                    repeat: 1,
                    gain: 0.52,
                    pan: -0.22,
                },
                // Track 3: Warm atmospheric pad
                TrackSpec {
                    name: "warm_pad".into(),
                    synth: SynthParams {
                        engine: "subtractive".into(),
                        waveform: "tri".into(),
                        cutoff_hz: 1100.0,
                        resonance: 0.75,
                        detune_cents: 10.0,
                        adsr: Adsr { attack: 0.6, decay: 0.4, sustain: 0.75, release: 1.2 },
                        ..Default::default()
                    },
                    pattern: Some("[A2,E3,C4]:4@0.55 [F2,C3,A3]:4@0.55 [C3,G3,E4]:4@0.55 [G2,D3,B3]:4@0.55".into()),
                    math_code: None,
                    start_beat: 0.5,
                    repeat: 1,
                    gain: 0.36,
                    pan: 0.25,
                },
            ],
        }),

        other => Err(format!(
            "Unknown preset '{other}'. Available presets: {}",
            list_presets().join(", ")
        )),
    }
}
