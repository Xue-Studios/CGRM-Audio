//! Deterministic stereo float64 audio mixing engine, Schroeder reverb,
//! canonical 16-bit PCM WAV encoder, SHA-256 verification, and radix-2 FFT diagnostics.

use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::math_dsl::{compile_audio_dsl, eval_audio_sample, CompiledAudioDsl, FORMULA_LIMIT, ODD_DIVISION, ODD_LOG, ODD_ROOT, ODD_SIZE};
use crate::score::{chord_without_brackets, parse_pattern};
use crate::synth::{render_note_into, SynthParams};

const MAX_DURATION_S: f64 = 60.0;
const MIN_DURATION_S: f64 = 0.25;
/// Seconds of sound of all the notes together: a bound on work, not on time.
const MAX_NOTE_SECONDS: f64 = 3_000.0;
/// The same bound for formulas, in operations: 24 heavy ones took minutes.
const MAX_FORMULA_WORK: f64 = 1.2e10;
const ENGINES: [&str; 5] = ["subtractive", "fm", "karplus", "percussion", "math"];
const WAVEFORMS: [&str; 8] = ["saw", "sawtooth", "square", "sqr", "tri", "triangle", "sine", "sin"];

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AudioSpec {
    #[serde(default = "def_title")]
    pub title: String,
    #[serde(default = "def_bpm")]
    pub bpm: f64,
    #[serde(default = "def_sr")]
    pub sample_rate: u32,
    /// Optional explicit total duration in seconds (required if only `math` tracks exist).
    #[serde(default)]
    pub duration_s: Option<f64>,
    #[serde(default = "def_tuning")]
    pub tuning_a4: f64,
    /// Concert-hall Schroeder stereo reverb wet mix (0.0 .. 0.65). When not given: 0.22 for
    /// music, and 0 if every track is a formula, because an echo changes its levels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reverb: Option<f64>,
    pub tracks: Vec<TrackSpec>,
}

fn def_title() -> String { "CGRM-Audio Render".into() }
fn def_bpm() -> f64 { 100.0 }
fn def_sr() -> u32 { 44_100 }
fn def_tuning() -> f64 { 440.0 }
const MUSIC_REVERB: f64 = 0.22;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrackSpec {
    #[serde(default = "def_track_name")]
    pub name: String,
    #[serde(default)]
    pub synth: SynthParams,
    /// Symbolic score pattern, e.g. `"D3:2 [D3,F3,A3]:4@0.65 ~:1"`
    #[serde(default)]
    pub pattern: Option<String>,
    /// Safe float64 math DSL formula `t -> (l, r)` when `synth.engine == "math"`
    #[serde(default)]
    pub math_code: Option<String>,
    /// Beat offset when this track enters (for symphonic layering over time)
    #[serde(default)]
    pub start_beat: f64,
    /// Number of times to repeat `pattern`
    #[serde(default = "def_repeat")]
    pub repeat: usize,
    /// Track volume gain (0.0 .. 2.0)
    #[serde(default = "def_gain")]
    pub gain: f64,
    /// Stereo pan (-1.0 Left .. 0.0 Center .. +1.0 Right)
    #[serde(default)]
    pub pan: f64,
}

fn def_track_name() -> String { "track".into() }
fn def_repeat() -> usize { 1 }
fn def_gain() -> f64 { 0.65 }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioSciQuantity {
    pub value: f64,
    pub unit: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioDiagnostics {
    pub title: String,
    pub duration_s: f64,
    /// Where the last note ends. After it `duration_s` holds only its tail and the echo.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score_end_s: Option<f64>,
    pub sample_rate: u32,
    pub num_samples: usize,
    pub tracks_rendered: usize,
    pub peak_linear: f64,
    pub peak_db: f64,
    pub rms_db: f64,
    pub dc_offset_l: f64,
    pub dc_offset_r: f64,
    pub dc_offset_warning: bool,
    pub dominant_freq_hz: f64,
    /// Whose frequency that is, when notes were played: the strongest line of a plucked
    /// string is often a harmonic, and not the note.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dominant_source: Option<String>,
    pub top_peaks_hz: Vec<f64>,
    pub spectral_centroid_hz: f64,
    pub silence_pct: f64,
    /// Samples that were cut or bent. Above 0, the sound is not the formula's.
    pub clipped_samples: usize,
    pub stereo_corr: f64,
    pub sha256: String,
    /// What was changed or could not be done as asked. Empty when there is nothing to say.
    pub warnings: Vec<String>,
    pub render_ms: f64,
    pub sci_handoff: BTreeMap<String, AudioSciQuantity>,
}

#[derive(Debug, Clone)]
pub struct RenderedAudio {
    pub title: String,
    pub sample_rate: u32,
    pub left: Vec<f64>,
    pub right: Vec<f64>,
    pub wav_bytes: Vec<u8>,
    pub diagnostics: AudioDiagnostics,
}

/// In-place radix-2 Cooley-Tukey FFT on `(re, im)` slices whose length is a power of 2.
pub fn fft_radix2(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    debug_assert_eq!(n, im.len());
    debug_assert!(n.is_power_of_two());

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = -TAU / len as f64;
        let w_re = ang.cos();
        let w_im = ang.sin();
        let mut i = 0usize;
        while i < n {
            let mut cur_re = 1.0_f64;
            let mut cur_im = 0.0_f64;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * cur_re - im[i + k + half] * cur_im;
                let v_im = re[i + k + half] * cur_im + im[i + k + half] * cur_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                let next_re = cur_re * w_re - cur_im * w_im;
                let next_im = cur_re * w_im + cur_im * w_re;
                cur_re = next_re;
                cur_im = next_im;
            }
            i += len;
        }
        len <<= 1;
    }
}

/// Compute Hann-windowed single-sided FFT magnitude spectrum (linear) for a real slice.
pub fn hann_fft_magnitudes(samples: &[f64]) -> Vec<f64> {
    let n = samples.len();
    debug_assert!(n.is_power_of_two());
    let mut re = vec![0.0_f64; n];
    let mut im = vec![0.0_f64; n];
    let denom = n as f64; // periodic window: `n - 1` is for filters and shifts the peaks
    for i in 0..n {
        let w = 0.5 * (1.0 - (TAU * i as f64 / denom).cos());
        re[i] = samples[i] * w;
    }
    fft_radix2(&mut re, &mut im);
    let bins = n / 2 + 1;
    let scale = 2.0 / n as f64;
    let mut mags = Vec::with_capacity(bins);
    for k in 0..bins {
        mags.push(re[k].hypot(im[k]) * scale);
    }
    mags
}

/// Deterministic Schroeder stereo reverb (4 parallel damped comb filters + 2 series allpass).
fn apply_schroeder_reverb(left: &mut [f64], right: &mut [f64], sr: u32, wet: f64) {
    let wet = wet.clamp(0.0, 0.65);
    if wet <= 1e-4 {
        return;
    }
    let scale = sr as f64 / 44_100.0;
    let comb_l = [1116, 1188, 1277, 1356].map(|d| ((d as f64 * scale).round() as usize).max(32));
    let comb_r = [1139, 1211, 1300, 1379].map(|d| ((d as f64 * scale).round() as usize).max(32));
    let ap_l = [556, 441].map(|d| ((d as f64 * scale).round() as usize).max(16));
    let ap_r = [579, 464].map(|d| ((d as f64 * scale).round() as usize).max(16));

    let feedback = 0.78_f64;
    let damp = 0.28_f64;

    let process_channel = |input: &[f64], c_lens: [usize; 4], a_lens: [usize; 2]| -> Vec<f64> {
        let n = input.len();
        let mut combs: Vec<Vec<f64>> = c_lens.iter().map(|&l| vec![0.0; l]).collect();
        let mut c_idx = [0usize; 4];
        let mut c_lp = [0.0_f64; 4];
        let mut aps: Vec<Vec<f64>> = a_lens.iter().map(|&l| vec![0.0; l]).collect();
        let mut a_idx = [0usize; 2];
        let mut out = vec![0.0_f64; n];

        for i in 0..n {
            let x = input[i];
            let mut sum = 0.0;
            for c in 0..4 {
                let buf = &mut combs[c];
                let idx = c_idx[c];
                let y = buf[idx];
                c_lp[c] = y * (1.0 - damp) + c_lp[c] * damp;
                buf[idx] = x + c_lp[c] * feedback;
                c_idx[c] = (idx + 1) % buf.len();
                sum += y;
            }
            let mut y = sum * 0.25;
            for a in 0..2 {
                let buf = &mut aps[a];
                let idx = a_idx[a];
                let buf_out = buf[idx];
                let v = -y * 0.5 + buf_out;
                buf[idx] = y + buf_out * 0.5;
                a_idx[a] = (idx + 1) % buf.len();
                y = v;
            }
            out[i] = y;
        }
        out
    };

    let (wet_l, wet_r) = rayon::join(
        || process_channel(left, comb_l, ap_l),
        || process_channel(right, comb_r, ap_r),
    );
    let dry = 1.0 - wet * 0.35;
    for i in 0..left.len() {
        left[i] = left[i] * dry + wet_l[i] * wet;
        right[i] = right[i] * dry + wet_r[i] * wet;
    }
}

/// Encode stereo `[-1.0, 1.0]` f64 buffers into canonical 16-bit PCM WAV bytes.
/// Returns `(wav_bytes, sha256_hex_of_pcm, clipped_samples)`.
fn encode_wav_16bit(left: &[f64], right: &[f64], sr: u32) -> (Vec<u8>, String, usize) {
    let n = left.len();
    let num_channels: u16 = 2;
    let bits_per_sample: u16 = 16;
    let block_align = num_channels * (bits_per_sample / 8);
    let byte_rate = sr * block_align as u32;
    let data_bytes = (n * block_align as usize) as u32;
    let riff_size = 36 + data_bytes;

    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&num_channels.to_le_bytes());
    wav.extend_from_slice(&sr.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&block_align.to_le_bytes());
    wav.extend_from_slice(&bits_per_sample.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());

    let mut clipped = 0usize;
    let mut hasher = Sha256::new();
    let mut pcm_chunk = Vec::with_capacity(n * 4);

    for i in 0..n {
        let fl = left[i];
        let fr = right[i];
        if fl.abs() > 0.9999 { clipped += 1; }
        if fr.abs() > 0.9999 { clipped += 1; }
        let il = (fl.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        let ir = (fr.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        pcm_chunk.extend_from_slice(&il.to_le_bytes());
        pcm_chunk.extend_from_slice(&ir.to_le_bytes());
    }
    hasher.update(&pcm_chunk);
    wav.extend_from_slice(&pcm_chunk);
    let sha256 = format!("{:x}", hasher.finalize());
    (wav, sha256, clipped)
}

/// Says whether a line of the spectrum is a note that was played or a harmonic of one.
fn name_line(hz: f64, notes: &[f64]) -> Option<String> {
    let near = |want: f64| (hz / want - 1.0).abs() < 0.012;
    if let Some(note) = notes.iter().find(|n| near(**n)) {
        return Some(format!("the note of {note:.1} Hz"));
    }
    (2..=12).find_map(|k| {
        let note = notes.iter().find(|n| near(**n * f64::from(k)))?;
        Some(format!("harmonic {k} of the note of {note:.1} Hz"))
    })
}

/// Tones below this are not looked for.
const MIN_TONE_HZ: f64 = 15.0;

/// Estimate dominant frequency, top 5 spectral peaks (sub-bin Hz), and spectral centroid.
/// The whole signal is read, and left and right add their power, so that opposite
/// phases don't cancel.
fn analyze_spectrum(left: &[f64], right: &[f64], sr: u32) -> (f64, Vec<f64>, f64) {
    let n = left.len();
    let fft_len = 65536usize.min(n.next_power_of_two() / 2).max(256);
    if n < fft_len {
        return (0.0, Vec::new(), 0.0);
    }
    let frames = (n - fft_len).div_ceil(fft_len / 2) + 1;
    let step = if frames > 1 { (n - fft_len) / (frames - 1) } else { 0 };
    let spectra: Vec<(Vec<f64>, Vec<f64>)> = (0..frames)
        .into_par_iter()
        .map(|f| {
            let range = f * step..f * step + fft_len;
            (hann_fft_magnitudes(&left[range.clone()]), hann_fft_magnitudes(&right[range]))
        })
        .collect();
    let mut acc = vec![0.0_f64; fft_len / 2 + 1];
    for (l, r) in &spectra {
        for (a, (x, y)) in acc.iter_mut().zip(l.iter().zip(r)) {
            *a += 0.5 * (x * x + y * y);
        }
    }

    let bin_hz = sr as f64 / fft_len as f64;
    let min_bin = (((MIN_TONE_HZ * fft_len as f64) / sr as f64).ceil() as usize).max(3);

    let mut num_c = 0.0_f64;
    let mut den_c = 0.0_f64;
    let mut peaks: Vec<(f64, usize)> = Vec::new();
    for k in min_bin..(acc.len() - 1) {
        let mag = acc[k].sqrt();
        num_c += (k as f64 * bin_hz) * mag;
        den_c += mag;
        if acc[k] > 1e-10 && acc[k] >= acc[k - 1] && acc[k] >= acc[k + 1] {
            peaks.push((acc[k], k));
        }
    }
    if peaks.is_empty() {
        return (0.0, Vec::new(), 0.0);
    }
    peaks.sort_by(|a, b| b.0.total_cmp(&a.0));
    let max_power = peaks[0].0;

    let interp_hz = |k: usize| -> f64 {
        // With a Hann window, the ratio between the two highest bins gives the exact
        // place of a steady tone. A parabola through three bins was off by up to 0.14 Hz.
        let y0 = acc[k.saturating_sub(1)].sqrt();
        let y1 = acc[k].sqrt();
        let y2 = acc[(k + 1).min(acc.len() - 1)].sqrt();
        let ratio = y0.max(y2) / y1.max(1e-300);
        let side = if y2 >= y0 { 1.0 } else { -1.0 };
        let delta = (side * (2.0 * ratio - 1.0) / (ratio + 1.0)).clamp(-0.5, 0.5);
        (((k as f64 + delta) * bin_hz) * 100.0).round() / 100.0
    };

    let dominant_hz = interp_hz(peaks[0].1);
    let mut top_peaks_hz = Vec::new();
    for &(pwr, k) in &peaks {
        if pwr < max_power * 0.01 {
            break;
        }
        let hz = interp_hz(k);
        if top_peaks_hz.iter().all(|&prev: &f64| (prev - hz).abs() > bin_hz * 1.2) {
            top_peaks_hz.push(hz);
            if top_peaks_hz.len() >= 5 {
                break;
            }
        }
    }
    let centroid = if den_c > 1e-12 { ((num_c / den_c) * 100.0).round() / 100.0 } else { 0.0 };
    (dominant_hz, top_peaks_hz, centroid)
}

/// Share of a formula's sound that is above what the file can hold. It would come back
/// as another pitch: 25 kHz was heard, and reported, as 19.1 kHz.
fn share_above_nyquist(compiled: &CompiledAudioDsl, dur: f64, sr: f64) -> f64 {
    const N: usize = 4096;
    const SPOTS: usize = 6;
    let mut env = vec![0.0; compiled.slot_count];
    // Two rates that have no common multiple, so that a tone can't hide from both.
    [4.0, 11.3]
        .iter()
        .map(|times| {
            let rate = sr * times;
            let mut parts: Vec<Vec<f64>> = Vec::new();
            for spot in 0..SPOTS {
                let from = (dur - N as f64 / rate).max(0.0) * spot as f64 / (SPOTS - 1) as f64;
                let (l, r): (Vec<f64>, Vec<f64>) = (0..N)
                    .map(|i| {
                        let (l, r, _) = eval_audio_sample(compiled, &mut env, from + i as f64 / rate, dur, sr);
                        (l.clamp(-1e6, 1e6), r.clamp(-1e6, 1e6))
                    })
                    .unzip();
                parts.push(l);
                parts.push(r);
            }
            // What is not sound, the level that stays the same all along, is taken out.
            let mean = [0, 1].map(|c| parts.iter().skip(c).step_by(2).flatten().sum::<f64>() / (N * SPOTS) as f64);
            let (mut above, mut all) = (0.0, 0.0);
            for (n, part) in parts.iter().enumerate() {
                let wave: Vec<f64> = part.iter().map(|v| v - mean[n % 2]).collect();
                for (k, m) in hann_fft_magnitudes(&wave).iter().enumerate() {
                    all += m * m;
                    above += if k as f64 * rate / N as f64 > 0.5 * sr { m * m } else { 0.0 };
                }
            }
            if all > 1e-9 { above / all } else { 0.0 }
        })
        .fold(0.0, f64::max)
}

/// Render an `AudioSpec` deterministically into stereo `float64` PCM, WAV bytes, and diagnostics.
pub fn render_audio(spec: &AudioSpec) -> Result<RenderedAudio, String> {
    let t0 = Instant::now();
    if spec.tracks.is_empty() {
        return Err("AudioSpec must contain at least one track.".into());
    }
    if spec.tracks.len() > 24 {
        return Err("AudioSpec supports at most 24 tracks.".into());
    }

    // Out of range is an error. Changing the value and saying nothing gave a sound
    // that was not the one asked for, with a report that looked right.
    let sr = match spec.sample_rate {
        22_050 | 44_100 | 48_000 => spec.sample_rate,
        other => return Err(format!("sample_rate {other} is not supported. Use 22050, 44100 or 48000.")),
    };
    let within = |name: &str, v: f64, lo: f64, hi: f64| {
        if (lo..=hi).contains(&v) { Ok(v) } else { Err(format!("{name} is {v}. It must be between {lo} and {hi}.")) }
    };
    let bpm = within("bpm", spec.bpm, 30.0, 300.0)?;
    let tuning_a4 = within("tuning_a4", spec.tuning_a4, 400.0, 480.0)?;
    if let Some(d) = spec.duration_s {
        within("duration_s", d, MIN_DURATION_S, MAX_DURATION_S)?;
    }
    let only_formulas = spec.tracks.iter().all(|t| t.synth.engine.eq_ignore_ascii_case("math"));
    let reverb = within("reverb", spec.reverb.unwrap_or(if only_formulas { 0.0 } else { MUSIC_REVERB }), 0.0, 0.65)?;
    let mut warnings: Vec<String> = Vec::new();
    let sec_per_beat = 60.0 / bpm;

    // Pre-parse all tracks & validate before allocating sample buffers
    enum ParsedTrack<'a> {
        Score {
            spec: &'a TrackSpec,
            events: Vec<crate::score::NoteEvent>,
            seed: u64,
        },
        Math {
            spec: &'a TrackSpec,
            compiled: CompiledAudioDsl,
        },
    }

    let mut parsed = Vec::with_capacity(spec.tracks.len());
    let mut inferred_dur_s = 0.0_f64;
    let mut note_seconds = 0.0_f64;
    let mut score_end_s = 0.0_f64;
    let mut played: Vec<f64> = Vec::new();

    for (idx, tr) in spec.tracks.iter().enumerate() {
        let eng = tr.synth.engine.to_ascii_lowercase();
        if !ENGINES.contains(&eng.as_str()) {
            return Err(format!("Track '{}': unknown engine '{}'. Use {}.", tr.name, tr.synth.engine, ENGINES.join(", ")));
        }
        if eng == "subtractive" && !WAVEFORMS.contains(&tr.synth.waveform.to_ascii_lowercase().as_str()) {
            return Err(format!("Track '{}': unknown waveform '{}'. Use saw, square, tri or sine.", tr.name, tr.synth.waveform));
        }
        if !(1..=32).contains(&tr.repeat) {
            return Err(format!("Track '{}': repeat is {}. It must be between 1 and 32.", tr.name, tr.repeat));
        }
        let named = |e: String| format!("Track '{}': {e}", tr.name);
        tr.synth.check().map_err(named)?;
        within(&named("gain".into()), tr.gain, 0.0, 2.0)?;
        within(&named("pan".into()), tr.pan, -1.0, 1.0)?;
        within(&named("start_beat".into()), tr.start_beat, 0.0, 1e6)?;
        let unused = tr.synth.unused();
        if !unused.is_empty() {
            warnings.push(named(format!("engine '{eng}' does not use {}.", unused.join(", "))));
        }
        if eng == "math" {
            if tr.pattern.as_deref().is_some_and(|p| !p.trim().is_empty()) {
                return Err(named("engine 'math' plays math_code and not the pattern. Put the notes in a track with another engine.".into()));
            }
            if tr.start_beat != 0.0 || tr.repeat != 1 {
                return Err(named("start_beat and repeat are for notes. In a formula t is the time since the start: use (t - 2) to begin at 2 s, and t % 2 to repeat every 2 s.".into()));
            }
            let code = tr
                .math_code
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| format!("Track '{}' uses engine 'math' but has empty math_code.", tr.name))?;
            let compiled = compile_audio_dsl(code).map_err(named)?;
            parsed.push(ParsedTrack::Math { spec: tr, compiled });
        } else {
            if tr.math_code.as_deref().is_some_and(|c| !c.trim().is_empty()) {
                return Err(named(format!("engine '{eng}' does not read math_code. Use engine 'math' for the formula.")));
            }
            let pat = tr
                .pattern
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| format!("Track '{}' has empty pattern.", tr.name))?;
            let (events, end_beat) = parse_pattern(pat, tr.start_beat, tr.repeat, tuning_a4).map_err(named)?;
            if let Some(notes) = chord_without_brackets(pat) {
                let (pitches, suffix) = notes.split_at(notes.find([':', '@']).unwrap_or(notes.len()));
                warnings.push(named(format!("'{notes}' was played as one note after the other. For a chord write [{pitches}]{suffix}. For a melody give each note its beats.")));
            }
            for ev in &events {
                match (&ev.drum_kind, eng == "percussion") {
                    (Some(drum), false) => return Err(named(format!("'{drum}' is a drum and '{eng}' plays notes. Put the drums in a track with engine 'percussion'."))),
                    (None, true) => return Err(named(format!("engine 'percussion' plays kick, snare, hihat, clap, tom and timpani, not notes ({:.1} Hz).", ev.freq_hz))),
                    _ => {}
                }
            }
            let tail = tr.synth.adsr.release.max(0.4) + if reverb > 0.05 { 1.1 } else { 0.15 };
            inferred_dur_s = inferred_dur_s.max(end_beat * sec_per_beat + tail);
            let top = if eng == "karplus" { 5_000.0 } else { 0.45 * sr as f64 };
            if let Some(ev) = events.iter().find(|e| e.drum_kind.is_none() && !(if eng == "karplus" { 30.0 } else { 0.0 }..=top).contains(&e.freq_hz)) {
                return Err(format!("Track '{}': {:.1} Hz is out of the range of '{eng}' (up to {top:.0} Hz).", tr.name, ev.freq_hz));
            }
            score_end_s = events.iter().map(|e| (e.start_beat + e.duration_beats) * sec_per_beat).fold(score_end_s, f64::max);
            played.extend(events.iter().filter(|e| e.drum_kind.is_none()).map(|e| e.freq_hz));
            let longest = events.iter().map(|e| e.duration_beats * sec_per_beat).fold(0.0, f64::max);
            if matches!(eng.as_str(), "fm" | "subtractive") && !events.is_empty() && tr.synth.adsr.attack > longest {
                warnings.push(named(format!("attack is {} s and the longest note {longest:.2} s, so no note reaches its level. Times are in seconds.", tr.synth.adsr.attack)));
            }
            if eng == "fm" {
                let top = events.iter().map(|e| e.freq_hz * (1.0 + tr.synth.fm_ratio * (tr.synth.fm_index + 1.0))).fold(0.0, f64::max);
                if top > 0.5 * sr as f64 {
                    warnings.push(named(format!("the brightest partials reach {top:.0} Hz and the file holds {:.0}: they come back as other pitches. Lower fm_index or fm_ratio.", 0.5 * sr as f64)));
                }
            }
            note_seconds += events.iter().map(|e| e.duration_beats * sec_per_beat + tr.synth.adsr.release).map(|d| d.min(MAX_DURATION_S)).sum::<f64>();
            if note_seconds > MAX_NOTE_SECONDS {
                return Err("The score has too many notes sounding at once. Use fewer notes, a shorter release or fewer repeats.".into());
            }
            let seed = 0x517C_C1B7_2722_0A95_u64.wrapping_mul((idx as u64) + 1);
            parsed.push(ParsedTrack::Score { spec: tr, events, seed });
        }
    }

    let total_dur_s = match spec.duration_s {
        Some(d) => d,
        None if inferred_dur_s <= 0.0 => {
            warnings.push("duration_s was not given: 4 s were rendered.".into());
            4.0
        }
        None if inferred_dur_s > MAX_DURATION_S => {
            return Err(format!("The score lasts {inferred_dur_s:.0} s and the limit is {MAX_DURATION_S} s. Shorten it, or set duration_s to keep the start."));
        }
        None => inferred_dur_s.max(MIN_DURATION_S),
    };
    let num_samples = (total_dur_s * sr as f64).round() as usize;
    if score_end_s > total_dur_s + 1e-6 {
        warnings.push(format!("The score lasts {score_end_s:.2} s and duration_s is {total_dur_s}: the rest was left out."));
    }
    let work: f64 = parsed.iter().map(|p| if let ParsedTrack::Math { compiled, .. } = p { compiled.cost() } else { 0.0 }).sum();
    if work * num_samples as f64 > MAX_FORMULA_WORK {
        return Err("The formulas are too heavy for this length. Use fewer noise and fbm calls, fewer tracks or a shorter duration_s.".into());
    }
    for p in &parsed {
        if let ParsedTrack::Math { spec: tr, compiled } = p {
            // Noise reaches everywhere, and folded noise is still noise.
            let share = if compiled.has_noise() { 0.0 } else { share_above_nyquist(compiled, total_dur_s, sr as f64) };
            let limit = 0.5 * sr as f64;
            if share > 0.8 {
                return Err(format!("Track '{}': the formula sounds above {limit:.0} Hz, which a file at {sr} Hz can't hold. Lower its frequency, or say that it is out of hearing.", tr.name));
            }
            if share > 0.05 {
                warnings.push(format!("Track '{}': {:.0}% of the formula's sound is above {limit:.0} Hz and comes back as other pitches.", tr.name, share * 100.0));
            }
        }
    }

    // Render each track independently in parallel, then sum in strict track order for bit-exact determinism
    let mut mix_l = vec![0.0_f64; num_samples];
    let mut mix_r = vec![0.0_f64; num_samples];
    // Samples whose shape was changed: cut in a formula, or bent by the limiter below.
    let mut limited_samples = 0usize;
    // A few at a time: 24 long tracks at once needed over 1 GB.
    for group in parsed.chunks(4) {
        let track_buffers: Vec<(Vec<f64>, Vec<f64>, usize, [usize; 4])> = group
            .par_iter()
            .map(|pt| {
                let mut l = vec![0.0_f64; num_samples];
                let mut r = vec![0.0_f64; num_samples];
                let mut limited = 0usize;
                let mut odd = [0usize; 4];
                match pt {
                    ParsedTrack::Score { spec: tr, events, seed } => {
                        let (gain, pan) = (tr.gain, tr.pan);
                        for (n_idx, ev) in events.iter().enumerate() {
                            let note_seed = seed.wrapping_add((n_idx as u64).wrapping_mul(0x9E37_79B9));
                            render_note_into(ev, &tr.synth, bpm, sr, gain, pan, note_seed, &mut l, &mut r);
                        }
                    }
                    ParsedTrack::Math { spec: tr, compiled } => {
                        let (gain, pan) = (tr.gain, tr.pan);
                        let p = (pan + 1.0) * 0.25 * PI;
                        let g_l = gain * p.cos() * std::f64::consts::SQRT_2;
                        let g_r = gain * p.sin() * std::f64::consts::SQRT_2;
                        let sr_f = sr as f64;
                        let chunk = 4096usize;

                        // Compute stereo chunks in parallel, deterministically indexed by sample number
                        let pairs: Vec<(f64, f64, u8)> = (0..num_samples)
                            .into_par_iter()
                            .chunks(chunk)
                            .flat_map_iter(|indices| {
                                let mut env = vec![0.0_f64; compiled.slot_count];
                                indices.into_iter().map(move |i| eval_audio_sample(compiled, &mut env, i as f64 / sr_f, total_dur_s, sr_f))
                            })
                            .collect();

                        for (i, (sl, sr_v, marks)) in pairs.into_iter().enumerate() {
                            for (n, mark) in odd.iter_mut().zip([ODD_DIVISION, ODD_ROOT, ODD_LOG, ODD_SIZE]) {
                                *n += usize::from(marks & mark != 0);
                            }
                            limited += usize::from(sl.abs() > FORMULA_LIMIT) + usize::from(sr_v.abs() > FORMULA_LIMIT);
                            l[i] = sl.clamp(-FORMULA_LIMIT, FORMULA_LIMIT) * g_l;
                            r[i] = sr_v.clamp(-FORMULA_LIMIT, FORMULA_LIMIT) * g_r;
                        }
                    }
                }
                (l, r, limited, odd)
            })
            .collect();

        for ((tl, tr, limited, odd), pt) in track_buffers.iter().zip(group) {
            limited_samples += limited;
            let (ParsedTrack::Score { spec: track, .. } | ParsedTrack::Math { spec: track, .. }) = pt;
            let what = ["divides by zero", "takes the root of a negative number", "takes the log of zero or less", "gives a number too large"];
            for (n, what) in odd.iter().zip(what).filter(|(n, _)| **n > 0) {
                warnings.push(format!("Track '{}': the formula {what} in {n} of {num_samples} samples, and a made-up value was used there.", track.name));
            }
            if track.gain > 0.0 && tl.iter().chain(tr).all(|v| v.abs() < 1e-5) {
                warnings.push(format!("Track '{}' is silent.", track.name));
            }
            for i in 0..num_samples {
                mix_l[i] += tl[i];
                mix_r[i] += tr[i];
            }
        }
    }

    // Concert hall stereo reverb
    apply_schroeder_reverb(&mut mix_l, &mut mix_r, sr, reverb);

    // Spectrally pure headroom management:
    // - Signals with peak <= 0.96 pass 100% UNTOUCHED (zero harmonic distortion!).
    // - Normal hot mixes (0.96 < peak <= 4.0) use pure LINEAR normalization to 0.95 (0% phantom harmonics!).
    // - Extreme spikes / math singularities (peak > 4.0) use a transparent soft-knee safety limiter
    //   that stays 100% linear below 0.90 and smoothly tames only extreme peaks into [0.90..0.98].
    let raw_peak = mix_l
        .iter()
        .chain(mix_r.iter())
        .fold(0.0_f64, |acc, &v| if v.is_finite() { acc.max(v.abs()) } else { acc });
    if raw_peak > 4.0 {
        let soft_knee = |v: f64| -> f64 {
            if !v.is_finite() {
                return 0.0;
            }
            let a = v.abs();
            if a <= 0.90 {
                v
            } else {
                v.signum() * (0.90 + 0.08 * ((a - 0.90) / 0.08).tanh())
            }
        };
        limited_samples += mix_l.iter().chain(mix_r.iter()).filter(|v| v.abs() > 0.90).count();
        for i in 0..num_samples {
            mix_l[i] = soft_knee(mix_l[i]);
            mix_r[i] = soft_knee(mix_r[i]);
        }
    } else if raw_peak > 0.96 {
        let scale = 0.95 / raw_peak;
        warnings.push(format!("The mix was too loud (peak {raw_peak:.2}) and all of it was turned down by {:.1} dB.", -20.0 * scale.log10()));
        for i in 0..num_samples {
            mix_l[i] *= scale;
            mix_r[i] *= scale;
        }
    }

    // Micro fade-in (2ms) and fade-out (15ms) to guarantee zero boundary clicks
    let fi = ((0.002 * sr as f64) as usize).min(num_samples / 4);
    let fo = ((0.015 * sr as f64) as usize).min(num_samples / 4);
    for i in 0..fi {
        let g = i as f64 / fi.max(1) as f64;
        mix_l[i] *= g;
        mix_r[i] *= g;
    }
    for i in 0..fo {
        let g = i as f64 / fo.max(1) as f64;
        let idx = num_samples - 1 - i;
        mix_l[idx] *= g;
        mix_r[idx] *= g;
    }

    // Diagnostics computation
    let mut peak = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut sum_l = 0.0_f64;
    let mut sum_r = 0.0_f64;
    let mut silent = 0usize;
    let mut dot_lr = 0.0_f64;
    let mut sq_l = 0.0_f64;
    let mut sq_r = 0.0_f64;

    for i in 0..num_samples {
        let a = mix_l[i];
        let b = mix_r[i];
        peak = peak.max(a.abs()).max(b.abs());
        sum_l += a;
        sum_r += b;
        sum_sq += 0.5 * (a * a + b * b);
        if a.abs() < 1e-4 && b.abs() < 1e-4 {
            silent += 1;
        }
        dot_lr += a * b;
        sq_l += a * a;
        sq_r += b * b;
    }

    let n_f = num_samples.max(1) as f64;
    let dc_offset_l = sum_l / n_f;
    let dc_offset_r = sum_r / n_f;
    let dc_offset_warning = dc_offset_l.abs().max(dc_offset_r.abs()) > 0.05;

    let rms = (sum_sq / n_f).sqrt();
    let peak_db = if peak > 1e-12 { 20.0 * peak.log10() } else { -120.0 };
    let rms_db = if rms > 1e-12 { 20.0 * rms.log10() } else { -120.0 };
    let silence_pct = (silent as f64 / n_f) * 100.0;
    let stereo_corr = if sq_l > 1e-12 && sq_r > 1e-12 {
        (dot_lr / (sq_l.sqrt() * sq_r.sqrt())).clamp(-1.0, 1.0)
    } else {
        1.0
    };
    let (dominant_freq_hz, top_peaks_hz, spectral_centroid_hz) = analyze_spectrum(&mix_l, &mix_r, sr);

    let (wav_bytes, sha256, clipped) = encode_wav_16bit(&mix_l, &mix_r, sr);
    let clipped_samples = clipped + limited_samples;
    if clipped_samples > 0 {
        warnings.push(format!("{clipped_samples} samples were cut, so the wave is not the one asked for. Lower the amplitude."));
    }
    if dc_offset_warning {
        warnings.push("The wave is not centred on 0 (dc_offset). Multiply by the pan or the envelope, never add it.".into());
    }
    if dominant_freq_hz == 0.0 && peak > 1e-3 {
        warnings.push(format!("No tone above {MIN_TONE_HZ} Hz was found."));
    }
    let dominant_source = if dominant_freq_hz > 0.0 { name_line(dominant_freq_hz, &played) } else { None };
    let render_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut sci_handoff = BTreeMap::new();
    sci_handoff.insert("duration".into(), AudioSciQuantity { value: (total_dur_s * 1000.0).round() / 1000.0, unit: "s".into() });
    sci_handoff.insert("rms_level".into(), AudioSciQuantity { value: (rms_db * 100.0).round() / 100.0, unit: "dBFS".into() });
    if dominant_freq_hz > 1.0 {
        sci_handoff.insert("dominant_frequency".into(), AudioSciQuantity { value: dominant_freq_hz, unit: "Hz".into() });
        let lambda_air = 343.0 / dominant_freq_hz;
        sci_handoff.insert("wavelength_air_20c".into(), AudioSciQuantity { value: (lambda_air * 10000.0).round() / 10000.0, unit: "m".into() });
    }

    let diagnostics = AudioDiagnostics {
        title: spec.title.clone(),
        duration_s: (total_dur_s * 1000.0).round() / 1000.0,
        sample_rate: sr,
        num_samples,
        score_end_s: (score_end_s > 0.0).then_some((score_end_s * 1000.0).round() / 1000.0),
        tracks_rendered: spec.tracks.len(),
        peak_linear: (peak * 10000.0).round() / 10000.0,
        peak_db: (peak_db * 100.0).round() / 100.0,
        rms_db: (rms_db * 100.0).round() / 100.0,
        dc_offset_l: (dc_offset_l * 10000.0).round() / 10000.0,
        dc_offset_r: (dc_offset_r * 10000.0).round() / 10000.0,
        dc_offset_warning,
        dominant_freq_hz,
        dominant_source,
        top_peaks_hz,
        spectral_centroid_hz,
        silence_pct: (silence_pct * 100.0).round() / 100.0,
        clipped_samples,
        stereo_corr: (stereo_corr * 10000.0).round() / 10000.0,
        sha256,
        warnings,
        render_ms: (render_ms * 100.0).round() / 100.0,
        sci_handoff,
    };

    Ok(RenderedAudio {
        title: spec.title.clone(),
        sample_rate: sr,
        left: mix_l,
        right: mix_r,
        wav_bytes,
        diagnostics,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bit_exact_determinism_and_440hz_fft_recovery() {
        let spec = AudioSpec {
            title: "Pure 440Hz Reference".into(),
            bpm: 120.0,
            sample_rate: 44_100,
            duration_s: Some(1.0),
            tuning_a4: 440.0,
            reverb: Some(0.0),
            tracks: vec![TrackSpec {
                name: "sine440".into(),
                synth: SynthParams { engine: "math".into(), ..Default::default() },
                pattern: None,
                math_code: Some("s = 0.7 * sin(tau * 440 * t); l = s; r = s".into()),
                start_beat: 0.0,
                repeat: 1,
                gain: 1.0,
                pan: 0.0,
            }],
        };

        let a = render_audio(&spec).unwrap();
        let b = render_audio(&spec).unwrap();
        assert_eq!(a.diagnostics.sha256, b.diagnostics.sha256);
        assert_eq!(a.wav_bytes, b.wav_bytes);
        assert_eq!(&a.wav_bytes[0..4], b"RIFF");
        assert_eq!(&a.wav_bytes[8..12], b"WAVE");
        assert_eq!(a.wav_bytes.len(), 44 + 44_100 * 4);
        assert_eq!(a.diagnostics.clipped_samples, 0);
        assert!(
            (a.diagnostics.dominant_freq_hz - 440.0).abs() < 1.0,
            "Expected ~440 Hz, got {}",
            a.diagnostics.dominant_freq_hz
        );
    }

    #[test]
    fn test_symphonic_multitrack_mix_and_reverb() {
        let spec = AudioSpec {
            title: "Mini Chord + Timpani".into(),
            bpm: 120.0,
            sample_rate: 44_100,
            duration_s: None,
            tuning_a4: 440.0,
            reverb: Some(0.25),
            tracks: vec![
                TrackSpec {
                    name: "strings".into(),
                    synth: SynthParams {
                        engine: "subtractive".into(),
                        detune_cents: 10.0,
                        cutoff_hz: 1800.0,
                        ..Default::default()
                    },
                    pattern: Some("[D3,F3,A3]:2 [C3,E3,G3]:2".into()),
                    math_code: None,
                    start_beat: 0.0,
                    repeat: 1,
                    gain: 0.5,
                    pan: 0.0,
                },
                TrackSpec {
                    name: "timpani".into(),
                    synth: SynthParams { engine: "percussion".into(), ..Default::default() },
                    pattern: Some("timpani:2 ~:1 timpani:1".into()),
                    math_code: None,
                    start_beat: 0.0,
                    repeat: 1,
                    gain: 0.6,
                    pan: -0.2,
                },
            ],
        };
        let r = render_audio(&spec).unwrap();
        assert_eq!(r.diagnostics.clipped_samples, 0);
        assert!(r.diagnostics.rms_db > -30.0);
        assert!(r.diagnostics.silence_pct < 35.0);
    }

    #[test]
    fn test_doppler_stereo_travel_energy_shift() {
        let spec = AudioSpec {
            title: "Doppler Travel Test".into(),
            bpm: 100.0,
            sample_rate: 44_100,
            duration_s: Some(4.0),
            tuning_a4: 440.0,
            reverb: Some(0.0),
            tracks: vec![TrackSpec {
                name: "doppler".into(),
                synth: SynthParams { engine: "math".into(), ..Default::default() },
                pattern: None,
                math_code: Some(
                    "x = 50*(t - 2.0); r = hypot(x, 12); phi = tau*440*(t - r/343); \
                     sig = 0.8 * sin(phi) * (12 / r); \
                     pan = clamp(x / 60, -1, 1); \
                     l = sig * sqrt(0.5*(1 - pan)); r = sig * sqrt(0.5*(1 + pan))"
                        .into(),
                ),
                start_beat: 0.0,
                repeat: 1,
                gain: 1.0,
                pan: 0.0,
            }],
        };
        let out = render_audio(&spec).unwrap();
        let sr = out.sample_rate as usize;
        // First second: source on LEFT -> Left RMS > Right RMS
        let early_l: f64 = out.left[..sr].iter().map(|v| v * v).sum();
        let early_r: f64 = out.right[..sr].iter().map(|v| v * v).sum();
        // Last second: source on RIGHT -> Right RMS > Left RMS
        let late_l: f64 = out.left[3 * sr..].iter().map(|v| v * v).sum();
        let late_r: f64 = out.right[3 * sr..].iter().map(|v| v * v).sum();
        assert!(early_l > early_r * 2.0, "Source should start on left channel");
        assert!(late_r > late_l * 2.0, "Source should finish on right channel");
    }

    #[test]
    fn test_spectral_purity_no_phantom_harmonics_and_dc_warning() {
        // Pure beating waves (440 + 445 Hz, peak 1.0) MUST normalize linearly with ZERO phantom harmonics above 600 Hz!
        let beats = AudioSpec {
            title: "Pure Beats".into(),
            bpm: 120.0,
            sample_rate: 44_100,
            duration_s: Some(2.0),
            tuning_a4: 440.0,
            reverb: Some(0.0),
            tracks: vec![TrackSpec {
                name: "beats".into(),
                synth: SynthParams { engine: "math".into(), ..Default::default() },
                pattern: None,
                math_code: Some("s = 0.5 * (sin(tau * 440 * t) + sin(tau * 445 * t)); l = s; r = s".into()),
                start_beat: 0.0,
                repeat: 1,
                gain: 1.0,
                pan: 0.0,
            }],
        };
        let out = render_audio(&beats).unwrap();
        assert!(!out.diagnostics.dc_offset_warning);
        assert!(out.diagnostics.peak_linear > 0.90, "Linear normalization should preserve ~0.95 peak");
        assert!(
            out.diagnostics.top_peaks_hz.iter().all(|&f| f < 500.0),
            "Phantom harmonics detected: {:?}",
            out.diagnostics.top_peaks_hz
        );
        assert!(out.diagnostics.sci_handoff.contains_key("wavelength_air_20c"));

        // Pure DC offset MUST flag dc_offset_warning!
        let dc = AudioSpec {
            title: "DC Guard".into(),
            bpm: 120.0,
            sample_rate: 44_100,
            duration_s: Some(0.5),
            tuning_a4: 440.0,
            reverb: Some(0.0),
            tracks: vec![TrackSpec {
                name: "dc".into(),
                synth: SynthParams { engine: "math".into(), ..Default::default() },
                pattern: None,
                math_code: Some("l = 0.7; r = 0.7".into()),
                start_beat: 0.0,
                repeat: 1,
                gain: 1.0,
                pan: 0.0,
            }],
        };
        let out_dc = render_audio(&dc).unwrap();
        assert!(out_dc.diagnostics.dc_offset_warning);
        assert!(out_dc.diagnostics.dc_offset_l > 0.6);
    }
}
