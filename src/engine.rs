//! Deterministic stereo float64 audio mixing engine, Schroeder reverb,
//! canonical 16-bit PCM WAV encoder, SHA-256 verification, and radix-2 FFT diagnostics.

use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::math_dsl::{compile_audio_dsl, eval_audio_sample, SLOT_DUR, SLOT_SR, SLOT_T};
use crate::score::parse_pattern;
use crate::synth::{render_note_into, SynthParams};

const MAX_DURATION_S: f64 = 60.0;
const MIN_DURATION_S: f64 = 0.25;

#[derive(Debug, Clone, Serialize, Deserialize)]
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
    /// Concert-hall Schroeder stereo reverb wet mix (0.0 .. 0.65)
    #[serde(default = "def_reverb")]
    pub reverb: f64,
    pub tracks: Vec<TrackSpec>,
}

fn def_title() -> String { "CGRM-Audio Render".into() }
fn def_bpm() -> f64 { 100.0 }
fn def_sr() -> u32 { 44_100 }
fn def_tuning() -> f64 { 440.0 }
fn def_reverb() -> f64 { 0.22 }

#[derive(Debug, Clone, Serialize, Deserialize)]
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
    pub top_peaks_hz: Vec<f64>,
    pub spectral_centroid_hz: f64,
    pub silence_pct: f64,
    pub clipped_samples: usize,
    pub stereo_corr: f64,
    pub sha256: String,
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
    let denom = (n.saturating_sub(1)).max(1) as f64;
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

/// Estimate dominant frequency, top 5 spectral peaks (parabolic sub-bin Hz), and spectral centroid.
fn analyze_spectrum(left: &[f64], right: &[f64], sr: u32) -> (f64, Vec<f64>, f64) {
    let n = left.len();
    let fft_len = 16384usize.min(n.next_power_of_two() / 2).max(256);
    if n < fft_len {
        return (0.0, Vec::new(), 0.0);
    }
    let frames = 8usize.min(n / fft_len).max(1);
    let step = if frames > 1 { (n - fft_len) / (frames - 1) } else { 0 };
    let mut acc = vec![0.0_f64; fft_len / 2 + 1];
    let mut mono = vec![0.0_f64; fft_len];

    for f in 0..frames {
        let off = f * step;
        for i in 0..fft_len {
            mono[i] = 0.5 * (left[off + i] + right[off + i]);
        }
        let mags = hann_fft_magnitudes(&mono);
        for (a, m) in acc.iter_mut().zip(mags.iter()) {
            *a += m * m;
        }
    }

    let bin_hz = sr as f64 / fft_len as f64;
    let min_bin = ((25.0 * fft_len as f64) / sr as f64).ceil() as usize;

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
        let y0 = acc[k.saturating_sub(1)].sqrt();
        let y1 = acc[k].sqrt();
        let y2 = acc[(k + 1).min(acc.len() - 1)].sqrt();
        let denom = y0 - 2.0 * y1 + y2;
        let delta = if denom.abs() > 1e-12 {
            (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        };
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

/// Render an `AudioSpec` deterministically into stereo `float64` PCM, WAV bytes, and diagnostics.
pub fn render_audio(spec: &AudioSpec) -> Result<RenderedAudio, String> {
    let t0 = Instant::now();
    if spec.tracks.is_empty() {
        return Err("AudioSpec must contain at least one track.".into());
    }
    if spec.tracks.len() > 24 {
        return Err("AudioSpec supports at most 24 tracks.".into());
    }

    let sr = match spec.sample_rate {
        22_050 | 44_100 | 48_000 => spec.sample_rate,
        _ => 44_100,
    };
    let bpm = spec.bpm.clamp(30.0, 300.0);
    let tuning_a4 = spec.tuning_a4.clamp(400.0, 480.0);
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
            compiled: crate::math_dsl::CompiledAudioDsl,
        },
    }

    let mut parsed = Vec::with_capacity(spec.tracks.len());
    let mut inferred_dur_s = 0.0_f64;

    for (idx, tr) in spec.tracks.iter().enumerate() {
        let eng = tr.synth.engine.to_ascii_lowercase();
        if eng == "math" {
            let code = tr
                .math_code
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| format!("Track '{}' uses engine 'math' but has empty math_code.", tr.name))?;
            let compiled = compile_audio_dsl(code)?;
            parsed.push(ParsedTrack::Math { spec: tr, compiled });
        } else {
            let pat = tr
                .pattern
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| format!("Track '{}' has empty pattern.", tr.name))?;
            let (events, end_beat) = parse_pattern(pat, tr.start_beat, tr.repeat, tuning_a4)?;
            let tail = tr.synth.adsr.release.max(0.4) + if spec.reverb > 0.05 { 1.1 } else { 0.15 };
            inferred_dur_s = inferred_dur_s.max(end_beat * sec_per_beat + tail);
            let seed = 0x517C_C1B7_2722_0A95_u64.wrapping_mul((idx as u64) + 1);
            parsed.push(ParsedTrack::Score { spec: tr, events, seed });
        }
    }

    let total_dur_s = match spec.duration_s {
        Some(d) if d.is_finite() && d > 0.0 => d.clamp(MIN_DURATION_S, MAX_DURATION_S),
        _ => {
            if inferred_dur_s <= 0.0 {
                4.0
            } else {
                inferred_dur_s.clamp(MIN_DURATION_S, MAX_DURATION_S)
            }
        }
    };
    let num_samples = (total_dur_s * sr as f64).round() as usize;

    // Render each track independently in parallel, then sum in strict track order for bit-exact determinism
    let track_buffers: Vec<(Vec<f64>, Vec<f64>)> = parsed
        .par_iter()
        .map(|pt| {
            let mut l = vec![0.0_f64; num_samples];
            let mut r = vec![0.0_f64; num_samples];
            match pt {
                ParsedTrack::Score { spec: tr, events, seed } => {
                    let gain = tr.gain.clamp(0.0, 2.0);
                    let pan = tr.pan.clamp(-1.0, 1.0);
                    for (n_idx, ev) in events.iter().enumerate() {
                        let note_seed = seed.wrapping_add((n_idx as u64).wrapping_mul(0x9E37_79B9));
                        render_note_into(ev, &tr.synth, bpm, sr, gain, pan, note_seed, &mut l, &mut r);
                    }
                }
                ParsedTrack::Math { spec: tr, compiled } => {
                    let gain = tr.gain.clamp(0.0, 2.0);
                    let pan = tr.pan.clamp(-1.0, 1.0);
                    let p = (pan + 1.0) * 0.25 * PI;
                    let g_l = gain * p.cos() * std::f64::consts::SQRT_2;
                    let g_r = gain * p.sin() * std::f64::consts::SQRT_2;
                    let sr_f = sr as f64;
                    let chunk = 4096usize;

                    // Compute stereo chunks in parallel, deterministically indexed by sample number
                    let pairs: Vec<(f64, f64)> = (0..num_samples)
                        .into_par_iter()
                        .chunks(chunk)
                        .flat_map_iter(|indices| {
                            let mut env = vec![0.0_f64; compiled.slot_count];
                            env[SLOT_DUR] = total_dur_s;
                            env[SLOT_SR] = sr_f;
                            indices.into_iter().map(move |i| {
                                env[SLOT_T] = i as f64 / sr_f;
                                let (sl, sr_v) = eval_audio_sample(compiled, &mut env);
                                (sl * g_l, sr_v * g_r)
                            })
                        })
                        .collect();

                    for (i, (sl, sr_v)) in pairs.into_iter().enumerate() {
                        l[i] = sl;
                        r[i] = sr_v;
                    }
                }
            }
            (l, r)
        })
        .collect();

    let mut mix_l = vec![0.0_f64; num_samples];
    let mut mix_r = vec![0.0_f64; num_samples];
    for (tl, tr) in &track_buffers {
        for i in 0..num_samples {
            mix_l[i] += tl[i];
            mix_r[i] += tr[i];
        }
    }

    // Concert hall stereo reverb
    apply_schroeder_reverb(&mut mix_l, &mut mix_r, sr, spec.reverb);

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
        for i in 0..num_samples {
            mix_l[i] = soft_knee(mix_l[i]);
            mix_r[i] = soft_knee(mix_r[i]);
        }
    } else if raw_peak > 0.96 {
        let scale = 0.95 / raw_peak;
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

    let (wav_bytes, sha256, clipped_samples) = encode_wav_16bit(&mix_l, &mix_r, sr);
    let render_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut sci_handoff = BTreeMap::new();
    sci_handoff.insert("duration".into(), AudioSciQuantity { value: (total_dur_s * 1000.0).round() / 1000.0, unit: "s".into() });
    sci_handoff.insert("rms_level".into(), AudioSciQuantity { value: (rms_db * 100.0).round() / 100.0, unit: "dB".into() });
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
        tracks_rendered: spec.tracks.len(),
        peak_linear: (peak * 10000.0).round() / 10000.0,
        peak_db: (peak_db * 100.0).round() / 100.0,
        rms_db: (rms_db * 100.0).round() / 100.0,
        dc_offset_l: (dc_offset_l * 10000.0).round() / 10000.0,
        dc_offset_r: (dc_offset_r * 10000.0).round() / 10000.0,
        dc_offset_warning,
        dominant_freq_hz,
        top_peaks_hz,
        spectral_centroid_hz,
        silence_pct: (silence_pct * 100.0).round() / 100.0,
        clipped_samples,
        stereo_corr: (stereo_corr * 10000.0).round() / 10000.0,
        sha256,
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
            reverb: 0.0,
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
            reverb: 0.25,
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
            reverb: 0.0,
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
            reverb: 0.0,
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
            reverb: 0.0,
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
