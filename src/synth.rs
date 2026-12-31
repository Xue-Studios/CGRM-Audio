//! Pure-math deterministic float64 DSP synthesizers:
//! 1. Karplus-Strong physical plucked string (`karplus`)
//! 2. 2-Operator FM synthesis (`fm` — electric piano, bells, brass, warm bass)
//! 3. Band-limited polyBLEP subtractive synth + 2-pole SVF resonant filter (`subtractive` — symphonic strings, pads, leads)
//! 4. Pure-math physical percussion (`percussion` — kick, snare, hihat, clap, timpani)

use std::f64::consts::TAU;

use serde::{Deserialize, Serialize};

use crate::score::NoteEvent;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Adsr {
    #[serde(default = "def_attack")]
    pub attack: f64,
    #[serde(default = "def_decay")]
    pub decay: f64,
    #[serde(default = "def_sustain")]
    pub sustain: f64,
    #[serde(default = "def_release")]
    pub release: f64,
}

fn def_attack() -> f64 { 0.015 }
fn def_decay() -> f64 { 0.18 }
fn def_sustain() -> f64 { 0.65 }
fn def_release() -> f64 { 0.28 }

impl Default for Adsr {
    fn default() -> Self {
        Self {
            attack: def_attack(),
            decay: def_decay(),
            sustain: def_sustain(),
            release: def_release(),
        }
    }
}

impl Adsr {
    #[inline]
    pub fn sample(&self, t: f64, note_dur: f64) -> f64 {
        let a = self.attack.max(0.001);
        let d = self.decay.max(0.001);
        let s = self.sustain;
        let r = self.release.max(0.005);
        if t < 0.0 {
            return 0.0;
        }
        if t < note_dur {
            if t < a {
                t / a
            } else if t < a + d {
                1.0 - (1.0 - s) * ((t - a) / d)
            } else {
                s
            }
        } else {
            let rt = t - note_dur;
            if rt >= r {
                return 0.0;
            }
            let level_at_off = if note_dur < a {
                note_dur / a
            } else if note_dur < a + d {
                1.0 - (1.0 - s) * ((note_dur - a) / d)
            } else {
                s
            };
            level_at_off * (1.0 - rt / r).powf(1.6)
        }
    }
}

/// Deterministic XorShift64 PRNG for bit-exact noise/pluck excitation.
#[derive(Debug, Clone)]
pub struct DetRng(u64);

impl DetRng {
    pub fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        ((x >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SynthParams {
    /// "karplus" | "fm" | "subtractive" | "percussion" | "math"
    pub engine: String,
    #[serde(default)]
    pub adsr: Adsr,
    /// FM modulator-to-carrier frequency ratio (0.1 to 20)
    #[serde(default = "def_fm_ratio")]
    pub fm_ratio: f64,
    /// FM modulation index, or brightness (0 to 20)
    #[serde(default = "def_fm_index")]
    pub fm_index: f64,
    /// FM index exponential decay rate (1/s)
    #[serde(default = "def_fm_decay")]
    pub fm_decay: f64,
    /// Subtractive waveform: "saw" | "square" | "tri" | "sine"
    #[serde(default = "def_wave")]
    pub waveform: String,
    /// Filter cutoff Hz for subtractive/karplus brightness
    #[serde(default = "def_cutoff")]
    pub cutoff_hz: f64,
    /// Filter resonance Q (0.5 to 8)
    #[serde(default = "def_q")]
    pub resonance: f64,
    /// Stereo unison detune in cents (0 to 100; great for symphonic strings & pads)
    #[serde(default)]
    pub detune_cents: f64,
    /// Karplus-Strong damping factor (0.9 to 0.9999; 0.97 to 0.999 sounds like a string)
    #[serde(default = "def_damping")]
    pub damping: f64,
}

fn def_fm_ratio() -> f64 { 2.0 }
fn def_fm_index() -> f64 { 2.4 }
fn def_fm_decay() -> f64 { 3.5 }
fn def_wave() -> String { "saw".into() }
fn def_cutoff() -> f64 { 2400.0 }
fn def_q() -> f64 { 0.9 }
fn def_damping() -> f64 { 0.9955 }

impl SynthParams {
    /// Out of range is an error: these values used to be moved to the nearest one that
    /// works, and the report did not say so.
    pub fn check(&self) -> Result<(), String> {
        let ranges = [
            ("adsr.attack", self.adsr.attack, 0.0, 20.0, " (seconds)"),
            ("adsr.decay", self.adsr.decay, 0.0, 20.0, " (seconds)"),
            ("adsr.sustain", self.adsr.sustain, 0.0, 1.0, " (a level, 1 = full)"),
            ("adsr.release", self.adsr.release, 0.0, 20.0, " (seconds)"),
            ("fm_ratio", self.fm_ratio, 0.1, 20.0, ""),
            ("fm_index", self.fm_index, 0.0, 20.0, ""),
            ("fm_decay", self.fm_decay, 0.0, 100.0, " (1/s)"),
            ("cutoff_hz", self.cutoff_hz, 20.0, 96_000.0, ""),
            ("resonance", self.resonance, 0.5, 8.0, ""),
            ("detune_cents", self.detune_cents, 0.0, 100.0, ""),
            ("damping", self.damping, 0.9, 0.9999, ""),
        ];
        match ranges.iter().find(|(_, v, lo, hi, _)| !(*lo..=*hi).contains(v)) {
            Some((name, v, lo, hi, unit)) => Err(format!("{name} is {v}. It must be between {lo} and {hi}{unit}.")),
            None => Ok(()),
        }
    }

    /// Settings that were given and that this engine does not read.
    pub fn unused(&self) -> Vec<&'static str> {
        let d = Self::default();
        let engine = self.engine.to_ascii_lowercase();
        let changed = [
            ("waveform", self.waveform != d.waveform, "subtractive"),
            ("resonance", self.resonance != d.resonance, "subtractive"),
            ("detune_cents", self.detune_cents != d.detune_cents, "subtractive"),
            ("fm_ratio", self.fm_ratio != d.fm_ratio, "fm"),
            ("fm_index", self.fm_index != d.fm_index, "fm"),
            ("fm_decay", self.fm_decay != d.fm_decay, "fm"),
            ("damping", self.damping != d.damping, "karplus"),
        ];
        changed.iter().filter(|(_, given, of)| *given && *of != engine).map(|(name, ..)| *name).collect()
    }
}

impl Default for SynthParams {
    fn default() -> Self {
        Self {
            engine: "fm".into(),
            adsr: Adsr::default(),
            fm_ratio: def_fm_ratio(),
            fm_index: def_fm_index(),
            fm_decay: def_fm_decay(),
            waveform: def_wave(),
            cutoff_hz: def_cutoff(),
            resonance: def_q(),
            detune_cents: 0.0,
            damping: def_damping(),
        }
    }
}

#[inline]
fn poly_blep(t: f64, dt: f64) -> f64 {
    if t < dt {
        let x = t / dt;
        x + x - x * x - 1.0
    } else if t > 1.0 - dt {
        let x = (t - 1.0) / dt;
        x * x + x + x + 1.0
    } else {
        0.0
    }
}

#[inline]
fn osc_sample(wave: &str, phase: f64, dt: f64) -> f64 {
    match wave {
        "sine" | "sin" => (phase * TAU).sin(),
        "tri" | "triangle" => 4.0 * (phase - (phase + 0.5).floor()).abs() - 1.0,
        "square" | "sqr" => {
            let mut y = if phase < 0.5 { 1.0 } else { -1.0 };
            y += poly_blep(phase, dt);
            y -= poly_blep((phase + 0.5) % 1.0, dt);
            y
        }
        _ => {
            // Band-limited sawtooth
            let mut y = 2.0 * phase - 1.0;
            y -= poly_blep(phase, dt);
            y
        }
    }
}

/// Render a single note into stereo `(left, right)` buffers starting at `start_sample`.
pub fn render_note_into(
    ev: &NoteEvent,
    params: &SynthParams,
    bpm: f64,
    sr: u32,
    gain: f64,
    pan: f64,
    seed: u64,
    out_l: &mut [f64],
    out_r: &mut [f64],
) {
    let sec_per_beat = 60.0 / bpm;
    let start_s = ev.start_beat * sec_per_beat;
    let dur_s = ev.duration_beats * sec_per_beat;
    let start_idx = (start_s * sr as f64).round() as usize;
    if start_idx >= out_l.len() {
        return;
    }

    // Equal-power stereo panning (-1 = left, 0 = center, +1 = right)
    let p = (pan + 1.0) * 0.25 * std::f64::consts::PI;
    let g_l = gain * ev.velocity * p.cos();
    let g_r = gain * ev.velocity * p.sin();

    match params.engine.to_ascii_lowercase().as_str() {
        "karplus" => render_karplus(ev.freq_hz, dur_s, params, sr, start_idx, g_l, g_r, seed, out_l, out_r),
        "subtractive" => render_subtractive(ev.freq_hz, dur_s, params, sr, start_idx, g_l, g_r, out_l, out_r),
        "percussion" => {
            let kind = ev.drum_kind.as_deref().unwrap_or("kick");
            render_percussion(kind, ev.freq_hz, sr, start_idx, g_l, g_r, seed, out_l, out_r);
        }
        _ => render_fm(ev.freq_hz, dur_s, params, sr, start_idx, g_l, g_r, out_l, out_r),
    }
}

fn render_fm(
    freq: f64,
    dur_s: f64,
    params: &SynthParams,
    sr: u32,
    start_idx: usize,
    g_l: f64,
    g_r: f64,
    out_l: &mut [f64],
    out_r: &mut [f64],
) {
    let total_s = dur_s + params.adsr.release.max(0.02);
    let n = ((total_s * sr as f64).ceil() as usize).min(out_l.len() - start_idx);
    let sr_f = sr as f64;
    let fm_f = freq * params.fm_ratio;
    let idx0 = params.fm_index;
    let dec = params.fm_decay;

    for i in 0..n {
        let t = i as f64 / sr_f;
        let env = params.adsr.sample(t, dur_s);
        let mod_idx = idx0 * (-dec * t).exp();
        let mod_sig = (TAU * fm_f * t).sin();
        // Subtle 2nd harmonic warmth
        let carrier = (TAU * freq * t + mod_idx * mod_sig).sin() + 0.12 * (TAU * 2.0 * freq * t).sin() * (-4.0 * t).exp();
        let y = carrier * env * 0.85;
        out_l[start_idx + i] += y * g_l;
        out_r[start_idx + i] += y * g_r;
    }
}

fn render_karplus(
    freq: f64,
    dur_s: f64,
    params: &SynthParams,
    sr: u32,
    start_idx: usize,
    g_l: f64,
    g_r: f64,
    seed: u64,
    out_l: &mut [f64],
    out_r: &mut [f64],
) {
    let sr_f = sr as f64;
    // One trip around the loop has to last one period. The two-point average below
    // adds half a sample; without it, and with a longer buffer, notes came out flat
    // (a third of a semitone at A4, one and a half at A6).
    let period = (sr_f / freq).max(4.0) - 0.5;
    let buf_len = period.ceil() as usize;
    let frac = buf_len as f64 - period;

    // Plucked string excitation: gentle smoothed deterministic noise burst
    let mut rng = DetRng::new(seed ^ freq.to_bits());
    let mut buf = vec![0.0_f64; buf_len];
    let mut prev_n = 0.0;
    let bright = (params.cutoff_hz / 6000.0).clamp(0.15, 0.95);
    for slot in &mut buf {
        let raw = rng.next_f64();
        prev_n = prev_n * (1.0 - bright) + raw * bright;
        *slot = prev_n;
    }
    // Remove DC offset from initial burst
    let mean = buf.iter().sum::<f64>() / buf.len() as f64;
    for slot in &mut buf {
        *slot -= mean;
    }

    let damp = params.damping;
    let total_s = dur_s + params.adsr.release.max(0.35);
    let n = ((total_s * sr_f).ceil() as usize).min(out_l.len() - start_idx);

    let mut pos = 0usize;
    let mut prev_out = 0.0;
    for i in 0..n {
        let t = i as f64 / sr_f;
        let idx0 = pos % buf_len;
        let idx1 = (pos + 1) % buf_len;
        // Between a delay of `buf_len` and of `buf_len - 1` samples
        let s0 = buf[idx0];
        let s1 = buf[idx1];
        let y = s0 * (1.0 - frac) + s1 * frac;
        let filtered = damp * 0.5 * (y + prev_out);
        prev_out = y;
        buf[idx0] = filtered;
        pos += 1;

        // Soft fade at release tail so notes never click
        let rel_env = if t > dur_s {
            (1.0 - (t - dur_s) / params.adsr.release.max(0.35)).clamp(0.0, 1.0)
        } else {
            (t / 0.004).min(1.0)
        };
        let out = y * rel_env * 1.15;
        out_l[start_idx + i] += out * g_l;
        out_r[start_idx + i] += out * g_r;
    }
}

fn render_subtractive(
    freq: f64,
    dur_s: f64,
    params: &SynthParams,
    sr: u32,
    start_idx: usize,
    g_l: f64,
    g_r: f64,
    out_l: &mut [f64],
    out_r: &mut [f64],
) {
    let sr_f = sr as f64;
    let total_s = dur_s + params.adsr.release.max(0.04);
    let n = ((total_s * sr_f).ceil() as usize).min(out_l.len() - start_idx);
    let wave = params.waveform.to_ascii_lowercase();

    // 3-voice stereo unison when detune_cents > 0 (lush symphonic strings / pads)
    let detune_ratio = 2.0_f64.powf(params.detune_cents / 1200.0);
    let f_mid = freq;
    let f_lo = freq / detune_ratio;
    let f_hi = freq * detune_ratio;

    let mut p_mid = 0.0;
    let mut p_lo = 0.17;
    let mut p_hi = 0.63;

    // 2-pole State-Variable Lowpass Filter (per channel), in its implicit form: the
    // Chamberlin form it replaces blew up with bright settings (cutoff above sr/6).
    let base_cut = params.cutoff_hz.min(sr_f * 0.42);
    let q = params.resonance;
    let damp = 1.0 / q;
    let mut state_l = (0.0, 0.0);
    let mut state_r = (0.0, 0.0);

    for i in 0..n {
        let t = i as f64 / sr_f;
        let env = params.adsr.sample(t, dur_s);

        let dt_m = f_mid / sr_f;
        let dt_l = f_lo / sr_f;
        let dt_h = f_hi / sr_f;

        let sm = osc_sample(&wave, p_mid, dt_m);
        let (raw_l, raw_r) = if params.detune_cents > 0.2 {
            let sl = osc_sample(&wave, p_lo, dt_l);
            let sh = osc_sample(&wave, p_hi, dt_h);
            ((sm * 0.5 + sl * 0.35 + sh * 0.15), (sm * 0.5 + sh * 0.35 + sl * 0.15))
        } else {
            (sm, sm)
        };

        p_mid = (p_mid + dt_m) % 1.0;
        p_lo = (p_lo + dt_l) % 1.0;
        p_hi = (p_hi + dt_h) % 1.0;

        // Gentle envelope modulation on cutoff for expressive brass/string swell
        let cut = (base_cut * (0.45 + 0.55 * env)).min(sr_f * 0.42);
        let g = (std::f64::consts::PI * cut / sr_f).tan();
        let lp_l = svf_lowpass(&mut state_l, raw_l, g, damp);
        let lp_r = svf_lowpass(&mut state_r, raw_r, g, damp);

        out_l[start_idx + i] += lp_l * env * g_l * 0.72;
        out_r[start_idx + i] += lp_r * env * g_r * 0.72;
    }
}

/// One sample of a trapezoidal state-variable lowpass. Stable for any cutoff below sr/2.
#[inline]
fn svf_lowpass(state: &mut (f64, f64), x: f64, g: f64, damp: f64) -> f64 {
    let (ic1, ic2) = *state;
    let a1 = 1.0 / (1.0 + g * (g + damp));
    let v3 = x - ic2;
    let v1 = a1 * ic1 + g * a1 * v3;
    let v2 = ic2 + g * v1;
    *state = (2.0 * v1 - ic1, 2.0 * v2 - ic2);
    v2
}

fn render_percussion(
    kind: &str,
    freq_hint: f64,
    sr: u32,
    start_idx: usize,
    g_l: f64,
    g_r: f64,
    seed: u64,
    out_l: &mut [f64],
    out_r: &mut [f64],
) {
    let sr_f = sr as f64;
    let dur_s = match kind {
        "timpani" => 1.45,
        "kick" => 0.45,
        "tom" => 0.55,
        "snare" | "clap" => 0.28,
        "hihat" => 0.11,
        _ => 0.35,
    };
    let n = ((dur_s * sr_f).ceil() as usize).min(out_l.len() - start_idx);
    let mut rng = DetRng::new(seed ^ (start_idx as u64).wrapping_mul(0x9E37_79B9));
    let mut phase = 0.0;
    let mut hp_prev = 0.0;

    for i in 0..n {
        let t = i as f64 / sr_f;
        let y = match kind {
            "kick" => {
                let f = 48.0 + 115.0 * (-28.0 * t).exp();
                phase += TAU * f / sr_f;
                let env = (-8.5 * t).exp() * (t / 0.002).min(1.0);
                (phase.sin() * 1.15).tanh() * env
            }
            "tom" => {
                let f = 95.0 + 60.0 * (-14.0 * t).exp();
                phase += TAU * f / sr_f;
                phase.sin() * (-7.5 * t).exp() * (t / 0.003).min(1.0)
            }
            "timpani" => {
                // Symphonic kettledrum: pitched membrane fundamental + 1.5x & 1.98x circular modes
                let f0 = freq_hint.clamp(65.0, 180.0) * (1.0 + 0.14 * (-22.0 * t).exp());
                phase += TAU * f0 / sr_f;
                let env = (-2.6 * t).exp() * (t / 0.006).min(1.0);
                let strike = rng.next_f64() * (-75.0 * t).exp() * 0.28;
                let body = phase.sin() + 0.38 * (phase * 1.50).sin() * (-5.0 * t).exp()
                    + 0.18 * (phase * 1.98).sin() * (-7.0 * t).exp();
                (body * 0.72 + strike) * env
            }
            "snare" => {
                let body_f = 185.0 * (1.0 + 0.5 * (-35.0 * t).exp());
                phase += TAU * body_f / sr_f;
                let noise = rng.next_f64();
                let hp = noise - 0.82 * hp_prev;
                hp_prev = noise;
                let body = phase.sin() * (-18.0 * t).exp() * 0.55;
                let wires = hp * (-13.0 * t).exp() * 0.65;
                (body + wires) * (t / 0.0015).min(1.0)
            }
            "clap" => {
                let noise = rng.next_f64();
                let hp = noise - 0.75 * hp_prev;
                hp_prev = noise;
                let burst = (-16.0 * t).exp()
                    * (1.0 + 0.5 * ((t * 110.0).sin().max(0.0) * (-40.0 * t).exp()));
                hp * burst * 0.7
            }
            _ => {
                // Crisp metallic hi-hat
                let noise = rng.next_f64();
                let hp = noise - 0.94 * hp_prev;
                hp_prev = noise;
                hp * (-38.0 * t).exp() * 0.45
            }
        };
        out_l[start_idx + i] += y * g_l;
        out_r[start_idx + i] += y * g_r;
    }
}
