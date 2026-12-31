//! Sounds that came out wrong with a report that looked right, and requests that
//! were changed in silence or never ended.

use cgrm_audio::engine::hann_fft_magnitudes;
use cgrm_audio::{preset_spec, render_audio, AudioSpec, RenderedAudio};

fn render(json: &str) -> Result<RenderedAudio, String> {
    let spec: AudioSpec = serde_json::from_str(json).map_err(|e| e.to_string())?;
    render_audio(&spec)
}

fn note(engine: &str, pattern: &str) -> String {
    format!(r#"{{"reverb":0,"tracks":[{{"synth":{{{engine}}},"pattern":"{pattern}"}}]}}"#)
}

fn formula(code: &str, seconds: f64) -> String {
    format!(r#"{{"reverb":0,"duration_s":{seconds},"tracks":[{{"synth":{{"engine":"math"}},"math_code":"{code}","gain":0.65}}]}}"#)
}

fn rejects(json: &str, word: &str) {
    let e = render(json).map(|_| ()).expect_err(json);
    assert!(e.contains(word), "{json}\nerror was: {e}");
}

/// Frequency of the strongest line within 10% of `near`.
fn measure(x: &[f64], sr: u32, near: f64) -> f64 {
    let n = if x.len().is_power_of_two() { x.len() } else { x.len().next_power_of_two() / 2 };
    let mags = hann_fft_magnitudes(&x[..n]);
    let bin = f64::from(sr) / n as f64;
    let (lo, hi) = ((near * 0.9 / bin) as usize, (near * 1.1 / bin).ceil() as usize);
    let k = (lo.max(1)..=hi).max_by(|a, b| mags[*a].total_cmp(&mags[*b])).unwrap();
    let up = mags[k + 1] >= mags[k - 1];
    let ratio = mags[k + 1].max(mags[k - 1]) / mags[k];
    let delta = (2.0 * ratio - 1.0) / (ratio + 1.0);
    (k as f64 + if up { delta } else { -delta }) * bin
}

#[test]
fn a_plucked_string_is_in_tune() {
    for (name, hz) in [("A2", 110.0), ("A3", 220.0), ("A4", 440.0), ("A5", 880.0), ("C6", 1046.502)] {
        let a = render(&note(r#""engine":"karplus","damping":0.999"#, &format!("{name}:4"))).unwrap();
        let got = measure(&a.left[900..], a.sample_rate, hz);
        let cents = 1200.0 * (got / hz).log2();
        assert!(cents.abs() < 3.0, "{name}: {got:.2} Hz, {cents:+.1} cents");
    }
}

#[test]
fn a_bright_filter_stays_stable() {
    for cutoff in [1_000, 6_000, 12_000, 18_000, 40_000] {
        let engine = format!(r#""engine":"subtractive","waveform":"square","cutoff_hz":{cutoff},"resonance":6"#);
        let d = render(&note(&engine, "A3:4")).unwrap().diagnostics;
        assert!((d.dominant_freq_hz - 220.0).abs() < 0.2, "cutoff {cutoff}: {:?}", d.top_peaks_hz);
        assert_eq!(d.clipped_samples, 0, "cutoff {cutoff}");
    }
}

#[test]
fn doppler_is_that_of_a_moving_source() {
    let a = render_audio(&preset_spec("doppler").unwrap()).unwrap();
    let (v, d, c, f) = (65.0_f64, 16.0_f64, 343.0_f64, 440.0_f64);
    for t in [0.5, 1.5, 4.5, 5.4] {
        let ts: f64 = t - 3.0;
        let k = c * c - v * v;
        let te = (c * c * ts - (c * c * v * v * ts * ts + k * d * d).sqrt()) / k;
        let x = v * te;
        let want = f / (1.0 + v * x / (c * x.hypot(d)));
        let from = ((t - 0.093) * f64::from(a.sample_rate)) as usize;
        let mono: Vec<f64> = (from..from + 8192).map(|i| a.left[i] + a.right[i]).collect();
        let got = measure(&mono, a.sample_rate, want);
        assert!((got - want).abs() < 0.6, "at {t} s: {got:.2} Hz, expected {want:.2} Hz");
    }
}

#[test]
fn the_reported_frequency_is_the_one_in_the_file() {
    for hz in [20.0, 55.0, 100.3, 440.0, 1234.5, 15_000.0] {
        let d = render(&formula(&format!("s = 0.5 * sin(tau * {hz} * t); l = s; r = s"), 2.0)).unwrap().diagnostics;
        assert!((d.dominant_freq_hz - hz).abs() < 0.02, "{hz} Hz reported as {}", d.dominant_freq_hz);
    }
    let d = render(&formula("l = 0.5 * sin(tau * 440 * t); r = 0 - l", 2.0)).unwrap().diagnostics;
    assert!((d.dominant_freq_hz - 440.0).abs() < 0.02, "opposite phases: {}", d.dominant_freq_hz);
    let d = render(&formula("s = 0.2 * (sin(tau * 440 * t) + sin(tau * 444 * t)); l = s; r = s", 4.0)).unwrap().diagnostics;
    assert_eq!(d.top_peaks_hz.len(), 2, "{:?}", d.top_peaks_hz);
}

#[test]
fn a_formula_can_only_use_what_it_defines() {
    rejects(&formula("s = 0.5 * sin(tau * freq * t); l = s; r = s", 1.0), "freq");
    rejects(&formula("phi += tau * 440 / sr; l = 0.5 * sin(phi); r = l", 1.0), "phi");
    rejects(&formula("L = sin(tau * 440 * t); R = L", 1.0), "lower case");
    // `R` is a variable like any other, not the right channel.
    let d = render(&formula("R = 50; s = 0.2 * sin(tau * 440 * t) * R / 50; l = s; r = s", 1.0)).unwrap().diagnostics;
    assert!(d.dc_offset_r.abs() < 1e-3, "{}", d.dc_offset_r);
}

#[test]
fn a_cut_wave_is_reported() {
    assert_eq!(render(&formula("s = 1.9 * sin(tau * 440 * t); l = s; r = s", 1.0)).unwrap().diagnostics.clipped_samples, 0);
    assert!(render(&formula("s = 3 * sin(tau * 440 * t); l = s; r = s", 1.0)).unwrap().diagnostics.clipped_samples > 1000);
}

#[test]
fn nothing_is_changed_in_silence() {
    rejects(&formula("l = sin(tau * 440 * t); r = l", 120.0), "duration_s");
    rejects(&note(r#""engine":"piano""#, "A4:2"), "piano");
    rejects(&note(r#""engine":"subtractive","waveform":"noise""#, "A4:2"), "noise");
    rejects(&note(r#""engine":"fm","attack":1"#, "A4:2"), "attack");
    rejects(&note(r#""engine":"karplus""#, "9000Hz:2"), "9000");
    rejects(&note(r#""engine":"fm""#, &"C4:8 ".repeat(20)), "limit");
    let with = |field: &str| format!(r#"{{{field},"tracks":[{{"synth":{{"engine":"fm"}},"pattern":"A4:1"}}]}}"#);
    rejects(&with(r#""tempo":60"#), "tempo");
    rejects(&with(r#""bpm":600"#), "bpm");
    rejects(&with(r#""sample_rate":96000"#), "sample_rate");
}

#[test]
fn a_heavy_score_is_refused() {
    let many = "C4:0.001 ".repeat(20_000);
    rejects(&note(r#""engine":"fm","adsr":{"release":19}"#, &many), "too many notes");
    rejects(&note(r#""engine":"fm","adsr":{"release":1000}"#, "C4:1"), "release");
}
