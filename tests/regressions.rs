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

/// Second round: ways of writing a formula that were read as another formula.
#[test]
fn a_formula_is_read_as_written_or_refused() {
    let level = |x: &[f64]| (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).sqrt();
    // `e` and `dur` are also names that people give to an envelope and a length.
    let a = render(&formula("e = exp(-3 * t); s = 0.5 * e * sin(tau * 440 * t); l = s; r = s", 2.0)).unwrap();
    let (first, second) = a.left.split_at(a.left.len() / 2);
    assert!(level(second) < 0.1 * level(first), "the envelope does not fade");
    let a = render(&formula("dur = dur / 2; s = 0.5 * sin(tau * 440 * t) * (t < dur ? 1 : 0); l = s; r = s", 2.0)).unwrap();
    let (first, second) = a.left.split_at(a.left.len() / 2);
    assert!(level(first) > 0.2 && level(&second[10..]) < 1e-6, "{} {}", level(first), level(second));

    rejects(&formula("l = 0.5 sin(tau * 440 * t); r = l", 1.0), "sin");
    rejects(&formula("k = t // 0.5\\ns = sin(tau * 440 * k); l = s; r = s", 1.0), "floor");
    rejects(&formula("s = (0.2 < t < 0.4 ? 1 : 0) * sin(tau * 440 * t); l = s; r = s", 1.0), "range");
    rejects(&formula("left = sin(tau * 440 * t); right = sin(tau * 660 * t)", 1.0), "called l and r");
    rejects(&formula("l = sin(tau * 440 * t); R = sin(tau * 660 * t)", 1.0), "lower case");
    rejects(&formula("r = sin(tau * 440 * t)", 1.0), "not l");
    rejects(&formula("l = 0.65; f = 100 / l; s = sin(tau * f * t)", 1.0), "last");
    // Lines without `;`, comments and a sum over two lines are still fine.
    let code = "s = 0.3 * sin(tau * 440 * t); // the tone\\ns = s\\n  + 0.1 * sin(tau * 880 * t) # and its octave\\nl = s\\nr = s";
    assert_eq!(render(&formula(code, 1.0)).unwrap().diagnostics.top_peaks_hz.len(), 2);
}

#[test]
fn a_tone_that_the_file_cannot_hold_is_not_another_tone() {
    for hz in [23_000, 25_000, 44_100, 100_000, 176_400, 180_000] {
        rejects(&formula(&format!("s = 0.5 * sin(tau * {hz} * t); l = s; r = s"), 1.0), "22050");
    }
    let d = render(&formula("s = 0.5 * sin(tau * 15000 * t); l = s; r = s", 1.0)).unwrap().diagnostics;
    assert!(d.warnings.is_empty(), "{:?}", d.warnings);
}

#[test]
fn a_value_that_was_made_up_is_said() {
    let warns = |json: &str, word: &str| {
        let w = render(json).unwrap().diagnostics.warnings;
        assert!(w.iter().any(|w| w.contains(word)), "{json}\nwarnings: {w:?}");
    };
    warns(&formula("u = tau * 200 * (t - 0.5); s = sin(u) / u; l = s; r = s", 1.0), "divides by zero in 1 of");
    warns(&formula("l = sqrt(0 - t); r = sin(tau * 440 * t)", 1.0), "root of a negative");
    warns(&formula("s = 1.9 * sin(tau * 440 * t); l = s; r = s", 1.0), "turned down");
    warns(&formula("s = 0.3 + 0.1 * sin(tau * 440 * t); l = s; r = s", 1.0), "centred");
    warns(&formula("s = sin(tau * 5 * t); l = s; r = s", 1.0), "No tone");
    warns(&formula("s = 0 * t; l = s; r = s", 1.0), "silent");
    warns(r#"{"tracks":[{"synth":{"engine":"math"},"math_code":"l = 0.5 * sin(tau * 440 * t); r = l"}]}"#, "duration_s");
    warns(r#"{"duration_s":2,"tracks":[{"synth":{"engine":"fm"},"pattern":"C4:4 E4:4"}]}"#, "left out");
    warns(&note(r#""engine":"fm","waveform":"square""#, "A4:1"), "waveform");
    warns(&note(r#""engine":"fm","adsr":{"attack":10}"#, "A4:1"), "attack");
    warns(&note(r#""engine":"fm","fm_ratio":12,"fm_index":8"#, "A6:1"), "partials");
}

#[test]
fn a_setting_out_of_range_is_an_error_everywhere() {
    for (field, value) in [
        ("damping", "0.5"), ("fm_ratio", "40"), ("fm_index", "40"), ("resonance", "20"), ("detune_cents", "300"),
        ("cutoff_hz", "2"), ("fm_decay", "-1"),
    ] {
        rejects(&note(&format!(r#""engine":"fm","{field}":{value}"#), "A4:1"), field);
    }
    for (field, value) in [("attack", "-1"), ("decay", "-1"), ("sustain", "80")] {
        rejects(&note(&format!(r#""engine":"fm","adsr":{{"{field}":{value}}}"#), "A4:1"), field);
    }
    for (field, value) in [("gain", "5"), ("gain", "-6"), ("pan", "50"), ("start_beat", "-4")] {
        rejects(&format!(r#"{{"tracks":[{{"synth":{{"engine":"fm"}},"pattern":"A4:1","{field}":{value}}}]}}"#), field);
    }
    rejects(r#"{"reverb":30,"tracks":[{"synth":{"engine":"fm"},"pattern":"A4:1"}]}"#, "reverb");
}

#[test]
fn what_an_engine_does_not_play_is_an_error() {
    rejects(&note(r#""engine":"fm""#, "kick:1 snare:1"), "percussion");
    rejects(&note(r#""engine":"percussion""#, "C4:1 E4:1"), "not notes");
    let math = |field: &str| format!(r#"{{"duration_s":2,"tracks":[{{"synth":{{"engine":"math"}},"math_code":"l = sin(t); r = l",{field}}}]}}"#);
    rejects(&math(r#""pattern":"C4:1""#), "pattern");
    rejects(&math(r#""start_beat":4"#), "start_beat");
    rejects(&math(r#""repeat":4"#), "repeat");
    rejects(r#"{"tracks":[{"synth":{"engine":"fm"},"pattern":"C4:1","math_code":"l = 0"}]}"#, "math_code");
    // `tom` was played as a cymbal.
    let d = render(&note(r#""engine":"percussion""#, "tom:1")).unwrap().diagnostics;
    assert!((60.0..160.0).contains(&d.dominant_freq_hz), "{}", d.dominant_freq_hz);
}

#[test]
fn a_chord_keeps_what_each_voice_says() {
    let sine = r#""engine":"subtractive","waveform":"sine","cutoff_hz":18000"#;
    let a = render(&note(sine, "[A3@1.0, A5@0.05]:4")).unwrap();
    let (low, high) = (a.diagnostics.top_peaks_hz[0], a.diagnostics.top_peaks_hz.len());
    assert!((low - 220.0).abs() < 1.0 && high == 1, "{:?}", a.diagnostics.top_peaks_hz);
    // The short voice stops while the long one goes on.
    let a = render(&note(sine, "[A3:4, A5:1]")).unwrap();
    let from = a.sample_rate as usize;
    let mags = hann_fft_magnitudes(&a.left[from..from + 16_384]);
    let at = |hz: f64| mags[(hz * 16_384.0 / 44_100.0).round() as usize];
    assert!(at(880.0) < 1e-3 * at(220.0), "{} {}", at(880.0), at(220.0));
    for bad in ["[C4,E4]*2", "[C4,E4]4", "C4:1@100", "C4:1@-1", "[C4@90,E4]:1", "C:1"] {
        assert!(render(&note(sine, bad)).is_err(), "{bad}");
    }
    assert_eq!(render(&note(sine, "C♯4:1 | D♭4:1")).unwrap().diagnostics.sha256, render(&note(sine, "C#4:1 Db4:1")).unwrap().diagnostics.sha256);
}

#[test]
fn the_report_separates_the_note_from_its_harmonic_and_the_score_from_its_tail() {
    let d = render(&note(r#""engine":"karplus","damping":0.999,"cutoff_hz":6000"#, "E3:1 G3:1 B3:1")).unwrap().diagnostics;
    let note_hz = [164.81, 196.0, 246.94];
    let is_note = note_hz.iter().any(|n| (d.dominant_freq_hz / n - 1.0).abs() < 0.012);
    assert!(d.dominant_source.unwrap().starts_with(if is_note { "the note" } else { "harmonic" }), "{}", d.dominant_freq_hz);
    assert_eq!(d.score_end_s, Some(1.8));
    assert!(d.duration_s > 1.8);
}

#[test]
fn a_formula_gets_no_echo_unless_it_asks_for_one() {
    let with = |reverb: &str| format!(r#"{{{reverb}"duration_s":2,"tracks":[{{"synth":{{"engine":"math"}},"math_code":"s = 0.3 * sin(tau * 440 * t); l = s; r = s"}}]}}"#);
    let sha = |json: String| render(&json).unwrap().diagnostics.sha256;
    assert_eq!(sha(with("")), sha(with(r#""reverb":0,"#)));
    assert_ne!(sha(with("")), sha(with(r#""reverb":0.22,"#)));
}

#[test]
fn heavy_formulas_are_refused() {
    let heavy = format!("s = ({}) / 90; l = s; r = s", vec!["fbm(t * 9, 1)"; 90].join(" + "));
    let track = format!(r#"{{"synth":{{"engine":"math"}},"math_code":"{heavy}"}}"#);
    rejects(&format!(r#"{{"duration_s":60,"tracks":[{}]}}"#, vec![track; 24].join(",")), "too heavy");
}

#[test]
fn every_example_and_preset_is_clean() {
    for name in ["symphony", "doppler", "beats_harmonics"] {
        let d = render_audio(&preset_spec(name).unwrap()).unwrap().diagnostics;
        assert!(d.warnings.is_empty(), "{name}: {:?}", d.warnings);
    }
}

/// Height of the brightest row of the spectrogram, 0 at its foot and 1 at its top.
fn brightest_row(json: &str) -> f64 {
    let a = render(json).unwrap();
    let bytes = cgrm_audio::render_audio_viz_png(&a.left, &a.right, a.sample_rate, &a.diagnostics).unwrap();
    let mut reader = png::Decoder::new(std::io::Cursor::new(bytes)).read_info().unwrap();
    let mut buf = vec![0; reader.output_buffer_size()];
    reader.next_frame(&mut buf).unwrap();
    let light = |y: usize| -> u32 { (400..1200).map(|x| buf[(y * 1600 + x) * 3..][..3].iter().map(|v| u32::from(*v)).sum::<u32>()).sum() };
    let y = (422..834).max_by_key(|y| light(*y)).unwrap();
    (835 - y) as f64 / 415.0
}

#[test]
fn the_picture_shows_the_loudest_tone_where_it_is() {
    let pair = |hz: f64| formula(&format!("s = 0.4 * sin(tau * {hz} * t) + 0.1 * sin(tau * 440 * t); l = s; r = s"), 1.0);
    for (hz, top) in [(1000.0, 4400.0), (6000.0, 8800.0), (9000.0, 22_050.0)] {
        let got = brightest_row(&pair(hz)) * top;
        assert!((got - hz).abs() < 0.01 * top, "{hz} Hz is drawn at {got:.0} Hz");
    }
    // Opposite phases used to be added and drawn as silence.
    let got = brightest_row(&formula("s = 0.4 * sin(tau * 2000 * t); l = s; r = 0 - s", 1.0)) * 4400.0;
    assert!((got - 2000.0).abs() < 44.0, "{got}");
}

#[test]
fn a_chord_without_brackets_is_said() {
    let warned = |pattern: &str| {
        let w = render(&note(r#""engine":"fm""#, pattern)).unwrap().diagnostics.warnings;
        w.iter().find(|w| w.contains("For a chord write")).cloned()
    };
    assert!(warned("C4,E4,G4:2").unwrap().contains("[C4,E4,G4]:2"));
    assert!(warned("C4, E4, G4:2@0.5").unwrap().contains("[C4,E4,G4]:2@0.5"));
    assert!(warned("C4,E4,G4 F4,A4,C5").unwrap().contains("[C4,E4,G4]."));
    // Chords, and melodies that say what they are
    for fine in ["[C4,E4,G4]:2", "[C4,E4,G4]:2,[F4,A4,C5]:2", "C4:1,E4:1,G4:2", "C4 E4 G4:2", "C4,D4,E4,F4", "C4:1 ~:1 [E4,G4]:1"] {
        assert_eq!(warned(fine), None, "{fine}");
    }
}
