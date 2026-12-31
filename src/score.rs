//! Compact Strudel/MML-inspired symbolic note, chord, rhythm, and frequency parser.
//!
//! Examples:
//! - `"D3:2 A3:2 F4:1 E4:1 D4:2"`
//! - `"[D3,F3,A3]:4@0.65 ~:1 [C3,E3,G3]:3@0.6"`
//! - `"440Hz:2 [440Hz,444Hz]:3"`
//! - `"kick:1 ~:0.5 hihat:0.5 snare:1 hihat:1"`

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NoteEvent {
    pub start_beat: f64,
    pub duration_beats: f64,
    pub freq_hz: f64,
    pub velocity: f64,
    pub drum_kind: Option<String>,
}

/// Convert pitch token (`C4`, `F#3`, `Bb4`, `440Hz`, `432.5hz`) to exact Hz.
pub fn parse_pitch_hz(token: &str, tuning_a4: f64) -> Result<f64, String> {
    let t = token.trim();
    if t.is_empty() {
        return Err("Empty pitch token.".into());
    }
    let low = t.to_ascii_lowercase();
    if let Some(hz_str) = low.strip_suffix("hz") {
        let hz: f64 = hz_str
            .trim()
            .parse()
            .map_err(|_| format!("Invalid frequency '{t}'."))?;
        if !hz.is_finite() || hz <= 0.0 || hz > 20_000.0 {
            return Err(format!("Frequency out of audible range (0..20000 Hz): {hz}"));
        }
        return Ok(hz);
    }

    let bytes = t.as_bytes();
    let letter = (bytes[0] as char).to_ascii_uppercase();
    let base_semi: i32 = match letter {
        'C' => 0,
        'D' => 2,
        'E' => 4,
        'F' => 5,
        'G' => 7,
        'A' => 9,
        'B' => 11,
        _ => return Err(format!("Unknown note letter in '{t}'.")),
    };
    let mut idx = 1usize;
    let mut accidental = 0i32;
    if idx < bytes.len() {
        match bytes[idx] as char {
            '#' => {
                accidental = 1;
                idx += 1;
            }
            _ if t[idx..].starts_with('♯') => {
                accidental = 1;
                idx += '♯'.len_utf8();
            }
            _ if t[idx..].starts_with('♭') => {
                accidental = -1;
                idx += '♭'.len_utf8();
            }
            'b' | 'B' if idx + 1 < bytes.len() => {
                accidental = -1;
                idx += 1;
            }
            _ => {}
        }
    }
    let oct_str = &t[idx..];
    let octave: i32 = oct_str
        .parse()
        .map_err(|_| format!("'{t}' is not a note. Write letter, # or b, and octave: C4, F#3, Bb4."))?;
    if !(-1..=9).contains(&octave) {
        return Err(format!("Octave out of range (-1..9) in '{t}'."));
    }
    let midi = (octave + 1) * 12 + base_semi + accidental;
    let hz = tuning_a4 * 2.0_f64.powf((midi as f64 - 69.0) / 12.0);
    Ok(hz)
}

fn is_drum_token(tok: &str) -> Option<&'static str> {
    match tok.to_ascii_lowercase().as_str() {
        "kick" | "bd" => Some("kick"),
        "snare" | "sd" => Some("snare"),
        "hihat" | "hh" | "hat" => Some("hihat"),
        "clap" | "cp" => Some("clap"),
        "timpani" | "timp" => Some("timpani"),
        "tom" => Some("tom"),
        _ => None,
    }
}

/// Bracket-aware tokenizer for symbolic score patterns.
/// Handles spaces inside chords (`[C4, E4, G4]:2`), adjacent bracket tokens (`[D2:2][F2:2]`),
/// and stray commas between tokens (`[D4:1],[C4:1]`).
fn tokenize_pattern(pattern: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut in_bracket = false;
    let chars: Vec<char> = pattern.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        if in_bracket {
            cur.push(ch);
            if ch == ']' {
                in_bracket = false;
                // Consume optional `:dur` and/or `@vel` suffix immediately following `]`
                while i + 1 < chars.len() {
                    let nxt = chars[i + 1];
                    if nxt.is_ascii_whitespace() || nxt == '[' || nxt == ',' {
                        break;
                    }
                    i += 1;
                    cur.push(chars[i]);
                }
                let t = cur.trim().to_string();
                if !t.is_empty() {
                    tokens.push(t);
                }
                cur.clear();
            }
        } else if ch == '[' {
            let t = cur.trim().to_string();
            if !t.is_empty() {
                tokens.push(t);
            }
            cur.clear();
            cur.push(ch);
            in_bracket = true;
        } else if ch.is_ascii_whitespace() || ch == ',' {
            let t = cur.trim().to_string();
            if !t.is_empty() {
                tokens.push(t);
            }
            cur.clear();
        } else {
            cur.push(ch);
        }
        i += 1;
    }
    let t = cur.trim().to_string();
    if !t.is_empty() {
        tokens.push(t);
    }
    tokens
}

/// How loud a note is, 0 to 1. MIDI's 0 to 127 used to be cut to 1: every note equally loud.
fn parse_velocity(text: &str, raw: &str) -> Result<f64, String> {
    match text.parse::<f64>() {
        Ok(v) if (0.0..=1.0).contains(&v) => Ok(v),
        Ok(v) => Err(format!("Velocity {v} in '{raw}' must be between 0 and 1 (100 of MIDI's 127 is @0.79).")),
        Err(_) => Err(format!("Invalid velocity in '{raw}'. Write NOTE:BEATS@VELOCITY, for example D4:1@0.6.")),
    }
}

/// Split optional `:dur` and `@vel` suffixes strictly AFTER any closing `]` bracket.
fn split_token_parts(raw: &str) -> Result<(&str, f64, f64), String> {
    let suffix_start = raw.rfind(']').map(|idx| idx + 1).unwrap_or(0);
    let suffix = &raw[suffix_start..];
    let prefix = &raw[..suffix_start];

    // Parse optional `@vel` in suffix
    let (suf_no_vel, vel) = if let Some((h, v_str)) = suffix.rsplit_once('@') {
        (h, parse_velocity(v_str, raw)?)
    } else {
        (suffix, 0.8)
    };

    let head = suf_no_vel.split(':').next().unwrap_or("");
    if suffix_start > 0 && !head.is_empty() {
        return Err(format!("After the chord in '{raw}' only :BEATS and @VELOCITY are read, not '{head}'. For example [C4,E4]:2@0.6."));
    }

    // Parse optional `:dur` in suffix
    let (pitch_part, explicit_dur) = if let Some((p, d_str)) = suf_no_vel.rsplit_once(':') {
        let d: f64 = d_str
            .parse()
            .map_err(|_| format!("Invalid duration in '{raw}'."))?;
        if !d.is_finite() || d <= 0.0 || d > 64.0 {
            return Err(format!("Duration out of bounds in '{raw}'."));
        }
        let pitch = if suffix_start > 0 { prefix } else { p };
        (pitch, Some(d))
    } else {
        let pitch = if suffix_start > 0 { prefix } else { suf_no_vel };
        (pitch, None)
    };

    // If chord `[...]` omitted outer `:dur`, infer duration from inner `:dur` (e.g. `[C4:2,E4:2]`) or default 1.0
    let dur = if let Some(d) = explicit_dur {
        d
    } else if pitch_part.starts_with('[') && pitch_part.ends_with(']') {
        let inner = &pitch_part[1..pitch_part.len() - 1];
        let mut inferred: Option<f64> = None;
        for part in inner.split(|c: char| c == ',' || c.is_ascii_whitespace()) {
            let p_no_vel = part.split_once('@').map(|(a, _)| a).unwrap_or(part);
            if let Some((_, ds)) = p_no_vel.rsplit_once(':') {
                if let Ok(dv) = ds.parse::<f64>() {
                    if dv.is_finite() && dv > 0.0 && dv <= 64.0 {
                        inferred = Some(inferred.map(|prev| prev.max(dv)).unwrap_or(dv));
                    }
                }
            }
        }
        inferred.unwrap_or(1.0)
    } else {
        1.0
    };

    Ok((pitch_part, dur, vel))
}

/// Notes joined by commas that look like a chord whose brackets are missing: `C4,E4,G4:2`, where
/// only the last note has beats, or `C4,E4,G4 F4,A4,C5`. They are played one after the other.
pub fn chord_without_brackets(pattern: &str) -> Option<String> {
    let mut outside = String::new();
    let mut depth = 0;
    for c in pattern.chars() {
        match c {
            '[' => depth += 1,
            ']' => depth -= 1,
            _ if depth <= 0 => outside.push(c),
            _ => {}
        }
    }
    let joined = outside.split(',').map(str::trim).collect::<Vec<_>>().join(",");
    let groups: Vec<&str> = joined.split_whitespace().collect();
    groups.iter().find(|g| {
        let notes: Vec<&str> = g.split(',').collect();
        let (last, before) = notes.split_last().unwrap();
        !before.is_empty()
            && before.iter().all(|n| n.starts_with(|c: char| c.is_ascii_alphabetic()) && !n.contains([':', '@']))
            && last.starts_with(|c: char| c.is_ascii_alphabetic())
            && (last.contains(':') || groups.len() > 1)
    }).map(|g| g.to_string())
}

/// Parse a compact pattern string into beat-aligned `NoteEvent`s.
pub fn parse_pattern(
    pattern: &str,
    start_offset_beats: f64,
    repeat: usize,
    tuning_a4: f64,
) -> Result<(Vec<NoteEvent>, f64), String> {
    let reps = repeat.max(1);
    let raw_tokens = tokenize_pattern(pattern);
    if raw_tokens.is_empty() {
        return Ok((Vec::new(), start_offset_beats));
    }

    let mut events = Vec::new();
    let mut cursor = start_offset_beats.max(0.0);

    for _ in 0..reps {
        for raw in &raw_tokens {
            if raw.chars().all(|c| c == '|') {
                continue; // a bar line
            }
            let (pitch_part, dur, vel) = split_token_parts(raw)?;

            if pitch_part == "~" || pitch_part.eq_ignore_ascii_case("r") {
                cursor += dur;
                continue;
            }

            if pitch_part.starts_with('[') && pitch_part.ends_with(']') {
                let inner = &pitch_part[1..pitch_part.len() - 1];
                let voices: Vec<&str> = inner
                    .split(|c: char| c == ',' || c.is_ascii_whitespace())
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                    .collect();
                if voices.is_empty() {
                    return Err(format!("Empty chord '{raw}'."));
                }
                // Beats after the bracket are those of every voice. Without them each voice
                // keeps its own, and its own loudness always counts.
                let outer = raw[raw.rfind(']').unwrap_or(0)..].contains(':');
                for vtok in voices {
                    let (vhead, vvel) = match vtok.split_once('@') {
                        Some((h, v)) => (h, parse_velocity(v, raw)?),
                        None => (vtok, vel),
                    };
                    let (vpitch, vdur) = match vhead.split_once(':') {
                        Some((p, d)) => (p, d.parse::<f64>().ok().filter(|d| *d > 0.0 && *d <= 64.0).ok_or_else(|| format!("Invalid duration in '{raw}'."))?),
                        None => (vhead, dur),
                    };
                    let duration_beats = if outer { dur } else { vdur };
                    let (freq_hz, drum_kind) = match is_drum_token(vpitch) {
                        Some(dk) => (if dk == "timpani" { 110.0 } else { 60.0 }, Some(dk.to_string())),
                        None => (parse_pitch_hz(vpitch, tuning_a4)?, None),
                    };
                    events.push(NoteEvent { start_beat: cursor, duration_beats, freq_hz, velocity: vvel, drum_kind });
                }
                cursor += dur;
                continue;
            }

            if let Some(dk) = is_drum_token(pitch_part) {
                events.push(NoteEvent {
                    start_beat: cursor,
                    duration_beats: dur,
                    freq_hz: if dk == "timpani" { 98.0 } else { 60.0 },
                    velocity: vel,
                    drum_kind: Some(dk.into()),
                });
            } else {
                let hz = parse_pitch_hz(pitch_part, tuning_a4)?;
                events.push(NoteEvent {
                    start_beat: cursor,
                    duration_beats: dur,
                    freq_hz: hz,
                    velocity: vel,
                    drum_kind: None,
                });
            }
            cursor += dur;
        }
    }

    Ok((events, cursor))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pitch_parsing_and_equal_temperament() {
        assert!((parse_pitch_hz("A4", 440.0).unwrap() - 440.0).abs() < 1e-9);
        assert!((parse_pitch_hz("A3", 440.0).unwrap() - 220.0).abs() < 1e-9);
        assert!((parse_pitch_hz("C4", 440.0).unwrap() - 261.6255653).abs() < 1e-5);
        assert!((parse_pitch_hz("432.5Hz", 440.0).unwrap() - 432.5).abs() < 1e-9);
    }

    #[test]
    fn test_pattern_chords_rests_drums_and_repeats() {
        let (evs, end) = parse_pattern("[D3,F3,A3]:2@0.6 ~:1 kick:1", 0.0, 2, 440.0).unwrap();
        assert!((end - 8.0).abs() < 1e-9);
        assert_eq!(evs.len(), 8); // (3 chord notes + 1 kick) * 2 repeats
        assert_eq!(evs[3].drum_kind.as_deref(), Some("kick"));
        assert!((evs[3].start_beat - 3.0).abs() < 1e-9);

        // Also tolerate per-voice duration hints, spaces inside chords, and adjacent brackets
        let (evs2, _) = parse_pattern("[E4:1.5,G4:1.5,B4:1.5]:3", 0.0, 1, 440.0).unwrap();
        assert_eq!(evs2.len(), 3);

        let (evs3, end3) = parse_pattern("[C4, E4, G4]:2 [C4:2,E4:2,G4:2] [D2:2][F2:2]", 0.0, 1, 440.0).unwrap();
        assert_eq!(evs3.len(), 8);
        assert!((end3 - 8.0).abs() < 1e-9);
    }
}
