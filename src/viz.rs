//! Pure-Rust deterministic dual-panel audio visualizer (`1600×900` PNG):
//! - Top Panel: Stereo Time-Domain Waveform Oscilloscope (Left cyan / Right amber)
//! - Bottom Panel: STFT Radix-2 FFT Spectrogram (Inferno scientific colormap, 0..4400 Hz or as far up as the sound reaches)
//! - Header & Axis Telemetry: Crisp embedded 5×7 scientific bitmap font (zero external font deps)

use std::io::BufWriter;

use crate::engine::{hann_fft_magnitudes, AudioDiagnostics};

const W: usize = 1600;
const H: usize = 900;

fn set_px(buf: &mut [u8], x: i32, y: i32, rgb: [u8; 3]) {
    if x < 0 || y < 0 || x >= W as i32 || y >= H as i32 {
        return;
    }
    let idx = (y as usize * W + x as usize) * 3;
    buf[idx] = rgb[0];
    buf[idx + 1] = rgb[1];
    buf[idx + 2] = rgb[2];
}

fn blend_px(buf: &mut [u8], x: i32, y: i32, rgb: [u8; 3], alpha: f64) {
    if x < 0 || y < 0 || x >= W as i32 || y >= H as i32 {
        return;
    }
    let a = alpha.clamp(0.0, 1.0);
    let idx = (y as usize * W + x as usize) * 3;
    buf[idx] = (buf[idx] as f64 * (1.0 - a) + rgb[0] as f64 * a).round() as u8;
    buf[idx + 1] = (buf[idx + 1] as f64 * (1.0 - a) + rgb[1] as f64 * a).round() as u8;
    buf[idx + 2] = (buf[idx + 2] as f64 * (1.0 - a) + rgb[2] as f64 * a).round() as u8;
}

fn fill_rect(buf: &mut [u8], x0: i32, y0: i32, x1: i32, y1: i32, rgb: [u8; 3]) {
    for y in y0.max(0)..y1.min(H as i32) {
        for x in x0.max(0)..x1.min(W as i32) {
            set_px(buf, x, y, rgb);
        }
    }
}

fn stroke_rect(buf: &mut [u8], x0: i32, y0: i32, x1: i32, y1: i32, rgb: [u8; 3]) {
    for x in x0..=x1 {
        set_px(buf, x, y0, rgb);
        set_px(buf, x, y1, rgb);
    }
    for y in y0..=y1 {
        set_px(buf, x0, y, rgb);
        set_px(buf, x1, y, rgb);
    }
}

/// Perceptually uniform Inferno/Magma scientific colormap (`t in [0, 1]`).
fn inferno_rgb(t: f64) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    let stops: [(f64, [f64; 3]); 6] = [
        (0.00, [11.0, 15.0, 22.0]),
        (0.18, [38.0, 20.0, 82.0]),
        (0.42, [132.0, 32.0, 107.0]),
        (0.66, [217.0, 79.0, 56.0]),
        (0.86, [250.0, 168.0, 36.0]),
        (1.00, [252.0, 248.0, 180.0]),
    ];
    for w in stops.windows(2) {
        let (t0, c0) = w[0];
        let (t1, c1) = w[1];
        if t <= t1 {
            let u = ((t - t0) / (t1 - t0)).clamp(0.0, 1.0);
            return [
                (c0[0] + (c1[0] - c0[0]) * u).round() as u8,
                (c0[1] + (c1[1] - c0[1]) * u).round() as u8,
                (c0[2] + (c1[2] - c0[2]) * u).round() as u8,
            ];
        }
    }
    [252, 248, 180]
}

/// Compact 5×7 uppercase + digits + symbols bitmap font for scientific annotations.
fn glyph_5x7(c: char) -> [u8; 7] {
    match c.to_ascii_uppercase() {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01111, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b01111],
        'D' => [0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01111, 0b10000, 0b10000, 0b10011, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10011, 0b10101, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        ':' => [0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        '/' => [0b00001, 0b00010, 0b00100, 0b00100, 0b01000, 0b10000, 0b00000],
        '(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        ')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        '%' => [0b11001, 0b11010, 0b00100, 0b00100, 0b01011, 0b10011, 0b00000],
        '|' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        '=' => [0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000],
        '&' => [0b01100, 0b10010, 0b10100, 0b01000, 0b10101, 0b10010, 0b01101],
        '_' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111],
        _ => [0; 7],
    }
}

fn draw_text(buf: &mut [u8], x: i32, y: i32, text: &str, scale: i32, rgb: [u8; 3]) {
    let mut cx = x;
    for ch in text.chars() {
        let g = glyph_5x7(ch);
        for (row, &bits) in g.iter().enumerate() {
            for col in 0..5 {
                if (bits & (1 << (4 - col))) != 0 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            set_px(buf, cx + col * scale + sx, y + row as i32 * scale + sy, rgb);
                        }
                    }
                }
            }
        }
        cx += 6 * scale;
    }
}

/// Render stereo audio + STFT spectrogram to a `1600×900` PNG byte buffer.
pub fn render_audio_viz_png(
    left: &[f64],
    right: &[f64],
    sr: u32,
    diag: &AudioDiagnostics,
) -> Result<Vec<u8>, String> {
    let mut img = vec![0u8; W * H * 3];
    // Obsidian background #0B0F14
    fill_rect(&mut img, 0, 0, W as i32, H as i32, [11, 15, 20]);

    // Header bar
    fill_rect(&mut img, 0, 0, W as i32, 68, [16, 22, 31]);
    fill_rect(&mut img, 0, 67, W as i32, 69, [30, 41, 59]);
    draw_text(&mut img, 28, 16, &diag.title, 3, [226, 232, 240]);
    let badge = format!(
        "CGRM-AUDIO F64 | DUR {:.2}S | PEAK {:.1}DB | RMS {:.1}DB | DOM {:.1}HZ | CORR {:.2} | SHA {}",
        diag.duration_s,
        diag.peak_db,
        diag.rms_db,
        diag.dominant_freq_hz,
        diag.stereo_corr,
        &diag.sha256[..10]
    );
    draw_text(&mut img, 28, 46, &badge, 2, [148, 163, 184]);

    let plot_x0 = 96i32;
    let plot_x1 = 1500i32;
    let plot_w = (plot_x1 - plot_x0) as usize;

    // =========================================================================
    // TOP PANEL: STEREO TIME-DOMAIN WAVEFORM (y = 98 .. 370)
    // =========================================================================
    let wf_y0 = 98i32;
    let wf_y1 = 368i32;
    let wf_mid = (wf_y0 + wf_y1) / 2;
    let wf_half = ((wf_y1 - wf_y0) / 2 - 10) as f64;

    fill_rect(&mut img, plot_x0, wf_y0, plot_x1, wf_y1, [14, 19, 27]);
    stroke_rect(&mut img, plot_x0, wf_y0, plot_x1, wf_y1, [38, 52, 72]);

    // Panel title & L/R legend
    draw_text(&mut img, plot_x0, wf_y0 - 20, "STEREO TIME-DOMAIN WAVEFORM (AMPLITUDE VS TIME)", 2, [203, 213, 225]);
    fill_rect(&mut img, plot_x1 - 240, wf_y0 - 18, plot_x1 - 224, wf_y0 - 6, [56, 189, 248]);
    draw_text(&mut img, plot_x1 - 216, wf_y0 - 20, "LEFT", 2, [56, 189, 248]);
    fill_rect(&mut img, plot_x1 - 120, wf_y0 - 18, plot_x1 - 104, wf_y0 - 6, [245, 158, 11]);
    draw_text(&mut img, plot_x1 - 96, wf_y0 - 20, "RIGHT", 2, [245, 158, 11]);

    // Horizontal grid (+1.0, +0.5, 0.0, -0.5, -1.0)
    for (label, frac) in [("+1.0", -1.0), ("+0.5", -0.5), (" 0.0", 0.0), ("-0.5", 0.5), ("-1.0", 1.0)] {
        let gy = wf_mid + (frac * wf_half).round() as i32;
        let col = if frac == 0.0 { [51, 65, 85] } else { [24, 34, 48] };
        for x in (plot_x0 + 1)..plot_x1 {
            set_px(&mut img, x, gy, col);
        }
        draw_text(&mut img, 24, gy - 6, label, 2, [148, 163, 184]);
    }

    // Vertical time gridlines (8 intervals)
    let n = left.len().max(1);
    for t_step in 0..=8 {
        let gx = plot_x0 + (t_step * (plot_w as i32)) / 8;
        if t_step > 0 && t_step < 8 {
            for y in (wf_y0 + 1)..wf_y1 {
                if y % 4 < 2 {
                    set_px(&mut img, gx, y, [26, 36, 50]);
                }
            }
        }
    }

    // Min-Max waveform envelope per column for Left (cyan) & Right (amber)
    for col in 0..plot_w {
        let s0 = (col * n) / plot_w;
        let s1 = (((col + 1) * n) / plot_w).max(s0 + 1).min(n);
        let (mut l_min, mut l_max) = (1.0_f64, -1.0_f64);
        let (mut r_min, mut r_max) = (1.0_f64, -1.0_f64);
        for i in s0..s1 {
            l_min = l_min.min(left[i]);
            l_max = l_max.max(left[i]);
            r_min = r_min.min(right[i]);
            r_max = r_max.max(right[i]);
        }
        let x = plot_x0 + col as i32;

        // Draw Right channel (amber) first with subtle translucency
        let ry_top = wf_mid - (r_max.clamp(-1.0, 1.0) * wf_half).round() as i32;
        let ry_bot = wf_mid - (r_min.clamp(-1.0, 1.0) * wf_half).round() as i32;
        for y in ry_top.min(ry_bot)..=ry_top.max(ry_bot) {
            blend_px(&mut img, x, y, [245, 158, 11], 0.58);
        }

        // Draw Left channel (sky cyan) on top with blend so stereo overlap glows white-teal!
        let ly_top = wf_mid - (l_max.clamp(-1.0, 1.0) * wf_half).round() as i32;
        let ly_bot = wf_mid - (l_min.clamp(-1.0, 1.0) * wf_half).round() as i32;
        for y in ly_top.min(ly_bot)..=ly_top.max(ly_bot) {
            blend_px(&mut img, x, y, [56, 189, 248], 0.65);
        }
    }

    // =========================================================================
    // BOTTOM PANEL: STFT SPECTROGRAM (y = 420 .. 836)
    // =========================================================================
    let sp_y0 = 420i32;
    let sp_y1 = 836i32;
    let sp_h = (sp_y1 - sp_y0) as usize;
    let fft_len = 2048usize;
    let bin_hz = sr as f64 / fft_len as f64;

    // Compute STFT columns (stride every 2px for crisp speed + bilinear horizontal fill)
    let stft_cols = plot_w / 2;
    let mut mag_grid: Vec<Vec<f64>> = Vec::with_capacity(stft_cols);
    let half = fft_len / 2;
    for c in 0..stft_cols {
        let center = if stft_cols > 1 { (c * n) / (stft_cols - 1) } else { 0 };
        let window = |x: &[f64]| -> Vec<f64> {
            (0..fft_len).map(|i| x.get((center + i).saturating_sub(half)).copied().unwrap_or(0.0)).collect()
        };
        // Left and right add their power: added as waves, opposite phases drew silence.
        let (l, r) = (hann_fft_magnitudes(&window(left)), hann_fft_magnitudes(&window(right)));
        mag_grid.push(l.iter().zip(&r).map(|(a, b)| (0.5 * (a * a + b * b)).sqrt()).collect());
    }

    // The picture reaches as high as the sound does. Fixed at 4400 Hz, it left out a
    // 9 kHz tone that was the loudest thing in the file.
    let power = |from_hz: f64| -> f64 {
        let first = (from_hz / bin_hz).ceil() as usize;
        mag_grid.iter().flat_map(|m| m.iter().skip(first)).map(|v| v * v).sum()
    };
    let total = power(0.0);
    let nyquist = 0.5 * sr as f64;
    let highest = diag.top_peaks_hz.iter().copied().fold(0.0, f64::max);
    let max_freq_hz = [4400.0, 8800.0].into_iter().find(|f| highest < 0.97 * f && power(*f) <= 0.01 * total).unwrap_or(nyquist);
    let max_bin = ((max_freq_hz / bin_hz).ceil() as usize).min(fft_len / 2);
    let max_mag = mag_grid.iter().flat_map(|m| &m[..=max_bin]).fold(1e-6_f64, |a, m| a.max(*m));

    fill_rect(&mut img, plot_x0, sp_y0, plot_x1, sp_y1, [11, 15, 22]);
    draw_text(&mut img, plot_x0, sp_y0 - 20, &format!("STFT SPECTROGRAM (RADIX-2 FFT, 0 - {max_freq_hz:.0} HZ)"), 2, [203, 213, 225]);

    let db_floor = -72.0_f64;
    for col in 0..plot_w {
        let gx = plot_x0 + col as i32;
        let sc = (col / 2).min(stft_cols.saturating_sub(1));
        let spectrum = &mag_grid[sc];
        for row in 0..sp_h {
            let gy = sp_y1 - 1 - row as i32;
            // Fractional bin mapping across 0..max_freq_hz
            let f_bin = (row as f64 / (sp_h - 1).max(1) as f64) * max_freq_hz / bin_hz;
            let b0 = (f_bin.floor() as usize).min(max_bin);
            let b1 = (b0 + 1).min(max_bin);
            let frac = f_bin - b0 as f64;
            let mag = spectrum[b0] * (1.0 - frac) + spectrum[b1] * frac;
            let db = if mag > 1e-12 {
                20.0 * (mag / max_mag).log10()
            } else {
                db_floor
            };
            let norm = ((db - db_floor) / (-db_floor)).clamp(0.0, 1.0);
            let rgb = inferno_rgb(norm.powf(0.85));
            set_px(&mut img, gx, gy, rgb);
        }
    }

    // Spectrogram horizontal frequency ticks & subtle gridlines
    let step = if max_freq_hz <= 4400.0 { 500 } else if max_freq_hz <= 11_025.0 { 1000 } else { 2500 };
    for freq in (step..max_freq_hz as i32).step_by(step as usize) {
        let frac = freq as f64 / max_freq_hz;
        let gy = sp_y1 - 1 - (frac * (sp_h - 1) as f64).round() as i32;
        for x in (plot_x0 + 1)..plot_x1 {
            if x % 8 < 3 {
                blend_px(&mut img, x, gy, [226, 232, 240], 0.16);
            }
        }
        let lbl = format!("{freq:4}");
        draw_text(&mut img, 24, gy - 6, &lbl, 2, [148, 163, 184]);
    }
    draw_text(&mut img, 24, sp_y0 - 20, "HZ", 2, [148, 163, 184]);
    stroke_rect(&mut img, plot_x0, sp_y0, plot_x1, sp_y1, [38, 52, 72]);

    // Colorbar on right margin (x = 1524..1546)
    let cb_x0 = 1522i32;
    let cb_x1 = 1544i32;
    for row in 0..sp_h {
        let gy = sp_y1 - 1 - row as i32;
        let t = row as f64 / (sp_h - 1).max(1) as f64;
        let rgb = inferno_rgb(t.powf(0.85));
        for x in cb_x0..cb_x1 {
            set_px(&mut img, x, gy, rgb);
        }
    }
    stroke_rect(&mut img, cb_x0, sp_y0, cb_x1, sp_y1, [51, 65, 85]);
    draw_text(&mut img, 1518, sp_y0 - 20, "0DB", 2, [226, 232, 240]);
    draw_text(&mut img, 1518, sp_y1 + 14, "-72", 2, [148, 163, 184]);

    // Bottom Time Axis Ticks (shared by Waveform + Spectrogram)
    for t_step in 0..=8 {
        let gx = plot_x0 + (t_step * (plot_w as i32)) / 8;
        let t_sec = diag.duration_s * (t_step as f64 / 8.0);
        let lbl = if diag.duration_s < 8.0 { format!("{t_sec:.2}S") } else { format!("{t_sec:.1}S") };
        let x_off = if t_step == 8 { -60 } else if t_step == 0 { 0 } else { -24 };
        draw_text(&mut img, gx + x_off, sp_y1 + 14, &lbl, 2, [148, 163, 184]);
    }
    draw_text(&mut img, (plot_x0 + plot_x1) / 2 - 54, sp_y1 + 38, "TIME (SECONDS)", 2, [203, 213, 225]);

    // Encode RGB24 PNG
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(BufWriter::new(&mut out), W as u32, H as u32);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().map_err(|e| format!("PNG header error: {e}"))?;
        writer.write_image_data(&img).map_err(|e| format!("PNG write error: {e}"))?;
    }
    Ok(out)
}
