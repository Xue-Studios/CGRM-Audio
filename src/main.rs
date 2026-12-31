//! CGRM-Audio CLI — Deterministic mathematical music & acoustic physics renderer.

use std::fs;
use std::io::Read;
use std::path::PathBuf;

use cgrm_audio::{
    list_presets, preset_spec, render_audio, render_audio_viz_png, AudioSpec,
    LLM_AUDIO_SYSTEM_PROMPT,
};

fn usage() {
    eprintln!(
        "cgrm-audio v0.2.0 — Deterministic float64 Audio & Spectrogram Engine\n\
         \n\
         USAGE:\n\
           cgrm-audio preset <name> [--wav out.wav] [--png out.png] [--json-out spec.json]\n\
           cgrm-audio render (--in spec.json | --stdin) [--wav out.wav] [--png out.png]\n\
           cgrm-audio list-presets\n\
           cgrm-audio spec\n"
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        usage();
        return;
    }

    match args[0].as_str() {
        "list-presets" => {
            for p in list_presets() {
                println!("{p}");
            }
        }
        "spec" => {
            println!("{LLM_AUDIO_SYSTEM_PROMPT}");
        }
        "preset" => {
            if args.len() < 2 {
                eprintln!("Missing preset name.");
                std::process::exit(1);
            }
            let name = &args[1];
            let (wav_path, png_path, json_out) = parse_output_flags(&args[2..]);
            let spec = match preset_spec(name) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("Error: {e}");
                    std::process::exit(1);
                }
            };
            if let Some(jp) = json_out {
                let pretty = serde_json::to_string_pretty(&spec).unwrap();
                if let Err(e) = write_with_dirs(&jp, pretty.as_bytes()) {
                    eprintln!("Failed writing spec JSON: {e}");
                    std::process::exit(1);
                }
            }
            execute_and_save(&spec, wav_path, png_path);
        }
        "render" => {
            let mut in_path: Option<PathBuf> = None;
            let mut use_stdin = false;
            let mut wav_path: Option<PathBuf> = None;
            let mut png_path: Option<PathBuf> = None;
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--in" if i + 1 < args.len() => {
                        in_path = Some(PathBuf::from(&args[i + 1]));
                        i += 2;
                    }
                    "--stdin" => {
                        use_stdin = true;
                        i += 1;
                    }
                    "--wav" if i + 1 < args.len() => {
                        wav_path = Some(PathBuf::from(&args[i + 1]));
                        i += 2;
                    }
                    "--png" if i + 1 < args.len() => {
                        png_path = Some(PathBuf::from(&args[i + 1]));
                        i += 2;
                    }
                    other => {
                        eprintln!("Unknown flag: {other}");
                        std::process::exit(1);
                    }
                }
            }
            let raw_json = if use_stdin {
                let mut buf = String::new();
                if let Err(e) = std::io::stdin().read_to_string(&mut buf) {
                    eprintln!("Failed reading stdin: {e}");
                    std::process::exit(1);
                }
                buf
            } else if let Some(p) = in_path {
                match fs::read_to_string(&p) {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("Failed reading '{}': {e}", p.display());
                        std::process::exit(1);
                    }
                }
            } else {
                eprintln!("Provide either --in <spec.json> or --stdin.");
                std::process::exit(1);
            };

            let spec: AudioSpec = match serde_json::from_str(&raw_json) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("Invalid AudioSpec JSON: {e}");
                    std::process::exit(1);
                }
            };
            execute_and_save(&spec, wav_path, png_path);
        }
        other => {
            eprintln!("Unknown subcommand '{other}'.");
            usage();
            std::process::exit(1);
        }
    }
}

fn parse_output_flags(slice: &[String]) -> (Option<PathBuf>, Option<PathBuf>, Option<PathBuf>) {
    let mut wav = None;
    let mut png = None;
    let mut json_out = None;
    let mut i = 0usize;
    while i < slice.len() {
        match slice[i].as_str() {
            "--wav" if i + 1 < slice.len() => {
                wav = Some(PathBuf::from(&slice[i + 1]));
                i += 2;
            }
            "--png" if i + 1 < slice.len() => {
                png = Some(PathBuf::from(&slice[i + 1]));
                i += 2;
            }
            "--json-out" if i + 1 < slice.len() => {
                json_out = Some(PathBuf::from(&slice[i + 1]));
                i += 2;
            }
            other => {
                eprintln!("Unknown flag: {other}");
                std::process::exit(1);
            }
        }
    }
    (wav, png, json_out)
}

fn write_with_dirs(path: &PathBuf, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    fs::write(path, bytes).map_err(|e| e.to_string())
}

fn execute_and_save(spec: &AudioSpec, wav_path: Option<PathBuf>, png_path: Option<PathBuf>) {
    let rendered = match render_audio(spec) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Render error: {e}");
            std::process::exit(1);
        }
    };

    if let Some(ref wp) = wav_path {
        if let Err(e) = write_with_dirs(wp, &rendered.wav_bytes) {
            eprintln!("Failed writing WAV '{}': {e}", wp.display());
            std::process::exit(1);
        }
    }
    if let Some(ref pp) = png_path {
        match render_audio_viz_png(
            &rendered.left,
            &rendered.right,
            rendered.sample_rate,
            &rendered.diagnostics,
        ) {
            Ok(png_bytes) => {
                if let Err(e) = write_with_dirs(pp, &png_bytes) {
                    eprintln!("Failed writing PNG '{}': {e}", pp.display());
                    std::process::exit(1);
                }
            }
            Err(e) => {
                eprintln!("Visualization error: {e}");
                std::process::exit(1);
            }
        }
    }

    println!("{}", serde_json::to_string_pretty(&rendered.diagnostics).unwrap());
}
