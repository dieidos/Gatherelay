//! The in-browser experiment designer was removed: it duplicated
//! the replay gallery for a training path nobody drove, and it was the only
//! consumer of the wasm crate and of `lab.rs`. The gallery IS the viz.
//!
//! One mode remains — the **gallery**: it reads replay JSON(s) and emits a
//! self-contained HTML page that animates the episode(s) in any browser.
//! Takes an explicit file list or auto-globs a directory via `--dir`.
//!
//! Run:
//!   # gallery from explicit files
//!   cargo run -p gatherelay-harness --bin gatherelay_web -- run.json
//!   cargo run -p gatherelay-harness --bin gatherelay_web -- -o gallery.html a.json b.json
//!   # gallery from a directory (auto-glob *.json)
//!   cargo run -p gatherelay-harness --bin gatherelay_web -- --dir target/replays/cooperation
//!   cargo viz                       # alias for the above
//!
//! Each replay's dropdown label is derived from its filename stem
//! (`small_classic_mc.json` → "small · classic · mc").

use std::fs;
use std::path::PathBuf;
use std::process::exit;

/// Replay-gallery template with a `__BUNDLE__` placeholder.
const TEMPLATE_COMPILED: &str = include_str!("../assets/replay_player.html");

/// Load template from disk at runtime (always up-to-date), falling back to the
/// compiled-in version if the file is missing. This prevents stale galleries
/// when the HTML template is edited without recompiling.
fn load_template(compiled: &'static str, rel_path: &str) -> String {
    let candidate = std::env::current_dir().ok().map(|d| d.join(rel_path));
    if let Some(p) = candidate
        && let Ok(s) = fs::read_to_string(&p)
    {
        return s;
    }
    compiled.to_string()
}

fn main() {
    let mut out: Option<String> = None;
    let mut dir: Option<String> = None;
    let mut open_browser = true;
    let mut no_json = false;
    let mut inputs: Vec<String> = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "-o" | "--out" => out = args.next(),
            "--dir" => dir = args.next(),
            "--open" => open_browser = true,
            "--no-open" => open_browser = false,
            "--no-json" => no_json = true,
            _ => inputs.push(a),
        }
    }

    // Gallery mode: collect replay JSONs from explicit inputs or --dir glob.
    if !no_json && inputs.is_empty() {
        let dir_path = PathBuf::from(dir.as_deref().unwrap_or("target/replays/cooperation"));
        if !dir_path.exists() {
            eprintln!(
                "directory {} does not exist — run `cargo cooperation` first, or use --no-json to preview the empty player",
                dir_path.display()
            );
            exit(1);
        }
        let mut jsons: Vec<String> = fs::read_dir(&dir_path)
            .unwrap_or_else(|e| {
                eprintln!("cannot read {}: {e}", dir_path.display());
                exit(1);
            })
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|ext| ext == "json"))
            .map(|p| p.to_string_lossy().to_string())
            .collect();
        jsons.sort();
        inputs = jsons;
    }

    if !no_json && inputs.is_empty() {
        eprintln!(
            "no replay JSONs found — run `cargo cooperation` first, or use --no-json to preview the empty player"
        );
        exit(1);
    }

    let bundle = if no_json {
        "[]".to_string()
    } else {
        let entries: Vec<String> = inputs
            .iter()
            .map(|path| {
                let raw = fs::read_to_string(path).unwrap_or_else(|e| {
                    eprintln!("cannot read {path}: {e}");
                    exit(1);
                });
                let value: serde_json::Value = serde_json::from_str(&raw).unwrap_or_else(|e| {
                    eprintln!("{path} is not valid JSON: {e}");
                    exit(1);
                });
                if !value.is_array() {
                    eprintln!("{path}: expected a replay array [header, frame, ...]");
                    exit(1);
                }
                let data = serde_json::to_string(&value).expect("re-serialize replay");
                let label = serde_json::to_string(&label_from(path)).expect("encode label");
                format!("{{\"label\":{label},\"data\":{data}}}")
            })
            .collect();
        format!("[{}]", entries.join(","))
    };

    let template = load_template(
        TEMPLATE_COMPILED,
        "crates/gatherelay-harness/assets/replay_player.html",
    );
    let html = template.replace("__BUNDLE__", &bundle);

    // Output path: explicit -o, or gallery.html inside the dir, or default from first input.
    let output = out.unwrap_or_else(|| {
        if let Some(d) = &dir {
            let dir_path = PathBuf::from(d);
            fs::create_dir_all(&dir_path).ok();
            dir_path.join("gallery.html").to_string_lossy().to_string()
        } else if !inputs.is_empty() {
            default_out(&inputs[0])
        } else {
            "gallery.html".to_string()
        }
    });

    fs::write(&output, &html).unwrap_or_else(|e| {
        eprintln!("cannot write {output}: {e}");
        exit(1);
    });
    let n = if no_json { 0 } else { inputs.len() };
    println!(
        "wrote {output} ({n} replay(s)){}",
        if no_json { " — empty preview" } else { "" }
    );

    if open_browser {
        open_in_browser(&output);
    }
}

/// `dir/small_classic_mc.json` → "small · classic · mc".
fn label_from(path: &str) -> String {
    let stem = path
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(path)
        .strip_suffix(".json")
        .unwrap_or(path);
    let parts: Vec<&str> = stem.split('_').filter(|s| !s.is_empty()).collect();
    if parts.is_empty() {
        stem.to_string()
    } else {
        parts.join(" · ")
    }
}

/// `foo.json` → `foo.html`; otherwise append `.html`.
fn default_out(input: &str) -> String {
    match input.strip_suffix(".json") {
        Some(stem) => format!("{stem}.html"),
        None => format!("{input}.html"),
    }
}

/// Open a file in the default browser using the OS's native command.
fn open_in_browser(path: &str) {
    let abs = std::fs::canonicalize(path)
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_else(|_| path.to_string());
    let result = if cfg!(target_os = "windows") {
        std::process::Command::new("cmd")
            .args(["/C", "start", "", &abs])
            .spawn()
    } else if cfg!(target_os = "macos") {
        std::process::Command::new("open").arg(&abs).spawn()
    } else {
        std::process::Command::new("xdg-open").arg(&abs).spawn()
    };
    match result {
        Ok(_) => println!("opened {abs} in browser"),
        Err(e) => eprintln!("could not open browser: {e} — open {abs} manually"),
    }
}

/// The bundle carries `{label, data}` and nothing else: every axis of the control
/// panel, and the taught/native split of the toggle, are read out of this string.
/// *A convention with no parser has no error message* — these two tests are the
/// parser's stand-in.
#[cfg(test)]
mod tests {
    use super::{default_out, label_from};

    #[test]
    fn an_assist_slug_stays_one_axis_value() {
        // What the bench writes: {model}_{preset}_{scenario}[_{assist}].
        assert_eq!(
            label_from("target/replays/cooperation/baseline_small_classic.json"),
            "baseline · small · classic",
            "the native arm has three axes"
        );
        assert_eq!(
            label_from("target/replays/cooperation/sarsa_full_generalization_call-aimer.json"),
            "sarsa · full · generalization · call-aimer",
            "the assist landed on TWO axes: the player names four (`dim_names`) \
             and the demonstrator ends up on a row labelled 'AXE 5'"
        );
        assert_eq!(
            label_from("mappo_small_classic_shown-risen-learning.json"),
            "mappo · small · classic · shown-risen-learning"
        );
        // Windows separators too — the gallery is produced on this platform.
        assert_eq!(
            label_from(r"target\replays\cooperation\mc_full_classic_lesson.json"),
            "mc · full · classic · lesson"
        );
    }

    #[test]
    fn the_default_output_sits_beside_its_input() {
        assert_eq!(default_out("run.json"), "run.html");
        assert_eq!(default_out("run"), "run.html");
    }
}
