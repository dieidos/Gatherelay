//! # Why this guard exists, and why a fourth hand-written list would not do
//!
//! *A list a human keeps up to date is a list that is already out of date.*
//!
//! # The three forms of a read, and why all three are needed
//!
//! The inventory had to be rebuilt three times before it stopped growing, and
//! each miss produced a false statement about the code:

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    // `CARGO_MANIFEST_DIR` is `<root>/crates/gatherelay-harness`.
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("the crate sits two levels under the root")
        .to_path_buf()
}

/// Every `.rs` file of the repository, `target/` and `.builds/` excluded.
fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let p = e.path();
        let name = e.file_name().to_string_lossy().to_string();
        if p.is_dir() {
            // `target` and `.builds` hold generated copies of the same literals;
            // counting them would double every key and hide a real absence.
            if name == "target" || name.starts_with(".") {
                continue;
            }
            sources(&p, out);
        } else if name.ends_with(".rs") {
            // *A guard that scans the tree must exclude itself, or its examples
            // become claims about the code.*
            if name != "hatches_are_declared.rs" {
                out.push(p);
            }
        }
    }
}

/// Is this path unreachable by construction? Cargo auto-discovers `tests/*.rs`
/// at the root only, so nothing under `tests/archive/` is ever built — the reads
/// there cannot fire, and `HATCHES.md` says so in its own section.
fn is_unreachable(rel: &str) -> bool {
    rel.replace('\\', "/").contains("tests/archive/")
}

fn literals(line: &str) -> Vec<String> {
    let t = line.trim_start();
    if t.starts_with("//") {
        return Vec::new();
    }
    let mut out = Vec::new();
    let bytes = line.as_bytes();
    let mut i = 0;
    while let Some(q) = bytes[i..].iter().position(|&c| c == b'"') {
        let start = i + q + 1;
        let Some(len) = bytes[start..].iter().position(|&c| c == b'"') else {
            break;
        };
        let lit = &line[start..start + len];
        if is_hatch_shaped(lit) {
            out.push(lit.to_string());
        }
        i = start + len + 1;
        if i >= bytes.len() {
            break;
        }
    }
    out
}

fn is_hatch_shaped(s: &str) -> bool {
    const PREFIXES: [&str; 6] = [
        "GATHER_",
        "RISEN_LEARNING_",
        "RILENGINE_",
        "RIL_",
        "DIEIDOS_",
        "RISEN_LEARNING_",
    ];
    PREFIXES
        .iter()
        .any(|p| s.starts_with(p) && s.len() > p.len())
        && s.bytes()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == b'_')
}

/// The keys `bench/HATCHES.md` declares, read from its table rows.
fn declared(root: &Path) -> BTreeSet<String> {
    let path = root.join("bench/HATCHES.md");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!("`bench/HATCHES.md` is unreadable ({e}) — the inventory has no reader")
    });
    text.lines()
        .filter(|l| l.starts_with("| `"))
        .filter_map(|l| l.split('`').nth(1))
        .map(str::to_string)
        .collect()
}

/// An undeclared hatch is a reading nobody can reproduce. A declared hatch that
/// no longer exists is a promise to the reader — worse than silence, because it
/// invites them to set a variable that does nothing.
#[test]
fn every_hatch_of_this_repository_is_declared() {
    let root = repo_root();
    let mut files = Vec::new();
    sources(&root.join("crates"), &mut files);
    sources(&root.join("bench"), &mut files);
    assert!(
        files.len() > 40,
        "only {} source files found under {} — the walk is wrong, not the code",
        files.len(),
        root.display()
    );

    let mut found: BTreeSet<String> = BTreeSet::new();
    for f in &files {
        let rel = f
            .strip_prefix(&root)
            .unwrap_or(f)
            .to_string_lossy()
            .to_string();
        let Ok(text) = std::fs::read_to_string(f) else {
            continue;
        };
        for line in text.lines() {
            for lit in literals(line) {
                // Unreachable reads are declared in their own section, so they
                // belong to the inventory too — naming them is what keeps a
                // reader from hunting for a switch that cannot fire.
                let _ = is_unreachable(&rel);
                found.insert(lit);
            }
        }
    }
    assert!(
        found.len() > 30,
        "only {} hatches found — the literal scan is wrong, not the code",
        found.len()
    );

    let decl = declared(&root);
    let missing: Vec<&String> = found.difference(&decl).collect();
    let ghost: Vec<&String> = decl.difference(&found).collect();

    assert!(
        missing.is_empty(),
        "guard failed: {} {missing:?}",
        missing.len()
    );
    assert!(ghost.is_empty(), "guard failed: {} {ghost:?}", ghost.len());
}

/// The guard above can only be trusted if its scanner is. Each case below is one
/// of the three read forms, or one of the two ways the scan could lie.
#[test]
fn the_scanner_sees_the_three_forms_and_ignores_prose() {
    assert_eq!(
        literals(r#"    std::env::var("GATHER_AMALGAM_SEATS").is_ok()"#),
        vec!["GATHER_AMALGAM_SEATS"]
    );
    assert_eq!(
        literals(r#"    std::env::var_os("DIEIDOS_VILLAGES_DIR")"#),
        vec!["DIEIDOS_VILLAGES_DIR"]
    );
    assert_eq!(
        literals(r#"        remplissage: hatch("GATHER_REMPLIR", "RISEN_LEARNING_REMPLIR", d),"#),
        vec!["GATHER_REMPLIR", "RISEN_LEARNING_REMPLIR"]
    );
    assert!(literals(r#"    //! under `GATHER_AMALGAM_GATE=frontier`, two harvesters"#).is_empty());
    assert!(literals(r#"    /// TO SEE IT RED: set "GATHER_DIFF_REGARD" and re-run"#).is_empty());
    // …and neither must a string that merely looks loud.
    assert!(literals(r#"    let s = "NOT_A_HATCH";"#).is_empty());
    assert!(literals(r#"    panic!("GATHER");"#).is_empty());
}
