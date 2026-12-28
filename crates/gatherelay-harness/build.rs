//! The harness's provenance, derived at compile time.
//!
//! A published figure must carry the state that produced it, and a hand-kept
//! number drifts from the code it describes.
//!
//! ```text
//! ① no `-dirty`             two different working trees rendered the SAME word,
//!                           so a figure measured on edited sources was stamped
//!                           as if it came from the commit
//! ② rerun-if-changed on
//!    `.git/HEAD` ALONE      editing a source rebuilt the crate but did NOT
//!                           re-run this script, so the stamp described the
//!                           state BEFORE the edit — exactly what it exists to
//!                           forbid
//! ```

use std::process::Command;

/// Ask git something at the workspace root. `None` when git is absent or mute —
/// **never an invented plausible value**, which is the one thing a provenance
/// stamp must not do.
fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn main() {
    let hash = git(&["rev-parse", "--short", "HEAD"]).unwrap_or_else(|| "unknown".to_string());

    // FNV-1a inline rather than a hashing crate: this is a build script, and a
    // build dependency pulled in for sixteen lines would be paid by every
    // consumer of the workspace. `--untracked-files=no` on purpose — a file that
    // is not tracked did not enter what was COMPILED.
    let diff = git(&["diff", "HEAD"]).unwrap_or_default();
    let stamp = if diff.is_empty() {
        hash
    } else {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in diff.as_bytes() {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        format!("{hash}-dirty:{h:016x}")
    };
    println!("cargo:rustc-env=GATHER_GIT_HASH={stamp}");

    // Two commits made back to back, `stat` before and after: `.git/index` and
    // `.git/refs/heads/main` both moved; **`.git/HEAD` did not budge by one
    // second** — it holds `ref: refs/heads/main`, and committing rewrites the ref,
    // not the pointer to it. So the entry written to *"catch a commit"* catches a
    // BRANCH CHANGE, and the commit is caught only by `index`, as a side effect of
    // the commit staging. *A guard that works by accident works until the accident
    // stops* — and `git commit --amend` after a `reset --soft`, or a fast-forward
    // merge, are exactly where it would.
    let branch_ref = git(&["symbolic-ref", "-q", "HEAD"]);
    let git_dir = git(&["rev-parse", "--git-dir"]);
    match &git_dir {
        Some(d) => {
            if let Some(r) = &branch_ref {
                println!("cargo:rerun-if-changed={d}/{r}");
            }
            for f in ["HEAD", "index", "packed-refs"] {
                let p = format!("{d}/{f}");
                if std::path::Path::new(&p).exists() {
                    println!("cargo:rerun-if-changed={p}");
                } else if f != "packed-refs" {
                    // `packed-refs` is absent until a `gc` creates it, and that is
                    // not a defect — warning about it would teach the reader to
                    // ignore the warning that matters.
                    println!("cargo:warning=provenance: {p} absent — the stamp may lag a commit");
                }
            }
        }
        None => println!(
            "cargo:warning=provenance: git is mute here; the stamp will read `unknown` rather \
             than a plausible wrong value"
        ),
    }
    // The sources, so an EDIT re-runs this script. Without them the stamp
    // described the state before the edit — the second defect of rule 22.
    for p in ["../../crates", "../../bench"] {
        if std::path::Path::new(p).exists() {
            println!("cargo:rerun-if-changed={p}");
        }
    }
}
