//! THE CAMPAIGN RUNNER — portable, because the judge will not run on Windows.
//!
//! # What it keeps from the script, deliberately
//!
//! - **the manifest is written BEFORE the first arm.** A campaign that dies
//!   half-way must still say what it set out to do;
//! - **atomic writes** — `.partial`, then rename. A reader that finds a file
//!   finds a whole one;
//! - **resume** — an arm whose reading exists is not re-run, which is what makes
//!   a campaign survivable in slices (rule 17);
//! - **it pronounces NO verdict.** The table is `matrix::report`'s, reached
//!   through `--verdict-from`. *A launcher that computed a verdict would be a
//!   second bench.*
//!
//! # What it adds
//!
//! The stamp. `GATHER_GIT_HASH` was computed by `build.rs`, exported, and read
//! by nobody in this repository; the manifest is the reader it was always
//! described as having. It carries the `-dirty` fingerprint, so two campaigns
//! run from two different working trees can no longer claim the same origin.

use super::Model;
use super::cells::ALL_CELLS;
use super::models::ALL_MODELS;
use std::path::Path;

/// One arm's file name — the layout every reader in this repository already
/// expects, and the reason `--verdict-from` needs no argument beyond a
/// directory.
fn arm_file(model: Model, ci: usize, seed: u64) -> String {
    format!("{}_C{}_{seed}.json", model.slug(), ci + 1)
}

/// The seats this repository can actually run.
fn occupied_seats() -> Vec<Model> {
    ALL_MODELS
        .iter()
        .copied()
        .filter(|m| m.has_an_occupant())
        .collect()
}

/// Write `body` to `path` so that no reader ever sees half of it.
fn atomically(path: &Path, body: &str) -> Result<(), String> {
    let tmp = path.with_extension("partial");
    std::fs::write(&tmp, body).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))
}

/// Seconds since the epoch. **Not a formatted date**: formatting one without a
/// calendar crate invites an off-by-one that no test would catch, and a reader
/// converting an integer cannot be misled about the timezone it was taken in.
fn started_at() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Run a campaign into `dir`, one arm at a time.
///
/// **Sequential, and it is not a limitation.** Rule 14 asks a campaign to run
/// alone; rule 15 says a duration measured against a competitor is not
/// publishable. A runner that parallelised by default would make the
/// unpublishable case the easy one.
pub fn run_campaign(dir: &Path, seeds: &[u64]) -> Result<(), String> {
    super::device::lock_to_reference_silicon();
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;

    let seats = occupied_seats();

    // *Two doors into the same publication, and a lock on one of two guards
    // neither* — this file says exactly that about the silicon lock, three lines
    // above, and did not apply it to the stamp.
    let manifest_path = dir.join("MANIFEST.json");
    if let Ok(prior) = std::fs::read_to_string(&manifest_path)
        && let Some(had) = stamp_of(&prior)
    {
        let now = env!("GATHER_GIT_HASH");
        if had != now {
            return Err(format!(
                "RULE 14 — a measurement has one provenance.\n   \
                     `{}` carries stamp `{had}` and this binary carries `{now}`.\n   \
                     The arms already on disk were measured by the OTHER source; \
                     resuming here would relabel them with nothing to say so, and \
                     the table would carry two binaries under one name.\n   \
                     => Resume with the original binary, or measure into a fresh \
                     directory.",
                manifest_path.display()
            ));
        }
    }

    let manifest = format!(
        r#"{{"stamp":"{}","runner":"rust","concurrency":1,"started_unix":{},"models":[{}],"cells":[{}],"seeds":[{}],"note":"SEQUENTIAL: no arm competed with another here. Rule 14 also asks the campaign to run ALONE on the machine, which a runner cannot observe. THIS RUNNER PRONOUNCES NO VERDICT."}}"#,
        env!("GATHER_GIT_HASH"),
        started_at(),
        seats
            .iter()
            .map(|m| format!("\"{}\"", m.slug()))
            .collect::<Vec<_>>()
            .join(","),
        (0..ALL_CELLS.len())
            .map(|ci| format!("\"C{}\"", ci + 1))
            .collect::<Vec<_>>()
            .join(","),
        seeds
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>()
            .join(","),
    );
    atomically(&dir.join("MANIFEST.json"), &manifest)?;

    let total = seats.len() * ALL_CELLS.len() * seeds.len();
    eprintln!("CAMPAIGN — {total} arms, {} seats occupied", seats.len());
    eprintln!("   stamp  : {}", env!("GATHER_GIT_HASH"));
    eprintln!("   output : {}", dir.display());
    eprintln!();

    let mut ran = 0usize;
    let mut resumed = 0usize;
    for &seed in seeds {
        for &model in &seats {
            for (ci, &cell) in ALL_CELLS.iter().enumerate() {
                let path = dir.join(arm_file(model, ci, seed));
                if path.exists() {
                    resumed += 1;
                    continue;
                }
                let reading = super::run_arm_with(model, cell, seed, None);
                atomically(&path, &reading)?;
                ran += 1;
                eprintln!("{} × {} × {seed}", model.short(), cell.name());
            }
        }
    }

    eprintln!();
    eprintln!("END — {ran} run, {resumed} already present, {total} expected");
    eprintln!();
    eprintln!("   This runner pronounces NO verdict. Pronounce it:");
    eprintln!("     cooperation --verdict-from {}", dir.display());
    eprintln!();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A campaign must be RESUMABLE, because rule 17 asks for slices and a slice
    /// that re-ran what the previous one measured would burn the budget the rule
    /// exists to protect.
    #[test]
    fn an_arm_already_present_is_not_re_run() {
        let dir = std::env::temp_dir().join("gatherelay_runner_resume");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");

        // Pre-place every arm of a one-seed campaign with a marker no run would
        // produce. If the runner overwrote them, the marker would be gone.
        let seats: Vec<Model> = ALL_MODELS
            .iter()
            .copied()
            .filter(|m| m.has_an_occupant())
            .collect();
        for &m in &seats {
            for (ci, _c) in ALL_CELLS.iter().enumerate() {
                std::fs::write(dir.join(arm_file(m, ci, 11)), "{\"marker\":true}").expect("write");
            }
        }

        run_campaign(&dir, &[11]).expect("the campaign runs");

        assert!(
            dir.join("MANIFEST.json").exists(),
            "the manifest is written even when every arm was already present"
        );
        for &m in &seats {
            for (ci, c) in ALL_CELLS.iter().enumerate() {
                let body = std::fs::read_to_string(dir.join(arm_file(m, ci, 11))).expect("read");
                assert_eq!(
                    body,
                    "{\"marker\":true}",
                    "{} × {} was re-run over an existing reading",
                    m.short(),
                    c.name()
                );
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_seats_without_a_factory_are_not_in_the_campaign() {
        let seats = occupied_seats();
        let absent: Vec<Model> = ALL_MODELS
            .iter()
            .copied()
            .filter(|m| !seats.contains(m))
            .collect();

        assert!(
            !absent.is_empty(),
            "this guard is about the seats with no factory here; if there are none it must be              re-thought, not deleted"
        );
        for m in absent {
            assert!(
                !m.has_an_occupant(),
                "{} was dropped from the campaign for a reason other than its factory",
                m.short()
            );
        }
        // And the count the plan got wrong twice, derived rather than retyped.
        assert_eq!(
            seats.len() * ALL_CELLS.len() * 5,
            175,
            "the published campaign is {} seats x {} cells x 5 seeds",
            seats.len(),
            ALL_CELLS.len()
        );
    }
}

/// The `stamp` field of a manifest, read without a JSON dependency — the manifest
/// is written by `format!` three functions above, so it is parsed the same way.
fn stamp_of(manifest: &str) -> Option<&str> {
    let rest = manifest.split("\"stamp\":\"").nth(1)?;
    rest.split('"').next().filter(|s| !s.is_empty())
}

#[cfg(test)]
mod the_provenance {
    use super::stamp_of;

    /// The test costs no arm: the seed list is empty, and the refusal falls
    /// **before** the first measurement — which is also the property we want (a
    /// refusal after three hours of campaign protects nothing).
    #[test]
    fn a_resume_under_another_stamp_is_refused_before_the_first_arm() {
        let dir = std::env::temp_dir().join(format!(
            "gatherelay-l14-{}-{}",
            std::process::id(),
            super::started_at()
        ));
        std::fs::create_dir_all(&dir).expect("the scratch directory");
        std::fs::write(
            dir.join("MANIFEST.json"),
            r#"{"stamp":"deadbee","runner":"rust","concurrency":1}"#,
        )
        .expect("the scratch manifest");

        let refusal = super::run_campaign(&dir, &[])
            .expect_err("a resume under ANOTHER stamp must be refused, not relabelled");
        assert!(
            refusal.contains("deadbee") && refusal.contains("provenance"),
            "the refusal must NAME both stamps and the rule: {refusal}"
        );

        // …and under the SAME stamp it passes — otherwise the test above would
        // demand nothing but a universal refusal.
        std::fs::write(
            dir.join("MANIFEST.json"),
            format!(
                r#"{{"stamp":"{}","runner":"rust"}}"#,
                env!("GATHER_GIT_HASH")
            ),
        )
        .expect("the scratch manifest");
        super::run_campaign(&dir, &[]).expect(
            "a resume under the SAME stamp must pass: otherwise the refusal is not a provenance check, it is a blockade",
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_manifest_yields_its_stamp_and_an_old_one_yields_none() {
        assert_eq!(
            stamp_of(r#"{"stamp":"9bf3143","runner":"rust"}"#),
            Some("9bf3143")
        );
        // The dirty form the build script writes when the tree is edited.
        assert_eq!(
            stamp_of(r#"{"stamp":"2e44032-dirty:4a78490c1fe914f7","runner":"rust"}"#),
            Some("2e44032-dirty:4a78490c1fe914f7")
        );
        assert_eq!(stamp_of(r#"{"runner":"rust","concurrency":1}"#), None);
        assert_eq!(stamp_of(r#"{"stamp":"","runner":"rust"}"#), None);
        assert_eq!(stamp_of("not json at all"), None);
    }
}
