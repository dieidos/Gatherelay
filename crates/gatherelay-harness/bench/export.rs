//! EXPORT TO `marl-eval` — the domain's format, without adopting it.
//!
//! # Why an exporter and not a change of format
//!
//! `marl-eval` (InstaDeep) is what `BenchMARL` and the cooperative-MARL protocol
//! read; feeding it means a third party can run `rliable` over these numbers with
//! no adapter of their own. But its nesting is not ours, and **changing the
//! native format to match it would move the one object three readers share** —
//! the judge, the aggregator and every archive already written.
//!
//! ```text
//! environment → task → algorithm → run → step → metrics
//! Gatherelay-v1 → cell → model → seed → absolute_metrics
//! ```
//!
//! `marl-eval` expects a learning curve: metrics logged at intervals through
//! training. This bench does not produce one — it produces an EXAM, run once at
//! the end with `epsilon = 0`. Inventing intermediate steps would fabricate a
//! curve nobody measured. The reading goes to `absolute_metrics`, which is
//! exactly the field `marl-eval` reserves for a final evaluation.
//!
//! ```text
//! pad with zeros   => a seat that never ran reads as one that scored nothing
//!                     — the phantom zero, found in the partial read of D1
//! drop the model   => silent truncation, which reads as "covered everything"
//! ```
//!
//! *So it refuses, and names what is missing.* An export that cannot be honest
//! is one a third party would cite anyway.

use super::cells::ALL_CELLS;
use super::models::ALL_MODELS;
use std::path::Path;

/// One arm, as the exporter needs it.
struct Arm {
    mi: usize,
    ci: usize,
    seed: u64,
    relay: f64,
    total: f64,
}

/// Read a campaign directory into arms, or say why it cannot be read.
fn collect(dir: &Path) -> Result<Vec<Arm>, String> {
    let entries = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut arms = Vec::new();
    for e in entries.flatten() {
        let p = e.path();
        if p.extension().and_then(|x| x.to_str()) != Some("json") {
            continue;
        }
        if p.file_name().and_then(|x| x.to_str()) == Some("MANIFEST.json") {
            continue;
        }
        let body = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        let v: serde_json::Value =
            serde_json::from_str(&body).map_err(|e| format!("{}: {e}", p.display()))?;

        let short = v["model"].as_str().ok_or_else(|| miss(&p, "model"))?;
        let cell = v["cell"].as_str().ok_or_else(|| miss(&p, "cell"))?;
        let mi = ALL_MODELS
            .iter()
            .position(|m| m.short() == short)
            .ok_or_else(|| format!("{}: unknown model `{short}`", p.display()))?;
        let ci = ALL_CELLS
            .iter()
            .position(|c| c.name() == cell)
            .ok_or_else(|| format!("{}: unknown cell `{cell}`", p.display()))?;

        let far = v["far"].as_u64().ok_or_else(|| miss(&p, "far"))?;
        let near = v["near"].as_u64().ok_or_else(|| miss(&p, "near"))?;
        let relayed = v["far_relayed"]
            .as_u64()
            .ok_or_else(|| miss(&p, "far_relayed"))?;
        let reach_far = v["reach_far"]
            .as_u64()
            .ok_or_else(|| miss(&p, "reach_far"))?;
        let reach_total = v["reach_total"]
            .as_u64()
            .ok_or_else(|| miss(&p, "reach_total"))?;
        if reach_far == 0 || reach_total == 0 {
            // A null denominator is not a score of zero. It contributes nothing,
            // exactly as it does to the interval and to the profile.
            continue;
        }
        arms.push(Arm {
            mi,
            ci,
            seed: v["seed"].as_u64().ok_or_else(|| miss(&p, "seed"))?,
            relay: relayed as f64 / reach_far as f64,
            total: (near + far) as f64 / reach_total as f64,
        });
    }
    Ok(arms)
}

fn miss(p: &Path, field: &str) -> String {
    format!("{}: field `{field}` absent or mistyped", p.display())
}

/// Render a campaign directory in `marl-eval`'s nesting.
///
/// **Refuses** rather than pads: see the module header.
pub fn to_marl_eval(dir: &Path) -> Result<String, String> {
    let arms = collect(dir)?;
    if arms.is_empty() {
        return Err(format!("{}: no readable arm", dir.display()));
    }

    // Which models actually appear, and with how many seeds per cell.
    let mut present: Vec<usize> = arms.iter().map(|a| a.mi).collect();
    present.sort_unstable();
    present.dedup();

    let mut holes: Vec<String> = Vec::new();
    let seeds_of = |mi: usize, ci: usize| -> Vec<u64> {
        let mut s: Vec<u64> = arms
            .iter()
            .filter(|a| a.mi == mi && a.ci == ci)
            .map(|a| a.seed)
            .collect();
        s.sort_unstable();
        s
    };
    let reference: Vec<u64> = seeds_of(present[0], 0);
    for &mi in &present {
        for (ci, cell) in ALL_CELLS.iter().enumerate() {
            let s = seeds_of(mi, ci);
            if s != reference {
                holes.push(format!(
                    "{} × {}: {} seed(s), expected {}",
                    ALL_MODELS[mi].short(),
                    cell.name(),
                    s.len(),
                    reference.len()
                ));
            }
        }
    }
    if !holes.is_empty() {
        return Err(format!(
            "NOT RECTANGULAR — `marl-eval` aggregates with numpy and needs the same \
             number of runs everywhere.\n   Padding with zeros would read as \"it ran and \
             scored nothing\"; dropping a model would read as \"everything was covered\".\n   \
             {} gap(s):\n     · {}",
            holes.len(),
            holes.join("\n     · ")
        ));
    }

    // environment → task → algorithm → run → absolute_metrics
    let mut out = String::from("{\n  \"");
    out.push_str(gatherelay::SEMANTICS);
    out.push_str("\": {\n");
    for (ci, cell) in ALL_CELLS.iter().enumerate() {
        out.push_str(&format!("    \"{}\": {{\n", cell.name()));
        for (k, &mi) in present.iter().enumerate() {
            out.push_str(&format!("      \"{}\": {{\n", ALL_MODELS[mi].short()));
            let mut rows: Vec<&Arm> = arms.iter().filter(|a| a.mi == mi && a.ci == ci).collect();
            rows.sort_by_key(|a| a.seed);
            for (j, a) in rows.iter().enumerate() {
                // This wrote `{:.6}`, so `140/150` left as `0.933333` — a rounding
                // the SOURCE did not have. A rate here is a ratio of two integers;
                // an exporter that imposes a resolution the measurement does not
                // carry is rule 7 broken where it is hardest to notice, because six
                // decimals look like plenty. *The consumer rounds; the source does
                // not.*
                out.push_str(&format!(
                    "        \"run_{}\": {{ \"absolute_metrics\": {{ \
                     \"relay_rate\": [{}], \"total_rate\": [{}] }} }}{}\n",
                    a.seed,
                    a.relay,
                    a.total,
                    if j + 1 < rows.len() { "," } else { "" }
                ));
            }
            out.push_str(&format!(
                "      }}{}\n",
                if k + 1 < present.len() { "," } else { "" }
            ));
        }
        out.push_str(&format!(
            "    }}{}\n",
            if ci + 1 < ALL_CELLS.len() { "," } else { "" }
        ));
    }
    out.push_str("  }\n}\n");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arm(dir: &Path, model: &str, ci: usize, seed: u64, relayed: u64) {
        let cell = ALL_CELLS[ci].name();
        let body = format!(
            r#"{{"semantics":"Gatherelay-v1","model":"{model}","cell":"{cell}","seed":{seed},"near":50,"far":{relayed},"far_relayed":{relayed},"win":true,"reach_far":100,"reach_total":150}}"#
        );
        std::fs::write(dir.join(format!("{model}_{ci}_{seed}.json")), body).expect("write");
    }

    fn fixture(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("gatherelay_export_{name}"));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).expect("temp dir");
        d
    }

    #[test]
    fn a_campaign_with_a_hole_is_refused_and_the_hole_is_named() {
        let d = fixture("hole");
        // One model, every cell, but a seed missing on the last one.
        for ci in 0..ALL_CELLS.len() {
            arm(&d, "SARSA", ci, 11, 90);
            if ci + 1 < ALL_CELLS.len() {
                arm(&d, "SARSA", ci, 42, 90);
            }
        }
        let err = to_marl_eval(&d).expect_err("a hole must be refused");
        assert!(err.contains("NOT RECTANGULAR"), "{err}");
        assert!(
            err.contains(ALL_CELLS[ALL_CELLS.len() - 1].name()),
            "the refusal must NAME the gap, not merely count it: {err}"
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A rectangular campaign exports, and the nesting is the one `marl-eval`
    /// reads — checked by parsing it back rather than by eye.
    #[test]
    fn a_rectangular_campaign_exports_in_the_expected_nesting() {
        let d = fixture("square");
        for ci in 0..ALL_CELLS.len() {
            for seed in [11u64, 42] {
                arm(&d, "SARSA", ci, seed, 90);
                arm(&d, "MC", ci, seed, 40);
            }
        }
        let s = to_marl_eval(&d).expect("rectangular");
        let v: serde_json::Value = serde_json::from_str(&s).expect("valid JSON");

        let env = &v[gatherelay::SEMANTICS];
        assert!(!env.is_null(), "the environment level is the semantics");
        let task = &env[ALL_CELLS[0].name()];
        let run = &task["SARSA"]["run_11"]["absolute_metrics"];
        // The bound is chosen from the QUANTITY: these rates are ratios of
        // integers no larger than ~7700, so the smallest difference that can mean
        // anything is ~1e-4. `1e-12` is eight orders below that — it cannot hide a
        // real defect, and it cannot fail on arithmetic noise.
        const ULP: f64 = 1e-12;
        assert!((run["relay_rate"][0].as_f64().unwrap() - 0.9).abs() < ULP);
        assert!(
            (run["total_rate"][0].as_f64().unwrap() - (50.0 + 90.0) / 150.0).abs() < ULP,
            "total rate: {}",
            run["total_rate"][0]
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn an_empty_directory_is_refused_rather_than_exported_empty() {
        let d = fixture("empty");
        let err = to_marl_eval(&d).expect_err("nothing to export is an error");
        assert!(err.contains("no readable arm"), "{err}");
        let _ = std::fs::remove_dir_all(&d);
    }
}
