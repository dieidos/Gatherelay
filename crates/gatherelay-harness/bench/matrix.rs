//! THE VERDICT — the result table and the warnings.
//!
//! This is the part of the bench that carries DOCTRINE rather than mechanism:
//! the majority rule and the dual criterion's reading. It was the tail of
//! `run_with_seeds`, three hundred lines below the loop that fills `wins` — so
//! the rule a reviewer would attack first sat furthest from the eye.
//!
//! It takes `wins` and gives back nothing: a pure reporter. Which is the point
//! — **the verdict cannot influence the run.** The seam is the type signature.

use super::cells::ALL_CELLS;
use super::config::REPLAY_DIR;
use super::models::{ALL_MODELS, Model};

/// How many arms the NATIVE matrix actually ran, per (model, cell).
pub(crate) fn native_denominator(n: usize) -> [[usize; ALL_CELLS.len()]; ALL_MODELS.len()] {
    let mut measured = [[n; ALL_CELLS.len()]; ALL_MODELS.len()];
    for (mi, model) in ALL_MODELS.iter().enumerate() {
        if !model.has_an_occupant() {
            measured[mi] = [0; ALL_CELLS.len()];
        }
    }
    measured
}

/// One row of the result table, RETURNED rather than printed.
fn model_row(
    model: Model,
    row: &[usize; ALL_CELLS.len()],
    measured: &[usize; ALL_CELLS.len()],
    majority: usize,
    occupied: bool,
) -> String {
    // `Model::External` is filled only by an `ExternalFactory`, which this
    // repository does not contain. Its arms did not run: printing `0/5` would
    // say "it ran and lost everything" about a contestant nobody supplied.
    // `—`, as MAPPO's LESSON column already does for a cell with NO OBJECT
    // (`bench/taught.rs`). When a verdict is read from an archive, `occupied`
    // says whether that archive seats the model — the factory question is the
    // NATIVE run's, not the reader's.
    let empty = !occupied;

    let cells: String = row
        .iter()
        .zip(measured.iter())
        .map(|(w, &m)| {
            // `empty` asks whether the SEAT has an occupant. That is the right
            // question for a competitor nobody supplied, and the wrong one for
            // a competitor whose arms simply were not in the directory being
            // read. Seen on the first partial slice ever pronounced: MAPPO's
            // twenty-five arms were absent, the warning block said so, the
            // ECONOMY table said `— / —` — and this table said `0/5`, which
            // reads as *"it ran and lost everything"*.
            let content = if empty || m == 0 {
                "—".to_string()
            } else {
                format!("{w}/{m}")
            };
            format!(" {content:>14} │")
        })
        .collect();

    let summary = if empty || measured.iter().all(|&m| m == 0) {
        "—".to_string()
    } else {
        // Cells nobody measured do not enter the tally: a total out of five
        // when two were never run would be a fifth kind of lie.
        let total = won_cells(row, measured, majority).count();
        let judged = measured.iter().filter(|&&m| m > 0).count();
        format!("{total}/{judged}")
    };

    format!("  {:>20} │{cells}  {summary}", model.name())
}

/// One model's line of the VERDICT block: the cells it won, quoted by name.
fn verdict_line(
    model: Model,
    row: &[usize; ALL_CELLS.len()],
    measured: &[usize; ALL_CELLS.len()],
    majority: usize,
) -> String {
    let cells_won: Vec<&str> = won_cells(row, measured, majority)
        .map(|ci| ALL_CELLS[ci].name())
        .collect();
    let judged = measured.iter().filter(|&&m| m > 0).count();
    format!(
        "{} ({}): {}/{} cells ({})",
        model.name(),
        model.tagline(),
        cells_won.len(),
        judged,
        cells_won.join(", ")
    )
}

/// The cells a row WON: measured, and won by a majority of their seeds. One site
/// for the table's tally and the VERDICT's line.
fn won_cells<'a>(
    row: &'a [usize; ALL_CELLS.len()],
    measured: &'a [usize; ALL_CELLS.len()],
    majority: usize,
) -> impl Iterator<Item = usize> + 'a {
    (0..ALL_CELLS.len()).filter(move |&ci| measured[ci] > 0 && row[ci] >= majority)
}

fn economy_table(
    title: &str,
    banked: &[[u64; ALL_CELLS.len()]; ALL_MODELS.len()],
    reachable: &[[u64; ALL_CELLS.len()]; ALL_MODELS.len()],
) {
    const W: usize = 22;
    // The model column, sized from the longest name rather than from a literal.
    let m: usize = ALL_MODELS
        .iter()
        .map(|x| x.name().chars().count())
        .max()
        .unwrap_or(20);
    let bar = |c: char| -> String {
        ALL_CELLS
            .iter()
            .map(|_| format!("{}{c}", "─".repeat(W + 2)))
            .collect()
    };

    eprintln!("  {title}");
    eprintln!();
    let header: String = ALL_CELLS
        .iter()
        .enumerate()
        .map(|(ci, c)| format!(" {:^W$} │", format!("C{} {}", ci + 1, c.name())))
        .collect();
    eprintln!("  {:>m$} │{header}", "");
    eprintln!("  {}┼{}", "─".repeat(m + 1), bar('┼'));
    for (mi, &model) in ALL_MODELS.iter().enumerate() {
        let cells: String = (0..ALL_CELLS.len())
            .map(|ci| {
                let (b, r) = (banked[mi][ci], reachable[mi][ci]);
                // A null denominator is not 0 %: it is "the world made nothing
                // reachable", and writing it `0 %` would invent a failure where
                // there was no trial.
                let cell = if r == 0 {
                    "— / —".to_string()
                } else {
                    format!("{:.1}% {b}/{r}", 100.0 * b as f64 / r as f64)
                };
                format!(" {cell:>W$} │")
            })
            .collect();
        eprintln!("  {:>m$} │{cells}", model.name());
    }
    eprintln!("  {}┴{}", "─".repeat(m + 1), bar('┴'));
}

/// # Why a third table rather than a column
///
/// The two ECONOMY tables report SUMS over seeds, and a sum has already thrown
/// away the thing this table exists to show. `3/5` and an interval say different
/// things: the first is the verdict's confidence, the second is the
/// measurement's.
fn statistic_table(scores: &[[Vec<(f64, f64)>; ALL_CELLS.len()]; ALL_MODELS.len()], seeds: &[u64]) {
    const W: usize = 22;
    let m: usize = ALL_MODELS
        .iter()
        .map(|x| x.name().chars().count())
        .max()
        .unwrap_or(20);
    let bar = |c: char| -> String {
        ALL_CELLS
            .iter()
            .map(|_| format!("{}{c}", "─".repeat(W + 2)))
            .collect()
    };

    eprintln!(
        "  DISPERSION — far RELAYED over far reachable: IQM per seed, 95 % bootstrap interval:"
    );
    eprintln!();
    let header: String = ALL_CELLS
        .iter()
        .enumerate()
        .map(|(ci, c)| format!(" {:^W$} │", format!("C{} {}", ci + 1, c.name())))
        .collect();
    eprintln!("  {:>m$} │{header}", "");
    eprintln!("  {}┼{}", "─".repeat(m + 1), bar('┼'));
    for (mi, &model) in ALL_MODELS.iter().enumerate() {
        let cells: String = (0..ALL_CELLS.len())
            .map(|ci| {
                let relay: Vec<f64> = scores[mi][ci].iter().map(|p| p.0).collect();
                let a = super::stats::aggregate(&relay, seeds);
                format!(" {:>W$} │", a.render())
            })
            .collect();
        eprintln!("  {:>m$} │{cells}", model.name());
    }
    eprintln!("  {}┴{}", "─".repeat(m + 1), bar('┴'));
}

fn profiles_table(scores: &[[Vec<(f64, f64)>; ALL_CELLS.len()]; ALL_MODELS.len()]) {
    use super::profiles;
    let m: usize = ALL_MODELS
        .iter()
        .map(|x| x.name().chars().count())
        .max()
        .unwrap_or(20);

    // Every arm a model ran, pooled across cells: a profile is about the MODEL,
    // not about one cell — which is what makes it an order rather than a row.
    let pooled = |mi: usize, total: bool| -> Vec<f64> {
        scores[mi]
            .iter()
            .flatten()
            .map(|p| if total { p.1 } else { p.0 })
            .collect()
    };

    for (label, total) in [("RELAY", false), ("TOTAL", true)] {
        eprintln!("  PROFILE ({label}) — share of arms reaching at least τ %:");
        eprintln!();
        eprintln!("  {:>m$} │{}", "τ %", profiles::render_header());
        eprintln!("  {}┼{}", "─".repeat(m + 1), "─".repeat(5 * 11));
        for (mi, &model) in ALL_MODELS.iter().enumerate() {
            let p = profiles::profile(&pooled(mi, total));
            eprintln!("  {:>m$} │{}", model.name(), profiles::render_row(&p));
        }
        eprintln!();
    }

    // The dominance verdict, computed rather than left to the eye.
    eprintln!("  DOMINANCE on the RELAY profile — `>` dominates, `~` INCOMPARABLE:");
    eprintln!();
    for (ai, &a) in ALL_MODELS.iter().enumerate() {
        let pa = profiles::profile(&pooled(ai, false));
        if pa.is_empty() {
            continue;
        }
        let verdicts: Vec<String> = ALL_MODELS
            .iter()
            .enumerate()
            .filter(|(bi, _)| *bi != ai)
            .filter_map(|(bi, b)| {
                let pb = profiles::profile(&pooled(bi, false));
                if pb.is_empty() {
                    return None;
                }
                match profiles::dominates(&pa, &pb) {
                    Some(std::cmp::Ordering::Greater) => Some(format!("> {}", b.short())),
                    Some(std::cmp::Ordering::Equal) => Some(format!("= {}", b.short())),
                    Some(std::cmp::Ordering::Less) => None,
                    None => Some(format!("~ {}", b.short())),
                }
            })
            .collect();
        if !verdicts.is_empty() {
            eprintln!("  {:>m$} │ {}", a.name(), verdicts.join("   "));
        }
    }
    eprintln!();
    eprintln!(
        "   `~` is not a tie: the curves CROSS, so no threshold separates them
              without being chosen for that purpose."
    );
}

/// Print the result table, the verdict and the warnings for a completed
/// campaign. `wins[model][cell]` counts the seeds won.
#[allow(clippy::too_many_arguments)]
pub(crate) fn report(
    wins: &[[usize; ALL_CELLS.len()]; ALL_MODELS.len()],
    banked: &[[u64; ALL_CELLS.len()]; ALL_MODELS.len()],
    reachable: &[[u64; ALL_CELLS.len()]; ALL_MODELS.len()],
    banked_total: &[[u64; ALL_CELLS.len()]; ALL_MODELS.len()],
    reachable_total: &[[u64; ALL_CELLS.len()]; ALL_MODELS.len()],
    scores: &[[Vec<(f64, f64)>; ALL_CELLS.len()]; ALL_MODELS.len()],
    measured: &[[usize; ALL_CELLS.len()]; ALL_MODELS.len()],
    // Which seats are OCCUPIED in this report. The native campaign derives it
    // from the factory question (`has_an_occupant`); a directory read derives
    // it from what was read — an archive that seats `External` has an occupant.
    occupied: &[bool; ALL_MODELS.len()],
    seeds: &[u64],
    record_replays: bool,
) {
    let n = seeds.len();

    eprintln!("═══════════════════════════════════════════════════════════════");

    eprintln!("  Semantics: {}", gatherelay::SEMANTICS);
    eprintln!();

    eprintln!("  RESULT (cooperative relay across {n} seeds):");

    eprintln!();

    // The header named four cells and the row printed four columns, while
    // `wins` had five entries and `total` counted all five. So C5 — the long
    // chain — never appeared in the canonical result table, and a model that
    // won everything was reported as `5/4`.
    //
    // Header, rule and rows now all derive from `ALL_CELLS`. A sixth cell would
    // change this output by changing nothing here. *The width of a table is
    // stated where the table is DECLARED, and nowhere else.*
    let header: String = ALL_CELLS
        .iter()
        .enumerate()
        .map(|(ci, c)| format!(" {:>14} │", format!("C{} {}", ci + 1, c.name())))
        .collect();
    eprintln!("  {:>20} │{header} total", "");

    let rule: String = ALL_CELLS.iter().map(|_| "────────────────┼").collect();
    eprintln!("  ─────────────────────┼{rule}─────");

    // A cell is won by a MAJORITY of seeds, not by one of them. Derived from
    // the seed count rather than decreed, so it follows any n: 3 of 5, 1 of 1.
    let majority = n.div_ceil(2);

    for (mi, &model) in ALL_MODELS.iter().enumerate() {
        let row = &wins[mi];

        eprintln!(
            "{}",
            model_row(model, row, &measured[mi], majority, occupied[mi])
        );
    }

    let close: String = ALL_CELLS.iter().map(|_| "────────────────┴").collect();
    eprintln!("  ─────────────────────┴{close}─────");

    eprintln!();

    // Decision 9 asks for *"two rates, side by side — the relay AND the total"*.
    // `Reach` carried both, `run_arm_with` published both, the per-arm `[rate]`
    // line printed both — and the aggregation took `reach.far` alone, at both
    // sites. So the decision was true of the arm and FALSE of the table it was
    // written for. *A number computed, transported, and dropped one step before
    // the reader is indistinguishable from a number never measured.*
    economy_table(
        "ECONOMY — far BANKED over far reachable (the rate does not judge):",
        banked,
        reachable,
    );
    eprintln!();
    // The second perspective, and it is not a refinement of the first: a model
    // that spends its steps at the refuge banks a fine TOTAL and relays nothing.
    // The relay rate cannot see that trade; this one can.
    economy_table(
        "ECONOMY — share of the TOTAL reachable banked (near + far):",
        banked_total,
        reachable_total,
    );

    eprintln!();
    statistic_table(scores, seeds);
    eprintln!();
    profiles_table(scores);
    eprintln!();

    let mut verdict: Vec<String> = Vec::new();

    // Deliberately `> 0`, not the majority rule: this asks whether the WORLD is
    // playable by everyone, not who wins the cell. A model that relays on one
    // seed proves C1 is not impossible for it; whether it does so reliably is
    // the matrix's question, above, and MAPPO answers the two differently
    // (2/5 — capable, unreliable).
    let c1_all = ALL_MODELS
        .iter()
        .enumerate()
        .filter(|(mi, _)| occupied[*mi] && measured[*mi][0] > 0)
        .all(|(mi, _)| wins[mi][0] > 0);

    if c1_all {
        verdict.push(
            "C1 (sanity): every model relays at least once in Near+Clear — the floor is playable"
                .to_string(),
        );
    } else {
        let c1_names: Vec<&str> = ALL_MODELS
            .iter()
            .enumerate()
            .filter(|(mi, _)| occupied[*mi] && measured[*mi][0] > 0)
            .filter(|(mi, _)| wins[*mi][0] == 0)
            .map(|(_, m)| m.name())
            .collect();

        verdict.push(format!(
            "C1 (sanity): {} fail(s) — needs investigation",
            c1_names.join(", ")
        ));
    }

    // Ninety-five lines lived here: a `const TARGET: [[bool; 5]; 5]`, a mismatch
    // loop, and a narrative verdict written by hand about which model was
    // expected to hold which cell. They are gone, and the reason is one line:
    //
    //   **an instrument does not carry a target matrix.**
    //
    // A benchmark that ships with the answer it expects invites the answer to
    // be adjusted. The prediction belongs to whoever makes the claim, and it is
    // kept where the claim is made — not inside the ruler.

    for (mi, &model) in ALL_MODELS.iter().enumerate() {
        if !occupied[mi] {
            verdict.push(format!(
                "{} ({}): — no arm ran, this repository supplies no ExternalFactory",
                model.name(),
                model.tagline()
            ));
            continue;
        }

        verdict.push(verdict_line(model, &wins[mi], &measured[mi], majority));
    }

    eprintln!("  VERDICT:");

    for v in &verdict {
        eprintln!("    • {v}");
    }

    eprintln!();

    // ── THE PRE-REGISTERED TARGET, confronted at verdict time ──────────────
    //
    // The prediction lives in `bench/targets/target.tsv` — outside
    // `src/`, never `include_str!`-ed, read at RUN TIME. If the file is absent
    // the bench runs without a target (the instrument measures; the prediction
    // is optional). If it is present but malformed, that is an error worth
    // printing — a broken prediction is not a valid state.
    match super::targets::TargetMatrix::load("target.tsv") {
        Some(Ok(target)) => target.confront("target.tsv", wins, measured, n, majority),
        Some(Err(e)) => eprintln!("  UNREADABLE TARGET (bench/targets/target.tsv): {e}"),
        None => {} // No target file — the bench runs without a prediction.
    }

    eprintln!();

    if record_replays {
        eprintln!("  Replays saved in {REPLAY_DIR}/ (seed 11)");

        eprintln!("  Visualize: cargo viz");

        eprintln!();
    }

    // What survives asks about the WORLD, not about a competitor: if NO model
    // clears C1, the floor itself is broken and no other number in the table
    // means anything. That is a property of the instrument, so it belongs to
    // the instrument.

    if !c1_all {
        let c1_names: Vec<&str> = ALL_MODELS
            .iter()
            .enumerate()
            .filter(|(mi, _)| occupied[*mi] && measured[*mi][0] > 0)
            .filter(|(mi, _)| wins[*mi][0] == 0)
            .map(|(_, m)| m.name())
            .collect();
        eprintln!(
            "  WARNING: C1 (sanity): {} fail(s) — needs investigation",
            c1_names.join(", ")
        );
    }
}

/// Assembles the matrix from a directory's per-arm readings, then pronounces the
/// verdict through the SAME `report` as the in-process campaign.
///
/// It is also what makes the process-level campaign launcher possible:
/// each arm writes its object, nobody aggregates in flight, and the verdict is
/// pronounced afterwards — **on readings the bench produced, never on a
/// computation of the launcher's.**
pub fn verdict_from_dir(dir: &std::path::Path, seeds: &[u64]) -> Result<(), String> {
    let reading = assemble(dir)?;
    let Readings {
        wins,
        banked,
        reachable,
        banked_total,
        reachable_total,
        scores,
        seen,
        semantics,
        backend,
        without_semantics,
        bench_versions,
    } = reading;

    if let Some(b) = &backend
        && b != "cpu"
    {
        eprintln!("⚡ Backend: {b} — NOT the reference path (see `gatherelay-gpu`)\n");
    }

    match (&semantics, without_semantics) {
        (Some(s), 0) => eprintln!(" Semantics: {s}\n"),
        (Some(s), n) => eprintln!(
            " Semantics: {s}\n {n} reading(s) with NO version — older than the \
             field, hence of UNKNOWN semantics.\n   They are not \"of the same version\": \
             they carry none.\n"
        ),
        (None, n) if n > 0 => eprintln!(
            " NONE of the {n} readings carries a semantics version.\n   \
             The table below is comparable to nothing dated.\n"
        ),
        (None, _) => {}
    }
    for line in stale_lines(&bench_versions) {
        eprintln!("{line}");
    }

    let mut holes: Vec<String> = Vec::new();
    for (mi, m) in ALL_MODELS.iter().enumerate() {
        if !m.has_an_occupant() {
            continue;
        }
        for (ci, c) in ALL_CELLS.iter().enumerate() {
            for &s in seeds {
                if !seen.contains(&(mi, ci, s)) {
                    holes.push(format!("{} × {} × {s}", m.short(), c.name()));
                }
            }
        }
    }
    if !holes.is_empty() {
        eprintln!(
            " {} MISSING ARM(S) — the table below is INCOMPLETE, and its empty\n   \
             cells are not losses:",
            holes.len()
        );
        for t in holes.iter().take(12) {
            eprintln!("     · {t}");
        }
        if holes.len() > 12 {
            eprintln!("     · … and {} more", holes.len() - 12);
        }
        eprintln!();
    }

    let manifest = dir.join("MANIFEST.json");
    if let Ok(txt) = std::fs::read_to_string(&manifest)
        && let Ok(m) = serde_json::from_str::<serde_json::Value>(&txt)
        && let Some(c) = m["concurrency"]
            .as_u64()
            .or_else(|| m["concurrence"].as_u64())
        && c > 1
    {
        eprintln!(" PARALLEL CAMPAIGN ({c} simultaneous arms) — durations are not isolated.");
    }

    // What was actually READ, per (model, cell) — from `seen`, which is the only
    // thing that knows. A directory read in slices has holes, and a hole is not
    // a loss.
    let mut measured = [[0usize; ALL_CELLS.len()]; ALL_MODELS.len()];
    for t in seen.iter() {
        measured[t.0][t.1] += 1;
    }
    let mut occupied = [false; ALL_MODELS.len()];
    for (mi, m) in measured.iter().enumerate() {
        occupied[mi] = m.iter().any(|&x| x > 0);
    }
    report(
        &wins,
        &banked,
        &reachable,
        &banked_total,
        &reachable_total,
        &scores,
        &measured,
        &occupied,
        seeds,
        false,
    );
    Ok(())
}

fn missing_field(p: &std::path::Path, field: &str) -> String {
    format!("{}: field `{field}` absent or mistyped", p.display())
}

/// What a directory of readings yields — extracted from [`verdict_from_dir`] so it
/// can be TESTED. *A doctrine you can only exercise by paying for a night of
/// campaign has no test; it has a hope.*
#[derive(Debug)]
pub(crate) struct Readings {
    pub wins: [[usize; ALL_CELLS.len()]; ALL_MODELS.len()],
    pub banked: [[u64; ALL_CELLS.len()]; ALL_MODELS.len()],
    pub reachable: [[u64; ALL_CELLS.len()]; ALL_MODELS.len()],
    pub banked_total: [[u64; ALL_CELLS.len()]; ALL_MODELS.len()],
    pub reachable_total: [[u64; ALL_CELLS.len()]; ALL_MODELS.len()],
    pub scores: [[Vec<(f64, f64)>; ALL_CELLS.len()]; ALL_MODELS.len()],
    /// The (model, cell, seed) triples actually read — this is what tells a
    /// HOLE from a loss.
    pub seen: std::collections::HashSet<(usize, usize, u64)>,
    pub semantics: Option<String>,
    /// The silicon every reading in the directory agreed on.
    pub backend: Option<String>,
    /// How many readings did not carry it. **A declared hole, never a zero**:
    /// "no reading without a version" and "no reading at all" do not read alike.
    pub without_semantics: usize,
    /// Counts by benchmark version. Non-current versions are flagged in the report.
    pub bench_versions: std::collections::BTreeMap<String, usize>,
}

/// Report counts when the archive contains a non-current instrument.
pub(crate) fn stale_lines(versions: &std::collections::BTreeMap<String, usize>) -> Vec<String> {
    let current = super::config::BENCH_VERSION;
    if versions.keys().all(|v| v == current) {
        return Vec::new();
    }
    let mut out = vec![format!(
        " Instrument (bench_version) — this bench is {current}:"
    )];
    for (v, n) in versions {
        if v == current {
            out.push(format!("   {v}: {n} reading(s) — current"));
        } else {
            out.push(format!(
                "   {v}: {n} reading(s) — ⚠️ STALE: measured by another instrument; compare, do not merge"
            ));
        }
    }
    out.push(String::new());
    out
}

fn assemble(dir: &std::path::Path) -> Result<Readings, String> {
    let mut r = Readings {
        wins: [[0usize; ALL_CELLS.len()]; ALL_MODELS.len()],
        banked: [[0u64; ALL_CELLS.len()]; ALL_MODELS.len()],
        reachable: [[0u64; ALL_CELLS.len()]; ALL_MODELS.len()],
        banked_total: [[0u64; ALL_CELLS.len()]; ALL_MODELS.len()],
        reachable_total: [[0u64; ALL_CELLS.len()]; ALL_MODELS.len()],
        scores: std::array::from_fn(|_| std::array::from_fn(|_| Vec::new())),
        seen: std::collections::HashSet::new(),
        semantics: None,
        backend: None,
        without_semantics: 0,
        bench_versions: std::collections::BTreeMap::new(),
    };

    let entrees = std::fs::read_dir(dir).map_err(|e| format!("{} : {e}", dir.display()))?;
    for e in entrees.flatten() {
        let p = e.path();
        if p.extension().is_none_or(|x| x != "json") {
            continue;
        }
        if let Some(name) = p.file_name().and_then(|f| f.to_str())
            && (matches!(name, "MANIFEST.json" | "AGENT.json") || name.starts_with("AGENT-"))
        {
            continue;
        }
        let text = std::fs::read_to_string(&p).map_err(|err| format!("{} : {err}", p.display()))?;
        let v: serde_json::Value = serde_json::from_str(&text)
            .map_err(|err| format!("{}: unreadable JSON — {err}", p.display()))?;

        // This is the costliest form of mixture, because it is invisible: the
        // columns add up, the table prints, and nothing says half the arms ran
        // under another rule. The refusal NAMES both versions.
        if let Some(s) = v["semantics"].as_str() {
            match &r.semantics {
                Some(seen_v) if seen_v != s => {
                    return Err(format!(
                        "{}: this directory mixes TWO semantics — \"{seen_v}\" and \"{s}\".\n   \
                         Two rules of the world do not add up inside one matrix:\n   \
                         re-measure under one, or publish them side by side — never merged.",
                        p.display()
                    ));
                }
                Some(_) => {}
                None => r.semantics = Some(s.to_string()),
            }
        } else {
            r.without_semantics += 1;
        }
        // Keep records without a version separate from the current instrument.
        let instrument = v["bench_version"]
            .as_str()
            .unwrap_or("(none — older than the field)");
        if let Some(previous) = r.bench_versions.keys().next()
            && previous != instrument
        {
            return Err(format!(
                "{}: mixed bench_version values ({previous}, {instrument}). Report separately.",
                p.display()
            ));
        }
        *r.bench_versions.entry(instrument.to_string()).or_insert(0) += 1;

        // The device path is not bit-identical: this repository measured a much
        // milder change (a blocked matrix product, a pure reordering of additions) flip cell C2 from
        // loss to win. A directory holding both CPU and GPU arms would publish a
        // matrix whose rows came from two different learners, and the totals would
        // hide it — the exact shape of the semantics mixture above.
        if v["diagnostic"].as_bool().unwrap_or(false) {
            return Err(format!(
                "{}: this reading was taken with the reference-silicon lock LIFTED                  (GATHER_DIAGNOSE_SILICON). It answers a question; it is not a figure.                  Remove it from the directory, or re-measure without the escape.",
                p.display()
            ));
        }
        let backend = v["backend"].as_str().unwrap_or("cpu");
        match &r.backend {
            Some(seen) if seen != backend => {
                return Err(format!(
                    "{}: this directory mixes TWO backends — \"{seen}\" and \"{backend}\".
                        The device path is not bit-identical, so those arms come from two
                        different learners: re-measure on one silicon, or publish both columns.",
                    p.display()
                ));
            }
            Some(_) => {}
            None => r.backend = Some(backend.to_string()),
        }

        let short = v["model"]
            .as_str()
            .ok_or_else(|| missing_field(&p, "model"))?;
        let cell_name = v["cell"]
            .as_str()
            .ok_or_else(|| missing_field(&p, "cell"))?;
        let seed = v["seed"]
            .as_u64()
            .ok_or_else(|| missing_field(&p, "seed"))?;

        let mi = ALL_MODELS
            .iter()
            .position(|m| m.short() == short)
            .ok_or_else(|| format!("{}: unknown model `{short}`", p.display()))?;
        let ci = ALL_CELLS
            .iter()
            .position(|c| c.name() == cell_name)
            .ok_or_else(|| format!("{}: unknown cell `{cell_name}`", p.display()))?;

        if !r.seen.insert((mi, ci, seed)) {
            return Err(format!(
                "{}: the arm ({short}, {cell_name}, {seed}) is present TWICE.\n   \
                 Two readings of the same arm are two runs mixed — the case rule 13 \
                 forbids.",
                p.display()
            ));
        }

        // The VERDICT comes from the reading; it is not recomputed here. That is
        // the property that tells a launcher from a second bench.
        if v["win"].as_bool().ok_or_else(|| missing_field(&p, "win"))? {
            r.wins[mi][ci] += 1;
        }
        let far = v["far"].as_u64().ok_or_else(|| missing_field(&p, "far"))?;
        r.banked[mi][ci] += far;
        let reach_far = v["reach_far"]
            .as_u64()
            .ok_or_else(|| missing_field(&p, "reach_far"))?;
        r.reachable[mi][ci] += reach_far;
        // A null denominator contributes NOTHING rather than a zero: the world
        // offered no trial there, and feeding a 0 into an interval would report
        // a failure that was never attempted.
        if reach_far > 0 {
            let relayed = v["far_relayed"]
                .as_u64()
                .ok_or_else(|| missing_field(&p, "far_relayed"))?;
            let near = v["near"]
                .as_u64()
                .ok_or_else(|| missing_field(&p, "near"))?;
            let reach_total = v["reach_total"]
                .as_u64()
                .ok_or_else(|| missing_field(&p, "reach_total"))?;
            if reach_total > 0 {
                r.scores[mi][ci].push((
                    relayed as f64 / reach_far as f64,
                    (near + far) as f64 / reach_total as f64,
                ));
            }
        }
        r.banked_total[mi][ci] += v["near"]
            .as_u64()
            .ok_or_else(|| missing_field(&p, "near"))?
            + far;
        r.reachable_total[mi][ci] += v["reach_total"]
            .as_u64()
            .ok_or_else(|| missing_field(&p, "reach_total"))?;
    }
    Ok(r)
}

#[cfg(test)]
mod tests_directory {
    use super::*;

    /// A throwaway directory, named by the test that uses it.
    fn fixture(nom: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("gatherelay_verdict_{nom}"));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn arm(dir: &std::path::Path, short: &str, cell: &str, seed: u64, far: u64, win: bool) {
        let json = format!(
            r#"{{"model":"{short}","cell":"{cell}","seed":{seed},"near":50,"far":{far},"far_relayed":{far},"win":{win},"reach_far":7700,"reach_total":7750}}"#
        );
        std::fs::write(dir.join(format!("{short}_{seed}.json")), json).unwrap();
    }

    #[test]
    fn assembles_wins_from_readings() {
        let d = fixture("victoires");
        let c1 = ALL_CELLS[0].name();
        let sarsa = ALL_MODELS
            .iter()
            .find(|m| m.short() == "SARSA")
            .expect("SARSA is in ALL_MODELS");
        let mi = ALL_MODELS.iter().position(|m| m == sarsa).unwrap();

        arm(&d, "SARSA", c1, 11, 7700, true);
        arm(&d, "SARSA", c1, 42, 7700, true);
        arm(&d, "SARSA", c1, 97, 0, false);

        let r = assemble(&d).expect("the directory is readable");
        assert_eq!(r.wins[mi][0], 2, "two wins over three readings");
        assert_eq!(r.banked[mi][0], 15_400, "the sum of the `far`s");
        assert_eq!(r.reachable[mi][0], 23_100, "three times the achievable");
        // The fixture's near is 50 per arm, so the totals differ from the relay
        // pair by exactly `3 × 50` on both sides — which is what makes this a
        // guard rather than a copy of the line above: if `banked_total` were
        // wired to `far`, or `reachable_total` to `reach_far`, these two numbers
        // would be 15 400 and 23 100 and the test would fail.
        assert_eq!(
            r.banked_total[mi][0], 15_550,
            "the sum of `near + far` — NOT the sum of the `far`s"
        );
        assert_eq!(
            r.reachable_total[mi][0], 23_250,
            "three times `reach_total` — NOT three times `reach_far`"
        );
        assert_eq!(r.seen.len(), 3);
    }

    #[test]
    fn an_absent_arm_stays_a_hole() {
        let d = fixture("trou");
        let c1 = ALL_CELLS[0].name();
        arm(&d, "SARSA", c1, 11, 7700, true);

        let r = assemble(&d).unwrap();
        let mi = ALL_MODELS
            .iter()
            .position(|m| m.short() == "SARSA")
            .unwrap();
        assert_eq!(r.wins[mi][0], 1);
        assert!(!r.seen.contains(&(mi, 0, 42)), "seed 42 was not read");
    }

    #[test]
    fn two_readings_of_the_same_arm_are_refused() {
        let d = fixture("doublon");
        let c1 = ALL_CELLS[0].name();
        let json = format!(
            r#"{{"model":"SARSA","cell":"{c1}","seed":11,"near":50,"far":7700,"far_relayed":7700,"win":true,"reach_far":7700,"reach_total":7750}}"#
        );
        std::fs::write(d.join("a.json"), &json).unwrap();
        std::fs::write(d.join("b.json"), &json).unwrap();

        let err = assemble(&d).expect_err("the duplicate must be refused");
        assert!(
            err.contains("TWICE"),
            "the refusal must name the cause: {err}"
        );
    }

    /// An absent field STOPS, it is not worth zero. *A missing denominator read
    /// as a zero is the quietest form of the false.*
    #[test]
    fn a_missing_field_stops() {
        let d = fixture("field");
        let c1 = ALL_CELLS[0].name();
        std::fs::write(
            d.join("x.json"),
            format!(r#"{{"model":"SARSA","cell":"{c1}","seed":11,"far":7700,"win":true}}"#),
        )
        .unwrap();

        let err = assemble(&d).expect_err("`reach_far` manque");
        assert!(
            err.contains("reach_far"),
            "the refusal must name the field: {err}"
        );
    }

    #[test]
    fn another_instrument_is_marked_stale_and_this_one_is_silent() {
        let mut v = std::collections::BTreeMap::new();
        v.insert(super::super::config::BENCH_VERSION.to_string(), 3usize);
        assert!(stale_lines(&v).is_empty());
        v.clear();
        v.insert("Gatherelay-Bench-v0".to_string(), 2);
        let lines = stale_lines(&v).join("\n");
        assert!(lines.contains("Gatherelay-Bench-v0: 2 reading(s) — ⚠️ STALE"));
    }

    #[test]
    fn versioned_readings_cannot_mix_with_older_or_unversioned_arms() {
        let d = fixture("mixed_versions");
        for seed in [11, 42] {
            arm(&d, "SARSA", ALL_CELLS[0].name(), seed, 7700, true);
            let path = d.join(format!("SARSA_{seed}.json"));
            let mut item: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            item["bench_version"] = serde_json::json!(format!("v{seed}"));
            std::fs::write(path, item.to_string()).unwrap();
        }
        assert!(assemble(&d).unwrap_err().contains("mixed bench_version"));
        arm(&d, "SARSA", ALL_CELLS[0].name(), 42, 7700, true);
        assert!(assemble(&d).unwrap_err().contains("mixed bench_version"));
    }

    #[test]
    fn two_semantics_are_refused() {
        let d = fixture("semanticss");
        let c1 = ALL_CELLS[0].name();
        for (nom, v) in [("a", "Gatherelay-v1"), ("b", "Gatherelay-v2")] {
            std::fs::write(
                d.join(format!("{nom}.json")),
                format!(
                    r#"{{"semantics":"{v}","model":"SARSA","cell":"{c1}","seed":{},"near":50,"far":7700,"far_relayed":7700,"win":true,"reach_far":7700,"reach_total":7750}}"#,
                    if nom == "a" { 11 } else { 42 }
                ),
            )
            .unwrap();
        }

        let err = assemble(&d).expect_err("the mixture must be refused");
        assert!(
            err.contains("Gatherelay-v1") && err.contains("Gatherelay-v2"),
            "the refusal must NAME both versions: {err}"
        );
    }

    /// An archive older than the field stays readable — but its lack of a version
    /// is COUNTED, never assimilated to "same version".
    #[test]
    fn an_archive_without_version_is_counted() {
        let d = fixture("sans_version");
        let c1 = ALL_CELLS[0].name();
        arm(&d, "SARSA", c1, 11, 7700, true); // the fixture writes no `semantics`

        let r = assemble(&d).expect("a reading with no version stays readable");
        assert_eq!(r.without_semantics, 1, "the absence is counted");
        assert!(r.semantics.is_none(), "and is never invented");
    }

    /// The manifest is not an arm: reading it as one would fail every parallel
    /// campaign on its own logbook.
    #[test]
    fn the_manifest_is_not_an_arm() {
        let d = fixture("manifest");
        let c1 = ALL_CELLS[0].name();
        arm(&d, "SARSA", c1, 11, 7700, true);
        std::fs::write(d.join("MANIFEST.json"), r#"{"concurrency":8}"#).unwrap();
        std::fs::write(d.join("AGENT-record.json"), "{}").unwrap();

        let r = assemble(&d).expect("the manifest must be ignored");
        assert_eq!(r.seen.len(), 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **To see it FAIL**: pass `occupied = true` on the native roster — or set
    /// `empty` back to `false` in `model_row`. The row then fills with `0/5`, and
    /// the test says which. An ARCHIVE that seats `External` is the other call:
    /// `occupied` is true there because the readings are real, and the row prints
    /// them (see `verdict_from` building `occupied` from `seen`).
    #[test]
    fn the_outside_seat_prints_an_empty_row() {
        let row = model_row(
            Model::External,
            &[0; ALL_CELLS.len()],
            &[5; ALL_CELLS.len()],
            3,
            false,
        );

        assert!(
            !row.contains("0/"),
            "an unoccupied seat printed a ZERO — \"it ran and lost everything\" about a \
             contestant nobody supplied: {row}"
        );
        assert_eq!(
            row.matches('—').count(),
            ALL_CELLS.len() + 1,
            "one dash is needed per cell PLUS the summary: {row}"
        );
    }

    /// Found on the first partial slice ever pronounced: a hundred tabular arms
    /// read, MAPPO's twenty-five absent. The warning block named the twenty-five,
    /// the ECONOMY table printed `— / —` for them — **and this table printed
    /// `0/5`**, which reads as *"it ran and lost everything"* about a seat whose
    /// arms were simply not in the directory.
    #[test]
    fn an_unmeasured_cell_is_a_hole_not_a_loss() {
        // An occupied seat, three cells read and two never run.
        let measured = [5, 5, 5, 0, 0];
        let row = model_row(Model::Q, &[3, 0, 5, 0, 0], &measured, 3, true);

        assert!(
            row.contains("3/5") && row.contains("0/5"),
            "the three MEASURED cells keep their reading, zero included: {row}"
        );
        // The two unmeasured cells must not be readable as losses. Counting the
        // dashes is what distinguishes "printed a hole" from "printed a zero".
        assert_eq!(
            row.matches('—').count(),
            2,
            "exactly the two unmeasured cells print a hole: {row}"
        );
        assert!(
            row.trim_end().ends_with("2/3"),
            "the summary counts only the cells that were JUDGED — two won of              three measured, never two of five: {row}"
        );
    }

    /// An OCCUPIED seat that loses everything must print `0/5` — that is a result,
    /// and it must read as one. Without this test, a `—` placed on every row would
    /// pass the test above.
    #[test]
    fn a_filled_seat_prints_its_zero() {
        let row = model_row(
            Model::Q,
            &[0; ALL_CELLS.len()],
            &[5; ALL_CELLS.len()],
            3,
            true,
        );

        assert!(
            row.contains("0/5"),
            "a measured zero must stay a zero: {row}"
        );
        assert!(!row.contains('—'), "no dash on an occupied seat: {row}");
    }

    /// **To see it FAIL**: reduce `native_denominator` to `[[n; _]; _]` without
    /// the loop. The bench then declares it measured `n` arms on a seat that ran
    /// none.
    #[test]
    fn the_denominator_excludes_the_unoccupied_seat() {
        let d = native_denominator(5);

        for (mi, model) in ALL_MODELS.iter().enumerate() {
            let attendu = if model.has_an_occupant() { 5 } else { 0 };
            assert_eq!(
                d[mi],
                [attendu; ALL_CELLS.len()],
                "{}: wrong denominator — an unoccupied seat ran NO arm",
                model.name()
            );
        }
    }

    #[test]
    fn the_denominator_stays_full_for_occupied_seats() {
        let d = native_denominator(5);
        assert_eq!(d[0], [5; ALL_CELLS.len()], "Q ran: its denominator is full");
    }

    /// And the won-cell count follows the MAJORITY, not `> 0`.
    #[test]
    fn the_tally_counts_by_majority() {
        // 3/5 and 5/5 count; 2/5 does not.
        let row = model_row(Model::Q, &[3, 2, 5, 0, 1], &[5; ALL_CELLS.len()], 3, true);
        assert!(row.ends_with("2/5"), "expected 2 cells won: {row}");
    }

    /// The VERDICT block says what the table says: same majority, same judged cells.
    #[test]
    fn the_verdict_line_agrees_with_the_table() {
        // D1's Monte-Carlo on C1–C4, C5 not in the directory: the table reads 2/4.
        let (wins, measured) = ([5, 1, 5, 1, 0], [5, 5, 5, 5, 0]);
        let row = model_row(Model::Mc, &wins, &measured, 3, true);
        assert!(row.ends_with("2/4"), "the table: {row}");
        let line = verdict_line(Model::Mc, &wins, &measured, 3);
        assert!(
            line.contains(": 2/4 cells (Near+Clear, Near+Forest)"),
            "the verdict: {line}"
        );
        // The full campaign: 1/5 seeds is not a cell won, and the denominator is five.
        let line = verdict_line(Model::Mc, &[5, 1, 5, 1, 2], &[5; ALL_CELLS.len()], 3);
        assert!(
            line.contains(": 2/5 cells (Near+Clear, Near+Forest)"),
            "the verdict: {line}"
        );
    }
}
