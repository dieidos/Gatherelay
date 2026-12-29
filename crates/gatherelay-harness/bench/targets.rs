//! THE PRE-REGISTERED TARGETS — read at execution time, never compiled in.
//!
//! The strategic frame's regime 4 wants the prediction files versioned
//! outside the crate sources, and read by the harness AT RUN TIME — not
//! embedded with `include_str!`. This module is the reader.
//!
//! They live in `bench/targets/`, beside `bench/results/` which holds what was
//! actually measured. Two directories, one parent, and the boundary between a
//! prediction and a result is a directory name rather than a convention.

use std::path::PathBuf;

use super::cells::ALL_CELLS;
use super::models::ALL_MODELS;

/// A cell prediction: `1` (expected to win), `0` (expected to fail), or `?`
/// (never derived — the prediction has a hole, and the hole is visible).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Target {
    Win,
    Lose,
    Unknown,
}

impl Target {
    fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "1" => Some(Self::Win),
            "0" => Some(Self::Lose),
            "?" => Some(Self::Unknown),
            _ => None,
        }
    }
}

/// The label announced above a confrontation.
fn target_label(filename: &str) -> String {
    format!("TARGET (bench/targets/{filename})")
}

/// The target matrix: one row per model, one column per cell.
pub(crate) struct TargetMatrix {
    /// `rows[model_index][cell_index]` — indexed the same way as `wins` in
    /// `matrix::report`, so the two can be confronted without reordering.
    rows: Vec<Vec<Target>>,
}

impl TargetMatrix {
    /// Load a target TSV from `bench/targets/<name>` at the workspace root.
    ///
    /// Returns `None` if the file is absent — the bench runs WITHOUT a target
    /// when nobody has written one, and that is a valid state (the instrument
    /// measures; the prediction is optional). Returns `Err` if the file exists
    /// but is malformed — a broken prediction is NOT a valid state.
    pub(crate) fn load(filename: &str) -> Option<Result<Self, String>> {
        let path = targets_dir().join(filename);
        let contents = match std::fs::read_to_string(&path) {
            Ok(c) => c,
            Err(_) => return None,
        };

        Some(Self::parse(&contents))
    }

    fn parse(contents: &str) -> Result<Self, String> {
        let mut rows: Vec<Vec<Target>> = Vec::new();
        let mut header_models: Vec<String> = Vec::new();

        let mut header_seen = false;

        for (lineno, line) in contents.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();

            if !header_seen {
                // Header: "model\tC1\tC2\tC3\tC4\tC5"
                if cols.len() != ALL_CELLS.len() + 1 {
                    return Err(format!(
                        "header has {} columns, expected {} (model + {} cells)",
                        cols.len(),
                        ALL_CELLS.len() + 1,
                        ALL_CELLS.len()
                    ));
                }
                header_seen = true;
                continue;
            }

            if cols.len() != ALL_CELLS.len() + 1 {
                return Err(format!(
                    "line {} has {} columns, expected {}",
                    lineno + 1,
                    cols.len(),
                    ALL_CELLS.len() + 1
                ));
            }

            header_models.push(cols[0].trim().to_string());

            let mut row: Vec<Target> = Vec::with_capacity(ALL_CELLS.len());
            for (i, c) in cols[1..].iter().enumerate() {
                match Target::parse(c) {
                    Some(t) => row.push(t),
                    None => {
                        return Err(format!(
                            "line {} column {} ({}) is '{}', expected 1, 0 or ?",
                            lineno + 1,
                            i + 2,
                            ALL_CELLS[i].name(),
                            c.trim()
                        ));
                    }
                }
            }
            rows.push(row);
        }

        // Verify model count and order match ALL_MODELS.
        if rows.len() != ALL_MODELS.len() {
            return Err(format!(
                "target has {} model rows, expected {}",
                rows.len(),
                ALL_MODELS.len()
            ));
        }

        for (i, expected) in ALL_MODELS.iter().enumerate() {
            if header_models[i] != expected.slug() {
                return Err(format!(
                    "model row {} is '{}', expected '{}'",
                    i,
                    header_models[i],
                    expected.slug()
                ));
            }
        }

        Ok(Self { rows })
    }

    /// Confront the measured `wins` against this target.
    ///
    /// This function printed `"TARGET (bench/targets/target.tsv)"` verbatim, while
    /// accepting any target loaded by [`Self::load`]. The day
    /// `taught_target.tsv` got wired, it would have announced the name of the
    /// OTHER file — a correct output over correct figures, under a false label,
    /// and nothing would have cried out.
    ///
    /// Added for the JUDGE. [`Self::confront`] already compares, but it
    /// **prints** its verdict and returns nothing: fine for an end-of-bench
    /// banner, unusable for a judge, which must FAIL.
    pub(crate) fn announces(&self, mi: usize, ci: usize) -> Option<bool> {
        match self.rows.get(mi).and_then(|r| r.get(ci)) {
            Some(Target::Win) => Some(true),
            Some(Target::Lose) => Some(false),
            // `?` — a DECLARED HOLE, and `None` says it better than a `false`.
            // *Counting a hole as a lost prediction turns a prediction NEVER MADE
            // into a prediction MISSED.*
            _ => None,
        }
    }

    /// Does a cell carry a prediction (as opposed to a `?`)?
    pub(crate) fn is_announced(&self, mi: usize, ci: usize) -> bool {
        self.announces(mi, ci).is_some()
    }

    /// `wins[mi][ci] >= majority` assumes the cell's `n` arms RAN. When they did
    /// not, `wins` is zero for a reason that is not a loss — and the comparison
    /// reads that zero as one.
    ///
    /// ```text
    /// 150 arms REFUSED — those cells are not measured, and their zero is not a result
    ///  8/25 conform · 17 mismatches:  baseline × C1: predicted WIN, measured LOSE (0/3) …
    /// ```
    ///
    /// **Two neighbouring lines, the second contradicting the first.** And the "8
    /// conform" are worse than the 17 mismatches: they are the cells where the
    /// target predicted LOSE and the refusal returned 0. *A campaign that measured
    /// nothing declared itself conform on eight cells, and exited 0.*
    ///
    /// # Why a denominator, rather than "confront nothing if everything is refused"
    ///
    /// The "all refused" threshold is arbitrary: **149 refusals out of 150 is just
    /// as false**, and more dangerous because it looks like measuring. The partial
    /// case is the real trap — two arms refused out of five leave `wins = 2/5` read
    /// against a majority of 3, over a denominator that is really 3. *That is rule
    /// 21's aggregate counter, inside the judge itself.*
    pub(crate) fn confront(
        &self,
        filename: &str,
        wins: &[[usize; ALL_CELLS.len()]; ALL_MODELS.len()],
        measured: &[[usize; ALL_CELLS.len()]; ALL_MODELS.len()],
        n_arms: usize,
        majority: usize,
    ) {
        let Tally {
            matches,
            unknowns,
            unmeasured,
            mismatches,
        } = self.tally(wins, measured, n_arms, majority);

        Self::rapporter(filename, matches, unknowns, unmeasured, &mismatches);
    }

    /// [`Self::confront`] only writes to `stderr` and returns nothing: a test calling
    /// it can verify none of its decisions. **The first guard written for this
    /// denominator recomputed the property inside the test instead of observing it**
    /// — so it passed even with the defect reintroduced, which was measured and not
    /// supposed.
    fn tally(
        &self,
        wins: &[[usize; ALL_CELLS.len()]; ALL_MODELS.len()],
        measured: &[[usize; ALL_CELLS.len()]; ALL_MODELS.len()],
        n_arms: usize,
        majority: usize,
    ) -> Tally {
        let mut mismatches: Vec<String> = Vec::new();
        let mut matches: usize = 0;
        let mut unknowns: usize = 0;
        let mut unmeasured: usize = 0;

        for (mi, &model) in ALL_MODELS.iter().enumerate() {
            for (ci, &cell) in ALL_CELLS.iter().enumerate() {
                let target = self.rows[mi][ci];
                if target == Target::Unknown {
                    unknowns += 1;
                    continue;
                }

                if measured[mi][ci] < n_arms {
                    unmeasured += 1;
                    continue;
                }

                let measured_won = wins[mi][ci] >= majority;
                let predicted_won = target == Target::Win;

                if measured_won == predicted_won {
                    matches += 1;
                } else {
                    mismatches.push(format!(
                        "{} × C{} {}: predicted {}, measured {} ({}/{})",
                        model.slug(),
                        ci + 1,
                        cell.name(),
                        if predicted_won { "WIN" } else { "LOSE" },
                        if measured_won { "WIN" } else { "LOSE" },
                        wins[mi][ci],
                        majority,
                    ));
                }
            }
        }

        Tally {
            matches,
            unknowns,
            unmeasured,
            mismatches,
        }
    }

    fn rapporter(
        filename: &str,
        matches: usize,
        unknowns: usize,
        unmeasured: usize,
        mismatches: &[String],
    ) {
        let judged = Tally::judged(unknowns, unmeasured);

        eprintln!("  {}:", target_label(filename));

        if judged == 0 {
            eprintln!("    NO CELL JUDGED — {unmeasured} unmeasured, {unknowns} not derived.");
            eprintln!(
                "       Neither a conformity nor a mismatch: the confrontation did not take place."
            );
            return;
        }

        if mismatches.is_empty() {
            eprintln!(
                "    {matches}/{judged} cells conform to the prediction \
                 ({unknowns} not derived · {unmeasured} unmeasured)"
            );
        } else {
            eprintln!(
                "     {matches}/{judged} conform · {} mismatches \
                 ({unknowns} not derived · {unmeasured} unmeasured):",
                mismatches.len()
            );
            for m in mismatches {
                eprintln!("      • {m}");
            }
        }
    }
}

/// What the confrontation COUNTED — returned, never merely printed.
struct Tally {
    matches: usize,
    unknowns: usize,
    unmeasured: usize,
    mismatches: Vec<String>,
}

impl Tally {
    fn judged(unknowns: usize, unmeasured: usize) -> usize {
        ALL_MODELS.len() * ALL_CELLS.len() - unknowns - unmeasured
    }
}

/// The workspace `bench/targets/` directory, resolved from the crate manifest.
///
/// `CARGO_MANIFEST_DIR` points to `crates/gatherelay-harness/` at compile time.
/// The workspace root is two levels up. This is NOT `include_str!` — the file
/// is read at RUNTIME, only the path base is fixed at compile time.
fn targets_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("bench")
        .join("targets")
}

/// *A pre-registered prediction that is never confronted costs more than an
/// absent one — it buys the confidence of having a control without the control.*
/// So the fixtures below are BUILT FROM `ALL_MODELS` and `ALL_CELLS` rather than
/// typed out: a seventh model breaks the well-formed case loudly instead of
/// letting the shipped file rot in silence again.
#[cfg(test)]
mod tests {
    use super::*;

    /// A syntactically perfect target, derived from the code it must match.
    fn well_formed() -> String {
        let mut s = String::from("model");
        for c in ALL_CELLS {
            s.push('\t');
            s.push_str(c.name());
        }
        s.push('\n');
        for m in ALL_MODELS {
            s.push_str(m.slug());
            for _ in ALL_CELLS {
                s.push_str("\t0");
            }
            s.push('\n');
        }
        s
    }

    #[test]
    fn the_shipped_native_target_is_readable() {
        match TargetMatrix::load("target.tsv") {
            Some(Ok(_)) => {}
            Some(Err(e)) => panic!(
                "targets/target.tsv is shipped and UNREADABLE: {e}\n\
                 The bench prints `UNREADABLE TARGET` and confronts nothing."
            ),
            None => panic!("targets/target.tsv is missing — it is versioned, it must be there"),
        }
    }

    /// It is not an oversight, and the reason is what matters: **the MEASURED
    /// side does not exist.** `confront` expects `wins[model][cell]` — five
    /// models × five cells. The taught path produces nothing of that shape: it
    /// returns a [`super::taught::TaughtReport`], **one arm at a time**, and the
    /// published triptych runs on ONE cell and ONE seed (`BENCHMARK.md` §9).
    #[test]
    fn the_shipped_taught_target_is_readable() {
        match TargetMatrix::load("taught_target.tsv") {
            Some(Ok(_)) => {}
            Some(Err(e)) => panic!("targets/taught_target.tsv is UNREADABLE: {e}"),
            None => panic!("targets/taught_target.tsv is missing"),
        }
    }

    /// The fix above (`filename` passed instead of hard-coded) would be
    /// unverifiable by reading: both versions compile, and both print something
    /// plausible. **This test fails on the old one.**
    ///
    /// *A guard that restates the declaration guards nothing — rule 20. This one
    /// asks a PROPERTY: do two different targets announce themselves
    /// differently?*
    #[test]
    fn confront_announces_the_target_it_is_given() {
        let native = target_label("target.tsv");
        let taught = target_label("taught_target.tsv");

        assert_ne!(
            native, taught,
            "two distinct targets announce themselves identically — the label does not follow its argument"
        );

        assert!(
            native.contains("target.tsv"),
            "the label does not announce its target: {native}"
        );
        assert!(
            taught.contains("taught_target.tsv"),
            "the label does not announce its target: {taught}"
        );

        assert!(
            taught.contains("bench/targets/"),
            "the label is not a path: {taught}"
        );
    }

    /// Parse and require a refusal, returning the message so the test can check
    /// that it names what it wanted. `expect_err` would need `TargetMatrix:
    /// Debug`, and a derive added for a test's sake is a derive that outlives
    /// its reason.
    fn refused(contents: &str, why: &str) -> String {
        match TargetMatrix::parse(contents) {
            Ok(_) => panic!("{why}"),
            Err(e) => e,
        }
    }

    #[test]
    fn a_well_formed_target_parses() {
        assert!(TargetMatrix::parse(&well_formed()).is_ok());
    }

    #[test]
    fn a_row_named_by_the_model_instead_of_its_slug_is_refused() {
        let broken = well_formed().replacen(ALL_MODELS[0].slug(), "q", 1);
        let err = refused(
            &broken,
            "a row whose name is not a slug must be REFUSED, not silently accepted",
        );
        assert!(
            err.contains("expected"),
            "the error must name what it wanted: {err}"
        );
    }

    #[test]
    fn a_target_missing_a_model_row_is_refused() {
        let full = well_formed();
        let truncated: String = full
            .lines()
            .take(ALL_MODELS.len()) // header + all rows but the last
            .map(|l| format!("{l}\n"))
            .collect();
        refused(
            &truncated,
            "a target with fewer rows than ALL_MODELS must be REFUSED",
        );
    }

    /// An illegal cell is an ERROR, not a hole — previously it was read as
    /// `?`, which turns a broken prediction into an honest-looking one.
    #[test]
    fn an_illegal_cell_is_refused_and_not_read_as_a_hole() {
        let broken = well_formed().replacen("\t0", "\t2", 1);
        let err = refused(&broken, "`2` is not a prediction — it must be refused");
        assert!(
            err.contains('2'),
            "the error must quote the offending value: {err}"
        );
    }

    /// The DECLARED hole, on the other hand, is valid — and `confront` counts it
    /// apart instead of scoring it.
    #[test]
    fn a_declared_hole_is_accepted() {
        let with_hole = well_formed().replacen("\t0", "\t?", 1);
        assert!(TargetMatrix::parse(&with_hole).is_ok());
    }

    /// Provenance lines carry the date and the derivation. They are not data.
    #[test]
    fn a_comment_line_is_not_data() {
        let commented = format!("# derived 2026-07-31, plan H2\n#\n{}", well_formed());
        assert!(TargetMatrix::parse(&commented).is_ok());
    }

    /// The last step of the path `parse` feeds: `confront` indexes
    /// `rows[model][cell]` for EVERY model and cell. `parse` is what guarantees
    /// the shape, so the two are checked together — a target that loads and then
    /// panics at the verdict would be worse than one that never loaded.
    #[test]
    fn the_shipped_target_survives_a_confrontation() {
        let target = match TargetMatrix::load("target.tsv") {
            Some(Ok(t)) => t,
            _ => panic!("covered by the_shipped_native_target_is_readable"),
        };
        let wins = [[0usize; ALL_CELLS.len()]; ALL_MODELS.len()];
        let full = [[5usize; ALL_CELLS.len()]; ALL_MODELS.len()];
        target.confront("target.tsv", &wins, &full, 5, 3);
    }

    /// the taught campaign refused its 150 arms and **confronted those
    /// zeros with the target**: 17 false losses, and 8 false conformities — the cells
    /// where the target predicted LOSE and the refusal returned 0. The report carried,
    /// two lines apart, *"their zero is not a result"* and then *"measured LOSE"*.
    #[test]
    fn a_judge_that_measured_nothing_concludes_nothing() {
        let target = match TargetMatrix::load("target.tsv") {
            Some(Ok(t)) => t,
            _ => panic!("covered by the_shipped_native_target_is_readable"),
        };
        let wins = [[0usize; ALL_CELLS.len()]; ALL_MODELS.len()];
        // NO arm measured, where the campaign expected five per cell.
        let nothing = [[0usize; ALL_CELLS.len()]; ALL_MODELS.len()];

        let t = target.tally(&wins, &nothing, 5, 3);

        assert_eq!(
            Tally::judged(t.unknowns, t.unmeasured),
            0,
            "no cell must be JUDGED when no arm ran — that is the defect that \
             produced 17 false losses and 8 false conformities"
        );
        assert_eq!(
            t.matches, 0,
            "a conformity counted without a measurement is a false conformity — \
             the 8 worst cells of the 2026-08-04 report"
        );
        assert!(
            t.mismatches.is_empty(),
            "a mismatch without a measurement is a false loss: {:?}",
            t.mismatches
        );
    }
}
