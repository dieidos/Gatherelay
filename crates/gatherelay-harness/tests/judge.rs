//! *"The figures announced by the contributor do not count. Only the recomputed
//! figures count."* That sentence has lived in the arena's spec from the start;
//! previously nothing executed it — the spec said so itself: *"there is
//! neither gate nor judge"*. The gate was repaired that same morning; this is
//! the judge's first draft.
//!
//! It recomputes **the arms a PR announces**, one by one, from
//! `bench/claims.tsv`. It does not replay the campaign, it does not judge
//! `risen-learning`, and it confronts `far` only.
//!
//! # Why a TEST and not a CI script
//!
//! The job calls `cargo test`, so the judge is compiled by `cargo build
//! --all-targets`, guarded by `clippy -D warnings`, and runnable locally by a
//! contributor BEFORE pushing. *A judge you cannot question at home is a judge
//! you discover in red.*
//!
//! ```bash
//! cargo test -p gatherelay-harness --test judge --release -- --ignored --nocapture
//! ```

use gatherelay_harness::bench::run_arm;
use gatherelay_harness::cooperation::{Cell, Model};

/// One announced row, exactly as it is written.
#[derive(Debug)]
struct Announcement {
    model: String,
    cell: String,
    seed: u64,
    far: u32,
    line: usize,
}

/// *A reader that ignores what it does not understand turns a typo into an arm
/// never judged.* That is the exact defect `target.tsv` suffered, refused in
/// silence from birth because its first row name matched no `slug()`.
fn read_announcement(raw: &str) -> Result<Vec<Announcement>, String> {
    let mut out = Vec::new();
    for (i, line) in raw.lines().enumerate() {
        let n = i + 1;
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = t.split('\t').map(str::trim).collect();
        if fields.first() == Some(&"model") {
            continue; // the column header
        }
        if fields.len() != 4 {
            return Err(format!(
                "line {n}: {} TAB-separated fields, 4 are required \
                 (model, cell, seed, far) — read: {t:?}",
                fields.len()
            ));
        }
        let seed = fields[2]
            .parse::<u64>()
            .map_err(|e| format!("line {n}: unreadable seed ({e}) — read {:?}", fields[2]))?;
        let far = fields[3]
            .parse::<u32>()
            .map_err(|e| format!("line {n}: unreadable far ({e}) — read {:?}", fields[3]))?;
        out.push(Announcement {
            model: fields[0].to_string(),
            cell: fields[1].to_string(),
            seed,
            far,
            line: n,
        });
    }
    Ok(out)
}

fn model_of(slug: &str) -> Result<Model, String> {
    match slug {
        "baseline" | "q" => Ok(Model::Q),
        "sarsa" => Ok(Model::Sarsa),
        "mc" => Ok(Model::Mc),
        "mappo" => Ok(Model::Mappo),
        "ac" => Ok(Model::ActorCritic),
        "bc" => Ok(Model::Bc),
        "risen-learning" => Err(
            "`risen-learning` cannot be recomputed in this repository: the engine's arm requires \
             an `ExternalFactory` that `gatherelay-harness` does not contain (D-10). \
             Remove the row, or have this arm judged by the repository that owns the learner."
                .to_string(),
        ),
        "external" => Err(
            "`external` is a KNOWN model — the seventh seat — but this judge cannot \
             recompute it: it requires an `ExternalFactory`, and that one is YOURS. No \
             public CI can hold it. This is not a refusal of access, it is the bound of \
             a public judge: it recomputes what it knows how to build.\n\n\
             => Your seat PRE-REGISTERS — an `external` row set to `?` in \
             `bench/targets/*.tsv` — and does not announce here. Its figures are announced \
             in `bench/claims-external.tsv`: the manager's judge builds the factory \
             from YOUR command and recomputes the arm, network cut, with nonces on C3 to C5."
                .to_string(),
        ),
        other => Err(format!(
            "unknown model {other:?} — known: baseline · sarsa · mc · mappo · bc · external"
        )),
    }
}

fn cell_of(name: &str) -> Result<Cell, String> {
    match name.to_uppercase().as_str() {
        "C1" => Ok(Cell::C1NearClear),
        "C2" => Ok(Cell::C2FarClear),
        "C3" => Ok(Cell::C3NearForest),
        "C4" => Ok(Cell::C4FarForest),
        "C5" => Ok(Cell::C5Composition),
        other => Err(format!("unknown cell {other:?} — known: C1 … C5")),
    }
}

/// Extract `far` from the JSON `run_arm` returns. **No JSON dependency is added
/// for this**: the harness has none, and taking one on to read an integer would
/// be paying a debt for a convenience.
fn far_of(json: &str) -> Result<u32, String> {
    let key = "\"far\":";
    let i = json
        .find(key)
        .ok_or_else(|| format!("no `far` field in the reading: {json}"))?;
    let rest = &json[i + key.len()..];
    let end = rest
        .find(|c: char| !c.is_ascii_digit() && c != ' ')
        .unwrap_or(rest.len());
    rest[..end]
        .trim()
        .parse::<u32>()
        .map_err(|e| format!("unreadable `far` ({e}) in: {json}"))
}

/// The announced seeds are the contestant's; a figure that RANKS is computed on something the
/// contestant could not tune. The judge therefore draws, at judgment, `NONCES_PER_CELL` fresh
/// seeds per announced (model, cell) — with `gatherelay::play::draw_nonce`, the arena's own
/// site — and publishes them with the entropy they came from, so anyone replays the arm.
const NONCES_PER_CELL: usize = 5;
const MAX_NONCE_PAIRS: usize = 3;

fn nonce_plan(
    announced: &[Announcement],
    entropy: u64,
) -> Result<Vec<(String, String, u64)>, String> {
    use gatherelay::play::{Cell as World, draw_nonce};
    let mut pairs: Vec<(String, String)> = Vec::new();
    for a in announced {
        let world = World::parse(&a.cell).ok_or_else(|| format!("unknown cell {:?}", a.cell))?;
        let pair = (a.model.clone(), world.id().to_string());
        if world.seed_draws_world() && !pairs.contains(&pair) {
            pairs.push(pair);
        }
    }
    if pairs.len() > MAX_NONCE_PAIRS {
        return Err(format!(
            "{} (model, cell) pairs on seeded cells; the nonce budget is {MAX_NONCE_PAIRS} pairs × \
             {NONCES_PER_CELL} nonces — announce fewer, or ask for the matrix judge",
            pairs.len()
        ));
    }
    let mut plan = Vec::new();
    for (i, (model, cell)) in pairs.iter().enumerate() {
        let world = World::parse(cell).expect("parsed above");
        for k in 0..NONCES_PER_CELL {
            let e = entropy ^ ((i as u64) << 32) ^ (k as u64);
            let nonce = draw_nonce(e, world).map_err(|r| format!("{r:?}"))?;
            plan.push((model.clone(), cell.clone(), nonce));
        }
    }
    Ok(plan)
}

/// The entropy the nonces are drawn from: `JUDGE_ENTROPY` (the CI sets it from the run and
/// PRINTS it), or the clock. It is published either way — a nonce is not a secret, it is a
/// seed that did not exist when the contestant built their agent.
fn judge_entropy() -> u64 {
    std::env::var("JUDGE_ENTROPY")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0)
        })
}

#[test]
#[ignore = "judge: replays the announced arms — launched explicitly, see the `judge` job"]
fn the_announced_figures_are_recomputed() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../bench/claims.tsv");
    let raw = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            println!("JUDGE — no `bench/claims.tsv` ({e}): nothing to recompute.");
            return;
        }
    };

    let announced =
        read_announcement(&raw).unwrap_or_else(|e| panic!("unreadable announcement — {e}"));

    if announced.is_empty() {
        println!("JUDGE — `bench/claims.tsv` declares no arm: nothing to recompute.");
        println!("   (non-regression stays guarded by `gate-c1`)");
        return;
    }

    const MAX_ANNOUNCED_ARMS: usize = 25;
    assert!(
        announced.len() <= MAX_ANNOUNCED_ARMS,
        "{} arms announced, and this judge accepts at most {MAX_ANNOUNCED_ARMS}.\n\n   \
         It runs on every push and on forks' pull requests, where the announcement is \n   \
         written by whoever is being judged. A ceiling here is not distrust, it is the \n   \
         reason this job can stay cheap enough to run on every push.\n\n   \
         For more than {MAX_ANNOUNCED_ARMS}: the full matrix is judged by `judge-matrix` \n   \
         (`workflow_dispatch`, 720 min) from `bench/targets/claims_matrix.tsv`.\n   \
         It is launched by a human, which is the correct gate for that cost.",
        announced.len()
    );

    println!(
        "THE JUDGE — {} announced arm(s) to recompute (ceiling {MAX_ANNOUNCED_ARMS})",
        announced.len()
    );
    println!("   it recomputes `far`, on the declared arms only. It does not replay");
    println!(
        "      the campaign, and it does not judge `risen-learning` — see this file's header."
    );

    let mut mismatches: Vec<String> = Vec::new();

    for a in &announced {
        let m = model_of(&a.model).unwrap_or_else(|e| panic!("line {} — {e}", a.line));
        let c = cell_of(&a.cell).unwrap_or_else(|e| panic!("line {} — {e}", a.line));

        let reading = run_arm(m, c, a.seed);
        let measured = far_of(&reading).unwrap_or_else(|e| panic!("line {} — {e}", a.line));

        if measured == a.far {
            println!(
                "  {:>8} {} seed {:>3} : far = {} (announced {})",
                a.model, a.cell, a.seed, measured, a.far
            );
        } else {
            println!(
                "  ❌ {:>8} {} seed {:>3} : far = {} — ANNOUNCED {}",
                a.model, a.cell, a.seed, measured, a.far
            );
            mismatches.push(format!(
                "{} {} seed {} : announced {}, recomputed {}",
                a.model, a.cell, a.seed, a.far, measured
            ));
        }
    }

    assert!(
        mismatches.is_empty(),
        "THE JUDGE REFUSES — {} announcement(s) do not recompute:\n    • {}\n\n\
         The announced figures do not count; only the recomputed ones do.",
        mismatches.len(),
        mismatches.join("\n    • ")
    );

    println!(
        "\nTHE JUDGE — PASSED. The {} announced arms all recompute.",
        announced.len()
    );

    let entropy = judge_entropy();
    let plan = nonce_plan(&announced, entropy).unwrap_or_else(|e| panic!("nonces — {e}"));
    println!(
        "\nNONCES — entropy {entropy} ({} arm(s); published, never compared to an announcement)",
        plan.len()
    );
    for (model, cell, nonce) in &plan {
        let m = model_of(model).expect("validated above");
        let c = cell_of(cell).expect("validated above");
        let far = far_of(&run_arm(m, c, *nonce)).unwrap_or_else(|e| panic!("nonce {nonce} — {e}"));
        println!("  {model:>8} {cell} nonce {nonce} : far = {far}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_malformed_row_is_refused_never_skipped() {
        let e = read_announcement("model\tcell\tseed\tfar\nsarsa\tC1\t11\n")
            .expect_err("three fields instead of four must be REFUSED");
        assert!(e.contains("4 are required"), "unexpected message: {e}");

        let e = read_announcement("model\tcell\tseed\tfar\nsarsa\tC1\televen\t7700\n")
            .expect_err("an unreadable seed must be REFUSED");
        assert!(e.contains("unreadable seed"), "unexpected message: {e}");
    }

    fn ann(model: &str, cell: &str, seed: u64) -> Announcement {
        Announcement {
            model: model.into(),
            cell: cell.into(),
            seed,
            far: 0,
            line: 1,
        }
    }

    #[test]
    fn the_judge_draws_fresh_nonces_only_where_the_seed_reaches_the_world() {
        use gatherelay::play::CANONICAL_SEEDS;
        let announced = [
            ann("sarsa", "C1", 11),
            ann("sarsa", "C3", 11),
            ann("sarsa", "C4", 42),
        ];
        let plan = nonce_plan(&announced, 0xA11CE).unwrap();
        assert!(
            plan.iter().all(|(_, c, _)| c != "C1"),
            "no nonce on a cell where the seed changes nothing"
        );
        assert!(
            plan.iter()
                .all(|(_, _, n)| !CANONICAL_SEEDS.contains(n)
                    && !announced.iter().any(|a| a.seed == *n)),
            "a nonce must be a seed nobody could have tuned"
        );
        assert_eq!(
            plan.len(),
            2 * NONCES_PER_CELL,
            "k nonces per seeded (model, cell) pair"
        );
        assert_eq!(
            plan,
            nonce_plan(&announced, 0xA11CE).unwrap(),
            "published entropy => the same nonces"
        );
        assert_ne!(
            plan,
            nonce_plan(&announced, 0xB0B).unwrap(),
            "other entropy => other nonces"
        );
    }

    #[test]
    fn the_nonce_budget_is_bounded() {
        let many: Vec<_> = ["sarsa", "q", "mc", "bc"]
            .iter()
            .map(|m| ann(m, "C3", 11))
            .collect();
        assert!(
            nonce_plan(&many, 1).is_err(),
            "four seeded pairs exceed the budget of three"
        );
    }

    #[test]
    fn the_engine_arm_is_refused_with_its_own_reason() {
        let Err(e) = model_of("risen-learning") else {
            panic!("`risen-learning` is not judgeable here, it must be REFUSED");
        };
        assert!(e.contains("ExternalFactory"), "unexpected message: {e}");
        assert!(e.contains("D-10"), "the reason must name D-10: {e}");
    }

    /// ```text
    /// risen-learning      the learner is PRIVATE  → "have it judged by the repository that owns it"
    /// external  the factory is YOURS    → "CI cannot hold it; replay it at home"
    /// ```
    ///
    /// The second is not a refusal of access: it is **the limit of a public judge**.
    /// *The judge recomputes what it can build; what a third party brings, only that
    /// third party can replay.*
    #[test]
    fn the_outsider_seat_is_refused_with_its_own_reason() {
        let Err(e) = model_of("external") else {
            panic!("`external` is not recomputable here, it must be REFUSED");
        };
        assert!(
            !e.contains("unknown"),
            "a KNOWN model whose factory is missing must never be called \"unknown\": {e}"
        );
        assert!(
            e.contains("ExternalFactory"),
            "the reason must name the FACTORY, not the flag: {e}"
        );
        assert!(
            e.contains("bench/targets"),
            "the refusal must name the PATH where the seat is claimed: {e}"
        );
        assert!(
            e.contains("bench/claims-external.tsv"),
            "the refusal must name the door where the seat is judged: {e}"
        );
    }

    /// Without this control a single arm covering both would pass the two tests above
    /// — and the repository would be telling a contributor that THEIR learner belongs
    /// to somebody else. *Two impossibilities of different natures returning the same
    /// sentence are one impossibility, misnamed twice.*
    #[test]
    fn the_two_refusals_are_not_conflated() {
        let Err(engine) = model_of("risen-learning") else {
            panic!("`risen-learning` must be refused");
        };
        let Err(outsider) = model_of("external") else {
            panic!("`external` must be refused");
        };
        assert_ne!(
            engine, outsider,
            "the engine's refusal and the outsider seat's must differ"
        );
        assert!(
            engine.contains("D-10"),
            "only the engine's refusal invokes D-10: {engine}"
        );
        assert!(
            !outsider.contains("D-10"),
            "the third party's seat has nothing to do with D-10: {outsider}"
        );
    }

    #[test]
    fn a_well_formed_announcement_reads() {
        let a =
            read_announcement("model\tcell\tseed\tfar\nsarsa\tC1\t11\t7700\nmc\tC1\t11\t3850\n")
                .expect("two valid rows must read");
        assert_eq!(a.len(), 2);
        assert_eq!(a[0].model, "sarsa");
        assert_eq!(a[0].far, 7700);
        assert_eq!(a[1].seed, 11);
        for m in ["baseline", "sarsa", "mc", "mappo", "bc"] {
            model_of(m).unwrap_or_else(|e| panic!("{m} must be judgeable — {e}"));
        }
    }

    #[test]
    fn far_is_read_from_the_reading_and_nowhere_else() {
        let json = r#"{"model":"SARSA","cell":"Near+Clear","seed":11,"near":50,"far":7700,"far_relayed":7700}"#;
        assert_eq!(far_of(json).unwrap(), 7700);
        assert!(
            far_of(r#"{"near":50}"#).is_err(),
            "a reading with no `far` must be refused"
        );
    }
}

/// The per-arm judge above confronts one exact `far`, in seconds. This one confronts
/// a cell's VERDICT — *won by a MAJORITY of seeds* — and it is counted in **hours**:
/// 5 judgeable models × 5 cells × 5 seeds = **125 arms**, against 60 minutes for
/// `gate_c1_mappo_regime` alone.
///
/// `#[ignore]`, and its job is `workflow_dispatch`. **Never `push`.**
#[test]
#[ignore = "matrix judge: 125 arms, HOURS — workflow_dispatch only"]
fn the_announced_matrix_is_recomputed() {
    use gatherelay_harness::bench::judge::{Refusal, judge_matrix};

    println!("THE MATRIX JUDGE");
    println!("   125 arms if everything is announced. It reads the seeds and the");
    println!("      threshold at the SOURCE: no way to shrink the sample.");

    match judge_matrix("claims_matrix.tsv") {
        Err(Refusal::NothingToJudge) => {
            println!("   no announced matrix — nothing to recompute.");
        }
        Err(r) => panic!("{r}"),
        Ok(Ok(c)) => {
            println!(
                "
PASSED — {} cells agree · {} declared holes · {} arms replayed",
                c.agreements, c.holes, c.arms
            );
            if c.agreements == 0 {
                println!("   no cell announced: the matrix is all `?`.");
            }
        }
        Ok(Err(mismatches)) => {
            let detail: Vec<String> = mismatches.iter().map(|e| e.to_string()).collect();
            panic!(
                "THE JUDGE REFUSES THE MATRIX — {} cell(s) do not recompute:
    • {}

                 The announced figures do not count; only the recomputed ones do.",
                mismatches.len(),
                detail.join(
                    "
    • "
                )
            );
        }
    }
}
