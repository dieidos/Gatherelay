//! The cooperation bench — "The Relay".
//!
//! **Five cells.** Four of the cells cross two axes — reach ×
//! visibility — and the fifth, C5 (`Far+Long`), leaves that plane: it keeps
//! C4's perception and pushes the chain from 12 to 16.
//! Measures cooperation (relay) under graduated constraints.
//!
//! **Split by trade** — `cooperation.rs` had grown to 947 lines carrying seven
//! jobs at once. Each module here is one job, so a reader looking for a
//! mechanism lands on it instead of scrolling past the other six:

pub mod arms;
pub(crate) mod cells;
pub(crate) mod config;
pub(crate) mod device;
pub(crate) mod exam;
pub mod export;
pub mod judge;
pub(crate) mod matrix;
pub(crate) mod models;
pub(crate) mod profiles;
pub mod regard;
pub(crate) mod replay;
pub mod runner;
pub(crate) mod stats;
pub(crate) mod targets;
pub mod taught;
pub(crate) mod trace;

pub use cells::Cell;
pub use models::Model;

pub(crate) use cells::ALL_CELLS;
pub(crate) use config::*;
pub(crate) use models::ALL_MODELS;

use crate::bench::arms::run_model;

/// One arm's outcome: `(near, far, far_relayed)`.
pub(crate) type Score = (u32, u32, u32);

/// What the world made REACHABLE across the exam — the denominator the banked
/// counters are read against.
///
/// It travels BESIDE [`Score`] rather than inside it, so the arms that only
/// want a verdict keep destructuring three numbers. And it travels at all
/// because a banked count published without its reachable is a number nobody
/// can situate: *two perspectives, never a threshold.*
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Reach {
    /// Far fruit the world allowed, summed over the exam episodes.
    pub far: u32,
    /// Total fruit (near + far) the world allowed.
    pub total: u32,
}

/// The teaching bench needs this tool to take **the ARM**, not just the model:
/// its control n°2 — an INERT lesson, drawn from a losing episode or a shuffled
/// trace — must appear in the MCP response. Without it a third party receives
/// the demonstration and not what makes it credible: *a lesson that helps as
/// much as a sealed one proves the replay, not the selection.*
///
/// It is deferred, not forgotten. Adding the parameter today would fix the
/// shape of a distinction before knowing what it must distinguish — **a
/// parameter with a single legal value is a constant in disguise.** The arm
/// exists only once the taught learner does.
///
/// The cost of waiting is nil: an OPTIONAL field added later to a JSON response
/// breaks no existing integration. The cost of guessing now is a public surface
/// to take back.
pub fn run_arm(model: Model, cell: Cell, seed: u64) -> String {
    run_arm_with(model, cell, seed, None)
}

/// The refusal therefore lands before the first episode: the operator reads "this
/// submission does not start", never a matrix carrying one strange row.
pub fn submitted_seat_or_exit(command: &[String]) -> crate::drivers::submitted_seat::SubmittedSeat {
    match crate::drivers::submitted_seat::SubmittedSeat::spawn(
        command,
        gatherelay::envs::gatherelay::N_ACTIONS,
        gatherelay::envs::gatherelay::observation::FEATURE_DIM,
    ) {
        Ok(s) => {
            eprintln!("submission `{}` seated.", s.declared_name());
            s
        }
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    }
}

pub fn run_arm_with(
    model: Model,
    cell: Cell,
    seed: u64,
    external: Option<&crate::drivers::iql::ExternalFactory>,
) -> String {
    // This returns ONE reading as JSON — which is exactly what the parallel
    // campaign writes to disk, one arm per process (`bench/scripts/campaign.py`: *"it
    // runs `cooperation --json`, writes one file per arm, and stops"*), and what
    // `--verdict-from` later pronounces a table over. So a grid measured this way
    // publishes through here without ever calling `campaign()` or `run_campaign`.
    //
    // *A lock on the two doors one thinks of guards neither, when a third is the
    // one the protocol actually uses.* See `device::lock_to_reference_silicon`.
    device::lock_to_reference_silicon();
    let ((near, far, far_relayed), reach, reports) =
        arms::run_model_reported_with(model, cell, seed, external);
    let win = is_a_win(near, far_relayed);
    // The console has printed these two numbers since Regime II step 1; the
    // socket threw them away. A third party therefore received a `far` with no
    // denominator — and `far = 3850` means nothing until one knows whether the
    // world allowed 3850 or 7700. **The boolean stays the judge; the rates say
    // what it cannot**: on C1, SARSA and Monte-Carlo are both a WIN, at 100 %
    // and 50 % of what was reachable.
    format!(
        // A reading now says under which RULE OF THE WORLD it was taken, not
        // merely by which learner. A `far = 7700` is comparable to another
        // `far = 7700` only if both carry the same version — and until this field
        // existed, nothing in the object let a reader know.
        r#"{{"semantics":"{}","bench_version":"{}","build_stamp":"{}","backend":"{}","diagnostic":{},"model":"{}","cell":"{}","seed":{seed},"near":{near},"far":{far},"far_relayed":{far_relayed},"win":{win},"reach_far":{},"reach_total":{},"regard":{},"reports":[{}]}}"#,
        gatherelay::SEMANTICS,
        BENCH_VERSION,
        //   build_stamp   the SOURCE state — commit plus a fingerprint of the
        //                 uncommitted diff (`067e33e-dirty:3c9b2e7a…`)
        //   binary_sha    the ARTEFACT — the bytes that actually ran
        //
        // Two builds of one source can differ; one build cannot come from two
        // sources. *The pair is what closes the gap; either alone leaves a half
        // of it open.*
        env!("GATHER_GIT_HASH"),
        crate::bench::device::last_backend(),
        crate::bench::device::diagnosing_silicon(),
        model.short(),
        cell.name(),
        reach.far,
        reach.total,
        protocol_json(),
        reports.join(","),
    )
}

/// So a third party can read what a campaign IS before spending an hour on one.
/// *A published number always carries the Regard that produced it*, and this
/// makes the Regard readable ahead of the number.
pub fn protocol_json() -> String {
    let c = BenchConfig::campaign();
    let v = BenchConfig::viz();
    format!(
        r#"{{"campaign":{{"seeds":{:?},"exam":{},"majority":{},"purpose":"{}"}},"viz":{{"seeds":{:?},"purpose":"{}"}},"keying":{{"taught_levels":{},"measured":false,"note":"{}"}}}}"#,
        c.seeds,
        c.exam,
        c.majority(),
        c.purpose,
        v.seeds,
        v.purpose,
        taught::DEFAULT_LEVELS,
        "keying grain of the taught arms — NEVER measured; re-running at another level yields other figures",
    )
}

// ── Main entry point ───────────────────────────────────────────────────────
/// *A win exploits BOTH sources: the near refuge AND the relayed far bounty.* Same rule for
/// every model, which is the whole reason the matrix can be read across a row.
fn is_a_win(near: u32, far_relayed: u32) -> bool {
    gatherelay::play::verdict(near, far_relayed)
}

/// Run a single model × cell × seed combination and print the result.
pub fn run_single(model: Model, cell: Cell, seed: u64, trace: bool, record_replay: bool) {
    eprintln!("\n[COOPERATION — single run]");

    eprintln!("  model={} ({})", model.short(), model.name());

    eprintln!(
        "  cell={} (preset={:?}, scenario={:?})",
        cell.name(),
        cell.preset(),
        cell.scenario()
    );

    eprintln!("  seed={}", seed);

    let config = cell.config();

    eprintln!(
        "  config: far_tree={:?}, radius_vision={}, max_steps={}, width={}, height={}",
        config.far_tree, config.radius_vision, config.max_steps, config.width, config.height
    );

    eprintln!();

    let ((n, f, fr), reach) = run_model(model, cell, seed, record_replay, trace);

    // Dual criterion (the model's author): a win exploits BOTH sources — the
    // near refuge AND the relayed far bounty. Same rule for every model.
    let win = is_a_win(n, fr);

    eprintln!();

    eprintln!(
        "  RESULT: near={} far={} (REL {}) {}",
        n,
        f,
        fr,
        if win { "W" } else { "." }
    );

    if reach.far == 0 {
        // A null denominator is not 0 %: it is "the world made nothing
        // reachable". Writing it as a percentage would invent a failure where
        // there was no trial.
        eprintln!("  ECONOMY: — / — (the world made no far reachable)");
    } else {
        eprintln!(
            "  ECONOMY: {:.1} % of the reachable ({f}/{}) — the rate does not judge",
            100.0 * f as f64 / reach.far as f64,
            reach.far
        );
    }
}

/// Run a single model on EVERY cell × all seeds, with replays on seed 11.
pub fn run_model_all_cells(model: Model, trace: bool, replay: bool) {
    eprintln!("\n[COOPERATION — {}]", model.name());

    // The Regard is printed before any number, never after.
    let cfg = BenchConfig::viz();
    cfg.announce();

    eprintln!();

    let cells: Vec<Cell> = viz_cells();

    let mut wins = vec![0usize; cells.len()];
    let mut banked = vec![0u64; cells.len()];
    let mut reachable = vec![0u64; cells.len()];

    for &seed in cfg.seeds.iter() {
        let record = replay && seed == cfg.filmed_seed();

        eprintln!("-- Seed {seed} --");

        for (ci, &cell) in cells.iter().enumerate() {
            let ((n, f, fr), reach) = run_model(model, cell, seed, record, trace);

            // Dual criterion: near > 0 AND far relayed > 0 (same for all).
            let win = is_a_win(n, fr);

            if win {
                wins[ci] += 1;
            }

            // I had first wired it into the ONLY full campaign: five models ×
            // five cells × five seeds, hours of it. That is exactly the bench
            // rule 17 forbids — *"never a bench of several hours; the unit is
            // THE ARM"*. So what had been added was an instrument readable only at
            // the price of a forbidden measurement.
            banked[ci] += u64::from(f);
            reachable[ci] += u64::from(reach.far);

            eprintln!(
                "  {:>16} x {:<16} near {:>3} far {:>3} (REL {:>3}) {}",
                model.short(),
                cell.name(),
                n,
                f,
                fr,
                if win { "W" } else { "." },
            );
        }

        eprintln!();
    }

    let n = cfg.seeds.len();

    eprintln!("═══════════════════════════════════════════════════════════════");

    eprintln!("  RESULT ({} across {} seeds):", model.name(), n);

    eprintln!();

    // Nothing here is written by hand any more: the header, the rule and the
    // row all come from the cells array, so adding a sixth cell changes this
    // output by changing nothing in it. *The place a table is DECLARED is the
    // only place its width should be stated.*
    let header: String = cells
        .iter()
        .enumerate()
        .map(|(ci, c)| format!(" {:>14} │", format!("C{} {}", ci + 1, c.name())))
        .collect();
    eprintln!("  {:>20} │{header} total", "");

    let rule: String = cells.iter().map(|_| "────────────────┼").collect();
    eprintln!("  ─────────────────────┼{rule}─────");

    let total: usize = wins.iter().filter(|&&w| w > 0).count();
    let row: String = wins
        .iter()
        .map(|w| format!(" {:>14} │", format!("{w}/{n}")))
        .collect();
    eprintln!("  {:>20} │{row}  {}/{}", model.name(), total, cells.len());

    // The closing rule was the ONE segment of this table still typed out, and it
    // showed: four segments under five columns, visibly short. A defect too
    // small to matter and too visible to keep — which is exactly how the rest
    // of this table started.
    let close: String = cells.iter().map(|_| "────────────────┴").collect();
    eprintln!("  ─────────────────────┴{close}─────");

    eprintln!();

    let eco: String = (0..cells.len())
        .map(|ci| {
            let (b, r) = (banked[ci], reachable[ci]);
            // A null denominator is not 0 %: it is "the world made nothing
            // reachable". Writing it as a percentage would invent a failure
            // where there was no trial.
            let cell = if r == 0 {
                "— / —".to_string()
            } else {
                format!("{:.1}% {b}/{r}", 100.0 * b as f64 / r as f64)
            };
            format!(" {cell:>14} │")
        })
        .collect();
    eprintln!("  {:>20} │{eco}", "economy");

    eprintln!();

    if replay {
        eprintln!(
            "  Replays saved in {}/ (seed 11)",
            replay::replay_dir().display()
        );

        eprintln!("  Visualize: cargo viz");
    }

    eprintln!();
}

pub fn run(trace: bool) {
    run_viz(trace);
}

/// The viz feeder — filtered models and cells, records replays for seed 11.
///
/// Filters BC & External (visual noise: BC without inspection value, External
/// without a factory) and C5 (the player doesn't recognize `composition` as a
/// skin — see `replay_player.html`). The published campaign stays unfiltered.
///
/// `run_viz` and `run_with_seeds` each carried these lines verbatim. They are what a
/// reader takes as the definition of the run: how many demonstrations, how many
/// episodes, which epsilon, and what counts as a win. *Two copies of the criteria is
/// two chances for a run to be judged by a rule it did not use* — and the banner just
/// above already announced "4 models x 4 cells" while running five of each, which is
/// exactly that failure at a smaller scale.
fn print_budgets_and_criteria(trace: bool) {
    eprintln!(
        "  Budgets: tabular {}(Small)/300(Full,Long) demos + {} ep (100 on C4/C5, eps={}), BC uses the same demos without practice, dedicated Risen Learning branch only {}(C1)/50(C2)/{}(Gen) demos + 0(Classic)/{}(Gen) ep (eps={}), MAPPO {} demos BC + {}(Classic)/{}(Gen) ep PPO",
        TABULAR_DEMOS,
        TABULAR_EPISODES,
        TABULAR_EPS,
        RISEN_LEARNING_DEMOS,
        RISEN_LEARNING_DEMOS_GEN,
        risen_learning_episodes_gen(),
        RISEN_LEARNING_EPS,
        MAPPO_DEMOS,
        MAPPO_PPO_CLASSIC,
        MAPPO_PPO_GEN
    );

    eprintln!(
        "Trial: near > 0 AND far_relayed > 0 across the exam. D1 cell: at least 3 of 5 seeds."
    );

    if trace {
        eprintln!("  TRACE: ASCII grid for first greedy exam episode");
    }

    eprintln!();
}

/// `run_viz` and `run_with_seeds` each carried these lines verbatim. They are not
/// decoration: they say what C2 varies that C1 does not, and why C4 is a CONJUNCTION and
/// not a fifth variation. *A reader takes this list as the definition of the axis the
/// figures below are spread along* — and two copies of a definition is two definitions.
fn print_the_cells() {
    eprintln!();
    eprintln!("  Cells:");
    eprintln!("    C1 small+classic        — One morning · Marked trails");
    eprintln!("                              the floor: does one learn from a demonstration?");
    eprintln!("    C2 full+classic         — The great expedition · Marked trails");
    eprintln!("                              VARIANCE: long deterministic chain —");
    eprintln!("                              TD bounds its own and passes, Monte-Carlo drops off.");
    eprintln!("    C3 small+generalization — One morning · Thick fog");
    eprintln!("                              REPRESENTATION: sceneries drawn at random —");
    eprintln!("                              wide credit exploits relative states,");
    eprintln!("                              one-step credit never does.");
    eprintln!("    C4 full+generalization  — The great expedition · Thick fog");
    eprintln!("                              the CONJUNCTION: reach AND generalisation.");
    eprintln!();
}

/// The models the viz profile runs WITHOUT a factory: the five natives.
///
/// BC is filtered by name, on purpose: it runs natively but is visual noise in a
/// gallery (a cloned tutor, nothing to inspect). The published campaign keeps it.
pub(crate) fn viz_models() -> Vec<Model> {
    ALL_MODELS
        .iter()
        .copied()
        .filter(|m| m.has_an_occupant())
        .filter(|m| !matches!(m, Model::Bc | Model::SarsaLambda))
        .collect()
}

/// The cells the viz profile runs: C1–C4. C5 is filtered because the player
/// recognises neither `composition` as a skin nor `custom` as a preset (see
/// `replay_player.html`); re-integration when the player catches up. Not an
/// abandonment: the campaign, the judge, the gate tests and `--cell C5` continue.
pub(crate) fn viz_cells() -> Vec<Cell> {
    ALL_CELLS
        .iter()
        .copied()
        .filter(|c| !matches!(c, Cell::C5Composition))
        .collect()
}

fn run_viz(trace: bool) {
    let cfg = BenchConfig::viz();
    let models: Vec<Model> = viz_models();
    let cells: Vec<Cell> = viz_cells();

    eprintln!("\n[COOPERATION — LA RELEVE 2x2]");

    eprintln!(
        "{} models x {} cells, {} seeds, greedy exam x{}",
        models.len(),
        cells.len(),
        cfg.seeds.len(),
        exam_episodes()
    );

    print_budgets_and_criteria(trace);

    eprintln!("  CUEILLEURS:");

    for m in &models {
        eprintln!("    {:<6} — {:<20} — {}", m.short(), m.name(), m.tagline());
    }

    print_the_cells();

    let mut wins = vec![vec![0usize; cells.len()]; models.len()];
    let mut banked = vec![vec![0u64; cells.len()]; models.len()];
    let mut reachable = vec![vec![0u64; cells.len()]; models.len()];

    for &seed in cfg.seeds.iter() {
        let record = cfg.record_replays && seed == cfg.filmed_seed();

        eprintln!("-- Seed {seed} --");

        for (mi, &model) in models.iter().enumerate() {
            for (ci, &cell) in cells.iter().enumerate() {
                let ((n, f, fr), reach) = run_model(model, cell, seed, record, trace);

                let win = is_a_win(n, fr);

                if win {
                    wins[mi][ci] += 1;
                }

                banked[mi][ci] += u64::from(f);
                reachable[mi][ci] += u64::from(reach.far);

                eprintln!(
                    "  {:>20} ({:>5}) x {:<16} near {:>3} far {:>3} (REL {:>3}) {}",
                    model.name(),
                    model.short(),
                    cell.name(),
                    n,
                    f,
                    fr,
                    if win { "W" } else { "." },
                );
            }
        }

        eprintln!();
    }

    // Simple results table — not matrix::report (that stays for the campaign,
    // which feeds the pre-registered target confrontation).
    let n = cfg.seeds.len();
    eprintln!("═══════════════════════════════════════════════════════════════");
    eprintln!("  RESULT (cooperative relay across {n} seeds):");
    eprintln!();
    let header: String = cells
        .iter()
        .enumerate()
        .map(|(ci, c)| format!(" {:>14} │", format!("C{} {}", ci + 1, c.name())))
        .collect();
    eprintln!("  {:>20} │{header} total", "");
    let rule: String = cells.iter().map(|_| "────────────────┼").collect();
    eprintln!("  ─────────────────────┼{rule}─────");
    let majority = n.div_ceil(2);
    for (mi, &model) in models.iter().enumerate() {
        let total: usize = wins[mi].iter().filter(|&&w| w >= majority).count();
        let row: String = wins[mi]
            .iter()
            .map(|w| format!(" {:>14} │", format!("{w}/{n}")))
            .collect();
        eprintln!("  {:>20} │{row}  {}/{}", model.name(), total, cells.len());
    }
    let close: String = cells.iter().map(|_| "────────────────┴").collect();
    eprintln!("  ─────────────────────┴{close}─────");
    eprintln!();

    eprintln!("  ECONOMY — share of the reachable banked (the rate does not judge):");
    eprintln!();
    eprintln!("  {:>20} │{header} ", "");
    eprintln!("  ─────────────────────┼{rule}");
    for (mi, &model) in models.iter().enumerate() {
        let eco: String = (0..cells.len())
            .map(|ci| {
                let (b, r) = (banked[mi][ci], reachable[mi][ci]);
                let cell = if r == 0 {
                    "— / —".to_string()
                } else {
                    format!("{:.1}% {b}/{r}", 100.0 * b as f64 / r as f64)
                };
                format!(" {cell:>14} │")
            })
            .collect();
        eprintln!("  {:>20} │{eco}", model.name());
    }
    eprintln!("  ─────────────────────┴{close}");
    eprintln!();

    // Only MAPPO's behaviour cloning can go to the device; the tabular arms are
    // integers and HashMaps, and `METHODOLOGY` §23.8 measured why a device is
    // ~370× SLOWER on that shape. So this line describes ONE of the four rows —
    // and it is printed anyway, because a gallery whose MAPPO came from a path
    // refused for publication must say so on the way out. *An accelerator that is
    // silent about itself is indistinguishable from the reference.*
    eprintln!(
        "  Silicon: MAPPO's cloning trained on {} · the tabular arms are unaffected.",
        device::last_backend().to_uppercase()
    );
    if device::last_backend() == "gpu" {
        eprintln!(
            "  The device path is an ITERATION ACCELERATOR, refused as a source of published\n     \
             figures (BENCHMARK §②: far 21 908 → 14 054, one winning C1 seed lost). This profile\n     \
             decides nothing, which is why it may use it. `GATHER_BACKEND=cpu` forces the reference."
        );
    }
    eprintln!();

    if cfg.record_replays {
        eprintln!(
            "  Replays saved in {}/ (seed 11)",
            replay::replay_dir().display()
        );
        eprintln!("  Visualize: cargo viz");
    }
    eprintln!();
}

/// This is the function a reader should call to reproduce a published figure —
/// it needs no argument, because the protocol is not the caller's to choose.
pub fn campaign(trace: bool) {
    device::lock_to_reference_silicon();
    let cfg = BenchConfig::campaign();
    run_with_seeds(&cfg.seeds, cfg.record_replays, trace);
}

// It said: *"Invoked via `cargo test -p gatherelay-harness --test
// cooperation_challenge -- --ignored`"*. That command runs
// `cooperation_validation_5_seeds`, which calls **`campaign()`** — not this one.
// `campaign()` now owns the seeds, and `validate` had nothing left to do but
// exist.

fn run_with_seeds(seeds: &[u64], record_replays: bool, trace: bool) {
    eprintln!("\n[COOPERATION — LA RELEVE 2x2]");

    eprintln!(
        "{} models x {} cells, {} seeds, greedy exam x{}",
        ALL_MODELS.len(),
        ALL_CELLS.len(),
        seeds.len(),
        exam_episodes()
    );

    print_budgets_and_criteria(trace);

    eprintln!("  CUEILLEURS:");

    for m in ALL_MODELS {
        eprintln!("    {:<6} — {:<20} — {}", m.short(), m.name(), m.tagline());
    }

    print_the_cells();

    let mut wins = [[0usize; ALL_CELLS.len()]; ALL_MODELS.len()];
    // The numerator and denominator of the ECONOMY, summed over the seeds.
    // `u64` because a full campaign adds up tens of thousands of fruit per cell,
    // and a counter that overflows lies without saying so.
    let mut banked = [[0u64; ALL_CELLS.len()]; ALL_MODELS.len()];
    let mut reachable = [[0u64; ALL_CELLS.len()]; ALL_MODELS.len()];
    let mut banked_total = [[0u64; ALL_CELLS.len()]; ALL_MODELS.len()];
    let mut reachable_total = [[0u64; ALL_CELLS.len()]; ALL_MODELS.len()];
    let mut scores: [[Vec<(f64, f64)>; ALL_CELLS.len()]; ALL_MODELS.len()] =
        std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));

    let filmed = *seeds.first().unwrap_or(&11);
    for &seed in seeds.iter() {
        let record = record_replays && seed == filmed;

        eprintln!("-- Seed {seed} --");

        for (mi, &model) in ALL_MODELS.iter().enumerate() {
            for (ci, &cell) in ALL_CELLS.iter().enumerate() {
                let ((n, f, fr), reach) = run_model(model, cell, seed, record, trace);

                // Dual criterion: near > 0 AND far relayed > 0 (same for all).
                let win = is_a_win(n, fr);

                if win {
                    wins[mi][ci] += 1;
                }

                // It was computed here, on every arm, and DESTROYED by a `_`.
                // Route (c) — scoring against the reachable, settled "for the
                // WHOLE bench" — printed per arm and judged nothing.
                banked[mi][ci] += u64::from(f);
                reachable[mi][ci] += u64::from(reach.far);
                banked_total[mi][ci] += u64::from(n) + u64::from(f);
                reachable_total[mi][ci] += u64::from(reach.total);
                // A null denominator contributes NOTHING, never a zero: the
                // world offered no trial, and a 0 in the sample would report a
                // failure that was not attempted.
                if reach.far > 0 && reach.total > 0 {
                    scores[mi][ci].push((
                        f64::from(fr) / f64::from(reach.far),
                        (f64::from(n) + f64::from(f)) / f64::from(reach.total),
                    ));
                }

                eprintln!(
                    "  {:>20} ({:>5}) x {:<16} near {:>3} far {:>3} (REL {:>3}) {}",
                    model.name(),
                    model.short(),
                    cell.name(),
                    n,
                    f,
                    fr,
                    if win { "W" } else { "." },
                );
            }
        }

        eprintln!();
    }

    matrix::report(
        &wins,
        &banked,
        &reachable,
        &banked_total,
        &reachable_total,
        &scores,
        // The native campaign runs every arm of every occupied seat: its
        // denominator is full by construction, and empty where no factory
        // exists. That distinction already had a function.
        &matrix::native_denominator(seeds.len()),
        &models::ALL_MODELS.map(|m| m.has_an_occupant()),
        seeds,
        record_replays,
    );
}

#[cfg(test)]
mod gallery_contract;
