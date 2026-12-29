//! Running MANY arms and tallying them — the options a caller writes, the
//! single-run doors, and the campaign that sweeps them.

use super::*;

/// A student re-quantizing at another resolution would land in buckets the
/// lesson never wrote, and the arm would measure the mismatch.
pub const DEFAULT_LEVELS: u8 = 127;

/// The knobs a single arm takes from the command line.
#[derive(Debug, Clone, Copy)]
pub struct Opts {
    /// Training budget in episodes; the lesson eats into it one for one.
    pub episodes: usize,
    /// Quantization resolution. See [`DEFAULT_LEVELS`].
    pub levels: u8,
    /// Key the control on quantized features, like the taught arm — the
    /// pre-registered control n°4. See `Run::key_control` for why this is a
    /// switch and not simply the behaviour.
    pub key_control: bool,
    pub trace: bool,
    /// Default `Forward`: the regime every published figure was measured under.
    pub replay_order: ReplayOrder,
    /// 🆕 When the lesson is posed — see [`LessonWhen`].
    pub lesson_when: LessonWhen,
    pub zero_start: bool,
}

/// Parse an `--assist` string into an `Assist` variant.
///
/// Shared between `cooperation` and `risen-learning-bench` so the two binaries accept the
/// same vocabulary and never diverge.
pub fn parse_assist(s: &str) -> Result<Assist, String> {
    match s.to_lowercase().as_str() {
        "none" => Ok(Assist::None),
        "lesson" => Ok(Assist::Lesson),
        "shown" => Ok(Assist::Shown(Demonstrator::RisenLearning)),
        "scripted" => Ok(Assist::Shown(Demonstrator::Scripted)),
        "archive" | "aimer" => Ok(Assist::Shown(Demonstrator::Aimer)),
        "call" => Ok(Assist::Appel(Demonstrator::Aimer)),
        "call-risen-learning" => Ok(Assist::Appel(Demonstrator::RisenLearning)),
        "call-script" => Ok(Assist::Appel(Demonstrator::Scripted)),
        "diff" | "diff-aimer" => Ok(Assist::Diff(Demonstrator::Aimer)),
        "diff-risen-learning" => Ok(Assist::Diff(Demonstrator::RisenLearning)),
        "diff-lesson" => Ok(Assist::DiffLesson),
        "call-manager" => Ok(Assist::Manager),
        other => Err(format!(
            "unknown assist: {other} (none | lesson | shown | scripted | archive | call | \
             call-risen-learning | call-script | call-manager | diff | diff-risen-learning | diff-lesson)"
        )),
    }
}

/// Run ONE arm of the triptych and print what it did.
pub fn run_taught_single(
    model: crate::bench::Model,
    cell: Cell,
    seed: u64,
    assist: Assist,
    lessons: &[LessonRows],
    village: Option<&str>,
    opts: Opts,
) {
    run_taught_single_with(model, cell, seed, assist, lessons, &[], village, opts, None)
}

#[allow(clippy::too_many_arguments)]
pub fn run_taught_single_with(
    model: crate::bench::Model,
    cell: Cell,
    seed: u64,
    assist: Assist,
    lessons: &[LessonRows],
    domains: &[Domain],
    village: Option<&str>,
    opts: Opts,
    external: Option<&crate::drivers::iql::ExternalFactory>,
) {
    run_taught_single_filmed(
        model, cell, seed, assist, lessons, domains, village, opts, external, None, false,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_taught_single_filmed(
    model: crate::bench::Model,
    cell: Cell,
    seed: u64,
    assist: Assist,
    lessons: &[LessonRows],
    domains: &[Domain],
    village: Option<&str>,
    opts: Opts,
    external: Option<&crate::drivers::iql::ExternalFactory>,
    partner: Option<LearnerKind>,
    record_replay: bool,
) {
    let Opts {
        episodes,
        levels,
        key_control,
        trace,
        replay_order,
        lesson_when,
        zero_start,
    } = opts;
    let Some(kind) = model.learner_kind() else {
        eprintln!("[taught] {} has no tabular learner to teach", model.name());
        std::process::exit(1);
    };
    if matches!(kind, LearnerKind::External) {
        eprintln!(
            "[taught] Risen Learning is not a student: it is what seals the lesson.
             The triptych bears on the other four models."
        );
        std::process::exit(1);
    }

    println!(
        "
[taught — one arm of the triptych]
  model={} cell={} seed={seed}
           assist={assist:?} · {} lessons offered · {} rows in total · levels={levels}",
        model.name(),
        cell.name(),
        lessons.len(),
        lessons.iter().map(|l| l.len()).sum::<usize>(),
    );

    let run = Run {
        cell,
        kind,
        partner,
        seed,
        assist,
        levels,
        key_control,
        episodes,
        // This site read `0.3` while `arms.rs` derives `tabular_eps(TABULAR_EPS)`
        // = 0.05, and neither bench anneals (the native decay starts at its own
        // floor, so it is inert). The seat therefore ran 100 episodes at SIX
        // times the exploration against the native's 20 — thirty times the
        // random action — and `arms.rs` states the consequence in prose:
        // *more demos then RL ERODE the demonstrated policy*.
        epsilon: crate::bench::config::tabular_eps(crate::bench::config::TABULAR_EPS),
        trace,
        replay_order,
        lesson_when,
        zero_start,
        record_replay,
        model,
    };
    match run_taught_with(run, lessons, domains, village, external) {
        Ok((score, reach, report)) => {
            println!("  {}", report.line());
            // The founding note of Topimatic Geometry puts this quantity at the
            // centre: *what an extrinsic realisation LACKS in order to realise
            // the re-glued intrinsic datum*, and — decisively — *the subtractive
            // value is not a residue: it is the STEERING of the regression.*
            //
            // Here `D` is what the world allowed (`reach.far`) and `Φ(F)` is
            // what the arm banked (`score.1`). **Both were already computed and
            // printed side by side; only their difference had no name.**
            let defect = reach.far.saturating_sub(score.1);
            println!(
                "  RESULT: near={} far={} (REL {}) · far reach {}/{} · Δ={defect}",
                score.0, score.1, score.2, reach.far, reach.total
            );
            if report.assist == Assist::Lesson && report.inherited_decisions == 0 {
                println!(
                    "  NO inherited decision at the exam. This is not a breakdown: \
                     the lesson did not carry as far as the decision."
                );
            }
        }
        // A refusal is printed and EXITS NON-ZERO. Printed and ignored, a
        // refused arm would leave the campaign with a hole that reads like a
        // measured zero.
        Err(refusal) => {
            eprintln!("  arm refused: {refusal}");
            std::process::exit(2);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TaughtCampaignTally {
    /// Arms that returned a score.
    pub measured: usize,
    /// Arms that returned NOTHING — an empty harvest or a `Refusal`. *Not losses.*
    pub refused: usize,
    /// Measured arms satisfying the dual boolean (`near > 0` AND `far_relayed > 0`).
    pub wins: usize,
    /// Models skipped for want of a tabular student. *A skipped row is not a zero.*
    pub skipped_models: usize,
}

/// `bench/targets/taught_target.tsv` has been pre-registered now and has
/// **never had a measured side**. It was not a missing `load`:
/// `TargetMatrix::confront` expects `wins[model][cell]`, and the
/// taught path returned one `TaughtReport` at a time. **The debt was a campaign that
/// never ran.** This function runs it.
///
/// `Refusal` says no measurement took place — not that it returned zero. Counting them
/// together would turn a hole into a verdict, which is exactly what the target's `?` row
/// exists to make visible. They are counted **separately**, and announced **before** the
/// confrontation: *the reader must know what is missing before reading what is left.*
///
/// This campaign ran once,: **150 arms launched, 150 refused**, all for
/// the same reason — it passed `&[]`. The lesson it claims to teach, it never built.
///
/// ```text
/// harvest: Option<&dyn Fn(Cell, u64) -> Vec<LessonRows>>
///                        ^^^^  ^^^
///                        cell AND seed — never one without the other
/// ```
///
/// `None` does not launch 150 arms to watch them refuse one by one. **150 refusals read
/// as a teaching failure**; that is what happened, and the report drew 17
/// false losses from it. One refusal, named *"no harvest wired"*, says the only true
/// thing: *the question was not asked.*
pub fn taught_campaign(
    levels: u8,
    external: Option<&crate::drivers::iql::ExternalFactory>,
    harvest: Option<&dyn Fn(crate::bench::Cell, u64) -> Vec<LessonRows>>,
    slice: Option<&[crate::bench::Cell]>,
) -> Option<TaughtCampaignTally> {
    use crate::bench::cells::ALL_CELLS;
    use crate::bench::models::ALL_MODELS;

    // this campaign launched its 150 arms with no harvest and watched them
    // refuse one by one. The report confronted those holes with the target and published
    // **17 "predicted WIN, measured LOSS"** — an absent instrument read as a negative
    // result. The judge now demands its denominator, so it would stay silent; but
    // staying silent after 150 arms costs 150 arms.
    let Some(harvest) = harvest else {
        eprintln!("  TAUGHT CAMPAIGN NOT RUN — no harvest wired.");
        eprintln!();
        eprintln!("     This is NOT a teaching failure, and it is not 150 losses:");
        eprintln!("     it is a question that was not asked. No arm ran, no cell is");
        eprintln!("     measured, nothing is confronted with the target.");
        eprintln!();
        eprintln!("     What is missing is a `Fn(Cell, u64) -> Vec<LessonRows>`: something");
        eprintln!("     to draw `state -> action` rows from EACH seed's sealed village.");
        eprintln!("     The public bench cannot supply it — reading a sealed village needs");
        eprintln!("     the engine, and the bench does not depend on it (D-10). The private");
        eprintln!("     glue occupies this seat, as it already occupies `ExternalFactory`.");
        return None;
    };

    let cfg = crate::bench::config::BenchConfig::campaign();
    let cfg = &cfg;

    let mut wins = [[0usize; ALL_CELLS.len()]; ALL_MODELS.len()];
    let mut refused = [[0usize; ALL_CELLS.len()]; ALL_MODELS.len()];
    let mut measured = [[0usize; ALL_CELLS.len()]; ALL_MODELS.len()];

    cfg.announce();
    eprintln!("  TAUGHT CAMPAIGN — second voice, second target");

    // A partial campaign that does not announce itself reads as a matrix, and its
    // silence about the unmeasured cells reads as a conformity. *That is that
    // defect in another shape: no longer zeros taken for losses, but absences taken for
    // agreements.*
    if let Some(t) = slice {
        let outside: Vec<_> = ALL_CELLS
            .iter()
            .filter(|c| !t.contains(c))
            .map(|c| c.name())
            .collect();
        eprintln!(
            "  SLICE — {} cell(s) measured, {} left OUT: {}",
            t.len(),
            outside.len(),
            if outside.is_empty() {
                "none".to_string()
            } else {
                outside.join(", ")
            }
        );
        eprintln!("     The judge will stay silent on those. A silence is NOT a conformity.");
    }

    for (mi, &model) in ALL_MODELS.iter().enumerate() {
        // [`Model::learner_kind`] returns an `Option` because the triptych teaches
        // TABULAR students: the lesson arrives as `state -> action` rows credited into a
        // table. A model that has none cannot receive it.
        let Some(kind) = model.learner_kind() else {
            eprintln!(
                "  — {}: no tabular student, row not measured (this is not a zero)",
                model.slug()
            );
            continue;
        };
        for (ci, &cell) in ALL_CELLS.iter().enumerate() {
            if slice.is_some_and(|t| !t.contains(&cell)) {
                continue;
            }
            for &seed in &cfg.seeds {
                let run = Run {
                    cell,
                    kind,
                    partner: None,
                    seed,
                    assist: Assist::Lesson,
                    levels,
                    key_control: true,
                    episodes: cell.tabular_episodes(),
                    epsilon: 0.0,
                    trace: false,
                    replay_order: ReplayOrder::default(),
                    lesson_when: LessonWhen::default(),
                    // `zero_start` is a CROSSING, not a campaign setting: it withdraws
                    // one term to put a free one in its place. A campaign that set it
                    // would measure two things at once — the lesson AND membership. It
                    // stays `false`, and that is a choice.
                    zero_start: false,
                    record_replay: false,
                    model,
                };
                let lessons = harvest(cell, seed);
                if lessons.iter().all(|l| l.is_empty()) {
                    refused[mi][ci] += 1;
                    eprintln!(
                        "  {} × {} seed {seed}: EMPTY harvest — the village has nothing \
                         to teach (this is not a zero from the student)",
                        model.slug(),
                        cell.name()
                    );
                    continue;
                }
                match run_taught_with(run, &lessons, &[], None, external) {
                    // `Score = (near, far, far_relayed)` — the dual boolean, the SAME as
                    // the native arms'. The criterion does not change because the voice
                    // changes; it is the TARGET that changes.
                    Ok(((near, _far, far_relayed), _reach, _rep)) => {
                        measured[mi][ci] += 1;
                        if crate::bench::is_a_win(near, far_relayed) {
                            wins[mi][ci] += 1;
                        }
                    }
                    Err(refusal) => {
                        refused[mi][ci] += 1;
                        // (`measured` is NOT incremented: that is the whole point.)
                        eprintln!(
                            "  {} × {} seed {seed}: arm refused — {refusal}",
                            model.slug(),
                            cell.name()
                        );
                    }
                }
            }
        }
    }

    let total_refused: usize = refused.iter().flatten().sum();
    if total_refused > 0 {
        eprintln!(
            "  {total_refused} arms REFUSED — those cells are not measured, \
             and their zero is not a result"
        );
    }

    match crate::bench::targets::TargetMatrix::load("taught_target.tsv") {
        Some(Ok(target)) => target.confront(
            "taught_target.tsv",
            &wins,
            &measured,
            cfg.seeds.len(),
            cfg.majority(),
        ),
        Some(Err(e)) => eprintln!("  UNREADABLE TARGET (bench/targets/taught_target.tsv): {e}"),
        None => eprintln!("  bench/targets/taught_target.tsv absent — nothing to confront"),
    }

    Some(TaughtCampaignTally {
        measured: measured.iter().flatten().sum(),
        refused: total_refused,
        wins: wins.iter().flatten().sum(),
        skipped_models: ALL_MODELS
            .iter()
            .filter(|m| m.learner_kind().is_none())
            .count(),
    })
}

/// This is what `tests/judge_manager.rs` recomputes for every announced row: an
/// algorithmic manager is inscribed by a PR, and only the figures the CI redoes
/// count. Nothing is printed, nothing is filmed.
pub fn judge_manager_arm(
    model: crate::bench::Model,
    partner: Option<LearnerKind>,
    cell: Cell,
    seed: u64,
    manager: &crate::drivers::iql::ExternalFactory,
) -> Result<(crate::bench::Score, crate::bench::Score), String> {
    let kind = model
        .learner_kind()
        .filter(|k| *k != LearnerKind::External)
        .ok_or_else(|| format!("{} has no table to teach", model.name()))?;
    let arm = |assist: Assist| Run {
        cell,
        kind,
        partner,
        seed,
        assist,
        levels: DEFAULT_LEVELS,
        key_control: true,
        episodes: crate::cooperation::default_taught_episodes(cell),
        epsilon: crate::bench::config::tabular_eps(crate::bench::config::TABULAR_EPS),
        trace: false,
        replay_order: ReplayOrder::default(),
        lesson_when: LessonWhen::BeforeDemos,
        zero_start: false,
        record_replay: false,
        model,
    };
    let witness =
        run_taught_with(arm(Assist::None), &[], &[], None, None).map_err(|r| r.to_string())?;
    let managed = run_taught_with(arm(Assist::Manager), &[], &[], None, Some(manager))
        .map_err(|r| r.to_string())?;
    Ok((witness.0, managed.0))
}
