use super::*;

/// The player's own list of teaching markers, read out of the asset it ships.
fn taught_markers() -> Vec<String> {
    let mut path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.pop();
    path.push("gatherelay-harness/assets/replay_player.html");
    let html = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    let at = html
        .find("TAUGHT_MARKERS = [")
        .expect("the player no longer declares TAUGHT_MARKERS — the toggle's filter moved");
    let rest = &html[at + "TAUGHT_MARKERS = [".len()..];
    let end = rest.find(']').expect("unterminated TAUGHT_MARKERS list");
    rest[..end]
        .split(',')
        .map(|s| s.trim().trim_matches('\'').trim_matches('"').to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

#[test]
fn every_assist_slug_is_a_word_the_player_calls_taught() {
    use taught::{Assist, Demonstrator};
    let markers = taught_markers();
    assert!(
        markers.len() >= 3,
        "only {} marker(s) read from the player — the guard is looking at nothing",
        markers.len()
    );
    let all = [
        Assist::None,
        Assist::Lesson,
        Assist::Shown(Demonstrator::Scripted),
        Assist::Shown(Demonstrator::RisenLearning),
        Assist::Shown(Demonstrator::Aimer),
        Assist::Appel(Demonstrator::Scripted),
        Assist::Appel(Demonstrator::RisenLearning),
        Assist::Appel(Demonstrator::Aimer),
        Assist::Diff(Demonstrator::Scripted),
        Assist::Diff(Demonstrator::RisenLearning),
        Assist::Diff(Demonstrator::Aimer),
        Assist::DiffLesson,
    ];
    for assist in all {
        let slug = assist.slug();
        assert!(
            markers
                .iter()
                .any(|m| slug == m || slug.starts_with(&format!("{m}-"))),
            "`{slug}` (the file suffix of {assist:?}) matches none of the \
             player's markers {markers:?} — a replay written under that name \
             lands in the gallery and the taught toggle never shows it"
        );
    }
}

/// The shape `cargo cooperation` runs, asserted rather than announced.
/// The ignore message of `cooperation_challenge` states it in prose; this is
/// what makes the prose checkable.
#[test]
fn the_viz_profile_runs_five_natives_over_four_cells() {
    // Compared by SLUG, which is also what the file names and the player's
    // axes are written in: an assertion on the identity would pass while the
    // gallery's own names drifted.
    let models: Vec<&str> = viz_models().iter().map(|m| m.slug()).collect();
    assert_eq!(
        models,
        vec!["baseline", "sarsa", "mc", "mappo", "ac"],
        "the viz profile's models changed — update the banner, the ignore \
         message of `cooperation_challenge`, and the player's DEFAULT_AXES"
    );
    let cells: Vec<String> = viz_cells()
        .iter()
        .map(|c| format!("{}_{}", c.preset_slug(), c.scenario_slug()))
        .collect();
    assert_eq!(
        cells,
        vec![
            "small_classic",
            "full_classic",
            "small_generalization",
            "full_generalization"
        ],
        "the viz profile's cells changed. C5 is out because the player \
         recognises neither `composition` nor `custom` — if it now does, this \
         is the line that says so"
    );
    // The models that need a factory are excluded here and nowhere else:
    // `run_model` would return an empty reading for them.
    assert!(!models.contains(&Model::RisenLearning.slug()));
    assert!(!models.contains(&Model::External.slug()));
}

#[test]
fn the_gold_marks_the_frame_of_the_decision_not_the_next_one() {
    let code = code_of("../gatherelay-harness/drivers/iql.rs");
    let at = code.find("fn run_episode_inner(").expect("guard failed");
    let body = &code[at..];
    let mark = body.find("agent[\"answered\"]").expect("guard failed");
    let step = body
        .find("let bundle = env.step(&actions);")
        .expect("guard failed");
    assert!(mark < step, "guard failed");
}

#[test]
fn the_native_arm_stamps_its_exam_like_the_taught_one() {
    let code = code_of("bench/arms.rs");
    // The definition, then ONE call per arm of `arms.rs` that writes a replay:
    // `run_iql` and `run_mappo`. Three, then.
    assert_eq!(code.matches("stamp_exam(").count(), 3, "guard failed");
    assert!(
        code.contains("\"episodes\": crate::bench::exam_episodes()"),
        "guard failed"
    );
}

/// So there were **three lists that disagreed** — the campaign (five), the
/// visualisation (one), the command line (three) — **plus four literals that
/// read none of them.**
#[test]
fn the_filmed_seed_is_read_from_the_profile() {
    // *A guard that scans the tree must exclude itself, or its examples become
    // claims about the code.*
    let needle = ["seed ", "== 11"].concat();
    for file in ["bench/mod.rs", "bench/arms.rs", "bench/runner.rs"] {
        let code = code_of(file);
        assert!(
            !code.contains(&needle),
            "`{file}` compares a seed to a literal. The film would follow 11 while every figure moved. Read `BenchConfig::filmed_seed()`."
        );
    }
    // …and the profile does return 11 today, or this test would say nothing
    // about the non-regression it is meant to guarantee.
    assert_eq!(BenchConfig::campaign().filmed_seed(), 11);
    assert_eq!(BenchConfig::viz().filmed_seed(), 11);
    // Both published profiles carry the same first seed — that is what makes
    // the campaign and the film comparable.
    assert_eq!(
        BenchConfig::campaign().filmed_seed(),
        BenchConfig::viz().filmed_seed(),
        "the campaign and the visualisation no longer film the same seed: a replay would no longer show an arm of the table"
    );
}

/// *A witness that does not play exactly the same preamble as the arm is not a
/// witness: the comparison then carries two terms of difference.*
///
/// # What it cost, and what this guard would have caught
///
/// The preamble was written **twice**. `run_mappo_difference` opened with the
/// comment *"the native preamble, exactly as the witness lives it"* and then
/// built a `leapfrog` plan **unconditionally**, called `collect_scripted_stats`
/// **unconditionally**, and hard-coded `train_bc(…, 100)`. On C3/C4/C5 the
/// witness therefore warmed up on `RelayTutor`, live per tick, and the arm on a
/// frozen action sequence replayed onto **redrawn trees** — which this file's
/// own doc calls *"not a demonstration, it is noise"*. Neither
/// `GATHER_E1_CYCLES` nor `GATHER_E1_EPOCHS_PER_SAMPLE`, both declared in
/// `bench/HATCHES.md`, reached the arm at all.
///
/// **The Green's witness had already been wrong twice**; that was the third,
/// and the only one a test could have named.
#[test]
fn the_witness_and_the_arm_share_one_preamble() {
    let code = code_of("bench/arms.rs");

    assert_eq!(
        code.matches("native_demos(").count(),
        2,
        "D9 — `native_demos(` must appear TWICE: its definition and \
         the witness call (`run_mappo`). It was THREE until 2026-08-19, \
         when the taught MAPPO arm was removed — MAPPO is a model that \
         PLAYS, not one that is taught. The rule did not weaken; it lost \
         an arm. It appears {}.",
        code.matches("native_demos(").count()
    );
    assert_eq!(
        code.matches("bc_epochs_for(").count(),
        2,
        "D9 — `bc_epochs_for(` must appear TWICE (definition + the one \
         remaining call). A `train_bc(…, 100)` hard-coded in the arm is \
         exactly the defect: under `GATHER_E1_EPOCHS_PER_SAMPLE` the \
         witness moves and the arm does not."
    );

    let site = code
        .split("fn native_demos(")
        .nth(1)
        .expect("`native_demos` existe");
    assert!(
        site.contains("uses_reactive_tutor()"),
        "D9 — the one site does not consult `uses_reactive_tutor()`: it \
         would replay a frozen sequence onto redrawn trees, which this \
         file itself calls not a demonstration but noise"
    );
}

#[test]
fn the_d9_repair_does_not_move_a_classic_cell() {
    let off = super::arms::E1 {
        cycles: None,
        epochs_per_sample: false,
        trace: false,
        observable: false,
    };
    for samples in [0usize, 1, 50_000, 120_000, 240_000] {
        assert_eq!(
            super::arms::bc_epochs_for(&off, samples),
            100,
            "D9 — with the hatch off, the cloning epochs must be \
             100 whatever the corpus ({samples} samples): that is the \
             published regime, and the taught arm carried it hard-coded"
        );
    }
    let armed = super::arms::E1 {
        epochs_per_sample: true,
        ..off
    };
    assert_ne!(
        super::arms::bc_epochs_for(&armed, 50_000),
        100,
        "`GATHER_E1_EPOCHS_PER_SAMPLE` does not bite: the first test \
         would then measure nothing but a constant"
    );

    for cell in [Cell::C1NearClear, Cell::C2FarClear] {
        assert!(
            !cell.uses_reactive_tutor(),
            "{} would now take the reactive tutor: repairing D9 would \
             move a locked figure, and that was not the contract",
            cell.name()
        );
    }
}

/// The recorder writes `answered` on every gatherer of every frame — it does not
/// know who answers. The channel does: only the CALL has someone at the other
/// end. On a poured lesson, an `answered:false` everywhere would be the
/// grey-ring motif — *a distinction that reads as a result and is an artefact of
/// which recorder ran.*
#[test]
fn a_film_without_a_tutor_carries_no_answered_field() {
    // Whitespace-normalised, as below: `rustfmt` folds the Manager's longer line.
    let code = code_of("bench/taught/the_arms.rs")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    assert!(
        code.contains("let strip_answered = !matches!(assist, Assist::Appel(_) | Assist::Manager) && !assist.is_difference();")
            && code.contains("map.remove(\"answered\")"),
        "guard failed"
    );
    assert!(
        code.contains("let strip_taught = assist != Assist::Lesson && !assist.is_difference();")
            && code.contains("map.remove(\"taught\")"),
        "guard failed"
    );
}

/// The witness keeps its exam: it has nothing of the kind to show, and the film
/// of its victory is what the banner announces.
#[test]
fn the_lesson_films_its_apprenticeship_and_the_witness_its_exam() {
    // Read on whitespace-normalised code: `rustfmt` may fold or unfold the
    // condition, and a guard that fell to a line break would guard the layout.
    let code = code_of("bench/taught/the_arms.rs")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    assert!(
        code.contains(
            "if record_replay && !matches!(assist, Assist::Appel(_) | Assist::Manager | Assist::Lesson) && !assist.is_difference() {"
        ),
        "guard failed"
    );
    // And the learning film DOES read the lesson's hand when it picks its
    // episode — otherwise it keeps the first one that comes.
    assert!(
        code.contains("a.get(\"taught\").and_then(|v| v.as_bool()) == Some(true)"),
        "guard failed"
    );
}

#[test]
fn the_assisted_mappo_arm_does_not_overwrite_the_native_one() {
    assert_eq!(arms::mappo_replay_suffix(false), None);
    assert_eq!(
        arms::mappo_replay_suffix(true),
        Some("shown-risen-learning")
    );
}

/// *The same arm reported two different numbers depending on whether anyone
/// was watching.* Published figures never depended on it (the campaign records
/// nothing), which is exactly why nothing caught it.
fn code_of(relative: &str) -> String {
    let mut path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push(relative);
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
        .lines()
        .map(|l| {
            if l.trim_start().starts_with("//") {
                ""
            } else {
                l
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn the_replay_is_recorded_after_the_exam_not_before() {
    // It opened `bench/arms.rs` and nothing else, while its own title claimed to
    // cover both. The taught arm recorded BEFORE its exam the whole time — the
    // same defect the native arm had just been fixed for — and the guard stayed
    // green over it. *A guard that says "both" while reading one is worse than no
    // guard: it makes the other half unverifiable while declaring it verified.*
    for (file, pairs) in [
        (
            "bench/arms.rs",
            &[
                ("exam_iql(&mut team", "record_greedy_iql(&mut team"),
                ("exam_mappo(&mut team", "record_greedy_mappo(&mut team"),
            ][..],
        ),
        (
            "bench/taught/the_arms.rs",
            &[("exam_iql(&mut team", "save_replay(")][..],
        ),
    ] {
        let code = code_of(file);
        for (exam, recorder) in pairs {
            let e = code
                .find(exam)
                .unwrap_or_else(|| panic!("`{exam}` is gone from {file} — the arm moved"));
            let r = code
                .find(recorder)
                .unwrap_or_else(|| panic!("`{recorder}` is gone from {file} — the recorder moved"));
            assert!(
                e < r,
                "in {file}, `{recorder}` runs BEFORE `{exam}`. It plays sixteen \
                 episodes on the same environment, so the exam that follows reads a \
                 world whose die has already moved: the arm's numbers then depend on \
                 whether a replay was requested"
            );
        }
    }
}

/// It became load-bearing the moment the filmed seed stopped being fixed:
/// choosing WHICH draw to show is a demonstration choice, and a demonstration
/// choice that is not written down is a claim.
#[test]
fn a_film_carries_the_seed_it_was_drawn_from() {
    let code = code_of("bench/replay.rs");
    assert!(
        code.contains("header[\"seed\"] = serde_json::json!(seed)"),
        "the film no longer carries its seed: two draws of one arm become \
         indistinguishable, on disk and in the gallery"
    );
    let at = code
        .find("pub(crate) fn save_replay(")
        .expect("`save_replay` is gone");
    let signature = &code[at..(at + 200).min(code.len())];
    assert!(
        signature.contains("seed: u64") && !signature.contains("_seed: u64"),
        "`save_replay` is discarding its seed again: {signature}"
    );
}
