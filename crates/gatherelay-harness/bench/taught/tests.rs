//! The module's own tests, both blocks, moved whole.

#[cfg(test)]
mod taught_campaign_tests {
    use crate::bench::taught::*;

    /// This is the control arm of the empty seat. this case launched 150
    /// arms and returned 17 "losses"; it must now launch nothing at all.
    #[test]
    fn with_no_harvest_no_arm_runs() {
        assert_eq!(
            taught_campaign(DEFAULT_LEVELS, None, None, None),
            None,
            "an empty seat must be declared BEFORE the first arm, not after the 150th"
        );
    }

    #[test]
    fn a_slice_launches_only_its_own_cells() {
        let empty = |_c: crate::bench::Cell, _s: u64| Vec::<LessonRows>::new();
        let one = [crate::bench::cells::ALL_CELLS[0]];

        let whole =
            taught_campaign(DEFAULT_LEVELS, None, Some(&empty), None).expect("harvest wired");
        let slice =
            taught_campaign(DEFAULT_LEVELS, None, Some(&empty), Some(&one)).expect("harvest wired");

        assert_eq!(
            slice.refused * crate::bench::cells::ALL_CELLS.len(),
            whole.refused,
            "a slice of ONE cell out of {} must launch exactly that fraction of the \
             arms — otherwise the scope leaks, one way or the other",
            crate::bench::cells::ALL_CELLS.len()
        );
        assert_eq!(
            slice.measured, 0,
            "empty harvest => nothing measured, slice or not"
        );
        assert_eq!(
            slice.skipped_models, whole.skipped_models,
            "a slice changes HOW MANY cells, never HOW they are measured"
        );
    }

    #[test]
    fn an_empty_harvest_refuses_and_measures_nothing() {
        let empty = |_cell: crate::bench::Cell, _seed: u64| Vec::<LessonRows>::new();
        let tally = taught_campaign(DEFAULT_LEVELS, None, Some(&empty), None)
            .expect("a harvest was wired, empty though it was");

        assert_eq!(tally.measured, 0, "no arm could be measured");
        assert_eq!(
            tally.wins, 0,
            "no victory can come out of zero measurements"
        );
        assert!(
            tally.refused > 0,
            "a mute village must be COUNTED, or it vanishes from the report"
        );
        assert_eq!(
            tally.refused + tally.measured,
            (crate::bench::models::ALL_MODELS.len() - tally.skipped_models)
                * crate::bench::cells::ALL_CELLS.len()
                * crate::bench::config::BenchConfig::campaign().seeds.len(),
            "every arm not skipped is either measured or refused — never neither"
        );
    }
}

#[cfg(test)]
mod the_arm_and_its_report {
    use crate::bench::taught::*;

    /// Ten `Run` literals of fifteen fields each, varying by two or three. Six fields were
    /// identical in all ten (`seed`, `levels`, `trace`, `replay_order`, `record_replay`,
    /// `model`); the rest carried a clear majority. A test now shows only what it VARIES,
    /// which is what a reader of a test is looking for.
    fn base_run(episodes: usize) -> Run {
        Run {
            cell: Cell::C1NearClear,
            kind: LearnerKind::Sarsa,
            partner: None,
            seed: 11,
            assist: Assist::Lesson,
            levels: 127,
            key_control: false,
            episodes,
            epsilon: 0.3,
            trace: false,
            replay_order: ReplayOrder::default(),
            lesson_when: LessonWhen::default(),
            zero_start: false,
            record_replay: false,
            model: crate::bench::Model::Q,
        }
    }

    fn a_lesson(n: usize) -> LessonRows {
        (0..n)
            .map(|i| (vec![i as f32 * 0.01; 22], i % 4, i as f32))
            .collect()
    }

    // They differ by **one method** — `rows_replayed` — and that is the whole
    // apparatus. A DEAF ear inherits `plug.rs`'s `-> 0` default; a COUNTING one
    // overrides it. Both ACCEPT the lesson and tally it internally: the question
    // is never "did it replay?" but "does it SAY SO?".
    struct Ear {
        rows: usize,
        counts: bool,
    }

    impl gatherelay::policies::Instrumented for Ear {}

    impl gatherelay::policies::Learner for Ear {
        fn decide(&mut self, _p: gatherelay::policies::Percept<'_>, legal: &[usize]) -> usize {
            legal[0]
        }
        fn greedy(&mut self, _p: gatherelay::policies::Percept<'_>, legal: &[usize]) -> usize {
            legal[0]
        }
        fn observe(
            &mut self,
            _p: gatherelay::policies::Percept<'_>,
            _a: usize,
            _r: f32,
            _n: gatherelay::policies::Percept<'_>,
            _d: bool,
        ) {
        }
        /// The lesson is TAKEN in both cases — it is the count that varies.
        fn replay_trace(&mut self, trace: &[(Vec<f32>, usize, f32)]) {
            self.rows += trace.len();
        }
        fn rows_replayed(&self) -> usize {
            if self.counts { self.rows } else { 0 }
        }
    }

    /// The factory any third party holds out — here, the control's.
    fn ear_factory(counts: bool) -> crate::drivers::iql::ExternalFactory {
        std::sync::Arc::new(move |_seat, _seed, _village| {
            Box::new(Ear { rows: 0, counts }) as Box<dyn gatherelay::policies::Plugged>
        })
    }

    fn taught_run(kind: LearnerKind, when: LessonWhen) -> Run {
        Run {
            kind,
            epsilon: 0.05,
            lesson_when: when,
            ..base_run(10)
        }
    }

    /// And one line away from the comment that forbids it, the one on
    /// `with_optimistic_init`: *"the value comes from `q_optimistic_init()`, the
    /// SAME as the native arm — never a literal from here."*
    #[test]
    fn the_taught_arm_receives_the_tie_break_rule() {
        use gatherelay::envs::gatherelay::LocalObservation;
        use gatherelay::policies::Percept;
        use gatherelay_learners::policies::baseline::TieBreak;

        let obs = LocalObservation {
            position: 0,
            carrying: None,
            visible_trees: Vec::new(),
            visible_baskets: Vec::new(),
            visible_teammates: Vec::new(),
            visible_markers: Vec::new(),
            camp_dir: (0, 0),
            camp_dist: 0,
        };
        // `legal` exactly as the environment builds it: the four moves first,
        // the gesture after (see `available_actions`).
        let legal = [0usize, 1, 2, 3, 5];

        let pupil = |rule| {
            student(
                LearnerKind::Baseline,
                8,
                11,
                crate::bench::taught::DEFAULT_LEVELS,
                ReplayOrder::Forward,
                false,
                rule,
            )
        };
        let mut first = pupil(TieBreak::First);
        let mut hashed = pupil(TieBreak::StateHash);

        // Neither has learnt anything: every action is tied, which is exactly
        // the case the rule settles.
        let mut divergences = 0;
        for i in 0..64u32 {
            let traits = [i as f32 * 0.37, -(i as f32) * 0.11];
            let p = || Percept {
                obs: &obs,
                features: &traits,
            };
            if first.greedy(p(), &legal) != hashed.greedy(p(), &legal) {
                divergences += 1;
            }
        }
        assert!(
            divergences > 0,
            "over 64 fully tied states the two rules returned the SAME action \
             everywhere: the taught arm is not receiving `TieBreak`"
        );
    }

    /// Rows go into the student and its own counter comes back at zero. Every
    /// number the arm would then produce would be the control's, under teaching's
    /// name. The bench refuses rather than spend a measurement on it.
    #[test]
    fn a_lesson_that_does_not_land_refuses_before_measuring() {
        let lessons = vec![a_lesson(6)];
        let err = run_taught_with(
            taught_run(LearnerKind::External, LessonWhen::BeforeDemos),
            &lessons,
            &[],
            None,
            Some(&ear_factory(false)),
        )
        .expect_err("a deaf student must REFUSE to be called taught");
        assert!(
            matches!(err, Refusal::LessonDidNotLand { lessons: 1 }),
            "expected LessonDidNotLand{{lessons:1}}, got {err:?}"
        );
    }

    #[test]
    fn the_refusal_holds_on_the_after_demos_path_too() {
        let lessons = vec![a_lesson(6)];
        let err = run_taught_with(
            taught_run(LearnerKind::External, LessonWhen::AfterDemos),
            &lessons,
            &[],
            None,
            Some(&ear_factory(false)),
        )
        .expect_err("the second site must refuse just like the first");
        assert!(
            matches!(err, Refusal::LessonDidNotLand { lessons: 1 }),
            "expected LessonDidNotLand{{lessons:1}}, got {err:?}"
        );
    }

    /// The counting ear differs from the deaf one by `rows_replayed` alone. If
    /// the arm refused here too, the refusal would not measure the lesson: it
    /// would measure being external. *A guard that refuses everybody guards
    /// nothing either.*
    #[test]
    fn an_outside_learner_that_counts_is_accepted_as_taught() {
        let lessons = vec![a_lesson(6)];
        let (_, _, report) = run_taught_with(
            taught_run(LearnerKind::External, LessonWhen::BeforeDemos),
            &lessons,
            &[],
            None,
            Some(&ear_factory(true)),
        )
        .expect("a student that counts its rows must be ACCEPTED");
        assert_eq!(
            report.rows_replayed, 6,
            "the lesson's six rows had to land and be counted"
        );
    }

    /// `IqlTeam::new_mixed` builds its learners immediately: an `External`
    /// reaching it would kill the process with a message about a SEAT, which
    /// teaches the caller nothing about the ARM it asked for.
    #[test]
    fn an_external_seat_without_a_factory_refuses_cleanly() {
        let lessons = vec![a_lesson(6)];
        let err = run_taught_with(
            taught_run(LearnerKind::External, LessonWhen::BeforeDemos),
            &lessons,
            &[],
            None,
            None,
        )
        .expect_err("with no factory the external seat cannot be built");
        assert!(
            matches!(err, Refusal::NoFactoryForExternalSeat),
            "expected NoFactoryForExternalSeat, got {err:?}"
        );
    }

    /// And the guard in place — *an EMPTY archive shows nothing* — stayed GREEN:
    /// it tested one direction only. **A guard covering one direction lets the
    /// other through**, and it was the useful direction that got through.
    #[test]
    fn non_empty_lessons_reach_the_archive_table() {
        let lessons = vec![a_lesson(6), a_lesson(6)];
        let (_, _, report) = run_taught_with(
            Run {
                cell: Cell::C3NearForest,
                assist: Assist::Shown(Demonstrator::Aimer),
                epsilon: 0.05,
                ..base_run(2)
            },
            &lessons,
            &[],
            None,
            None,
        )
        .expect("the archive arm runs");
        assert!(
            report.archive_situations > 0,
            "non-empty lessons did not reach the archive's table: it carries {} \
             situations. The tutor will fall silent at every step, the arm will return \
             a figure, and that figure will be its own control's.",
            report.archive_situations
        );
    }

    /// Two requirements, and the second is the one that gets forgotten:
    /// 1. the teacher's seed differs from the exam's — otherwise it has seen the
    ///    run of worlds its student will be questioned on;
    /// 2. it lands on NO other campaign seed either — otherwise the teacher of
    ///    the `seed = 11` arm would have sealed on the exam world of the
    ///    `seed = 42` arm, and the leak would return by the back door, between
    ///    two rows of the same table.
    #[test]
    fn the_teacher_never_seals_on_a_campaign_seed() {
        let campaign = [11u64, 42, 97, 123, 777];
        for &s in &campaign {
            let t = teacher_seed(s);
            assert_ne!(
                t, s,
                "the teacher of seed {s} would seal on the world of its own exam"
            );
            assert!(
                !campaign.contains(&t),
                "the teacher of seed {s} seals on {t}, which is ANOTHER arm's exam \n                 seed — the leak returns between two rows of the same table"
            );
            assert_eq!(
                t,
                teacher_seed(s),
                "the derivation must be fixed, not drawn"
            );
        }
        // Two neighbouring seeds must not yield two neighbouring teachers: without
        // that, "another seed" would be another seed in name only.
        assert!(
            teacher_seed(11).abs_diff(teacher_seed(12)) > 1_000_000,
            "two neighbouring exam seeds yield two neighbouring teachers — the \n             derivation decorrelates nothing"
        );
    }

    /// propose NOTHING, so the arm must be indistinguishable from an arm with no
    /// tutor is interpolating or falling back — the two behaviours the ruling
    /// refuses, because they would mix two teachers under one name.
    #[test]
    fn an_empty_archive_shows_nothing_while_the_script_shows() {
        let run = |assist| {
            run_taught_with(
                Run {
                    cell: Cell::C3NearForest,
                    assist,
                    epsilon: 0.05,
                    ..base_run(2)
                },
                &[],
                &[],
                None,
                None,
            )
        };

        let (_, _, archive) = run(Assist::Shown(Demonstrator::Aimer))
            .expect("an empty archive is not a refusal: the arm runs, it shows nothing");
        assert_eq!(
            archive.shown_gestures, 0,
            "an EMPTY archive can offer no gesture — {} came out of it, so the tutor \
             is interpolating or falling back",
            archive.shown_gestures
        );

        let (_, _, scripted) =
            run(Assist::Shown(Demonstrator::Scripted)).expect("the scripted control must run");
        assert!(
            scripted.shown_gestures > 0,
            "the scripted control shows nothing either: this test would pass for the \n             wrong reason — the demonstration path is dead, not the archive"
        );
    }

    /// A taught arm with nothing to teach REFUSES — otherwise it would be its
    /// own control under another name, and the delta would be zero for a reason
    /// nobody could see.
    #[test]
    fn a_taught_arm_with_no_lesson_refuses() {
        let e = run_taught_with(
            Run {
                kind: LearnerKind::Mc,
                ..base_run(10)
            },
            &[Vec::new()],
            &[],
            None,
            None,
        )
        .expect_err("an empty lesson was accepted");
        assert!(matches!(e, Refusal::NothingToTeach), "{e}");
    }

    #[test]
    fn more_lessons_than_budget_refuses() {
        let lessons: Vec<LessonRows> = (0..6).map(|_| a_lesson(3)).collect();
        let e = run_taught_with(base_run(5), &lessons, &[], None, None)
            .expect_err("the lesson swallowed the whole budget");
        assert!(matches!(e, Refusal::BudgetExhausted { .. }), "{e}");
    }

    #[test]
    fn a_lesson_heavier_than_a_lived_life_refuses_even_when_the_count_fits() {
        let livable = 3 * Cell::C1NearClear.config().max_steps as usize;
        let lessons: Vec<LessonRows> = (0..2).map(|_| a_lesson(livable)).collect();
        let e = run_taught_with(base_run(5), &lessons, &[], None, None)
            .expect_err("the pushed table exceeds what the pupil can live");
        assert!(
            matches!(e, Refusal::LessonRowsDominate { .. }),
            "guard failed: {e}"
        );
    }

    #[test]
    fn the_campaign_that_taught_us_this_is_still_allowed_to_run() {
        let livable = Cell::C1NearClear.config().max_steps as usize;
        let lessons: Vec<LessonRows> = (0..2).map(|_| a_lesson(livable / 2)).collect();
        run_taught_with(base_run(5), &lessons, &[], None, None).expect("guard failed");
    }

    #[test]
    fn every_difference_refuses_without_a_model_and_the_lesson_does_not() {
        let lessons: Vec<LessonRows> = vec![a_lesson(3)];
        for assist in [
            Assist::Diff(Demonstrator::Scripted),
            Assist::Diff(Demonstrator::RisenLearning),
            Assist::Diff(Demonstrator::Aimer),
            Assist::DiffLesson,
        ] {
            assert!(assist.is_difference(), "this guard's scan is wrong");
            let e = run_taught_with(
                Run {
                    assist,
                    ..base_run(5)
                },
                &lessons,
                &[],
                None,
                None,
            )
            .expect_err("no Difference runs as a single arm");
            assert!(
                matches!(
                    e,
                    Refusal::NoModelWithoutTheEngine | Refusal::NoVillageToTeachFrom
                ),
                "guard failed: {} {e}",
                assist.slug()
            );
        }

        run_taught_with(base_run(5), &lessons, &[], None, None).expect("guard failed");
    }

    /// This is the case the `>=` filed with the overruns. It is admitted because
    /// it is the only one where `inherited_decisions` is exact: with no lived
    /// episode, `Taught::observe` is never called, so nothing is removed from
    /// `unearned`.
    #[test]
    fn lessons_equal_to_budget_is_remplir_not_refusal() {
        let lessons: Vec<LessonRows> = (0..5).map(|_| a_lesson(3)).collect();
        let (_, _, report) = run_taught_with(base_run(5), &lessons, &[], None, None)
            .expect("equality FILLS the budget — it does not overrun it");
        assert_eq!(
            report.episodes_lived, 0,
            "REMPLIR means zero lived episodes, or `unearned` erodes"
        );
        assert_eq!(report.lessons, 5);
        assert_eq!(
            report.regime(),
            Regime::Remplir,
            "the regime must declare itself, or `inherited_decisions` is read without \n             its meaning"
        );
    }

    /// The negative counterpart of the previous test: without it, `regime()` could
    /// return `Remplir` everywhere and both assertions would still pass.
    /// *A guard is worth only the case it refuses.*
    #[test]
    fn lessons_below_budget_is_couvrir() {
        let lessons: Vec<LessonRows> = (0..2).map(|_| a_lesson(3)).collect();
        let (_, _, report) = run_taught_with(base_run(5), &lessons, &[], None, None)
            .expect("two lessons against five episodes fit inside the budget");
        assert_eq!(report.episodes_lived, 3);
        assert_eq!(report.regime(), Regime::Couvrir);
    }

    /// The control runs, teaches nothing, and says so.
    #[test]
    fn the_control_arm_runs_and_reports_no_lesson() {
        let (_, _, report) = run_taught_with(
            Run {
                kind: LearnerKind::Baseline,
                assist: Assist::None,
                ..base_run(4)
            },
            &[a_lesson(4)],
            &[],
            None,
            None,
        )
        .expect("the control arm refused to run");
        assert_eq!(report.lessons, 0, "the control was handed a lesson");
        assert_eq!(report.rows_replayed, 0);
        assert_eq!(report.inherited_decisions, 0);
        assert_eq!(report.episodes_lived, 4, "the control lost budget");
    }

    #[test]
    fn the_taught_arm_trades_episodes_for_lessons_and_the_lesson_lands() {
        let lessons = vec![a_lesson(6), a_lesson(6)];
        let (_, _, report) = run_taught_with(
            Run {
                kind: LearnerKind::Mc,
                ..base_run(6)
            },
            &lessons,
            &[],
            None,
            None,
        )
        .expect("the taught arm refused to run");
        assert_eq!(report.lessons, 2);
        assert_eq!(report.episodes_lived, 4, "the exchange was not one for one");
        assert!(
            report.rows_replayed > 0,
            "the lesson was counted but never credited — this arm IS its control"
        );
    }

    /// The demonstrations credit the SAME table as the lesson, and there are
    /// fourteen times more of them (36,000 gestures against 2,556 rows, measured
    /// on C1). Posed before them, the lesson is written and then washed away; the
    /// student composes on what is left of it.
    ///
    /// ```text
    /// historical order (lesson BEFORE the demos)   76 inherited   far 5750
    /// lesson AFTER the demonstrations              61 inherited   far    0
    /// ```
    ///
    /// The counter was supposed to RISE; it falls. And the move destroys the only
    /// cell that ever worked. **The lesson was not being washed away by the
    /// demonstrations: it was their FOUNDATION.**
    #[test]
    fn moving_the_lesson_touches_neither_budget_nor_volume() {
        let lessons = vec![a_lesson(6), a_lesson(6)];
        let arm = |when: LessonWhen| {
            run_taught_with(
                Run {
                    kind: LearnerKind::Baseline,
                    key_control: true,
                    lesson_when: when,
                    zero_start: true,
                    ..base_run(6)
                },
                &lessons,
                &[],
                None,
                None,
            )
            .expect("the taught arm refused to run")
            .2
        };

        let avant = arm(LessonWhen::BeforeDemos);
        let apres = arm(LessonWhen::AfterDemos);

        // The budget does not move: only the ORDER changes.
        assert_eq!(avant.episodes_lived, apres.episodes_lived);
        assert_eq!(avant.lessons, apres.lessons);
        assert_eq!(
            avant.rows_replayed, apres.rows_replayed,
            "both orders must credit the SAME number of rows"
        );
    }

    #[test]
    fn d1_is_armed_on_every_call_by_default_and_only_there() {
        for d in [
            Demonstrator::Aimer,
            Demonstrator::RisenLearning,
            Demonstrator::Scripted,
        ] {
            assert!(
                call_gate_armed(Assist::Appel(d), false),
                "{d:?}: D1 must be the default"
            );
            assert!(
                !call_gate_armed(Assist::Appel(d), true),
                "{d:?}: the hatch must disarm it"
            );
        }
        for a in [
            Assist::None,
            Assist::Lesson,
            Assist::Shown(Demonstrator::Aimer),
            Assist::Diff(Demonstrator::Aimer),
            Assist::DiffLesson,
        ] {
            assert!(
                !call_gate_armed(a, false),
                "{a:?} does not call: nothing to arm"
            );
        }
    }

    /// A real call arm (C1, SARSA), default hatches. The report must carry the
    /// door's count — born closed, so at least one tranche shut — and the answers
    /// must obey it: none in the first tranche (episodes 0-1 of 14), none at all
    /// if the door stayed shut seven tranches out of seven (the pupil reaped in
    /// every one: it HAD FOUND). *A gate the arm never armed would read `None`.*
    #[test]
    fn the_call_arm_reports_its_d1_door_and_the_calls_obey_it() {
        let lessons = vec![a_lesson(6)];
        let (_, _, report) = run_taught_with(
            Run {
                assist: Assist::Appel(Demonstrator::Aimer),
                ..base_run(14)
            },
            &lessons,
            &[],
            None,
            None,
        )
        .expect("the call arm runs");
        let shut = report
            .call_tranches_shut
            .expect("a call arm with default hatches must arm D1");
        assert!(
            (1..=7).contains(&shut),
            "born closed, seven tranches: got {shut}"
        );
        let first_tranche: usize = report.governance.iter().take(2).map(|&(a, _)| a).sum();
        assert_eq!(
            first_tranche, 0,
            "born closed: {first_tranche} answers in the first tranche"
        );
        let (emitted, answered) = report.calls;
        if shut == 7 {
            assert_eq!(
                (emitted, answered),
                (0, 0),
                "the door never opened — the pupil reaped every tranche — yet the call spoke"
            );
        }
    }
}

#[cfg(test)]
mod the_managers_call {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::bench::taught::*;
    use crate::learners::learner::LearnerKind;
    use gatherelay::policies::{Instrumented, Learner, Percept};
    use gatherelay_learners::policies::taught::ReplayOrder;

    /// A manager that answers the first legal gesture, counts what it is asked and what
    /// it could learn from — the positive control, and the law « the master does not
    /// learn by teaching » on the arena's new door.
    struct Counter {
        asked: Arc<AtomicUsize>,
        learned: Arc<AtomicUsize>,
    }

    impl Learner for Counter {
        fn decide(&mut self, _p: Percept<'_>, legal: &[usize]) -> usize {
            legal[0]
        }
        fn greedy(&mut self, _p: Percept<'_>, legal: &[usize]) -> usize {
            self.asked.fetch_add(1, Ordering::Relaxed);
            legal[0]
        }
        fn observe(&mut self, _p: Percept<'_>, _a: usize, _r: f32, _n: Percept<'_>, _d: bool) {
            self.learned.fetch_add(1, Ordering::Relaxed);
        }
        fn end_episode(&mut self) {
            self.learned.fetch_add(1, Ordering::Relaxed);
        }
    }
    impl Instrumented for Counter {}

    fn run(seed: u64) -> Run {
        Run {
            cell: Cell::C2FarClear,
            kind: LearnerKind::Sarsa,
            partner: None,
            seed,
            assist: Assist::Manager,
            levels: 127,
            key_control: true,
            episodes: 2,
            epsilon: 0.3,
            trace: false,
            replay_order: ReplayOrder::default(),
            lesson_when: LessonWhen::default(),
            zero_start: false,
            record_replay: false,
            model: crate::bench::Model::Sarsa,
        }
    }

    #[test]
    fn the_word_reaches_the_channel_and_its_slug_has_a_row() {
        assert_eq!(parse_assist("call-manager"), Ok(Assist::Manager));
        assert_eq!(Assist::Manager.slug(), "call-manager");
    }

    #[test]
    fn without_a_manager_the_arm_refuses_by_name() {
        let err = run_taught_with(run(42), &[], &[], None, None).expect_err("no manager, no arm");
        assert!(
            matches!(err, Refusal::NoManagerToCall),
            "expected NoManagerToCall, got {err:?}"
        );
    }

    #[test]
    fn the_manager_is_called_and_learns_nothing_by_answering() {
        let (asked, learned) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let (a, l) = (asked.clone(), learned.clone());
        let factory: crate::drivers::iql::ExternalFactory =
            Arc::new(move |_seat, _seed, _village| {
                Box::new(Counter {
                    asked: a.clone(),
                    learned: l.clone(),
                }) as Box<dyn gatherelay::policies::Plugged>
            });
        let (_, _, report) =
            run_taught_with(run(42), &[], &[], None, Some(&factory)).expect("the arm runs");
        // the positive control first: a door nobody knocked at would make the rest vacuous
        assert!(
            asked.load(Ordering::Relaxed) > 0,
            "the manager was never called"
        );
        assert_eq!(
            report.calls.0, report.calls.1,
            "every call is answered by a manager that always answers"
        );
        assert_eq!(
            learned.load(Ordering::Relaxed),
            0,
            "the manager learned while teaching"
        );
    }

    #[test]
    fn a_duo_of_one_colour_is_the_mono_team_and_two_colours_are_named() {
        let factory: crate::drivers::iql::ExternalFactory = Arc::new(|_seat, _seed, _village| {
            Box::new(Counter {
                asked: Arc::new(AtomicUsize::new(0)),
                learned: Arc::new(AtomicUsize::new(0)),
            }) as Box<dyn gatherelay::policies::Plugged>
        });
        let go =
            |partner| run_taught_with(Run { partner, ..run(42) }, &[], &[], None, Some(&factory));
        let (mono, _, mono_report) = go(None).expect("the mono arm runs");
        let (same, _, same_report) =
            go(Some(LearnerKind::Sarsa)).expect("the same-colour duo runs");
        assert_eq!(mono, same, "a partner of the same colour changed the score");
        assert_eq!(mono_report.calls, same_report.calls);
        assert_eq!(mono_report.team, vec![LearnerKind::Sarsa; 2]);
        assert!(
            !mono_report.line().contains("duo "),
            "a mono team is not announced as a duo"
        );
        let (_, _, duo) = go(Some(LearnerKind::Baseline)).expect("the two-colour duo runs");
        assert_eq!(duo.team, vec![LearnerKind::Sarsa, LearnerKind::Baseline]);
        assert!(duo.line().contains("duo sarsa+baseline"), "{}", duo.line());
        let err = go(Some(LearnerKind::External)).expect_err("an external partner is not a colour");
        assert!(matches!(err, Refusal::PartnerNotTabular), "{err:?}");
    }
}
