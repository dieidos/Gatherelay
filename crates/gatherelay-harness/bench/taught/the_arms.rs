//! Running ONE arm: which student is built for a kind, and the triptych pass
//! itself. The two longest bodies of the module, and the only ones that step an environment.

use super::*;

/// Build one taught student of the given species, keyed on quantized features.
pub(crate) fn student(
    kind: LearnerKind,
    n_actions: usize,
    seed: u64,
    levels: u8,
    order: ReplayOrder,
    zero_start: bool,
    tie_break: gatherelay_learners::policies::baseline::TieBreak,
) -> Box<dyn PluggedLearner> {
    let membership_key =
        !gatherelay::hatch::value("GATHER_KEY_MODE", &["appartenance", "membership"]).is_empty();
    match kind {
        // Measured the hard way: a taught arm without `with_optimistic_init`
        // returns `near=0 far=0` at EVERY grain (4,821 keys at 127 levels, 349
        // at 3), and so does its control. **Zero against zero is not a delta:
        // it is an arm that never had anything to learn from.** A control keyed
        // the same way cancels the grain confound; it cancels nothing of what
        // BOTH arms are missing.
        LearnerKind::Baseline => Box::new(
            Taught::new(
                {
                    let q = QAgent::<Key>::new(n_actions, seed).with_tie_break(tie_break);
                    if zero_start {
                        q
                    } else {
                        q.with_optimistic_init(crate::bench::config::q_optimistic_init())
                    }
                },
                levels,
            )
            .with_replay_order(order)
            .with_membership_key(membership_key),
        ),
        LearnerKind::ActorCritic => Box::new(
            Taught::new(ActorCriticAgent::<Key>::new(n_actions, seed), levels)
                .with_replay_order(order)
                .with_membership_key(membership_key),
        ),
        LearnerKind::Mc => Box::new(
            Taught::new(
                McAgent::<Key>::new(n_actions, seed).with_tie_break(tie_break),
                levels,
            )
            .with_replay_order(order)
            .with_membership_key(membership_key),
        ),
        LearnerKind::Sarsa => Box::new(
            Taught::new(
                SarsaAgent::<Key>::new(n_actions, seed).with_tie_break(tie_break),
                levels,
            )
            .with_replay_order(order)
            .with_membership_key(membership_key),
        ),
        LearnerKind::QLambda => Box::new(
            Taught::new(
                QLambdaAgent::<Key>::new(n_actions, seed, crate::bench::config::q_lambda())
                    .with_tie_break(tie_break),
                levels,
            )
            .with_replay_order(order)
            .with_membership_key(membership_key),
        ),
        LearnerKind::SarsaLambda => Box::new(
            Taught::new(
                SarsaLambdaAgent::<Key>::new(n_actions, seed, crate::bench::config::sarsa_lambda())
                    .with_tie_break(tie_break),
                levels,
            )
            .with_replay_order(order)
            .with_membership_key(membership_key),
        ),
        LearnerKind::Bc => Box::new(
            Taught::new(BcAgent::<Key>::new(n_actions), levels).with_membership_key(membership_key),
        ),
        // It is NOT wrapped: `Taught<C>` exists to impose a COMMON way of
        // crediting on the tabular species — which is what makes their four rows
        // comparable with each other. Putting the socket through it would strip
        // away what the socket came to bring.
        LearnerKind::External => unreachable!(
            "an external seat is built by `IqlTeam::with_external`, never wrapped here — \
             see `run_taught_with`, which skips the wrapper for it"
        ),
    }
}

pub(crate) fn call_gate_armed(assist: Assist, disarmed: bool) -> bool {
    matches!(assist, Assist::Appel(_) | Assist::Manager) && !disarmed
}

pub(crate) fn run_taught_with(
    run: Run,
    lessons: &[LessonRows],
    domains: &[Domain],
    village: Option<&str>,
    external: Option<&crate::drivers::iql::ExternalFactory>,
) -> Result<(Score, Reach, TaughtReport), Refusal> {
    run_taught_with_glasses(run, lessons, domains, &[], None, village, external)
}

pub(crate) fn run_taught_with_glasses(
    run: Run,
    lessons: &[LessonRows],
    domains: &[Domain],
    glasses: &[Domain],
    model: Option<&TeachingModel>,
    village: Option<&str>,
    external: Option<&crate::drivers::iql::ExternalFactory>,
) -> Result<(Score, Reach, TaughtReport), Refusal> {
    let replay_order = run.replay_order;
    let Run {
        cell,
        kind,
        partner,
        seed,
        assist,
        levels,
        key_control,
        episodes,
        epsilon,
        trace,
        replay_order: _,
        lesson_when,
        zero_start,
        record_replay,
        model: run_model,
    } = run;
    let taught = assist == Assist::Lesson;
    // `Lesson` REPLAYS the rows into the student's table; `Shown(Aimer)` turns
    // them into a TUTOR. Both need the rows; only the first credits them.
    let reads_lessons = taught
        || matches!(assist, Assist::Shown(Demonstrator::Aimer))
        || assist == Assist::Appel(Demonstrator::Aimer)
        || assist.is_difference();
    let lessons: &[LessonRows] = if reads_lessons { lessons } else { &[] };
    if taught {
        if lessons.iter().all(|l| l.is_empty()) {
            return Err(Refusal::NothingToTeach);
        }
        // This site read `>=`, which filed TWO cases under one refusal: "the
        // lesson overruns the budget" and "the lesson EQUALS it". But equality
        // is not an overrun — it is the one point where the replay FILLS the
        // budget instead of covering part of it, and the founding Note makes
        // that distinction its axis: *a distance-below-a-threshold is a COVERING
        // gesture — it can never resolve anything.*
        if lesson_when != LessonWhen::WhenStuck {
            match lessons.len().cmp(&episodes) {
                std::cmp::Ordering::Greater => {
                    return Err(Refusal::BudgetExhausted {
                        lessons: lessons.len(),
                        episodes,
                    });
                }
                std::cmp::Ordering::Equal | std::cmp::Ordering::Less => {}
            }

            let rows: usize = lessons.iter().map(|l| l.len()).sum();
            let lived = episodes.saturating_sub(lessons.len());
            let livable = lived.saturating_mul(cell.config().max_steps as usize);
            if lived > 0 && rows > livable {
                return Err(Refusal::LessonRowsDominate { rows, livable });
            }
            let share = if livable > 0 {
                100.0 * rows as f32 / livable as f32
            } else {
                0.0
            };
            eprintln!(
                "  [lesson] {} lessons · {rows} rows pushed · {lived} episodes lived                  (at most {livable} transitions) — the pushed table is {share:.0} % of                  what the pupil can live",
                lessons.len()
            );
        }
    }

    let config: GatherelayConfig = cell.config();
    let n_actions = gatherelay::envs::gatherelay::N_ACTIONS;
    let n_agents = config.n_agents;

    // The student team: all seats are the same kind.
    //
    // It is one by a different route from the other four, and the difference is
    // the substance: the tabular species receive the lesson because they are
    // WRAPPED in `Taught<C>`; the external one receives it because
    // `replay_into` holds it out, and it does what it likes with it — including
    // nothing. *That is exactly what the trait promises: teachable without
    // being compelled.*
    if partner.is_some_and(|p| p == LearnerKind::External)
        || (partner.is_some() && kind == LearnerKind::External)
    {
        return Err(Refusal::PartnerNotTabular);
    }
    let kind_of = |id: usize| {
        if id % 2 == 1 {
            partner.unwrap_or(kind)
        } else {
            kind
        }
    };
    let kinds: Vec<LearnerKind> = (0..n_agents).map(kind_of).collect();
    let mut team = if kind == LearnerKind::External {
        let Some(f) = external else {
            return Err(Refusal::NoFactoryForExternalSeat);
        };
        IqlTeam::with_external(&config, &kinds, seed, None, f.clone())
    } else {
        IqlTeam::new_mixed(&config, &kinds, seed, None)
    };
    // This was invisible on C1/C2 (Classic, layout fixed): absolute and
    // relative keys coincide when the layout never moves. On C3/C4/C5
    // (Generalization, layout randomized), the position field changes
    // every episode, and the lesson's relative keys are unreachable in
    // the absolute key space.
    if crate::bench::config::relative_keys(cell.uses_reactive_tutor()) {
        team = team.with_relative_keys();
    }
    // `run_iql` applies `with_optimistic_init(q_optimistic_init())` after
    // `new_mixed` (`arms.rs`); this path NEVER did, so Q started here at
    // `Q0 = 0` against `Q0 = 1.0` natively. Under WhenStuck with the lesson
    // skipped, the measured gap (C2/11: 2350 against 0) was A1's repair read as
    // a teaching gain. *An initialisation only the taught arm sidesteps is a
    // confound, not a lesson.*
    //
    // Under the `Taught` wrapper, `student()` makes this choice per seat
    // (`zero_start`) — the symmetry is already held there; this site covers the
    // case where the team stays NATIVE (WhenStuck, lesson skipped).
    if kinds.iter().all(|k| *k == LearnerKind::Baseline) {
        team = team.with_optimistic_init(crate::bench::config::q_optimistic_init());
    }
    let mut received = 0usize;
    for id in 0..n_agents {
        if kind == LearnerKind::External {
            continue;
        }
        if (!taught && !key_control) || lesson_when == LessonWhen::WhenStuck {
            continue;
        }
        let agent_seed = seed.wrapping_add(id as u64).wrapping_mul(0x9E37_79B9);
        // Under WhenStuck, force TWO regimes that help a stuck Q student:
        //
        // 1. Backward replay — the only replay order that propagates the
        //    terminal value across the whole trajectory in one pass
        //    (measured: Q fwd = 0, Q inv = 3850 on C1).
        //
        // 2. Zero-start (q0=0) — the only initialization that lets Q learn
        //    on cells where the far relay value is low (measured: C2 Q
        //    q0=1.0 = far 0 on all 5 seeds; C2 Q q0=0.0 = far 2150 on 3/5).
        //    With q0=1.0, Q's `max` operator prefers untried actions (Q=1.0)
        //    over demonstrated relay actions whose per-step value is below
        //    1.0 — and the longer the chain, the lower the per-step value,
        //    so the worse the corruption. Zero-start removes the floor.
        //
        // Both corrections address the SAME defect: Q's optimistic
        // initialization. Backward fixes the propagation; zero-start fixes
        // the floor. Neither alone suffices on C2 (Backward without
        // zero-start = far 0; zero-start without Backward = far 2150
        // native but no lesson benefit). Together they let the lesson land.
        //
        // The --replay-order and --zero flags are ignored under --when stuck:
        // the Regard chooses both regimes because neither Forward nor q0=1.0
        // ever helps a stuck student.
        let effective_order =
            if lesson_when == LessonWhen::WhenStuck && kind_of(id) != LearnerKind::Mc {
                ReplayOrder::Backward
            } else {
                replay_order
            };
        let effective_zero_start = if lesson_when == LessonWhen::WhenStuck {
            true
        } else {
            zero_start
        };
        let mut pupil = student(
            kind_of(id),
            n_actions,
            agent_seed,
            levels,
            effective_order,
            effective_zero_start,
            crate::bench::config::tie_break(),
        );
        // It is not a lesson: it depends neither on `taught` nor on the
        // `Assist`, and it arms ALONE. That is the condition for any gain to be
        // attributable to it — a channel that never runs without another one
        // cannot be separated from it.
        //
        // Every seat receives the SAME domains: what a domain says about a state
        // does not depend on who occupies it. (The seat is filtered upstream, by
        // the taught-seat flag, as for the other channels.)
        for d in domains {
            match d {
                Domain::Cosine { moments, floor } => pupil.receive_domain(moments, *floor),
                Domain::Presence {
                    moments,
                    spread,
                    rate,
                } => pupil.receive_domain_presence(moments, *spread, *rate),
                Domain::Couple { moments, spread } => pupil.receive_domain_couple(moments, *spread),
            }
        }
        received += pupil.domains_received();
        for g in glasses {
            if let Domain::Couple { moments, spread } = g {
                pupil.receive_regard_domain(moments, *spread);
            }
        }
        team = team.plug_learner(id, pupil);
    }

    if !domains.is_empty() && received == 0 {
        return Err(Refusal::MembershipDidNotLand {
            domains: domains.len(),
        });
    }

    let asks_the_map = matches!(
        assist,
        Assist::Appel(Demonstrator::Aimer) | Assist::Diff(Demonstrator::Aimer) | Assist::DiffLesson
    );
    let asks_the_elder = matches!(
        assist,
        Assist::Appel(Demonstrator::RisenLearning) | Assist::Diff(Demonstrator::RisenLearning)
    );
    if asks_the_map {
        let acts: Vec<Vec<usize>> = lessons
            .iter()
            .map(|rows| rows.iter().map(|(_, a, _)| *a).collect())
            .collect();
        let mut index: std::collections::HashMap<Vec<i8>, (u32, u32)> =
            std::collections::HashMap::new();
        let mut conflicts = 0usize;
        for (na, rows) in lessons.iter().enumerate() {
            for (i, (ctx, action, _)) in rows.iter().enumerate() {
                let key = gatherelay_learners::policies::taught::quantize(ctx, levels);
                match index.entry(key) {
                    std::collections::hash_map::Entry::Vacant(v) => {
                        v.insert((na as u32, i as u32));
                    }
                    std::collections::hash_map::Entry::Occupied(o) => {
                        let (a0, i0) = *o.get();
                        if acts[a0 as usize][i0 as usize] != *action {
                            conflicts += 1;
                        }
                    }
                }
            }
        }
        if index.is_empty() {
            return Err(Refusal::NothingToTeach);
        }
        // Two readings were tried and refuted the same day, each right on one
        // cell and wrong on the other:
        //   · the whole map: teaches C1/SARSA (0 → 7700, 5/5 seeds) but DESTROYS
        //     C2/SARSA, which would win alone (native 2250, assisted 0);
        //   · gestures only (`Action::Harvest` as a derived hand-over): returns
        //     C2/SARSA to its native 2250 but loses C1/SARSA (7700 → 0) —
        //     without the guided walk, the on-policy hybrid no longer forms.
        let mut per_gesture = [0usize; gatherelay::envs::gatherelay::N_ACTIONS];
        for (a, r) in index.values() {
            let g = acts[*a as usize][*r as usize];
            per_gesture[g.min(per_gesture.len() - 1)] += 1;
        }
        eprintln!(
            "  [call] teacher's map: {} distinct sealed situations · {} conflicts \
             (the FIRST pointer is kept) · {} acts · levels={levels} \
             · per gesture {per_gesture:?} (4=Harvest 5=Drop 6=PickUp)",
            index.len(),
            conflicts,
            acts.len()
        );
        for id in 0..n_agents {
            team.tutor_into(id, acts.clone(), index.clone());
        }
    }

    if asks_the_elder {
        let Some(dir) = village else {
            return Err(Refusal::NoVillageToTeachFrom);
        };
        let Some(f) = external else {
            return Err(Refusal::NoTeacherWithoutTheEngine);
        };
        let elder = std::sync::Arc::new(std::sync::Mutex::new(
            crate::bench::arms::village_teacher_with(cell, teacher_seed(seed), dir, Some(f)),
        ));
        for id in 0..n_agents {
            let h = std::sync::Arc::clone(&elder);
            team.tutor_fn_into(
                id,
                Box::new(move |feats, legal| {
                    h.lock()
                        .ok()
                        .and_then(|mut e| e.greedy_of_seat_features(0, feats, legal))
                }),
            );
        }
    }

    if assist == Assist::Manager {
        let Some(f) = external else {
            return Err(Refusal::NoManagerToCall);
        };
        let manager = std::sync::Arc::new(std::sync::Mutex::new(f(0, teacher_seed(seed), None)));
        for id in 0..n_agents {
            let h = std::sync::Arc::clone(&manager);
            team.tutor_fn_into(
                id,
                Box::new(move |feats, legal| {
                    let absent = gatherelay::envs::gatherelay::LocalObservation {
                        position: 0,
                        carrying: None,
                        visible_trees: Vec::new(),
                        visible_baskets: Vec::new(),
                        visible_teammates: Vec::new(),
                        visible_markers: Vec::new(),
                        camp_dir: (0, 0),
                        camp_dist: 0,
                    };
                    let percept = gatherelay::policies::Percept {
                        obs: &absent,
                        features: feats,
                    };
                    // An answer outside `legal` is no answer: refused, never replaced.
                    h.lock()
                        .ok()
                        .map(|mut m| m.greedy(percept, legal))
                        .filter(|a| legal.contains(a))
                }),
            );
        }
    }

    let mut env = Gatherelay::new(config.clone());
    env.reset(Some(seed));

    // ── THE LESSON — and its POSITION is a term of the experiment ───────────
    //
    // The argument written here defended "before the LIVED episodes" — *a
    // student that has already formed its habits would credit the lesson against
    // them* — and it is sound. But it was applied to a position it does not
    // defend: the lesson also fell before the DEMONSTRATIONS, which nothing ever
    // argued for. Fifty lines below, the same file writes *"the lesson replaces
    // a LIVED episode, never a demonstration"*.
    let pose_lesson = |team: &mut IqlTeam| {
        for rows in lessons {
            for id in 0..n_agents {
                team.replay_into(id, rows);
            }
        }
    };

    let mut rows_replayed = 0usize;
    // The Regard as diagnostic — declared here, populated in the WhenStuck
    // branch below, read by the budget arithmetic and the report.
    let mut regard_probe: (u64, u64) = (0, 0);
    let mut probe_stuck = false;
    let mut probe_far_total: u32 = 0;
    let mut probe_consumed_count = 0usize;
    if taught && lesson_when == LessonWhen::BeforeDemos {
        pose_lesson(&mut team);
        rows_replayed = team.rows_replayed(0);
        if rows_replayed == 0 {
            return Err(Refusal::LessonDidNotLand {
                lessons: lessons.len(),
            });
        }
    }

    // ── The demonstrations, before any lived episode ────────────────────────
    // Before, and for the same reason the lesson is: a student that has already
    // formed its habits would credit a shown gesture against them.
    //
    // Each assist and its control receive the same number of demonstrations,
    // from the same plan, through the same driver: leapfrog + `run_scripted` for
    // the Classic cells (C1, C2), `RelayTutor` + `run_imposed` for the reactive
    // ones (C3, C4, C5). Aligning bit for bit with the native arm is what makes
    // the taught bench's control and the native arm produce the SAME `far`.
    let demos = cell.tabular_demos();
    let mut shown_gestures = 0usize;
    let mut shown_silences = 0usize;
    let mut archive_situations = 0usize;
    if demos > 0 {
        // The default demonstrator is the SCRIPTED tutor — the one the native
        // arm uses. Only `Shown` replaces it, and that is its whole purpose.
        let who = match assist {
            Assist::Shown(w) => w,
            _ => Demonstrator::Scripted,
        };
        let mut elder: Option<IqlTeam> = match who {
            Demonstrator::RisenLearning => {
                let Some(dir) = village else {
                    return Err(Refusal::NoVillageToTeachFrom);
                };
                let Some(f) = external else {
                    return Err(Refusal::NoTeacherWithoutTheEngine);
                };
                Some(crate::bench::arms::village_teacher_with(
                    cell,
                    teacher_seed(seed),
                    dir,
                    Some(f),
                ))
            }
            Demonstrator::Aimer | Demonstrator::Scripted => None,
        };

        // Key: the sealed context, quantized by the student's OWN `levels`.
        // Value: the gesture that came with it. That is the ruling's
        // "verbatim" — the same situation, the same gesture, or nothing.
        let (aimer_table, aimer_conflicts) = if matches!(who, Demonstrator::Aimer) {
            let mut t: std::collections::HashMap<Vec<i8>, usize> = std::collections::HashMap::new();
            let mut conflicts = 0usize;
            for rows in lessons {
                for (ctx, action, _) in rows {
                    let key = gatherelay_learners::policies::taught::quantize(ctx, levels);
                    match t.entry(key) {
                        std::collections::hash_map::Entry::Vacant(v) => {
                            v.insert(*action);
                        }
                        std::collections::hash_map::Entry::Occupied(o) => {
                            if *o.get() != *action {
                                conflicts += 1;
                            }
                        }
                    }
                }
            }
            archive_situations = t.len();
            (t, conflicts)
        } else {
            (std::collections::HashMap::new(), 0)
        };
        if matches!(who, Demonstrator::Aimer) {
            eprintln!(
                "  [archive] {} distinct sealed situations · {} conflicts (same situation, \
                 two gestures — the FIRST is kept) · levels={levels}",
                aimer_table.len(),
                aimer_conflicts
            );
        }
        let mut gestures = [0usize; gatherelay::envs::gatherelay::N_ACTIONS];
        let (mut shown_far, mut shown_relayed, mut shown_near) = (0u32, 0u32, 0u32);
        let mut aimer_silences = 0usize;
        for _ in 0..demos {
            match &mut elder {
                Some(e) => {
                    let st = team.run_imposed(&mut env, |s| {
                        let a = e.greedy_of_legal(s.obs, s.legal);
                        gestures[a.min(gestures.len() - 1)] += 1;
                        a
                    });
                    shown_far += st.banked_far;
                    shown_relayed += st.banked_far_relayed;
                    shown_near += st.banked_near;
                }
                None if matches!(who, Demonstrator::Aimer) => {
                    let ctx =
                        gatherelay::envs::gatherelay::observation::EncodeCtx::from_config(&config);
                    let (st, silences) = team.run_imposed_maybe(&mut env, |s| {
                        // The key is taken from the HONEST view: it is the one
                        // whose features the world sealed. The omniscient
                        // `tutor_obs` is a frame the act never carried.
                        let feats =
                            gatherelay::envs::gatherelay::observation::encode_features(s.obs, &ctx);
                        let key = gatherelay_learners::policies::taught::quantize(&feats, levels);
                        match aimer_table.get(&key) {
                            Some(&a) => {
                                gestures[a.min(gestures.len() - 1)] += 1;
                                Some(a)
                            }
                            None => None,
                        }
                    });
                    aimer_silences += silences;
                    shown_far += st.banked_far;
                    shown_relayed += st.banked_far_relayed;
                    shown_near += st.banked_near;
                }
                None => {
                    if !cell.uses_reactive_tutor() {
                        // ── ALIGNED on the native arm (`run_iql`) ──
                        // The Classic cells (C1, C2) use a deterministic plan
                        // (leapfrog) + `run_scripted`. Using RelayTutor +
                        // `run_imposed` here gave SARSA different gestures AND a
                        // shifted team RNG stream (one `next_u32` per agent per
                        // tick), hence the −100 measured on C2/SARSA (2150
                        // against a native 2250). `run_scripted` draws no
                        // `next_u32` — bit-for-bit alignment with the native arm.
                        let far_x = config.far_tree.0;
                        let plan = if config.max_cycles > 0 {
                            leapfrog_plan_multi(far_x, (config.max_cycles / 2) as usize)
                        } else {
                            leapfrog_plan(far_x)
                        };
                        let st = team.run_scripted(&mut env, &plan);
                        for actions in &plan {
                            for &a in actions.values() {
                                gestures[a.min(gestures.len() - 1)] += 1;
                            }
                        }
                        shown_far += st.banked_far;
                        shown_relayed += st.banked_far_relayed;
                        shown_near += st.banked_near;
                    } else {
                        // Reactive cells (C3, C4, C5): RelayTutor +
                        // `run_imposed`, exactly as the native arm does.
                        let mut tutor = RelayTutor::for_world(config.near_value, config.far_value);
                        let st = team.run_imposed(&mut env, |s| {
                            let a = tutor.action(s.id, s.tutor_obs, s.max_fatigue);
                            gestures[a.min(gestures.len() - 1)] += 1;
                            a
                        });
                        shown_far += st.banked_far;
                        shown_relayed += st.banked_far_relayed;
                        shown_near += st.banked_near;
                    }
                }
            }
        }
        let shown: usize = gestures.iter().sum();
        shown_gestures = shown;
        shown_silences = aimer_silences;
        let peak = gestures.iter().copied().max().unwrap_or(0);
        let concentration = if shown == 0 {
            f32::NAN
        } else {
            peak as f32 / shown as f32
        };
        let porrected = elder
            .as_ref()
            .map(|e| e.porrected_rate(0))
            .filter(|(_, tot)| *tot > 0)
            .map(|(p, tot)| format!("{:.1} % ({p}/{tot})", 100.0 * p as f32 / tot as f32))
            .unwrap_or_else(|| "—".to_string());
        println!(
            "  [demonstrations] {demos} demos · {shown} gestures shown · concentration \
             {:.1}% ({peak}/{shown}) · teacher's porrected {porrected} · spread {gestures:?}",
            concentration * 100.0
        );
        println!(
            "  [what the demos DID] near={shown_near} far={shown_far} \
             (relayed {shown_relayed}) — does the teacher still relay while SHOWING?"
        );
        // *"An AI that knows how to raise its hand"* was a product claim nobody
        // had measured. Here it is a RATE: **a tutor mute 95% of the time did not
        // fail to teach, it did not teach.** Without this figure the two read
        // alike — and that is precisely the confusion the triptych exists to
        // prevent.
        if matches!(who, Demonstrator::Aimer) {
            let steps = shown + aimer_silences;
            let rate = if steps == 0 {
                f32::NAN
            } else {
                aimer_silences as f32 / steps as f32
            };
            println!(
                "  [mute archive] {aimer_silences}/{steps} steps with no sealed act ({:.1}%) — \
                 the student played ITS OWN action on those. A high rate does not say the \
                 teaching FAILED: it says it did not take place.",
                rate * 100.0
            );
        }
        if let Some(e) = &elder {
            let (ov, sampled, total) = e.capacity_overlap(0);
            if !ov.is_empty() {
                let mut sims: Vec<f32> = ov.iter().map(|&(_, _, s, _)| s).collect();
                sims.sort_by(f32::total_cmp);
                println!(
                    "  [teacher's capacities] {} pairs over {sampled}/{total} Capacities \
                     compared · resemblance min {:.3} median {:.3} max {:.3} \
                     — ≈1 means COPIES, not specialists",
                    sims.len(),
                    sims[0],
                    sims[sims.len() / 2],
                    sims[sims.len() - 1]
                );
            }
        }
    }

    // 🆕 **THE LESSON POSED AFTER THE DEMONSTRATIONS** — see [`LessonWhen`].
    // Here it is ADJACENT to the lived episodes, which is what this file's
    // doctrine calls for: *"the lesson replaces a LIVED episode"*. Nothing
    // separates it from what it replaces any more.
    if taught && lesson_when == LessonWhen::AfterDemos {
        pose_lesson(&mut team);
        rows_replayed = team.rows_replayed(0);
        if rows_replayed == 0 {
            return Err(Refusal::LessonDidNotLand {
                lessons: lessons.len(),
            });
        }
    }

    // ── The Regard as diagnostic — regard first, behavioral fallback ────────
    //
    // The diagnostic asks "after practice, can the student DO this?" — not
    // "before practice, does it already know?". A student that needs a few
    // episodes to consolidate its demonstrations is NOT stuck — it is
    // learning. Posing the lesson before training would replace the
    // student's own consolidation with the lesson, and if the lesson eats
    // the entire budget (140 lessons > 100 episodes), the student gets
    // ZERO training and scores far = 0.
    //
    // Measured on C2/SARSA: leapfrog demos alone → probe far = 0 → "stuck"
    // → lesson posed → 0 training → far = 0. With training first: leapfrog
    // demos + 20 training → probe far = 2250 → "has skill" → lesson
    // skipped → exam far = 2250 (matches native).
    //
    // The flow under WhenStuck is therefore:
    //   1. Demonstrations (aligned with native: leapfrog or RelayTutor)
    //   2. Training episodes (ALL of them — same budget as native)
    //   3. Probe (greedy, cap derived from `far_tree.0`)
    //   4. If "has skill" → skip lesson → exam (student learned on its own)
    //   5. If "stuck" → rebuild + lesson + re-run demos → exam (student
    //      needs the lesson; training is replaced by the lesson)
    if lesson_when == LessonWhen::WhenStuck {
        // ── Step 2: Training BEFORE the probe ──────────────────────────
        // The student gets the SAME training budget as the native arm.
        // The probe then asks "did you learn?" not "do you already know?".
        team.set_epsilon(epsilon);
        for _ in 0..episodes {
            let _ = team.run_episode(&mut env, false);
        }
        team.set_epsilon(0.0);

        // The cap: far_tree.0 is the horizontal distance from camp to the
        // far tree. The same geometry that derives max_fatigue (mod.rs:452)
        // derives the probe cap — a longer chain needs more episodes to
        // have a chance at far > 0.
        let cap = config.far_tree.0;

        // `run_episode` calls `env.reset(None)`, which advances `rng_state`
        // and `day`. Without restoration, the exam sees a SHIFTED RNG
        // stream — different conflict orders, different layouts under
        // Generalization — and the taught arm measures a DIFFERENT world
        // than the native arm.
        let env_rng = env.rng_checkpoint();
        let team_rng = team.rng_checkpoint();

        // The probe is GREEDY (ε=0), not ε-greedy. The diagnostic asks
        // "can the student DO this after training?" — a greedy episode
        // answers directly: if the student's current policy banks far,
        // it has skill.
        //
        // The probe does NOT consume training budget: training already
        // happened above. The probe is FREE — `probe_consumed_count` is
        // reported but not subtracted from `episodes_lived`.
        team.set_epsilon(0.0);
        let mut skip_lesson = false;

        for _ in 0..cap {
            // Measured: SARSA C2 with `greedy=false` = far 2150 (probe
            // corrupts the Q-table), with `greedy=true` = far 2250
            // (matches native). The probe must be a pure diagnostic.
            let stats = team.run_episode(&mut env, true);
            probe_consumed_count += 1;
            probe_far_total += stats.banked_far;

            // The Regard, read after EVERY episode — early stopping.
            let (governed, total) = team.porrected_rate(0);

            if total > 0 {
                if governed > 0 {
                    skip_lesson = true;
                    break;
                }
            } else if stats.banked_far > 0 {
                // No Regard (tabular), but the student banked far fruit.
                // It has skill. Skip the lesson.
                skip_lesson = true;
                break;
            }
            // No signal yet. Continue the probe.
        }

        // If the probe was exhausted without a "skip" signal, the student
        // is stuck. The lesson must be posed on a FRESH Q-table, THEN the
        // demonstrations re-run to reinforce it — this restores the
        // BeforeDemos condition (lesson → demos → lived episodes), which
        // is the only timing that helps a stuck student.
        //
        // Why the rebuild: the demonstrations already wrote Q-values that
        // conflict with the lesson (Q's `max` operator prefers untried
        // actions at Q=1.0 over the demonstrated relay values). With
        // BeforeDemos, the lesson is posed first and the demonstrations
        // REINFORCE it. With AfterDemos, the demonstrations run first and
        // CORRUPT the table — the lesson can't overcome the corruption.
        //
        // Why the re-run: the lesson alone (12,756 rows) sets Q-values for
        // the relay trajectory, but the demonstrations (36,000 rows)
        // reinforce those values by updating adjacent states. Without the
        // re-run, Q's `max` operator at adjacent states still sees Q=1.0
        // for untried actions, and Q diverges from the relay.
        //
        // Measured: Q + BeforeDemos + Backward = far 3850 (lesson + demos).
        // Q + AfterDemos + Backward (without rebuild) = far 0 (corrupted).
        // Q + rebuild + lesson (without re-run) = far 0 (no reinforcement).
        // Q + rebuild + lesson + re-run demos = far 3850 (BeforeDemos
        // condition restored).
        //
        // The re-run uses the SCRIPTED tutor (stateless) — the same one
        // the demonstrations used. For Assist::Lesson, the elder is None
        // and the demonstrations use RelayTutor, so the re-run is exact.
        if !skip_lesson {
            // 1. Rebuild the student (fresh Q-table).
            for id in 0..n_agents {
                if kind == LearnerKind::External {
                    continue;
                }
                let agent_seed = seed.wrapping_add(id as u64).wrapping_mul(0x9E37_79B9);
                let mut fresh = student(
                    kind_of(id),
                    n_actions,
                    agent_seed,
                    levels,
                    if kind_of(id) == LearnerKind::Mc {
                        ReplayOrder::Forward
                    } else {
                        ReplayOrder::Backward
                    },
                    true, // zero_start — forced under WhenStuck (see above)
                    crate::bench::config::tie_break(),
                );
                for d in domains {
                    match d {
                        Domain::Cosine { moments, floor } => fresh.receive_domain(moments, *floor),
                        Domain::Presence {
                            moments,
                            spread,
                            rate,
                        } => fresh.receive_domain_presence(moments, *spread, *rate),
                        Domain::Couple { moments, spread } => {
                            fresh.receive_domain_couple(moments, *spread)
                        }
                    }
                }
                team = team.plug_learner(id, fresh);
            }
            if taught {
                pose_lesson(&mut team);
                rows_replayed = team.rows_replayed(0);
                if rows_replayed == 0 {
                    return Err(Refusal::LessonDidNotLand {
                        lessons: lessons.len(),
                    });
                }
            }
            // 3. Re-run the demonstrations to reinforce the lesson.
            //    ALIGNED on the native arm: leapfrog + `run_scripted` for the
            //    Classic cells, RelayTutor + `run_imposed` for the reactive
            //    ones. The re-run must use the SAME method as the initial
            //    demonstrations — otherwise the Q-table receives two
            //    contradictory teachings (leapfrog, then RelayTutor).
            if !cell.uses_reactive_tutor() {
                let far_x = config.far_tree.0;
                let plan = if config.max_cycles > 0 {
                    leapfrog_plan_multi(far_x, (config.max_cycles / 2) as usize)
                } else {
                    leapfrog_plan(far_x)
                };
                for _ in 0..demos {
                    let _ = team.run_scripted(&mut env, &plan);
                }
            } else {
                for _ in 0..demos {
                    let mut tutor = RelayTutor::for_world(config.near_value, config.far_value);
                    let _ = team
                        .run_imposed(&mut env, |s| tutor.action(s.id, s.tutor_obs, s.max_fatigue));
                }
            }
        }

        // Report the diagnostic.
        regard_probe = team.porrected_rate(0);
        probe_stuck = !skip_lesson;

        // `run_episode(greedy=true)` does NOT flush (gated by
        // `!greedy || self.seal_on_exam`). SARSA's `pending` transition
        // survives the probe. Under Generalization (randomized layouts),
        // the next training episode's state won't match `pending.s_next`,
        // and SARSA's `debug_assert!(s_next == *state)` panics.
        //
        // The probe is a diagnostic, not a training episode — it must
        // leave no trace in the learners' on-policy buffers.
        team.flush_after_probe();

        env.restore_rng(env_rng);
        team.restore_rng(team_rng);
    }

    // The probe is FREE: it runs greedy (ε=0), so it teaches nothing and does
    // not consume training budget. Only the lesson (if posed) eats into the
    // budget, one for one — same as the other regimes.
    let lessons_consumed = if rows_replayed > 0 { lessons.len() } else { 0 };
    let episodes_lived = if lesson_when == LessonWhen::WhenStuck {
        0 // training already happened before the probe — both arms
    } else {
        episodes.saturating_sub(lessons_consumed)
    };
    if assist.is_difference() {
        let Some(model) = model else {
            return Err(Refusal::NoModelWithoutTheEngine);
        };
        let share = if assist == Assist::DiffLesson {
            (model.dominant_ratio.1, model.dominant_ratio.0)
        } else {
            model.dominant_ratio
        };
        let pool: Vec<(Vec<f32>, usize)> = lessons
            .iter()
            .flat_map(|rows| rows.iter().map(|(ctx, a, _)| (ctx.clone(), *a)))
            .collect();
        let ask_always = gatherelay::hatch::flag("GATHER_DIFF_ASK_ALWAYS");
        let regard = gatherelay::hatch::flag("GATHER_DIFF_REGARD");
        let dose_on_spread = !gatherelay::hatch::value("GATHER_DIFF_DOSE", &["spread"]).is_empty();
        let credit_region = gatherelay::hatch::flag("GATHER_DIFF_SPACE");
        let ask_always = ask_always || dose_on_spread;
        let mut tranches = [0u8; 7];
        for (slot, n) in tranches.iter_mut().zip(model.tranches.iter()) {
            *slot = *n;
        }
        let schedule = gatherelay::policies::DifferenceSchedule {
            total: model.total_alone,
            share,
            tranches,
            episodes: episodes_lived.max(1),
            rare: Some(gatherelay::envs::gatherelay::Action::Harvest as usize),
            // The model's SEVEN dimensions — the seven gestures of the relay
            // (`Up · Down · Left · Right · Harvest · Drop · PickUp`). `Mark` is a
            // cry, not a gesture, and stays outside the comparisons.
            n_actions: 7,
            delta_unit: f32::from(config.near_value),
            on_distress_only: !ask_always,
            pool,
            regard,
            dose_on_spread,
            credit_region,
            axis: gatherelay::policies::MarkAxis::Magnitude,
            speed: gatherelay::policies::SpeedForm::Alpha,
        };
        eprintln!(
            "  [difference] {} · share on-request:directive = {}:{} · {} comparisons over {} episodes in {} tranches · pool {} sealed situations · δ = α × {}{}{}{}{}",
            assist.slug(),
            share.0,
            share.1,
            schedule.total,
            episodes_lived,
            schedule.tranches.iter().filter(|&&n| n > 0).count() + 1,
            schedule.pool.len(),
            schedule.delta_unit,
            if ask_always {
                " · asks at EVERY decision"
            } else {
                " · asks on a blank row"
            },
            if regard {
                " · written in the REGARD (tie-break), not the row"
            } else {
                ""
            },
            if dose_on_spread {
                " · δ = α × the pupil's OWN spread on the key (a flat row is silence)"
            } else {
                ""
            },
            if credit_region {
                " · written on the SPACE: every key the pupil holds in that Capacity"
            } else {
                ""
            }
        );
        for id in 0..n_agents {
            team.difference_into(id, schedule.clone());
            if gatherelay::hatch::flag("GATHER_DIFF_GATE_OPEN") {
                team.note_reaping_into(id, false);
            }
        }
    }
    team.set_epsilon(epsilon);
    // The elder answers ONLY during training (`decide`), never at the exam
    // (`greedy`). The exam's replay can therefore show nothing of its gesture: it
    // shows the trace of it. Here we film the episodes the arm was going to live
    // anyway, and **keep the one carrying the most answers** — the same motif as
    // `record_greedy_iql`, which plays sixteen candidates and keeps the best.
    let mut best_frames: Vec<serde_json::Value> = Vec::new();
    let mut best_key = (-1i64, -1i64, -1i64);
    let mut governance: Vec<(usize, usize)> = Vec::new();
    let read_counters = |team: &IqlTeam| {
        (0..n_agents).fold((0usize, 0usize), |(a, d), id| {
            (a + team.calls(id).1, d + team.decisions(id))
        })
    };
    let mut prev_counters = read_counters(&team);
    let gap_x_gate = assist.is_difference() && !gatherelay::hatch::flag("GATHER_DIFF_NO_GAP_X");
    let ungoverned_first = gatherelay::hatch::flag("GATHER_UNGOVERNED_FIRST");
    let episode_gate = gap_x_gate && gatherelay::hatch::flag("GATHER_DIFF_EPISODE_GATE");
    let call_gate = call_gate_armed(assist, gatherelay::hatch::flag("GATHER_CALL_NO_GAP_X"));
    if call_gate {
        for id in 0..n_agents {
            team.arm_call_gate_into(id);
        }
    }
    // How many of the seven tranches the call's door held SHUT — printed beside
    // the calls, since a shut door is not counted as an emitted call. Born closed:
    // the first tranche is always shut.
    let mut call_tranches_shut = usize::from(call_gate);
    let tranche_signal = gap_x_gate || call_gate || ungoverned_first;
    let mut reaped_this_tranche = 0u32;
    let mut tranche_now = 0usize;
    for ep in 0..episodes_lived {
        let stats_far: u32;
        if record_replay {
            let mut frames = Vec::new();
            let (st, _) = team.run_episode_recorded(&mut env, &mut frames);
            stats_far = st.banked_far;
            let answers: i64 = frames
                .iter()
                .skip(1)
                .filter_map(|f| f.get("agents").and_then(|a| a.as_array()))
                .flatten()
                .filter(|a| {
                    a.get("answered").and_then(|v| v.as_bool()) == Some(true)
                        || a.get("taught").and_then(|v| v.as_bool()) == Some(true)
                })
                .count() as i64;
            // The episode's harvest, read on its last frame — the relay weighs
            // more than the plain deposit, as everywhere else on this bench.
            let banked = frames
                .last()
                .map(|f| {
                    let g = |k: &str| {
                        f.get("banked")
                            .and_then(|b| b.get(k))
                            .and_then(|v| v.as_i64())
                            .unwrap_or(0)
                    };
                    g("far_relayed") * 1_000_000 + g("far") * 1_000 + g("near")
                })
                .unwrap_or(0);
            let key = (answers.min(1), banked, answers);
            if key > best_key {
                best_key = key;
                best_frames = frames;
            }
        } else {
            let st = team.run_episode(&mut env, false);
            stats_far = st.banked_far;
        }
        if matches!(assist, Assist::Appel(_) | Assist::Manager) || assist.is_difference() {
            let now = read_counters(&team);
            governance.push((now.0 - prev_counters.0, now.1 - prev_counters.1));
            prev_counters = now;
        }
        if tranche_signal {
            reaped_this_tranche += stats_far;
            let next = ((ep + 1) * 7 / episodes_lived.max(1)).min(6);
            if next != tranche_now {
                // Under the C5 bis hatch alone (without the `gap_x` gate), the
                // signal says "a tranche has closed" and nothing more: the
                // Difference does not read a harvest into it that nobody measured.
                let reaps = (gap_x_gate || call_gate) && reaped_this_tranche > 0;
                if call_gate && reaps {
                    call_tranches_shut += 1;
                }
                for id in 0..n_agents {
                    team.note_reaping_into(id, reaps);
                }
                reaped_this_tranche = 0;
                tranche_now = next;
            }
        }
        if episode_gate {
            for id in 0..n_agents {
                team.note_reaping_episode_into(id, stats_far > 0);
            }
        }
    }
    team.set_epsilon(0.0);

    let (score, reach) = exam_iql(&mut team, &mut env, trace, &config);

    if record_replay
        && !matches!(assist, Assist::Appel(_) | Assist::Manager | Assist::Lesson)
        && !assist.is_difference()
    {
        best_frames = crate::bench::replay::record_greedy_iql(&mut team, &mut env, seed);
    }

    if record_replay && !best_frames.is_empty() {
        let strip_answered =
            !matches!(assist, Assist::Appel(_) | Assist::Manager) && !assist.is_difference();
        let strip_taught = assist != Assist::Lesson && !assist.is_difference();
        if strip_answered || strip_taught {
            for frame in best_frames.iter_mut().skip(1) {
                if let Some(agents) = frame.get_mut("agents").and_then(|v| v.as_array_mut()) {
                    for agent in agents.iter_mut() {
                        if let Some(map) = agent.as_object_mut() {
                            if strip_answered {
                                map.remove("answered");
                            }
                            if strip_taught {
                                map.remove("taught");
                            }
                        }
                    }
                }
            }
        }
        let (near, far, far_relayed) = score;
        if let Some(header) = best_frames.first_mut() {
            header["exam"] = serde_json::json!({
                "near": near, "far": far, "far_relayed": far_relayed,
                "episodes": crate::bench::exam_episodes(),
            });
        }
        let suffix = match partner {
            Some(p) if p != kind => {
                format!("{}-duo-{}", assist.slug(), format!("{p:?}").to_lowercase())
            }
            _ => assist.slug().to_string(),
        };
        crate::bench::replay::save_replay(run_model, cell, seed, &best_frames, Some(&suffix));
    }

    let report = TaughtReport {
        assist,
        team: kinds.clone(),
        lessons: lessons.len(),
        rows_replayed,
        domains_received: received,
        membership: team.membership_inside(0),
        inherited_decisions: team.inherited_decisions(0),
        consulted_decisions: team.consulted_decisions(0),
        decisions: team.decisions(0),
        episodes_lived: if lesson_when == LessonWhen::WhenStuck {
            episodes // training happened before the probe — both arms
        } else {
            episodes_lived
        },
        shown_gestures,
        shown_silences,
        archive_situations,
        regard_probe,
        probe_stuck,
        probe_far: probe_far_total,
        probe_episodes: probe_consumed_count,
        calls: (0..n_agents).fold((0, 0), |(e, r), id| {
            let (ce, cr) = team.calls(id);
            (e + ce, r + cr)
        }),
        governance,
        call_tranches_shut: call_gate.then_some(call_tranches_shut),
        difference: {
            let mut acc: Option<gatherelay::policies::DifferenceCounters> = None;
            for id in 0..n_agents {
                if let Some(c) = team.difference(id) {
                    acc = Some(match acc {
                        None => c,
                        Some(mut a) => {
                            a.asked += c.asked;
                            a.silences += c.silences;
                            a.disagreements += c.disagreements;
                            a.answered += c.answered;
                            a.poured += c.poured;
                            a.declined_quota += c.declined_quota;
                            a.declined_tranche += c.declined_tranche;
                            a.declined_reaping += c.declined_reaping;
                            a.in_region += c.in_region;
                            a.silent_flat += c.silent_flat;
                            a.rows_in_region += c.rows_in_region;
                            a.followed += c.followed;
                            a.pairs_covered = a.pairs_covered.max(c.pairs_covered);
                            for (x, y) in a.per_action_up.iter_mut().zip(c.per_action_up.iter()) {
                                *x += y;
                            }
                            for (x, y) in a.per_action_down.iter_mut().zip(c.per_action_down.iter())
                            {
                                *x += y;
                            }
                            for t in 0..7 {
                                a.per_tranche[t] += c.per_tranche[t];
                            }
                            a.sum_delta += c.sum_delta;
                            a
                        }
                    });
                }
            }
            acc
        },
    };
    Ok((score, reach, report))
}
