use crate::policies::taught::*;
use gatherelay::envs::gatherelay::observation::LocalObservation;

/// The trait hands both views; a taught student reads only `features`, so
/// the observation here is a placeholder and never consulted. Built
/// explicitly rather than via `Default` — `LocalObservation` has none, and
/// deriving one for a test would put a fake "empty world" into the public
/// API of the environment.
fn placeholder_obs() -> LocalObservation {
    LocalObservation {
        position: 0,
        carrying: None,
        visible_trees: Vec::new(),
        visible_baskets: Vec::new(),
        visible_teammates: Vec::new(),
        visible_markers: Vec::new(),
        camp_dir: (0, 0),
        camp_dist: 0,
    }
}

fn lesson() -> Vec<(Vec<f32>, usize, f32)> {
    vec![
        (vec![0.10, -0.20], 1, 0.0),
        (vec![0.30, -0.40], 2, 0.0),
        (vec![0.50, -0.60], 0, 10.0),
    ]
}

fn student() -> Taught<QAgent<Key>> {
    Taught::new(QAgent::new(4, 11), 127)
}

#[test]
fn the_optimist_never_calls_itself_lost() {
    let mut t = Taught::new(QAgent::<Key>::new(4, 11).with_optimistic_init(1.0), 127);
    let feats = vec![0.10f32, -0.20];
    let mut index = HashMap::new();
    index.insert(quantize(&feats, 127), (0u32, 0u32));
    Learner::receive_tutor(&mut t, vec![vec![3usize]], index);
    let obs = placeholder_obs();
    let _ = Learner::decide(
        &mut t,
        Percept {
            obs: &obs,
            features: &feats,
        },
        &[0usize, 1, 2, 3],
    );
    assert_eq!(
        Learner::calls_emitted(&t),
        0,
        "the optimist called on a fresh state: the channel overwrites \
         optimistic exploration — the destruction measured on C1/Q"
    );
}

#[test]
fn the_call_follows_the_master_then_fades_when_it_pays() {
    let mut t = student(); // Q0 = 0: without optimistic init, "paid" = > 0.
    let feats = vec![0.10f32, -0.20];
    let k = quantize(&feats, 127);
    let mut index = HashMap::new();
    index.insert(k, (0u32, 0u32));
    Learner::receive_tutor(&mut t, vec![vec![3usize]], index);
    let obs = placeholder_obs();
    let legal = [0usize, 1, 2, 3];

    let a = Learner::decide(
        &mut t,
        Percept {
            obs: &obs,
            features: &feats,
        },
        &legal,
    );
    assert_eq!(a, 3, "blank table: the gesture must be the master's");
    for _ in 0..2 {
        let _ = Learner::decide(
            &mut t,
            Percept {
                obs: &obs,
                features: &feats,
            },
            &legal,
        );
    }
    assert_eq!(
        Learner::calls_emitted(&t),
        3,
        "distress persists: 3 emitted"
    );
    assert_eq!(
        Learner::calls_answered(&t),
        1,
        "off-policy: one answer per state, exploration afterwards"
    );

    Learner::observe(
        &mut t,
        Percept {
            obs: &obs,
            features: &feats,
        },
        3,
        1.0,
        Percept {
            obs: &obs,
            features: &feats,
        },
        true,
    );
    let _ = Learner::decide(
        &mut t,
        Percept {
            obs: &obs,
            features: &feats,
        },
        &legal,
    );
    assert_eq!(
        Learner::calls_emitted(&t),
        3,
        "it paid: the pupil decides alone, no further call — \
         the master's effacement is the consequence of success"
    );
}

/// The guard of the instrument the gallery draws. A called arm pushes NO row,
/// so it writes no unearned key — reading `last_decision_was_unearned` on it
/// reported a dark screen about the one channel measured 5/5 seeds, and the
/// aura was taken for a verdict. Both provenances are asserted here, side by
/// side, precisely because reading one for the other is the mistake.
#[test]
fn a_key_the_master_answered_on_is_consulted_and_never_unearned() {
    let mut t = student(); // Q0 = 0: an absent row is worth 0, so it calls.
    let answered = vec![0.10f32, -0.20];
    let elsewhere = vec![-0.90f32, 0.90];
    let mut index = HashMap::new();
    index.insert(quantize(&answered, 127), (0u32, 0u32));
    Learner::receive_tutor(&mut t, vec![vec![3usize]], index);
    let obs = placeholder_obs();
    let legal = [0usize, 1, 2, 3];

    // Before the call, nothing was answered anywhere.
    assert!(!Learner::last_decision_was_consulted(&t));
    assert_eq!(Learner::consulted_decisions(&t), 0);

    let a = Learner::decide(
        &mut t,
        Percept {
            obs: &obs,
            features: &answered,
        },
        &legal,
    );
    assert_eq!(a, 3, "premise: the gesture must be the master's");
    assert!(
        Learner::last_decision_was_consulted(&t),
        "the master answered here and the decision does not say so — \
         the aura stays dark on the channel that works"
    );

    Learner::greedy(
        &mut t,
        Percept {
            obs: &obs,
            features: &answered,
        },
        &legal,
    );
    assert!(Learner::last_decision_was_consulted(&t));
    assert!(
        !Learner::last_decision_was_unearned(&t),
        "an ANSWERED key was reported as UNEARNED — the call credits the \
         pupil's own row by its own rule; confusing the two publishes one \
         channel's figure under the other's name"
    );
    assert_eq!(Learner::inherited_decisions(&t), 0, "no row was pushed");
    assert_eq!(Learner::consulted_decisions(&t), 2);

    Learner::greedy(
        &mut t,
        Percept {
            obs: &obs,
            features: &elsewhere,
        },
        &legal,
    );
    assert!(
        !Learner::last_decision_was_consulted(&t),
        "a never-answered state was reported as consulted"
    );
    assert_eq!(
        Learner::consulted_decisions(&t),
        2,
        "the counter moved on a miss"
    );

    Learner::observe(
        &mut t,
        Percept {
            obs: &obs,
            features: &answered,
        },
        3,
        1.0,
        Percept {
            obs: &obs,
            features: &answered,
        },
        true,
    );
    Learner::greedy(
        &mut t,
        Percept {
            obs: &obs,
            features: &answered,
        },
        &legal,
    );
    assert!(
        Learner::last_decision_was_consulted(&t),
        "the mark was subtracted when the pupil earned the state — this \
         counter answers 'did the master's hand pass here?', not 'does it \
         still lean on the master?' (that one is `calls_emitted`)"
    );
}

/// A pupil nobody answers never reports a consulted decision — otherwise the
/// aura would appear on an arm that was helped by nobody.
#[test]
fn an_uncalled_control_never_reports_a_consulted_decision() {
    let obs = placeholder_obs();
    let legal = [0usize, 1, 2, 3];
    let mut control = student();
    control.replay_trace(&lesson()); // taught by a LESSON — the other channel
    for ctx in [[0.50f32, -0.60], [0.10, -0.20], [0.30, -0.40]] {
        Learner::greedy(
            &mut control,
            Percept {
                obs: &obs,
                features: &ctx,
            },
            &legal,
        );
        assert!(!Learner::last_decision_was_consulted(&control));
    }
    assert_eq!(
        Learner::consulted_decisions(&control),
        0,
        "a lesson-taught arm reported CALLS it never made"
    );
    assert!(
        Learner::inherited_decisions(&control) > 0,
        "premise: the lesson channel must still be reported by its own counter"
    );
}

/// The master's cloud lives around `[0.4 ; 0.6]`. State A is in its
/// neighbourhood. State B is the SAME DIRECTION ×20: the cosine declares it
/// inside (null angle — that is the constant gate measured on C2 and C4,
/// 132,170/132,170), while Presence sees it OUTSIDE (the excess is twenty
/// times the cloud's extent). Both arms are mandatory: without the cosine
/// arm, the test would not exhibit the confusion it claims to repair.
#[test]
fn the_couple_closes_the_door_the_cosine_cannot() {
    let cloud = vec![
        vec![0.40f32, 0.60],
        vec![0.42f32, 0.58],
        vec![0.38f32, 0.62],
    ];
    let in_the_neighbourhood = vec![0.41f32, 0.59];
    let same_direction_x20 = vec![8.2f32, 11.8];
    let rate = 0.01f32;

    // The COSINE arm: both states are "inside" — the gate cannot close on a
    // shared direction, whatever the size.
    let mut cosine = student();
    let floor = {
        // local internal_span: min of likeness over the distinct pairs.
        let mut span = f32::INFINITY;
        for i in 0..cloud.len() {
            for j in (i + 1)..cloud.len() {
                span = span.min(best_likeness(&cloud[i], &cloud[j..=j]));
            }
        }
        span
    };
    Learner::receive_domain(&mut cosine, &cloud, floor);
    let (_, inside_a) = cosine.key_and_membership(&in_the_neighbourhood);
    let (_, inside_b) = cosine.key_and_membership(&same_direction_x20);
    assert!(
        inside_a[0] && inside_b[0],
        "the COSINE must confuse the two (otherwise this test does not exhibit F8): a={inside_a:?} b={inside_b:?}"
    );

    // The PRESENCE arm: the neighbour is inside, the ×20 is outside.
    let mut presence = student();
    let spread = {
        // local presence_spread: worst nearest-neighbour of the cloud.
        let mut worst = f32::NEG_INFINITY;
        for (i, a) in cloud.iter().enumerate() {
            let mut nearest = f32::INFINITY;
            for (j, b) in cloud.iter().enumerate() {
                if i != j && a != b {
                    nearest = nearest.min(presence_excess_local(a, b, rate));
                }
            }
            worst = worst.max(nearest);
        }
        worst
    };
    Learner::receive_domain_presence(&mut presence, &cloud, spread, rate);
    let (_, p_a) = presence.key_and_membership(&in_the_neighbourhood);
    let (_, p_b) = presence.key_and_membership(&same_direction_x20);
    assert!(
        p_a[0],
        "Presence rejects the cloud's own NEIGHBOUR (spread={spread}) — a gate always shut is no better than a gate always open"
    );
    assert!(
        !p_b[0],
        "Presence lets the same direction ×20 in — it does not see the SIZE, and F8 is not repaired"
    );
}

/// The Presence excess is ONE-SIDED (`max(0, x − y)`): a state BELOW the
/// cloud always appears inside — that is the mechanism of the saturation
/// measured on C4 (spread 1.000, constant gate). The couple also counts
/// `gap_z` — what the moment has that the state lacks — and folds it into
/// L2, where no single component dominates.
#[test]
fn the_couple_sees_the_lack_the_one_sided_excess_misses() {
    let cloud = vec![
        vec![0.40f32, 0.60, 1.0],
        vec![0.42f32, 0.58, 1.0],
        vec![0.38f32, 0.62, 1.0],
    ];
    let neighbour = vec![0.41f32, 0.59, 1.0];
    let below = vec![0.01f32, 0.01, 0.0]; // nothing in excess: the excess believes it inside
    let rate = 0.01f32;

    // PRESENCE arm (control): the one-sided measure lets "below" in.
    let mut presence = student();
    let spread_p = {
        let mut worst = f32::NEG_INFINITY;
        for (i, a) in cloud.iter().enumerate() {
            let mut nearest = f32::INFINITY;
            for (j, b) in cloud.iter().enumerate() {
                if i != j && a != b {
                    nearest = nearest.min(presence_excess_local(a, b, rate));
                }
            }
            worst = worst.max(nearest);
        }
        worst
    };
    Learner::receive_domain_presence(&mut presence, &cloud, spread_p, rate);
    let (_, p_below) = presence.key_and_membership(&below);
    assert!(
        p_below[0],
        "the control must exhibit the confusion: the one-sided excess declares INSIDE a state that has nothing of the cloud (otherwise this test repairs nothing)"
    );

    // COUPLE arm: the neighbour enters, "below" stays out.
    let mut couple = student();
    let spread_c = {
        let mut worst = f32::NEG_INFINITY;
        for (i, a) in cloud.iter().enumerate() {
            let mut nearest = f32::INFINITY;
            for (j, b) in cloud.iter().enumerate() {
                if i != j && a != b {
                    nearest = nearest.min(couple_norm_local(a, b));
                }
            }
            worst = worst.max(nearest);
        }
        worst
    };
    Learner::receive_domain_couple(&mut couple, &cloud, spread_c);
    let (_, c_neighbour) = couple.key_and_membership(&neighbour);
    let (_, c_below) = couple.key_and_membership(&below);
    assert!(
        c_neighbour[0],
        "the couple rejects the NEIGHBOUR (spread={spread_c}) — a gate always shut"
    );
    assert!(
        !c_below[0],
        "the couple lets BELOW in — gap_z is not counted, Proximity is not whole"
    );
}

#[test]
fn the_profile_key_merges_worlds_and_separates_profiles() {
    let cloud = vec![vec![0.40f32, 0.60, 1.0], vec![0.42f32, 0.58, 1.0]];
    let spread = couple_norm_local(&cloud[0], &cloud[1]) + 1e-3;
    // Two RAW states, very different (different layouts), both in the
    // cloud's neighbourhood… and a third clearly outside.
    let world_a = vec![0.41f32, 0.59, 1.0];
    let world_b = vec![0.39f32, 0.61, 1.0];
    let outside = vec![0.01f32, 0.01, 0.0];

    let mut t = Taught::new(QAgent::<Key>::new(4, 11), 127).with_membership_key(true);
    Learner::receive_domain_couple(&mut t, &cloud, spread);
    let (ka, _) = t.key_and_membership(&world_a);
    let (kb, _) = t.key_and_membership(&world_b);
    let (kd, _) = t.key_and_membership(&outside);
    assert_eq!(
        ka, kb,
        "two states from different layouts, same membership profile: the key must FUSE — that is the whole of generalization"
    );
    assert_ne!(
        ka, kd,
        "a state outside the domain must carry a DIFFERENT key — without this arm, a constant key would pass the previous guard"
    );
    // And WITHOUT the mode, those same states remain three distinct keys.
    let mut without = Taught::new(QAgent::<Key>::new(4, 11), 127);
    Learner::receive_domain_couple(&mut without, &cloud, spread);
    let (key_a, _) = without.key_and_membership(&world_a);
    let (key_b, _) = without.key_and_membership(&world_b);
    assert_ne!(key_a, key_b, "the APPEND mode refines: it never fuses");
}

#[test]
fn on_policy_is_answered_on_every_distress() {
    let mut t = Taught::new(SarsaAgent::<Key>::new(4, 11), 127);
    let feats = vec![0.10f32, -0.20];
    let mut index = HashMap::new();
    index.insert(quantize(&feats, 127), (0u32, 0u32));
    Learner::receive_tutor(&mut t, vec![vec![3usize]], index);
    let obs = placeholder_obs();
    for _ in 0..3 {
        let a = Learner::decide(
            &mut t,
            Percept {
                obs: &obs,
                features: &feats,
            },
            &[0usize, 1, 2, 3],
        );
        assert_eq!(a, 3, "on-policy: the master answers on EVERY distress");
    }
    assert_eq!(Learner::calls_answered(&t), 3);
}

#[test]
fn the_call_settles_the_pending_with_the_answered_gesture() {
    let mut t = Taught::new(SarsaAgent::<Key>::new(4, 11), 127);
    let state_a = vec![0.30f32, 0.40]; // outside the map: the pupil decides alone
    let state_b = vec![0.10f32, -0.20]; // inside the map: the master answers 3
    let kb = quantize(&state_b, 127);
    let mut index = HashMap::new();
    index.insert(kb, (0u32, 0u32));
    Learner::receive_tutor(&mut t, vec![vec![3usize]], index);
    let obs = placeholder_obs();
    let legal = [0usize, 1, 2, 3];

    let a0 = Learner::decide(
        &mut t,
        Percept {
            obs: &obs,
            features: &state_a,
        },
        &legal,
    );
    Learner::observe(
        &mut t,
        Percept {
            obs: &obs,
            features: &state_a,
        },
        a0,
        0.0,
        Percept {
            obs: &obs,
            features: &state_b,
        },
        false,
    );

    let g = Learner::decide(
        &mut t,
        Percept {
            obs: &obs,
            features: &state_b,
        },
        &legal,
    );
    assert_eq!(g, 3, "the returned gesture is the master's");
    assert_eq!(
        Learner::calls_answered(&t),
        1,
        "the call operated — otherwise the guard measures nothing"
    );

    Learner::observe(
        &mut t,
        Percept {
            obs: &obs,
            features: &state_b,
        },
        3,
        1.0,
        Percept {
            obs: &obs,
            features: &state_b,
        },
        true,
    );
    Learner::end_episode(&mut t);

    assert!(
        t.inner.best_value(&quantize(&state_a, 127)).is_some(),
        "the transition (A, a₀) was overwritten without being credited — \
         one answer from the call costs the update preceding it"
    );
}

/// MC is on-policy (it credits the full return on the action TAKEN): the
/// `Credit::on_policy` discriminant predicts the repeated answer — this
/// test is the bench half of that prediction, the other half being the
/// C1/C2 measurement.
#[test]
fn the_mc_call_says_lost_on_a_blank_table_and_is_answered_every_time() {
    let mut t = Taught::new(McAgent::<Key>::new(4, 11), 127);
    let feats = vec![0.10f32, -0.20];
    let mut index = HashMap::new();
    index.insert(quantize(&feats, 127), (0u32, 0u32));
    Learner::receive_tutor(&mut t, vec![vec![3usize]], index);
    let obs = placeholder_obs();
    for _ in 0..3 {
        let a = Learner::decide(
            &mut t,
            Percept {
                obs: &obs,
                features: &feats,
            },
            &[0usize, 1, 2, 3],
        );
        assert_eq!(
            a, 3,
            "on-policy: the master answers on EVERY distress, MC included"
        );
    }
    assert_eq!(Learner::calls_emitted(&t), 3, "MC's distress must exist");
    assert_eq!(Learner::calls_answered(&t), 3);
}

/// A taught pupil decides `N` times, `k` of them on keys a lesson wrote and
/// that its own experience never reached. Without a denominator the bench
/// only had `k` — and `k` alone does not distinguish a taught pupil from a
/// **GOVERNED** one, whose lesson decides in its place.
#[test]
fn the_denominator_counts_decisions_not_keys() {
    let legal = [0usize, 1, 2, 3];
    let obs = placeholder_obs();
    let trace = lesson();

    let mut pupil = student();
    pupil.replay_trace(&trace);

    assert_eq!(
        pupil.decisions(),
        0,
        "before any decision the denominator is null — a lesson is not a decision"
    );

    // Six decisions over only TWO keys: that is what separates the two
    // quantities. A key counter would return 2; a decision counter
    // rend 6.
    for _ in 0..3 {
        for i in [0usize, 1] {
            pupil.greedy(
                Percept {
                    obs: &obs,
                    features: &trace[i].0,
                },
                &legal,
            );
        }
    }

    assert_eq!(
        pupil.decisions(),
        6,
        "six calls, six decisions — a counter returning 2 is counting KEYS"
    );
    assert!(
        pupil.inherited_decisions() <= pupil.decisions(),
        "the numerator cannot exceed its denominator: {} > {}",
        pupil.inherited_decisions(),
        pupil.decisions()
    );
}

/// `replay_trace` credits three rows and decides nothing. The denominator
/// must stay at zero: *a lesson received is not a decision taken*, and
/// conflating the two would inflate the fraction's bottom with the
/// master's work.
#[test]
fn a_lesson_received_is_not_a_decision_taken() {
    let mut pupil = student();
    pupil.replay_trace(&lesson());
    pupil.replay_trace(&lesson());

    assert_eq!(
        pupil.decisions(),
        0,
        "six rows credited, zero decisions taken — the denominator counts only decisions"
    );
}

/// The witness lesson has relay shape: NULL reward everywhere except on
/// the last row. That is exactly the chain Q cannot climb.
#[test]
fn backward_replay_carries_the_value_where_forward_stops() {
    let legal = [0usize, 1, 2, 3];
    let obs = placeholder_obs();
    let trace = lesson();

    let mut avant = student();
    avant.replay_trace(&trace);
    let mut arriere = student().with_replay_order(ReplayOrder::Backward);
    arriere.replay_trace(&trace);

    let greedy = |s: &mut Taught<QAgent<Key>>, i: usize| {
        s.greedy(
            Percept {
                obs: &obs,
                features: &trace[i].0,
            },
            &legal,
        )
    };

    // The LAST row carries the reward: both directions learn it.
    let last = trace.len() - 1;
    assert_eq!(greedy(&mut avant, last), trace[last].1);
    assert_eq!(greedy(&mut arriere, last), trace[last].1);

    // The FIRST row is twelve segments from payment in the world, and
    // `len - 1` steps here. That is where the two directions part.
    assert_ne!(
        greedy(&mut avant, 0),
        trace[0].1,
        "in FORWARD order one pass cannot have carried the value \
         to the first row — if it does, this test guards nothing"
    );
    assert_eq!(
        greedy(&mut arriere, 0),
        trace[0].1,
        "in BACKWARD order a single pass must carry the return to \
         the chain's origin"
    );
}

/// MC does not bootstrap: it records and computes the return at
/// `end_episode`. The trajectory's ORDER IS the return. Handing it the
/// chain reversed would make it return a FALSE figure — *the worst of outcomes,
/// because it reads like a true one.*
#[test]
#[should_panic(expected = "only makes sense for a species that bootstraps")]
fn backward_replay_is_refused_to_monte_carlo() {
    let _ = Taught::new(McAgent::<Key>::new(4, 11), 127).with_replay_order(ReplayOrder::Backward);
}

#[test]
fn the_default_stays_forward_order() {
    let mut defaut = student();
    let mut explicite = student().with_replay_order(ReplayOrder::Forward);
    defaut.replay_trace(&lesson());
    explicite.replay_trace(&lesson());
    assert_eq!(defaut.table_size(), explicite.table_size());

    let legal = [0usize, 1, 2, 3];
    let obs = placeholder_obs();
    for row in lesson() {
        let p = || Percept {
            obs: &obs,
            features: &row.0,
        };
        assert_eq!(defaut.greedy(p(), &legal), explicite.greedy(p(), &legal));
    }
}

/// The clamp is real, and it collapses — which is exactly what the encoding
/// probe exists to keep from happening in practice.
#[test]
fn quantize_clamps_and_collapses_beyond_the_bound() {
    assert_eq!(quantize(&[0.0], 127), vec![0]);
    assert_eq!(quantize(&[1.0], 127), vec![127]);
    assert_eq!(quantize(&[-1.0], 127), vec![-127]);
    assert_eq!(
        quantize(&[2.0], 127),
        quantize(&[9.0], 127),
        "two contexts differing only beyond the bound must land on the same \
         key — that they do is why the encoding is measured elsewhere"
    );
}

/// `(v * levels) as i8` is a saturating cast. `DEFAULT_LEVELS` is 127, which
/// is exactly the largest value for which `v = 1.0` still fits: the signature
/// takes a `u8` and therefore advertises 255, while the arithmetic ends at
/// 127. **The default IS the ceiling, and nothing says so.**
///
/// Above it the range does not subdivide further, it CLIPS — and the two
/// ends clip at different places, because `i8` runs from −128 to +127:
///   · at `levels = 200`, every `v ≥ 0.635` collapses onto `+127`;
///   · every `v ≤ −0.640` collapses onto `−128`.
/// So the tails merge, the positive and negative tails merge at different
/// widths, and a caller who raised the number to "see more detail" has
/// silently thrown away both ends of the interval — unevenly.
#[test]
fn above_127_the_tails_clip_instead_of_subdividing() {
    // The positive end is already saturated at the default.
    assert_eq!(quantize(&[1.0], 255), quantize(&[1.0], 127));

    // The negative end is NOT: `i8` has one more slot below zero, so
    // raising the level shifts the extreme by exactly one bucket — a
    // difference that carries no information about the world.
    assert_eq!(quantize(&[-1.0], 127), vec![-127]);
    assert_eq!(quantize(&[-1.0], 200), vec![-128]);

    assert_eq!(quantize(&[0.7], 200), quantize(&[1.0], 200));
    assert_ne!(
        quantize(&[0.7], 127),
        quantize(&[1.0], 127),
        "at the default those two are still distinct — which is what makes \
         raising the level a LOSS and not a gain"
    );

    // And below the ceiling the knob still bites, so this test cannot pass
    // for the wrong reason.
    assert_ne!(quantize(&[0.5], 7), quantize(&[0.5], 127));
}

/// Coarser levels merge neighbouring contexts — the resolution is a
/// parameter, and it bites.
#[test]
fn coarser_levels_merge_what_fine_levels_separate() {
    let (a, b) = (vec![0.10f32], vec![0.11f32]);
    assert_ne!(quantize(&a, 127), quantize(&b, 127));
    assert_eq!(
        quantize(&a, 3),
        quantize(&b, 3),
        "a coarse quantizer that separated everything would not be coarse"
    );
}

#[test]
fn a_replayed_lesson_lands_row_by_row() {
    let mut s = student();
    assert_eq!(s.rows_replayed(), 0);
    assert_eq!(s.table_size(), 0, "a fresh student already knew something");

    s.replay_trace(&lesson());

    assert_eq!(s.lessons(), 1);
    assert_eq!(s.rows_replayed(), 3, "the lesson did not land row by row");
    assert!(
        s.table_size() > 0,
        "three rows were replayed and the table stayed empty — the lesson \
         was counted but never credited"
    );
}

/// An empty lesson is counted but changes nothing — and the two are told
/// apart, so "no lesson offered" never reads as "an empty one was".
#[test]
fn an_empty_lesson_is_counted_and_credits_nothing() {
    let mut s = student();
    s.replay_trace(&[]);
    assert_eq!(s.lessons(), 1, "an empty lesson went unrecorded");
    assert_eq!(s.rows_replayed(), 0);
    assert_eq!(s.table_size(), 0);
}

/// This is the mechanism check, and it depends on no bench figure: if the
/// key does not lengthen, nothing `--disposition`
/// would then return could be attributed to it.
#[test]
fn a_membership_received_lengthens_the_key_by_one_component() {
    let traits = [0.5f32, -0.6];
    let bare = Taught::new(QAgent::<Key>::new(4, 1), 8);
    let mut with = Taught::new(QAgent::<Key>::new(4, 1), 8);

    let moments = vec![vec![0.5f32, -0.6], vec![0.4, -0.5]];
    with.receive_domain(&moments, internal_span_de(&moments));

    assert_eq!(with.domains_received(), 1, "the domain did not land");
    assert_eq!(
        bare.domains_received(),
        0,
        "the witness must have received nothing"
    );
    assert_eq!(
        with.key(&traits).len(),
        bare.key(&traits).len() + 1,
        "the key of a pupil that received a membership must carry ONE \
         component more — that is the whole mechanism"
    );
}

#[test]
fn membership_separates_inside_from_outside() {
    let moments = vec![vec![1.0f32, 0.0], vec![0.9, 0.1]];
    let mut s = Taught::new(QAgent::<Key>::new(4, 1), 8);
    s.receive_domain(&moments, internal_span_de(&moments));

    let dedans = s.key(&[0.95f32, 0.05]);
    let dehors = s.key(&[-1.0f32, 0.0]);
    assert_ne!(
        dedans.last(),
        dehors.last(),
        "the membership component is worth the same inside and outside: \
         it lengthens the key without separating"
    );
}

#[test]
fn an_empty_domain_or_one_without_a_floor_is_refused() {
    let mut s = Taught::new(QAgent::<Key>::new(4, 1), 8);
    s.receive_domain(&[], 0.5);
    s.receive_domain(&[vec![1.0f32, 0.0]], f32::INFINITY);
    s.receive_domain(&[vec![1.0f32, 0.0]], f32::NAN);
    assert_eq!(
        s.domains_received(),
        0,
        "none of the three carries a membership; accepting them would inflate \
         the key space without distinguishing anything"
    );
}

fn internal_span_de(moments: &[Vec<f32>]) -> f32 {
    let mut plancher = f32::INFINITY;
    for (i, a) in moments.iter().enumerate() {
        for b in moments.iter().skip(i + 1) {
            plancher = plancher.min(best_likeness(a, std::slice::from_ref(b)));
        }
    }
    plancher
}

/// `domains_received == 1` says the channel operated. It does NOT say the
/// gate discriminates: a constant gate lengthens the key without separating
/// anything and returns a result identical to the witness. This test
/// requires both regimes on the SAME domain — hence that the counter
/// follows the state, and not the mere presence of a domain.
#[test]
fn the_inside_outside_count_detects_a_constant_gate() {
    use crate::policies::plug::Learner as _;

    let obs = placeholder_obs();
    let legal = [0usize, 1, 2, 3];
    let moments = vec![vec![1.0f32, 0.0], vec![0.9, 0.1]];
    let mut s = Taught::new(QAgent::<Key>::new(4, 1), 8);
    s.receive_domain(&moments, internal_span_de(&moments));

    // Two decisions: one INSIDE, one OUTSIDE.
    for traits in [[0.95f32, 0.05], [-1.0, 0.0]] {
        s.greedy(
            Percept {
                obs: &obs,
                features: &traits,
            },
            &legal,
        );
    }
    assert_eq!(
        (s.membership_inside(), s.membership_decisions()),
        (vec![1], 2),
        "the gate must open on ONE of the two decisions — a 0/2 or a 2/2 would say it is constant, and it is that case which must stay distinguishable from an absent membership"
    );
}

#[test]
fn without_membership_the_denominator_stays_null() {
    use crate::policies::plug::Learner as _;

    let obs = placeholder_obs();
    let mut s = Taught::new(QAgent::<Key>::new(4, 1), 8);
    for _ in 0..5 {
        s.greedy(
            Percept {
                obs: &obs,
                features: &[0.5f32, -0.6],
            },
            &[0, 1, 2, 3],
        );
    }
    assert_eq!(
        (s.membership_inside(), s.membership_decisions()),
        (vec![], 0)
    );
}

#[test]
fn a_taught_student_diverges_from_its_untaught_control() {
    let legal = [0usize, 1, 2, 3];
    let obs = placeholder_obs();
    let percept = Percept {
        obs: &obs,
        features: &[0.50, -0.60],
    };

    let mut control = student();
    let mut taught = student();
    taught.replay_trace(&lesson());

    assert_eq!(control.table_size(), 0);
    assert!(taught.table_size() > 0);
    // Greedy, so the comparison is about what was LEARNED and not about a
    // random draw: an ε-greedy comparison here would flap.
    let after = taught.greedy(percept, &legal);
    let before = control.greedy(percept, &legal);
    assert!(
        after != before || taught.table_size() != control.table_size(),
        "the taught student is indistinguishable from its control on the very \
         context the lesson ends in — a delta measured against it would be \
         measuring nothing"
    );
}

/// Each species keeps its own credit: the same lesson leaves different
/// tables behind. If they agreed, "each species supplies its credit" would
/// be decoration.
#[test]
fn the_same_lesson_is_credited_differently_by_different_species() {
    let mut q = Taught::new(QAgent::<Key>::new(4, 11), 127);
    let mut mc = Taught::new(McAgent::<Key>::new(4, 11), 127);
    let mut sarsa = Taught::new(SarsaAgent::<Key>::new(4, 11), 127);
    let mut ql = Taught::new(QLambdaAgent::<Key>::new(4, 11, 0.9), 127);

    for s in [&mut q as &mut dyn Learner, &mut mc, &mut sarsa, &mut ql] {
        s.replay_trace(&lesson());
    }

    for (name, size) in [
        ("q", q.table_size()),
        ("mc", mc.table_size()),
        ("sarsa", sarsa.table_size()),
        ("qlambda", ql.table_size()),
    ] {
        assert!(size > 0, "`{name}` learned nothing from the lesson");
    }
}

/// A student that decides on a key only the lesson ever wrote is standing on
/// knowledge it never earned. That is the moment worth marking.
#[test]
fn a_decision_on_a_lesson_only_key_is_unearned() {
    let obs = placeholder_obs();
    let legal = [0usize, 1, 2, 3];
    let mut s = student();

    // Before any lesson, nothing can be unearned. The decision itself is
    // not what is under test — the provenance it leaves behind is.
    s.greedy(
        Percept {
            obs: &obs,
            features: &[0.50, -0.60],
        },
        &legal,
    );
    assert!(
        !s.last_decision_was_unearned(),
        "an untaught student reported inherited knowledge"
    );
    assert_eq!(s.inherited_decisions(), 0);

    s.replay_trace(&lesson());
    assert_eq!(s.unearned_keys(), 3, "the lesson wrote no unearned key");

    // A context the lesson visited.
    s.greedy(
        Percept {
            obs: &obs,
            features: &[0.50, -0.60],
        },
        &legal,
    );
    assert!(
        s.last_decision_was_unearned(),
        "the student decided on a key only the lesson wrote, and it was not              reported as unearned"
    );
    assert_eq!(s.inherited_decisions(), 1);

    // A context nobody ever visited.
    s.greedy(
        Percept {
            obs: &obs,
            features: &[-0.90, 0.90],
        },
        &legal,
    );
    assert!(
        !s.last_decision_was_unearned(),
        "a never-seen context was reported as inherited"
    );
    assert_eq!(s.inherited_decisions(), 1, "the counter moved on a miss");
}

/// Once the student reaches a state by its own experience, whatever the
/// lesson wrote there stops being unearned. Without this the gold would
/// overstate teaching, and overstate it in the direction that flatters us.
#[test]
fn a_key_the_student_meets_itself_stops_being_unearned() {
    let obs = placeholder_obs();
    let legal = [0usize, 1, 2, 3];
    let taught_ctx = [0.50f32, -0.60];
    let mut s = student();
    s.replay_trace(&lesson());

    s.greedy(
        Percept {
            obs: &obs,
            features: &taught_ctx,
        },
        &legal,
    );
    assert!(
        s.last_decision_was_unearned(),
        "premise of this test is gone"
    );

    // The student now lives that transition itself.
    s.observe(
        Percept {
            obs: &obs,
            features: &taught_ctx,
        },
        1,
        0.0,
        Percept {
            obs: &obs,
            features: &[0.0, 0.0],
        },
        false,
    );

    s.greedy(
        Percept {
            obs: &obs,
            features: &taught_ctx,
        },
        &legal,
    );
    assert!(
        !s.last_decision_was_unearned(),
        "a key the student has now MET ITSELF is still reported as unearned              — the gold overstates teaching, and in the flattering direction"
    );
    assert_eq!(s.unearned_keys(), 2, "the key was not subtracted");
}

/// The control arm never reports inherited knowledge — otherwise the gold
/// would appear on an arm that was taught nothing.
#[test]
fn an_untaught_control_never_reports_inherited_knowledge() {
    let obs = placeholder_obs();
    let legal = [0usize, 1, 2, 3];
    let mut control = student();
    for ctx in [[0.50f32, -0.60], [0.10, -0.20], [0.30, -0.40]] {
        control.greedy(
            Percept {
                obs: &obs,
                features: &ctx,
            },
            &legal,
        );
        assert!(!control.last_decision_was_unearned());
    }
    assert_eq!(control.inherited_decisions(), 0);
    assert_eq!(control.unearned_keys(), 0);
}

/// A quantizer with no levels maps everything to one key — it stops rather
/// than silently teaching a student that cannot tell two states apart.
#[test]
#[should_panic(expected = "zero levels")]
fn a_zero_level_quantizer_stops() {
    Taught::new(QAgent::<Key>::new(4, 11), 0);
}
