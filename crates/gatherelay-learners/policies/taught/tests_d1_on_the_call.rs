use crate::policies::taught::*;
use gatherelay::envs::gatherelay::observation::LocalObservation;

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

/// A pupil with the master's map in hand on ONE blank state, whose sealed
/// gesture is `3`.
fn called_pupil(feats: &[f32]) -> Taught<SarsaAgent<Key>> {
    let mut t = Taught::new(SarsaAgent::<Key>::new(4, 11), 127);
    let mut index = HashMap::new();
    index.insert(quantize(feats, 127), (0u32, 0u32));
    Learner::receive_tutor(&mut t, vec![vec![3usize]], index);
    t
}

fn decide(t: &mut Taught<SarsaAgent<Key>>, feats: &[f32]) -> usize {
    let obs = placeholder_obs();
    Learner::decide(
        t,
        Percept {
            obs: &obs,
            features: feats,
        },
        &[0usize, 1, 2, 3],
    )
}

#[test]
fn the_call_is_silent_to_whoever_reaps_and_born_closed() {
    let feats = [0.10f32, -0.20];
    let mut t = called_pupil(&feats);
    Learner::arm_call_gate(&mut t);

    let _ = decide(&mut t, &feats);
    assert_eq!(
        (Learner::calls_emitted(&t), Learner::calls_answered(&t)),
        (0, 0),
        "① the door is born CLOSED (F1′): no call before a tranche has closed"
    );

    Learner::note_reaping(&mut t, true);
    for _ in 0..3 {
        let _ = decide(&mut t, &feats);
    }
    assert_eq!(
        (Learner::calls_emitted(&t), Learner::calls_answered(&t)),
        (0, 0),
        "② the pupil reaped in the tranche just closed — it HAS FOUND: D1 says \
         it is not disturbed, and the call answered it anyway"
    );

    Learner::note_reaping(&mut t, false);
    let a = decide(&mut t, &feats);
    assert_eq!(
        a, 3,
        "③ a tranche without harvest opens the door: the master's gesture"
    );
    assert_eq!(Learner::calls_answered(&t), 1);

    Learner::note_reaping(&mut t, true);
    let before = Learner::calls_emitted(&t);
    let _ = decide(&mut t, &[0.30f32, -0.40]);
    let _ = decide(&mut t, &feats);
    assert_eq!(
        Learner::calls_emitted(&t),
        before,
        "④ it reaps again: the door shuts again"
    );
}

#[test]
fn unarmed_the_call_answers_whoever_reaps_as_before() {
    let feats = [0.10f32, -0.20];
    let mut t = called_pupil(&feats);
    assert_eq!(
        decide(&mut t, &feats),
        3,
        "unarmed: answered from the first decision"
    );
    Learner::note_reaping(&mut t, true);
    let answered = Learner::calls_answered(&t);
    let _ = decide(&mut t, &feats);
    assert!(
        Learner::calls_answered(&t) > answered,
        "unarmed, a reaping pupil must still be answered — the control arm is gone"
    );
}
