use std::collections::HashMap;

use crate::policies::taught::*;
use crate::policies::{DifferenceSchedule, Learner, Percept};
use gatherelay::envs::gatherelay::observation::LocalObservation;

fn obs() -> LocalObservation {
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

fn schedule(pool: Vec<(Vec<f32>, usize)>, share: (u8, u8)) -> DifferenceSchedule {
    DifferenceSchedule {
        total: 36,
        share,
        // An ARBITRARY shape: these guards test the channel, not a model.
        tranches: [2, 3, 4, 4, 3, 2, 0],
        episodes: 70,
        rare: None,
        n_actions: 4,
        delta_unit: 1.0,
        on_distress_only: true,
        pool,
        regard: false,
        dose_on_spread: false,
        credit_region: false,
        axis: crate::policies::MarkAxis::Magnitude,
        speed: crate::policies::SpeedForm::Alpha,
    }
}

/// The whole point of a second coordinate is that it is not the first one
/// louder. Two pupils, the same situation, the same tutor, the same
/// schedule but for the axis: the one on the magnitude has a row that MOVED,
/// the one on the speed has a row that is untouched — and a rate that is not.
#[test]
fn the_speed_axis_hands_a_rate_and_the_magnitude_axis_hands_a_value() {
    let feats = vec![0.10f32, -0.20];
    let k = quantize(&feats, 127);

    let mut spreads: Vec<f32> = Vec::new();
    let mut quickened: Vec<usize> = Vec::new();
    for axis in [
        crate::policies::MarkAxis::Magnitude,
        crate::policies::MarkAxis::Speed,
    ] {
        let mut t = Taught::new(QAgent::new(4, 11), 127);
        Learner::set_epsilon(&mut t, 0.0);
        // The pupil already distinguishes here — the speed axis is silent on
        // a flat row, by the same rule G1 wrote for the dose. `1 ≻ 2` by 4.0
        // makes the intent `1`, so the elder's `3` is a disagreement.
        Credit::nudge(&mut t.inner, &k, 1, 2, 4.0);
        let mut sch = schedule(vec![(feats.clone(), 3usize)], (1, 2));
        sch.axis = axis;
        Learner::receive_difference(&mut t, sch);
        // The gate is born shut (F1′): one tranche must close first.
        Learner::note_reaping(&mut t, true);
        Learner::note_reaping(&mut t, false);
        let c = Learner::difference(&t).unwrap();
        assert!(
            c.poured > 0,
            "the guard measures nothing if the pour never fired ({axis:?})"
        );
        spreads.push(Credit::spread(&t.inner, &k).unwrap());
        quickened.push(Credit::quickened_states(&t.inner));
    }
    assert_eq!(
        spreads[1], 4.0,
        "the speed axis must leave the row exactly as it found it"
    );
    assert_ne!(
        spreads[0], spreads[1],
        "the magnitude axis must write the row and the speed axis must not"
    );
    assert_eq!(
        quickened,
        vec![0, 1],
        "only the speed axis may leave a quickened key"
    );
}

/// Same transition, twice, on two tables that differ by one quickening. The
/// quickened one moves further on the key it was handed.
#[test]
fn a_quickened_key_moves_further_on_the_same_transition() {
    let here = quantize(&[0.10f32, -0.20], 127);
    let there = quantize(&[0.90f32, 0.40], 127);
    let mut plain = QAgent::<Key>::new(4, 11);
    let mut fast = QAgent::<Key>::new(4, 11);
    assert!(
        Credit::quicken(&mut fast, &here, 2.0),
        "a species with a rate must accept a quickening"
    );
    for a in [&mut plain, &mut fast] {
        Credit::credit(a, here.clone(), 1, 10.0, there.clone(), None, false);
        Credit::credit(a, there.clone(), 1, 10.0, here.clone(), None, false);
    }
    let (p_here, f_here) = (
        Credit::best_value(&plain, &here).unwrap(),
        Credit::best_value(&fast, &here).unwrap(),
    );
    assert!(
        f_here > p_here,
        "the quickened key must credit further: {f_here} vs {p_here}"
    );
    let (p_there, f_there) = (
        Credit::best_value(&plain, &there).unwrap(),
        Credit::best_value(&fast, &there).unwrap(),
    );
    assert!(
        f_there > p_there,
        "the influence must propagate to whoever bootstraps on the quickened              key: {f_there} vs {p_there}"
    );
    assert_eq!(
        Credit::quickened_states(&plain),
        0,
        "a table nobody quickened carries no rate of its own"
    );
}

/// The map says `3` where the pupil's blank row would choose `0` (tie-break
/// first). Under the Difference the returned action is NOT forced to be 3:
/// the row receives `3 ≻ 0` and the pupil's own ε-greedy chooses — with
/// ε = 0 that is 3, by preference and not by imposition. The row's sum is
/// unchanged, one answer is counted, and the second visit is an ACCORD (the
/// intent is now 3): silence, nothing written, no second answer.
#[test]
fn a_comparison_on_request_writes_and_the_pupil_decides() {
    let mut t = Taught::new(QAgent::new(4, 11), 127);
    Learner::set_epsilon(&mut t, 0.0);
    let feats = vec![0.10f32, -0.20];
    let k = quantize(&feats, 127);
    let mut index = HashMap::new();
    index.insert(k.clone(), (0u32, 0u32));
    Learner::receive_tutor(&mut t, vec![vec![3usize]], index);
    Learner::receive_difference(&mut t, schedule(Vec::new(), (2, 1)));
    Learner::note_reaping(&mut t, false); // one tranche lived, nothing reaped
    let o = obs();
    let legal = [0usize, 1, 2, 3];
    let a = Learner::decide(
        &mut t,
        Percept {
            obs: &o,
            features: &feats,
        },
        &legal,
    );
    assert_eq!(a, 3, "after `3 ≻ 0` the pupil's own greedy choice is 3");
    let c = Learner::difference(&t).expect("armed on a species with a row");
    assert_eq!((c.asked, c.disagreements, c.answered), (1, 1, 1));
    assert!(
        c.sum_delta.abs() < 1e-6,
        "the row's sum moved: {}",
        c.sum_delta
    );
    assert_eq!(c.followed, 1, "the pupil followed the elder's `a`");
    // Second visit: intent is now 3 = the elder's gesture → accord → silence.
    // (The row is no longer blank either: `knows` is true, so no ask.)
    let a2 = Learner::decide(
        &mut t,
        Percept {
            obs: &o,
            features: &feats,
        },
        &legal,
    );
    assert_eq!(a2, 3);
    let c2 = Learner::difference(&t).unwrap();
    assert_eq!(
        c2.answered, 1,
        "answered twice on a row that already agrees"
    );
}

/// Same map (`3` where the blank row would draw), `regard: true`. First
/// decision: the pupil asks, `3 ≻ 0` is handed — INTO THE REGARD — the row
/// stays blank (`knows` false, `best_value` None), and the pupil, who now
/// LOOKS before it knows, chooses `3` on that blank row. A zero-reward
/// transition then creates the row, all values equal: the next decisions
/// (ε = 0) are a TIE the regard cuts to `3`, while the row is still flat
/// (`best_value == 0`). Under a strictly better value on `1`, the regard is
/// SILENT: `1` wins.
#[test]
fn the_regard_cuts_the_tie_and_leaves_the_row_blank() {
    let mut t = Taught::new(QAgent::new(4, 11), 127);
    Learner::set_epsilon(&mut t, 0.0);
    let feats = vec![0.10f32, -0.20];
    let k = quantize(&feats, 127);
    let mut index = HashMap::new();
    index.insert(k.clone(), (0u32, 0u32));
    Learner::receive_tutor(&mut t, vec![vec![3usize]], index);
    let mut sched = schedule(Vec::new(), (2, 1));
    sched.regard = true;
    Learner::receive_difference(&mut t, sched);
    Learner::note_reaping(&mut t, false); // one tranche lived, nothing reaped
    let o = obs();
    let legal = [0usize, 1, 2, 3];
    let p = || Percept {
        obs: &o,
        features: &feats,
    };
    let first = Learner::decide(&mut t, p(), &legal);
    assert_eq!(
        first, 3,
        "on a blank row the pupil looks first — the regard says 3"
    );
    let c = Learner::difference(&t).expect("armed: Q reads a regard");
    assert_eq!((c.asked, c.disagreements, c.answered), (1, 1, 1));
    assert!(
        !t.inner.knows(&k),
        "the regard entered the row: `knows` is true before any experience"
    );
    assert_eq!(
        t.inner.best_value(&k),
        None,
        "the row was written under `regard`"
    );
    // A zero-reward step creates the row, flat.
    Learner::observe(&mut t, p(), 0, 0.0, p(), false);
    assert_eq!(t.inner.best_value(&k), Some(0.0));
    // Eight times, so that a random cut over four ties cannot pass by luck.
    for _ in 0..8 {
        let a2 = Learner::decide(&mut t, p(), &legal);
        assert_eq!(a2, 3, "a flat row is a tie, and the regard prefers 3");
    }
    assert_eq!(
        t.inner.best_value(&k),
        Some(0.0),
        "deciding with the regard moved the row"
    );
    // A strictly better value elsewhere: the regard is silent.
    t.inner.nudge(&k, 1, 2, 1.0);
    let a3 = Learner::decide(&mut t, p(), &legal);
    assert_eq!(a3, 1, "the regard overrode a value that was not tied");
}

#[test]
fn a_flat_row_is_a_silence_and_a_held_row_gets_a_whisper() {
    let mut t = Taught::new(QAgent::new(4, 11), 127);
    Learner::set_epsilon(&mut t, 0.0);
    let feats = vec![0.10f32, -0.20];
    let k = quantize(&feats, 127);
    let mut index = HashMap::new();
    index.insert(k.clone(), (0u32, 0u32));
    Learner::receive_tutor(&mut t, vec![vec![3usize]], index);
    let mut sched = schedule(Vec::new(), (2, 1));
    sched.dose_on_spread = true;
    sched.on_distress_only = false;
    Learner::receive_difference(&mut t, sched);
    Learner::note_reaping(&mut t, false); // one tranche lived, nothing reaped
    let o = obs();
    let legal = [0usize, 1, 2, 3];
    let p = || Percept {
        obs: &o,
        features: &feats,
    };
    let _ = Learner::decide(&mut t, p(), &legal);
    let c = Learner::difference(&t).expect("armed");
    assert_eq!(c.disagreements, 1, "the two gestures did differ");
    assert_eq!(c.answered, 0, "a blank row was written on");
    assert_eq!(c.silent_flat, 1, "the flat-row silence was not counted");
    assert!(!t.inner.knows(&k), "the pupil `knows` before it lived");
    Learner::observe(&mut t, p(), 1, 1.0, p(), true);
    Learner::end_episode(&mut t);
    let spread = t.inner.spread(&k).expect("the row exists now");
    assert!(spread > 0.0, "living paid nothing: {spread}");
    let before_1 = t.inner.best_value(&k).unwrap_or(0.0);
    let _ = Learner::decide(&mut t, p(), &legal);
    let c2 = Learner::difference(&t).unwrap();
    assert_eq!(c2.answered, 1, "the held row was not taught");
    assert!(
        c2.sum_delta.abs() < 1e-6,
        "the row's sum moved: {}",
        c2.sum_delta
    );
    // The whisper is a FRACTION of what the pupil held: its own best value
    // still stands above what the difference took from it.
    assert!(
        t.inner.best_value(&k).unwrap_or(0.0) > before_1 * 0.5,
        "the difference exhausted the pupil's own differential"
    );
}

/// The pupil KNOWS this key (it has lived and been paid there), so under the
/// published ask — *the row is blank* — it would never ask, and a sibling's
/// offer would wait forever. Measured on the amalgam: 2 to 5 offers a
/// tranche, ZERO consumed. Here: an offer is posed on the key, the pupil
/// decides there, the offer is consumed and compared (`answered` = 1), and
/// the offer is gone afterwards (it is a gift, not a rule).
#[test]
fn an_offer_waiting_opens_the_ask_on_a_row_the_pupil_already_knows() {
    let mut t = Taught::new(QAgent::new(4, 11), 127);
    Learner::set_epsilon(&mut t, 0.0);
    let feats = vec![0.10f32, -0.20];
    let k = quantize(&feats, 127);
    Learner::receive_difference(&mut t, schedule(Vec::new(), (2, 1)));
    Learner::note_reaping(&mut t, false);
    let o = obs();
    let legal = [0usize, 1, 2, 3];
    let p = || Percept {
        obs: &o,
        features: &feats,
    };
    // The pupil lives here: the row is no longer blank.
    let _ = Learner::decide(&mut t, p(), &legal);
    Learner::observe(&mut t, p(), 1, 1.0, p(), true);
    Learner::end_episode(&mut t);
    assert!(t.inner.knows(&k), "the pupil knows this key");
    let before = Learner::difference(&t).unwrap().answered;
    // A sibling offers `3` here — nobody else speaks (no map, no live elder).
    assert!(Learner::offer_difference(&mut t, &feats, 3, 1));
    let _ = Learner::decide(&mut t, p(), &legal);
    let c = Learner::difference(&t).unwrap();
    assert_eq!(
        c.answered - before,
        1,
        "the offer waited on a known row and was never consumed"
    );
    // Consumed once: the next decision finds nothing waiting.
    let _ = Learner::decide(&mut t, p(), &legal);
    assert_eq!(
        Learner::difference(&t).unwrap().answered - before,
        1,
        "the offer was consumed twice — a gift, not a rule"
    );
}

/// Two pupils are *proches* where their profiles share a `true`; that is the
/// condition the amalgam's relation was missing. Here: one glass around
/// `fa`; `fa` and its neighbour stand inside, the stranger does not, and a
/// pupil with no glasses returns an empty profile — which the router reads
/// as "no filter", never as "nowhere".
#[test]
fn a_pupil_says_where_it_stands_and_a_stranger_stands_outside() {
    let mut t = Taught::new(QAgent::new(4, 11), 127);
    let fa = vec![0.10f32, -0.20];
    let fb = vec![0.12f32, -0.20];
    let fc = vec![0.90f32, 0.90];
    assert!(
        Learner::standing(&t, &fa).is_empty(),
        "a pupil with no Capacity claims to stand somewhere"
    );
    Learner::receive_regard_domain(&mut t, std::slice::from_ref(&fa), 0.5);
    assert_eq!(Learner::standing(&t, &fa), vec![true]);
    assert_eq!(
        Learner::standing(&t, &fb),
        vec![true],
        "the neighbour is not proche"
    );
    assert_eq!(
        Learner::standing(&t, &fc),
        vec![false],
        "the stranger stands inside"
    );
}

/// One Couple glass around `fa`; the pupil first LIVES on three keys — `fa`,
/// its neighbour `fb` (inside the glass), and the stranger `fc` (outside) —
/// so that each holds a differential (G1 would silence a flat row). Then the
/// elder's `3` meets the pupil's intent on `fa`: the comparison lands on
/// `fa` AND `fb`, never on `fc`; `rows_in_region` says 2, the quota is spent
/// ONCE, and every row keeps its own sum.
#[test]
fn a_comparison_reaches_every_key_of_the_capacity_and_none_outside() {
    let mut t = Taught::new(QAgent::new(4, 11), 127);
    Learner::set_epsilon(&mut t, 0.0);
    let fa = vec![0.10f32, -0.20];
    let fb = vec![0.12f32, -0.20];
    let fc = vec![0.90f32, 0.90];
    let (ka, kb, kc) = (quantize(&fa, 127), quantize(&fb, 127), quantize(&fc, 127));
    let mut index = HashMap::new();
    index.insert(ka.clone(), (0u32, 0u32));
    Learner::receive_tutor(&mut t, vec![vec![3usize]], index);
    Learner::receive_regard_domain(&mut t, std::slice::from_ref(&fa), 0.5);
    let mut sched = schedule(Vec::new(), (2, 1));
    sched.credit_region = true;
    // The pupil asks at every decision: here it has already lived on the key,
    // and the point of the space is precisely to reach keys it KNOWS.
    sched.on_distress_only = false;
    Learner::receive_difference(&mut t, sched);
    Learner::note_reaping(&mut t, false);
    let o = obs();
    let legal = [0usize, 1, 2, 3];
    let p = |f: &'static [f32]| Percept {
        obs: &o,
        features: f,
    };
    for (f, k) in [(&fa, &ka), (&fb, &kb), (&fc, &kc)] {
        let pc = Percept {
            obs: &o,
            features: f,
        };
        let _ = Learner::decide(&mut t, pc, &legal);
        Learner::observe(
            &mut t,
            Percept {
                obs: &o,
                features: f,
            },
            0,
            1.0,
            Percept {
                obs: &o,
                features: f,
            },
            true,
        );
        Learner::end_episode(&mut t);
        assert!(
            t.inner.spread(k).unwrap_or(0.0) > 0.0,
            "living paid nothing"
        );
    }
    let _ = p;
    let before_b = t.inner.best_value(&kb).unwrap_or(0.0);
    // What ONE full unit would move on a row: `δ = α × delta_unit` (the
    // fixture's `delta_unit` is 1.0), and `nudge` moves the best action by
    // `δ/2`. The region must move each row by LESS — it SHARES the model's
    // unit over the neighbourhood, it does not multiply it by the rows.
    let full_unit = t.inner.learning_rate() * 1.0 / 2.0;
    let before_c = t.inner.best_value(&kc).unwrap_or(0.0);
    let handed_before = Learner::difference(&t).unwrap().answered;
    let rows_before = Learner::difference(&t).unwrap().rows_in_region;
    let _ = Learner::decide(
        &mut t,
        Percept {
            obs: &o,
            features: &fa,
        },
        &legal,
    );
    let c = Learner::difference(&t).unwrap();
    assert_eq!(
        c.answered - handed_before,
        1,
        "one comparison must spend one quota, whatever the rows"
    );
    assert_eq!(
        c.rows_in_region - rows_before,
        2,
        "the space reached {} rows, not the key and its neighbour",
        c.rows_in_region - rows_before
    );
    let moved_b = (t.inner.best_value(&kb).unwrap_or(0.0) - before_b).abs();
    assert!(
        moved_b > 1e-9,
        "the neighbour inside the Capacity was not reached"
    );
    // The unit is SPLIT, not multiplied: on two rows, each moves by half of
    // what one row alone would have received.
    assert!(
        moved_b < full_unit + 1e-9,
        "the region multiplied the unit instead of sharing it: {moved_b} ≥ {full_unit}"
    );
    assert!(
        (t.inner.best_value(&kc).unwrap_or(0.0) - before_c).abs() < 1e-9,
        "a stranger to the Capacity received the difference"
    );
    assert!(
        c.sum_delta.abs() < 1e-6,
        "a row's sum moved: {}",
        c.sum_delta
    );
}

/// One Couple glass whose moment is the handed situation `a`, spread 0.5.
/// `3 ≻ 0` is handed on `a` (regard mode). Then a NEIGHBOUR `b` — another
/// key, inside the glass — decides on a flat row: the region's regard cuts
/// the tie to `3`, eight times. A stranger `c`, outside the glass, has no
/// region and no regard: `regard_for` is `None` there. The rows of `b` and
/// `c` are never written.
#[test]
fn the_region_of_the_regard_reads_inside_the_glass_and_nowhere_else() {
    let mut t = Taught::new(QAgent::new(4, 11), 127);
    Learner::set_epsilon(&mut t, 0.0);
    let fa = vec![0.10f32, -0.20];
    let fb = vec![0.12f32, -0.20];
    let fc = vec![0.90f32, 0.90];
    let (ka, kb, kc) = (quantize(&fa, 127), quantize(&fb, 127), quantize(&fc, 127));
    assert_ne!(ka, kb, "the neighbour must be another key");
    let mut index = HashMap::new();
    index.insert(ka.clone(), (0u32, 0u32));
    Learner::receive_tutor(&mut t, vec![vec![3usize]], index);
    Learner::receive_regard_domain(&mut t, std::slice::from_ref(&fa), 0.5);
    let mut sched = schedule(Vec::new(), (2, 1));
    sched.regard = true;
    Learner::receive_difference(&mut t, sched);
    Learner::note_reaping(&mut t, false); // one tranche lived, nothing reaped
    let o = obs();
    let legal = [0usize, 1, 2, 3];
    let pa = || Percept {
        obs: &o,
        features: &fa,
    };
    let pb = || Percept {
        obs: &o,
        features: &fb,
    };
    let _ = Learner::decide(&mut t, pa(), &legal);
    let c = Learner::difference(&t).unwrap();
    assert_eq!(
        (c.answered, c.in_region),
        (1, 1),
        "handed, and on the region"
    );
    assert!(t.region_of(&fb).is_some(), "b stands inside the glass");
    assert!(t.region_of(&fc).is_none(), "c stands outside every glass");
    // b: a flat row (zero-reward step), then eight tie-cuts by the region.
    Learner::observe(&mut t, pb(), 0, 0.0, pb(), false);
    for _ in 0..8 {
        assert_eq!(
            Learner::decide(&mut t, pb(), &legal),
            3,
            "the neighbour did not read the region's regard"
        );
    }
    assert_eq!(t.inner.best_value(&kb), Some(0.0), "b's row was written");
    // c: no region, no regard.
    assert!(
        t.regard_for(&kc, &fc).is_none(),
        "a stranger to every glass received a regard"
    );
    assert!(!t.inner.knows(&kc));
}

/// A pool of two sealed situations with the elder's gesture `2`; the pupil's
/// blank intent is `0`. Arming pours the FIRST tranche's directive share
/// (`3 × 1/3 = 1` under `(2, 1)`): one comparison, on the first key, entered
/// into `unearned` — so the next decision on it reads as inherited (`taught`
/// on the film). The second situation waits for the next tranche.
#[test]
fn the_directive_manner_pours_the_tranche_share_and_marks_the_hand() {
    let mut t = Taught::new(QAgent::new(4, 11), 127);
    Learner::set_epsilon(&mut t, 0.0);
    let f1 = vec![0.10f32, -0.20];
    let f2 = vec![0.30f32, -0.40];
    Learner::receive_tutor(&mut t, vec![vec![2usize]], {
        let mut m = HashMap::new();
        m.insert(quantize(&f1, 127), (0u32, 0u32));
        m
    });
    Learner::receive_difference(
        &mut t,
        schedule(vec![(f1.clone(), 2), (f2.clone(), 2)], (2, 1)),
    );
    let c0 = Learner::difference(&t).unwrap();
    assert_eq!(c0.poured, 0, "poured before the pupil lived one tranche");
    assert!(c0.declined_reaping >= 1, "the deferral was not counted");
    Learner::note_reaping(&mut t, false);
    let c = Learner::difference(&t).unwrap();
    assert_eq!(
        c.poured, 1,
        "the first tranche's directive share is 1 under (2,1) on 3"
    );
    assert_eq!(c.per_tranche[0], 1);
    // The poured key is the lesson's hand: the next decision on it is inherited.
    let o = obs();
    let legal = [0usize, 1, 2, 3];
    let a = Learner::decide(
        &mut t,
        Percept {
            obs: &o,
            features: &f1,
        },
        &legal,
    );
    assert_eq!(a, 2, "the poured `2 ≻ 0` is what the pupil now prefers");
    assert!(
        Learner::last_decision_was_unearned(&t),
        "a decision on a poured key is not marked as the lesson's hand"
    );
    // Ten episodes → tranche 1 opens (70 episodes / 7): its share is poured.
    for _ in 0..10 {
        Learner::end_episode(&mut t);
    }
    let c2 = Learner::difference(&t).unwrap();
    assert!(
        c2.poured >= 2,
        "the second tranche opened and nothing was poured: {}",
        c2.poured
    );
}

/// Three blank keys, the same disagreement on each (`3` vs the pupil's `0`):
/// the pair's quota is 2, so the third is DECLINED — and the returned action
/// must then be the pupil's own (`0`), never the elder's. This is the line
/// that separates the Difference from the call: a declined comparison hands
/// nothing, and the elder does not play in the pupil's place.
#[test]
fn a_declined_comparison_leaves_the_pupil_its_own_choice() {
    let mut t = Taught::new(QAgent::new(4, 11), 127);
    Learner::set_epsilon(&mut t, 0.0);
    let keys = [vec![0.10f32, -0.20], vec![0.30, -0.40], vec![0.50, -0.60]];
    let mut index = HashMap::new();
    for f in &keys {
        index.insert(quantize(f, 127), (0u32, 0u32));
    }
    Learner::receive_tutor(&mut t, vec![vec![3usize]], index);
    // Ask at EVERY decision (not only on distress), and a unit large enough
    // that the handed difference is legible against one observed reward.
    let mut sched = schedule(Vec::new(), (2, 1));
    sched.on_distress_only = false;
    sched.delta_unit = 10.0;
    // Tranche 0 allows 2 on request under (2,1) on 3 — exactly the quota.
    Learner::receive_difference(&mut t, sched);
    Learner::note_reaping(&mut t, false); // one tranche lived, nothing reaped
    let o = obs();
    let legal = [0usize, 1, 2, 3];
    // Each row first learns that `0` pays a little: the pupil's own intent is
    // `0` everywhere, deterministically (no blank-row exploration, no tie).
    for f in &keys {
        Learner::observe(
            &mut t,
            Percept {
                obs: &o,
                features: f,
            },
            0,
            1.0,
            Percept {
                obs: &o,
                features: f,
            },
            true,
        );
    }
    let a1 = Learner::decide(
        &mut t,
        Percept {
            obs: &o,
            features: &keys[0],
        },
        &legal,
    );
    let a2 = Learner::decide(
        &mut t,
        Percept {
            obs: &o,
            features: &keys[1],
        },
        &legal,
    );
    let a3 = Learner::decide(
        &mut t,
        Percept {
            obs: &o,
            features: &keys[2],
        },
        &legal,
    );
    assert_eq!((a1, a2), (3, 3), "the two handed comparisons are followed");
    assert_eq!(
        a3, 0,
        "the third was declined and the pupil did NOT decide by itself: {a3}"
    );
    let c = Learner::difference(&t).unwrap();
    assert_eq!(c.answered, 2);
    assert!(
        c.declined_quota + c.declined_tranche >= 1,
        "nothing was declined: {c:?}"
    );
}

/// Five seeds read *the Difference helps whoever fails alone and hurts whoever
/// wins alone*: a preference written to a pupil that already has what the
/// master does not know is the one place H2 prescribes silence (`gap_x` high,
/// D1). The arm tells the pupil it reaps; from then on both manners are silent,
/// and the refusal is COUNTED, never absorbed. Told it no longer reaps, the
/// channel speaks again.
#[test]
fn a_comparison_is_never_written_to_whoever_reaps() {
    let mut t = Taught::new(QAgent::new(4, 11), 127);
    Learner::set_epsilon(&mut t, 0.0);
    let f1 = vec![0.10f32, -0.20];
    let f2 = vec![0.30f32, -0.40];
    let mut index = HashMap::new();
    index.insert(quantize(&f1, 127), (0u32, 0u32));
    index.insert(quantize(&f2, 127), (0u32, 0u32));
    Learner::receive_tutor(&mut t, vec![vec![3usize]], index);
    Learner::receive_difference(&mut t, schedule(Vec::new(), (2, 1)));
    Learner::note_reaping(&mut t, false); // one tranche lived, nothing reaped
    Learner::note_reaping(&mut t, true);
    let o = obs();
    let legal = [0usize, 1, 2, 3];
    let a = Learner::decide(
        &mut t,
        Percept {
            obs: &o,
            features: &f1,
        },
        &legal,
    );
    let c = Learner::difference(&t).unwrap();
    assert_eq!(
        c.answered, 0,
        "a comparison was written to a pupil that reaps"
    );
    assert_eq!(c.declined_reaping, 1, "the refusal was not counted: {c:?}");
    assert_ne!(
        a, 3,
        "the pupil followed a gesture nobody handed it — the row moved"
    );
    // Told it no longer reaps: the channel speaks on the next blank row.
    Learner::note_reaping(&mut t, false);
    let a2 = Learner::decide(
        &mut t,
        Percept {
            obs: &o,
            features: &f2,
        },
        &legal,
    );
    let c2 = Learner::difference(&t).unwrap();
    assert_eq!(
        (a2, c2.answered),
        (3, 1),
        "the channel stayed mute after the reaping ended"
    );
}

#[test]
fn a_species_without_a_row_refuses_the_channel_aloud() {
    let mut t = Taught::new(BcAgent::new(4), 127);
    Learner::receive_difference(&mut t, schedule(Vec::new(), (2, 1)));
    Learner::note_reaping(&mut t, false); // one tranche lived, nothing reaped
    assert!(Learner::difference(&t).is_none());
}
