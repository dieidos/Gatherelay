use crate::policies::baseline::{McAgent, QAgent, QLambdaAgent, SarsaAgent};
use crate::policies::taught::Credit;

/// The one unit a model of transmission allows (L2): a
/// comparison `up ≻ down` moves the ORDER of two actions and never the LEVEL
/// of the row. Level untouched is what keeps the channel out of P2 — the
/// regime `q0` a pupil believes of the unknown stays exactly what it was.
///
/// Read on the row's sum returned by `nudge`, before and after, on a fresh
/// key (created at `init_q`) and on a visited one — under optimistic init,
/// so that "level" is not trivially zero.
#[test]
fn a_difference_moves_the_order_and_never_the_level() {
    fn holds<C: Credit>(mut c: C, name: &str, n: usize) {
        let key: Vec<i8> = vec![3, -2, 7];
        let before = c.nudge(&key, 0, 0, 0.0).expect("this species has a row");
        let after = c.nudge(&key, 1, 2, 0.6).expect("this species has a row");
        assert!(
            (after - before).abs() < 1e-5,
            "{name}: the row's sum moved from {before} to {after} — the difference is \
             no longer at zero sum, and the pupil's level (its q0 regime) is being \
             written by the teacher"
        );
        // And the ORDER did move: `up` above `down`, and above the rest.
        let all: Vec<usize> = (0..n).collect();
        assert_eq!(
            c.greedy_among(&key, &all),
            1,
            "{name}: after `1 ≻ 2`, the greedy choice is not 1 — the difference \
             wrote nothing legible"
        );
    }
    holds(
        QAgent::<Vec<i8>>::new(4, 11).with_optimistic_init(1.0),
        "Q",
        4,
    );
    holds(
        SarsaAgent::<Vec<i8>>::new(4, 11).with_optimistic_init(1.0),
        "SARSA",
        4,
    );
    holds(
        McAgent::<Vec<i8>>::new(4, 11).with_optimistic_init(1.0),
        "MC",
        4,
    );
    holds(
        QLambdaAgent::<Vec<i8>>::new(4, 11, 0.5).with_optimistic_init(1.0),
        "Q(λ)",
        4,
    );
}

/// `up == down` writes nothing — a comparison of a thing with itself is not
/// a difference, and the row must not move by a hair for it.
#[test]
fn a_comparison_of_a_thing_with_itself_writes_nothing() {
    let mut q = QAgent::<Vec<i8>>::new(4, 11).with_optimistic_init(1.0);
    let key: Vec<i8> = vec![0];
    let before = q.nudge(&key, 2, 2, 5.0);
    let after = q.nudge(&key, 2, 2, 5.0);
    assert!((before - after).abs() < 1e-6);
    let all: Vec<usize> = (0..4).collect();
    // Every action still ties at init_q: greedy falls to the tie-break (first).
    assert_eq!(q.greedy_among(&key, &all), 0);
}
