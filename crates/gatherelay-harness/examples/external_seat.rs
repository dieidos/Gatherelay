//! **THE SEVENTH SEAT, OCCUPIED** — the template a third party copies to get in.
//!
//! ```bash
//! cargo run --example external_seat --release -- C1 11
//! ```
//!
//! The `Learner` trait's doctest (`gatherelay/policies/plug.rs`) shows the LEARNER:
//! three methods, nothing else. It cannot show the WIRING, because `ExternalFactory`
//! and the bench live here, in the harness. **This is the other half, and the two
//! together are all it takes.**
//!
//! The repository knew how to SAY what the socket costs — three methods,
//! `docs/CONTRIBUTING.md` — and did not know how to SHOW it: zero `examples/`, zero
//! doctest on the trait, and the only working template was a test file
//! (`tests/plugged_learner.rs`) that no document named.
//!
//! No privilege. The factory chooses neither the world, nor the seed, nor the budget:
//! it supplies an occupant, and the bench does the rest. *That is what makes its row
//! comparable to the others — and a row that is not is not worth publishing.*

use std::sync::Arc;

use gatherelay::policies::{Instrumented, Learner, Percept};
use gatherelay_harness::cooperation::{Cell, ExternalFactory, Model, run_arm_with};

/// The learner from outside — the same one as the trait's doctest, save for one
/// detail: it carries its seed, because the bench hands it one.
///
/// It explores at random and plays the first legal move at the exam. **It learns
/// nothing**, and that is legal: a learner that ignores the signal is a CONTROL, not
/// a broken implementation. Its row will say what chance is worth on this cell — a
/// floor, and a floor is information.
struct Coinflip {
    state: u64,
}

impl Learner for Coinflip {
    fn decide(&mut self, _percept: Percept<'_>, legal: &[usize]) -> usize {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        legal[(self.state >> 33) as usize % legal.len()]
    }

    fn greedy(&mut self, _percept: Percept<'_>, legal: &[usize]) -> usize {
        legal[0]
    }

    fn observe(
        &mut self,
        _percept: Percept<'_>,
        _action: usize,
        _reward: f32,
        _next: Percept<'_>,
        _done: bool,
    ) {
    }
}

impl Instrumented for Coinflip {}

fn main() {
    let mut args = std::env::args().skip(1);
    let name = args.next().unwrap_or_else(|| "C1".to_string());
    let cell = match name.as_str() {
        "C1" => Cell::C1NearClear,
        "C2" => Cell::C2FarClear,
        "C3" => Cell::C3NearForest,
        "C4" => Cell::C4FarForest,
        "C5" => Cell::C5Composition,
        other => {
            eprintln!("unknown cell {other:?} — known: C1 … C5");
            std::process::exit(2);
        }
    };
    let seed: u64 = args.next().and_then(|s| s.parse().ok()).unwrap_or(11);

    let factory: ExternalFactory = Arc::new(|seat, seed, _village| {
        Box::new(Coinflip {
            state: seed ^ (seat as u64).wrapping_mul(0x9E37_79B9),
        })
    });

    println!("The seat from outside, occupied — {name}, seed {seed}");
    println!();
    println!(
        "{}",
        run_arm_with(Model::External, cell, seed, Some(&factory))
    );
    println!();
    println!("This figure is YOURS: this repository does not have your factory and");
    println!("   therefore cannot recompute it. An `external` row in");
    println!("   `bench/claims.tsv` FAILS the PR, and that is intended — the judge");
    println!("   certifies only what it knows how to redo.");
    println!("   Your place is claimed in `bench/targets/*.tsv`, where the `external`");
    println!("   row carries `?`: a PRE-REGISTERED hole.");
}
