//! Plays the same fixed walk on every cell and prints one replay per line. The
//! wasm package (`crates/gatherelay-wasm/golden.mjs`, and the arena Worker's
//! `test/golden.test.ts` on the vendored build) and the Python wheel
//! (`crates/gatherelay-py/tests/test_arena.py`) play the same walk through their
//! own bindings, and the guard compares the BYTES. Nothing here is frozen: the
//! three sides are run live and compared against each other.
//!
//! The walk is a test fixture, not a strategy: at tick `t`, seat `s` plays its
//! legal action number `(t + s) % n_legal`, for at most `GOLDEN_TICKS` ticks.
//!
//! ```text
//! cargo run -p gatherelay --example play_golden
//! ```

use gatherelay::play::{Cell, Game};

const GOLDEN_TICKS: usize = 120;
const GOLDEN_SEED: u64 = 11;

fn main() {
    for cell in Cell::ALL {
        let mut game = Game::new(cell, GOLDEN_SEED);
        for t in 0..GOLDEN_TICKS {
            if game.done() {
                break;
            }
            let both = game.observe_both();
            let a0 = both[0].legal[t % both[0].legal.len()].clone();
            let a1 = both[1].legal[(t + 1) % both[1].legal.len()].clone();
            game.step([a0.as_str(), a1.as_str()])
                .expect("a legal walk is never refused");
        }
        println!("{}", serde_json::to_string(&game.replay()).unwrap());
    }
}
