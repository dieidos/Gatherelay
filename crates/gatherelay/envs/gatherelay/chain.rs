//! # Why this oracle, and why BEFORE writing the N-agent world
//!
//! It is this repository's own practice: *"that check cost seconds and zero
//! learners."* Before generalising the environment to N agents, price the
//! world — analytically, without a single learner running.
//!
//! `oracle_value` already gives the extreme case: a
//! hand-over at **every** cell. This module gives the general case, for any `k`,
//! and it is what makes visible the question the dyad could not ask: **how many
//! carriers, exactly?**
//!
//! # The mechanism, as the CODE does it — not as the prose summarises it
//!
//! A dropped basket crystallises its value: `GroundBasket.fruits` carries the
//! DECAYED value at drop time, and the next carrier starts from that value with
//! `d = 0`. The chain therefore **composes** the decays, one per leg:
//!
//! ```text
//! v₀ = base
//! vᵢ = round(vᵢ₋₁ · e^(−λ · legᵢ²))
//! ```

use super::decayed;

/// Splits `distance` cells into `k` legs as equal as possible.
///
/// The remainder is spread over the FIRST legs, one cell each: that is the split
/// which minimises the longest leg, hence maximises the delivered value — the
/// decay being convex in leg length.
fn legs(distance: u8, k: u8) -> Vec<u8> {
    if k == 0 || distance == 0 {
        return Vec::new();
    }
    let base = distance / k;
    let rest = distance % k;
    (0..k)
        .map(|i| base + u8::from(i < rest))
        .filter(|l| *l > 0)
        .collect()
}

/// What a chain of `k` carriers delivers to camp, from a tree `distance` cells
/// away.
///
/// `k = 1` is the solo carry; `k = distance` is the hand-over at every cell,
/// i.e. [`oracle_value`](crate::envs::gatherelay::oracle_value).
pub fn chain_oracle(base: u8, distance: u8, k: u8, lambda: f64) -> u8 {
    legs(distance, k)
        .into_iter()
        .fold(base, |v, l| decayed(v, l, lambda))
}

/// The chain length maximising delivered value, with at most `n_agents`
/// carriers available.
///
/// Returns `(k*, value)`. On a tie the **SMALLEST** `k` wins: at equal value a
/// shorter chain ties up fewer agents, and those left over can harvest
/// elsewhere. *A tie-break that is not declared is a tie-break that drifts* —
/// the lesson of commit `5492ed9`.
pub fn optimal_k(base: u8, distance: u8, n_agents: u8, lambda: f64) -> (u8, u8) {
    let kmax = n_agents.min(distance.max(1));
    (1..=kmax)
        .map(|k| (k, chain_oracle(base, distance, k, lambda)))
        .fold(
            (1, 0),
            |(bk, bv), (k, v)| if v > bv { (k, v) } else { (bk, bv) },
        )
}

/// The marginal gain of the `k`-th carrier: `value(k) − value(k−1)`.
///
/// This function was first written believing the gain **non-monotone**, with an
/// interior peak around `k = 5` for `D = 12`. That was false, and the test
/// `the_marginal_gain_does_not_peak` showed it on the first run:
/// `gains = [0, 0, 0, 0, 0, 2, 0, 3, 2, 4, 5, 8]` — it rises to the end.
///
/// The error: computing `e^(−λ(D/k)²)`, the decay of **one** leg, when the world
/// applies it to **each** of the `k` legs. The delivered value is therefore
///
/// ```text
/// base · (e^(−λ(D/k)²))^k  =  base · e^(−λ·D²/k)
/// ```
///
/// — **monotonically increasing in `k`**, asymptotic to `base`. *A decay
/// compounded `k` times over legs `k` times shorter does not behave like a
/// single decay over the average leg.*
///
/// # What this means, and what remains true
///
/// **From the VALUE side alone, the optimum is always maximal `k`**: as many
/// carriers as the world allows. There is no interior trade-off — not yet.
pub fn marginal_gain(base: u8, distance: u8, k: u8, lambda: f64) -> i32 {
    if k == 0 {
        return 0;
    }
    let here = i32::from(chain_oracle(base, distance, k, lambda));
    let before = if k == 1 {
        0
    } else {
        i32::from(chain_oracle(base, distance, k - 1, lambda))
    };
    here - before
}

#[cfg(test)]
mod tests {
    use super::*;

    const LAMBDA: f64 = 0.2;

    #[test]
    fn the_maximal_chain_is_the_existing_oracle() {
        for base in [2u8, 10, 100, 255] {
            for d in 1..=20u8 {
                assert_eq!(
                    chain_oracle(base, d, d, LAMBDA),
                    super::super::oracle_value(base, d, LAMBDA),
                    "base={base} distance={d}: the per-cell hand-over chain must return \
                     the existing oracle"
                );
            }
        }
    }

    /// `k = 1` is the solo carry: a single leg of `distance`.
    #[test]
    fn one_carrier_is_the_solo_carry() {
        for d in 0..=20u8 {
            assert_eq!(
                chain_oracle(255, d, 1, LAMBDA),
                super::decayed(255, d, LAMBDA),
                "distance={d}"
            );
        }
    }

    /// The benchmark world: far tree 6 cells away, `far_value = 255`. The solo
    /// carry returns **zero** — that is the repository's thesis, and it is
    /// checked here without a learner running.
    #[test]
    fn the_solo_carry_of_the_far_tree_returns_zero() {
        assert_eq!(
            chain_oracle(255, 6, 1, LAMBDA),
            0,
            "far solo on Small must be 0 — that is what makes the relay NECESSARY"
        );
    }

    /// Its first version asserted an INTERIOR peak of the marginal gain, on the
    /// strength of a wrong algebra — `e^(−λ(D/k)²)`, the decay of ONE leg,
    /// instead of `e^(−λD²/k)`, that of the `k` composed legs. It went red on
    /// the first run, with the figures that settle it:
    ///
    /// ```text
    /// D=12 · gains = [0, 0, 0, 0, 0, 2, 0, 3, 2, 4, 5, 8]
    /// ```
    ///
    /// *A test that confirms what one believed proves nothing; this one served
    /// exactly once, and it served against its author.*
    #[test]
    fn the_marginal_gain_does_not_peak() {
        let d = 12u8;
        let gains: Vec<i32> = (1..=d).map(|k| marginal_gain(255, d, k, LAMBDA)).collect();
        let (imax, _) = gains
            .iter()
            .enumerate()
            .max_by_key(|(_, g)| **g)
            .expect("at least one k");

        assert_eq!(
            imax as u8 + 1,
            d,
            "the marginal gain must PEAK AT THE LAST carrier — the value is \
             `base · e^(−λD²/k)`, monotone in k. gains={gains:?}"
        );
        assert!(
            gains.iter().all(|g| *g >= 0),
            "one more carrier cannot LOSE value: {gains:?}"
        );
    }

    #[test]
    fn the_optimum_is_the_smallest_maximal_k() {
        let mut previous_value = 0u8;
        for n in 1..=14u8 {
            let (k, v) = optimal_k(255, 12, n, LAMBDA);

            assert_eq!(v, chain_oracle(255, 12, k, LAMBDA), "n={n}");

            for smaller in 1..k {
                assert!(
                    chain_oracle(255, 12, smaller, LAMBDA) < v,
                    "n={n}: k={smaller} already reaches {v}, so k*={k} is not minimal"
                );
            }

            assert!(
                v >= previous_value,
                "n={n}: the value DROPPED ({previous_value} → {v})"
            );
            previous_value = v;
        }
    }

    /// More carriers never hurts VALUE (the time cost is out of model, and
    /// declared as such).
    #[test]
    fn value_grows_with_the_chain() {
        for d in 1..=20u8 {
            let mut previous = 0u8;
            for k in 1..=d {
                let v = chain_oracle(255, d, k, LAMBDA);
                assert!(
                    v >= previous,
                    "distance={d}: value DROPPED from k={} to k={k} ({previous} → {v})",
                    k - 1
                );
                previous = v;
            }
        }
    }

    /// At equal value the SHORTEST chain wins — a declared tie-break, never one
    /// that is merely suffered.
    #[test]
    fn ties_favour_the_short_chain() {
        // Over a distance of 1, every k returns the same thing.
        let (k, _) = optimal_k(255, 1, 8, LAMBDA);
        assert_eq!(k, 1, "at equal value, the smallest k");
    }

    #[test]
    #[ignore = "reading table: prints the curve, asserts nothing"]
    fn chain_table() {
        println!(
            "  D  \\ k │{}",
            (1..=12).map(|k| format!("{k:>6}")).collect::<String>()
        );
        for d in [6u8, 12, 16, 20] {
            let row: String = (1..=12u8)
                .map(|k| format!("{:>6}", chain_oracle(255, d, k, LAMBDA)))
                .collect();
            println!("  {d:<3}    │{row}");
        }
        println!();
        println!("  marginal gain of the k-th carrier, D=12:");
        for k in 1..=12u8 {
            println!(
                "    k={k:<2} value={:>3}  gain={:+}",
                chain_oracle(255, 12, k, LAMBDA),
                marginal_gain(255, 12, k, LAMBDA)
            );
        }
    }
}
