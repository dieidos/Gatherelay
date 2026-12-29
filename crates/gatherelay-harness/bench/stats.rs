//! THE UNCERTAINTY — an IQM and its interval, and the honesty to say when
//! neither means anything.
//!
//! # Why this module exists
//!
//! The standard for cooperative MARL is written and it is not ours: independent
//! runs, an **interquartile mean** as the aggregate, and a **95 % stratified
//! bootstrap interval** around it (Gorsane et al., NeurIPS 2022; `rliable`).
//! Their survey found a third of published papers quantify no uncertainty at
//! all, and that selectively sampling maps can INVERT a ranking.
//!
//! This module carried a `deterministic` flag, derived from the cell's
//! `randomize_layout`, that SUPPRESSED the interval on `C1` and `C2`. Then the
//! campaign was read, and the per-seed relay rates on those two cells were:
//!
//! ```text
//! MC    Near+Clear (C1)   50.0 100.0 100.0 100.0 100.0
//! Q     Near+Clear (C1)    0.0   0.0 100.0 100.0 100.0
//! SARSA Far+Clear  (C2)    0.0  90.0  94.0  94.0  94.0
//! MC    Far+Clear  (C2)    0.0   0.0   0.0   0.0  94.0
//! ```
//!
//! # What is a constant here, and why each one is not naked
//!
//! - the **quartile trim** is not a choice: it is the DEFINITION of the
//!   interquartile mean. Writing `0.25` elsewhere would be a parameter; here it
//!   is the name of the statistic.
//! - the **interval width** is the domain's convention, cited above, and it is
//!   the number a reader compares against every other MARL paper.
//! - the **resample count** is a RESOLUTION, and rule 7 governs it: *resolution
//!   is a property of the instrument, never a budget granted to a competitor.*
//!   It is the same for every model by construction — it lives here, once.
//! - the bootstrap's **stream** is derived from the seed list itself, so two
//!   runs of this function on the same measurements render the same interval,
//!   and no constant decides it.

use gatherelay::rng::Rng;

/// The trim that DEFINES the interquartile mean: a quarter dropped from each
/// end. Not a tuning knob — rename the statistic if you change it.
const QUARTILE: f64 = 0.25;

/// The interval's width, in the form every MARL paper reports it.
const CONFIDENCE: f64 = 0.95;

/// How many resamples the interval is drawn from.
const RESAMPLES: usize = 10_000;

/// What one (model, cell) is worth, and how sure we are of it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Aggregate {
    /// The interquartile mean of the per-seed scores.
    pub iqm: f64,
    /// The interval's bounds. Equal to `iqm` when a single seed went in — an
    /// interval around one point is not narrow, it is absent.
    pub lo: f64,
    pub hi: f64,
    /// How many seeds went in. A reader who is told `n` can judge the interval
    /// rather than trust it.
    pub n: usize,
}

/// The interquartile mean: sort, drop a quarter from each end, average the rest.
///
/// Returns `f64::NAN` for an empty slice — an absence, never a zero. *A model
/// that ran nothing and a model that banked nothing must not print alike*, which
/// is the rule this repository already applies to a null denominator.
pub(crate) fn iqm(scores: &[f64]) -> f64 {
    if scores.is_empty() {
        return f64::NAN;
    }
    let mut v: Vec<f64> = scores.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).expect("scores are finite"));
    // The trim is a COUNT, floored — the same convention as `scipy.trim_mean`,
    // which is what `rliable` calls. At n = 5 it drops one from each end and
    // averages three; at n < 4 it drops none, and the IQM degenerates to the
    // mean. *A statistic that silently changes definition at small n is worth
    // saying out loud.*
    let k = (v.len() as f64 * QUARTILE).floor() as usize;
    let kept = &v[k..v.len() - k];
    kept.iter().sum::<f64>() / kept.len() as f64
}

/// Aggregate one cell's per-seed scores, with its interval.
pub(crate) fn aggregate(scores: &[f64], seeds: &[u64]) -> Aggregate {
    let point = iqm(scores);
    // One sample has no interval to compute — an absence, not a narrow one.
    if scores.len() < 2 {
        return Aggregate {
            iqm: point,
            lo: point,
            hi: point,
            n: scores.len(),
        };
    }

    let mut rng = Rng::seeded(seeds.iter().fold(0xcbf2_9ce4_8422_2325u64, |a, s| {
        (a ^ s).wrapping_mul(0x0000_0100_0000_01b3)
    }));

    let mut draws: Vec<f64> = Vec::with_capacity(RESAMPLES);
    let mut pick = vec![0.0f64; scores.len()];
    for _ in 0..RESAMPLES {
        for slot in pick.iter_mut() {
            *slot = scores[(rng.next_u64() % scores.len() as u64) as usize];
        }
        draws.push(iqm(&pick));
    }
    draws.sort_by(|a, b| a.partial_cmp(b).expect("resampled IQMs are finite"));

    let tail = (1.0 - CONFIDENCE) / 2.0;
    let at = |q: f64| -> f64 {
        let i = ((draws.len() - 1) as f64 * q).round() as usize;
        draws[i]
    };
    Aggregate {
        iqm: point,
        lo: at(tail),
        hi: at(1.0 - tail),
        n: scores.len(),
    }
}

impl Aggregate {
    /// One cell, rendered. An absence prints `—`; everything else prints its
    /// interval, including a zero-width one.
    pub(crate) fn render(&self) -> String {
        if self.n == 0 {
            return "—".to_string();
        }
        format!(
            "{:.1}% [{:.1}–{:.1}]",
            100.0 * self.iqm,
            100.0 * self.lo,
            100.0 * self.hi
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The two numbers the statistic is DEFINED by, on a sample small enough to
    /// check by hand.
    #[test]
    fn the_iqm_drops_a_quarter_from_each_end() {
        assert_eq!(iqm(&[1.0, 2.0, 3.0, 4.0, 5.0]), 3.0);
        // And it IGNORES an extreme that would drag a mean: the mean here is
        // 22.0, the IQM is still 3.0. *That is the property, not a side effect.*
        assert_eq!(iqm(&[1.0, 2.0, 3.0, 4.0, 100.0]), 3.0);
        // Below n = 4 the trim is empty and the IQM is the mean — declared in
        // the doc-comment rather than discovered.
        assert_eq!(iqm(&[1.0, 3.0]), 2.0);
    }

    /// An absence is not a zero, and a statistic must not invent one.
    #[test]
    fn an_empty_sample_is_not_a_zero() {
        assert!(iqm(&[]).is_nan(), "no sample is NOT a score of zero");
        let a = aggregate(&[], &[]);
        assert_eq!(a.n, 0);
        assert_eq!(a.render(), "—");
    }

    #[test]
    fn dropping_a_seed_moves_the_interval() {
        let seeds = [11u64, 42, 97, 123, 777];
        let five = [0.10, 0.30, 0.50, 0.70, 0.90];
        let four = [0.10, 0.30, 0.50, 0.70];

        let a = aggregate(&five, &seeds);
        let b = aggregate(&four, &seeds[..4]);

        assert!(
            (a.lo - b.lo).abs() > f64::EPSILON || (a.hi - b.hi).abs() > f64::EPSILON,
            "the interval did not move when the sample changed: \
             [{:.4}–{:.4}] against [{:.4}–{:.4}]",
            a.lo,
            a.hi,
            b.lo,
            b.hi
        );
    }

    /// The interval must CONTAIN its point estimate, and be a real interval.
    #[test]
    fn the_interval_brackets_the_point() {
        let a = aggregate(&[0.10, 0.30, 0.50, 0.70, 0.90], &[11, 42, 97, 123, 777]);
        assert!(a.lo <= a.iqm && a.iqm <= a.hi, "{a:?}");
        assert!(
            a.lo < a.hi,
            "a bootstrap over a varied sample must have width"
        );
    }

    #[test]
    fn the_same_measurements_render_the_same_interval() {
        let s = [0.1, 0.25, 0.4, 0.55, 0.8];
        let seeds = [11u64, 42, 97, 123, 777];
        assert_eq!(aggregate(&s, &seeds), aggregate(&s, &seeds));
    }

    /// A flat sample renders a ZERO-WIDTH interval, and that is a measurement.
    /// The flag it replaces rendered the word "deterministic" instead — a
    /// DECLARATION, taken from the world's `randomize_layout` while the quantity
    /// came from a seeded learner. The campaign refuted it in one reading:
    /// `Q` on C1 went `0.0 0.0 100.0 100.0 100.0` under that very flag.
    #[test]
    fn a_flat_sample_renders_a_zero_width_interval_not_a_word() {
        let seeds = [11u64, 42, 97, 123, 777];
        let flat = aggregate(&[0.4, 0.4, 0.4, 0.4, 0.4], &seeds);
        assert_eq!(flat.lo, flat.hi, "a flat sample has no width");
        assert!(
            (flat.iqm - 0.4).abs() < 1e-12,
            "IQM of a flat sample: {}",
            flat.iqm
        );
        assert!(
            !flat.render().contains("deterministic"),
            "the reader is told a NUMBER, never a claim about the world: {}",
            flat.render()
        );

        // And the sample that refuted the flag: same cell, same protocol, wide.
        let q_on_c1 = aggregate(&[0.0, 0.0, 1.0, 1.0, 1.0], &seeds);
        assert!(
            q_on_c1.hi > q_on_c1.lo,
            "C1 was declared exempt while carrying this: {q_on_c1:?}"
        );
    }
}
