//! **The bounds of the lesson** — can a taught learner re-quantize what it is
//! handed, or does the quantizer flatten it first?
//!
//! *the inheritor re-quantizes through ITS OWN levels — re-derivation, not
//! cloning.* The quantizer that lesson passes through **clamps to `[-1, 1]`**
//! before scaling to its levels.
//!
//! Run before any teaching figure, never after: without it, a disappointing
//! delta on the teaching bench is unattributable — an ineffective lesson, or a
//! quantizer that destroyed it?

use gatherelay::envs::gatherelay::observation::{EncodeCtx, encode_features};
use gatherelay::envs::gatherelay::{Gatherelay, GatherelayConfig, Preset};
use gatherelay::multi_agent::MultiAgentEnv;

const QUANTIZER_LO: f32 = -1.0;
const QUANTIZER_HI: f32 = 1.0;

/// Per-dimension extremes, so a failure names the dimension instead of the run.
struct Extremes {
    lo: Vec<f32>,
    hi: Vec<f32>,
}

impl Extremes {
    fn new(dim: usize) -> Self {
        Self {
            lo: vec![f32::INFINITY; dim],
            hi: vec![f32::NEG_INFINITY; dim],
        }
    }

    fn see(&mut self, v: &[f32]) {
        for (i, &x) in v.iter().enumerate() {
            if x < self.lo[i] {
                self.lo[i] = x;
            }
            if x > self.hi[i] {
                self.hi[i] = x;
            }
        }
    }

    /// Dimensions that leave the quantizer's interval, with their extreme.
    fn out_of_bounds(&self) -> Vec<(usize, f32, f32)> {
        (0..self.lo.len())
            .filter(|&i| self.lo[i] < QUANTIZER_LO || self.hi[i] > QUANTIZER_HI)
            .map(|i| (i, self.lo[i], self.hi[i]))
            .collect()
    }

    fn report(&self) -> String {
        (0..self.lo.len())
            .map(|i| format!("  dim {i:>2}: [{:+.3}, {:+.3}]", self.lo[i], self.hi[i]))
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Walk a world and encode every observation an agent would actually receive.
///
/// Actions are taken from the LEGAL set in rotation — not at random: what is
/// under test is the ENCODING's range, and a deterministic walk that reaches
/// carrying, dropping and banking covers the dimensions that only exist once an
/// agent holds a basket.
fn sweep(config: GatherelayConfig, steps: usize, ex: &mut Extremes) {
    let ctx = EncodeCtx::from_config(&config);
    let n_agents = config.n_agents;
    let mut env = Gatherelay::new(config);
    let mut obs = env.reset(Some(11));

    for t in 0..steps {
        if env.terminated() || env.truncated() {
            obs = env.reset(None);
        }
        let mut actions = std::collections::HashMap::new();
        for id in 0..n_agents {
            ex.see(&encode_features(&obs[&id], &ctx));
            let legal = env.available_actions(id);
            // Rotate through the legal set so the walk actually harvests,
            // carries and banks rather than pacing one cell.
            actions.insert(id, legal[(t + id) % legal.len()]);
        }
        obs = env.step(&actions).obs;
    }
}

/// **The lesson survives its re-quantization.**
///
/// Swept over the two extremes of the bench: `Small` (the shortest chain) and
/// `Long` (C5, `far_x = 16` — the longest, where fatigue and distance reach
/// their largest values and any unnormalised dimension would show).
#[test]
fn encoded_features_stay_inside_what_a_requantizer_accepts() {
    let dim = gatherelay::envs::gatherelay::observation::FEATURE_DIM;
    let mut ex = Extremes::new(dim);

    for preset in [Preset::Small, Preset::Long] {
        sweep(GatherelayConfig::preset(preset), 2_000, &mut ex);
    }

    // Without this the test passes VACUOUSLY: an untouched `Extremes` holds
    // `+INF` as its low and `-INF` as its high, and neither `+INF < -1.0` nor
    // `-INF > 1.0` — so a sweep that observed nothing reports no violation and
    // the assertion below is satisfied by emptiness. That is the saturated
    // predicate this very file exists to refuse, and it was in it.
    let unseen: Vec<usize> = (0..dim)
        .filter(|&i| !ex.lo[i].is_finite() || !ex.hi[i].is_finite())
        .collect();
    assert!(
        unseen.is_empty(),
        "the sweep never observed dimension(s) {unseen:?} — the bound check would \
         have passed on emptiness, not on evidence"
    );

    let out = ex.out_of_bounds();
    assert!(
        out.is_empty(),
        "{} dimension(s) leave the quantizer's [{QUANTIZER_LO}, {QUANTIZER_HI}] and would be \
         COLLAPSED onto the boundary — a taught learner would receive a flattened world, \
         silently:\n{}\n\nAll dimensions:\n{}",
        out.len(),
        out.iter()
            .map(|(i, lo, hi)| format!("  dim {i:>2}: [{lo:+.3}, {hi:+.3}]  ⟵ OUT"))
            .collect::<Vec<_>>()
            .join("\n"),
        ex.report(),
    );
}

/// A bound check that no input can violate proves nothing about the encoder; it
/// proves the checker never looks. Here a value one ULP outside the interval is
/// fed in deliberately, and `out_of_bounds` must catch it.
#[test]
fn the_bound_check_catches_a_value_that_leaves_the_interval() {
    let mut ex = Extremes::new(3);
    ex.see(&[0.0, 0.5, 1.0]);
    assert!(
        ex.out_of_bounds().is_empty(),
        "values inside the interval must not be flagged"
    );

    ex.see(&[0.0, 0.5, 1.0 + f32::EPSILON]);
    let out = ex.out_of_bounds();
    assert_eq!(
        out.len(),
        1,
        "a value one ULP above the bound went unnoticed — the check does not look"
    );
    assert_eq!(out[0].0, 2, "the check named the wrong dimension");
}
