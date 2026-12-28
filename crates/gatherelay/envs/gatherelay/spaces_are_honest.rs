//! A space is a promise made to someone who will not read the encoder. This
//! module is what turns it into a contract: it runs the real world over every
//! preset and several seeds, and refuses one observation that does not belong
//! to the space the environment declares.

use super::observation::{
    FEATURE_DIM, FEATURE_HIGH, FEATURE_LOW, UNNORMALISED_AXIS, encode_features,
};
use super::{EncodeCtx, Gatherelay, GatherelayConfig, Preset};
use crate::multi_agent::MultiAgentEnv;
use crate::rng::Rng;
use crate::spaces::{Dtype, Space, Value};

/// The presets a published cell is built on, plus the two that only add length.
const PRESETS: [Preset; 5] = [
    Preset::Tutorial,
    Preset::Small,
    Preset::Medium,
    Preset::Full,
    Preset::Long,
];

/// The campaign's own seeds. Named here rather than imported: `BenchConfig`
/// lives in the harness, and this crate must not learn about the bench to check
/// its own contract.
const SEEDS: [u64; 5] = [11, 42, 97, 123, 777];

/// Every feature vector the world actually emits, over the presets and seeds
/// above, with a label saying where it came from.
fn observed_features() -> Vec<(String, Vec<f32>)> {
    let mut out = Vec::new();
    for preset in PRESETS {
        for seed in SEEDS {
            let config = GatherelayConfig::preset(preset);
            let ctx = EncodeCtx::from_config(&config);
            let mut env = Gatherelay::new(config);
            let mut obs = env.reset(Some(seed));
            let mut rng = Rng::seeded(seed ^ 0x5DEE_CE66);

            for _ in 0..300 {
                for (id, local) in &obs {
                    out.push((
                        format!("{preset:?}/seed {seed}/agent {id}"),
                        encode_features(local, &ctx),
                    ));
                }

                // A legal random action, drawn from the mask the trait now
                // exposes — the same path a third party takes.
                let actions = (0..env.n_agents())
                    .map(|id| {
                        let legal = env.legal_actions(id);
                        let pick = legal[(rng.next_u32() as usize) % legal.len().max(1)];
                        (id, pick)
                    })
                    .collect();

                let bundle = env.step(&actions);
                if (0..env.n_agents()).all(|id| bundle.over(id)) {
                    break;
                }
                obs = bundle.obs;
            }
        }
    }
    out
}

#[test]
fn the_declared_interval_holds_over_real_episodes() {
    let observed = observed_features();
    assert!(
        !observed.is_empty(),
        "the sweep observed nothing — it measured itself"
    );

    let env = Gatherelay::new(GatherelayConfig::preset(Preset::Small));
    let space = env.observation_space(0);

    let offenders: Vec<&str> = observed
        .iter()
        .filter(|(_, f)| !space.contains(&Value::Vector(f.clone())))
        .map(|(label, _)| label.as_str())
        .collect();

    assert!(
        offenders.is_empty(),
        "an observation left its declared space [{FEATURE_LOW}, {FEATURE_HIGH}]. \
         Either the encoder changed and the bounds did not, or a feature stopped \
         being finite.\n  {}",
        offenders.join("\n  ")
    );
}

#[test]
fn only_the_known_axis_leaves_the_normalised_band() {
    let mut strays: Vec<String> = Vec::new();
    let mut exception_high = f32::NEG_INFINITY;

    for (label, features) in observed_features() {
        for (axis, x) in features.iter().enumerate() {
            if axis == UNNORMALISED_AXIS {
                exception_high = exception_high.max(*x);
                continue;
            }
            if !(-1.0..=1.0).contains(x) {
                strays.push(format!("{label}: axis {axis} = {x}"));
            }
        }
    }
    strays.sort();
    strays.dedup();

    assert!(
        strays.is_empty(),
        "a SECOND axis left the normalised band. The interval was widened to \
         {FEATURE_HIGH} for axis {UNNORMALISED_AXIS} alone; a new stray means \
         either a real encoder defect or a new exception that must be DECLARED \
         rather than absorbed.\n  {}",
        strays.join("\n  ")
    );

    assert!(
        exception_high > 1.0,
        "axis {UNNORMALISED_AXIS} no longer leaves the band (max {exception_high}). \
         If the encoder was normalised, this exception and the widened \
         `FEATURE_HIGH` should go with it — a declared hole that has been filled \
         and left declared is the next reader's false alarm."
    );
}

#[test]
fn every_legal_action_belongs_to_the_declared_action_space() {
    for preset in PRESETS {
        let mut env = Gatherelay::new(GatherelayConfig::preset(preset));
        env.reset(Some(11));
        for id in 0..env.n_agents() {
            let space = env.action_space(id);
            assert_eq!(space, Space::discrete(env.n_actions()));
            assert_eq!(space.dtype(), Dtype::Index);

            let legal = env.legal_actions(id);
            assert!(
                !legal.is_empty(),
                "{preset:?}/agent {id}: an empty mask leaves a learner with no \
                 move, and `decide` has no way to say so"
            );
            for a in legal {
                assert!(
                    space.contains(&Value::Index(a)),
                    "{preset:?}/agent {id}: action {a} is masked LEGAL but is not \
                     in the declared space"
                );
            }
        }
    }
}

/// A shape declared once and encoded elsewhere is two numbers that must agree;
/// this is where they are made to.
#[test]
fn the_observation_space_has_the_encoders_shape() {
    let env = Gatherelay::new(GatherelayConfig::preset(Preset::Small));
    let space = env.observation_space(0);
    assert_eq!(space.shape(), &[FEATURE_DIM]);
    assert_eq!(space.flat_len(), FEATURE_DIM);
    assert_eq!(space.dtype(), Dtype::F32);
}
