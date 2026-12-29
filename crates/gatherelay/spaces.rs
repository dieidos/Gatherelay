//! [`Space::Interval`] carries ONE pair of bounds for the whole vector rather
//! than a per-axis array. That is deliberate: 22 axes would mean **44 numbers
//! maintained by hand**, in a repository whose most expensive recurring defect
//! is exactly that — a hand-written number drifting from the code it describes.
//!
//! Gymnasium's `check_env` asserts that the observation actually returned lies
//! inside the space actually declared. That single assertion catches the whole
//! family of defects where an encoder is changed and its declaration is not —
//! which is the same family as the drifting counts, moved one floor down into
//! the numbers.
//!
//! Spaces are asked once, at set-up. Nothing here needs to be fast, and nothing
//! here is allowed to allocate inside a step. **The legal-action mask is the
//! exception** — it is produced every tick — and it deliberately does NOT live
//! here: see [`crate::multi_agent::MultiAgentEnv::legal_actions`].

use crate::rng::Rng;

/// What a space is made of, in the sense NumPy means it.
///
/// Two, because the two spaces have two. `Discrete` indexes; `Interval` holds
/// magnitudes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    /// A non-negative index — `int64` on the Python side.
    Index,
    /// A 32-bit float — `float32` on the Python side.
    F32,
}

/// One value drawn from, or offered to, a [`Space`].
///
/// The enum exists so `sample` and `contains` have ONE signature each. Two
/// method pairs — one per space kind — would let a caller ask a `Discrete`
/// whether it contains a vector, and get a compile-time-plausible, run-time
/// meaningless answer.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// An action index.
    Index(usize),
    /// A feature vector.
    Vector(Vec<f32>),
}

/// A declared space: what a caller may send, and what it will receive.
#[derive(Debug, Clone, PartialEq)]
pub enum Space {
    /// The integers `0..n`. Gymnasium calls it `Discrete(n)`.
    Discrete {
        /// How many distinct actions.
        n: usize,
    },
    /// `dims`-shaped floats, each within `[low, high]`. Gymnasium calls it
    /// `Box(low, high, shape)`.
    Interval {
        /// Lower bound, shared by every axis — see the module header.
        low: f32,
        /// Upper bound, shared by every axis.
        high: f32,
        /// The shape, outermost first. One dimension today.
        dims: Vec<usize>,
    },
}

impl Space {
    /// `0..n`.
    pub fn discrete(n: usize) -> Self {
        Space::Discrete { n }
    }

    /// A flat vector of `len` floats within `[low, high]`.
    pub fn interval(low: f32, high: f32, len: usize) -> Self {
        Space::Interval {
            low,
            high,
            dims: vec![len],
        }
    }

    /// The shape, NumPy-style. A `Discrete` is a scalar, so its shape is empty —
    /// which is what `gymnasium.spaces.Discrete(n).shape` also reports.
    pub fn shape(&self) -> &[usize] {
        match self {
            Space::Discrete { .. } => &[],
            Space::Interval { dims, .. } => dims,
        }
    }

    /// What a buffer of this space is made of.
    pub fn dtype(&self) -> Dtype {
        match self {
            Space::Discrete { .. } => Dtype::Index,
            Space::Interval { .. } => Dtype::F32,
        }
    }

    /// How many numbers one element occupies once flattened.
    pub fn flat_len(&self) -> usize {
        match self {
            Space::Discrete { .. } => 1,
            Space::Interval { dims, .. } => dims.iter().product(),
        }
    }

    /// **Does this value belong to this space?**
    pub fn contains(&self, value: &Value) -> bool {
        match (self, value) {
            (Space::Discrete { n }, Value::Index(i)) => i < n,
            (Space::Interval { low, high, dims }, Value::Vector(v)) => {
                v.len() == dims.iter().product::<usize>()
                    && v.iter().all(|x| x.is_finite() && *x >= *low && *x <= *high)
            }
            // A kind mismatch is not "outside the space", it is a different
            // question entirely — and answering `false` is the honest reply to a
            // caller that asked the wrong one.
            _ => false,
        }
    }

    /// A uniform draw.
    pub fn sample(&self, rng: &mut Rng) -> Value {
        match self {
            Space::Discrete { n } => Value::Index((rng.next_u32() as usize) % (*n).max(1)),
            Space::Interval { low, high, dims } => {
                let len = dims.iter().product::<usize>();
                let span = high - low;
                Value::Vector((0..len).map(|_| low + rng.next_f32() * span).collect())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discrete_contains_its_own_indices_and_nothing_else() {
        let s = Space::discrete(8);
        assert!(s.contains(&Value::Index(0)));
        assert!(s.contains(&Value::Index(7)));
        assert!(
            !s.contains(&Value::Index(8)),
            "the upper bound is EXCLUSIVE"
        );
        assert!(s.shape().is_empty(), "a Discrete is a scalar");
        assert_eq!(s.dtype(), Dtype::Index);
    }

    #[test]
    fn an_interval_refuses_the_wrong_length() {
        let s = Space::interval(-1.0, 1.0, 3);
        assert!(s.contains(&Value::Vector(vec![0.0, 0.5, -0.5])));
        assert!(
            !s.contains(&Value::Vector(vec![0.0, 0.5])),
            "a short vector is not a member — this is the check that catches an \
             encoder changed without its declaration"
        );
    }

    #[test]
    fn an_interval_refuses_what_leaves_it() {
        let s = Space::interval(-1.0, 1.0, 2);
        assert!(!s.contains(&Value::Vector(vec![1.5, 0.0])));
        assert!(!s.contains(&Value::Vector(vec![0.0, f32::NAN])));
        assert!(!s.contains(&Value::Vector(vec![0.0, f32::INFINITY])));
    }

    #[test]
    fn a_kind_mismatch_is_refused_rather_than_coerced() {
        assert!(!Space::discrete(4).contains(&Value::Vector(vec![1.0])));
        assert!(!Space::interval(0.0, 1.0, 1).contains(&Value::Index(0)));
    }

    #[test]
    fn every_sample_belongs_to_the_space_it_came_from() {
        let mut rng = Rng::seeded(11);
        for space in [Space::discrete(8), Space::interval(-1.0, 1.0, 22)] {
            for _ in 0..512 {
                let v = space.sample(&mut rng);
                assert!(space.contains(&v), "{space:?} produced {v:?}");
            }
        }
    }

    #[test]
    fn sampling_is_reproducible_from_a_seed() {
        let space = Space::interval(-1.0, 1.0, 4);
        let draw = |seed| {
            let mut rng = Rng::seeded(seed);
            (0..8).map(|_| space.sample(&mut rng)).collect::<Vec<_>>()
        };
        assert_eq!(draw(11), draw(11));
        assert_ne!(
            draw(11),
            draw(42),
            "two seeds that agree would mean no draw"
        );
    }
}
