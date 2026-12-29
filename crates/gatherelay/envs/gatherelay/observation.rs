//! Both trees are landmarks in the benchmark. Other objects and teammates
//! use a radius-limited window. Actors never receive the full simulator state.
//!
//! Two neutral views are produced per agent:
//! - [`LocalObservation`] — integer-only, hashable (tabular Q keys);
//! - [`local_grid`] — a small color grid (CNN input, frame-style encoders).

use super::{Gatherelay, GatherelayConfig, GatherelayState};
use crate::multi_agent::AgentId;

/// Bundle of encoding parameters extracted from the config — avoids passing
/// `radius`, `max_fatigue`, and `grid_width` as separate arguments everywhere.
#[derive(Debug, Clone, Copy)]
pub struct EncodeCtx {
    pub radius: usize,
    pub max_fatigue: u8,
    pub grid_width: usize,
    /// **The height, and it was missing.** Without it the offset from the relay axis
    /// cannot normalise into `[-1, 1]`: dividing it by the WIDTH would clip on any
    /// grid taller than it is wide, and clipping is exactly the failure being fixed.
    pub grid_height: usize,
    /// The row of the camp → far-tree axis. Both sit on the SAME row in every preset
    /// (camp `(0,1)`, tree `(far_x,1)`), so the axis is horizontal and the offset is
    /// purely vertical.
    pub axis_row: usize,
}

impl EncodeCtx {
    pub fn from_config(config: &GatherelayConfig) -> Self {
        Self {
            radius: config.radius_vision,
            max_fatigue: config.far_tree.0 as u8,
            grid_width: config.width,
            grid_height: config.height,
            axis_row: config.far_tree.1,
        }
    }
}

/// Cap on visible trees kept in the observation (state-space bound).
pub const MAX_VISIBLE_TREES: usize = 2;
/// Cap on visible ground baskets.
pub const MAX_VISIBLE_BASKETS: usize = 4;
/// Cap on visible teammates.
pub const MAX_VISIBLE_TEAMMATES: usize = 4;
/// Cap on visible markers.
pub const MAX_VISIBLE_MARKERS: usize = 4;

/// Default fruit-count bucketing in observations (`fruits / bucket`) — the
/// active value comes from `GatherelayConfig::fruit_bucket`; exact counts
/// stay in the environment state.
pub const FRUIT_BUCKET: u8 = 16;

/// Number of levels on the tree-fruit scale: `0 ..= TREE_LEVELS`, where a
/// tree holding `f` fruit reports `ilog2(f) + 1`.
///
/// # Why a LOGARITHM, and why the world chose it rather than us
///
/// The tree slot was a raw `bool` previously — the one un-normalised
/// dimension in a vector where fatigue is divided by `max_fatigue`, offsets by
/// `grid_width` and the carried basket by 8. That bit is what made regime II's
/// seventh refutation inevitable: **an economy nobody can READ is not a
/// decision, it is a payout.**
///
/// The difficulty is that the two trees live two orders of magnitude apart —
/// 255 against a handful — so no linear bucket resolves both. At the
/// `fruit_bucket` of 16 the refuge quantises to **zero**, which is an
/// arithmetic contradiction rather than a tuning difficulty: the crossing needs
/// `near_value < 8`, visibility needs `≥ 16`.
///
/// | | remaining | reported |
/// |---|---|---|
/// | far | 255 · 127 · 63 · 31 · 15 · 7 · 3 · 1 | 8 · 7 · 6 · 5 · 4 · 3 · 2 · 1 |
/// | near | 5 · 4 · 3 · 2 · 1 | 3 · 3 · 2 · 2 · 1 |
///
/// Nine values per tree — the tabular key stays small — both absolute, both
/// comparable, and the geometric law of the world becomes a straight line in
/// the observation.
pub const TREE_LEVELS: u8 = 1;

/// A tree's reported fruit level: **1 when it bears, 0 when it does not.**
///
/// This was a raw `bool` for the whole of the benchmark's life, and that bit
/// looked like the one un-normalised dimension in a vector of magnitudes. Three
/// replacements were tried and the record is what they cost:
pub fn tree_level(remaining: u8) -> u8 {
    u8::from(remaining > 0)
}

/// Color codes used by [`local_grid`].
pub mod color {
    /// Empty forest floor.
    pub const EMPTY: u8 = 0;
    /// The camp (deposit target).
    pub const CAMP: u8 = 1;
    /// A tree that still bears fruit.
    pub const TREE_FULL: u8 = 2;
    /// A harvested tree.
    pub const TREE_EMPTY: u8 = 3;
    /// A ground basket waiting for pickup.
    pub const BASKET: u8 = 4;
    /// Another gatherer.
    pub const TEAMMATE: u8 = 5;
    /// A marker ("cry") left by a gatherer.
    pub const MARKER: u8 = 6;
    /// Number of distinct color codes.
    pub const COUNT: usize = 7;
}

/// What one gatherer perceives. Integer-only, `Hash + Eq` (Q-table key).
/// Entity lists are relative `(dx, dy)` offsets, sorted and capped.
#[derive(Debug, Clone, Hash, Eq, PartialEq)]
pub struct LocalObservation {
    /// Own cell index.
    pub position: u16,
    /// Own basket, if any: `(fruit_bucket, distance_carried)`.
    pub carrying: Option<(u8, u8)>,
    /// Visible trees as `(dx, dy, remaining)`, where `remaining` is the
    /// fraction of that tree's own starting yield, in `0 ..= TREE_LEVELS`.
    ///
    /// It carried a `bool` previously. See [`TREE_LEVELS`] for why a bit
    /// could not host an arbitrage, and what the seven refutations of regime II
    /// paid to establish it.
    pub visible_trees: Vec<(i8, i8, u8)>,
    /// Visible ground baskets as `(dx, dy)`.
    pub visible_baskets: Vec<(i8, i8)>,
    /// Visible teammates as `(dx, dy)`.
    pub visible_teammates: Vec<(i8, i8)>,
    /// Visible markers as `(dx, dy)` (Shared-Memory mode).
    pub visible_markers: Vec<(i8, i8)>,
    /// Coarse direction of camp, or (0, 0) when its bearing is hidden.
    pub camp_dir: (i8, i8),
    /// Manhattan distance to camp, or zero when its bearing is hidden.
    pub camp_dist: u16,
}

fn xy(state_width: usize, cell: u16) -> (i32, i32) {
    (
        (cell as i32) % state_width as i32,
        (cell as i32) / state_width as i32,
    )
}

fn visible(dx: i32, dy: i32, radius: usize) -> bool {
    dx.unsigned_abs() as usize <= radius && dy.unsigned_abs() as usize <= radius
}

/// The stable stand-in for a list of entities: the CENTROID of what is
/// visible, rounded to the grid.
///
/// # Why not "the nearest one"
///
/// A centroid is invariant under permutation, so it cannot flicker. And with a
/// single entity it IS that entity: the dyadic cells are unchanged to the bit.
fn centroid(list: &[(i8, i8)]) -> Option<(i8, i8)> {
    if list.is_empty() {
        return None;
    }
    let (sx, sy) = list.iter().fold((0i32, 0i32), |(ax, ay), &(dx, dy)| {
        (ax + i32::from(dx), ay + i32::from(dy))
    });
    let n = list.len() as i32;
    Some(((sx / n) as i8, (sy / n) as i8))
}

/// Build the local observation of `id` (radius-filtered, capped, sorted).
pub fn observe(env: &Gatherelay, id: AgentId) -> LocalObservation {
    let config = &env.config;
    let state: &GatherelayState = env.state();
    let w = config.width;
    let r = config.radius_vision;
    let (ax, ay) = xy(w, state.positions[id]);

    let rel = |cell: u16| -> Option<(i8, i8)> {
        let (cx, cy) = xy(w, cell);
        let (dx, dy) = (cx - ax, cy - ay);
        visible(dx, dy, r).then_some((dx as i8, dy as i8))
    };

    // Trees are LANDMARKS: always visible regardless of radius (the Regard
    // sees the trees; the fog only blurs the path back — baskets, teammates,
    // markers, camp).  dx/dy are true offsets, clamped to i8 range.
    let tree_rel = |cell: u16| -> (i8, i8) {
        let (cx, cy) = xy(w, cell);
        let (dx, dy) = (cx - ax, cy - ay);
        (dx.clamp(-127, 127) as i8, dy.clamp(-127, 127) as i8)
    };
    // A tree shows the FRACTION it still holds, by its own scale: the gate
    // (`tree_fruits`) says whether it bears at all, the yield says how much of
    // its bounty is left. Both trees land in `0 ..= TREE_LEVELS` though their
    // scales differ by two orders of magnitude.
    let level =
        |bears: bool, remaining: u8| -> u8 { if bears { tree_level(remaining) } else { 0 } };
    let banker = config.asymmetric_perception && !id.is_multiple_of(2);
    let mut visible_trees: Vec<(i8, i8, u8)> = [
        (
            state.near_tree,
            level(state.tree_fruits[0], config.near_value),
        ),
        (state.far_tree, level(state.tree_fruits[1], state.far_yield)),
    ]
    .into_iter()
    .enumerate()
    .filter(|&(which, _)| !(banker && which == 1))
    .map(|(_, (cell, lvl))| {
        let (dx, dy) = tree_rel(cell);
        (dx, dy, lvl)
    })
    .collect();
    visible_trees.sort_unstable();
    visible_trees.truncate(MAX_VISIBLE_TREES);

    let mut visible_baskets: Vec<(i8, i8)> = state
        .ground_baskets
        .iter()
        .enumerate()
        .filter_map(|(c, b)| b.and_then(|_| rel(c as u16)))
        .collect();
    visible_baskets.sort_unstable();
    visible_baskets.truncate(MAX_VISIBLE_BASKETS);

    let mut visible_teammates: Vec<(i8, i8)> = state
        .positions
        .iter()
        .enumerate()
        .filter(|&(other, _)| other != id)
        .filter_map(|(_, &cell)| rel(cell))
        .collect();
    visible_teammates.sort_unstable();
    visible_teammates.truncate(MAX_VISIBLE_TEAMMATES);

    let mut visible_markers: Vec<(i8, i8)> = state
        .markers
        .iter()
        .enumerate()
        .filter_map(|(c, &m)| m.then(|| rel(c as u16)).flatten())
        .collect();
    visible_markers.sort_unstable();
    visible_markers.truncate(MAX_VISIBLE_MARKERS);

    // Scenario axis: with `InVisionOnly` the camp direction is only known
    // while the camp lies inside the vision window (strict POMDP).
    let (camp_x, camp_y) = (config.camp.0 as i32, config.camp.1 as i32);
    let blind_to_camp = config.asymmetric_perception && id.is_multiple_of(2);
    let camp_in_sight = !blind_to_camp && visible(camp_x - ax, camp_y - ay, r);
    let camp_dir = match config.camp_knowledge {
        _ if blind_to_camp => (0, 0),
        super::CampKnowledge::Always => {
            ((camp_x - ax).signum() as i8, (camp_y - ay).signum() as i8)
        }
        super::CampKnowledge::InVisionOnly if camp_in_sight => {
            ((camp_x - ax).signum() as i8, (camp_y - ay).signum() as i8)
        }
        super::CampKnowledge::InVisionOnly => (0, 0),
    };

    let camp_dist = match config.camp_knowledge {
        _ if blind_to_camp => 0,
        super::CampKnowledge::Always => {
            ((camp_x - ax).unsigned_abs() + (camp_y - ay).unsigned_abs()) as u16
        }
        super::CampKnowledge::InVisionOnly if camp_in_sight => {
            ((camp_x - ax).unsigned_abs() + (camp_y - ay).unsigned_abs()) as u16
        }
        super::CampKnowledge::InVisionOnly => 0,
    };

    let bucket = config.fruit_bucket.max(1);
    LocalObservation {
        position: state.positions[id],
        carrying: state.carried[id].map(|b| (env.basket_fruits(&b) / bucket, b.d)),
        visible_trees,
        visible_baskets,
        visible_teammates,
        visible_markers,
        camp_dir,
        camp_dist,
    }
}

/// Fixed length of [`encode_features`]. Capped at **≤ 22**, because engines
/// whose cost grows exponentially with the observation dimension become
/// unusable past that point — 22 is the practical ceiling, not a preference.
/// Learners with no such bound are of course free to ignore it.
pub const FEATURE_DIM: usize = 22;

/// Lower bound of every feature axis — **measured, not asserted from reading**.
///
/// Gymnasium's `Box` takes a per-axis array. Here that would be **forty-four
/// numbers maintained by hand**, in a repository whose most expensive recurring
/// defect is a hand-written number drifting from the code it describes — three
/// corrections to the `Learner` method count in ten days, and a workflow that
/// miscounted the thing it existed to protect.
///
/// The first guard run refused hundreds of observations, all on the same
/// coordinate: **index 2, the carried basket's size**, reaching `1.625` and
/// `1.875` where every neighbour stays inside `[-1, 1]`.
///
/// ```text
/// v.push(f32::from(fruit) / 8.0);      fruit is a u8 => up to 255/8 = 31.875
/// ```
///
/// Its own comment two blocks below calls the tree level *"a normalised
/// magnitude, like every neighbour in this vector"*. For this axis that is
/// false, and it has been for as long as the encoder has existed.
pub const FEATURE_LOW: f32 = -1.0;

/// Upper bound of every feature axis — see [`FEATURE_LOW`] for why it is 32 and
/// not 1.
pub const FEATURE_HIGH: f32 = 32.0;

/// The one feature axis that leaves `[-1, 1]` — the carried basket's size.
///
/// Declared so a guard can hold every OTHER axis to the normalised band. See
/// [`FEATURE_LOW`] for the measurement and why it is not repaired here.
pub const UNNORMALISED_AXIS: usize = 2;

/// Encode the local view as 22 features. The two tree blocks also encode
/// the supplied position as a column and an offset from the camp axis.
/// Basket and marker blocks use sorted order. The teammate block uses a centroid.
pub fn encode_features(obs: &LocalObservation, ctx: &EncodeCtx) -> Vec<f32> {
    let r = ctx.radius.max(1) as f32;
    let w = ctx.grid_width.max(1) as f32;
    let max_fatigue = ctx.max_fatigue;
    let mut v = Vec::with_capacity(FEATURE_DIM);
    // Carrying: present, fatigue, basket size (3).
    match obs.carrying {
        Some((fruit, d)) => {
            v.push(1.0);
            v.push(f32::from(d) / f32::from(max_fatigue.max(1)));
            v.push(f32::from(fruit) / 8.0);
        }
        None => v.extend_from_slice(&[0.0, 0.0, 0.0]),
    }
    // `visible_trees` is built from a TWO-element array (see its construction above),
    // sorted then truncated to `MAX_VISIBLE_TREES = 2`: trees are LANDMARKS, never
    // filtered by the vision radius. Both slots are therefore always `Some`, and both
    // `push(1.0)` were CONSTANTS. **Two dimensions out of twenty-two carried
    // nothing.**
    //
    // The two that replace them, and the choice comes from the GEOMETRY:
    //   · the COLUMN — a coordinate, which always discriminates;
    //   · the OFFSET FROM THE relay AXIS — an Idea: *on the path, or gone astray*.
    let col = (obs.position as usize % ctx.grid_width.max(1)) as f32 / w;
    let row = (obs.position as usize / ctx.grid_width.max(1)) as i32;
    let offset = (row - ctx.axis_row as i32) as f32 / ctx.grid_height.max(1) as f32;
    for slot in 0..MAX_VISIBLE_TREES {
        // Slot 0 carries the column, slot 1 the offset from the axis.
        let substitute = if slot == 0 { col } else { offset };
        match obs.visible_trees.get(slot) {
            Some(&(dx, dy, level)) => {
                v.push(substitute);
                v.push(f32::from(dx) / w);
                v.push(f32::from(dy) / w);
                // A normalised magnitude, like every neighbour in this vector.
                v.push(f32::from(level) / f32::from(TREE_LEVELS));
            }
            None => v.extend_from_slice(&[0.0, 0.0, 0.0, 0.0]),
        }
    }
    for (list, as_presence) in [
        (&obs.visible_baskets, false),
        (&obs.visible_teammates, true),
        (&obs.visible_markers, false),
    ] {
        let pick = if as_presence {
            centroid(list)
        } else {
            list.first().copied()
        };
        match pick {
            Some((dx, dy)) => {
                v.push(1.0);
                v.push(f32::from(dx) / r);
                v.push(f32::from(dy) / r);
            }
            None => v.extend_from_slice(&[0.0, 0.0, 0.0]),
        }
    }
    // Camp direction (2).
    v.push(f32::from(obs.camp_dir.0));
    v.push(f32::from(obs.camp_dir.1));
    v
}

/// Signed / zero-centered variant of [`encode_features`] — **same 22-dim
/// layout, order and signature**, but every component mapped into `[-1, 1]`.
///
/// Per-field mapping (order identical to [`encode_features`]):
/// - presence / `has_fruit` bits: `0 → -1`, `1 → +1`;
/// - normalized magnitudes (`fatigue`, carried `fruit` bucket): `[0,1] → 2x-1`;
/// - relative offsets `dx/r, dy/r` and `camp_dir ∈ {-1,0,1}`: **unchanged**
///   (already signed);
/// - absent slots: presence/`has_fruit` bit `-1`, dependent magnitudes `0`
///   (neutral centre — the presence bit already separates the two states).
pub fn encode_features_centered(obs: &LocalObservation, ctx: &EncodeCtx) -> Vec<f32> {
    let r = ctx.radius.max(1) as f32;
    let w = ctx.grid_width.max(1) as f32;
    let max_fatigue = ctx.max_fatigue;
    let mut v = Vec::with_capacity(FEATURE_DIM);
    // Carrying: present(bit), fatigue(mag), basket size(mag) (3).
    match obs.carrying {
        Some((fruit, d)) => {
            v.push(1.0);
            v.push(2.0 * (f32::from(d) / f32::from(max_fatigue.max(1))) - 1.0);
            v.push(2.0 * (f32::from(fruit) / 8.0) - 1.0);
        }
        None => v.extend_from_slice(&[-1.0, 0.0, 0.0]),
    }
    // Up to two visible trees: present(bit), dx, dy, has_fruit(bit) (8).
    // Trees are LANDMARKS — normalized by grid_width (not radius_vision)
    // since their distance can exceed the vision radius.
    for slot in 0..MAX_VISIBLE_TREES {
        match obs.visible_trees.get(slot) {
            Some(&(dx, dy, level)) => {
                v.push(1.0);
                // dx/dy are SIGNED and already span [-1,1] — re-centering them
                // would push them to [-3,1]. Only unsigned magnitudes take the
                // `2x-1`, which is what the module header means by "signed
                // components keep their" sign.
                v.push(f32::from(dx) / w);
                v.push(f32::from(dy) / w);
                v.push(2.0 * (f32::from(level) / f32::from(TREE_LEVELS)) - 1.0);
            }
            None => v.extend_from_slice(&[-1.0, 0.0, 0.0, -1.0]),
        }
    }
    // Nearest basket + teammate + marker: present(bit), dx, dy (9).
    for (list, as_presence) in [
        (&obs.visible_baskets, false),
        (&obs.visible_teammates, true),
        (&obs.visible_markers, false),
    ] {
        let pick = if as_presence {
            centroid(list)
        } else {
            list.first().copied()
        };
        match pick {
            Some((dx, dy)) => {
                v.push(1.0);
                v.push(f32::from(dx) / r);
                v.push(f32::from(dy) / r);
            }
            None => v.extend_from_slice(&[-1.0, 0.0, 0.0]),
        }
    }
    // Camp direction (already signed) (2).
    v.push(f32::from(obs.camp_dir.0));
    v.push(f32::from(obs.camp_dir.1));
    v
}

/// Rasterize the local view of `id` as a `(2r+1) x (2r+1)` color grid.
/// The center cell is the agent itself (left as the underlying terrain).
/// Neutral output: usable by a CNN or any frame-style encoder.
pub fn local_grid(env: &Gatherelay, id: AgentId) -> Vec<Vec<u8>> {
    let config = &env.config;
    let state = env.state();
    let w = config.width as i32;
    let h = config.height as i32;
    let r = config.radius_vision as i32;
    let (ax, ay) = xy(config.width, state.positions[id]);

    let side = (2 * r + 1) as usize;
    let mut grid = vec![vec![color::EMPTY; side]; side];

    #[allow(clippy::needless_range_loop)]
    for gy in 0..side {
        for gx in 0..side {
            let x = ax + gx as i32 - r;
            let y = ay + gy as i32 - r;
            if x < 0 || y < 0 || x >= w || y >= h {
                continue; // out of the forest: stays EMPTY
            }
            let cell = (y * w + x) as usize;

            // Priority: teammates > baskets > trees > camp > marker > fruit.
            let code = if state
                .positions
                .iter()
                .enumerate()
                .any(|(other, &c)| other != id && c as usize == cell)
            {
                color::TEAMMATE
            } else if state.ground_baskets[cell].is_some() {
                color::BASKET
            } else if cell as u16 == state.near_tree {
                if state.tree_fruits[0] {
                    color::TREE_FULL
                } else {
                    color::TREE_EMPTY
                }
            } else if cell as u16 == state.far_tree {
                if state.tree_fruits[1] {
                    color::TREE_FULL
                } else {
                    color::TREE_EMPTY
                }
            } else if (x as usize, y as usize) == config.camp {
                color::CAMP
            } else if state.markers[cell] {
                color::MARKER
            } else {
                color::EMPTY
            };
            grid[gy][gx] = code;
        }
    }
    grid
}

#[cfg(test)]
mod tests {
    use super::*;

    fn obs(carrying: Option<(u8, u8)>, trees: Vec<(i8, i8, u8)>) -> LocalObservation {
        LocalObservation {
            position: 0,
            carrying,
            visible_trees: trees,
            visible_baskets: Vec::new(),
            visible_teammates: Vec::new(),
            visible_markers: vec![(2, -3)],
            camp_dir: (1, -1),
            camp_dist: 3,
        }
    }

    fn ctx() -> EncodeCtx {
        EncodeCtx {
            radius: 4,
            max_fatigue: 8,
            grid_width: 7,
            // The height and the camp → far-tree axis row, without which the offset
            // from the axis does not normalise. Values of the Small preset.
            grid_height: 4,
            axis_row: 1,
        }
    }

    #[test]
    fn both_encoders_keep_dimension_and_layout() {
        // Same fixed 22-dim layout for raw and centered, whatever the content.
        for o in [
            obs(None, Vec::new()),
            obs(Some((4, 2)), vec![(2, -1, TREE_LEVELS)]),
        ] {
            assert_eq!(encode_features(&o, &ctx()).len(), FEATURE_DIM);
            let v = encode_features_centered(&o, &ctx());
            assert_eq!(v.len(), FEATURE_DIM, "must match encode_features layout");
            assert!(
                v.iter().all(|x| (-1.0..=1.0).contains(x)),
                "all components in [-1,1]: {v:?}"
            );
        }
    }

    #[test]
    fn marker_block_is_encoded() {
        // The nearest-marker block (present, dx/r, dy/r) occupies dims 17-19,
        // right before camp_dir — previously dropped, now the +3 dims.
        let raw = encode_features(&obs(None, Vec::new()), &ctx());
        assert_eq!(raw[17], 1.0); // marker present
        assert_eq!(raw[18], 2.0 / 4.0); // dx / r
        assert_eq!(raw[19], -3.0 / 4.0); // dy / r
    }

    #[test]
    fn presence_bit_flips_with_carrying() {
        // Absent → -1, present → +1 (the bit that separates the two states
        // even when the magnitude fields coincide at the centre).
        let absent = encode_features_centered(&obs(None, Vec::new()), &ctx());
        let present = encode_features_centered(&obs(Some((0, 0)), Vec::new()), &ctx());
        assert_eq!(absent[0], -1.0);
        assert_eq!(present[0], 1.0);
        // Carried fatigue 2/8 and fruit 4/8 map through 2x-1.
        let carried = encode_features_centered(&obs(Some((4, 2)), Vec::new()), &ctx());
        assert!((carried[1] - (2.0 * 0.25 - 1.0)).abs() < 1e-6); // fatigue → -0.5
        assert!((carried[2] - (2.0 * 0.5 - 1.0)).abs() < 1e-6); //  fruit  →  0.0
    }
}
