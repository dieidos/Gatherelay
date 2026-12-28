use crate::envs::gatherelay::{Action, LocalObservation};

/// Stateful relay tutor for randomized layouts. Tracks per-agent carrying
/// state across ticks to detect "just dropped" — the dropper moves toward
/// camp (does NOT self-pick-up), while the partner moves to the basket
/// and picks it up (relay). This is the stateless tutor's fundamental
/// limitation: it can't distinguish "I just dropped" from "I just arrived
/// at a basket", so both agents on the same cell always self-pick-up.
#[derive(Debug, Clone)]

pub struct RelayTutor {
    /// One slot per gatherer. A `Vec` rather than a `[_; 2]` because the
    /// relay is not dyadic by nature — only the bench was, and that is the
    /// objection the benchmark already carries against itself.
    prev_carrying: Vec<Option<(u8, u8)>>,

    carrier_id: usize,
}

impl RelayTutor {
    pub fn new() -> Self {
        Self {
            prev_carrying: Vec::new(),

            carrier_id: 0,
        }
    }

    /// Kept for callers that pass the world's economy — the tutor no longer
    /// needs it. The observation's level is ABSOLUTE (a logarithm of the fruit
    /// remaining), so re-exponentiating it recovers the worth of either tree
    /// without knowing which is which. *The scale carries the identity, so the
    /// tutor does not have to.*
    pub fn for_world(_near_value: u8, _far_value: u8) -> Self {
        Self::new()
    }

    pub fn action(&mut self, agent_id: usize, obs: &LocalObservation, _max_fatigue: u8) -> usize {
        let step_toward = |dx: i8, dy: i8| -> usize {
            if dx.unsigned_abs() >= dy.unsigned_abs() {
                if dx > 0 {
                    Action::Right as usize
                } else {
                    Action::Left as usize
                }
            } else if dy > 0 {
                Action::Down as usize
            } else {
                Action::Up as usize
            }
        };

        // Grow to fit however many hands this world has — the tutor learns
        // the team's size from the team, never from a constant.
        if self.prev_carrying.len() <= agent_id {
            self.prev_carrying.resize(agent_id + 1, None);
        }
        let was_carrying = self.prev_carrying[agent_id].is_some();

        let is_carrying = obs.carrying.is_some();

        if is_carrying {
            self.carrier_id = agent_id;
        }

        let just_dropped = was_carrying && !is_carrying && agent_id == self.carrier_id;

        // Update prev_carrying for next tick.

        self.prev_carrying[agent_id] = obs.carrying;

        // 1) Carrying: move toward camp, drop after d=1.

        //    d=1 legs preserve fruit under λ=0.2 (Demo world): 255·e^(-0.2·1)^12

        //    ≈ 19 at deposit on Full. d=3 (canon λ=ln2/16) gives 0 here.

        //    More handoffs = more cooperation, which is the point.

        if let Some((_, carried)) = obs.carrying {
            let (cx, cy) = obs.camp_dir;

            if cx == 0 && cy == 0 {
                return Action::Drop as usize;
            }

            if carried >= 1 {
                return Action::Drop as usize;
            }

            return step_toward(cx, cy);
        }

        // 2) Just dropped: move toward camp (do NOT pick up own basket).

        //    The partner will arrive and pick it up — that's the relay.

        if just_dropped {
            let (cx, cy) = obs.camp_dir;

            if cx == 0 && cy == 0 {
                return Action::Right as usize;
            }

            return step_toward(cx, cy);
        }

        // 3) Not carrying, basket on our cell: pick up (relay!).

        if let Some(&(dx, dy)) = obs
            .visible_baskets
            .iter()
            .min_by_key(|(dx, dy)| dx.unsigned_abs() as u16 + dy.unsigned_abs() as u16)
        {
            if dx == 0 && dy == 0 {
                return Action::PickUp as usize;
            }

            return step_toward(dx, dy);
        }

        // 4) Seek the NEAREST bearing tree.
        //
        // *A tutor's job is to be legible, not clever.*
        //
        // Natural rule: both agents walk to the closest tree that bears. The
        // refuge (d=2) goes first — solo-viable. Once empty, the far tree is
        // the nearest, and the relay follows from steps 1-3.
        let best = obs
            .visible_trees
            .iter()
            .filter(|(_, _, level)| *level > 0)
            .min_by_key(|(dx, dy, _)| dx.unsigned_abs() as u16 + dy.unsigned_abs() as u16)
            .map(|&(dx, dy, _)| (dx, dy));
        if let Some((dx, dy)) = best {
            if dx == 0 && dy == 0 {
                return Action::Harvest as usize;
            }

            return step_toward(dx, dy);
        }

        // 5) Nothing in view: head toward camp.

        //    When both trees are empty, going toward camp crosses dropped

        //    baskets → step 3 (pickup) triggers → relay emerges naturally.

        let (cx, cy) = obs.camp_dir;

        if cx == 0 && cy == 0 {
            return Action::Right as usize;
        }

        step_toward(cx, cy)
    }
}

impl Default for RelayTutor {
    fn default() -> Self {
        Self::new()
    }
}
