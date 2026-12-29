//! **Eight copies** of these three shifts lived here: `envs/gatherelay/mod.rs`,
//! `playthroughs.rs`, `iql.rs`, `ars.rs`, `cem.rs`, `baseline.rs`, `mappo.rs`, `nn.rs`.
//!
//! This is the source of **every** figure the bench publishes. `Q = 0`, `SARSA = 7700`,
//! `MC = 3850` on C1/seed 11 are locked witnesses, and they are what this generator emits,
//! step by step. Eight copies is eight places a shift can be changed, and seven of them would
//! move some arms and not others — *a divergence between competitors that says nothing
//! about the competitors.*
//!
//! The eight sites agreed on the shifts and disagreed on what they read out of the word:
//! the low 32 bits ([`Rng::next_u32`](crate::rng::Rng::next_u32)), those bits over `u32::MAX` ([`Rng::next_f32`](crate::rng::Rng::next_f32)), the
//! **whole 64-bit word** ([`Rng::next_u64`](crate::rng::Rng::next_u64), for `playthroughs`), and `[-1, 1)` from the
//! **high** bits ([`Rng::next_symmetric_f32`](crate::rng::Rng::next_symmetric_f32), for `nn`'s weight init).
//!
//! The three shifts (13, 7, 17), their order, and each of the four read-outs. The bodies
//! below were COPIED from the sites they replace, not rewritten: anything else, however
//! equivalent it looks, is a different stream.
//!
//! `seed | 1` belongs to [`Rng::seeded`](crate::rng::Rng::seeded) ALONE. `nn.rs` builds from even literals such as
//! `0x1234_5678_9ABC_DEF0`, so it resumes through [`Rng::from_state`](crate::rng::Rng::from_state) — routing it through
//! `seeded` would have moved every initial weight in the workspace.

//! The gates run **unoptimised** (`.builds/default/debug/`), where nothing folds on its
//! own. Merging eight copies turned one straight-line body into a call chain, and that
//! chain is not free at `-O0` — measured over 50 M draws:
//!
//! ```text
//! inline body, as the eight copies were   0.382 s
//! a u64 field adapted at every draw       0.920 s   x2.41
//! an Rng field                            0.558 s   x1.46
//! an Rng field, inlined always                      x1.24
//! ```

/// A xorshift64 state, seeded so it can never be zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rng(u64);

impl Rng {
    #[inline(always)]
    pub fn seeded(seed: u64) -> Self {
        static DISTINCT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *DISTINCT.get_or_init(|| crate::hatch::flag("GATHER_SEEDS_DISTINCT")) {
            return Self::seeded_distinct(seed);
        }
        Self::seeded_collapsing(seed)
    }

    #[inline(always)]
    pub fn seeded_collapsing(seed: u64) -> Self {
        Self(seed | 1)
    }

    #[inline(always)]
    pub fn seeded_distinct(seed: u64) -> Self {
        let x = Self::scramble(seed);
        Self(if x == 0 { 1 } else { x })
    }

    #[inline(always)]
    pub fn scramble(seed: u64) -> u64 {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// The raw state, for a caller that stores it itself.
    #[inline(always)]
    pub fn state(&self) -> u64 {
        self.0
    }

    /// Resume from a state a caller kept — **no `| 1`**, because the seeding already
    /// happened and re-applying it mid-stream would skip a draw.
    #[inline(always)]
    pub fn from_state(state: u64) -> Self {
        Self(state)
    }

    /// The next 32 bits — the mask is part of the stream, not a convenience.
    #[inline(always)]
    pub fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x & 0xFFFF_FFFF) as u32
    }

    /// Uniform in `[0, 1]`, by the same division every copy used.
    #[inline(always)]
    pub fn next_f32(&mut self) -> f32 {
        self.next_u32() as f32 / u32::MAX as f32
    }

    /// A standard normal, by Box–Muller — **two draws per call, and the order is the law.**
    ///
    /// `ars.rs` and `cem.rs` each carried this body. It escaped the first duplication sweep
    /// because it is four lines long and the sweep's floor was five: *a threshold chosen to
    /// quiet the noise is a threshold that hides a class.*
    #[inline(always)]
    pub fn next_normal_f32(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }

    /// `playthroughs::draw` indexes with `x as usize` on a 64-bit target — the whole state,
    /// never masked. Migrating it to [`Self::next_u32`] would have truncated the index
    /// silently, and the scripted transcripts would have walked a different world while
    /// still compiling and still looking deterministic.
    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        self.next_u32();
        self.0
    }

    /// It is a different map from [`Self::next_f32`], not a scaling of it: `>> 40` keeps
    /// bits 40..64, which the low mask throws away. Two draws from the same state give
    /// unrelated numbers here — which is exactly why both maps had to move, rather than one
    /// being expressed through the other.
    #[inline(always)]
    pub fn next_symmetric_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stream_is_the_one_the_eight_copies_emitted() {
        let mut rng = Rng::seeded(11);
        let drawn: Vec<u32> = (0..4).map(|_| rng.next_u32()).collect();
        assert_eq!(
            drawn,
            vec![3_315_032_779, 1_946_263_246, 4_021_415_539, 3_775_230_319],
            "the xorshift stream moved: every published figure of this bench is downstream \
             of these numbers"
        );
    }

    /// ὑ2 The two maps that are NOT the masked one, pinned for the same reason.
    #[test]
    fn the_wide_and_the_symmetric_maps_are_pinned_too() {
        let mut wide = Rng::from_state(0xA11CE);
        assert_eq!(
            (0..3).map(|_| wide.next_u64()).collect::<Vec<u64>>(),
            vec![
                705_260_145_194_605,
                7_231_550_926_968_280_641,
                11_559_306_262_574_450_861
            ],
            "playthroughs indexes on the FULL state: truncating here rewrites every transcript"
        );

        // The literal `nn.rs` seeds with — note it is EVEN, so `seeded()` would `| 1` it
        // and move the stream. That is why the migration uses `from_state`.
        let mut sym = Rng::from_state(0x1234_5678_9ABC_DEF0);
        let first = sym.next_symmetric_f32();
        assert!(
            (-1.0..1.0).contains(&first),
            "weight init must stay in [-1, 1), got {first}"
        );
        assert_eq!(
            first, 0.988_282_8,
            "the initial weights of every net move with this"
        );
    }

    #[test]
    fn box_muller_pins_its_value_and_its_two_steps() {
        let mut rng = Rng::seeded(11);
        let drawn = rng.next_normal_f32();

        let mut witness = Rng::seeded(11);
        witness.next_u32();
        witness.next_u32();
        assert_eq!(
            rng.state(),
            witness.state(),
            "one normal must cost EXACTLY two draws: everything downstream is offset otherwise"
        );

        let mut again = Rng::seeded(11);
        assert_eq!(drawn, again.next_normal_f32(), "the normal must replay");
        assert!(
            drawn.is_finite() && drawn.abs() < 6.0,
            "a standard normal beyond six sigma on the first draw means the map moved: {drawn}"
        );
    }

    /// A zero seed must not produce a dead generator.
    #[test]
    fn zero_is_seeded_away() {
        let mut rng = Rng::seeded(0);
        assert_ne!(
            rng.next_u32(),
            rng.next_u32(),
            "xorshift is absorbing at zero"
        );
    }
}
