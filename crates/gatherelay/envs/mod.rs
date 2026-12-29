//! The environments of this crate. There is only one, and that is the point:
//! *a single gameplay, specified in depth.* The single-agent wrappers (CartPole,
//! FrozenLake, BipedalWalker) — the §6 breadth control — live in
//! `gatherelay-gym`, together with the windowing dependency only they require.

pub mod gatherelay;
