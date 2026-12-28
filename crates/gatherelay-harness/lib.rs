pub mod bench;
pub mod cli;
pub mod cooperation;
pub mod demo;
pub mod drivers;
pub mod learners;

// The four modules `drivers/` and `learners/` absorbed kept their paths: they
// have callers in the two binaries and in twenty archived tests, and the
// discipline of every reorganisation here is that the public surface never
// moves.
pub use drivers::iql;
pub use learners::learner;
