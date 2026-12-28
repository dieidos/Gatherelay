//! WHERE they play — the five cells, and the world each one configures.
//!
//! C1 through C4 cross distance and visibility. C5 keeps C4's visibility
//! and layout sampling with a fixed far-tree distance of sixteen steps.

use gatherelay::envs::gatherelay::{GatherelayConfig, Preset, Scenario};
use gatherelay::play;

#[derive(Clone, Copy, PartialEq, Eq)]

pub enum Cell {
    C1NearClear,

    C2FarClear,

    C3NearForest,

    C4FarForest,

    /// REGIME II — the LONG CHAIN. C4's world with `far_x = 16` instead of
    /// 12: eight hand-overs where there were six, and nothing else changed.
    C5Composition,
}

impl Cell {
    pub(crate) fn world(self) -> play::Cell {
        match self {
            Cell::C1NearClear => play::Cell::C1NearClear,
            Cell::C2FarClear => play::Cell::C2FarClear,
            Cell::C3NearForest => play::Cell::C3NearForest,
            Cell::C4FarForest => play::Cell::C4FarForest,
            Cell::C5Composition => play::Cell::C5Composition,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        self.world().name()
    }

    pub(crate) fn preset(self) -> Preset {
        self.world().preset()
    }

    pub(crate) fn scenario(self) -> Scenario {
        self.world().scenario()
    }

    pub(crate) fn uses_reactive_tutor(self) -> bool {
        matches!(
            self,
            Cell::C3NearForest | Cell::C4FarForest | Cell::C5Composition
        )
    }

    pub(crate) fn preset_slug(self) -> &'static str {
        match self.preset() {
            Preset::Small => "small",

            Preset::Medium => "medium",

            Preset::Full => "full",

            _ => "custom",
        }
    }

    pub(crate) fn scenario_slug(self) -> &'static str {
        match self.scenario() {
            Scenario::Classic => "classic",

            Scenario::Strict => "strict",

            Scenario::Generalization => "generalization",

            Scenario::Composition => "composition",
        }
    }

    pub(crate) fn config(self) -> GatherelayConfig {
        self.world().config()
    }

    pub(crate) fn tabular_demos(self) -> usize {
        super::config::tabular_demos(if matches!(self.preset(), Preset::Full | Preset::Long) {
            300
        } else {
            super::config::TABULAR_DEMOS
        })
    }

    pub(crate) fn tabular_episodes(self) -> usize {
        super::config::tabular_episodes(
            if matches!(self, Cell::C4FarForest | Cell::C5Composition) {
                100
            } else {
                super::config::TABULAR_EPISODES
            },
        )
    }

    pub(crate) fn demos(self) -> usize {
        if self.uses_reactive_tutor() {
            super::config::RISEN_LEARNING_DEMOS_GEN
        } else if self.preset() == Preset::Full {
            50
        } else {
            super::config::RISEN_LEARNING_DEMOS
        }
    }
}

/// The five cells, in the order every column of the matrix follows.
pub(crate) const ALL_CELLS: [Cell; 5] = [
    Cell::C1NearClear,
    Cell::C2FarClear,
    Cell::C3NearForest,
    Cell::C4FarForest,
    Cell::C5Composition,
];
