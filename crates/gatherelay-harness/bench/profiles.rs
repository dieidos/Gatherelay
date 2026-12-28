//! PERFORMANCE PROFILES — the order, and the refusal to invent one.
//!
//! # Why a profile rather than a score
//!
//! A performance profile resolves that without electing anything. For each
//! threshold `τ`, it plots **the fraction of arms that reach at least `τ`**. The
//! whole distribution is on the page, and the comparison is a shape:
//!
//! ```text
//! A dominates B   ⟺   A's curve is at or above B's at EVERY τ
//! they CROSS      =>   incomparable, and the table says so
//! ```
//!
//! # What is a constant here
//!
//! The threshold grid is a **RESOLUTION** (rule 7): the same for every model, at
//! one site, never a command-line argument. Made coarser it would hide crossings;
//! made finer it would not change a verdict, because dominance is checked at
//! every sampled τ and a crossing between two samples is a crossing the eye
//! could not have used either.

pub(crate) use gatherelay::play::profiles::{TAUS, dominates, profile};

pub(crate) fn render_row(p: &[f64]) -> String {
    if p.is_empty() {
        return TAUS.iter().map(|_| "    —".to_string()).collect();
    }
    p.iter().map(|f| format!(" {:>4.0}", 100.0 * f)).collect()
}

/// The header naming the thresholds, so a column is never read by position.
pub(crate) fn render_header() -> String {
    TAUS.iter()
        .map(|t| format!(" {:>4.0}", 100.0 * t))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cmp::Ordering;

    /// A profile starts at 1 and never rises — it is a survival curve.
    #[test]
    fn a_profile_starts_full_and_never_rises() {
        let p = profile(&[0.0, 0.25, 0.5, 0.75, 1.0]);
        assert_eq!(p.len(), TAUS.len());
        assert_eq!(p[0], 1.0, "every arm reaches at least nothing");
        for w in p.windows(2) {
            assert!(w[1] <= w[0], "a profile cannot rise: {p:?}");
        }
        assert_eq!(*p.last().unwrap(), 0.2, "one arm in five reaches 100 %");
    }

    /// Without it the table would separate them by whichever threshold we
    /// happened to sample — which is exactly the elected number the doctrine
    /// refuses. *An order that always answers is an order that sometimes lies.*
    #[test]
    fn two_crossing_profiles_are_declared_incomparable() {
        // `steady` never fails but never excels; `spiky` wins big or not at all.
        let steady = profile(&[0.5, 0.5, 0.5, 0.5, 0.5]);
        let spiky = profile(&[0.0, 0.0, 1.0, 1.0, 1.0]);

        // They cross: below τ = 0.5 the steady one leads, above it the spiky one.
        assert_eq!(
            dominates(&steady, &spiky),
            None,
            "steady {steady:?} against spiky {spiky:?} must be INCOMPARABLE"
        );
        assert_eq!(dominates(&spiky, &steady), None, "and symmetrically");
    }

    /// Dominance, when it is real, is detected in both directions.
    #[test]
    fn a_strictly_better_model_dominates() {
        let good = profile(&[0.6, 0.7, 0.8, 0.9, 1.0]);
        let poor = profile(&[0.1, 0.2, 0.3, 0.4, 0.5]);
        assert_eq!(dominates(&good, &poor), Some(Ordering::Greater));
        assert_eq!(dominates(&poor, &good), Some(Ordering::Less));
        assert_eq!(dominates(&good, &good), Some(Ordering::Equal));
    }

    #[test]
    fn an_empty_profile_ranks_against_nothing() {
        let real = profile(&[0.5, 0.5]);
        let none = profile(&[]);
        assert!(none.is_empty());
        assert_eq!(dominates(&none, &real), None);
        assert_eq!(dominates(&real, &none), None);
        assert_eq!(dominates(&none, &none), None, "two absences are not equal");
    }
}
