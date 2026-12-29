//! What is transmitted (the elder's gesture against the pupil's intent) lives in
//! `Taught::decide`; what is written (a zero-sum comparison) lives in
//! `Credit::nudge`. THIS is the ledger between the two: how many the schedule
//! allows, on which pairs, in which tranche, by which manner — and what was
//! counted. It never sees a key and never touches a table.
//!
//! The model it executes, in the model's own numbers:
//! * **36** comparisons for a pupil taught alone — the 15 pairs among six actions
//!   twice, the 6 pairs with the rare action (`Harvest`) once;
//! * **the model's tranches** — the last one mute, *the teacher's
//!   effacement written rather than hoped for*;
//! * **two manners** in a `2:1` share fixed by the pupil's colour — on request
//!   for Q and SARSA, directive for MAPPO and MC;
//! * **zero sum** on every write, read back as `sum_delta`.

use std::collections::HashMap;

use crate::policies::{DifferenceCounters, DifferenceSchedule};

/// By which manner a comparison is handed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Manner {
    /// The pupil asked (its row is blank, or it asks at every decision).
    OnRequest = 0,
    /// Poured from the elder's sealed situations at the start of a tranche.
    Directive = 1,
}

/// Why a comparison that was possible was NOT handed. Printed, never absorbed:
/// a channel that declines in silence reads like a channel with nothing to say.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Declined {
    /// The pair `{a, b}` has spent its quota (2, or 1 with the rare action).
    Quota,
    /// This tranche's budget for this manner is spent — including the seventh,
    /// whose budget is zero by design.
    Tranche,
    Reaping,
}

/// The ledger of one pupil's Difference channel.
#[derive(Debug, Clone)]
pub struct Difference {
    pub(super) schedule: DifferenceSchedule,
    /// Remaining quota per unordered pair `(min, max)`, PER MANNER.
    quota: [HashMap<(usize, usize), u8>; 2],
    /// Handed per unordered pair — for `pairs_covered`.
    handed: HashMap<(usize, usize), usize>,
    /// Per tranche: `(on request, directive)` budgets, derived once from the
    /// schedule by largest remainder so that the seven sum exactly to `total`
    /// and the two manners exactly to their shares.
    budgets: [(usize, usize); 7],
    /// Per tranche: what was handed by each manner.
    used: [(usize, usize); 7],
    /// The episode index the pupil is living (0-based), advanced by
    /// `end_episode`; the tranche is cut on it against `schedule.episodes`.
    episode: usize,
    /// The elder's `a` of the last comparison handed on request, awaiting the
    /// pupil's own choice to read `followed`.
    pub(super) pending_follow: Option<usize>,
    /// The next entry of the directive pool to try.
    pub(super) pool_cursor: usize,
    /// **Starts CLOSED** (F1′). The first reading of F1 opened it and read the
    /// pupil's reaping per tranche — but the first tranche's marks fell BEFORE
    /// the pupil had lived one tranche, and a mark on a blank row is a die-cast,
    /// not a nudge: it decides the pupil's basin while every value is still 0.
    /// Read on one seed across the budgets 20–70 (C2), the Difference broke a
    /// relaying witness 20 times and helped once. So the gate opens only after
    /// a whole tranche passes WITHOUT reaping — the pupil is given the chance to
    /// show what the master does not know before anything is handed. Whoever
    /// relays alone is left alone from the first episode; whoever does not gets
    /// the dose from the second tranche on.
    pub(super) reaping: bool,
    counters: DifferenceCounters,
}

impl Difference {
    pub fn new(schedule: DifferenceSchedule) -> Self {
        let n = schedule.n_actions.max(1);
        let mut quota = HashMap::new();
        for a in 0..n {
            for b in (a + 1)..n {
                let rare = schedule.rare.is_some_and(|r| r == a || r == b);
                quota.insert((a, b), if rare { 1 } else { 2 });
            }
        }
        let budgets = Self::cut(&schedule);
        let pairs_total = quota.len();
        let quota = [quota.clone(), quota];
        Self {
            counters: DifferenceCounters {
                pairs_total,
                per_action_up: vec![0; n],
                per_action_down: vec![0; n],
                ..DifferenceCounters::default()
            },
            schedule,
            quota,
            handed: HashMap::new(),
            budgets,
            used: [(0, 0); 7],
            episode: 0,
            pending_follow: None,
            pool_cursor: 0,
            reaping: true,
        }
    }

    /// `tranches` is the model's shape, supplied; `total` may be
    /// 36 (alone) or 18 (in the amalgam); `share` splits each tranche between the
    /// two manners. Rounding is done so that the seven tranche budgets sum
    /// EXACTLY to `total`, and the manner columns EXACTLY to their shares — a
    /// dose that lost or gained a comparison to rounding would no longer be the
    /// model's dose.
    fn cut(s: &DifferenceSchedule) -> [(usize, usize); 7] {
        let shape: Vec<f64> = s.tranches.iter().map(|&t| f64::from(t)).collect();
        let shape_sum: f64 = shape.iter().sum::<f64>().max(1.0);
        let per_tranche = largest_remainder(
            &shape.iter().map(|t| t / shape_sum).collect::<Vec<_>>(),
            s.total,
        );
        let (r, d) = (f64::from(s.share.0), f64::from(s.share.1));
        let denom = (r + d).max(1.0);
        let req_total = largest_remainder(&[r / denom, d / denom], s.total);
        // Split every tranche in the same ratio, then repair the column totals
        // to `req_total` by moving units on the tranches with the largest
        // fractional part — so both the row sums and the column sums hold.
        let mut req: Vec<usize> = per_tranche
            .iter()
            .map(|&b| ((b as f64) * r / denom).floor() as usize)
            .collect();
        let mut req_sum: usize = req.iter().sum();
        // Fractional parts, largest first, to hand the missing units.
        let mut order: Vec<usize> = (0..7).collect();
        order.sort_by(|&i, &j| {
            let fi = (per_tranche[i] as f64) * r / denom - req[i] as f64;
            let fj = (per_tranche[j] as f64) * r / denom - req[j] as f64;
            fj.partial_cmp(&fi).unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut k = 0;
        while req_sum < req_total[0] && k < 7 {
            let i = order[k];
            if req[i] < per_tranche[i] {
                req[i] += 1;
                req_sum += 1;
            }
            k += 1;
        }
        let mut out = [(0usize, 0usize); 7];
        for i in 0..7 {
            out[i] = (req[i], per_tranche[i] - req[i]);
        }
        out
    }

    /// The tranche the pupil is in — `episode × 7 / episodes`, clamped.
    pub fn tranche(&self) -> usize {
        let e = self.schedule.episodes.max(1);
        (self.episode * 7 / e).min(6)
    }

    /// The tranche's `(on request, directive)` budgets.
    pub fn budget(&self, tranche: usize) -> (usize, usize) {
        self.budgets[tranche.min(6)]
    }

    /// May a comparison on `{a, b}` be handed now, by this manner?
    pub fn may_hand(&self, a: usize, b: usize, manner: Manner) -> Result<(), Declined> {
        if self.reaping {
            return Err(Declined::Reaping);
        }
        let pair = (a.min(b), a.max(b));
        if self.quota[manner as usize].get(&pair).copied().unwrap_or(0) == 0 {
            return Err(Declined::Quota);
        }
        let t = self.tranche();
        let (bq, bd) = self.budgets[t];
        let (uq, ud) = self.used[t];
        let ok = match manner {
            Manner::OnRequest => uq < bq,
            Manner::Directive => ud < bd,
        };
        if ok { Ok(()) } else { Err(Declined::Tranche) }
    }

    /// Record a comparison actually written on the row (`up ≻ down`), and the
    /// change of the row's sum it caused (must be 0 — it is summed for the guard).
    pub fn record(&mut self, up: usize, down: usize, manner: Manner, sum_change: f32) {
        let pair = (up.min(down), up.max(down));
        if let Some(q) = self.quota[manner as usize].get_mut(&pair) {
            *q = q.saturating_sub(1);
        }
        *self.handed.entry(pair).or_insert(0) += 1;
        let t = self.tranche();
        match manner {
            Manner::OnRequest => {
                self.used[t].0 += 1;
                self.counters.answered += 1;
                self.pending_follow = Some(up);
            }
            Manner::Directive => {
                self.used[t].1 += 1;
                self.counters.poured += 1;
            }
        }
        self.counters.per_tranche[t] += 1;
        if let Some(c) = self.counters.per_action_up.get_mut(up) {
            *c += 1;
        }
        if let Some(c) = self.counters.per_action_down.get_mut(down) {
            *c += 1;
        }
        self.counters.sum_delta += sum_change;
        self.counters.pairs_covered = self.handed.len();
    }

    pub fn note_asked(&mut self) {
        self.counters.asked += 1;
    }
    pub fn note_silence(&mut self) {
        self.counters.silences += 1;
    }
    pub fn note_disagreement(&mut self) {
        self.counters.disagreements += 1;
    }
    pub fn note_declined(&mut self, why: Declined) {
        match why {
            Declined::Quota => self.counters.declined_quota += 1,
            Declined::Tranche => self.counters.declined_tranche += 1,
            Declined::Reaping => self.counters.declined_reaping += 1,
        }
    }
    /// The pupil's own choice after a comparison on request: was it the elder's?
    pub fn note_choice(&mut self, chosen: usize) {
        if let Some(a) = self.pending_follow.take()
            && a == chosen
        {
            self.counters.followed += 1;
        }
    }

    /// One episode lived. Returns `true` when the tranche just changed — the
    /// wrapper then pours the new tranche's directive share.
    pub fn end_episode(&mut self) -> bool {
        let before = self.tranche();
        self.episode += 1;
        self.tranche() != before
    }

    pub fn counters(&self) -> DifferenceCounters {
        self.counters.clone()
    }

    pub fn note_reaping(&mut self, reaps: bool) {
        self.reaping = reaps;
    }

    pub fn note_silent_flat(&mut self) {
        self.counters.silent_flat += 1;
    }

    pub fn note_rows_in_region(&mut self, rows: usize) {
        self.counters.rows_in_region += rows;
    }

    pub fn note_region(&mut self) {
        self.counters.in_region += 1;
    }
}

/// Hamilton's largest remainder: integer parts of `total × w_i`, then the
/// missing units to the largest fractional parts. Sums exactly to `total`.
pub fn largest_remainder(weights: &[f64], total: usize) -> Vec<usize> {
    let raw: Vec<f64> = weights.iter().map(|w| w * total as f64).collect();
    let mut out: Vec<usize> = raw.iter().map(|x| x.floor() as usize).collect();
    let mut left = total.saturating_sub(out.iter().sum::<usize>());
    let mut order: Vec<usize> = (0..weights.len()).collect();
    order.sort_by(|&i, &j| {
        let fi = raw[i] - raw[i].floor();
        let fj = raw[j] - raw[j].floor();
        fj.partial_cmp(&fi).unwrap_or(std::cmp::Ordering::Equal)
    });
    for &i in &order {
        if left == 0 {
            break;
        }
        // A weight of exactly zero (the seventh tranche) never receives a unit:
        // the model's silence is not a rounding accident.
        if weights[i] > 0.0 {
            out[i] += 1;
            left -= 1;
        }
    }
    out
}

#[cfg(test)]
mod the_ledger {
    use super::*;

    fn schedule(total: usize, share: (u8, u8)) -> DifferenceSchedule {
        DifferenceSchedule {
            total,
            share,
            // An ARBITRARY shape — the ledger is tested on its arithmetic, not
            // on anyone's model.
            tranches: [2, 3, 4, 4, 3, 2, 0],
            episodes: 70,
            rare: Some(4),
            n_actions: 7,
            delta_unit: 1.0,
            on_distress_only: true,
            pool: Vec::new(),
            regard: false,
            dose_on_spread: false,
            credit_region: false,
            axis: crate::policies::MarkAxis::Magnitude,
            speed: crate::policies::SpeedForm::Alpha,
        }
    }

    #[test]
    fn the_dose_is_cut_exactly_and_the_seventh_is_mute() {
        for (total, share, req_total) in [
            (36, (2, 1), 24),
            (36, (1, 2), 12),
            (18, (2, 1), 12),
            (18, (1, 2), 6),
        ] {
            let d = Difference::new(schedule(total, share));
            let sum: usize = (0..7).map(|t| d.budget(t).0 + d.budget(t).1).sum();
            let req: usize = (0..7).map(|t| d.budget(t).0).sum();
            assert_eq!(sum, total, "total {total}: the tranches sum to {sum}");
            assert_eq!(
                req, req_total,
                "total {total} share {share:?}: on-request sums to {req}"
            );
            assert_eq!(
                d.budget(6),
                (0, 0),
                "the seventh tranche is not mute: {:?}",
                d.budget(6)
            );
        }
    }

    /// The pairs: 15 at quota 2, 6 (with the rare) at quota 1 — 36 in all.
    #[test]
    fn the_quotas_are_the_models_36() {
        let d = Difference::new(schedule(36, (2, 1)));
        for m in [Manner::OnRequest, Manner::Directive] {
            let q = &d.quota[m as usize];
            let total: u32 = q.values().map(|&q| u32::from(q)).sum();
            assert_eq!(total, 36, "{m:?}: the pairs do not sum to the model's 36");
            assert_eq!(q[&(0, 1)], 2);
            assert_eq!(
                q[&(0, 4)],
                1,
                "a pair with the rare action must have quota 1"
            );
        }
        assert_eq!(d.counters().pairs_total, 21);
    }

    #[test]
    fn nothing_is_handed_in_the_seventh_tranche() {
        let mut d = Difference::new(schedule(36, (2, 1)));
        d.note_reaping(false);
        for _ in 0..60 {
            d.end_episode();
        }
        assert_eq!(d.tranche(), 6);
        assert_eq!(d.may_hand(0, 1, Manner::OnRequest), Err(Declined::Tranche));
        assert_eq!(d.may_hand(0, 1, Manner::Directive), Err(Declined::Tranche));
    }

    #[test]
    fn the_gate_starts_closed_and_a_tranche_without_reaping_opens_it() {
        let mut d = Difference::new(schedule(36, (2, 1)));
        assert_eq!(
            d.may_hand(0, 1, Manner::OnRequest),
            Err(Declined::Reaping),
            "handed before the pupil lived one tranche"
        );
        assert_eq!(d.may_hand(0, 1, Manner::Directive), Err(Declined::Reaping));
        d.note_reaping(false);
        assert!(d.may_hand(0, 1, Manner::OnRequest).is_ok());
        d.note_reaping(true);
        assert_eq!(d.may_hand(0, 1, Manner::OnRequest), Err(Declined::Reaping));
    }

    /// A pair's quota is spent by handing, and the third handing is refused.
    #[test]
    fn a_pair_is_handed_at_most_its_quota() {
        let mut d = Difference::new(schedule(36, (2, 1)));
        d.note_reaping(false);
        for _ in 0..20 {
            d.end_episode(); // tranche 2 (9 comparisons: room enough)
        }
        assert!(d.may_hand(2, 5, Manner::OnRequest).is_ok());
        d.record(2, 5, Manner::OnRequest, 0.0);
        d.record(5, 2, Manner::OnRequest, 0.0);
        assert_eq!(d.may_hand(2, 5, Manner::OnRequest), Err(Declined::Quota));
        assert_eq!(d.counters().pairs_covered, 1);
        assert_eq!(d.counters().per_action_up[2], 1);
        assert_eq!(d.counters().per_action_down[2], 1);
    }
}
