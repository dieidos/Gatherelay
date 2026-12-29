//! The greedy exam — the thermometer.
//!
//! Nothing is learned here: epsilon is zero, no `observe`, no `seal`. The
//! agent is frozen and simply watched, which is why raising the number of
//! episodes changes what can be SEEN and never what the agent knows.
//!
//! Under a randomized layout an episode may repeat a training layout, so the
//! exam length is the resolution of the measurement — see `GATHER_EXAM` and
//! the note above the constant.

use gatherelay::envs::gatherelay::{Gatherelay, GatherelayConfig, Stats};
use gatherelay_learners::policies::mappo::MappoStrongTeam;

use super::{Reach, Score, exam_episodes};
use crate::bench::trace::{trace_episode_iql, trace_episode_mappo};
use crate::iql::IqlTeam;

// ── The exam's own film (phase 10) ─────────────────────────────────────────

thread_local! {
    static EXAM_FILM: std::cell::RefCell<Option<Vec<serde_json::Value>>> =
        const { std::cell::RefCell::new(None) };
    static FILM_WHAT: std::cell::RefCell<FilmWhat> =
        const { std::cell::RefCell::new(FilmWhat::Episode(0)) };
}

/// What `filming()` arms for — episode 0 by default, kept as phase 10's choice.
#[derive(Clone, Copy)]
enum FilmWhat {
    /// Film THIS exam episode (0-indexed) and nothing else.
    Episode(usize),
    /// Film every episode until one WINS (near banked AND far relayed) — the
    /// first winning episode stays, the others are dropped. If no episode ever
    /// wins, `take_the_exam_film` returns `None`: the absence is said, not
    /// papered over with a losing film.
    FirstWin,
}

pub fn film_the_first_exam_episode() {
    film_exam_episode(0);
}

pub fn film_exam_episode(n: usize) {
    FILM_WHAT.with(|w| *w.borrow_mut() = FilmWhat::Episode(n));
    EXAM_FILM.with(|f| *f.borrow_mut() = Some(Vec::new()));
}

pub fn film_the_first_winning_exam_episode() {
    FILM_WHAT.with(|w| *w.borrow_mut() = FilmWhat::FirstWin);
    EXAM_FILM.with(|f| *f.borrow_mut() = Some(Vec::new()));
}

/// The film of the last exam run on this thread, if one was asked for — and the
/// switch off again.
pub fn take_the_exam_film() -> Option<Vec<serde_json::Value>> {
    EXAM_FILM
        .with(|f| f.borrow_mut().take())
        .filter(|v| !v.is_empty())
}

fn filming() -> bool {
    EXAM_FILM.with(|f| f.borrow().as_ref().is_some_and(|v| v.is_empty()))
}

fn keep_film(mut frames: Vec<serde_json::Value>, ep: usize) {
    if let Some(h) = frames.first_mut() {
        h["exam_ep"] = ep.into();
    }
    EXAM_FILM.with(|f| *f.borrow_mut() = Some(frames));
}

fn wants_film(ep: usize) -> bool {
    filming()
        && match FILM_WHAT.with(|w| *w.borrow()) {
            FilmWhat::Episode(n) => ep == n,
            FilmWhat::FirstWin => true,
        }
}

fn keeps_take(ep: usize, s: &Stats, frames: Vec<serde_json::Value>) {
    let win = s.banked_near > 0 && s.banked_far_relayed > 0;
    let keep = match FILM_WHAT.with(|w| *w.borrow()) {
        FilmWhat::Episode(_) => true,
        FilmWhat::FirstWin => win,
    };
    if keep {
        keep_film(frames, ep);
    }
}

// ── Exam ───────────────────────────────────────────────────────────────────

/// Per-layout exam log (`GATHER_LOG_LAYOUT=1`).
///
/// The bench aggregates `far_relayed` over the exam, so it answers "who wins
/// the cell" but not "who wins WHICH world". Under `randomize_layout` a world
/// is fully described by its two tree cells, so one line per exam episode turns
/// the existing four-competitor control into a layout x model matrix — which is
/// what distinguishes "succeeds where the statistical models fail" from
/// "succeeds on the same easy layouts, only more often".
pub(crate) fn log_layout(model: &str, ep: usize, env: &Gatherelay, near: u32, far_relayed: u32) {
    if !gatherelay::hatch::flag("GATHER_LOG_LAYOUT") {
        return;
    }
    let st = env.state();
    eprintln!(
        "LAYOUT model={model} ep={ep} near_tree={} far_tree={} near={near} rel={far_relayed}",
        st.near_tree, st.far_tree,
    );
}

pub(crate) fn exam_iql(
    team: &mut IqlTeam,
    env: &mut Gatherelay,
    trace: bool,
    config: &GatherelayConfig,
) -> (Score, Reach) {
    let (mut n, mut f, mut fr) = (0u32, 0u32, 0u32);
    let (mut ach_far, mut ach_tot) = (0u32, 0u32);

    // The environment has counted them at every step all along. We read them.
    // (banked_near, banked_far, banked_far_relayed, drops, pickups, relays)
    #[allow(clippy::type_complexity)]
    let mut per_agent: Vec<(u32, u32, u32, u32, u32, u32, u32, u32)> = Vec::new();

    for ep in 0..exam_episodes() {
        let (s, (af, at)) = if wants_film(ep) {
            let mut frames = Vec::new();
            let r = team.run_episode_greedy_recorded(env, &mut frames);
            keeps_take(ep, &r.0, frames);
            r
        } else {
            team.run_episode_reported(env, true)
        };
        ach_far += af;
        ach_tot += at;
        {
            let contribs = env.contributions();
            if per_agent.len() < contribs.len() {
                per_agent.resize(contribs.len(), (0, 0, 0, 0, 0, 0, 0, 0));
            }
            for (id, c) in contribs.iter().enumerate() {
                per_agent[id].0 += c.banked_near;
                per_agent[id].1 += c.banked_far;
                per_agent[id].2 += c.banked_far_relayed;
                per_agent[id].3 += c.drops;
                per_agent[id].4 += c.pickups;
                per_agent[id].6 += c.trusted;
                per_agent[id].5 += c.relays;
                per_agent[id].7 += c.harvests;
            }
        }

        log_layout("iql", ep, env, s.banked_near, s.banked_far_relayed);

        n += s.banked_near;

        f += s.banked_far;

        fr += s.banked_far_relayed;

        if trace && ep == 0 {
            trace_episode_iql(team, env, config);
        }
    }

    if per_agent.len() > 1 {
        let per = per_agent
            .iter()
            .enumerate()
            .map(|(id, (pn, pf, pr, pd, pu, prel, ptr, ph))| {
                format!(
                    "seat{id} near={pn} far={pf} (REL {pr}) | harvest={ph} drop={pd} \
                     pick={pu} relay={prel} HANDED-TAKEN={ptr}"
                )
            })
            .collect::<Vec<_>>()
            .join(" · ");
        eprintln!("  [per agent] {per} — the attribution, never the total alone");
    }
    if ach_far > 0 {
        eprintln!(
            "  [rate] relayed {fr}/{ach_far} ({:.1} %) · total {}/{ach_tot} ({:.1} %) — two perspectives, never a threshold",
            fr as f64 * 100.0 / ach_far as f64,
            n + f,
            (n + f) as f64 * 100.0 / ach_tot as f64,
        );
    }

    (
        (n, f, fr),
        Reach {
            far: ach_far,
            total: ach_tot,
        },
    )
}

pub(crate) fn exam_mappo(
    team: &mut MappoStrongTeam,
    env: &mut Gatherelay,
    trace: bool,
    config: &GatherelayConfig,
) -> (Score, Reach) {
    exam_mappo_with(team, env, trace, config, None)
}

pub(crate) fn exam_mappo_with(
    team: &mut MappoStrongTeam,
    env: &mut Gatherelay,
    trace: bool,
    config: &GatherelayConfig,
    mut hook: Option<gatherelay_learners::policies::mappo::AskHook<'_>>,
) -> (Score, Reach) {
    let (mut n, mut f, mut fr) = (0u32, 0u32, 0u32);
    let (mut ach_far, mut ach_tot) = (0u32, 0u32);

    for ep in 0..exam_episodes() {
        let (s, (af, at)) = match hook.as_deref_mut() {
            None if wants_film(ep) => {
                let mut frames = Vec::new();
                let r = team.run_episode_greedy_recorded(env, &mut frames);
                keeps_take(ep, &r.0, frames);
                r
            }
            None => team.run_episode_reported(env, true),
            Some(h) => team.run_episode_asking_greedy(env, h),
        };
        ach_far += af;
        ach_tot += at;

        log_layout("mappo", ep, env, s.banked_near, s.banked_far_relayed);

        n += s.banked_near;

        f += s.banked_far;

        fr += s.banked_far_relayed;

        if trace && ep == 0 {
            trace_episode_mappo(team, env, config);
        }
    }

    // The same rate, over the same denominator — see `exam_iql`. A rate printed
    // for some arms only would compare nothing.
    if ach_far > 0 {
        eprintln!(
            "  [rate] relayed {fr}/{ach_far} ({:.1} %) · total {}/{ach_tot} ({:.1} %) — two perspectives, never a threshold",
            fr as f64 * 100.0 / ach_far as f64,
            n + f,
            (n + f) as f64 * 100.0 / ach_tot as f64,
        );
    }

    (
        (n, f, fr),
        Reach {
            far: ach_far,
            total: ach_tot,
        },
    )
}
