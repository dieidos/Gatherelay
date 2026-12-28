//! One canonical playthrough per preset: fixed seed, actions drawn from a
//! deterministic stream that is NOT the world's, and every tick written in
//! plain text. The file is regenerated and diffed on every run.
//!
//! *Gates return a number; a playthrough returns a sentence.*
//!
//! **To re-record after an INTENDED change**:
//! ```text
//! GATHER_PLAYTHROUGHS_RECORD=1 cargo test -p gatherelay --lib playthroughs
//! ```
//! then read the `git diff` **before** accepting it: that diff is what says what
//! the change did to the world. *Re-recording without reading erases the
//! measurement instead of taking it.*

use super::*;
use crate::rng::Rng;

/// The three transcribed worlds. Not five: `Tutorial` gives the shortest
/// geometry, `Small` is the geometry of C1 and C3, `Full` that of C2 and C4. The
/// other two presets only add length — and a witness nobody rereads because it
/// is too long is no witness at all.
const PRESETS: [(Preset, &str); 3] = [
    (Preset::Tutorial, "tutorial"),
    (Preset::Small, "small"),
    (Preset::Full, "full"),
];

/// The world's seed. Fixed once; changing it would invalidate the three files
/// while measuring nothing.
const SEED: u64 = 11;

/// The action stream — **its own state**, never the world's.
fn draw(stream: &mut u64, legal: &[usize], at_camp: bool) -> usize {
    let mut rng = Rng::from_state(*stream);
    let x = rng.next_u64();
    *stream = x;
    let interesting = |a: &usize| *a >= 4 && (*a != Action::Drop as usize || at_camp);
    let acts: Vec<usize> = legal.iter().copied().filter(interesting).collect();
    let pool = if acts.is_empty() { legal } else { &acts };
    pool[(x as usize) % pool.len()]
}

fn carried(b: Option<CarriedBasket>) -> String {
    match b {
        None => "-".to_string(),
        Some(c) => format!(
            "b{}d{}{}{}",
            c.base,
            c.d,
            if c.from_far { "F" } else { "" },
            if c.relayed { "R" } else { "" }
        ),
    }
}

fn on_ground(state: &GatherelayState) -> String {
    let mut parts: Vec<String> = Vec::new();
    for (cell, slot) in state.ground_baskets.iter().enumerate() {
        if let Some(g) = slot {
            parts.push(format!(
                "{cell}:{}{}{}",
                g.fruits,
                if g.from_far { "F" } else { "" },
                if g.relayed { "R" } else { "" }
            ));
        }
    }
    if parts.is_empty() {
        ".".to_string()
    } else {
        parts.join(",")
    }
}

/// Plays one playthrough and returns its transcript.
fn transcribe(preset: Preset) -> String {
    transcribe_with(preset, None)
}

/// The same, able to IMPOSE the conflict order — that is what the negative
/// control varies, and nothing else.
fn transcribe_with(preset: Preset, order: Option<ConflictOrder>) -> String {
    let mut config = GatherelayConfig::preset(preset);
    if let Some(o) = order {
        config.conflict_order = o;
    }
    let n = config.n_agents;
    let mut env = Gatherelay::new(config);
    env.reset(Some(SEED));

    let mut stream: u64 = 0xA11CE ^ SEED;
    let mut lines: Vec<String> = Vec::new();

    // These transcripts ARE the operational definition of the world. If one
    // changes, the semantics changed. Carrying the number just above means a
    // `git diff` showing forty modified lines under an UNCHANGED
    // `# semantics=Gatherelay-v1` asks the question of the reviewer, exactly
    // where the decision is made.
    lines.push(format!("# semantics={}", crate::SEMANTICS));
    lines.push(format!(
        "# world={preset:?} w={} h={} agents={n} camp={:?} near={:?}/{} far={:?}/{} λ={} max_steps={} seed={SEED}",
        env.config.width,
        env.config.height,
        env.config.camp,
        env.config.near_tree,
        env.config.near_value,
        env.config.far_tree,
        env.config.far_value,
        env.config.lambda,
        env.config.max_steps,
    ));

    while !env.terminated() && !env.truncated() {
        let mut actions: HashMap<AgentId, usize> = HashMap::with_capacity(n);
        let mut names: Vec<String> = Vec::with_capacity(n);
        let camp = env.config.cell(env.config.camp.0, env.config.camp.1);
        for id in 0..n {
            let legal = env.available_actions(id);
            let at_camp = env.state().positions[id] == camp;
            let a = draw(&mut stream, &legal, at_camp);
            names.push(format!("{:?}", Action::from_index(a)));
            actions.insert(id, a);
        }

        let before = env.state().step;
        let bundle = env.step(&actions);
        let s = env.state();

        let pos: Vec<String> = s.positions.iter().map(u16::to_string).collect();
        let carry: Vec<String> = s.carried.iter().map(|c| carried(*c)).collect();
        let rew: Vec<String> = (0..n)
            .map(|id| format!("{:.1}", bundle.rewards[&id]))
            .collect();

        lines.push(format!(
            "t={before:03} act=[{}] pos=[{}] carry=[{}] ground={} trees={}{} rew=[{}] cycles={} far={} hands={} end={}{}",
            names.join(","),
            pos.join(","),
            carry.join(","),
            on_ground(s),
            if s.tree_fruits[0] { "N" } else { "-" },
            if s.tree_fruits[1] { "F" } else { "-" },
            rew.join(","),
            s.banked_cycles,
            s.far_yield,
            s.handovers,
            if env.terminated() { "T" } else { "-" },
            if env.truncated() { "R" } else { "-" },
        ));
    }

    lines.push(format!(
        "# ended after {} ticks — terminated={} truncated={}",
        env.state().step,
        env.terminated(),
        env.truncated()
    ));
    lines.join("\n") + "\n"
}

/// The seeds of the conflict control.
///
/// | seeds | conflict winner at the 3rd draw |
/// |---|---|
/// | small `1..12` | `000000000000` |
/// | **canonical `[11, 42, 97, 123, 777]`** | **`00000`** |
/// | bit 7 set `[128, 129, 200, 384, …]` | `11111111` |
///
/// The retained set varies bit 7: without that, this control would be green by
/// unanimity and would attest nothing.
const CONFLICT_SEEDS: [u64; 8] = [11, 42, 97, 123, 777, 128, 200, 1000];

fn who_harvests(order: ConflictOrder, seed: u64) -> Option<usize> {
    let mut config = GatherelayConfig::preset(Preset::Small);
    config.conflict_order = order;
    let n = config.n_agents;
    // camp=(0,1) and near tree=(2,1): same row, two steps right.
    let steps = config.near_tree.0.saturating_sub(config.camp.0);
    let mut env = Gatherelay::new(config);
    env.reset(Some(seed));

    let joint = |a: Action, n: usize| -> HashMap<AgentId, usize> {
        (0..n).map(|id| (id, a as usize)).collect()
    };
    for _ in 0..steps {
        env.step(&joint(Action::Right, n));
    }
    env.step(&joint(Action::Harvest, n));

    env.state().carried.iter().position(Option::is_some)
}

fn path(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("envs/gatherelay/playthroughs")
        .join(format!("{name}.txt"))
}

#[test]
fn the_playthroughs_are_unchanged() {
    let record = crate::hatch::flag("GATHER_PLAYTHROUGHS_RECORD");
    let mut missing: Vec<String> = Vec::new();

    for (preset, name) in PRESETS {
        let transcript = transcribe(preset);
        let p = path(name);

        if record {
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, &transcript).unwrap();
            continue;
        }

        let expected = match std::fs::read_to_string(&p) {
            Ok(s) => s,
            Err(_) => {
                missing.push(name.to_string());
                continue;
            }
        };

        // The diff is rendered BY HAND rather than by `assert_eq!`: over a
        // thousand lines, the default display drowns the offending tick in the
        // playthrough. *An unreadable witness reads like an absent one.*
        //
        // `expected != transcript` compares raw strings; the diff below walks
        // `lines()`, which strips a trailing `\r`. On a Windows checkout with
        // `core.autocrlf = true` and no `.gitattributes`, the witness arrives in
        // CRLF while the transcript is generated in LF — measured on
        // `tutorial.txt`: **303 CR for 303 LF**. The two are byte-different and
        // line-identical, so the guard panicked with *"CHANGED — 0 line(s)
        // differ"*.
        if !expected.lines().eq(transcript.lines()) {
            let a: Vec<&str> = expected.lines().collect();
            let b: Vec<&str> = transcript.lines().collect();
            let mut diffs = 0;
            let mut detail = String::new();
            for i in 0..a.len().max(b.len()) {
                let (x, y) = (a.get(i).copied(), b.get(i).copied());
                if x != y {
                    diffs += 1;
                    if diffs <= 5 {
                        detail.push_str(&format!(
                            "\n  line {i}\n    expected: {}\n    got     : {}",
                            x.unwrap_or("<absent>"),
                            y.unwrap_or("<absent>")
                        ));
                    }
                }
            }
            panic!(
                "\nPLAYTHROUGH « {name} » CHANGED — {diffs} line(s) differ.{detail}\n\n\
                 If the change is INTENDED, read it first, then:\n  \
                 GATHER_PLAYTHROUGHS_RECORD=1 cargo test -p gatherelay --lib playthroughs\n"
            );
        }
    }

    assert!(
        missing.is_empty(),
        "\nMISSING PLAYTHROUGHS: {missing:?}\n   \
         A missing file is NOT a passing test. Record them:\n  \
         GATHER_PLAYTHROUGHS_RECORD=1 cargo test -p gatherelay --lib playthroughs\n"
    );
}

#[test]
fn the_playthrough_sees_an_order_change() {
    let a = transcribe(Preset::Small);
    let b = transcribe(Preset::Small);
    assert_eq!(
        a, b,
        "\nTHE TRANSCRIPT IS NOT REPRODUCIBLE: two identical runs diverge. \
         While this holds, no green in this module proves anything.\n"
    );
    assert!(
        a.lines().filter(|l| l.starts_with("t=")).count() > 1,
        "\nthe playthrough played no tick: it can attest nothing.\n"
    );

    let by_seat: Vec<Option<usize>> = CONFLICT_SEEDS
        .iter()
        .map(|s| who_harvests(ConflictOrder::AgentId, *s))
        .collect();
    let by_draw: Vec<Option<usize>> = CONFLICT_SEEDS
        .iter()
        .map(|s| who_harvests(ConflictOrder::RandomSeeded, *s))
        .collect();

    assert!(
        by_seat.iter().all(|w| *w == Some(0)),
        "\n`ConflictOrder::AgentId` no longer makes seat 0 win every time: \
         {by_seat:?}\n   Its doc-comment promises « agent 0 wins every conflict ».\n"
    );
    assert!(
        by_draw.contains(&Some(1)) && by_draw.contains(&Some(0)),
        "\nTHE WITNESS IS BLIND TO ORDER: over {} seeds the draw did not produce \
         BOTH outcomes ({by_draw:?}).\n   Either the per-tick shuffle no longer bites, or the \
         seed set became unanimous on bit 7 —\n   see the `CONFLICT_SEEDS` table. Either way, \
         the neighbouring test's green proves nothing on this axis.\n",
        CONFLICT_SEEDS.len()
    );
}
