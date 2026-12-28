//! What are illegal elections made of?
use gatherelay::envs::gatherelay::{Action, Gatherelay, GatherelayConfig, Preset, Scenario};
use gatherelay::multi_agent::MultiAgentEnv;
use std::collections::HashMap;

fn survey(scenario: Scenario, label: &str) {
    let cfg = GatherelayConfig::preset(Preset::Full).with_scenario(scenario);
    let mut env = Gatherelay::new(cfg);
    env.reset(Some(11));
    // For how many ticks is each action LEGAL, along a neutral trajectory?
    let mut legal_count = [0u32; 8];
    let mut ticks = 0u32;
    for t in 0..250 {
        let legal = env.available_actions(0);
        for a in &legal {
            legal_count[*a] += 1;
        }
        ticks += 1;
        // a deterministic pseudo-random walk, to sweep the space
        let a = match t % 7 {
            0 => 3,
            1 => 3,
            2 => 4,
            3 => 5,
            4 => 6,
            5 => 2,
            _ => 1,
        };
        let mut m = HashMap::new();
        m.insert(0usize, a);
        m.insert(1usize, (a + 3) % 7);
        env.step(&m);
        if env.terminated() || env.truncated() {
            env.reset(None);
        }
    }
    println!("\n{label} — over {ticks} ticks, share of the time the action is LEGAL:");
    for (i, c) in legal_count.iter().enumerate() {
        if i >= 7 {
            continue;
        }
        println!(
            "   {:8?} : {:5.1} %",
            Action::from_index(i),
            100.0 * *c as f32 / ticks as f32
        );
    }
    let avg: f32 = legal_count[..7].iter().sum::<u32>() as f32 / ticks as f32;
    println!(
        "   => {avg:.2} legal actions out of 7 on average  ({:.1} % of a uniform draw would be illegal)",
        100.0 * (1.0 - avg / 7.0)
    );
}

#[test]
#[ignore = "probe: it PRINTS, it does not assert — launch explicitly"]
fn what_is_legal_and_how_often() {
    survey(Scenario::Classic, "C1/C2 (Classic)");
    survey(Scenario::Generalization, "C3/C4 (Generalization)");
    survey(Scenario::Composition, "C5 (Composition)");
}
