use std::path::{Path, PathBuf};

fn racine() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn lire(rel: &str) -> String {
    let p = racine().join(rel);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{} is unreadable: {e}", p.display()))
}

fn code_seul(src: &str) -> Vec<(usize, &str)> {
    src.lines()
        .enumerate()
        .map(|(i, l)| (i + 1, l))
        .filter(|(_, l)| {
            let t = l.trim_start();
            !(t.is_empty() || t.starts_with("//") || t.starts_with("/*") || t.starts_with('*'))
        })
        .collect()
}

fn fichiers_rs(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(dir) else {
        return out;
    };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            out.extend(fichiers_rs(&p));
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
    out
}

#[test]
fn mappo_crosses_no_teaching_path() {
    let models = lire("bench/models.rs");
    assert!(models.contains("Model::Mappo => None,"), "guard failed");

    let surfaces = [
        "../gatherelay-learners/policies/taught",
        "bench/taught",
        "learners",
    ];
    let mut fautes = Vec::new();
    for s in surfaces {
        for f in fichiers_rs(&racine().join(s)) {
            let src = std::fs::read_to_string(&f).expect("lisible");
            for (n, l) in code_seul(&src) {
                if l.to_lowercase().contains("mappo") {
                    fautes.push(format!("{}:{n}  {}", f.display(), l.trim()));
                }
            }
        }
    }
    assert!(fautes.is_empty(), "guard failed: {}", fautes.join("\n   "));

    let learner = lire("../gatherelay-learners/policies/mappo.rs");
    for (nom, quoi) in [
        ("hand_credit", "the credit gate"),
        ("hand_regard", "le Regard"),
        ("collect_imposed", "imposed BC collection"),
        ("collect_scripted", "scripted BC collection"),
        ("run_episode_asking", "the per-seat channel"),
        ("actor_input_from_features", "the neural seat's actor input"),
    ] {
        let geste = ["fn ", nom, "("].concat();
        assert!(!learner.contains(&geste), "guard failed: {quoi}");
    }

    let hatches = lire("../../bench/HATCHES.md");
    let g = "GATHER";
    let mortes: [String; 8] = [
        format!("{g}_AMALGAM_SEATS"),
        format!("{g}_AMALGAM_NEURAL_MARK"),
        format!("{g}_AMALGAM_NEURAL_SEATS"),
        format!("{g}_AMALGAM_GIVERS"),
        format!("{g}_DIFF_AT_PREAMBLE"),
        format!("{g}_DIFF_REGARD_AT_EXAM"),
        format!("{g}_E5_EPOCHS"),
        format!("{g}_NO_GREEN"),
    ];
    for morte in mortes {
        assert!(!hatches.contains(&morte), "guard failed: {morte}");
    }
}

#[test]
fn mappo_still_plays_and_the_bench_counts_it() {
    let models = lire("bench/models.rs");
    assert!(models.contains("Model::Mappo,"), "guard failed");
    assert!(
        models.contains(r#"Model::Mappo => "mappo","#),
        "guard failed"
    );

    let arms = lire("bench/arms.rs");
    assert!(arms.contains("pub(crate) fn run_mappo("), "guard failed");
    assert!(!arms.contains("fn run_mappo_difference("), "guard failed");

    let mappo = lire("../gatherelay-learners/policies/mappo.rs");
    assert!(mappo.contains("MappoStrongTeam"), "guard failed");
}
