//! ```text
//! cargo cooperation                          # full benchmark (no trace), records replays
//! cargo cooperation --trace               # full benchmark with ASCII grid
//! cargo cooperation --model mc --cell C1 --seed 11   # single run
//!
//! Filters (single run mode):
//!   --model <q|baseline|sarsa|sarsa-lambda|mc|mappo|ac|risen-learning|bc|external>
//!   --cell  <C1|C2|C3|C4|C5>
//!   --seed  <number>
//!   --replay                                 # single run mode ONLY: the full
//!                                            # benchmark always records
//! ```
//!
//! This is also the test target: `cargo test --test cooperation_challenge`.

use crate::cooperation::{self, Cell, LessonWhen, Model, ReplayOrder};

/// A JSON argument vector preserves spaces without invoking a shell.
fn agent_words(command: &str) -> Option<Vec<String>> {
    let words: Vec<String> = if command.trim_start().starts_with('[') {
        serde_json::from_str(command).ok()?
    } else if std::path::Path::new(command).is_file() {
        vec![command.to_owned()]
    } else {
        command.split_whitespace().map(str::to_owned).collect()
    };
    words
        .first()
        .is_some_and(|s| !s.trim().is_empty())
        .then_some(words)
}

fn parse_agent(command: String) -> Vec<String> {
    agent_words(&command).unwrap_or_else(|| {
        eprintln!("--agent requires a command or a JSON array of strings.");
        std::process::exit(2)
    })
}

fn executable(path: &std::path::Path) -> bool {
    if !path.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        path.metadata()
            .is_ok_and(|m| m.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Resolve an external Risen Learning process from the supplied command,
/// environment or PATH. The public SDK does not include this learner.
fn seat_risen_learning_as_a_process(mut args: Vec<String>) -> Vec<String> {
    let Some(i) = args.iter().position(|a| a == "--model") else {
        return args;
    };
    if args.get(i + 1).map(|m| m.to_lowercase()).as_deref() != Some("risen-learning") {
        return args;
    }
    let given = arg_value(&args, "--agent");
    let cmd = given
        .clone()
        .or_else(|| {
            std::env::var("GATHER_RISEN_LEARNING_AGENT")
                .ok()
                .filter(|c| !c.trim().is_empty())
        })
        .or_else(|| {
            std::env::var_os("PATH").and_then(|path| {
                std::env::split_paths(&path).find_map(|dir| {
                    ["rire-agent", "rire-agent.exe"]
                        .iter()
                        .map(|name| dir.join(name))
                        .find(|p| executable(p))
                        .map(|p| p.to_string_lossy().into_owned())
                })
            })
        });
    let Some(cmd) = cmd else {
        eprintln!("--model risen-learning: no occupant for this seat.");
        eprintln!();
        eprintln!("   Risen Learning is not compiled into this bench: it sits as a PROCESS that");
        eprintln!("   speaks the line protocol, like any contestant. Give it one of:");
        eprintln!("       --agent \"<command>\"                      on the command line");
        eprintln!("       GATHER_RISEN_LEARNING_AGENT=\"<command>\"   in the environment");
        eprintln!("       a `rire-agent` executable on the PATH");
        eprintln!();
        eprintln!("   Without one, the seat stays empty — and an empty seat is refused here,");
        eprintln!("   never scored as a zero.");
        std::process::exit(2);
    };
    eprintln!("[risen-learning] using the external adapter and its training settings");
    args[i + 1] = "external".to_string();
    if given.is_none() {
        args.push("--agent".to_string());
        args.push(cmd);
    }
    args
}

/// Run the cooperation command with the program name at index zero.
pub fn run(args: Vec<String>) {
    let risen =
        arg_value(&args, "--model").is_some_and(|m| m.eq_ignore_ascii_case("risen-learning"));
    let args = seat_risen_learning_as_a_process(args);
    refuse_unknown_flags(&args);
    let trace = args.iter().any(|a| a == "--trace");
    let replay = args.iter().any(|a| a == "--replay");
    // `run_single` only `eprintln!`s prose: readable by a human, unreadable by a
    // launcher. `run_arm` ALREADY returns exactly what is needed — `near`, `far`,
    // `far_relayed`, `win`, `reach_far`, `reach_total`, `regard` — and both
    // `tests/gate.rs` and the judge already consume it.
    let json = args.iter().any(|a| a == "--json");

    let model = arg_value(&args, "--model").map(|s| match s.to_lowercase().as_str() {
        "q" | "baseline" => Model::Q,
        "sarsa" => Model::Sarsa,
        "sarsa-lambda" => Model::SarsaLambda,
        "mc" => Model::Mc,
        "mappo" => Model::Mappo,
        "ac" | "actor-critic" => Model::ActorCritic,
        "risen-learning" => Model::RisenLearning,
        "bc" => Model::Bc,

        "external" if args.iter().any(|a| a == "--agent") => Model::External,
        "external" => {
            eprintln!("--model external: the seat exists, and no occupant was supplied.");
            eprintln!();
            eprintln!("   `Model::External` is the seventh seat of `ALL_MODELS`. It does not");
            eprintln!("   fill from a flag alone: it fills from an `ExternalFactory`, and no");
            eprintln!("   learner of ours is compiled into it (D-10, and that holds).");
            eprintln!();
            eprintln!("   TO ENTER A CONTESTANT, hand it over as a PROCESS:");
            eprintln!();
            eprintln!("       cargo cooperation --model external --cell C1 --seed 11 \\");
            eprintln!("                            --json --agent \"python my_agent.py\"");
            eprintln!();
            eprintln!("   It speaks line-delimited JSON on stdin/stdout. Read");
            eprintln!("   `crates/gatherelay-harness/bin/wire_agent.rs` — the reference");
            eprintln!("   contestant, and the fixture our own tests run against. None of");
            eprintln!("   your code is compiled with ours, in any language.");
            eprintln!();
            eprintln!("   Without `--agent`, the full matrix prints `—` on that row:");
            eprintln!("   an empty cell, never a `0/5`.");
            std::process::exit(2);
        }
        _ => {
            eprintln!("Unknown model: {s}");
            eprintln!(
                "  known: q|baseline · sarsa · sarsa-lambda · mc · mappo · ac · risen-learning · bc · external"
            );
            std::process::exit(1);
        }
    });
    let cell = arg_value(&args, "--cell").map(|s| match s.to_uppercase().as_str() {
        "C1" => Cell::C1NearClear,
        "C2" => Cell::C2FarClear,
        "C3" => Cell::C3NearForest,
        "C4" => Cell::C4FarForest,
        "C5" => Cell::C5Composition,
        _ => {
            eprintln!("Unknown cell: {s}");
            std::process::exit(1);
        }
    });
    let seed = arg_value(&args, "--seed").map(|s| {
        s.parse::<u64>().unwrap_or_else(|e| {
            eprintln!("Invalid seed: {e}");
            std::process::exit(1);
        })
    });

    if args.iter().any(|a| a == "--agent") {
        let manager = arg_value(&args, "--assist").is_some_and(|a| {
            matches!(
                cooperation::parse_assist(&a),
                Ok(cooperation::Assist::Manager)
            )
        });
        let single = model == Some(Model::External)
            && cell.is_some()
            && seed.is_some()
            && json
            && !args.iter().any(|a| a == "--assist");
        if (!single && !manager)
            || args.iter().any(|a| {
                matches!(
                    a.as_str(),
                    "--campaign" | "--taught-campaign" | "--verdict-from" | "--export-marl-eval"
                )
            })
            || arg_value(&args, "--agent").is_none_or(|a| a.starts_with("--"))
        {
            eprintln!(
                "--agent requires --model external --cell C --seed S --json or --assist call-manager."
            );
            std::process::exit(2);
        }
    }

    if args.iter().any(|a| a == "--taught-campaign") {
        let levels = arg_value(&args, "--levels")
            .and_then(|v| v.parse().ok())
            .unwrap_or(cooperation::DEFAULT_LEVELS);
        cooperation::taught_campaign(levels, None, None, None);
        return;
    }

    if args.iter().any(|a| a == "--regard") {
        if cell.is_none() {
            eprintln!("--regard exige --cell");
            std::process::exit(1);
        }
        eprintln!("--regard requires a learner this repository does not contain.");
        eprintln!();
        eprintln!("Arms ② \"alone\" and ③ \"watched\" are Risen Learning teams: they need an");
        eprintln!("`ExternalFactory`, supplied by whoever OWNS the learner.");
        eprintln!("`gatherelay` depends on no engine, and that is the invariant this");
        eprintln!("whole repository exists to hold.");
        eprintln!();
        eprintln!("From a library:");
        eprintln!("    cooperation::run_regard_with(cell, seed, Some(&fabrique))");
        eprintln!("The socket: crates/gatherelay/policies/plug.rs");
        std::process::exit(2);
    }

    if let Some(aide) = arg_value(&args, "--assist") {
        let assist = match cooperation::parse_assist(&aide) {
            Ok(a) => a,
            Err(msg) => {
                eprintln!("{msg}");
                std::process::exit(1);
            }
        };
        let (Some(m), Some(c), Some(s)) = (model, cell, seed) else {
            eprintln!(
                "--assist requires --model, --cell and --seed: an arm of the triptych                  is ONE model on ONE cell at ONE seed"
            );
            std::process::exit(1);
        };
        let opts = cooperation::Opts {
            episodes: arg_value(&args, "--episodes")
                .and_then(|v| v.parse().ok())
                .unwrap_or_else(|| cooperation::default_taught_episodes(c)),
            levels: arg_value(&args, "--levels")
                .and_then(|v| v.parse().ok())
                .unwrap_or(cooperation::DEFAULT_LEVELS),
            // It requires the control to be keyed like the taught arm; without
            // that, every `lesson − none` delta compares TWO KEY SPACES. It was
            // switched off because a measurement seemed to forbid it ("SARSA
            // native 7700, SARSA taught 0") — but that measurement compared the
            // NATIVE control to the TAUGHT arm, so it moved two terms at once:
            // the key AND the lesson.
            //
            // `--native-control` restores the old regime, to replay a line
            // published before that day. It is not a default: it is an archive.
            key_control: !args.iter().any(|a| a == "--native-control"),
            trace,
            zero_start: args.iter().any(|a| a == "--zero"),
            // 🆕 The lesson posed AFTER the demonstrations — see `LessonWhen`.
            // `--after-demos` stays for compatibility (archive). `--when` is the
            // unified flag: `before` (default), `after`, `stuck` (the Regard as
            // diagnostic — gaze first, then behavioural fallback, with zero chosen
            // constant).
            lesson_when: match arg_value(&args, "--when").as_deref() {
                None => {
                    if args.iter().any(|a| a == "--after-demos") {
                        LessonWhen::AfterDemos
                    } else {
                        LessonWhen::BeforeDemos
                    }
                }
                Some("before") => LessonWhen::BeforeDemos,
                Some("after") => LessonWhen::AfterDemos,
                Some("stuck") => LessonWhen::WhenStuck,
                Some(other) => {
                    eprintln!(
                        "--when {other} unknown — expected: before (default) | after | stuck"
                    );
                    std::process::exit(2);
                }
            },
            replay_order: match arg_value(&args, "--replay-order").as_deref() {
                None | Some("forward") => ReplayOrder::Forward,
                Some("backward") => ReplayOrder::Backward,
                Some(other) => {
                    eprintln!(
                        "--replay-order {other} unknown — expected: forward (default) | backward"
                    );
                    std::process::exit(2);
                }
            },
        };
        let lessons = harvest_lessons(
            arg_value(&args, "--village").as_deref(),
            assist,
            opts.levels,
        );
        let village = arg_value(&args, "--village");
        if assist == cooperation::Assist::Manager {
            let partner = arg_value(&args, "--partner").map(|p| {
                let kind = match p.to_lowercase().as_str() {
                    "q" | "baseline" => Some(crate::learners::learner::LearnerKind::Baseline),
                    other => crate::learners::learner::LearnerKind::parse(other),
                };
                kind.unwrap_or_else(|| {
                    eprintln!(
                        "--partner {p} unknown — expected q | mc | sarsa | qlambda | sarsa-lambda"
                    );
                    std::process::exit(2);
                })
            });
            let manager: Option<crate::drivers::iql::ExternalFactory> = arg_value(&args, "--agent")
                .map(|c| {
                    let cmd = parse_agent(c);
                    let factory: crate::drivers::iql::ExternalFactory =
                        std::sync::Arc::new(move |_seat, _seed, _shared| {
                            Box::new(cooperation::submitted_seat_or_exit(&cmd))
                                as Box<dyn gatherelay::policies::Plugged>
                        });
                    factory
                });
            cooperation::run_taught_single_filmed(
                m,
                c,
                s,
                assist,
                &lessons,
                &[],
                village.as_deref(),
                opts,
                manager.as_ref(),
                partner,
                replay,
            );
            return;
        }
        if args.iter().any(|a| a == "--partner") {
            eprintln!("--partner is the manager's duo: it goes with --assist call-manager");
            std::process::exit(2);
        }
        cooperation::run_taught_single(m, c, s, assist, &lessons, village.as_deref(), opts);
        return;
    }

    if args.iter().any(|a| a == "--stamp") {
        println!("{}", env!("GATHER_GIT_HASH"));
        return;
    }

    if let Some(dir) = arg_value(&args, "--export-marl-eval") {
        match cooperation::to_marl_eval(std::path::Path::new(&dir)) {
            Ok(json) => println!("{json}"),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
        return;
    }

    if let Some(dir) = arg_value(&args, "--campaign") {
        let seeds = cooperation::campaign_seeds();
        if let Err(e) = cooperation::run_campaign(std::path::Path::new(&dir), &seeds) {
            eprintln!("{e}");
            std::process::exit(1);
        }
        return;
    }

    if let Some(dir) = arg_value(&args, "--verdict-from") {
        // The seeds of the PUBLISHED campaign — never those of the
        // visualisation profile, which "decides nothing". A directory's verdict
        // is read at the resolution of the matrix it claims to render.
        let seeds = cooperation::campaign_seeds();
        if let Err(e) = cooperation::verdict_from_dir(std::path::Path::new(&dir), &seeds) {
            eprintln!("{e}");
            std::process::exit(1);
        }
        return;
    }

    // The bench already threads `Option<&ExternalFactory>` through every arm
    // function; what was missing was anything that BUILT one. This does, from a
    // command line, so a contestant we never compiled can occupy a scored seat.
    let agent_cmd = arg_value(&args, "--agent").map(parse_agent);
    if model == Some(Model::External) && agent_cmd.is_none() {
        eprintln!("Missing external agent command.");
        std::process::exit(2);
    }

    let external: Option<crate::drivers::iql::ExternalFactory> = agent_cmd.map(|cmd| {
        let factory: crate::drivers::iql::ExternalFactory =
            std::sync::Arc::new(move |_seat, _seed, _shared| {
                // A submission is not seeded by us: it is a process, and its
                // determinism is its own business. The seat argument is unused for
                // the same reason — every seat gets an identical, independent
                // contestant, and telling one of them it is "seat 1" would be a
                // channel the protocol does not have.
                let seat = cooperation::submitted_seat_or_exit(&cmd);
                Box::new(seat) as Box<dyn gatherelay::policies::Plugged>
            });
        factory
    });

    match (model, cell, seed) {
        // `run_arm_with(…, None)` rather than `run_arm`: that is the entry point
        // `tests/gate.rs` and the judge already take, so the launcher reads exactly
        // what the judges read. *Two doors to the same arm would end up diverging
        // by a field.*
        (Some(m), Some(c), Some(s)) if json => {
            let film_dir = arg_value(&args, "--film-exam");
            let film_win = args.iter().any(|a| a == "--film-win");
            if film_dir.is_some() {
                if film_win {
                    cooperation::film_the_first_winning_exam_episode();
                } else if let Some(n) = arg_value(&args, "--film-episode") {
                    let n: usize = n.parse().unwrap_or_else(|_| {
                        eprintln!("--film-episode wants an episode number, got {n:?}");
                        std::process::exit(2);
                    });
                    cooperation::film_exam_episode(n);
                } else {
                    cooperation::film_the_first_exam_episode();
                }
            }
            let reading = cooperation::run_arm_with(m, c, s, external.as_ref());
            if risen {
                let mut record: serde_json::Value =
                    serde_json::from_str(&reading).expect("arm must return JSON");
                record["declared_agent"] = serde_json::json!("risen-learning");
                println!("{record}");
            } else {
                println!("{reading}");
            }
            if let Some(dir) = film_dir {
                let Some(mut frames) = cooperation::take_the_exam_film() else {
                    eprintln!(
                        "--film-exam: {}",
                        if film_win {
                            "this arm's exam has no winning episode to film"
                        } else {
                            "this arm's exam filmed nothing"
                        }
                    );
                    std::process::exit(1);
                };
                frames[0]["seed"] = serde_json::json!(s);
                let ep = frames[0]
                    .get("exam_ep")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                let name = format!(
                    "{}_{}_{s}.exam{ep}.json",
                    arg_value(&args, "--model")
                        .unwrap_or_default()
                        .to_lowercase(),
                    arg_value(&args, "--cell")
                        .unwrap_or_default()
                        .to_uppercase()
                );
                let path = std::path::Path::new(&dir).join(name);
                if let Err(e) = std::fs::create_dir_all(&dir).and_then(|_| {
                    std::fs::write(&path, serde_json::Value::Array(frames).to_string())
                }) {
                    eprintln!("--film-exam: {e}");
                    std::process::exit(1);
                }
                eprintln!("  exam film: {}", path.display());
            }
        }
        (Some(m), Some(c), Some(s)) => cooperation::run_single(m, c, s, trace, replay),
        (Some(m), None, None) => cooperation::run_model_all_cells(m, trace, replay),
        (None, None, None) => cooperation::run(trace),

        (m, c, se) => {
            let missing: Vec<&str> = [
                (m.is_none(), "--model"),
                (c.is_none(), "--cell"),
                (se.is_none(), "--seed"),
            ]
            .iter()
            .filter_map(|(absent, nom)| absent.then_some(*nom))
            .collect();
            eprintln!(
                "partial filter: {} is missing.\n   One arm needs all three (`--model M --cell C --seed S`). `--model M` alone runs every cell, and no filter runs the whole matrix.",
                missing.join(" and ")
            );
            std::process::exit(2);
        }
    }
}

/// Every flag in [`FLAGS`] goes through [`arg_value`], which compares
/// `a == flag`: **none of them understands the `--flag=value` form**. Written
/// that way, the option vanishes. For `--model`, `--cell` and `--seed` that is
/// harmless — their absence yields an empty `Option` and the default mode is
/// printed at the head of the output. But `--assist` is guarded by an
/// `if let Some(…)`: **its absence signals nothing, and the ORDINARY arm runs
/// under the taught arm's name.**
///
/// Measured: `--assist=coequipier` ran a plain Q, and only the missing
/// `[taught — one arm of the triptych]` report gave it away. *A CLI that
/// silently ignores what it does not understand turns a typo into ANOTHER
/// EXPERIMENT, under the same name.*
// `--repetitions` was DECLARED and had no handler at all: its only occurrence in
// the repository was this list. It is removed.
//
// And the reverse, which is worse: `--zero`, `--after-demos` and `--replay-order` each
// had a handler, documented at length as a deliberate device — and
// `refuse_unknown_flags` REJECTED them, because they were missing here. The
// refusal of `--replay-order` even had its own error message, unreachable.
const FLAGS: &[&str] = &[
    "--assist",
    "--after-demos",
    // `--taught-campaign` arrived with its handle (higher in this file) and
    // WITHOUT its line here: `refuse_unknown_flags` therefore rejected it before
    // it reached anything. A campaign written, compiled, tested — and
    // unreachable from the command line.
    //
    // The pattern is constant, and it has now cost five times: *the CLI refuses
    // what it understands, and advertises what it does not serve.*
    "--taught-campaign",
    "--cell",
    "--episodes",
    "--json",
    "--model",
    "--levels",
    "--replay-order",
    "--when",
    "--replay",
    "--seed",
    "--native-control",
    "--trace",
    "--agent",
    "--campaign",
    "--export-marl-eval",
    "--stamp",
    "--verdict-from",
    "--film-exam",
    "--film-episode",
    "--film-win",
    "--village",
    "--regard",
    "--zero",
    "--partner",
];

fn refuse_unknown_flags(args: &[String]) {
    for a in args.iter().skip(1) {
        if a.starts_with("--") && !FLAGS.contains(&a.as_str()) {
            eprintln!(
                "unknown flag: {a}
                 Values are given with a SPACE (`--assist shown`), never with `=`.
                 An unrecognised flag would run ANOTHER arm under the same name —
                 refusal rather than fallback.
                 Known assists: none | lesson | shown | scripted | archive."
            );
            std::process::exit(1);
        }
    }
}

fn arg_value(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

/// It REFUSES rather than returning an empty harvest: an empty one would make
/// the taught arm silently become its own control, and the campaign would
/// report "teaching adds nothing" from a build that could never teach.
fn harvest_lessons(
    _village: Option<&str>,
    assist: cooperation::Assist,
    _levels: u8,
) -> Vec<cooperation::LessonRows> {
    let reads_a_village = matches!(
        assist,
        cooperation::Assist::Lesson | cooperation::Assist::Shown(cooperation::Demonstrator::Aimer)
    );
    if reads_a_village {
        eprintln!(
            "--assist={} requires the engine (private crate): reading a sealed village needs Risen Learning.
             Without it this arm would become its own control, in silence.",
            if assist == cooperation::Assist::Lesson {
                "lesson"
            } else {
                "archive"
            }
        );
        std::process::exit(1);
    }
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::FLAGS;

    #[test]
    fn agent_arguments_preserve_spaces_without_shell_expansion() {
        let parsed = super::agent_words(r#"["my agent","a b"]"#).unwrap();
        assert_eq!(parsed, ["my agent", "a b"]);
        assert!(super::agent_words("[]").is_none());
        assert!(super::agent_words("  ").is_none());
    }

    /// `FLAGS` is one list and `main`'s reads are another, and until this guard nothing
    /// paired them. The comment above the table has counted the cost: **five times**, and
    /// always the same shape — `--regard`,
    /// `--taught-campaign`, and the fourth of that same morning.
    ///
    /// Both directions fail differently, so both are checked:
    ///
    /// ```text
    /// declared, not handled   the CLI ADVERTISES what it does not serve
    /// handled, not declared   `refuse_unknown_flags` REFUSES what it understands
    /// ```
    #[test]
    fn a_declared_flag_has_a_handler() {
        let source = include_str!("cli.rs");
        let start = source
            .find("const FLAGS:")
            .expect("the table is named `FLAGS`");
        let end = source[start..]
            .find("\n];")
            .map(|i| start + i)
            .expect("the table closes");
        let code: String = source
            .lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join(
                "
",
            );
        let outside = format!("{}{}", &source[..start], &source[end..]);

        let unhandled: Vec<&str> = FLAGS
            .iter()
            .copied()
            .filter(|f| !outside.contains(&format!("\"{f}\"")))
            .collect();
        assert!(
            unhandled.is_empty(),
            "declared in FLAGS and handled NOWHERE: {unhandled:?}. \
             The CLI would advertise what it does not serve."
        );

        let mut undeclared = Vec::new();
        let mut rest = code.as_str();
        while let Some(i) = rest.find("\"--") {
            let after = &rest[i + 1..];
            if let Some(j) = after.find('"') {
                let flag = &after[..j];
                if flag.len() > 2
                    && flag[2..]
                        .chars()
                        .all(|c| c.is_ascii_lowercase() || c == '-')
                    && !FLAGS.contains(&flag)
                    && !undeclared.contains(&flag.to_string())
                {
                    undeclared.push(flag.to_string());
                }
                rest = &after[j..];
            } else {
                break;
            }
        }
        assert!(
            undeclared.is_empty(),
            "read by this file and ABSENT from FLAGS: {undeclared:?}. \
             `refuse_unknown_flags` would reject a flag this binary understands."
        );
    }
}
