//! The manager's challenge: a participant's process answers the Call (`call-manager`) and
//! teaches a tabular student — or a duo of two colours (`--partner`). The row is announced in
//! `bench/claims-manager.tsv`; this judge replays the WITNESS (`none`) and the MANAGED arm on
//! the announced seed, and confronts two things:
//!
//! - `far`, of the managed arm, as `judge.rs` confronts it;
//! - the READING, `play`'s `teaching_reading(witness, managed)` — helped, unchanged, hurt.
//!   A manager that announces « helped » where the witness already won is refused: helping
//!   needs a losing witness, and the figure says nothing a reading has not said.
//!
//! `judge.rs` refuses an `external` row: its factory is the third party's. Here the factory
//! is built from the announced COMMAND, as for a manager — so an `external` seat is announced
//! in `bench/claims-external.tsv` and recomputed by this judge, behind the same cut.
//!
//! For every judged row, on C3 to C5 only, `NONCES_PER_ROW` fresh seeds are drawn with
//! `gatherelay::play::draw_nonce` from `JUDGE_ENTROPY`, replayed and PUBLISHED — never
//! compared to an announcement. C1 and C2 get none: there the seed has no effect on the
//! world (`Cell::seed_draws_world`), and the judge says so.
//!
//! ```bash
//! cargo test -p gatherelay-harness --test judge_manager --release -- --ignored --nocapture
//! ```

use gatherelay::play::{Reading, teaching_reading, verdict};
use gatherelay_harness::cooperation::{Cell, Model, judge_manager_arm, run_arm_with};
use gatherelay_harness::learners::learner::LearnerKind;

const NONCES_PER_ROW: usize = 5;
const MAX_ROWS: usize = 3;

fn world_of(cell: Cell) -> gatherelay::play::Cell {
    let id = match cell {
        Cell::C1NearClear => "C1",
        Cell::C2FarClear => "C2",
        Cell::C3NearForest => "C3",
        Cell::C4FarForest => "C4",
        Cell::C5Composition => "C5",
    };
    gatherelay::play::Cell::parse(id).expect("C1 … C5 are the arena's cells")
}

/// The nonces of row `i`: none on C1 and C2, `NONCES_PER_ROW` on C3 to C5.
fn nonces(cell: Cell, entropy: u64, i: usize) -> Result<Vec<u64>, String> {
    let world = world_of(cell);
    if !world.seed_draws_world() {
        return Ok(Vec::new());
    }
    (0..NONCES_PER_ROW)
        .map(|k| {
            let e = entropy ^ ((i as u64) << 32) ^ (k as u64);
            gatherelay::play::draw_nonce(e, world).map_err(|r| format!("{r:?}"))
        })
        .collect()
}

/// The entropy the nonces come from: `JUDGE_ENTROPY` (the CI sets and prints it), or the
/// clock. Published either way: a nonce is not a secret.
fn judge_entropy() -> u64 {
    std::env::var("JUDGE_ENTROPY")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0)
        })
}

/// Extract `far` from the JSON `run_arm_with` returns, as `judge.rs` does, without a JSON
/// dependency.
fn far_of(json: &str) -> Result<u32, String> {
    let key = "\"far\":";
    let i = json
        .find(key)
        .ok_or_else(|| format!("no `far` field in the reading: {json}"))?;
    let rest = &json[i + key.len()..];
    let end = rest
        .find(|c: char| !c.is_ascii_digit() && c != ' ')
        .unwrap_or(rest.len());
    rest[..end]
        .trim()
        .parse::<u32>()
        .map_err(|e| format!("unreadable `far` ({e}) in: {json}"))
}

/// One announced row, exactly as it is written.
struct Announcement {
    student: Model,
    partner: Option<LearnerKind>,
    cell: Cell,
    seed: u64,
    far: u32,
    reading: Reading,
    command: Vec<String>,
    line: usize,
}

fn colour(name: &str) -> Result<(Model, LearnerKind), String> {
    match name {
        "q" | "baseline" => Ok((Model::Q, LearnerKind::Baseline)),
        "sarsa" => Ok((Model::Sarsa, LearnerKind::Sarsa)),
        "mc" => Ok((Model::Mc, LearnerKind::Mc)),
        "sarsa-lambda" => Ok((Model::SarsaLambda, LearnerKind::SarsaLambda)),
        other => Err(format!(
            "{other:?} is not a colour with a table (q · sarsa · mc · sarsa-lambda)"
        )),
    }
}

fn cell_of(name: &str) -> Result<Cell, String> {
    match name.to_uppercase().as_str() {
        "C1" => Ok(Cell::C1NearClear),
        "C2" => Ok(Cell::C2FarClear),
        "C3" => Ok(Cell::C3NearForest),
        "C4" => Ok(Cell::C4FarForest),
        "C5" => Ok(Cell::C5Composition),
        other => Err(format!("unknown cell {other:?}")),
    }
}

fn reading_of(word: &str) -> Result<Reading, String> {
    match word {
        "helped" => Ok(Reading::Helped),
        "unchanged" => Ok(Reading::Unchanged),
        "hurt" => Ok(Reading::Hurt),
        other => Err(format!(
            "{other:?} is not a reading (helped · unchanged · hurt)"
        )),
    }
}

fn read_announcement(raw: &str) -> Result<Vec<Announcement>, String> {
    let mut out = Vec::new();
    for (i, line) in raw.lines().enumerate() {
        let n = i + 1;
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = t.split('\t').map(str::trim).collect();
        if f.len() != 7 {
            return Err(format!(
                "line {n}: {} fields, 7 expected (student partner cell seed far reading command)",
                f.len()
            ));
        }
        let err = |e: String| format!("line {n}: {e}");
        let (student, _) = colour(f[0]).map_err(err)?;
        let partner = match f[1] {
            "-" => None,
            p => Some(colour(p).map_err(err)?.1),
        };
        let command: Vec<String> = f[6].split_whitespace().map(str::to_string).collect();
        if command.is_empty() {
            return Err(format!("line {n}: no manager command"));
        }
        out.push(Announcement {
            student,
            partner,
            cell: cell_of(f[2]).map_err(err)?,
            seed: f[3].parse().map_err(|e| format!("line {n}: seed {e}"))?,
            far: f[4].parse().map_err(|e| format!("line {n}: far {e}"))?,
            reading: reading_of(f[5]).map_err(err)?,
            command,
            line: n,
        });
    }
    Ok(out)
}

/// The manager, seated through the same plug as a submitted seat.
fn factory(command: Vec<String>) -> gatherelay_harness::drivers::iql::ExternalFactory {
    std::sync::Arc::new(move |_seat, _seed, _village| {
        Box::new(gatherelay_harness::cooperation::submitted_seat_or_exit(
            &command,
        )) as Box<dyn gatherelay::policies::Plugged>
    })
}

/// What the judge says of one row: `Ok(line)` or the disagreement, in words.
fn judge(a: &Announcement) -> Result<String, String> {
    let (witness, managed) = judge_manager_arm(
        a.student,
        a.partner,
        a.cell,
        a.seed,
        &factory(a.command.clone()),
    )?;
    let reading = teaching_reading(verdict(witness.0, witness.2), verdict(managed.0, managed.2));
    let said = format!(
        "line {}: witness {:?} · managed {:?} · {reading:?}",
        a.line, witness, managed
    );
    if managed.1 != a.far {
        return Err(format!(
            "{said} — far announced {}, recomputed {}",
            a.far, managed.1
        ));
    }
    if reading != a.reading {
        return Err(format!(
            "{said} — reading announced {:?}, recomputed {reading:?}",
            a.reading
        ));
    }
    Ok(said)
}

#[test]
#[ignore]
fn the_announced_managers_are_recomputed() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../bench/claims-manager.tsv"
    );
    let raw = std::fs::read_to_string(path).expect("bench/claims-manager.tsv exists");
    let rows = read_announcement(&raw).unwrap_or_else(|e| panic!("{e}"));
    assert!(
        rows.len() <= MAX_ROWS,
        "{} manager rows announced, this judge accepts at most {MAX_ROWS}",
        rows.len()
    );
    let mut failures = Vec::new();
    for a in &rows {
        match judge(a) {
            Ok(line) => println!("{line}"),
            Err(e) => failures.push(e),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    println!("{} manager rows recomputed", rows.len());

    let entropy = judge_entropy();
    println!("NONCES — entropy {entropy} (published, never compared to an announcement)");
    for (i, a) in rows.iter().enumerate() {
        let drawn = nonces(a.cell, entropy, i).unwrap_or_else(|e| panic!("nonces — {e}"));
        if drawn.is_empty() {
            println!(
                "  line {}: no nonce — on this cell the seed has no effect on the world",
                a.line
            );
        }
        for nonce in drawn {
            let (w, m) = judge_manager_arm(
                a.student,
                a.partner,
                a.cell,
                nonce,
                &factory(a.command.clone()),
            )
            .unwrap_or_else(|e| panic!("line {} nonce {nonce} — {e}", a.line));
            let reading = teaching_reading(verdict(w.0, w.2), verdict(m.0, m.2));
            println!(
                "  line {} nonce {nonce} : witness far {} · managed far {} · {reading:?}",
                a.line, w.1, m.1
            );
        }
    }
}

struct Seat {
    cell: Cell,
    seed: u64,
    far: u32,
    command: Vec<String>,
    line: usize,
}

fn read_seats(raw: &str) -> Result<Vec<Seat>, String> {
    let mut out = Vec::new();
    for (i, line) in raw.lines().enumerate() {
        let n = i + 1;
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = t.split('\t').map(str::trim).collect();
        if f.len() != 4 {
            return Err(format!(
                "line {n}: {} fields, 4 expected (cell seed far command)",
                f.len()
            ));
        }
        let command: Vec<String> = f[3].split_whitespace().map(str::to_string).collect();
        if command.is_empty() {
            return Err(format!("line {n}: no seat command"));
        }
        out.push(Seat {
            cell: cell_of(f[0]).map_err(|e| format!("line {n}: {e}"))?,
            seed: f[1].parse().map_err(|e| format!("line {n}: seed {e}"))?,
            far: f[2].parse().map_err(|e| format!("line {n}: far {e}"))?,
            command,
            line: n,
        });
    }
    Ok(out)
}

/// `far` of the `external` arm, the seat occupied by `command`.
fn seat_far(command: &[String], cell: Cell, seed: u64) -> Result<u32, String> {
    far_of(&run_arm_with(
        Model::External,
        cell,
        seed,
        Some(&factory(command.to_vec())),
    ))
}

#[test]
#[ignore]
fn the_announced_external_seats_are_recomputed() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../bench/claims-external.tsv"
    );
    let raw = std::fs::read_to_string(path).expect("bench/claims-external.tsv exists");
    let seats = read_seats(&raw).unwrap_or_else(|e| panic!("{e}"));
    assert!(
        seats.len() <= MAX_ROWS,
        "{} seats announced, this judge accepts at most {MAX_ROWS}",
        seats.len()
    );
    let mut failures = Vec::new();
    for s in &seats {
        match seat_far(&s.command, s.cell, s.seed) {
            Ok(far) if far == s.far => println!("line {}: far {far}", s.line),
            Ok(far) => failures.push(format!(
                "line {}: far announced {}, recomputed {far}",
                s.line, s.far
            )),
            Err(e) => failures.push(format!("line {}: {e}", s.line)),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    println!("{} external seats recomputed", seats.len());

    let entropy = judge_entropy();
    println!("NONCES — entropy {entropy} (published, never compared to an announcement)");
    for (i, s) in seats.iter().enumerate() {
        let drawn = nonces(s.cell, entropy, i).unwrap_or_else(|e| panic!("nonces — {e}"));
        if drawn.is_empty() {
            println!(
                "  line {}: no nonce — on this cell the seed has no effect on the world",
                s.line
            );
        }
        for nonce in drawn {
            let far = seat_far(&s.command, s.cell, nonce)
                .unwrap_or_else(|e| panic!("line {} nonce {nonce} — {e}", s.line));
            println!("  line {} nonce {nonce} : far = {far}", s.line);
        }
    }
}

/// The seats' reader refuses by line, like the managers'.
#[test]
fn a_malformed_seat_is_a_failure_never_a_skip() {
    assert!(read_seats("# a comment\n\n").unwrap().is_empty());
    for bad in [
        "C2\t42\t0",              // three fields
        "C9\t42\t0\tpython m.py", // unknown cell
        "C2\tx\t0\tpython m.py",  // seed
        "C2\t42\t0\t ",           // no command
    ] {
        assert!(read_seats(bad).is_err(), "accepted: {bad:?}");
    }
    let ok = read_seats("C3\t11\t0\tpython -u m.py").unwrap();
    assert_eq!(ok[0].command, ["python", "-u", "m.py"]);
}

#[test]
fn the_seat_door_recomputes_the_reference_agent() {
    let agent = vec![env!("CARGO_BIN_EXE_wire-agent").to_string()];
    let far = seat_far(&agent, Cell::C1NearClear, 11).expect("the reference agent sits");
    assert_eq!(
        far,
        seat_far(&agent, Cell::C1NearClear, 11).unwrap(),
        "same seat, same seed, same far"
    );
}

#[test]
fn nonces_only_where_the_seed_reaches_the_world() {
    assert!(nonces(Cell::C1NearClear, 0xA11CE, 0).unwrap().is_empty());
    assert!(nonces(Cell::C2FarClear, 0xA11CE, 0).unwrap().is_empty());
    for cell in [Cell::C3NearForest, Cell::C4FarForest, Cell::C5Composition] {
        let a = nonces(cell, 0xA11CE, 0).unwrap();
        assert_eq!(a.len(), NONCES_PER_ROW);
        assert_eq!(
            a,
            nonces(cell, 0xA11CE, 0).unwrap(),
            "same entropy, same nonces"
        );
        assert_ne!(
            a,
            nonces(cell, 0xA11CE, 1).unwrap(),
            "another row, other nonces"
        );
    }
}

/// The reader refuses what it does not understand — by line, never in silence.
#[test]
fn a_malformed_row_is_a_failure_never_a_skip() {
    assert!(read_announcement("# a comment\n\n").unwrap().is_empty());
    for bad in [
        "sarsa\t-\tC2\t42\t0\tunchanged",                       // six fields
        "risen-learning\t-\tC2\t42\t0\tunchanged\tpython m.py", // Risen Learning is not a student here
        "sarsa\texternal\tC2\t42\t0\tunchanged\tpython m.py",   // a partner is a table
        "sarsa\t-\tC9\t42\t0\tunchanged\tpython m.py",
        "sarsa\t-\tC2\t42\t0\tbetter\tpython m.py",
        "sarsa\t-\tC2\t42\t0\tunchanged\t ",
    ] {
        assert!(read_announcement(bad).is_err(), "accepted: {bad:?}");
    }
    let ok = read_announcement("sarsa\tq\tC2\t42\t0\tunchanged\tpython -u m.py").unwrap();
    assert_eq!(ok[0].partner, Some(LearnerKind::Baseline));
    assert_eq!(ok[0].command, ["python", "-u", "m.py"]);
}

#[test]
fn the_judge_catches_a_wrong_far_and_a_wrong_reading() {
    let agent = env!("CARGO_BIN_EXE_wire-agent").to_string();
    let base = |far: u32, reading: Reading| Announcement {
        student: Model::Q,
        partner: None,
        cell: Cell::C1NearClear,
        seed: 11,
        far,
        reading,
        command: vec![agent.clone()],
        line: 1,
    };
    // Whatever the true figures are, they are recomputed once and confronted twice.
    let (w, m) = judge_manager_arm(
        Model::Q,
        None,
        Cell::C1NearClear,
        11,
        &factory(vec![agent.clone()]),
    )
    .expect("the reference agent manages");
    let truth = teaching_reading(verdict(w.0, w.2), verdict(m.0, m.2));
    assert!(judge(&base(m.1, truth)).is_ok());
    assert!(
        judge(&base(m.1 + 1, truth))
            .unwrap_err()
            .contains("far announced")
    );
    let wrong = if truth == Reading::Helped {
        Reading::Hurt
    } else {
        Reading::Helped
    };
    assert!(
        judge(&base(m.1, wrong))
            .unwrap_err()
            .contains("reading announced")
    );
}
