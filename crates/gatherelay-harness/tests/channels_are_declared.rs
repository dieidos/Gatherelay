use std::collections::BTreeSet;
use std::path::PathBuf;

/// The repository root — derived from the manifest, never from the working
/// directory. `CARGO_MANIFEST_DIR` is `<root>/crates/gatherelay-harness`.
fn repo_root() -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.pop();
    p.pop();
    p
}

const SEATS: [&str; 4] = ["🔴 D", "🔵 C", "🟡 I", "🟢 S"];

/// The channels the CODE knows, read from the one place the compiler keeps
/// exhaustive: `Assist::slug()`.
fn slugs_in_code() -> BTreeSet<String> {
    let src = std::fs::read_to_string(
        repo_root().join("crates/gatherelay-harness/bench/taught/vocabulary.rs"),
    )
    .expect("vocabulary.rs is readable");
    let body = src
        .split_once("fn slug(self) -> &'static str {")
        .expect("🔴 `Assist::slug` no longer has the shape this guard reads — if it moved, this guard must follow it, not be deleted")
        .1
        .split_once("\n    }")
        .expect("the match closes")
        .0;
    body.lines()
        .filter_map(|l| l.trim().strip_prefix("Assist::"))
        .filter_map(|l| l.split_once(" => \""))
        .filter_map(|(_, rest)| rest.split_once('"'))
        .map(|(slug, _)| slug.to_string())
        .collect()
}

/// The rows the DOCUMENT declares, and how many cells each one carries.
fn rows_in_document(text: &str) -> Vec<(String, usize)> {
    let text = text
        .split_once("MATRIX:BEGIN")
        .expect(
            "🔴 `bench/CHANNELS.md` no longer carries its `MATRIX:BEGIN` marker — this \
             guard reads BETWEEN the marks; without them it would survey the legend as \
             if it were the matrix",
        )
        .1
        .split_once("MATRIX:END")
        .expect("🔴 `MATRIX:END` is missing — an unbounded perimeter is not a perimeter")
        .0;
    text.lines()
        .filter(|l| l.starts_with("| `"))
        .filter_map(|l| {
            let slug = l.split('`').nth(1)?;
            // A markdown row is `| a | b | c |`: splitting on '|' yields an empty
            // head and an empty tail, so the cells are what lies between.
            let cells = l.split('|').skip(1).count().saturating_sub(1);
            Some((slug.to_string(), cells))
        })
        .collect()
}

#[test]
fn every_channel_of_this_repository_has_its_row() {
    let doc = repo_root().join("bench/CHANNELS.md");
    let text = std::fs::read_to_string(&doc).unwrap_or_else(|e| {
        panic!(
            "🔴 `bench/CHANNELS.md` unreadable ({e}) — the matrix is the \
             subject of this guard; a missing document is not a passing test"
        )
    });

    let code = slugs_in_code();
    let rows = rows_in_document(&text);
    let declared: BTreeSet<String> = rows.iter().map(|(s, _)| s.clone()).collect();

    // ── sanity: a broken survey must not pass for agreement ──────────────────
    assert!(
        code.len() >= 10,
        "🔴 only {} channel(s) read from `Assist::slug` — the survey is wrong, not \
         the code: this guard knows of twelve",
        code.len()
    );
    assert!(
        rows.len() >= 10,
        "🔴 only {} row(s) read from `bench/CHANNELS.md` — the parse is wrong, not the \
         document",
        rows.len()
    );

    let missing: Vec<_> = code.difference(&declared).cloned().collect();
    assert!(
        missing.is_empty(),
        "🔴 channel(s) that EXIST in the code and have no row in `bench/CHANNELS.md`: \
         {missing:?}\n   A channel with no row is a teaching path nobody can situate — \
         and the matrix would read as complete while it is not."
    );

    let ghost: Vec<_> = declared.difference(&code).cloned().collect();
    assert!(
        ghost.is_empty(),
        "🔴 row(s) in `bench/CHANNELS.md` naming a channel NO code produces: {ghost:?}\n   \
         A row that outlives its channel is a dead anchor: it is read, believed, and \
         wrong."
    );

    let expected = 1 + SEATS.len();
    let malformed: Vec<_> = rows
        .iter()
        .filter(|(_, cells)| *cells != expected)
        .map(|(slug, cells)| format!("`{slug}` a {cells} cellule(s), il en faut {expected}"))
        .collect();
    assert!(
        malformed.is_empty(),
        "row(s) of `bench/CHANNELS.md` without one cell per seat (1 name + {} seats): {malformed:?}",
        SEATS.len()
    );

    for seat in SEATS {
        assert!(
            text.contains(seat),
            "🔴 seat {seat} is a column of this matrix and the document never names \
             it — a column whose head is missing cannot be read"
        );
    }
}

#[test]
fn the_scanner_counts_cells_and_ignores_prose() {
    let rows = rows_in_document(
        "| `⏳` | a legend, BEFORE the perimeter: must not be read |\n\
         MATRIX:BEGIN\n\
         | `call-risen-learning` | ⏳ | ⏳ | ⏳ | ⏳ ◆ |\n\
         | `diff-aimer` | ✅ `1/3` | ✅ `2/8` |\n\
         text that cites `call-risen-learning` without being a row\n\
         | seat | its manner | occupant |\n\
         MATRIX:END\n\
         | `⛔` | a second legend, AFTER the perimeter |\n",
    );
    assert_eq!(
        rows,
        vec![
            ("call-risen-learning".to_string(), 5),
            ("diff-aimer".to_string(), 3),
        ],
        "the scanner must read only between the two marks, count the cells, and ignore prose and tables whose first cell is not a key"
    );
}

fn pattern_by_slug() -> Vec<(String, String)> {
    let src = std::fs::read_to_string(
        repo_root().join("crates/gatherelay-harness/bench/taught/vocabulary.rs"),
    )
    .expect("vocabulary.rs is readable");
    let body = src
        .split_once("fn slug(self) -> &'static str {")
        .expect("🔴 `Assist::slug` no longer has the shape this guard reads")
        .1
        .split_once("\n    }")
        .expect("the match closes")
        .0;
    body.lines()
        .filter_map(|l| l.trim().strip_prefix("Assist::"))
        .filter_map(|l| l.split_once(" => \""))
        .filter_map(|(pat, rest)| {
            Some((
                format!("Assist::{pat}"),
                rest.split_once('"')?.0.to_string(),
            ))
        })
        .collect()
}

fn reachable_from_the_command_line() -> BTreeSet<String> {
    let src = std::fs::read_to_string(
        repo_root().join("crates/gatherelay-harness/bench/taught/the_campaign.rs"),
    )
    .expect("the_campaign.rs is readable");
    let body = src
        .split_once("pub fn parse_assist(")
        .expect("guard failed")
        .1;
    let body = body.split_once("\n}").expect("the function closes").0;
    pattern_by_slug()
        .into_iter()
        .filter(|(pat, _)| body.contains(pat.as_str()))
        .map(|(_, slug)| slug)
        .collect()
}

fn declared_unreachable(text: &str) -> BTreeSet<String> {
    let Some(rest) = text.split_once("UNREACHABLE:BEGIN") else {
        return BTreeSet::new();
    };
    let block = rest
        .1
        .split_once("UNREACHABLE:END")
        .expect("guard failed")
        .0;
    block
        .lines()
        .filter(|l| l.starts_with("| `"))
        .filter_map(|l| l.split('`').nth(1).map(str::to_string))
        .collect()
}

#[test]
fn a_channel_no_command_can_reach_says_so() {
    let doc = repo_root().join("bench/CHANNELS.md");
    let text = std::fs::read_to_string(&doc).expect("bench/CHANNELS.md is readable");

    let all = slugs_in_code();
    let reachable = reachable_from_the_command_line();

    assert!(
        reachable.len() >= 8,
        "only {} reachable channel(s) read from `parse_assist`: the survey is wrong, not the code",
        reachable.len()
    );

    let out_of_reach: BTreeSet<String> = all.difference(&reachable).cloned().collect();
    let declared = declared_unreachable(&text);

    let hidden: Vec<_> = out_of_reach.difference(&declared).cloned().collect();
    assert!(
        hidden.is_empty(),
        "channel(s) no `--assist` word reaches and the document does not declare: {hidden:?}"
    );

    let stale: Vec<_> = declared.difference(&out_of_reach).cloned().collect();
    assert!(
        stale.is_empty(),
        "channel(s) declared unreachable that `parse_assist` does reach: {stale:?}"
    );
}
