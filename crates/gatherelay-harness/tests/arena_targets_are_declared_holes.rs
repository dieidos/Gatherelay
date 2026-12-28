const TRACKS: [&str; 7] = [
    "llm-duo",
    "llm-duo-rire",
    "llm-coordinated",
    "llm-lesson",
    "human-llm",
    "manager",
    "llm-economy",
];

#[test]
fn every_arena_track_has_its_row_and_every_cell_is_a_hole_or_a_prediction() {
    let raw = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../bench/targets/arena_llm.tsv"
    ))
    .unwrap();
    let mut rows = raw
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'));
    let header: Vec<&str> = rows.next().expect("a header").split('\t').collect();
    assert_eq!(
        header,
        ["model", "C1", "C2", "C3", "C4", "C5", "C1R"],
        "the header names the five cells, then C1R (this grid only)"
    );
    let mut seen = Vec::new();
    for row in rows {
        let cols: Vec<&str> = row.split('\t').collect();
        assert_eq!(
            cols.len(),
            7,
            "a row has a track, five cells and C1R: {row:?}"
        );
        assert!(
            TRACKS.contains(&cols[0]),
            "an unknown track {:?} — a new track is pre-registered here AND in this guard",
            cols[0]
        );
        assert!(!seen.contains(&cols[0]), "track {:?} twice", cols[0]);
        for c in &cols[1..] {
            let ok = *c == "?" || c.parse::<u8>().is_ok_and(|n| n <= 5);
            assert!(
                ok,
                "{}: {c:?} is neither a declared hole `?` nor a prediction 0..5",
                cols[0]
            );
        }
        seen.push(cols[0]);
    }
    for t in TRACKS {
        assert!(
            seen.contains(&t),
            "the track {t:?} lost its pre-registered row"
        );
    }
}
