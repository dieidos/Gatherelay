use std::collections::BTreeSet;
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn source() -> String {
    std::fs::read_to_string(root().join("learners/learner.rs")).expect("guard failed")
}

fn variantes(src: &str) -> BTreeSet<String> {
    let open = ["pub enum ", "LearnerKind {"].concat();
    let at = src.find(&open).expect("guard failed");
    let corps = &src[at + open.len()..];
    let end = corps.find("\n}").expect("guard failed");
    corps[..end]
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('/') && !l.starts_with('#'))
        .filter_map(|l| l.strip_suffix(','))
        .filter(|l| !l.is_empty() && l.chars().all(|c| c.is_ascii_alphanumeric()))
        .map(str::to_string)
        .collect()
}

fn nommees(src: &str) -> Vec<(String, String)> {
    let racine_bras = ["Self", "::"].concat();
    let mut out = Vec::new();
    for l in src.lines().map(str::trim) {
        let Some(rest) = l.strip_prefix(&racine_bras) else {
            continue;
        };
        let Some((variant, after)) = rest.split_once(" => \"") else {
            continue;
        };
        if let Some((slug, _)) = after.split_once('"') {
            out.push((variant.to_string(), slug.to_string()));
        }
    }
    out
}

fn analysees(src: &str) -> Vec<(String, Vec<String>)> {
    let cible = ["=> Some(", "Self::"].concat();
    let mut out = Vec::new();
    for l in src.lines().map(str::trim) {
        let Some((gauche, droite)) = l.split_once(&cible) else {
            continue;
        };
        let Some((variant, _)) = droite.split_once(')') else {
            continue;
        };
        let mots: Vec<String> = gauche
            .split('|')
            .filter_map(|m| m.trim().strip_prefix('"'))
            .filter_map(|m| m.strip_suffix('"'))
            .map(str::to_string)
            .collect();
        if !mots.is_empty() {
            out.push((variant.to_string(), mots));
        }
    }
    out
}

#[test]
fn naming_a_learner_and_parsing_it_are_the_same_set() {
    let src = source();
    let toutes = variantes(&src);
    let noms = nommees(&src);
    let lus = analysees(&src);

    assert!(
        toutes.len() >= 5,
        "the guard read only {} variant(s): its survey is broken",
        toutes.len()
    );
    assert!(
        !noms.is_empty() && !lus.is_empty(),
        "empty survey on the name side ({}) or the parse side ({})",
        noms.len(),
        lus.len()
    );

    let unnamed: Vec<&String> = toutes
        .iter()
        .filter(|v| !noms.iter().any(|(n, _)| n == *v))
        .collect();
    assert!(
        unnamed.is_empty(),
        "variant(s) with no `name()` arm: {unnamed:?}"
    );

    let unreachable: Vec<&String> = toutes
        .iter()
        .filter(|v| !lus.iter().any(|(n, _)| n == *v))
        .collect();
    assert!(
        unreachable.is_empty(),
        "variant(s) `parse()` cannot reach: {unreachable:?}"
    );

    let silent: Vec<&(String, String)> = noms
        .iter()
        .filter(|(v, slug)| {
            !lus.iter()
                .any(|(n, mots)| n == v && mots.iter().any(|m| m == slug))
        })
        .collect();
    assert!(
        silent.is_empty(),
        "name(s) from `name()` that `parse()` refuses: {silent:?}"
    );
}

#[test]
fn the_learners_table_names_every_learner() {
    let readme =
        std::fs::read_to_string(root().join("../../README.md")).expect("README.md is unreadable");
    let src = source();
    let noms = nommees(&src);

    assert!(
        noms.len() >= 5,
        "the guard read only {} learner(s): its survey is broken",
        noms.len()
    );

    let missing: Vec<&String> = noms
        .iter()
        .map(|(_, slug)| slug)
        .filter(|s| !readme.contains(&format!("| `{s}` |")))
        .collect();
    assert!(
        missing.is_empty(),
        "the README's table of learners does not name: {missing:?}"
    );
}

#[test]
fn every_published_model_can_be_launched_alone() {
    let models = std::fs::read_to_string(root().join("bench/models.rs"))
        .expect("`bench/models.rs` is unreadable");
    let cli = std::fs::read_to_string(root().join("cli.rs")).expect("`cli.rs` is unreadable");

    let open = "pub(crate) const ALL_MODELS";
    let at = models.find(open).expect("guard failed");
    let corps = &models[at..];
    let end = corps.find("];").expect("guard failed");
    let publies: BTreeSet<String> = corps[..end]
        .split("Model::")
        .skip(1)
        .filter_map(|s| {
            let v: String = s.chars().take_while(char::is_ascii_alphanumeric).collect();
            (!v.is_empty()).then_some(v)
        })
        .collect();

    let atteints: BTreeSet<String> = cli
        .split("=> Model::")
        .skip(1)
        .filter_map(|s| {
            let v: String = s.chars().take_while(char::is_ascii_alphanumeric).collect();
            (!v.is_empty()).then_some(v)
        })
        .collect();

    assert!(
        publies.len() >= 5 && atteints.len() >= 5,
        "broken survey: {} published model(s), {} reachable",
        publies.len(),
        atteints.len()
    );

    let unreachable: Vec<&String> = publies.difference(&atteints).collect();
    assert!(
        unreachable.is_empty(),
        "model(s) in `ALL_MODELS` that no `--model` reaches: {unreachable:?}"
    );
}

#[test]
fn every_target_file_has_one_row_per_model_in_order() {
    let models = std::fs::read_to_string(root().join("bench/models.rs"))
        .expect("`bench/models.rs` is unreadable");

    let open = "pub(crate) const ALL_MODELS";
    let at = models.find(open).expect("`ALL_MODELS` is gone");
    let block = &models[at..];
    let end = block.find("];").expect("`ALL_MODELS` does not close");
    let ordre: Vec<String> = block[..end]
        .split("Model::")
        .skip(1)
        .filter_map(|s| {
            let v: String = s.chars().take_while(char::is_ascii_alphanumeric).collect();
            (!v.is_empty()).then_some(v)
        })
        .collect();
    assert!(
        ordre.len() >= 5,
        "broken survey: {} variant(s) in `ALL_MODELS`",
        ordre.len()
    );

    let ouvre_slug = "fn slug(self) -> &'static str {";
    let at_slug = models.find(ouvre_slug).expect("guard failed");
    let corps_slug = &models[at_slug..];
    let fin_slug = corps_slug
        .find(
            "
    }",
        )
        .expect("guard failed");
    let corps_slug = &corps_slug[..fin_slug];

    let slugs: Vec<String> = ordre
        .iter()
        .map(|v| {
            let arm = format!("Model::{v} => \"");
            let at = corps_slug
                .find(&arm)
                .unwrap_or_else(|| panic!("guard failed: {v}"));
            let after = &corps_slug[at + arm.len()..];
            after[..after.find('"').expect("guard failed")].to_string()
        })
        .collect();

    let dir = root().join("../../bench/targets");
    let mut seen = 0usize;
    for entree in std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("`{}` is unreadable ({e})", dir.display()))
    {
        let path = entree.expect("guard failed").path();
        if path.extension().and_then(|e| e.to_str()) != Some("tsv") {
            continue;
        }
        let texte = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("`{}` is unreadable ({e})", path.display()));
        let lignes: Vec<&str> = texte
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .collect();
        let Some(entete) = lignes.first() else {
            continue;
        };
        if entete.split('\t').count() != 6 {
            continue;
        }
        seen += 1;

        let noms: Vec<&str> = lignes[1..]
            .iter()
            .map(|l| l.split('\t').next().unwrap_or("").trim())
            .collect();
        assert_eq!(
            noms,
            slugs.iter().map(String::as_str).collect::<Vec<_>>(),
            "`{}` does not hold one row per model, in the order of `ALL_MODELS`",
            path.display()
        );
    }
    assert!(
        seen >= 2,
        "broken survey: {seen} five-cell target file(s) found in {}",
        dir.display()
    );
}
