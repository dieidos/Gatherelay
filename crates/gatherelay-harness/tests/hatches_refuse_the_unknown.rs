use std::path::{Path, PathBuf};

fn crates_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("guard failed")
        .to_path_buf()
}

fn sources(dir: &Path, out: &mut Vec<(String, String)>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for e in rd.flatten() {
        let p = e.path();
        let nom = p.file_name().map(|n| n.to_string_lossy().to_string());
        if p.is_dir() {
            if matches!(
                nom.as_deref(),
                Some("tests") | Some("archive") | Some("target") | Some(".builds")
            ) {
                continue;
            }
            sources(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            let src = std::fs::read_to_string(&p).unwrap_or_default();
            out.push((p.display().to_string(), src));
        }
    }
}

fn tout() -> Vec<(String, String)> {
    let mut v = Vec::new();
    sources(&crates_dir(), &mut v);
    assert!(v.len() >= 40, "guard failed: {}", v.len());
    v
}

#[test]
fn no_switch_is_read_by_presence_alone() {
    let fichiers = tout();
    let (tete, queue) = ("env::var(\"GATHER", "\").is_ok()");
    let mut culprits: Vec<String> = Vec::new();
    for (chemin, src) in &fichiers {
        let mut reste = src.as_str();
        while let Some(at) = reste.find(tete) {
            reste = &reste[at + tete.len()..];
            let Some(fin) = reste.find('"') else { break };
            if reste[fin..].starts_with(queue) {
                culprits.push(format!("{}{} · {chemin}", "GATHER", &reste[..fin]));
            }
        }
    }
    assert!(
        culprits.is_empty(),
        "hatch(es) read by presence alone: {culprits:#?}\n   Use the shared reader, `gatherelay::hatch::flag`."
    );
}

#[test]
fn the_shared_reader_refuses_is_unique_and_used() {
    let fichiers = tout();
    let signature = ["fn fl", "ag(name: &str) -> bool"].concat();
    let sortie = ["std::process::ex", "it(2)"].concat();

    let holders: Vec<&String> = fichiers
        .iter()
        .filter(|(_, s)| s.contains(&signature))
        .map(|(c, _)| c)
        .collect();
    assert_eq!(
        holders.len(),
        1,
        "the switch reader is defined {} times: {holders:#?}",
        holders.len()
    );

    let (_, source) = fichiers
        .iter()
        .find(|(_, s)| s.contains(&signature))
        .expect("guard failed");
    let at = source.find(&signature).expect("guard failed");
    let corps = &source[at..];
    let fin = corps.find("\n}").unwrap_or(corps.len());
    assert!(
        corps[..fin].contains(&sortie),
        "the shared reader no longer refuses an unknown value"
    );

    let appel = ["hatch::fl", "ag(\"GATHER"].concat();
    let usages: usize = fichiers
        .iter()
        .map(|(_, s)| s.matches(&appel).count())
        .sum();
    assert!(usages >= 15, "guard failed: {usages}");
}

/// ```text
/// env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
///                                            ^^^^ l'erreur d'analyse est JETÉE
/// ```
#[test]
fn every_hatch_read_refuses_or_uses_the_reader() {
    const DECLAREES: &[(&str, &str)] = &[("GATHER_REL_KEYS", "guard failed")];

    let fichiers = tout();
    let tete = "env::var(\"GATHER";
    let sortie = ["ex", "it(2)"].concat();
    let mut culprits: Vec<String> = Vec::new();
    for (chemin, src) in &fichiers {
        let mut reste = src.as_str();
        while let Some(at) = reste.find(tete) {
            reste = &reste[at + tete.len()..];
            let Some(fin) = reste.find('"') else { break };
            let cle = format!("{}{}", "GATHER", &reste[..fin]);
            if DECLAREES.iter().any(|(k, _)| *k == cle) {
                continue;
            }
            let fin = [tete, "hatch::flag(", "hatch::value(", "hatch::number("]
                .iter()
                .filter_map(|m| reste.find(m))
                .min()
                .unwrap_or(reste.len());
            let large: String = reste[..fin].chars().collect();
            let refuse =
                large.contains(&sortie) || large.contains("panic!") || large.contains("hatch::");
            if !refuse {
                culprits.push(format!("{cle} · {chemin}"));
            }
        }
    }
    assert!(
        culprits.is_empty(),
        "hatch(es) read with neither refusal nor reader: {culprits:#?}\n   Use `hatch::flag`, `hatch::value` or `hatch::number`, or declare the exception and its reason."
    );
}
