//! The documentation stays true to the repository.
//!
//! It checks facts a reader relies on: links resolve, published commands name real
//! packages, versions agree, and two measurement rules are declared wherever they apply.
//! It does not pin the wording of any document.

use std::fs;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// Every Markdown document a reader meets, without the archived measurement folders.
fn documents() -> Vec<PathBuf> {
    let root = root();
    let mut docs = Vec::new();
    for dir in [root.clone(), root.join("docs"), root.join("bench")] {
        for entry in fs::read_dir(&dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.extension().is_some_and(|e| e == "md") {
                docs.push(path);
            }
        }
    }
    for entry in fs::read_dir(root.join("crates")).unwrap().flatten() {
        let readme = entry.path().join("README.md");
        if readme.exists() {
            docs.push(readme);
        }
    }
    assert!(docs.len() >= 5, "only {} documents found", docs.len());
    docs
}

fn workspace_members() -> Vec<String> {
    let mut names = vec![];
    for entry in fs::read_dir(root().join("crates")).unwrap().flatten() {
        names.push(entry.file_name().to_string_lossy().into_owned());
    }
    names
}

#[test]
fn relative_links_resolve() {
    let mut broken = vec![];
    for doc in documents() {
        let text = read(&doc);
        let mut rest = text.as_str();
        while let Some(at) = rest.find("](") {
            rest = &rest[at + 2..];
            let Some(end) = rest.find(')') else { break };
            let target = rest[..end].split('#').next().unwrap_or("");
            let external = target.is_empty() || target.contains("://") || target.contains(' ');
            if !external && !target.starts_with("mailto:") {
                let base = doc.parent().unwrap();
                if !base.join(target).exists() {
                    broken.push(format!("{}: {target}", doc.display()));
                }
            }
        }
    }
    assert!(broken.is_empty(), "broken links:\n{}", broken.join("\n"));
}

#[test]
fn published_cargo_commands_name_real_packages() {
    let members = workspace_members();
    let mut unknown = vec![];
    for doc in documents() {
        for line in read(&doc).lines() {
            let line = line.trim();
            if !line.starts_with("cargo ") {
                continue;
            }
            let words: Vec<&str> = line.split_whitespace().collect();
            for pair in words.windows(2) {
                if pair[0] == "-p" && !members.iter().any(|m| m == pair[1]) {
                    unknown.push(format!("{}: {line}", doc.display()));
                }
            }
        }
    }
    assert!(
        unknown.is_empty(),
        "unknown packages:\n{}",
        unknown.join("\n")
    );
}

fn workspace_version() -> String {
    let manifest = read(&root().join("Cargo.toml"));
    let line = manifest
        .lines()
        .find(|l| l.starts_with("version = "))
        .expect("workspace version");
    line.split('"').nth(1).expect("quoted version").to_string()
}

#[test]
fn the_citation_matches_the_python_package_version() {
    let manifest = read(&root().join("crates/gatherelay-py/Cargo.toml"));
    let package = manifest
        .lines()
        .find_map(|line| line.strip_prefix("version = "))
        .expect("Python package version");
    let citation = read(&root().join("CITATION.cff"));
    let declared = citation
        .lines()
        .find(|l| l.starts_with("version:"))
        .expect("version in CITATION.cff");
    assert_eq!(declared, format!("version: {package}"));
}

#[test]
fn internal_dependencies_carry_the_workspace_version() {
    let manifest = read(&root().join("Cargo.toml"));
    let wanted = format!("version = \"{}\"", workspace_version());
    let offenders: Vec<&str> = manifest
        .lines()
        .filter(|l| l.starts_with("gatherelay") && l.contains("path ="))
        .filter(|l| !l.contains(&wanted))
        .collect();
    assert!(offenders.is_empty(), "{offenders:?}");
}

/// The state-key grain was never swept, so it cannot explain a result unless that is said.
#[test]
fn the_keying_grain_is_never_invoked_without_its_declaration() {
    for doc in documents() {
        let text = read(&doc);
        let invoked = ["n_bins", "taught_levels", "quantized key"]
            .iter()
            .any(|w| text.contains(w));
        if invoked {
            assert!(
                text.contains("never swept") || text.contains("NEVER measured"),
                "{} invokes the keying grain without saying it was never swept",
                doc.display()
            );
        }
    }
}

/// Campaigns ran on a shared machine: their verdicts hold, their durations do not.
#[test]
fn a_campaign_duration_is_published_with_its_reservation() {
    let is_duration = |text: &str| {
        text.split_whitespace()
            .collect::<Vec<_>>()
            .windows(2)
            .any(|w| {
                let number = w[0].replace(',', ".");
                w[1].starts_with("min") && number.contains('.') && number.parse::<f64>().is_ok()
            })
    };
    for doc in documents() {
        let text = read(&doc);
        if is_duration(&text) {
            assert!(
                text.contains("not publishable") || text.contains("unpublishable"),
                "{} publishes a duration without its reservation",
                doc.display()
            );
        }
    }
}

#[test]
fn the_socket_is_documented_with_its_full_price() {
    let socket = read(&root().join("crates/gatherelay/policies/plug.rs"));
    for method in ["fn decide", "fn greedy", "fn observe"] {
        assert!(socket.contains(method), "`{method}` left the socket");
    }
    assert!(socket.contains("trait Instrumented"));
    let environment = read(&root().join("docs/ENVIRONMENT.md"));
    assert!(
        environment.contains("Instrumented"),
        "docs/ENVIRONMENT.md must name `Instrumented`: a seat is `Learner + Instrumented`"
    );
}
