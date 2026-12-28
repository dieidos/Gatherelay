//! Every published reading carries `GATHER_GIT_HASH`, and the whole point of L14 —
//! *a measurement has one provenance: freeze the binary, then measure* — rests on
//! that stamp naming the code that ran.
//!
//! # And then the measurement, because a hunch is not a cause
//!
//! ```text
//!               before commit    after commit
//! .git/HEAD      1786695834       1786695834   ← did not move
//! .git/index     1787053663       1787053672
//! .git/refs/heads/main
//!                1787053663       1787053672
//! ```
//!
//! **`.git/HEAD` does not move when you commit.** It holds `ref: refs/heads/main`;
//! committing rewrites the ref, not the pointer to it. So the trigger written to
//! *"catch a commit"* catches a BRANCH CHANGE, and a commit was caught only by
//! `index`, as a side effect of staging. *A guard that works by accident works
//! until the accident stops* — `git commit --amend` after a `reset --soft`, or a
//! fast-forward merge, are exactly where it would stop.

fn build_script() -> String {
    std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("build.rs"))
        .expect("the harness has no build script — the stamp has no source")
}

#[test]
fn the_branchs_own_ref_is_watched_and_not_only_the_pointer_to_it() {
    let code = build_script();

    assert!(
        code.contains("symbolic-ref"),
        "the build script no longer resolves the CURRENT BRANCH's ref. `.git/HEAD` \
         does not move on a commit — measured — so watching it alone leaves the stamp \
         free to lag by a commit whenever the index happens not to move"
    );
    assert!(
        code.contains("cargo:rerun-if-changed={d}/{r}"),
        "the branch's ref is resolved and never registered: a lookup whose answer \
         is thrown away is a comment with a syscall"
    );
    assert!(
        code.contains(r#"["HEAD", "index", "packed-refs"]"#),
        "`packed-refs` left the watched list. `git gc` folds loose refs into it and          `refs/heads/<branch>` then ceases to exist — the watch would go quiet on a          repository that had merely been tidied"
    );
}

/// `packed-refs` does not exist until a `gc` creates it. Warning about it on every
/// build would teach a reader to skip the provenance warnings — and the one that
/// matters (`HEAD absent`, which is what a worktree's `.git` file produces) is in
/// the same stream. *A warning that cries on the normal case silences itself.*
#[test]
fn the_normal_absence_is_silent_and_the_abnormal_one_is_not() {
    let code = build_script();
    assert!(
        code.contains("} else if f != \"packed-refs\" {"),
        "every absent path warns again, `packed-refs` included — the noise buries \
         the warning that names a real loss of provenance"
    );
    assert!(
        code.contains("the stamp may lag a commit"),
        "the warning for a genuinely absent git file is gone: the stamp could then \
         lag in complete silence, which is the state this whole file exists to prevent"
    );
}
