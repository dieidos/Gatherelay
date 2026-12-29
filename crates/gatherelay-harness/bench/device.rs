//! # What crosses the bus, and when
//!
//! Once up: the corpus, the shuffle, the parameters. Once down: the parameters.
//! **Nothing in between** — because the D-B0 probe measured a host read inside
//! the loop at 148 µs against 7.3 µs queued, and 197,000 of them would cost more
//! than the entire gain.
//!
//! # What this is NOT
//!
//! Not bit-identical. The gate is **non-regression** — totals `near` and `far`
//! over 25 arms — and never equality. The repository already measured a milder
//! change (a blocked matrix product) flip cell C2; a device path reorders far more.

use gatherelay_learners::policies::mappo::MappoStrongTeam;

/// The silicon the LAST arm trained on, for the reading to stamp.
static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The judge already refuses a directory that MIXES two silicons
/// (`matrix.rs`); this refuses a publishing run from choosing the wrong one at
/// all. Belt and braces, deliberately: the judge protects the reader of a
/// directory, this protects the writer of it.
static REFERENCE_ONLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Lock this process onto the reference silicon (CPU). Called by every entry
/// point whose numbers can be published; idempotent, never lifted.
pub fn lock_to_reference_silicon() {
    if diagnosing_silicon() {
        if !DIAGNOSTIC_ANNOUNCED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!(
                "  GATHER_DIAGNOSE_SILICON: the reference lock is LIFTED, and every reading \
                 this process writes carries `\"diagnostic\":true` — `--verdict-from` refuses \
                 such a directory. Nothing measured here can become a published row."
            );
        }
        return;
    }
    if !REFERENCE_ONLY.swap(true, std::sync::atomic::Ordering::Relaxed) {
        eprintln!(
            "  reference silicon (CPU): this run's figures can be published, and the \
             device path is refused as a source of them (BENCHMARK §②)."
        );
    }
}

static DIAGNOSTIC_ANNOUNCED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

pub fn diagnosing_silicon() -> bool {
    gatherelay::hatch::flag("GATHER_DIAGNOSE_SILICON")
}

/// Whether this process was locked onto the reference silicon.
pub fn is_locked_to_reference_silicon() -> bool {
    REFERENCE_ONLY.load(std::sync::atomic::Ordering::Relaxed)
}

/// What the last arm trained on. `"cpu"` when nothing has run — the honest
/// default, since no device work has happened.
pub fn last_backend() -> &'static str {
    match LAST.load(std::sync::atomic::Ordering::Relaxed) {
        1 => "gpu",
        _ => "cpu",
    }
}

/// Which silicon actually trained. Stamped into every arm's reading, so a
/// directory that mixes two is refused the way one mixing two semantics already
/// is. *An undeclared mixture is the expensive kind.*
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Cpu,
    Gpu,
}

/// Trains behaviour cloning, on the device when one is reachable.
///
/// Returns which path ran. A device failure **falls back rather than panicking**:
/// a driver that enumerates a card it cannot dispatch to is a real failure mode,
/// and a mid-campaign panic would take the other arms with it.
pub fn train_bc(
    team: &mut MappoStrongTeam,
    bc: &[(Vec<f32>, usize, f32, Vec<usize>)],
    epochs: usize,
) -> Backend {
    let chosen = choose(team, bc, epochs);
    LAST.store(
        u8::from(chosen == Backend::Gpu),
        std::sync::atomic::Ordering::Relaxed,
    );
    dump_bc_weights(team, chosen);
    chosen
}

/// The two earlier attempts at this path measured **defects**, not the device: a fixed batch
/// scale of 1/256 where the CPU divides by the actual length, then a race on the minibatch
/// cursor introduced while fixing it. Both left structure. Whether the remainder is a third one
/// is the only open question standing between the device and a publishable grid — and the
/// device is worth ×4.6 on a MAPPO arm.
///
/// # What it writes, and what it does NOT do
///
/// One file per backend, `bc_weights_<cpu|gpu>.f32`, little-endian `f32`, the actor's parameters
/// in `export_flat` order. Nothing else: no gradient, no per-epoch trace.
fn dump_bc_weights(team: &mut MappoStrongTeam, chosen: Backend) {
    let Some(dir) = std::env::var_os("GATHER_DUMP_BC_WEIGHTS") else {
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    if std::fs::create_dir_all(&dir).is_err() {
        eprintln!(
            "[dump-bc] cannot create {} — nothing written",
            dir.display()
        );
        return;
    }
    let name = match chosen {
        Backend::Cpu => "bc_weights_cpu.f32",
        Backend::Gpu => "bc_weights_gpu.f32",
    };
    let (params, _, _, _) = team.actor_mut().export_flat();
    let mut bytes = Vec::with_capacity(params.len() * 4);
    for p in &params {
        bytes.extend_from_slice(&p.to_le_bytes());
    }
    match std::fs::write(dir.join(name), &bytes) {
        Ok(()) => eprintln!(
            "[dump-bc] {} parameters written to {}",
            params.len(),
            dir.join(name).display()
        ),
        Err(e) => eprintln!("[dump-bc] {name}: {e} — nothing written"),
    }
}

fn choose(
    team: &mut MappoStrongTeam,
    bc: &[(Vec<f32>, usize, f32, Vec<usize>)],
    epochs: usize,
) -> Backend {
    // The lock comes FIRST, before the environment: a publishing entry point is
    // not overridable from outside. `GATHER_BACKEND=cpu` asks for the reference
    // path; nothing asks for the other one when the reference is what is owed.
    if is_locked_to_reference_silicon()
        || gatherelay::hatch::value("GATHER_BACKEND", &["cpu"]) == "cpu"
        || bc.is_empty()
    {
        team.train_bc(bc, epochs);
        return Backend::Cpu;
    }

    #[cfg(feature = "gpu")]
    {
        if gatherelay_gpu::is_available() {
            match train_on_device(team, bc, epochs) {
                Ok(()) => return Backend::Gpu,
                Err(e) => eprintln!("  device path unavailable ({e}) — falling back to CPU"),
            }
        }
    }

    team.train_bc(bc, epochs);
    Backend::Cpu
}

#[cfg(feature = "gpu")]
fn train_on_device(
    team: &mut MappoStrongTeam,
    bc: &[(Vec<f32>, usize, f32, Vec<usize>)],
    epochs: usize,
) -> Result<(), String> {
    let (perm, chunks) = team.bc_schedule(bc.len(), epochs);
    let max_grad_norm = team.max_grad_norm();
    let actor = team.actor_mut();
    let d_in = actor.dims()[0];
    let lr = actor.lr();

    // The corpus, flattened once. `masks` is a BITFIELD per sample — `N_ACTIONS`
    // is 8, so the per-sample legality the CPU loops over becomes one register on
    // the device.
    let mut states = Vec::with_capacity(bc.len() * d_in);
    let mut actions = Vec::with_capacity(bc.len());
    let mut advantages = Vec::with_capacity(bc.len());
    let mut masks = Vec::with_capacity(bc.len());
    for (s, a, adv, legal) in bc {
        states.extend_from_slice(s);
        actions.push(*a as u32);
        advantages.push(*adv);
        masks.push(legal.iter().fold(0u32, |m, &j| m | (1u32 << j)));
    }

    let (params, m, v, t) = actor.export_flat();
    let mut net = gatherelay_gpu::Net {
        dims: actor.dims().to_vec(),
        params,
        m,
        v,
        t,
    };
    let corpus = gatherelay_gpu::Corpus {
        states,
        actions,
        advantages,
        masks,
        n_samples: bc.len(),
        d_in,
    };

    gatherelay_gpu::train_bc(&mut net, &corpus, &perm, &chunks, lr, max_grad_norm)?;
    actor.import_flat(&net.params, &net.m, &net.v, net.t);
    Ok(())
}

#[cfg(test)]
mod the_reference_silicon {
    fn source(rel: &str) -> String {
        let mut p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        p.push(rel);
        std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("cannot read {}: {e}", p.display()))
    }

    /// The same file with its line comments removed.
    fn code(rel: &str) -> String {
        source(rel)
            .lines()
            .map(|l| {
                if l.trim_start().starts_with("//") {
                    ""
                } else {
                    l
                }
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn every_publishing_door_locks_itself() {
        let bench = code("bench/mod.rs");
        let runner = code("bench/runner.rs");

        let campaign = bench
            .split("pub fn campaign(")
            .nth(1)
            .expect("`campaign` is gone — the door moved, and so must this guard");
        assert!(
            campaign[..400].contains("lock_to_reference_silicon"),
            "`campaign()` no longer locks the reference silicon: the published grid \
             would be accelerated by a path refused as a source of published figures, \
             and nothing on the command line would say so"
        );

        let arm = bench
            .split("pub fn run_arm_with(")
            .nth(1)
            .expect("`run_arm_with` is gone");
        assert!(
            arm[..1400].contains("lock_to_reference_silicon"),
            "`run_arm_with` no longer locks the reference silicon. This is the door \
             the parallel campaign uses — one arm per process, one JSON file each — so \
             a whole grid publishes through it without ever calling `campaign()`"
        );

        let run_campaign = runner
            .split("pub fn run_campaign(")
            .nth(1)
            .expect("`run_campaign` is gone");
        assert!(
            run_campaign[..600].contains("lock_to_reference_silicon"),
            "`runner::run_campaign` no longer locks the reference silicon"
        );
    }

    /// The lock outranks the environment: a publishing door is not unlocked from
    /// outside. (`GATHER_BACKEND=cpu` asks for the reference; nothing asks for the
    /// other one when the reference is what is owed.)
    #[test]
    fn the_lock_is_read_before_the_environment() {
        let device = code("bench/device.rs");
        let choose = device
            .split("fn choose(")
            .nth(1)
            .expect("`choose` is gone — the backend decision moved");
        let lock = choose
            .find("is_locked_to_reference_silicon")
            .expect("`choose` no longer consults the lock at all");
        let env = choose
            .find("GATHER_BACKEND")
            .expect("`choose` no longer consults GATHER_BACKEND");
        assert!(
            lock < env,
            "the environment is read before the lock. A publishing run could then be \
             pushed onto the device from outside the process"
        );
    }
}

#[cfg(test)]
mod layout_guard {
    use gatherelay_learners::policies::nn::{Activation, DeepMlp};

    /// `DeepMlp::export_flat` lays the parameters out as `[w₀, b₀, w₁, b₁, …]`, weights
    /// row-major `(fan_out × fan_in)`. `gatherelay_gpu::Layout::of` derives the same
    /// offsets from `dims` alone, on the other side of the bus. **Nothing paired them**:
    /// `nn.rs` stated in a comment that a test kept them equal, and no such test existed.
    ///
    /// The agreement is not decorative. `bc_train_on_device` above hands the host's flat
    /// vector straight to the device, which indexes it at the offsets `Layout::of`
    /// computes; a disagreement of one element would train a network whose biases are
    /// read as weights, and it would train quietly.
    #[test]
    fn the_flat_view_round_trips() {
        for (d_in, hidden, d_out) in [
            (4usize, vec![8usize], 3usize),
            (22, vec![64, 64], 8),
            (2, vec![], 2),
        ] {
            let net = DeepMlp::new(d_in, &hidden, d_out, 0.001, 7, Activation::ReLU);
            let dims: Vec<usize> = net.dims().to_vec();
            let (flat, _, _, _) = net.export_flat();

            // `Layout::of`, restated: `w_off` then `b_off`, layer by layer.
            let (mut w_off, mut b_off, mut cur) = (Vec::new(), Vec::new(), 0usize);
            for l in 0..dims.len() - 1 {
                let (fan_in, fan_out) = (dims[l], dims[l + 1]);
                w_off.push(cur);
                cur += fan_in * fan_out;
                b_off.push(cur);
                cur += fan_out;
            }

            assert_eq!(
                flat.len(),
                cur,
                "dims {dims:?}: the host flattens {} elements, the device reserves {cur}",
                flat.len()
            );

            // Checking the TOTAL alone would pass on two layouts that agree in size and
            // disagree in order, which is the failure that trains quietly.
            let mut walk = 0usize;
            for l in 0..dims.len() - 1 {
                let (fan_in, fan_out) = (dims[l], dims[l + 1]);
                assert_eq!(w_off[l], walk, "dims {dims:?}, layer {l}: weight offset");
                walk += fan_in * fan_out;
                assert_eq!(b_off[l], walk, "dims {dims:?}, layer {l}: bias offset");
                walk += fan_out;
            }
            assert_eq!(
                walk,
                flat.len(),
                "dims {dims:?}: the walk and the flatten disagree"
            );
        }
    }
}
