//! The GPU kernels carry **eleven stride arguments** across six kernels, two of
//! them expressing a transpose. *A swapped stride does not crash: it returns a
//! plausible number.* The bit witness cannot help — the device reassociates by
//! construction — and the reward gate answers a different question, slowly.
//!
//! So this test does what `nn.rs::the_gradient_agrees_with_finite_differences`
//! does for the CPU, one level up: **the same minibatch on each silicon, and the
//! two gradients compared.**
//!
//! It ran one minibatch on each side and compared the weights afterwards. That
//! measures almost nothing: Adam's update is `lr · m̂/(√v̂ + ε)`, which after one
//! step from zeroed moments is `≈ lr · sign(g)` — blind to the gradient's
//! magnitude, and wildly sensitive when `g` approaches zero. It failed at a
//! relative gap of 8.8e-3 on a component whose gradient was ~1e-6.

// The crate's `Cargo.toml` states the rule: feature-gated targets carry
// `required-features` so that no `#[cfg]` enters their body. This file is the
// exception, and the two forms fail in OPPOSITE directions:
//
//   `required-features`  Cargo EXCLUDES the target. It is never compiled, and
//                        nothing turns red — the trap `agnosticity.yml` names.
//   `#![cfg]`            the target IS compiled by default (so a syntax error or a
//                        stale API still shows), runs zero tests, and prints
//                        `ok. 0 passed` — which reads like success.
#![cfg(feature = "gpu")]

use gatherelay_learners::policies::nn::{Activation, DeepMlp};

/// Deliberately asymmetric — 4 → 5 → 3 with 6 samples. **Equal dimensions are
/// exactly what a transposed stride gets away with**, so none of them match.
const D_IN: usize = 4;
const HIDDEN: usize = 5;
const D_OUT: usize = 3;
const N: usize = 6;

/// Flattening the net and packing the corpus is not what any of these tests measures; it
/// is how they reach the thing they measure. Three copies meant three chances for a test
/// to hand the device a corpus packed differently from the one its siblings hand it —
/// and this file exists precisely because *a swapped stride does not crash: it returns a
/// plausible number.* A guard against silent marshalling errors should not marshal three
/// times.
fn to_device(
    gpu: &DeepMlp,
    bc: &[(Vec<f32>, usize, f32, Vec<usize>)],
    n_samples: usize,
    d_in: usize,
) -> (gatherelay_gpu::Net, gatherelay_gpu::Corpus) {
    let (params, m, v, t) = gpu.export_flat();
    let dev = gatherelay_gpu::Net {
        dims: gpu.dims().to_vec(),
        params,
        m,
        v,
        t,
    };

    let mut states = Vec::new();
    let mut actions = Vec::new();
    let mut advantages = Vec::new();
    let mut masks = Vec::new();
    for (s, a, adv, legal) in bc {
        states.extend_from_slice(s);
        actions.push(*a as u32);
        advantages.push(*adv);
        masks.push(legal.iter().fold(0u32, |acc, &j| acc | (1u32 << j)));
    }

    (
        dev,
        gatherelay_gpu::Corpus {
            states,
            actions,
            advantages,
            masks,
            n_samples,
            d_in,
        },
    )
}

fn corpus() -> Vec<(Vec<f32>, usize, f32, Vec<usize>)> {
    (0..N)
        .map(|k| {
            let x: Vec<f32> = (0..D_IN)
                .map(|i| (k * D_IN + i) as f32 * 0.13 - 1.1)
                .collect();
            // The legality mask VARIES per sample. A uniform mask would leave the
            // masked-softmax path untested — and that is where the per-sample
            // bitfield lives.
            let legal: Vec<usize> = if k % 2 == 0 {
                (0..D_OUT).collect()
            } else {
                (0..D_OUT).filter(|j| *j != k % D_OUT).collect()
            };
            (x, legal[k % legal.len()], 0.7 - 0.2 * k as f32, legal)
        })
        .collect()
}

#[test]
fn the_device_gradient_agrees_with_the_cpu() {
    if !gatherelay_gpu::is_available() {
        eprintln!("no device reachable — this test asserts nothing here, and says so");
        return;
    }

    let bc = corpus();
    let net = || DeepMlp::new(D_IN, &[HIDDEN], D_OUT, 1e-2, 0xD1CE, Activation::Tanh);

    // ── CPU: the reference gradient, Adam untouched ──────────────────────────
    let mut cpu = net();
    let idx: Vec<usize> = (0..N).collect();
    // No clipping on either side: what is under test is forward and backward,
    // where the strides live. Clip and Adam are elementwise and read at a glance.
    let cpu_grad = cpu.gradient_flat(&bc, &idx, f32::MAX);

    // ── GPU: same weights, same samples, same order ──────────────────────────
    let gpu = net();
    let (dev, dev_corpus) = to_device(&gpu, &bc, N, D_IN);
    let perm: Vec<u32> = (0..N as u32).collect();
    let chunks: Vec<u32> = vec![0, N as u32];

    let gpu_grad = gatherelay_gpu::debug_gradient(&dev, &dev_corpus, &perm, &chunks, f32::MAX)
        .expect("the device step must run");

    // ── The comparison, on the gradients themselves ──────────────────────────
    assert_eq!(
        cpu_grad.len(),
        gpu_grad.len(),
        "the two flat layouts disagree on LENGTH — `Layout::of` and `export_flat` \
         derive it twice and have drifted apart"
    );

    let scale = cpu_grad.iter().fold(0.0f32, |a, g| a.max(g.abs()));
    let mut worst = 0.0f32;
    let mut worst_at = 0usize;
    for k in 0..cpu_grad.len() {
        let gap = (cpu_grad[k] - gpu_grad[k]).abs() / scale.max(1e-12);
        if gap > worst {
            worst = gap;
            worst_at = k;
        }
    }

    assert!(
        worst < 1e-4,
        "\nTHE DEVICE GRADIENT DISAGREES WITH THE CPU.\n   \
         worst gap {worst:.3e} of the gradient's own scale, at component {worst_at} \
         (cpu {:.6e}, gpu {:.6e}).\n   \
         Rounding cannot do this. Look at the strides — six kernels, eleven of \
         them, two expressing a transpose.\n",
        cpu_grad[worst_at],
        gpu_grad[worst_at]
    );
}

/// `debug_gradient` reads the gradient buffer **before** `clip_and_adam` runs, so
/// it returns the RAW sum. The batch scale — `1/n` — is applied inside that
/// kernel, *after* the read. A wrong scale is therefore invisible to a gradient
/// comparison, however tight its tolerance.
///
/// # What it caught
///
/// The device carried `hyper[2] = 1/CAP` — a fixed 256 — while the CPU divides by
/// `batch.len()`. They agree on a full minibatch and **diverge on the tail of
/// every epoch**: `50 400 = 196×256 + 224`. One step in 197, a hundred times over
/// a run, applied a gradient 12.5 % too small.
///
/// *And the comment three lines above the offending line said "corrected below.
/// See the note in `hyper`" — a note that was never written.*
#[test]
fn the_device_scales_by_the_actual_batch_length() {
    if !gatherelay_gpu::is_available() {
        eprintln!("no device reachable — this test asserts nothing here, and says so");
        return;
    }

    let bc = corpus();
    let net = || DeepMlp::new(D_IN, &[HIDDEN], D_OUT, 1e-2, 0xD1CE, Activation::Tanh);

    // N = 6 against a CAP of 256: a SHORT chunk, which is the whole point. The
    // tail of every real epoch is short too — 224 of 256 — and that is where the
    // two paths parted.
    let mut cpu = net();
    let idx: Vec<usize> = (0..N).collect();
    cpu.train_pg_indexed(&bc, &idx, 1.0);
    let (_, cpu_m, _, _) = cpu.export_flat();

    let gpu = net();
    let (mut dev, dev_corpus) = to_device(&gpu, &bc, N, D_IN);
    let perm: Vec<u32> = (0..N as u32).collect();
    let chunks: Vec<u32> = vec![0, N as u32];

    gatherelay_gpu::train_bc(&mut dev, &dev_corpus, &perm, &chunks, gpu.lr(), 1.0)
        .expect("the device step must run");

    let scale = cpu_m.iter().fold(0.0f32, |a, g| a.max(g.abs()));
    let mut worst = 0.0f32;
    let mut worst_at = 0usize;
    for (k, (a, b)) in cpu_m.iter().zip(&dev.m).enumerate() {
        let gap = (a - b).abs() / scale.max(1e-12);
        if gap > worst {
            worst = gap;
            worst_at = k;
        }
    }

    assert!(
        worst < 1e-3,
        "\nTHE DEVICE SCALES THE UPDATE DIFFERENTLY FROM THE CPU.\n   \
         worst gap {worst:.3e} of the moment's own scale, at component {worst_at} \
         (cpu {:.6e}, gpu {:.6e}).\n   \
         Adam's first moment IS the scaled gradient: this compares `1/n` against \
         whatever the device used.\n",
        cpu_m[worst_at],
        dev.m[worst_at]
    );
}

/// The two tests above run a 43-parameter network on ONE minibatch. That is a
/// single workgroup and a single step, and it is why they stayed green through a
/// data race that returned **zero on all 25 arms of a campaign**:
///
/// `clip_and_adam` read the minibatch cursor at the top and advanced it at the
/// bottom. At 74 248 parameters the launch spans **291 workgroups**, and the later
/// ones read the cursor already advanced — on the last step, an out-of-bounds read
/// of `chunks` under `launch_unchecked`. At 43 parameters there is one workgroup,
/// the reads all happen before the write, and nothing goes wrong.
///
/// *An instrument sized for convenience measures the regime it fits, not the one
/// that runs.*
#[test]
fn the_device_survives_many_workgroups_and_an_uneven_tail() {
    if !gatherelay_gpu::is_available() {
        eprintln!("no device reachable — this test asserts nothing here, and says so");
        return;
    }

    const BIG_IN: usize = 24;
    const BIG_HID: usize = 64;
    const BIG_OUT: usize = 8;
    const SAMPLES: usize = 300; // 256 + 44 — the tail is SHORT, as in a real epoch

    let bc: Vec<(Vec<f32>, usize, f32, Vec<usize>)> = (0..SAMPLES)
        .map(|k| {
            let x: Vec<f32> = (0..BIG_IN)
                .map(|i| ((k * BIG_IN + i) % 97) as f32 * 0.021 - 1.0)
                .collect();
            let legal: Vec<usize> = (0..BIG_OUT).filter(|j| (j + k) % 5 != 0).collect();
            (x, legal[k % legal.len()], 0.5 - 0.003 * k as f32, legal)
        })
        .collect();

    let net = || DeepMlp::new(BIG_IN, &[BIG_HID], BIG_OUT, 1e-2, 0xBEEF, Activation::Tanh);

    // ── CPU: the two chunks, in order, exactly as `train_bc` walks them ──────
    let mut cpu = net();
    let idx: Vec<usize> = (0..SAMPLES).collect();
    cpu.train_pg_indexed(&bc, &idx[..256], 1.0);
    cpu.train_pg_indexed(&bc, &idx[256..], 1.0);
    let (_, cpu_m, _, _) = cpu.export_flat();

    // ── GPU: same two chunks, same order ─────────────────────────────────────
    let gpu = net();
    let (mut dev, dev_corpus) = to_device(&gpu, &bc, SAMPLES, BIG_IN);
    let perm: Vec<u32> = (0..SAMPLES as u32).collect();
    let chunks: Vec<u32> = vec![0, 256, 256, 44];

    gatherelay_gpu::train_bc(&mut dev, &dev_corpus, &perm, &chunks, gpu.lr(), 1.0)
        .expect("the device run must complete");

    assert_eq!(
        dev.t, 2.0,
        "two minibatches must advance Adam's counter twice"
    );
    assert!(
        dev.params.iter().all(|p| p.is_finite()),
        "the device returned a non-finite parameter — an out-of-bounds read under \
         `launch_unchecked` looks exactly like this"
    );

    let scale = cpu_m.iter().fold(0.0f32, |a, g| a.max(g.abs()));
    let mut worst = 0.0f32;
    let mut worst_at = 0usize;
    for (k, (a, b)) in cpu_m.iter().zip(&dev.m).enumerate() {
        let gap = (a - b).abs() / scale.max(1e-12);
        if gap > worst {
            worst = gap;
            worst_at = k;
        }
    }
    assert!(
        worst < 1e-3,
        "\nTHE DEVICE DIVERGES ACROSS TWO MINIBATCHES.\n   \
         worst gap {worst:.3e} at component {worst_at} (cpu {:.6e}, gpu {:.6e}).\n   \
         Nine workgroups and an uneven tail: suspect the cursor, the scale, or a read \
         racing a write in the same kernel.\n",
        cpu_m[worst_at],
        dev.m[worst_at]
    );
}
