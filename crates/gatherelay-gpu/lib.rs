//! # Why this crate exists, and why it is NOT the environment
//!
//! The first GPU plan aimed at the environment. The measurement said no: porting
//! today's dyadic world buys **1.0008×**, because the environment weighs 0.017 %
//! of an arm. What weighs is behaviour cloning — **176 s of a 199 s arm** — and
//! the code reading settles what the plan had assumed: `train_bc` loops over a
//! FROZEN corpus and **never touches the environment**. The chronometer agrees:
//! `demos = 0.04 s` (all of the world-stepping), `cloning = 176 s`.
//!
//! # The number that dictated the design
//!
//! The D-B0 probe measured, on this machine:
//!
//! ```text
//!   serialised dispatch (host read between each)  148 µs   →  29 s per arm
//!   queued dispatch     (nothing crosses the bus)  7.3 µs  →  1.4 s per arm
//!                                                            ─────────────
//!                                                            20.3× apart
//! ```
//!
//! **A single host read inside the loop would cost more than the whole gain.**
//! Hence: the minibatch cursor, Adam's step counter and the gradient reset all
//! live on the device and are advanced by the kernels themselves. Between the
//! upload and the download, **nothing crosses the PCIe bus.**
//!
//! # What this is NOT
//!
//! **Not bit-identical, and that is admitted rather than hoped.** The same
//! repository measured a *milder* change — a blocked matrix product, which only reorders ~10⁵
//! additions per minibatch — flip cell C2 from loss to win. A device path
//! reorders far more. It is therefore gated by **non-regression**, never by
//! equality: totals `near` and `far` over 25 arms, criterion fixed in advance.
//!
//! **Not the default anywhere a card is missing.** `is_available()` decides, and
//! the choice is stamped into every arm's reading as `backend`, so a directory
//! that mixes two silicons is refused the way one mixing two semantics already
//! is. *A field added breaks no integration; an undeclared mixture breaks a
//! science.*

pub mod kernels;

use cubecl::bytes::Bytes;
use cubecl::prelude::*;
use cubecl::wgpu::WgpuRuntime;

/// Samples per minibatch — the buffers' stride, and the CPU's `batch_size`.
pub const CAP: usize = 256;
/// Threads of the gradient-norm reduction. One workgroup's worth.
pub const NORM_THREADS: usize = 256;

/// A flat network: every parameter in one buffer, Adam's moments in the same
/// layout. See [`Layout`] for what "the same layout" means.
pub struct Net {
    pub dims: Vec<usize>,
    pub params: Vec<f32>,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub t: f32,
}

/// The frozen training corpus, sample-major, uploaded once.
///
/// `masks[k]` is a **bitfield of legal actions** for sample `k` — `N_ACTIONS = 8`
/// fits in a byte, so the per-sample legality the CPU loops over becomes one
/// register here.
pub struct Corpus {
    pub states: Vec<f32>,
    pub actions: Vec<u32>,
    pub advantages: Vec<f32>,
    pub masks: Vec<u32>,
    pub n_samples: usize,
    pub d_in: usize,
}

/// Where each layer's weights and biases sit inside the single flat buffer.
pub struct Layout {
    pub w_off: Vec<usize>,
    pub b_off: Vec<usize>,
    pub total: usize,
}

impl Layout {
    pub fn of(dims: &[usize]) -> Self {
        let mut w_off = Vec::new();
        let mut b_off = Vec::new();
        let mut cur = 0usize;
        for l in 0..dims.len() - 1 {
            let (fan_in, fan_out) = (dims[l], dims[l + 1]);
            w_off.push(cur);
            cur += fan_in * fan_out;
            b_off.push(cur);
            cur += fan_out;
        }
        Self {
            w_off,
            b_off,
            total: cur,
        }
    }
}

/// Is a device reachable at all?
pub fn is_available() -> bool {
    std::panic::catch_unwind(|| {
        let device = Default::default();
        let client = WgpuRuntime::client(&device);
        let h = client.create(Bytes::from_elems(vec![1.0f32; 4]));
        client.read_one(h).is_ok()
    })
    .unwrap_or(false)
}

/// Runs the whole behaviour-cloning schedule on the device.
///
/// `perm` is the CPU's shuffle for **all** epochs concatenated, and `chunks` the
/// `(base, n)` pairs of every minibatch — both computed host-side by the same LCG
/// the CPU uses, both uploaded once. *That is what lets the device visit the
/// samples in the CPU's order, and what keeps the two comparable.*
///
/// On return, `net.params`, `net.m`, `net.v` and `net.t` carry the trained state.
/// One step's gradient, read back before Adam touches it.
pub fn debug_gradient(
    net: &Net,
    corpus: &Corpus,
    perm: &[u32],
    chunks: &[u32],
    max_grad_norm: f32,
) -> Result<Vec<f32>, String> {
    let mut probe = Net {
        dims: net.dims.clone(),
        params: net.params.clone(),
        m: net.m.clone(),
        v: net.v.clone(),
        t: net.t,
    };
    // `lr = 0` freezes the parameters, and `keep_grads` stops `clip_and_adam`
    // from clearing the buffer on its way out — the two together are what make
    // this read mean anything.
    run(&mut probe, corpus, perm, chunks, 0.0, max_grad_norm, true)
}

pub fn train_bc(
    net: &mut Net,
    corpus: &Corpus,
    perm: &[u32],
    chunks: &[u32],
    lr: f32,
    max_grad_norm: f32,
) -> Result<(), String> {
    run(net, corpus, perm, chunks, lr, max_grad_norm, false).map(|_| ())
}

#[allow(clippy::too_many_arguments)]
fn run(
    net: &mut Net,
    corpus: &Corpus,
    perm: &[u32],
    chunks: &[u32],
    lr: f32,
    max_grad_norm: f32,
    keep_grads: bool,
) -> Result<Vec<f32>, String> {
    let device = Default::default();
    let client = WgpuRuntime::client(&device);
    let layout = Layout::of(&net.dims);
    let n_layers = net.dims.len() - 1;
    let cap = CAP;
    let steps = chunks.len() / 2;

    // ── THE UPLOAD — everything, once ────────────────────────────────────────
    let d_states = client.create(Bytes::from_elems(corpus.states.clone()));
    let d_actions = client.create(Bytes::from_elems(corpus.actions.clone()));
    let d_adv = client.create(Bytes::from_elems(corpus.advantages.clone()));
    let d_masks = client.create(Bytes::from_elems(corpus.masks.clone()));
    let d_perm = client.create(Bytes::from_elems(perm.to_vec()));
    let d_chunks = client.create(Bytes::from_elems(chunks.to_vec()));
    let d_params = client.create(Bytes::from_elems(net.params.clone()));
    let d_m = client.create(Bytes::from_elems(net.m.clone()));
    let d_v = client.create(Bytes::from_elems(net.v.clone()));
    let d_grads = client.create(Bytes::from_elems(vec![0.0f32; layout.total]));
    let d_partial = client.create(Bytes::from_elems(vec![0.0f32; NORM_THREADS]));
    let d_step = client.create(Bytes::from_elems(vec![net.t]));
    let d_ctl = client.create(Bytes::from_elems(vec![0u32]));
    // The step's `1/n`, published by `norm_partial` and read by `clip_and_adam` —
    // see the race note in `kernels.rs`.
    let d_scale = client.create(Bytes::from_elems(vec![0.0f32]));

    let keep = if keep_grads { 1.0f32 } else { 0.0f32 };
    let d_hyper = client.create(Bytes::from_elems(vec![
        lr,
        max_grad_norm,
        1.0f32 / CAP as f32,
        keep,
    ]));

    // Activations: one buffer per layer boundary, `dims[l] × cap`.
    let mut acts = Vec::with_capacity(n_layers + 1);
    for &width in &net.dims {
        acts.push(client.empty(width * cap * core::mem::size_of::<f32>()));
    }
    let d_dout = client.empty(net.dims[n_layers] * cap * core::mem::size_of::<f32>());
    let mut deltas = Vec::with_capacity(n_layers);
    for &width in &net.dims[1..] {
        deltas.push(client.empty(width * cap * core::mem::size_of::<f32>()));
    }

    let cubes = |threads: usize| CubeCount::Static((threads.div_ceil(256).max(1)) as u32, 1, 1);
    let dim = CubeDim::new_1d(256);

    // ── THE LOOP — 15 dispatches per step, ZERO host reads ───────────────────
    for _ in 0..steps {
        unsafe {
            kernels::gather_inputs::launch_unchecked::<WgpuRuntime>(
                &client,
                cubes(net.dims[0] * cap),
                dim,
                ArrayArg::from_raw_parts(d_states.clone(), corpus.states.len()),
                ArrayArg::from_raw_parts(d_perm.clone(), perm.len()),
                ArrayArg::from_raw_parts(d_chunks.clone(), chunks.len()),
                ArrayArg::from_raw_parts(d_ctl.clone(), 1),
                ArrayArg::from_raw_parts(acts[0].clone(), net.dims[0] * cap),
                net.dims[0],
                cap,
            );

            for l in 0..n_layers {
                let (fan_in, fan_out) = (net.dims[l], net.dims[l + 1]);
                kernels::gemm_forward::launch_unchecked::<WgpuRuntime>(
                    &client,
                    cubes(fan_out * cap),
                    dim,
                    ArrayArg::from_raw_parts(d_params.clone(), layout.total),
                    ArrayArg::from_raw_parts(acts[l].clone(), net.dims[l] * cap),
                    ArrayArg::from_raw_parts(d_chunks.clone(), chunks.len()),
                    ArrayArg::from_raw_parts(d_ctl.clone(), 1),
                    ArrayArg::from_raw_parts(acts[l + 1].clone(), net.dims[l + 1] * cap),
                    layout.w_off[l],
                    layout.b_off[l],
                    fan_in,
                    fan_out,
                    cap,
                    usize::from(l + 1 < n_layers),
                );
            }

            kernels::softmax_grad::launch_unchecked::<WgpuRuntime>(
                &client,
                cubes(cap),
                dim,
                ArrayArg::from_raw_parts(acts[n_layers].clone(), net.dims[n_layers] * cap),
                ArrayArg::from_raw_parts(d_actions.clone(), corpus.actions.len()),
                ArrayArg::from_raw_parts(d_adv.clone(), corpus.advantages.len()),
                ArrayArg::from_raw_parts(d_masks.clone(), corpus.masks.len()),
                ArrayArg::from_raw_parts(d_perm.clone(), perm.len()),
                ArrayArg::from_raw_parts(d_chunks.clone(), chunks.len()),
                ArrayArg::from_raw_parts(d_ctl.clone(), 1),
                ArrayArg::from_raw_parts(d_dout.clone(), net.dims[n_layers] * cap),
                net.dims[n_layers],
                cap,
            );

            // Backward, from the output layer down. `delta` starts as `dout`.
            for l in (0..n_layers).rev() {
                let (fan_in, fan_out) = (net.dims[l], net.dims[l + 1]);
                let delta = if l == n_layers - 1 {
                    d_dout.clone()
                } else {
                    deltas[l].clone()
                };
                let delta_len = net.dims[l + 1] * cap;

                kernels::backward_bias::launch_unchecked::<WgpuRuntime>(
                    &client,
                    cubes(fan_out),
                    dim,
                    ArrayArg::from_raw_parts(delta.clone(), delta_len),
                    ArrayArg::from_raw_parts(d_chunks.clone(), chunks.len()),
                    ArrayArg::from_raw_parts(d_ctl.clone(), 1),
                    ArrayArg::from_raw_parts(d_grads.clone(), layout.total),
                    layout.b_off[l],
                    fan_out,
                    cap,
                );

                kernels::backward_weights::launch_unchecked::<WgpuRuntime>(
                    &client,
                    cubes(fan_out * fan_in),
                    dim,
                    ArrayArg::from_raw_parts(delta.clone(), delta_len),
                    ArrayArg::from_raw_parts(acts[l].clone(), net.dims[l] * cap),
                    ArrayArg::from_raw_parts(d_chunks.clone(), chunks.len()),
                    ArrayArg::from_raw_parts(d_ctl.clone(), 1),
                    ArrayArg::from_raw_parts(d_grads.clone(), layout.total),
                    layout.w_off[l],
                    fan_in,
                    fan_out,
                    cap,
                );

                if l > 0 {
                    kernels::backward_delta::launch_unchecked::<WgpuRuntime>(
                        &client,
                        cubes(fan_in * cap),
                        dim,
                        ArrayArg::from_raw_parts(d_params.clone(), layout.total),
                        ArrayArg::from_raw_parts(delta.clone(), delta_len),
                        ArrayArg::from_raw_parts(acts[l].clone(), net.dims[l] * cap),
                        ArrayArg::from_raw_parts(d_chunks.clone(), chunks.len()),
                        ArrayArg::from_raw_parts(d_ctl.clone(), 1),
                        ArrayArg::from_raw_parts(deltas[l - 1].clone(), net.dims[l] * cap),
                        layout.w_off[l],
                        fan_in,
                        fan_out,
                        cap,
                    );
                }
            }

            kernels::norm_partial::launch_unchecked::<WgpuRuntime>(
                &client,
                cubes(NORM_THREADS),
                dim,
                ArrayArg::from_raw_parts(d_grads.clone(), layout.total),
                ArrayArg::from_raw_parts(d_chunks.clone(), chunks.len()),
                ArrayArg::from_raw_parts(d_ctl.clone(), 1),
                ArrayArg::from_raw_parts(d_partial.clone(), NORM_THREADS),
                ArrayArg::from_raw_parts(d_step.clone(), 1),
                ArrayArg::from_raw_parts(d_scale.clone(), 1),
                layout.total,
                NORM_THREADS,
            );

            kernels::clip_and_adam::launch_unchecked::<WgpuRuntime>(
                &client,
                cubes(layout.total),
                dim,
                ArrayArg::from_raw_parts(d_params.clone(), layout.total),
                ArrayArg::from_raw_parts(d_grads.clone(), layout.total),
                ArrayArg::from_raw_parts(d_m.clone(), layout.total),
                ArrayArg::from_raw_parts(d_v.clone(), layout.total),
                ArrayArg::from_raw_parts(d_partial.clone(), NORM_THREADS),
                ArrayArg::from_raw_parts(d_step.clone(), 1),
                ArrayArg::from_raw_parts(d_hyper.clone(), 4),
                ArrayArg::from_raw_parts(d_scale.clone(), 1),
                ArrayArg::from_raw_parts(d_ctl.clone(), 1),
                layout.total,
                NORM_THREADS,
            );
        }
    }

    // ── THE DOWNLOAD — everything, once ──────────────────────────────────────
    net.params = read_f32(&client, d_params)?;
    net.m = read_f32(&client, d_m)?;
    net.v = read_f32(&client, d_v)?;
    net.t = read_f32(&client, d_step)?[0];
    // The gradient buffer is zeroed by `clip_and_adam` on its way out, so a
    // gradient read is only meaningful when the caller asked for one BEFORE the
    // reset — hence `keep_grads`, and hence `debug_gradient` running a single
    // step. *Reading a buffer the code has just cleared is how a test comes back
    // green on nothing.*
    if keep_grads {
        return read_f32(&client, d_grads);
    }
    Ok(Vec::new())
}

fn read_f32(
    client: &ComputeClient<WgpuRuntime>,
    handle: cubecl::server::Handle,
) -> Result<Vec<f32>, String> {
    let bytes = client.read_one(handle).map_err(|e| format!("{e:?}"))?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}
