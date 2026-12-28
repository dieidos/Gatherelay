//! The kernels of one behaviour-cloning minibatch step.
//!
//! # What is NOT attempted
//!
//! No tiling, no shared memory, no vectorisation. The ceiling is **launch-bound,
//! not compute-bound** (~1.4 s of dispatch against ~0.2 s of arithmetic), so a
//! clever GEMM would buy almost nothing while making the correspondence with
//! `nn.rs` unreadable. *Optimise where the time is.*

use cubecl::prelude::*;

/// Gathers one minibatch and transposes it to feature-major, in one dispatch.
///
/// `perm` is the CPU's own shuffle — the same LCG, the same order — uploaded once
/// for all epochs. The device therefore visits the samples in the same order as
/// the CPU, which is what keeps a non-regression comparison meaningful.
#[cube(launch_unchecked)]
pub fn gather_inputs(
    states: &Array<f32>,
    perm: &Array<u32>,
    chunks: &Array<u32>,
    ctl: &Array<u32>,
    cur: &mut Array<f32>,
    #[comptime] d_in: usize,
    #[comptime] cap: usize,
) {
    let mb = usize::cast_from(ctl[0]);
    let base = usize::cast_from(chunks[2 * mb]);
    let n = usize::cast_from(chunks[2 * mb + 1]);
    if ABSOLUTE_POS < d_in * cap {
        let i = ABSOLUTE_POS / cap;
        let m = ABSOLUTE_POS % cap;
        if m < n {
            cur[i * cap + m] = states[usize::cast_from(perm[base + m]) * d_in + i];
        }
    }
}

/// `out = W · cur + bias`, then Tanh if this is a hidden layer.
///
/// One thread per `(output, sample)`. The reduction over `fan_in` runs serially
/// **inside** a thread — the same addition order the CPU uses for that `(o, m)`.
/// Not bit-identical (GPU rounding and FMA differ), but the same *shape*, which
/// is what makes a disagreement diagnosable rather than mysterious.
#[cube(launch_unchecked)]
pub fn gemm_forward(
    params: &Array<f32>,
    cur: &Array<f32>,
    chunks: &Array<u32>,
    ctl: &Array<u32>,
    out: &mut Array<f32>,
    #[comptime] w_off: usize,
    #[comptime] b_off: usize,
    #[comptime] fan_in: usize,
    #[comptime] fan_out: usize,
    #[comptime] cap: usize,
    #[comptime] activate: usize,
) {
    let mb = usize::cast_from(ctl[0]);
    let n = usize::cast_from(chunks[2 * mb + 1]);
    if ABSOLUTE_POS < fan_out * cap {
        let o = ABSOLUTE_POS / cap;
        let m = ABSOLUTE_POS % cap;
        if m < n {
            let mut acc = params[b_off + o];
            for i in 0..fan_in {
                acc += params[w_off + o * fan_in + i] * cur[i * cap + m];
            }
            if activate == 1 {
                out[o * cap + m] = f32::tanh(acc);
            } else {
                out[o * cap + m] = acc;
            }
        }
    }
}

/// The masked softmax and its gradient — one thread per SAMPLE.
///
/// *That is the whole argument for `device_gradient.rs`: a wrong kernel returns
/// a plausible number.* The parentheses below are not decoration.
#[cube(launch_unchecked)]
pub fn softmax_grad(
    logits: &Array<f32>,
    actions: &Array<u32>,
    advantages: &Array<f32>,
    masks: &Array<u32>,
    perm: &Array<u32>,
    chunks: &Array<u32>,
    ctl: &Array<u32>,
    dout: &mut Array<f32>,
    #[comptime] d_out: usize,
    #[comptime] cap: usize,
) {
    let mb = usize::cast_from(ctl[0]);
    let base = usize::cast_from(chunks[2 * mb]);
    let n = usize::cast_from(chunks[2 * mb + 1]);
    if ABSOLUTE_POS < cap {
        let m = ABSOLUTE_POS;
        if m < n {
            let sample = usize::cast_from(perm[base + m]);
            let mask = masks[sample];
            let action = usize::cast_from(actions[sample]);
            let adv = advantages[sample];

            let mut maxl = f32::new(-3.4028235e38_f32);
            for j in 0..d_out {
                if ((mask >> u32::cast_from(j)) & 1u32) == 1u32 && logits[j * cap + m] > maxl {
                    maxl = logits[j * cap + m];
                }
            }

            let mut z = 0.0f32;
            for j in 0..d_out {
                if ((mask >> u32::cast_from(j)) & 1u32) == 1u32 {
                    z += f32::exp(logits[j * cap + m] - maxl);
                }
            }
            if z < 1e-8 {
                z = 1e-8;
            }

            for j in 0..d_out {
                if ((mask >> u32::cast_from(j)) & 1u32) == 1u32 {
                    let p = f32::exp(logits[j * cap + m] - maxl) / z;
                    if j == action {
                        dout[j * cap + m] = adv * (p - 1.0);
                    } else {
                        dout[j * cap + m] = adv * p;
                    }
                } else {
                    dout[j * cap + m] = 0.0;
                }
            }
        } else {
            // Padding lanes contribute nothing — but they must be ZEROED, or the
            // previous minibatch's gradient would leak into this one through the
            // backward sums. *A stale buffer is a silent wrong answer.*
            for j in 0..d_out {
                dout[j * cap + m] = 0.0;
            }
        }
    }
}

/// The bias gradient: one row-sum of `delta` per output.
#[cube(launch_unchecked)]
pub fn backward_bias(
    delta: &Array<f32>,
    chunks: &Array<u32>,
    ctl: &Array<u32>,
    grads: &mut Array<f32>,
    #[comptime] b_off: usize,
    #[comptime] fan_out: usize,
    #[comptime] cap: usize,
) {
    let mb = usize::cast_from(ctl[0]);
    let n = usize::cast_from(chunks[2 * mb + 1]);
    if ABSOLUTE_POS < fan_out {
        let o = ABSOLUTE_POS;
        let mut s = 0.0f32;
        for m in 0..n {
            s += delta[o * cap + m];
        }
        grads[b_off + o] += s;
    }
}

/// The weight gradient: `gw[o][i] += Σ_m delta[o][m] · acts[i][m]`.
///
/// One thread per `(o, i)`, so `gw` is written exactly once per thread. The
/// memory traffic that dominated the CPU version — `gw` walked once per SAMPLE,
/// 65 MB per minibatch per layer — simply does not arise here.
#[cube(launch_unchecked)]
pub fn backward_weights(
    delta: &Array<f32>,
    acts: &Array<f32>,
    chunks: &Array<u32>,
    ctl: &Array<u32>,
    grads: &mut Array<f32>,
    #[comptime] w_off: usize,
    #[comptime] fan_in: usize,
    #[comptime] fan_out: usize,
    #[comptime] cap: usize,
) {
    let mb = usize::cast_from(ctl[0]);
    let n = usize::cast_from(chunks[2 * mb + 1]);
    if ABSOLUTE_POS < fan_out * fan_in {
        let o = ABSOLUTE_POS / fan_in;
        let i = ABSOLUTE_POS % fan_in;
        let mut s = 0.0f32;
        for m in 0..n {
            s += delta[o * cap + m] * acts[i * cap + m];
        }
        grads[w_off + o * fan_in + i] += s;
    }
}

/// `new_delta = (Wᵀ · delta) · tanh'`, the two fused — the derivative is an
/// epilogue, and a separate dispatch would cost 7.3 µs to perform one multiply.
#[cube(launch_unchecked)]
pub fn backward_delta(
    params: &Array<f32>,
    delta: &Array<f32>,
    acts: &Array<f32>,
    chunks: &Array<u32>,
    ctl: &Array<u32>,
    new_delta: &mut Array<f32>,
    #[comptime] w_off: usize,
    #[comptime] fan_in: usize,
    #[comptime] fan_out: usize,
    #[comptime] cap: usize,
) {
    let mb = usize::cast_from(ctl[0]);
    let n = usize::cast_from(chunks[2 * mb + 1]);
    if ABSOLUTE_POS < fan_in * cap {
        let i = ABSOLUTE_POS / cap;
        let m = ABSOLUTE_POS % cap;
        if m < n {
            let mut s = 0.0f32;
            for o in 0..fan_out {
                s += params[w_off + o * fan_in + i] * delta[o * cap + m];
            }
            // tanh'(x) = 1 - tanh²(x), and `acts` already holds tanh(x).
            let h = acts[i * cap + m];
            new_delta[i * cap + m] = s * (1.0 - h * h);
        } else {
            new_delta[i * cap + m] = 0.0;
        }
    }
}

/// Partial sums of `Σ grad²` — the first half of the global gradient norm.
#[cube(launch_unchecked)]
pub fn norm_partial(
    grads: &Array<f32>,
    chunks: &Array<u32>,
    ctl: &Array<u32>,
    partial: &mut Array<f32>,
    step: &mut Array<f32>,
    scale: &mut Array<f32>,
    #[comptime] n_params: usize,
    #[comptime] threads: usize,
) {
    if ABSOLUTE_POS < threads {
        let mut s = 0.0f32;
        let mut k = ABSOLUTE_POS;
        while k < n_params {
            s += grads[k] * grads[k];
            k += threads;
        }
        partial[ABSOLUTE_POS] = s;
        if ABSOLUTE_POS == 0 {
            step[0] += 1.0;
            // `clip_and_adam` needs `1/n` — but it also ADVANCES the cursor. Reading
            // `ctl[0]` at the top of a kernel that writes it at the bottom is a
            // RACE: with 74 248 parameters the launch spans 291 workgroups, and the
            // later ones read the cursor already advanced. On the last step that is
            // an out-of-bounds read of `chunks` under `launch_unchecked`.
            let mb = usize::cast_from(ctl[0]);
            scale[0] = 1.0 / f32::cast_from(chunks[2 * mb + 1]);
        }
    }
}

/// Clipping and Adam, **for every parameter in one dispatch**, then the cursor.
///
/// Each thread re-sums the 256 partials to obtain the global norm. That is
/// redundant across threads — and cheaper than the dispatch a separate reduction
/// would cost. *The arithmetic is free; the launch is not.*
///
/// `hyper` carries `[lr, max_grad_norm, scale, keep_grads]`, uploaded once for
/// the whole run. `keep_grads` is `0.0` in training (the buffer is reset for the
/// next step) and `1.0` when a caller wants to READ the gradient.
#[cube(launch_unchecked)]
pub fn clip_and_adam(
    params: &mut Array<f32>,
    grads: &mut Array<f32>,
    m_moment: &mut Array<f32>,
    v_moment: &mut Array<f32>,
    partial: &Array<f32>,
    step: &Array<f32>,
    hyper: &Array<f32>,
    scale_in: &Array<f32>,
    ctl: &mut Array<u32>,
    #[comptime] n_params: usize,
    #[comptime] threads: usize,
) {
    if ABSOLUTE_POS < n_params {
        let mut total = 0.0f32;
        for k in 0..threads {
            total += partial[k];
        }
        let norm = f32::sqrt(total);

        let max_norm = hyper[1];
        let mut clip = 1.0f32;
        if norm > max_norm && norm > 0.0 {
            clip = max_norm / norm;
        }

        let lr = hyper[0];
        let scale = scale_in[0];
        let t = step[0];
        let g = grads[ABSOLUTE_POS] * clip * scale;

        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let mm = b1 * m_moment[ABSOLUTE_POS] + (1.0 - b1) * g;
        let vv = b2 * v_moment[ABSOLUTE_POS] + (1.0 - b2) * g * g;
        m_moment[ABSOLUTE_POS] = mm;
        v_moment[ABSOLUTE_POS] = vv;

        let mh = mm / (1.0 - f32::powf(b1, t));
        let vh = vv / (1.0 - f32::powf(b2, t));
        params[ABSOLUTE_POS] -= lr * mh / (f32::sqrt(vh) + 1e-8);

        // Zeroed for the next minibatch — folded here rather than paying a
        // dedicated `fill` dispatch.
        grads[ABSOLUTE_POS] *= hyper[3];

        // The cursor advances LAST, by one thread, once every parameter of this
        // step has been read.
        if ABSOLUTE_POS == 0 {
            ctl[0] += 1u32;
        }
    }
}
