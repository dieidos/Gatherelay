//! A minimal 2-layer MLP with hand-written forward/backward and Adam — pure
//! `f32`, no autodiff crate, no deps. Compiles to wasm exactly like the
//! tabular learners. Sized for the tiny Gatherelay observation, so a single
//! hidden layer is plenty.
#![allow(clippy::needless_range_loop)]

use gatherelay::rng::Rng;

/// One PPO training sample: `(state, action, old_logprob, advantage, legal)`.
///
/// Named rather than spelled out at each site: the tuple appears in three
/// signatures, and a five-element tuple repeated three times is a shape nobody
/// checks — the alias makes a mismatch a compile error instead of a re-reading.
pub type PpoSample = (Vec<f32>, usize, f32, f32, Vec<usize>);

/// One clipped-critic sample: `(input, old_value, target, mask)`.
pub type CriticSample = (Vec<f32>, f32, Vec<f32>, Vec<bool>);

/// One policy-gradient / behaviour-cloning sample: `(state, action, advantage, legal)`.
pub type PgSample = (Vec<f32>, usize, f32, Vec<usize>);

// It now borrows [`gatherelay::rng::Rng`], and reads it through
// `next_symmetric_f32` — weight init wants `[-1, 1)` from the HIGH bits, which is a
// different map from the `[0, 1]` the learners draw, not a rescaling of it.

// A two-layer perceptron (ReLU), its `Grads`, and 406 lines: **zero callers,
// zero tests, in the entire workspace.** It served "a first, weaker team" that
// `mappo.rs` mentions in the past tense in its header; that team was deleted,
// and its network outlived it.

/// Feature-major `(d, n)` → sample-major `(n, d)`. A pure copy: no floating-point
/// operation, hence no possible effect on the bits.
fn transpose(src: &[f32], d: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; d * n];
    for i in 0..d {
        let row = &src[i * n..(i + 1) * n];
        for m in 0..n {
            out[m * d + i] = row[m];
        }
    }
    out
}

/// In-place Adam update of one parameter vector.
fn adam(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], lr: f32, t: f32, scale: f32) {
    const B1: f32 = 0.9;
    const B2: f32 = 0.999;
    const EPS: f32 = 1e-8;
    let bc1 = 1.0 - B1.powf(t);
    let bc2 = 1.0 - B2.powf(t);
    for i in 0..p.len() {
        let gi = g[i] * scale;
        m[i] = B1 * m[i] + (1.0 - B1) * gi;
        v[i] = B2 * v[i] + (1.0 - B2) * gi * gi;
        let mh = m[i] / bc1;
        let vh = v[i] / bc2;
        p[i] -= lr * mh / (vh.sqrt() + EPS);
    }
}

// ── DeepMlp: N-layer perceptron with Tanh/ReLU, grad clipping, value clip ──

/// Hidden activation function.
#[derive(Clone, Copy, PartialEq)]
pub enum Activation {
    ReLU,
    Tanh,
}

impl Activation {
    #[inline]
    fn fwd(self, s: f32) -> f32 {
        match self {
            Self::ReLU => s.max(0.0),
            Self::Tanh => s.tanh(),
        }
    }
    #[inline]
    fn bwd(self, h: f32) -> f32 {
        match self {
            Self::ReLU => {
                if h > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Self::Tanh => 1.0 - h * h, // tanh'(x) = 1 - tanh²(x); h = tanh(x)
        }
    }
}

/// N-layer perceptron: `in → hidden[0] (act) → ... → hidden[n-1] (act) → out (linear)`.
/// Supports gradient clipping and value-clipped training for PPO.
pub struct DeepMlp {
    dims: Vec<usize>,       // [d_in, h0, h1, ..., d_out]
    weights: Vec<Vec<f32>>, // weights[layer] = [out_layer][in_layer], row-major
    biases: Vec<Vec<f32>>,  // biases[layer] = [out_layer]
    // Adam moments per layer.
    mw: Vec<Vec<f32>>,
    vw: Vec<Vec<f32>>,
    mb: Vec<Vec<f32>>,
    vb: Vec<Vec<f32>>,
    activation: Activation,
    lr: f32,
    t: f32,
    gw_scratch: Vec<Vec<f32>>,
    gb_scratch: Vec<Vec<f32>>,
}

impl DeepMlp {
    /// Borrows the buffers, zeroed. They are MOVED OUT of `self` by `mem::take`
    /// — without which `self.forward(...)` (shared borrow) and `&mut gw`
    /// (exclusive borrow) would contend for `self` in the same loop. The cost is
    /// moving two `Vec` headers.
    fn take_scratch(&mut self) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let mut gw = std::mem::take(&mut self.gw_scratch);
        let mut gb = std::mem::take(&mut self.gb_scratch);
        for c in &mut gw {
            c.fill(0.0);
        }
        for c in &mut gb {
            c.fill(0.0);
        }
        (gw, gb)
    }

    fn return_scratch(&mut self, gw: Vec<Vec<f32>>, gb: Vec<Vec<f32>>) {
        self.gw_scratch = gw;
        self.gb_scratch = gb;
    }

    // ── THE FLAT VIEW — what an off-CPU trainer needs, and nothing more ──────
    //
    // The layout is `[w₀, b₀, w₁, b₁, …]`, weights row-major `(fan_out × fan_in)`
    // — the same order `gatherelay-gpu::Layout::of` derives from `dims`.

    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    pub fn lr(&self) -> f32 {
        self.lr
    }

    /// `(params, adam_m, adam_v, adam_t)`, flattened.
    pub fn export_flat(&self) -> (Vec<f32>, Vec<f32>, Vec<f32>, f32) {
        let flatten = |w: &[Vec<f32>], b: &[Vec<f32>]| {
            let mut out = Vec::new();
            for l in 0..w.len() {
                out.extend_from_slice(&w[l]);
                out.extend_from_slice(&b[l]);
            }
            out
        };
        (
            flatten(&self.weights, &self.biases),
            flatten(&self.mw, &self.mb),
            flatten(&self.vw, &self.vb),
            self.t,
        )
    }

    /// The inverse. Panics on a length mismatch rather than silently truncating:
    /// *a network half-loaded is a network that trains on somebody else's
    /// weights, and nothing downstream would say so.*
    pub fn import_flat(&mut self, params: &[f32], m: &[f32], v: &[f32], t: f32) {
        let expect: usize = (0..self.weights.len())
            .map(|l| self.weights[l].len() + self.biases[l].len())
            .sum();
        assert_eq!(params.len(), expect, "flat params: wrong length");
        assert_eq!(m.len(), expect, "flat adam m: wrong length");
        assert_eq!(v.len(), expect, "flat adam v: wrong length");

        let mut cur = 0usize;
        for l in 0..self.weights.len() {
            let (nw, nb) = (self.weights[l].len(), self.biases[l].len());
            self.weights[l].copy_from_slice(&params[cur..cur + nw]);
            self.mw[l].copy_from_slice(&m[cur..cur + nw]);
            self.vw[l].copy_from_slice(&v[cur..cur + nw]);
            cur += nw;
            self.biases[l].copy_from_slice(&params[cur..cur + nb]);
            self.mb[l].copy_from_slice(&m[cur..cur + nb]);
            self.vb[l].copy_from_slice(&v[cur..cur + nb]);
            cur += nb;
        }
        self.t = t;
    }
    pub fn new(
        d_in: usize,
        hidden: &[usize],
        d_out: usize,
        lr: f32,
        seed: u64,
        activation: Activation,
    ) -> Self {
        let mut rng = Rng::from_state(seed | 1);
        let dims: Vec<usize> = [d_in]
            .iter()
            .chain(hidden)
            .chain([d_out].iter())
            .copied()
            .collect();
        let n_layers = dims.len() - 1;
        let mut weights = Vec::with_capacity(n_layers);
        let mut biases = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let fan_in = dims[l];
            let fan_out = dims[l + 1];
            let s = match activation {
                Activation::ReLU => (2.0 / fan_in as f32).sqrt(), // He
                Activation::Tanh => (1.0 / fan_in as f32).sqrt(), // Xavier
            };
            let w: Vec<f32> = (0..fan_out * fan_in)
                .map(|_| rng.next_symmetric_f32() * s)
                .collect();
            let b = vec![0.0f32; fan_out];
            weights.push(w);
            biases.push(b);
        }
        let mw: Vec<Vec<f32>> = weights.iter().map(|w| vec![0.0; w.len()]).collect();
        let vw: Vec<Vec<f32>> = weights.iter().map(|w| vec![0.0; w.len()]).collect();
        let mb: Vec<Vec<f32>> = biases.iter().map(|b| vec![0.0; b.len()]).collect();
        let vb: Vec<Vec<f32>> = biases.iter().map(|b| vec![0.0; b.len()]).collect();
        // The gradient buffers, allocated ONCE for the network's lifetime.
        let gw_scratch: Vec<Vec<f32>> = weights.iter().map(|w| vec![0.0; w.len()]).collect();
        let gb_scratch: Vec<Vec<f32>> = biases.iter().map(|b| vec![0.0; b.len()]).collect();
        Self {
            dims,
            weights,
            biases,
            mw,
            vw,
            mb,
            vb,
            gw_scratch,
            gb_scratch,
            activation,
            lr,
            t: 0.0,
        }
    }

    pub fn d_out(&self) -> usize {
        *self.dims.last().unwrap()
    }

    /// Forward pass. Returns (output, activations_per_layer) for backprop.
    /// `acts` = [input, hidden0_activated, hidden1_activated, ...] (pre-output).
    fn forward(&self, x: &[f32]) -> (Vec<f32>, Vec<Vec<f32>>) {
        let n_layers = self.weights.len();
        let mut acts: Vec<Vec<f32>> = Vec::with_capacity(n_layers + 1);
        acts.push(x.to_vec());
        let mut cur = x.to_vec();
        for l in 0..n_layers {
            let fan_in = self.dims[l];
            let fan_out = self.dims[l + 1];
            let mut out = vec![0.0f32; fan_out];
            for o in 0..fan_out {
                let mut s = self.biases[l][o];
                let row = &self.weights[l][o * fan_in..(o + 1) * fan_in];
                for i in 0..fan_in {
                    s += row[i] * cur[i];
                }
                out[o] = if l + 1 < n_layers {
                    self.activation.fwd(s)
                } else {
                    s
                };
            }
            if l + 1 < n_layers {
                acts.push(out.clone());
            }
            cur = out;
        }
        (cur, acts)
    }

    pub fn predict(&self, x: &[f32]) -> Vec<f32> {
        self.forward(x).0
    }

    /// Backprop: accumulate gradients into `gw`, `gb`.
    fn backward(&self, acts: &[Vec<f32>], dout: &[f32], gw: &mut [Vec<f32>], gb: &mut [Vec<f32>]) {
        let n_layers = self.weights.len();
        let mut delta = dout.to_vec();
        for l in (0..n_layers).rev() {
            let fan_in = self.dims[l];
            let fan_out = self.dims[l + 1];
            // Accumulate gradient for layer l.
            for o in 0..fan_out {
                gb[l][o] += delta[o];
                let grow = &mut gw[l][o * fan_in..(o + 1) * fan_in];
                for i in 0..fan_in {
                    grow[i] += delta[o] * acts[l][i];
                }
            }
            // Propagate delta to previous layer.
            if l > 0 {
                let prev_out = self.dims[l]; // = fan_in of layer l = fan_out of layer l-1
                let mut new_delta = vec![0.0f32; prev_out];
                for o in 0..fan_out {
                    let d = delta[o];
                    if d == 0.0 {
                        continue;
                    }
                    let row = &self.weights[l][o * fan_in..(o + 1) * fan_in];
                    for i in 0..fan_in {
                        new_delta[i] += d * row[i];
                    }
                }
                // Apply activation derivative for the hidden layer l-1.
                // acts[l] = activated output of layer l-1.
                for i in 0..prev_out {
                    new_delta[i] *= self.activation.bwd(acts[l][i]);
                }
                delta = new_delta;
            }
        }
    }

    /// Gradient clipping: scale all grads so global L2 norm ≤ max_norm.
    fn clip_grads(gw: &mut [Vec<f32>], gb: &mut [Vec<f32>], max_norm: f32) {
        let mut sq_sum = 0.0f32;
        for w in gw.iter() {
            for &g in w {
                sq_sum += g * g;
            }
        }
        for b in gb.iter() {
            for &g in b {
                sq_sum += g * g;
            }
        }
        let norm = sq_sum.sqrt();
        if norm > max_norm && norm > 1e-8 {
            let scale = max_norm / norm;
            for w in gw.iter_mut() {
                for g in w.iter_mut() {
                    *g *= scale;
                }
            }
            for b in gb.iter_mut() {
                for g in b.iter_mut() {
                    *g *= scale;
                }
            }
        }
    }

    fn adam_step(&mut self, gw: &[Vec<f32>], gb: &[Vec<f32>], scale: f32) {
        self.t += 1.0;
        for l in 0..self.weights.len() {
            adam(
                &mut self.weights[l],
                &gw[l],
                &mut self.mw[l],
                &mut self.vw[l],
                self.lr,
                self.t,
                scale,
            );
            adam(
                &mut self.biases[l],
                &gb[l],
                &mut self.mb[l],
                &mut self.vb[l],
                self.lr,
                self.t,
                scale,
            );
        }
    }

    // That chain cannot be broken without reassociating — which rustc never
    // permits, and which the bit witness exists to forbid. **But N of them can
    // run side by side**: laying the activations out FEATURE-MAJOR
    // (`X[i * n + m]` = feature `i` of sample `m`), the inner loop walks the
    // samples, and each `(o, m)` receives its additions in the order
    // `i = 0…fan_in-1` — **the same order as before, word for word**.
    //
    // The chain below replaces it: ONE instrument (whole-process wall clock),
    // ONE sitting, each run ALONE, C1 · MAPPO · seed 11.
    //
    // ```text
    //   82312ff  before batch-major                832 s      —
    //   f8bb84a  batch-major + backward transpose  255 s    3.26×
    //   HEAD     + the gb/gw loop split            204 s    4.08×   ← bit-identical
    // ```
    //

    /// Batched forward pass, feature-major layout.
    ///
    /// Returns `(outputs, activations)` where `outputs[o * n + m]` is output `o`
    /// of sample `m`, and `activations[l][i * n + m]` is activation `i` of layer
    /// `l`. `activations[0]` is the input, as in the per-sample version.
    fn forward_batch(&self, inputs: &[&[f32]]) -> (Vec<f32>, Vec<Vec<f32>>) {
        let n = inputs.len();
        let n_layers = self.weights.len();
        let mut acts: Vec<Vec<f32>> = Vec::with_capacity(n_layers);

        // Transposing the input: sample-major → feature-major.
        let d_in = self.dims[0];
        let mut cur = vec![0.0f32; d_in * n];
        for (m, x) in inputs.iter().enumerate() {
            for i in 0..d_in {
                cur[i * n + m] = x[i];
            }
        }

        for l in 0..n_layers {
            acts.push(cur.clone());
            let fan_in = self.dims[l];
            let fan_out = self.dims[l + 1];
            let mut out = vec![0.0f32; fan_out * n];
            for o in 0..fan_out {
                out[o * n..(o + 1) * n].fill(self.biases[l][o]);
            }

            for o in 0..fan_out {
                let dest = &mut out[o * n..(o + 1) * n];
                let row = &self.weights[l][o * fan_in..(o + 1) * fan_in];
                for i in 0..fan_in {
                    let w = row[i]; // scalar: stays in a register
                    let src = &cur[i * n..(i + 1) * n];
                    for m in 0..n {
                        dest[m] += w * src[m];
                    }
                }
            }

            if l + 1 < n_layers {
                for v in &mut out {
                    *v = self.activation.fwd(*v);
                }
            }
            cur = out;
        }
        (cur, acts)
    }

    /// Backpropagation over a BATCH. `dout[o * n + m]` is the output error `o`
    /// of sample `m`.
    fn backward_batch(
        &self,
        acts: &[Vec<f32>],
        dout: &[f32],
        n: usize,
        gw: &mut [Vec<f32>],
        gb: &mut [Vec<f32>],
    ) {
        let n_layers = self.weights.len();
        let mut delta = dout.to_vec();

        for l in (0..n_layers).rev() {
            let fan_in = self.dims[l];
            let fan_out = self.dims[l + 1];

            // First version of this block: `for i { let mut s = grow[i]; for m
            // { s += d[m] * a[m] } }` — a REDUCTION over `m` into a scalar
            // accumulator. That is to say, exactly the dependency chain the
            // forward pass had just removed, reintroduced here. **Measured: the
            // arm gained only 6.2 % instead of the 4–8× expected.**

            for o in 0..fan_out {
                let d = &delta[o * n..(o + 1) * n];
                let mut sb = gb[l][o];
                for m in 0..n {
                    sb += d[m];
                }
                gb[l][o] = sb;
            }

            {
                let a_sample_major = transpose(&acts[l], fan_in, n);
                for o in 0..fan_out {
                    let d = &delta[o * n..(o + 1) * n];
                    let grow = &mut gw[l][o * fan_in..(o + 1) * fan_in];
                    for m in 0..n {
                        let dm = d[m];
                        let am = &a_sample_major[m * fan_in..(m + 1) * fan_in];
                        // Inner loop OVER THE FEATURES: `fan_in` independent
                        // accumulators, two contiguous accesses, no loop-carried
                        // dependency.
                        for i in 0..fan_in {
                            grow[i] += dm * am[i];
                        }
                    }
                }
            }

            if l > 0 {
                let prev_out = self.dims[l];
                let mut new_delta = vec![0.0f32; prev_out * n];

                for o in 0..fan_out {
                    let d = &delta[o * n..(o + 1) * n];
                    let row = &self.weights[l][o * fan_in..(o + 1) * fan_in];
                    for i in 0..fan_in {
                        let w = row[i];
                        let dest = &mut new_delta[i * n..(i + 1) * n];
                        for m in 0..n {
                            dest[m] += d[m] * w;
                        }
                    }
                }

                for i in 0..prev_out {
                    for m in 0..n {
                        new_delta[i * n + m] *= self.activation.bwd(acts[l][i * n + m]);
                    }
                }
                delta = new_delta;
            }
        }
    }

    /// MSE regression with optional value clipping (PPO critic).
    /// Batch: `(input, old_value, target, mask)`.
    pub fn train_batch_clipped(&mut self, batch: &[CriticSample], clip: f32, max_grad_norm: f32) {
        if batch.is_empty() {
            return;
        }
        // Buffers BORROWED, no longer allocated — see `take_scratch`.
        let (mut gw, mut gb) = self.take_scratch();
        for (x, old_v, target, mask) in batch {
            let (out, acts) = self.forward(x);
            let mut dout = vec![0.0f32; out.len()];
            for o in 0..out.len() {
                if !mask[o] {
                    continue;
                }
                let clipped = old_v + (out[o] - old_v).clamp(-clip, clip);
                let err_new = out[o] - target[o];
                let err_clipped = clipped - target[o];
                // Take the worse (larger) error — PPO value clip.
                dout[o] = if err_new.abs() > err_clipped.abs() {
                    err_new
                } else {
                    err_clipped
                };
            }
            self.backward(&acts, &dout, &mut gw, &mut gb);
        }
        Self::clip_grads(&mut gw, &mut gb, max_grad_norm);
        let scale = 1.0 / batch.len() as f32;
        self.adam_step(&gw, &gb, scale);
        self.return_scratch(gw, gb);
    }

    /// Policy gradient (REINFORCE / BC). Batch: `(state, action, advantage, legal)`.
    pub fn train_pg_batch(&mut self, batch: &[PgSample], max_grad_norm: f32) {
        let refs: Vec<&PgSample> = batch.iter().collect();
        self.train_pg_refs(&refs, max_grad_norm);
    }

    pub fn train_pg_indexed(&mut self, corpus: &[PgSample], idx: &[usize], max_grad_norm: f32) {
        let refs: Vec<&PgSample> = idx.iter().map(|&i| &corpus[i]).collect();
        self.train_pg_refs(&refs, max_grad_norm);
    }

    /// The flat gradient of one minibatch — forward, loss, backward, clip — and
    /// **no Adam step**.
    pub fn gradient_flat(
        &mut self,
        corpus: &[PgSample],
        idx: &[usize],
        max_grad_norm: f32,
    ) -> Vec<f32> {
        let refs: Vec<&PgSample> = idx.iter().map(|&i| &corpus[i]).collect();
        let (mut gw, mut gb) = self.take_scratch();
        let d_out = self.d_out();
        let n = refs.len();
        let ins: Vec<&[f32]> = refs.iter().map(|s| s.0.as_slice()).collect();
        let (logits, acts) = self.forward_batch(&ins);
        let dout = Self::pg_dout(&refs, &logits, d_out, n);
        self.backward_batch(&acts, &dout, n, &mut gw, &mut gb);
        Self::clip_grads(&mut gw, &mut gb, max_grad_norm);
        let mut flat = Vec::new();
        for l in 0..gw.len() {
            flat.extend_from_slice(&gw[l]);
            flat.extend_from_slice(&gb[l]);
        }
        self.return_scratch(gw, gb);
        flat
    }

    /// The masked-softmax gradient, extracted so `train_pg_refs` and
    /// [`gradient_flat`](Self::gradient_flat) cannot drift apart. *Two copies of
    /// a loss is two losses.*
    fn pg_dout(batch: &[&PgSample], logits: &[f32], d_out: usize, n: usize) -> Vec<f32> {
        let mut dout = vec![0.0f32; d_out * n];
        for (m, (_, a, adv, legal)) in batch.iter().map(|s| &**s).enumerate() {
            let mut maxl = f32::NEG_INFINITY;
            for &j in legal {
                if logits[j * n + m] > maxl {
                    maxl = logits[j * n + m];
                }
            }
            let mut probs = vec![0.0f32; d_out];
            let mut z = 0.0f32;
            for &j in legal {
                let e = (logits[j * n + m] - maxl).exp();
                probs[j] = e;
                z += e;
            }
            let z = z.max(1e-8);
            for &j in legal {
                let p = probs[j] / z;
                dout[j * n + m] = adv * (p - if j == *a { 1.0 } else { 0.0 });
            }
        }
        dout
    }

    fn train_pg_refs(&mut self, batch: &[&PgSample], max_grad_norm: f32) {
        if batch.is_empty() {
            return;
        }
        // Buffers BORROWED, no longer allocated — see `take_scratch`.
        let (mut gw, mut gb) = self.take_scratch();
        let d_out = self.d_out();
        let n = batch.len();

        // ── ONE forward pass for the whole batch ───────────────────────────
        let ins: Vec<&[f32]> = batch.iter().map(|s| s.0.as_slice()).collect();
        let (logits, acts) = self.forward_batch(&ins);

        // ── The LOSS stays per-sample, and that is not an oversight ─────────
        //
        // The softmax ranges over `legal`, which **varies from one sample to the
        // next**: masking it batch-wise would require a legality matrix and would
        // change the summation order of `z`. This loop costs `d_out = 8`
        // operations per sample, against 73,728 MACs for the forward pass. *We
        // fight where the time is, not where the code looks alike.*
        let dout = Self::pg_dout(batch, &logits, d_out, n);

        self.backward_batch(&acts, &dout, n, &mut gw, &mut gb);
        Self::clip_grads(&mut gw, &mut gb, max_grad_norm);
        let scale = 1.0 / batch.len() as f32;
        self.adam_step(&gw, &gb, scale);
        self.return_scratch(gw, gb);
    }

    /// PPO clipped surrogate. Batch: `(state, action, old_logp, advantage, legal)`.
    pub fn train_ppo_batch(
        &mut self,
        batch: &[PpoSample],
        clip: f32,
        ent: f32,
        max_grad_norm: f32,
    ) {
        if batch.is_empty() {
            return;
        }
        // Buffers BORROWED, no longer allocated — see `take_scratch`.
        let (mut gw, mut gb) = self.take_scratch();
        let d_out = self.d_out();
        for (x, a, old_lp, adv, legal) in batch {
            let (logits, acts) = self.forward(x);
            let mut maxl = f32::NEG_INFINITY;
            for &j in legal {
                if logits[j] > maxl {
                    maxl = logits[j];
                }
            }
            let mut p = vec![0.0f32; d_out];
            let mut z = 0.0f32;
            for &j in legal {
                let e = (logits[j] - maxl).exp();
                p[j] = e;
                z += e;
            }
            let z = z.max(1e-8);
            for &j in legal {
                p[j] /= z;
            }
            let ratio = (p[*a].max(1e-8).ln() - old_lp).exp();
            let clipped = (*adv > 0.0 && ratio > 1.0 + clip) || (*adv < 0.0 && ratio < 1.0 - clip);
            let mut dout = vec![0.0f32; d_out];
            if !clipped {
                for &j in legal {
                    dout[j] = adv * ratio * (p[j] - if j == *a { 1.0 } else { 0.0 });
                }
            }
            if ent > 0.0 {
                let hh: f32 = legal.iter().map(|&j| -p[j] * p[j].max(1e-8).ln()).sum();
                for &j in legal {
                    dout[j] += ent * p[j] * (p[j].max(1e-8).ln() + hh);
                }
            }
            self.backward(&acts, &dout, &mut gw, &mut gb);
        }
        Self::clip_grads(&mut gw, &mut gb, max_grad_norm);
        let scale = 1.0 / batch.len() as f32;
        self.adam_step(&gw, &gb, scale);
        self.return_scratch(gw, gb);
    }

    /// Masked softmax probabilities over `legal` actions.
    pub fn policy(&self, x: &[f32], legal: &[usize]) -> Vec<f32> {
        let logits = self.predict(x);
        let mut maxl = f32::NEG_INFINITY;
        for &j in legal {
            if logits[j] > maxl {
                maxl = logits[j];
            }
        }
        let mut probs = vec![0.0f32; logits.len()];
        let mut z = 0.0f32;
        for &j in legal {
            let e = (logits[j] - maxl).exp();
            probs[j] = e;
            z += e;
        }
        let z = z.max(1e-8);
        for &j in legal {
            probs[j] /= z;
        }
        probs
    }

    /// Log-probability of `action` under the masked policy.
    pub fn logprob(&self, x: &[f32], legal: &[usize], action: usize) -> f32 {
        self.policy(x, legal)[action].max(1e-8).ln()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shape of the MAPPO ACTOR — `mappo.rs`: `FEATURE_DIM + n_agents` in,
    /// two layers of 256, `N_ACTIONS` out, Tanh.
    fn actor() -> DeepMlp {
        DeepMlp::new(24, &[256, 256], 8, 3e-4, 0xC0FFEE, Activation::Tanh)
    }

    /// The shape of the CRITIC — `d_out = 1`. Present in its own right: a defect
    /// showing up only at a single output would slip entirely under the actor.
    fn critic() -> DeepMlp {
        DeepMlp::new(24, &[64, 64], 1, 1e-3, 0xDECAFBAD, Activation::Tanh)
    }

    /// The legal actions of the k-th sample. Never "everything legal" everywhere:
    /// the mask sits on the softmax path, and a batch that never varies it would
    /// leave that path uncovered.
    fn legal(k: usize) -> Vec<usize> {
        if k.is_multiple_of(3) {
            (0..8).collect()
        } else {
            (0..8).filter(|j| !(j + k).is_multiple_of(4)).collect()
        }
    }

    fn input(rng: &mut Rng) -> Vec<f32> {
        (0..24).map(|_| rng.next_symmetric_f32()).collect()
    }

    fn fold(net: &DeepMlp) -> u32 {
        let mut f: u32 = 0;
        for layer in &net.weights {
            for &v in layer {
                f = f.rotate_left(1) ^ v.to_bits();
            }
        }
        for layer in &net.biases {
            for &v in layer {
                f = f.rotate_left(1) ^ v.to_bits();
            }
        }
        f
    }

    /// Twenty probes per layer, evenly spaced. The fold proves that NOTHING
    /// moved; the probes say WHERE, which a single word cannot.
    fn probes(net: &DeepMlp) -> Vec<u32> {
        let mut out = Vec::new();
        for layer in &net.weights {
            let n = layer.len();
            for k in 0..20 {
                out.push(layer[k * n / 20].to_bits());
            }
        }
        out
    }

    /// The three trainers, in a fixed order, on a fixed batch.
    /// Returns `(actor_fold, critic_fold, actor_probes)`.
    fn walk() -> (u32, u32, Vec<u32>) {
        let mut a = actor();
        let mut c = critic();
        let mut rng = Rng::from_state(0x5EED_1234_5EED_1234);

        // ── 5 policy-gradient steps (the BEHAVIOUR-CLONING path, the one
        //    weighing ~96 % of a MAPPO arm)
        for _ in 0..5 {
            let batch: Vec<(Vec<f32>, usize, f32, Vec<usize>)> = (0..256)
                .map(|k| {
                    let x = input(&mut rng);
                    let l = legal(k);
                    let action = l[k % l.len()];
                    (x, action, rng.next_symmetric_f32(), l)
                })
                .collect();
            a.train_pg_batch(&batch, 1.0);
        }

        // ── 5 clipped-PPO steps
        for _ in 0..5 {
            let batch: Vec<PpoSample> = (0..256)
                .map(|k| {
                    let x = input(&mut rng);
                    let l = legal(k);
                    let action = l[k % l.len()];
                    let old_lp = -(1.0 + rng.next_symmetric_f32().abs());
                    (x, action, old_lp, rng.next_symmetric_f32(), l)
                })
                .collect();
            a.train_ppo_batch(&batch, 0.2, 0.01, 1.0);
        }

        // ── 5 clipped-critic steps
        for _ in 0..5 {
            let batch: Vec<CriticSample> = (0..256)
                .map(|_| {
                    let x = input(&mut rng);
                    (
                        x,
                        rng.next_symmetric_f32(),
                        vec![rng.next_symmetric_f32()],
                        vec![true],
                    )
                })
                .collect();
            c.train_batch_clipped(&batch, 0.2, 1.0);
        }

        (fold(&a), fold(&c), probes(&a))
    }

    // ── THE CONSTANTS, recorded from the code of, BEFORE any edit to
    //    `forward`/`backward`. They do not refresh: they get re-recorded, on a
    //    decision.
    //
    // `cargo test --workspace` landed in CI on three runners at once, and the
    // actor fold came back three different numbers:
    //
    // ```text
    // windows-latest  x86_64   1108162393   ⟵ the constant below
    // ubuntu-latest   x86_64    465882004
    // macos-26        arm64    2633653199
    // ```
    //
    // The obvious fear is that a fold diverging means a FIGURE diverging. It was
    // put to the question rather than assumed: `delivery.yml`'s
    // `network-arm-across-platforms` runs BC × C3 × seed 11 on all three
    // runners and prints the result.
    //
    // ```text
    // ubuntu-latest   near=96  far=3388  (REL 3388)
    // windows-latest  near=96  far=3388  (REL 3388)
    // macos-26        near=96  far=3388  (REL 3388)
    // ```
    const ACTOR_FOLD: u32 = 1108162393;
    const CRITIC_FOLD: u32 = 503124196;
    const ACTOR_PROBES: [u32; 60] = [
        3193027917, 1043119196, 999067877, 1041149375, 3189016187, 3190067602, 1024496172,
        1041208959, 1042668363, 3178892941, 1026724139, 1038776815, 3190133666, 1043023470,
        3176677643, 3179965357, 3188497572, 1035508712, 3185328522, 3191420266, 1028118580,
        3175558801, 3162739492, 1030478079, 1030436044, 3174527090, 1030616325, 1023382511,
        3128520335, 1031318695, 3155856686, 3160197124, 999702173, 3146589154, 1017235447,
        3170501581, 3173210690, 3137594132, 3176982439, 1017975087, 3173411748, 3176366926,
        3169156643, 3167032295, 3170332200, 1024383849, 3160288669, 999870651, 3155260471,
        3108635359, 3175457024, 1016746134, 3174071294, 3162896963, 3176329998, 3176437104,
        967089932, 1024187351, 3118798925, 1028420049,
    ];

    /// Off windows/x86_64 the fold constants do not hold: libm's last ulp differs per
    /// platform. See the note on ACTOR_FOLD.
    #[test]
    #[cfg_attr(
        not(all(target_os = "windows", target_arch = "x86_64")),
        ignore = "the fold constants hold on windows/x86_64 only; see the note on ACTOR_FOLD."
    )]
    fn bit_witness_deepmlp() {
        let (fa, fc, pr) = walk();

        assert_eq!(
            fa, ACTOR_FOLD,
            "\nTHE ACTOR CHANGED AT THE BIT. If the change is INTENDED, re-record \
             (see the module header) and publish the re-measurement; otherwise a \
             reassociation has crept into forward/backward.\n"
        );
        assert_eq!(fc, CRITIC_FOLD, "\nTHE CRITIC CHANGED AT THE BIT.\n");
        assert_eq!(
            pr.as_slice(),
            ACTOR_PROBES.as_slice(),
            "\nThe probes diverge: the fold would say THAT, these say WHERE.\n"
        );
    }

    /// *Without it, a green fold would not prove the network has not changed; it
    /// would only prove that something returned a number.*
    #[test]
    fn the_witness_sees_a_reassociation() {
        let net = actor();
        let x: Vec<f32> = (0..24).map(|i| (i as f32) * 0.037 - 0.4).collect();

        // As the code does it: one accumulator, in the order 0..fan_in.
        let fan_in = net.dims[0];
        let row = &net.weights[0][0..fan_in];
        let mut ordered = net.biases[0][0];
        for i in 0..fan_in {
            ordered += row[i] * x[i];
        }

        // Reassociated: two partial accumulators recombined — what a
        // vectorisation along the REDUCTION axis would do.
        let (mut even, mut odd) = (net.biases[0][0], 0.0f32);
        for i in 0..fan_in {
            if i % 2 == 0 {
                even += row[i] * x[i];
            } else {
                odd += row[i] * x[i];
            }
        }
        let reassociated = even + odd;

        assert_ne!(
            ordered.to_bits(),
            reassociated.to_bits(),
            "\nTHE WITNESS IS BLIND: a reassociation moved not a single bit on \
             this input. The negative control must be made more sensitive — \
             otherwise the green witness of the neighbouring test proves nothing.\n"
        );
    }

    /// The walk must stay FINITE. Without this guard, a divergence to NaN would
    /// produce a perfectly stable fold — hence a green witness on a dead network.
    /// *A reproducible number is not a correct number.*
    #[test]
    fn the_walk_stays_finite() {
        let mut a = actor();
        let mut rng = Rng::from_state(0x5EED_1234_5EED_1234);
        for _ in 0..5 {
            let batch: Vec<(Vec<f32>, usize, f32, Vec<usize>)> = (0..256)
                .map(|k| {
                    let x = input(&mut rng);
                    let l = legal(k);
                    let action = l[k % l.len()];
                    (x, action, rng.next_symmetric_f32(), l)
                })
                .collect();
            a.train_pg_batch(&batch, 1.0);
        }
        assert!(
            a.weights.iter().flatten().all(|v| v.is_finite())
                && a.biases.iter().flatten().all(|v| v.is_finite()),
            "\nThe witness network diverged: the fold would be stable and WRONG.\n"
        );
    }

    /// The bit witness proves that nothing MOVED; it cannot prove that what does
    /// not move is right.
    ///
    /// The net is deliberately tiny and asymmetric (4 → 5 → 3, n = 3): equal
    /// dimensions are exactly what a transposed stride gets away with.
    #[test]
    fn the_gradient_agrees_with_finite_differences() {
        const H: f32 = 1e-2;

        let mut net = DeepMlp::new(4, &[5], 3, 1e-3, 0xA11CE, Activation::Tanh);
        let mut rng = Rng::from_state(0x1234_5678_9ABC_DEF0);
        let xs: Vec<Vec<f32>> = (0..3)
            .map(|_| (0..4).map(|_| rng.next_symmetric_f32()).collect())
            .collect();
        let ins: Vec<&[f32]> = xs.iter().map(|x| x.as_slice()).collect();

        // A fixed linear functional of the outputs: `L = Σ c[o*n+m] · out[o*n+m]`.
        // Its derivative w.r.t. the outputs IS `c`, so `dout = c` exactly — no
        // loss layer stands between the check and what is being checked.
        let n = ins.len();
        let d_out = net.d_out();
        let c: Vec<f32> = (0..d_out * n).map(|k| 0.3 + 0.17 * k as f32).collect();
        let loss = |net: &DeepMlp, ins: &[&[f32]]| -> f32 {
            let (out, _) = net.forward_batch(ins);
            out.iter().zip(&c).map(|(o, ci)| o * ci).sum()
        };

        let (_, acts) = net.forward_batch(&ins);
        let (mut gw, mut gb) = net.take_scratch();
        net.backward_batch(&acts, &c, n, &mut gw, &mut gb);

        for l in 0..net.weights.len() {
            for j in 0..net.weights[l].len() {
                let keep = net.weights[l][j];
                net.weights[l][j] = keep + H;
                let up = loss(&net, &ins);
                net.weights[l][j] = keep - H;
                let down = loss(&net, &ins);
                net.weights[l][j] = keep;

                let numeric = (up - down) / (2.0 * H);
                let analytic = gw[l][j];
                let tol = 2e-2 * analytic.abs().max(numeric.abs()).max(1.0);
                assert!(
                    (numeric - analytic).abs() <= tol,
                    "\ngw[{l}][{j}]: backward says {analytic}, the numerical \
                     derivative of forward says {numeric}. One of the two is \
                     wrong.\n"
                );
            }
        }
        net.return_scratch(gw, gb);
    }

    /// THE RECORDER — `#[ignore]`: it asserts nothing, it prints the block to
    /// copy back. Re-recording is a deliberate gesture, never a side effect of
    /// running the tests.
    #[test]
    #[ignore = "recorder: prints the constants, asserts nothing"]
    fn record_the_constants() {
        let (fa, fc, pr) = walk();
        println!("    const ACTOR_FOLD: u32 = {fa};");
        println!("    const CRITIC_FOLD: u32 = {fc};");
        // A single line, on purpose: it is `cargo fmt` that decides where to
        // break. A recorder that pre-formats produces a block `cargo fmt --check`
        // then refuses — CI would go red on the very act of re-recording.
        let all: Vec<String> = pr.iter().map(u32::to_string).collect();
        println!(
            "    const ACTOR_PROBES: [u32; {}] = [{}];",
            pr.len(),
            all.join(", ")
        );
    }
}
