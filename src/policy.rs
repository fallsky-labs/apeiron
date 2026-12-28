use std::f64::consts::PI;

use crate::math::{SplitMix64, Vec2, EPS};
use crate::rig::{RigState, TaskSpec};

pub const TASK_FEAT_DIM: usize = 19;
pub const MSG_DIM: usize = 4;
pub const MICRO_OUT_DIM: usize = 4 + MSG_DIM;
pub const MICRO_FEAT_DIM: usize = 23;
const MSG_FEAT_OFFSET: usize = MICRO_FEAT_DIM - MSG_DIM;

/// Initial output-head gain for pose residual heads so tick-0 starts cleanly in the rest basin.
const RESIDUAL_OUT_GAIN: f64 = 0.015;

/// Scale-free encoding of multi-point reach, pairwise pinch, 5-finger grip, physics, and style.
pub fn encode_task_features(
    task: &TaskSpec,
    root_pin: Vec2,
    spatial_span: f64,
) -> [f64; TASK_FEAT_DIM] {
    let inv_span = 1.0 / spatial_span.max(EPS);

    // 1. Point reach summary (4)
    let (has_pt, pt_x, pt_y, pt_r) = if !task.intent.point_targets.is_empty() {
        let m = task.intent.point_targets.len() as f64;
        let sum_p = task
            .intent
            .point_targets
            .iter()
            .fold(Vec2::zero(), |acc, t| acc + t.pos);
        let mean_p = sum_p / m;
        let mean_r = task
            .intent
            .point_targets
            .iter()
            .map(|t| t.radius)
            .sum::<f64>()
            / m;
        (
            1.0,
            (mean_p.x - root_pin.x) * inv_span,
            (mean_p.y - root_pin.y) * inv_span,
            mean_r * inv_span,
        )
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };

    // 2. Pairwise pinch summary (4)
    let (has_pinch, pinch_x, pinch_y, pinch_gap) =
        if let Some(p) = task.intent.pinch_targets.first() {
            let (ax, ay) = match p.anchor {
                Some((pos, _)) => (
                    (pos.x - root_pin.x) * inv_span,
                    (pos.y - root_pin.y) * inv_span,
                ),
                None => (0.0, 0.0),
            };
            (1.0, ax, ay, p.target_gap * inv_span)
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };

    // 3. Object grip summary (4)
    let (has_grip, grip_x, grip_y, grip_r) = if let Some(g) = &task.intent.object_grip {
        (
            1.0,
            (g.center.x - root_pin.x) * inv_span,
            (g.center.y - root_pin.y) * inv_span,
            g.radius * inv_span,
        )
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };

    [
        has_pt,
        pt_x,
        pt_y,
        pt_r,
        has_pinch,
        pinch_x,
        pinch_y,
        pinch_gap,
        has_grip,
        grip_x,
        grip_y,
        grip_r,
        (task.intent.support_base_x.0 - root_pin.x) * inv_span,
        (task.intent.support_base_x.1 - root_pin.x) * inv_span,
        task.intent.gravity * 0.1,
        task.intent.gravity_tilt.clamp(-0.65, 0.65),
        task.style.compactness.clamp(0.0, 1.0),
        task.style.angularity.clamp(0.0, 1.0),
        task.style.lean_bias.clamp(-1.0, 1.0),
    ]
}

/// Per-chunk local intent cue so a shared micro-net knows each chunk's exact grasp/pinch role.
fn encode_chunk_intent_cue(
    chunk_id: usize,
    task: &TaskSpec,
    root_pin: Vec2,
    spatial_span: f64,
) -> [f64; 4] {
    let inv_span = 1.0 / spatial_span.max(EPS);

    if let Some(pt) = task
        .intent
        .point_targets
        .iter()
        .find(|t| t.chunk_id == chunk_id)
    {
        return [
            0.5,
            (pt.pos.x - root_pin.x) * inv_span,
            (pt.pos.y - root_pin.y) * inv_span,
            pt.radius * inv_span,
        ];
    }

    if let Some(pinch) = task
        .intent
        .pinch_targets
        .iter()
        .find(|p| p.chunk_a == chunk_id || p.chunk_b == chunk_id)
    {
        let side = if pinch.chunk_a == chunk_id { 1.0 } else { -1.0 };
        let (ax, ay) = match pinch.anchor {
            Some((pos, _)) => (
                (pos.x - root_pin.x) * inv_span,
                (pos.y - root_pin.y) * inv_span,
            ),
            None => (0.0, 0.0),
        };
        return [side, ax, ay, pinch.target_gap * inv_span];
    }

    if let Some(grip) = &task.intent.object_grip {
        let is_contact = grip.contact_chunks.iter().any(|&(cid, _)| cid == chunk_id);
        let role = if is_contact { -0.75 } else { -0.25 };
        return [
            role,
            (grip.center.x - root_pin.x) * inv_span,
            (grip.center.y - root_pin.y) * inv_span,
            grip.radius * inv_span,
        ];
    }

    [0.0; 4]
}

#[derive(Clone, Debug)]
struct LayerSpec {
    in_dim: usize,
    out_dim: usize,
    w_offset: usize,
    b_offset: usize,
}

#[derive(Clone, Debug)]
pub struct MlpCache {
    activations: Vec<Vec<f64>>,
}

/// Zero-dependency flat-buffer MLP with exact input/param backprop, Adam, and Online EWC.
#[derive(Clone, Debug)]
pub struct Mlp {
    layers: Vec<LayerSpec>,
    pub params: Vec<f64>,
    pub fisher: Vec<f64>,
    pub anchor: Vec<f64>,
    has_anchor: bool,
    adam_m: Vec<f64>,
    adam_v: Vec<f64>,
    adam_step: u64,
}

impl Mlp {
    pub fn new(dims: &[usize], rng: &mut SplitMix64) -> Self {
        Self::new_with_output_gain(dims, 0.4, rng)
    }

    pub fn new_with_output_gain(dims: &[usize], output_gain: f64, rng: &mut SplitMix64) -> Self {
        assert!(
            dims.len() >= 2,
            "MLP requires at least input and output dims"
        );
        let mut layers = Vec::with_capacity(dims.len() - 1);
        let mut offset = 0usize;

        for w in dims.windows(2) {
            let in_dim = w[0];
            let out_dim = w[1];
            let w_offset = offset;
            offset += out_dim * in_dim;
            let b_offset = offset;
            offset += out_dim;
            layers.push(LayerSpec {
                in_dim,
                out_dim,
                w_offset,
                b_offset,
            });
        }

        let mut params = vec![0.0; offset];
        for (l_idx, layer) in layers.iter().enumerate() {
            let gain = if l_idx + 1 == layers.len() {
                output_gain
            } else {
                1.0
            };
            let std = gain * (2.0 / (layer.in_dim + layer.out_dim) as f64).sqrt();
            let count = layer.out_dim * layer.in_dim;
            for k in 0..count {
                params[layer.w_offset + k] = rng.gaussian(std);
            }
        }

        Self {
            layers,
            fisher: vec![0.0; offset],
            anchor: params.clone(),
            has_anchor: false,
            adam_m: vec![0.0; offset],
            adam_v: vec![0.0; offset],
            adam_step: 0,
            params,
        }
    }

    /// Rescale a slice of output rows `[start_row..end_row)` on the final linear layer
    /// (used to shrink pose residual rows while keeping latent tree-message rows lively).
    pub fn scale_output_rows(&mut self, start_row: usize, end_row: usize, scale: f64) {
        let last = self.layers.last().expect("MLP has at least one layer");
        let hi = end_row.min(last.out_dim);
        for o in start_row.min(hi)..hi {
            let row_off = last.w_offset + o * last.in_dim;
            for i in 0..last.in_dim {
                self.params[row_off + i] *= scale;
            }
            self.params[last.b_offset + o] *= scale;
        }
        self.anchor.copy_from_slice(&self.params);
    }

    #[inline]
    pub fn param_count(&self) -> usize {
        self.params.len()
    }

    #[inline]
    pub fn input_dim(&self) -> usize {
        self.layers[0].in_dim
    }

    #[inline]
    pub fn output_dim(&self) -> usize {
        self.layers[self.layers.len() - 1].out_dim
    }

    pub fn forward_with_cache(&self, input: &[f64]) -> (Vec<f64>, MlpCache) {
        assert_eq!(input.len(), self.input_dim());
        let mut activations = Vec::with_capacity(self.layers.len() + 1);
        activations.push(input.to_vec());

        let last_idx = self.layers.len() - 1;
        for (l_idx, layer) in self.layers.iter().enumerate() {
            let prev = activations.last().unwrap();
            let mut next = vec![0.0; layer.out_dim];
            for o in 0..layer.out_dim {
                let row_off = layer.w_offset + o * layer.in_dim;
                let mut sum = self.params[layer.b_offset + o];
                for i in 0..layer.in_dim {
                    sum += self.params[row_off + i] * prev[i];
                }
                next[o] = if l_idx < last_idx { sum.tanh() } else { sum };
            }
            activations.push(next);
        }

        let out = activations.last().unwrap().clone();
        (out, MlpCache { activations })
    }

    pub fn forward(&self, input: &[f64]) -> Vec<f64> {
        self.forward_with_cache(input).0
    }

    /// Accumulate exact dL/d(params) into `grad_acc` AND return exact dL/d(input) for Tree-BPTT.
    pub fn backward_with_input_grad(
        &self,
        cache: &MlpCache,
        d_out: &[f64],
        grad_acc: &mut [f64],
    ) -> Vec<f64> {
        assert_eq!(d_out.len(), self.output_dim());
        assert_eq!(grad_acc.len(), self.params.len());

        let mut delta = d_out.to_vec();
        let last_idx = self.layers.len() - 1;

        for l_idx in (0..=last_idx).rev() {
            let layer = &self.layers[l_idx];
            let a_prev = &cache.activations[l_idx];
            let a_curr = &cache.activations[l_idx + 1];

            if l_idx < last_idx {
                for o in 0..layer.out_dim {
                    let y = a_curr[o];
                    delta[o] *= 1.0 - y * y;
                }
            }

            let mut prev_delta = vec![0.0; layer.in_dim];
            for o in 0..layer.out_dim {
                let d_o = delta[o];
                grad_acc[layer.b_offset + o] += d_o;
                let row_off = layer.w_offset + o * layer.in_dim;
                for i in 0..layer.in_dim {
                    grad_acc[row_off + i] += d_o * a_prev[i];
                    prev_delta[i] += self.params[row_off + i] * d_o;
                }
            }
            delta = prev_delta;
        }

        delta
    }

    pub fn backward(&self, cache: &MlpCache, d_out: &[f64], grad_acc: &mut [f64]) {
        let _ = self.backward_with_input_grad(cache, d_out, grad_acc);
    }

    pub fn ewc_penalty(&self, lambda_ewc: f64) -> f64 {
        if !self.has_anchor || lambda_ewc <= 0.0 {
            return 0.0;
        }
        let mut sum = 0.0;
        for j in 0..self.params.len() {
            let diff = self.params[j] - self.anchor[j];
            sum += self.fisher[j] * diff * diff;
        }
        0.5 * lambda_ewc * sum
    }

    pub fn add_ewc_grad(&self, lambda_ewc: f64, grad_acc: &mut [f64]) {
        if !self.has_anchor || lambda_ewc <= 0.0 {
            return;
        }
        for j in 0..self.params.len() {
            grad_acc[j] += lambda_ewc * self.fisher[j] * (self.params[j] - self.anchor[j]);
        }
    }

    pub fn consolidate_fisher(&mut self, sample_grads: &[Vec<f64>], fisher_decay: f64) {
        if sample_grads.is_empty() {
            return;
        }
        let inv_m = 1.0 / (sample_grads.len() as f64);
        let decay = if self.has_anchor {
            fisher_decay.clamp(0.0, 0.999)
        } else {
            0.0
        };

        for j in 0..self.params.len() {
            let mut mean_sq = 0.0;
            for g in sample_grads {
                mean_sq += g[j] * g[j];
            }
            mean_sq *= inv_m;
            self.fisher[j] = decay * self.fisher[j] + (1.0 - decay) * mean_sq;
        }
        self.anchor.copy_from_slice(&self.params);
        self.has_anchor = true;
    }

    pub fn adam_update(&mut self, grad: &[f64], lr: f64, max_grad_norm: f64) {
        assert_eq!(grad.len(), self.params.len());
        let norm_sq: f64 = grad.iter().map(|g| g * g).sum();
        let norm = norm_sq.sqrt();
        let scale = if norm > max_grad_norm && max_grad_norm > 0.0 {
            max_grad_norm / norm
        } else {
            1.0
        };

        self.adam_step += 1;
        let b1 = 0.9_f64;
        let b2 = 0.999_f64;
        let eps = 1e-8_f64;
        let bc1 = 1.0 - b1.powi(self.adam_step as i32);
        let bc2 = 1.0 - b2.powi(self.adam_step as i32);

        for j in 0..self.params.len() {
            let g = grad[j] * scale;
            self.adam_m[j] = b1 * self.adam_m[j] + (1.0 - b1) * g;
            self.adam_v[j] = b2 * self.adam_v[j] + (1.0 - b2) * g * g;
            let m_hat = self.adam_m[j] / bc1;
            let v_hat = self.adam_v[j] / bc2;
            self.params[j] -= lr * m_hat / (v_hat.sqrt() + eps);
        }
    }

    /// Clear Adam first/second moments at the end of a Sleep swing so curvature from an
    /// earlier task phase cannot push weights across Fisher walls in the next cycle.
    pub fn reset_adam_state(&mut self) {
        self.adam_m.fill(0.0);
        self.adam_v.fill(0.0);
        self.adam_step = 0;
    }

    /// Homeostatic synaptic downscaling during Sleep: gently shrinks low-Fisher (unused)
    /// weights toward zero to free plastic capacity while protecting high-Fisher anchored weights.
    pub fn synaptic_downscale(&mut self, decay: f64) {
        if decay <= 0.0 || self.params.is_empty() {
            return;
        }
        let mean_f = self.fisher.iter().sum::<f64>() / (self.params.len() as f64);
        let f_scale = mean_f.max(1e-6);

        for j in 0..self.params.len() {
            let protect = if self.has_anchor {
                self.fisher[j] / (self.fisher[j] + f_scale)
            } else {
                0.0
            };
            let shrink = (decay * (1.0 - protect)).clamp(0.0, 0.25);
            self.params[j] *= 1.0 - shrink;
        }
    }

    /// Snapshot current weights for trust-region drift measurement or radial projection.
    #[inline]
    pub fn snapshot_weights(&self) -> Vec<f64> {
        self.params.clone()
    }

    /// Radially project weights back onto the L2 ball of radius `max_radius` around `anchor`.
    /// Returns `(was_clipped, post_projection_drift_norm)`.
    pub fn project_trust_region(&mut self, anchor: &[f64], max_radius: f64) -> (bool, f64) {
        assert_eq!(
            anchor.len(),
            self.params.len(),
            "trust-region anchor length mismatch: anchor={} params={}",
            anchor.len(),
            self.params.len()
        );
        let drift_sq: f64 = self
            .params
            .iter()
            .zip(anchor)
            .map(|(w, a)| {
                let d = w - a;
                d * d
            })
            .sum();
        let drift = drift_sq.sqrt();
        if max_radius > 0.0 && drift > max_radius {
            let scale = max_radius / drift;
            for (w, a) in self.params.iter_mut().zip(anchor) {
                *w = *a + (*w - *a) * scale;
            }
            (true, max_radius)
        } else {
            (false, drift)
        }
    }

    /// Project weights onto the Fisher-Rao KL ellipsoid around `anchor` under the damped
    /// diagonal metric `f_hat[j] = lambda_ewc * fisher[j] + floor`.
    /// Returns `(was_clipped, post_projection_kl_distance)`.
    pub fn project_trust_region_fisher(
        &mut self,
        anchor: &[f64],
        max_kl_radius: f64,
        lambda_ewc: f64,
        floor: f64,
    ) -> (bool, f64) {
        assert_eq!(
            anchor.len(),
            self.params.len(),
            "Fisher trust-region anchor length mismatch: anchor={} params={}",
            anchor.len(),
            self.params.len()
        );
        assert_eq!(
            self.fisher.len(),
            self.params.len(),
            "Fisher diagonal length mismatch: fisher={} params={}",
            self.fisher.len(),
            self.params.len()
        );
        let lam = lambda_ewc.max(0.0);
        let fl = floor.max(0.0);
        let kl_sq: f64 = self
            .params
            .iter()
            .zip(anchor)
            .zip(&self.fisher)
            .map(|((w, a), f)| {
                let d = w - a;
                let f_hat = lam * f + fl;
                f_hat * d * d
            })
            .sum();
        let d_f = (0.5 * kl_sq).sqrt();
        if max_kl_radius > 0.0 && d_f > max_kl_radius {
            let scale = max_kl_radius / d_f;
            for (w, a) in self.params.iter_mut().zip(anchor) {
                *w = *a + (*w - *a) * scale;
            }
            (true, max_kl_radius)
        } else {
            (false, d_f)
        }
    }
}

/// Capacity health reported by a [`ConsolidationBuffer`] and its spillover Bloom filter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapacityStatus {
    Nominal,
    Pressure,
    CapacityExceeded,
}

impl CapacityStatus {
    #[inline]
    pub fn label(self) -> &'static str {
        match self {
            Self::Nominal => "NOMINAL",
            Self::Pressure => "PRESSURE",
            Self::CapacityExceeded => "CAPACITY_EXCEEDED",
        }
    }
}

#[inline]
fn splitmix_hash64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn mix_u64(state: u64, value: u64) -> u64 {
    splitmix_hash64(state ^ value.wrapping_add(0x9E37_79B9_7F4A_7C15))
}

#[inline]
fn quantize_to_u64(val: f64, step: f64) -> u64 {
    if !val.is_finite() {
        return 0;
    }
    ((val / step).round() as i64) as u64
}

/// Fixed 128-byte (1024-bit) 3-hash SplitMix64 Bloom filter tracking evicted archive tasks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArchiveSpillFilter {
    bits: [u64; 16],
}

impl ArchiveSpillFilter {
    #[inline]
    pub const fn new() -> Self {
        Self { bits: [0u64; 16] }
    }

    /// Deterministic quantized signature hash over skill bucket, target geometry, and gravity.
    pub fn task_signature_hash(task: &TaskSpec) -> u64 {
        const GRID_STEP: f64 = 0.05;
        let mut h = mix_u64(0x243F_6A88_85A3_08D3, trace_skill_bucket(task) as u64);
        h = mix_u64(h, quantize_to_u64(task.intent.gravity_tilt, GRID_STEP));
        h = mix_u64(h, quantize_to_u64(task.intent.gravity, 0.1));
        h = mix_u64(h, quantize_to_u64(task.intent.support_base_x.0, GRID_STEP));
        h = mix_u64(h, quantize_to_u64(task.intent.support_base_x.1, GRID_STEP));

        h = mix_u64(h, task.intent.point_targets.len() as u64);
        for pt in &task.intent.point_targets {
            h = mix_u64(h, pt.chunk_id as u64);
            h = mix_u64(h, quantize_to_u64(pt.pos.x, GRID_STEP));
            h = mix_u64(h, quantize_to_u64(pt.pos.y, GRID_STEP));
            h = mix_u64(h, quantize_to_u64(pt.radius, GRID_STEP));
        }

        h = mix_u64(h, task.intent.pinch_targets.len() as u64);
        for pinch in &task.intent.pinch_targets {
            h = mix_u64(h, pinch.chunk_a as u64);
            h = mix_u64(h, pinch.chunk_b as u64);
            h = mix_u64(h, quantize_to_u64(pinch.target_gap, GRID_STEP));
            match pinch.anchor {
                Some((pos, r)) => {
                    h = mix_u64(h, 1);
                    h = mix_u64(h, quantize_to_u64(pos.x, GRID_STEP));
                    h = mix_u64(h, quantize_to_u64(pos.y, GRID_STEP));
                    h = mix_u64(h, quantize_to_u64(r, GRID_STEP));
                }
                None => {
                    h = mix_u64(h, 0);
                }
            }
        }

        match &task.intent.object_grip {
            Some(g) => {
                h = mix_u64(h, 1);
                h = mix_u64(h, quantize_to_u64(g.center.x, GRID_STEP));
                h = mix_u64(h, quantize_to_u64(g.center.y, GRID_STEP));
                h = mix_u64(h, quantize_to_u64(g.radius, GRID_STEP));
                h = mix_u64(h, g.contact_chunks.len() as u64);
            }
            None => {
                h = mix_u64(h, 0);
            }
        }

        splitmix_hash64(h)
    }

    #[inline]
    fn bit_indices(key: u64) -> [usize; 3] {
        let h1 = splitmix_hash64(key.wrapping_add(0x9E37_79B9_7F4A_7C15));
        let h2 = splitmix_hash64(h1.wrapping_add(0xBF58_476D_1CE4_E5B9));
        let h3 = splitmix_hash64(h2.wrapping_add(0x94D0_49BB_1331_11EB));
        [
            (h1 & 1023) as usize,
            (h2 & 1023) as usize,
            (h3 & 1023) as usize,
        ]
    }

    #[inline]
    pub fn insert_hash(&mut self, key: u64) {
        for idx in Self::bit_indices(key) {
            self.bits[idx >> 6] |= 1u64 << (idx & 63);
        }
    }

    #[inline]
    pub fn might_contain_hash(&self, key: u64) -> bool {
        Self::bit_indices(key)
            .into_iter()
            .all(|idx| (self.bits[idx >> 6] & (1u64 << (idx & 63))) != 0)
    }

    #[inline]
    pub fn insert_task(&mut self, task: &TaskSpec) {
        self.insert_hash(Self::task_signature_hash(task));
    }

    #[inline]
    pub fn might_contain_task(&self, task: &TaskSpec) -> bool {
        self.might_contain_hash(Self::task_signature_hash(task))
    }

    #[inline]
    pub fn popcount(&self) -> u32 {
        self.bits.iter().map(|w| w.count_ones()).sum()
    }

    #[inline]
    pub fn fill_ratio(&self) -> f64 {
        (self.popcount() as f64) / 1024.0
    }

    #[inline]
    pub fn clear(&mut self) {
        self.bits = [0u64; 16];
    }
}

/// Consolidated solved trace carrying solved pose, anatomical rest baseline, and tree topology.
#[derive(Clone, Debug)]
pub struct ConsolidatedTrace {
    pub task: TaskSpec,
    pub root_pin: Vec2,
    pub total_target_len: f64,
    pub spatial_span: f64,
    pub chunk_lens: Vec<f64>,
    pub rest_chunks: Vec<(Vec2, Vec2)>,
    pub rest_guides: Vec<(usize, Vec2)>,
    pub target_chunks: Vec<(Vec2, Vec2)>,
    pub target_guides: Vec<(usize, Vec2)>,
    pub parent_chunk: Vec<Option<usize>>,
    pub topo_order: Vec<usize>,
    pub chunk_depth: Vec<usize>,
    pub sibling_frac: Vec<f64>,
    pub is_leaf: Vec<bool>,
    pub priority: f64,
}

impl ConsolidatedTrace {
    pub fn from_rig(task: &TaskSpec, rig: &RigState, peak_progress: f64) -> Self {
        Self {
            task: task.clone(),
            root_pin: rig.scaffold.root_pin,
            total_target_len: rig.total_target_len,
            spatial_span: rig.spatial_span,
            chunk_lens: rig.chunks.iter().map(|c| c.target_len).collect(),
            rest_chunks: rig.rest_chunks.clone(),
            rest_guides: rig.rest_guides.clone(),
            target_chunks: rig
                .chunks
                .iter()
                .map(|c| (c.anchor_a, c.anchor_b))
                .collect(),
            target_guides: rig.scaffold.guide_anchors.clone(),
            parent_chunk: rig.parent_chunk.clone(),
            topo_order: rig.topo_order.clone(),
            chunk_depth: rig.chunk_depth.clone(),
            sibling_frac: rig.sibling_frac.clone(),
            is_leaf: rig.is_leaf.clone(),
            priority: peak_progress.max(0.05),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ConsolidationBuffer {
    pub capacity: usize,
    pub entries: Vec<ConsolidatedTrace>,
    pub spill_filter: ArchiveSpillFilter,
    pub evicted_count: usize,
}

impl ConsolidationBuffer {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: Vec::with_capacity(capacity.max(1)),
            spill_filter: ArchiveSpillFilter::new(),
            evicted_count: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn fill_ratio(&self) -> f64 {
        (self.entries.len() as f64) / (self.capacity.max(1) as f64)
    }

    /// Fail-closed saturation state derived from occupancy and spillover evictions.
    #[inline]
    pub fn capacity_status(&self) -> CapacityStatus {
        if self.evicted_count > 0 || self.spill_filter.fill_ratio() >= 0.5 {
            CapacityStatus::CapacityExceeded
        } else if self.fill_ratio() >= 0.80 {
            CapacityStatus::Pressure
        } else {
            CapacityStatus::Nominal
        }
    }

    #[inline]
    pub fn might_have_evicted(&self, task: &TaskSpec) -> bool {
        self.spill_filter.might_contain_task(task)
    }

    #[inline]
    pub fn reset_spill_tracking(&mut self) {
        self.spill_filter.clear();
        self.evicted_count = 0;
    }

    pub fn push(&mut self, trace: ConsolidatedTrace) {
        if self.entries.len() < self.capacity {
            self.entries.push(trace);
            return;
        }
        let search_len = (self.entries.len() / 2).max(1);
        let mut worst_idx = 0;
        let mut worst_prio = f64::INFINITY;
        for (i, e) in self.entries.iter().take(search_len).enumerate() {
            if e.priority < worst_prio {
                worst_prio = e.priority;
                worst_idx = i;
            }
        }
        let evicted = self.entries.remove(worst_idx);
        self.spill_filter.insert_task(&evicted.task);
        self.evicted_count += 1;
        self.entries.push(trace);
    }

    pub fn sample_indices(&self, batch_size: usize, rng: &mut SplitMix64) -> Vec<usize> {
        if self.entries.is_empty() {
            return Vec::new();
        }
        let total_p: f64 = self.entries.iter().map(|e| e.priority.max(1e-4)).sum();
        let mut out = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            let mut r = rng.uniform(0.0, total_p);
            let mut chosen = self.entries.len() - 1;
            for (i, e) in self.entries.iter().enumerate() {
                r -= e.priority.max(1e-4);
                if r <= 0.0 {
                    chosen = i;
                    break;
                }
            }
            out.push(chosen);
        }
        out
    }

    /// Sample `count` entry indices uniformly across populated `trace_skill_bucket`s,
    /// ignoring live surprise `priority` so mastered old skills retain Fisher protection.
    pub fn sample_stratified_indices(&self, count: usize, rng: &mut SplitMix64) -> Vec<usize> {
        if self.entries.is_empty() || count == 0 {
            return Vec::new();
        }

        let mut buckets: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for (i, entry) in self.entries.iter().enumerate() {
            buckets[trace_skill_bucket(&entry.task)].push(i);
        }

        let mut active: Vec<Vec<usize>> = buckets.into_iter().filter(|b| !b.is_empty()).collect();
        let shuffle = |items: &mut [usize], r: &mut SplitMix64| {
            for i in (1..items.len()).rev() {
                let j = (r.next_u64() as usize) % (i + 1);
                items.swap(i, j);
            }
        };
        for bucket in &mut active {
            shuffle(bucket, rng);
        }

        let n_active = active.len();
        let start = (rng.next_u64() as usize) % n_active;
        let mut cursors = vec![0usize; n_active];
        let mut out = Vec::with_capacity(count);
        for k in 0..count {
            let b_idx = (start + k) % n_active;
            let bucket = &mut active[b_idx];
            if cursors[b_idx] == bucket.len() {
                shuffle(bucket, rng);
                cursors[b_idx] = 0;
            }
            out.push(bucket[cursors[b_idx]]);
            cursors[b_idx] += 1;
        }
        out
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Skill-balanced insertion for the Long-Term Sleep Archive: when full, evicts the
    /// lowest-priority entry from the most over-represented skill bucket (Splay / Pinch / Grip).
    pub fn push_balanced(&mut self, trace: ConsolidatedTrace) {
        if self.entries.len() < self.capacity {
            self.entries.push(trace);
            return;
        }

        let mut counts = [0usize; 3];
        for e in &self.entries {
            counts[trace_skill_bucket(&e.task)] += 1;
        }
        let max_bucket = counts
            .iter()
            .enumerate()
            .max_by_key(|&(_, &c)| c)
            .map(|(b, _)| b)
            .unwrap_or(0);

        let mut victim_idx = 0usize;
        let mut worst_prio = f64::INFINITY;
        for (i, e) in self.entries.iter().enumerate() {
            if trace_skill_bucket(&e.task) == max_bucket && e.priority < worst_prio {
                worst_prio = e.priority;
                victim_idx = i;
            }
        }
        let evicted = self.entries.remove(victim_idx);
        self.spill_filter.insert_task(&evicted.task);
        self.evicted_count += 1;
        self.entries.push(trace);
    }
}

#[inline]
fn trace_skill_bucket(task: &TaskSpec) -> usize {
    if task.intent.object_grip.is_some() {
        2 // Grip
    } else if !task.intent.pinch_targets.is_empty() {
        1 // Pinch
    } else {
        0 // Splay / Single-Reach
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ConsolidationConfig {
    pub lr: f64,
    pub lambda_ewc: f64,
    pub fisher_decay: f64,
    pub max_grad_norm: f64,
    pub batch_size: usize,
    pub grad_steps: usize,
}

impl Default for ConsolidationConfig {
    fn default() -> Self {
        Self {
            lr: 2e-3,
            lambda_ewc: 25.0,
            fisher_decay: 0.85,
            max_grad_norm: 2.0,
            batch_size: 16,
            grad_steps: 4,
        }
    }
}

/// Variant 1 baseline: monolithic MLP predicting flat residual offsets from the anatomical rest pose.
#[derive(Clone, Debug)]
pub struct MonolithicPolicy {
    pub num_chunks: usize,
    pub net: Mlp,
}

impl MonolithicPolicy {
    pub fn new(num_chunks: usize, hidden: usize, rng: &mut SplitMix64) -> Self {
        let net = Mlp::new_with_output_gain(
            &[TASK_FEAT_DIM, hidden, hidden, num_chunks * 4],
            RESIDUAL_OUT_GAIN,
            rng,
        );
        Self { num_chunks, net }
    }

    pub fn param_count(&self) -> usize {
        self.net.param_count()
    }

    /// Predict residual offsets from `rig.rest_chunks` scaled by `rig.spatial_span`.
    pub fn predict_into_rig(&self, rig: &mut RigState, task: &TaskSpec) {
        assert_eq!(rig.chunks.len(), self.num_chunks);
        let root = rig.scaffold.root_pin;
        let span = rig.spatial_span;
        let feat = encode_task_features(task, root, span);
        let out = self.net.forward(&feat);

        for (i, chunk) in rig.chunks.iter_mut().enumerate() {
            let base = i * 4;
            let (rest_a, rest_b) = rig.rest_chunks[i];
            chunk.anchor_a = root + rest_a + Vec2::new(out[base], out[base + 1]) * span;
            chunk.anchor_b = root + rest_b + Vec2::new(out[base + 2], out[base + 3]) * span;
            chunk.mom_a = Vec2::zero();
            chunk.mom_b = Vec2::zero();
            chunk.local_strain = 0.0;
        }
        rig.chunks[0].anchor_a = root;

        // Keep scaffold guides synced to rest pose for flat baseline telemetry.
        for ((_, anchor), &(_, rg)) in rig.scaffold.guide_anchors.iter_mut().zip(&rig.rest_guides) {
            *anchor = root + rg;
        }
    }

    /// Exact residual imitation MSE loss and gradient for one trace.
    pub fn trace_grad(&self, trace: &ConsolidatedTrace) -> (f64, Vec<f64>) {
        let inv_span = 1.0 / trace.spatial_span.max(EPS);
        let feat = encode_task_features(&trace.task, trace.root_pin, trace.spatial_span);
        let (pred, cache) = self.net.forward_with_cache(&feat);

        let mut d_out = vec![0.0; pred.len()];
        let scale = 1.0 / (pred.len() as f64);
        let mut mse = 0.0;

        for (i, (&(ta, tb), &(ra, rb))) in trace
            .target_chunks
            .iter()
            .zip(&trace.rest_chunks)
            .enumerate()
        {
            let base = i * 4;
            let base_a = trace.root_pin + ra;
            let base_b = trace.root_pin + rb;
            let targets = [
                (ta.x - base_a.x) * inv_span,
                (ta.y - base_a.y) * inv_span,
                (tb.x - base_b.x) * inv_span,
                (tb.y - base_b.y) * inv_span,
            ];
            for k in 0..4 {
                let err = pred[base + k] - targets[k];
                mse += 0.5 * err * err * scale;
                d_out[base + k] = err * scale;
            }
        }

        let mut grad = vec![0.0; self.net.param_count()];
        self.net.backward(&cache, &d_out, &mut grad);
        (mse, grad)
    }

    pub fn train_batch(
        &mut self,
        traces: &[&ConsolidatedTrace],
        cfg: &ConsolidationConfig,
        use_ewc: bool,
    ) -> f64 {
        if traces.is_empty() {
            return 0.0;
        }
        let inv_b = 1.0 / (traces.len() as f64);
        let mut grad_acc = vec![0.0; self.net.param_count()];
        let mut total_loss = 0.0;

        for &tr in traces {
            let (loss, g) = self.trace_grad(tr);
            total_loss += loss * inv_b;
            for j in 0..grad_acc.len() {
                grad_acc[j] += g[j] * inv_b;
            }
        }

        if use_ewc {
            total_loss += self.net.ewc_penalty(cfg.lambda_ewc);
            self.net.add_ewc_grad(cfg.lambda_ewc, &mut grad_acc);
        }

        self.net.adam_update(&grad_acc, cfg.lr, cfg.max_grad_norm);
        total_loss
    }

    pub fn consolidate_ewc(&mut self, traces: &[&ConsolidatedTrace], fisher_decay: f64) {
        let grads: Vec<Vec<f64>> = traces.iter().map(|&tr| self.trace_grad(tr).1).collect();
        self.net.consolidate_fisher(&grads, fisher_decay);
    }

    /// Forward-only RMS normalized discrepancy between 1-shot draft and deep-loop solved pose.
    pub fn trace_distillation_loss(&self, trace: &ConsolidatedTrace) -> f64 {
        let inv_span = 1.0 / trace.spatial_span.max(EPS);
        let feat = encode_task_features(&trace.task, trace.root_pin, trace.spatial_span);
        let pred = self.net.forward(&feat);
        let mut sq = 0.0;
        let denom = pred.len().max(1) as f64;

        for (i, (&(ta, tb), &(ra, rb))) in trace
            .target_chunks
            .iter()
            .zip(&trace.rest_chunks)
            .enumerate()
        {
            let base = i * 4;
            let base_a = trace.root_pin + ra;
            let base_b = trace.root_pin + rb;
            let targets = [
                (ta.x - base_a.x) * inv_span,
                (ta.y - base_a.y) * inv_span,
                (tb.x - base_b.x) * inv_span,
                (tb.y - base_b.y) * inv_span,
            ];
            for k in 0..4 {
                let err = pred[base + k] - targets[k];
                sq += err * err;
            }
        }
        (sq / denom).sqrt()
    }
}

/// Variants 2–4 & B0–B4 factored architecture:
/// MacroScaffold residual net + tree-recurrent shared MicroChunk parent-coupled residual net.
#[derive(Clone, Debug)]
pub struct FactoredChunkPolicy {
    pub num_chunks: usize,
    pub num_guides: usize,
    pub macro_net: Mlp,
    pub micro_net: Mlp,
}

impl FactoredChunkPolicy {
    pub fn new(
        num_chunks: usize,
        num_guides: usize,
        macro_hidden: usize,
        micro_hidden: usize,
        rng: &mut SplitMix64,
    ) -> Self {
        let macro_net = Mlp::new_with_output_gain(
            &[TASK_FEAT_DIM, macro_hidden, macro_hidden, num_guides * 2],
            RESIDUAL_OUT_GAIN,
            rng,
        );
        // Keep latent tree-message rows (4..8) at healthy Xavier gain (0.4),
        // while scaling pose residual rows (0..4) down to RESIDUAL_OUT_GAIN (0.015).
        let mut micro_net = Mlp::new(
            &[MICRO_FEAT_DIM, micro_hidden, micro_hidden, MICRO_OUT_DIM],
            rng,
        );
        micro_net.scale_output_rows(0, 4, RESIDUAL_OUT_GAIN / 0.4);

        Self {
            num_chunks,
            num_guides,
            macro_net,
            micro_net,
        }
    }

    pub fn param_count(&self) -> usize {
        self.macro_net.param_count() + self.micro_net.param_count()
    }

    /// Branch-aware guide interpolation using `parent_chunk`.
    pub fn local_guide_for_chunk(
        chunk_idx: usize,
        guides: &[(usize, Vec2)],
        parent_chunk: &[Option<usize>],
        root_pin: Vec2,
    ) -> Vec2 {
        if let Some(&(_, pos)) = guides.iter().find(|&&(gid, _)| gid == chunk_idx) {
            return pos;
        }
        if guides.is_empty() {
            return root_pin;
        }

        let mut anc_pos = root_pin;
        let mut d_up = 1usize;
        let mut cur = parent_chunk[chunk_idx];
        while let Some(p) = cur {
            if let Some(&(_, pos)) = guides.iter().find(|&&(gid, _)| gid == p) {
                anc_pos = pos;
                break;
            }
            cur = parent_chunk[p];
            d_up += 1;
        }

        let mut best_d_down = usize::MAX;
        let mut desc_sum = Vec2::zero();
        let mut desc_count = 0usize;

        for &(gid, gpos) in guides {
            let mut steps = 0usize;
            let mut node = Some(gid);
            while let Some(u) = node {
                if u == chunk_idx {
                    if steps < best_d_down {
                        best_d_down = steps;
                        desc_sum = gpos;
                        desc_count = 1;
                    } else if steps == best_d_down {
                        desc_sum += gpos;
                        desc_count += 1;
                    }
                    break;
                }
                node = parent_chunk[u];
                steps += 1;
            }
        }

        if desc_count > 0 && best_d_down > 0 {
            let desc_pos = desc_sum / (desc_count as f64);
            let t = (d_up as f64) / ((d_up + best_d_down) as f64);
            anc_pos + (desc_pos - anc_pos) * t
        } else {
            anc_pos
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_micro_features(
        chunk_id: usize,
        depth: usize,
        max_depth: usize,
        sibling_frac: f64,
        is_leaf: bool,
        chunk_len: f64,
        local_guide: Vec2,
        parent_distal: Vec2,
        parent_dir: Vec2,
        parent_msg: &[f64; MSG_DIM],
        root_pin: Vec2,
        spatial_span: f64,
        task: &TaskSpec,
    ) -> [f64; MICRO_FEAT_DIM] {
        let inv_span = 1.0 / spatial_span.max(EPS);
        let depth_norm = if max_depth > 0 {
            (depth as f64) / (max_depth as f64)
        } else {
            0.0
        };
        let cue = encode_chunk_intent_cue(chunk_id, task, root_pin, spatial_span);

        [
            depth_norm,
            (PI * depth_norm).sin(),
            (PI * depth_norm).cos(),
            sibling_frac,
            if is_leaf { 1.0 } else { 0.0 },
            chunk_len * inv_span,
            (local_guide.x - root_pin.x) * inv_span,
            (local_guide.y - root_pin.y) * inv_span,
            (parent_distal.x - root_pin.x) * inv_span,
            (parent_distal.y - root_pin.y) * inv_span,
            parent_dir.x,
            parent_dir.y,
            cue[0],
            cue[1],
            cue[2],
            cue[3],
            task.style.compactness.clamp(0.0, 1.0),
            task.style.angularity.clamp(0.0, 1.0),
            task.style.lean_bias.clamp(-1.0, 1.0),
            parent_msg[0],
            parent_msg[1],
            parent_msg[2],
            parent_msg[3],
        ]
    }

    /// Hierarchical residual rollout in topological parent-before-child order:
    /// 1. `macro_net` predicts guide offsets from `rig.rest_guides`.
    /// 2. `micro_net` predicts each chunk's local residual on top of `rest_chunk + parent_shift`,
    ///    keeping seams locked near rest pose at tick 0 while preserving independent endpoints.
    pub fn predict_into_rig(&self, rig: &mut RigState, task: &TaskSpec) {
        assert_eq!(rig.chunks.len(), self.num_chunks);
        assert_eq!(rig.scaffold.guide_anchors.len(), self.num_guides);

        let root = rig.scaffold.root_pin;
        let span = rig.spatial_span;
        let task_feat = encode_task_features(task, root, span);
        let macro_out = self.macro_net.forward(&task_feat);

        for (k, (_cid, anchor)) in rig.scaffold.guide_anchors.iter_mut().enumerate() {
            let rest_g = root + rig.rest_guides[k].1;
            *anchor = rest_g + Vec2::new(macro_out[k * 2], macro_out[k * 2 + 1]) * span;
        }

        let guides = rig.scaffold.guide_anchors.clone();
        let max_depth = rig.chunk_depth.iter().copied().max().unwrap_or(1).max(1);
        let topo_order = rig.topo_order.clone();
        let mut msgs = vec![[0.0; MSG_DIM]; self.num_chunks];

        for i in topo_order {
            let (parent_distal, parent_dir, parent_shift, parent_msg) = match rig.parent_chunk[i] {
                Some(p) => {
                    let p_rest_b = root + rig.rest_chunks[p].1;
                    let p_distal = rig.chunks[p].anchor_b;
                    (
                        p_distal,
                        rig.chunks[p].dir().normalized_or_zero(),
                        p_distal - p_rest_b,
                        msgs[p],
                    )
                }
                None => (root, Vec2::new(0.0, 1.0), Vec2::zero(), [0.0; MSG_DIM]),
            };

            let local_guide = Self::local_guide_for_chunk(i, &guides, &rig.parent_chunk, root);
            let m_feat = Self::encode_micro_features(
                i,
                rig.chunk_depth[i],
                max_depth,
                rig.sibling_frac[i],
                rig.is_leaf[i],
                rig.chunks[i].target_len,
                local_guide,
                parent_distal,
                parent_dir,
                &parent_msg,
                root,
                span,
                task,
            );

            let out = self.micro_net.forward(&m_feat);
            let (rest_a, rest_b) = rig.rest_chunks[i];
            let chunk = &mut rig.chunks[i];
            chunk.anchor_a = root + rest_a + parent_shift + Vec2::new(out[0], out[1]) * span;
            chunk.anchor_b = root + rest_b + parent_shift + Vec2::new(out[2], out[3]) * span;
            chunk.mom_a = Vec2::zero();
            chunk.mom_b = Vec2::zero();
            chunk.local_strain = 0.0;

            msgs[i].copy_from_slice(&out[4..4 + MSG_DIM]);
        }

        rig.chunks[0].anchor_a = root;
    }

    /// Exact reverse-mode Tree-BPTT across `macro_net` and parent-coupled residual `micro_net`.
    pub fn trace_grads(&self, trace: &ConsolidatedTrace) -> (f64, Vec<f64>, Vec<f64>) {
        let span = trace.spatial_span;
        let inv_span = 1.0 / span.max(EPS);
        let root = trace.root_pin;
        let n = trace.target_chunks.len();

        // 1. Macro net residual imitation gradient on scaffold guides
        let task_feat = encode_task_features(&trace.task, root, span);
        let (m_pred, m_cache) = self.macro_net.forward_with_cache(&task_feat);
        let mut d_macro = vec![0.0; m_pred.len()];
        let m_scale = 1.0 / (m_pred.len().max(1) as f64);
        let mut loss = 0.0;

        for (k, (&(_cid, gpos), &(_, rg))) in trace
            .target_guides
            .iter()
            .zip(&trace.rest_guides)
            .enumerate()
        {
            let rest_g = root + rg;
            let tx = (gpos.x - rest_g.x) * inv_span;
            let ty = (gpos.y - rest_g.y) * inv_span;
            let ex = m_pred[k * 2] - tx;
            let ey = m_pred[k * 2 + 1] - ty;
            loss += 0.5 * (ex * ex + ey * ey) * m_scale;
            d_macro[k * 2] = ex * m_scale;
            d_macro[k * 2 + 1] = ey * m_scale;
        }

        let mut g_macro = vec![0.0; self.macro_net.param_count()];
        self.macro_net.backward(&m_cache, &d_macro, &mut g_macro);

        // 2. Shared micro net forward pass along topo_order with live latent tree messages
        let max_depth = trace.chunk_depth.iter().copied().max().unwrap_or(1).max(1);
        let c_scale = 1.0 / ((n * 4).max(1) as f64);

        let mut pred_msgs = vec![[0.0; MSG_DIM]; n];
        let mut caches: Vec<Option<MlpCache>> = vec![None; n];
        let mut d_pose = vec![[0.0; 4]; n];

        for &i in &trace.topo_order {
            let (parent_distal, parent_dir, parent_shift, parent_msg) = match trace.parent_chunk[i]
            {
                Some(p) => {
                    let (pa, pb) = trace.target_chunks[p];
                    let p_rest_b = root + trace.rest_chunks[p].1;
                    (
                        pb,
                        (pb - pa).normalized_or_zero(),
                        pb - p_rest_b,
                        pred_msgs[p],
                    )
                }
                None => (root, Vec2::new(0.0, 1.0), Vec2::zero(), [0.0; MSG_DIM]),
            };

            let local_guide =
                Self::local_guide_for_chunk(i, &trace.target_guides, &trace.parent_chunk, root);
            let m_feat = Self::encode_micro_features(
                i,
                trace.chunk_depth[i],
                max_depth,
                trace.sibling_frac[i],
                trace.is_leaf[i],
                trace.chunk_lens[i],
                local_guide,
                parent_distal,
                parent_dir,
                &parent_msg,
                root,
                span,
                &trace.task,
            );

            let (pred, cache) = self.micro_net.forward_with_cache(&m_feat);
            let (ta, tb) = trace.target_chunks[i];
            let (ra, rb) = trace.rest_chunks[i];
            let base_a = root + ra + parent_shift;
            let base_b = root + rb + parent_shift;
            let targets = [
                (ta.x - base_a.x) * inv_span,
                (ta.y - base_a.y) * inv_span,
                (tb.x - base_b.x) * inv_span,
                (tb.y - base_b.y) * inv_span,
            ];
            for k in 0..4 {
                let err = pred[k] - targets[k];
                loss += 0.5 * err * err * c_scale;
                d_pose[i][k] = err * c_scale;
            }
            pred_msgs[i].copy_from_slice(&pred[4..4 + MSG_DIM]);
            caches[i] = Some(cache);
        }

        // 3. Exact Tree-BPTT reverse pass along topo_order.rev()
        let mut g_micro = vec![0.0; self.micro_net.param_count()];
        let mut d_msg_acc = vec![[0.0; MSG_DIM]; n];

        for &i in trace.topo_order.iter().rev() {
            let mut d_out = [0.0; MICRO_OUT_DIM];
            d_out[..4].copy_from_slice(&d_pose[i]);
            d_out[4..].copy_from_slice(&d_msg_acc[i]);

            let cache = caches[i].as_ref().expect("topo_order covers every chunk");
            let d_in = self
                .micro_net
                .backward_with_input_grad(cache, &d_out, &mut g_micro);

            if let Some(p) = trace.parent_chunk[i] {
                for m in 0..MSG_DIM {
                    d_msg_acc[p][m] += d_in[MSG_FEAT_OFFSET + m];
                }
            }
        }

        (loss, g_macro, g_micro)
    }

    pub fn train_batch(
        &mut self,
        traces: &[&ConsolidatedTrace],
        cfg: &ConsolidationConfig,
        use_ewc: bool,
    ) -> f64 {
        if traces.is_empty() {
            return 0.0;
        }
        let inv_b = 1.0 / (traces.len() as f64);
        let mut g_macro_acc = vec![0.0; self.macro_net.param_count()];
        let mut g_micro_acc = vec![0.0; self.micro_net.param_count()];
        let mut total_loss = 0.0;

        for &tr in traces {
            let (loss, gm, gc) = self.trace_grads(tr);
            total_loss += loss * inv_b;
            for j in 0..g_macro_acc.len() {
                g_macro_acc[j] += gm[j] * inv_b;
            }
            for j in 0..g_micro_acc.len() {
                g_micro_acc[j] += gc[j] * inv_b;
            }
        }

        if use_ewc {
            total_loss += self.macro_net.ewc_penalty(cfg.lambda_ewc)
                + self.micro_net.ewc_penalty(cfg.lambda_ewc);
            self.macro_net
                .add_ewc_grad(cfg.lambda_ewc, &mut g_macro_acc);
            self.micro_net
                .add_ewc_grad(cfg.lambda_ewc, &mut g_micro_acc);
        }

        self.macro_net
            .adam_update(&g_macro_acc, cfg.lr, cfg.max_grad_norm);
        self.micro_net
            .adam_update(&g_micro_acc, cfg.lr, cfg.max_grad_norm);
        total_loss
    }

    pub fn consolidate_ewc(&mut self, traces: &[&ConsolidatedTrace], fisher_decay: f64) {
        let mut macro_grads = Vec::with_capacity(traces.len());
        let mut micro_grads = Vec::with_capacity(traces.len());
        for &tr in traces {
            let (_loss, gm, gc) = self.trace_grads(tr);
            macro_grads.push(gm);
            micro_grads.push(gc);
        }
        self.macro_net
            .consolidate_fisher(&macro_grads, fisher_decay);
        self.micro_net
            .consolidate_fisher(&micro_grads, fisher_decay);
    }

    /// Forward-only RMS normalized discrepancy between 1-shot residual draft (macro + tree micro)
    /// and deep-loop solved pose—measures exact Dory 2.0-style depth-distillation surprise.
    pub fn trace_distillation_loss(&self, trace: &ConsolidatedTrace) -> f64 {
        let span = trace.spatial_span;
        let inv_span = 1.0 / span.max(EPS);
        let root = trace.root_pin;
        let n = trace.target_chunks.len();

        let task_feat = encode_task_features(&trace.task, root, span);
        let m_pred = self.macro_net.forward(&task_feat);
        let mut m_sq = 0.0;
        for (k, (&(_cid, gpos), &(_, rg))) in trace
            .target_guides
            .iter()
            .zip(&trace.rest_guides)
            .enumerate()
        {
            let rest_g = root + rg;
            let ex = m_pred[k * 2] - (gpos.x - rest_g.x) * inv_span;
            let ey = m_pred[k * 2 + 1] - (gpos.y - rest_g.y) * inv_span;
            m_sq += ex * ex + ey * ey;
        }
        let macro_mse = m_sq / (m_pred.len().max(1) as f64);

        let max_depth = trace.chunk_depth.iter().copied().max().unwrap_or(1).max(1);
        let mut pred_msgs = vec![[0.0; MSG_DIM]; n];
        let mut c_sq = 0.0;

        for &i in &trace.topo_order {
            let (parent_distal, parent_dir, parent_shift, parent_msg) = match trace.parent_chunk[i]
            {
                Some(p) => {
                    let (pa, pb) = trace.target_chunks[p];
                    let p_rest_b = root + trace.rest_chunks[p].1;
                    (
                        pb,
                        (pb - pa).normalized_or_zero(),
                        pb - p_rest_b,
                        pred_msgs[p],
                    )
                }
                None => (root, Vec2::new(0.0, 1.0), Vec2::zero(), [0.0; MSG_DIM]),
            };

            let local_guide =
                Self::local_guide_for_chunk(i, &trace.target_guides, &trace.parent_chunk, root);
            let m_feat = Self::encode_micro_features(
                i,
                trace.chunk_depth[i],
                max_depth,
                trace.sibling_frac[i],
                trace.is_leaf[i],
                trace.chunk_lens[i],
                local_guide,
                parent_distal,
                parent_dir,
                &parent_msg,
                root,
                span,
                &trace.task,
            );
            let pred = self.micro_net.forward(&m_feat);
            let (ta, tb) = trace.target_chunks[i];
            let (ra, rb) = trace.rest_chunks[i];
            let base_a = root + ra + parent_shift;
            let base_b = root + rb + parent_shift;
            let targets = [
                (ta.x - base_a.x) * inv_span,
                (ta.y - base_a.y) * inv_span,
                (tb.x - base_b.x) * inv_span,
                (tb.y - base_b.y) * inv_span,
            ];
            for k in 0..4 {
                let err = pred[k] - targets[k];
                c_sq += err * err;
            }
            pred_msgs[i].copy_from_slice(&pred[4..4 + MSG_DIM]);
        }

        let micro_mse = c_sq / ((n * 4).max(1) as f64);
        (0.5 * (macro_mse + micro_mse)).sqrt()
    }
}

/// Configuration for offline Sleep-swing depth distillation + Fisher consolidation.
#[derive(Clone, Copy, Debug)]
pub struct SleepConsolidationConfig {
    pub lr_max: f64,
    pub lr_min: f64,
    pub lambda_ewc: f64,
    pub fisher_decay: f64,
    pub max_grad_norm: f64,
    pub batch_size: usize,
    pub sleep_grad_steps: usize,
    pub fisher_samples: usize,
    /// Fraction of each Sleep minibatch drawn from fresh Wake discoveries vs. Long-Term Archive.
    pub wake_replay_ratio: f64,
    /// Fisher-protected synaptic downscaling rate applied before refreshing the Fisher anchor.
    pub synaptic_downscale_decay: f64,
    /// Optional L2 trust-region radius bounding per-network drift during a single Sleep swing.
    /// Values `<= 0.0` disable clamping while still reporting measured drift norms.
    pub max_policy_drift: f64,
    pub reset_adam_after_sleep: bool,
    pub use_ewc: bool,
}

impl Default for SleepConsolidationConfig {
    fn default() -> Self {
        Self {
            // Gentler Sleep step avoids pushing Phase-B tick-0 drafts out of the solvable basin
            // under stratified Fisher consolidation, keeping Wake/Sleep cycles active.
            lr_max: 1.0e-3,
            lr_min: 6.0e-4,
            lambda_ewc: 4.0,
            fisher_decay: 0.75,
            max_grad_norm: 2.0,
            batch_size: 16,
            sleep_grad_steps: 12,
            fisher_samples: 24,
            wake_replay_ratio: 0.65,
            synaptic_downscale_decay: 0.0,
            max_policy_drift: 1.5,
            reset_adam_after_sleep: false,
            use_ewc: true,
        }
    }
}

/// Telemetry emitted after every completed Sleep swing.
#[derive(Clone, Copy, Debug)]
pub struct SleepCycleReport {
    pub cycle_idx: usize,
    pub wake_traces_distilled: usize,
    pub archive_size_after: usize,
    pub pre_sleep_distill_err: f64,
    pub post_sleep_distill_err: f64,
    pub final_sleep_loss: f64,
    pub policy_grad_steps: usize,
    pub idm_grad_steps: usize,
    pub policy_drift_norm: f64,
    pub trust_region_clips: usize,
    pub archive_evictions: usize,
    pub capacity_status: CapacityStatus,
}

/// Unified policy wrapper supporting parameter-matched baselines for arbitrary rig sizes.
#[derive(Clone, Debug)]
pub enum Policy {
    Monolithic(MonolithicPolicy),
    Factored(FactoredChunkPolicy),
}

impl Policy {
    pub fn new_factored_matched(
        num_chunks: usize,
        num_guides: usize,
        rng: &mut SplitMix64,
    ) -> Self {
        Self::Factored(FactoredChunkPolicy::new(
            num_chunks, num_guides, 64, 110, rng,
        ))
    }

    /// Sizes hidden width analytically so Monolithic matches Factored's exact parameter budget.
    pub fn new_monolithic_matched(
        num_chunks: usize,
        num_guides: usize,
        rng: &mut SplitMix64,
    ) -> Self {
        let target_params = Self::factored_param_budget(num_guides, 64, 110);
        let out_dim = num_chunks * 4;
        let b = (TASK_FEAT_DIM + out_dim + 2) as f64;
        let c = (out_dim as f64) - (target_params as f64);
        let disc = (b * b - 4.0 * c).max(0.0);
        let hidden = (((-b + disc.sqrt()) * 0.5).round() as usize).max(16);
        Self::Monolithic(MonolithicPolicy::new(num_chunks, hidden, rng))
    }

    fn factored_param_budget(num_guides: usize, macro_h: usize, micro_h: usize) -> usize {
        let macro_out = num_guides * 2;
        let macro_p = macro_h * macro_h + (TASK_FEAT_DIM + macro_out + 2) * macro_h + macro_out;
        let micro_p =
            micro_h * micro_h + (MICRO_FEAT_DIM + MICRO_OUT_DIM + 2) * micro_h + MICRO_OUT_DIM;
        macro_p + micro_p
    }

    pub fn param_count(&self) -> usize {
        match self {
            Self::Monolithic(p) => p.param_count(),
            Self::Factored(p) => p.param_count(),
        }
    }

    pub fn predict_into_rig(&self, rig: &mut RigState, task: &TaskSpec) {
        match self {
            Self::Monolithic(p) => p.predict_into_rig(rig, task),
            Self::Factored(p) => p.predict_into_rig(rig, task),
        }
    }

    pub fn slow_consolidate_from_buffer(
        &mut self,
        buffer: &ConsolidationBuffer,
        cfg: &ConsolidationConfig,
        use_ewc: bool,
        refresh_fisher: bool,
        rng: &mut SplitMix64,
    ) -> f64 {
        if buffer.is_empty() {
            return 0.0;
        }
        let mut last_loss = 0.0;
        for _ in 0..cfg.grad_steps {
            let idxs = buffer.sample_indices(cfg.batch_size.min(buffer.len()), rng);
            let batch: Vec<&ConsolidatedTrace> = idxs.iter().map(|&i| &buffer.entries[i]).collect();
            last_loss = match self {
                Self::Monolithic(p) => p.train_batch(&batch, cfg, use_ewc),
                Self::Factored(p) => p.train_batch(&batch, cfg, use_ewc),
            };
        }

        if use_ewc && refresh_fisher {
            let idxs = buffer.sample_indices(cfg.batch_size.min(buffer.len()), rng);
            let batch: Vec<&ConsolidatedTrace> = idxs.iter().map(|&i| &buffer.entries[i]).collect();
            match self {
                Self::Monolithic(p) => p.consolidate_ewc(&batch, cfg.fisher_decay),
                Self::Factored(p) => p.consolidate_ewc(&batch, cfg.fisher_decay),
            }
        }
        last_loss
    }

    /// RMS normalized discrepancy between tick-0 1-shot draft and deep-loop solved target.
    pub fn trace_distillation_loss(&self, trace: &ConsolidatedTrace) -> f64 {
        match self {
            Self::Monolithic(p) => p.trace_distillation_loss(trace),
            Self::Factored(p) => p.trace_distillation_loss(trace),
        }
    }

    /// Re-score every trace in `buffer` by live depth-distillation surprise so unresolved
    /// 1-shot blind spots get drilled hardest during Sleep replay.
    pub fn refresh_distillation_priorities(&self, buffer: &mut ConsolidationBuffer) -> f64 {
        if buffer.is_empty() {
            return 0.0;
        }
        let mut err_sum = 0.0;
        for entry in &mut buffer.entries {
            let err = self.trace_distillation_loss(entry);
            err_sum += err;
            entry.priority = (err + 0.15 * entry.priority.min(1.0)).max(0.05);
        }
        err_sum / (buffer.len() as f64)
    }

    fn apply_sleep_hygiene(&mut self, downscale_decay: f64, reset_adam: bool) {
        match self {
            Self::Monolithic(p) => {
                p.net.synaptic_downscale(downscale_decay);
                if reset_adam {
                    p.net.reset_adam_state();
                }
            }
            Self::Factored(p) => {
                p.macro_net.synaptic_downscale(downscale_decay);
                p.micro_net.synaptic_downscale(downscale_decay);
                if reset_adam {
                    p.macro_net.reset_adam_state();
                    p.micro_net.reset_adam_state();
                }
            }
        }
    }

    /// Execute a full offline Sleep swing:
    /// 1. Re-score Wake + Archive traces by live 1-shot vs. deep-loop depth-distillation surprise.
    /// 2. Run cosine-tapered Tree-BPTT + EWC distillation steps mixing fresh Wake & Archive traces.
    /// 3. Apply Fisher-protected synaptic downscaling and optional L2 trust-region projection.
    /// 4. Snapshot clean diagonal Fisher anchor across the merged distribution & reset Adam state.
    /// 5. Promote Wake traces into the skill-balanced Long-Term Archive and drain `wake_buffer`.
    pub fn sleep_consolidate(
        &mut self,
        cycle_idx: usize,
        wake_buffer: &mut ConsolidationBuffer,
        archive_buffer: &mut ConsolidationBuffer,
        cfg: &SleepConsolidationConfig,
        rng: &mut SplitMix64,
    ) -> SleepCycleReport {
        let wake_count = wake_buffer.len();
        if wake_count == 0 {
            return SleepCycleReport {
                cycle_idx,
                wake_traces_distilled: 0,
                archive_size_after: archive_buffer.len(),
                pre_sleep_distill_err: 0.0,
                post_sleep_distill_err: 0.0,
                final_sleep_loss: 0.0,
                policy_grad_steps: 0,
                idm_grad_steps: 0,
                policy_drift_norm: 0.0,
                trust_region_clips: 0,
                archive_evictions: archive_buffer.evicted_count,
                capacity_status: archive_buffer.capacity_status(),
            };
        }

        // Snapshot pre-sleep weights for explicit trust-region drift control.
        let (pre_anchor_a, pre_anchor_b) = match self {
            Self::Monolithic(p) => (p.net.snapshot_weights(), Vec::new()),
            Self::Factored(p) => (
                p.macro_net.snapshot_weights(),
                p.micro_net.snapshot_weights(),
            ),
        };

        // 1. Live depth-distillation surprise scoring
        let pre_err = if wake_count > 0 {
            self.refresh_distillation_priorities(wake_buffer)
        } else {
            self.refresh_distillation_priorities(archive_buffer)
        };
        if !archive_buffer.is_empty() {
            self.refresh_distillation_priorities(archive_buffer);
        }

        // 2. Cosine-annealed surprise-replay depth distillation against prior EWC anchor
        let steps = cfg.sleep_grad_steps.max(1);
        let bs = cfg.batch_size.max(1);
        let mut last_loss = 0.0;
        let denom_s = (steps.saturating_sub(1)).max(1) as f64;

        for s in 0..steps {
            let frac = (s as f64) / denom_s;
            let lr = cfg.lr_min + 0.5 * (cfg.lr_max - cfg.lr_min) * (1.0 + (PI * frac).cos());

            let (n_wake, n_arch) = if wake_buffer.is_empty() {
                (0, bs.min(archive_buffer.len()))
            } else if archive_buffer.is_empty() {
                (bs.min(wake_buffer.len()), 0)
            } else {
                let nw = ((bs as f64) * cfg.wake_replay_ratio)
                    .round()
                    .clamp(1.0, bs.saturating_sub(1).max(1) as f64)
                    as usize;
                let na = bs.saturating_sub(nw).max(1);
                (nw.min(wake_buffer.len()), na.min(archive_buffer.len()))
            };

            let w_idxs = wake_buffer.sample_indices(n_wake, rng);
            let a_idxs = archive_buffer.sample_indices(n_arch, rng);
            let mut batch: Vec<&ConsolidatedTrace> =
                Vec::with_capacity(w_idxs.len() + a_idxs.len());
            for i in w_idxs {
                batch.push(&wake_buffer.entries[i]);
            }
            for i in a_idxs {
                batch.push(&archive_buffer.entries[i]);
            }

            let step_cfg = ConsolidationConfig {
                lr,
                lambda_ewc: cfg.lambda_ewc,
                fisher_decay: cfg.fisher_decay,
                max_grad_norm: cfg.max_grad_norm,
                batch_size: batch.len(),
                grad_steps: 1,
            };
            last_loss = match self {
                Self::Monolithic(p) => p.train_batch(&batch, &step_cfg, cfg.use_ewc),
                Self::Factored(p) => p.train_batch(&batch, &step_cfg, cfg.use_ewc),
            };
        }

        // 3. Fisher-protected synaptic downscaling + Fisher-Rao trust-region projection
        // BEFORE post-sleep eval and refreshing the new Fisher anchor.
        // Floor=2.0 makes d_f reduce to the exact Euclidean L2 norm when fisher == 0 or EWC is off.
        const FISHER_TRUST_FLOOR: f64 = 2.0;
        self.apply_sleep_hygiene(cfg.synaptic_downscale_decay, false);
        let trust_lambda = if cfg.use_ewc { cfg.lambda_ewc } else { 0.0 };
        let (policy_drift_norm, trust_region_clips) = match self {
            Self::Monolithic(p) => {
                let (clipped, drift) = p.net.project_trust_region_fisher(
                    &pre_anchor_a,
                    cfg.max_policy_drift,
                    trust_lambda,
                    FISHER_TRUST_FLOOR,
                );
                (drift, usize::from(clipped))
            }
            Self::Factored(p) => {
                let (clip_macro, drift_macro) = p.macro_net.project_trust_region_fisher(
                    &pre_anchor_a,
                    cfg.max_policy_drift,
                    trust_lambda,
                    FISHER_TRUST_FLOOR,
                );
                let (clip_micro, drift_micro) = p.micro_net.project_trust_region_fisher(
                    &pre_anchor_b,
                    cfg.max_policy_drift,
                    trust_lambda,
                    FISHER_TRUST_FLOOR,
                );
                (
                    (drift_macro * drift_macro + drift_micro * drift_micro).sqrt(),
                    usize::from(clip_macro) + usize::from(clip_micro),
                )
            }
        };

        // Measure post-sleep depth-distillation error on fresh Wake memories
        let post_err = if wake_count > 0 {
            self.refresh_distillation_priorities(wake_buffer)
        } else {
            self.refresh_distillation_priorities(archive_buffer)
        };

        // 4. Promote Wake traces into the skill-balanced Long-Term Archive and drain Wake buffer
        for tr in wake_buffer.entries.drain(..) {
            archive_buffer.push_balanced(tr);
        }

        // 5. Snapshot clean diagonal Fisher anchor across skill-stratified archive traces
        // so mastered low-error buckets do not starve and decay exponentially.
        if cfg.use_ewc && !archive_buffer.is_empty() {
            let f_n = cfg.fisher_samples.min(archive_buffer.len()).max(1);
            let f_idxs = archive_buffer.sample_stratified_indices(f_n, rng);
            let f_batch: Vec<&ConsolidatedTrace> =
                f_idxs.iter().map(|&i| &archive_buffer.entries[i]).collect();
            match self {
                Self::Monolithic(p) => p.consolidate_ewc(&f_batch, cfg.fisher_decay),
                Self::Factored(p) => p.consolidate_ewc(&f_batch, cfg.fisher_decay),
            }
        }

        // 6. Reset Adam moments cleanly before swinging back into Wake
        if cfg.reset_adam_after_sleep {
            self.apply_sleep_hygiene(0.0, true);
        }

        SleepCycleReport {
            cycle_idx,
            wake_traces_distilled: wake_count,
            archive_size_after: archive_buffer.len(),
            pre_sleep_distill_err: pre_err,
            post_sleep_distill_err: post_err,
            final_sleep_loss: last_loss,
            policy_grad_steps: steps,
            idm_grad_steps: 0,
            policy_drift_norm,
            trust_region_clips,
            archive_evictions: archive_buffer.evicted_count,
            capacity_status: archive_buffer.capacity_status(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rig::{IntentInvariants, StylePrior};
    use crate::senses::{evaluate_senses, SenseSwitches, SenseWeights};

    #[test]
    fn tick_zero_residual_policies_start_in_clean_anatomical_basin_for_arm_and_hand() {
        let mut rng = SplitMix64::new(2026_1224);

        // 1. 20-chunk 5-finger hand check
        let (base_hand, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let hand_task = TaskSpec {
            intent: IntentInvariants::five_finger_grip(
                &base_hand,
                &hand,
                Vec2::new(-0.08, 2.35),
                0.50,
                (-0.85, 0.85),
                9.81,
            ),
            style: StylePrior {
                compactness: 0.60,
                angularity: 0.50,
                lean_bias: 0.0,
                eps_tol: 0.50,
            },
        };

        let mono_hand = Policy::new_monolithic_matched(
            base_hand.chunks.len(),
            base_hand.scaffold.guide_anchors.len(),
            &mut rng,
        );
        let fact_hand = Policy::new_factored_matched(
            base_hand.chunks.len(),
            base_hand.scaffold.guide_anchors.len(),
            &mut rng,
        );

        let phys_only = SenseSwitches {
            kinematic: true,
            physics: true,
            visual_style: false,
            satisficing_region: false,
        };
        let weights = SenseWeights::default();

        for (label, pol) in [
            ("Monolithic Hand", &mono_hand),
            ("Factored Hand", &fact_hand),
        ] {
            let mut rig = base_hand.clone();
            pol.predict_into_rig(&mut rig, &hand_task);

            let rep = evaluate_senses(&rig, &hand_task, phys_only, &weights);
            assert!(
                rep.v_kinematic < 0.25 && rep.v_physics < 0.05,
                "{} tick-0 escaped anatomical basin: v_kin={:.4}, v_phys={:.4}",
                label,
                rep.v_kinematic,
                rep.v_physics
            );

            // Idempotency: predicting on a heavily scrambled rig yields bit-identical pose.
            let first_pose: Vec<(Vec2, Vec2)> = rig
                .chunks
                .iter()
                .map(|c| (c.anchor_a, c.anchor_b))
                .collect();
            for c in &mut rig.chunks {
                c.anchor_a += Vec2::new(5.0, -3.0);
                c.anchor_b += Vec2::new(-4.0, 2.0);
            }
            pol.predict_into_rig(&mut rig, &hand_task);
            for (i, &(a0, b0)) in first_pose.iter().enumerate() {
                assert!((rig.chunks[i].anchor_a - a0).norm() < 1e-12);
                assert!((rig.chunks[i].anchor_b - b0).norm() < 1e-12);
            }
        }

        // 2. 6-chunk arm check
        let base_arm = RigState::build_articulated_arm(6, 1.0, Vec2::zero());
        let arm_task = TaskSpec {
            intent: IntentInvariants::single_reach(5, Vec2::new(1.0, 4.0), 0.25, (-1.2, 1.2), 9.81),
            style: StylePrior {
                compactness: 0.45,
                angularity: 0.45,
                lean_bias: 0.0,
                eps_tol: 0.35,
            },
        };
        let fact_arm = Policy::new_factored_matched(6, 2, &mut rng);
        let mut arm_rig = base_arm.clone();
        fact_arm.predict_into_rig(&mut arm_rig, &arm_task);
        let arm_rep = evaluate_senses(&arm_rig, &arm_task, phys_only, &weights);
        assert!(
            arm_rep.v_kinematic < 0.25 && arm_rep.v_physics < 0.05,
            "Factored Arm tick-0 escaped basin: v_kin={:.4}, v_phys={:.4}",
            arm_rep.v_kinematic,
            arm_rep.v_physics
        );
    }

    #[test]
    fn monolithic_and_factored_residual_gradients_match_finite_differences() {
        let mut rng = SplitMix64::new(31415);
        let (mut rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        // Perturb solved target away from rest pose so residual targets are strictly non-zero.
        for c in &mut rig.chunks {
            c.anchor_a += rng.gaussian_vec2(0.08);
            c.anchor_b += rng.gaussian_vec2(0.08);
        }
        rig.chunks[0].anchor_a = rig.scaffold.root_pin;
        for (cid, anc) in &mut rig.scaffold.guide_anchors {
            *anc = rig.chunks[*cid].midpoint();
        }

        let task = TaskSpec {
            intent: IntentInvariants::thumb_index_pinch(
                &rig,
                &hand,
                Some((Vec2::new(-0.6, 2.0), 0.25)),
                (-0.8, 0.8),
                9.81,
            ),
            style: StylePrior {
                compactness: 0.65,
                angularity: 0.55,
                lean_bias: -0.2,
                eps_tol: 0.2,
            },
        };
        let trace = ConsolidatedTrace::from_rig(&task, &rig, 0.5);
        let h = 1e-6;

        // 1. Verify MonolithicPolicy residual gradients
        let mut mono = MonolithicPolicy::new(rig.chunks.len(), 6, &mut rng);
        let (_m_loss, g_mono) = mono.trace_grad(&trace);
        for j in 0..mono.net.param_count() {
            let orig = mono.net.params[j];
            mono.net.params[j] = orig + h;
            let lp = mono.trace_grad(&trace).0;
            mono.net.params[j] = orig - h;
            let lm = mono.trace_grad(&trace).0;
            mono.net.params[j] = orig;

            let num = (lp - lm) / (2.0 * h);
            let diff = (g_mono[j] - num).abs();
            let scale = g_mono[j].abs().max(num.abs()).max(1.0);
            assert!(
                diff / scale < 1e-5,
                "mono residual grad mismatch at {}: ana={} num={}",
                j,
                g_mono[j],
                num
            );
        }

        // 2. Verify FactoredChunkPolicy residual + multi-hop Tree-BPTT gradients
        let mut fact = FactoredChunkPolicy::new(
            rig.chunks.len(),
            rig.scaffold.guide_anchors.len(),
            6,
            6,
            &mut rng,
        );
        let (_f_loss, g_macro, g_micro) = fact.trace_grads(&trace);

        for j in 0..fact.macro_net.param_count() {
            let orig = fact.macro_net.params[j];
            fact.macro_net.params[j] = orig + h;
            let lp = fact.trace_grads(&trace).0;
            fact.macro_net.params[j] = orig - h;
            let lm = fact.trace_grads(&trace).0;
            fact.macro_net.params[j] = orig;

            let num = (lp - lm) / (2.0 * h);
            let diff = (g_macro[j] - num).abs();
            let scale = g_macro[j].abs().max(num.abs()).max(1.0);
            assert!(
                diff / scale < 1e-5,
                "macro residual grad mismatch at {}: ana={} num={}",
                j,
                g_macro[j],
                num
            );
        }

        for j in 0..fact.micro_net.param_count() {
            let orig = fact.micro_net.params[j];
            fact.micro_net.params[j] = orig + h;
            let lp = fact.trace_grads(&trace).0;
            fact.micro_net.params[j] = orig - h;
            let lm = fact.trace_grads(&trace).0;
            fact.micro_net.params[j] = orig;

            let num = (lp - lm) / (2.0 * h);
            let diff = (g_micro[j] - num).abs();
            let scale = g_micro[j].abs().max(num.abs()).max(1.0);
            assert!(
                diff / scale < 1e-5,
                "tree-BPTT residual micro grad mismatch at {}: ana={} num={}",
                j,
                g_micro[j],
                num
            );
        }
    }

    #[test]
    fn parameter_parity_holds_for_both_arm_and_20_chunk_hand() {
        let mut rng = SplitMix64::new(42);
        for (n_chunks, n_guides) in [(6usize, 2usize), (20usize, 11usize)] {
            let mono = Policy::new_monolithic_matched(n_chunks, n_guides, &mut rng);
            let fact = Policy::new_factored_matched(n_chunks, n_guides, &mut rng);
            let m = mono.param_count() as f64;
            let f = fact.param_count() as f64;
            assert!((m - f).abs() / m.max(f) < 0.02);
        }
    }

    #[test]
    fn archive_spill_bloom_filter_tracks_evictions_with_zero_false_negatives() {
        assert_eq!(std::mem::size_of::<ArchiveSpillFilter>(), 128);

        let (rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let mut buf = ConsolidationBuffer::new(10);
        assert_eq!(buf.capacity_status(), CapacityStatus::Nominal);
        assert_eq!(buf.capacity_status().label(), "NOMINAL");
        assert_eq!(buf.evicted_count, 0);

        let make_trace = |idx: usize, priority: f64| -> ConsolidatedTrace {
            let x = -0.8 + (idx as f64) * 0.17;
            let y = 1.9 + ((idx % 5) as f64) * 0.18;
            let intent = match idx % 3 {
                0 => IntentInvariants::single_reach(
                    hand.fingertip(crate::rig::FingerId::Index),
                    Vec2::new(x, y),
                    0.20,
                    (-0.85, 0.85),
                    9.81,
                ),
                1 => IntentInvariants::thumb_index_pinch(
                    &rig,
                    &hand,
                    Some((Vec2::new(x, y), 0.25)),
                    (-0.85, 0.85),
                    9.81,
                ),
                _ => IntentInvariants::five_finger_grip(
                    &rig,
                    &hand,
                    Vec2::new(x, y),
                    0.45 + ((idx % 4) as f64) * 0.08,
                    (-0.85, 0.85),
                    9.81,
                ),
            };
            let task = TaskSpec {
                intent,
                style: StylePrior {
                    compactness: 0.5,
                    angularity: 0.5,
                    lean_bias: 0.0,
                    eps_tol: 0.4,
                },
            };
            ConsolidatedTrace::from_rig(&task, &rig, priority)
        };

        // Fill up to 70% -> still Nominal
        for i in 0..7 {
            buf.push(make_trace(i, 0.2 + (i as f64) * 0.05));
        }
        assert_eq!(buf.capacity_status(), CapacityStatus::Nominal);

        // Push to 80% -> Pressure
        buf.push(make_trace(7, 0.6));
        assert_eq!(buf.capacity_status(), CapacityStatus::Pressure);
        assert_eq!(buf.capacity_status().label(), "PRESSURE");

        // Finish filling to 100% -> still Pressure, zero evictions
        buf.push(make_trace(8, 0.7));
        buf.push(make_trace(9, 0.8));
        assert_eq!(buf.capacity_status(), CapacityStatus::Pressure);
        assert_eq!(buf.evicted_count, 0);

        // Push beyond capacity via both push() and push_balanced()
        let mut all_inserted = Vec::new();
        for i in 0..10 {
            all_inserted.push(make_trace(i, 0.2).task);
        }
        for i in 10..26 {
            let tr = make_trace(i, 0.5 + (i as f64) * 0.01);
            all_inserted.push(tr.task.clone());
            if i % 2 == 0 {
                buf.push(tr);
            } else {
                buf.push_balanced(tr);
            }
        }

        assert_eq!(buf.len(), 10);
        assert_eq!(buf.evicted_count, 16);
        assert_eq!(buf.capacity_status(), CapacityStatus::CapacityExceeded);
        assert_eq!(buf.capacity_status().label(), "CAPACITY_EXCEEDED");
        assert!(buf.spill_filter.popcount() > 0);
        assert!(buf.spill_filter.fill_ratio() > 0.0);

        // Zero false negatives: every task no longer resident in `entries` must match the filter.
        let resident_hashes: Vec<u64> = buf
            .entries
            .iter()
            .map(|e| ArchiveSpillFilter::task_signature_hash(&e.task))
            .collect();
        let mut checked_evicted = 0usize;
        for task in &all_inserted {
            let sig = ArchiveSpillFilter::task_signature_hash(task);
            if !resident_hashes.contains(&sig) {
                assert!(
                    buf.might_have_evicted(task),
                    "false negative in ArchiveSpillFilter for evicted task sig {sig:#x}"
                );
                checked_evicted += 1;
            }
        }
        assert!(checked_evicted >= 16);

        // Resetting spill tracking clears Bloom bits and eviction count without dropping entries.
        buf.reset_spill_tracking();
        assert_eq!(buf.len(), 10);
        assert_eq!(buf.evicted_count, 0);
        assert_eq!(buf.spill_filter.popcount(), 0);
        assert_eq!(buf.capacity_status(), CapacityStatus::Pressure);

        // clear() drops entries without counting as eviction.
        buf.clear();
        assert!(buf.is_empty());
        assert_eq!(buf.evicted_count, 0);
        assert_eq!(buf.capacity_status(), CapacityStatus::Nominal);
    }

    #[test]
    fn mlp_trust_region_clamps_extreme_sleep_drift() {
        let mut rng = SplitMix64::new(2026_7777);
        let mut mlp = Mlp::new(&[4, 8, 2], &mut rng);
        let anchor = mlp.snapshot_weights();

        // Small perturbation inside radius is untouched.
        for w in &mut mlp.params {
            *w += 0.01;
        }
        let expected_small = mlp
            .params
            .iter()
            .zip(&anchor)
            .map(|(w, a)| (w - a) * (w - a))
            .sum::<f64>()
            .sqrt();
        let (clipped_small, drift_small) = mlp.project_trust_region(&anchor, 1.0);
        assert!(!clipped_small);
        assert!((drift_small - expected_small).abs() < 1e-12);

        // Extreme perturbation is radially projected onto exact radius boundary.
        for (i, w) in mlp.params.iter_mut().enumerate() {
            *w = anchor[i] + if i % 2 == 0 { 2.5 } else { -1.5 };
        }
        let (clipped_big, drift_big) = mlp.project_trust_region(&anchor, 0.5);
        assert!(clipped_big);
        assert!((drift_big - 0.5).abs() < 1e-12);

        let actual_norm = mlp
            .params
            .iter()
            .zip(&anchor)
            .map(|(w, a)| (w - a) * (w - a))
            .sum::<f64>()
            .sqrt();
        assert!((actual_norm - 0.5).abs() < 1e-12);

        // Verify Policy::sleep_consolidate enforces max_policy_drift and reports clips.
        let (mut rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        for c in &mut rig.chunks {
            c.anchor_a += Vec2::new(0.25, -0.20);
            c.anchor_b += Vec2::new(-0.18, 0.30);
        }
        rig.chunks[0].anchor_a = rig.scaffold.root_pin;
        let task = TaskSpec {
            intent: IntentInvariants::five_finger_grip(
                &rig,
                &hand,
                Vec2::new(0.0, 2.2),
                0.55,
                (-0.85, 0.85),
                9.81,
            ),
            style: StylePrior {
                compactness: 0.6,
                angularity: 0.5,
                lean_bias: 0.0,
                eps_tol: 0.4,
            },
        };
        let mut policy = Policy::new_factored_matched(
            rig.chunks.len(),
            rig.scaffold.guide_anchors.len(),
            &mut rng,
        );
        let mut wake = ConsolidationBuffer::new(8);
        let mut archive = ConsolidationBuffer::new(16);
        wake.push(ConsolidatedTrace::from_rig(&task, &rig, 0.8));

        let sleep_cfg = SleepConsolidationConfig {
            lr_max: 5.0e-2,
            lr_min: 5.0e-2,
            sleep_grad_steps: 20,
            max_policy_drift: 0.05,
            use_ewc: false,
            ..Default::default()
        };
        let rep = policy.sleep_consolidate(0, &mut wake, &mut archive, &sleep_cfg, &mut rng);
        assert!(
            rep.trust_region_clips >= 1,
            "expected trust-region clip under extreme lr, got 0 (drift={})",
            rep.policy_drift_norm
        );
        assert!(
            rep.policy_drift_norm <= (2.0_f64).sqrt() * 0.05 + 1e-9,
            "combined factored drift exceeded sqrt(2)*max_policy_drift: {}",
            rep.policy_drift_norm
        );
        assert_eq!(rep.capacity_status, CapacityStatus::Nominal);
        assert_eq!(rep.archive_evictions, 0);
    }

    #[test]
    fn stratified_fisher_sampling_covers_zero_error_mastered_buckets() {
        let mut rng = SplitMix64::new(2026_1226);
        let (rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let mut buf = ConsolidationBuffer::new(32);

        let style = StylePrior {
            compactness: 0.5,
            angularity: 0.5,
            lean_bias: 0.0,
            eps_tol: 0.4,
        };

        // Populate bucket 0 (Reach/Splay) with mastered near-zero priority traces (1e-6).
        for i in 0..8 {
            let task = TaskSpec {
                intent: IntentInvariants::single_reach(
                    hand.fingertip(crate::rig::FingerId::Index),
                    Vec2::new(-0.5 + (i as f64) * 0.12, 2.0),
                    0.20,
                    (-0.85, 0.85),
                    9.81,
                ),
                style,
            };
            let mut tr = ConsolidatedTrace::from_rig(&task, &rig, 1.0);
            tr.priority = 1e-6;
            buf.push(tr);
        }

        // Populate bucket 2 (Grip) with extreme high-surprise priority traces (100.0).
        for i in 0..8 {
            let task = TaskSpec {
                intent: IntentInvariants::five_finger_grip(
                    &rig,
                    &hand,
                    Vec2::new(-0.4 + (i as f64) * 0.10, 2.2),
                    0.50,
                    (-0.85, 0.85),
                    9.81,
                ),
                style,
            };
            let mut tr = ConsolidatedTrace::from_rig(&task, &rig, 1.0);
            tr.priority = 100.0;
            buf.push(tr);
        }

        // Confirm surprise-weighted sampling starves the mastered bucket.
        let prio_idxs = buf.sample_indices(16, &mut rng);
        let prio_mastered = prio_idxs
            .iter()
            .filter(|&&i| trace_skill_bucket(&buf.entries[i].task) == 0)
            .count();
        assert_eq!(
            prio_mastered, 0,
            "expected priority sampling to starve 1e-6 bucket, got {prio_mastered}"
        );

        // Stratified sampling must give exact balanced coverage across populated buckets.
        let strat_idxs = buf.sample_stratified_indices(16, &mut rng);
        assert_eq!(strat_idxs.len(), 16);
        let strat_mastered = strat_idxs
            .iter()
            .filter(|&&i| trace_skill_bucket(&buf.entries[i].task) == 0)
            .count();
        let strat_grip = strat_idxs
            .iter()
            .filter(|&&i| trace_skill_bucket(&buf.entries[i].task) == 2)
            .count();
        assert_eq!(
            strat_mastered, 8,
            "mastered bucket under-sampled: {strat_mastered}/16"
        );
        assert_eq!(strat_grip, 8, "grip bucket under-sampled: {strat_grip}/16");

        // Odd sample counts remain balanced within +/- 1.
        let odd_idxs = buf.sample_stratified_indices(7, &mut rng);
        let odd_mastered = odd_idxs
            .iter()
            .filter(|&&i| trace_skill_bucket(&buf.entries[i].task) == 0)
            .count();
        assert!(
            (3..=4).contains(&odd_mastered),
            "odd stratified count imbalanced: {odd_mastered}/7"
        );
    }

    #[test]
    fn fisher_rao_trust_region_projects_onto_kl_ellipsoid() {
        let mut rng = SplitMix64::new(2026_1227);
        let mut mlp = Mlp::new(&[4, 6, 2], &mut rng);
        let anchor = mlp.snapshot_weights();

        // Assign strongly anisotropic diagonal Fisher: index 0 is stiff, index 1 is plastic.
        let hi = 0usize;
        let lo = 1usize;
        mlp.fisher.fill(0.0);
        mlp.fisher[hi] = 50.0;
        mlp.fisher[lo] = 0.0;

        let lambda_ewc = 4.0;
        let floor = 1.0;
        let max_kl_radius = 0.25;

        // Helper to evaluate the exact damped KL quadratic distance around `anchor`.
        let kl_dist = |m: &Mlp| -> f64 {
            let sum_sq: f64 = m
                .params
                .iter()
                .zip(&anchor)
                .zip(&m.fisher)
                .map(|((w, a), f)| (lambda_ewc * f + floor) * (w - a) * (w - a))
                .sum();
            (0.5 * sum_sq).sqrt()
        };

        // 1. Equal-magnitude perturbation on the high-Fisher vs. low-Fisher coordinate.
        let delta = 1.0;
        mlp.params.copy_from_slice(&anchor);
        mlp.params[hi] = anchor[hi] + delta;
        let (clip_hi, dist_hi) =
            mlp.project_trust_region_fisher(&anchor, max_kl_radius, lambda_ewc, floor);
        assert!(clip_hi, "expected clipping on high-Fisher perturbation");
        assert!((dist_hi - max_kl_radius).abs() < 1e-12);
        assert!(kl_dist(&mlp) <= max_kl_radius + 1e-12);
        let step_hi = (mlp.params[hi] - anchor[hi]).abs();

        mlp.params.copy_from_slice(&anchor);
        mlp.params[lo] = anchor[lo] + delta;
        let (clip_lo, dist_lo) =
            mlp.project_trust_region_fisher(&anchor, max_kl_radius, lambda_ewc, floor);
        assert!(clip_lo, "expected clipping on low-Fisher perturbation");
        assert!((dist_lo - max_kl_radius).abs() < 1e-12);
        assert!(kl_dist(&mlp) <= max_kl_radius + 1e-12);
        let step_lo = (mlp.params[lo] - anchor[lo]).abs();

        assert!(
            step_hi < step_lo,
            "high-Fisher weight must move strictly less than low-Fisher weight: hi={step_hi}, lo={step_lo}"
        );
        let expected_ratio = ((lambda_ewc * 0.0 + floor) / (lambda_ewc * 50.0 + floor)).sqrt();
        assert!(
            ((step_hi / step_lo) - expected_ratio).abs() < 1e-12,
            "ratio mismatch: got {}, expected {}",
            step_hi / step_lo,
            expected_ratio
        );

        // 2. Combined perturbation is projected onto the exact KL ellipsoid boundary.
        for (i, w) in mlp.params.iter_mut().enumerate() {
            *w = anchor[i] + if i % 2 == 0 { 0.4 } else { -0.3 };
        }
        let (clipped, post_d) =
            mlp.project_trust_region_fisher(&anchor, max_kl_radius, lambda_ewc, floor);
        assert!(clipped);
        assert!((post_d - max_kl_radius).abs() < 1e-12);
        assert!((kl_dist(&mlp) - max_kl_radius).abs() < 1e-12);

        // 3. Perturbation strictly inside the ellipsoid is untouched.
        mlp.params.copy_from_slice(&anchor);
        mlp.params[lo] = anchor[lo] + 0.05;
        let pre_d = kl_dist(&mlp);
        let (clipped_in, post_in) =
            mlp.project_trust_region_fisher(&anchor, max_kl_radius, lambda_ewc, floor);
        assert!(!clipped_in);
        assert!((post_in - pre_d).abs() < 1e-12);
        assert!((mlp.params[lo] - (anchor[lo] + 0.05)).abs() < 1e-12);
    }
}
