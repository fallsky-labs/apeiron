use std::f64::consts::{FRAC_PI_2, PI};

use crate::math::{SplitMix64, Vec2, EPS};
use crate::policy::Mlp;
use crate::rig::{
    ChunkEnd, FingerId, HandAnatomy, IntentInvariants, MicroChunk, PointTarget, RigState,
    StylePrior, TaskSpec,
};
use crate::senses::{BlackBoxReport, BlackBoxVerifier, ChunkSensoryDiff, SENSORY_DIFF_DIM};

pub const CHUNK_CTX_DIM: usize = 16; // 12 anatomy/geometry + 4 local tactile [col_active, col_s, col_u.x, col_u.y]
pub const ACTION_DIM: usize = 4;
pub const PHI_DIM: usize = 24; // Pure sensory/tactile bilinear basis features

pub const DIRECT_IDM_IN_DIM: usize = PHI_DIM;
pub const DIRECT_IDM_OUT_DIM: usize = ACTION_DIM; // 4 adaptive channel gate logits
pub const SURROGATE_JAC_DIM: usize = SENSORY_DIFF_DIM * ACTION_DIM; // 76
pub const BILINEAR_PARAM_COUNT: usize = SENSORY_DIFF_DIM * PHI_DIM * ACTION_DIM; // 1824

/// Mental-energy channel weights for `ChunkWorldSurrogate` (Gauss-Newton planner).
/// Scalar `collision_pen` (ch 8) is smooth and linear in contact displacement along `collision_dir`
/// while `collision_pen_vec` (ch 9..11) is zeroed because nearest-collider switches flip its angle.
pub const DEFAULT_SURROGATE_WEIGHTS: [f64; SENSORY_DIFF_DIM] = [
    18.0, 18.0, // prox_seam_gap (local axial, lateral)
    18.0, 18.0,  // dist_seam_gap
    14.0,  // len_error
    14.0,  // parent_angle_ovf
    3.0,   // com_offset_x
    1.5,   // parent_torque_ovf
    260.0, // collision_pen (clean interior signed penetration depth)
    0.0, 0.0, // collision_pen_vec (excluded: discontinuous on collider switch)
    45.0, 45.0, // reach_delta
    60.0, // grip_shell_err
    1500.0, 1500.0, // closure_vec (compensates J[cls] ~= 0.03 for tangential wrap)
    0.8, 0.6, 0.8, // style_err [compactness, angularity, lean]
];

/// Priority weights for `DirectChunkIdm` first-order Jacobian-transpose reflex.
pub const DEFAULT_DIRECT_REFLEX_PRIORITY: [f64; SENSORY_DIFF_DIM] = [
    1.4, 1.4, // prox_seam_gap
    1.4, 1.4,  // dist_seam_gap
    1.1,  // len_error
    1.5,  // parent_angle_ovf
    0.5,  // com_offset_x
    0.5,  // parent_torque_ovf
    18.0, // collision_pen (strong anti-penetration reflex)
    0.0, 0.0, // collision_pen_vec (excluded: discontinuous on collider switch)
    5.0, 5.0,  // reach_delta
    16.0, // grip_shell_err (strong fingertip shell convergence for 5-finger grasp)
    300.0, 300.0, // closure_vec (compensates J[cls] ~= 0.03 for tangential wrap)
    0.35, 0.35, 0.35, // style_err
];

pub const LOOP_FREQ_BANDS: usize = 4;
pub const LOOP_EMB_DIM: usize = 2 + LOOP_FREQ_BANDS * 4; // [tau, kappa, sin/cos(tau), sin/cos(kappa)] = 18
pub const COND_OUT_DIM: usize = DIRECT_IDM_IN_DIM * 2 + ACTION_DIM; // 24 scale + 24 shift + 4 exit_logits = 52

const CHAN_GATE_BIAS: f64 = 1.6; // sigmoid(1.6) ~= 0.832
const EXIT_GATE_BIAS: f64 = 2.0; // sigmoid(2.0) ~= 0.881 -> init beta_hat ~= 0.733
const REJECT_GATE_TARGET: f64 = 0.20;

#[inline]
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x.clamp(-30.0, 30.0)).exp())
}

/// Dory 2.0 progress/budget coordinates for the current fast-loop refinement step.
#[derive(Clone, Copy, Debug)]
pub struct LoopSchedule {
    pub tick: usize,
    pub budget: usize,
    pub max_budget: usize,
}

impl Default for LoopSchedule {
    fn default() -> Self {
        Self {
            tick: 0,
            budget: 120,
            max_budget: 120,
        }
    }
}

impl LoopSchedule {
    pub fn new(tick: usize, budget: usize, max_budget: usize) -> Self {
        Self {
            tick,
            budget: budget.max(1),
            max_budget: max_budget.max(1),
        }
    }

    /// Progress tau_i = (tick + 1) / budget in (0, 1].
    #[inline]
    pub fn tau(self) -> f64 {
        let b = self.budget.max(1);
        ((self.tick + 1).min(b) as f64) / (b as f64)
    }

    /// Relative budget kappa = budget / max_budget in (0, 1].
    #[inline]
    pub fn kappa(self) -> f64 {
        let mb = self.max_budget.max(1);
        (self.budget.min(mb) as f64) / (mb as f64)
    }

    pub fn from_tau_kappa(tau: f64, kappa: f64) -> [f64; LOOP_EMB_DIM] {
        let t = tau.clamp(0.0, 1.0);
        let k = kappa.clamp(0.0, 1.0);
        let mut emb = [0.0; LOOP_EMB_DIM];
        emb[0] = t;
        emb[1] = k;
        let mut idx = 2;
        for band in 0..LOOP_FREQ_BANDS {
            let freq = (1usize << band) as f64 * PI;
            emb[idx] = (freq * t).sin();
            emb[idx + 1] = (freq * t).cos();
            emb[idx + 2] = (freq * k).sin();
            emb[idx + 3] = (freq * k).cos();
            idx += 4;
        }
        emb
    }

    #[inline]
    pub fn encode(self) -> [f64; LOOP_EMB_DIM] {
        Self::from_tau_kappa(self.tau(), self.kappa())
    }
}

/// Precomputed per-tick conditioning vector (evaluated once per tick, reused across all chunks).
#[derive(Clone, Debug)]
pub struct ConditioningVec {
    pub in_scale: [f64; DIRECT_IDM_IN_DIM],
    pub in_shift: [f64; DIRECT_IDM_IN_DIM],
    pub exit_gate: [f64; ACTION_DIM],
}

/// Zero-initialized Dory 2.0 loop conditioner mapping (tau, kappa) -> input FiLM + exit gate.
#[derive(Clone, Debug)]
pub struct LoopConditioner {
    pub net: Mlp,
}

impl LoopConditioner {
    pub fn new(rng: &mut SplitMix64) -> Self {
        // Output layer starts strictly at 0.0 so conditioning is exact identity at initialization.
        Self {
            net: Mlp::new_with_output_gain(&[LOOP_EMB_DIM, 24, COND_OUT_DIM], 0.0, rng),
        }
    }

    #[inline]
    pub fn param_count(&self) -> usize {
        self.net.param_count()
    }

    /// Direct evaluator on continuous `(tau, kappa)` coordinates without quantization drift.
    pub fn eval_tau_kappa(&self, tau: f64, kappa: f64) -> ConditioningVec {
        let emb = LoopSchedule::from_tau_kappa(tau, kappa);
        let raw = self.net.forward(&emb);
        let mut in_scale = [1.0; DIRECT_IDM_IN_DIM];
        let mut in_shift = [0.0; DIRECT_IDM_IN_DIM];
        let mut exit_gate = [0.0; ACTION_DIM];

        for k in 0..DIRECT_IDM_IN_DIM {
            in_scale[k] = 1.0 + raw[k];
            in_shift[k] = raw[DIRECT_IDM_IN_DIM + k];
        }
        for c in 0..ACTION_DIM {
            exit_gate[c] = sigmoid(raw[DIRECT_IDM_IN_DIM * 2 + c] + EXIT_GATE_BIAS);
        }

        ConditioningVec {
            in_scale,
            in_shift,
            exit_gate,
        }
    }

    /// Evaluate once per fast-loop tick and share across all 20 chunks.
    #[inline]
    pub fn eval(&self, schedule: LoopSchedule) -> ConditioningVec {
        self.eval_tau_kappa(schedule.tau(), schedule.kappa())
    }

    /// Precompute conditioning tables for an entire fixed budget `k` (Dory 2.0 inference trick).
    pub fn precompute_budget(&self, budget: usize, max_budget: usize) -> Vec<ConditioningVec> {
        (0..budget.max(1))
            .map(|t| self.eval(LoopSchedule::new(t, budget, max_budget)))
            .collect()
    }
}

/// Chunk step proposal carrying both world-space displacements and the learned 4-DOF gate.
#[derive(Clone, Copy, Debug)]
pub struct ProposedChunkStep {
    pub delta_a: Vec2,
    pub delta_b: Vec2,
    pub gate_local: [f64; ACTION_DIM],
}

/// Orthonormal 2D coordinate frame aligned with a chunk's bone vector at tick t.
#[derive(Clone, Copy, Debug)]
pub struct ChunkFrame {
    pub u: Vec2, // Unit axial axis (proximal -> distal)
    pub v: Vec2, // Unit CCW lateral axis (-u.y, u.x)
}

impl ChunkFrame {
    pub fn from_chunk(chunk: &MicroChunk) -> Self {
        let d = chunk.dir();
        let u = if d.norm_sq() > EPS {
            d.normalized_or_zero()
        } else {
            Vec2::new(0.0, 1.0)
        };
        Self { u, v: u.perp() }
    }

    #[inline]
    pub fn world_to_local(self, w: Vec2) -> Vec2 {
        Vec2::new(w.dot(self.u), w.dot(self.v))
    }

    #[inline]
    pub fn local_to_world(self, l: Vec2) -> Vec2 {
        self.u * l.x + self.v * l.y
    }
}

/// Encode per-chunk local geometric context (includes world orientation `(u.x, u.y)` plus
/// 4 local tactile contact coordinates derived strictly from `ChunkSensoryDiff`).
pub fn encode_chunk_context(
    rig: &RigState,
    chunk_id: usize,
    frame: ChunkFrame,
) -> [f64; CHUNK_CTX_DIM] {
    encode_chunk_context_with_diff(rig, chunk_id, frame, None)
}

pub fn encode_chunk_context_with_diff(
    rig: &RigState,
    chunk_id: usize,
    frame: ChunkFrame,
    diff: Option<&ChunkSensoryDiff>,
) -> [f64; CHUNK_CTX_DIM] {
    let chunk = &rig.chunks[chunk_id];
    let len_scale = chunk.target_len.max(0.1);
    let max_depth = rig.chunk_depth.iter().copied().max().unwrap_or(1).max(1) as f64;
    let depth_norm = (rig.chunk_depth[chunk_id] as f64) / max_depth;

    let (is_root, parent_dir_local) = match rig.parent_chunk[chunk_id] {
        Some(p) => (
            0.0,
            frame.world_to_local(rig.chunks[p].dir().normalized_or_zero()),
        ),
        None => (1.0, Vec2::zero()),
    };

    let (col_active, col_s, col_u_loc) = match diff {
        Some(d) if d.collision_pen > 1e-6 => (
            1.0,
            d.collision_s.clamp(0.0, 1.0),
            frame.world_to_local(d.collision_dir.normalized_or_zero()),
        ),
        _ => (0.0, 0.5, Vec2::zero()),
    };

    [
        frame.u.x,
        frame.u.y,
        (chunk.dir().norm() / len_scale).clamp(0.0, 3.0),
        chunk.target_len / rig.total_target_len.max(EPS),
        chunk.mass / rig.total_mass.max(EPS),
        depth_norm,
        rig.sibling_frac[chunk_id],
        is_root,
        if rig.is_leaf[chunk_id] { 1.0 } else { 0.0 },
        parent_dir_local.x,
        parent_dir_local.y,
        chunk.local_strain.clamp(0.0, 1.0),
        col_active,
        col_s,
        col_u_loc.x,
        col_u_loc.y,
    ]
}

/// Project a raw `ChunkSensoryDiff` into a fixed tick-t `ChunkFrame` with O(1) physical scaling.
pub fn encode_sensory_diff_local(
    diff: &ChunkSensoryDiff,
    frame: ChunkFrame,
    chunk_len: f64,
    total_target_len: f64,
) -> [f64; SENSORY_DIFF_DIM] {
    let inv_len = 1.0 / chunk_len.max(0.1);
    let inv_reach = 1.0 / (chunk_len.max(0.1) * 1.5);
    let inv_com = 3.0 / total_target_len.max(0.5);

    let prox = frame.world_to_local(diff.prox_seam_gap) * inv_len;
    let dist = frame.world_to_local(diff.dist_seam_gap) * inv_len;
    let col_pen_norm = (diff.collision_pen * inv_len).clamp(0.0, 3.0);
    let col_vec = frame.world_to_local(diff.collision_dir) * col_pen_norm;
    let reach = frame.world_to_local(diff.reach_delta) * inv_reach;
    let closure = frame.world_to_local(diff.closure_vec);

    [
        prox.x.clamp(-3.0, 3.0),
        prox.y.clamp(-3.0, 3.0),
        dist.x.clamp(-3.0, 3.0),
        dist.y.clamp(-3.0, 3.0),
        (diff.len_error * inv_len).clamp(-3.0, 3.0),
        diff.parent_angle_ovf.clamp(-3.0, 3.0),
        (diff.com_offset_x * inv_com).clamp(-3.0, 3.0),
        (diff.parent_torque_ovf * 0.08).clamp(-3.0, 3.0),
        col_pen_norm,
        col_vec.x.clamp(-3.0, 3.0),
        col_vec.y.clamp(-3.0, 3.0),
        reach.x.clamp(-3.0, 3.0),
        reach.y.clamp(-3.0, 3.0),
        (diff.grip_shell_err * inv_len).clamp(-3.0, 3.0),
        closure.x.clamp(-1.5, 1.5),
        closure.y.clamp(-1.5, 1.5),
        (diff.style_err[0] * 3.0).clamp(-3.0, 3.0),
        diff.style_err[1].clamp(-3.0, 3.0),
        (diff.style_err[2] * 3.0).clamp(-3.0, 3.0),
    ]
}

/// Pure sensory/tactile bilinear basis features computed strictly from `(ctx, z_t)`.
/// Contains zero hardcoded physics weights or signs: every coefficient mapping `phi -> J`
/// is learned from `BlackBoxVerifier` transitions.
#[inline]
pub fn encode_sensory_basis(
    ctx: &[f64; CHUNK_CTX_DIM],
    z: &[f64; SENSORY_DIFF_DIM],
) -> [f64; PHI_DIM] {
    let col_act = ctx[12];
    let col_s = ctx[13];
    let ux = ctx[14];
    let uy = ctx[15];
    let rch_act = if z[11].abs() > 1e-5 || z[12].abs() > 1e-5 {
        1.0
    } else {
        0.0
    };
    let rn = (z[11] * z[11] + z[12] * z[12]).sqrt().max(1e-6);
    let rux = if rch_act > 0.5 { z[11] / rn } else { 0.0 };
    let ruy = if rch_act > 0.5 { z[12] / rn } else { 0.0 };
    let shl_act = if z[13].abs() > 1e-5 { 1.0 } else { 0.0 };
    let shl_sgn = if z[13] > 0.0 { 1.0 } else { -1.0 };
    let cls_act = if z[14].abs() > 1e-5 || z[15].abs() > 1e-5 {
        1.0
    } else {
        0.0
    };
    let ang_act = if z[5].abs() > 1e-5 { 1.0 } else { 0.0 };
    [
        1.0,
        col_act,
        col_act * (1.0 - col_s) * ux,
        col_act * (1.0 - col_s) * uy,
        col_act * col_s * ux,
        col_act * col_s * uy,
        col_act * (1.0 - col_s) * ux * ux,
        col_act * (1.0 - col_s) * ux * uy,
        col_act * (1.0 - col_s) * uy * uy,
        col_act * col_s * ux * ux,
        col_act * col_s * ux * uy,
        col_act * col_s * uy * uy,
        rch_act,
        shl_act * shl_sgn * rux,
        shl_act * shl_sgn * ruy,
        cls_act,
        cls_act * rux,
        cls_act * ruy,
        cls_act * ctx[0],
        cls_act * ctx[1],
        ang_act,
        ctx[3],
        ctx[8], // is_leaf
        ctx[7], // is_root
    ]
}

#[inline]
pub fn encode_action_local(
    delta_a_world: Vec2,
    delta_b_world: Vec2,
    frame: ChunkFrame,
    chunk_len: f64,
) -> [f64; ACTION_DIM] {
    let inv_len = 1.0 / chunk_len.max(0.1);
    let da = frame.world_to_local(delta_a_world) * inv_len;
    let db = frame.world_to_local(delta_b_world) * inv_len;
    [da.x, da.y, db.x, db.y]
}

#[inline]
pub fn decode_action_world(
    action_local: [f64; ACTION_DIM],
    frame: ChunkFrame,
    chunk_len: f64,
    max_world_step: f64,
) -> (Vec2, Vec2) {
    let scale = chunk_len.max(0.1);
    let mut da = frame.local_to_world(Vec2::new(action_local[0], action_local[1])) * scale;
    let mut db = frame.local_to_world(Vec2::new(action_local[2], action_local[3])) * scale;
    let na = da.norm();
    if na > max_world_step && max_world_step > 0.0 {
        da = da * (max_world_step / na);
    }
    let nb = db.norm();
    if nb > max_world_step && max_world_step > 0.0 {
        db = db * (max_world_step / nb);
    }
    (da, db)
}

/// Desired local sensory change shrinking all residual channels by `beta` (prioritizing
/// hard kinematic/collision/intent channels over soft style channels).
#[inline]
pub fn desired_sensory_delta(z_t: &[f64; SENSORY_DIFF_DIM], beta: f64) -> [f64; SENSORY_DIFF_DIM] {
    let mut dz = [0.0; SENSORY_DIFF_DIM];
    for m in 0..SENSORY_DIFF_DIM {
        dz[m] = (-beta * DEFAULT_DIRECT_REFLEX_PRIORITY[m] * z_t[m]).clamp(-3.0, 3.0);
    }
    dz
}

/// Sensor-modality basis mask so each channel regresses strictly against its own
/// sensory features (eliminates collinear cross-talk while learning every weight from 0.0).
#[inline]
fn channel_phi_active(m: usize, p: usize) -> bool {
    match m {
        0..=4 | 6 | 7 | 16..=18 => matches!(p, 0 | 21 | 22 | 23),
        5 => matches!(p, 0 | 20 | 21),
        8 => matches!(p, 2..=5),
        9 | 10 => matches!(p, 2..=11),
        11 | 12 => matches!(p, 12 | 22),
        13 => matches!(p, 13 | 14),
        14 | 15 => matches!(p, 15),
        _ => true,
    }
}

/// Gate per-channel regression on strictly interior active sensory readings
/// so ReLU exit kinks do not corrupt learned local slopes.
#[inline]
fn channel_active_for_fit(
    m: usize,
    ctx: &[f64; CHUNK_CTX_DIM],
    z_t: &[f64; SENSORY_DIFF_DIM],
    dz: &[f64; SENSORY_DIFF_DIM],
) -> bool {
    match m {
        8..=10 => ctx[12] > 0.5 && z_t[8] > 0.02 && (z_t[8] + dz[8]) > 0.005,
        11 | 12 => z_t[11].abs() > 1e-5 || z_t[12].abs() > 1e-5,
        13 => z_t[13].abs() > 1e-5 && (z_t[13] + dz[13]).abs() > 1e-5,
        14 | 15 => z_t[14].abs() > 1e-5 || z_t[15].abs() > 1e-5,
        5 => z_t[5].abs() > 1e-5,
        _ => true,
    }
}

/// Pure black-box bottom-up tendon sensory propagation: when a distal fingertip reports
/// `reach_delta` in `BlackBoxReport.chunk_diffs`, propagate an attenuated pull up its own
/// ancestor chain (`rig.parent_chunk`) so inner phalanges assist their fingertip instead of
/// fighting it through PBD seams. Uses ONLY `BlackBoxReport.chunk_diffs` and `rig` anatomy.
fn compute_tendon_reach_world(rig: &RigState, report: &BlackBoxReport) -> Vec<Vec2> {
    const ATTEN: f64 = 0.75;
    let n = rig.chunks.len();
    let mut tendon = vec![Vec2::zero(); n];
    for (i, d) in report.chunk_diffs.iter().enumerate() {
        tendon[i] = d.reach_delta;
    }
    // Count direct children per parent so branching hubs (wrist) average rather than explode.
    let mut child_cnt = vec![0usize; n];
    for p in rig.parent_chunk.iter().flatten() {
        child_cnt[*p] += 1;
    }
    let mut prop_sum = vec![Vec2::zero(); n];
    for &u in rig.topo_order.iter().rev() {
        let Some(p) = rig.parent_chunk[u] else {
            continue;
        };
        let contrib = (tendon[u] + prop_sum[u]) * ATTEN;
        if p == 0 {
            continue; // Keep wrist root hub calm; articulate rays independently.
        }
        prop_sum[p] += contrib;
    }
    for i in 1..n {
        if child_cnt[i] > 0
            && report.chunk_diffs[i].reach_delta.norm_sq() < 1e-6
            && report.chunk_diffs[i].collision_pen < 0.005
        {
            tendon[i] = prop_sum[i] / (child_cnt[i] as f64);
        }
    }
    tendon
}

/// Gate per-channel inference on live sensory activation flags.
#[inline]
fn channel_active_at_eval(
    m: usize,
    ctx: &[f64; CHUNK_CTX_DIM],
    z_t: &[f64; SENSORY_DIFF_DIM],
) -> bool {
    match m {
        8..=10 => ctx[12] > 0.5,
        11 | 12 => z_t[11].abs() > 1e-5 || z_t[12].abs() > 1e-5,
        13 => z_t[13].abs() > 1e-5,
        14 | 15 => z_t[14].abs() > 1e-5 || z_t[15].abs() > 1e-5,
        5 => z_t[5].abs() > 1e-5,
        _ => true,
    }
}

/// One self-supervised chunk transition captured from a black-box action step.
#[derive(Clone, Debug)]
pub struct ChunkTransition {
    pub ctx: [f64; CHUNK_CTX_DIM],
    pub z_t: [f64; SENSORY_DIFF_DIM],
    pub delta_x_local: [f64; ACTION_DIM],
    pub delta_z: [f64; SENSORY_DIFF_DIM],
    pub tau: f64,
    pub kappa: f64,
    /// True when captured from an isolated bipartite depth-parity motor-babbling step
    /// (unconfounded adjacent joints). Online post-PBD steps set this to false so they
    /// never evict the clean babbling basis.
    pub is_isolated: bool,
    /// Per-channel trust-region overshoot mask in [0, 1]: 0.0 on accepted/babbling steps,
    /// > 0.0 on rejected moves that spiked chunk violation (calibrates adaptive gate downward).
    pub gate_damp_mask: [f64; ACTION_DIM],
    pub priority: f64,
}

impl ChunkTransition {
    pub fn record_rig_step(
        rig_before: &RigState,
        report_before: &BlackBoxReport,
        rig_after: &RigState,
        report_after: &BlackBoxReport,
    ) -> Vec<Self> {
        Self::record_rig_step_scheduled(
            rig_before,
            report_before,
            rig_after,
            report_after,
            LoopSchedule::default(),
            false,
        )
    }

    pub fn record_rig_step_scheduled(
        rig_before: &RigState,
        report_before: &BlackBoxReport,
        rig_after: &RigState,
        report_after: &BlackBoxReport,
        schedule: LoopSchedule,
        step_rejected: bool,
    ) -> Vec<Self> {
        Self::record_rig_step_inner(
            rig_before,
            report_before,
            rig_after,
            report_after,
            schedule,
            step_rejected,
            false,
        )
    }

    fn record_rig_step_inner(
        rig_before: &RigState,
        report_before: &BlackBoxReport,
        rig_after: &RigState,
        report_after: &BlackBoxReport,
        schedule: LoopSchedule,
        step_rejected: bool,
        is_isolated: bool,
    ) -> Vec<Self> {
        let n = rig_before.chunks.len();
        let tau = schedule.tau();
        let kappa = schedule.kappa();
        let mut out = Vec::with_capacity(n);

        for i in 0..n {
            let cb = &rig_before.chunks[i];
            let ca = &rig_after.chunks[i];
            let da = ca.anchor_a - cb.anchor_a;
            let db = ca.anchor_b - cb.anchor_b;
            let frame = ChunkFrame::from_chunk(cb);

            let ctx = encode_chunk_context_with_diff(
                rig_before,
                i,
                frame,
                Some(&report_before.chunk_diffs[i]),
            );
            let z_t = encode_sensory_diff_local(
                &report_before.chunk_diffs[i],
                frame,
                cb.target_len,
                rig_before.total_target_len,
            );
            let z_next = encode_sensory_diff_local(
                &report_after.chunk_diffs[i],
                frame,
                cb.target_len,
                rig_before.total_target_len,
            );

            let mut delta_z = [0.0; SENSORY_DIFF_DIM];
            for m in 0..SENSORY_DIFF_DIM {
                delta_z[m] = z_next[m] - z_t[m];
            }

            let delta_x_local = encode_action_local(da, db, frame, cb.target_len);

            let mut gate_damp_mask = [0.0; ACTION_DIM];
            if step_rejected && report_after.chunk_violations[i] > report_before.chunk_violations[i]
            {
                let max_c = delta_x_local
                    .iter()
                    .fold(0.0_f64, |acc, v| acc.max(v.abs()));
                if max_c > EPS {
                    for c in 0..ACTION_DIM {
                        gate_damp_mask[c] = (delta_x_local[c].abs() / max_c).clamp(0.0, 1.0);
                    }
                }
            }

            out.push(Self {
                ctx,
                z_t,
                delta_x_local,
                delta_z,
                tau,
                kappa,
                is_isolated,
                gate_damp_mask,
                priority: 1.0,
            });
        }
        out
    }
}

/// Three-regime classification for incoming replay transitions (Noisy-TV filter).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoiseRegime {
    /// Near-zero action or negligible low-information-gain residual.
    Redundant,
    /// Action-correlated, physically plausible surprise worthy of replay.
    Informative,
    /// Irreducible stochastic sensor spike ("Noisy TV"); rejected from replay and surprise sums.
    StochasticNoise,
}

/// Configuration for the 3-regime [`AmbientNoiseGate`].
#[derive(Clone, Copy, Debug)]
pub struct NoiseGateConfig {
    /// Minimum local action L2 norm before a non-isolated sample is treated as redundant.
    pub min_action_norm: f64,
    /// Small-action ceiling paired with `min_delta_z_norm` to detect redundant transitions.
    pub redundant_action_norm: f64,
    /// Minimum sensory-diff L2 norm paired with `redundant_action_norm`.
    pub min_delta_z_norm: f64,
    /// Absolute ceiling on `||delta_z||_2` beyond which any sample is rejected as unphysical.
    pub max_abs_delta_z: f64,
    /// Absolute ceiling on gain `||delta_z|| / (||delta_x|| + gain_eps)` for online transitions.
    pub max_gain_ratio: f64,
    /// Permissive gain ceiling for isolated motor-babbling transitions (`is_isolated == true`).
    pub isolated_max_gain_ratio: f64,
    /// Multiplicative outlier ratio against the running EMA gain envelope.
    pub outlier_mult: f64,
    /// Minimum informative samples observed before EMA outlier gating activates.
    pub warmup_samples: usize,
    /// Exponential moving average smoothing factor for the gain envelope.
    pub ema_alpha: f64,
    /// Floor on the running EMA gain to avoid collapsing the envelope on calm trajectories.
    pub min_ema_gain: f64,
    /// Stabilizing epsilon added to action norm in gain-ratio computations.
    pub gain_eps: f64,
    /// When true, isolated zero-anchor babbling points pass through instead of being dropped.
    pub keep_isolated_zero_anchor: bool,
}

impl Default for NoiseGateConfig {
    fn default() -> Self {
        Self {
            min_action_norm: 1.0e-5,
            redundant_action_norm: 5.0e-3,
            min_delta_z_norm: 2.0e-4,
            max_abs_delta_z: 6.5,
            max_gain_ratio: 22.0,
            isolated_max_gain_ratio: 45.0,
            outlier_mult: 7.5,
            warmup_samples: 40,
            ema_alpha: 0.02,
            min_ema_gain: 1.25,
            gain_eps: 0.02,
            keep_isolated_zero_anchor: true,
        }
    }
}

/// Cumulative counters recorded by [`AmbientNoiseGate`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NoiseGateStats {
    pub accepted: usize,
    pub dropped_redundant: usize,
    pub dropped_stochastic: usize,
    pub total_seen: usize,
}

/// Clean-room 3-regime ambient noise / entropy gate separating redundant samples,
/// informative action-correlated surprise, and irreducible "Noisy-TV" stochastic spikes.
#[derive(Clone, Debug)]
pub struct AmbientNoiseGate {
    pub cfg: NoiseGateConfig,
    pub stats: NoiseGateStats,
    ema_gain: f64,
    ema_count: usize,
}

impl Default for AmbientNoiseGate {
    fn default() -> Self {
        Self::new(NoiseGateConfig::default())
    }
}

impl AmbientNoiseGate {
    pub fn new(cfg: NoiseGateConfig) -> Self {
        Self {
            ema_gain: cfg.min_ema_gain,
            ema_count: 0,
            stats: NoiseGateStats::default(),
            cfg,
        }
    }

    #[inline]
    pub fn ema_gain(&self) -> f64 {
        self.ema_gain
    }

    #[inline]
    pub fn reset_stats(&mut self) {
        self.stats = NoiseGateStats::default();
    }

    /// Classify `tr` without mutating running statistics or the EMA gain envelope.
    pub fn classify(&self, tr: &ChunkTransition) -> NoiseRegime {
        let act_sq: f64 = tr.delta_x_local.iter().map(|v| v * v).sum();
        let dz_sq: f64 = tr.delta_z.iter().map(|v| v * v).sum();
        if !act_sq.is_finite() || !dz_sq.is_finite() || !tr.priority.is_finite() {
            return NoiseRegime::StochasticNoise;
        }
        let act_norm = act_sq.sqrt();
        let dz_norm = dz_sq.sqrt();

        // Check stochastic / unphysical spikes first so huge zero-action jumps are never misfiled as redundant.
        if dz_norm > self.cfg.max_abs_delta_z {
            return NoiseRegime::StochasticNoise;
        }
        let gain = dz_norm / (act_norm + self.cfg.gain_eps);
        if tr.is_isolated {
            if gain > self.cfg.isolated_max_gain_ratio {
                return NoiseRegime::StochasticNoise;
            }
            if act_norm < self.cfg.min_action_norm && !self.cfg.keep_isolated_zero_anchor {
                return NoiseRegime::Redundant;
            }
            return NoiseRegime::Informative;
        }

        if gain > self.cfg.max_gain_ratio {
            return NoiseRegime::StochasticNoise;
        }
        if self.ema_count >= self.cfg.warmup_samples
            && gain > self.cfg.outlier_mult * self.ema_gain.max(self.cfg.min_ema_gain)
        {
            return NoiseRegime::StochasticNoise;
        }

        if act_norm < self.cfg.min_action_norm
            || (act_norm < self.cfg.redundant_action_norm && dz_norm < self.cfg.min_delta_z_norm)
        {
            return NoiseRegime::Redundant;
        }

        NoiseRegime::Informative
    }

    /// Classify `tr`, update cumulative gate counters, and advance the EMA envelope on informative samples.
    pub fn observe(&mut self, tr: &ChunkTransition) -> NoiseRegime {
        let regime = self.classify(tr);
        self.stats.total_seen += 1;
        match regime {
            NoiseRegime::Informative => {
                self.stats.accepted += 1;
                let act_norm = tr.delta_x_local.iter().map(|v| v * v).sum::<f64>().sqrt();
                let dz_norm = tr.delta_z.iter().map(|v| v * v).sum::<f64>().sqrt();
                if act_norm >= self.cfg.min_action_norm {
                    let gain = dz_norm / (act_norm + self.cfg.gain_eps);
                    let cap = if self.ema_count < self.cfg.warmup_samples {
                        self.cfg.max_gain_ratio.min(self.cfg.min_ema_gain * 6.0)
                    } else {
                        (self.ema_gain * 3.0).min(self.cfg.max_gain_ratio)
                    };
                    let bounded = gain.min(cap);
                    if self.ema_count == 0 {
                        self.ema_gain = bounded.max(self.cfg.min_ema_gain);
                    } else {
                        let a = self.cfg.ema_alpha;
                        self.ema_gain =
                            ((1.0 - a) * self.ema_gain + a * bounded).max(self.cfg.min_ema_gain);
                    }
                    self.ema_count += 1;
                }
            }
            NoiseRegime::Redundant => {
                self.stats.dropped_redundant += 1;
            }
            NoiseRegime::StochasticNoise => {
                self.stats.dropped_stochastic += 1;
            }
        }
        regime
    }
}

/// O(log N) SumTree-backed surprise-prioritized replay buffer with O(1) tournament eviction.
/// Isolated bipartite babbling transitions are protected from eviction by confounded online steps.
#[derive(Clone, Debug)]
pub struct TransitionBuffer {
    pub capacity: usize,
    tree_size: usize,
    tree: Vec<f64>,
    pub entries: Vec<ChunkTransition>,
    pub priority_alpha: f64,
    pub min_priority: f64,
    pub noise_gate: Option<AmbientNoiseGate>,
    recent_surprise_sum: f64,
    recent_surprise_count: usize,
}

impl TransitionBuffer {
    pub fn new(capacity: usize) -> Self {
        Self::with_noise_gate(capacity, NoiseGateConfig::default())
    }

    pub fn with_noise_gate(capacity: usize, cfg: NoiseGateConfig) -> Self {
        let mut buf = Self::without_noise_gate(capacity);
        buf.noise_gate = Some(AmbientNoiseGate::new(cfg));
        buf
    }

    pub fn without_noise_gate(capacity: usize) -> Self {
        let cap = capacity.max(2);
        let tree_size = cap.next_power_of_two();
        Self {
            capacity: cap,
            tree_size,
            tree: vec![0.0; 2 * tree_size],
            entries: Vec::with_capacity(cap),
            priority_alpha: 0.75,
            min_priority: 0.05,
            noise_gate: None,
            recent_surprise_sum: 0.0,
            recent_surprise_count: 0,
        }
    }

    #[inline]
    pub fn noise_gate_stats(&self) -> Option<NoiseGateStats> {
        self.noise_gate.as_ref().map(|g| g.stats)
    }

    pub fn reset_recent_surprise(&mut self) {
        self.recent_surprise_sum = 0.0;
        self.recent_surprise_count = 0;
    }

    /// Return the exact mean surprise of all transitions pushed since the last reset,
    /// then clear the accumulator for the next Wake episode.
    pub fn take_recent_mean_surprise(&mut self) -> Option<f64> {
        if self.recent_surprise_count == 0 {
            return None;
        }
        let mean = self.recent_surprise_sum / (self.recent_surprise_count as f64);
        self.reset_recent_surprise();
        Some(mean)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn total_priority(&self) -> f64 {
        self.tree[1]
    }

    #[inline]
    fn weight_of(&self, raw_priority: f64) -> f64 {
        raw_priority
            .max(self.min_priority)
            .powf(self.priority_alpha)
    }

    fn set_leaf(&mut self, idx: usize, weight: f64) {
        let mut pos = self.tree_size + idx;
        self.tree[pos] = weight;
        while pos > 1 {
            pos >>= 1;
            self.tree[pos] = self.tree[pos * 2] + self.tree[pos * 2 + 1];
        }
    }

    pub fn push(&mut self, mut tr: ChunkTransition, rng: &mut SplitMix64) {
        if let Some(gate) = self.noise_gate.as_mut() {
            match gate.observe(&tr) {
                NoiseRegime::Informative => {}
                NoiseRegime::Redundant | NoiseRegime::StochasticNoise => return,
            }
        }
        tr.priority = tr.priority.max(self.min_priority);
        self.recent_surprise_sum += tr.priority;
        self.recent_surprise_count += 1;
        let w = self.weight_of(tr.priority);

        if self.entries.len() < self.capacity {
            let idx = self.entries.len();
            self.entries.push(tr);
            self.set_leaf(idx, w);
            return;
        }

        // O(1) tournament eviction: prefer evicting non-isolated online entries before
        // ever overwriting an isolated bipartite motor-babbling basis transition.
        let mut victim: Option<usize> = None;
        let mut victim_prio = f64::INFINITY;
        for _ in 0..16 {
            let cand = (rng.next_u64() as usize) % self.entries.len();
            if !tr.is_isolated && self.entries[cand].is_isolated {
                continue;
            }
            if self.entries[cand].priority < victim_prio {
                victim = Some(cand);
                victim_prio = self.entries[cand].priority;
            }
        }
        let Some(slot) = victim else {
            return;
        };
        self.entries[slot] = tr;
        self.set_leaf(slot, w);
    }

    pub fn update_priority(&mut self, idx: usize, raw_priority: f64) {
        if idx >= self.entries.len() {
            return;
        }
        let clamped = raw_priority.max(self.min_priority);
        self.entries[idx].priority = clamped;
        let w = self.weight_of(clamped);
        self.set_leaf(idx, w);
    }

    /// Sample `batch_size` indices proportional to `priority^priority_alpha` in O(batch * log N).
    pub fn sample_indices(&self, batch_size: usize, rng: &mut SplitMix64) -> Vec<usize> {
        if self.entries.is_empty() {
            return Vec::new();
        }
        let total = self.total_priority();
        let mut out = Vec::with_capacity(batch_size);

        for _ in 0..batch_size {
            if total <= EPS {
                out.push((rng.next_u64() as usize) % self.entries.len());
                continue;
            }
            let mut r = rng.uniform(0.0, total);
            let mut pos = 1usize;
            while pos < self.tree_size {
                let left = pos * 2;
                let left_sum = self.tree[left];
                if r <= left_sum && left_sum > 0.0 {
                    pos = left;
                } else {
                    r -= left_sum;
                    pos = left + 1;
                }
            }
            let idx = (pos - self.tree_size).min(self.entries.len() - 1);
            out.push(idx);
        }
        out
    }
}

/// L2/Frobenius trust-region bounds around the consolidated Jacobian anchor.
#[derive(Clone, Copy, Debug)]
pub struct TrustRegionConfig {
    /// Maximum allowed L2/Frobenius drift `||W - W_anchor||_2`.
    pub max_radius: f64,
    pub enabled: bool,
}

impl Default for TrustRegionConfig {
    fn default() -> Self {
        Self {
            max_radius: 0.12,
            enabled: true,
        }
    }
}

/// Telemetry counters for [`BilinearJacobian`] trust-region projections.
#[derive(Clone, Copy, Debug, Default)]
pub struct TrustRegionStats {
    pub clips: usize,
    pub peak_drift: f64,
    pub last_drift: f64,
}

/// Strictly black-box learned bilinear Jacobian `J_theta(phi) in R^{19x4}`.
/// All `19 * 24 * 4 = 1824` weights start at 0 (or small random in unit tests) and are
/// learned solely from `BlackBoxVerifier` transitions via ridge regression and/or Adam.
#[derive(Clone, Debug)]
pub struct BilinearJacobian {
    pub weights: Vec<f64>,
    anchor_weights: Vec<f64>,
    has_anchor: bool,
    adam_m: Vec<f64>,
    adam_v: Vec<f64>,
    adam_t: usize,
    pub ridge_fitted: bool,
    pub trust_region: TrustRegionConfig,
    pub trust_stats: TrustRegionStats,
}

impl Default for BilinearJacobian {
    fn default() -> Self {
        Self::zeros()
    }
}

impl BilinearJacobian {
    pub fn zeros() -> Self {
        Self {
            weights: vec![0.0; BILINEAR_PARAM_COUNT],
            anchor_weights: vec![0.0; BILINEAR_PARAM_COUNT],
            has_anchor: false,
            adam_m: vec![0.0; BILINEAR_PARAM_COUNT],
            adam_v: vec![0.0; BILINEAR_PARAM_COUNT],
            adam_t: 0,
            ridge_fitted: false,
            trust_region: TrustRegionConfig::default(),
            trust_stats: TrustRegionStats::default(),
        }
    }

    /// Snapshot current weights as the consolidated L2 trust-region anchor `W_anchor`.
    pub fn snapshot_anchor(&mut self) {
        self.anchor_weights.copy_from_slice(&self.weights);
        self.has_anchor = true;
        self.trust_stats.last_drift = 0.0;
    }

    /// Euclidean/Frobenius distance `||W - W_anchor||_2` from the consolidated anchor.
    #[inline]
    pub fn drift_from_anchor(&self) -> f64 {
        if !self.has_anchor {
            return 0.0;
        }
        self.weights
            .iter()
            .zip(&self.anchor_weights)
            .map(|(w, a)| {
                let d = w - a;
                d * d
            })
            .sum::<f64>()
            .sqrt()
    }

    /// Project weights back onto the L2 ball `||W - W_anchor||_2 <= trust_region.max_radius`.
    /// Returns `true` if clamping occurred.
    pub fn project_trust_region(&mut self) -> bool {
        if !self.has_anchor || !self.trust_region.enabled || self.trust_region.max_radius <= 0.0 {
            return false;
        }
        let drift = self.drift_from_anchor();
        if drift > self.trust_stats.peak_drift {
            self.trust_stats.peak_drift = drift;
        }
        if drift > self.trust_region.max_radius {
            let scale = self.trust_region.max_radius / drift;
            for (w, &a) in self.weights.iter_mut().zip(&self.anchor_weights) {
                *w = a + (*w - a) * scale;
            }
            self.trust_stats.clips += 1;
            self.trust_stats.last_drift = self.trust_region.max_radius;
            true
        } else {
            self.trust_stats.last_drift = drift;
            false
        }
    }

    pub fn new_random(std: f64, rng: &mut SplitMix64) -> Self {
        let mut s = Self::zeros();
        for w in &mut s.weights {
            *w = rng.gaussian(std);
        }
        s
    }

    #[inline]
    pub fn param_count(&self) -> usize {
        self.weights.len()
    }

    #[inline]
    pub fn forward_active(
        &self,
        phi: &[f64; PHI_DIM],
        ctx: &[f64; CHUNK_CTX_DIM],
        z_t: &[f64; SENSORY_DIFF_DIM],
    ) -> [f64; SURROGATE_JAC_DIM] {
        let mut jac = [0.0; SURROGATE_JAC_DIM];
        for m in 0..SENSORY_DIFF_DIM {
            if !channel_active_at_eval(m, ctx, z_t) {
                continue;
            }
            let base = m * PHI_DIM * ACTION_DIM;
            let row_out = &mut jac[m * ACTION_DIM..(m + 1) * ACTION_DIM];
            for (p, &ph) in phi.iter().enumerate() {
                if ph.abs() < 1e-12 {
                    continue;
                }
                let w_off = base + p * ACTION_DIM;
                for c in 0..ACTION_DIM {
                    row_out[c] += self.weights[w_off + c] * ph;
                }
            }
        }
        jac
    }

    #[inline]
    pub fn forward_raw(&self, phi: &[f64; PHI_DIM]) -> [f64; SURROGATE_JAC_DIM] {
        let mut jac = [0.0; SURROGATE_JAC_DIM];
        for m in 0..SENSORY_DIFF_DIM {
            let base = m * PHI_DIM * ACTION_DIM;
            let row_out = &mut jac[m * ACTION_DIM..(m + 1) * ACTION_DIM];
            for (p, &ph) in phi.iter().enumerate() {
                if ph.abs() < 1e-12 {
                    continue;
                }
                let w_off = base + p * ACTION_DIM;
                for c in 0..ACTION_DIM {
                    row_out[c] += self.weights[w_off + c] * ph;
                }
            }
        }
        jac
    }

    #[inline]
    pub fn apply(
        jac: &[f64; SURROGATE_JAC_DIM],
        dx: &[f64; ACTION_DIM],
    ) -> [f64; SENSORY_DIFF_DIM] {
        let mut dz = [0.0; SENSORY_DIFF_DIM];
        for (m, out) in dz.iter_mut().enumerate() {
            let row = &jac[m * ACTION_DIM..(m + 1) * ACTION_DIM];
            *out = row[0] * dx[0] + row[1] * dx[1] + row[2] * dx[2] + row[3] * dx[3];
        }
        dz
    }

    /// Fit every channel strictly by per-channel interior-gated robust ridge regression (2-iter
    /// Cauchy IRLS) on isolated bipartite `BlackBoxVerifier` transitions. Robust reweighting
    /// rejects discontinuous nearest-collider switches while learning every entry from zero.
    pub fn fit_ridge(&mut self, entries: &[ChunkTransition], reg: f64) {
        const D: usize = PHI_DIM * ACTION_DIM;
        let use_isolated_only = entries.iter().filter(|t| t.is_isolated).count() >= 200;

        for m in 0..SENSORY_DIFF_DIM {
            // Pre-extract active samples for channel m once so IRLS stays fast.
            let mut feats: Vec<[f64; D]> = Vec::new();
            let mut ys: Vec<f64> = Vec::new();

            for tr in entries {
                if use_isolated_only && !tr.is_isolated {
                    continue;
                }
                if !channel_active_for_fit(m, &tr.ctx, &tr.z_t, &tr.delta_z) {
                    continue;
                }
                let phi = encode_sensory_basis(&tr.ctx, &tr.z_t);
                let mut feat = [0.0_f64; D];
                for (p, &ph) in phi.iter().enumerate() {
                    if !channel_phi_active(m, p) || ph.abs() < 1e-12 {
                        continue;
                    }
                    let off = p * ACTION_DIM;
                    for c in 0..ACTION_DIM {
                        feat[off + c] = ph * tr.delta_x_local[c];
                    }
                }
                feats.push(feat);
                ys.push(tr.delta_z[m]);
            }

            if feats.len() < 8 {
                continue;
            }

            let mut sample_w = vec![1.0_f64; feats.len()];
            let mut w_sol = [0.0_f64; D];
            // Cauchy robust scale: tight for smooth local Jacobian channels; rejects collider jumps.
            let robust_scale = if matches!(m, 11 | 12) {
                0.25_f64
            } else {
                0.03_f64
            };
            let n_irls = if matches!(m, 5 | 8 | 9 | 10 | 13) {
                3
            } else {
                1
            };

            for iter in 0..n_irls {
                let mut xtx = vec![vec![0.0_f64; D]; D];
                let mut xty = vec![0.0_f64; D];
                for (si, feat) in feats.iter().enumerate() {
                    let sw = sample_w[si];
                    if sw < 1e-6 {
                        continue;
                    }
                    let y = ys[si];
                    for i in 0..D {
                        let fi = feat[i];
                        if fi.abs() < 1e-12 {
                            continue;
                        }
                        let wfi = sw * fi;
                        for j in i..D {
                            let fj = feat[j];
                            if fj.abs() < 1e-12 {
                                continue;
                            }
                            xtx[i][j] += wfi * fj;
                        }
                        xty[i] += wfi * y;
                    }
                }

                // Slightly stronger ridge shrinks collinear unused basis features cleanly to zero.
                let eff_reg = reg.max(1e-2);
                for (i, row) in xtx.iter_mut().enumerate() {
                    row[i] += eff_reg;
                }
                for i in 0..D {
                    for j in 0..i {
                        xtx[i][j] = xtx[j][i];
                    }
                }

                let mut aug: Vec<Vec<f64>> = (0..D)
                    .map(|r| {
                        let mut row = xtx[r].clone();
                        row.push(xty[r]);
                        row
                    })
                    .collect();
                for col in 0..D {
                    let mut piv = col;
                    let mut best = aug[col][col].abs();
                    for (r, row) in aug.iter().enumerate().skip(col + 1) {
                        if row[col].abs() > best {
                            best = row[col].abs();
                            piv = r;
                        }
                    }
                    aug.swap(col, piv);
                    let diag = aug[col][col];
                    if diag.abs() < 1e-12 {
                        continue;
                    }
                    for val in aug[col].iter_mut().take(D + 1).skip(col) {
                        *val /= diag;
                    }
                    for r in 0..D {
                        if r == col {
                            continue;
                        }
                        let f = aug[r][col];
                        if f.abs() < 1e-15 {
                            continue;
                        }
                        let piv_row = aug[col].clone();
                        for k in col..=D {
                            aug[r][k] -= f * piv_row[k];
                        }
                    }
                }

                for r in 0..D {
                    let val = aug[r][D];
                    w_sol[r] = if val.is_finite() { val } else { 0.0 };
                }

                if iter + 1 < n_irls {
                    for (si, feat) in feats.iter().enumerate() {
                        let mut pred = 0.0;
                        for k in 0..D {
                            pred += w_sol[k] * feat[k];
                        }
                        let r = (pred - ys[si]) / robust_scale;
                        sample_w[si] = 1.0 / (1.0 + r * r);
                    }
                }
            }

            let base = m * D;
            self.weights[base..(base + D)].copy_from_slice(&w_sol);
        }
        self.ridge_fitted = true;
        self.snapshot_anchor();
    }

    pub fn adam_update(&mut self, grads: &[f64], lr: f64, max_grad_norm: f64) {
        let norm_sq: f64 = grads.iter().map(|g| g * g).sum();
        let scale = if norm_sq > max_grad_norm * max_grad_norm && max_grad_norm > 0.0 {
            max_grad_norm / norm_sq.sqrt()
        } else {
            1.0
        };
        self.adam_t += 1;
        let b1 = 0.9_f64;
        let b2 = 0.999_f64;
        let eps = 1e-8;
        let b1_corr = 1.0 - b1.powi(self.adam_t as i32);
        let b2_corr = 1.0 - b2.powi(self.adam_t as i32);

        for i in 0..self.weights.len() {
            let g = grads[i] * scale;
            self.adam_m[i] = b1 * self.adam_m[i] + (1.0 - b1) * g;
            self.adam_v[i] = b2 * self.adam_v[i] + (1.0 - b2) * g * g;
            let m_hat = self.adam_m[i] / b1_corr;
            let v_hat = self.adam_v[i] / b2_corr;
            self.weights[i] -= lr * m_hat / (v_hat.sqrt() + eps);
        }
        if (self.ridge_fitted || self.has_anchor)
            && self.trust_region.enabled
            && self.trust_region.max_radius > 0.0
        {
            let _ = self.project_trust_region();
        }
    }
}

/// Model A (Dory 2.0-upgraded):
/// Progress/budget conditioned (`LoopConditioner`) + per-channel adaptive-delta gated
/// Jacobian-transpose direct reflex IDM.
/// Fits `self.jac` strictly from black-box transitions and adapts `self.net` (gate logits)
/// and `self.conditioner` (FiLM + exit gate) online during task episodes.
#[derive(Clone, Debug)]
pub struct DirectChunkIdm {
    pub jac: BilinearJacobian,
    pub net: Mlp, // Per-channel adaptive gate network [PHI_DIM, h1, ACTION_DIM]
    pub conditioner: LoopConditioner,
    pub reflex_priority: [f64; SENSORY_DIFF_DIM],
    pub desired_reduction_beta: f64,
    pub max_world_step: f64,
    pub gate_cal_weight: f64,
}

impl DirectChunkIdm {
    pub fn new(rng: &mut SplitMix64) -> Self {
        Self::with_hidden(16, 16, rng)
    }

    pub fn with_hidden(h1: usize, _h2: usize, rng: &mut SplitMix64) -> Self {
        Self {
            jac: BilinearJacobian::zeros(),
            net: Mlp::new(&[PHI_DIM, h1, DIRECT_IDM_OUT_DIM], rng),
            conditioner: LoopConditioner::new(rng),
            reflex_priority: DEFAULT_DIRECT_REFLEX_PRIORITY,
            desired_reduction_beta: 0.34,
            max_world_step: 0.14,
            gate_cal_weight: 0.008,
        }
    }

    #[inline]
    pub fn param_count(&self) -> usize {
        self.jac.param_count() + self.net.param_count() + self.conditioner.param_count()
    }

    /// Schedule-aware desired reduction fraction: short urgent budgets pull slightly harder
    /// early on; late ticks tighten down for precision seam lock.
    #[inline]
    pub fn effective_reduction_beta(&self, schedule: LoopSchedule) -> f64 {
        let urgency = 1.0 + 0.25 * (1.0 - schedule.kappa());
        let phase_taper = 1.0 - 0.18 * schedule.tau();
        (self.desired_reduction_beta * urgency * phase_taper).clamp(0.18, 0.50)
    }

    /// Forward pass returning the gated direct Jacobian-transpose reflex step and 4-DOF gate.
    fn forward_with_cond(
        &self,
        phi_raw: &[f64; PHI_DIM],
        ctx: &[f64; CHUNK_CTX_DIM],
        z_t: &[f64; SENSORY_DIFF_DIM],
        dz_des: &[f64; SENSORY_DIFF_DIM],
        cond: &ConditioningVec,
    ) -> ([f64; ACTION_DIM], [f64; ACTION_DIM]) {
        let mut phi_mod = [0.0; PHI_DIM];
        for k in 0..PHI_DIM {
            phi_mod[k] = phi_raw[k] * cond.in_scale[k] + cond.in_shift[k];
        }
        let gate_logits = self.net.forward(&phi_mod);
        // Feed raw sensory basis to the calibrated local Jacobian so FiLM schedule
        // adaptation modulates only the action gate without warping learned slopes.
        let jac = self.jac.forward_active(phi_raw, ctx, z_t);

        // First-order Jacobian-transpose reflex: dx_raw = J_theta^T * dz_des
        let mut raw_dx = [0.0; ACTION_DIM];
        for m in 0..SENSORY_DIFF_DIM {
            let dzm = dz_des[m];
            if dzm.abs() < 1e-12 {
                continue;
            }
            let row = &jac[m * ACTION_DIM..(m + 1) * ACTION_DIM];
            for c in 0..ACTION_DIM {
                raw_dx[c] += row[c] * dzm;
            }
        }

        // Soft local norm guard preserves exact direction while scaling down huge multi-channel sums
        let norm = raw_dx.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm > 0.35 {
            let s = 0.35 / norm;
            for v in &mut raw_dx {
                *v *= s;
            }
        }

        let mut pred_dx = [0.0; ACTION_DIM];
        let mut beta_hat = [0.0; ACTION_DIM];
        for c in 0..ACTION_DIM {
            let b_chan = sigmoid(gate_logits[c] + CHAN_GATE_BIAS);
            let b = b_chan * cond.exit_gate[c];
            beta_hat[c] = b;
            pred_dx[c] = b * raw_dx[c];
        }
        (pred_dx, beta_hat)
    }

    pub fn transition_surprise(&self, tr: &ChunkTransition) -> f64 {
        let phi = encode_sensory_basis(&tr.ctx, &tr.z_t);
        let jac = self.jac.forward_active(&phi, &tr.ctx, &tr.z_t);
        let pred = BilinearJacobian::apply(&jac, &tr.delta_x_local);
        let sq: f64 = pred
            .iter()
            .zip(&tr.delta_z)
            .map(|(p, t)| (p - t) * (p - t))
            .sum();
        sq.sqrt() + 0.05
    }

    /// Evaluates `LoopConditioner` ONCE for `schedule`, then proposes gated steps for all chunks.
    pub fn propose_chunk_steps_conditioned(
        &self,
        rig: &RigState,
        report: &BlackBoxReport,
        schedule: LoopSchedule,
    ) -> Vec<ProposedChunkStep> {
        let n = rig.chunks.len();
        let cond = self.conditioner.eval(schedule);
        let red_beta = self.effective_reduction_beta(schedule);
        let tendon = compute_tendon_reach_world(rig, report);
        let mut steps = Vec::with_capacity(n);

        for i in 0..n {
            let chunk = &rig.chunks[i];
            let frame = ChunkFrame::from_chunk(chunk);
            let ctx = encode_chunk_context_with_diff(rig, i, frame, Some(&report.chunk_diffs[i]));
            let mut diff_i = report.chunk_diffs[i];
            if i > 0 && diff_i.reach_delta.norm_sq() < 1e-6 {
                diff_i.reach_delta = tendon[i];
            }
            let z_t =
                encode_sensory_diff_local(&diff_i, frame, chunk.target_len, rig.total_target_len);
            let phi = encode_sensory_basis(&ctx, &z_t);
            let mut dz_des = [0.0; SENSORY_DIFF_DIM];
            for m in 0..SENSORY_DIFF_DIM {
                dz_des[m] = (-red_beta * self.reflex_priority[m] * z_t[m]).clamp(-3.0, 3.0);
            }
            let (mut action_local, gate_local) =
                self.forward_with_cond(&phi, &ctx, &z_t, &dz_des, &cond);
            if i == 0 {
                action_local[0] = 0.0;
                action_local[1] = 0.0;
            }
            let (mut da, db) =
                decode_action_world(action_local, frame, chunk.target_len, self.max_world_step);
            if i == 0 {
                da = Vec2::zero();
            }
            steps.push(ProposedChunkStep {
                delta_a: da,
                delta_b: db,
                gate_local,
            });
        }
        steps
    }

    /// Sparse self-speculative proposal: evaluates `LoopConditioner` once, then runs
    /// ONLY on chunks where `active_mask[i] == true`.
    pub fn propose_chunk_steps_masked(
        &self,
        rig: &RigState,
        report: &BlackBoxReport,
        schedule: LoopSchedule,
        active_mask: &[bool],
    ) -> (Vec<ProposedChunkStep>, usize) {
        let n = rig.chunks.len();
        assert_eq!(active_mask.len(), n);

        let mut steps = vec![
            ProposedChunkStep {
                delta_a: Vec2::zero(),
                delta_b: Vec2::zero(),
                gate_local: [0.0; ACTION_DIM],
            };
            n
        ];

        if !active_mask.iter().any(|&active| active) {
            return (steps, 0);
        }

        let cond = self.conditioner.eval(schedule);
        let red_beta = self.effective_reduction_beta(schedule);
        let tendon = compute_tendon_reach_world(rig, report);
        let mut evals = 0usize;

        for i in 0..n {
            if !active_mask[i] {
                continue;
            }
            let chunk = &rig.chunks[i];
            let frame = ChunkFrame::from_chunk(chunk);
            let ctx = encode_chunk_context_with_diff(rig, i, frame, Some(&report.chunk_diffs[i]));
            let mut diff_i = report.chunk_diffs[i];
            if i > 0 && diff_i.reach_delta.norm_sq() < 1e-6 {
                diff_i.reach_delta = tendon[i];
            }
            let z_t =
                encode_sensory_diff_local(&diff_i, frame, chunk.target_len, rig.total_target_len);
            let phi = encode_sensory_basis(&ctx, &z_t);
            let mut dz_des = [0.0; SENSORY_DIFF_DIM];
            for m in 0..SENSORY_DIFF_DIM {
                dz_des[m] = (-red_beta * self.reflex_priority[m] * z_t[m]).clamp(-3.0, 3.0);
            }
            let (mut action_local, gate_local) =
                self.forward_with_cond(&phi, &ctx, &z_t, &dz_des, &cond);
            if i == 0 {
                action_local[0] = 0.0;
                action_local[1] = 0.0;
            }
            let (mut da, db) =
                decode_action_world(action_local, frame, chunk.target_len, self.max_world_step);
            if i == 0 {
                da = Vec2::zero();
            }
            steps[i] = ProposedChunkStep {
                delta_a: da,
                delta_b: db,
                gate_local,
            };
            evals += 1;
        }

        (steps, evals)
    }

    pub fn propose_chunk_steps(
        &self,
        rig: &RigState,
        report: &BlackBoxReport,
    ) -> Vec<(Vec2, Vec2)> {
        self.propose_chunk_steps_conditioned(rig, report, LoopSchedule::default())
            .into_iter()
            .map(|s| (s.delta_a, s.delta_b))
            .collect()
    }

    /// Exact loss and gradients across `self.net` (gate MLP) and `self.conditioner` (FiLM + exit gate)
    /// for one transition, measuring how accurately `beta_hat * J_theta(phi_mod) * dx` predicts `delta_z`.
    pub fn sample_loss_and_grads(
        &self,
        tr: &ChunkTransition,
        g_net_acc: &mut [f64],
        g_cond_acc: &mut [f64],
        scale: f64,
    ) -> (f64, f64) {
        let phi_raw = encode_sensory_basis(&tr.ctx, &tr.z_t);
        let emb = LoopSchedule::from_tau_kappa(tr.tau, tr.kappa);
        let (cond_out, cond_cache) = self.conditioner.net.forward_with_cache(&emb);

        let mut phi_mod = [0.0; PHI_DIM];
        for k in 0..PHI_DIM {
            phi_mod[k] = phi_raw[k] * (1.0 + cond_out[k]) + cond_out[PHI_DIM + k];
        }
        let (gate_out, gate_cache) = self.net.forward_with_cache(&phi_mod);
        let jac = self.jac.forward_raw(&phi_raw);

        let mut beta = [0.0; ACTION_DIM];
        let mut b_chan = [0.0; ACTION_DIM];
        let mut b_exit = [0.0; ACTION_DIM];
        let mut dx_eff = [0.0; ACTION_DIM];
        for c in 0..ACTION_DIM {
            b_chan[c] = sigmoid(gate_out[c] + CHAN_GATE_BIAS);
            b_exit[c] = sigmoid(cond_out[PHI_DIM * 2 + c] + EXIT_GATE_BIAS);
            beta[c] = b_chan[c] * b_exit[c];
            dx_eff[c] = beta[c] * tr.delta_x_local[c];
        }

        let pred_dz = BilinearJacobian::apply(&jac, &dx_eff);
        let inv_m = 1.0 / (SENSORY_DIFF_DIM as f64);
        let w_scale = inv_m * scale;

        let mut sq_sum = 0.0;
        let mut d_dx_eff = [0.0; ACTION_DIM];

        for m in 0..SENSORY_DIFF_DIM {
            let err = pred_dz[m] - tr.delta_z[m];
            sq_sum += err * err;
            let g_m = err * w_scale;
            let row_off = m * ACTION_DIM;
            for c in 0..ACTION_DIM {
                d_dx_eff[c] += g_m * jac[row_off + c];
            }
        }

        let mut d_gate_out = [0.0; DIRECT_IDM_OUT_DIM];
        let mut d_cond_out = [0.0; COND_OUT_DIM];
        let mut cal_loss = 0.0;
        let inv_a = 1.0 / (ACTION_DIM as f64);

        for c in 0..ACTION_DIM {
            let mut d_beta = d_dx_eff[c] * tr.delta_x_local[c];
            let mask_c = tr.gate_damp_mask[c];
            if mask_c > 0.0 && self.gate_cal_weight > 0.0 {
                let cal_err = beta[c] - REJECT_GATE_TARGET;
                cal_loss += 0.5 * self.gate_cal_weight * mask_c * cal_err * cal_err * inv_a * scale;
                d_beta += self.gate_cal_weight * mask_c * cal_err * inv_a * scale;
            }
            d_gate_out[c] = d_beta * b_exit[c] * b_chan[c] * (1.0 - b_chan[c]);
            d_cond_out[PHI_DIM * 2 + c] = d_beta * b_chan[c] * b_exit[c] * (1.0 - b_exit[c]);
        }

        let d_phi_from_gate =
            self.net
                .backward_with_input_grad(&gate_cache, &d_gate_out, g_net_acc);

        for k in 0..PHI_DIM {
            let d_tot = d_phi_from_gate[k];
            d_cond_out[k] = d_tot * phi_raw[k];
            d_cond_out[PHI_DIM + k] = d_tot;
        }
        self.conditioner
            .net
            .backward(&cond_cache, &d_cond_out, g_cond_acc);

        let loss = 0.5 * sq_sum * w_scale + cal_loss;
        let surprise = sq_sum.sqrt() + 0.05;
        (loss, surprise)
    }

    pub fn train_batch(
        &mut self,
        batch: &[&ChunkTransition],
        lr: f64,
        max_grad_norm: f64,
    ) -> (f64, Vec<f64>) {
        if batch.is_empty() {
            return (0.0, Vec::new());
        }
        let inv_b = 1.0 / (batch.len() as f64);
        let inv_d = 1.0 / (SENSORY_DIFF_DIM as f64);

        // 1. Update local bilinear Jacobian on interior active sensory channels.
        let mut g_jac = vec![0.0; BILINEAR_PARAM_COUNT];
        let mut g_net = vec![0.0; self.net.param_count()];
        let mut g_cond = vec![0.0; self.conditioner.param_count()];
        let mut total_loss = 0.0;
        let mut surprises = Vec::with_capacity(batch.len());

        for &tr in batch {
            let phi = encode_sensory_basis(&tr.ctx, &tr.z_t);
            let jac = self.jac.forward_active(&phi, &tr.ctx, &tr.z_t);
            let pred = BilinearJacobian::apply(&jac, &tr.delta_x_local);
            let mut sq_sum = 0.0;
            for m in 0..SENSORY_DIFF_DIM {
                if !channel_active_for_fit(m, &tr.ctx, &tr.z_t, &tr.delta_z) {
                    continue;
                }
                if !tr.is_isolated && self.jac.ridge_fitted {
                    continue; // Protect exact unconfounded Jacobian from post-PBD mix
                }
                let err = pred[m] - tr.delta_z[m];
                sq_sum += err * err;
                let g_m = err * inv_d * inv_b;
                total_loss += 0.5 * err * err * inv_d * inv_b;
                let base = m * PHI_DIM * ACTION_DIM;
                for (p, &ph) in phi.iter().enumerate() {
                    if !channel_phi_active(m, p) || ph.abs() < 1e-12 {
                        continue;
                    }
                    let w_off = base + p * ACTION_DIM;
                    for c in 0..ACTION_DIM {
                        g_jac[w_off + c] += g_m * ph * tr.delta_x_local[c];
                    }
                }
            }
            surprises.push(sq_sum.sqrt() + 0.05);

            // Only update gate/conditioner on real online trajectories after initial ridge fit
            if self.jac.ridge_fitted && !tr.is_isolated {
                let _ = self.sample_loss_and_grads(tr, &mut g_net, &mut g_cond, inv_b);
            }
        }

        let jac_lr = if self.jac.ridge_fitted { lr * 0.05 } else { lr };
        self.jac.adam_update(&g_jac, jac_lr, max_grad_norm);
        if self.jac.ridge_fitted {
            self.net.adam_update(&g_net, lr * 0.05, max_grad_norm);
            self.conditioner
                .net
                .adam_update(&g_cond, lr * 0.05, max_grad_norm);
        }
        (total_loss, surprises)
    }
}

/// Default quadratic Levenberg-Marquardt damping multiplier under sustained rejections.
/// Kept at 0.0 by default to preserve the calibrated `--sealed-eval` trajectory (98.78+);
/// callers may enable adaptive damping via [`ChunkWorldSurrogate::lm_gamma`].
pub const DEFAULT_LM_GAMMA: f64 = 0.0;
/// Default EMA decay rate tracking recent step-rejection frequency per episode.
pub const DEFAULT_LM_EMA_ALPHA: f64 = 0.25;
/// Healthy rejection-rate hysteresis band below which LM damping stays at baseline `trust_reg`.
pub const DEFAULT_LM_DEADZONE: f64 = 0.70;

/// Model B: Pure black-box bilinear-Jacobian forward world surrogate.
/// Fits `self.jac` strictly from `BlackBoxVerifier` transitions (ridge + online Adam) and
/// plans chunk corrections via exact 4x4 damped Gauss-Newton on `self.jac` (zero analytical physics).
#[derive(Clone, Debug)]
pub struct ChunkWorldSurrogate {
    pub jac: BilinearJacobian,
    pub channel_weights: [f64; SENSORY_DIFF_DIM],
    pub inner_steps: usize,
    pub inner_lr: f64,
    pub trust_reg: f64,
    pub lm_gamma: f64,
    pub lm_ema_alpha: f64,
    pub lm_deadzone: f64,
    pub max_local_norm: f64,
    pub max_world_step: f64,
}

impl ChunkWorldSurrogate {
    pub fn new(_rng: &mut SplitMix64) -> Self {
        Self {
            jac: BilinearJacobian::zeros(),
            channel_weights: DEFAULT_SURROGATE_WEIGHTS,
            inner_steps: 6,
            inner_lr: 0.045,
            trust_reg: 0.70,
            lm_gamma: DEFAULT_LM_GAMMA,
            lm_ema_alpha: DEFAULT_LM_EMA_ALPHA,
            lm_deadzone: DEFAULT_LM_DEADZONE,
            max_local_norm: 0.24,
            max_world_step: 0.14,
        }
    }

    pub fn with_hidden(_h1: usize, _h2: usize, rng: &mut SplitMix64) -> Self {
        Self {
            jac: BilinearJacobian::new_random(0.15, rng),
            channel_weights: DEFAULT_SURROGATE_WEIGHTS,
            inner_steps: 6,
            inner_lr: 0.045,
            trust_reg: 0.70,
            lm_gamma: DEFAULT_LM_GAMMA,
            lm_ema_alpha: DEFAULT_LM_EMA_ALPHA,
            lm_deadzone: DEFAULT_LM_DEADZONE,
            max_local_norm: 0.24,
            max_world_step: 0.14,
        }
    }

    /// Adaptive Levenberg-Marquardt damping `lambda_0 * (1 + gamma * excess^2)`.
    /// Keeps baseline `self.trust_reg` inside the healthy hysteresis band (`reject_ema <= lm_deadzone`)
    /// and smoothly inflates into damped gradient descent under sustained rejection bursts.
    #[must_use]
    #[inline]
    pub fn effective_trust_reg(&self, reject_ema: f64) -> f64 {
        let e = reject_ema.clamp(0.0, 1.0);
        let dz = self.lm_deadzone.clamp(0.0, 0.99);
        let excess = ((e - dz) / (1.0 - dz)).clamp(0.0, 1.0);
        self.trust_reg * (1.0 + self.lm_gamma.max(0.0) * excess * excess)
    }

    /// Update the per-episode rejection EMA with `reject_signal` in `[0.0, 1.0]`
    /// (`0.0` = accepted step, `1.0` = rejected step).
    #[must_use]
    #[inline]
    pub fn update_reject_ema(&self, reject_ema: f64, reject_signal: f64) -> f64 {
        let a = self.lm_ema_alpha.clamp(0.0, 1.0);
        let prev = reject_ema.clamp(0.0, 1.0);
        let target = reject_signal.clamp(0.0, 1.0);
        ((1.0 - a) * prev + a * target).clamp(0.0, 1.0)
    }

    #[inline]
    pub fn param_count(&self) -> usize {
        self.jac.param_count()
    }

    pub fn transition_surprise(&self, tr: &ChunkTransition) -> f64 {
        let phi = encode_sensory_basis(&tr.ctx, &tr.z_t);
        let jac = self.jac.forward_active(&phi, &tr.ctx, &tr.z_t);
        let pred = BilinearJacobian::apply(&jac, &tr.delta_x_local);
        let sq: f64 = pred
            .iter()
            .zip(&tr.delta_z)
            .map(|(p, t)| (p - t) * (p - t))
            .sum();
        sq.sqrt() + 0.05
    }

    /// Evaluate mental energy `J(dx) = 0.5 * sum w_m * (z_t[m] + (J_theta * dx)[m])^2 + 0.5 * reg * ||dx||^2`
    /// and its exact gradient `dJ/d(dx)` strictly from the learned Jacobian matrix `jac`.
    pub fn mental_energy_and_grad_from_jac(
        &self,
        z_t: &[f64; SENSORY_DIFF_DIM],
        jac: &[f64; SURROGATE_JAC_DIM],
        dx: &[f64; ACTION_DIM],
    ) -> (f64, [f64; ACTION_DIM]) {
        let dz = BilinearJacobian::apply(jac, dx);
        let mut energy = 0.0;
        let mut grad_dx = [0.0; ACTION_DIM];

        for m in 0..SENSORY_DIFF_DIM {
            let wm = self.channel_weights[m];
            if wm <= 0.0 {
                continue;
            }
            let z_hat = z_t[m] + dz[m];
            energy += 0.5 * wm * z_hat * z_hat;
            let coeff = wm * z_hat;
            let row = &jac[m * ACTION_DIM..(m + 1) * ACTION_DIM];
            for c in 0..ACTION_DIM {
                grad_dx[c] += coeff * row[c];
            }
        }
        for c in 0..ACTION_DIM {
            energy += 0.5 * self.trust_reg * dx[c] * dx[c];
            grad_dx[c] += self.trust_reg * dx[c];
        }
        (energy, grad_dx)
    }

    /// Public convenience wrapper evaluating `J_theta(ctx, z_t)` and returning `(energy, grad_dx)`.
    pub fn mental_energy_and_grad(
        &self,
        ctx: &[f64; CHUNK_CTX_DIM],
        z_t: &[f64; SENSORY_DIFF_DIM],
        _f_zero: &[f64],
        dx: &[f64; ACTION_DIM],
    ) -> (f64, [f64; ACTION_DIM]) {
        let phi = encode_sensory_basis(ctx, z_t);
        let jac = self.jac.forward_active(&phi, ctx, z_t);
        self.mental_energy_and_grad_from_jac(z_t, &jac, dx)
    }

    /// Solve the 4x4 damped Gauss-Newton normal equations with baseline `self.trust_reg`
    /// and step-norm-preserving shrinkage under elevated `trust_reg` so high-weight channels
    /// (`closure_vec`, `collision_pen`) do not distort seam/length step directions.
    fn solve_damped_gn(
        &self,
        z_t: &[f64; SENSORY_DIFF_DIM],
        jac: &[f64; SURROGATE_JAC_DIM],
        pin_proximal: bool,
        trust_reg: f64,
    ) -> [f64; ACTION_DIM] {
        let base_reg = self.trust_reg;
        let adaptive_extra = if base_reg > 1e-12 {
            (trust_reg / base_reg - 1.0).max(0.0)
        } else {
            0.0
        };
        let mut a = [[0.0_f64; ACTION_DIM]; ACTION_DIM];
        let mut b = [0.0_f64; ACTION_DIM];
        for (r, row) in a.iter_mut().enumerate() {
            row[r] = base_reg;
        }
        for m in 0..SENSORY_DIFF_DIM {
            let wm = self.channel_weights[m];
            if wm <= 0.0 {
                continue;
            }
            let row = &jac[m * ACTION_DIM..(m + 1) * ACTION_DIM];
            let zm = z_t[m];
            for r in 0..ACTION_DIM {
                if pin_proximal && r < 2 {
                    continue;
                }
                let wr = wm * row[r];
                b[r] -= wr * zm;
                for c in 0..ACTION_DIM {
                    if pin_proximal && c < 2 {
                        continue;
                    }
                    a[r][c] += wr * row[c];
                }
            }
        }
        if pin_proximal {
            a[0][0] = 1.0;
            a[1][1] = 1.0;
            b[0] = 0.0;
            b[1] = 0.0;
        }

        let mut aug = [[0.0_f64; ACTION_DIM + 1]; ACTION_DIM];
        for r in 0..ACTION_DIM {
            aug[r][..ACTION_DIM].copy_from_slice(&a[r]);
            aug[r][ACTION_DIM] = b[r];
        }
        for col in 0..ACTION_DIM {
            let mut piv = col;
            let mut best = aug[col][col].abs();
            for (r, row) in aug.iter().enumerate().skip(col + 1) {
                let v = row[col].abs();
                if v > best {
                    best = v;
                    piv = r;
                }
            }
            if best < 1e-12 {
                continue;
            }
            aug.swap(col, piv);
            let diag = aug[col][col];
            for val in aug[col].iter_mut().take(ACTION_DIM + 1).skip(col) {
                *val /= diag;
            }
            for r in 0..ACTION_DIM {
                if r == col {
                    continue;
                }
                let f = aug[r][col];
                for k in col..=ACTION_DIM {
                    aug[r][k] -= f * aug[col][k];
                }
            }
        }

        let mut dx = [0.0; ACTION_DIM];
        for r in 0..ACTION_DIM {
            dx[r] = if aug[r][ACTION_DIM].is_finite() {
                aug[r][ACTION_DIM]
            } else {
                0.0
            };
        }
        if pin_proximal {
            dx[0] = 0.0;
            dx[1] = 0.0;
        }
        let norm = dx.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm > self.max_local_norm && self.max_local_norm > 0.0 {
            let s = self.max_local_norm / norm;
            for v in &mut dx {
                *v *= s;
            }
        }
        if adaptive_extra > 0.0 {
            let damp = 1.0 / (1.0 + adaptive_extra);
            for v in &mut dx {
                *v *= damp;
            }
        }
        dx
    }

    fn optimize_chunk_action(
        &self,
        ctx: &[f64; CHUNK_CTX_DIM],
        z_t: &[f64; SENSORY_DIFF_DIM],
        pin_proximal: bool,
        trust_reg: f64,
    ) -> [f64; ACTION_DIM] {
        let phi = encode_sensory_basis(ctx, z_t);
        let jac = self.jac.forward_active(&phi, ctx, z_t);
        self.solve_damped_gn(z_t, &jac, pin_proximal, trust_reg)
    }

    pub fn propose_chunk_steps(
        &self,
        rig: &RigState,
        report: &BlackBoxReport,
    ) -> Vec<(Vec2, Vec2)> {
        let n = rig.chunks.len();
        let tendon = compute_tendon_reach_world(rig, report);
        let mut steps = Vec::with_capacity(n);

        for i in 0..n {
            let chunk = &rig.chunks[i];
            let frame = ChunkFrame::from_chunk(chunk);
            let ctx = encode_chunk_context_with_diff(rig, i, frame, Some(&report.chunk_diffs[i]));
            let mut diff_i = report.chunk_diffs[i];
            if i > 0 && diff_i.reach_delta.norm_sq() < 1e-6 {
                diff_i.reach_delta = tendon[i];
            }
            let z_t =
                encode_sensory_diff_local(&diff_i, frame, chunk.target_len, rig.total_target_len);
            let dx_local = self.optimize_chunk_action(&ctx, &z_t, i == 0, self.trust_reg);
            let (mut da, db) =
                decode_action_world(dx_local, frame, chunk.target_len, self.max_world_step);
            if i == 0 {
                da = Vec2::zero();
            }
            steps.push((da, db));
        }
        steps
    }

    /// Sparse self-speculative surrogate planning: skips inner Jacobian solves on settled chunks.
    pub fn propose_chunk_steps_masked(
        &self,
        rig: &RigState,
        report: &BlackBoxReport,
        active_mask: &[bool],
    ) -> (Vec<ProposedChunkStep>, usize) {
        self.propose_chunk_steps_masked_with_damping(rig, report, active_mask, 0.0)
    }

    /// Sparse self-speculative surrogate planning with adaptive Levenberg-Marquardt damping
    /// driven by the current episode's `reject_ema`.
    pub fn propose_chunk_steps_masked_with_damping(
        &self,
        rig: &RigState,
        report: &BlackBoxReport,
        active_mask: &[bool],
        reject_ema: f64,
    ) -> (Vec<ProposedChunkStep>, usize) {
        let n = rig.chunks.len();
        assert_eq!(active_mask.len(), n);

        let mut steps = vec![
            ProposedChunkStep {
                delta_a: Vec2::zero(),
                delta_b: Vec2::zero(),
                gate_local: [0.0; ACTION_DIM],
            };
            n
        ];
        let tendon = compute_tendon_reach_world(rig, report);
        let eff_reg = self.effective_trust_reg(reject_ema);
        let mut evals = 0usize;

        for i in 0..n {
            if !active_mask[i] {
                continue;
            }
            let chunk = &rig.chunks[i];
            let frame = ChunkFrame::from_chunk(chunk);
            let ctx = encode_chunk_context_with_diff(rig, i, frame, Some(&report.chunk_diffs[i]));
            let mut diff_i = report.chunk_diffs[i];
            if i > 0 && diff_i.reach_delta.norm_sq() < 1e-6 {
                diff_i.reach_delta = tendon[i];
            }
            let z_t =
                encode_sensory_diff_local(&diff_i, frame, chunk.target_len, rig.total_target_len);
            let dx_local = self.optimize_chunk_action(&ctx, &z_t, i == 0, eff_reg);
            let (mut da, db) =
                decode_action_world(dx_local, frame, chunk.target_len, self.max_world_step);
            if i == 0 {
                da = Vec2::zero();
            }
            steps[i] = ProposedChunkStep {
                delta_a: da,
                delta_b: db,
                gate_local: [1.0; ACTION_DIM],
            };
            evals += 1;
        }

        (steps, evals)
    }

    pub fn train_batch(
        &mut self,
        batch: &[&ChunkTransition],
        lr: f64,
        max_grad_norm: f64,
    ) -> (f64, Vec<f64>) {
        if batch.is_empty() {
            return (0.0, Vec::new());
        }
        let inv_b = 1.0 / (batch.len() as f64);
        let inv_d = 1.0 / (SENSORY_DIFF_DIM as f64);
        let mut grad_acc = vec![0.0; BILINEAR_PARAM_COUNT];
        let mut total_loss = 0.0;
        let mut surprises = Vec::with_capacity(batch.len());

        for &tr in batch {
            let phi = encode_sensory_basis(&tr.ctx, &tr.z_t);
            let jac = self.jac.forward_active(&phi, &tr.ctx, &tr.z_t);
            let pred = BilinearJacobian::apply(&jac, &tr.delta_x_local);
            let mut sq_sum = 0.0;
            for m in 0..SENSORY_DIFF_DIM {
                if !channel_active_for_fit(m, &tr.ctx, &tr.z_t, &tr.delta_z) {
                    continue;
                }
                if !tr.is_isolated && self.jac.ridge_fitted {
                    continue;
                }
                let err = pred[m] - tr.delta_z[m];
                sq_sum += err * err;
                let g_m = err * inv_d * inv_b;
                total_loss += 0.5 * err * err * inv_d * inv_b;
                let base = m * PHI_DIM * ACTION_DIM;
                for (p, &ph) in phi.iter().enumerate() {
                    if !channel_phi_active(m, p) || ph.abs() < 1e-12 {
                        continue;
                    }
                    let w_off = base + p * ACTION_DIM;
                    for c in 0..ACTION_DIM {
                        grad_acc[w_off + c] += g_m * ph * tr.delta_x_local[c];
                    }
                }
            }
            surprises.push(sq_sum.sqrt() + 0.05);
        }

        let eff_lr = if self.jac.ridge_fitted { lr * 0.05 } else { lr };
        self.jac.adam_update(&grad_acc, eff_lr, max_grad_norm);
        (total_loss, surprises)
    }
}

/// Unified wrapper allowing `solver.rs` and `bench.rs` to swap Model A and Model B cleanly.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum LearnedIdm {
    Direct(DirectChunkIdm),
    Surrogate(ChunkWorldSurrogate),
}

impl LearnedIdm {
    pub fn param_count(&self) -> usize {
        match self {
            Self::Direct(m) => m.param_count(),
            Self::Surrogate(m) => m.param_count(),
        }
    }

    pub fn propose_chunk_steps(
        &self,
        rig: &RigState,
        report: &BlackBoxReport,
    ) -> Vec<(Vec2, Vec2)> {
        match self {
            Self::Direct(m) => m.propose_chunk_steps(rig, report),
            Self::Surrogate(m) => m.propose_chunk_steps(rig, report),
        }
    }

    pub fn propose_chunk_steps_conditioned(
        &self,
        rig: &RigState,
        report: &BlackBoxReport,
        schedule: LoopSchedule,
    ) -> Vec<ProposedChunkStep> {
        match self {
            Self::Direct(m) => m.propose_chunk_steps_conditioned(rig, report, schedule),
            Self::Surrogate(m) => m
                .propose_chunk_steps(rig, report)
                .into_iter()
                .map(|(da, db)| ProposedChunkStep {
                    delta_a: da,
                    delta_b: db,
                    gate_local: [1.0; ACTION_DIM],
                })
                .collect(),
        }
    }

    pub fn propose_chunk_steps_masked(
        &self,
        rig: &RigState,
        report: &BlackBoxReport,
        schedule: LoopSchedule,
        active_mask: &[bool],
    ) -> (Vec<ProposedChunkStep>, usize) {
        self.propose_chunk_steps_masked_with_damping(rig, report, schedule, active_mask, 0.0)
    }

    pub fn propose_chunk_steps_masked_with_damping(
        &self,
        rig: &RigState,
        report: &BlackBoxReport,
        schedule: LoopSchedule,
        active_mask: &[bool],
        reject_ema: f64,
    ) -> (Vec<ProposedChunkStep>, usize) {
        match self {
            Self::Direct(m) => m.propose_chunk_steps_masked(rig, report, schedule, active_mask),
            Self::Surrogate(m) => {
                m.propose_chunk_steps_masked_with_damping(rig, report, active_mask, reject_ema)
            }
        }
    }

    /// Update per-episode rejection EMA for adaptive Levenberg-Marquardt damping.
    #[must_use]
    #[inline]
    pub fn update_reject_ema(&self, reject_ema: f64, reject_signal: f64) -> f64 {
        match self {
            Self::Direct(_) => 0.0,
            Self::Surrogate(m) => m.update_reject_ema(reject_ema, reject_signal),
        }
    }

    /// Effective LM damping for the surrogate solver, or `None` for the direct reflex IDM.
    #[must_use]
    #[inline]
    pub fn effective_trust_reg(&self, reject_ema: f64) -> Option<f64> {
        match self {
            Self::Direct(_) => None,
            Self::Surrogate(m) => Some(m.effective_trust_reg(reject_ema)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_step_scheduled_into_buffer(
        &self,
        rig_before: &RigState,
        report_before: &BlackBoxReport,
        rig_after: &RigState,
        report_after: &BlackBoxReport,
        schedule: LoopSchedule,
        step_rejected: bool,
        buffer: &mut TransitionBuffer,
        rng: &mut SplitMix64,
    ) {
        let transitions = ChunkTransition::record_rig_step_scheduled(
            rig_before,
            report_before,
            rig_after,
            report_after,
            schedule,
            step_rejected,
        );
        for mut tr in transitions {
            let act_norm_sq: f64 = tr.delta_x_local.iter().map(|v| v * v).sum();
            if act_norm_sq < 1e-10 {
                continue;
            }
            tr.priority = self.transition_surprise(&tr);
            buffer.push(tr, rng);
        }
    }

    pub fn transition_surprise(&self, tr: &ChunkTransition) -> f64 {
        match self {
            Self::Direct(m) => m.transition_surprise(tr),
            Self::Surrogate(m) => m.transition_surprise(tr),
        }
    }

    /// Push all active chunk transitions from a step with live surprise-weighted priority.
    pub fn record_step_into_buffer(
        &self,
        rig_before: &RigState,
        report_before: &BlackBoxReport,
        rig_after: &RigState,
        report_after: &BlackBoxReport,
        buffer: &mut TransitionBuffer,
        rng: &mut SplitMix64,
    ) {
        let transitions =
            ChunkTransition::record_rig_step(rig_before, report_before, rig_after, report_after);
        for mut tr in transitions {
            let act_norm_sq: f64 = tr.delta_x_local.iter().map(|v| v * v).sum();
            if act_norm_sq < 1e-10 {
                continue;
            }
            tr.priority = self.transition_surprise(&tr);
            buffer.push(tr, rng);
        }
    }

    /// Fit initial bilinear Jacobian via pure black-box ridge regression on isolated Phase-0
    /// babbling transitions (once), then run `grad_steps` surprise-prioritized Adam updates.
    pub fn train_from_buffer(
        &mut self,
        buffer: &mut TransitionBuffer,
        batch_size: usize,
        grad_steps: usize,
        lr: f64,
        max_grad_norm: f64,
        rng: &mut SplitMix64,
    ) -> f64 {
        if buffer.is_empty() {
            return 0.0;
        }
        // One-time pure black-box ridge initialization from isolated motor-babbling basis
        let has_isolated = buffer.entries.iter().filter(|t| t.is_isolated).count() >= 200;
        if has_isolated {
            match self {
                Self::Direct(m) if !m.jac.ridge_fitted => {
                    m.jac.fit_ridge(&buffer.entries, 1e-3);
                    for i in 0..buffer.entries.len() {
                        let p = m.transition_surprise(&buffer.entries[i]);
                        buffer.update_priority(i, p);
                    }
                    return 0.0;
                }
                Self::Surrogate(m) if !m.jac.ridge_fitted => {
                    m.jac.fit_ridge(&buffer.entries, 1e-3);
                    for i in 0..buffer.entries.len() {
                        let p = m.transition_surprise(&buffer.entries[i]);
                        buffer.update_priority(i, p);
                    }
                    return 0.0;
                }
                _ => {}
            }
        }

        let b = batch_size.min(buffer.len()).max(1);
        let mut last_loss = 0.0;

        for _ in 0..grad_steps {
            let idxs = buffer.sample_indices(b, rng);
            let (loss, fresh_surprises) = {
                let batch: Vec<&ChunkTransition> =
                    idxs.iter().map(|&i| &buffer.entries[i]).collect();
                match self {
                    Self::Direct(m) => m.train_batch(&batch, lr, max_grad_norm),
                    Self::Surrogate(m) => m.train_batch(&batch, lr, max_grad_norm),
                }
            };
            last_loss = loss;
            for (idx, prio) in idxs.into_iter().zip(fresh_surprises) {
                buffer.update_priority(idx, prio);
            }
        }
        last_loss
    }
}

// ============================================================================
// Phase 0: Self-Supervised Motor Babbling (Bipartite Tree Coloring + Correlated)
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct BabbleConfig {
    pub total_ticks: usize,
    pub reset_every: usize,
    pub poke_std_frac: f64, // Local poke std dev as fraction of chunk target_len
    pub init_jitter_frac: f64,
    pub zero_anchor_prob: f64,
}

impl Default for BabbleConfig {
    fn default() -> Self {
        Self {
            total_ticks: 1200,
            reset_every: 10,
            poke_std_frac: 0.045,
            init_jitter_frac: 0.24,
            zero_anchor_prob: 0.04,
        }
    }
}

/// Perturb a rig into diverse starting states (random bends + seam slips) so babbling
/// covers kinematics, torque limits, CoM offsets, and cross-finger collisions.
fn randomize_babble_rig(base_rig: &RigState, jitter_frac: f64, rng: &mut SplitMix64) -> RigState {
    let mut rig = base_rig.clone();
    let n = rig.chunks.len();

    let mut distal_shift = vec![Vec2::zero(); n];
    for &i in &rig.topo_order {
        let p_shift = rig.parent_chunk[i].map_or(Vec2::zero(), |p| distal_shift[p]);
        let step = rig.chunks[i].target_len * jitter_frac;
        distal_shift[i] = p_shift + rng.gaussian_vec2(step);
    }

    let add_seam_slip = rng.next_f64() < 0.70;
    for i in 0..n {
        let sa = rig.parent_chunk[i].map_or(Vec2::zero(), |p| distal_shift[p]);
        let sb = distal_shift[i];
        let slip_scale = if add_seam_slip {
            rig.chunks[i].target_len * jitter_frac * 0.40
        } else {
            0.0
        };
        rig.chunks[i].anchor_a += sa + rng.gaussian_vec2(slip_scale);
        rig.chunks[i].anchor_b += sb + rng.gaussian_vec2(slip_scale);
        rig.chunks[i].mom_a = Vec2::zero();
        rig.chunks[i].mom_b = Vec2::zero();
    }
    rig.chunks[0].anchor_a = rig.scaffold.root_pin;
    rig
}

/// Run Phase 0 self-supervised motor babbling using strictly `BlackBoxVerifier`.
/// Uses bipartite depth-parity poking (85%) so adjacent chunks do not confound each other's
/// joint-seam causality, mixed with correlated branch pokes (15%) for global physics.
pub fn run_motor_babbling<F>(
    base_rig: &RigState,
    verifier: &mut BlackBoxVerifier,
    mut sample_dummy_task: F,
    cfg: &BabbleConfig,
    buffer: &mut TransitionBuffer,
    rng: &mut SplitMix64,
) where
    F: FnMut(&RigState, &mut SplitMix64) -> TaskSpec,
{
    let n = base_rig.chunks.len();
    let mut rig = randomize_babble_rig(base_rig, cfg.init_jitter_frac, rng);
    let mut task = sample_dummy_task(base_rig, rng);
    let mut report = verifier.evaluate(&rig, &task);

    for tick in 0..cfg.total_ticks {
        if tick > 0 && tick % cfg.reset_every == 0 {
            rig = randomize_babble_rig(base_rig, cfg.init_jitter_frac, rng);
            task = sample_dummy_task(base_rig, rng);
            report = verifier.evaluate(&rig, &task);
        }

        let rig_before = rig.clone();
        let mode_roll = rng.next_f64();

        const BABBLE_BUDGETS: [usize; 4] = [20, 40, 80, 120];
        let rng_budget = BABBLE_BUDGETS[(rng.next_u64() as usize) % BABBLE_BUDGETS.len()];
        let rng_tick = (rng.next_u64() as usize) % rng_budget;
        let sched = LoopSchedule::new(rng_tick, rng_budget, 120);

        let is_isolated;
        if mode_roll < cfg.zero_anchor_prob {
            for tr in ChunkTransition::record_rig_step_inner(
                &rig_before,
                &report,
                &rig,
                &report,
                sched,
                false,
                true,
            ) {
                buffer.push(tr, rng);
            }
            continue;
        } else if mode_roll < 0.89 {
            is_isolated = true;
            let target_parity = tick % 2;
            for i in 0..n {
                if rig.chunk_depth[i] % 2 != target_parity {
                    continue;
                }
                let s = rig.chunks[i].target_len * cfg.poke_std_frac;
                if i > 0 {
                    rig.chunks[i].anchor_a += rng.gaussian_vec2(s);
                }
                rig.chunks[i].anchor_b += rng.gaussian_vec2(s);
            }
        } else {
            is_isolated = false;
            let mut distal_delta = vec![Vec2::zero(); n];
            for &i in &rig.topo_order {
                let p_delta = rig.parent_chunk[i].map_or(Vec2::zero(), |p| distal_delta[p]);
                let s = rig.chunks[i].target_len * cfg.poke_std_frac * 0.70;
                distal_delta[i] = p_delta + rng.gaussian_vec2(s);
            }
            for i in 0..n {
                if i > 0 {
                    let da = rig.parent_chunk[i].map_or(Vec2::zero(), |p| distal_delta[p]);
                    rig.chunks[i].anchor_a += da;
                }
                rig.chunks[i].anchor_b += distal_delta[i];
            }
        }
        rig.chunks[0].anchor_a = rig.scaffold.root_pin;

        let report_after = verifier.evaluate(&rig, &task);
        let transitions = ChunkTransition::record_rig_step_inner(
            &rig_before,
            &report,
            &rig,
            &report_after,
            sched,
            false,
            is_isolated,
        );
        for tr in transitions {
            let act_norm_sq: f64 = tr.delta_x_local.iter().map(|v| v * v).sum();
            if act_norm_sq >= 1e-10 {
                buffer.push(tr, rng);
            }
        }
        report = report_after;
    }
}

/// Convenience dummy-task sampler for Phase 0 motor babbling on the 20-chunk 5-finger hand
/// (cycles splay, pinch, and object-grip contexts without touching benchmark test splits).
pub fn sample_hand_babble_task(
    base_rig: &RigState,
    hand: &HandAnatomy,
    rng: &mut SplitMix64,
) -> TaskSpec {
    let scale = base_rig.scaffold.global_scale;
    let hub = base_rig.chunks[hand.wrist_chunk].anchor_b;
    let kind = rng.next_u64() % 3;

    let intent = match kind {
        0 => {
            let mut pts = Vec::with_capacity(5);
            for &f in &FingerId::ALL {
                let tip = hand.fingertip(f);
                let rest = base_rig.chunks[tip].anchor_b - hub;
                let ang = rest.angle() + rng.uniform(-0.25, 0.25);
                let pos =
                    hub + Vec2::new(ang.cos(), ang.sin()) * (rest.norm() * rng.uniform(0.8, 1.05));
                pts.push(PointTarget {
                    chunk_id: tip,
                    end: ChunkEnd::Distal,
                    pos,
                    radius: 0.22 * scale,
                    weight: 0.5,
                });
            }
            IntentInvariants {
                point_targets: pts,
                pinch_targets: Vec::new(),
                object_grip: None,
                support_base_x: (-0.75 * scale, 0.75 * scale),
                gravity: 9.81,
                gravity_tilt: 0.0,
            }
        }
        1 => {
            let anc = Vec2::new(
                rng.uniform(-1.0, -0.5) * scale,
                rng.uniform(1.8, 2.3) * scale,
            );
            IntentInvariants::thumb_index_pinch(
                base_rig,
                hand,
                Some((anc, 0.25 * scale)),
                (-0.75 * scale, 0.75 * scale),
                9.81,
            )
        }
        _ => {
            let r = rng.uniform(0.60, 0.80) * scale;
            let c = Vec2::new(
                rng.uniform(-0.22, 0.15) * scale,
                rng.uniform(1.85, 2.45) * scale + r,
            );
            let mut intent = IntentInvariants::five_finger_grip(
                base_rig,
                hand,
                c,
                r,
                (-0.45 * scale, 0.45 * scale),
                9.81,
            );
            if let Some(g) = &mut intent.object_grip {
                g.closure_tol = 0.25;
            }
            if rng.next_f64() < 0.35 {
                intent.gravity_tilt = rng.uniform(-0.28, 0.28);
            }
            intent
        }
    };

    let _ = FRAC_PI_2;
    TaskSpec {
        intent,
        style: StylePrior {
            compactness: rng.uniform(0.15, 0.85),
            angularity: rng.uniform(0.15, 0.85),
            lean_bias: rng.uniform(-0.6, 0.6),
            eps_tol: 0.45,
        },
    }
}

// ============================================================================
// Domain-Agnostic Filtering & Learned Predictive Local Basis
// ============================================================================

/// Per-channel 1D steady-state Kalman/EMA state-and-velocity noise filter.
///
/// Attenuates persistent zero-mean L1/L2 sensor noise while tracking
/// control-induced state steps without overshoot.
#[derive(Clone, Debug, PartialEq)]
pub struct DifferentialNoiseFilter {
    dim: usize,
    process_var: f64,
    meas_var: f64,
    gain: f64,
    state: Vec<f64>,
    velocity: Vec<f64>,
    initialized: bool,
}

impl DifferentialNoiseFilter {
    /// Create a filter for `dim` independent channels with steady-state scalar Kalman gain.
    ///
    /// Computes the positive root of the 1D random-walk Riccati equation
    /// `P^- = (q + sqrt(q^2 + 4 q r)) / 2`, giving `K = P^- / (P^- + r)`.
    #[must_use]
    pub fn new(dim: usize, process_var: f64, meas_var: f64) -> Self {
        let q = process_var.max(0.0);
        let r = meas_var.max(0.0);
        let gain = if r == 0.0 {
            1.0
        } else if q == 0.0 {
            0.0
        } else {
            let p_minus = 0.5 * (q + (q * q + 4.0 * q * r).sqrt());
            (p_minus / (p_minus + r)).clamp(0.0, 1.0)
        };
        Self {
            dim,
            process_var: q,
            meas_var: r,
            gain,
            state: vec![0.0; dim],
            velocity: vec![0.0; dim],
            initialized: false,
        }
    }

    /// Clear accumulated state and velocity so the next observation re-initializes the filter.
    pub fn reset(&mut self) {
        self.state.fill(0.0);
        self.velocity.fill(0.0);
        self.initialized = false;
    }

    /// Number of filtered channels.
    #[must_use]
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Configured process variance `q`.
    #[must_use]
    #[inline]
    pub fn process_var(&self) -> f64 {
        self.process_var
    }

    /// Configured measurement variance `r`.
    #[must_use]
    #[inline]
    pub fn meas_var(&self) -> f64 {
        self.meas_var
    }

    /// Steady-state scalar Kalman gain `K` in `[0, 1]`.
    #[must_use]
    #[inline]
    pub fn kalman_gain(&self) -> f64 {
        self.gain
    }

    /// Most recent filtered per-channel velocity (`x_hat_t - x_hat_{t-1}`).
    #[must_use]
    #[inline]
    pub fn velocity(&self) -> &[f64] {
        &self.velocity
    }

    /// Filter one observation vector and return the smoothed state estimate.
    ///
    /// Non-finite channel entries are ignored so sensor dropouts do not poison state.
    ///
    /// # Panics
    ///
    /// Panics if `obs.len() != self.dim()`.
    pub fn update(&mut self, obs: &[f64]) -> Vec<f64> {
        assert_eq!(
            obs.len(),
            self.dim,
            "observation length mismatch: got {}, expected {}",
            obs.len(),
            self.dim
        );
        if !self.initialized {
            for (i, &y) in obs.iter().enumerate() {
                self.state[i] = if y.is_finite() { y } else { 0.0 };
                self.velocity[i] = 0.0;
            }
            self.initialized = true;
            return self.state.clone();
        }
        let k = self.gain;
        for (i, &y) in obs.iter().enumerate() {
            if !y.is_finite() {
                self.velocity[i] = 0.0;
                continue;
            }
            let prev = self.state[i];
            let next = prev + k * (y - prev);
            self.velocity[i] = next - prev;
            self.state[i] = next;
        }
        self.state.clone()
    }

    /// Filter `obs` and return the smoothed state delta `x_hat_t - x_hat_{t-1}`.
    ///
    /// On the first observation after construction or [`reset`](Self::reset),
    /// initializes the filter and returns a zero vector.
    ///
    /// # Panics
    ///
    /// Panics if `obs.len() != self.dim()`.
    pub fn filtered_delta(&mut self, obs: &[f64]) -> Vec<f64> {
        let _ = self.update(obs);
        self.velocity.clone()
    }
}

/// Domain-agnostic nonlinear predictive local basis fitted with Cauchy IRLS ridge regression.
///
/// Maps arbitrary raw `(state, action)` vectors into `[1, z_norm, tanh(W_in * z_norm + b)]`
/// without hardcoded articulated geometry assumptions, predicting `dx_hat = W_out * phi(x, a)`.
#[derive(Clone, Debug)]
pub struct LearnedSensoryBasis {
    state_dim: usize,
    action_dim: usize,
    in_dim: usize,
    hidden_dim: usize,
    phi_dim: usize,
    in_mean: Vec<f64>,
    in_inv_std: Vec<f64>,
    /// Row-major hidden projection weights of shape `[hidden_dim][in_dim]`.
    w_in: Vec<f64>,
    /// Hidden projection biases of length `hidden_dim`.
    b_in: Vec<f64>,
    /// Row-major readout weights of shape `[state_dim][phi_dim]`.
    w_out: Vec<f64>,
}

/// Solve a dense square linear system `A x = b` via Gauss-Jordan elimination with partial pivoting.
fn solve_dense_linear_system(a: &mut [Vec<f64>], b: &mut [f64]) -> Vec<f64> {
    let n = b.len();
    for col in 0..n {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        a.swap(col, piv);
        b.swap(col, piv);
        let diag = a[col][col];
        if diag.abs() < 1e-12 {
            continue;
        }
        for val in a[col].iter_mut().take(n).skip(col) {
            *val /= diag;
        }
        b[col] /= diag;
        for r in 0..n {
            if r == col {
                continue;
            }
            let f = a[r][col];
            if f.abs() < 1e-15 {
                continue;
            }
            for k in col..n {
                a[r][k] -= f * a[col][k];
            }
            b[r] -= f * b[col];
        }
    }
    b.iter()
        .map(|&v| if v.is_finite() { v } else { 0.0 })
        .collect()
}

/// Compute the median of a non-empty mutable slice of finite floats (returns `0.0` if empty).
fn slice_median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mid = values.len() / 2;
    values.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let hi = values[mid];
    if values.len() % 2 == 1 {
        hi
    } else {
        let lo = values[..mid]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        0.5 * (lo + hi)
    }
}

impl LearnedSensoryBasis {
    /// Construct a randomly seeded basis for arbitrary `(state_dim, action_dim)` spaces.
    #[must_use]
    pub fn new(
        state_dim: usize,
        action_dim: usize,
        hidden_dim: usize,
        rng: &mut SplitMix64,
    ) -> Self {
        let in_dim = state_dim + action_dim;
        let phi_dim = 1 + in_dim + hidden_dim;
        let w_std = 0.9 / (in_dim.max(1) as f64).sqrt();
        let mut w_in = Vec::with_capacity(hidden_dim * in_dim);
        for _ in 0..(hidden_dim * in_dim) {
            w_in.push(rng.gaussian(w_std));
        }
        let mut b_in = Vec::with_capacity(hidden_dim);
        for _ in 0..hidden_dim {
            b_in.push(rng.gaussian(0.7));
        }
        Self {
            state_dim,
            action_dim,
            in_dim,
            hidden_dim,
            phi_dim,
            in_mean: vec![0.0; in_dim],
            in_inv_std: vec![1.0; in_dim],
            w_in,
            b_in,
            w_out: vec![0.0; state_dim * phi_dim],
        }
    }

    /// Raw state dimensionality.
    #[must_use]
    #[inline]
    pub fn state_dim(&self) -> usize {
        self.state_dim
    }

    /// Raw action dimensionality.
    #[must_use]
    #[inline]
    pub fn action_dim(&self) -> usize {
        self.action_dim
    }

    /// Number of nonlinear tanh hidden projections.
    #[must_use]
    #[inline]
    pub fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    /// Total feature dimension `1 + state_dim + action_dim + hidden_dim`.
    #[must_use]
    #[inline]
    pub fn phi_dim(&self) -> usize {
        self.phi_dim
    }

    fn normalize_input(&self, x: &[f64], a: &[f64]) -> Vec<f64> {
        assert_eq!(
            x.len(),
            self.state_dim,
            "state length mismatch: got {}, expected {}",
            x.len(),
            self.state_dim
        );
        assert_eq!(
            a.len(),
            self.action_dim,
            "action length mismatch: got {}, expected {}",
            a.len(),
            self.action_dim
        );
        let mut u = Vec::with_capacity(self.in_dim);
        for (i, &val) in x.iter().enumerate() {
            u.push((val - self.in_mean[i]) * self.in_inv_std[i]);
        }
        for (c, &val) in a.iter().enumerate() {
            let idx = self.state_dim + c;
            u.push((val - self.in_mean[idx]) * self.in_inv_std[idx]);
        }
        u
    }

    /// Evaluate the normalized nonlinear feature map `phi(x, a)`.
    ///
    /// # Panics
    ///
    /// Panics if `x.len() != self.state_dim()` or `a.len() != self.action_dim()`.
    #[must_use]
    pub fn encode_phi(&self, x: &[f64], a: &[f64]) -> Vec<f64> {
        let u = self.normalize_input(x, a);
        self.phi_from_normalized(&u)
    }

    fn phi_from_normalized(&self, u: &[f64]) -> Vec<f64> {
        let mut phi = Vec::with_capacity(self.phi_dim);
        phi.push(1.0);
        phi.extend_from_slice(u);
        for h in 0..self.hidden_dim {
            let row = &self.w_in[h * self.in_dim..(h + 1) * self.in_dim];
            let mut acc = self.b_in[h];
            for (&w, &ui) in row.iter().zip(u.iter()) {
                acc += w * ui;
            }
            phi.push(acc.clamp(-20.0, 20.0).tanh());
        }
        phi
    }

    fn predict_from_phi(&self, phi: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.state_dim];
        for (d, val) in out.iter_mut().enumerate() {
            let row = &self.w_out[d * self.phi_dim..(d + 1) * self.phi_dim];
            let mut acc = 0.0;
            for (&w, &ph) in row.iter().zip(phi.iter()) {
                acc += w * ph;
            }
            *val = acc;
        }
        out
    }

    /// Predict the next-state delta `dx_hat = W_out * phi(x, a)`.
    ///
    /// # Panics
    ///
    /// Panics if `x.len() != self.state_dim()` or `a.len() != self.action_dim()`.
    #[must_use]
    pub fn predict_delta(&self, x: &[f64], a: &[f64]) -> Vec<f64> {
        let phi = self.encode_phi(x, a);
        self.predict_from_phi(&phi)
    }

    /// Fit readout weights `W_out` via per-channel Cauchy IRLS ridge regression.
    ///
    /// Recomputes input normalization statistics `(mean, inv_std)` from `samples` before
    /// constructing `phi(x, a)`. Each output channel estimates a MAD-based Cauchy scale
    /// so heavy-tailed outlier spikes are smoothly down-weighted.
    ///
    /// # Panics
    ///
    /// Panics if any sample has mismatched `state`, `action`, or `dx` dimensionality.
    pub fn fit_irls(
        &mut self,
        samples: &[(Vec<f64>, Vec<f64>, Vec<f64>)],
        ridge: f64,
        iters: usize,
    ) {
        if samples.is_empty() || self.state_dim == 0 {
            return;
        }
        let n = samples.len();
        let inv_n = 1.0 / (n as f64);

        self.in_mean.fill(0.0);
        for (x, a, dx) in samples {
            assert_eq!(
                x.len(),
                self.state_dim,
                "sample state length mismatch: got {}, expected {}",
                x.len(),
                self.state_dim
            );
            assert_eq!(
                a.len(),
                self.action_dim,
                "sample action length mismatch: got {}, expected {}",
                a.len(),
                self.action_dim
            );
            assert_eq!(
                dx.len(),
                self.state_dim,
                "sample dx length mismatch: got {}, expected {}",
                dx.len(),
                self.state_dim
            );
            for (i, &val) in x.iter().enumerate() {
                self.in_mean[i] += val;
            }
            for (c, &val) in a.iter().enumerate() {
                self.in_mean[self.state_dim + c] += val;
            }
        }
        for mu in &mut self.in_mean {
            *mu *= inv_n;
        }

        let mut vars = vec![0.0; self.in_dim];
        for (x, a, _) in samples {
            for (i, &val) in x.iter().enumerate() {
                let d = val - self.in_mean[i];
                vars[i] += d * d;
            }
            for (c, &val) in a.iter().enumerate() {
                let idx = self.state_dim + c;
                let d = val - self.in_mean[idx];
                vars[idx] += d * d;
            }
        }
        for (i, &v) in vars.iter().enumerate() {
            let std = (v * inv_n).sqrt();
            self.in_inv_std[i] = if std > 1e-6 && std.is_finite() {
                1.0 / std
            } else {
                1.0
            };
        }

        let phis: Vec<Vec<f64>> = samples
            .iter()
            .map(|(x, a, _)| self.encode_phi(x, a))
            .collect();

        let p_dim = self.phi_dim;
        let eff_reg = ridge.max(1e-8);
        let bias_reg = eff_reg.min(1e-6);
        let n_iters = iters.max(1);
        let mut weights = vec![1.0; n];
        let mut abs_res = vec![0.0; n];

        for out_d in 0..self.state_dim {
            weights.fill(1.0);
            let mut sol = vec![0.0; p_dim];

            for iter in 0..n_iters {
                let mut xtx = vec![vec![0.0; p_dim]; p_dim];
                let mut xty = vec![0.0; p_dim];

                for (si, phi) in phis.iter().enumerate() {
                    let sw = weights[si];
                    if sw < 1e-9 {
                        continue;
                    }
                    let y = samples[si].2[out_d];
                    if !y.is_finite() {
                        continue;
                    }
                    for r in 0..p_dim {
                        let wpr = sw * phi[r];
                        xty[r] += wpr * y;
                        for c in r..p_dim {
                            xtx[r][c] += wpr * phi[c];
                        }
                    }
                }
                for (r, row) in xtx.iter_mut().enumerate() {
                    row[r] += if r == 0 { bias_reg } else { eff_reg };
                }
                for r in 0..p_dim {
                    for c in 0..r {
                        xtx[r][c] = xtx[c][r];
                    }
                }

                sol = solve_dense_linear_system(&mut xtx, &mut xty);

                if iter + 1 < n_iters {
                    for (si, phi) in phis.iter().enumerate() {
                        let mut pred = 0.0;
                        for (&w, &ph) in sol.iter().zip(phi.iter()) {
                            pred += w * ph;
                        }
                        let y = samples[si].2[out_d];
                        abs_res[si] = if y.is_finite() {
                            (pred - y).abs()
                        } else {
                            f64::INFINITY
                        };
                    }
                    let mut finite_res: Vec<f64> =
                        abs_res.iter().copied().filter(|v| v.is_finite()).collect();
                    let mad = slice_median(&mut finite_res);
                    // 95%-efficiency Cauchy tuning constant scaled from MAD.
                    let cauchy_scale = (2.3849 * 1.4826 * mad).max(1e-3);
                    for (si, &r) in abs_res.iter().enumerate() {
                        if !r.is_finite() {
                            weights[si] = 0.0;
                        } else {
                            let scaled = r / cauchy_scale;
                            weights[si] = 1.0 / (1.0 + scaled * scaled);
                        }
                    }
                }
            }

            let base = out_d * p_dim;
            self.w_out[base..(base + p_dim)].copy_from_slice(&sol);
        }
    }

    /// Perform one gradient-clipped online SGD refinement step on `(w_in, b_in, w_out)`.
    ///
    /// Returns the pre-update L2 prediction residual norm `||dx_hat - dx_true||_2`.
    ///
    /// # Panics
    ///
    /// Panics if `x`, `a`, or `dx_true` dimensions do not match the basis configuration.
    pub fn online_refine_basis(&mut self, x: &[f64], a: &[f64], dx_true: &[f64], lr: f64) -> f64 {
        assert_eq!(
            dx_true.len(),
            self.state_dim,
            "dx_true length mismatch: got {}, expected {}",
            dx_true.len(),
            self.state_dim
        );
        let u = self.normalize_input(x, a);
        let phi = self.phi_from_normalized(&u);
        let pred = self.predict_from_phi(&phi);

        let mut errs = vec![0.0; self.state_dim];
        let mut sq_err = 0.0;
        for d in 0..self.state_dim {
            let e = pred[d] - dx_true[d];
            if !e.is_finite() {
                return f64::NAN;
            }
            errs[d] = e;
            sq_err += e * e;
        }
        let residual_norm = sq_err.sqrt();
        if lr <= 0.0 || residual_norm == 0.0 {
            return residual_norm;
        }

        let hidden_off = 1 + self.in_dim;
        let phi_sq: f64 = phi.iter().map(|p| p * p).sum();
        let u_sq: f64 = u.iter().map(|ui| ui * ui).sum();

        let mut d_hidden = vec![0.0; self.hidden_dim];
        let mut hidden_curv = 0.0;

        for h in 0..self.hidden_dim {
            let t = phi[hidden_off + h];
            let s2 = 1.0 - t * t;
            let mut d_phi = 0.0;
            let mut w_col_sq = 0.0;
            for (d, &e) in errs.iter().enumerate() {
                let w = self.w_out[d * self.phi_dim + hidden_off + h];
                d_phi += e * w;
                w_col_sq += w * w;
            }
            d_hidden[h] = d_phi * s2;
            hidden_curv += w_col_sq * s2 * s2 * (1.0 + u_sq);
        }

        // Normalize step sizes by exact local linearized curvature so high-surprise
        // updates never overshoot regardless of `hidden_dim` or readout scale.
        let eff_lr_in = lr / (1.0 + hidden_curv);
        let eff_lr_out = lr / (1.0 + phi_sq);

        for h in 0..self.hidden_dim {
            let dp = d_hidden[h];
            self.b_in[h] -= eff_lr_in * dp;
            let row = &mut self.w_in[h * self.in_dim..(h + 1) * self.in_dim];
            for (w, &ui) in row.iter_mut().zip(u.iter()) {
                *w -= eff_lr_in * dp * ui;
            }
        }
        for (d, &e) in errs.iter().enumerate() {
            let row = &mut self.w_out[d * self.phi_dim..(d + 1) * self.phi_dim];
            for (w, &ph) in row.iter_mut().zip(phi.iter()) {
                *w -= eff_lr_out * e * ph;
            }
        }

        residual_norm
    }

    /// Compute the exact analytical local action Jacobian `d(dx_hat)/da` of shape
    /// `[state_dim][action_dim]`.
    ///
    /// # Panics
    ///
    /// Panics if `x.len() != self.state_dim()` or `a.len() != self.action_dim()`.
    #[must_use]
    pub fn estimate_local_action_jacobian(&self, x: &[f64], a: &[f64]) -> Vec<Vec<f64>> {
        let u = self.normalize_input(x, a);
        let phi = self.phi_from_normalized(&u);
        let hidden_off = 1 + self.in_dim;

        // Cache sech^2(p_h) = 1 - tanh(p_h)^2 once per hidden unit.
        let sech2: Vec<f64> = (0..self.hidden_dim)
            .map(|h| {
                let t = phi[hidden_off + h];
                1.0 - t * t
            })
            .collect();

        let mut jac = vec![vec![0.0; self.action_dim]; self.state_dim];
        for (d, jac_row) in jac.iter_mut().enumerate() {
            let w_row = &self.w_out[d * self.phi_dim..(d + 1) * self.phi_dim];
            for (c, cell) in jac_row.iter_mut().enumerate() {
                let in_idx = self.state_dim + c;
                let inv_std = self.in_inv_std[in_idx];
                let mut d_dx_da = w_row[1 + in_idx];
                for (h, &s2) in sech2.iter().enumerate() {
                    d_dx_da += w_row[hidden_off + h] * s2 * self.w_in[h * self.in_dim + in_idx];
                }
                *cell = d_dx_da * inv_std;
            }
        }
        jac
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::senses::{SenseSwitches, SenseWeights};

    #[test]
    fn chunk_frame_roundtrip_is_orthonormal() {
        let mut rng = SplitMix64::new(11);
        for _ in 0..25 {
            let a = rng.gaussian_vec2(1.0);
            let b = a + rng.gaussian_vec2(1.0) + Vec2::new(0.2, 0.3);
            let chunk = MicroChunk::new(0, a, b, 1.0, 1.0, 0.1);
            let frame = ChunkFrame::from_chunk(&chunk);
            assert!((frame.u.norm() - 1.0).abs() < 1e-12);
            assert!((frame.v.norm() - 1.0).abs() < 1e-12);
            assert!(frame.u.dot(frame.v).abs() < 1e-12);

            let w = rng.gaussian_vec2(2.0);
            let rt = frame.local_to_world(frame.world_to_local(w));
            assert!((rt - w).norm() < 1e-12);
        }
    }

    #[test]
    fn sum_tree_buffer_samples_high_surprise_preferentially_and_evicts_cleanly() {
        let mut rng = SplitMix64::new(77);
        let mut buf = TransitionBuffer::new(16);

        let dummy = ChunkTransition {
            ctx: [0.0; CHUNK_CTX_DIM],
            z_t: [0.0; SENSORY_DIFF_DIM],
            delta_x_local: [0.1, 0.0, 0.0, 0.0],
            delta_z: [0.0; SENSORY_DIFF_DIM],
            tau: 0.5,
            kappa: 1.0,
            is_isolated: false,
            gate_damp_mask: [0.0; ACTION_DIM],
            priority: 0.05,
        };

        for k in 0..24 {
            let mut tr = dummy.clone();
            tr.priority = if k == 23 { 10.0 } else { 0.05 };
            buf.push(tr, &mut rng);
        }
        assert_eq!(buf.len(), 16);

        let high_idx = buf
            .entries
            .iter()
            .position(|e| e.priority > 5.0)
            .expect("high-surprise entry should survive tournament eviction");

        let draws = buf.sample_indices(400, &mut rng);
        let high_hits = draws.iter().filter(|&&i| i == high_idx).count();
        assert!(
            high_hits > 150,
            "expected high-surprise transition to dominate sampling, got {}/400",
            high_hits
        );
    }

    #[test]
    fn surrogate_mental_energy_gradient_matches_finite_differences() {
        let mut rng = SplitMix64::new(404);
        let surr = ChunkWorldSurrogate::with_hidden(12, 12, &mut rng);

        let mut ctx = [0.0; CHUNK_CTX_DIM];
        let mut z_t = [0.0; SENSORY_DIFF_DIM];
        for v in &mut ctx {
            *v = rng.gaussian(0.5);
        }
        for v in &mut z_t {
            *v = rng.gaussian(0.4);
        }
        let dx = [0.05, -0.07, 0.03, 0.08];
        let f_zero = [0.0; SENSORY_DIFF_DIM];
        let (_e, ana) = surr.mental_energy_and_grad(&ctx, &z_t, &f_zero, &dx);

        let h = 1e-6;
        for c in 0..ACTION_DIM {
            let mut plus = dx;
            let mut minus = dx;
            plus[c] += h;
            minus[c] -= h;
            let (ep, _) = surr.mental_energy_and_grad(&ctx, &z_t, &f_zero, &plus);
            let (em, _) = surr.mental_energy_and_grad(&ctx, &z_t, &f_zero, &minus);
            let num = (ep - em) / (2.0 * h);
            let diff = (ana[c] - num).abs();
            let scale = ana[c].abs().max(num.abs()).max(1.0);
            assert!(
                diff / scale < 1e-5,
                "surrogate dJ/d(dx[{}]) mismatch: ana={} num={}",
                c,
                ana[c],
                num
            );
        }
    }

    #[test]
    fn black_box_motor_babbling_trains_direct_idm_and_surrogate_to_reduce_hand_error() {
        let mut rng = SplitMix64::new(2_026_777);
        let (base_rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let switches = SenseSwitches {
            kinematic: true,
            physics: true,
            visual_style: true,
            satisficing_region: false,
        };
        let mut verifier = BlackBoxVerifier::new(switches, SenseWeights::default());
        let mut buf = TransitionBuffer::new(4096);

        let bcfg = BabbleConfig {
            total_ticks: 260,
            reset_every: 10,
            poke_std_frac: 0.05,
            init_jitter_frac: 0.14,
            zero_anchor_prob: 0.04,
        };
        run_motor_babbling(
            &base_rig,
            &mut verifier,
            |r, r_rng| sample_hand_babble_task(r, &hand, r_rng),
            &bcfg,
            &mut buf,
            &mut rng,
        );
        assert!(buf.len() > 1500);
        assert!(verifier.call_count() >= bcfg.total_ticks);

        let mut direct = LearnedIdm::Direct(DirectChunkIdm::with_hidden(16, 16, &mut rng));
        let mut surrogate =
            LearnedIdm::Surrogate(ChunkWorldSurrogate::with_hidden(16, 16, &mut rng));

        let mut buf_s = buf.clone();
        let eval_mean_surp = |model: &LearnedIdm, b: &TransitionBuffer| -> f64 {
            let n_eval = b.entries.len().min(200);
            b.entries
                .iter()
                .take(n_eval)
                .map(|tr| model.transition_surprise(tr))
                .sum::<f64>()
                / (n_eval.max(1) as f64)
        };
        let d_surp_before = eval_mean_surp(&direct, &buf);
        let _ = direct.train_from_buffer(&mut buf, 32, 260, 3e-3, 2.0, &mut rng);
        let d_surp_after = eval_mean_surp(&direct, &buf);
        assert!(
            d_surp_after < d_surp_before,
            "DirectChunkIdm surprise failed to drop: before={} after={}",
            d_surp_before,
            d_surp_after
        );

        let s_surp_before = eval_mean_surp(&surrogate, &buf_s);
        let _ = surrogate.train_from_buffer(&mut buf_s, 32, 260, 3e-3, 2.0, &mut rng);
        let s_surp_after = eval_mean_surp(&surrogate, &buf_s);
        assert!(
            s_surp_after < s_surp_before,
            "ChunkWorldSurrogate surprise failed to drop: before={} after={}",
            s_surp_before,
            s_surp_after
        );

        let test_task = sample_hand_babble_task(&base_rig, &hand, &mut rng);
        let perturbed = randomize_babble_rig(&base_rig, 0.15, &mut rng);
        let init_v = verifier.evaluate(&perturbed, &test_task).v_total;

        for (label, model) in [
            ("DirectChunkIdm", &direct),
            ("ChunkWorldSurrogate", &surrogate),
        ] {
            let mut rig = perturbed.clone();
            let mut best_v = init_v;
            for _ in 0..16 {
                let rep = verifier.evaluate(&rig, &test_task);
                best_v = best_v.min(rep.v_total);
                let steps = model.propose_chunk_steps(&rig, &rep);
                for (i, (da, db)) in steps.into_iter().enumerate() {
                    rig.chunks[i].anchor_a += da * 0.45;
                    rig.chunks[i].anchor_b += db * 0.45;
                }
                rig.chunks[0].anchor_a = rig.scaffold.root_pin;
            }
            let final_v = verifier.evaluate(&rig, &test_task).v_total.min(best_v);
            assert!(
                final_v < init_v * 0.90,
                "{} failed to reduce black-box error: init={:.3} final={:.3}",
                label,
                init_v,
                final_v
            );
        }
    }

    #[test]
    fn dory_conditioner_is_exact_identity_at_init() {
        let mut rng = SplitMix64::new(202_612);
        let idm = DirectChunkIdm::with_hidden(16, 16, &mut rng);
        let (rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let task = sample_hand_babble_task(&rig, &hand, &mut rng);
        let mut verifier = BlackBoxVerifier::new(SenseSwitches::default(), SenseWeights::default());
        let rep = verifier.evaluate(&rig, &task);

        let s_short_early = LoopSchedule::new(0, 30, 120);
        let s_full_late = LoopSchedule::new(119, 120, 120);

        let p1 = idm.propose_chunk_steps_conditioned(&rig, &rep, s_short_early);
        let p2 = idm.propose_chunk_steps_conditioned(&rig, &rep, s_full_late);

        let c1 = idm.conditioner.eval(s_short_early);
        let c2 = idm.conditioner.eval(s_full_late);
        for k in 0..DIRECT_IDM_IN_DIM {
            assert_eq!(c1.in_scale[k], 1.0);
            assert_eq!(c1.in_shift[k], 0.0);
            assert_eq!(c2.in_scale[k], 1.0);
            assert_eq!(c2.in_shift[k], 0.0);
        }
        for c in 0..ACTION_DIM {
            assert!((c1.exit_gate[c] - c2.exit_gate[c]).abs() < 1e-12);
        }
        let x_probe = [0.25; DIRECT_IDM_IN_DIM];
        let ctx_probe = [0.1; CHUNK_CTX_DIM];
        let z_probe = [0.15; SENSORY_DIFF_DIM];
        let dz_probe = [0.15; SENSORY_DIFF_DIM];
        let (dx1, g1) = idm.forward_with_cond(&x_probe, &ctx_probe, &z_probe, &dz_probe, &c1);
        let (dx2, g2) = idm.forward_with_cond(&x_probe, &ctx_probe, &z_probe, &dz_probe, &c2);
        for c in 0..ACTION_DIM {
            assert!((dx1[c] - dx2[c]).abs() < 1e-12);
            assert!((g1[c] - g2[c]).abs() < 1e-12);
        }
        assert_eq!(p1.len(), p2.len());
    }

    #[test]
    fn conditioned_gated_direct_idm_gradients_match_finite_differences() {
        let mut rng = SplitMix64::new(9090);
        let mut idm = DirectChunkIdm::with_hidden(8, 6, &mut rng);
        idm.jac = BilinearJacobian::new_random(0.15, &mut rng);
        for p in &mut idm.conditioner.net.params {
            *p += rng.gaussian(0.15);
        }

        let mut tr = ChunkTransition {
            ctx: [0.0; CHUNK_CTX_DIM],
            z_t: [0.0; SENSORY_DIFF_DIM],
            delta_x_local: [0.08, -0.05, 0.11, -0.04],
            delta_z: [0.0; SENSORY_DIFF_DIM],
            tau: 0.65,
            kappa: 0.50,
            is_isolated: false,
            gate_damp_mask: [0.9, 0.2, 0.0, 0.7],
            priority: 1.0,
        };
        for v in &mut tr.ctx {
            *v = rng.gaussian(0.4);
        }
        for v in &mut tr.z_t {
            *v = rng.gaussian(0.4);
        }
        for v in &mut tr.delta_z {
            *v = rng.gaussian(0.3);
        }

        let mut g_net = vec![0.0; idm.net.param_count()];
        let mut g_cond = vec![0.0; idm.conditioner.param_count()];
        let _ = idm.sample_loss_and_grads(&tr, &mut g_net, &mut g_cond, 1.0);

        let eval_loss = |model: &DirectChunkIdm| -> f64 {
            let mut dn = vec![0.0; model.net.param_count()];
            let mut dc = vec![0.0; model.conditioner.param_count()];
            model.sample_loss_and_grads(&tr, &mut dn, &mut dc, 1.0).0
        };

        let h = 1e-6;
        for j in 0..idm.net.param_count() {
            let orig = idm.net.params[j];
            idm.net.params[j] = orig + h;
            let lp = eval_loss(&idm);
            idm.net.params[j] = orig - h;
            let lm = eval_loss(&idm);
            idm.net.params[j] = orig;

            let num = (lp - lm) / (2.0 * h);
            let diff = (g_net[j] - num).abs();
            let scale = g_net[j].abs().max(num.abs()).max(1.0);
            assert!(
                diff / scale < 1e-5,
                "IDM net grad mismatch at {}: ana={} num={}",
                j,
                g_net[j],
                num
            );
        }

        for j in 0..idm.conditioner.net.param_count() {
            let orig = idm.conditioner.net.params[j];
            idm.conditioner.net.params[j] = orig + h;
            let lp = eval_loss(&idm);
            idm.conditioner.net.params[j] = orig - h;
            let lm = eval_loss(&idm);
            idm.conditioner.net.params[j] = orig;

            let num = (lp - lm) / (2.0 * h);
            let diff = (g_cond[j] - num).abs();
            let scale = g_cond[j].abs().max(num.abs()).max(1.0);
            assert!(
                diff / scale < 1e-5,
                "LoopConditioner grad mismatch at {}: ana={} num={}",
                j,
                g_cond[j],
                num
            );
        }
    }

    #[test]
    fn masked_idm_skips_inactive_chunks_and_matches_dense_on_active_chunks() {
        let mut rng = SplitMix64::new(6161);
        let idm = DirectChunkIdm::with_hidden(16, 16, &mut rng);
        let (rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let task = sample_hand_babble_task(&rig, &hand, &mut rng);
        let mut verifier = BlackBoxVerifier::new(SenseSwitches::default(), SenseWeights::default());
        let rep = verifier.evaluate(&rig, &task);
        let sched = LoopSchedule::new(10, 60, 120);

        let dense = idm.propose_chunk_steps_conditioned(&rig, &rep, sched);
        let mut mask = vec![false; rig.chunks.len()];
        for &cid in hand.finger(FingerId::Thumb) {
            mask[cid] = true;
        }
        let expected_evals = mask.iter().filter(|&&m| m).count();

        let (sparse, evals) = idm.propose_chunk_steps_masked(&rig, &rep, sched, &mask);
        assert_eq!(evals, expected_evals);

        for i in 0..rig.chunks.len() {
            if mask[i] {
                assert!((sparse[i].delta_a - dense[i].delta_a).norm() < 1e-12);
                assert!((sparse[i].delta_b - dense[i].delta_b).norm() < 1e-12);
            } else {
                assert_eq!(sparse[i].delta_a, Vec2::zero());
                assert_eq!(sparse[i].delta_b, Vec2::zero());
                assert_eq!(sparse[i].gate_local, [0.0; ACTION_DIM]);
            }
        }
    }

    #[test]
    fn noise_gate_rejects_noisy_tv_spikes_and_keeps_informative() {
        let mut rng = SplitMix64::new(42_424);
        let mut buf = TransitionBuffer::new(256);

        let mk_tr = |dx: [f64; ACTION_DIM], dz0: f64, prio: f64| -> ChunkTransition {
            let mut delta_z = [0.0; SENSORY_DIFF_DIM];
            delta_z[0] = dz0;
            ChunkTransition {
                ctx: [0.0; CHUNK_CTX_DIM],
                z_t: [0.0; SENSORY_DIFF_DIM],
                delta_x_local: dx,
                delta_z,
                tau: 0.5,
                kappa: 1.0,
                is_isolated: false,
                gate_damp_mask: [0.0; ACTION_DIM],
                priority: prio,
            }
        };

        // 60 clean informative transitions establish the EMA envelope (~1.25 gain floor).
        for _ in 0..60 {
            let tr = mk_tr([0.08, 0.0, 0.0, 0.0], 0.10, 0.12);
            buf.push(tr, &mut rng);
        }
        assert_eq!(buf.len(), 60);

        // Redundant transitions (near-zero action and tiny action+residual).
        buf.push(mk_tr([0.0, 0.0, 0.0, 0.0], 0.0, 0.05), &mut rng);
        buf.push(mk_tr([0.001, 0.0, 0.0, 0.0], 0.00005, 0.05), &mut rng);
        assert_eq!(buf.len(), 60, "redundant samples must be skipped");

        // Noisy-TV spikes: huge jump disproportionate to action + zero-action spike + NaN.
        let mut big_spike = mk_tr([0.04, 0.0, 0.0, 0.0], 2.5, 9.9);
        big_spike.delta_z[1] = 2.5;
        big_spike.delta_z[2] = -2.2;
        buf.push(big_spike, &mut rng);

        // Moderate outlier exceeding EMA envelope (7.5 * 1.25 = 9.375) even under max_abs_delta_z.
        let ema_outlier = mk_tr([0.02, 0.0, 0.0, 0.0], 0.55, 4.0);
        buf.push(ema_outlier, &mut rng);

        // Zero-action spike must be classified as StochasticNoise, not Redundant.
        buf.push(mk_tr([0.0, 0.0, 0.0, 0.0], 1.2, 5.0), &mut rng);

        // Non-finite corruption.
        buf.push(mk_tr([0.05, 0.0, 0.0, 0.0], f64::NAN, 1.0), &mut rng);

        assert_eq!(buf.len(), 60, "noisy-tv spikes must never enter replay");

        let stats = buf
            .noise_gate_stats()
            .expect("default buffer enables noise gate");
        assert_eq!(stats.accepted, 60);
        assert_eq!(stats.dropped_redundant, 2);
        assert_eq!(stats.dropped_stochastic, 4);
        assert_eq!(stats.total_seen, 66);

        // Surprise accumulator must reflect only accepted informative samples.
        let mean_surp = buf
            .take_recent_mean_surprise()
            .expect("informative transitions updated surprise accumulator");
        assert!(
            (mean_surp - 0.12).abs() < 1e-12,
            "stochastic spikes leaked into recent_surprise_sum: mean={mean_surp}"
        );
    }

    #[test]
    fn bilinear_jacobian_trust_region_clamps_adversarial_updates() {
        let mut jac = BilinearJacobian::zeros();
        jac.weights[0] = 0.75;
        jac.weights[10] = -0.5;
        jac.ridge_fitted = true;
        jac.trust_region = TrustRegionConfig {
            max_radius: 0.40,
            enabled: true,
        };
        jac.snapshot_anchor();
        assert_eq!(jac.drift_from_anchor(), 0.0);

        // Apply repeated large adversarial gradients.
        let grads = vec![10.0; BILINEAR_PARAM_COUNT];
        for _ in 0..80 {
            jac.adam_update(&grads, 0.2, 100.0);
        }

        let drift = jac.drift_from_anchor();
        assert!(
            drift <= 0.40 + 1e-9,
            "trust region failed to clamp drift: {drift} > 0.40"
        );
        assert!(
            jac.trust_stats.clips > 0,
            "expected at least one trust-region clip"
        );
        assert!(jac.trust_stats.peak_drift > 0.40);

        // Disabling trust region allows unconstrained drift beyond radius.
        jac.trust_region.enabled = false;
        for _ in 0..20 {
            jac.adam_update(&grads, 0.2, 100.0);
        }
        assert!(
            jac.drift_from_anchor() > 0.45,
            "disabling trust region should allow drift past max_radius"
        );
    }

    #[test]
    fn adaptive_lm_damping_tracks_reject_ema_and_preserves_baseline_on_accept() {
        let mut rng = SplitMix64::new(31_337);
        let mut surr = ChunkWorldSurrogate::with_hidden(12, 12, &mut rng);
        surr.lm_gamma = 16.0;
        let lambda_0 = surr.trust_reg;

        // Baseline stays strictly at lambda_0 when steps are accepted.
        let mut ema = 0.0;
        for _ in 0..10 {
            ema = surr.update_reject_ema(ema, 0.0);
            assert_eq!(ema, 0.0);
            assert_eq!(
                surr.effective_trust_reg(ema),
                lambda_0,
                "accepted steps must keep LM damping at baseline lambda_0"
            );
        }

        // Consecutive rejections strictly inflate effective damping and shrink the GN step norm.
        let mut ctx = [0.0; CHUNK_CTX_DIM];
        let mut z_t = [0.0; SENSORY_DIFF_DIM];
        for v in &mut ctx {
            *v = rng.gaussian(0.5);
        }
        // Small seam/reach residual so baseline GN step sits inside the local trust-region cap.
        z_t[0] = 0.08;
        z_t[1] = -0.06;
        z_t[11] = 0.05;
        let phi = encode_sensory_basis(&ctx, &z_t);
        let jac = surr.jac.forward_active(&phi, &ctx, &z_t);

        let dx_base = surr.solve_damped_gn(&z_t, &jac, false, surr.effective_trust_reg(0.0));
        let norm_base = dx_base.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(norm_base > 0.0 && norm_base < surr.max_local_norm);

        let mut prev_lambda = lambda_0;
        let mut grew_count = 0usize;
        for step in 0..10 {
            ema = surr.update_reject_ema(ema, 1.0);
            let lam = surr.effective_trust_reg(ema);
            if ema <= surr.lm_deadzone {
                assert_eq!(
                    lam, lambda_0,
                    "damping stays at baseline inside hysteresis band (step {step}, ema={ema})"
                );
            } else {
                assert!(
                    lam > prev_lambda,
                    "damping must strictly grow above deadzone on consecutive rejection {step}: {lam} <= {prev_lambda}"
                );
                grew_count += 1;
            }
            prev_lambda = lam;
        }
        assert!(
            grew_count >= 4,
            "expected consecutive rejections to inflate damping"
        );
        assert!(ema > 0.90, "expected reject_ema to approach 1.0, got {ema}");
        let dz = surr.lm_deadzone;
        let excess = ((ema - dz) / (1.0 - dz)).clamp(0.0, 1.0);
        let expected_lam = lambda_0 * (1.0 + surr.lm_gamma * excess * excess);
        assert!((prev_lambda - expected_lam).abs() < 1e-12);

        let dx_damped = surr.solve_damped_gn(&z_t, &jac, false, prev_lambda);
        let norm_damped = dx_damped.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(
            norm_damped < norm_base,
            "inflated LM damping must shrink GN step norm: damped={norm_damped} base={norm_base}"
        );

        // Subsequent accepted steps smoothly decay damping back to baseline lambda_0.
        for _ in 0..20 {
            ema = surr.update_reject_ema(ema, 0.0);
        }
        assert_eq!(
            surr.effective_trust_reg(ema),
            lambda_0,
            "accepted steps must decay damping back to baseline lambda_0={lambda_0}"
        );
    }

    #[test]
    fn learned_sensory_basis_outperforms_linear_on_nonlinear_raw_dynamics() {
        let mut rng = SplitMix64::new(91_827_364);
        let true_dx = |x: &[f64], a: &[f64]| -> Vec<f64> {
            vec![
                x[1].sin() * a[0] + 0.5 * x[0] * a[1],
                x[0].cos() * a[1] - 0.3 * a[0] * a[0],
            ]
        };
        let true_jac_a = |x: &[f64], a: &[f64]| -> [[f64; 2]; 2] {
            [[x[1].sin(), 0.5 * x[0]], [-0.6 * a[0], x[0].cos()]]
        };

        let mut train = Vec::with_capacity(400);
        for i in 0..400 {
            let x = vec![rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5)];
            let a = vec![rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)];
            let mut dx = true_dx(&x, &a);
            // Inject 10% heavy-tailed outlier spikes.
            if i % 10 == 0 {
                let spike = if i % 20 == 0 { 8.0 } else { -7.5 };
                dx[0] += spike;
                dx[1] -= spike * 0.8;
            }
            train.push((x, a, dx));
        }

        let mut test = Vec::with_capacity(120);
        for _ in 0..120 {
            let x = vec![rng.uniform(-1.3, 1.3), rng.uniform(-1.3, 1.3)];
            let a = vec![rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9)];
            let dx = true_dx(&x, &a);
            test.push((x, a, dx));
        }

        let mut linear = LearnedSensoryBasis::new(2, 2, 0, &mut rng);
        linear.fit_irls(&train, 1e-3, 6);

        let mut nonlinear = LearnedSensoryBasis::new(2, 2, 64, &mut rng);
        nonlinear.fit_irls(&train, 1e-3, 6);

        let eval_mae = |model: &LearnedSensoryBasis| -> f64 {
            let mut sum = 0.0;
            let mut count = 0usize;
            for (x, a, dx) in &test {
                let pred = model.predict_delta(x, a);
                for (p, t) in pred.iter().zip(dx.iter()) {
                    sum += (p - t).abs();
                    count += 1;
                }
            }
            sum / (count as f64)
        };

        let lin_mae = eval_mae(&linear);
        let nl_mae = eval_mae(&nonlinear);
        assert!(
            nl_mae < lin_mae * 0.25,
            "expected nonlinear LearnedSensoryBasis MAE ({nl_mae:.4}) to beat linear ({lin_mae:.4}) by >4x"
        );

        // Analytical local action Jacobian must match central finite differences and true d(dx)/da.
        let h = 1e-6;
        let mut jac_err_sum = 0.0;
        let mut jac_cnt = 0usize;
        for (x, a, _) in test.iter().take(40) {
            let ana = nonlinear.estimate_local_action_jacobian(x, a);
            let gt = true_jac_a(x, a);
            for c in 0..2 {
                let mut ap = a.clone();
                let mut am = a.clone();
                ap[c] += h;
                am[c] -= h;
                let dp = nonlinear.predict_delta(x, &ap);
                let dm = nonlinear.predict_delta(x, &am);
                for d in 0..2 {
                    let fd = (dp[d] - dm[d]) / (2.0 * h);
                    assert!(
                        (ana[d][c] - fd).abs() < 1e-6,
                        "analytical Jacobian mismatch vs finite-diff at ({d},{c}): ana={} fd={fd}",
                        ana[d][c]
                    );
                    jac_err_sum += (ana[d][c] - gt[d][c]).abs();
                    jac_cnt += 1;
                }
            }
        }
        let jac_mae = jac_err_sum / (jac_cnt as f64);
        assert!(
            jac_mae < 0.12,
            "expected accurate recovered local action Jacobian, got MAE={jac_mae:.4}"
        );

        // Verify online basis refinement strictly reduces residual on a novel high-surprise point.
        let x_new = [1.1, -0.9];
        let a_new = [0.7, -0.6];
        let dx_new = [
            true_dx(&x_new, &a_new)[0] + 0.4,
            true_dx(&x_new, &a_new)[1] - 0.3,
        ];
        let res_before = nonlinear.online_refine_basis(&x_new, &a_new, &dx_new, 0.02);
        let pred_after = nonlinear.predict_delta(&x_new, &a_new);
        let res_after =
            ((pred_after[0] - dx_new[0]).powi(2) + (pred_after[1] - dx_new[1]).powi(2)).sqrt();
        assert!(
            res_after < res_before,
            "online_refine_basis must reduce residual: before={res_before:.4} after={res_after:.4}"
        );
    }

    #[test]
    fn differential_noise_filter_cuts_l1_variance_and_tracks_control_steps() {
        let mut rng = SplitMix64::new(55_123_456);
        let sigma = 0.08;
        let meas_var = sigma * sigma;
        let process_var = 0.0004;
        let mut filter = DifferentialNoiseFilter::new(3, process_var, meas_var);
        let gain = filter.kalman_gain();
        assert!(
            gain > 0.0 && gain < 0.5,
            "expected steady-state Kalman gain in (0, 0.5), got {gain}"
        );

        let steps = 400usize;
        let mut raw_sq = 0.0;
        let mut filt_sq = 0.0;
        let mut prev_filt = vec![0.0; 3];
        let mut last_step_delta_sum = 0.0;

        for t in 0..steps {
            let true_state = if t < 150 {
                [0.0, 0.5, -0.25]
            } else {
                [1.0, 1.5, 0.75]
            };
            let obs = [
                true_state[0] + rng.gaussian(sigma),
                true_state[1] + rng.gaussian(sigma),
                true_state[2] + rng.gaussian(sigma),
            ];
            let filt = filter.update(&obs);
            if t >= 10 {
                for ch in 0..3 {
                    let re = obs[ch] - true_state[ch];
                    let fe = filt[ch] - true_state[ch];
                    // Exclude the 25-tick step transient from steady-state noise RMS comparison.
                    if !(150..175).contains(&t) {
                        raw_sq += re * re;
                        filt_sq += fe * fe;
                    }
                }
            }
            if t == 149 {
                prev_filt.clone_from(&filt);
            }
            if t == 190 {
                for (ch, &pf) in prev_filt.iter().enumerate() {
                    last_step_delta_sum += filt[ch] - pf;
                }
            }
        }

        let raw_rms = raw_sq.sqrt();
        let filt_rms = filt_sq.sqrt();
        assert!(
            filt_rms < raw_rms * 0.60,
            "expected >40% RMS noise reduction: raw={raw_rms:.4} filt={filt_rms:.4}"
        );
        // Mean tracked step across the 3 channels should be close to +1.0.
        let mean_step = last_step_delta_sum / 3.0;
        assert!(
            (mean_step - 1.0).abs() < 0.08,
            "filter failed to track +1.0 control step: got mean_step={mean_step:.4}"
        );

        // Verify reset() clears state and filtered_delta() returns zero on re-initialization.
        filter.reset();
        let d0 = filter.filtered_delta(&[2.0, 3.0, 4.0]);
        assert_eq!(d0, vec![0.0, 0.0, 0.0]);
        let d1 = filter.filtered_delta(&[3.0, 3.0, 4.0]);
        assert!(
            (d1[0] - gain).abs() < 1e-12,
            "expected first filtered delta to equal K * step: got {} want {gain}",
            d1[0]
        );
        assert_eq!(filter.velocity(), d1.as_slice());
    }
}
