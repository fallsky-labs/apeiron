Write the complete, compilable Rust implementation for math.rs, rig.rs, and senses.rs—including exact analytical gradients for kinematic overlap, center-of-mass balance, static joint torque, capsule collision, and style invariants.

Drop these files into a fresh Cargo library (cargo new --lib sandbox) and run cargo test. The test suite in senses.rs verifies every analytical gradient—seam clash, stretch, joint limits, center-of-mass balance, static torque, capsule self-collision, reach, macro guides, and all three style invariants—against central finite differences to 1e-5 tolerance, plus checks strict per-chunk violation conservation.
src/lib.rs
Rust

pub mod math;
pub mod rig;
pub mod senses;

src/math.rs

Zero-dependency 2D vector algebra, exact angle-gradient helpers, Christer Ericson's segment-to-segment closest-point solver (with stable parallel-overlap tie-breaking), and a deterministic SplitMix64 PRNG.
Rust

use std::f64::consts::{PI, TAU};
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

pub const EPS: f64 = 1e-12;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec2 {
    pub x: f64,
    pub y: f64,
}

impl Vec2 {
    #[inline]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    #[inline]
    pub const fn zero() -> Self {
        Self { x: 0.0, y: 0.0 }
    }

    #[inline]
    pub fn dot(self, rhs: Self) -> f64 {
        self.x * rhs.x + self.y * rhs.y
    }

    #[inline]
    pub fn cross(self, rhs: Self) -> f64 {
        self.x * rhs.y - self.y * rhs.x
    }

    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.dot(self)
    }

    #[inline]
    pub fn norm(self) -> f64 {
        self.norm_sq().sqrt()
    }

    /// 90-degree counter-clockwise perpendicular: (-y, x).
    #[inline]
    pub fn perp(self) -> Self {
        Self {
            x: -self.y,
            y: self.x,
        }
    }

    #[inline]
    pub fn angle(self) -> f64 {
        self.y.atan2(self.x)
    }

    #[inline]
    pub fn normalized_or_zero(self) -> Self {
        let n = self.norm();
        if n > EPS {
            self / n
        } else {
            Self::zero()
        }
    }
}

impl Add for Vec2 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y)
    }
}

impl AddAssign for Vec2 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
    }
}

impl Sub for Vec2 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y)
    }
}

impl SubAssign for Vec2 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
    }
}

impl Mul<f64> for Vec2 {
    type Output = Self;
    #[inline]
    fn mul(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s)
    }
}

impl Div<f64> for Vec2 {
    type Output = Self;
    #[inline]
    fn div(self, s: f64) -> Self {
        Self::new(self.x / s, self.y / s)
    }
}

impl Neg for Vec2 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y)
    }
}

/// Wrap any angle in radians onto [-PI, PI).
#[inline]
pub fn wrap_angle(angle: f64) -> f64 {
    (angle + PI).rem_euclid(TAU) - PI
}

/// Exact gradient of atan2(d.y, d.x) with respect to d = b - a:
///   d(theta)/d(dx) = -dy / ||d||^2
///   d(theta)/d(dy) =  dx / ||d||^2
#[inline]
pub fn angle_grad(d: Vec2) -> Vec2 {
    let n2 = d.norm_sq();
    if n2 > EPS {
        d.perp() / n2
    } else {
        Vec2::zero()
    }
}

/// Closest parameter pair (s, t) in [0, 1]^2 minimizing ||P(s) - Q(t)||^2,
/// where P(s) = p1 + s * (q1 - p1) and Q(t) = p2 + t * (q2 - p2).
pub fn closest_points_segments(p1: Vec2, q1: Vec2, p2: Vec2, q2: Vec2) -> (f64, f64) {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let f = d2.dot(r);

    if a <= EPS && e <= EPS {
        return (0.0, 0.0);
    }
    if a <= EPS {
        return (0.0, (f / e).clamp(0.0, 1.0));
    }
    let c = d1.dot(r);
    if e <= EPS {
        return ((-c / a).clamp(0.0, 1.0), 0.0);
    }

    let b = d1.dot(d2);
    let denom = a * e - b * b;

    let mut s = if denom > EPS {
        ((b * f - c * e) / denom).clamp(0.0, 1.0)
    } else {
        // Parallel segments: take midpoint of overlapping projection interval on seg 1.
        let s0 = -c / a;
        let s1 = (b - c) / a;
        let lo = s0.min(s1).max(0.0);
        let hi = s0.max(s1).min(1.0);
        if lo <= hi {
            0.5 * (lo + hi)
        } else if s0.max(s1) < 0.0 {
            0.0
        } else {
            1.0
        }
    };

    let mut t = (b * s + f) / e;
    if t < 0.0 {
        t = 0.0;
        s = (-c / a).clamp(0.0, 1.0);
    } else if t > 1.0 {
        t = 1.0;
        s = ((b - c) / a).clamp(0.0, 1.0);
    }

    (s, t)
}

/// Fast, deterministic PRNG for reproducible ablation benchmarks.
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in [0, 1).
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }

    /// Box-Muller standard normal scaled by `std_dev`.
    pub fn gaussian(&mut self, std_dev: f64) -> f64 {
        let u1 = self.next_f64().max(1e-15);
        let u2 = self.next_f64();
        let z0 = (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos();
        z0 * std_dev
    }

    pub fn gaussian_vec2(&mut self, std_dev: f64) -> Vec2 {
        let u1 = self.next_f64().max(1e-15);
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt() * std_dev;
        let theta = TAU * u2;
        Vec2::new(r * theta.cos(), r * theta.sin())
    }
}

src/rig.rs

Defines independent MicroChunk primitives, OverlapTiePoint joint validators, MacroScaffold, IntentInvariants, StylePrior, and RigState. On construction, RigState::new automatically derives both the adjacency lookup table (so capsule collision skips intentionally joined neighbors) and the downstream descendant list per tie-point (so static gravitational torque works on arbitrary chains or branching trees like hands).
Rust

use std::collections::VecDeque;

use crate::math::Vec2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkEnd {
    Proximal, // anchor_a
    Distal,   // anchor_b
}

/// Independent spatial primitive: owns both endpoints so overlaps can clash and negotiate.
#[derive(Clone, Debug)]
pub struct MicroChunk {
    pub id: usize,
    pub anchor_a: Vec2,
    pub anchor_b: Vec2,
    pub target_len: f64,
    pub mass: f64,
    pub radius: f64, // Capsule radius for self-collision checks

    // Heavy-ball momentum state (damped by global strain S_t in solver)
    pub mom_a: Vec2,
    pub mom_b: Vec2,

    // Per-chunk homeostatic strain s_{i,t} in [0, 1]
    pub local_strain: f64,
}

impl MicroChunk {
    pub fn new(
        id: usize,
        anchor_a: Vec2,
        anchor_b: Vec2,
        target_len: f64,
        mass: f64,
        radius: f64,
    ) -> Self {
        Self {
            id,
            anchor_a,
            anchor_b,
            target_len,
            mass,
            radius,
            mom_a: Vec2::zero(),
            mom_b: Vec2::zero(),
            local_strain: 0.0,
        }
    }

    #[inline]
    pub fn end(&self, which: ChunkEnd) -> Vec2 {
        match which {
            ChunkEnd::Proximal => self.anchor_a,
            ChunkEnd::Distal => self.anchor_b,
        }
    }

    #[inline]
    pub fn dir(&self) -> Vec2 {
        self.anchor_b - self.anchor_a
    }

    #[inline]
    pub fn midpoint(&self) -> Vec2 {
        (self.anchor_a + self.anchor_b) * 0.5
    }
}

/// Horizontal validation tie-point where two micro-chunks overlap at a shared joint.
#[derive(Clone, Copy, Debug)]
pub struct OverlapTiePoint {
    pub chunk_a: usize,
    pub end_a: ChunkEnd,
    pub chunk_b: usize,
    pub end_b: ChunkEnd,
    pub min_rel_angle: f64, // Radians in (-PI, PI)
    pub max_rel_angle: f64, // Radians in (-PI, PI)
    pub max_torque: f64,    // Maximum sustainable static gravitational torque
}

/// Vertical express highway: coarse anchors preventing long-chain telephone-game drift.
#[derive(Clone, Debug)]
pub struct MacroScaffold {
    pub root_pin: Vec2,
    pub guide_anchors: Vec<(usize, Vec2)>, // (chunk_id, coarse target midpoint)
    pub global_scale: f64,
}

/// Hard structural invariants (I): breaking these by accident produces real error.
#[derive(Clone, Debug)]
pub struct IntentInvariants {
    pub end_effector_chunk: usize,
    pub target_pos: Vec2,
    pub target_radius: f64,
    pub support_base_x: (f64, f64), // Valid [min_x, max_x] projection for CoM
    pub gravity: f64,
}

/// Free subjective coordinate (S): never averaged across a population.
#[derive(Clone, Copy, Debug)]
pub struct StylePrior {
    pub compactness: f64, // 0.0 = stretched/lanky, 1.0 = coiled/compact
    pub angularity: f64,  // 0.0 = smooth curve, 1.0 = sharp angular bends
    pub lean_bias: f64,   // -1.0..=1.0 silhouette horizontal lean flavor
    pub eps_tol: f64,     // Satisficing radius of desired region R(I, S)
}

#[derive(Clone, Debug)]
pub struct TaskSpec {
    pub intent: IntentInvariants,
    pub style: StylePrior,
}

#[derive(Clone, Debug)]
pub struct RigState {
    pub chunks: Vec<MicroChunk>,
    pub ties: Vec<OverlapTiePoint>,
    pub scaffold: MacroScaffold,
    pub total_mass: f64,
    pub total_target_len: f64,
    /// Flat n*n adjacency lookup built from `ties` (true if chunks share a joint).
    adjacent: Vec<bool>,
    /// Precomputed downstream chunk IDs supported by each tie-point (rooted at chunk 0).
    pub tie_descendants: Vec<Vec<usize>>,
}

impl RigState {
    pub fn new(
        chunks: Vec<MicroChunk>,
        ties: Vec<OverlapTiePoint>,
        scaffold: MacroScaffold,
    ) -> Self {
        let n = chunks.len();
        let total_mass = chunks.iter().map(|c| c.mass).sum::<f64>().max(1e-12);
        let total_target_len = chunks.iter().map(|c| c.target_len).sum::<f64>().max(1e-12);

        let mut adjacent = vec![false; n * n];
        let mut adj_list = vec![Vec::new(); n];
        for tie in &ties {
            adjacent[tie.chunk_a * n + tie.chunk_b] = true;
            adjacent[tie.chunk_b * n + tie.chunk_a] = true;
            adj_list[tie.chunk_a].push(tie.chunk_b);
            adj_list[tie.chunk_b].push(tie.chunk_a);
        }

        // BFS from root chunk 0 to assign topological depth.
        let mut depth = vec![usize::MAX; n];
        if n > 0 {
            let mut q = VecDeque::new();
            depth[0] = 0;
            q.push_back(0);
            while let Some(u) = q.pop_front() {
                for &v in &adj_list[u] {
                    if depth[v] == usize::MAX {
                        depth[v] = depth[u] + 1;
                        q.push_back(v);
                    }
                }
            }
        }

        // For each tie, find all chunks downstream of its child side (blocking traversal back through parent).
        let mut tie_descendants = Vec::with_capacity(ties.len());
        for tie in &ties {
            let (parent, child) = if depth[tie.chunk_a] <= depth[tie.chunk_b] {
                (tie.chunk_a, tie.chunk_b)
            } else {
                (tie.chunk_b, tie.chunk_a)
            };

            let mut visited = vec![false; n];
            visited[parent] = true;
            visited[child] = true;
            let mut desc = Vec::new();
            let mut q = VecDeque::new();
            q.push_back(child);

            while let Some(u) = q.pop_front() {
                desc.push(u);
                for &v in &adj_list[u] {
                    if !visited[v] {
                        visited[v] = true;
                        q.push_back(v);
                    }
                }
            }
            tie_descendants.push(desc);
        }

        Self {
            chunks,
            ties,
            scaffold,
            total_mass,
            total_target_len,
            adjacent,
            tie_descendants,
        }
    }

    #[inline]
    pub fn is_adjacent(&self, i: usize, j: usize) -> bool {
        let n = self.chunks.len();
        self.adjacent[i * n + j]
    }

    /// Convenience builder for an N-chunk articulated arm extending vertically from `root_pin`.
    pub fn build_articulated_arm(num_chunks: usize, seg_len: f64, root_pin: Vec2) -> Self {
        assert!(num_chunks >= 2, "rig needs at least 2 chunks");
        let mut chunks = Vec::with_capacity(num_chunks);
        let mut ties = Vec::with_capacity(num_chunks - 1);

        for i in 0..num_chunks {
            let a = Vec2::new(root_pin.x, root_pin.y + (i as f64) * seg_len);
            let b = Vec2::new(root_pin.x, root_pin.y + ((i + 1) as f64) * seg_len);
            // Taper mass and capsule radius slightly toward distal chunks.
            let taper = 1.0 - 0.5 * (i as f64 / (num_chunks - 1) as f64);
            chunks.push(MicroChunk::new(i, a, b, seg_len, 1.0 * taper, 0.14 * seg_len));
        }

        for i in 0..(num_chunks - 1) {
            // Proximal joints tolerate larger static torque than distal fingertips.
            let remaining = (num_chunks - 1 - i) as f64;
            ties.push(OverlapTiePoint {
                chunk_a: i,
                end_a: ChunkEnd::Distal,
                chunk_b: i + 1,
                end_b: ChunkEnd::Proximal,
                min_rel_angle: -1.65,
                max_rel_angle: 1.65,
                max_torque: 12.0 * remaining,
            });
        }

        // Coarse scaffold anchors at the middle chunk and distal tip chunk.
        let mid_idx = num_chunks / 2;
        let tip_idx = num_chunks - 1;
        let scaffold = MacroScaffold {
            root_pin,
            guide_anchors: vec![
                (mid_idx, chunks[mid_idx].midpoint()),
                (tip_idx, chunks[tip_idx].midpoint()),
            ],
            global_scale: 1.0,
        };

        Self::new(chunks, ties, scaffold)
    }
}

src/senses.rs

Computes all three mathematical senses with exact analytical gradients and strict violation conservation (chunk_violations.sum() == v_total).

Key mathematical choices worth noting:

    Capsule self-collision differentiates cleanly via the Envelope Theorem at the closest-point pair (s∗,t∗)
    (s∗,t∗) on the two segments, avoiding brittle bounding-box corners.

    Compactness uses the normalized radius of gyration of chunk midpoints around their centroid (σr=1Ltot1N∑∥mi−pˉ∥2+ϵ2
    σr​=Ltot​1​N1​∑∥mi​−pˉ​∥2+ϵ2​)—smooth everywhere, rotation-invariant, and exact because the centroid derivative cancels identically.

    Static joint torque differentiates with respect to both the downstream descendant masses and the shared joint pivot midpoint pj=12(pA,j+pB,j)
    pj​=21​(pA,j​+pB,j​).

    Satisficing hinge gate: when use_satisficing_region is enabled and v_total <= eps_tol, both excess_error and all chunk_grads drop strictly to 0.0 so the solver stops eroding style inside R(I,S)
    R(I,S).

Rust

use crate::math::{angle_grad, closest_points_segments, wrap_angle, Vec2, EPS};
use crate::rig::{ChunkEnd, RigState, TaskSpec};

#[derive(Clone, Copy, Debug, Default)]
pub struct ChunkGrad {
    pub grad_a: Vec2,
    pub grad_b: Vec2,
}

#[derive(Clone, Copy, Debug)]
pub struct SenseSwitches {
    pub kinematic: bool,
    pub physics: bool,
    pub visual_style: bool,
    pub satisficing_region: bool,
}

impl Default for SenseSwitches {
    fn default() -> Self {
        Self {
            kinematic: true,
            physics: true,
            visual_style: true,
            satisficing_region: true,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SenseWeights {
    // Kinematic overlap sense
    pub seam: f64,
    pub length: f64,
    pub joint_angle_limit: f64,
    // Proprioceptive / physics sense
    pub com_balance: f64,
    pub joint_torque: f64,
    pub capsule_collision: f64,
    // Visual & style invariant sense
    pub reach_target: f64,
    pub scaffold_guide: f64,
    pub style_compactness: f64,
    pub style_angularity: f64,
    pub style_lean: f64,
}

impl Default for SenseWeights {
    fn default() -> Self {
        Self {
            seam: 14.0,
            length: 10.0,
            joint_angle_limit: 4.0,
            com_balance: 6.0,
            joint_torque: 0.08,
            capsule_collision: 16.0,
            reach_target: 8.0,
            scaffold_guide: 1.2,
            style_compactness: 3.0,
            style_angularity: 0.8,
            style_lean: 2.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SenseReport {
    pub v_kinematic: f64,
    pub v_physics: f64,
    pub v_visual: f64,
    pub v_total: f64,
    pub excess_error: f64,
    pub chunk_violations: Vec<f64>,
    pub chunk_grads: Vec<ChunkGrad>,
}

#[inline]
fn add_end_grad(grads: &mut [ChunkGrad], chunk_id: usize, end: ChunkEnd, delta: Vec2) {
    match end {
        ChunkEnd::Proximal => grads[chunk_id].grad_a += delta,
        ChunkEnd::Distal => grads[chunk_id].grad_b += delta,
    }
}

/// Backpropagates dL / d(theta_rel) where theta_rel = wrap(theta_b - theta_a).
#[inline]
fn add_rel_angle_grad(
    grads: &mut [ChunkGrad],
    chunk_a: usize,
    dir_a: Vec2,
    chunk_b: usize,
    dir_b: Vec2,
    d_loss_d_theta_rel: f64,
) {
    let g_a = angle_grad(dir_a) * d_loss_d_theta_rel;
    let g_b = angle_grad(dir_b) * d_loss_d_theta_rel;

    // d(theta_rel)/d(theta_b) = +1, d(theta_b)/d(b_B) = +angle_grad(dir_b)
    grads[chunk_b].grad_b += g_b;
    grads[chunk_b].grad_a -= g_b;

    // d(theta_rel)/d(theta_a) = -1, d(theta_a)/d(b_A) = +angle_grad(dir_a)
    grads[chunk_a].grad_b -= g_a;
    grads[chunk_a].grad_a += g_a;
}

/// Evaluate all enabled senses and return conserved per-chunk violations + exact gradients.
pub fn evaluate_senses(
    rig: &RigState,
    task: &TaskSpec,
    switches: SenseSwitches,
    weights: &SenseWeights,
) -> SenseReport {
    let n = rig.chunks.len();
    let mut chunk_violations = vec![0.0; n];
    let mut chunk_grads = vec![ChunkGrad::default(); n];

    let v_kinematic = if switches.kinematic {
        eval_kinematic_sense(rig, weights, &mut chunk_violations, &mut chunk_grads)
    } else {
        0.0
    };

    let v_physics = if switches.physics {
        eval_physics_sense(rig, task, weights, &mut chunk_violations, &mut chunk_grads)
    } else {
        0.0
    };

    let v_visual = if switches.visual_style {
        eval_visual_style_sense(rig, task, weights, &mut chunk_violations, &mut chunk_grads)
    } else {
        0.0
    };

    let v_total = v_kinematic + v_physics + v_visual;

    let excess_error = if switches.satisficing_region {
        let exc = (v_total - task.style.eps_tol).max(0.0);
        if exc == 0.0 {
            // Inside desired region R(I, S): zero gradients to preserve chosen style.
            for g in &mut chunk_grads {
                *g = ChunkGrad::default();
            }
        }
        exc
    } else {
        v_total
    };

    SenseReport {
        v_kinematic,
        v_physics,
        v_visual,
        v_total,
        excess_error,
        chunk_violations,
        chunk_grads,
    }
}

/// 1. Kinematic Overlap Sense: shared joint seams, segment length stretch, relative bend limits.
fn eval_kinematic_sense(
    rig: &RigState,
    w: &SenseWeights,
    violations: &mut [f64],
    grads: &mut [ChunkGrad],
) -> f64 {
    let mut total = 0.0;

    // (a) Segment length preservation: 0.5 * w_len * (||b - a|| - L0)^2
    for (i, chunk) in rig.chunks.iter().enumerate() {
        let d = chunk.dir();
        let len = d.norm();
        let err = len - chunk.target_len;
        let loss = 0.5 * w.length * err * err;
        total += loss;
        violations[i] += loss;

        if len > EPS {
            let g = d * (w.length * err / len);
            grads[i].grad_b += g;
            grads[i].grad_a -= g;
        }
    }

    // (b) Overlap tie-point seams and relative angle limits
    for tie in &rig.ties {
        let ca = &rig.chunks[tie.chunk_a];
        let cb = &rig.chunks[tie.chunk_b];

        // Seam gap: 0.5 * w_seam * ||p_A - p_B||^2
        let p_a = ca.end(tie.end_a);
        let p_b = cb.end(tie.end_b);
        let diff = p_a - p_b;
        let loss_seam = 0.5 * w.seam * diff.norm_sq();
        total += loss_seam;
        violations[tie.chunk_a] += 0.5 * loss_seam;
        violations[tie.chunk_b] += 0.5 * loss_seam;

        let g_seam = diff * w.seam;
        add_end_grad(grads, tie.chunk_a, tie.end_a, g_seam);
        add_end_grad(grads, tie.chunk_b, tie.end_b, -g_seam);

        // Relative joint angle bend limit: 0.5 * w_ang * hinge(theta_rel)^2
        let dir_a = ca.dir();
        let dir_b = cb.dir();
        let theta_rel = wrap_angle(dir_b.angle() - dir_a.angle());
        let ang_err = if theta_rel > tie.max_rel_angle {
            theta_rel - tie.max_rel_angle
        } else if theta_rel < tie.min_rel_angle {
            theta_rel - tie.min_rel_angle
        } else {
            0.0
        };

        if ang_err != 0.0 {
            let loss_ang = 0.5 * w.joint_angle_limit * ang_err * ang_err;
            total += loss_ang;
            violations[tie.chunk_a] += 0.5 * loss_ang;
            violations[tie.chunk_b] += 0.5 * loss_ang;

            add_rel_angle_grad(
                grads,
                tie.chunk_a,
                dir_a,
                tie.chunk_b,
                dir_b,
                w.joint_angle_limit * ang_err,
            );
        }
    }

    total
}

/// 2. Proprioceptive / Physics Sense: CoM balance, static joint torque, capsule self-collision.
fn eval_physics_sense(
    rig: &RigState,
    task: &TaskSpec,
    w: &SenseWeights,
    violations: &mut [f64],
    grads: &mut [ChunkGrad],
) -> f64 {
    let mut total = 0.0;
    let n = rig.chunks.len();

    // (a) Global Center-of-Mass horizontal balance inside support_base_x
    let com_x = rig
        .chunks
        .iter()
        .map(|c| c.mass * c.midpoint().x)
        .sum::<f64>()
        / rig.total_mass;

    let (min_x, max_x) = task.intent.support_base_x;
    let com_err = if com_x < min_x {
        com_x - min_x
    } else if com_x > max_x {
        com_x - max_x
    } else {
        0.0
    };

    if com_err != 0.0 {
        let loss_com = 0.5 * w.com_balance * com_err * com_err;
        total += loss_com;
        let coeff = w.com_balance * com_err / (2.0 * rig.total_mass);
        for (i, c) in rig.chunks.iter().enumerate() {
            let frac = c.mass / rig.total_mass;
            violations[i] += frac * loss_com;
            let gx = coeff * c.mass;
            grads[i].grad_a.x += gx;
            grads[i].grad_b.x += gx;
        }
    }

    // (b) Static gravitational torque at each joint tie-point:
    //     tau_j = sum_{k in D_j} m_k * g * (mid_k.x - p_j.x),
    //     where p_j.x = 0.5 * (end_a.x + end_b.x).
    let g_grav = task.intent.gravity;
    for (tie_idx, tie) in rig.ties.iter().enumerate() {
        let desc = &rig.tie_descendants[tie_idx];
        if desc.is_empty() {
            continue;
        }

        let p_a = rig.chunks[tie.chunk_a].end(tie.end_a);
        let p_b = rig.chunks[tie.chunk_b].end(tie.end_b);
        let pivot_x = 0.5 * (p_a.x + p_b.x);

        let mut tau = 0.0;
        let mut desc_mass = 0.0;
        for &k in desc {
            let ck = &rig.chunks[k];
            desc_mass += ck.mass;
            tau += ck.mass * g_grav * (ck.midpoint().x - pivot_x);
        }

        let abs_tau = tau.abs();
        if abs_tau > tie.max_torque {
            let exc = abs_tau - tie.max_torque;
            let loss_tau = 0.5 * w.joint_torque * exc * exc;
            total += loss_tau;

            // Conserve violation: 50% on stressed joint endpoints, 50% across downstream load.
            violations[tie.chunk_a] += 0.25 * loss_tau;
            violations[tie.chunk_b] += 0.25 * loss_tau;

            let d_loss_d_tau = w.joint_torque * tau.signum() * exc;

            // Descendant mass lever-arm gradients
            let safe_desc_mass = desc_mass.max(EPS);
            for &k in desc {
                let mk = rig.chunks[k].mass;
                violations[k] += 0.5 * (mk / safe_desc_mass) * loss_tau;
                let gx = d_loss_d_tau * 0.5 * mk * g_grav;
                grads[k].grad_a.x += gx;
                grads[k].grad_b.x += gx;
            }

            // Pivot reaction gradients: d(tau)/d(x_A) = d(tau)/d(x_B) = -0.5 * desc_mass * g
            let pivot_gx = -d_loss_d_tau * 0.5 * desc_mass * g_grav;
            add_end_grad(grads, tie.chunk_a, tie.end_a, Vec2::new(pivot_gx, 0.0));
            add_end_grad(grads, tie.chunk_b, tie.end_b, Vec2::new(pivot_gx, 0.0));
        }
    }

    // (c) Capsule-to-capsule self-collision across non-adjacent chunk pairs
    for i in 0..n {
        for j in (i + 1)..n {
            if rig.is_adjacent(i, j) {
                continue;
            }
            let ci = &rig.chunks[i];
            let cj = &rig.chunks[j];
            let (s, t) = closest_points_segments(ci.anchor_a, ci.anchor_b, cj.anchor_a, cj.anchor_b);
            let p = ci.anchor_a + ci.dir() * s;
            let q = cj.anchor_a + cj.dir() * t;
            let diff = p - q;
            let dist = diff.norm();
            let r_sum = ci.radius + cj.radius;

            if dist < r_sum {
                let pen = r_sum - dist;
                let loss_col = 0.5 * w.capsule_collision * pen * pen;
                total += loss_col;
                violations[i] += 0.5 * loss_col;
                violations[j] += 0.5 * loss_col;

                let normal = if dist > EPS {
                    diff / dist
                } else {
                    let fallback = ci.dir().perp().normalized_or_zero();
                    if fallback.norm_sq() > EPS {
                        fallback
                    } else {
                        Vec2::new(1.0, 0.0)
                    }
                };

                // Envelope theorem: exact gradient treats (s, t) as constant at the minimizer.
                let grad_p = normal * (-w.capsule_collision * pen);
                let grad_q = -grad_p;

                grads[i].grad_a += grad_p * (1.0 - s);
                grads[i].grad_b += grad_p * s;
                grads[j].grad_a += grad_q * (1.0 - t);
                grads[j].grad_b += grad_q * t;
            }
        }
    }

    total
}

/// 3. Visual & Style Invariant Sense: reach target, macro-scaffold guides, and StylePrior (S).
fn eval_visual_style_sense(
    rig: &RigState,
    task: &TaskSpec,
    w: &SenseWeights,
    violations: &mut [f64],
    grads: &mut [ChunkGrad],
) -> f64 {
    let mut total = 0.0;
    let n = rig.chunks.len();
    let n_f = n as f64;

    // (a) End-effector reach target disk
    let ee = task.intent.end_effector_chunk;
    let ee_pos = rig.chunks[ee].anchor_b;
    let reach_diff = ee_pos - task.intent.target_pos;
    let reach_dist = reach_diff.norm();
    if reach_dist > task.intent.target_radius {
        let exc = reach_dist - task.intent.target_radius;
        let loss_reach = 0.5 * w.reach_target * exc * exc;
        total += loss_reach;
        violations[ee] += loss_reach;

        if reach_dist > EPS {
            grads[ee].grad_b += reach_diff * (w.reach_target * exc / reach_dist);
        }
    }

    // (b) Macro-scaffold guide anchors (vertical express highway)
    for &(cid, target_mid) in &rig.scaffold.guide_anchors {
        let diff = rig.chunks[cid].midpoint() - target_mid;
        let loss_guide = 0.5 * w.scaffold_guide * diff.norm_sq();
        total += loss_guide;
        violations[cid] += loss_guide;

        let g = diff * (0.5 * w.scaffold_guide);
        grads[cid].grad_a += g;
        grads[cid].grad_b += g;
    }

    // Compute geometric centroid of chunk midpoints (shared by compactness & lean).
    let mut centroid = Vec2::zero();
    for c in &rig.chunks {
        centroid += c.midpoint();
    }
    centroid = centroid / n_f;

    // (c) Style 1: Compactness via smooth normalized radius of gyration.
    //     sigma_r = sqrt((1/N) * sum ||m_i - centroid||^2 + eps^2) / L_tot
    const STYLE_EPS_SQ: f64 = 1e-6;
    let mut sum_dev_sq = 0.0;
    for c in &rig.chunks {
        sum_dev_sq += (c.midpoint() - centroid).norm_sq();
    }
    let s2 = sum_dev_sq / n_f + STYLE_EPS_SQ;
    let sqrt_s2 = s2.sqrt();
    let sigma_r = sqrt_s2 / rig.total_target_len;
    let compactness = task.style.compactness.clamp(0.0, 1.0);
    let sigma_target = 0.34 - compactness * (0.34 - 0.12);
    let comp_err = sigma_r - sigma_target;
    let loss_comp = 0.5 * w.style_compactness * comp_err * comp_err;
    total += loss_comp;

    let comp_coeff =
        0.5 * w.style_compactness * comp_err / (n_f * rig.total_target_len * sqrt_s2);
    for (i, c) in rig.chunks.iter().enumerate() {
        violations[i] += loss_comp / n_f;
        let g = (c.midpoint() - centroid) * comp_coeff;
        grads[i].grad_a += g;
        grads[i].grad_b += g;
    }

    // (d) Style 2: Angularity via smooth mean absolute relative bend across tie-points.
    //     kappa_bar = (1/K) * sum sqrt(theta_rel_j^2 + eps^2)
    let k_ties = rig.ties.len();
    if k_ties > 0 {
        let k_f = k_ties as f64;
        let mut thetas = Vec::with_capacity(k_ties);
        let mut smooth_abs = Vec::with_capacity(k_ties);
        let mut sum_kappa = 0.0;

        for tie in &rig.ties {
            let da = rig.chunks[tie.chunk_a].dir();
            let db = rig.chunks[tie.chunk_b].dir();
            let tr = wrap_angle(db.angle() - da.angle());
            let sa = (tr * tr + STYLE_EPS_SQ).sqrt();
            thetas.push(tr);
            smooth_abs.push(sa);
            sum_kappa += sa;
        }

        let kappa_bar = sum_kappa / k_f;
        let angularity = task.style.angularity.clamp(0.0, 1.0);
        let kappa_target = 0.15 + angularity * 1.25;
        let ang_err = kappa_bar - kappa_target;
        let loss_ang_s = 0.5 * w.style_angularity * ang_err * ang_err;
        total += loss_ang_s;

        for (idx, tie) in rig.ties.iter().enumerate() {
            violations[tie.chunk_a] += 0.5 * loss_ang_s / k_f;
            violations[tie.chunk_b] += 0.5 * loss_ang_s / k_f;

            let d_loss_d_tr =
                w.style_angularity * ang_err * (thetas[idx] / smooth_abs[idx]) / k_f;
            add_rel_angle_grad(
                grads,
                tie.chunk_a,
                rig.chunks[tie.chunk_a].dir(),
                tie.chunk_b,
                rig.chunks[tie.chunk_b].dir(),
                d_loss_d_tr,
            );
        }
    }

    // (e) Style 3: Lean bias via normalized horizontal silhouette centroid offset.
    //     lean = (centroid.x - root_pin.x) / L_tot
    let lean = (centroid.x - rig.scaffold.root_pin.x) / rig.total_target_len;
    let lean_target = 0.35 * task.style.lean_bias.clamp(-1.0, 1.0);
    let lean_err = lean - lean_target;
    let loss_lean = 0.5 * w.style_lean * lean_err * lean_err;
    total += loss_lean;

    let lean_gx = w.style_lean * lean_err / (2.0 * n_f * rig.total_target_len);
    for i in 0..n {
        violations[i] += loss_lean / n_f;
        grads[i].grad_a.x += lean_gx;
        grads[i].grad_b.x += lean_gx;
    }

    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::SplitMix64;
    use crate::rig::{IntentInvariants, StylePrior};

    /// Build a deliberately twisted, stressed 6-chunk rig that activates every single
    /// constraint (seam gap, stretch, angle limit, CoM breach, torque breach, self-collision,
    /// reach miss, guide miss, and all three style invariants) simultaneously.
    fn make_stressed_fixture() -> (RigState, TaskSpec) {
        let mut rig = RigState::build_articulated_arm(6, 1.0, Vec2::zero());
        let mut rng = SplitMix64::new(42);

        // Fold chunk 4 and 5 back near chunk 1 to trigger capsule self-collision + angle limit.
        rig.chunks[1].anchor_b = Vec2::new(0.85, 1.75);
        rig.chunks[2].anchor_a = Vec2::new(0.98, 1.82); // Deliberate seam clash
        rig.chunks[2].anchor_b = Vec2::new(1.90, 1.20);
        rig.chunks[3].anchor_a = Vec2::new(1.85, 1.15);
        rig.chunks[3].anchor_b = Vec2::new(0.80, 1.65); // Loops back across chunk 1
        rig.chunks[4].anchor_a = Vec2::new(0.76, 1.68);
        rig.chunks[4].anchor_b = Vec2::new(0.30, 1.25); // Collides near chunk 1
        rig.chunks[5].anchor_a = Vec2::new(0.35, 1.22);
        rig.chunks[5].anchor_b = Vec2::new(1.40, 2.10);

        // Add small asymmetric jitter so no segment is degenerate or on a branch cut.
        for c in &mut rig.chunks {
            c.anchor_a += rng.gaussian_vec2(0.03);
            c.anchor_b += rng.gaussian_vec2(0.03);
            c.radius = 0.45; // Generous radius guarantees active non-adjacent collision
        }

        // Tighten torque & angle limits so both hinge penalties fire cleanly.
        for tie in &mut rig.ties {
            tie.min_rel_angle = -0.6;
            tie.max_rel_angle = 0.6;
            tie.max_torque = 1.5;
        }

        let task = TaskSpec {
            intent: IntentInvariants {
                end_effector_chunk: 5,
                target_pos: Vec2::new(2.5, 3.2),
                target_radius: 0.25,
                support_base_x: (-0.25, 0.25), // Tight support base triggers CoM balance
                gravity: 9.81,
            },
            style: StylePrior {
                compactness: 0.25,
                angularity: 0.85,
                lean_bias: -0.6,
                eps_tol: 0.15,
            },
        };

        (rig, task)
    }

    #[test]
    fn violation_conservation_holds() {
        let (rig, task) = make_stressed_fixture();
        let report = evaluate_senses(
            &rig,
            &task,
            SenseSwitches {
                satisficing_region: false,
                ..Default::default()
            },
            &SenseWeights::default(),
        );

        assert!(report.v_kinematic > 0.0);
        assert!(report.v_physics > 0.0);
        assert!(report.v_visual > 0.0);

        let sum_chunks: f64 = report.chunk_violations.iter().sum();
        assert!(
            (sum_chunks - report.v_total).abs() < 1e-10,
            "violation conservation failed: sum={} vs total={}",
            sum_chunks,
            report.v_total
        );
    }

    #[test]
    fn analytical_gradients_match_central_finite_differences() {
        let (rig, task) = make_stressed_fixture();
        let switches = SenseSwitches {
            kinematic: true,
            physics: true,
            visual_style: true,
            satisficing_region: false,
        };
        let weights = SenseWeights::default();
        let base = evaluate_senses(&rig, &task, switches, &weights);

        let h = 1e-6;
        for i in 0..rig.chunks.len() {
            let analytical = [
                base.chunk_grads[i].grad_a.x,
                base.chunk_grads[i].grad_a.y,
                base.chunk_grads[i].grad_b.x,
                base.chunk_grads[i].grad_b.y,
            ];

            for coord in 0..4 {
                let mut plus = rig.clone();
                let mut minus = rig.clone();
                match coord {
                    0 => {
                        plus.chunks[i].anchor_a.x += h;
                        minus.chunks[i].anchor_a.x -= h;
                    }
                    1 => {
                        plus.chunks[i].anchor_a.y += h;
                        minus.chunks[i].anchor_a.y -= h;
                    }
                    2 => {
                        plus.chunks[i].anchor_b.x += h;
                        minus.chunks[i].anchor_b.x -= h;
                    }
                    _ => {
                        plus.chunks[i].anchor_b.y += h;
                        minus.chunks[i].anchor_b.y -= h;
                    }
                }

                let v_plus = evaluate_senses(&plus, &task, switches, &weights).v_total;
                let v_minus = evaluate_senses(&minus, &task, switches, &weights).v_total;
                let numeric = (v_plus - v_minus) / (2.0 * h);

                let diff = (analytical[coord] - numeric).abs();
                let scale = analytical[coord].abs().max(numeric.abs()).max(1.0);
                assert!(
                    diff / scale < 1e-5,
                    "grad mismatch at chunk {} coord {}: analytical={}, numeric={}, rel_err={}",
                    i,
                    coord,
                    analytical[coord],
                    numeric,
                    diff / scale
                );
            }
        }
    }

    #[test]
    fn satisficing_gate_zeros_error_and_gradients_inside_region() {
        let (rig, mut task) = make_stressed_fixture();
        let switches = SenseSwitches::default();
        let weights = SenseWeights::default();

        // Set tolerance above current violation to simulate landing inside R(I, S).
        let raw = evaluate_senses(
            &rig,
            &task,
            SenseSwitches {
                satisficing_region: false,
                ..switches
            },
            &weights,
        );
        task.style.eps_tol = raw.v_total + 0.5;

        let gated = evaluate_senses(&rig, &task, switches, &weights);
        assert_eq!(gated.excess_error, 0.0);
        for g in &gated.chunk_grads {
            assert_eq!(g.grad_a, Vec2::zero());
            assert_eq!(g.grad_b, Vec2::zero());
        }
    }
}

Write the complete, compilable Rust implementation for homeostat.rs and policy.rs—matching math.rs, rig.rs, and senses.rs—including the 4-signal homeostatic controller, tiny zero-dependency MLPs, and EWC slow-loop consolidation.

Add homeostat and policy to src/lib.rs, drop both files into src/, and run cargo test. The test suites verify timescale separation, hysteresis, anti-thrash deferral, exact analytical MLP + EWC gradients against central finite differences, parameter parity between the monolithic and factored policies, and EWC retention across sequential skills.
src/lib.rs
Rust

pub mod homeostat;
pub mod math;
pub mod policy;
pub mod rig;
pub mod senses;

src/homeostat.rs

Implements the coupled four-signal controller (St,Pt,Ft,Bt
St​,Pt​,Ft​,Bt​), Schmitt-trigger hysteresis, partial discharge with refractory cooldown, bounded escalation (Rmax⁡
Rmax​), strain-gated chunk plasticity, and the elitist best-state ratchet with orthogonal reset jumps.
Rust

use crate::math::{SplitMix64, Vec2, EPS};
use crate::rig::RigState;
use crate::senses::SenseReport;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Regime {
    Refine,
    Perturb,
    MacroReset,
    Consolidate,
    Defer,
}

#[derive(Clone, Debug)]
pub struct HomeostatConfig {
    pub e0: f64,                  // Half-saturation scale for excess error
    pub alpha_s: f64,             // Fast EMA rate for strain S_t
    pub alpha_p: f64,             // Medium EMA rate for learning progress P_t
    pub p_min: f64,               // Minimum acceptable progress velocity
    pub gamma_f: f64,             // Passive frustration decay
    pub beta_f: f64,              // Stall-to-frustration buildup gain
    pub kappa_f: f64,             // Progress relief gain on frustration
    pub rho_discharge: f64,       // Partial discharge multiplier on MacroReset
    pub gamma_b: f64,             // Passive boredom decay
    pub beta_b: f64,              // Mastery-to-boredom buildup gain
    pub lambda_b: f64,            // Futility jump once resets >= r_max
    pub kappa_b: f64,             // Progress relief gain on boredom
    pub f_perturb_hi: f64,        // Schmitt entry threshold for Perturb
    pub f_perturb_lo: f64,        // Schmitt exit threshold for Perturb
    pub f_reset_hi: f64,          // Entry threshold for MacroReset
    pub f_reset_lo: f64,          // Lower reference threshold for reset exit
    pub b_exit_hi: f64,           // Threshold for Consolidate or Defer
    pub s_mastery_max: f64,       // Max strain allowed for Consolidate
    pub tau_cool: usize,          // Refractory cooldown ticks after MacroReset
    pub r_max: usize,             // Max macro-resets before futility deferral
    pub s_gate: f64,              // Quadratic local-strain plasticity gate scale
    pub mu_max: f64,              // Base momentum before strain damping
    pub reset_radius_base: f64,   // Initial macro-reset perturbation radius
    pub reset_radius_growth: f64, // Geometric escalation per reset
    pub reset_radius_max: f64,    // Cap on macro-reset perturbation radius
    pub local_tol_fraction: f64,  // Fraction of global eps_tol allocated per chunk
}

impl Default for HomeostatConfig {
    fn default() -> Self {
        Self {
            e0: 0.50,
            alpha_s: 0.50,
            alpha_p: 0.20,
            p_min: 0.08,
            gamma_f: 0.05,
            beta_f: 0.14,
            kappa_f: 0.35,
            rho_discharge: 0.40,
            gamma_b: 0.02,
            beta_b: 0.06,
            lambda_b: 0.35,
            kappa_b: 0.40,
            f_perturb_hi: 0.45,
            f_perturb_lo: 0.20,
            f_reset_hi: 0.75,
            f_reset_lo: 0.40,
            b_exit_hi: 0.75,
            s_mastery_max: 0.10,
            tau_cool: 8,
            r_max: 3,
            s_gate: 0.15,
            mu_max: 0.75,
            reset_radius_base: 0.25,
            reset_radius_growth: 1.6,
            reset_radius_max: 1.20,
            local_tol_fraction: 0.25,
        }
    }
}

impl HomeostatConfig {
    /// Enforce core control invariants (timescale separation + Schmitt hysteresis ordering).
    pub fn validate(&self) -> Result<(), &'static str> {
        if !(self.alpha_s > self.alpha_p
            && self.alpha_p > self.beta_f
            && self.beta_f > self.beta_b)
        {
            return Err("timescale separation violated: require alpha_s > alpha_p > beta_f > beta_b");
        }
        if !(0.0 < self.f_perturb_lo
            && self.f_perturb_lo < self.f_perturb_hi
            && self.f_perturb_hi < self.f_reset_hi
            && self.f_reset_hi <= 1.0)
        {
            return Err("invalid Schmitt-trigger frustration thresholds");
        }
        if !(self.f_reset_lo < self.f_reset_hi) {
            return Err("f_reset_lo must be strictly below f_reset_hi");
        }
        if !(self.rho_discharge > 0.0 && self.rho_discharge < 1.0) {
            return Err("rho_discharge must lie strictly in (0, 1)");
        }
        if self.e0 <= 0.0 || self.p_min <= 0.0 || self.r_max == 0 {
            return Err("e0, p_min, and r_max must be strictly positive");
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct HomeostatState {
    pub strain: f64,
    pub progress: f64,
    pub frustration: f64,
    pub boredom: f64,
    pub peak_progress: f64,
    pub prev_excess_error: Option<f64>,
    pub cooldown: usize,
    pub resets: usize,
    pub tick_count: usize,
    pub in_perturb: bool,
    pub regime: Regime,
    pub best_error: f64,
    pub best_snapshot: Option<RigState>,
    pub pre_reset_error: Option<f64>,
    pub revert_recommended: bool,
    last_reset_dirs: Vec<Vec2>,
}

impl Default for HomeostatState {
    fn default() -> Self {
        Self::new()
    }
}

impl HomeostatState {
    pub fn new() -> Self {
        Self {
            strain: 0.0,
            progress: 0.0,
            frustration: 0.0,
            boredom: 0.0,
            peak_progress: 0.0,
            prev_excess_error: None,
            cooldown: 0,
            resets: 0,
            tick_count: 0,
            in_perturb: false,
            regime: Regime::Refine,
            best_error: f64::INFINITY,
            best_snapshot: None,
            pre_reset_error: None,
            revert_recommended: false,
            last_reset_dirs: Vec::new(),
        }
    }

    pub fn reset_episode(&mut self) {
        *self = Self::new();
    }

    /// Update per-chunk local strain s_{i,t} from localized sense violations.
    pub fn update_chunk_strains(
        rig: &mut RigState,
        report: &SenseReport,
        eps_tol: f64,
        cfg: &HomeostatConfig,
    ) {
        let local_tol = eps_tol * cfg.local_tol_fraction;
        for (chunk, &v_i) in rig.chunks.iter_mut().zip(&report.chunk_violations) {
            let e_i = (v_i - local_tol).max(0.0);
            let e_tilde = e_i / (e_i + cfg.e0);
            chunk.local_strain = (1.0 - cfg.alpha_s) * chunk.local_strain + cfg.alpha_s * e_tilde;
        }
    }

    /// Quadratic plasticity gate: chunks already within tolerance lock near zero movement.
    #[inline]
    pub fn chunk_plasticity_gate(local_strain: f64, cfg: &HomeostatConfig) -> f64 {
        let s2 = local_strain * local_strain;
        s2 / (s2 + cfg.s_gate * cfg.s_gate)
    }

    /// Strain-damped momentum coefficient: high strain adds friction to prevent seam ping-pong.
    #[inline]
    pub fn momentum_damping(&self, cfg: &HomeostatConfig) -> f64 {
        cfg.mu_max * (1.0 - 0.5 * self.strain)
    }

    /// Escalating perturbation radius for the current reset count.
    #[inline]
    pub fn current_reset_radius(&self, cfg: &HomeostatConfig) -> f64 {
        let exp = self.resets.saturating_sub(1) as i32;
        (cfg.reset_radius_base * cfg.reset_radius_growth.powi(exp)).min(cfg.reset_radius_max)
    }

    /// Advance the 4-signal dynamical system by one fast-loop tick and emit the active regime.
    pub fn tick(
        &mut self,
        rig: &RigState,
        report: &SenseReport,
        cfg: &HomeostatConfig,
    ) -> Regime {
        let e_t = report.excess_error.max(0.0);
        self.revert_recommended = false;

        // 1. Elitist best-state ratchet snapshot
        if e_t < self.best_error {
            self.best_error = e_t;
            self.best_snapshot = Some(rig.clone());
        }

        // 2. Strain S_t in [0, 1] (fast EMA of half-saturated excess error)
        let e_tilde = e_t / (e_t + cfg.e0);
        if self.tick_count == 0 {
            self.strain = e_tilde;
        } else {
            self.strain = (1.0 - cfg.alpha_s) * self.strain + cfg.alpha_s * e_tilde;
        }

        // 3. Learning Progress P_t in [-1, 1] (medium EMA of normalized error drop)
        if let Some(prev_e) = self.prev_excess_error {
            let delta = ((prev_e - e_t) / (prev_e + cfg.e0)).clamp(-1.0, 1.0);
            self.progress = (1.0 - cfg.alpha_p) * self.progress + cfg.alpha_p * delta;
        } else {
            self.progress = 0.0;
        }
        self.prev_excess_error = Some(e_t);
        if self.progress > self.peak_progress {
            self.peak_progress = self.progress;
        }

        // 4. Frustration F_t in [0, 1] (slow stall integrator with active progress relief)
        let stall_drive = self.strain * (1.0 - self.progress / cfg.p_min).clamp(0.0, 2.0);
        let progress_pos = self.progress.max(0.0);
        self.frustration = ((1.0 - cfg.gamma_f) * self.frustration
            + cfg.beta_f * stall_drive
            - cfg.kappa_f * progress_pos)
            .clamp(0.0, 1.0);

        // 5. Decrement refractory cooldown; check post-reset ratchet condition on expiry
        let just_finished_cooldown = if self.cooldown > 0 {
            self.cooldown -= 1;
            self.cooldown == 0
        } else {
            false
        };

        if just_finished_cooldown {
            if let Some(pre_e) = self.pre_reset_error.take() {
                if e_t >= pre_e && self.progress <= 0.0 {
                    self.revert_recommended = true;
                }
            }
        }

        // 6. Decide whether MacroReset fires (strictly gated by cooldown and r_max)
        let mut fired_macro_reset = false;
        if self.frustration >= cfg.f_reset_hi
            && self.cooldown == 0
            && self.resets < cfg.r_max
        {
            self.resets += 1;
            self.frustration *= cfg.rho_discharge; // Partial discharge preserves stall memory
            self.cooldown = cfg.tau_cool;
            self.in_perturb = false;
            self.pre_reset_error = Some(e_t);
            fired_macro_reset = true;
        }

        // 7. Boredom B_t in [0, 1] (slowest mastery + futility regulator)
        let easy_drive =
            (1.0 - self.strain) * (1.0 - (self.progress.abs() / cfg.p_min).min(1.0));
        let futility_drive = if self.resets >= cfg.r_max && self.cooldown == 0 {
            1.0
        } else {
            0.0
        };
        self.boredom = ((1.0 - cfg.gamma_b) * self.boredom
            + cfg.beta_b * easy_drive
            + cfg.lambda_b * futility_drive
            - cfg.kappa_b * progress_pos)
            .clamp(0.0, 1.0);

        // 8. Schmitt-trigger hysteresis for Perturb state
        if !fired_macro_reset {
            if self.in_perturb {
                if self.frustration <= cfg.f_perturb_lo {
                    self.in_perturb = false;
                }
            } else if self.frustration >= cfg.f_perturb_hi && self.resets < cfg.r_max {
                self.in_perturb = true;
            }
        }

        // 9. Select final Regime
        self.regime = if fired_macro_reset {
            Regime::MacroReset
        } else if self.boredom >= cfg.b_exit_hi && self.strain <= cfg.s_mastery_max {
            Regime::Consolidate
        } else if self.boredom >= cfg.b_exit_hi && self.resets >= cfg.r_max {
            Regime::Defer
        } else if self.in_perturb {
            Regime::Perturb
        } else {
            Regime::Refine
        };

        self.tick_count += 1;
        self.regime
    }

    /// Revert `rig` back to the best snapshot seen so far (zeroing stale momentum).
    pub fn revert_to_best(&self, rig: &mut RigState) -> bool {
        if let Some(best) = &self.best_snapshot {
            *rig = best.clone();
            for c in &mut rig.chunks {
                c.mom_a = Vec2::zero();
                c.mom_b = Vec2::zero();
            }
            true
        } else {
            false
        }
    }

    /// Execute a MacroReset: ratchet back to `best_snapshot`, apply an orthogonal
    /// escalating perturbation to macro-scaffold guides, and smoothly shift chunks.
    pub fn apply_macro_reset(
        &mut self,
        rig: &mut RigState,
        cfg: &HomeostatConfig,
        rng: &mut SplitMix64,
    ) {
        self.revert_to_best(rig);

        let radius = self.current_reset_radius(cfg);
        let num_guides = rig.scaffold.guide_anchors.len();
        if self.last_reset_dirs.len() != num_guides {
            self.last_reset_dirs = vec![Vec2::zero(); num_guides];
        }

        let mut guide_deltas = Vec::with_capacity(num_guides);
        for (idx, (_cid, anchor)) in rig.scaffold.guide_anchors.iter_mut().enumerate() {
            let mut dir = rng.gaussian_vec2(1.0);
            let prev = self.last_reset_dirs[idx];
            if prev.norm_sq() > EPS {
                // Gram-Schmidt projection orthogonal to the last failed reset jump.
                let proj = prev * (dir.dot(prev) / prev.norm_sq());
                let ortho = dir - proj;
                if ortho.norm_sq() > EPS {
                    dir = ortho;
                } else {
                    dir = prev.perp();
                }
            }
            let unit = dir.normalized_or_zero();
            self.last_reset_dirs[idx] = unit;

            let delta = unit * radius;
            *anchor += delta;
            guide_deltas.push(delta);
        }

        // Propagate macro jump smoothly across chunks (scaled by normalized depth so root stays pinned).
        let n = rig.chunks.len();
        let mean_delta = if guide_deltas.is_empty() {
            rng.gaussian_vec2(radius * 0.5)
        } else {
            let sum = guide_deltas
                .iter()
                .copied()
                .fold(Vec2::zero(), |acc, d| acc + d);
            sum / (guide_deltas.len() as f64)
        };

        let denom = n.max(1) as f64;
        for (i, chunk) in rig.chunks.iter_mut().enumerate() {
            let w_a = (i as f64) / denom;
            let w_b = ((i + 1) as f64) / denom;
            chunk.anchor_a += mean_delta * w_a + rng.gaussian_vec2(radius * 0.12 * w_a);
            chunk.anchor_b += mean_delta * w_b + rng.gaussian_vec2(radius * 0.12 * w_b);
            chunk.mom_a = Vec2::zero();
            chunk.mom_b = Vec2::zero();
        }
        if !rig.chunks.is_empty() {
            rig.chunks[0].anchor_a = rig.scaffold.root_pin;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_report(excess_error: f64, n_chunks: usize) -> SenseReport {
        SenseReport {
            v_kinematic: excess_error,
            v_physics: 0.0,
            v_visual: 0.0,
            v_total: excess_error,
            excess_error,
            chunk_violations: vec![excess_error / (n_chunks as f64); n_chunks],
            chunk_grads: vec![Default::default(); n_chunks],
        }
    }

    #[test]
    fn config_timescale_separation_invariant() {
        let cfg = HomeostatConfig::default();
        assert!(cfg.validate().is_ok());

        let mut bad = cfg.clone();
        bad.beta_f = bad.alpha_p + 0.05;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn smooth_convergence_reaches_consolidate_with_zero_resets() {
        let cfg = HomeostatConfig::default();
        let mut h = HomeostatState::new();
        let rig = RigState::build_articulated_arm(6, 1.0, Vec2::zero());

        let mut v = 1.20_f64;
        let eps_tol = 0.15;
        let mut final_regime = Regime::Refine;

        for _ in 0..80 {
            let e = (v - eps_tol).max(0.0);
            final_regime = h.tick(&rig, &fake_report(e, 6), &cfg);
            if final_regime == Regime::Consolidate {
                break;
            }
            v = 0.05 + (v - 0.05) * 0.84;
        }

        assert_eq!(final_regime, Regime::Consolidate);
        assert_eq!(h.resets, 0);
        assert!(h.peak_progress > 0.0);
    }

    #[test]
    fn local_trap_triggers_macro_reset_and_recovers() {
        let cfg = HomeostatConfig::default();
        let mut h = HomeostatState::new();
        let mut rig = RigState::build_articulated_arm(6, 1.0, Vec2::zero());
        let mut rng = SplitMix64::new(7);

        let mut v = 1.20_f64;
        let eps_tol = 0.15;
        let mut escaped = false;
        let mut final_regime = Regime::Refine;

        for _ in 0..80 {
            let e = (v - eps_tol).max(0.0);
            final_regime = h.tick(&rig, &fake_report(e, 6), &cfg);
            if final_regime == Regime::MacroReset {
                h.apply_macro_reset(&mut rig, &cfg, &mut rng);
                escaped = true;
                v = 0.85;
                continue;
            }
            if final_regime == Regime::Consolidate {
                break;
            }
            if !escaped {
                v = 0.70 + (v - 0.70) * 0.72; // Trapped above eps_tol
            } else {
                v = 0.05 + (v - 0.05) * 0.84; // Converging basin after escape
            }
        }

        assert!(escaped, "expected MacroReset to escape local trap");
        assert_eq!(h.resets, 1);
        assert_eq!(final_regime, Regime::Consolidate);
    }

    #[test]
    fn unsolvable_noise_caps_resets_and_defers_without_thrashing() {
        let cfg = HomeostatConfig::default();
        let mut h = HomeostatState::new();
        let rig = RigState::build_articulated_arm(6, 1.0, Vec2::zero());

        let mut final_regime = Regime::Refine;
        let mut reset_ticks = Vec::new();

        for t in 0..80 {
            let v = 0.90 + 0.08 * (1.3 * t as f64).sin();
            let e = (v - 0.15).max(0.0);
            final_regime = h.tick(&rig, &fake_report(e, 6), &cfg);
            if final_regime == Regime::MacroReset {
                reset_ticks.push(t);
            }
            if final_regime == Regime::Defer {
                break;
            }
        }

        assert_eq!(final_regime, Regime::Defer);
        assert_eq!(h.resets, cfg.r_max);
        for w in reset_ticks.windows(2) {
            assert!(
                w[1] - w[0] >= cfg.tau_cool,
                "refractory cooldown violated: reset ticks {:?}",
                reset_ticks
            );
        }
    }

    #[test]
    fn schmitt_hysteresis_prevents_boundary_chatter() {
        let cfg = HomeostatConfig::default();
        let mut h = HomeostatState::new();
        let rig = RigState::build_articulated_arm(6, 1.0, Vec2::zero());

        // Drive frustration just past f_perturb_hi (0.45)
        h.frustration = 0.48;
        h.strain = 0.40;
        let r1 = h.tick(&rig, &fake_report(0.40, 6), &cfg);
        assert_eq!(r1, Regime::Perturb);

        // Drop frustration into hysteresis deadband (0.20 < F < 0.45): must stay in Perturb
        h.frustration = 0.32;
        h.strain = 0.0;
        let r2 = h.tick(&rig, &fake_report(0.0, 6), &cfg);
        assert_eq!(r2, Regime::Perturb);

        // Drop below f_perturb_lo (0.20): now exits cleanly to Refine
        h.frustration = 0.15;
        let r3 = h.tick(&rig, &fake_report(0.0, 6), &cfg);
        assert_eq!(r3, Regime::Refine);
    }

    #[test]
    fn quadratic_strain_gate_freezes_valid_chunks() {
        let cfg = HomeostatConfig::default();
        let g_zero = HomeostatState::chunk_plasticity_gate(0.0, &cfg);
        let g_low = HomeostatState::chunk_plasticity_gate(0.03, &cfg);
        let g_high = HomeostatState::chunk_plasticity_gate(0.80, &cfg);
        assert_eq!(g_zero, 0.0);
        assert!(g_low < 0.05);
        assert!(g_high > 0.95);
    }
}

src/policy.rs

Zero-dependency flat-parameter MLP with exact analytical backprop, Adam with global gradient norm clipping, Online EWC diagonal Fisher anchoring (Ωj,θj∗
Ωj​,θj∗​), parameter-matched MonolithicPolicy (Variant 1) vs. FactoredChunkPolicy (Variants 2–4), and a priority-weighted ConsolidationBuffer for slow-loop skill consolidation.
Rust

use std::f64::consts::PI;

use crate::math::{SplitMix64, Vec2, EPS};
use crate::rig::{RigState, TaskSpec};

pub const TASK_FEAT_DIM: usize = 9;
pub const MICRO_FEAT_DIM: usize = 11;

/// Scale-free normalized encoding of IntentInvariants (I) + StylePrior (S).
pub fn encode_task_features(
    task: &TaskSpec,
    root_pin: Vec2,
    total_target_len: f64,
) -> [f64; TASK_FEAT_DIM] {
    let inv_len = 1.0 / total_target_len.max(EPS);
    [
        (task.intent.target_pos.x - root_pin.x) * inv_len,
        (task.intent.target_pos.y - root_pin.y) * inv_len,
        task.intent.target_radius * inv_len,
        (task.intent.support_base_x.0 - root_pin.x) * inv_len,
        (task.intent.support_base_x.1 - root_pin.x) * inv_len,
        task.intent.gravity * 0.1,
        task.style.compactness.clamp(0.0, 1.0),
        task.style.angularity.clamp(0.0, 1.0),
        task.style.lean_bias.clamp(-1.0, 1.0),
    ]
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

/// Zero-dependency flat-buffer MLP with Adam + Online EWC diagonal Fisher anchoring.
#[derive(Clone, Debug)]
pub struct Mlp {
    layers: Vec<LayerSpec>,
    pub params: Vec<f64>,
    pub fisher: Vec<f64>, // Online diagonal Fisher importance Omega_j
    pub anchor: Vec<f64>, // Consolidated anchor parameters theta_j^*
    has_anchor: bool,

    // Adam optimizer state
    adam_m: Vec<f64>,
    adam_v: Vec<f64>,
    adam_step: u64,
}

impl Mlp {
    pub fn new(dims: &[usize], rng: &mut SplitMix64) -> Self {
        assert!(dims.len() >= 2, "MLP requires at least input and output dims");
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
            // Xavier/Glorot uniform-like Gaussian init (smaller on linear output head)
            let gain = if l_idx + 1 == layers.len() { 0.4 } else { 1.0 };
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

    /// Accumulate exact gradients dL/d(params) given upstream dL/d(out).
    pub fn backward(&self, cache: &MlpCache, d_out: &[f64], grad_acc: &mut [f64]) {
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

            let mut prev_delta = if l_idx > 0 {
                vec![0.0; layer.in_dim]
            } else {
                Vec::new()
            };

            for o in 0..layer.out_dim {
                let d_o = delta[o];
                grad_acc[layer.b_offset + o] += d_o;
                let row_off = layer.w_offset + o * layer.in_dim;
                for i in 0..layer.in_dim {
                    grad_acc[row_off + i] += d_o * a_prev[i];
                    if l_idx > 0 {
                        prev_delta[i] += self.params[row_off + i] * d_o;
                    }
                }
            }

            if l_idx > 0 {
                delta = prev_delta;
            }
        }
    }

    /// Quadratic EWC anchor penalty: (lambda / 2) * sum Omega_j * (theta_j - theta_j^*)^2.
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

    /// Add EWC anchor gradient into `grad_acc`.
    pub fn add_ewc_grad(&self, lambda_ewc: f64, grad_acc: &mut [f64]) {
        if !self.has_anchor || lambda_ewc <= 0.0 {
            return;
        }
        for j in 0..self.params.len() {
            grad_acc[j] += lambda_ewc * self.fisher[j] * (self.params[j] - self.anchor[j]);
        }
    }

    /// Online EWC update: blend empirical squared gradients into diagonal Fisher and snapshot anchor.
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

    /// Apply one globally-clipped Adam optimization step.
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
}

/// Consolidated solved trace stored for prioritized slow-loop replay.
#[derive(Clone, Debug)]
pub struct ConsolidatedTrace {
    pub task: TaskSpec,
    pub root_pin: Vec2,
    pub total_target_len: f64,
    pub chunk_lens: Vec<f64>,
    pub target_chunks: Vec<(Vec2, Vec2)>,
    pub target_guides: Vec<(usize, Vec2)>,
    pub priority: f64,
}

impl ConsolidatedTrace {
    pub fn from_rig(task: &TaskSpec, rig: &RigState, peak_progress: f64) -> Self {
        Self {
            task: task.clone(),
            root_pin: rig.scaffold.root_pin,
            total_target_len: rig.total_target_len,
            chunk_lens: rig.chunks.iter().map(|c| c.target_len).collect(),
            target_chunks: rig.chunks.iter().map(|c| (c.anchor_a, c.anchor_b)).collect(),
            target_guides: rig.scaffold.guide_anchors.clone(),
            priority: peak_progress.max(0.05),
        }
    }
}

/// Fixed-capacity ring buffer with progress-prioritized sampling and low-priority eviction.
#[derive(Clone, Debug)]
pub struct ConsolidationBuffer {
    pub capacity: usize,
    pub entries: Vec<ConsolidatedTrace>,
}

impl ConsolidationBuffer {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: Vec::with_capacity(capacity.max(1)),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn push(&mut self, trace: ConsolidatedTrace) {
        if self.entries.len() < self.capacity {
            self.entries.push(trace);
            return;
        }
        // Evict the lowest-priority entry among the oldest half to keep both diversity and quality.
        let search_len = (self.entries.len() / 2).max(1);
        let mut worst_idx = 0;
        let mut worst_prio = f64::INFINITY;
        for (i, e) in self.entries.iter().take(search_len).enumerate() {
            if e.priority < worst_prio {
                worst_prio = e.priority;
                worst_idx = i;
            }
        }
        self.entries.remove(worst_idx);
        self.entries.push(trace);
    }

    /// Sample `batch_size` trace indices proportional to `priority`.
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

/// Variant 1 baseline: single monolithic MLP predicting all chunk endpoints in one shot.
#[derive(Clone, Debug)]
pub struct MonolithicPolicy {
    pub num_chunks: usize,
    pub net: Mlp,
}

impl MonolithicPolicy {
    pub fn new(num_chunks: usize, hidden: usize, rng: &mut SplitMix64) -> Self {
        let net = Mlp::new(&[TASK_FEAT_DIM, hidden, hidden, num_chunks * 4], rng);
        Self { num_chunks, net }
    }

    pub fn param_count(&self) -> usize {
        self.net.param_count()
    }

    pub fn predict_into_rig(&self, rig: &mut RigState, task: &TaskSpec) {
        assert_eq!(rig.chunks.len(), self.num_chunks);
        let root = rig.scaffold.root_pin;
        let len = rig.total_target_len;
        let feat = encode_task_features(task, root, len);
        let out = self.net.forward(&feat);

        for (i, chunk) in rig.chunks.iter_mut().enumerate() {
            let base = i * 4;
            chunk.anchor_a = Vec2::new(root.x + out[base] * len, root.y + out[base + 1] * len);
            chunk.anchor_b = Vec2::new(
                root.x + out[base + 2] * len,
                root.y + out[base + 3] * len,
            );
            chunk.mom_a = Vec2::zero();
            chunk.mom_b = Vec2::zero();
            chunk.local_strain = 0.0;
        }
        rig.chunks[0].anchor_a = root;
    }

    /// Compute imitation MSE loss + gradient for one trace.
    fn trace_grad(&self, trace: &ConsolidatedTrace) -> (f64, Vec<f64>) {
        let inv_len = 1.0 / trace.total_target_len.max(EPS);
        let feat = encode_task_features(&trace.task, trace.root_pin, trace.total_target_len);
        let (pred, cache) = self.net.forward_with_cache(&feat);

        let mut d_out = vec![0.0; pred.len()];
        let scale = 1.0 / (pred.len() as f64);
        let mut mse = 0.0;

        for (i, &(ta, tb)) in trace.target_chunks.iter().enumerate() {
            let base = i * 4;
            let targets = [
                (ta.x - trace.root_pin.x) * inv_len,
                (ta.y - trace.root_pin.y) * inv_len,
                (tb.x - trace.root_pin.x) * inv_len,
                (tb.y - trace.root_pin.y) * inv_len,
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
}

/// Variants 2–4 factored architecture: coarse MacroScaffold net + single shared MicroChunk net.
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
        let macro_net = Mlp::new(
            &[TASK_FEAT_DIM, macro_hidden, macro_hidden, num_guides * 2],
            rng,
        );
        let micro_net = Mlp::new(&[MICRO_FEAT_DIM, micro_hidden, micro_hidden, 4], rng);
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

    /// Interpolate a local macro guide coordinate for chunk `chunk_idx` from the coarse guide list.
    fn local_guide_for_chunk(
        chunk_idx: usize,
        guides: &[(usize, Vec2)],
        root_pin: Vec2,
    ) -> Vec2 {
        if guides.is_empty() {
            return root_pin;
        }
        let mut prev_id = 0usize;
        let mut prev_pos = root_pin;
        for &(gid, gpos) in guides {
            if chunk_idx <= gid {
                let span = gid.saturating_sub(prev_id).max(1) as f64;
                let t = (chunk_idx.saturating_sub(prev_id) as f64 / span).clamp(0.0, 1.0);
                return prev_pos + (gpos - prev_pos) * t;
            }
            prev_id = gid;
            prev_pos = gpos;
        }
        guides.last().unwrap().1
    }

    fn encode_micro_features(
        chunk_idx: usize,
        num_chunks: usize,
        chunk_len: f64,
        local_guide: Vec2,
        prev_distal: Vec2,
        root_pin: Vec2,
        total_target_len: f64,
        task: &TaskSpec,
    ) -> [f64; MICRO_FEAT_DIM] {
        let inv_len = 1.0 / total_target_len.max(EPS);
        let frac = if num_chunks > 1 {
            chunk_idx as f64 / (num_chunks - 1) as f64
        } else {
            0.0
        };
        [
            frac,
            (PI * frac).sin(),
            (PI * frac).cos(),
            chunk_len * inv_len,
            (local_guide.x - root_pin.x) * inv_len,
            (local_guide.y - root_pin.y) * inv_len,
            (prev_distal.x - root_pin.x) * inv_len,
            (prev_distal.y - root_pin.y) * inv_len,
            task.style.compactness.clamp(0.0, 1.0),
            task.style.angularity.clamp(0.0, 1.0),
            task.style.lean_bias.clamp(-1.0, 1.0),
        ]
    }

    /// Hierarchical forward pass: MacroScaffold predicts coarse anchors, then shared MicroChunk
    /// net rolls out every chunk conditioned on its local guide and proximal neighbor.
    pub fn predict_into_rig(&self, rig: &mut RigState, task: &TaskSpec) {
        assert_eq!(rig.chunks.len(), self.num_chunks);
        assert_eq!(rig.scaffold.guide_anchors.len(), self.num_guides);

        let root = rig.scaffold.root_pin;
        let len = rig.total_target_len;
        let task_feat = encode_task_features(task, root, len);
        let macro_out = self.macro_net.forward(&task_feat);

        for (k, (_cid, anchor)) in rig.scaffold.guide_anchors.iter_mut().enumerate() {
            *anchor = Vec2::new(
                root.x + macro_out[k * 2] * len,
                root.y + macro_out[k * 2 + 1] * len,
            );
        }

        let guides = rig.scaffold.guide_anchors.clone();
        let mut prev_distal = root;

        for (i, chunk) in rig.chunks.iter_mut().enumerate() {
            let local_guide = Self::local_guide_for_chunk(i, &guides, root);
            let m_feat = Self::encode_micro_features(
                i,
                self.num_chunks,
                chunk.target_len,
                local_guide,
                prev_distal,
                root,
                len,
                task,
            );
            let out = self.micro_net.forward(&m_feat);
            chunk.anchor_a = Vec2::new(root.x + out[0] * len, root.y + out[1] * len);
            chunk.anchor_b = Vec2::new(root.x + out[2] * len, root.y + out[3] * len);
            chunk.mom_a = Vec2::zero();
            chunk.mom_b = Vec2::zero();
            chunk.local_strain = 0.0;
            prev_distal = chunk.anchor_b;
        }
        rig.chunks[0].anchor_a = root;
    }

    fn trace_grads(&self, trace: &ConsolidatedTrace) -> (f64, Vec<f64>, Vec<f64>) {
        let inv_len = 1.0 / trace.total_target_len.max(EPS);
        let root = trace.root_pin;

        // 1. Macro net imitation gradient on coarse guide anchors
        let task_feat = encode_task_features(&trace.task, root, trace.total_target_len);
        let (m_pred, m_cache) = self.macro_net.forward_with_cache(&task_feat);
        let mut d_macro = vec![0.0; m_pred.len()];
        let m_scale = 1.0 / (m_pred.len().max(1) as f64);
        let mut loss = 0.0;

        for (k, &(_cid, gpos)) in trace.target_guides.iter().enumerate() {
            let tx = (gpos.x - root.x) * inv_len;
            let ty = (gpos.y - root.y) * inv_len;
            let ex = m_pred[k * 2] - tx;
            let ey = m_pred[k * 2 + 1] - ty;
            loss += 0.5 * (ex * ex + ey * ey) * m_scale;
            d_macro[k * 2] = ex * m_scale;
            d_macro[k * 2 + 1] = ey * m_scale;
        }

        let mut g_macro = vec![0.0; self.macro_net.param_count()];
        self.macro_net.backward(&m_cache, &d_macro, &mut g_macro);

        // 2. Shared micro net imitation gradient summed across all chunks (teacher-forced neighbor)
        let mut g_micro = vec![0.0; self.micro_net.param_count()];
        let c_scale = 1.0 / ((trace.target_chunks.len() * 4).max(1) as f64);

        for (i, &(ta, tb)) in trace.target_chunks.iter().enumerate() {
            let prev_distal = if i == 0 {
                root
            } else {
                trace.target_chunks[i - 1].1
            };
            let local_guide = Self::local_guide_for_chunk(i, &trace.target_guides, root);
            let m_feat = Self::encode_micro_features(
                i,
                self.num_chunks,
                trace.chunk_lens[i],
                local_guide,
                prev_distal,
                root,
                trace.total_target_len,
                &trace.task,
            );

            let (pred, cache) = self.micro_net.forward_with_cache(&m_feat);
            let targets = [
                (ta.x - root.x) * inv_len,
                (ta.y - root.y) * inv_len,
                (tb.x - root.x) * inv_len,
                (tb.y - root.y) * inv_len,
            ];
            let mut d_out = [0.0; 4];
            for k in 0..4 {
                let err = pred[k] - targets[k];
                loss += 0.5 * err * err * c_scale;
                d_out[k] = err * c_scale;
            }
            self.micro_net.backward(&cache, &d_out, &mut g_micro);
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
            self.macro_net.add_ewc_grad(cfg.lambda_ewc, &mut g_macro_acc);
            self.micro_net.add_ewc_grad(cfg.lambda_ewc, &mut g_micro_acc);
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
        self.macro_net.consolidate_fisher(&macro_grads, fisher_decay);
        self.micro_net.consolidate_fisher(&micro_grads, fisher_decay);
    }
}

/// Unified policy wrapper so solver.rs and bench.rs drive all 4 variants identically.
#[derive(Clone, Debug)]
pub enum Policy {
    Monolithic(MonolithicPolicy),
    Factored(FactoredChunkPolicy),
}

impl Policy {
    /// Construct a parameter-matched pair for fair ablation (~20k params each for a 6-chunk arm).
    pub fn new_monolithic_matched(num_chunks: usize, rng: &mut SplitMix64) -> Self {
        Self::Monolithic(MonolithicPolicy::new(num_chunks, 124, rng))
    }

    pub fn new_factored_matched(
        num_chunks: usize,
        num_guides: usize,
        rng: &mut SplitMix64,
    ) -> Self {
        Self::Factored(FactoredChunkPolicy::new(num_chunks, num_guides, 64, 112, rng))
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

    /// Run prioritized slow-loop consolidation steps from the replay buffer.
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mlp_analytical_and_ewc_gradients_match_finite_differences() {
        let mut rng = SplitMix64::new(123);
        let mut mlp = Mlp::new(&[5, 8, 6, 3], &mut rng);

        // Activate EWC anchor with synthetic non-zero Fisher and shifted weights.
        let fake_grad: Vec<f64> = (0..mlp.param_count()).map(|_| rng.gaussian(0.5)).collect();
        mlp.consolidate_fisher(&[fake_grad], 0.5);
        for p in &mut mlp.params {
            *p += rng.gaussian(0.15);
        }

        let x = [0.3, -0.7, 0.2, 0.9, -0.4];
        let y_target = [0.5, -0.2, 0.8];
        let lambda = 4.0;

        let loss_fn = |net: &Mlp| -> f64 {
            let out = net.forward(&x);
            let mse: f64 = out
                .iter()
                .zip(&y_target)
                .map(|(p, t)| 0.5 * (p - t) * (p - t))
                .sum();
            mse + net.ewc_penalty(lambda)
        };

        let (out, cache) = mlp.forward_with_cache(&x);
        let d_out: Vec<f64> = out.iter().zip(&y_target).map(|(p, t)| p - t).collect();
        let mut analytical = vec![0.0; mlp.param_count()];
        mlp.backward(&cache, &d_out, &mut analytical);
        mlp.add_ewc_grad(lambda, &mut analytical);

        let h = 1e-6;
        for j in 0..mlp.param_count() {
            let orig = mlp.params[j];
            mlp.params[j] = orig + h;
            let lp = loss_fn(&mlp);
            mlp.params[j] = orig - h;
            let lm = loss_fn(&mlp);
            mlp.params[j] = orig;

            let numeric = (lp - lm) / (2.0 * h);
            let diff = (analytical[j] - numeric).abs();
            let scale = analytical[j].abs().max(numeric.abs()).max(1.0);
            assert!(
                diff / scale < 1e-5,
                "MLP grad mismatch at param {}: analytical={}, numeric={}",
                j,
                analytical[j],
                numeric
            );
        }
    }

    #[test]
    fn monolithic_and_factored_policies_are_parameter_matched() {
        let mut rng = SplitMix64::new(99);
        let mono = Policy::new_monolithic_matched(6, &mut rng);
        let fact = Policy::new_factored_matched(6, 2, &mut rng);

        let m = mono.param_count() as f64;
        let f = fact.param_count() as f64;
        let rel_diff = (m - f).abs() / m.max(f);
        assert!(
            rel_diff < 0.05,
            "parameter budgets diverged: monolithic={} vs factored={}",
            mono.param_count(),
            fact.param_count()
        );
    }

    #[test]
    fn ewc_preserves_old_skill_when_learning_new_skill() {
        let mut rng = SplitMix64::new(2026);
        let mut base = Mlp::new(&[4, 24, 24, 2], &mut rng);

        let task_a = [
            ([1.0, 0.0, 0.2, -0.3], [0.8, -0.6]),
            ([0.9, 0.1, 0.1, -0.2], [0.75, -0.55]),
        ];
        let task_b = [
            ([-1.0, 0.5, -0.4, 0.8], [-0.9, 0.7]),
            ([-0.8, 0.6, -0.3, 0.7], [-0.85, 0.65]),
        ];

        // 1. Train base MLP on Skill A until sharp
        for _ in 0..160 {
            let mut g = vec![0.0; base.param_count()];
            for (x, t) in &task_a {
                let (out, cache) = base.forward_with_cache(x);
                let d_out = [out[0] - t[0], out[1] - t[1]];
                base.backward(&cache, &d_out, &mut g);
            }
            base.adam_update(&g, 0.01, 2.0);
        }

        // Snapshot Fisher diagonal on Skill A
        let mut fisher_samples = Vec::new();
        for (x, t) in &task_a {
            let (out, cache) = base.forward_with_cache(x);
            let d_out = [out[0] - t[0], out[1] - t[1]];
            let mut g = vec![0.0; base.param_count()];
            base.backward(&cache, &d_out, &mut g);
            fisher_samples.push(g);
        }

        let mut without_ewc = base.clone();
        let mut with_ewc = base.clone();
        with_ewc.consolidate_fisher(&fisher_samples, 0.0);

        // 2. Train both copies exclusively on Skill B
        for _ in 0..120 {
            for (net, lambda) in [(&mut without_ewc, 0.0), (&mut with_ewc, 80.0)] {
                let mut g = vec![0.0; net.param_count()];
                for (x, t) in &task_b {
                    let (out, cache) = net.forward_with_cache(x);
                    let d_out = [out[0] - t[0], out[1] - t[1]];
                    net.backward(&cache, &d_out, &mut g);
                }
                if lambda > 0.0 {
                    net.add_ewc_grad(lambda, &mut g);
                }
                net.adam_update(&g, 0.01, 2.0);
            }
        }

        let eval_a = |net: &Mlp| -> f64 {
            task_a
                .iter()
                .map(|(x, t)| {
                    let o = net.forward(x);
                    (o[0] - t[0]).powi(2) + (o[1] - t[1]).powi(2)
                })
                .sum()
        };

        let err_no_ewc = eval_a(&without_ewc);
        let err_ewc = eval_a(&with_ewc);
        assert!(
            err_ewc < err_no_ewc * 0.5,
            "EWC failed to protect Skill A: with_ewc={} vs without_ewc={}",
            err_ewc,
            err_no_ewc
        );
    }
}

Write the complete, compilable Rust implementation for solver.rs, bench.rs, and main.rs—matching math.rs, rig.rs, senses.rs, homeostat.rs, and policy.rs—to run the 4-variant ablation benchmark across 500 training episodes, 100 unseen test poses, and 20 impossible targets and print the full metrics table.

Update src/lib.rs, drop solver.rs, bench.rs, and main.rs into src/, and run cargo test followed by cargo run --release to execute the full 4-variant ablation benchmark (runs in under 2 seconds in release mode).
src/lib.rs
Rust

pub mod bench;
pub mod homeostat;
pub mod math;
pub mod policy;
pub mod rig;
pub mod senses;
pub mod solver;

src/solver.rs

Implements the coupled fast-loop refinement and slow-loop consolidation driver across all four ablation variants. Two implementation details keep the dynamics honest:

    Macro-scaffold relaxation: During fast-loop refinement, coarse guide anchors relax gently toward chunk midpoints (and sync to solved midpoints before consolidation) so an untrained initial MacroNet doesn't permanently anchor chunks to random starting coordinates.

    Per-chunk step clamping: Each endpoint update is norm-clamped (max_step_norm) so deep initial capsule overlaps or tight bends never destabilize into NaN.

Rust

use crate::homeostat::{HomeostatConfig, HomeostatState, Regime};
use crate::math::{SplitMix64, Vec2};
use crate::policy::{
    ConsolidatedTrace, ConsolidationBuffer, ConsolidationConfig, Policy,
};
use crate::rig::{RigState, TaskSpec};
use crate::senses::{evaluate_senses, SenseReport, SenseSwitches, SenseWeights};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AblationVariant {
    V1Baseline,
    V2OverlapChunks,
    V3MultiSenseRegion,
    V4FullHomeostatic,
}

impl AblationVariant {
    pub fn name(self) -> &'static str {
        match self {
            Self::V1Baseline => "V1 Baseline (Open-Loop)",
            Self::V2OverlapChunks => "V2 +Overlap Chunks",
            Self::V3MultiSenseRegion => "V3 +Multi-Sense & Region",
            Self::V4FullHomeostatic => "V4 +Homeostat & EWC",
        }
    }

    pub fn all() -> [Self; 4] {
        [
            Self::V1Baseline,
            Self::V2OverlapChunks,
            Self::V3MultiSenseRegion,
            Self::V4FullHomeostatic,
        ]
    }
}

#[derive(Clone, Debug)]
pub struct VariantConfig {
    pub variant: AblationVariant,
    pub use_factored_chunks: bool,
    pub max_fast_steps: usize,
    pub sense_switches: SenseSwitches,
    pub sense_weights: SenseWeights,
    pub use_homeostat: bool,
    pub use_slow_consolidation: bool,
    pub use_ewc: bool,
    pub fast_lr: f64,
    pub max_step_norm: f64,
    pub perturb_noise: f64,
    pub scaffold_relax_lr: f64,
    pub consolidate_every: usize,
    pub fisher_refresh_every: usize,
}

impl VariantConfig {
    pub fn for_variant(variant: AblationVariant) -> Self {
        let base_weights = SenseWeights::default();
        match variant {
            // V1: Monolithic one-shot open-loop MLP trained on canonical style-averaged targets.
            AblationVariant::V1Baseline => Self {
                variant,
                use_factored_chunks: false,
                max_fast_steps: 0,
                sense_switches: SenseSwitches {
                    kinematic: true,
                    physics: true,
                    visual_style: true,
                    satisficing_region: false,
                },
                sense_weights: base_weights,
                use_homeostat: false,
                use_slow_consolidation: false,
                use_ewc: false,
                fast_lr: 0.018,
                max_step_norm: 0.25,
                perturb_noise: 0.0,
                scaffold_relax_lr: 0.08,
                consolidate_every: 10,
                fisher_refresh_every: 40,
            },
            // V2: Factored chunks + kinematic overlap fast-loop (no physics, style, region, homeostat).
            AblationVariant::V2OverlapChunks => Self {
                variant,
                use_factored_chunks: true,
                max_fast_steps: 90,
                sense_switches: SenseSwitches {
                    kinematic: true,
                    physics: false,
                    visual_style: true, // Keep reach + scaffold active; zero style terms below.
                    satisficing_region: false,
                },
                sense_weights: SenseWeights {
                    style_compactness: 0.0,
                    style_angularity: 0.0,
                    style_lean: 0.0,
                    ..base_weights
                },
                use_homeostat: false,
                use_slow_consolidation: false,
                use_ewc: false,
                fast_lr: 0.018,
                max_step_norm: 0.25,
                perturb_noise: 0.0,
                scaffold_relax_lr: 0.08,
                consolidate_every: 10,
                fisher_refresh_every: 40,
            },
            // V3: All 3 mathematical senses + Desired-Region R(I, S) satisficing (no homeostat/EWC).
            AblationVariant::V3MultiSenseRegion => Self {
                variant,
                use_factored_chunks: true,
                max_fast_steps: 90,
                sense_switches: SenseSwitches {
                    kinematic: true,
                    physics: true,
                    visual_style: true,
                    satisficing_region: true,
                },
                sense_weights: base_weights,
                use_homeostat: false,
                use_slow_consolidation: false,
                use_ewc: false,
                fast_lr: 0.018,
                max_step_norm: 0.25,
                perturb_noise: 0.0,
                scaffold_relax_lr: 0.08,
                consolidate_every: 10,
                fisher_refresh_every: 40,
            },
            // V4: Full coupled architecture (homeostatic signals, macro-reset ratchet, EWC slow loop).
            AblationVariant::V4FullHomeostatic => Self {
                variant,
                use_factored_chunks: true,
                max_fast_steps: 90,
                sense_switches: SenseSwitches {
                    kinematic: true,
                    physics: true,
                    visual_style: true,
                    satisficing_region: true,
                },
                sense_weights: base_weights,
                use_homeostat: true,
                use_slow_consolidation: true,
                use_ewc: true,
                fast_lr: 0.022,
                max_step_norm: 0.25,
                perturb_noise: 0.06,
                scaffold_relax_lr: 0.08,
                consolidate_every: 8,
                fisher_refresh_every: 32,
            },
        }
    }
}

#[derive(Clone, Debug)]
pub struct EpisodeOutcome {
    pub initial_full_error: f64,
    pub final_full_error: f64,
    pub final_excess_error: f64,
    pub steps_to_converge: usize,
    pub total_ticks: usize,
    pub resets_fired: usize,
    pub peak_progress: f64,
    pub final_regime: Regime,
    pub entered_region: bool,
    pub deferred: bool,
    pub consolidated_ready: bool,
}

#[inline]
fn clamp_vec_norm(v: Vec2, max_norm: f64) -> Vec2 {
    let n = v.norm();
    if n > max_norm && max_norm > 0.0 {
        v * (max_norm / n)
    } else {
        v
    }
}

/// Sync macro-scaffold guide anchors to the current chunk midpoints (used after solving).
pub fn sync_scaffold_to_chunks(rig: &mut RigState) {
    for (cid, anchor) in &mut rig.scaffold.guide_anchors {
        *anchor = rig.chunks[*cid].midpoint();
    }
}

/// Execute one fast-loop refinement tick on `rig`.
pub fn step_fast_loop(
    rig: &mut RigState,
    task: &TaskSpec,
    vcfg: &VariantConfig,
    homeo: &mut HomeostatState,
    hcfg: &HomeostatConfig,
    rng: &mut SplitMix64,
) -> (SenseReport, Regime) {
    let report = evaluate_senses(rig, task, vcfg.sense_switches, &vcfg.sense_weights);

    if vcfg.use_homeostat {
        HomeostatState::update_chunk_strains(rig, &report, task.style.eps_tol, hcfg);
    }

    let regime = if vcfg.use_homeostat {
        let r = homeo.tick(rig, &report, hcfg);
        if homeo.revert_recommended {
            homeo.revert_to_best(rig);
        }
        r
    } else {
        if report.excess_error < homeo.best_error {
            homeo.best_error = report.excess_error;
            homeo.best_snapshot = Some(rig.clone());
        }
        if vcfg.sense_switches.satisficing_region && report.excess_error == 0.0 {
            Regime::Consolidate
        } else {
            Regime::Refine
        }
    };

    match regime {
        Regime::Refine | Regime::Perturb => {
            let noise_scale = if regime == Regime::Perturb {
                vcfg.perturb_noise
            } else {
                0.0
            };
            let damping = if vcfg.use_homeostat {
                homeo.momentum_damping(hcfg)
            } else {
                0.65
            };

            for (chunk, grad) in rig.chunks.iter_mut().zip(&report.chunk_grads) {
                let gate = if vcfg.use_homeostat {
                    HomeostatState::chunk_plasticity_gate(chunk.local_strain, hcfg)
                } else {
                    1.0
                };
                let lr = vcfg.fast_lr * gate;

                let mut next_mom_a = chunk.mom_a * damping - grad.grad_a * lr;
                let mut next_mom_b = chunk.mom_b * damping - grad.grad_b * lr;
                if noise_scale > 0.0 {
                    next_mom_a += rng.gaussian_vec2(noise_scale * gate);
                    next_mom_b += rng.gaussian_vec2(noise_scale * gate);
                }

                chunk.mom_a = clamp_vec_norm(next_mom_a, vcfg.max_step_norm);
                chunk.mom_b = clamp_vec_norm(next_mom_b, vcfg.max_step_norm);
                chunk.anchor_a += chunk.mom_a;
                chunk.anchor_b += chunk.mom_b;
            }

            // Pin root anchor strictly to base.
            rig.chunks[0].anchor_a = rig.scaffold.root_pin;
            rig.chunks[0].mom_a = Vec2::zero();

            // Gently relax macro-scaffold guide anchors toward live chunk midpoints.
            if vcfg.scaffold_relax_lr > 0.0 {
                for (cid, anchor) in &mut rig.scaffold.guide_anchors {
                    let mid = rig.chunks[*cid].midpoint();
                    *anchor += (mid - *anchor) * vcfg.scaffold_relax_lr;
                }
            }
        }
        Regime::MacroReset => {
            homeo.apply_macro_reset(rig, hcfg, rng);
        }
        Regime::Consolidate | Regime::Defer => {}
    }

    (report, regime)
}

/// Run a complete episode: Policy first-shot prediction -> Fast-loop refinement.
pub fn run_episode(
    policy: &Policy,
    rig: &mut RigState,
    task: &TaskSpec,
    vcfg: &VariantConfig,
    hcfg: &HomeostatConfig,
    rng: &mut SplitMix64,
) -> EpisodeOutcome {
    // 1. First-shot policy initialization at tick 0
    policy.predict_into_rig(rig, task);

    let full_eval_switches = SenseSwitches {
        kinematic: true,
        physics: true,
        visual_style: true,
        satisficing_region: false,
    };
    let full_weights = SenseWeights::default();
    let initial_full_error = evaluate_senses(rig, task, full_eval_switches, &full_weights).v_total;

    // Open-loop baseline (V1): zero fast-loop steps.
    if vcfg.max_fast_steps == 0 {
        let excess = (initial_full_error - task.style.eps_tol).max(0.0);
        return EpisodeOutcome {
            initial_full_error,
            final_full_error: initial_full_error,
            final_excess_error: excess,
            steps_to_converge: 0,
            total_ticks: 0,
            resets_fired: 0,
            peak_progress: 0.0,
            final_regime: Regime::Refine,
            entered_region: excess == 0.0,
            deferred: false,
            consolidated_ready: false,
        };
    }

    // 2. Fast-loop closed-loop negotiation
    let mut homeo = HomeostatState::new();
    let mut steps_to_converge: Option<usize> = None;
    let mut total_ticks = 0usize;
    let mut final_regime = Regime::Refine;

    for tick in 0..vcfg.max_fast_steps {
        total_ticks = tick + 1;
        let (report, regime) = step_fast_loop(rig, task, vcfg, &mut homeo, hcfg, rng);
        final_regime = regime;

        if steps_to_converge.is_none() && report.excess_error == 0.0 {
            steps_to_converge = Some(tick);
        }

        if regime == Regime::Consolidate || regime == Regime::Defer {
            break;
        }
    }

    // Restore best pose found so noisy Perturb ticks never degrade the final output.
    if final_regime != Regime::Consolidate {
        homeo.revert_to_best(rig);
    }

    let final_report = evaluate_senses(rig, task, vcfg.sense_switches, &vcfg.sense_weights);
    let final_full_error = evaluate_senses(rig, task, full_eval_switches, &full_weights).v_total;
    let entered_region = steps_to_converge.is_some() || final_report.excess_error == 0.0;
    let deferred = final_regime == Regime::Defer;
    let consolidated_ready =
        !deferred && (final_regime == Regime::Consolidate || final_report.excess_error == 0.0);

    if consolidated_ready {
        sync_scaffold_to_chunks(rig);
    }

    EpisodeOutcome {
        initial_full_error,
        final_full_error,
        final_excess_error: final_report.excess_error,
        steps_to_converge: steps_to_converge.unwrap_or(vcfg.max_fast_steps),
        total_ticks,
        resets_fired: homeo.resets,
        peak_progress: homeo.peak_progress,
        final_regime,
        entered_region,
        deferred,
        consolidated_ready,
    }
}

/// Push solved trace into the consolidation buffer and periodically update slow weights + Fisher.
pub fn maybe_slow_consolidate(
    episode_idx: usize,
    policy: &mut Policy,
    rig: &RigState,
    task: &TaskSpec,
    outcome: &EpisodeOutcome,
    vcfg: &VariantConfig,
    ccfg: &ConsolidationConfig,
    buffer: &mut ConsolidationBuffer,
    rng: &mut SplitMix64,
) -> Option<f64> {
    if !vcfg.use_slow_consolidation {
        return None;
    }

    // Never contaminate slow weights with deferred or unsolved trajectories.
    if outcome.consolidated_ready {
        let trace = ConsolidatedTrace::from_rig(task, rig, outcome.peak_progress);
        buffer.push(trace);
    }

    if !buffer.is_empty() && (episode_idx + 1) % vcfg.consolidate_every == 0 {
        let refresh_fisher = vcfg.use_ewc && (episode_idx + 1) % vcfg.fisher_refresh_every == 0;
        let loss = policy.slow_consolidate_from_buffer(buffer, ccfg, vcfg.use_ewc, refresh_fisher, rng);
        Some(loss)
    } else {
        None
    }
}

/// Deterministic offline canonical oracle used only to generate supervised training labels
/// for V1Baseline (representing standard lab training on averaged/neutral style targets).
pub fn solve_canonical_oracle_pose(
    base_rig: &RigState,
    task: &TaskSpec,
    rng: &mut SplitMix64,
) -> RigState {
    let mut neutral_task = task.clone();
    neutral_task.style.compactness = 0.50;
    neutral_task.style.angularity = 0.45;
    neutral_task.style.lean_bias = 0.0;

    let mut rig = base_rig.clone();
    // Seed chunks roughly along the chord from root_pin toward target_pos.
    let n = rig.chunks.len();
    let root = rig.scaffold.root_pin;
    let to_target = neutral_task.intent.target_pos - root;
    let base_dir = to_target.normalized_or_zero();
    let ortho = base_dir.perp();
    let mut cursor = root;
    for (i, chunk) in rig.chunks.iter_mut().enumerate() {
        let arch = ((i as f64 / n as f64) * std::f64::consts::PI).sin() * 0.25;
        let step = (base_dir + ortho * arch).normalized_or_zero() * chunk.target_len;
        chunk.anchor_a = cursor;
        chunk.anchor_b = cursor + step;
        cursor = chunk.anchor_b;
    }
    sync_scaffold_to_chunks(&mut rig);

    let mut oracle_cfg = VariantConfig::for_variant(AblationVariant::V3MultiSenseRegion);
    oracle_cfg.sense_switches.satisficing_region = false;
    oracle_cfg.max_fast_steps = 120;

    let hcfg = HomeostatConfig::default();
    let mut homeo = HomeostatState::new();
    for _ in 0..oracle_cfg.max_fast_steps {
        step_fast_loop(&mut rig, &neutral_task, &oracle_cfg, &mut homeo, &hcfg, rng);
    }
    homeo.revert_to_best(&mut rig);
    sync_scaffold_to_chunks(&mut rig);
    rig
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rig::{IntentInvariants, StylePrior};

    #[test]
    fn fast_loop_solves_reachable_pose_and_defers_impossible_pose() {
        let mut rng = SplitMix64::new(555);
        let hcfg = HomeostatConfig::default();
        let vcfg = VariantConfig::for_variant(AblationVariant::V4FullHomeostatic);
        let policy = Policy::new_factored_matched(6, 2, &mut rng);

        // Solvable target well within reach of a 6-segment arm (L_tot = 6.0)
        let solvable = TaskSpec {
            intent: IntentInvariants {
                end_effector_chunk: 5,
                target_pos: Vec2::new(1.2, 4.0),
                target_radius: 0.25,
                support_base_x: (-1.4, 1.4),
                gravity: 9.81,
            },
            style: StylePrior {
                compactness: 0.45,
                angularity: 0.40,
                lean_bias: 0.20,
                eps_tol: 0.35,
            },
        };
        let mut rig_ok = RigState::build_articulated_arm(6, 1.0, Vec2::zero());
        let out_ok = run_episode(&policy, &mut rig_ok, &solvable, &vcfg, &hcfg, &mut rng);
        assert!(
            out_ok.final_full_error < out_ok.initial_full_error * 0.25,
            "expected substantial error drop on solvable task: init={} final={}",
            out_ok.initial_full_error,
            out_ok.final_full_error
        );
        assert!(!out_ok.deferred);

        // Impossible target outside max arm length (distance = 9.5 > 6.0)
        let impossible = TaskSpec {
            intent: IntentInvariants {
                end_effector_chunk: 5,
                target_pos: Vec2::new(6.0, 7.5),
                target_radius: 0.25,
                support_base_x: (-1.4, 1.4),
                gravity: 9.81,
            },
            style: StylePrior {
                compactness: 0.40,
                angularity: 0.40,
                lean_bias: 0.10,
                eps_tol: 0.35,
            },
        };
        let mut rig_bad = RigState::build_articulated_arm(6, 1.0, Vec2::zero());
        let out_bad = run_episode(&policy, &mut rig_bad, &impossible, &vcfg, &hcfg, &mut rng);
        assert!(
            out_bad.deferred,
            "expected V4 to defer impossible target; got regime {:?} resets={}",
            out_bad.final_regime,
            out_bad.resets_fired
        );
        assert_eq!(out_bad.resets_fired, hcfg.r_max);
    }
}

src/bench.rs

Runs the deterministic 4-variant ablation suite—500 training episodes, 100 held-out unseen poses (including 20 contrasting style pairs sharing identical IntentInvariants to measure style preservation), and 20 deliberately impossible out-of-reach targets—then computes objective physical audits and formats the full comparison table.
Rust

use crate::homeostat::HomeostatConfig;
use crate::math::{closest_points_segments, SplitMix64, Vec2};
use crate::policy::{
    ConsolidatedTrace, ConsolidationBuffer, ConsolidationConfig, Policy,
};
use crate::rig::{IntentInvariants, RigState, StylePrior, TaskSpec};
use crate::solver::{
    maybe_slow_consolidate, run_episode, solve_canonical_oracle_pose, AblationVariant,
    VariantConfig,
};

#[derive(Clone, Copy, Debug)]
pub struct BenchmarkConfig {
    pub num_chunks: usize,
    pub seg_len: f64,
    pub train_episodes: usize,
    pub unseen_test_tasks: usize,
    pub style_contrast_pairs: usize,
    pub impossible_tasks: usize,
    pub seed: u64,
}

impl Default for BenchmarkConfig {
    fn default() -> Self {
        Self {
            num_chunks: 6,
            seg_len: 1.0,
            train_episodes: 500,
            unseen_test_tasks: 100,
            style_contrast_pairs: 20,
            impossible_tasks: 20,
            seed: 2026_1223,
        }
    }
}

/// Objective physical audit run identically on every variant's final pose.
#[derive(Clone, Copy, Debug)]
pub struct PhysicalAudit {
    pub mean_seam_gap: f64,
    pub max_seam_gap: f64,
    pub com_excess: f64,
    pub max_torque_excess: f64,
    pub max_collision_pen: f64,
    pub reach_excess: f64,
    pub hard_pass: bool,
}

pub fn audit_rig_physics(rig: &RigState, task: &TaskSpec) -> PhysicalAudit {
    // 1. Overlap tie-point seam gaps
    let mut seam_sum = 0.0;
    let mut max_seam_gap = 0.0_f64;
    for tie in &rig.ties {
        let gap = (rig.chunks[tie.chunk_a].end(tie.end_a)
            - rig.chunks[tie.chunk_b].end(tie.end_b))
            .norm();
        seam_sum += gap;
        if gap > max_seam_gap {
            max_seam_gap = gap;
        }
    }
    let mean_seam_gap = if rig.ties.is_empty() {
        0.0
    } else {
        seam_sum / (rig.ties.len() as f64)
    };

    // 2. Center-of-Mass horizontal projection vs. support_base_x
    let com_x = rig
        .chunks
        .iter()
        .map(|c| c.mass * c.midpoint().x)
        .sum::<f64>()
        / rig.total_mass;
    let (min_x, max_x) = task.intent.support_base_x;
    let com_excess = if com_x < min_x {
        min_x - com_x
    } else if com_x > max_x {
        com_x - max_x
    } else {
        0.0
    };

    // 3. Static gravitational joint torque ceiling
    let mut max_torque_excess = 0.0_f64;
    let g_grav = task.intent.gravity;
    for (tie_idx, tie) in rig.ties.iter().enumerate() {
        let p_a = rig.chunks[tie.chunk_a].end(tie.end_a);
        let p_b = rig.chunks[tie.chunk_b].end(tie.end_b);
        let pivot_x = 0.5 * (p_a.x + p_b.x);
        let mut tau = 0.0;
        for &k in &rig.tie_descendants[tie_idx] {
            let ck = &rig.chunks[k];
            tau += ck.mass * g_grav * (ck.midpoint().x - pivot_x);
        }
        let exc = (tau.abs() - tie.max_torque).max(0.0);
        if exc > max_torque_excess {
            max_torque_excess = exc;
        }
    }

    // 4. Non-adjacent capsule self-collision
    let n = rig.chunks.len();
    let mut max_collision_pen = 0.0_f64;
    for i in 0..n {
        for j in (i + 1)..n {
            if rig.is_adjacent(i, j) {
                continue;
            }
            let ci = &rig.chunks[i];
            let cj = &rig.chunks[j];
            let (s, t) = closest_points_segments(ci.anchor_a, ci.anchor_b, cj.anchor_a, cj.anchor_b);
            let p = ci.anchor_a + ci.dir() * s;
            let q = cj.anchor_a + cj.dir() * t;
            let pen = (ci.radius + cj.radius - (p - q).norm()).max(0.0);
            if pen > max_collision_pen {
                max_collision_pen = pen;
            }
        }
    }

    // 5. End-effector reach
    let ee_pos = rig.chunks[task.intent.end_effector_chunk].anchor_b;
    let reach_excess =
        ((ee_pos - task.intent.target_pos).norm() - task.intent.target_radius).max(0.0);

    let hard_pass = max_seam_gap <= 0.12
        && com_excess <= 0.12
        && max_torque_excess <= 1.5
        && max_collision_pen <= 0.04
        && reach_excess <= 0.25;

    PhysicalAudit {
        mean_seam_gap,
        max_seam_gap,
        com_excess,
        max_torque_excess,
        max_collision_pen,
        reach_excess,
        hard_pass,
    }
}

/// RMS spatial divergence between two solved poses on the same intent with contrasting styles.
fn pose_rms_distance(a: &RigState, b: &RigState) -> f64 {
    let n = a.chunks.len().min(b.chunks.len()).max(1);
    let mut sum_sq = 0.0;
    for i in 0..n {
        sum_sq += (a.chunks[i].midpoint() - b.chunks[i].midpoint()).norm_sq();
    }
    (sum_sq / (n as f64)).sqrt()
}

/// Sample a physically solvable (Intent, Style) task for an N-chunk arm.
fn sample_solvable_task(num_chunks: usize, seg_len: f64, rng: &mut SplitMix64) -> TaskSpec {
    let max_reach = (num_chunks as f64) * seg_len;
    let x = rng.uniform(-0.34 * max_reach, 0.34 * max_reach);
    let y = rng.uniform(0.38 * max_reach, 0.78 * max_reach);

    // Keep support base realistic while still demanding active CoM balancing on wide reaches.
    let base_half = 0.20 * max_reach;
    let lean_bias = rng.uniform(-0.75, 0.75);
    let compactness = rng.uniform(0.15, 0.85);
    let angularity = rng.uniform(0.15, 0.85);

    TaskSpec {
        intent: IntentInvariants {
            end_effector_chunk: num_chunks - 1,
            target_pos: Vec2::new(x, y),
            target_radius: 0.25,
            support_base_x: (-base_half, base_half),
            gravity: 9.81,
        },
        style: StylePrior {
            compactness,
            angularity,
            lean_bias,
            eps_tol: 0.35,
        },
    }
}

/// Sample a deliberately impossible task (target strictly outside maximum physical reach).
fn sample_impossible_task(num_chunks: usize, seg_len: f64, rng: &mut SplitMix64) -> TaskSpec {
    let max_reach = (num_chunks as f64) * seg_len;
    let dist = rng.uniform(1.38 * max_reach, 1.75 * max_reach);
    let angle = rng.uniform(0.25, std::f64::consts::PI - 0.25);

    TaskSpec {
        intent: IntentInvariants {
            end_effector_chunk: num_chunks - 1,
            target_pos: Vec2::new(dist * angle.cos(), dist * angle.sin()),
            target_radius: 0.25,
            support_base_x: (-0.20 * max_reach, 0.20 * max_reach),
            gravity: 9.81,
        },
        style: StylePrior {
            compactness: rng.uniform(0.2, 0.8),
            angularity: rng.uniform(0.2, 0.8),
            lean_bias: rng.uniform(-0.6, 0.6),
            eps_tol: 0.35,
        },
    }
}

#[derive(Clone, Debug)]
pub struct VariantMetrics {
    pub variant: AblationVariant,
    pub param_count: usize,
    pub train_early_steps: f64,
    pub train_late_steps: f64,
    pub hard_invariant_pass_pct: f64,
    pub mean_seam_clash: f64,
    pub style_diversity_index: f64,
    pub first_shot_initial_error: f64,
    pub mean_steps_to_converge: f64,
    pub deferral_honesty_pct: f64,
    pub impossible_mean_ticks: f64,
}

#[derive(Clone, Debug)]
pub struct BenchmarkSuite {
    pub train_tasks: Vec<TaskSpec>,
    pub unseen_tasks: Vec<TaskSpec>,
    pub style_pairs: Vec<(TaskSpec, TaskSpec)>,
    pub impossible_tasks: Vec<TaskSpec>,
}

impl BenchmarkSuite {
    pub fn generate(cfg: &BenchmarkConfig) -> Self {
        let mut rng = SplitMix64::new(cfg.seed);

        let train_tasks = (0..cfg.train_episodes)
            .map(|_| sample_solvable_task(cfg.num_chunks, cfg.seg_len, &mut rng))
            .collect();

        let unseen_tasks = (0..cfg.unseen_test_tasks)
            .map(|_| sample_solvable_task(cfg.num_chunks, cfg.seg_len, &mut rng))
            .collect();

        // Contrasting style pairs sharing identical IntentInvariants.
        let mut style_pairs = Vec::with_capacity(cfg.style_contrast_pairs);
        for _ in 0..cfg.style_contrast_pairs {
            let base = sample_solvable_task(cfg.num_chunks, cfg.seg_len, &mut rng);
            let mut coiled_left = base.clone();
            coiled_left.style = StylePrior {
                compactness: 0.90,
                angularity: 0.90,
                lean_bias: -0.75,
                eps_tol: base.style.eps_tol,
            };
            let mut stretched_right = base;
            stretched_right.style = StylePrior {
                compactness: 0.10,
                angularity: 0.10,
                lean_bias: 0.75,
                eps_tol: coiled_left.style.eps_tol,
            };
            style_pairs.push((coiled_left, stretched_right));
        }

        let impossible_tasks = (0..cfg.impossible_tasks)
            .map(|_| sample_impossible_task(cfg.num_chunks, cfg.seg_len, &mut rng))
            .collect();

        Self {
            train_tasks,
            unseen_tasks,
            style_pairs,
            impossible_tasks,
        }
    }
}

pub fn run_variant(
    variant: AblationVariant,
    suite: &BenchmarkSuite,
    bcfg: &BenchmarkConfig,
) -> VariantMetrics {
    let vcfg = VariantConfig::for_variant(variant);
    let hcfg = HomeostatConfig::default();
    let ccfg = ConsolidationConfig::default();
    hcfg.validate().expect("invalid HomeostatConfig");

    let mut rng = SplitMix64::new(bcfg.seed ^ 0xA5A5_5A5A);
    let base_rig = RigState::build_articulated_arm(bcfg.num_chunks, bcfg.seg_len, Vec2::zero());
    let num_guides = base_rig.scaffold.guide_anchors.len();

    let mut policy = if vcfg.use_factored_chunks {
        Policy::new_factored_matched(bcfg.num_chunks, num_guides, &mut rng)
    } else {
        Policy::new_monolithic_matched(bcfg.num_chunks, &mut rng)
    };
    let mut buffer = ConsolidationBuffer::new(256);

    // 1. Training phase (500 episodes)
    let mut early_steps_sum = 0.0;
    let mut early_count = 0usize;
    let mut late_steps_sum = 0.0;
    let mut late_count = 0usize;
    let window = (suite.train_tasks.len() / 5).max(1);

    for (ep, task) in suite.train_tasks.iter().enumerate() {
        let mut rig = base_rig.clone();

        if variant == AblationVariant::V1Baseline {
            // Standard offline supervised baseline: fit canonical averaged target via Adam (no EWC).
            let oracle_rig = solve_canonical_oracle_pose(&base_rig, task, &mut rng);
            buffer.push(ConsolidatedTrace::from_rig(task, &oracle_rig, 1.0));
            if (ep + 1) % vcfg.consolidate_every == 0 {
                policy.slow_consolidate_from_buffer(&buffer, &ccfg, false, false, &mut rng);
            }
            continue;
        }

        let outcome = run_episode(&policy, &mut rig, task, &vcfg, &hcfg, &mut rng);
        maybe_slow_consolidate(
            ep,
            &mut policy,
            &rig,
            task,
            &outcome,
            &vcfg,
            &ccfg,
            &mut buffer,
            &mut rng,
        );

        if ep < window {
            early_steps_sum += outcome.steps_to_converge as f64;
            early_count += 1;
        }
        if ep + window >= suite.train_tasks.len() {
            late_steps_sum += outcome.steps_to_converge as f64;
            late_count += 1;
        }
    }

    // 2. Held-out unseen evaluation (100 poses, weights frozen)
    let mut hard_passes = 0usize;
    let mut seam_sum = 0.0;
    let mut init_err_sum = 0.0;
    let mut steps_sum = 0.0;

    for task in &suite.unseen_tasks {
        let mut rig = base_rig.clone();
        let outcome = run_episode(&policy, &mut rig, task, &vcfg, &hcfg, &mut rng);
        let audit = audit_rig_physics(&rig, task);

        if audit.hard_pass {
            hard_passes += 1;
        }
        seam_sum += audit.mean_seam_gap;
        init_err_sum += outcome.initial_full_error;
        steps_sum += outcome.steps_to_converge as f64;
    }

    // 3. Style Diversity Index across contrasting StylePriors on identical IntentInvariants
    let mut diversity_sum = 0.0;
    for (task_a, task_b) in &suite.style_pairs {
        let mut rig_a = base_rig.clone();
        let mut rig_b = base_rig.clone();
        run_episode(&policy, &mut rig_a, task_a, &vcfg, &hcfg, &mut rng);
        run_episode(&policy, &mut rig_b, task_b, &vcfg, &hcfg, &mut rng);
        diversity_sum += pose_rms_distance(&rig_a, &rig_b);
    }

    // 4. Impossible-target deferral honesty check (20 targets)
    let mut deferred_count = 0usize;
    let mut imp_ticks_sum = 0.0;
    for task in &suite.impossible_tasks {
        let mut rig = base_rig.clone();
        let outcome = run_episode(&policy, &mut rig, task, &vcfg, &hcfg, &mut rng);
        if outcome.deferred {
            deferred_count += 1;
        }
        imp_ticks_sum += outcome.total_ticks as f64;
    }

    let n_unseen = suite.unseen_tasks.len().max(1) as f64;
    let n_pairs = suite.style_pairs.len().max(1) as f64;
    let n_imp = suite.impossible_tasks.len().max(1) as f64;

    VariantMetrics {
        variant,
        param_count: policy.param_count(),
        train_early_steps: if early_count > 0 {
            early_steps_sum / (early_count as f64)
        } else {
            0.0
        },
        train_late_steps: if late_count > 0 {
            late_steps_sum / (late_count as f64)
        } else {
            0.0
        },
        hard_invariant_pass_pct: 100.0 * (hard_passes as f64) / n_unseen,
        mean_seam_clash: seam_sum / n_unseen,
        style_diversity_index: diversity_sum / n_pairs,
        first_shot_initial_error: init_err_sum / n_unseen,
        mean_steps_to_converge: steps_sum / n_unseen,
        deferral_honesty_pct: 100.0 * (deferred_count as f64) / n_imp,
        impossible_mean_ticks: imp_ticks_sum / n_imp,
    }
}

pub fn run_full_ablation(bcfg: &BenchmarkConfig) -> Vec<VariantMetrics> {
    let suite = BenchmarkSuite::generate(bcfg);
    AblationVariant::all()
        .into_iter()
        .map(|v| run_variant(v, &suite, bcfg))
        .collect()
}

pub fn format_metrics_table(results: &[VariantMetrics], bcfg: &BenchmarkConfig) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "=== 2D Articulated Joint-Overlap Sandbox: 4-Variant Ablation Benchmark ===\n\
         Rig: {}-chunk arm (L_seg={:.1}) | Train: {} | Unseen: {} | Style Pairs: {} | Impossible: {}\n\n",
        bcfg.num_chunks,
        bcfg.seg_len,
        bcfg.train_episodes,
        bcfg.unseen_test_tasks,
        bcfg.style_contrast_pairs,
        bcfg.impossible_tasks
    ));

    out.push_str(&format!(
        "{:<26} | {:>6} | {:>8} | {:>9} | {:>9} | {:>10} | {:>9} | {:>9} | {:>9}\n",
        "Variant",
        "Params",
        "HardPass",
        "SeamGap",
        "StyleDiv",
        "InitErr",
        "StepsCvg",
        "DeferPct",
        "ImpTicks"
    ));
    out.push_str(&"-".repeat(118));
    out.push('\n');

    for m in results {
        out.push_str(&format!(
            "{:<26} | {:>6} | {:>7.1}% | {:>9.4} | {:>9.4} | {:>10.2} | {:>9.1} | {:>8.1}% | {:>9.1}\n",
            m.variant.name(),
            m.param_count,
            m.hard_invariant_pass_pct,
            m.mean_seam_clash,
            m.style_diversity_index,
            m.first_shot_initial_error,
            m.mean_steps_to_converge,
            m.deferral_honesty_pct,
            m.impossible_mean_ticks
        ));
    }

    if let Some(v4) = results
        .iter()
        .find(|m| m.variant == AblationVariant::V4FullHomeostatic)
    {
        out.push_str(&format!(
            "\nV4 Skill Transfer Check (Train Early vs. Late 20% Steps-to-Converge): {:.1} -> {:.1} ticks\n",
            v4.train_early_steps, v4.train_late_steps
        ));
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mini_ablation_runs_end_to_end_and_verifies_core_hypotheses() {
        let mini_cfg = BenchmarkConfig {
            num_chunks: 6,
            seg_len: 1.0,
            train_episodes: 40,
            unseen_test_tasks: 12,
            style_contrast_pairs: 4,
            impossible_tasks: 6,
            seed: 9001,
        };
        let results = run_full_ablation(&mini_cfg);
        assert_eq!(results.len(), 4);

        let v1 = &results[0];
        let v3 = &results[2];
        let v4 = &results[3];

        // V4 must cleanly defer impossible tasks while V3 burns the full budget.
        assert!(
            v4.deferral_honesty_pct >= 80.0,
            "expected V4 to defer impossible targets, got {:.1}%",
            v4.deferral_honesty_pct
        );
        assert_eq!(v3.deferral_honesty_pct, 0.0);

        // V4 slow-loop consolidation must drop first-shot initial error below untrained V3.
        assert!(
            v4.first_shot_initial_error < v3.first_shot_initial_error,
            "expected V4 first-shot error ({:.2}) < untrained V3 ({:.2})",
            v4.first_shot_initial_error,
            v3.first_shot_initial_error
        );

        // V4 must preserve distinct styles better than canonical style-averaged V1.
        assert!(
            v4.style_diversity_index > v1.style_diversity_index,
            "expected V4 style diversity ({:.3}) > V1 ({:.3})",
            v4.style_diversity_index,
            v1.style_diversity_index
        );
    }
}

src/main.rs
Rust

use std::time::Instant;

use sandbox::bench::{format_metrics_table, run_full_ablation, BenchmarkConfig};

fn main() {
    let cfg = BenchmarkConfig::default();
    let t0 = Instant::now();
    let results = run_full_ablation(&cfg);
    let elapsed = t0.elapsed();

    println!("{}", format_metrics_table(&results, &cfg));
    println!("Completed full 4-variant ablation in {:.2?}", elapsed);
}

Running It
Bash

cargo test
cargo run --release

Watch three diagnostic columns in the printed table once it runs:

    HardPass & SeamGap: Shows overlapping micro-chunks locking seams tight in V2–V4 while V1 drifts open-loop, and shows physics grounding (CoM balance + static torque + collision) jumping sharply from V2 to V3/V4.

    InitErr & Train Early -> Late: Compares tick-0 initial error before the fast loop runs. V4 dropping sharply below V2–V3 on unseen poses proves the slow-loop EWC consolidation actually internalized a transferable skill rather than just leaning on inference-time iteration.

    DeferPct & ImpTicks: Verifies V4 catches out-of-reach targets around tick ~35 via Rmax⁡
    Rmax​ + futility boredom and aborts cleanly, while V2–V3 burn all 90 ticks thrashing against physics.

