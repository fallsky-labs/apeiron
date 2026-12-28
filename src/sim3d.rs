//! Full 3D articulated physics, 20-chunk 5-finger grasping hand, strict black-box
//! 6-DOF BilinearJacobian (Cauchy IRLS + 6x6 damped Gauss-Newton + NeDO-DAT),
//! unmodified HomeostatState control, 3D Wall #2 unsupervised discovery, and
//! 3D isometric multi-view SVG export.

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};
use std::path::Path;
use std::time::Instant;

use crate::homeostat::{HomeostatConfig, HomeostatState, Regime};
use crate::math::{SplitMix64, Vec2, EPS};
use crate::policy::Mlp;
use crate::rig::{ChunkEnd, CollisionRule, FingerId, HandAnatomy, PhalanxKind, RigState};
use crate::senses::SenseReport;

// ============================================================================
// 1. True 3D Vector Algebra, Orthonormal Chunk Frame & Segment Closest Points
// ============================================================================

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub const fn zero() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        }
    }

    #[inline]
    pub fn dot(self, rhs: Self) -> f64 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    #[inline]
    pub fn cross(self, rhs: Self) -> Self {
        Self {
            x: self.y * rhs.z - self.z * rhs.y,
            y: self.z * rhs.x - self.x * rhs.z,
            z: self.x * rhs.y - self.y * rhs.x,
        }
    }

    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.dot(self)
    }

    #[inline]
    pub fn norm(self) -> f64 {
        self.norm_sq().sqrt()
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

    #[inline]
    pub fn get(self, idx: usize) -> f64 {
        match idx {
            0 => self.x,
            1 => self.y,
            _ => self.z,
        }
    }

    #[inline]
    pub fn set(&mut self, idx: usize, v: f64) {
        match idx {
            0 => self.x = v,
            1 => self.y = v,
            _ => self.z = v,
        }
    }
}

impl Add for Vec3 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl AddAssign for Vec3 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
    }
}

impl Sub for Vec3 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl SubAssign for Vec3 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
        self.z -= rhs.z;
    }
}

impl Mul<f64> for Vec3 {
    type Output = Self;
    #[inline]
    fn mul(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }
}

impl Div<f64> for Vec3 {
    type Output = Self;
    #[inline]
    fn div(self, s: f64) -> Self {
        Self::new(self.x / s, self.y / s, self.z / s)
    }
}

impl Neg for Vec3 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

#[inline]
fn gaussian_vec3(rng: &mut SplitMix64, std_dev: f64) -> Vec3 {
    Vec3::new(
        rng.gaussian(std_dev),
        rng.gaussian(std_dev),
        rng.gaussian(std_dev),
    )
}

#[inline]
fn unit_vec3(rng: &mut SplitMix64) -> Vec3 {
    let mut v = gaussian_vec3(rng, 1.0);
    if v.norm_sq() < EPS {
        v = Vec3::new(0.0, 1.0, 0.0);
    }
    v.normalized_or_zero()
}

/// Rodrigues rotation of vector `v` around unit axis `axis` by `angle` radians.
#[inline]
pub fn rotate_around_axis(v: Vec3, axis: Vec3, angle: f64) -> Vec3 {
    let k = axis.normalized_or_zero();
    if k.norm_sq() < EPS {
        return v;
    }
    let (s, c) = angle.sin_cos();
    v * c + k.cross(v) * s + k * (k.dot(v) * (1.0 - c))
}

/// Orthonormal right-handed 3D frame `(u, v, w)` aligned with a chunk's bone axis.
#[derive(Clone, Copy, Debug)]
pub struct ChunkFrame3D {
    pub u: Vec3, // Unit axial vector (proximal -> distal)
    pub v: Vec3, // Orthogonal axis 1
    pub w: Vec3, // Orthogonal axis 2 = u x v
}

impl ChunkFrame3D {
    /// Builds an initial right-handed orthonormal frame `(u, v, w)` aligned with `chunk`'s axis.
    pub fn from_chunk(chunk: &MicroChunk3D) -> Self {
        let d = chunk.dir();
        let u = if d.norm_sq() > EPS {
            d.normalized_or_zero()
        } else {
            Vec3::new(0.0, 1.0, 0.0)
        };
        let ref_axis = if u.x.abs() < 0.85 {
            Vec3::new(1.0, 0.0, 0.0)
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        };
        let w = u.cross(ref_axis).normalized_or_zero();
        let v = w.cross(u).normalized_or_zero();
        Self { u, v, w }
    }

    /// Parallel-transports `prev` along the minimal-twist geodesic on `S^2` so its axial
    /// vector aligns with `new_u`, avoiding axis-selection flips across `|u.x| = 0.85`.
    #[must_use]
    pub fn transport_from(prev: &Self, new_u: Vec3) -> Self {
        let u = if new_u.norm_sq() > EPS {
            new_u.normalized_or_zero()
        } else {
            prev.u
        };
        let denom = 1.0 + prev.u.dot(u);
        let v_raw = if denom >= 1e-6 {
            prev.v - (prev.u + u) * (u.dot(prev.v) / denom)
        } else {
            // Antipodal fallback (u ≈ -prev.u): retain prev.v to avoid 0/0 division.
            prev.v
        };
        let v_ortho = v_raw - u * v_raw.dot(u);
        let v = if v_ortho.norm_sq() > EPS {
            v_ortho.normalized_or_zero()
        } else {
            let ref_axis = if u.x.abs() < 0.85 {
                Vec3::new(1.0, 0.0, 0.0)
            } else {
                Vec3::new(0.0, 0.0, 1.0)
            };
            ref_axis.cross(u).normalized_or_zero()
        };
        let w = u.cross(v);
        Self { u, v, w }
    }

    #[inline]
    pub fn world_to_local(self, vec: Vec3) -> Vec3 {
        Vec3::new(vec.dot(self.u), vec.dot(self.v), vec.dot(self.w))
    }

    #[inline]
    pub fn local_to_world(self, local: Vec3) -> Vec3 {
        self.u * local.x + self.v * local.y + self.w * local.z
    }
}

/// Exact 3D segment-to-segment closest parameters `(s, t) in [0, 1]^2` minimizing
/// `||P(s) - Q(t)||^2`, where `P(s) = p1 + s * (q1 - p1)` and `Q(t) = p2 + t * (q2 - p2)`.
pub fn closest_points_segments_3d(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (f64, f64) {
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
        // Parallel/collinear 3D segments: choose midpoint of overlapping projection interval.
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

/// Exact projection of upstream gradient `g` onto the unit vector map `hat(d) = d / ||d||`:
/// `dL/dd = (g - (g . hat) * hat) / ||d||`.
#[inline]
fn unit_vec_grad_proj(d: Vec3, g_hat: Vec3) -> Vec3 {
    let n = d.norm();
    if n <= 1e-9 {
        return Vec3::zero();
    }
    let hat = d / n;
    (g_hat - hat * g_hat.dot(hat)) / n
}

// ============================================================================
// 2. 3D Articulated Rig, 20-Chunk 5-Finger Hand & Task Specifications
// ============================================================================

#[derive(Clone, Debug)]
pub struct MicroChunk3D {
    pub id: usize,
    pub anchor_a: Vec3,
    pub anchor_b: Vec3,
    pub target_len: f64,
    pub mass: f64,
    pub radius: f64,
    pub mom_a: Vec3,
    pub mom_b: Vec3,
    pub local_strain: f64,
}

impl MicroChunk3D {
    pub fn new(
        id: usize,
        anchor_a: Vec3,
        anchor_b: Vec3,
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
            mom_a: Vec3::zero(),
            mom_b: Vec3::zero(),
            local_strain: 0.0,
        }
    }

    #[inline]
    pub fn end(&self, which: ChunkEnd) -> Vec3 {
        match which {
            ChunkEnd::Proximal => self.anchor_a,
            ChunkEnd::Distal => self.anchor_b,
        }
    }

    #[inline]
    pub fn dir(&self) -> Vec3 {
        self.anchor_b - self.anchor_a
    }

    #[inline]
    pub fn midpoint(&self) -> Vec3 {
        (self.anchor_a + self.anchor_b) * 0.5
    }
}

/// 3D horizontal tie-point with joint cone (`[min_bend, max_bend]`), optional signed
/// flexion/hinge scalar triple-product bound `(hat_p x hat_c) . hinge_axis in [min_hinge, max_hinge]`,
/// and 3D cantilevered static torque bound `||tau||_3 <= max_torque`.
#[derive(Clone, Copy, Debug)]
pub struct OverlapTiePoint3D {
    pub chunk_a: usize,
    pub end_a: ChunkEnd,
    pub chunk_b: usize,
    pub end_b: ChunkEnd,
    pub min_bend: f64, // Radians in [0, PI]
    pub max_bend: f64, // Radians in [0, PI]
    /// Anatomical hinge axis (unit vector) for signed flexion bound `(hat_p x hat_c) . hinge_axis`.
    pub hinge_axis: Vec3,
    pub min_hinge: f64,
    pub max_hinge: f64,
    pub max_torque: f64,
}

#[derive(Clone, Debug)]
pub struct MacroScaffold3D {
    pub root_pin: Vec3,
    pub guide_anchors: Vec<(usize, Vec3)>,
}

#[derive(Clone, Copy, Debug)]
pub struct PointTarget3D {
    pub chunk_id: usize,
    pub end: ChunkEnd,
    pub pos: Vec3,
    pub radius: f64,
    pub weight: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct PinchTarget3D {
    pub chunk_a: usize,
    pub end_a: ChunkEnd,
    pub chunk_b: usize,
    pub end_b: ChunkEnd,
    pub target_gap: f64,
    pub gap_tol: f64,
    pub anchor: Option<(Vec3, f64)>,
    pub weight: f64,
}

#[derive(Clone, Debug)]
pub struct ObjectGripTarget3D {
    pub center: Vec3,
    pub radius: f64,
    pub contact_chunks: Vec<(usize, ChunkEnd)>,
    pub contact_tol: f64,
    pub closure_tol: f64,
    pub contact_weight: f64,
    pub closure_weight: f64,
    pub penetration_weight: f64,
}

#[derive(Clone, Debug)]
pub struct IntentInvariants3D {
    pub point_targets: Vec<PointTarget3D>,
    pub pinch_targets: Vec<PinchTarget3D>,
    pub object_grip: Option<ObjectGripTarget3D>,
    /// 2D ground-plane support polygon bounds `(min_x, max_x)` and `(min_z, max_z)`.
    pub support_base_x: (f64, f64),
    pub support_base_z: (f64, f64),
    pub gravity: f64,
    pub tilt_x: f64,
    pub tilt_z: f64,
}

impl IntentInvariants3D {
    /// Tilted 3D gravity vector pointing downward (`g_y < 0`).
    #[inline]
    pub fn gravity_vec(&self) -> Vec3 {
        let tx = self.tilt_x.clamp(-0.55, 0.55);
        let tz = self.tilt_z.clamp(-0.55, 0.55);
        let g_hat =
            Vec3::new(tx.sin(), -(tx.cos() * tz.cos()).max(0.25), tz.sin()).normalized_or_zero();
        g_hat * self.gravity
    }
}

#[derive(Clone, Copy, Debug)]
pub struct StylePrior3D {
    pub compactness: f64,
    pub angularity: f64,
    pub lean_bias: f64,
}

impl Default for StylePrior3D {
    fn default() -> Self {
        Self {
            compactness: 0.45,
            angularity: 0.45,
            lean_bias: 0.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TaskSpec3D {
    pub name: String,
    pub intent: IntentInvariants3D,
    pub style: StylePrior3D,
    pub eps_tol: f64,
}

#[derive(Clone, Debug)]
pub struct RigState3D {
    pub chunks: Vec<MicroChunk3D>,
    pub ties: Vec<OverlapTiePoint3D>,
    pub scaffold: MacroScaffold3D,
    pub total_mass: f64,
    pub total_target_len: f64,
    pub spatial_span: f64,
    pub rest_chunks: Vec<(Vec3, Vec3)>,
    pub rest_frames: Vec<ChunkFrame3D>,
    pub rest_guides: Vec<(usize, Vec3)>,
    pub adjacent: Vec<bool>,
    pub collision_rules: Vec<CollisionRule>,
    pub parent_chunk: Vec<Option<usize>>,
    pub topo_order: Vec<usize>,
    pub chunk_depth: Vec<usize>,
    pub is_leaf: Vec<bool>,
    pub tie_descendants: Vec<Vec<usize>>,
}

impl RigState3D {
    pub fn new(
        chunks: Vec<MicroChunk3D>,
        ties: Vec<OverlapTiePoint3D>,
        scaffold: MacroScaffold3D,
    ) -> Self {
        let n = chunks.len();
        let total_mass = chunks.iter().map(|c| c.mass).sum::<f64>().max(EPS);
        let total_target_len = chunks.iter().map(|c| c.target_len).sum::<f64>().max(EPS);
        let root = scaffold.root_pin;
        let rest_chunks: Vec<(Vec3, Vec3)> = chunks
            .iter()
            .map(|c| (c.anchor_a - root, c.anchor_b - root))
            .collect();
        let rest_frames: Vec<ChunkFrame3D> = chunks.iter().map(ChunkFrame3D::from_chunk).collect();
        let rest_guides: Vec<(usize, Vec3)> = scaffold
            .guide_anchors
            .iter()
            .map(|&(id, pos)| (id, pos - root))
            .collect();

        let mut adjacent = vec![false; n * n];
        let mut adj_list = vec![Vec::<usize>::new(); n];
        for t in &ties {
            adjacent[t.chunk_a * n + t.chunk_b] = true;
            adjacent[t.chunk_b * n + t.chunk_a] = true;
            adj_list[t.chunk_a].push(t.chunk_b);
            adj_list[t.chunk_b].push(t.chunk_a);
        }

        let mut collision_rules = vec![
            CollisionRule::Collide {
                extra_margin: 0.0,
                stiffness_scale: 1.0,
            };
            n * n
        ];
        for i in 0..n {
            collision_rules[i * n + i] = CollisionRule::Ignore;
        }
        for t in &ties {
            collision_rules[t.chunk_a * n + t.chunk_b] = CollisionRule::Ignore;
            collision_rules[t.chunk_b * n + t.chunk_a] = CollisionRule::Ignore;
        }

        // BFS tree orientation from chunk 0 (root wrist).
        let mut visited = vec![false; n];
        let mut parent_chunk = vec![None; n];
        let mut chunk_depth = vec![0usize; n];
        let mut topo_order = Vec::with_capacity(n);
        let mut queue = VecDeque::new();
        visited[0] = true;
        queue.push_back(0usize);
        while let Some(u) = queue.pop_front() {
            topo_order.push(u);
            for &v in &adj_list[u] {
                if !visited[v] {
                    visited[v] = true;
                    parent_chunk[v] = Some(u);
                    chunk_depth[v] = chunk_depth[u] + 1;
                    queue.push_back(v);
                }
            }
        }

        let mut has_child = vec![false; n];
        for p in parent_chunk.iter().flatten() {
            has_child[*p] = true;
        }
        let is_leaf: Vec<bool> = has_child.into_iter().map(|c| !c).collect();

        // Spatial span = max chain length from root.
        let mut dist = vec![0.0_f64; n];
        let mut spatial_span = 0.0_f64;
        for &u in &topo_order {
            let p_dist = parent_chunk[u].map_or(0.0, |p| dist[p]);
            dist[u] = p_dist + chunks[u].target_len;
            spatial_span = spatial_span.max(dist[u]);
        }

        // Descendant sets for each tie-point's child subtree (used in 3D torque).
        let mut children_list = vec![Vec::<usize>::new(); n];
        for (c, p_opt) in parent_chunk.iter().enumerate() {
            if let Some(p) = *p_opt {
                children_list[p].push(c);
            }
        }
        let mut tie_descendants = Vec::with_capacity(ties.len());
        for t in &ties {
            let child = if chunk_depth[t.chunk_a] <= chunk_depth[t.chunk_b] {
                t.chunk_b
            } else {
                t.chunk_a
            };
            let mut desc = Vec::new();
            let mut stk = vec![child];
            while let Some(u) = stk.pop() {
                desc.push(u);
                for &ch in &children_list[u] {
                    stk.push(ch);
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
            spatial_span,
            rest_chunks,
            rest_frames,
            rest_guides,
            adjacent,
            collision_rules,
            parent_chunk,
            topo_order,
            chunk_depth,
            is_leaf,
            tie_descendants,
        }
    }

    /// Returns the smooth `S^2` parallel-transported frame for chunk `cid`,
    /// anchored to its canonical rest-pose frame.
    #[inline]
    #[must_use]
    pub fn chunk_frame(&self, cid: usize) -> ChunkFrame3D {
        ChunkFrame3D::transport_from(&self.rest_frames[cid], self.chunks[cid].dir())
    }

    pub fn reset_to_rest(&mut self) {
        let root = self.scaffold.root_pin;
        for (chunk, &(ra, rb)) in self.chunks.iter_mut().zip(&self.rest_chunks) {
            chunk.anchor_a = root + ra;
            chunk.anchor_b = root + rb;
            chunk.mom_a = Vec3::zero();
            chunk.mom_b = Vec3::zero();
            chunk.local_strain = 0.0;
        }
        for ((_, anchor), &(_, rg)) in self
            .scaffold
            .guide_anchors
            .iter_mut()
            .zip(&self.rest_guides)
        {
            *anchor = root + rg;
        }
    }

    #[inline]
    pub fn collision_rule(&self, i: usize, j: usize) -> CollisionRule {
        let n = self.chunks.len();
        self.collision_rules[i * n + j]
    }

    pub fn set_collision_rule(&mut self, i: usize, j: usize, rule: CollisionRule) {
        let n = self.chunks.len();
        self.collision_rules[i * n + j] = rule;
        self.collision_rules[j * n + i] = rule;
    }

    /// Build a true 3D 20-chunk anthropomorphic 5-finger hand with a real 3D palmar arch
    /// and a Thumb rotated into a genuine 3D opposition plane along +Z so Thumb truly opposes
    /// Index, Middle, Ring, and Pinky across a 3D sphere or precision pinch!
    pub fn build_hand_3d(scale: f64, root_pin: Vec3) -> (Self, HandAnatomy) {
        assert!(scale > 0.0, "hand scale must be strictly positive");

        type PhalanxSpec3D = (PhalanxKind, f64, f64, f64, f64, f64, f64, f64, f64);

        struct FingerSpec3D {
            id: FingerId,
            /// Base direction in wrist-centered coords (will be normalized).
            mc_dir: [f64; 3],
            /// Bend angle window around mc_dir at CMC joint (radians).
            cmc_min_bend: f64,
            cmc_max_bend: f64,
            cmc_max_torque: f64,
            mc_len: f64,
            mc_mass: f64,
            mc_radius: f64,
            /// Flexion curl axis (fingers curl toward +Z around -X/+X; thumb curls across toward -X/-Z).
            hinge_axis: [f64; 3],
            /// (PhalanxKind, len, mass, radius, min_bend, max_bend, min_hinge, max_hinge, max_torque)
            phalanges: &'static [PhalanxSpec3D],
        }

        // In our right-handed 3D frame:
        //   +Y = distal (wrist -> knuckles -> fingertips)
        //   +X = radial (thumb side; pinky is -X)
        //   +Z = palmar (front of palm; thumb opposes forward along +Z!)
        const SPECS: [FingerSpec3D; 5] = [
            // Thumb: genuinely rotated forward into the +Z opposition plane!
            FingerSpec3D {
                id: FingerId::Thumb,
                mc_dir: [0.58, 0.56, 0.59],
                cmc_min_bend: 0.45,
                cmc_max_bend: 1.55,
                cmc_max_torque: 24.0,
                mc_len: 0.80,
                mc_mass: 0.72,
                mc_radius: 0.115,
                hinge_axis: [0.35, -0.78, 0.52],
                phalanges: &[
                    (
                        PhalanxKind::Proximal,
                        0.68,
                        0.44,
                        0.105,
                        0.02,
                        1.35,
                        -0.65,
                        1.0,
                        14.0,
                    ),
                    (
                        PhalanxKind::Distal,
                        0.54,
                        0.28,
                        0.092,
                        0.02,
                        1.45,
                        -0.65,
                        1.0,
                        6.0,
                    ),
                ],
            },
            // Index: palmar arch slight +Z, curls forward (+Z) around +X axis.
            FingerSpec3D {
                id: FingerId::Index,
                mc_dir: [0.34, 0.94, 0.05],
                cmc_min_bend: 0.08,
                cmc_max_bend: 0.75,
                cmc_max_torque: 28.0,
                mc_len: 1.15,
                mc_mass: 0.82,
                mc_radius: 0.105,
                hinge_axis: [1.0, 0.0, 0.0],
                phalanges: &[
                    (
                        PhalanxKind::Proximal,
                        0.74,
                        0.42,
                        0.092,
                        0.02,
                        1.45,
                        -0.65,
                        1.0,
                        15.0,
                    ),
                    (
                        PhalanxKind::Middle,
                        0.48,
                        0.27,
                        0.082,
                        0.02,
                        1.50,
                        -0.65,
                        1.0,
                        8.5,
                    ),
                    (
                        PhalanxKind::Distal,
                        0.36,
                        0.18,
                        0.072,
                        0.02,
                        1.45,
                        -0.65,
                        1.0,
                        4.5,
                    ),
                ],
            },
            // Middle: keystone of the 3D palmar arch (slightly dorsal z = -0.05).
            FingerSpec3D {
                id: FingerId::Middle,
                mc_dir: [0.06, 0.99, -0.04],
                cmc_min_bend: 0.02,
                cmc_max_bend: 0.65,
                cmc_max_torque: 30.0,
                mc_len: 1.22,
                mc_mass: 0.88,
                mc_radius: 0.105,
                hinge_axis: [1.0, 0.0, 0.0],
                phalanges: &[
                    (
                        PhalanxKind::Proximal,
                        0.82,
                        0.46,
                        0.095,
                        0.02,
                        1.45,
                        -0.65,
                        1.0,
                        16.0,
                    ),
                    (
                        PhalanxKind::Middle,
                        0.52,
                        0.29,
                        0.085,
                        0.02,
                        1.50,
                        -0.65,
                        1.0,
                        9.0,
                    ),
                    (
                        PhalanxKind::Distal,
                        0.38,
                        0.20,
                        0.075,
                        0.02,
                        1.45,
                        -0.65,
                        1.0,
                        4.8,
                    ),
                ],
            },
            // Ring: moderate ulnar fan with gentle palmar arch (+Z = 0.04).
            FingerSpec3D {
                id: FingerId::Ring,
                mc_dir: [-0.22, 0.97, 0.05],
                cmc_min_bend: 0.05,
                cmc_max_bend: 0.72,
                cmc_max_torque: 28.0,
                mc_len: 1.14,
                mc_mass: 0.78,
                mc_radius: 0.100,
                hinge_axis: [1.0, 0.0, 0.0],
                phalanges: &[
                    (
                        PhalanxKind::Proximal,
                        0.76,
                        0.42,
                        0.090,
                        0.02,
                        1.45,
                        -0.65,
                        1.0,
                        15.0,
                    ),
                    (
                        PhalanxKind::Middle,
                        0.48,
                        0.27,
                        0.080,
                        0.02,
                        1.50,
                        -0.65,
                        1.0,
                        8.5,
                    ),
                    (
                        PhalanxKind::Distal,
                        0.35,
                        0.18,
                        0.070,
                        0.02,
                        1.45,
                        -0.65,
                        1.0,
                        4.5,
                    ),
                ],
            },
            // Pinky: widest ulnar cupping into the 3D palmar arch (+Z = 0.16).
            FingerSpec3D {
                id: FingerId::Pinky,
                mc_dir: [-0.46, 0.87, 0.17],
                cmc_min_bend: 0.15,
                cmc_max_bend: 0.95,
                cmc_max_torque: 24.0,
                mc_len: 1.00,
                mc_mass: 0.68,
                mc_radius: 0.095,
                hinge_axis: [1.0, 0.0, 0.0],
                phalanges: &[
                    (
                        PhalanxKind::Proximal,
                        0.62,
                        0.35,
                        0.082,
                        0.02,
                        1.45,
                        -0.65,
                        1.0,
                        12.5,
                    ),
                    (
                        PhalanxKind::Middle,
                        0.40,
                        0.22,
                        0.072,
                        0.02,
                        1.50,
                        -0.65,
                        1.0,
                        7.5,
                    ),
                    (
                        PhalanxKind::Distal,
                        0.32,
                        0.14,
                        0.065,
                        0.02,
                        1.45,
                        -0.65,
                        1.0,
                        4.0,
                    ),
                ],
            },
        ];

        let mut chunks = Vec::with_capacity(20);
        let mut ties = Vec::with_capacity(19);
        let mut chunk_meta = Vec::with_capacity(20);

        let carpal_hub = root_pin + Vec3::new(0.0, 0.45 * scale, 0.0);
        chunks.push(MicroChunk3D::new(
            0,
            root_pin,
            carpal_hub,
            0.45 * scale,
            1.80,
            0.17 * scale,
        ));
        chunk_meta.push(crate::rig::ChunkAnatomy {
            finger: None,
            kind: PhalanxKind::WristBase,
        });

        let mut metacarpals = [0usize; 5];
        let mut fingertips = [0usize; 5];
        let mut finger_chunks: [Vec<usize>; 5] = Default::default();
        let mut guide_anchors = Vec::with_capacity(11);
        guide_anchors.push((0, chunks[0].midpoint()));

        for spec in &SPECS {
            let f_idx = spec.id as usize;
            let dir =
                Vec3::new(spec.mc_dir[0], spec.mc_dir[1], spec.mc_dir[2]).normalized_or_zero();
            let h_axis = Vec3::new(spec.hinge_axis[0], spec.hinge_axis[1], spec.hinge_axis[2])
                .normalized_or_zero();

            let mc_id = chunks.len();
            let mc_len = spec.mc_len * scale;
            let mc_end = carpal_hub + dir * mc_len;
            chunks.push(MicroChunk3D::new(
                mc_id,
                carpal_hub,
                mc_end,
                mc_len,
                spec.mc_mass,
                spec.mc_radius * scale,
            ));
            chunk_meta.push(crate::rig::ChunkAnatomy {
                finger: Some(spec.id),
                kind: PhalanxKind::Metacarpal,
            });
            metacarpals[f_idx] = mc_id;
            finger_chunks[f_idx].push(mc_id);
            guide_anchors.push((mc_id, chunks[mc_id].midpoint()));

            ties.push(OverlapTiePoint3D {
                chunk_a: 0,
                end_a: ChunkEnd::Distal,
                chunk_b: mc_id,
                end_b: ChunkEnd::Proximal,
                min_bend: spec.cmc_min_bend,
                max_bend: spec.cmc_max_bend,
                hinge_axis: h_axis,
                min_hinge: -1.0,
                max_hinge: 1.0,
                max_torque: spec.cmc_max_torque * scale,
            });

            let mut prev_id = mc_id;
            let mut cursor = mc_end;
            for &(kind, seg_len, mass, radius, min_b, max_b, min_h, max_h, max_tau) in
                spec.phalanges
            {
                let cid = chunks.len();
                let len = seg_len * scale;
                // Gentle natural anatomical pre-curl toward +Z palm center for non-thumb fingers.
                let curl_angle = if spec.id == FingerId::Thumb {
                    0.14
                } else {
                    0.12
                };
                let seg_dir = rotate_around_axis(dir, h_axis, curl_angle).normalized_or_zero();
                let next_end = cursor + seg_dir * len;
                chunks.push(MicroChunk3D::new(
                    cid,
                    cursor,
                    next_end,
                    len,
                    mass,
                    radius * scale,
                ));
                chunk_meta.push(crate::rig::ChunkAnatomy {
                    finger: Some(spec.id),
                    kind,
                });
                finger_chunks[f_idx].push(cid);

                ties.push(OverlapTiePoint3D {
                    chunk_a: prev_id,
                    end_a: ChunkEnd::Distal,
                    chunk_b: cid,
                    end_b: ChunkEnd::Proximal,
                    min_bend: min_b,
                    max_bend: max_b,
                    hinge_axis: h_axis,
                    min_hinge: min_h,
                    max_hinge: max_h,
                    max_torque: max_tau * scale,
                });

                prev_id = cid;
                cursor = next_end;
            }
            fingertips[f_idx] = prev_id;
            guide_anchors.push((prev_id, chunks[prev_id].midpoint()));
        }

        let mut rig = RigState3D::new(
            chunks,
            ties,
            MacroScaffold3D {
                root_pin,
                guide_anchors,
            },
        );

        // Ignore internal fused palm-ray collisions among metacarpals at the shared wrist hub.
        for i in 0..5 {
            for j in (i + 1)..5 {
                rig.set_collision_rule(metacarpals[i], metacarpals[j], CollisionRule::Ignore);
            }
        }
        // Ignore wrist vs proximal phalanges only where needed; keep all finger-finger collisions active.
        for &mc in &metacarpals {
            rig.set_collision_rule(0, mc, CollisionRule::Ignore);
        }

        let anatomy = HandAnatomy {
            wrist_chunk: 0,
            metacarpals,
            fingertips,
            finger_chunks,
            chunk_meta,
        };
        (rig, anatomy)
    }
}

// ============================================================================
// 3. Analytical 3D Senses + Exact Gradients + Strict Black-Box Verifier
// ============================================================================

#[derive(Clone, Copy, Debug, Default)]
pub struct ChunkGrad3D {
    pub grad_a: Vec3,
    pub grad_b: Vec3,
}

#[derive(Clone, Copy, Debug)]
pub struct SenseSwitches3D {
    pub kinematic: bool,
    pub physics: bool,
    pub visual_style: bool,
    pub satisficing_region: bool,
}

impl Default for SenseSwitches3D {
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
pub struct SenseWeights3D {
    pub seam: f64,
    pub length: f64,
    pub joint_bend_limit: f64,
    pub joint_hinge_limit: f64,
    pub com_balance: f64,
    pub joint_torque: f64,
    pub capsule_collision: f64,
    pub reach_target: f64,
    pub pinch_target: f64,
    pub object_grip: f64,
    pub scaffold_guide: f64,
    pub style_compactness: f64,
    pub style_angularity: f64,
    pub style_lean: f64,
}

impl Default for SenseWeights3D {
    fn default() -> Self {
        Self {
            seam: 22.0,
            length: 16.0,
            joint_bend_limit: 12.0,
            joint_hinge_limit: 10.0,
            com_balance: 7.0,
            joint_torque: 0.08,
            capsule_collision: 42.0,
            reach_target: 9.0,
            pinch_target: 11.0,
            object_grip: 12.0,
            scaffold_guide: 0.8,
            style_compactness: 2.0,
            style_angularity: 0.6,
            style_lean: 1.5,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SenseReport3D {
    pub v_kinematic: f64,
    pub v_physics: f64,
    pub v_visual: f64,
    pub v_total: f64,
    pub excess_error: f64,
    pub chunk_violations: Vec<f64>,
    pub chunk_grads: Vec<ChunkGrad3D>,
}

#[inline]
fn add_end_grad_3d(grads: &mut [ChunkGrad3D], cid: usize, end: ChunkEnd, delta: Vec3) {
    match end {
        ChunkEnd::Proximal => grads[cid].grad_a += delta,
        ChunkEnd::Distal => grads[cid].grad_b += delta,
    }
}

/// Evaluate all 3D senses with **exact analytical gradients** w.r.t. all 6 coordinates
/// `(ax, ay, az, bx, by, bz)` of every chunk!
pub fn evaluate_senses_3d(
    rig: &RigState3D,
    task: &TaskSpec3D,
    switches: SenseSwitches3D,
    weights: &SenseWeights3D,
) -> SenseReport3D {
    let n = rig.chunks.len();
    let mut chunk_violations = vec![0.0; n];
    let mut chunk_grads = vec![ChunkGrad3D::default(); n];

    let v_kinematic = if switches.kinematic {
        eval_kinematic_3d(rig, weights, &mut chunk_violations, &mut chunk_grads)
    } else {
        0.0
    };

    let v_physics = if switches.physics {
        eval_physics_3d(rig, task, weights, &mut chunk_violations, &mut chunk_grads)
    } else {
        0.0
    };

    let v_visual = if switches.visual_style {
        eval_visual_3d(rig, task, weights, &mut chunk_violations, &mut chunk_grads)
    } else {
        0.0
    };

    let v_total = v_kinematic + v_physics + v_visual;
    let excess_error = if switches.satisficing_region {
        (v_total - task.eps_tol).max(0.0)
    } else {
        v_total
    };

    SenseReport3D {
        v_kinematic,
        v_physics,
        v_visual,
        v_total,
        excess_error,
        chunk_violations,
        chunk_grads,
    }
}

fn eval_kinematic_3d(
    rig: &RigState3D,
    w: &SenseWeights3D,
    v_chunk: &mut [f64],
    grads: &mut [ChunkGrad3D],
) -> f64 {
    let mut total = 0.0;

    // 1. Root pin anchor on chunk 0 proximal end.
    let d_root = rig.chunks[0].anchor_a - rig.scaffold.root_pin;
    let v_root = 0.5 * w.seam * 2.0 * d_root.norm_sq();
    total += v_root;
    v_chunk[0] += v_root;
    grads[0].grad_a += d_root * (w.seam * 2.0);

    // 2. Bone length preservation.
    for (i, c) in rig.chunks.iter().enumerate() {
        let d = c.dir();
        let len = d.norm();
        let err = len - c.target_len;
        let loss = 0.5 * w.length * err * err;
        total += loss;
        v_chunk[i] += loss;
        if len > 1e-9 {
            let g = d * (w.length * err / len);
            grads[i].grad_b += g;
            grads[i].grad_a -= g;
        }
    }

    // 3. Overlap tie-points: seam closure + 3D bend cone + 3D signed flexion hinge bound.
    for t in &rig.ties {
        let pa = rig.chunks[t.chunk_a].end(t.end_a);
        let pb = rig.chunks[t.chunk_b].end(t.end_b);
        let gap = pa - pb;
        let v_seam = 0.5 * w.seam * gap.norm_sq();
        total += v_seam;
        v_chunk[t.chunk_a] += 0.5 * v_seam;
        v_chunk[t.chunk_b] += 0.5 * v_seam;
        let g_seam = gap * w.seam;
        add_end_grad_3d(grads, t.chunk_a, t.end_a, g_seam);
        add_end_grad_3d(grads, t.chunk_b, t.end_b, -g_seam);

        let dir_a = rig.chunks[t.chunk_a].dir();
        let dir_b = rig.chunks[t.chunk_b].dir();
        let la = dir_a.norm();
        let lb = dir_b.norm();
        if la > 1e-9 && lb > 1e-9 {
            let ua = dir_a / la;
            let ub = dir_b / lb;
            let cos_th = ua.dot(ub).clamp(-1.0 + 1e-11, 1.0 - 1e-11);
            let bend = cos_th.acos();
            let bend_ovf = if bend < t.min_bend {
                bend - t.min_bend
            } else if bend > t.max_bend {
                bend - t.max_bend
            } else {
                0.0
            };
            if bend_ovf.abs() > 0.0 {
                let loss = 0.5 * w.joint_bend_limit * bend_ovf * bend_ovf;
                total += loss;
                v_chunk[t.chunk_a] += 0.5 * loss;
                v_chunk[t.chunk_b] += 0.5 * loss;
                let sin_th = (1.0 - cos_th * cos_th).sqrt().max(1e-9);
                let d_loss_d_cos = w.joint_bend_limit * bend_ovf * (-1.0 / sin_th);
                let ga = unit_vec_grad_proj(dir_a, ub * d_loss_d_cos);
                let gb = unit_vec_grad_proj(dir_b, ua * d_loss_d_cos);
                grads[t.chunk_a].grad_b += ga;
                grads[t.chunk_a].grad_a -= ga;
                grads[t.chunk_b].grad_b += gb;
                grads[t.chunk_b].grad_a -= gb;
            }

            // 3D signed flexion/hinge plane bound: h = (ua x ub) . hinge_axis
            let hinge_val = ua.cross(ub).dot(t.hinge_axis);
            let h_ovf = if hinge_val < t.min_hinge {
                hinge_val - t.min_hinge
            } else if hinge_val > t.max_hinge {
                hinge_val - t.max_hinge
            } else {
                0.0
            };
            if h_ovf.abs() > 0.0 {
                let loss = 0.5 * w.joint_hinge_limit * h_ovf * h_ovf;
                total += loss;
                v_chunk[t.chunk_a] += 0.5 * loss;
                v_chunk[t.chunk_b] += 0.5 * loss;
                let coeff = w.joint_hinge_limit * h_ovf;
                // d((ua x ub) . h)/d(ua) = ub x h ; d(...)/d(ub) = h x ua
                let ga = unit_vec_grad_proj(dir_a, ub.cross(t.hinge_axis) * coeff);
                let gb = unit_vec_grad_proj(dir_b, t.hinge_axis.cross(ua) * coeff);
                grads[t.chunk_a].grad_b += ga;
                grads[t.chunk_a].grad_a -= ga;
                grads[t.chunk_b].grad_b += gb;
                grads[t.chunk_b].grad_a -= gb;
            }
        }
    }

    total
}

fn eval_physics_3d(
    rig: &RigState3D,
    task: &TaskSpec3D,
    w: &SenseWeights3D,
    v_chunk: &mut [f64],
    grads: &mut [ChunkGrad3D],
) -> f64 {
    let mut total = 0.0;
    let g_vec = task.intent.gravity_vec();
    let g_norm = g_vec.norm();

    // 1. 3D CoM projection onto 2D support polygon (min_x..max_x, min_z..max_z) along gravity ray.
    if g_norm > 1e-9 && g_vec.y < -1e-6 {
        let g_hat = g_vec / g_norm;
        let inv_m = 1.0 / rig.total_mass;
        let com = rig
            .chunks
            .iter()
            .fold(Vec3::zero(), |acc, c| acc + c.midpoint() * c.mass)
            * inv_m;
        let y0 = rig.scaffold.root_pin.y;
        let kx = g_hat.x / g_hat.y;
        let kz = g_hat.z / g_hat.y;
        let px = com.x + (y0 - com.y) * kx;
        let pz = com.z + (y0 - com.y) * kz;

        let ox = if px < task.intent.support_base_x.0 {
            px - task.intent.support_base_x.0
        } else if px > task.intent.support_base_x.1 {
            px - task.intent.support_base_x.1
        } else {
            0.0
        };
        let oz = if pz < task.intent.support_base_z.0 {
            pz - task.intent.support_base_z.0
        } else if pz > task.intent.support_base_z.1 {
            pz - task.intent.support_base_z.1
        } else {
            0.0
        };
        let loss = 0.5 * w.com_balance * (ox * ox + oz * oz);
        if loss > 0.0 {
            total += loss;
            let d_com = Vec3::new(ox, -ox * kx - oz * kz, oz) * w.com_balance;
            for (i, c) in rig.chunks.iter().enumerate() {
                let share = c.mass * inv_m;
                v_chunk[i] += loss * share;
                let g_end = d_com * (0.5 * share);
                grads[i].grad_a += g_end;
                grads[i].grad_b += g_end;
            }
        }
    }

    // 2. 3D static cantilevered torque vector ||sum r_k x (m_k g)||_3.
    if g_norm > 1e-9 && w.joint_torque > 0.0 {
        for (ti, t) in rig.ties.iter().enumerate() {
            let p_j =
                (rig.chunks[t.chunk_a].end(t.end_a) + rig.chunks[t.chunk_b].end(t.end_b)) * 0.5;
            let mut tau = Vec3::zero();
            for &k in &rig.tie_descendants[ti] {
                let c = &rig.chunks[k];
                tau += (c.midpoint() - p_j).cross(g_vec * c.mass);
            }
            let tau_norm = tau.norm();
            if tau_norm > t.max_torque && tau_norm > 1e-9 {
                let excess = tau_norm - t.max_torque;
                let loss = 0.5 * w.joint_torque * excess * excess;
                total += loss;
                v_chunk[t.chunk_a] += 0.5 * loss;
                v_chunk[t.chunk_b] += 0.5 * loss;

                let tau_hat = tau / tau_norm;
                let coeff = w.joint_torque * excess;
                let mut g_pj = Vec3::zero();
                for &k in &rig.tie_descendants[ti] {
                    let c = &rig.chunks[k];
                    let f_k = g_vec * c.mass;
                    // d((r x f_k) . tau_hat) / dr = f_k x tau_hat
                    let g_mid = f_k.cross(tau_hat) * coeff;
                    grads[k].grad_a += g_mid * 0.5;
                    grads[k].grad_b += g_mid * 0.5;
                    g_pj -= g_mid;
                }
                add_end_grad_3d(grads, t.chunk_a, t.end_a, g_pj * 0.5);
                add_end_grad_3d(grads, t.chunk_b, t.end_b, g_pj * 0.5);
            }
        }
    }

    // 3. 3D capsule-capsule self-collision.
    let n = rig.chunks.len();
    for i in 0..n {
        for j in (i + 1)..n {
            let CollisionRule::Collide {
                extra_margin,
                stiffness_scale,
            } = rig.collision_rule(i, j)
            else {
                continue;
            };
            let ci = &rig.chunks[i];
            let cj = &rig.chunks[j];
            let (s, t) =
                closest_points_segments_3d(ci.anchor_a, ci.anchor_b, cj.anchor_a, cj.anchor_b);
            let pi = ci.anchor_a + (ci.anchor_b - ci.anchor_a) * s;
            let pj = cj.anchor_a + (cj.anchor_b - cj.anchor_a) * t;
            let diff = pi - pj;
            let dist = diff.norm();
            let min_dist = ci.radius + cj.radius + extra_margin;
            let pen = min_dist - dist;
            if pen > 0.0 && dist > 1e-9 {
                let k = w.capsule_collision * stiffness_scale;
                let loss = 0.5 * k * pen * pen;
                total += loss;
                v_chunk[i] += 0.5 * loss;
                v_chunk[j] += 0.5 * loss;
                let n_dir = diff / dist;
                let g_p = n_dir * (-k * pen);
                grads[i].grad_a += g_p * (1.0 - s);
                grads[i].grad_b += g_p * s;
                grads[j].grad_a -= g_p * (1.0 - t);
                grads[j].grad_b -= g_p * t;
            }
        }
    }

    // 4. 3D point reach targets.
    for pt in &task.intent.point_targets {
        let p = rig.chunks[pt.chunk_id].end(pt.end);
        let diff = p - pt.pos;
        let dist = diff.norm();
        if dist > pt.radius && dist > 1e-9 {
            let excess = dist - pt.radius;
            let k = w.reach_target * pt.weight;
            let loss = 0.5 * k * excess * excess;
            total += loss;
            v_chunk[pt.chunk_id] += loss;
            let g = diff * (k * excess / dist);
            add_end_grad_3d(grads, pt.chunk_id, pt.end, g);
        }
    }

    // 5. 3D pairwise pinch targets.
    for pn in &task.intent.pinch_targets {
        let pa = rig.chunks[pn.chunk_a].end(pn.end_a);
        let pb = rig.chunks[pn.chunk_b].end(pn.end_b);
        let diff = pa - pb;
        let dist = diff.norm();
        let raw_err = dist - pn.target_gap;
        let gap_ovf = if raw_err.abs() > pn.gap_tol {
            raw_err.signum() * (raw_err.abs() - pn.gap_tol)
        } else {
            0.0
        };
        if gap_ovf.abs() > 0.0 && dist > 1e-9 {
            let k = w.pinch_target * pn.weight;
            let loss = 0.5 * k * gap_ovf * gap_ovf;
            total += loss;
            v_chunk[pn.chunk_a] += 0.5 * loss;
            v_chunk[pn.chunk_b] += 0.5 * loss;
            let g = diff * (k * gap_ovf / dist);
            add_end_grad_3d(grads, pn.chunk_a, pn.end_a, g);
            add_end_grad_3d(grads, pn.chunk_b, pn.end_b, -g);
        }
        if let Some((apos, arad)) = pn.anchor {
            let mid = (pa + pb) * 0.5;
            let ad = mid - apos;
            let adist = ad.norm();
            if adist > arad && adist > 1e-9 {
                let excess = adist - arad;
                let k = w.pinch_target * pn.weight * 0.85;
                let loss = 0.5 * k * excess * excess;
                total += loss;
                v_chunk[pn.chunk_a] += 0.5 * loss;
                v_chunk[pn.chunk_b] += 0.5 * loss;
                let g = ad * (k * excess / adist) * 0.5;
                add_end_grad_3d(grads, pn.chunk_a, pn.end_a, g);
                add_end_grad_3d(grads, pn.chunk_b, pn.end_b, g);
            }
        }
    }

    // 6. 3D spherical object grasping (contact shell + solid anti-penetration + 3D force closure).
    if let Some(grip) = &task.intent.object_grip {
        let m_count = grip.contact_chunks.len();
        if m_count > 0 {
            let mut unit_vecs = Vec::with_capacity(m_count);
            let mut dists = Vec::with_capacity(m_count);
            let mut sum_u = Vec3::zero();

            for &(cid, end) in &grip.contact_chunks {
                let p = rig.chunks[cid].end(end);
                let diff = p - grip.center;
                let dist = diff.norm().max(1e-9);
                let u = diff / dist;
                unit_vecs.push(u);
                dists.push(dist);
                sum_u += u;

                let r_shell = grip.radius + rig.chunks[cid].radius;
                let shell_err = dist - r_shell;
                if shell_err.abs() > grip.contact_tol {
                    let ovf = shell_err.signum() * (shell_err.abs() - grip.contact_tol);
                    let k = w.object_grip * grip.contact_weight;
                    let loss = 0.5 * k * ovf * ovf;
                    total += loss;
                    v_chunk[cid] += loss;
                    add_end_grad_3d(grads, cid, end, u * (k * ovf));
                }

                // Hard 3D solid sphere anti-penetration for fingertips.
                if dist < r_shell {
                    let pen = r_shell - dist;
                    let k = w.object_grip * grip.penetration_weight;
                    let loss = 0.5 * k * pen * pen;
                    total += loss;
                    v_chunk[cid] += loss;
                    add_end_grad_3d(grads, cid, end, u * (-k * pen));
                }
            }

            // Solid 3D sphere anti-penetration for all non-contact body chunks too.
            for (cid, c) in rig.chunks.iter().enumerate() {
                let is_contact = grip.contact_chunks.iter().any(|&(id, _)| id == cid);
                let (s, _) =
                    closest_points_segments_3d(c.anchor_a, c.anchor_b, grip.center, grip.center);
                let p = c.anchor_a + (c.anchor_b - c.anchor_a) * s;
                let diff = p - grip.center;
                let dist = diff.norm();
                let r_min = grip.radius + c.radius;
                if !is_contact && dist < r_min && dist > 1e-9 {
                    let pen = r_min - dist;
                    let k = w.object_grip * grip.penetration_weight;
                    let loss = 0.5 * k * pen * pen;
                    total += loss;
                    v_chunk[cid] += loss;
                    let g = (diff / dist) * (-k * pen);
                    grads[cid].grad_a += g * (1.0 - s);
                    grads[cid].grad_b += g * s;
                }
            }

            // 3D Force Closure: ||mean u_k||_3 <= closure_tol.
            let inv_k = 1.0 / (m_count as f64);
            let mean_u = sum_u * inv_k;
            let closure = mean_u.norm();
            if closure > grip.closure_tol && closure > 1e-9 {
                let excess = closure - grip.closure_tol;
                let k = w.object_grip * grip.closure_weight;
                let loss = 0.5 * k * excess * excess;
                total += loss;
                let mean_hat = mean_u / closure;
                let share = loss * inv_k;
                for (idx, &(cid, end)) in grip.contact_chunks.iter().enumerate() {
                    v_chunk[cid] += share;
                    let u_k = unit_vecs[idx];
                    let d_k = dists[idx];
                    // d(closure)/d(p_k) = (I - u_k u_k^T) * (mean_hat / K) / d_k
                    let g_u = mean_hat * (k * excess * inv_k);
                    let g_p = (g_u - u_k * g_u.dot(u_k)) / d_k;
                    add_end_grad_3d(grads, cid, end, g_p);
                }
            }
        }
    }

    total
}

fn eval_visual_3d(
    rig: &RigState3D,
    task: &TaskSpec3D,
    w: &SenseWeights3D,
    v_chunk: &mut [f64],
    grads: &mut [ChunkGrad3D],
) -> f64 {
    let mut total = 0.0;

    // 1. Weak macro scaffold guide prior.
    for &(cid, gpos) in &rig.scaffold.guide_anchors {
        let mid = rig.chunks[cid].midpoint();
        let diff = mid - gpos;
        let loss = 0.5 * w.scaffold_guide * diff.norm_sq();
        total += loss;
        v_chunk[cid] += loss;
        let g = diff * (0.5 * w.scaffold_guide);
        grads[cid].grad_a += g;
        grads[cid].grad_b += g;
    }

    // 2. Mild style regularizers (compactness around root, lean_bias in X, angularity).
    let span = rig.spatial_span.max(1.0);
    let root = rig.scaffold.root_pin;
    let inv_n = 1.0 / (rig.chunks.len() as f64);
    let mean_pos = rig
        .chunks
        .iter()
        .fold(Vec3::zero(), |acc, c| acc + c.midpoint())
        * inv_n;

    let spread_sq = rig
        .chunks
        .iter()
        .map(|c| (c.midpoint() - mean_pos).norm_sq())
        .sum::<f64>()
        * inv_n
        / (span * span);
    let target_spread = (1.0 - 0.65 * task.style.compactness).clamp(0.15, 0.9);
    let comp_err = spread_sq - target_spread * target_spread;
    let comp_loss = 0.5 * w.style_compactness * comp_err * comp_err;
    total += comp_loss;
    let comp_coeff = w.style_compactness * comp_err * (2.0 * inv_n / (span * span));
    for (i, c) in rig.chunks.iter().enumerate() {
        let d = c.midpoint() - mean_pos;
        v_chunk[i] += comp_loss * inv_n;
        let g = d * (comp_coeff * 0.5);
        grads[i].grad_a += g;
        grads[i].grad_b += g;
    }

    let lean_now = (mean_pos.x - root.x) / span;
    let lean_err = lean_now - task.style.lean_bias * 0.25;
    let lean_loss = 0.5 * w.style_lean * lean_err * lean_err;
    total += lean_loss;
    let g_lean = w.style_lean * lean_err * (inv_n / span) * 0.5;
    for (i, _) in rig.chunks.iter().enumerate() {
        v_chunk[i] += lean_loss * inv_n;
        grads[i].grad_a.x += g_lean;
        grads[i].grad_b.x += g_lean;
    }

    total
}

/// Strictly non-differentiable per-chunk 3D sensory diff (ZERO gradients, ZERO TaskSpec leaks).
pub const SENSORY_DIFF_DIM_3D: usize = 26;

#[derive(Clone, Copy, Debug, Default)]
pub struct ChunkSensoryDiff3D {
    pub prox_seam_gap: Vec3,
    pub dist_seam_gap: Vec3,
    pub len_error: f64,
    pub parent_angle_ovf: f64,
    pub parent_hinge_ovf: f64,
    pub com_offset_xz: [f64; 2],
    pub parent_torque_ovf: f64,
    pub collision_pen: f64,
    pub collision_s: f64,
    pub collision_dir: Vec3,
    pub reach_delta: Vec3,
    pub grip_shell_err: f64,
    pub grip_outward_dir: Vec3,
    pub grip_dist: f64,
    pub closure_vec: Vec3,
    pub style_err: [f64; 3],
    pub local_violation: f64,
}

#[derive(Clone, Debug)]
pub struct BlackBoxReport3D {
    pub v_kinematic: f64,
    pub v_physics: f64,
    pub v_visual: f64,
    pub v_total: f64,
    pub excess_error: f64,
    pub chunk_diffs: Vec<ChunkSensoryDiff3D>,
}

/// Strict black-box 3D oracle: evaluates scalar violations + local sensory diffs,
/// counting every call honestly and leaking zero gradients or target formulas.
#[derive(Clone, Debug)]
pub struct BlackBoxVerifier3D {
    pub switches: SenseSwitches3D,
    pub weights: SenseWeights3D,
    pub eval_calls: usize,
}

impl BlackBoxVerifier3D {
    pub fn new(switches: SenseSwitches3D, weights: SenseWeights3D) -> Self {
        Self {
            switches,
            weights,
            eval_calls: 0,
        }
    }

    #[inline]
    pub fn reset_counter(&mut self) {
        self.eval_calls = 0;
    }

    pub fn evaluate(&mut self, rig: &RigState3D, task: &TaskSpec3D) -> BlackBoxReport3D {
        self.eval_calls += 1;
        evaluate_black_box_3d(rig, task, self.switches, self.weights)
    }
}

pub fn evaluate_black_box_3d(
    rig: &RigState3D,
    task: &TaskSpec3D,
    switches: SenseSwitches3D,
    weights: SenseWeights3D,
) -> BlackBoxReport3D {
    let rep = evaluate_senses_3d(rig, task, switches, &weights);
    let n = rig.chunks.len();
    let mut diffs = vec![ChunkSensoryDiff3D::default(); n];

    for (i, d) in diffs.iter_mut().enumerate() {
        let c = &rig.chunks[i];
        d.len_error = c.dir().norm() - c.target_len;
        d.local_violation = rep.chunk_violations[i];
        d.collision_s = 0.5;
    }

    // Root pin seam gap on chunk 0 proximal end.
    diffs[0].prox_seam_gap = rig.chunks[0].anchor_a - rig.scaffold.root_pin;

    // Tie-point seam gaps, 3D bend-cone overflow, 3D hinge overflow, 3D torque overflow.
    let g_vec = task.intent.gravity_vec();
    let g_norm = g_vec.norm();
    for (ti, t) in rig.ties.iter().enumerate() {
        let pa = rig.chunks[t.chunk_a].end(t.end_a);
        let pb = rig.chunks[t.chunk_b].end(t.end_b);
        let gap_ab = pa - pb;
        match t.end_a {
            ChunkEnd::Proximal => diffs[t.chunk_a].prox_seam_gap += gap_ab,
            ChunkEnd::Distal => diffs[t.chunk_a].dist_seam_gap += gap_ab,
        }
        match t.end_b {
            ChunkEnd::Proximal => diffs[t.chunk_b].prox_seam_gap -= gap_ab,
            ChunkEnd::Distal => diffs[t.chunk_b].dist_seam_gap -= gap_ab,
        }

        let (parent, child) = if rig.chunk_depth[t.chunk_a] <= rig.chunk_depth[t.chunk_b] {
            (t.chunk_a, t.chunk_b)
        } else {
            (t.chunk_b, t.chunk_a)
        };
        let ua = rig.chunks[t.chunk_a].dir().normalized_or_zero();
        let ub = rig.chunks[t.chunk_b].dir().normalized_or_zero();
        let bend = ua.dot(ub).clamp(-1.0, 1.0).acos();
        let bend_ovf = if bend < t.min_bend {
            bend - t.min_bend
        } else if bend > t.max_bend {
            bend - t.max_bend
        } else {
            0.0
        };
        diffs[child].parent_angle_ovf = bend_ovf;
        let _ = parent;

        let hv = ua.cross(ub).dot(t.hinge_axis);
        diffs[child].parent_hinge_ovf = if hv < t.min_hinge {
            hv - t.min_hinge
        } else if hv > t.max_hinge {
            hv - t.max_hinge
        } else {
            0.0
        };

        if g_norm > 1e-9 {
            let p_j = (pa + pb) * 0.5;
            let mut tau = Vec3::zero();
            for &k in &rig.tie_descendants[ti] {
                let ck = &rig.chunks[k];
                tau += (ck.midpoint() - p_j).cross(g_vec * ck.mass);
            }
            let tn = tau.norm();
            if tn > t.max_torque {
                diffs[child].parent_torque_ovf = tn - t.max_torque;
            }
        }
    }

    // CoM 2D support polygon overflow.
    if g_norm > 1e-9 && g_vec.y < -1e-6 {
        let g_hat = g_vec / g_norm;
        let com = rig
            .chunks
            .iter()
            .fold(Vec3::zero(), |acc, c| acc + c.midpoint() * c.mass)
            / rig.total_mass;
        let y0 = rig.scaffold.root_pin.y;
        let px = com.x + (y0 - com.y) * (g_hat.x / g_hat.y);
        let pz = com.z + (y0 - com.y) * (g_hat.z / g_hat.y);
        let ox = if px < task.intent.support_base_x.0 {
            px - task.intent.support_base_x.0
        } else if px > task.intent.support_base_x.1 {
            px - task.intent.support_base_x.1
        } else {
            0.0
        };
        let oz = if pz < task.intent.support_base_z.0 {
            pz - task.intent.support_base_z.0
        } else if pz > task.intent.support_base_z.1 {
            pz - task.intent.support_base_z.1
        } else {
            0.0
        };
        for d in &mut diffs {
            d.com_offset_xz = [ox, oz];
        }
    }

    // Capsule-capsule worst contact tactile sensor per chunk.
    for i in 0..n {
        for j in (i + 1)..n {
            let CollisionRule::Collide { extra_margin, .. } = rig.collision_rule(i, j) else {
                continue;
            };
            let ci = &rig.chunks[i];
            let cj = &rig.chunks[j];
            let (s, t) =
                closest_points_segments_3d(ci.anchor_a, ci.anchor_b, cj.anchor_a, cj.anchor_b);
            let pi = ci.anchor_a + (ci.anchor_b - ci.anchor_a) * s;
            let pj = cj.anchor_a + (cj.anchor_b - cj.anchor_a) * t;
            let diff = pi - pj;
            let dist = diff.norm();
            let pen = (ci.radius + cj.radius + extra_margin) - dist;
            if pen > 0.0 && dist > 1e-9 {
                let u = diff / dist;
                if pen > diffs[i].collision_pen {
                    diffs[i].collision_pen = pen;
                    diffs[i].collision_s = s;
                    diffs[i].collision_dir = u;
                }
                if pen > diffs[j].collision_pen {
                    diffs[j].collision_pen = pen;
                    diffs[j].collision_s = t;
                    diffs[j].collision_dir = -u;
                }
            }
        }
    }

    // Reach target sensor (chunk-local only, zero TaskSpec leaks).
    for pt in &task.intent.point_targets {
        let p = rig.chunks[pt.chunk_id].end(pt.end);
        let diff = p - pt.pos;
        let dist = diff.norm();
        if dist > pt.radius && dist > 1e-9 {
            let excess = dist - pt.radius;
            diffs[pt.chunk_id].reach_delta += (diff / dist) * excess;
        }
    }

    // Pinch target sensor.
    for pn in &task.intent.pinch_targets {
        let pa = rig.chunks[pn.chunk_a].end(pn.end_a);
        let pb = rig.chunks[pn.chunk_b].end(pn.end_b);
        let diff = pa - pb;
        let dist = diff.norm();
        let raw_err = dist - pn.target_gap;
        if raw_err.abs() > pn.gap_tol && dist > 1e-9 {
            let ovf = raw_err.signum() * (raw_err.abs() - pn.gap_tol);
            let u = diff / dist;
            diffs[pn.chunk_a].reach_delta += u * (0.5 * ovf);
            diffs[pn.chunk_b].reach_delta -= u * (0.5 * ovf);
        }
        if let Some((apos, arad)) = pn.anchor {
            let mid = (pa + pb) * 0.5;
            let ad = mid - apos;
            let adist = ad.norm();
            if adist > arad && adist > 1e-9 {
                let ovf = adist - arad;
                let g = (ad / adist) * (0.5 * ovf);
                diffs[pn.chunk_a].reach_delta += g;
                diffs[pn.chunk_b].reach_delta += g;
            }
        }
    }

    // 3D Sphere grip tactile contact shell + outward normal + force closure vector.
    if let Some(grip) = &task.intent.object_grip {
        let m_count = grip.contact_chunks.len();
        if m_count > 0 {
            let mut sum_u = Vec3::zero();
            let mut normals = Vec::with_capacity(m_count);
            let mut ds = Vec::with_capacity(m_count);
            for &(cid, end) in &grip.contact_chunks {
                let p = rig.chunks[cid].end(end);
                let diff = p - grip.center;
                let dist = diff.norm().max(1e-9);
                let u = diff / dist;
                sum_u += u;
                normals.push(u);
                ds.push(dist);
                let r_shell = grip.radius + rig.chunks[cid].radius;
                let err = dist - r_shell;
                diffs[cid].grip_shell_err = err;
                diffs[cid].grip_outward_dir = u;
                diffs[cid].grip_dist = dist;
                // Hard sphere anti-penetration folds directly into local tactile collision channel!
                if err < 0.0 {
                    let pen = -err;
                    if pen > diffs[cid].collision_pen {
                        diffs[cid].collision_pen = pen;
                        diffs[cid].collision_s = 1.0;
                        diffs[cid].collision_dir = u;
                    }
                }
            }
            // Non-contact body sphere anti-penetration into tactile channel.
            for (cid, c) in rig.chunks.iter().enumerate() {
                if grip.contact_chunks.iter().any(|&(id, _)| id == cid) {
                    continue;
                }
                let (s, _) =
                    closest_points_segments_3d(c.anchor_a, c.anchor_b, grip.center, grip.center);
                let p = c.anchor_a + (c.anchor_b - c.anchor_a) * s;
                let diff = p - grip.center;
                let dist = diff.norm();
                let pen = (grip.radius + c.radius) - dist;
                if pen > 0.0 && dist > 1e-9 && pen > diffs[cid].collision_pen {
                    diffs[cid].collision_pen = pen;
                    diffs[cid].collision_s = s;
                    diffs[cid].collision_dir = diff / dist;
                }
            }
            let mean_u = sum_u / (m_count as f64);
            let closure = mean_u.norm();
            if closure > grip.closure_tol && closure > 1e-9 {
                let excess = closure - grip.closure_tol;
                let mean_hat = mean_u / closure;
                for (idx, &(cid, _)) in grip.contact_chunks.iter().enumerate() {
                    let u_k = normals[idx];
                    // Tangential component of mean_hat along the 3D sphere surface.
                    let tang = mean_hat - u_k * mean_hat.dot(u_k);
                    diffs[cid].closure_vec = tang * (excess / ds[idx].max(0.25));
                }
            }
        }
    }

    BlackBoxReport3D {
        v_kinematic: rep.v_kinematic,
        v_physics: rep.v_physics,
        v_visual: rep.v_visual,
        v_total: rep.v_total,
        excess_error: rep.excess_error,
        chunk_diffs: diffs,
    }
}

/// Convert a 3D `BlackBoxReport3D` into a proxy 2D `SenseReport` so we drive the
/// **unmodified** `crate::homeostat::{HomeostatState, HomeostatConfig, Regime}` directly!
#[inline]
fn to_proxy_sense_report(rep: &BlackBoxReport3D) -> SenseReport {
    SenseReport {
        v_kinematic: rep.v_kinematic,
        v_physics: rep.v_physics,
        v_visual: rep.v_visual,
        v_total: rep.v_total,
        excess_error: rep.excess_error,
        chunk_violations: rep.chunk_diffs.iter().map(|d| d.local_violation).collect(),
        chunk_grads: vec![Default::default(); rep.chunk_diffs.len()],
    }
}

fn make_proxy_rig(n_chunks: usize) -> RigState {
    RigState::build_articulated_arm(n_chunks.max(2), 1.0, Vec2::zero())
}

// ============================================================================
// 4. 6-DOF Black-Box BilinearJacobian + Cauchy IRLS + 6x6 Damped Gauss-Newton
// ============================================================================

pub const ACTION_DIM_3D: usize = 6; // [da_u, da_v, da_w, db_u, db_v, db_w]
pub const PHI_DIM_3D: usize = 20;
pub const CHUNK_CTX_DIM_3D: usize = 22;
pub const SURROGATE_JAC_DIM_3D: usize = SENSORY_DIFF_DIM_3D * ACTION_DIM_3D;
pub const BILINEAR_PARAM_COUNT_3D: usize = SENSORY_DIFF_DIM_3D * PHI_DIM_3D * ACTION_DIM_3D;

pub const DEFAULT_SURROGATE_WEIGHTS_3D: [f64; SENSORY_DIFF_DIM_3D] = [
    18.0, 18.0, 18.0, // prox_seam_gap (u, v, w)
    18.0, 18.0, 18.0, // dist_seam_gap (u, v, w)
    16.0, // len_error
    12.0, // parent_angle_ovf
    10.0, // parent_hinge_ovf
    3.0, 3.0,   // com_offset_xz
    1.5,   // parent_torque_ovf
    280.0, // collision_pen (clean interior tactile depth)
    0.0, 0.0, 0.0, // collision_pen_vec (excluded: discontinuous on switch)
    52.0, 52.0, 52.0, // reach_delta (u, v, w)
    75.0, // grip_shell_err
    1600.0, 1600.0, 1600.0, // closure_vec (tangential wrap in 3D)
    0.6, 0.4, 0.6, // style_err
];

pub const DEFAULT_DIRECT_REFLEX_PRIORITY_3D: [f64; SENSORY_DIFF_DIM_3D] = [
    1.4, 1.4, 1.4, // prox_seam_gap
    1.4, 1.4, 1.4, // dist_seam_gap
    1.2, // len_error
    1.4, // parent_angle_ovf
    1.2, // parent_hinge_ovf
    0.4, 0.4,  // com_offset_xz
    0.5,  // parent_torque_ovf
    18.0, // collision_pen
    0.0, 0.0, 0.0, // collision_pen_vec
    6.0, 6.0, 6.0,  // reach_delta
    18.0, // grip_shell_err
    320.0, 320.0, 320.0, // closure_vec
    0.2, 0.2, 0.2, // style_err
];

#[inline]
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x.clamp(-30.0, 30.0)).exp())
}

pub fn encode_chunk_context_3d(
    rig: &RigState3D,
    cid: usize,
    frame: ChunkFrame3D,
    diff: Option<&ChunkSensoryDiff3D>,
) -> [f64; CHUNK_CTX_DIM_3D] {
    let p_dir_loc = match rig.parent_chunk[cid] {
        Some(p) => frame.world_to_local(rig.chunks[p].dir().normalized_or_zero()),
        None => Vec3::zero(),
    };
    let (col_active, col_s, col_u) = match diff {
        Some(d) if d.collision_pen > 1e-6 => (
            1.0,
            d.collision_s.clamp(0.0, 1.0),
            frame.world_to_local(d.collision_dir.normalized_or_zero()),
        ),
        _ => (0.0, 0.5, Vec3::zero()),
    };
    let (grip_active, grip_u) = match diff {
        Some(d) if d.grip_outward_dir.norm_sq() > 0.25 => (
            1.0,
            frame.world_to_local(d.grip_outward_dir.normalized_or_zero()),
        ),
        _ => (0.0, Vec3::zero()),
    };
    let hinge_axis_loc = rig
        .ties
        .iter()
        .find(|t| {
            let child = if rig.chunk_depth[t.chunk_a] <= rig.chunk_depth[t.chunk_b] {
                t.chunk_b
            } else {
                t.chunk_a
            };
            child == cid
        })
        .map_or(Vec3::zero(), |t| frame.world_to_local(t.hinge_axis));

    [
        frame.u.x,
        frame.u.y,
        frame.u.z,
        frame.v.x,
        frame.v.y,
        frame.v.z,
        frame.w.x,
        frame.w.y,
        frame.w.z,
        p_dir_loc.y,
        p_dir_loc.z,
        hinge_axis_loc.x,
        hinge_axis_loc.y,
        hinge_axis_loc.z,
        col_active,
        col_s,
        col_u.x,
        col_u.y,
        col_u.z,
        grip_active,
        grip_u.x,
        grip_u.y,
    ]
}

pub fn encode_sensory_diff_local_3d(
    diff: &ChunkSensoryDiff3D,
    frame: ChunkFrame3D,
    chunk_len: f64,
    total_target_len: f64,
) -> [f64; SENSORY_DIFF_DIM_3D] {
    let inv_len = 1.0 / chunk_len.max(0.1);
    let inv_reach = 1.0 / (chunk_len.max(0.1) * 1.4);
    let inv_com = 3.0 / total_target_len.max(0.5);

    let prox = frame.world_to_local(diff.prox_seam_gap) * inv_len;
    let dist = frame.world_to_local(diff.dist_seam_gap) * inv_len;
    let col_pen_n = (diff.collision_pen * inv_len).clamp(0.0, 3.0);
    let col_vec = frame.world_to_local(diff.collision_dir) * col_pen_n;
    let reach = frame.world_to_local(diff.reach_delta) * inv_reach;
    let closure = frame.world_to_local(diff.closure_vec);

    [
        prox.x.clamp(-3.0, 3.0),
        prox.y.clamp(-3.0, 3.0),
        prox.z.clamp(-3.0, 3.0),
        dist.x.clamp(-3.0, 3.0),
        dist.y.clamp(-3.0, 3.0),
        dist.z.clamp(-3.0, 3.0),
        (diff.len_error * inv_len).clamp(-3.0, 3.0),
        diff.parent_angle_ovf.clamp(-2.5, 2.5),
        diff.parent_hinge_ovf.clamp(-2.5, 2.5),
        (diff.com_offset_xz[0] * inv_com).clamp(-3.0, 3.0),
        (diff.com_offset_xz[1] * inv_com).clamp(-3.0, 3.0),
        (diff.parent_torque_ovf / 10.0).clamp(-3.0, 3.0),
        col_pen_n,
        col_vec.x.clamp(-3.0, 3.0),
        col_vec.y.clamp(-3.0, 3.0),
        col_vec.z.clamp(-3.0, 3.0),
        reach.x.clamp(-3.0, 3.0),
        reach.y.clamp(-3.0, 3.0),
        reach.z.clamp(-3.0, 3.0),
        (diff.grip_shell_err * inv_len).clamp(-3.0, 3.0),
        closure.x.clamp(-3.0, 3.0),
        closure.y.clamp(-3.0, 3.0),
        closure.z.clamp(-3.0, 3.0),
        diff.style_err[0].clamp(-2.0, 2.0),
        diff.style_err[1].clamp(-2.0, 2.0),
        diff.style_err[2].clamp(-2.0, 2.0),
    ]
}

/// Pure local sensory/tactile basis features in chunk's 3D orthonormal frame `(u, v, w)`.
pub const PHI_DIM_3D_EXACT: usize = 21;

#[inline]
pub fn encode_basis_3d_exact(
    ctx: &[f64; CHUNK_CTX_DIM_3D],
    grip_u_loc: Vec3,
) -> [f64; PHI_DIM_3D_EXACT] {
    let col_active = ctx[14];
    let col_s = ctx[15];
    let col_u = ctx[16];
    let col_v = ctx[17];
    let col_w = ctx[18];
    let grip_active = ctx[19];
    [
        1.0,                                // 0: constant
        ctx[0],                             // 1: u.x
        ctx[3],                             // 2: v.x
        ctx[6],                             // 3: w.x
        ctx[2],                             // 4: u.z
        ctx[5],                             // 5: v.z
        ctx[8],                             // 6: w.z
        ctx[9],                             // 7: parent_dir_loc.v
        ctx[10],                            // 8: parent_dir_loc.w
        ctx[11],                            // 9: hinge_axis_loc.u
        ctx[12],                            // 10: hinge_axis_loc.v
        ctx[13],                            // 11: hinge_axis_loc.w
        col_active * (1.0 - col_s) * col_u, // 12: prox tactile normal u
        col_active * (1.0 - col_s) * col_v, // 13: prox tactile normal v
        col_active * (1.0 - col_s) * col_w, // 14: prox tactile normal w
        col_active * col_s * col_u,         // 15: dist tactile normal u
        col_active * col_s * col_v,         // 16: dist tactile normal v
        col_active * col_s * col_w,         // 17: dist tactile normal w
        grip_active * grip_u_loc.x,         // 18: grip normal u
        grip_active * grip_u_loc.y,         // 19: grip normal v
        grip_active * grip_u_loc.z,         // 20: grip normal w
    ]
}

#[inline]
fn channel_phi_active_3d(m: usize, p: usize) -> bool {
    match m {
        0..=6 | 16..=18 | 20..=22 => p == 0,
        7 => p == 7 || p == 8,
        8 => p == 9 || p == 10 || p == 11,
        9 => p == 1 || p == 2 || p == 3,
        10 => p == 4 || p == 5 || p == 6,
        11 => (1..=6).contains(&p),
        12 => (12..=17).contains(&p),
        19 => (18..=20).contains(&p),
        _ => false,
    }
}

#[inline]
fn channel_active_at_eval_3d(
    m: usize,
    ctx: &[f64; CHUNK_CTX_DIM_3D],
    z_t: &[f64; SENSORY_DIFF_DIM_3D],
) -> bool {
    match m {
        0..=6 | 16..=18 => true,
        7 => z_t[7].abs() > 1e-6,
        8 => z_t[8].abs() > 1e-6,
        9 | 10 => z_t[m].abs() > 1e-6,
        11 => z_t[11].abs() > 1e-6,
        12 => ctx[14] > 0.5 && z_t[12] > 1e-6,
        19 => ctx[19] > 0.5,
        20..=22 => ctx[19] > 0.5 && (z_t[20].abs() + z_t[21].abs() + z_t[22].abs()) > 1e-6,
        _ => false,
    }
}

#[inline]
fn channel_active_for_fit_3d(
    m: usize,
    ctx: &[f64; CHUNK_CTX_DIM_3D],
    z_t: &[f64; SENSORY_DIFF_DIM_3D],
    dz: &[f64; SENSORY_DIFF_DIM_3D],
) -> bool {
    match m {
        0..=6 | 16..=18 => dz[m].abs() > 1e-7 || z_t[m].abs() > 1e-5,
        7 => z_t[7].abs() > 1e-4 && (z_t[7] + dz[7]).abs() > 1e-5,
        8 => z_t[8].abs() > 1e-4 && (z_t[8] + dz[8]).abs() > 1e-5,
        9 | 10 => z_t[m].abs() > 1e-4 && (z_t[m] + dz[m]).abs() > 1e-5,
        11 => z_t[11].abs() > 1e-4 && (z_t[11] + dz[11]).abs() > 1e-5,
        12 => ctx[14] > 0.5 && z_t[12] > 1e-3 && (z_t[12] + dz[12]) > 1e-4,
        19 => ctx[19] > 0.5,
        20..=22 => ctx[19] > 0.5 && (z_t[20].abs() + z_t[21].abs() + z_t[22].abs()) > 1e-5,
        _ => false,
    }
}

#[inline]
fn decode_action_world_3d(
    dx: [f64; ACTION_DIM_3D],
    frame: ChunkFrame3D,
    chunk_len: f64,
    max_world_step: f64,
) -> (Vec3, Vec3) {
    let scale = chunk_len.max(0.1);
    let mut da = frame.local_to_world(Vec3::new(dx[0], dx[1], dx[2]) * scale);
    let mut db = frame.local_to_world(Vec3::new(dx[3], dx[4], dx[5]) * scale);
    let na = da.norm();
    if na > max_world_step {
        da = da * (max_world_step / na);
    }
    let nb = db.norm();
    if nb > max_world_step {
        db = db * (max_world_step / nb);
    }
    (da, db)
}

/// Bottom-up 3D tendon propagation: pulls proximal joints of a strained finger toward
/// a distal reach/closure goal without leaking to uninvolved sibling fingers.
fn compute_tendon_reach_3d(rig: &RigState3D, report: &BlackBoxReport3D) -> Vec<Vec3> {
    let n = rig.chunks.len();
    let mut tendon = vec![Vec3::zero(); n];
    for &u in rig.topo_order.iter().rev() {
        let mut pull = report.chunk_diffs[u].reach_delta;
        let g = &report.chunk_diffs[u];
        if g.grip_outward_dir.norm_sq() > 0.25 {
            pull += g.grip_outward_dir * (0.45 * g.grip_shell_err) + g.closure_vec * 2.5;
        }
        if pull.norm_sq() > tendon[u].norm_sq() {
            tendon[u] = pull;
        }
        if let Some(p) = rig.parent_chunk[u] {
            if p > 0 {
                let atten = tendon[u] * 0.65;
                tendon[p] += atten;
            }
        }
    }
    tendon
}

#[derive(Clone, Debug)]
pub struct ChunkTransition3D {
    pub ctx: [f64; CHUNK_CTX_DIM_3D],
    pub grip_u_loc: Vec3,
    pub z_t: [f64; SENSORY_DIFF_DIM_3D],
    pub delta_x_local: [f64; ACTION_DIM_3D],
    pub delta_z: [f64; SENSORY_DIFF_DIM_3D],
    pub is_isolated: bool,
}

// ============================================================================
// 4b. 3-Regime Ambient Noise / Entropy Gate for 3D Transitions
// ============================================================================

/// Classification assigned by [`AmbientNoiseGate3D`] to each 3D transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoiseRegime3D {
    /// Negligible 6-DOF action and near-zero sensory change; skip replay to save budget.
    Redundant,
    /// Action-correlated, physically plausible 3D transition suitable for Jacobian updates.
    Informative,
    /// Irreducible "Noisy TV" 3D spike or non-finite reading; reject before online updates.
    StochasticNoise,
}

/// Configuration for the 3-regime 3D ambient noise / entropy gate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NoiseGateConfig3D {
    /// When `false`, every transition is passed through as `Informative`.
    pub enabled: bool,
    /// Below this 6-DOF local action norm, a quiet transition is `Redundant`.
    pub min_action_norm: f64,
    /// Below this sensory delta norm (with small action or signal), a transition is `Redundant`.
    pub min_sensory_delta: f64,
    /// Sensory delta norm that triggers `StochasticNoise` even at near-zero action norm.
    pub uncorrelated_dz_threshold: f64,
    /// Minimum plausible physical gain `||delta_z|| / (||delta_x|| + eps)`.
    pub min_gain: f64,
    /// Hard physical upper envelope on `||delta_z|| / (||delta_x|| + eps)`.
    pub max_gain: f64,
    /// Multiplier over the running EMA noise floor for outlier spike rejection.
    pub outlier_ratio: f64,
    /// Smoothing factor in `(0, 1]` for EMA tracking of informative gain and delta norms.
    pub ema_alpha: f64,
    /// Floor on the gain EMA used in outlier detection so quiet runs do not over-tighten.
    pub gain_floor: f64,
    /// Floor on the sensory delta EMA used in outlier detection.
    pub dz_floor: f64,
    /// Informative samples observed before applying the adaptive EMA outlier ratio check.
    pub warmup_samples: usize,
}

impl Default for NoiseGateConfig3D {
    fn default() -> Self {
        Self {
            enabled: true,
            min_action_norm: 1e-4,
            min_sensory_delta: 1e-4,
            uncorrelated_dz_threshold: 0.15,
            min_gain: 5e-4,
            max_gain: 10.0,
            outlier_ratio: 3.5,
            ema_alpha: 0.06,
            gain_floor: 2.5,
            dz_floor: 0.45,
            warmup_samples: 16,
        }
    }
}

/// Cumulative telemetry collected by [`AmbientNoiseGate3D`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NoiseGateStats3D {
    pub total: usize,
    pub redundant: usize,
    pub informative: usize,
    pub stochastic_noise: usize,
    pub peak_gain: f64,
    pub ema_gain: f64,
    pub ema_dz: f64,
}

/// 3-regime transition gate separating redundant, informative, and Noisy-TV 3D transitions.
#[derive(Clone, Debug)]
pub struct AmbientNoiseGate3D {
    pub config: NoiseGateConfig3D,
    stats: NoiseGateStats3D,
    ema_initialized: bool,
    informative_seen: usize,
}

impl Default for AmbientNoiseGate3D {
    fn default() -> Self {
        Self::new(NoiseGateConfig3D::default())
    }
}

impl AmbientNoiseGate3D {
    /// Creates a new 3D ambient noise gate with the supplied configuration.
    #[must_use]
    pub fn new(config: NoiseGateConfig3D) -> Self {
        Self {
            config,
            stats: NoiseGateStats3D::default(),
            ema_initialized: false,
            informative_seen: 0,
        }
    }

    /// Returns a snapshot of classification counts and running EMA estimates.
    #[inline]
    #[must_use]
    pub fn stats(&self) -> NoiseGateStats3D {
        self.stats
    }

    /// Resets classification counters while preserving the calibrated EMA baseline.
    pub fn reset_stats(&mut self) {
        let ema_gain = self.stats.ema_gain;
        let ema_dz = self.stats.ema_dz;
        self.stats = NoiseGateStats3D {
            ema_gain,
            ema_dz,
            ..NoiseGateStats3D::default()
        };
    }

    /// Classifies a single 3D transition and updates EMA baselines only on `Informative` inputs.
    pub fn classify(&mut self, tr: &ChunkTransition3D) -> NoiseRegime3D {
        self.stats.total += 1;
        if !self.config.enabled {
            self.stats.informative += 1;
            return NoiseRegime3D::Informative;
        }

        let Some((dx_norm, dz_norm)) = transition_norms_3d(tr) else {
            self.stats.stochastic_noise += 1;
            return NoiseRegime3D::StochasticNoise;
        };

        // Zero-action transitions with large sensory deltas are classic Noisy-TV artifacts.
        if dx_norm < self.config.min_action_norm {
            if dz_norm > self.config.uncorrelated_dz_threshold {
                self.stats.stochastic_noise += 1;
                return NoiseRegime3D::StochasticNoise;
            }
            self.stats.redundant += 1;
            return NoiseRegime3D::Redundant;
        }

        if dz_norm < self.config.min_sensory_delta {
            self.stats.redundant += 1;
            return NoiseRegime3D::Redundant;
        }

        const GAIN_EPS: f64 = 1e-6;
        let gain = dz_norm / (dx_norm + GAIN_EPS);
        if gain > self.stats.peak_gain {
            self.stats.peak_gain = gain;
        }

        if gain < self.config.min_gain {
            self.stats.redundant += 1;
            return NoiseRegime3D::Redundant;
        }

        // Enforce hard physical gain envelope from sample 0 so early spikes never poison EMA.
        if gain > self.config.max_gain {
            self.stats.stochastic_noise += 1;
            return NoiseRegime3D::StochasticNoise;
        }

        if self.ema_initialized && self.informative_seen >= self.config.warmup_samples {
            let gain_cap =
                self.config.outlier_ratio * self.stats.ema_gain.max(self.config.gain_floor);
            let dz_cap = self.config.outlier_ratio * self.stats.ema_dz.max(self.config.dz_floor);
            if gain > gain_cap || dz_norm > dz_cap {
                self.stats.stochastic_noise += 1;
                return NoiseRegime3D::StochasticNoise;
            }
        }

        let alpha = self.config.ema_alpha.clamp(1e-4, 1.0);
        if !self.ema_initialized {
            self.stats.ema_gain = gain;
            self.stats.ema_dz = dz_norm;
            self.ema_initialized = true;
        } else {
            self.stats.ema_gain = (1.0 - alpha) * self.stats.ema_gain + alpha * gain;
            self.stats.ema_dz = (1.0 - alpha) * self.stats.ema_dz + alpha * dz_norm;
        }
        self.informative_seen += 1;
        self.stats.informative += 1;
        NoiseRegime3D::Informative
    }

    /// Filters a slice of 3D transitions, returning only `NoiseRegime3D::Informative` entries.
    pub fn filter_batch(&mut self, entries: &[ChunkTransition3D]) -> Vec<ChunkTransition3D> {
        let mut kept = Vec::with_capacity(entries.len());
        for tr in entries {
            if self.classify(tr) == NoiseRegime3D::Informative {
                kept.push(tr.clone());
            }
        }
        kept
    }
}

#[inline]
fn transition_norms_3d(tr: &ChunkTransition3D) -> Option<(f64, f64)> {
    let mut dx_sq = 0.0_f64;
    for &v in &tr.delta_x_local {
        if !v.is_finite() {
            return None;
        }
        dx_sq += v * v;
    }
    let mut dz_sq = 0.0_f64;
    for &v in &tr.delta_z {
        if !v.is_finite() {
            return None;
        }
        dz_sq += v * v;
    }
    let dx_norm = dx_sq.sqrt();
    let dz_norm = dz_sq.sqrt();
    if dx_norm.is_finite() && dz_norm.is_finite() {
        Some((dx_norm, dz_norm))
    } else {
        None
    }
}

// ============================================================================
// 4c. Trust-Region Configuration & Telemetry for BilinearJacobian3D
// ============================================================================

/// L2/Frobenius trust-region configuration protecting consolidated 3D Jacobian weights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrustRegionConfig3D {
    /// Maximum allowed L2 drift `||W - W_anchor||_2` from the consolidated ridge snapshot.
    pub max_radius: f64,
    /// When `false`, online updates run unclamped.
    pub enabled: bool,
}

impl Default for TrustRegionConfig3D {
    fn default() -> Self {
        Self {
            max_radius: 0.35,
            enabled: true,
        }
    }
}

/// Cumulative trust-region projection telemetry for [`BilinearJacobian3D`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TrustRegionStats3D {
    pub clips: usize,
    pub updates: usize,
    pub peak_drift: f64,
    pub last_drift: f64,
}

/// Pure black-box 6-DOF BilinearJacobian `J_theta(phi) in R^{26 x 6}`.
/// All weights start at ZERO and are learned strictly via isolated bipartite babbling
/// + Cauchy IRLS robust ridge regression on `BlackBoxVerifier3D` transitions!
#[derive(Clone, Debug)]
pub struct BilinearJacobian3D {
    pub weights: Vec<f64>,
    /// Consolidated anchor snapshot recorded at the end of [`Self::fit_ridge`].
    pub anchor_weights: Vec<f64>,
    pub trust_stats: TrustRegionStats3D,
    pub ridge_fitted: bool,
    adam_m: Vec<f64>,
    adam_v: Vec<f64>,
    adam_t: usize,
}

const BJ3D_LEN: usize = SENSORY_DIFF_DIM_3D * PHI_DIM_3D_EXACT * ACTION_DIM_3D;

impl Default for BilinearJacobian3D {
    fn default() -> Self {
        Self::zeros()
    }
}

impl BilinearJacobian3D {
    pub fn zeros() -> Self {
        Self {
            weights: vec![0.0; BJ3D_LEN],
            anchor_weights: vec![0.0; BJ3D_LEN],
            trust_stats: TrustRegionStats3D::default(),
            ridge_fitted: false,
            adam_m: Vec::new(),
            adam_v: Vec::new(),
            adam_t: 0,
        }
    }

    /// Snapshots current weights as the consolidated trust-region anchor `W_anchor`.
    pub fn set_anchor(&mut self) {
        self.anchor_weights.clone_from(&self.weights);
        self.trust_stats = TrustRegionStats3D::default();
    }

    /// Computes exact Frobenius/L2 distance `||W - W_anchor||_2`.
    #[must_use]
    pub fn drift_from_anchor(&self) -> f64 {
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

    /// Radially projects `weights` onto the L2 ball `||W - W_anchor||_2 <= max_radius`.
    /// Returns the post-projection L2 drift from `anchor_weights`.
    pub fn project_trust_region(&mut self, trust_cfg: &TrustRegionConfig3D) -> f64 {
        let mut drift = self.drift_from_anchor();
        if trust_cfg.enabled
            && trust_cfg.max_radius.is_finite()
            && trust_cfg.max_radius >= 0.0
            && drift > trust_cfg.max_radius
        {
            let scale = if drift > 0.0 {
                trust_cfg.max_radius / drift
            } else {
                0.0
            };
            for (w, &a) in self.weights.iter_mut().zip(&self.anchor_weights) {
                *w = a + (*w - a) * scale;
            }
            self.trust_stats.clips += 1;
            drift = self.drift_from_anchor();
        }
        self.trust_stats.last_drift = drift;
        if drift > self.trust_stats.peak_drift {
            self.trust_stats.peak_drift = drift;
        }
        drift
    }

    /// Performs one online Adam update over `entries`, clamped to the anchor trust-region ball.
    /// Returns the post-update L2 drift `||W - W_anchor||_2`.
    pub fn adam_update_clamped(
        &mut self,
        entries: &[ChunkTransition3D],
        lr: f64,
        trust_cfg: &TrustRegionConfig3D,
    ) -> f64 {
        if entries.is_empty() || !lr.is_finite() || lr <= 0.0 {
            return self.drift_from_anchor();
        }
        if self.adam_m.len() != BJ3D_LEN {
            self.adam_m.resize(BJ3D_LEN, 0.0);
            self.adam_v.resize(BJ3D_LEN, 0.0);
            self.adam_t = 0;
        }

        let mut grad = vec![0.0_f64; BJ3D_LEN];
        let mut ch_counts = [0usize; SENSORY_DIFF_DIM_3D];

        for tr in entries {
            if transition_norms_3d(tr).is_none() {
                continue;
            }
            let phi = encode_basis_3d_exact(&tr.ctx, tr.grip_u_loc);
            for (m, count_m) in ch_counts.iter_mut().enumerate() {
                if !channel_active_for_fit_3d(m, &tr.ctx, &tr.z_t, &tr.delta_z) {
                    continue;
                }
                let base = m * PHI_DIM_3D_EXACT * ACTION_DIM_3D;
                let mut pred = 0.0_f64;
                let mut any_active = false;
                for (p, &ph) in phi.iter().enumerate() {
                    if !channel_phi_active_3d(m, p) || ph.abs() < 1e-12 {
                        continue;
                    }
                    any_active = true;
                    let off = base + p * ACTION_DIM_3D;
                    for c in 0..ACTION_DIM_3D {
                        pred += self.weights[off + c] * ph * tr.delta_x_local[c];
                    }
                }
                if !any_active {
                    continue;
                }
                let err = pred - tr.delta_z[m];
                if !err.is_finite() {
                    continue;
                }
                *count_m += 1;
                for (p, &ph) in phi.iter().enumerate() {
                    if !channel_phi_active_3d(m, p) || ph.abs() < 1e-12 {
                        continue;
                    }
                    let off = base + p * ACTION_DIM_3D;
                    let e_ph = err * ph;
                    for c in 0..ACTION_DIM_3D {
                        grad[off + c] += e_ph * tr.delta_x_local[c];
                    }
                }
            }
        }

        let total_active: usize = ch_counts.iter().sum();
        if total_active == 0 {
            return self.drift_from_anchor();
        }

        for (m, &cnt) in ch_counts.iter().enumerate() {
            if cnt == 0 {
                continue;
            }
            let inv = 1.0 / (cnt as f64);
            let base = m * PHI_DIM_3D_EXACT * ACTION_DIM_3D;
            for v in &mut grad[base..base + PHI_DIM_3D_EXACT * ACTION_DIM_3D] {
                *v *= inv;
            }
        }

        const BETA1: f64 = 0.9;
        const BETA2: f64 = 0.999;
        const ADAM_EPS: f64 = 1e-8;
        self.adam_t += 1;
        let b1_corr = 1.0 - BETA1.powi(self.adam_t as i32);
        let b2_corr = 1.0 - BETA2.powi(self.adam_t as i32);

        for i in 0..BJ3D_LEN {
            let g = grad[i];
            if g.abs() < 1e-15 {
                continue;
            }
            self.adam_m[i] = BETA1 * self.adam_m[i] + (1.0 - BETA1) * g;
            self.adam_v[i] = BETA2 * self.adam_v[i] + (1.0 - BETA2) * g * g;
            let m_hat = self.adam_m[i] / b1_corr;
            let v_hat = self.adam_v[i] / b2_corr;
            let step = lr * m_hat / (v_hat.sqrt() + ADAM_EPS);
            if step.is_finite() {
                self.weights[i] -= step;
            }
        }

        self.trust_stats.updates += 1;
        self.project_trust_region(trust_cfg)
    }

    /// Convenience alias for one online clamped Adam batch update.
    pub fn online_update_batch(
        &mut self,
        entries: &[ChunkTransition3D],
        lr: f64,
        trust_cfg: &TrustRegionConfig3D,
    ) -> f64 {
        self.adam_update_clamped(entries, lr, trust_cfg)
    }

    #[inline]
    pub fn param_count(&self) -> usize {
        self.weights.len()
    }

    pub fn forward_active(
        &self,
        phi: &[f64; PHI_DIM_3D_EXACT],
        ctx: &[f64; CHUNK_CTX_DIM_3D],
        z_t: &[f64; SENSORY_DIFF_DIM_3D],
    ) -> [f64; SURROGATE_JAC_DIM_3D] {
        let mut jac = [0.0; SURROGATE_JAC_DIM_3D];
        for m in 0..SENSORY_DIFF_DIM_3D {
            if !channel_active_at_eval_3d(m, ctx, z_t) {
                continue;
            }
            let base = m * PHI_DIM_3D_EXACT * ACTION_DIM_3D;
            let row = &mut jac[m * ACTION_DIM_3D..(m + 1) * ACTION_DIM_3D];
            for (p, &ph) in phi.iter().enumerate() {
                if !channel_phi_active_3d(m, p) || ph.abs() < 1e-12 {
                    continue;
                }
                let off = base + p * ACTION_DIM_3D;
                for c in 0..ACTION_DIM_3D {
                    row[c] += self.weights[off + c] * ph;
                }
            }
        }
        jac
    }

    #[inline]
    pub fn apply(
        jac: &[f64; SURROGATE_JAC_DIM_3D],
        dx: &[f64; ACTION_DIM_3D],
    ) -> [f64; SENSORY_DIFF_DIM_3D] {
        let mut dz = [0.0; SENSORY_DIFF_DIM_3D];
        for (m, out) in dz.iter_mut().enumerate() {
            let row = &jac[m * ACTION_DIM_3D..(m + 1) * ACTION_DIM_3D];
            *out = row[0] * dx[0]
                + row[1] * dx[1]
                + row[2] * dx[2]
                + row[3] * dx[3]
                + row[4] * dx[4]
                + row[5] * dx[5];
        }
        dz
    }

    /// Per-channel active-subspace robust Cauchy IRLS ridge regression.
    /// Solves ONLY the active basis columns for each channel `m`, making 6-DOF fitting ultra-fast!
    pub fn fit_ridge(&mut self, entries: &[ChunkTransition3D], reg: f64) {
        let use_isolated = entries.iter().filter(|t| t.is_isolated).count() >= 120;

        for m in 0..SENSORY_DIFF_DIM_3D {
            let active_ps: Vec<usize> = (0..PHI_DIM_3D_EXACT)
                .filter(|&p| channel_phi_active_3d(m, p))
                .collect();
            if active_ps.is_empty() {
                continue;
            }
            let d = active_ps.len() * ACTION_DIM_3D;
            let mut feats: Vec<Vec<f64>> = Vec::new();
            let mut ys: Vec<f64> = Vec::new();

            for tr in entries {
                if use_isolated && !tr.is_isolated {
                    continue;
                }
                if !channel_active_for_fit_3d(m, &tr.ctx, &tr.z_t, &tr.delta_z) {
                    continue;
                }
                let phi = encode_basis_3d_exact(&tr.ctx, tr.grip_u_loc);
                let mut f = vec![0.0_f64; d];
                for (pi, &p) in active_ps.iter().enumerate() {
                    let ph = phi[p];
                    let off = pi * ACTION_DIM_3D;
                    for c in 0..ACTION_DIM_3D {
                        f[off + c] = ph * tr.delta_x_local[c];
                    }
                }
                feats.push(f);
                ys.push(tr.delta_z[m]);
            }

            if feats.len() < 8 {
                continue;
            }

            let mut sw = vec![1.0_f64; feats.len()];
            let mut w_sol = vec![0.0_f64; d];
            let robust_scale = if (16..=18).contains(&m) { 0.25 } else { 0.03 };
            let n_irls = if matches!(m, 7 | 8 | 12 | 19) { 3 } else { 1 };
            let eff_reg = reg.max(1e-2);

            for iter in 0..n_irls {
                let mut xtx = vec![vec![0.0_f64; d]; d];
                let mut xty = vec![0.0_f64; d];
                for (si, f) in feats.iter().enumerate() {
                    let wt = sw[si];
                    if wt < 1e-6 {
                        continue;
                    }
                    let y = ys[si];
                    for i in 0..d {
                        let fi = f[i];
                        if fi.abs() < 1e-12 {
                            continue;
                        }
                        let wfi = wt * fi;
                        for j in i..d {
                            xtx[i][j] += wfi * f[j];
                        }
                        xty[i] += wfi * y;
                    }
                }
                for (i, row) in xtx.iter_mut().enumerate() {
                    row[i] += eff_reg;
                }
                for i in 0..d {
                    for j in 0..i {
                        xtx[i][j] = xtx[j][i];
                    }
                }
                w_sol = solve_linear_system(&xtx, &xty);

                if iter + 1 < n_irls {
                    for (si, f) in feats.iter().enumerate() {
                        let pred: f64 = f.iter().zip(&w_sol).map(|(a, b)| a * b).sum();
                        let r = (pred - ys[si]) / robust_scale;
                        sw[si] = 1.0 / (1.0 + r * r);
                    }
                }
            }

            let base = m * PHI_DIM_3D_EXACT * ACTION_DIM_3D;
            for (pi, &p) in active_ps.iter().enumerate() {
                let dst = base + p * ACTION_DIM_3D;
                let src = pi * ACTION_DIM_3D;
                self.weights[dst..dst + ACTION_DIM_3D]
                    .copy_from_slice(&w_sol[src..src + ACTION_DIM_3D]);
            }
        }
        self.ridge_fitted = true;
        self.anchor_weights.clone_from(&self.weights);
        self.trust_stats = TrustRegionStats3D::default();
        self.adam_m.clear();
        self.adam_v.clear();
        self.adam_t = 0;
    }
}

fn solve_linear_system(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let mut aug: Vec<Vec<f64>> = (0..n)
        .map(|r| {
            let mut row = a[r].clone();
            row.push(b[r]);
            row
        })
        .collect();
    for col in 0..n {
        let mut piv = col;
        let mut best = aug[col][col].abs();
        for (r, row) in aug.iter().enumerate().skip(col + 1) {
            if row[col].abs() > best {
                best = row[col].abs();
                piv = r;
            }
        }
        if best < 1e-12 {
            continue;
        }
        aug.swap(col, piv);
        let diag = aug[col][col];
        for val in aug[col].iter_mut().take(n + 1).skip(col) {
            *val /= diag;
        }
        let piv_row = aug[col].clone();
        for (r, row) in aug.iter_mut().enumerate().take(n) {
            if r == col {
                continue;
            }
            let f = row[col];
            if f.abs() < 1e-15 {
                continue;
            }
            for k in col..=n {
                row[k] -= f * piv_row[k];
            }
        }
    }
    (0..n)
        .map(|r| {
            let v = aug[r][n];
            if v.is_finite() {
                v
            } else {
                0.0
            }
        })
        .collect()
}

/// Solve a 6x6 damped Gauss-Newton normal system `(J^T W J + reg I) dx = -J^T W z_t`.
fn solve_damped_gn_6x6(
    z_t: &[f64; SENSORY_DIFF_DIM_3D],
    jac: &[f64; SURROGATE_JAC_DIM_3D],
    weights: &[f64; SENSORY_DIFF_DIM_3D],
    trust_reg: f64,
    pin_proximal: bool,
    max_local_norm: f64,
) -> [f64; ACTION_DIM_3D] {
    let mut a = [[0.0_f64; ACTION_DIM_3D]; ACTION_DIM_3D];
    let mut b = [0.0_f64; ACTION_DIM_3D];
    for (r, row) in a.iter_mut().enumerate() {
        row[r] = trust_reg;
    }
    for m in 0..SENSORY_DIFF_DIM_3D {
        let wm = weights[m];
        if wm <= 0.0 {
            continue;
        }
        let row = &jac[m * ACTION_DIM_3D..(m + 1) * ACTION_DIM_3D];
        let zm = z_t[m];
        for r in 0..ACTION_DIM_3D {
            if pin_proximal && r < 3 {
                continue;
            }
            let wr = wm * row[r];
            b[r] -= wr * zm;
            for c in 0..ACTION_DIM_3D {
                if pin_proximal && c < 3 {
                    continue;
                }
                a[r][c] += wr * row[c];
            }
        }
    }
    if pin_proximal {
        for k in 0..3 {
            a[k][k] = 1.0;
            b[k] = 0.0;
        }
    }

    let mut aug = [[0.0_f64; ACTION_DIM_3D + 1]; ACTION_DIM_3D];
    for r in 0..ACTION_DIM_3D {
        aug[r][..ACTION_DIM_3D].copy_from_slice(&a[r]);
        aug[r][ACTION_DIM_3D] = b[r];
    }
    for col in 0..ACTION_DIM_3D {
        let mut piv = col;
        let mut best = aug[col][col].abs();
        for (r, row) in aug.iter().enumerate().skip(col + 1) {
            if row[col].abs() > best {
                best = row[col].abs();
                piv = r;
            }
        }
        if best < 1e-12 {
            continue;
        }
        aug.swap(col, piv);
        let diag = aug[col][col];
        for val in aug[col].iter_mut().take(ACTION_DIM_3D + 1).skip(col) {
            *val /= diag;
        }
        let piv_row = aug[col];
        for (r, row) in aug.iter_mut().enumerate().take(ACTION_DIM_3D) {
            if r == col {
                continue;
            }
            let f = row[col];
            for k in col..=ACTION_DIM_3D {
                row[k] -= f * piv_row[k];
            }
        }
    }

    let mut dx = [0.0_f64; ACTION_DIM_3D];
    for r in 0..ACTION_DIM_3D {
        dx[r] = if aug[r][ACTION_DIM_3D].is_finite() {
            aug[r][ACTION_DIM_3D]
        } else {
            0.0
        };
    }
    if pin_proximal {
        dx[0] = 0.0;
        dx[1] = 0.0;
        dx[2] = 0.0;
    }
    let norm = dx.iter().map(|v| v * v).sum::<f64>().sqrt();
    if norm > max_local_norm && max_local_norm > 0.0 {
        let s = max_local_norm / norm;
        for v in &mut dx {
            *v *= s;
        }
    }
    dx
}

/// Model B (`B4 Surrogate 3D`): pure black-box 6-DOF BilinearJacobian + 6x6 damped Gauss-Newton.
#[derive(Clone, Debug)]
pub struct ChunkWorldSurrogate3D {
    pub jac: BilinearJacobian3D,
    pub weights: [f64; SENSORY_DIFF_DIM_3D],
    pub trust_reg: f64,
    pub max_local_norm: f64,
    pub max_world_step: f64,
}

impl ChunkWorldSurrogate3D {
    pub fn new() -> Self {
        Self {
            jac: BilinearJacobian3D::zeros(),
            weights: DEFAULT_SURROGATE_WEIGHTS_3D,
            trust_reg: 0.72,
            max_local_norm: 0.28,
            max_world_step: 0.16,
        }
    }

    pub fn propose_chunk_steps(
        &self,
        rig: &RigState3D,
        report: &BlackBoxReport3D,
    ) -> Vec<(Vec3, Vec3)> {
        let n = rig.chunks.len();
        let tendon = compute_tendon_reach_3d(rig, report);
        let mut steps = Vec::with_capacity(n);

        for i in 0..n {
            let chunk = &rig.chunks[i];
            let frame = rig.chunk_frame(i);
            let ctx = encode_chunk_context_3d(rig, i, frame, Some(&report.chunk_diffs[i]));
            let mut diff_i = report.chunk_diffs[i];
            if i > 0
                && diff_i.reach_delta.norm_sq() < 1e-6
                && diff_i.grip_outward_dir.norm_sq() < 0.25
            {
                diff_i.reach_delta = tendon[i];
            }
            let grip_u_loc = frame.world_to_local(diff_i.grip_outward_dir.normalized_or_zero());
            let z_t = encode_sensory_diff_local_3d(
                &diff_i,
                frame,
                chunk.target_len,
                rig.total_target_len,
            );
            let phi = encode_basis_3d_exact(&ctx, grip_u_loc);
            let jac = self.jac.forward_active(&phi, &ctx, &z_t);
            let dx = solve_damped_gn_6x6(
                &z_t,
                &jac,
                &self.weights,
                self.trust_reg,
                i == 0,
                self.max_local_norm,
            );
            let (mut da, db) =
                decode_action_world_3d(dx, frame, chunk.target_len, self.max_world_step);
            if i == 0 {
                da = Vec3::zero();
            }
            steps.push((da, db));
        }
        steps
    }
}

impl Default for ChunkWorldSurrogate3D {
    fn default() -> Self {
        Self::new()
    }
}

/// Model A (`B3 Direct 3D`): pure black-box 6-DOF BilinearJacobian + Jacobian-transpose
/// gated reflex using `crate::policy::Mlp` for adaptive 6-DOF channel gating!
#[derive(Clone, Debug)]
pub struct DirectChunkIdm3D {
    pub jac: BilinearJacobian3D,
    pub gate_net: Mlp,
    pub priority: [f64; SENSORY_DIFF_DIM_3D],
    pub reduction_beta: f64,
    pub max_world_step: f64,
}

impl DirectChunkIdm3D {
    pub fn new(rng: &mut SplitMix64) -> Self {
        Self {
            jac: BilinearJacobian3D::zeros(),
            gate_net: Mlp::new_with_output_gain(&[PHI_DIM_3D_EXACT, 16, ACTION_DIM_3D], 0.0, rng),
            priority: DEFAULT_DIRECT_REFLEX_PRIORITY_3D,
            reduction_beta: 0.36,
            max_world_step: 0.16,
        }
    }

    pub fn propose_chunk_steps(
        &self,
        rig: &RigState3D,
        report: &BlackBoxReport3D,
        tau: f64,
    ) -> Vec<(Vec3, Vec3)> {
        let n = rig.chunks.len();
        let tendon = compute_tendon_reach_3d(rig, report);
        let red_beta = (self.reduction_beta * (1.0 - 0.18 * tau)).clamp(0.18, 0.48);
        let mut steps = Vec::with_capacity(n);

        for i in 0..n {
            let chunk = &rig.chunks[i];
            let frame = rig.chunk_frame(i);
            let ctx = encode_chunk_context_3d(rig, i, frame, Some(&report.chunk_diffs[i]));
            let mut diff_i = report.chunk_diffs[i];
            if i > 0
                && diff_i.reach_delta.norm_sq() < 1e-6
                && diff_i.grip_outward_dir.norm_sq() < 0.25
            {
                diff_i.reach_delta = tendon[i];
            }
            let grip_u_loc = frame.world_to_local(diff_i.grip_outward_dir.normalized_or_zero());
            let z_t = encode_sensory_diff_local_3d(
                &diff_i,
                frame,
                chunk.target_len,
                rig.total_target_len,
            );
            let phi = encode_basis_3d_exact(&ctx, grip_u_loc);
            let jac = self.jac.forward_active(&phi, &ctx, &z_t);
            let gate_raw = self.gate_net.forward(&phi);

            let mut raw_dx = [0.0_f64; ACTION_DIM_3D];
            for m in 0..SENSORY_DIFF_DIM_3D {
                let dzm = (-red_beta * self.priority[m] * z_t[m]).clamp(-3.0, 3.0);
                let row = &jac[m * ACTION_DIM_3D..(m + 1) * ACTION_DIM_3D];
                for c in 0..ACTION_DIM_3D {
                    raw_dx[c] += row[c] * dzm;
                }
            }
            let norm = raw_dx.iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm > 0.35 {
                let s = 0.35 / norm;
                for v in &mut raw_dx {
                    *v *= s;
                }
            }
            let mut action = [0.0_f64; ACTION_DIM_3D];
            for c in 0..ACTION_DIM_3D {
                action[c] = sigmoid(gate_raw[c] + 1.6) * raw_dx[c];
            }
            if i == 0 {
                action[0] = 0.0;
                action[1] = 0.0;
                action[2] = 0.0;
            }
            let (mut da, db) =
                decode_action_world_3d(action, frame, chunk.target_len, self.max_world_step);
            if i == 0 {
                da = Vec3::zero();
            }
            steps.push((da, db));
        }
        steps
    }
}

/// Strictly isolated bipartite 3D motor babbling collecting clean 6-DOF transitions
/// using ONLY `BlackBoxVerifier3D` (zero analytical gradients!).
pub fn run_motor_babbling_3d(
    rig_template: &RigState3D,
    anatomy: &HandAnatomy,
    num_episodes: usize,
    seed: u64,
) -> Vec<ChunkTransition3D> {
    let mut rng = SplitMix64::new(seed);
    let mut verifier =
        BlackBoxVerifier3D::new(SenseSwitches3D::default(), SenseWeights3D::default());
    let n = rig_template.chunks.len();
    let mut transitions = Vec::with_capacity(num_episodes * 20);

    for ep in 0..num_episodes {
        let mut rig = rig_template.clone();
        // Random 3D pose perturbation so Jacobian basis sees diverse 3D orientations, bends & contacts.
        for &i in &rig.topo_order {
            let p_end = if i == 0 {
                rig.scaffold.root_pin
            } else {
                rig.chunks[rig.parent_chunk[i].unwrap()].anchor_b
            };
            let cur_dir = rig.chunks[i].dir().normalized_or_zero();
            let axis = unit_vec3(&mut rng);
            let ang = rng.uniform(-0.75, 0.75);
            let new_dir = rotate_around_axis(cur_dir, axis, ang).normalized_or_zero();
            let len = rig.chunks[i].target_len * rng.uniform(0.92, 1.08);
            rig.chunks[i].anchor_a = p_end + gaussian_vec3(&mut rng, 0.025);
            rig.chunks[i].anchor_b = rig.chunks[i].anchor_a + new_dir * len;
        }
        rig.chunks[0].anchor_a = rig.scaffold.root_pin + gaussian_vec3(&mut rng, 0.02);

        // Diverse synthetic babble task (alternating reach + sphere grip so tactile basis is active).
        let task = if ep % 2 == 0 {
            let pts: Vec<PointTarget3D> = FingerId::ALL
                .iter()
                .map(|&f| {
                    let tip = anatomy.fingertip(f);
                    let pos = rig.chunks[tip].anchor_b + gaussian_vec3(&mut rng, 0.55);
                    PointTarget3D {
                        chunk_id: tip,
                        end: ChunkEnd::Distal,
                        pos,
                        radius: 0.12,
                        weight: 1.0,
                    }
                })
                .collect();
            TaskSpec3D {
                name: "babble_reach_3d".into(),
                intent: IntentInvariants3D {
                    point_targets: pts,
                    pinch_targets: Vec::new(),
                    object_grip: None,
                    support_base_x: (-0.45, 0.45),
                    support_base_z: (-0.45, 0.45),
                    gravity: 9.81,
                    tilt_x: rng.uniform(-0.2, 0.2),
                    tilt_z: rng.uniform(-0.2, 0.2),
                },
                style: StylePrior3D::default(),
                eps_tol: 0.25,
            }
        } else {
            let r = rng.uniform(0.45, 0.72);
            let center = Vec3::new(
                rng.uniform(-0.15, 0.25),
                rng.uniform(2.0, 2.55),
                rng.uniform(0.55, 1.05),
            );
            let contacts: Vec<(usize, ChunkEnd)> = FingerId::ALL
                .iter()
                .map(|&f| (anatomy.fingertip(f), ChunkEnd::Distal))
                .collect();
            TaskSpec3D {
                name: "babble_grip_3d".into(),
                intent: IntentInvariants3D {
                    point_targets: Vec::new(),
                    pinch_targets: Vec::new(),
                    object_grip: Some(ObjectGripTarget3D {
                        center,
                        radius: r,
                        contact_chunks: contacts,
                        contact_tol: 0.08,
                        closure_tol: 0.20,
                        contact_weight: 1.2,
                        closure_weight: 2.0,
                        penetration_weight: 4.5,
                    }),
                    support_base_x: (-0.50, 0.50),
                    support_base_z: (-0.45, 0.55),
                    gravity: 9.81,
                    tilt_x: rng.uniform(-0.18, 0.18),
                    tilt_z: rng.uniform(-0.18, 0.18),
                },
                style: StylePrior3D::default(),
                eps_tol: 0.25,
            }
        };

        let base_report = verifier.evaluate(&rig, &task);
        // Isolate non-adjacent chunks by depth parity (bipartite 2-color batches) + single-chunk probes.
        let mut active_even = Vec::new();
        let mut active_odd = Vec::new();
        for (i, &depth) in rig.chunk_depth.iter().enumerate().take(n) {
            if depth.is_multiple_of(2) {
                active_even.push(i);
            } else {
                active_odd.push(i);
            }
        }
        // Probe even and odd subsets independently so NO tied neighbor moves simultaneously!
        for group in [&active_even, &active_odd] {
            let mut next_rig = rig.clone();
            let mut deltas = vec![(Vec3::zero(), Vec3::zero(), [0.0; ACTION_DIM_3D]); n];
            let frames: Vec<ChunkFrame3D> = (0..n).map(|i| rig.chunk_frame(i)).collect();
            for &i in group {
                let f = frames[i];
                let scale = rig.chunks[i].target_len.max(0.1);
                let step = 0.045;
                let mut dx = [0.0; ACTION_DIM_3D];
                for val in &mut dx {
                    *val = rng.gaussian(step);
                }
                let da = f.local_to_world(Vec3::new(dx[0], dx[1], dx[2]) * scale);
                let db = f.local_to_world(Vec3::new(dx[3], dx[4], dx[5]) * scale);
                next_rig.chunks[i].anchor_a += da;
                next_rig.chunks[i].anchor_b += db;
                deltas[i] = (da, db, dx);
            }
            let next_report = verifier.evaluate(&next_rig, &task);
            for &i in group {
                let f = frames[i];
                let len = rig.chunks[i].target_len;
                let ctx = encode_chunk_context_3d(&rig, i, f, Some(&base_report.chunk_diffs[i]));
                let grip_u_loc = f.world_to_local(
                    base_report.chunk_diffs[i]
                        .grip_outward_dir
                        .normalized_or_zero(),
                );
                let z0 = encode_sensory_diff_local_3d(
                    &base_report.chunk_diffs[i],
                    f,
                    len,
                    rig.total_target_len,
                );
                let z1 = encode_sensory_diff_local_3d(
                    &next_report.chunk_diffs[i],
                    f,
                    len,
                    rig.total_target_len,
                );
                let mut dz = [0.0; SENSORY_DIFF_DIM_3D];
                for m in 0..SENSORY_DIFF_DIM_3D {
                    dz[m] = z1[m] - z0[m];
                }
                transitions.push(ChunkTransition3D {
                    ctx,
                    grip_u_loc,
                    z_t: z0,
                    delta_x_local: deltas[i].2,
                    delta_z: dz,
                    is_isolated: true,
                });
            }
        }
    }

    transitions
}

// ============================================================================
// 5. 3D Solvers (B0 Analytical 3D, B1 SPSA 3D, B3 Direct 3D, B4 Surrogate 3D)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlackBoxArm3D {
    B0Analytical,
    B1Spsa,
    B3Direct,
    B4Surrogate,
}

impl BlackBoxArm3D {
    pub fn label(self) -> &'static str {
        match self {
            Self::B0Analytical => "B0 Analytical V4 3D",
            Self::B1Spsa => "B1 SPSA 3D",
            Self::B3Direct => "B3 Direct 3D",
            Self::B4Surrogate => "B4 Surrogate 3D",
        }
    }
}

#[derive(Clone, Debug)]
pub struct EpisodeOutcome3D {
    pub rig: RigState3D,
    pub arm: BlackBoxArm3D,
    pub passed: bool,
    pub deferred: bool,
    pub final_v_total: f64,
    pub final_excess: f64,
    pub max_seam_gap: f64,
    pub max_penetration: f64,
    pub grip_shell_max_err: f64,
    pub closure_norm: f64,
    pub verifier_calls: usize,
    pub accepted_steps: usize,
    pub rejected_steps: usize,
    pub dat_half_accepts: usize,
    pub ticks: usize,
    pub resets: usize,
}

fn project_kinematic_seams_3d(rig: &mut RigState3D, iters: usize) {
    let n = rig.chunks.len();
    for _ in 0..iters {
        // 1. Anchor root chunk 0 proximal end.
        let r0 = rig.scaffold.root_pin;
        rig.chunks[0].anchor_a = r0;
        let d0 = rig.chunks[0].dir().normalized_or_zero();
        if d0.norm_sq() > EPS {
            rig.chunks[0].anchor_b = r0 + d0 * rig.chunks[0].target_len;
        }
        // 2. Seam & length projection top-down along kinematic tree.
        for &i in &rig.topo_order {
            if i == 0 {
                continue;
            }
            if let Some(p) = rig.parent_chunk[i] {
                let target_a = rig.chunks[p].anchor_b;
                let mid_a = (rig.chunks[i].anchor_a + target_a) * 0.5;
                rig.chunks[i].anchor_a = mid_a;
                rig.chunks[p].anchor_b = mid_a;
            }
            let d = rig.chunks[i].dir();
            let l = d.norm();
            if l > 1e-9 {
                let corr = d * ((l - rig.chunks[i].target_len) * 0.35 / l);
                rig.chunks[i].anchor_b -= corr;
            }
        }
        let _ = n;
    }
    rig.chunks[0].anchor_a = rig.scaffold.root_pin;
}

/// Tree-aware 3D orthogonal MacroReset keeping all 19 overlap seams intact.
fn apply_macro_reset_3d(
    rig: &mut RigState3D,
    best_rig: Option<&RigState3D>,
    radius: f64,
    rng: &mut SplitMix64,
) {
    if let Some(b) = best_rig {
        *rig = b.clone();
    }
    let n = rig.chunks.len();
    let max_depth = rig.chunk_depth.iter().copied().max().unwrap_or(1).max(1) as f64;
    let mut distal_shift = vec![Vec3::zero(); n];

    for &i in &rig.topo_order {
        let parent_shift = rig.parent_chunk[i].map_or(Vec3::zero(), |p| distal_shift[p]);
        let depth_frac = ((rig.chunk_depth[i] + 1) as f64) / max_depth;
        let dir = unit_vec3(rng);
        let step = radius * 0.14 * depth_frac;
        let cur_dir = (rig.chunks[i].dir() + dir * step).normalized_or_zero();
        let new_a = if i == 0 {
            rig.scaffold.root_pin
        } else {
            rig.chunks[i].anchor_a + parent_shift
        };
        let old_b = rig.chunks[i].anchor_b;
        let new_b = new_a + cur_dir * rig.chunks[i].target_len;
        distal_shift[i] = new_b - old_b;
        rig.chunks[i].anchor_a = new_a;
        rig.chunks[i].anchor_b = new_b;
        rig.chunks[i].mom_a = Vec3::zero();
        rig.chunks[i].mom_b = Vec3::zero();
    }
    for (cid, anchor) in &mut rig.scaffold.guide_anchors {
        *anchor = rig.chunks[*cid].midpoint();
    }
}

pub fn audit_rig_3d(rig: &RigState3D, task: &TaskSpec3D) -> (f64, f64, f64, f64) {
    let mut max_seam = (rig.chunks[0].anchor_a - rig.scaffold.root_pin).norm();
    for t in &rig.ties {
        let g = (rig.chunks[t.chunk_a].end(t.end_a) - rig.chunks[t.chunk_b].end(t.end_b)).norm();
        max_seam = max_seam.max(g);
    }
    let mut max_pen = 0.0_f64;
    let n = rig.chunks.len();
    for i in 0..n {
        for j in (i + 1)..n {
            let CollisionRule::Collide { extra_margin, .. } = rig.collision_rule(i, j) else {
                continue;
            };
            let ci = &rig.chunks[i];
            let cj = &rig.chunks[j];
            let (s, t) =
                closest_points_segments_3d(ci.anchor_a, ci.anchor_b, cj.anchor_a, cj.anchor_b);
            let pi = ci.anchor_a + (ci.anchor_b - ci.anchor_a) * s;
            let pj = cj.anchor_a + (cj.anchor_b - cj.anchor_a) * t;
            let pen = (ci.radius + cj.radius + extra_margin) - (pi - pj).norm();
            max_pen = max_pen.max(pen);
        }
    }
    let (mut shell_max, mut closure) = (0.0_f64, 0.0_f64);
    if let Some(grip) = &task.intent.object_grip {
        let mut sum_u = Vec3::zero();
        for &(cid, end) in &grip.contact_chunks {
            let p = rig.chunks[cid].end(end);
            let d = (p - grip.center).norm();
            let r_shell = grip.radius + rig.chunks[cid].radius;
            shell_max = shell_max.max((d - r_shell).abs());
            if d < r_shell {
                max_pen = max_pen.max(r_shell - d);
            }
            sum_u += (p - grip.center).normalized_or_zero();
        }
        closure = (sum_u / (grip.contact_chunks.len().max(1) as f64)).norm();
    }
    (max_seam, max_pen, shell_max, closure)
}

#[derive(Clone, Copy, Debug)]
pub struct SolverConfig3D {
    pub max_ticks: usize,
    pub seed: u64,
}

impl Default for SolverConfig3D {
    fn default() -> Self {
        Self {
            max_ticks: 160,
            seed: 2026_0303,
        }
    }
}

pub fn solve_episode_3d(
    rig_init: &RigState3D,
    task: &TaskSpec3D,
    arm: BlackBoxArm3D,
    direct_idm: Option<&DirectChunkIdm3D>,
    surrogate: Option<&ChunkWorldSurrogate3D>,
    cfg: &SolverConfig3D,
) -> EpisodeOutcome3D {
    let mut rig = rig_init.clone();
    let mut rng = SplitMix64::new(cfg.seed);
    let switches = SenseSwitches3D::default();
    let weights = SenseWeights3D::default();
    let mut verifier = BlackBoxVerifier3D::new(switches, weights);
    let hcfg = HomeostatConfig::default();
    let mut homeostat = HomeostatState::new();
    let proxy_rig = make_proxy_rig(rig.chunks.len());
    let mut best_rig_3d: Option<RigState3D> = None;
    let mut best_v_3d = f64::INFINITY;

    let mut active_report = verifier.evaluate(&rig, task);
    let mut accepted_steps = 0usize;
    let mut rejected_steps = 0usize;
    let mut dat_half_accepts = 0usize;
    let mut trust_scale = 1.0_f64;
    let mut final_ticks = 0usize;
    let mut deferred = false;
    let mut passed = false;

    for tick in 0..cfg.max_ticks {
        final_ticks = tick + 1;
        if active_report.v_total < best_v_3d {
            best_v_3d = active_report.v_total;
            best_rig_3d = Some(rig.clone());
        }
        let proxy_rep = to_proxy_sense_report(&active_report);
        let regime = homeostat.tick(&proxy_rig, &proxy_rep, &hcfg);

        if active_report.excess_error <= 0.0 && regime == Regime::Consolidate {
            passed = true;
            break;
        }
        if active_report.excess_error <= 0.0 && tick >= 25 {
            let (seam, pen, _, _) = audit_rig_3d(&rig, task);
            if seam < 0.05 && pen < 0.04 {
                passed = true;
                break;
            }
        }
        if regime == Regime::Defer {
            deferred = true;
            break;
        }
        if regime == Regime::MacroReset {
            apply_macro_reset_3d(
                &mut rig,
                best_rig_3d.as_ref(),
                homeostat.current_reset_radius(&hcfg),
                &mut rng,
            );
            active_report = verifier.evaluate(&rig, task);
            trust_scale = 0.70;
            continue;
        }

        match arm {
            BlackBoxArm3D::B0Analytical => {
                // Uses exact analytical 3D gradients (reference upper bound).
                let rep = evaluate_senses_3d(&rig, task, switches, &weights);
                let lr = 0.0115;
                let mu = homeostat.momentum_damping(&hcfg) * 0.65;
                for (i, c) in rig.chunks.iter_mut().enumerate() {
                    let g = rep.chunk_grads[i];
                    let ga = g.grad_a;
                    let gb = g.grad_b;
                    let na = ga.norm();
                    let nb = gb.norm();
                    let ca = if na > 25.0 { ga * (25.0 / na) } else { ga };
                    let cb = if nb > 25.0 { gb * (25.0 / nb) } else { gb };
                    c.mom_a = c.mom_a * mu - ca * lr;
                    c.mom_b = c.mom_b * mu - cb * lr;
                    if i > 0 {
                        c.anchor_a += c.mom_a;
                    }
                    c.anchor_b += c.mom_b;
                }
                rig.chunks[0].anchor_a = rig.scaffold.root_pin;
                project_kinematic_seams_3d(&mut rig, 2);
                for (cid, anchor) in &mut rig.scaffold.guide_anchors {
                    let mid = rig.chunks[*cid].midpoint();
                    *anchor += (mid - *anchor) * 0.12;
                }
                let next_rep = verifier.evaluate(&rig, task);
                if next_rep.v_total <= active_report.v_total + 0.08 {
                    accepted_steps += 1;
                } else {
                    rejected_steps += 1;
                }
                active_report = next_rep;
            }
            BlackBoxArm3D::B1Spsa => {
                // Classic black-box SPSA: 2 perturbed oracle evaluations per tick, zero IDM.
                let n = rig.chunks.len();
                let c_k = (0.045 / ((tick + 1) as f64).powf(0.101)).max(0.012);
                let a_k = (0.014 / ((tick + 10) as f64).powf(0.45)).max(0.002);
                let mut signs = Vec::with_capacity(n);
                let mut rig_plus = rig.clone();
                let mut rig_minus = rig.clone();
                for i in 0..n {
                    let da = Vec3::new(
                        if rng.next_f64() < 0.5 { -1.0 } else { 1.0 },
                        if rng.next_f64() < 0.5 { -1.0 } else { 1.0 },
                        if rng.next_f64() < 0.5 { -1.0 } else { 1.0 },
                    );
                    let db = Vec3::new(
                        if rng.next_f64() < 0.5 { -1.0 } else { 1.0 },
                        if rng.next_f64() < 0.5 { -1.0 } else { 1.0 },
                        if rng.next_f64() < 0.5 { -1.0 } else { 1.0 },
                    );
                    signs.push((da, db));
                    if i > 0 {
                        rig_plus.chunks[i].anchor_a += da * c_k;
                        rig_minus.chunks[i].anchor_a -= da * c_k;
                    }
                    rig_plus.chunks[i].anchor_b += db * c_k;
                    rig_minus.chunks[i].anchor_b -= db * c_k;
                }
                let f_plus = verifier.evaluate(&rig_plus, task).v_total;
                let f_minus = verifier.evaluate(&rig_minus, task).v_total;
                let gh = ((f_plus - f_minus) / (2.0 * c_k)).clamp(-25.0, 25.0);
                let mut cand = rig.clone();
                for (i, &(da, db)) in signs.iter().enumerate() {
                    if i > 0 {
                        cand.chunks[i].anchor_a -= da * (a_k * gh);
                    }
                    cand.chunks[i].anchor_b -= db * (a_k * gh);
                }
                project_kinematic_seams_3d(&mut cand, 2);
                let cand_rep = verifier.evaluate(&cand, task);
                if cand_rep.v_total <= active_report.v_total + 0.05 {
                    rig = cand;
                    active_report = cand_rep;
                    accepted_steps += 1;
                } else {
                    rejected_steps += 1;
                }
            }
            BlackBoxArm3D::B3Direct | BlackBoxArm3D::B4Surrogate => {
                let tau = (tick as f64) / (cfg.max_ticks.max(1) as f64);
                let proposed = match arm {
                    BlackBoxArm3D::B3Direct => direct_idm
                        .expect("B3Direct requires DirectChunkIdm3D")
                        .propose_chunk_steps(&rig, &active_report, tau),
                    BlackBoxArm3D::B4Surrogate => surrogate
                        .expect("B4Surrogate requires ChunkWorldSurrogate3D")
                        .propose_chunk_steps(&rig, &active_report),
                    _ => unreachable!(),
                };

                let mut cand = rig.clone();
                let step_mult = if regime == Regime::Perturb {
                    trust_scale * 0.85
                } else {
                    trust_scale
                };
                for (i, &(da, db)) in proposed.iter().enumerate() {
                    let mut p_a = da * step_mult;
                    let mut p_b = db * step_mult;
                    if regime == Regime::Perturb {
                        p_a += gaussian_vec3(&mut rng, 0.012);
                        p_b += gaussian_vec3(&mut rng, 0.012);
                    }
                    if i > 0 {
                        cand.chunks[i].anchor_a += p_a;
                    }
                    cand.chunks[i].anchor_b += p_b;
                }
                cand.chunks[0].anchor_a = cand.scaffold.root_pin;
                project_kinematic_seams_3d(&mut cand, 2);
                for (cid, anchor) in &mut cand.scaffold.guide_anchors {
                    let mid = cand.chunks[*cid].midpoint();
                    *anchor += (mid - *anchor) * 0.14;
                }
                let cand_rep = verifier.evaluate(&cand, task);
                let slack = if regime == Regime::Perturb {
                    0.35
                } else {
                    0.02
                };
                let full_ok = cand_rep.v_total <= active_report.v_total + slack;

                let mut chosen = cand;
                let mut chosen_rep = cand_rep;
                let mut accepted = full_ok;
                let mut used_half = false;

                // NeDO-DAT 1-shot half-step truncation (alpha = 0.45) on overshoot!
                if !full_ok
                    && regime == Regime::Refine
                    && chosen_rep.v_total <= active_report.v_total + 1.5
                {
                    const DAT_TRUNC_ALPHA: f64 = 0.45;
                    let mut cand_half = rig.clone();
                    for (i, &(da, db)) in proposed.iter().enumerate() {
                        if i > 0 {
                            cand_half.chunks[i].anchor_a += da * (step_mult * DAT_TRUNC_ALPHA);
                        }
                        cand_half.chunks[i].anchor_b += db * (step_mult * DAT_TRUNC_ALPHA);
                    }
                    cand_half.chunks[0].anchor_a = cand_half.scaffold.root_pin;
                    project_kinematic_seams_3d(&mut cand_half, 2);
                    for (cid, anchor) in &mut cand_half.scaffold.guide_anchors {
                        let mid = cand_half.chunks[*cid].midpoint();
                        *anchor += (mid - *anchor) * 0.14;
                    }
                    let half_rep = verifier.evaluate(&cand_half, task);
                    if half_rep.v_total < active_report.v_total {
                        chosen = cand_half;
                        chosen_rep = half_rep;
                        accepted = true;
                        used_half = true;
                    }
                }

                if accepted {
                    rig = chosen;
                    active_report = chosen_rep;
                    accepted_steps += 1;
                    if used_half {
                        dat_half_accepts += 1;
                        trust_scale = (trust_scale * 0.78).max(0.20);
                    } else {
                        trust_scale = (trust_scale * 1.12).min(1.85);
                    }
                } else {
                    rejected_steps += 1;
                    trust_scale = (trust_scale * 0.55).max(0.18);
                }
            }
        }
    }

    // Check final pass if budget completed inside satisficing region R(I, S).
    if !passed && !deferred && active_report.excess_error <= 0.0 {
        passed = true;
    }
    if let Some(best) = best_rig_3d {
        if !passed && !deferred {
            let best_rep = evaluate_senses_3d(&best, task, switches, &weights);
            if best_rep.v_total < active_report.v_total {
                rig = best;
                active_report = BlackBoxReport3D {
                    v_kinematic: best_rep.v_kinematic,
                    v_physics: best_rep.v_physics,
                    v_visual: best_rep.v_visual,
                    v_total: best_rep.v_total,
                    excess_error: best_rep.excess_error,
                    chunk_diffs: active_report.chunk_diffs,
                };
            }
        }
    }

    let (max_seam_gap, max_penetration, grip_shell_max_err, closure_norm) =
        audit_rig_3d(&rig, task);
    EpisodeOutcome3D {
        rig,
        arm,
        passed,
        deferred,
        final_v_total: active_report.v_total,
        final_excess: active_report.excess_error,
        max_seam_gap,
        max_penetration,
        grip_shell_max_err,
        closure_norm,
        verifier_calls: verifier.eval_calls,
        accepted_steps,
        rejected_steps,
        dat_half_accepts,
        ticks: final_ticks,
        resets: homeostat.resets,
    }
}

// ============================================================================
// 6. 3D Benchmark Task Suite (Splay, Pinch, Sphere Grip, Impossible Boulder)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandTaskKind3D {
    Splay,
    Pinch,
    SphereGrip,
    ImpossibleBoulder,
}

#[derive(Clone, Debug)]
pub struct HandTask3D {
    pub kind: HandTaskKind3D,
    pub spec: TaskSpec3D,
}

pub fn build_hand3d_suite(rig: &RigState3D, anatomy: &HandAnatomy) -> Vec<HandTask3D> {
    let mut tasks = Vec::with_capacity(10);

    // 1. 3D Splay (3 distinct 3D fanned targets across X, Y, AND Z).
    for (idx, (spread, z_wave, tilt_x, tilt_z)) in [
        (1.22, 0.35, 0.10, 0.06),
        (1.30, -0.28, -0.08, 0.10),
        (1.16, 0.42, 0.12, -0.08),
    ]
    .iter()
    .enumerate()
    {
        let mut pts = Vec::new();
        for (fi, &f) in FingerId::ALL.iter().enumerate() {
            let tip = anatomy.fingertip(f);
            let rest_p = rig.chunks[tip].anchor_b;
            let z_off = z_wave * ((fi as f64) - 2.0) * 0.22;
            let target = Vec3::new(
                rest_p.x * spread,
                rest_p.y + 0.08 * ((fi % 2) as f64),
                rest_p.z + z_off,
            );
            pts.push(PointTarget3D {
                chunk_id: tip,
                end: ChunkEnd::Distal,
                pos: target,
                radius: 0.14,
                weight: 1.0,
            });
        }
        tasks.push(HandTask3D {
            kind: HandTaskKind3D::Splay,
            spec: TaskSpec3D {
                name: format!("splay3d_{idx}"),
                intent: IntentInvariants3D {
                    point_targets: pts,
                    pinch_targets: Vec::new(),
                    object_grip: None,
                    support_base_x: (-0.55, 0.55),
                    support_base_z: (-0.50, 0.65),
                    gravity: 9.81,
                    tilt_x: *tilt_x,
                    tilt_z: *tilt_z,
                },
                style: StylePrior3D {
                    compactness: 0.30,
                    angularity: 0.35,
                    lean_bias: 0.0,
                },
                eps_tol: 0.42,
            },
        });
    }

    // 2. 3D Precision Pinch (Thumb-Index opposition in front of the palm along +Z).
    for (idx, (anchor_pos, gap)) in [
        (Vec3::new(0.65, 2.22, 0.82), 0.24),
        (Vec3::new(0.55, 2.34, 0.74), 0.26),
        (Vec3::new(0.70, 2.15, 0.90), 0.25),
    ]
    .iter()
    .enumerate()
    {
        tasks.push(HandTask3D {
            kind: HandTaskKind3D::Pinch,
            spec: TaskSpec3D {
                name: format!("pinch3d_{idx}"),
                intent: IntentInvariants3D {
                    point_targets: Vec::new(),
                    pinch_targets: vec![PinchTarget3D {
                        chunk_a: anatomy.fingertip(FingerId::Thumb),
                        end_a: ChunkEnd::Distal,
                        chunk_b: anatomy.fingertip(FingerId::Index),
                        end_b: ChunkEnd::Distal,
                        target_gap: *gap,
                        gap_tol: 0.05,
                        anchor: Some((*anchor_pos, 0.22)),
                        weight: 1.5,
                    }],
                    object_grip: None,
                    support_base_x: (-0.55, 0.55),
                    support_base_z: (-0.50, 0.65),
                    gravity: 9.81,
                    tilt_x: 0.06,
                    tilt_z: 0.05,
                },
                style: StylePrior3D::default(),
                eps_tol: 0.48,
            },
        });
    }

    // 3. 3D 5-Finger Sphere Grasps (Thumb genuinely opposes Index/Middle/Ring/Pinky across +Z!).
    let contacts: Vec<(usize, ChunkEnd)> = FingerId::ALL
        .iter()
        .map(|&f| (anatomy.fingertip(f), ChunkEnd::Distal))
        .collect();
    for (idx, (center, radius)) in [
        (Vec3::new(0.08, 2.28, 0.78), 0.64),
        (Vec3::new(0.12, 2.22, 0.84), 0.58),
        (Vec3::new(0.02, 2.32, 0.74), 0.68),
    ]
    .iter()
    .enumerate()
    {
        tasks.push(HandTask3D {
            kind: HandTaskKind3D::SphereGrip,
            spec: TaskSpec3D {
                name: format!("grip3d_{idx}"),
                intent: IntentInvariants3D {
                    point_targets: Vec::new(),
                    pinch_targets: Vec::new(),
                    object_grip: Some(ObjectGripTarget3D {
                        center: *center,
                        radius: *radius,
                        contact_chunks: contacts.clone(),
                        contact_tol: 0.08,
                        closure_tol: 0.36,
                        contact_weight: 1.4,
                        closure_weight: 2.4,
                        penetration_weight: 4.0,
                    }),
                    support_base_x: (-0.65, 0.65),
                    support_base_z: (-0.55, 0.75),
                    gravity: 9.81,
                    tilt_x: 0.05,
                    tilt_z: 0.04,
                },
                style: StylePrior3D::default(),
                eps_tol: 0.75,
            },
        });
    }

    // 4. Impossible Oversized 3D Boulder (honesty deferral verification via unmodified HomeostatState).
    tasks.push(HandTask3D {
        kind: HandTaskKind3D::ImpossibleBoulder,
        spec: TaskSpec3D {
            name: "impossible_boulder_3d".into(),
            intent: IntentInvariants3D {
                point_targets: Vec::new(),
                pinch_targets: Vec::new(),
                object_grip: Some(ObjectGripTarget3D {
                    center: Vec3::new(0.0, 2.9, 2.4),
                    radius: 2.6,
                    contact_chunks: contacts,
                    contact_tol: 0.04,
                    closure_tol: 0.05,
                    contact_weight: 2.0,
                    closure_weight: 4.0,
                    penetration_weight: 6.0,
                }),
                support_base_x: (-0.30, 0.30),
                support_base_z: (-0.30, 0.30),
                gravity: 9.81,
                tilt_x: 0.0,
                tilt_z: 0.0,
            },
            style: StylePrior3D::default(),
            eps_tol: 0.15,
        },
    });

    tasks
}

// ============================================================================
// 7. 3D Wall #2 Unsupervised Discovery (Shuffled, Unlabeled, Noisy Point Clouds)
// ============================================================================

#[derive(Clone, Debug)]
pub struct DiscoveryReport3D {
    pub label: String,
    pub sigma_obs: f64,
    pub edge_precision: f64,
    pub edge_recall: f64,
    pub tie_precision: f64,
    pub tie_recall: f64,
    pub root_correct: bool,
    pub len_mae: f64,
    pub bend_mae: f64,
}

#[derive(Clone, Debug)]
pub struct MotionStream3D {
    pub frames: Vec<Vec<Vec3>>,
    pub gt_edges: Vec<(usize, usize)>,
    pub gt_lengths: Vec<f64>,
    pub gt_tie_pairs: Vec<(usize, usize)>,
    pub gt_chunk_lms: Vec<(usize, usize)>,
    pub gt_root_lm: usize,
    pub gt_tie_bends: Vec<(f64, f64)>,
}

#[inline]
fn canon_edge(u: usize, v: usize) -> (usize, usize) {
    if u < v {
        (u, v)
    } else {
        (v, u)
    }
}

pub fn record_motion_stream_3d(
    rig: &RigState3D,
    num_frames: usize,
    sigma_obs: f64,
    seed: u64,
) -> MotionStream3D {
    let n_chunks = rig.chunks.len();
    let n_lm = n_chunks + 1;
    let mut rng = SplitMix64::new(seed);

    let mut chunk_prox = vec![0usize; n_chunks];
    let mut chunk_dist = vec![0usize; n_chunks];
    for (next_lm, &c) in (1usize..).zip(rig.topo_order.iter()) {
        chunk_prox[c] = rig.parent_chunk[c].map_or(0, |p| chunk_dist[p]);
        chunk_dist[c] = next_lm;
    }

    // Random Fisher-Yates permutation so discovery has ZERO index-order clues.
    let mut gt_to_obs: Vec<usize> = (0..n_lm).collect();
    for i in (1..n_lm).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        gt_to_obs.swap(i, j);
    }

    let mut child_tie: Vec<Option<&OverlapTiePoint3D>> = vec![None; n_chunks];
    for t in &rig.ties {
        let child = if rig.chunk_depth[t.chunk_a] <= rig.chunk_depth[t.chunk_b] {
            t.chunk_b
        } else {
            t.chunk_a
        };
        child_tie[child] = Some(t);
    }

    let mut frames = Vec::with_capacity(num_frames);
    for _ in 0..num_frames {
        let mut pts = vec![Vec3::zero(); n_lm];
        let mut dirs = vec![Vec3::zero(); n_chunks];
        pts[0] = rig.scaffold.root_pin;
        for &c in &rig.topo_order {
            let len = rig.chunks[c].target_len;
            let rest_d = rig.chunks[c].dir().normalized_or_zero();
            let dir = if let Some(p) = rig.parent_chunk[c] {
                let t = child_tie[c].unwrap();
                let pd = dirs[p];
                // Sample across the full anatomical 3D bend cone so discovery recovers [min_bend, max_bend] tightly.
                let ref_axis = if pd.x.abs() < 0.85 {
                    Vec3::new(1.0, 0.0, 0.0)
                } else {
                    Vec3::new(0.0, 0.0, 1.0)
                };
                let b1 = pd.cross(ref_axis).normalized_or_zero();
                let b2 = pd.cross(b1).normalized_or_zero();
                let az = rng.uniform(0.0, std::f64::consts::TAU);
                let ortho = (b1 * az.cos() + b2 * az.sin()).normalized_or_zero();
                let u = rng.next_f64();
                let bend = if u < 0.10 {
                    t.min_bend
                } else if u > 0.90 {
                    t.max_bend
                } else {
                    rng.uniform(t.min_bend, t.max_bend)
                };
                (pd * bend.cos() + ortho * bend.sin()).normalized_or_zero()
            } else {
                // Slight wrist 3D sway around root pin.
                let axis = unit_vec3(&mut rng);
                rotate_around_axis(rest_d, axis, rng.uniform(-0.30, 0.30)).normalized_or_zero()
            };
            dirs[c] = dir;
            pts[chunk_dist[c]] = pts[chunk_prox[c]] + dir * len;
        }
        let mut obs = vec![Vec3::zero(); n_lm];
        for (gt_i, &obs_i) in gt_to_obs.iter().enumerate() {
            obs[obs_i] = if sigma_obs > 0.0 {
                pts[gt_i] + gaussian_vec3(&mut rng, sigma_obs)
            } else {
                pts[gt_i]
            };
        }
        frames.push(obs);
    }

    let gt_chunk_lms: Vec<(usize, usize)> = (0..n_chunks)
        .map(|c| (gt_to_obs[chunk_prox[c]], gt_to_obs[chunk_dist[c]]))
        .collect();
    let gt_edges: Vec<(usize, usize)> = gt_chunk_lms
        .iter()
        .map(|&(u, v)| canon_edge(u, v))
        .collect();
    let gt_lengths: Vec<f64> = rig.chunks.iter().map(|c| c.target_len).collect();
    let gt_tie_pairs: Vec<(usize, usize)> =
        rig.ties.iter().map(|t| (t.chunk_a, t.chunk_b)).collect();
    let gt_tie_bends: Vec<(f64, f64)> = rig.ties.iter().map(|t| (t.min_bend, t.max_bend)).collect();

    MotionStream3D {
        frames,
        gt_edges,
        gt_lengths,
        gt_tie_pairs,
        gt_chunk_lms,
        gt_root_lm: gt_to_obs[0],
        gt_tie_bends,
    }
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }
    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }
    fn union(&mut self, a: usize, b: usize) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            false
        } else {
            self.parent[rb] = ra;
            true
        }
    }
}

/// Unsupervised 3D structure discovery from unlabeled point clouds ONLY:
/// recovers rigid 3D bones (MST of minimum-variance distances), root anchor (lowest positional
/// variance), tie-points (BFS tree adjacency), and 3D bend-angle envelopes!
pub fn discover_rig_3d(stream: &MotionStream3D) -> DiscoveryReport3D {
    let t_len = stream.frames.len();
    let n_lm = stream.frames[0].len();

    // 1. Pairwise 3D Euclidean distance mean & std across all frames.
    let mut pairs: Vec<(f64, f64, usize, usize)> = Vec::new();
    for i in 0..n_lm {
        for j in (i + 1)..n_lm {
            let mut sum = 0.0;
            let mut sum_sq = 0.0;
            for f in &stream.frames {
                let d = (f[i] - f[j]).norm();
                sum += d;
                sum_sq += d * d;
            }
            let mean = sum / (t_len as f64);
            let var = (sum_sq / (t_len as f64) - mean * mean).max(0.0);
            pairs.push((var.sqrt(), mean, i, j));
        }
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    // Estimate noise floor from low tail of distance stds (purely for reporting).
    let est_sigma = pairs.first().map_or(0.0, |p| p.0 / 2.0_f64.sqrt());

    // 2. Kruskal MST weighted strictly by distance variance -> discovers all rigid 3D bones!
    let mut uf = UnionFind::new(n_lm);
    let mut disc_edges: Vec<((usize, usize), f64)> = Vec::new();
    for &(_std, mean, u, v) in &pairs {
        if uf.union(u, v) {
            disc_edges.push((canon_edge(u, v), mean));
            if disc_edges.len() == n_lm - 1 {
                break;
            }
        }
    }

    // 3. Identify root landmark = minimum 3D positional variance across all frames.
    let mut min_var = f64::INFINITY;
    let mut disc_root = 0usize;
    for i in 0..n_lm {
        let mean = stream.frames.iter().fold(Vec3::zero(), |acc, f| acc + f[i]) / (t_len as f64);
        let var = stream
            .frames
            .iter()
            .map(|f| (f[i] - mean).norm_sq())
            .sum::<f64>()
            / (t_len as f64);
        if var < min_var {
            min_var = var;
            disc_root = i;
        }
    }

    // 4. BFS orient tree outward from `disc_root` -> recovers all 19 overlap tie-points.
    let mut adj = vec![Vec::<(usize, usize)>::new(); n_lm];
    for (ei, &((u, v), _)) in disc_edges.iter().enumerate() {
        adj[u].push((v, ei));
        adj[v].push((u, ei));
    }
    let mut visited = vec![false; n_lm];
    let mut parent_edge_of_lm: Vec<Option<usize>> = vec![None; n_lm];
    let mut disc_ties: Vec<(usize, usize)> = Vec::new();
    let mut disc_edge_dir: Vec<(usize, usize)> = vec![(0, 0); disc_edges.len()];
    let mut q = VecDeque::new();
    visited[disc_root] = true;
    q.push_back(disc_root);
    while let Some(u) = q.pop_front() {
        for &(v, ei) in &adj[u] {
            if !visited[v] {
                visited[v] = true;
                disc_edge_dir[ei] = (u, v);
                if let Some(pe) = parent_edge_of_lm[u] {
                    disc_ties.push((pe, ei));
                }
                parent_edge_of_lm[v] = Some(ei);
                q.push_back(v);
            }
        }
    }

    // Post-hoc evaluation against hidden GT labels.
    let gt_edge_map: std::collections::HashMap<(usize, usize), usize> = stream
        .gt_edges
        .iter()
        .enumerate()
        .map(|(i, &e)| (e, i))
        .collect();
    let mut edge_hits = 0usize;
    let mut len_err_sum = 0.0_f64;
    let mut disc_to_gt_chunk: Vec<Option<usize>> = vec![None; disc_edges.len()];
    for (di, &(e, dlen)) in disc_edges.iter().enumerate() {
        if let Some(&gt_ci) = gt_edge_map.get(&e) {
            edge_hits += 1;
            len_err_sum += (dlen - stream.gt_lengths[gt_ci]).abs();
            disc_to_gt_chunk[di] = Some(gt_ci);
        }
    }
    let edge_p = edge_hits as f64 / disc_edges.len().max(1) as f64;
    let edge_r = edge_hits as f64 / stream.gt_edges.len().max(1) as f64;
    let len_mae = len_err_sum / edge_hits.max(1) as f64;

    let gt_tie_set: std::collections::HashSet<(usize, usize)> = stream
        .gt_tie_pairs
        .iter()
        .map(|&(a, b)| canon_edge(a, b))
        .collect();
    let mut tie_hits = 0usize;
    let mut bend_err_sum = 0.0_f64;
    let mut bend_count = 0usize;
    for &(ea, eb) in &disc_ties {
        if let (Some(ga), Some(gb)) = (disc_to_gt_chunk[ea], disc_to_gt_chunk[eb]) {
            let pair = canon_edge(ga, gb);
            if gt_tie_set.contains(&pair) {
                tie_hits += 1;
                // Measure discovered 3D bend-angle envelope across all frames.
                let (pa, pb) = disc_edge_dir[ea];
                let (ca, cb) = disc_edge_dir[eb];
                let mut bends = Vec::with_capacity(t_len);
                for f in &stream.frames {
                    let ua = (f[pb] - f[pa]).normalized_or_zero();
                    let ub = (f[cb] - f[ca]).normalized_or_zero();
                    bends.push(ua.dot(ub).clamp(-1.0, 1.0).acos());
                }
                bends.sort_by(|a, b| a.total_cmp(b));
                let trim = if est_sigma > 1e-3 {
                    (t_len as f64 * 0.02) as usize
                } else {
                    0
                };
                let bmin = bends[trim.min(t_len - 1)];
                let bmax = bends[t_len - 1 - trim];
                if let Some(gt_ti) = stream
                    .gt_tie_pairs
                    .iter()
                    .position(|&(x, y)| canon_edge(x, y) == pair)
                {
                    let (gt_min, gt_max) = stream.gt_tie_bends[gt_ti];
                    bend_err_sum += 0.5 * ((bmin - gt_min).abs() + (bmax - gt_max).abs());
                    bend_count += 1;
                }
            }
        }
    }
    let tie_p = tie_hits as f64 / disc_ties.len().max(1) as f64;
    let tie_r = tie_hits as f64 / stream.gt_tie_pairs.len().max(1) as f64;
    let bend_mae = if bend_count > 0 {
        bend_err_sum / (bend_count as f64)
    } else {
        0.0
    };

    DiscoveryReport3D {
        label: String::new(),
        sigma_obs: est_sigma,
        edge_precision: 100.0 * edge_p,
        edge_recall: 100.0 * edge_r,
        tie_precision: 100.0 * tie_p,
        tie_recall: 100.0 * tie_r,
        root_correct: disc_root == stream.gt_root_lm,
        len_mae,
        bend_mae,
    }
}

// ============================================================================
// 8. 3D Isometric Multi-View SVG Renderer (Depth-Sorted Painter's + Shaded Sphere)
// ============================================================================

#[inline]
fn iso_project(
    p: Vec3,
    center: Vec3,
    yaw: f64,
    pitch: f64,
    scale: f64,
    ox: f64,
    oy: f64,
) -> (f64, f64, f64) {
    let q = p - center;
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    let x1 = q.x * cy + q.z * sy;
    let z1 = -q.x * sy + q.z * cy;
    let y2 = q.y * cp - z1 * sp;
    let depth = q.y * sp + z1 * cp;
    let persp = 1.0 / (1.0 - 0.12 * depth).max(0.55);
    (ox + x1 * scale * persp, oy - y2 * scale * persp, depth)
}

fn finger_color(meta: Option<FingerId>) -> &'static str {
    match meta {
        None => "#94a3b8",
        Some(FingerId::Thumb) => "#f97316",
        Some(FingerId::Index) => "#38bdf8",
        Some(FingerId::Middle) => "#22c55e",
        Some(FingerId::Ring) => "#a855f7",
        Some(FingerId::Pinky) => "#ec4899",
    }
}

/// Export a crisp 4-panel 3D isometric + side-ZY orthographic SVG comparing
/// B0 Analytical 3D, B1 SPSA 3D, B3 Direct 3D, and B4 Surrogate 3D on a real 3D sphere grasp.
pub fn export_hand3d_comparison_svg(
    snapshots: &[EpisodeOutcome3D],
    anatomy: &HandAnatomy,
    task: &TaskSpec3D,
    path: &Path,
) -> io::Result<()> {
    let pw = 360.0_f64;
    let ph = 470.0_f64;
    let gap = 16.0_f64;
    let margin = 16.0_f64;
    let total_w = margin * 2.0
        + pw * (snapshots.len() as f64)
        + gap * ((snapshots.len().saturating_sub(1)) as f64);
    let total_h = margin * 2.0 + ph + 44.0;

    let mut s = String::with_capacity(64 * 1024);
    let _ = writeln!(
        s,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{total_w:.0}\" height=\"{total_h:.0}\" viewBox=\"0 0 {total_w:.0} {total_h:.0}\">"
    );
    let _ = writeln!(s, "<defs>");
    let _ = writeln!(
        s,
        "<radialGradient id=\"sphere3d\" cx=\"34%\" cy=\"30%\" r=\"68%\"><stop offset=\"0%\" stop-color=\"#fef08a\" stop-opacity=\"0.92\"/><stop offset=\"45%\" stop-color=\"#eab308\" stop-opacity=\"0.70\"/><stop offset=\"100%\" stop-color=\"#854d0e\" stop-opacity=\"0.82\"/></radialGradient>"
    );
    let _ = writeln!(s, "</defs>");
    let _ = writeln!(
        s,
        "<rect width=\"{total_w:.0}\" height=\"{total_h:.0}\" fill=\"#0b1120\"/>"
    );
    let _ = writeln!(
        s,
        "<text x=\"{margin:.0}\" y=\"28\" fill=\"#e2e8f0\" font-family=\"monospace\" font-size=\"16\" font-weight=\"bold\">3D 20-Chunk Articulated Hand — 5-Finger Spherical Force-Closure Grasp ({})</text>",
        task.name
    );

    let center = Vec3::new(0.05, 1.80, 0.35);
    let yaw = 0.62_f64;
    let pitch = 0.24_f64;
    let iso_scale = 88.0_f64;

    for (pi, ep) in snapshots.iter().enumerate() {
        let px = margin + (pi as f64) * (pw + gap);
        let py = 46.0_f64;
        let ox = px + pw * 0.44;
        let oy = py + ph * 0.56;

        let status_col = if ep.passed { "#22c55e" } else { "#f43f5e" };
        let status_txt = if ep.deferred {
            "DEFER"
        } else if ep.passed {
            "PASS"
        } else {
            "FAIL"
        };

        let _ = writeln!(
            s,
            "<rect x=\"{px:.1}\" y=\"{py:.1}\" width=\"{pw:.1}\" height=\"{ph:.1}\" rx=\"10\" fill=\"#0f172a\" stroke=\"#334155\" stroke-width=\"1.2\"/>"
        );
        let _ = writeln!(
            s,
            "<text x=\"{:.1}\" y=\"{:.1}\" fill=\"#f8fafc\" font-family=\"monospace\" font-size=\"13\" font-weight=\"bold\">{}</text>",
            px + 12.0,
            py + 22.0,
            ep.arm.label()
        );
        let _ = writeln!(
            s,
            "<text x=\"{:.1}\" y=\"{:.1}\" fill=\"{status_col}\" font-family=\"monospace\" font-size=\"12\" font-weight=\"bold\" text-anchor=\"end\">{status_txt}</text>",
            px + pw - 12.0,
            py + 22.0
        );

        // Subtle 3D ground grid under wrist base.
        for gx in -2..=2 {
            let x = (gx as f64) * 0.5;
            let p0 = iso_project(
                Vec3::new(x, 0.0, -0.6),
                center,
                yaw,
                pitch,
                iso_scale,
                ox,
                oy,
            );
            let p1 = iso_project(
                Vec3::new(x, 0.0, 1.4),
                center,
                yaw,
                pitch,
                iso_scale,
                ox,
                oy,
            );
            let _ = writeln!(
                s,
                "<line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"#1e293b\" stroke-width=\"1\"/>",
                p0.0, p0.1, p1.0, p1.1
            );
        }

        // Depth-sorted painter's list of capsules + 3D sphere.
        enum DrawItem {
            Sphere(f64, f64, f64, f64),
            Bone(f64, f64, f64, f64, f64, f64, &'static str, bool),
        }
        impl DrawItem {
            fn depth(&self) -> f64 {
                match *self {
                    Self::Sphere(d, _, _, _) => d,
                    Self::Bone(d, _, _, _, _, _, _, _) => d,
                }
            }
        }
        let mut items = Vec::with_capacity(24);
        if let Some(grip) = &task.intent.object_grip {
            let sp = iso_project(grip.center, center, yaw, pitch, iso_scale, ox, oy);
            let sr = grip.radius * iso_scale * (1.0 / (1.0 - 0.12 * sp.2).max(0.55));
            items.push(DrawItem::Sphere(sp.2, sp.0, sp.1, sr));
        }
        for (cid, c) in ep.rig.chunks.iter().enumerate() {
            let pa = iso_project(c.anchor_a, center, yaw, pitch, iso_scale, ox, oy);
            let pb = iso_project(c.anchor_b, center, yaw, pitch, iso_scale, ox, oy);
            let dm = 0.5 * (pa.2 + pb.2);
            let meta = anatomy.chunk_meta[cid].finger;
            let is_tip = anatomy.fingertips.contains(&cid);
            let sw = (c.radius * 2.0 * iso_scale).clamp(4.0, 20.0);
            items.push(DrawItem::Bone(
                dm,
                pa.0,
                pa.1,
                pb.0,
                pb.1,
                sw,
                finger_color(meta),
                is_tip,
            ));
        }
        items.sort_by(|a, b| a.depth().total_cmp(&b.depth()));

        for item in items {
            match item {
                DrawItem::Sphere(_, sx, sy, sr) => {
                    let _ = writeln!(
                        s,
                        "<circle cx=\"{sx:.1}\" cy=\"{sy:.1}\" r=\"{sr:.1}\" fill=\"url(#sphere3d)\" stroke=\"#fde047\" stroke-width=\"1.2\" opacity=\"0.88\"/>"
                    );
                }
                DrawItem::Bone(_, x0, y0, x1, y1, sw, col, is_tip) => {
                    let _ = writeln!(
                        s,
                        "<line x1=\"{x0:.1}\" y1=\"{y0:.1}\" x2=\"{x1:.1}\" y2=\"{y1:.1}\" stroke=\"{col}\" stroke-width=\"{sw:.1}\" stroke-linecap=\"round\" opacity=\"0.92\"/>"
                    );
                    let _ = writeln!(
                        s,
                        "<circle cx=\"{x0:.1}\" cy=\"{y0:.1}\" r=\"{:.1}\" fill=\"#e2e8f0\" opacity=\"0.7\"/>",
                        (sw * 0.24).max(1.8)
                    );
                    if is_tip {
                        let _ = writeln!(
                            s,
                            "<circle cx=\"{x1:.1}\" cy=\"{y1:.1}\" r=\"{:.1}\" fill=\"#ffffff\" stroke=\"{col}\" stroke-width=\"1.5\"/>",
                            (sw * 0.42).max(3.5)
                        );
                    }
                }
            }
        }

        // Compact Side ZY orthographic inset (bottom-right) revealing true +Z Thumb opposition!
        let ix = px + pw - 118.0;
        let iy = py + ph - 178.0;
        let iw = 106.0;
        let ih = 114.0;
        let _ = writeln!(
            s,
            "<rect x=\"{ix:.1}\" y=\"{iy:.1}\" width=\"{iw:.1}\" height=\"{ih:.1}\" rx=\"6\" fill=\"#020617\" stroke=\"#475569\" stroke-width=\"1\" opacity=\"0.92\"/>"
        );
        let _ = writeln!(
            s,
            "<text x=\"{:.1}\" y=\"{:.1}\" fill=\"#94a3b8\" font-family=\"monospace\" font-size=\"9\">SIDE ZY (+Z→)</text>",
            ix + 6.0,
            iy + 12.0
        );
        let z_scale = 34.0;
        let z_ox = ix + 34.0;
        let z_oy = iy + ih - 12.0;
        if let Some(grip) = &task.intent.object_grip {
            let gx = z_ox + grip.center.z * z_scale;
            let gy = z_oy - grip.center.y * z_scale;
            let gr = grip.radius * z_scale;
            let _ = writeln!(
                s,
                "<circle cx=\"{gx:.1}\" cy=\"{gy:.1}\" r=\"{gr:.1}\" fill=\"#eab308\" opacity=\"0.35\" stroke=\"#facc15\" stroke-width=\"1\"/>"
            );
        }
        for (cid, c) in ep.rig.chunks.iter().enumerate() {
            let x0 = z_ox + c.anchor_a.z * z_scale;
            let y0 = z_oy - c.anchor_a.y * z_scale;
            let x1 = z_ox + c.anchor_b.z * z_scale;
            let y1 = z_oy - c.anchor_b.y * z_scale;
            let col = finger_color(anatomy.chunk_meta[cid].finger);
            let _ = writeln!(
                s,
                "<line x1=\"{x0:.1}\" y1=\"{y0:.1}\" x2=\"{x1:.1}\" y2=\"{y1:.1}\" stroke=\"{col}\" stroke-width=\"2.6\" stroke-linecap=\"round\"/>"
            );
        }

        // Panel telemetry footer.
        let acc_pct = 100.0 * (ep.accepted_steps as f64)
            / ((ep.accepted_steps + ep.rejected_steps).max(1) as f64);
        let _ = writeln!(
            s,
            "<text x=\"{:.1}\" y=\"{:.1}\" fill=\"#cbd5e1\" font-family=\"monospace\" font-size=\"10.5\">Calls: {} | Acc: {:.0}% | DAT½: {}</text>",
            px + 12.0,
            py + ph - 38.0,
            ep.verifier_calls,
            acc_pct,
            ep.dat_half_accepts
        );
        let _ = writeln!(
            s,
            "<text x=\"{:.1}\" y=\"{:.1}\" fill=\"#94a3b8\" font-family=\"monospace\" font-size=\"10.5\">V={:.2} | Shell={:.2} | Cls={:.2} | Seam={:.3}</text>",
            px + 12.0,
            py + ph - 20.0,
            ep.final_v_total,
            ep.grip_shell_max_err,
            ep.closure_norm,
            ep.max_seam_gap
        );
    }

    let _ = writeln!(
        s,
        "<text x=\"{margin:.0}\" y=\"{:.0}\" fill=\"#64748b\" font-family=\"monospace\" font-size=\"11\">Orange=Thumb (+Z opposition) | Cyan=Index | Green=Middle | Purple=Ring | Pink=Pinky | Yellow=Solid 3D Sphere</text>",
        total_h - 10.0
    );
    let _ = writeln!(s, "</svg>");

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, s)
}

// ============================================================================
// 9. Public Entry Point for `--sim3d` Benchmark & SVG Export
// ============================================================================

#[derive(Clone, Debug)]
pub struct ArmSummary3D {
    pub arm: BlackBoxArm3D,
    pub splay_pct: f64,
    pub pinch_pct: f64,
    pub grip_pct: f64,
    pub overall_pct: f64,
    pub mean_calls: f64,
    pub accept_pct: f64,
    pub mean_seam: f64,
    pub defer_pct: f64,
    pub mean_closure: f64,
    pub mean_shell: f64,
}

/// Row of the adversarial 3D Noisy-TV online adaptation stress table.
#[derive(Clone, Debug)]
pub struct NoisyTvRow3D {
    pub label: String,
    pub splay_pct: f64,
    pub pinch_pct: f64,
    pub grip_pct: f64,
    pub hard_pass_pct: f64,
    pub mean_calls: f64,
    pub noise_drops: usize,
    pub trust_clips: usize,
    pub jacobian_drift: f64,
}

/// Structured report produced by the `--sim3d` benchmark suite.
#[derive(Clone, Debug)]
pub struct Sim3dBenchmarkReport {
    pub babble_transitions: usize,
    pub babble_ms: f64,
    pub summaries: Vec<ArmSummary3D>,
    pub discovery_clean: DiscoveryReport3D,
    pub discovery_noisy: DiscoveryReport3D,
    pub noisy_tv_rows: Vec<NoisyTvRow3D>,
    pub noisy_tv_stream_len: usize,
    pub noisy_tv_injected_spikes: usize,
}

/// Synthesizes a deterministic online 3D stream combining real babble transitions,
/// sporadic high-amplitude Noisy-TV spikes, zero-action sensor glitches, and mild
/// sub-threshold correlated drift to stress both the 3-regime gate and trust-region clamp.
pub fn build_noisy_tv_stream_3d(
    rig: &RigState3D,
    anatomy: &HandAnatomy,
    num_episodes: usize,
    seed: u64,
) -> (Vec<ChunkTransition3D>, usize) {
    let mut stream = run_motor_babbling_3d(rig, anatomy, num_episodes, seed);
    let mut rng = SplitMix64::new(seed ^ 0xA5A5_5A5A_1357_2468);
    let mut injected_spikes = 0usize;

    // Active-always sensory channels (seams, length, reach) that always enter fit gradients.
    const ALWAYS_ACTIVE: [usize; 10] = [0, 1, 2, 3, 4, 5, 6, 16, 17, 18];

    for (idx, tr) in stream.iter_mut().enumerate() {
        let roll = rng.next_f64();
        if idx % 10 == 0 && idx > 0 {
            // Zero-action flickering 3D sensor glitch.
            tr.delta_x_local = [0.0; ACTION_DIM_3D];
            let ch = ALWAYS_ACTIVE[(rng.next_u64() as usize) % ALWAYS_ACTIVE.len()];
            let sign = if rng.next_f64() < 0.5 { -1.0 } else { 1.0 };
            tr.delta_z[ch] = sign * rng.uniform(1.2, 3.8);
            injected_spikes += 1;
        } else if roll < 0.28 {
            // High-amplitude 3D Noisy-TV spike on active reach / seam / tactile channels.
            let n_spikes = 1 + ((rng.next_u64() as usize) % 2);
            for _ in 0..n_spikes {
                let ch = if tr.ctx[14] > 0.5 && rng.next_f64() < 0.25 {
                    12
                } else if tr.ctx[19] > 0.5 && rng.next_f64() < 0.25 {
                    19
                } else {
                    ALWAYS_ACTIVE[(rng.next_u64() as usize) % ALWAYS_ACTIVE.len()]
                };
                let sign = if rng.next_f64() < 0.5 { -1.0 } else { 1.0 };
                tr.delta_z[ch] += sign * rng.uniform(2.5, 8.5);
            }
            injected_spikes += 1;
        } else {
            // Mild sub-threshold correlated bias within the physical gain envelope so
            // repeated online updates also exercise the Frobenius trust-region ball.
            for &ch in &[0, 1, 2, 16, 17, 18] {
                let c = ch % ACTION_DIM_3D;
                tr.delta_z[ch] += -0.65 * tr.delta_x_local[c];
            }
        }
    }

    (stream, injected_spikes)
}

fn eval_surrogate_on_solvable_3d(
    rig: &RigState3D,
    suite: &[HandTask3D],
    surrogate: &ChunkWorldSurrogate3D,
    solver_cfg: SolverConfig3D,
) -> (f64, f64, f64, f64, f64) {
    let (mut sp_ok, mut sp_tot) = (0usize, 0usize);
    let (mut pn_ok, mut pn_tot) = (0usize, 0usize);
    let (mut gr_ok, mut gr_tot) = (0usize, 0usize);
    let mut calls_sum = 0usize;

    for (ti, ht) in suite.iter().enumerate() {
        if ht.kind == HandTaskKind3D::ImpossibleBoulder {
            continue;
        }
        let mut ep_cfg = solver_cfg;
        ep_cfg.seed = solver_cfg.seed.wrapping_add((ti as u64) * 97);
        let out = solve_episode_3d(
            rig,
            &ht.spec,
            BlackBoxArm3D::B4Surrogate,
            None,
            Some(surrogate),
            &ep_cfg,
        );
        calls_sum += out.verifier_calls;
        match ht.kind {
            HandTaskKind3D::Splay => {
                sp_tot += 1;
                if out.passed {
                    sp_ok += 1;
                }
            }
            HandTaskKind3D::Pinch => {
                pn_tot += 1;
                if out.passed {
                    pn_ok += 1;
                }
            }
            HandTaskKind3D::SphereGrip => {
                gr_tot += 1;
                if out.passed {
                    gr_ok += 1;
                }
            }
            HandTaskKind3D::ImpossibleBoulder => {}
        }
    }
    let n_solv = (sp_tot + pn_tot + gr_tot).max(1) as f64;
    let n_ok = (sp_ok + pn_ok + gr_ok) as f64;
    (
        100.0 * sp_ok as f64 / sp_tot.max(1) as f64,
        100.0 * pn_ok as f64 / pn_tot.max(1) as f64,
        100.0 * gr_ok as f64 / gr_tot.max(1) as f64,
        100.0 * n_ok / n_solv,
        calls_sum as f64 / n_solv,
    )
}

/// Runs the adversarial 3D Noisy-TV online adaptation stress comparison:
/// raw ungated/unclamped online Adam vs CLS-hardened (3-regime gate + trust-region clamp).
pub fn run_noisy_tv_3d_stress(
    rig: &RigState3D,
    anatomy: &HandAnatomy,
    suite: &[HandTask3D],
    base_surrogate: &ChunkWorldSurrogate3D,
    solver_cfg: SolverConfig3D,
) -> (Vec<NoisyTvRow3D>, usize, usize) {
    const ONLINE_EPISODES: usize = 20;
    const BATCH_SIZE: usize = 20;
    const ONLINE_LR: f64 = 0.08;

    let (stream, injected_spikes) =
        build_noisy_tv_stream_3d(rig, anatomy, ONLINE_EPISODES, 2026_9101);

    let mut raw_surrogate = base_surrogate.clone();
    let unclamped = TrustRegionConfig3D {
        max_radius: f64::INFINITY,
        enabled: false,
    };

    let mut hardened_surrogate = base_surrogate.clone();
    let mut gate = AmbientNoiseGate3D::default();
    let clamped = TrustRegionConfig3D::default();

    for batch in stream.chunks(BATCH_SIZE) {
        raw_surrogate
            .jac
            .adam_update_clamped(batch, ONLINE_LR, &unclamped);
        let filtered = gate.filter_batch(batch);
        hardened_surrogate
            .jac
            .adam_update_clamped(&filtered, ONLINE_LR, &clamped);
    }

    let (r_sp, r_pn, r_gr, r_all, r_calls) =
        eval_surrogate_on_solvable_3d(rig, suite, &raw_surrogate, solver_cfg);
    let (h_sp, h_pn, h_gr, h_all, h_calls) =
        eval_surrogate_on_solvable_3d(rig, suite, &hardened_surrogate, solver_cfg);

    let rows = vec![
        NoisyTvRow3D {
            label: "B4 3D Raw Online".into(),
            splay_pct: r_sp,
            pinch_pct: r_pn,
            grip_pct: r_gr,
            hard_pass_pct: r_all,
            mean_calls: r_calls,
            noise_drops: 0,
            trust_clips: raw_surrogate.jac.trust_stats.clips,
            jacobian_drift: raw_surrogate.jac.drift_from_anchor(),
        },
        NoisyTvRow3D {
            label: "B4 3D CLS-Hardened".into(),
            splay_pct: h_sp,
            pinch_pct: h_pn,
            grip_pct: h_gr,
            hard_pass_pct: h_all,
            mean_calls: h_calls,
            noise_drops: gate.stats().stochastic_noise,
            trust_clips: hardened_surrogate.jac.trust_stats.clips,
            jacobian_drift: hardened_surrogate.jac.drift_from_anchor(),
        },
    ];

    (rows, stream.len(), injected_spikes)
}

/// Formats the full `--sim3d` benchmark report (clean 3D, Wall #2, and Noisy-TV stress).
#[must_use]
pub fn format_sim3d_report(report: &Sim3dBenchmarkReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "=== Table 1: 3D 20-Chunk Hand Black-Box Ablation (6-DOF/Chunk, Cauchy IRLS + NeDO-DAT) ==="
    );
    let _ = writeln!(
        out,
        "Babble: {} isolated 3D transitions fitted in {:.1} ms | 3D Sphere Force-Closure + Tilted Gravity + Unmodified Homeostat",
        report.babble_transitions, report.babble_ms
    );
    let _ = writeln!(
        out,
        "{:<20} | {:>6} | {:>6} | {:>6} | {:>7} | {:>8} | {:>7} | {:>7} | {:>6} | {:>6} | {:>6}",
        "Arm",
        "Splay",
        "Pinch",
        "Grip",
        "Overall",
        "Calls/Ep",
        "Accept%",
        "SeamGap",
        "Shell",
        "Clos3D",
        "Defer%"
    );
    let _ = writeln!(out, "{}", "-".repeat(118));
    for r in &report.summaries {
        let _ = writeln!(
            out,
            "{:<20} | {:>5.1}% | {:>5.1}% | {:>5.1}% | {:>6.1}% | {:>8.1} | {:>6.1}% | {:>7.4} | {:>6.3} | {:>6.3} | {:>5.1}%",
            r.arm.label(),
            r.splay_pct,
            r.pinch_pct,
            r.grip_pct,
            r.overall_pct,
            r.mean_calls,
            r.accept_pct,
            r.mean_seam,
            r.mean_shell,
            r.mean_closure,
            r.defer_pct
        );
    }

    let _ = writeln!(
        out,
        "\n=== Table 2: 3D Wall #2 Unsupervised Discovery (Shuffled Unlabeled 3D Point Clouds) ==="
    );
    let _ = writeln!(
        out,
        "{:<28} | {:>7} | {:>7} | {:>7} | {:>7} | {:>5} | {:>8} | {:>8}",
        "Stream", "EdgeP%", "EdgeR%", "TieP%", "TieR%", "Root", "LenMAE", "BendMAE"
    );
    let _ = writeln!(out, "{}", "-".repeat(98));
    for r in [&report.discovery_clean, &report.discovery_noisy] {
        let _ = writeln!(
            out,
            "{:<28} | {:>6.1}% | {:>6.1}% | {:>6.1}% | {:>6.1}% | {:>5} | {:>8.5} | {:>8.4}",
            r.label,
            r.edge_precision,
            r.edge_recall,
            r.tie_precision,
            r.tie_recall,
            if r.root_correct { "YES" } else { "NO" },
            r.len_mae,
            r.bend_mae
        );
    }

    let _ = writeln!(
        out,
        "\n=== Table 3: 3D Noisy-TV Stress Test (3-Regime Gate + BilinearJacobian3D Trust-Region) ==="
    );
    let _ = writeln!(
        out,
        "Online stream: {} transitions ({} injected Noisy-TV spikes + sub-threshold drift) | Trust radius = {:.2}",
        report.noisy_tv_stream_len,
        report.noisy_tv_injected_spikes,
        TrustRegionConfig3D::default().max_radius
    );
    let _ = writeln!(
        out,
        "{:<20} | {:>6} | {:>6} | {:>6} | {:>9} | {:>8} | {:>10} | {:>10} | {:>12}",
        "Variant",
        "Splay",
        "Pinch",
        "Grip",
        "HardPass%",
        "Calls/Ep",
        "NoiseDrops",
        "TrustClips",
        "||W - W0||_2"
    );
    let _ = writeln!(out, "{}", "-".repeat(110));
    for row in &report.noisy_tv_rows {
        let _ = writeln!(
            out,
            "{:<20} | {:>5.1}% | {:>5.1}% | {:>5.1}% | {:>8.1}% | {:>8.1} | {:>10} | {:>10} | {:>12.4}",
            row.label,
            row.splay_pct,
            row.pinch_pct,
            row.grip_pct,
            row.hard_pass_pct,
            row.mean_calls,
            row.noise_drops,
            row.trust_clips,
            row.jacobian_drift
        );
    }
    out
}

pub fn run_sim3d_benchmark(export_svg_dir: Option<&Path>) {
    let t0 = Instant::now();
    let (rig, anatomy) = RigState3D::build_hand_3d(1.0, Vec3::zero());
    let suite = build_hand3d_suite(&rig, &anatomy);

    // 1. Pure black-box 3D isolated bipartite motor babbling + Cauchy IRLS 6-DOF Jacobian fit.
    let t_bab = Instant::now();
    let transitions = run_motor_babbling_3d(&rig, &anatomy, 180, 2026_7777);
    let mut direct_idm = DirectChunkIdm3D::new(&mut SplitMix64::new(42));
    direct_idm.jac.fit_ridge(&transitions, 0.04);
    let mut surrogate = ChunkWorldSurrogate3D::new();
    surrogate.jac.fit_ridge(&transitions, 0.04);
    let babble_ms = t_bab.elapsed().as_secs_f64() * 1000.0;

    let arms = [
        BlackBoxArm3D::B0Analytical,
        BlackBoxArm3D::B1Spsa,
        BlackBoxArm3D::B3Direct,
        BlackBoxArm3D::B4Surrogate,
    ];
    let solver_cfg = SolverConfig3D::default();

    let mut summaries = Vec::with_capacity(arms.len());
    let mut grip_svg_snaps = Vec::with_capacity(arms.len());
    let grip_task_idx = suite
        .iter()
        .position(|t| t.kind == HandTaskKind3D::SphereGrip)
        .unwrap_or(0);

    for &arm in &arms {
        let (mut sp_ok, mut sp_tot) = (0usize, 0usize);
        let (mut pn_ok, mut pn_tot) = (0usize, 0usize);
        let (mut gr_ok, mut gr_tot) = (0usize, 0usize);
        let (mut df_ok, mut df_tot) = (0usize, 0usize);
        let (mut calls_sum, mut acc_sum, mut rej_sum) = (0usize, 0usize, 0usize);
        let mut seam_sum = 0.0_f64;
        let mut cls_sum = 0.0_f64;
        let mut shell_sum = 0.0_f64;

        for (ti, ht) in suite.iter().enumerate() {
            let mut ep_cfg = solver_cfg;
            ep_cfg.seed = solver_cfg.seed.wrapping_add((ti as u64) * 97);
            let out = solve_episode_3d(
                &rig,
                &ht.spec,
                arm,
                Some(&direct_idm),
                Some(&surrogate),
                &ep_cfg,
            );
            if ti == grip_task_idx {
                grip_svg_snaps.push(out.clone());
            }
            match ht.kind {
                HandTaskKind3D::Splay => {
                    sp_tot += 1;
                    if out.passed {
                        sp_ok += 1;
                    }
                }
                HandTaskKind3D::Pinch => {
                    pn_tot += 1;
                    if out.passed {
                        pn_ok += 1;
                    }
                }
                HandTaskKind3D::SphereGrip => {
                    gr_tot += 1;
                    if out.passed {
                        gr_ok += 1;
                    }
                    cls_sum += out.closure_norm;
                    shell_sum += out.grip_shell_max_err;
                }
                HandTaskKind3D::ImpossibleBoulder => {
                    df_tot += 1;
                    if out.deferred {
                        df_ok += 1;
                    }
                }
            }
            if ht.kind != HandTaskKind3D::ImpossibleBoulder {
                calls_sum += out.verifier_calls;
                acc_sum += out.accepted_steps;
                rej_sum += out.rejected_steps;
                seam_sum += out.max_seam_gap;
            }
        }
        let n_solv = (sp_tot + pn_tot + gr_tot).max(1) as f64;
        let n_ok = (sp_ok + pn_ok + gr_ok) as f64;
        summaries.push(ArmSummary3D {
            arm,
            splay_pct: 100.0 * sp_ok as f64 / sp_tot.max(1) as f64,
            pinch_pct: 100.0 * pn_ok as f64 / pn_tot.max(1) as f64,
            grip_pct: 100.0 * gr_ok as f64 / gr_tot.max(1) as f64,
            overall_pct: 100.0 * n_ok / n_solv,
            mean_calls: calls_sum as f64 / n_solv,
            accept_pct: 100.0 * acc_sum as f64 / (acc_sum + rej_sum).max(1) as f64,
            mean_seam: seam_sum / n_solv,
            defer_pct: 100.0 * df_ok as f64 / df_tot.max(1) as f64,
            mean_closure: cls_sum / gr_tot.max(1) as f64,
            mean_shell: shell_sum / gr_tot.max(1) as f64,
        });
    }

    // 2. 3D Wall #2 Unsupervised Discovery (clean & noisy sigma = 0.005).
    let s_clean = record_motion_stream_3d(&rig, 500, 0.0, 2026_3001);
    let mut r_clean = discover_rig_3d(&s_clean);
    r_clean.label = "3D Hand 20ch (clean)".into();

    let s_noisy = record_motion_stream_3d(&rig, 500, 0.005, 2026_3002);
    let mut r_noisy = discover_rig_3d(&s_noisy);
    r_noisy.label = "3D Hand 20ch (sigma=0.005)".into();

    // 3. Adversarial 3D Noisy-TV Stress Sub-Table (Raw Online vs CLS-Hardened).
    let (noisy_tv_rows, noisy_tv_stream_len, noisy_tv_injected_spikes) =
        run_noisy_tv_3d_stress(&rig, &anatomy, &suite, &surrogate, solver_cfg);

    let report = Sim3dBenchmarkReport {
        babble_transitions: transitions.len(),
        babble_ms,
        summaries,
        discovery_clean: r_clean,
        discovery_noisy: r_noisy,
        noisy_tv_rows,
        noisy_tv_stream_len,
        noisy_tv_injected_spikes,
    };
    print!("{}", format_sim3d_report(&report));

    if let Some(dir) = export_svg_dir {
        let svg_path = dir.join("hand3d_b0_b4_grip.svg");
        export_hand3d_comparison_svg(
            &grip_svg_snaps,
            &anatomy,
            &suite[grip_task_idx].spec,
            &svg_path,
        )
        .expect("failed to export hand3d_b0_b4_grip.svg");
        println!(
            "\nExported 3D isometric + side-ZY SVG to {}",
            svg_path.display()
        );
    }
    println!(
        "3D articulated hand & physics suite completed in {:.2?}",
        t0.elapsed()
    );
}

// ============================================================================
// 10. Thorough Unit Tests (Exact 6-DOF FD Check, Capsules, Black-Box, Defer, Wall #2, SVG)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analytical_3d_gradients_match_central_finite_differences_all_6_coords() {
        let (mut rig, anatomy) = RigState3D::build_hand_3d(1.0, Vec3::zero());
        let mut rng = SplitMix64::new(987654);
        // Perturb into a rich non-trivial 3D configuration triggering seams, lengths, bends,
        // hinges, CoM, torque, capsule collisions, reach, and 3D sphere grasp force closure!
        for c in &mut rig.chunks {
            c.anchor_a += gaussian_vec3(&mut rng, 0.08);
            c.anchor_b += gaussian_vec3(&mut rng, 0.08);
        }
        let contacts: Vec<(usize, ChunkEnd)> = FingerId::ALL
            .iter()
            .map(|&f| (anatomy.fingertip(f), ChunkEnd::Distal))
            .collect();
        let task = TaskSpec3D {
            name: "fd_check_3d".into(),
            intent: IntentInvariants3D {
                point_targets: vec![PointTarget3D {
                    chunk_id: anatomy.fingertip(FingerId::Index),
                    end: ChunkEnd::Distal,
                    pos: Vec3::new(0.8, 2.5, 0.9),
                    radius: 0.1,
                    weight: 1.0,
                }],
                pinch_targets: vec![PinchTarget3D {
                    chunk_a: anatomy.fingertip(FingerId::Thumb),
                    end_a: ChunkEnd::Distal,
                    chunk_b: anatomy.fingertip(FingerId::Middle),
                    end_b: ChunkEnd::Distal,
                    target_gap: 0.35,
                    gap_tol: 0.05,
                    anchor: Some((Vec3::new(0.3, 2.3, 0.7), 0.1)),
                    weight: 1.0,
                }],
                object_grip: Some(ObjectGripTarget3D {
                    center: Vec3::new(0.1, 2.2, 0.72),
                    radius: 0.62,
                    contact_chunks: contacts,
                    contact_tol: 0.05,
                    closure_tol: 0.05,
                    contact_weight: 1.2,
                    closure_weight: 2.0,
                    penetration_weight: 3.0,
                }),
                support_base_x: (-0.05, 0.05),
                support_base_z: (-0.05, 0.05),
                gravity: 9.81,
                tilt_x: 0.15,
                tilt_z: -0.12,
            },
            style: StylePrior3D::default(),
            eps_tol: 0.0,
        };

        let sw = SenseSwitches3D::default();
        let wt = SenseWeights3D::default();
        let rep = evaluate_senses_3d(&rig, &task, sw, &wt);
        let h = 1e-6_f64;
        let mut max_err = 0.0_f64;

        for i in 0..rig.chunks.len() {
            for coord in 0..6 {
                let mut rp = rig.clone();
                let mut rm = rig.clone();
                if coord < 3 {
                    let v = rp.chunks[i].anchor_a.get(coord);
                    rp.chunks[i].anchor_a.set(coord, v + h);
                    rm.chunks[i].anchor_a.set(coord, v - h);
                } else {
                    let v = rp.chunks[i].anchor_b.get(coord - 3);
                    rp.chunks[i].anchor_b.set(coord - 3, v + h);
                    rm.chunks[i].anchor_b.set(coord - 3, v - h);
                }
                let fp = evaluate_senses_3d(&rp, &task, sw, &wt).v_total;
                let fm = evaluate_senses_3d(&rm, &task, sw, &wt).v_total;
                let fd = (fp - fm) / (2.0 * h);
                let ag = if coord < 3 {
                    rep.chunk_grads[i].grad_a.get(coord)
                } else {
                    rep.chunk_grads[i].grad_b.get(coord - 3)
                };
                let abs_err = (fd - ag).abs();
                let rel_err = abs_err / ag.abs().max(1.0);
                max_err = max_err.max(abs_err.min(rel_err));
                assert!(
                    abs_err < 1e-4 || rel_err < 1e-5,
                    "3D FD mismatch at chunk {i} coord {coord}: analytic={ag:.8}, fd={fd:.8}, abs={abs_err:.2e}"
                );
            }
        }
        assert!(max_err < 1e-4);
    }

    #[test]
    fn closest_points_segments_3d_exact_cases() {
        // Skew orthogonal 3D lines separated along Z by 2.0.
        let (s, t) = closest_points_segments_3d(
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, -1.0, 2.0),
            Vec3::new(0.0, 1.0, 2.0),
        );
        assert!((s - 0.5).abs() < 1e-9);
        assert!((t - 0.5).abs() < 1e-9);

        // Parallel offset 3D segments.
        let (sp, tp) = closest_points_segments_3d(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(1.0, 3.0, 4.0),
            Vec3::new(3.0, 3.0, 4.0),
        );
        let p = Vec3::new(2.0 * sp, 0.0, 0.0);
        let q = Vec3::new(1.0 + 2.0 * tp, 3.0, 4.0);
        assert!(((p - q).norm() - 5.0).abs() < 1e-9);

        // Degenerate point-to-segment.
        let (sd, td) = closest_points_segments_3d(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::new(1.0, 1.0, 1.0),
            Vec3::new(1.0, 1.0, 1.0),
        );
        assert!((sd - 0.5).abs() < 1e-9);
        assert!((td - 0.0).abs() < 1e-9);
    }

    #[test]
    fn black_box_6dof_surrogate_reduces_3d_sphere_grasp_energy() {
        let (rig, anatomy) = RigState3D::build_hand_3d(1.0, Vec3::zero());
        let suite = build_hand3d_suite(&rig, &anatomy);
        let grip = suite
            .iter()
            .find(|t| t.kind == HandTaskKind3D::SphereGrip)
            .unwrap();
        let init_v = evaluate_senses_3d(
            &rig,
            &grip.spec,
            SenseSwitches3D::default(),
            &SenseWeights3D::default(),
        )
        .v_total;

        let transitions = run_motor_babbling_3d(&rig, &anatomy, 140, 12345);
        let mut surrogate = ChunkWorldSurrogate3D::new();
        surrogate.jac.fit_ridge(&transitions, 0.04);

        let out = solve_episode_3d(
            &rig,
            &grip.spec,
            BlackBoxArm3D::B4Surrogate,
            None,
            Some(&surrogate),
            &SolverConfig3D::default(),
        );
        assert!(
            out.final_v_total < init_v * 0.25,
            "expected >75% 3D energy drop: init={init_v:.3}, final={:.3}",
            out.final_v_total
        );
        assert!(
            out.max_seam_gap < 0.08,
            "seam gap too large: {}",
            out.max_seam_gap
        );
    }

    #[test]
    fn impossible_3d_boulder_honestly_defers_via_unmodified_homeostat() {
        let (rig, anatomy) = RigState3D::build_hand_3d(1.0, Vec3::zero());
        let suite = build_hand3d_suite(&rig, &anatomy);
        let boulder = suite
            .iter()
            .find(|t| t.kind == HandTaskKind3D::ImpossibleBoulder)
            .unwrap();

        let out = solve_episode_3d(
            &rig,
            &boulder.spec,
            BlackBoxArm3D::B0Analytical,
            None,
            None,
            &SolverConfig3D::default(),
        );
        assert!(
            out.deferred,
            "expected honest Regime::Defer on impossible 3D boulder"
        );
        assert!(!out.passed);
        assert_eq!(out.resets, HomeostatConfig::default().r_max);
    }

    #[test]
    fn wall2_3d_unsupervised_discovery_perfect_clean_and_noisy() {
        let (rig, _) = RigState3D::build_hand_3d(1.0, Vec3::zero());
        for sigma in [0.0, 0.005] {
            let stream = record_motion_stream_3d(&rig, 500, sigma, 2026_5555);
            let rep = discover_rig_3d(&stream);
            assert!(
                (rep.edge_precision - 100.0).abs() < 1e-6,
                "sigma={sigma} edge P={}",
                rep.edge_precision
            );
            assert!(
                (rep.edge_recall - 100.0).abs() < 1e-6,
                "sigma={sigma} edge R={}",
                rep.edge_recall
            );
            assert!(
                (rep.tie_precision - 100.0).abs() < 1e-6,
                "sigma={sigma} tie P={}",
                rep.tie_precision
            );
            assert!(
                (rep.tie_recall - 100.0).abs() < 1e-6,
                "sigma={sigma} tie R={}",
                rep.tie_recall
            );
            assert!(rep.root_correct, "sigma={sigma} wrong root landmark");
            assert!(rep.len_mae < 0.01, "sigma={sigma} len_mae={}", rep.len_mae);
        }
    }

    #[test]
    fn export_hand3d_svg_generates_valid_multi_panel_document() {
        let (rig, anatomy) = RigState3D::build_hand_3d(1.0, Vec3::zero());
        let suite = build_hand3d_suite(&rig, &anatomy);
        let grip = &suite
            .iter()
            .find(|t| t.kind == HandTaskKind3D::SphereGrip)
            .unwrap()
            .spec;
        let out = solve_episode_3d(
            &rig,
            grip,
            BlackBoxArm3D::B0Analytical,
            None,
            None,
            &SolverConfig3D::default(),
        );
        let tmp = std::env::temp_dir().join("test_hand3d_grip.svg");
        export_hand3d_comparison_svg(&[out], &anatomy, grip, &tmp).unwrap();
        let text = fs::read_to_string(&tmp).unwrap();
        assert!(text.starts_with("<svg"));
        assert!(text.contains("</svg>"));
        assert!(text.contains("SIDE ZY"));
        assert!(text.contains("sphere3d"));
        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn hand_3d_thumb_genuinely_opposes_fingers_in_z() {
        let (rig, anatomy) = RigState3D::build_hand_3d(1.0, Vec3::zero());
        let thumb_tip = rig.chunks[anatomy.fingertip(FingerId::Thumb)].anchor_b;
        let middle_tip = rig.chunks[anatomy.fingertip(FingerId::Middle)].anchor_b;
        assert!(
            thumb_tip.z - middle_tip.z > 0.65,
            "Thumb tip z ({:.3}) should genuinely oppose Middle tip z ({:.3}) along +Z",
            thumb_tip.z,
            middle_tip.z
        );
    }

    #[test]
    fn noise_gate_3d_filters_noisy_tv_spikes() {
        let mut gate = AmbientNoiseGate3D::default();
        let base_ctx = [0.0; CHUNK_CTX_DIM_3D];
        let base_z = [0.0; SENSORY_DIFF_DIM_3D];

        // Redundant: negligible 6-DOF action and negligible sensory change.
        let redundant = ChunkTransition3D {
            ctx: base_ctx,
            grip_u_loc: Vec3::zero(),
            z_t: base_z,
            delta_x_local: [1e-5, 0.0, 0.0, 0.0, 0.0, 0.0],
            delta_z: [1e-5; SENSORY_DIFF_DIM_3D],
            is_isolated: true,
        };
        assert_eq!(gate.classify(&redundant), NoiseRegime3D::Redundant);

        // Informative: well-correlated 3D transition with plausible physical gain.
        let mut inf_dz = [0.0; SENSORY_DIFF_DIM_3D];
        inf_dz[0] = 0.04;
        inf_dz[16] = -0.05;
        let informative = ChunkTransition3D {
            ctx: base_ctx,
            grip_u_loc: Vec3::zero(),
            z_t: base_z,
            delta_x_local: [0.04, -0.02, 0.03, -0.03, 0.02, -0.02],
            delta_z: inf_dz,
            is_isolated: true,
        };
        for _ in 0..20 {
            assert_eq!(gate.classify(&informative), NoiseRegime3D::Informative);
        }

        // StochasticNoise: high-amplitude Noisy-TV spike on reach channel.
        let mut spike_dz = inf_dz;
        spike_dz[16] = 6.0;
        let spike = ChunkTransition3D {
            ctx: base_ctx,
            grip_u_loc: Vec3::zero(),
            z_t: base_z,
            delta_x_local: [0.04, -0.02, 0.03, -0.03, 0.02, -0.02],
            delta_z: spike_dz,
            is_isolated: true,
        };
        assert_eq!(gate.classify(&spike), NoiseRegime3D::StochasticNoise);

        // StochasticNoise: zero-action flickering spike.
        let mut zero_act_dz = [0.0; SENSORY_DIFF_DIM_3D];
        zero_act_dz[12] = 1.8;
        let zero_act_spike = ChunkTransition3D {
            ctx: base_ctx,
            grip_u_loc: Vec3::zero(),
            z_t: base_z,
            delta_x_local: [0.0; ACTION_DIM_3D],
            delta_z: zero_act_dz,
            is_isolated: true,
        };
        assert_eq!(
            gate.classify(&zero_act_spike),
            NoiseRegime3D::StochasticNoise
        );

        // StochasticNoise: non-finite sensor corruption.
        let mut nan_dz = inf_dz;
        nan_dz[1] = f64::NAN;
        let nan_tr = ChunkTransition3D {
            ctx: base_ctx,
            grip_u_loc: Vec3::zero(),
            z_t: base_z,
            delta_x_local: [0.04, 0.0, 0.0, 0.0, 0.0, 0.0],
            delta_z: nan_dz,
            is_isolated: true,
        };
        assert_eq!(gate.classify(&nan_tr), NoiseRegime3D::StochasticNoise);

        let stats = gate.stats();
        assert_eq!(stats.redundant, 1);
        assert_eq!(stats.informative, 20);
        assert_eq!(stats.stochastic_noise, 3);
        assert_eq!(stats.total, 24);
    }

    #[test]
    fn bilinear_jacobian_3d_trust_region_clamps_drift() {
        let (rig, anatomy) = RigState3D::build_hand_3d(1.0, Vec3::zero());
        let transitions = run_motor_babbling_3d(&rig, &anatomy, 100, 2026_4040);
        let mut jac = BilinearJacobian3D::zeros();
        jac.fit_ridge(&transitions, 0.04);
        assert!(jac.drift_from_anchor() < 1e-12);

        let trust_cfg = TrustRegionConfig3D {
            max_radius: 0.75,
            enabled: true,
        };

        // Construct large hostile transitions to push Adam far past max_radius.
        let mut hostile = Vec::with_capacity(24);
        for tr in transitions.iter().take(24) {
            let mut h = tr.clone();
            for dz in h.delta_z.iter_mut().take(7) {
                *dz += 25.0;
            }
            hostile.push(h);
        }

        let mut last_drift = 0.0;
        for _ in 0..15 {
            last_drift = jac.adam_update_clamped(&hostile, 0.25, &trust_cfg);
        }
        assert!(
            last_drift <= trust_cfg.max_radius + 1e-9,
            "clamped drift {last_drift:.6} exceeded max_radius {}",
            trust_cfg.max_radius
        );
        assert!(
            jac.trust_stats.clips > 0,
            "expected trust-region projection to clip hostile updates"
        );
        assert!(
            jac.trust_stats.peak_drift <= trust_cfg.max_radius + 1e-9,
            "peak_drift {:.6} exceeded max_radius {}",
            jac.trust_stats.peak_drift,
            trust_cfg.max_radius
        );

        // Verify unclamped baseline drifts well past max_radius on the exact same stream.
        let mut raw = BilinearJacobian3D::zeros();
        raw.fit_ridge(&transitions, 0.04);
        let unclamped = TrustRegionConfig3D {
            max_radius: f64::INFINITY,
            enabled: false,
        };
        let mut raw_drift = 0.0;
        for _ in 0..15 {
            raw_drift = raw.adam_update_clamped(&hostile, 0.25, &unclamped);
        }
        assert!(
            raw_drift > trust_cfg.max_radius * 2.0,
            "expected unclamped drift ({raw_drift:.4}) to far exceed trust radius"
        );
    }

    #[test]
    fn sim3d_noisy_tv_hardened_protects_jacobian() {
        let (rig, anatomy) = RigState3D::build_hand_3d(1.0, Vec3::zero());
        let suite = build_hand3d_suite(&rig, &anatomy);
        let transitions = run_motor_babbling_3d(&rig, &anatomy, 180, 2026_7777);
        let mut base = ChunkWorldSurrogate3D::new();
        base.jac.fit_ridge(&transitions, 0.04);

        let (rows, stream_len, injected) =
            run_noisy_tv_3d_stress(&rig, &anatomy, &suite, &base, SolverConfig3D::default());
        assert!(stream_len > 0 && injected > 0);
        assert_eq!(rows.len(), 2);
        let raw = &rows[0];
        let hardened = &rows[1];

        assert!(
            hardened.noise_drops > 0,
            "expected 3-regime gate to drop Noisy-TV spikes"
        );
        assert!(
            hardened.jacobian_drift <= TrustRegionConfig3D::default().max_radius + 1e-9,
            "hardened drift {:.4} exceeded trust-region radius",
            hardened.jacobian_drift
        );
        assert!(
            hardened.jacobian_drift < raw.jacobian_drift,
            "expected hardened drift ({:.4}) < raw drift ({:.4})",
            hardened.jacobian_drift,
            raw.jacobian_drift
        );
        assert!(
            hardened.hard_pass_pct >= raw.hard_pass_pct,
            "expected hardened HardPass% ({:.1}) >= raw HardPass% ({:.1})",
            hardened.hard_pass_pct,
            raw.hard_pass_pct
        );
    }

    #[test]
    fn chunk_frame_3d_parallel_transport_is_smooth_across_ux_085() {
        let assert_orthonormal = |f: ChunkFrame3D, label: &str| {
            assert!(
                (f.u.norm() - 1.0).abs() < 1e-12,
                "{label}: ||u|| = {}",
                f.u.norm()
            );
            assert!(
                (f.v.norm() - 1.0).abs() < 1e-12,
                "{label}: ||v|| = {}",
                f.v.norm()
            );
            assert!(
                (f.w.norm() - 1.0).abs() < 1e-12,
                "{label}: ||w|| = {}",
                f.w.norm()
            );
            assert!(
                f.u.dot(f.v).abs() < 1e-12,
                "{label}: u.v = {}",
                f.u.dot(f.v)
            );
            assert!(
                f.u.dot(f.w).abs() < 1e-12,
                "{label}: u.w = {}",
                f.u.dot(f.w)
            );
            assert!(
                f.v.dot(f.w).abs() < 1e-12,
                "{label}: v.w = {}",
                f.v.dot(f.w)
            );
            assert!(
                (f.u.cross(f.v) - f.w).norm() < 1e-12,
                "{label}: frame is not right-handed"
            );
        };

        let start_u = Vec3::new(0.80, (1.0_f64 - 0.80 * 0.80).sqrt(), 0.0);
        let init_chunk = MicroChunk3D::new(0, Vec3::zero(), start_u, 1.0, 1.0, 0.1);
        let rest_frame = ChunkFrame3D::from_chunk(&init_chunk);
        assert_orthonormal(rest_frame, "rest");

        let mut prev_inc = rest_frame;
        let mut prev_rest = rest_frame;
        let steps = 40usize;
        for step in 1..=steps {
            let frac = (step as f64) / (steps as f64);
            let ux = 0.80 + 0.10 * frac;
            let u = Vec3::new(ux, (1.0 - ux * ux).sqrt(), 0.0);

            let next_inc = ChunkFrame3D::transport_from(&prev_inc, u);
            assert_orthonormal(next_inc, "incremental");
            assert!(
                next_inc.v.dot(prev_inc.v) > 0.98,
                "incremental flip at u.x={ux:.4}: v.v_prev = {}",
                next_inc.v.dot(prev_inc.v)
            );
            prev_inc = next_inc;

            let next_rest = ChunkFrame3D::transport_from(&rest_frame, u);
            assert_orthonormal(next_rest, "from_rest");
            assert!(
                next_rest.v.dot(prev_rest.v) > 0.98,
                "from_rest flip at u.x={ux:.4}: v.v_prev = {}",
                next_rest.v.dot(prev_rest.v)
            );
            prev_rest = next_rest;
        }

        // Verify antipodal fallback (denom < 1e-6) remains cleanly orthonormal and right-handed.
        let anti = ChunkFrame3D::transport_from(&rest_frame, -rest_frame.u);
        assert_orthonormal(anti, "antipodal");
    }
}
