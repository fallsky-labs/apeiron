use std::collections::VecDeque;
use std::f64::consts::FRAC_PI_2;

use crate::math::Vec2;

/// Pairwise capsule collision policy between two micro-chunks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CollisionRule {
    /// Pair skips capsule repulsion (directly tied joints or fused internal palm bones).
    Ignore,
    /// Active capsule repulsion with extra clearance margin and stiffness multiplier.
    Collide {
        extra_margin: f64,
        stiffness_scale: f64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FingerId {
    Thumb = 0,
    Index = 1,
    Middle = 2,
    Ring = 3,
    Pinky = 4,
}

impl FingerId {
    pub const ALL: [Self; 5] = [
        Self::Thumb,
        Self::Index,
        Self::Middle,
        Self::Ring,
        Self::Pinky,
    ];
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhalanxKind {
    WristBase,
    Metacarpal,
    Proximal,
    Middle,
    Distal,
}

#[derive(Clone, Copy, Debug)]
pub struct ChunkAnatomy {
    pub finger: Option<FingerId>,
    pub kind: PhalanxKind,
}

/// Named index table for addressing fingers, knuckles, and fingertips on a 20-chunk hand rig.
#[derive(Clone, Debug)]
pub struct HandAnatomy {
    pub wrist_chunk: usize,
    pub metacarpals: [usize; 5],
    pub fingertips: [usize; 5],
    pub finger_chunks: [Vec<usize>; 5],
    pub chunk_meta: Vec<ChunkAnatomy>,
}

impl HandAnatomy {
    #[inline]
    pub fn metacarpal(&self, f: FingerId) -> usize {
        self.metacarpals[f as usize]
    }

    #[inline]
    pub fn fingertip(&self, f: FingerId) -> usize {
        self.fingertips[f as usize]
    }

    #[inline]
    pub fn finger(&self, f: FingerId) -> &[usize] {
        &self.finger_chunks[f as usize]
    }
}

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

/// Single endpoint reach constraint: `chunk_id`'s `end` must land within `radius` of `pos`.
#[derive(Clone, Copy, Debug)]
pub struct PointTarget {
    pub chunk_id: usize,
    pub end: ChunkEnd,
    pub pos: Vec2,
    pub radius: f64,
    pub weight: f64,
}

/// Pairwise opposition constraint (e.g., Thumb-to-Index precision pinch).
#[derive(Clone, Copy, Debug)]
pub struct PinchTarget {
    pub chunk_a: usize,
    pub end_a: ChunkEnd,
    pub chunk_b: usize,
    pub end_b: ChunkEnd,
    /// Target separation distance (kept above r_a + r_b + extra_margin to avoid fighting collision).
    pub target_gap: f64,
    pub gap_tol: f64,
    /// Optional spatial zone where the pinch midpoint should occur: (pos, radius).
    pub anchor: Option<(Vec2, f64)>,
    pub weight: f64,
}

/// Multi-fingertip grasp around a solid 2D circular object (e.g., 5-finger object grip).
#[derive(Clone, Debug)]
pub struct ObjectGripTarget {
    pub center: Vec2,
    pub radius: f64,
    pub contact_chunks: Vec<(usize, ChunkEnd)>,
    /// Allowed radial slack outside the exact surface shell (obj.radius + chunk.radius).
    pub contact_tol: f64,
    /// Force-closure bound on ||mean outward radial unit vector|| in [0, 1].
    pub closure_tol: f64,
    pub contact_weight: f64,
    pub closure_weight: f64,
    pub penetration_weight: f64,
}

/// Hard structural invariants (I): single/multi-point reach, pairwise pinches, and object grips.
#[derive(Clone, Debug)]
pub struct IntentInvariants {
    pub point_targets: Vec<PointTarget>,
    pub pinch_targets: Vec<PinchTarget>,
    pub object_grip: Option<ObjectGripTarget>,
    pub support_base_x: (f64, f64), // Valid [min_x, max_x] projection for CoM
    pub gravity: f64,
    /// Tilt angle (radians) rotating gravity off vertical -Y: g = g0 * (sin(tilt), -cos(tilt)).
    pub gravity_tilt: f64,
}

impl IntentInvariants {
    /// 2D gravity acceleration vector pointing downward at angle `gravity_tilt`.
    #[inline]
    pub fn gravity_vec(&self) -> Vec2 {
        let tilt = self.gravity_tilt.clamp(-0.65, 0.65);
        Vec2::new(self.gravity * tilt.sin(), -self.gravity * tilt.cos())
    }

    /// Drop-in builder for single end-effector reach (backward-compatible with arm benchmarks).
    pub fn single_reach(
        end_effector_chunk: usize,
        target_pos: Vec2,
        target_radius: f64,
        support_base_x: (f64, f64),
        gravity: f64,
    ) -> Self {
        Self {
            point_targets: vec![PointTarget {
                chunk_id: end_effector_chunk,
                end: ChunkEnd::Distal,
                pos: target_pos,
                radius: target_radius,
                weight: 1.0,
            }],
            pinch_targets: Vec::new(),
            object_grip: None,
            support_base_x,
            gravity,
            gravity_tilt: 0.0,
        }
    }

    /// Precision Thumb-to-Index pinch whose separation band sits cleanly outside capsule repulsion.
    pub fn thumb_index_pinch(
        rig: &RigState,
        hand: &HandAnatomy,
        anchor: Option<(Vec2, f64)>,
        support_base_x: (f64, f64),
        gravity: f64,
    ) -> Self {
        let t_tip = hand.fingertip(FingerId::Thumb);
        let i_tip = hand.fingertip(FingerId::Index);
        let scale = rig.scaffold.global_scale.max(1e-6);
        let extra_margin = match rig.collision_rule(t_tip, i_tip) {
            CollisionRule::Collide { extra_margin, .. } => extra_margin,
            CollisionRule::Ignore => 0.0,
        };
        let min_clear = rig.chunks[t_tip].radius + rig.chunks[i_tip].radius + extra_margin;
        let gap_tol = 0.025 * scale;
        let target_gap = min_clear + gap_tol + 0.015 * scale;

        Self {
            point_targets: Vec::new(),
            pinch_targets: vec![PinchTarget {
                chunk_a: t_tip,
                end_a: ChunkEnd::Distal,
                chunk_b: i_tip,
                end_b: ChunkEnd::Distal,
                target_gap,
                gap_tol,
                anchor,
                weight: 1.0,
            }],
            object_grip: None,
            support_base_x,
            gravity,
            gravity_tilt: 0.0,
        }
    }

    /// 5-finger circular object grip combining surface wrap, anti-penetration, and force closure.
    pub fn five_finger_grip(
        rig: &RigState,
        hand: &HandAnatomy,
        object_center: Vec2,
        object_radius: f64,
        support_base_x: (f64, f64),
        gravity: f64,
    ) -> Self {
        let scale = rig.scaffold.global_scale.max(1e-6);
        let contact_chunks = FingerId::ALL
            .iter()
            .map(|&f| (hand.fingertip(f), ChunkEnd::Distal))
            .collect();

        Self {
            point_targets: Vec::new(),
            pinch_targets: Vec::new(),
            object_grip: Some(ObjectGripTarget {
                center: object_center,
                radius: object_radius,
                contact_chunks,
                contact_tol: 0.10 * scale,
                closure_tol: 0.25,
                contact_weight: 1.0,
                closure_weight: 1.2,
                penetration_weight: 7.5,
            }),
            support_base_x,
            gravity,
            gravity_tilt: 0.0,
        }
    }

    /// Representative spatial focus point (used for coarse oracle seeding and diagnostics).
    pub fn primary_focus_pos(&self, fallback: Vec2) -> Vec2 {
        if let Some(grip) = &self.object_grip {
            return grip.center;
        }
        if let Some(pinch) = self.pinch_targets.first() {
            if let Some((pos, _)) = pinch.anchor {
                return pos;
            }
        }
        if !self.point_targets.is_empty() {
            let sum = self
                .point_targets
                .iter()
                .fold(Vec2::zero(), |acc, t| acc + t.pos);
            return sum / (self.point_targets.len() as f64);
        }
        fallback
    }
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
    /// Max Euclidean rest reach from `root_pin` (O(1) spatial scale for branching trees).
    pub spatial_span: f64,
    /// Immutable anatomical rest endpoints (anchor_a, anchor_b) stored relative to `root_pin`.
    pub rest_chunks: Vec<(Vec2, Vec2)>,
    /// Immutable anatomical rest guide anchors stored relative to `root_pin`.
    pub rest_guides: Vec<(usize, Vec2)>,
    adjacent: Vec<bool>,
    collision_rules: Vec<CollisionRule>,
    pub parent_chunk: Vec<Option<usize>>,
    /// BFS parent-before-child traversal order rooted at chunk 0.
    pub topo_order: Vec<usize>,
    pub chunk_depth: Vec<usize>,
    /// Canonical [0, 1] index among siblings sharing the same parent (e.g. Thumb=0.0 .. Pinky=1.0).
    pub sibling_frac: Vec<f64>,
    pub is_leaf: Vec<bool>,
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

        let root = scaffold.root_pin;
        let rest_chunks: Vec<(Vec2, Vec2)> = chunks
            .iter()
            .map(|c| (c.anchor_a - root, c.anchor_b - root))
            .collect();
        let rest_guides: Vec<(usize, Vec2)> = scaffold
            .guide_anchors
            .iter()
            .map(|&(cid, pos)| (cid, pos - root))
            .collect();
        let max_rest_radius = rest_chunks
            .iter()
            .fold(0.0_f64, |acc, &(a, b)| acc.max(a.norm()).max(b.norm()));
        let spatial_span = max_rest_radius
            .max(total_target_len / (n.max(1) as f64))
            .max(1e-6);

        let mut adjacent = vec![false; n * n];
        let mut adj_list = vec![Vec::new(); n];
        for tie in &ties {
            adjacent[tie.chunk_a * n + tie.chunk_b] = true;
            adjacent[tie.chunk_b * n + tie.chunk_a] = true;
            adj_list[tie.chunk_a].push(tie.chunk_b);
            adj_list[tie.chunk_b].push(tie.chunk_a);
        }

        // Default collision matrix: ignore self and directly joined pairs; collide all others.
        let mut collision_rules = vec![
            CollisionRule::Collide {
                extra_margin: 0.0,
                stiffness_scale: 1.0,
            };
            n * n
        ];
        for i in 0..n {
            collision_rules[i * n + i] = CollisionRule::Ignore;
            for j in 0..n {
                if adjacent[i * n + j] {
                    collision_rules[i * n + j] = CollisionRule::Ignore;
                }
            }
        }

        // BFS from root chunk 0 to record topological order, depths, parents, and sibling coords.
        let mut chunk_depth = vec![0usize; n];
        let mut visited_bfs = vec![false; n];
        let mut parent_chunk = vec![None; n];
        let mut topo_order = Vec::with_capacity(n);
        let mut children = vec![Vec::new(); n];

        if n > 0 {
            let mut q = VecDeque::new();
            visited_bfs[0] = true;
            q.push_back(0);
            while let Some(u) = q.pop_front() {
                topo_order.push(u);
                for &v in &adj_list[u] {
                    if !visited_bfs[v] {
                        visited_bfs[v] = true;
                        chunk_depth[v] = chunk_depth[u] + 1;
                        parent_chunk[v] = Some(u);
                        children[u].push(v);
                        q.push_back(v);
                    }
                }
            }
            for (i, &vis) in visited_bfs.iter().enumerate() {
                if !vis {
                    topo_order.push(i);
                }
            }
        }

        let mut sibling_frac = vec![0.5; n];
        let mut is_leaf = vec![false; n];
        for u in 0..n {
            let ch = &children[u];
            is_leaf[u] = ch.is_empty();
            if ch.len() > 1 {
                let denom = (ch.len() - 1) as f64;
                for (k, &c) in ch.iter().enumerate() {
                    sibling_frac[c] = (k as f64) / denom;
                }
            }
        }

        let mut tie_descendants = Vec::with_capacity(ties.len());
        for tie in &ties {
            let (parent, child) = if chunk_depth[tie.chunk_a] <= chunk_depth[tie.chunk_b] {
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
            spatial_span,
            rest_chunks,
            rest_guides,
            adjacent,
            collision_rules,
            parent_chunk,
            topo_order,
            chunk_depth,
            sibling_frac,
            is_leaf,
            tie_descendants,
        }
    }

    /// Restore every chunk and guide anchor cleanly back to the anatomical rest pose.
    pub fn reset_to_rest(&mut self) {
        let root = self.scaffold.root_pin;
        for (chunk, &(ra, rb)) in self.chunks.iter_mut().zip(&self.rest_chunks) {
            chunk.anchor_a = root + ra;
            chunk.anchor_b = root + rb;
            chunk.mom_a = Vec2::zero();
            chunk.mom_b = Vec2::zero();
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
    pub fn is_adjacent(&self, i: usize, j: usize) -> bool {
        let n = self.chunks.len();
        self.adjacent[i * n + j]
    }

    #[inline]
    pub fn collision_rule(&self, i: usize, j: usize) -> CollisionRule {
        let n = self.chunks.len();
        self.collision_rules[i * n + j]
    }

    /// Set a symmetric pairwise capsule collision rule between chunks `i` and `j`.
    pub fn set_collision_rule(&mut self, i: usize, j: usize, rule: CollisionRule) {
        let n = self.chunks.len();
        self.collision_rules[i * n + j] = rule;
        self.collision_rules[j * n + i] = rule;
    }

    /// Convenience builder for an N-chunk articulated arm extending vertically from `root_pin`.
    pub fn build_articulated_arm(num_chunks: usize, seg_len: f64, root_pin: Vec2) -> Self {
        assert!(num_chunks >= 2, "rig needs at least 2 chunks");
        let mut chunks = Vec::with_capacity(num_chunks);
        let mut ties = Vec::with_capacity(num_chunks - 1);

        for i in 0..num_chunks {
            let a = Vec2::new(root_pin.x, root_pin.y + (i as f64) * seg_len);
            let b = Vec2::new(root_pin.x, root_pin.y + ((i + 1) as f64) * seg_len);
            let taper = 1.0 - 0.5 * (i as f64 / (num_chunks - 1) as f64);
            chunks.push(MicroChunk::new(
                i,
                a,
                b,
                seg_len,
                1.0 * taper,
                0.14 * seg_len,
            ));
        }

        for i in 0..(num_chunks - 1) {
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

    /// Build a branching 5-finger 2D hand (20 micro-chunks, 19 overlap tie-points):
    /// - Chunk 0: carpal wrist base pinned at `root_pin`
    /// - 5 metacarpal rays forming the palm arch scaffold
    /// - 14 phalanx micro-chunks (2 for Thumb, 3 each for Index/Middle/Ring/Pinky)
    /// - Explicit 5-tier anatomical cross-finger capsule collision rules
    pub fn build_articulated_hand(scale: f64, root_pin: Vec2) -> (Self, HandAnatomy) {
        assert!(scale > 0.0, "hand scale must be strictly positive");

        struct FingerSpec {
            id: FingerId,
            fan_angle: f64,
            cmc_play: (f64, f64), // (neg_play, pos_play) around fan_angle
            cmc_max_torque: f64,
            mc_len: f64,
            mc_mass: f64,
            mc_radius: f64,
            /// (PhalanxKind, len, mass, radius, min_rel_angle, max_rel_angle, max_torque)
            phalanges: &'static [(PhalanxKind, f64, f64, f64, f64, f64, f64)],
        }

        const SPECS: [FingerSpec; 5] = [
            // Thumb: 2 phalanges; opposes fingers by curling clockwise (negative theta_rel).
            FingerSpec {
                id: FingerId::Thumb,
                fan_angle: 0.92,
                cmc_play: (0.50, 0.40),
                cmc_max_torque: 22.0,
                mc_len: 0.78,
                mc_mass: 0.75,
                mc_radius: 0.120,
                phalanges: &[
                    (PhalanxKind::Proximal, 0.62, 0.45, 0.115, -0.85, 0.25, 14.0),
                    (PhalanxKind::Distal, 0.48, 0.28, 0.100, -1.05, 0.20, 4.5),
                ],
            },
            // Index: stiff palm ray, broad MCP splay, CCW (+theta_rel) curl toward thumb.
            FingerSpec {
                id: FingerId::Index,
                fan_angle: 0.34,
                cmc_play: (0.06, 0.06),
                cmc_max_torque: 28.0,
                mc_len: 1.15,
                mc_mass: 0.85,
                mc_radius: 0.110,
                phalanges: &[
                    (PhalanxKind::Proximal, 0.74, 0.44, 0.095, -0.35, 0.55, 14.0),
                    (PhalanxKind::Middle, 0.46, 0.28, 0.085, -0.18, 0.85, 8.0),
                    (PhalanxKind::Distal, 0.34, 0.18, 0.075, -0.14, 0.70, 4.0),
                ],
            },
            // Middle: rigid central keystone of the palm arch.
            FingerSpec {
                id: FingerId::Middle,
                fan_angle: 0.06,
                cmc_play: (0.05, 0.05),
                cmc_max_torque: 30.0,
                mc_len: 1.22,
                mc_mass: 0.90,
                mc_radius: 0.110,
                phalanges: &[
                    (PhalanxKind::Proximal, 0.82, 0.48, 0.098, -0.32, 0.48, 15.0),
                    (PhalanxKind::Middle, 0.52, 0.30, 0.088, -0.18, 0.85, 8.5),
                    (PhalanxKind::Distal, 0.36, 0.20, 0.078, -0.14, 0.70, 4.2),
                ],
            },
            // Ring: moderate ulnar fan and slight CMC flexibility.
            FingerSpec {
                id: FingerId::Ring,
                fan_angle: -0.20,
                cmc_play: (0.08, 0.08),
                cmc_max_torque: 28.0,
                mc_len: 1.14,
                mc_mass: 0.80,
                mc_radius: 0.105,
                phalanges: &[
                    (PhalanxKind::Proximal, 0.76, 0.44, 0.092, -0.35, 0.48, 14.0),
                    (PhalanxKind::Middle, 0.48, 0.28, 0.082, -0.18, 0.85, 8.0),
                    (PhalanxKind::Distal, 0.34, 0.18, 0.072, -0.14, 0.70, 4.0),
                ],
            },
            // Pinky: widest ulnar CMC cupping mobility.
            FingerSpec {
                id: FingerId::Pinky,
                fan_angle: -0.46,
                cmc_play: (0.12, 0.12),
                cmc_max_torque: 24.0,
                mc_len: 1.00,
                mc_mass: 0.70,
                mc_radius: 0.100,
                phalanges: &[
                    (PhalanxKind::Proximal, 0.60, 0.36, 0.082, -0.45, 0.50, 12.0),
                    (PhalanxKind::Middle, 0.38, 0.22, 0.074, -0.18, 0.85, 7.0),
                    (PhalanxKind::Distal, 0.30, 0.14, 0.065, -0.14, 0.70, 3.5),
                ],
            },
        ];

        let mut chunks = Vec::with_capacity(20);
        let mut ties = Vec::with_capacity(19);
        let mut chunk_meta = Vec::with_capacity(20);

        // 1. Carpal / Wrist base chunk (id = 0)
        let carpal_hub = root_pin + Vec2::new(0.0, 0.45 * scale);
        chunks.push(MicroChunk::new(
            0,
            root_pin,
            carpal_hub,
            0.45 * scale,
            1.80,
            0.18 * scale,
        ));
        chunk_meta.push(ChunkAnatomy {
            finger: None,
            kind: PhalanxKind::WristBase,
        });

        let mut metacarpals = [0usize; 5];
        let mut fingertips = [0usize; 5];
        let mut finger_chunks: [Vec<usize>; 5] = Default::default();
        let mut guide_anchors = Vec::with_capacity(11);
        guide_anchors.push((0, chunks[0].midpoint()));

        // 2. Branch all 5 rays (metacarpal + phalanx micro-chunks) from the carpal hub
        for spec in &SPECS {
            let f_idx = spec.id as usize;
            let world_angle = FRAC_PI_2 + spec.fan_angle;
            let dir = Vec2::new(world_angle.cos(), world_angle.sin());

            // Metacarpal chunk
            let mc_id = chunks.len();
            let mc_len = spec.mc_len * scale;
            let mc_end = carpal_hub + dir * mc_len;
            chunks.push(MicroChunk::new(
                mc_id,
                carpal_hub,
                mc_end,
                mc_len,
                spec.mc_mass,
                spec.mc_radius * scale,
            ));
            chunk_meta.push(ChunkAnatomy {
                finger: Some(spec.id),
                kind: PhalanxKind::Metacarpal,
            });
            metacarpals[f_idx] = mc_id;
            finger_chunks[f_idx].push(mc_id);
            guide_anchors.push((mc_id, chunks[mc_id].midpoint()));

            // CMC joint tie-point: WristBase(Distal) <-> Metacarpal(Proximal)
            ties.push(OverlapTiePoint {
                chunk_a: 0,
                end_a: ChunkEnd::Distal,
                chunk_b: mc_id,
                end_b: ChunkEnd::Proximal,
                min_rel_angle: spec.fan_angle - spec.cmc_play.0,
                max_rel_angle: spec.fan_angle + spec.cmc_play.1,
                max_torque: spec.cmc_max_torque * scale,
            });

            // Phalanx chain extending from this metacarpal's MCP knuckle
            let mut prev_id = mc_id;
            let mut cursor = mc_end;
            for &(kind, seg_len, mass, radius, min_ang, max_ang, max_tau) in spec.phalanges {
                let cid = chunks.len();
                let len = seg_len * scale;
                let next_end = cursor + dir * len;
                chunks.push(MicroChunk::new(
                    cid,
                    cursor,
                    next_end,
                    len,
                    mass,
                    radius * scale,
                ));
                chunk_meta.push(ChunkAnatomy {
                    finger: Some(spec.id),
                    kind,
                });
                finger_chunks[f_idx].push(cid);

                ties.push(OverlapTiePoint {
                    chunk_a: prev_id,
                    end_a: ChunkEnd::Distal,
                    chunk_b: cid,
                    end_b: ChunkEnd::Proximal,
                    min_rel_angle: min_ang,
                    max_rel_angle: max_ang,
                    max_torque: max_tau * scale,
                });

                prev_id = cid;
                cursor = next_end;
            }

            fingertips[f_idx] = prev_id;
            guide_anchors.push((prev_id, chunks[prev_id].midpoint()));
        }

        // Palm scaffold: wrist hub + 5 metacarpal arch guides + 5 fingertip reach guides.
        let scaffold = MacroScaffold {
            root_pin,
            guide_anchors,
            global_scale: scale,
        };

        let mut rig = Self::new(chunks, ties, scaffold);

        // 3. Apply explicit 5-tier cross-finger capsule collision rules
        let n = rig.chunks.len();
        for i in 0..n {
            for j in (i + 1)..n {
                if rig.is_adjacent(i, j) {
                    continue; // Rule 1: Directly joined segments remain CollisionRule::Ignore
                }

                let mi = chunk_meta[i];
                let mj = chunk_meta[j];

                let rule = match (mi.finger, mj.finger) {
                    // Rule 2: Sibling palm metacarpals converge at the carpal hub -> Ignore
                    (Some(_), Some(_))
                        if mi.kind == PhalanxKind::Metacarpal
                            && mj.kind == PhalanxKind::Metacarpal =>
                    {
                        CollisionRule::Ignore
                    }

                    // Rule 3: Same-finger non-adjacent pairs (e.g. fingertip curling into palm)
                    (Some(fi), Some(fj)) if fi == fj => CollisionRule::Collide {
                        extra_margin: 0.010 * scale,
                        stiffness_scale: 1.0,
                    },

                    // Rule 4: Adjacent fingers' proximal phalanges (interdigital webbing cushion)
                    (Some(fi), Some(fj))
                        if (fi as isize - fj as isize).abs() == 1
                            && fi != FingerId::Thumb
                            && fj != FingerId::Thumb
                            && mi.kind == PhalanxKind::Proximal
                            && mj.kind == PhalanxKind::Proximal =>
                    {
                        CollisionRule::Collide {
                            extra_margin: 0.025 * scale,
                            stiffness_scale: 1.25,
                        }
                    }

                    // Rule 5: All other cross-finger pairs (including Thumb vs. all fingers)
                    (Some(_), Some(_)) => CollisionRule::Collide {
                        extra_margin: 0.015 * scale,
                        stiffness_scale: 1.50,
                    },

                    // Phalanges vs. WristBase
                    _ => CollisionRule::Collide {
                        extra_margin: 0.010 * scale,
                        stiffness_scale: 1.0,
                    },
                };

                rig.set_collision_rule(i, j, rule);
            }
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
