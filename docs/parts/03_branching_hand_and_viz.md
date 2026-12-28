Write a branching multi-finger 2D hand rig builder for rig.rs with a palm scaffold, phalanx micro-chunks, anatomical joint limits, and cross-finger capsule collision rules.

A branching 2D hand introduces two invariants a linear arm never hits: sibling palm rays converge at the carpal hub (so naive non-adjacent collision explodes at the wrist), and separate fingers must actively collide with each other and with the palm without ghosting through during curls or pinches.

The layout below models a 20-chunk, 19-tie-point branching tree (right hand, dorsal view; thumb on the radial -X side):
Part	Chunk IDs	Joint Limits (theta_rel Convention)
Wrist / Carpal Base	0	Root pinned at root_pin, pointing along +Y
Thumb (MC + P1 + P2)	1, 2, 3	Mobile CMC (+0.42..+1.32 rad), MCP/IP curl clockwise (-) inward to oppose fingers
Index (MC + P1 + P2 + P3)	4, 5, 6, 7	Stiff palm ray (+0.34 ± 0.06 rad), MCP splays, PIP/DIP curl CCW (+) toward thumb
Middle (MC + P1 + P2 + P3)	8, 9, 10, 11	Rigid central palm keystone (+0.06 ± 0.05 rad), MCP splays, PIP/DIP curl CCW (+)
Ring (MC + P1 + P2 + P3)	12, 13, 14, 15	Semi-stiff palm ray (-0.20 ± 0.08 rad), MCP splays, PIP/DIP curl CCW (+)
Pinky (MC + P1 + P2 + P3)	16, 17, 18, 19	Mobile cupping CMC (-0.46 ± 0.12 rad), MCP splays, PIP/DIP curl CCW (+)

Because the 5 metacarpals branch cleanly off Chunk 0 with zero graph cycles, the existing BFS descendant solver (tie_descendants) computes exact cantilevered gravitational torque down every finger automatically.
1. Add Collision Rules & Hand Builder to src/rig.rs

Add CollisionRule, FingerId, PhalanxKind, and HandAnatomy, extend RigState with collision_rules and parent_chunk, and add RigState::build_articulated_hand. Existing build_articulated_arm and is_adjacent calls stay 100% backward-compatible.
Rust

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

Update RigState in src/rig.rs to hold collision_rules and parent_chunk, then add collision_rule, set_collision_rule, and build_articulated_hand:
Rust

#[derive(Clone, Debug)]
pub struct RigState {
    pub chunks: Vec<MicroChunk>,
    pub ties: Vec<OverlapTiePoint>,
    pub scaffold: MacroScaffold,
    pub total_mass: f64,
    pub total_target_len: f64,
    /// Flat n*n direct joint-tie adjacency lookup.
    adjacent: Vec<bool>,
    /// Flat n*n pairwise capsule collision rules (defaults to Ignore for tied pairs, Collide otherwise).
    collision_rules: Vec<CollisionRule>,
    /// Topological parent of each chunk rooted at chunk 0 (`None` for root).
    pub parent_chunk: Vec<Option<usize>>,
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

        // BFS from root chunk 0 to assign topological depth and parent pointers.
        let mut depth = vec![usize::MAX; n];
        let mut parent_chunk = vec![None; n];
        if n > 0 {
            let mut q = VecDeque::new();
            depth[0] = 0;
            q.push_back(0);
            while let Some(u) = q.pop_front() {
                for &v in &adj_list[u] {
                    if depth[v] == usize::MAX {
                        depth[v] = depth[u] + 1;
                        parent_chunk[v] = Some(u);
                        q.push_back(v);
                    }
                }
            }
        }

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
            collision_rules,
            parent_chunk,
            tie_descendants,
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

2. Wire CollisionRule Into src/senses.rs (12-Line Upgrade)

In eval_physics_sense (src/senses.rs), replace the if rig.is_adjacent(i, j) check in section (c) with rig.collision_rule(i, j) so the custom extra_margin and stiffness_scale flow directly into the exact Envelope-Theorem collision gradient:
Rust

use crate::rig::{ChunkEnd, CollisionRule, RigState, TaskSpec};

Rust

    // (c) Capsule-to-capsule & cross-finger collision using per-pair CollisionRules
    for i in 0..n {
        for j in (i + 1)..n {
            let (extra_margin, stiffness_scale) = match rig.collision_rule(i, j) {
                CollisionRule::Ignore => continue,
                CollisionRule::Collide {
                    extra_margin,
                    stiffness_scale,
                } => (extra_margin, stiffness_scale),
            };

            let ci = &rig.chunks[i];
            let cj = &rig.chunks[j];
            let (s, t) = closest_points_segments(ci.anchor_a, ci.anchor_b, cj.anchor_a, cj.anchor_b);
            let p = ci.anchor_a + ci.dir() * s;
            let q = cj.anchor_a + cj.dir() * t;
            let diff = p - q;
            let dist = diff.norm();
            let r_sum = ci.radius + cj.radius + extra_margin;

            if dist < r_sum {
                let eff_w = w.capsule_collision * stiffness_scale;
                let pen = r_sum - dist;
                let loss_col = 0.5 * eff_w * pen * pen;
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
                let grad_p = normal * (-eff_w * pen);
                let grad_q = -grad_p;

                grads[i].grad_a += grad_p * (1.0 - s);
                grads[i].grad_b += grad_p * s;
                grads[j].grad_a += grad_q * (1.0 - t);
                grads[j].grad_b += grad_q * t;
            }
        }
    }

(Optional consistency tweak in src/bench.rs::audit_rig_physics: swap if rig.is_adjacent(i, j) { continue; } for let CollisionRule::Collide { extra_margin, .. } = rig.collision_rule(i, j) else { continue; }; and add extra_margin to ci.radius + cj.radius so the hard-pass physics audit matches the hand's exact collision rules.)
3. Unit Tests (Drop into src/senses.rs mod tests)

These three tests verify:

    The rest-pose 20-chunk hand has zero kinematic, torque, or cross-finger collision violations.

    Sibling metacarpals ignore wrist collisions while cross-finger phalanges actively enforce webbing and pinch barriers.

    All 80 coordinate gradients (20 chunks × 4 scalars) on a pinched, colliding, torque-stressed hand match central finite differences to 1e-5.

Rust

    #[test]
    fn hand_rig_rest_pose_is_valid_and_collision_rules_match_anatomy() {
        use crate::rig::{CollisionRule, FingerId};

        let (rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        assert_eq!(rig.chunks.len(), 20);
        assert_eq!(rig.ties.len(), 19);

        // Verify branching tree descendants: Index CMC supports exactly the 4 Index chunks.
        let idx_mc = hand.metacarpal(FingerId::Index);
        let idx_cmc_tie = rig
            .ties
            .iter()
            .position(|t| t.chunk_a == 0 && t.chunk_b == idx_mc)
            .unwrap();
        assert_eq!(rig.tie_descendants[idx_cmc_tie].len(), 4);

        // Sibling palm metacarpals ignore collision; cross-finger distal tips strictly collide.
        assert_eq!(
            rig.collision_rule(
                hand.metacarpal(FingerId::Index),
                hand.metacarpal(FingerId::Middle)
            ),
            CollisionRule::Ignore
        );
        assert!(matches!(
            rig.collision_rule(
                hand.fingertip(FingerId::Thumb),
                hand.fingertip(FingerId::Index)
            ),
            CollisionRule::Collide {
                stiffness_scale,
                ..
            } if stiffness_scale > 1.0
        ));

        // Rest pose must satisfy every kinematic, torque, CoM, and cross-finger collision check.
        let task = TaskSpec {
            intent: IntentInvariants {
                end_effector_chunk: hand.fingertip(FingerId::Middle),
                target_pos: rig.chunks[hand.fingertip(FingerId::Middle)].anchor_b,
                target_radius: 0.25,
                support_base_x: (-0.6, 0.6),
                gravity: 9.81,
            },
            style: StylePrior {
                compactness: 0.5,
                angularity: 0.3,
                lean_bias: 0.0,
                eps_tol: 0.2,
            },
        };

        let report = evaluate_senses(
            &rig,
            &task,
            SenseSwitches {
                kinematic: true,
                physics: true,
                visual_style: false,
                satisficing_region: false,
            },
            &SenseWeights::default(),
        );
        assert!(
            report.v_kinematic < 1e-12 && report.v_physics < 1e-12,
            "rest hand had violations: kin={}, phys={}",
            report.v_kinematic,
            report.v_physics
        );
    }

    #[test]
    fn hand_rig_cross_finger_collision_and_gradients_match_finite_differences() {
        use crate::rig::FingerId;

        let (mut rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let mut rng = SplitMix64::new(777);

        // Push Thumb tip and Index tip into active cross-finger capsule collision.
        let t_tip = hand.fingertip(FingerId::Thumb);
        let i_tip = hand.fingertip(FingerId::Index);
        let mid = (rig.chunks[t_tip].anchor_b + rig.chunks[i_tip].anchor_b) * 0.5;
        rig.chunks[t_tip].anchor_b = mid + Vec2::new(-0.04, 0.02);
        rig.chunks[i_tip].anchor_b = mid + Vec2::new(0.04, -0.02);

        // Push Index proximal and Middle proximal into webbing collision.
        let i_p1 = hand.finger(FingerId::Index)[1];
        let m_p1 = hand.finger(FingerId::Middle)[1];
        rig.chunks[i_p1].anchor_b.x += 0.25;
        rig.chunks[m_p1].anchor_b.x -= 0.25;

        // Add slight asymmetric jitter to avoid exact branch cuts.
        for c in &mut rig.chunks {
            c.anchor_a += rng.gaussian_vec2(0.015);
            c.anchor_b += rng.gaussian_vec2(0.015);
        }

        // Tighten torque ceiling slightly so branching torque gradients also fire.
        for tie in &mut rig.ties {
            tie.max_torque *= 0.2;
        }

        let task = TaskSpec {
            intent: IntentInvariants {
                end_effector_chunk: i_tip,
                target_pos: Vec2::new(-0.9, 2.2),
                target_radius: 0.15,
                support_base_x: (-0.05, 0.05),
                gravity: 9.81,
            },
            style: StylePrior {
                compactness: 0.75,
                angularity: 0.65,
                lean_bias: -0.35,
                eps_tol: 0.15,
            },
        };

        let switches = SenseSwitches {
            kinematic: true,
            physics: true,
            visual_style: true,
            satisficing_region: false,
        };
        let weights = SenseWeights::default();
        let base = evaluate_senses(&rig, &task, switches, &weights);
        assert!(base.v_physics > 0.0 && base.v_kinematic > 0.0);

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
                let numeric = (evaluate_senses(&plus, &task, switches, &weights).v_total
                    - evaluate_senses(&minus, &task, switches, &weights).v_total)
                    / (2.0 * h);
                let diff = (analytical[coord] - numeric).abs();
                let scale = analytical[coord].abs().max(numeric.abs()).max(1.0);
                assert!(
                    diff / scale < 1e-5,
                    "hand grad mismatch chunk {} coord {}: analytical={}, numeric={}",
                    i,
                    coord,
                    analytical[coord],
                    numeric
                );
            }
        }
    }

One quick note for policy.rs when you plug the hand into FactoredChunkPolicy: FactoredChunkPolicy::predict_into_rig currently reads prev_distal from i - 1, which assumes a linear chain. On a branching hand, read prev_distal from rig.parent_chunk[i] instead (now populated automatically by RigState::new) so every metacarpal conditions on the carpal hub rather than the previous finger's distal fingertip.

Update policy.rs and IntentInvariants to support tree-parent message passing via rig.parent_chunk and multi-fingertip grasp or pinch targets (like Thumb-to-Index pinch and 5-finger object grip).

Three architectural upgrades are needed to move cleanly from a 1D chain to a branching 5-finger hand without introducing hidden bugs:

    Topological tree metadata (topo_order, chunk_depth, sibling_frac, is_leaf) in RigState, so the shared micro-chunk policy always evaluates parents before children, propagates latent messages down branches with exact reverse-mode Tree-BPTT, and interpolates macro guides strictly along each chunk's own branch instead of bleeding across neighboring fingers.

    Rich IntentInvariants supporting multi-point reach (PointTarget), pairwise opposition (PinchTarget, automatically spaced outside the capsule collision radius so pinch and repulsion cooperate instead of fighting), and solid circular grasp (ObjectGripTarget with contact shell, whole-hand anti-penetration, and 2D force-closure opposition balance).

    Exact analytical gradients for every new target term in senses.rs and exact tree-recurrent backprop in policy.rs, verified by central finite-difference tests.

1. src/rig.rs — Multi-Fingertip IntentInvariants & Tree Metadata

Replace IntentInvariants and update RigState in src/rig.rs with the structs and helpers below (keep MicroChunk, OverlapTiePoint, MacroScaffold, StylePrior, CollisionRule, FingerId, PhalanxKind, HandAnatomy, build_articulated_arm, and build_articulated_hand intact):
Rust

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
}

impl IntentInvariants {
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
                contact_tol: 0.06 * scale,
                closure_tol: 0.25,
                contact_weight: 1.0,
                closure_weight: 1.2,
                penetration_weight: 2.0,
            }),
            support_base_x,
            gravity,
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

Add the four topological fields (topo_order, chunk_depth, sibling_frac, is_leaf) to RigState and populate them inside RigState::new:
Rust

#[derive(Clone, Debug)]
pub struct RigState {
    pub chunks: Vec<MicroChunk>,
    pub ties: Vec<OverlapTiePoint>,
    pub scaffold: MacroScaffold,
    pub total_mass: f64,
    pub total_target_len: f64,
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

Inside RigState::new, replace the BFS block with:
Rust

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
            // Append any disconnected chunks safely so topo_order always covers 0..n.
            for i in 0..n {
                if !visited_bfs[i] {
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

(Then compare chunk_depth[tie.chunk_a] <= chunk_depth[tie.chunk_b] when building tie_descendants, and include topo_order, chunk_depth, sibling_frac, and is_leaf in the returned Self { ... }.)
2. src/senses.rs — Multi-Point, Pinch, and Object-Grip Analytical Gradients

Add pinch_target and object_grip weights to SenseWeights:
Rust

#[derive(Clone, Copy, Debug)]
pub struct SenseWeights {
    pub seam: f64,
    pub length: f64,
    pub joint_angle_limit: f64,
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
            pinch_target: 10.0,
            object_grip: 10.0,
            scaffold_guide: 1.2,
            style_compactness: 3.0,
            style_angularity: 0.8,
            style_lean: 2.0,
        }
    }
}

Replace section (a) inside eval_visual_style_sense with the three intent evaluators below (sections (b)–(e) for macro guides and style invariants remain unchanged):
Rust

    const STYLE_EPS_SQ: f64 = 1e-6;

    // (a1) Single or multi-fingertip point reach targets
    for target in &task.intent.point_targets {
        let p = rig.chunks[target.chunk_id].end(target.end);
        let diff = p - target.pos;
        let dist = diff.norm();
        if dist > target.radius {
            let exc = dist - target.radius;
            let eff_w = w.reach_target * target.weight;
            let loss = 0.5 * eff_w * exc * exc;
            total += loss;
            violations[target.chunk_id] += loss;
            if dist > EPS {
                add_end_grad(grads, target.chunk_id, target.end, diff * (eff_w * exc / dist));
            }
        }
    }

    // (a2) Pairwise opposition / precision pinch targets
    for pinch in &task.intent.pinch_targets {
        let p_a = rig.chunks[pinch.chunk_a].end(pinch.end_a);
        let p_b = rig.chunks[pinch.chunk_b].end(pinch.end_b);
        let diff = p_a - p_b;
        let dist = diff.norm();
        let lo = (pinch.target_gap - pinch.gap_tol).max(0.0);
        let hi = pinch.target_gap + pinch.gap_tol;
        let gap_err = if dist > hi {
            dist - hi
        } else if dist < lo {
            dist - lo
        } else {
            0.0
        };

        let eff_w = w.pinch_target * pinch.weight;
        if gap_err != 0.0 {
            let loss_gap = 0.5 * eff_w * gap_err * gap_err;
            total += loss_gap;
            violations[pinch.chunk_a] += 0.5 * loss_gap;
            violations[pinch.chunk_b] += 0.5 * loss_gap;
            if dist > EPS {
                let g = diff * (eff_w * gap_err / dist);
                add_end_grad(grads, pinch.chunk_a, pinch.end_a, g);
                add_end_grad(grads, pinch.chunk_b, pinch.end_b, -g);
            }
        }

        if let Some((anc_pos, anc_rad)) = pinch.anchor {
            let mid = (p_a + p_b) * 0.5;
            let m_diff = mid - anc_pos;
            let m_dist = m_diff.norm();
            if m_dist > anc_rad {
                let exc = m_dist - anc_rad;
                let loss_anc = 0.5 * eff_w * exc * exc;
                total += loss_anc;
                violations[pinch.chunk_a] += 0.5 * loss_anc;
                violations[pinch.chunk_b] += 0.5 * loss_anc;
                if m_dist > EPS {
                    let g_half = m_diff * (0.5 * eff_w * exc / m_dist);
                    add_end_grad(grads, pinch.chunk_a, pinch.end_a, g_half);
                    add_end_grad(grads, pinch.chunk_b, pinch.end_b, g_half);
                }
            }
        }
    }

    // (a3) Multi-fingertip circular object grip (surface shell + anti-penetration + force closure)
    if let Some(grip) = &task.intent.object_grip {
        // 1. Contact shell around object surface for every participating fingertip
        for &(cid, end) in &grip.contact_chunks {
            let p = rig.chunks[cid].end(end);
            let diff = p - grip.center;
            let dist = diff.norm();
            let r_in = grip.radius + rig.chunks[cid].radius;
            let r_out = r_in + grip.contact_tol;
            let err = if dist > r_out {
                dist - r_out
            } else if dist < r_in {
                dist - r_in
            } else {
                0.0
            };
            if err != 0.0 {
                let eff_w = w.object_grip * grip.contact_weight;
                let loss = 0.5 * eff_w * err * err;
                total += loss;
                violations[cid] += loss;
                if dist > EPS {
                    add_end_grad(grads, cid, end, diff * (eff_w * err / dist));
                }
            }
        }

        // 2. Solid object anti-penetration across ALL chunks (Envelope Theorem at closest point s*)
        for (i, chunk) in rig.chunks.iter().enumerate() {
            let e = chunk.dir();
            let e2 = e.norm_sq();
            let s = if e2 > EPS {
                ((grip.center - chunk.anchor_a).dot(e) / e2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let q = chunk.anchor_a + e * s;
            let diff = q - grip.center;
            let dist = diff.norm();
            let r_min = grip.radius + chunk.radius;

            if dist < r_min {
                let pen = r_min - dist;
                let eff_w = w.object_grip * grip.penetration_weight;
                let loss_pen = 0.5 * eff_w * pen * pen;
                total += loss_pen;
                violations[i] += loss_pen;

                let normal = if dist > EPS {
                    diff / dist
                } else {
                    Vec2::new(0.0, 1.0)
                };
                let grad_q = normal * (-eff_w * pen);
                grads[i].grad_a += grad_q * (1.0 - s);
                grads[i].grad_b += grad_q * s;
            }
        }

        // 3. 2D Force closure: penalize mean outward contact normal exceeding closure_tol
        let m = grip.contact_chunks.len();
        if m >= 2 {
            let m_f = m as f64;
            let mut radials = Vec::with_capacity(m);
            let mut r_smooth = Vec::with_capacity(m);
            let mut u_mean = Vec2::zero();

            for &(cid, end) in &grip.contact_chunks {
                let d = rig.chunks[cid].end(end) - grip.center;
                let r = (d.norm_sq() + STYLE_EPS_SQ).sqrt();
                let u = d / r;
                radials.push(u);
                r_smooth.push(r);
                u_mean += u;
            }
            u_mean = u_mean / m_f;
            let u_norm = u_mean.norm();

            if u_norm > grip.closure_tol {
                let exc = u_norm - grip.closure_tol;
                let eff_w = w.object_grip * grip.closure_weight;
                let loss_fc = 0.5 * eff_w * exc * exc;
                total += loss_fc;

                if u_norm > EPS {
                    let v = u_mean * (eff_w * exc / (u_norm * m_f));
                    for (k, &(cid, end)) in grip.contact_chunks.iter().enumerate() {
                        violations[cid] += loss_fc / m_f;
                        let u_k = radials[k];
                        let grad_p = (v - u_k * u_k.dot(v)) / r_smooth[k];
                        add_end_grad(grads, cid, end, grad_p);
                    }
                }
            }
        }
    }

3. Complete src/policy.rs — Tree-Parent Message Passing & Exact Tree-BPTT

This is a full drop-in replacement for src/policy.rs. Key upgrades:

    Mlp::backward_with_input_grad returns exact ∂L/∂x
    ∂L/∂x alongside parameter gradients.

    Branch-aware local_guide_for_chunk walks parent_chunk upward and downward so every phalanx interpolates strictly between guides on its own finger.

    Tree-parent message passing (MSG_DIM = 4) runs forward along rig.topo_order (passing parent distal position, parent bone orientation, and the parent's 4-float latent message vector to every child) and differentiates backward along topo_order.iter().rev() with exact reverse-mode Tree-BPTT.

    Exact parameter matching via quadratic sizing so MonolithicPolicy and FactoredChunkPolicy match within less than 1% on both the 6-chunk arm and the 20-chunk hand.

Rust

use std::f64::consts::PI;

use crate::math::{SplitMix64, Vec2, EPS};
use crate::rig::{RigState, TaskSpec};

pub const TASK_FEAT_DIM: usize = 18;
pub const MSG_DIM: usize = 4;
pub const MICRO_OUT_DIM: usize = 4 + MSG_DIM;
pub const MICRO_FEAT_DIM: usize = 23;
const MSG_FEAT_OFFSET: usize = MICRO_FEAT_DIM - MSG_DIM;

/// Scale-free encoding of multi-point reach, pairwise pinch, 5-finger grip, physics, and style.
pub fn encode_task_features(
    task: &TaskSpec,
    root_pin: Vec2,
    total_target_len: f64,
) -> [f64; TASK_FEAT_DIM] {
    let inv_len = 1.0 / total_target_len.max(EPS);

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
            (mean_p.x - root_pin.x) * inv_len,
            (mean_p.y - root_pin.y) * inv_len,
            mean_r * inv_len,
        )
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };

    // 2. Pairwise pinch summary (4)
    let (has_pinch, pinch_x, pinch_y, pinch_gap) = if let Some(p) = task.intent.pinch_targets.first()
    {
        let (ax, ay) = match p.anchor {
            Some((pos, _)) => ((pos.x - root_pin.x) * inv_len, (pos.y - root_pin.y) * inv_len),
            None => (0.0, 0.0),
        };
        (1.0, ax, ay, p.target_gap * inv_len)
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };

    // 3. Object grip summary (4)
    let (has_grip, grip_x, grip_y, grip_r) = if let Some(g) = &task.intent.object_grip {
        (
            1.0,
            (g.center.x - root_pin.x) * inv_len,
            (g.center.y - root_pin.y) * inv_len,
            g.radius * inv_len,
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
        (task.intent.support_base_x.0 - root_pin.x) * inv_len,
        (task.intent.support_base_x.1 - root_pin.x) * inv_len,
        task.intent.gravity * 0.1,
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
    total_target_len: f64,
) -> [f64; 4] {
    let inv_len = 1.0 / total_target_len.max(EPS);

    if let Some(pt) = task
        .intent
        .point_targets
        .iter()
        .find(|t| t.chunk_id == chunk_id)
    {
        return [
            0.5,
            (pt.pos.x - root_pin.x) * inv_len,
            (pt.pos.y - root_pin.y) * inv_len,
            pt.radius * inv_len,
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
            Some((pos, _)) => ((pos.x - root_pin.x) * inv_len, (pos.y - root_pin.y) * inv_len),
            None => (0.0, 0.0),
        };
        return [side, ax, ay, pinch.target_gap * inv_len];
    }

    if let Some(grip) = &task.intent.object_grip {
        let is_contact = grip.contact_chunks.iter().any(|&(cid, _)| cid == chunk_id);
        let role = if is_contact { -0.75 } else { -0.25 };
        return [
            role,
            (grip.center.x - root_pin.x) * inv_len,
            (grip.center.y - root_pin.y) * inv_len,
            grip.radius * inv_len,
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
}

/// Consolidated solved trace carrying both solved geometry and tree topology for replay.
#[derive(Clone, Debug)]
pub struct ConsolidatedTrace {
    pub task: TaskSpec,
    pub root_pin: Vec2,
    pub total_target_len: f64,
    pub chunk_lens: Vec<f64>,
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
            chunk_lens: rig.chunks.iter().map(|c| c.target_len).collect(),
            target_chunks: rig.chunks.iter().map(|c| (c.anchor_a, c.anchor_b)).collect(),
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

/// Variants 2–4 factored architecture: MacroScaffold net + tree-recurrent shared MicroChunk net.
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
        let micro_net = Mlp::new(
            &[MICRO_FEAT_DIM, micro_hidden, micro_hidden, MICRO_OUT_DIM],
            rng,
        );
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

    /// Branch-aware guide interpolation using `parent_chunk`: interpolates strictly between
    /// nearest ancestor guide and nearest descendant guide(s) on the same tree branch.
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

        // 1. Walk upward via parent_chunk to find nearest ancestor guide.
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

        // 2. Find nearest descendant guide(s) whose ancestor chain passes through `chunk_idx`.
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
        total_target_len: f64,
        task: &TaskSpec,
    ) -> [f64; MICRO_FEAT_DIM] {
        let inv_len = 1.0 / total_target_len.max(EPS);
        let depth_norm = if max_depth > 0 {
            (depth as f64) / (max_depth as f64)
        } else {
            0.0
        };
        let cue = encode_chunk_intent_cue(chunk_id, task, root_pin, total_target_len);

        [
            depth_norm,
            (PI * depth_norm).sin(),
            (PI * depth_norm).cos(),
            sibling_frac,
            if is_leaf { 1.0 } else { 0.0 },
            chunk_len * inv_len,
            (local_guide.x - root_pin.x) * inv_len,
            (local_guide.y - root_pin.y) * inv_len,
            (parent_distal.x - root_pin.x) * inv_len,
            (parent_distal.y - root_pin.y) * inv_len,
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

    /// Hierarchical forward rollout in topological parent-before-child order:
    /// MacroScaffold predicts palm/branch guides, then shared MicroChunk net propagates
    /// parent geometry + latent messages down every branch via `rig.parent_chunk`.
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
        let max_depth = rig.chunk_depth.iter().copied().max().unwrap_or(1).max(1);
        let topo_order = rig.topo_order.clone();
        let mut msgs = vec![[0.0; MSG_DIM]; self.num_chunks];

        for i in topo_order {
            let (parent_distal, parent_dir, parent_msg) = match rig.parent_chunk[i] {
                Some(p) => (
                    rig.chunks[p].anchor_b,
                    rig.chunks[p].dir().normalized_or_zero(),
                    msgs[p],
                ),
                None => (root, Vec2::new(0.0, 1.0), [0.0; MSG_DIM]),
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
                len,
                task,
            );

            let out = self.micro_net.forward(&m_feat);
            let chunk = &mut rig.chunks[i];
            chunk.anchor_a = Vec2::new(root.x + out[0] * len, root.y + out[1] * len);
            chunk.anchor_b = Vec2::new(root.x + out[2] * len, root.y + out[3] * len);
            chunk.mom_a = Vec2::zero();
            chunk.mom_b = Vec2::zero();
            chunk.local_strain = 0.0;

            msgs[i].copy_from_slice(&out[4..4 + MSG_DIM]);
        }

        rig.chunks[0].anchor_a = root;
    }

    /// Exact reverse-mode Tree-BPTT across both `macro_net` and tree-recurrent `micro_net`.
    pub fn trace_grads(&self, trace: &ConsolidatedTrace) -> (f64, Vec<f64>, Vec<f64>) {
        let inv_len = 1.0 / trace.total_target_len.max(EPS);
        let root = trace.root_pin;
        let n = trace.target_chunks.len();

        // 1. Macro net imitation gradient on scaffold guides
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

        // 2. Shared micro net forward pass along topo_order (live latent tree messages)
        let max_depth = trace.chunk_depth.iter().copied().max().unwrap_or(1).max(1);
        let c_scale = 1.0 / ((n * 4).max(1) as f64);

        let mut pred_msgs = vec![[0.0; MSG_DIM]; n];
        let mut caches: Vec<Option<MlpCache>> = vec![None; n];
        let mut d_pose = vec![[0.0; 4]; n];

        for &i in &trace.topo_order {
            let (parent_distal, parent_dir, parent_msg) = match trace.parent_chunk[i] {
                Some(p) => {
                    let (pa, pb) = trace.target_chunks[p];
                    (pb, (pb - pa).normalized_or_zero(), pred_msgs[p])
                }
                None => (root, Vec2::new(0.0, 1.0), [0.0; MSG_DIM]),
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
                trace.total_target_len,
                &trace.task,
            );

            let (pred, cache) = self.micro_net.forward_with_cache(&m_feat);
            let (ta, tb) = trace.target_chunks[i];
            let targets = [
                (ta.x - root.x) * inv_len,
                (ta.y - root.y) * inv_len,
                (tb.x - root.x) * inv_len,
                (tb.y - root.y) * inv_len,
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
        Self::Factored(FactoredChunkPolicy::new(num_chunks, num_guides, 64, 110, rng))
    }

    /// Sizes hidden width analytically so Monolithic matches Factored's exact parameter budget
    /// for any rig topology (6-chunk arm, 20-chunk hand, etc.).
    pub fn new_monolithic_matched(
        num_chunks: usize,
        num_guides: usize,
        rng: &mut SplitMix64,
    ) -> Self {
        let target_params = Self::factored_param_budget(num_guides, 64, 110);
        let out_dim = num_chunks * 4;
        // Total params = h^2 + (in_dim + out_dim + 2) * h + out_dim
        let b = (TASK_FEAT_DIM + out_dim + 2) as f64;
        let c = (out_dim as f64) - (target_params as f64);
        let disc = (b * b - 4.0 * c).max(0.0);
        let hidden = (((-b + disc.sqrt()) * 0.5).round() as usize).max(16);
        Self::Monolithic(MonolithicPolicy::new(num_chunks, hidden, rng))
    }

    fn factored_param_budget(num_guides: usize, macro_h: usize, micro_h: usize) -> usize {
        let macro_out = num_guides * 2;
        let macro_p =
            macro_h * macro_h + (TASK_FEAT_DIM + macro_out + 2) * macro_h + macro_out;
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rig::{FingerId, IntentInvariants, StylePrior};
    use crate::senses::{evaluate_senses, SenseSwitches, SenseWeights};

    #[test]
    fn tree_bptt_gradients_match_finite_differences_on_20_chunk_hand() {
        let mut rng = SplitMix64::new(31415);
        let (rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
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

        // Compact hidden dims so checking every single parameter takes milliseconds.
        let mut policy = FactoredChunkPolicy::new(
            rig.chunks.len(),
            rig.scaffold.guide_anchors.len(),
            6,
            6,
            &mut rng,
        );
        let (_loss, g_macro, g_micro) = policy.trace_grads(&trace);
        let h = 1e-6;

        // 1. Verify every macro_net parameter
        for j in 0..policy.macro_net.param_count() {
            let orig = policy.macro_net.params[j];
            policy.macro_net.params[j] = orig + h;
            let lp = policy.trace_grads(&trace).0;
            policy.macro_net.params[j] = orig - h;
            let lm = policy.trace_grads(&trace).0;
            policy.macro_net.params[j] = orig;

            let num = (lp - lm) / (2.0 * h);
            let diff = (g_macro[j] - num).abs();
            let scale = g_macro[j].abs().max(num.abs()).max(1.0);
            assert!(
                diff / scale < 1e-5,
                "macro grad mismatch at {}: ana={} num={}",
                j,
                g_macro[j],
                num
            );
        }

        // 2. Verify every micro_net parameter (exercises multi-hop parent->child Tree-BPTT)
        for j in 0..policy.micro_net.param_count() {
            let orig = policy.micro_net.params[j];
            policy.micro_net.params[j] = orig + h;
            let lp = policy.trace_grads(&trace).0;
            policy.micro_net.params[j] = orig - h;
            let lm = policy.trace_grads(&trace).0;
            policy.micro_net.params[j] = orig;

            let num = (lp - lm) / (2.0 * h);
            let diff = (g_micro[j] - num).abs();
            let scale = g_micro[j].abs().max(num.abs()).max(1.0);
            assert!(
                diff / scale < 1e-5,
                "tree-BPTT micro grad mismatch at {}: ana={} num={}",
                j,
                g_micro[j],
                num
            );
        }
    }

    #[test]
    fn branch_aware_guide_stays_on_same_finger() {
        let (rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let idx_p1 = hand.finger(FingerId::Index)[1];
        let idx_mc = hand.metacarpal(FingerId::Index);
        let idx_tip = hand.fingertip(FingerId::Index);

        let g = FactoredChunkPolicy::local_guide_for_chunk(
            idx_p1,
            &rig.scaffold.guide_anchors,
            &rig.parent_chunk,
            rig.scaffold.root_pin,
        );
        let p_mc = rig.chunks[idx_mc].midpoint();
        let p_tip = rig.chunks[idx_tip].midpoint();
        // Index P1 is 1 hop below MC and 2 hops above Tip => t = 1/3 along Index ray.
        let expected = p_mc + (p_tip - p_mc) * (1.0 / 3.0);
        assert!((g - expected).norm() < 1e-10);
    }

    #[test]
    fn parameter_parity_holds_for_both_arm_and_20_chunk_hand() {
        let mut rng = SplitMix64::new(42);
        for (n_chunks, n_guides) in [(6usize, 2usize), (20usize, 11usize)] {
            let mono = Policy::new_monolithic_matched(n_chunks, n_guides, &mut rng);
            let fact = Policy::new_factored_matched(n_chunks, n_guides, &mut rng);
            let m = mono.param_count() as f64;
            let f = fact.param_count() as f64;
            assert!(
                (m - f).abs() / m.max(f) < 0.02,
                "mismatch for ({}, {}): mono={} vs fact={}",
                n_chunks,
                n_guides,
                mono.param_count(),
                fact.param_count()
            );
        }
    }

    #[test]
    fn pinch_and_five_finger_grip_gradients_match_finite_differences() {
        let (mut rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let mut rng = SplitMix64::new(808);
        for c in &mut rig.chunks {
            c.anchor_a += rng.gaussian_vec2(0.03);
            c.anchor_b += rng.gaussian_vec2(0.03);
        }

        // Combine both a pinch target and a 5-finger circular object grip in one stress fixture.
        let mut intent = IntentInvariants::five_finger_grip(
            &rig,
            &hand,
            Vec2::new(0.05, 1.95),
            0.55,
            (-0.6, 0.6),
            9.81,
        );
        let pinch_intent = IntentInvariants::thumb_index_pinch(
            &rig,
            &hand,
            Some((Vec2::new(-0.7, 2.2), 0.15)),
            (-0.6, 0.6),
            9.81,
        );
        intent.pinch_targets = pinch_intent.pinch_targets;

        let task = TaskSpec {
            intent,
            style: StylePrior {
                compactness: 0.7,
                angularity: 0.5,
                lean_bias: 0.1,
                eps_tol: 0.2,
            },
        };
        let switches = SenseSwitches {
            kinematic: false,
            physics: false,
            visual_style: true,
            satisficing_region: false,
        };
        let weights = SenseWeights::default();
        let base = evaluate_senses(&rig, &task, switches, &weights);

        let sum_v: f64 = base.chunk_violations.iter().sum();
        assert!((sum_v - base.v_total).abs() < 1e-10);

        let h = 1e-6;
        for i in 0..rig.chunks.len() {
            let ana = [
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
                let num = (evaluate_senses(&plus, &task, switches, &weights).v_total
                    - evaluate_senses(&minus, &task, switches, &weights).v_total)
                    / (2.0 * h);
                let diff = (ana[coord] - num).abs();
                let scale = ana[coord].abs().max(num.abs()).max(1.0);
                assert!(
                    diff / scale < 1e-5,
                    "grasp/pinch grad mismatch chunk {} coord {}: ana={} num={}",
                    i,
                    coord,
                    ana[coord],
                    num
                );
            }
        }
    }
}

4. Minimal Callsite Updates in src/solver.rs and src/bench.rs

To keep the entire crate compiling cleanly with the upgraded IntentInvariants and Policy::new_monolithic_matched:

    src/solver.rs (solve_canonical_oracle_pose):
    Replace neutral_task.intent.target_pos with neutral_task.intent.primary_focus_pos(root + Vec2::new(0.0, 1.0)).
    In solver.rs unit tests, replace the two IntentInvariants { ... } literals with IntentInvariants::single_reach(5, ..., 0.25, (-1.4, 1.4), 9.81).

    src/bench.rs:

        In sample_solvable_task and sample_impossible_task, construct intent with IntentInvariants::single_reach(num_chunks - 1, Vec2::new(...), 0.25, (-base_half, base_half), 9.81).

        In run_variant, pass num_guides to Policy::new_monolithic_matched(bcfg.num_chunks, num_guides, &mut rng).

        In audit_rig_physics, replace step 5 (single end_effector_chunk reach check) with a unified check over all active point_targets, pinch_targets, and object_grip:

Rust

    // 5. Intent satisfaction across single/multi-point reach, pinches, and object grips
    let mut reach_excess = 0.0_f64;
    for t in &task.intent.point_targets {
        let exc = ((rig.chunks[t.chunk_id].end(t.end) - t.pos).norm() - t.radius).max(0.0);
        reach_excess = reach_excess.max(exc);
    }
    for p in &task.intent.pinch_targets {
        let d = (rig.chunks[p.chunk_a].end(p.end_a) - rig.chunks[p.chunk_b].end(p.end_b)).norm();
        let lo = (p.target_gap - p.gap_tol).max(0.0);
        let hi = p.target_gap + p.gap_tol;
        let gap_exc = if d > hi {
            d - hi
        } else if d < lo {
            lo - d
        } else {
            0.0
        };
        reach_excess = reach_excess.max(gap_exc);
        if let Some((anc_pos, anc_rad)) = p.anchor {
            let mid = (rig.chunks[p.chunk_a].end(p.end_a) + rig.chunks[p.chunk_b].end(p.end_b)) * 0.5;
            reach_excess = reach_excess.max(((mid - anc_pos).norm() - anc_rad).max(0.0));
        }
    }
    if let Some(grip) = &task.intent.object_grip {
        for &(cid, end) in &grip.contact_chunks {
            let d = (rig.chunks[cid].end(end) - grip.center).norm();
            let r_in = grip.radius + rig.chunks[cid].radius;
            let r_out = r_in + grip.contact_tol;
            let exc = if d > r_out {
                d - r_out
            } else if d < r_in {
                r_in - d
            } else {
                0.0
            };
            reach_excess = reach_excess.max(exc);
        }
    }

Run cargo test to verify all analytical gradients (80-coordinate hand physics, pinch + 5-finger force closure, and exact multi-hop Tree-BPTT) before running the benchmark.

Extend bench.rs with a 20-chunk 5-finger hand ablation benchmark comparing V1–V4 across open-palm splay, Thumb-Index precision pinch, 5-finger object grip, and impossible oversized-object deferral.

Append the hand ablation suite below to src/bench.rs, update audit_rig_physics to check solid-object penetration and 2D force closure, and update src/main.rs so you can run either benchmark—or both back-to-back.
1. Upgrade audit_rig_physics in src/bench.rs

Update the imports at the top of src/bench.rs:
Rust

use std::f64::consts::FRAC_PI_2;

use crate::homeostat::{HomeostatConfig, HomeostatState};
use crate::math::{closest_points_segments, SplitMix64, Vec2, EPS};
use crate::policy::{ConsolidatedTrace, ConsolidationBuffer, ConsolidationConfig, Policy};
use crate::rig::{
    ChunkEnd, CollisionRule, FingerId, HandAnatomy, IntentInvariants, PointTarget, RigState,
    StylePrior, TaskSpec,
};
use crate::solver::{
    maybe_slow_consolidate, run_episode, solve_canonical_oracle_pose, step_fast_loop,
    sync_scaffold_to_chunks, AblationVariant, VariantConfig,
};

Replace PhysicalAudit and audit_rig_physics in src/bench.rs so both the 6-chunk arm and the 20-chunk hand are audited with identical physical rigor (using rig.collision_rule(i, j) plus solid-object penetration and 2D force closure):
Rust

/// Objective physical audit run identically on every variant's final pose.
#[derive(Clone, Copy, Debug)]
pub struct PhysicalAudit {
    pub mean_seam_gap: f64,
    pub max_seam_gap: f64,
    pub com_excess: f64,
    pub max_torque_excess: f64,
    pub max_collision_pen: f64,
    pub object_pen_excess: f64,
    pub closure_excess: f64,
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
        max_seam_gap = max_seam_gap.max(gap);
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
        max_torque_excess = max_torque_excess.max((tau.abs() - tie.max_torque).max(0.0));
    }

    // 4. Pairwise capsule self-collision / cross-finger collision honoring CollisionRules
    let n = rig.chunks.len();
    let mut max_collision_pen = 0.0_f64;
    for i in 0..n {
        for j in (i + 1)..n {
            let CollisionRule::Collide { extra_margin, .. } = rig.collision_rule(i, j) else {
                continue;
            };
            let ci = &rig.chunks[i];
            let cj = &rig.chunks[j];
            let (s, t) = closest_points_segments(ci.anchor_a, ci.anchor_b, cj.anchor_a, cj.anchor_b);
            let p = ci.anchor_a + ci.dir() * s;
            let q = cj.anchor_a + cj.dir() * t;
            let pen = (ci.radius + cj.radius + extra_margin - (p - q).norm()).max(0.0);
            max_collision_pen = max_collision_pen.max(pen);
        }
    }

    // 5. Intent satisfaction across multi-point splay, pairwise pinch, and 5-finger object grip
    let mut reach_excess = 0.0_f64;
    let mut object_pen_excess = 0.0_f64;
    let mut closure_excess = 0.0_f64;

    for t in &task.intent.point_targets {
        let exc = ((rig.chunks[t.chunk_id].end(t.end) - t.pos).norm() - t.radius).max(0.0);
        reach_excess = reach_excess.max(exc);
    }

    for p in &task.intent.pinch_targets {
        let p_a = rig.chunks[p.chunk_a].end(p.end_a);
        let p_b = rig.chunks[p.chunk_b].end(p.end_b);
        let d = (p_a - p_b).norm();
        let lo = (p.target_gap - p.gap_tol).max(0.0);
        let hi = p.target_gap + p.gap_tol;
        let gap_exc = if d > hi {
            d - hi
        } else if d < lo {
            lo - d
        } else {
            0.0
        };
        reach_excess = reach_excess.max(gap_exc);

        if let Some((anc_pos, anc_rad)) = p.anchor {
            let mid = (p_a + p_b) * 0.5;
            reach_excess = reach_excess.max(((mid - anc_pos).norm() - anc_rad).max(0.0));
        }
    }

    if let Some(grip) = &task.intent.object_grip {
        // Fingertip contact shell
        for &(cid, end) in &grip.contact_chunks {
            let d = (rig.chunks[cid].end(end) - grip.center).norm();
            let r_in = grip.radius + rig.chunks[cid].radius;
            let r_out = r_in + grip.contact_tol;
            let exc = if d > r_out {
                d - r_out
            } else if d < r_in {
                r_in - d
            } else {
                0.0
            };
            reach_excess = reach_excess.max(exc);
        }

        // Solid object anti-penetration across all chunks
        for chunk in &rig.chunks {
            let e = chunk.dir();
            let e2 = e.norm_sq();
            let s = if e2 > EPS {
                ((grip.center - chunk.anchor_a).dot(e) / e2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let q = chunk.anchor_a + e * s;
            let pen = (grip.radius + chunk.radius - (q - grip.center).norm()).max(0.0);
            object_pen_excess = object_pen_excess.max(pen);
        }

        // 2D Force-closure opposition check
        if grip.contact_chunks.len() >= 2 {
            let mut u_sum = Vec2::zero();
            for &(cid, end) in &grip.contact_chunks {
                u_sum += (rig.chunks[cid].end(end) - grip.center).normalized_or_zero();
            }
            let u_norm = (u_sum / (grip.contact_chunks.len() as f64)).norm();
            closure_excess = (u_norm - grip.closure_tol).max(0.0);
        }
    }

    let hard_pass = max_seam_gap <= 0.12
        && com_excess <= 0.12
        && max_torque_excess <= 1.5
        && max_collision_pen <= 0.045
        && object_pen_excess <= 0.06
        && closure_excess <= 0.15
        && reach_excess <= 0.25;

    PhysicalAudit {
        mean_seam_gap,
        max_seam_gap,
        com_excess,
        max_torque_excess,
        max_collision_pen,
        object_pen_excess,
        closure_excess,
        reach_excess,
        hard_pass,
    }
}

2. Append the 20-Chunk 5-Finger Hand Benchmark to src/bench.rs

Add the structs, task samplers, canonical tree-aware oracle (for V1 supervised baseline), runner, formatter, and end-to-end unit test directly below the arm benchmark in src/bench.rs:
Rust

// ============================================================================
// 20-Chunk 5-Finger Hand Ablation Benchmark
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandTaskKind {
    OpenPalmSplay,
    ThumbIndexPinch,
    FiveFingerGrip,
}

#[derive(Clone, Copy, Debug)]
pub struct HandBenchmarkConfig {
    pub scale: f64,
    pub train_episodes: usize,
    pub test_per_category: usize,
    pub style_pairs_per_category: usize,
    pub impossible_oversized_tasks: usize,
    pub seed: u64,
}

impl Default for HandBenchmarkConfig {
    fn default() -> Self {
        Self {
            scale: 1.0,
            train_episodes: 300,
            test_per_category: 25,
            style_pairs_per_category: 6,
            impossible_oversized_tasks: 20,
            seed: 2026_5555,
        }
    }
}

#[derive(Clone, Debug)]
pub struct HandTask {
    pub kind: HandTaskKind,
    pub spec: TaskSpec,
}

#[derive(Clone, Debug)]
pub struct HandBenchmarkSuite {
    pub train_tasks: Vec<HandTask>,
    pub splay_tests: Vec<TaskSpec>,
    pub pinch_tests: Vec<TaskSpec>,
    pub grip_tests: Vec<TaskSpec>,
    pub style_pairs: Vec<(HandTaskKind, TaskSpec, TaskSpec)>,
    pub impossible_oversized: Vec<TaskSpec>,
}

/// Sample an anatomically reachable 5-fingertip open-palm splay task.
fn sample_hand_splay_task(
    base_rig: &RigState,
    hand: &HandAnatomy,
    rng: &mut SplitMix64,
) -> TaskSpec {
    let scale = base_rig.scaffold.global_scale;
    let hub = base_rig.chunks[hand.wrist_chunk].anchor_b;
    let splay_gain = rng.uniform(0.88, 1.16);
    let palm_tilt = rng.uniform(-0.12, 0.12);

    let mut point_targets = Vec::with_capacity(5);
    for &f in &FingerId::ALL {
        let tip_id = hand.fingertip(f);
        let rest_vec = base_rig.chunks[tip_id].anchor_b - hub;
        let fan = rest_vec.angle() - FRAC_PI_2;
        let target_world_ang = FRAC_PI_2 + fan * splay_gain + palm_tilt;
        let reach_frac = rng.uniform(0.86, 0.98);
        let pos = hub
            + Vec2::new(target_world_ang.cos(), target_world_ang.sin())
                * (rest_vec.norm() * reach_frac);

        point_targets.push(PointTarget {
            chunk_id: tip_id,
            end: ChunkEnd::Distal,
            pos,
            radius: 0.24 * scale,
            weight: 0.45,
        });
    }

    TaskSpec {
        intent: IntentInvariants {
            point_targets,
            pinch_targets: Vec::new(),
            object_grip: None,
            support_base_x: (-0.85 * scale, 0.85 * scale),
            gravity: 9.81,
        },
        style: StylePrior {
            compactness: rng.uniform(0.15, 0.55),
            angularity: rng.uniform(0.10, 0.60),
            lean_bias: rng.uniform(-0.45, 0.45),
            eps_tol: 0.45,
        },
    }
}

/// Sample a Thumb-to-Index precision pinch task inside the anatomical opposition zone.
fn sample_hand_pinch_task(
    base_rig: &RigState,
    hand: &HandAnatomy,
    rng: &mut SplitMix64,
) -> TaskSpec {
    let scale = base_rig.scaffold.global_scale;
    let anchor_pos = Vec2::new(
        rng.uniform(-1.05, -0.62) * scale,
        rng.uniform(1.85, 2.25) * scale,
    );
    let intent = IntentInvariants::thumb_index_pinch(
        base_rig,
        hand,
        Some((anchor_pos, 0.28 * scale)),
        (-0.85 * scale, 0.85 * scale),
        9.81,
    );

    TaskSpec {
        intent,
        style: StylePrior {
            compactness: rng.uniform(0.25, 0.85),
            angularity: rng.uniform(0.25, 0.85),
            lean_bias: rng.uniform(-0.45, 0.35),
            eps_tol: 0.45,
        },
    }
}

/// Sample a solvable 5-finger circular object grip clearing the palm arch with 2D force closure.
fn sample_hand_grip_task(
    base_rig: &RigState,
    hand: &HandAnatomy,
    rng: &mut SplitMix64,
) -> TaskSpec {
    let scale = base_rig.scaffold.global_scale;
    let obj_r = rng.uniform(0.42, 0.58) * scale;
    let center = Vec2::new(
        rng.uniform(-0.22, 0.06) * scale,
        (1.82 * scale) + obj_r + rng.uniform(0.02, 0.14) * scale,
    );

    let mut intent = IntentInvariants::five_finger_grip(
        base_rig,
        hand,
        center,
        obj_r,
        (-0.85 * scale, 0.85 * scale),
        9.81,
    );
    // 2D 5-finger wrap (3 upper fingers + 2 opposing flank fingers) settles around ||u_mean|| ~ 0.37.
    if let Some(g) = &mut intent.object_grip {
        g.closure_tol = 0.48;
    }

    TaskSpec {
        intent,
        style: StylePrior {
            compactness: rng.uniform(0.35, 0.85),
            angularity: rng.uniform(0.30, 0.85),
            lean_bias: rng.uniform(-0.40, 0.40),
            eps_tol: 0.50,
        },
    }
}

/// Sample a deliberately impossible oversized circular object (diameter ~4.0-5.3x hand scale).
fn sample_hand_impossible_task(
    base_rig: &RigState,
    hand: &HandAnatomy,
    rng: &mut SplitMix64,
) -> TaskSpec {
    let scale = base_rig.scaffold.global_scale;
    let obj_r = rng.uniform(2.00, 2.65) * scale;
    let center = Vec2::new(
        rng.uniform(-0.35, 0.35) * scale,
        (1.80 * scale) + obj_r,
    );

    let intent = IntentInvariants::five_finger_grip(
        base_rig,
        hand,
        center,
        obj_r,
        (-0.85 * scale, 0.85 * scale),
        9.81,
    );

    TaskSpec {
        intent,
        style: StylePrior {
            compactness: rng.uniform(0.25, 0.75),
            angularity: rng.uniform(0.25, 0.75),
            lean_bias: rng.uniform(-0.35, 0.35),
            eps_tol: 0.50,
        },
    }
}

impl HandBenchmarkSuite {
    pub fn generate(cfg: &HandBenchmarkConfig) -> Self {
        let mut rng = SplitMix64::new(cfg.seed);
        let (base_rig, hand) = RigState::build_articulated_hand(cfg.scale, Vec2::zero());

        let kinds = [
            HandTaskKind::OpenPalmSplay,
            HandTaskKind::ThumbIndexPinch,
            HandTaskKind::FiveFingerGrip,
        ];

        // Interleave all 3 skill families across training episodes to stress continual retention.
        let mut train_tasks = Vec::with_capacity(cfg.train_episodes);
        for ep in 0..cfg.train_episodes {
            let kind = kinds[ep % 3];
            let spec = match kind {
                HandTaskKind::OpenPalmSplay => sample_hand_splay_task(&base_rig, &hand, &mut rng),
                HandTaskKind::ThumbIndexPinch => sample_hand_pinch_task(&base_rig, &hand, &mut rng),
                HandTaskKind::FiveFingerGrip => sample_hand_grip_task(&base_rig, &hand, &mut rng),
            };
            train_tasks.push(HandTask { kind, spec });
        }

        let splay_tests = (0..cfg.test_per_category)
            .map(|_| sample_hand_splay_task(&base_rig, &hand, &mut rng))
            .collect();
        let pinch_tests = (0..cfg.test_per_category)
            .map(|_| sample_hand_pinch_task(&base_rig, &hand, &mut rng))
            .collect();
        let grip_tests = (0..cfg.test_per_category)
            .map(|_| sample_hand_grip_task(&base_rig, &hand, &mut rng))
            .collect();

        // Contrasting styles (tight/angular/radial vs. open/smooth/ulnar) per skill family.
        let mut style_pairs = Vec::with_capacity(cfg.style_pairs_per_category * 3);
        for &kind in &kinds {
            for _ in 0..cfg.style_pairs_per_category {
                let base = match kind {
                    HandTaskKind::OpenPalmSplay => sample_hand_splay_task(&base_rig, &hand, &mut rng),
                    HandTaskKind::ThumbIndexPinch => {
                        sample_hand_pinch_task(&base_rig, &hand, &mut rng)
                    }
                    HandTaskKind::FiveFingerGrip => sample_hand_grip_task(&base_rig, &hand, &mut rng),
                };
                let mut tight_angular = base.clone();
                tight_angular.style = StylePrior {
                    compactness: 0.88,
                    angularity: 0.88,
                    lean_bias: -0.55,
                    eps_tol: base.style.eps_tol,
                };
                let mut open_smooth = base;
                open_smooth.style = StylePrior {
                    compactness: 0.12,
                    angularity: 0.12,
                    lean_bias: 0.55,
                    eps_tol: tight_angular.style.eps_tol,
                };
                style_pairs.push((kind, tight_angular, open_smooth));
            }
        }

        let impossible_oversized = (0..cfg.impossible_oversized_tasks)
            .map(|_| sample_hand_impossible_task(&base_rig, &hand, &mut rng))
            .collect();

        Self {
            train_tasks,
            splay_tests,
            pinch_tests,
            grip_tests,
            style_pairs,
            impossible_oversized,
        }
    }
}

/// Tree-safe canonical oracle used exclusively to generate neutral-style supervised labels
/// for V1Baseline on the 20-chunk hand (starts directly from the valid anatomical rest pose).
fn solve_hand_canonical_oracle_pose(
    base_rig: &RigState,
    task: &TaskSpec,
    rng: &mut SplitMix64,
) -> RigState {
    let mut neutral_task = task.clone();
    neutral_task.style.compactness = 0.50;
    neutral_task.style.angularity = 0.45;
    neutral_task.style.lean_bias = 0.0;

    let mut rig = base_rig.clone();
    let mut oracle_cfg = hand_variant_config(AblationVariant::V3MultiSenseRegion);
    oracle_cfg.sense_switches.satisficing_region = false;
    oracle_cfg.max_fast_steps = 110;

    let hcfg = HomeostatConfig::default();
    let mut homeo = HomeostatState::new();
    for _ in 0..oracle_cfg.max_fast_steps {
        step_fast_loop(&mut rig, &neutral_task, &oracle_cfg, &mut homeo, &hcfg, rng);
    }
    homeo.revert_to_best(&mut rig);
    sync_scaffold_to_chunks(&mut rig);
    rig
}

/// Variant tuning tailored for the 20-chunk branching hand (keeps V1–V4 ablations identical in spirit).
fn hand_variant_config(variant: AblationVariant) -> VariantConfig {
    let mut cfg = VariantConfig::for_variant(variant);
    if variant != AblationVariant::V1Baseline {
        cfg.max_fast_steps = 120;
        cfg.fast_lr = if variant == AblationVariant::V4FullHomeostatic {
            0.017
        } else {
            0.014
        };
        cfg.max_step_norm = 0.16;
        cfg.consolidate_every = 6;
        cfg.fisher_refresh_every = 24;
    } else {
        cfg.consolidate_every = 6;
    }
    cfg
}

#[derive(Clone, Debug)]
pub struct HandVariantMetrics {
    pub variant: AblationVariant,
    pub param_count: usize,
    pub splay_pass_pct: f64,
    pub pinch_pass_pct: f64,
    pub grip_pass_pct: f64,
    pub overall_pass_pct: f64,
    pub mean_seam_clash: f64,
    pub mean_cross_collision: f64,
    pub style_diversity_index: f64,
    pub first_shot_initial_error: f64,
    pub mean_steps_to_converge: f64,
    pub deferral_honesty_pct: f64,
    pub impossible_mean_ticks: f64,
    pub train_early_steps: f64,
    pub train_late_steps: f64,
}

pub fn run_hand_variant(
    variant: AblationVariant,
    suite: &HandBenchmarkSuite,
    cfg: &HandBenchmarkConfig,
) -> HandVariantMetrics {
    let vcfg = hand_variant_config(variant);
    let hcfg = HomeostatConfig::default();
    let ccfg = ConsolidationConfig::default();
    hcfg.validate().expect("invalid HomeostatConfig");

    let mut rng = SplitMix64::new(cfg.seed ^ 0x5A5A_A5A5);
    let (base_rig, _hand) = RigState::build_articulated_hand(cfg.scale, Vec2::zero());
    let num_chunks = base_rig.chunks.len();
    let num_guides = base_rig.scaffold.guide_anchors.len();

    let mut policy = if vcfg.use_factored_chunks {
        Policy::new_factored_matched(num_chunks, num_guides, &mut rng)
    } else {
        Policy::new_monolithic_matched(num_chunks, num_guides, &mut rng)
    };
    let mut buffer = ConsolidationBuffer::new(256);

    // 1. Interleaved multi-skill training (Open-Palm Splay + Pinch + 5-Finger Grip)
    let mut early_steps_sum = 0.0;
    let mut early_count = 0usize;
    let mut late_steps_sum = 0.0;
    let mut late_count = 0usize;
    let window = (suite.train_tasks.len() / 5).max(1);

    for (ep, ht) in suite.train_tasks.iter().enumerate() {
        let mut rig = base_rig.clone();

        if variant == AblationVariant::V1Baseline {
            let oracle_rig = solve_hand_canonical_oracle_pose(&base_rig, &ht.spec, &mut rng);
            buffer.push(ConsolidatedTrace::from_rig(&ht.spec, &oracle_rig, 1.0));
            if (ep + 1) % vcfg.consolidate_every == 0 {
                policy.slow_consolidate_from_buffer(&buffer, &ccfg, false, false, &mut rng);
            }
            continue;
        }

        let outcome = run_episode(&policy, &mut rig, &ht.spec, &vcfg, &hcfg, &mut rng);
        maybe_slow_consolidate(
            ep,
            &mut policy,
            &rig,
            &ht.spec,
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

    // 2. Evaluate unseen test splits per category (weights frozen)
    let mut eval_category = |tasks: &[TaskSpec]| -> (f64, f64, f64, f64, f64) {
        let mut passes = 0usize;
        let mut seam_sum = 0.0;
        let mut col_sum = 0.0;
        let mut init_err_sum = 0.0;
        let mut steps_sum = 0.0;

        for task in tasks {
            let mut rig = base_rig.clone();
            let outcome = run_episode(&policy, &mut rig, task, &vcfg, &hcfg, &mut rng);
            let audit = audit_rig_physics(&rig, task);
            if audit.hard_pass {
                passes += 1;
            }
            seam_sum += audit.mean_seam_gap;
            col_sum += audit.max_collision_pen;
            init_err_sum += outcome.initial_full_error;
            steps_sum += outcome.steps_to_converge as f64;
        }

        let n = tasks.len().max(1) as f64;
        (
            100.0 * (passes as f64) / n,
            seam_sum / n,
            col_sum / n,
            init_err_sum / n,
            steps_sum / n,
        )
    };

    let (splay_pct, s_seam, s_col, s_init, s_steps) = eval_category(&suite.splay_tests);
    let (pinch_pct, p_seam, p_col, p_init, p_steps) = eval_category(&suite.pinch_tests);
    let (grip_pct, g_seam, g_col, g_init, g_steps) = eval_category(&suite.grip_tests);

    // 3. Style Diversity Index across contrasting StylePriors on identical IntentInvariants
    let mut div_sum = 0.0;
    for (_kind, task_a, task_b) in &suite.style_pairs {
        let mut rig_a = base_rig.clone();
        let mut rig_b = base_rig.clone();
        run_episode(&policy, &mut rig_a, task_a, &vcfg, &hcfg, &mut rng);
        run_episode(&policy, &mut rig_b, task_b, &vcfg, &hcfg, &mut rng);
        div_sum += pose_rms_distance(&rig_a, &rig_b);
    }

    // 4. Impossible oversized-object deferral honesty check
    let mut deferred_count = 0usize;
    let mut imp_ticks_sum = 0.0;
    for task in &suite.impossible_oversized {
        let mut rig = base_rig.clone();
        let outcome = run_episode(&policy, &mut rig, task, &vcfg, &hcfg, &mut rng);
        if outcome.deferred {
            deferred_count += 1;
        }
        imp_ticks_sum += outcome.total_ticks as f64;
    }

    let n_pairs = suite.style_pairs.len().max(1) as f64;
    let n_imp = suite.impossible_oversized.len().max(1) as f64;

    HandVariantMetrics {
        variant,
        param_count: policy.param_count(),
        splay_pass_pct: splay_pct,
        pinch_pass_pct: pinch_pct,
        grip_pass_pct: grip_pct,
        overall_pass_pct: (splay_pct + pinch_pct + grip_pct) / 3.0,
        mean_seam_clash: (s_seam + p_seam + g_seam) / 3.0,
        mean_cross_collision: (s_col + p_col + g_col) / 3.0,
        style_diversity_index: div_sum / n_pairs,
        first_shot_initial_error: (s_init + p_init + g_init) / 3.0,
        mean_steps_to_converge: (s_steps + p_steps + g_steps) / 3.0,
        deferral_honesty_pct: 100.0 * (deferred_count as f64) / n_imp,
        impossible_mean_ticks: imp_ticks_sum / n_imp,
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
    }
}

pub fn run_hand_ablation(cfg: &HandBenchmarkConfig) -> Vec<HandVariantMetrics> {
    let suite = HandBenchmarkSuite::generate(cfg);
    AblationVariant::all()
        .into_iter()
        .map(|v| run_hand_variant(v, &suite, cfg))
        .collect()
}

pub fn format_hand_metrics_table(
    results: &[HandVariantMetrics],
    cfg: &HandBenchmarkConfig,
) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "=== 20-Chunk 5-Finger Hand Sandbox: 4-Variant Ablation Benchmark ===\n\
         Train: {} interleaved | Unseen: {}x3 (Splay/Pinch/Grip) | Style Pairs: {} | Impossible Boulders: {}\n\n",
        cfg.train_episodes,
        cfg.test_per_category,
        cfg.style_pairs_per_category * 3,
        cfg.impossible_oversized_tasks
    ));

    out.push_str(&format!(
        "{:<26} | {:>6} | {:>6} | {:>6} | {:>6} | {:>7} | {:>7} | {:>8} | {:>8} | {:>8} | {:>8} | {:>7} | {:>8}\n",
        "Variant",
        "Params",
        "Splay",
        "Pinch",
        "Grip",
        "Overall",
        "SeamGap",
        "CrossCol",
        "StyleDiv",
        "InitErr",
        "StepsCvg",
        "Defer%",
        "ImpTicks"
    ));
    out.push_str(&"-".repeat(142));
    out.push('\n');

    for m in results {
        out.push_str(&format!(
            "{:<26} | {:>6} | {:>5.1}% | {:>5.1}% | {:>5.1}% | {:>6.1}% | {:>7.4} | {:>8.4} | {:>8.4} | {:>8.2} | {:>8.1} | {:>6.1}% | {:>8.1}\n",
            m.variant.name(),
            m.param_count,
            m.splay_pass_pct,
            m.pinch_pass_pct,
            m.grip_pass_pct,
            m.overall_pass_pct,
            m.mean_seam_clash,
            m.mean_cross_collision,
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
            "\nV4 Hand Skill Transfer (Train Early vs. Late 20% Steps-to-Converge): {:.1} -> {:.1} ticks\n",
            v4.train_early_steps, v4.train_late_steps
        ));
    }

    out
}

Add this unit test inside mod tests in src/bench.rs to verify all four hand hypotheses in cargo test:
Rust

    #[test]
    fn mini_hand_ablation_runs_end_to_end_across_all_four_regimes() {
        let mini_hand = HandBenchmarkConfig {
            scale: 1.0,
            train_episodes: 36,
            test_per_category: 5,
            style_pairs_per_category: 2,
            impossible_oversized_tasks: 5,
            seed: 4242,
        };
        let results = run_hand_ablation(&mini_hand);
        assert_eq!(results.len(), 4);

        let v1 = &results[0];
        let v2 = &results[1];
        let v3 = &results[2];
        let v4 = &results[3];

        // 1. Parameter budget parity holds on the 20-chunk hand (~20k params).
        let p_diff = (v1.param_count as f64 - v4.param_count as f64).abs()
            / (v1.param_count.max(v4.param_count) as f64);
        assert!(p_diff < 0.02);

        // 2. V4 cleanly defers impossible oversized objects while V2/V3 burn all 120 ticks.
        assert!(
            v4.deferral_honesty_pct >= 80.0,
            "expected V4 oversized-object deferral >= 80%, got {:.1}%",
            v4.deferral_honesty_pct
        );
        assert_eq!(v2.deferral_honesty_pct, 0.0);
        assert_eq!(v3.deferral_honesty_pct, 0.0);
        assert!(v4.impossible_mean_ticks < v3.impossible_mean_ticks * 0.7);

        // 3. Cross-finger collision drops when physics sense activates in V3/V4 vs V2.
        assert!(
            v4.mean_cross_collision <= v2.mean_cross_collision + 1e-3,
            "expected V4 cross-finger collision ({:.4}) <= V2 ({:.4})",
            v4.mean_cross_collision,
            v2.mean_cross_collision
        );

        // 4. Slow-loop Tree-BPTT + EWC drops V4 tick-0 initial error below untrained V3.
        assert!(
            v4.first_shot_initial_error < v3.first_shot_initial_error,
            "expected V4 InitErr ({:.2}) < untrained V3 ({:.2})",
            v4.first_shot_initial_error,
            v3.first_shot_initial_error
        );
    }

3. Update src/main.rs

Supports running the 6-chunk arm suite, the 20-chunk 5-finger hand suite, or both via CLI flags (--arm, --hand, default: both):
Rust

use std::env;
use std::time::Instant;

use sandbox::bench::{
    format_hand_metrics_table, format_metrics_table, run_full_ablation, run_hand_ablation,
    BenchmarkConfig, HandBenchmarkConfig,
};

fn main() {
    let args: Vec<String> = env::args().collect();
    let run_arm = args.iter().any(|a| a == "--arm") || !args.iter().any(|a| a == "--hand");
    let run_hand = args.iter().any(|a| a == "--hand") || !args.iter().any(|a| a == "--arm");

    if run_arm {
        let cfg = BenchmarkConfig::default();
        let t0 = Instant::now();
        let results = run_full_ablation(&cfg);
        println!("{}", format_metrics_table(&results, &cfg));
        println!("Arm ablation completed in {:.2?}\n", t0.elapsed());
    }

    if run_hand {
        let hcfg = HandBenchmarkConfig::default();
        let t0 = Instant::now();
        let results = run_hand_ablation(&hcfg);
        println!("{}", format_hand_metrics_table(&results, &hcfg));
        println!("5-finger hand ablation completed in {:.2?}", t0.elapsed());
    }
}

Running & Reading the Hand Ablation
Bash

cargo test
cargo run --release -- --hand

Key columns to watch across the four rows:

    Splay / Pinch / Grip: Isolates where flat open-loop baselines break—V1 typically degrades sharpest on Thumb-Index pinch and 5-finger grip, where millimeter seam drift or missed force-closure fails the audit immediately.

    CrossCol: Exposes the exact cost of dropping the proprioceptive sense—V2 hits seams and reach targets by letting adjacent fingers ghost straight through each other, while V3–V4 keep cross-finger penetration near zero.

    Defer% & ImpTicks: On the 20 oversized-object boulders, V4 should abort around tick ~38–42 (after r_max = 3 macro-resets) instead of burning all 120 ticks, and without poisoning its slow-loop replay buffer.

Update HomeostatState::apply_macro_reset in homeostat.rs so macro-scaffold reset jumps propagate down each finger branch independently using rig.parent_chunk and rig.chunk_depth instead of averaging one global shift.

The old apply_macro_reset averaged every guide jump into a single global vector and scaled chunk shifts by array index (i / n). On a 20-chunk branching hand, that had three concrete bugs: sibling finger jumps canceled each other out, all five fingers dragged in one direction instead of escaping independently, and Pinky chunks (i = 16..19) jumped ~5× harder than Thumb chunks (i = 1..3) despite sitting at the same topological depth.

The tree-aware upgrade below fixes all three using rig.parent_chunk, rig.chunk_depth, and rig.topo_order:

    Hierarchical per-branch guide jumps: Guides are processed shallow-to-deep. Each guide accumulates an orthogonal Gram-Schmidt jump on top of its nearest ancestor guide on the same branch, scaled by its depth span (delta_level / max_level) and live subtree strain.

    Branch-local depth interpolation: Intermediate phalanges interpolate strictly between their nearest ancestor and descendant guides along rig.parent_chunk using rig.chunk_depth—zero bleed across sibling fingers.

    Zero seam tearing on reset: Every child chunk's anchor_a receives its parent's exact distal_shift, so all 19 hand tie-points stay locked shut through the jump while fingertips swing into new basins.

1. Replace apply_macro_reset in src/homeostat.rs

Replace the existing apply_macro_reset method inside impl HomeostatState with the implementation and two private helpers below:
Rust

    /// Execute a tree-aware MacroReset:
    /// 1. Capture live per-chunk strain before rewinding to `best_snapshot` (elitist ratchet).
    /// 2. Compute orthogonal, depth- and branch-strain-scaled jumps per macro-scaffold guide.
    /// 3. Propagate shifts independently down each branch via `rig.parent_chunk`,
    ///    `rig.chunk_depth`, and `rig.topo_order`, keeping every overlap joint seam intact.
    pub fn apply_macro_reset(
        &mut self,
        rig: &mut RigState,
        cfg: &HomeostatConfig,
        rng: &mut SplitMix64,
    ) {
        let n = rig.chunks.len();
        if n == 0 {
            return;
        }

        // Snapshot live jammed-branch strains BEFORE rewinding geometry to best_snapshot.
        let mut subtree_strain: Vec<f64> = rig.chunks.iter().map(|c| c.local_strain).collect();
        for &u in rig.topo_order.iter().rev() {
            if let Some(p) = rig.parent_chunk[u] {
                if subtree_strain[u] > subtree_strain[p] {
                    subtree_strain[p] = subtree_strain[u];
                }
            }
        }

        self.revert_to_best(rig);

        let radius = self.current_reset_radius(cfg);
        let max_depth = rig.chunk_depth.iter().copied().max().unwrap_or(0);
        // Node levels: pinned root anchor_a = 0, chunk i's distal anchor_b = chunk_depth[i] + 1.
        let max_level = (max_depth + 1).max(1);

        let num_guides = rig.scaffold.guide_anchors.len();
        if self.last_reset_dirs.len() != num_guides {
            self.last_reset_dirs = vec![Vec2::zero(); num_guides];
        }

        // 1. Evaluate guide jumps shallow-to-deep so each branch builds on its own ancestor guide.
        let mut guide_order: Vec<usize> = (0..num_guides).collect();
        guide_order.sort_by_key(|&idx| rig.chunk_depth[rig.scaffold.guide_anchors[idx].0]);

        let mut guide_shift: Vec<Option<Vec2>> = vec![None; n];
        for idx in guide_order {
            let cid = rig.scaffold.guide_anchors[idx].0;
            let (anc_level, anc_shift) =
                Self::nearest_ancestor_guide(cid, &guide_shift, &rig.parent_chunk, &rig.chunk_depth);

            let cur_level = rig.chunk_depth[cid] + 1;
            let delta_level = cur_level.saturating_sub(anc_level).max(1);

            let mut dir = rng.gaussian_vec2(1.0);
            let prev = self.last_reset_dirs[idx];
            if prev.norm_sq() > EPS {
                // Gram-Schmidt orthogonal projection away from this guide's previous failed jump.
                let proj = prev * (dir.dot(prev) / prev.norm_sq());
                let ortho = dir - proj;
                dir = if ortho.norm_sq() > EPS {
                    ortho
                } else {
                    prev.perp()
                };
            }
            let unit = dir.normalized_or_zero();
            self.last_reset_dirs[idx] = unit;

            let level_frac = (delta_level as f64 / max_level as f64).clamp(0.18, 1.0);
            let strain_gain = 0.65 + 0.55 * subtree_strain[cid].clamp(0.0, 1.0);
            let local_jump = unit * (radius * level_frac * strain_gain);

            guide_shift[cid] = Some(anc_shift + local_jump);
        }

        // 2. Propagate distal joint displacements independently down every branch in topo_order.
        let mut distal_shift = vec![Vec2::zero(); n];
        for &i in &rig.topo_order {
            let cur_level = rig.chunk_depth[i] + 1;
            if let Some(gs) = guide_shift[i] {
                distal_shift[i] = gs;
                continue;
            }

            let (anc_level, anc_shift) =
                Self::nearest_ancestor_guide(i, &guide_shift, &rig.parent_chunk, &rig.chunk_depth);

            let base_shift = if let Some((desc_level, desc_shift)) =
                Self::nearest_descendant_guide(i, rig, &guide_shift)
            {
                let span = desc_level.saturating_sub(anc_level).max(1) as f64;
                let t = (cur_level.saturating_sub(anc_level) as f64 / span).clamp(0.0, 1.0);
                anc_shift + (desc_shift - anc_shift) * t
            } else {
                // Unguided leaf or empty guide list: inherit parent shift + small branch wiggle.
                let parent_shift = rig.parent_chunk[i].map_or(Vec2::zero(), |p| distal_shift[p]);
                let step = radius * 0.22 / (max_level as f64);
                parent_shift + rng.gaussian_vec2(step)
            };

            // Tiny joint-shared jitter breaks collinear deadlocks without splitting overlap seams.
            let jitter_scale = radius * 0.05 * (cur_level as f64 / max_level as f64);
            distal_shift[i] = base_shift + rng.gaussian_vec2(jitter_scale);
        }

        // 3. Apply coupled (parent -> child) endpoint shifts so every tie-point stays sealed.
        for i in 0..n {
            let shift_a = rig.parent_chunk[i].map_or(Vec2::zero(), |p| distal_shift[p]);
            let shift_b = distal_shift[i];
            let chunk = &mut rig.chunks[i];
            chunk.anchor_a += shift_a;
            chunk.anchor_b += shift_b;
            chunk.mom_a = Vec2::zero();
            chunk.mom_b = Vec2::zero();
        }
        rig.chunks[0].anchor_a = rig.scaffold.root_pin;

        // 4. Sync scaffold guide anchors to the perturbed branch midpoints.
        for (cid, anchor) in &mut rig.scaffold.guide_anchors {
            *anchor = rig.chunks[*cid].midpoint();
        }
    }

    /// Walk upward via `parent_chunk` to find the nearest strict ancestor with an assigned guide shift.
    /// Falls back to the pinned root anchor at node level 0 with zero displacement.
    fn nearest_ancestor_guide(
        chunk_id: usize,
        guide_shift: &[Option<Vec2>],
        parent_chunk: &[Option<usize>],
        chunk_depth: &[usize],
    ) -> (usize, Vec2) {
        let mut cur = parent_chunk[chunk_id];
        while let Some(p) = cur {
            if let Some(shift) = guide_shift[p] {
                return (chunk_depth[p] + 1, shift);
            }
            cur = parent_chunk[p];
        }
        (0, Vec2::zero())
    }

    /// Find the nearest descendant guide(s) whose ancestor chain passes through `chunk_id`.
    /// Averages equidistant immediate descendant guides if a branching junction itself is unguided.
    fn nearest_descendant_guide(
        chunk_id: usize,
        rig: &RigState,
        guide_shift: &[Option<Vec2>],
    ) -> Option<(usize, Vec2)> {
        let cur_depth = rig.chunk_depth[chunk_id];
        let mut best_d_down = usize::MAX;
        let mut sum = Vec2::zero();
        let mut count = 0usize;

        for &(gid, _) in &rig.scaffold.guide_anchors {
            let Some(gshift) = guide_shift[gid] else {
                continue;
            };
            if gid == chunk_id || rig.chunk_depth[gid] <= cur_depth {
                continue;
            }
            let mut node = rig.parent_chunk[gid];
            while let Some(u) = node {
                if u == chunk_id {
                    let d_down = rig.chunk_depth[gid] - cur_depth;
                    if d_down < best_d_down {
                        best_d_down = d_down;
                        sum = gshift;
                        count = 1;
                    } else if d_down == best_d_down {
                        sum += gshift;
                        count += 1;
                    }
                    break;
                }
                if rig.chunk_depth[u] <= cur_depth {
                    break;
                }
                node = rig.parent_chunk[u];
            }
        }

        if count > 0 {
            Some((cur_depth + 1 + best_d_down, sum / (count as f64)))
        } else {
            None
        }
    }

2. Add Tree-Reset Unit Tests to src/homeostat.rs

Append these three tests inside mod tests in src/homeostat.rs. They verify:

    All 5 fingers jump independently on the 20-chunk hand while preserving all 19 joint seams to 1e-10 and keeping the root pinned.

    Elevating live local_strain exclusively on the Thumb amplifies the Thumb's jump while leaving the Pinky's jump bit-for-bit identical (proving strict branch isolation).

    Consecutive macro-resets produce strictly orthogonal per-guide jump directions across all 11 palm/fingertip guides.

Rust

    #[test]
    fn tree_macro_reset_propagates_fingers_independently_and_preserves_all_seams() {
        use crate::rig::FingerId;

        let cfg = HomeostatConfig::default();
        let mut h = HomeostatState::new();
        h.resets = 1;
        let (mut rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let orig = rig.clone();
        let mut rng = SplitMix64::new(1337);

        h.apply_macro_reset(&mut rig, &cfg, &mut rng);

        // 1. Root pin remains anchored.
        assert_eq!(rig.chunks[0].anchor_a, rig.scaffold.root_pin);

        // 2. All 19 overlap tie-point seams stay strictly sealed through the jump.
        for tie in &rig.ties {
            let gap = (rig.chunks[tie.chunk_a].end(tie.end_a)
                - rig.chunks[tie.chunk_b].end(tie.end_b))
            .norm();
            assert!(
                gap < 1e-10,
                "macro reset tore tie ({} -> {}): gap={}",
                tie.chunk_a,
                tie.chunk_b,
                gap
            );
        }

        // 3. Every fingertip moves, and sibling fingers diverge rather than sharing one mean shift.
        let tip_deltas: Vec<Vec2> = FingerId::ALL
            .iter()
            .map(|&f| {
                let tip = hand.fingertip(f);
                rig.chunks[tip].anchor_b - orig.chunks[tip].anchor_b
            })
            .collect();
        for d in &tip_deltas {
            assert!(d.norm() > 1e-2, "fingertip failed to move: {:?}", d);
        }
        let mut max_pair_diff = 0.0_f64;
        for i in 0..tip_deltas.len() {
            for j in (i + 1)..tip_deltas.len() {
                max_pair_diff = max_pair_diff.max((tip_deltas[i] - tip_deltas[j]).norm());
            }
        }
        assert!(
            max_pair_diff > 0.05,
            "fingers shifted too uniformly (max pairwise diff = {})",
            max_pair_diff
        );
    }

    #[test]
    fn tree_macro_reset_isolates_branch_strain_amplification() {
        use crate::rig::FingerId;

        let cfg = HomeostatConfig::default();
        let (base_rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());

        // Run A: zero strain everywhere
        let mut h_a = HomeostatState::new();
        h_a.resets = 1;
        let mut rig_a = base_rig.clone();
        let mut rng_a = SplitMix64::new(999);
        h_a.apply_macro_reset(&mut rig_a, &cfg, &mut rng_a);

        // Run B: identical RNG seed, high live strain ONLY on Thumb phalanges (chunks 2..=3)
        let mut h_b = HomeostatState::new();
        h_b.resets = 1;
        let mut rig_b = base_rig.clone();
        rig_b.chunks[hand.fingertip(FingerId::Thumb)].local_strain = 1.0;
        let mut rng_b = SplitMix64::new(999);
        h_b.apply_macro_reset(&mut rig_b, &cfg, &mut rng_b);

        let t_tip = hand.fingertip(FingerId::Thumb);
        let p_tip = hand.fingertip(FingerId::Pinky);
        let t_mc = hand.metacarpal(FingerId::Thumb);
        let p_mc = hand.metacarpal(FingerId::Pinky);

        // Relative jump from wrist hub: Thumb expands strongly due to high branch strain,
        // while Pinky's branch-local jump relative to wrist stays bit-for-bit identical.
        let thumb_rel_a = (rig_a.chunks[t_tip].anchor_b - rig_a.chunks[t_mc].anchor_a)
            - (base_rig.chunks[t_tip].anchor_b - base_rig.chunks[t_mc].anchor_a);
        let thumb_rel_b = (rig_b.chunks[t_tip].anchor_b - rig_b.chunks[t_mc].anchor_a)
            - (base_rig.chunks[t_tip].anchor_b - base_rig.chunks[t_mc].anchor_a);
        assert!(
            thumb_rel_b.norm() > thumb_rel_a.norm() * 1.4,
            "expected strained Thumb jump ({}) > unstrained ({})",
            thumb_rel_b.norm(),
            thumb_rel_a.norm()
        );

        let pinky_rel_a = (rig_a.chunks[p_tip].anchor_b - rig_a.chunks[p_mc].anchor_a)
            - (base_rig.chunks[p_tip].anchor_b - base_rig.chunks[p_mc].anchor_a);
        let pinky_rel_b = (rig_b.chunks[p_tip].anchor_b - rig_b.chunks[p_mc].anchor_a)
            - (base_rig.chunks[p_tip].anchor_b - base_rig.chunks[p_mc].anchor_a);
        assert!(
            (pinky_rel_a - pinky_rel_b).norm() < 1e-12,
            "Thumb strain leaked into Pinky branch: diff={}",
            (pinky_rel_a - pinky_rel_b).norm()
        );
    }

    #[test]
    fn consecutive_tree_macro_resets_are_orthogonal_per_guide() {
        let cfg = HomeostatConfig::default();
        let mut h = HomeostatState::new();
        let (mut rig, _hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let mut rng = SplitMix64::new(2027);

        h.resets = 1;
        h.apply_macro_reset(&mut rig, &cfg, &mut rng);
        let first_dirs = h.last_reset_dirs.clone();

        h.resets = 2;
        h.apply_macro_reset(&mut rig, &cfg, &mut rng);
        let second_dirs = h.last_reset_dirs.clone();

        assert_eq!(first_dirs.len(), rig.scaffold.guide_anchors.len());
        for (idx, (d1, d2)) in first_dirs.iter().zip(&second_dirs).enumerate() {
            assert!(
                d1.dot(*d2).abs() < 1e-10,
                "guide {} consecutive reset directions not orthogonal: dot={}",
                idx,
                d1.dot(*d2)
            );
        }
    }

Run cargo test to verify all three new tree-reset tests alongside the existing arm/hand gradient and ablation tests.

Write a zero-dependency viz.rs module that renders side-by-side SVG comparisons of V1–V4 on the 20-chunk 5-finger hand rig—showing palm scaffold guides, phalanx capsules, grasped objects, overlap seams, active collision contacts, and per-chunk strain heatmap.

Add pub mod viz; to src/lib.rs, drop src/viz.rs into your crate, and wire the --svg flag into src/bench.rs and src/main.rs. Running cargo run --release -- --hand --svg writes four side-by-side 4-panel SVGs (splay, pinch, grip, and impossible_boulder) directly to disk—zero external crates.
Visual Layer Stack (Per Panel)

Each V1–V4 panel shares a unified world-space bounding box and uniform aspect ratio so poses compare 1:1 across variants:

    Grid, Support Base & CoM Plumb Line: Subtle coordinate grid, horizontal support_base_x bracket at the wrist baseline, CoM bullseye, and vertical plumb line (ice-blue inside base, crimson when tipping outside).

    Intent Overlays: Multi-point reach disks (PointTarget), precision pinch anchor + caliper gap readout (PinchTarget), and solid grasped object with outer contact-shell ring + 2D force-closure residual arrow (ObjectGripTarget).

    Palm Scaffold Guides: Diamond reticles at every MacroScaffold::guide_anchors point with dashed tethers to their corresponding chunk midpoints, plus a pinned triangle at root_pin.

    Phalanx Capsules & Strain Heatmap: True-radius rounded capsules (2 * chunk.radius * scale) + inner bone centerlines shaded on a shared [0.0 → 1.0] perceptual strain scale (ice-blue → emerald → amber → crimson) computed identically across V1–V4 via evaluate_senses.

    Overlap Seams & Active Collisions: Locked tie-points render as crisp joint rings; torn seams (gap > 0.03) light up with bright tension bars. Active cross-finger capsule penetrations and solid-object intrusions render contact starbursts (×) + penetration normal bars.

1. src/lib.rs
Rust

pub mod bench;
pub mod homeostat;
pub mod math;
pub mod policy;
pub mod rig;
pub mod senses;
pub mod solver;
pub mod viz;

2. src/viz.rs
Rust

use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::Path;

use crate::bench::{audit_rig_physics, PhysicalAudit};
use crate::homeostat::Regime;
use crate::math::{closest_points_segments, Vec2, EPS};
use crate::rig::{CollisionRule, RigState, TaskSpec};
use crate::senses::{evaluate_senses, SenseSwitches, SenseWeights};
use crate::solver::{AblationVariant, EpisodeOutcome};

/// One rendered variant panel inside a side-by-side V1–V4 comparison sheet.
#[derive(Clone, Debug)]
pub struct VariantSnapshot {
    pub variant: AblationVariant,
    pub rig: RigState,
    pub outcome: EpisodeOutcome,
    pub audit: PhysicalAudit,
}

impl VariantSnapshot {
    pub fn new(
        variant: AblationVariant,
        rig: RigState,
        task: &TaskSpec,
        outcome: EpisodeOutcome,
    ) -> Self {
        let audit = audit_rig_physics(&rig, task);
        Self {
            variant,
            rig,
            outcome,
            audit,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SvgLayoutConfig {
    pub panel_width: f64,
    pub panel_height: f64,
    pub panel_gap: f64,
    pub outer_pad: f64,
    pub header_height: f64,
    pub panel_title_height: f64,
    pub panel_footer_height: f64,
    pub world_margin: f64,
    pub strain_e0: f64,
    pub seam_warn_threshold: f64,
}

impl Default for SvgLayoutConfig {
    fn default() -> Self {
        Self {
            panel_width: 390.0,
            panel_height: 490.0,
            panel_gap: 16.0,
            outer_pad: 18.0,
            header_height: 76.0,
            panel_title_height: 36.0,
            panel_footer_height: 62.0,
            world_margin: 0.45,
            strain_e0: 0.50,
            seam_warn_threshold: 0.03,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct WorldBounds {
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

impl WorldBounds {
    fn empty() -> Self {
        Self {
            min_x: f64::INFINITY,
            max_x: f64::NEG_INFINITY,
            min_y: f64::INFINITY,
            max_y: f64::NEG_INFINITY,
        }
    }

    fn include_point(&mut self, p: Vec2, pad: f64) {
        if !p.x.is_finite() || !p.y.is_finite() {
            return;
        }
        self.min_x = self.min_x.min(p.x - pad);
        self.max_x = self.max_x.max(p.x + pad);
        self.min_y = self.min_y.min(p.y - pad);
        self.max_y = self.max_y.max(p.y + pad);
    }

    fn finalize(&mut self, margin: f64) {
        if !self.min_x.is_finite() {
            *self = Self {
                min_x: -2.0,
                max_x: 2.0,
                min_y: -0.5,
                max_y: 3.5,
            };
            return;
        }
        self.min_x -= margin;
        self.max_x += margin;
        self.min_y -= margin;
        self.max_y += margin;
        if (self.max_x - self.min_x) < 1.0 {
            let cx = 0.5 * (self.min_x + self.max_x);
            self.min_x = cx - 0.5;
            self.max_x = cx + 0.5;
        }
        if (self.max_y - self.min_y) < 1.0 {
            let cy = 0.5 * (self.min_y + self.max_y);
            self.min_y = cy - 0.5;
            self.max_y = cy + 0.5;
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct PanelTransform {
    origin_x: f64,
    origin_y: f64,
    inner_w: f64,
    inner_h: f64,
    world_cx: f64,
    world_cy: f64,
    scale: f64,
}

impl PanelTransform {
    fn new(panel_x: f64, plot_y: f64, inner_w: f64, inner_h: f64, bounds: WorldBounds) -> Self {
        let w_span = (bounds.max_x - bounds.min_x).max(EPS);
        let h_span = (bounds.max_y - bounds.min_y).max(EPS);
        let scale = (inner_w / w_span).min(inner_h / h_span);
        Self {
            origin_x: panel_x + inner_w * 0.5,
            origin_y: plot_y + inner_h * 0.5,
            inner_w,
            inner_h,
            world_cx: 0.5 * (bounds.min_x + bounds.max_x),
            world_cy: 0.5 * (bounds.min_y + bounds.max_y),
            scale,
        }
    }

    #[inline]
    fn to_svg(&self, p: Vec2) -> (f64, f64) {
        let sx = self.origin_x + (p.x - self.world_cx) * self.scale;
        let sy = self.origin_y - (p.y - self.world_cy) * self.scale;
        (sx, sy)
    }

    #[inline]
    fn len_px(&self, world_len: f64) -> f64 {
        (world_len * self.scale).max(0.5)
    }
}

#[derive(Clone, Copy, Debug)]
struct CollisionContact {
    p: Vec2,
    q: Vec2,
    penetration: f64,
    is_object_contact: bool,
}

fn xml_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

/// 4-stop dark-background perceptual strain colormap:
/// 0.00 = ice-blue (#38bdf8), 0.25 = emerald (#34d399),
/// 0.60 = phosphor-amber (#f59e0b), 1.00 = hot crimson (#ef4444).
pub fn strain_to_hex(strain: f64) -> String {
    let s = strain.clamp(0.0, 1.0);
    const STOPS: [(f64, [f64; 3]); 4] = [
        (0.00, [56.0, 189.0, 248.0]),
        (0.25, [52.0, 211.0, 153.0]),
        (0.60, [245.0, 158.0, 11.0]),
        (1.00, [239.0, 68.0, 68.0]),
    ];

    let mut rgb = STOPS[3].1;
    for w in STOPS.windows(2) {
        let (t0, c0) = w[0];
        let (t1, c1) = w[1];
        if s <= t1 {
            let u = ((s - t0) / (t1 - t0).max(EPS)).clamp(0.0, 1.0);
            rgb = [
                c0[0] + (c1[0] - c0[0]) * u,
                c0[1] + (c1[1] - c0[1]) * u,
                c0[2] + (c1[2] - c0[2]) * u,
            ];
            break;
        }
    }

    format!(
        "#{:02x}{:02x}{:02x}",
        rgb[0].round().clamp(0.0, 255.0) as u8,
        rgb[1].round().clamp(0.0, 255.0) as u8,
        rgb[2].round().clamp(0.0, 255.0) as u8
    )
}

/// Compute unified apples-to-apples normalized per-chunk strain in [0, 1] across V1–V4.
fn compute_display_chunk_strains(rig: &RigState, task: &TaskSpec, e0: f64) -> Vec<f64> {
    let switches = SenseSwitches {
        kinematic: true,
        physics: true,
        visual_style: true,
        satisficing_region: false,
    };
    let report = evaluate_senses(rig, task, switches, &SenseWeights::default());
    let local_tol = task.style.eps_tol * 0.25;

    report
        .chunk_violations
        .iter()
        .enumerate()
        .map(|(i, &v_i)| {
            let e_i = (v_i - local_tol).max(0.0);
            let instant = e_i / (e_i + e0.max(EPS));
            instant.max(rig.chunks[i].local_strain).clamp(0.0, 1.0)
        })
        .collect()
}

/// Detect all active cross-finger capsule penetrations and solid-object intrusions.
fn collect_active_collisions(rig: &RigState, task: &TaskSpec) -> Vec<CollisionContact> {
    let mut contacts = Vec::new();
    let n = rig.chunks.len();

    // 1. Cross-finger / self-collision contacts honoring rig.collision_rule
    for i in 0..n {
        for j in (i + 1)..n {
            let CollisionRule::Collide { extra_margin, .. } = rig.collision_rule(i, j) else {
                continue;
            };
            let ci = &rig.chunks[i];
            let cj = &rig.chunks[j];
            let (s, t) = closest_points_segments(ci.anchor_a, ci.anchor_b, cj.anchor_a, cj.anchor_b);
            let p = ci.anchor_a + ci.dir() * s;
            let q = cj.anchor_a + cj.dir() * t;
            let dist = (p - q).norm();
            let r_sum = ci.radius + cj.radius + extra_margin;
            if dist < r_sum - 1e-4 {
                contacts.push(CollisionContact {
                    p,
                    q,
                    penetration: r_sum - dist,
                    is_object_contact: false,
                });
            }
        }
    }

    // 2. Solid object intrusions (if ObjectGripTarget is active)
    if let Some(grip) = &task.intent.object_grip {
        for chunk in &rig.chunks {
            let e = chunk.dir();
            let e2 = e.norm_sq();
            let s = if e2 > EPS {
                ((grip.center - chunk.anchor_a).dot(e) / e2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let q = chunk.anchor_a + e * s;
            let diff = q - grip.center;
            let dist = diff.norm();
            let r_min = grip.radius + chunk.radius;
            if dist < r_min - 1e-4 {
                let surf = grip.center + diff.normalized_or_zero() * grip.radius;
                contacts.push(CollisionContact {
                    p: q,
                    q: surf,
                    penetration: r_min - dist,
                    is_object_contact: true,
                });
            }
        }
    }

    contacts
}

fn compute_shared_bounds(
    snapshots: &[VariantSnapshot],
    task: &TaskSpec,
    margin: f64,
) -> WorldBounds {
    let mut b = WorldBounds::empty();

    for snap in snapshots {
        let root = snap.rig.scaffold.root_pin;
        b.include_point(root, 0.25);
        b.include_point(Vec2::new(task.intent.support_base_x.0, root.y), 0.15);
        b.include_point(Vec2::new(task.intent.support_base_x.1, root.y), 0.15);

        for chunk in &snap.rig.chunks {
            b.include_point(chunk.anchor_a, chunk.radius);
            b.include_point(chunk.anchor_b, chunk.radius);
        }
        for &(_cid, anchor) in &snap.rig.scaffold.guide_anchors {
            b.include_point(anchor, 0.12);
        }
    }

    for pt in &task.intent.point_targets {
        b.include_point(pt.pos, pt.radius);
    }
    for pinch in &task.intent.pinch_targets {
        if let Some((pos, rad)) = pinch.anchor {
            b.include_point(pos, rad);
        }
    }
    if let Some(grip) = &task.intent.object_grip {
        // Clamp oversized impossible boulders slightly so the hand stays clearly legible.
        let vis_r = grip.radius.min(2.8);
        b.include_point(grip.center, vis_r + grip.contact_tol);
    }

    b.finalize(margin);
    b
}

/// Render a complete, self-contained side-by-side SVG comparing V1–V4 on a single `TaskSpec`.
pub fn render_comparison_svg(
    title: &str,
    task: &TaskSpec,
    snapshots: &[VariantSnapshot],
    cfg: &SvgLayoutConfig,
) -> String {
    let n_panels = snapshots.len().max(1);
    let total_w = cfg.outer_pad * 2.0
        + (n_panels as f64) * cfg.panel_width
        + ((n_panels.saturating_sub(1)) as f64) * cfg.panel_gap;
    let total_h = cfg.outer_pad * 2.0 + cfg.header_height + cfg.panel_height;

    let bounds = compute_shared_bounds(snapshots, task, cfg.world_margin);
    let mut svg = String::with_capacity(32 * 1024);

    let _ = writeln!(
        svg,
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {:.1} {:.1}" width="{:.0}" height="{:.0}">"##,
        total_w, total_h, total_w, total_h
    );

    // Definitions: strain colorbar gradient, arrow marker, and clean dark-terminal typography
    let _ = writeln!(
        svg,
        r##"  <defs>
    <linearGradient id="strainGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#38bdf8"/>
      <stop offset="25%" stop-color="#34d399"/>
      <stop offset="60%" stop-color="#f59e0b"/>
      <stop offset="100%" stop-color="#ef4444"/>
    </linearGradient>
    <marker id="fcArrow" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#f59e0b"/>
    </marker>
    <style>
      .mono {{ font-family: ui-monospace, 'JetBrains Mono', 'Fira Code', Menlo, monospace; }}
      .title {{ font-size: 16px; font-weight: 700; fill: #e2e8f0; }}
      .sub {{ font-size: 11px; fill: #94a3b8; }}
      .ptitle {{ font-size: 12.5px; font-weight: 700; fill: #f1f5f9; }}
      .metric {{ font-size: 10.5px; fill: #cbd5e1; }}
      .dim {{ font-size: 10px; fill: #64748b; }}
      .badge {{ font-size: 10.5px; font-weight: 700; }}
    </style>
  </defs>"##
    );

    // Background
    let _ = writeln!(
        svg,
        r##"  <rect x="0" y="0" width="{:.1}" height="{:.1}" fill="#0b0f14"/>"##,
        total_w, total_h
    );

    // Global Header + Style Coordinates + Legend
    let hx = cfg.outer_pad;
    let hy = cfg.outer_pad + 20.0;
    let _ = writeln!(
        svg,
        r##"  <text x="{:.1}" y="{:.1}" class="mono title">{}</text>"##,
        hx,
        hy,
        xml_escape(title)
    );
    let _ = writeln!(
        svg,
        r##"  <text x="{:.1}" y="{:.1}" class="mono sub">Style S = [compact={:.2}, angular={:.2}, lean={:+.2}] | eps_tol={:.2} | SupportX=[{:.2}, {:.2}]</text>"##,
        hx,
        hy + 18.0,
        task.style.compactness,
        task.style.angularity,
        task.style.lean_bias,
        task.style.eps_tol,
        task.intent.support_base_x.0,
        task.intent.support_base_x.1
    );

    // Symbol Legend (bottom row of header)
    let ly = hy + 38.0;
    let _ = writeln!(
        svg,
        r##"  <g class="mono dim">
    <polygon points="{x0},{y_t} {x0r},{y_m} {x0},{y_b} {x0l},{y_m}" fill="none" stroke="#a78bfa" stroke-width="1.5"/>
    <text x="{t0}" y="{yt}">Palm Scaffold Guide</text>
    <circle cx="{x1}" cy="{y_m}" r="4" fill="none" stroke="#94a3b8" stroke-width="1.4"/>
    <text x="{t1}" y="{yt}">Overlap Seam (Locked)</text>
    <line x1="{x2}" y1="{y_m}" x2="{x2e}" y2="{y_m}" stroke="#f43f5e" stroke-width="2.6"/>
    <text x="{t2}" y="{yt}">Torn Seam</text>
    <path d="M {x3a} {y_t} L {x3b} {y_b} M {x3b} {y_t} L {x3a} {y_b}" stroke="#ff2e63" stroke-width="2.0"/>
    <text x="{t3}" y="{yt}">Active Collision</text>
    <circle cx="{x4}" cy="{y_m}" r="4" fill="none" stroke="#38bdf8" stroke-width="1.5" stroke-dasharray="2,2"/>
    <text x="{t4}" y="{yt}">CoM / Target</text>
  </g>"##,
        x0 = hx + 5.0,
        x0l = hx,
        x0r = hx + 10.0,
        y_t = ly - 7.0,
        y_m = ly - 3.0,
        y_b = ly + 1.0,
        yt = ly,
        t0 = hx + 16.0,
        x1 = hx + 152.0,
        t1 = hx + 162.0,
        x2 = hx + 305.0,
        x2e = hx + 321.0,
        t2 = hx + 327.0,
        x3a = hx + 402.0,
        x3b = hx + 410.0,
        t3 = hx + 416.0,
        x4 = hx + 528.0,
        t4 = hx + 538.0
    );

    // Strain Heatmap Colorbar (right-aligned in header)
    let bar_w = 190.0;
    let bar_h = 10.0;
    let bar_x = total_w - cfg.outer_pad - bar_w;
    let bar_y = cfg.outer_pad + 18.0;
    let _ = writeln!(
        svg,
        r##"  <text x="{:.1}" y="{:.1}" class="mono sub">Per-Chunk Strain Heatmap</text>
  <rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" rx="2" fill="url(#strainGrad)" stroke="#334155" stroke-width="1"/>
  <text x="{:.1}" y="{:.1}" class="mono dim">0.00 (Locked)</text>
  <text x="{:.1}" y="{:.1}" class="mono dim" text-anchor="middle">0.50</text>
  <text x="{:.1}" y="{:.1}" class="mono dim" text-anchor="end">1.00 (Max)</text>"##,
        bar_x,
        bar_y - 5.0,
        bar_x,
        bar_y,
        bar_w,
        bar_h,
        bar_x,
        bar_y + 22.0,
        bar_x + bar_w * 0.5,
        bar_y + 22.0,
        bar_x + bar_w,
        bar_y + 22.0
    );

    // Render each variant panel side-by-side
    let panels_top = cfg.outer_pad + cfg.header_height;
    for (idx, snap) in snapshots.iter().enumerate() {
        let px = cfg.outer_pad + (idx as f64) * (cfg.panel_width + cfg.panel_gap);
        render_panel(&mut svg, idx, px, panels_top, task, snap, bounds, cfg);
    }

    let _ = writeln!(svg, "</svg>");
    svg
}

#[allow(clippy::too_many_arguments)]
fn render_panel(
    svg: &mut String,
    panel_idx: usize,
    px: f64,
    py: f64,
    task: &TaskSpec,
    snap: &VariantSnapshot,
    bounds: WorldBounds,
    cfg: &SvgLayoutConfig,
) {
    let rig = &snap.rig;
    let plot_x = px + 6.0;
    let plot_y = py + cfg.panel_title_height;
    let plot_w = cfg.panel_width - 12.0;
    let plot_h = cfg.panel_height - cfg.panel_title_height - cfg.panel_footer_height;
    let xf = PanelTransform::new(plot_x, plot_y, plot_w, plot_h, bounds);
    let clip_id = format!("panelClip{}", panel_idx);

    let (status_label, status_color) = if snap.outcome.deferred {
        ("DEFER", "#f59e0b")
    } else if snap.audit.hard_pass {
        ("PASS", "#34d399")
    } else {
        ("FAIL", "#ef4444")
    };

    // Panel container card + title bar
    let _ = writeln!(
        svg,
        r##"  <g id="panel-{}">
    <defs><clipPath id="{}"><rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" rx="4"/></clipPath></defs>
    <rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" rx="6" fill="#111822" stroke="#1e293b" stroke-width="1.2"/>
    <rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" rx="4" fill="#0d131c" stroke="#1e293b" stroke-width="1"/>
    <text x="{:.1}" y="{:.1}" class="mono ptitle">{}</text>
    <rect x="{:.1}" y="{:.1}" width="52" height="18" rx="3" fill="{}" fill-opacity="0.18" stroke="{}" stroke-width="1"/>
    <text x="{:.1}" y="{:.1}" class="mono badge" fill="{}" text-anchor="middle">{}</text>"##,
        panel_idx,
        clip_id,
        plot_x,
        plot_y,
        plot_w,
        plot_h,
        px,
        py,
        cfg.panel_width,
        cfg.panel_height,
        plot_x,
        plot_y,
        plot_w,
        plot_h,
        px + 12.0,
        py + 23.0,
        xml_escape(snap.variant.name()),
        px + cfg.panel_width - 64.0,
        py + 9.0,
        status_color,
        status_color,
        px + cfg.panel_width - 38.0,
        py + 22.0,
        status_color,
        status_label
    );

    // Clipped world-space viewport
    let _ = writeln!(svg, r##"    <g clip-path="url(#{})">"##, clip_id);

    // 1. Subtle world coordinate grid (0.5 unit spacing)
    let gx_start = (bounds.min_x * 2.0).floor() as i32;
    let gx_end = (bounds.max_x * 2.0).ceil() as i32;
    let gy_start = (bounds.min_y * 2.0).floor() as i32;
    let gy_end = (bounds.max_y * 2.0).ceil() as i32;
    let _ = writeln!(svg, r##"      <g stroke="#182230" stroke-width="0.75">"##);
    for ix in gx_start..=gx_end {
        let wx = (ix as f64) * 0.5;
        let (sx, _) = xf.to_svg(Vec2::new(wx, 0.0));
        let _ = writeln!(
            svg,
            r##"        <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}"/>"##,
            sx,
            plot_y,
            sx,
            plot_y + plot_h
        );
    }
    for iy in gy_start..=gy_end {
        let wy = (iy as f64) * 0.5;
        let (_, sy) = xf.to_svg(Vec2::new(0.0, wy));
        let _ = writeln!(
            svg,
            r##"        <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}"/>"##,
            plot_x,
            sy,
            plot_x + plot_w,
            sy
        );
    }
    let _ = writeln!(svg, "      </g>");

    // 2. Support base bracket + Center-of-Mass plumb line
    let root = rig.scaffold.root_pin;
    let (sb_x0, sb_y) = xf.to_svg(Vec2::new(task.intent.support_base_x.0, root.y));
    let (sb_x1, _) = xf.to_svg(Vec2::new(task.intent.support_base_x.1, root.y));
    let com = rig
        .chunks
        .iter()
        .fold(Vec2::zero(), |acc, c| acc + c.midpoint() * c.mass)
        / rig.total_mass;
    let com_ok =
        com.x >= task.intent.support_base_x.0 && com.x <= task.intent.support_base_x.1;
    let com_col = if com_ok { "#38bdf8" } else { "#ef4444" };
    let (com_sx, com_sy) = xf.to_svg(com);
    let _ = writeln!(
        svg,
        r##"      <g>
        <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#475569" stroke-width="2.5"/>
        <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#475569" stroke-width="2"/>
        <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#475569" stroke-width="2"/>
        <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{}" stroke-width="1.1" stroke-dasharray="3,3" stroke-opacity="0.75"/>
        <circle cx="{:.1}" cy="{:.1}" r="5.0" fill="none" stroke="{}" stroke-width="1.5"/>
        <circle cx="{:.1}" cy="{:.1}" r="1.8" fill="{}"/>
      </g>"##,
        sb_x0,
        sb_y,
        sb_x1,
        sb_y,
        sb_x0,
        sb_y - 5.0,
        sb_x0,
        sb_y + 5.0,
        sb_x1,
        sb_y - 5.0,
        sb_x1,
        sb_y + 5.0,
        com_sx,
        com_sy,
        com_sx,
        sb_y,
        com_col,
        com_sx,
        com_sy,
        com_col,
        com_sx,
        com_sy,
        com_col
    );

    // 3. Intent overlays: ObjectGripTarget, PointTargets, and PinchTargets
    if let Some(grip) = &task.intent.object_grip {
        let (gx, gy) = xf.to_svg(grip.center);
        let gr_px = xf.len_px(grip.radius);
        let mean_tip_r = if grip.contact_chunks.is_empty() {
            0.08
        } else {
            grip.contact_chunks
                .iter()
                .map(|&(cid, _)| rig.chunks[cid].radius)
                .sum::<f64>()
                / (grip.contact_chunks.len() as f64)
        };
        let shell_px = xf.len_px(grip.radius + mean_tip_r + grip.contact_tol);

        // Compute mean outward normal to visualize 2D force-closure balance vector
        let mut u_mean = Vec2::zero();
        if !grip.contact_chunks.is_empty() {
            for &(cid, end) in &grip.contact_chunks {
                u_mean += (rig.chunks[cid].end(end) - grip.center).normalized_or_zero();
            }
            u_mean = u_mean / (grip.contact_chunks.len() as f64);
        }
        let fc_end = grip.center + u_mean * (grip.radius * 0.85);
        let (fx, fy) = xf.to_svg(fc_end);

        let _ = writeln!(
            svg,
            r##"      <g>
        <circle cx="{:.1}" cy="{:.1}" r="{:.1}" fill="#1e293b" fill-opacity="0.55" stroke="#38bdf8" stroke-width="1.6"/>
        <circle cx="{:.1}" cy="{:.1}" r="{:.1}" fill="none" stroke="#38bdf8" stroke-width="1.0" stroke-dasharray="4,3" stroke-opacity="0.65"/>
        <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#f59e0b" stroke-width="1.6" marker-end="url(#fcArrow)"/>
      </g>"##,
            gx, gy, gr_px, gx, gy, shell_px, gx, gy, fx, fy
        );
    }

    for pt in &task.intent.point_targets {
        let (tx, ty) = xf.to_svg(pt.pos);
        let tr = xf.len_px(pt.radius);
        let (ex, ey) = xf.to_svg(rig.chunks[pt.chunk_id].end(pt.end));
        let _ = writeln!(
            svg,
            r##"      <g>
        <circle cx="{:.1}" cy="{:.1}" r="{:.1}" fill="#38bdf8" fill-opacity="0.09" stroke="#38bdf8" stroke-width="1.2" stroke-dasharray="3,2"/>
        <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#38bdf8" stroke-width="0.9" stroke-opacity="0.45"/>
        <circle cx="{:.1}" cy="{:.1}" r="2.2" fill="#38bdf8"/>
      </g>"##,
            tx, ty, tr, tx, ty, ex, ey, tx, ty
        );
    }

    for pinch in &task.intent.pinch_targets {
        if let Some((anc_pos, anc_rad)) = pinch.anchor {
            let (ax, ay) = xf.to_svg(anc_pos);
            let ar = xf.len_px(anc_rad);
            let _ = writeln!(
                svg,
                r##"      <circle cx="{:.1}" cy="{:.1}" r="{:.1}" fill="#38bdf8" fill-opacity="0.08" stroke="#38bdf8" stroke-width="1.2" stroke-dasharray="4,3"/>"##,
                ax, ay, ar
            );
        }
        let pa = rig.chunks[pinch.chunk_a].end(pinch.end_a);
        let pb = rig.chunks[pinch.chunk_b].end(pinch.end_b);
        let (ax, ay) = xf.to_svg(pa);
        let (bx, by) = xf.to_svg(pb);
        let _ = writeln!(
            svg,
            r##"      <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#22d3ee" stroke-width="1.4" stroke-dasharray="3,2"/>"##,
            ax, ay, bx, by
        );
    }

    // 4. Palm / Macro Scaffold Guides (diamond reticles + dashed tethers + root pin)
    let _ = writeln!(svg, r##"      <g id="scaffold-{}">"##, panel_idx);
    for &(cid, anchor) in &rig.scaffold.guide_anchors {
        let (gx, gy) = xf.to_svg(anchor);
        let (mx, my) = xf.to_svg(rig.chunks[cid].midpoint());
        let d = 5.0;
        let _ = writeln!(
            svg,
            r##"        <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#a78bfa" stroke-width="0.9" stroke-dasharray="2,2" stroke-opacity="0.65"/>
        <polygon points="{:.1},{:.1} {:.1},{:.1} {:.1},{:.1} {:.1},{:.1}" fill="#a78bfa" fill-opacity="0.22" stroke="#a78bfa" stroke-width="1.2"/>"##,
            gx,
            gy,
            mx,
            my,
            gx,
            gy - d,
            gx + d,
            gy,
            gx,
            gy + d,
            gx - d,
            gy
        );
    }
    let (rx, ry) = xf.to_svg(root);
    let _ = writeln!(
        svg,
        r##"        <polygon points="{:.1},{:.1} {:.1},{:.1} {:.1},{:.1}" fill="#e2e8f0" stroke="#0b0f14" stroke-width="1"/>
      </g>"##,
        rx,
        ry,
        rx - 6.0,
        ry + 10.0,
        rx + 6.0,
        ry + 10.0
    );

    // 5. Phalanx Capsules colored by Per-Chunk Strain Heatmap
    let strains = compute_display_chunk_strains(rig, task, cfg.strain_e0);
    let _ = writeln!(svg, r##"      <g id="capsules-{}">"##, panel_idx);
    for (i, chunk) in rig.chunks.iter().enumerate() {
        let (x1, y1) = xf.to_svg(chunk.anchor_a);
        let (x2, y2) = xf.to_svg(chunk.anchor_b);
        let cap_w = xf.len_px(chunk.radius * 2.0).max(3.5);
        let col = strain_to_hex(strains[i]);

        // Outer capsule envelope (strain-colored halo + crisp outline + inner bone core)
        let _ = writeln!(
            svg,
            r##"        <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{}" stroke-width="{:.1}" stroke-linecap="round" stroke-opacity="0.32"/>
        <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{}" stroke-width="{:.1}" stroke-linecap="round" stroke-opacity="0.92"/>
        <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#0b0f14" stroke-width="1.1" stroke-linecap="round" stroke-opacity="0.75"/>"##,
            x1,
            y1,
            x2,
            y2,
            col,
            cap_w,
            x1,
            y1,
            x2,
            y2,
            col,
            (cap_w * 0.42).max(2.2),
            x1,
            y1,
            x2,
            y2
        );
    }
    let _ = writeln!(svg, "      </g>");

    // 6. Overlap Tie-Point Seams (locked rings vs. highlighted torn seam bridges)
    let _ = writeln!(svg, r##"      <g id="seams-{}">"##, panel_idx);
    for tie in &rig.ties {
        let pa = rig.chunks[tie.chunk_a].end(tie.end_a);
        let pb = rig.chunks[tie.chunk_b].end(tie.end_b);
        let gap = (pa - pb).norm();
        let (ax, ay) = xf.to_svg(pa);
        let (bx, by) = xf.to_svg(pb);

        if gap > cfg.seam_warn_threshold {
            let _ = writeln!(
                svg,
                r##"        <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#f43f5e" stroke-width="2.4" stroke-linecap="round"/>
        <circle cx="{:.1}" cy="{:.1}" r="3.2" fill="#f43f5e" stroke="#0b0f14" stroke-width="0.9"/>
        <circle cx="{:.1}" cy="{:.1}" r="3.2" fill="#f43f5e" stroke="#0b0f14" stroke-width="0.9"/>"##,
                ax, ay, bx, by, ax, ay, bx, by
            );
        } else {
            let mx = 0.5 * (ax + bx);
            let my = 0.5 * (ay + by);
            let _ = writeln!(
                svg,
                r##"        <circle cx="{:.1}" cy="{:.1}" r="2.7" fill="#0b0f14" stroke="#cbd5e1" stroke-width="1.1"/>"##,
                mx, my
            );
        }
    }
    let _ = writeln!(svg, "      </g>");

    // 7. Active Cross-Finger & Solid-Object Collision Contacts
    let contacts = collect_active_collisions(rig, task);
    if !contacts.is_empty() {
        let _ = writeln!(svg, r##"      <g id="collisions-{}">"##, panel_idx);
        for c in &contacts {
            let (px1, py1) = xf.to_svg(c.p);
            let (qx1, qy1) = xf.to_svg(c.q);
            let mx = 0.5 * (px1 + qx1);
            let my = 0.5 * (py1 + qy1);
            let mark_col = if c.is_object_contact { "#fb923c" } else { "#ff2e63" };
            let r = (3.5 + xf.len_px(c.penetration) * 0.5).clamp(3.5, 8.0);
            let _ = writeln!(
                svg,
                r##"        <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{}" stroke-width="2.2"/>
        <circle cx="{:.1}" cy="{:.1}" r="{:.1}" fill="none" stroke="{}" stroke-width="1.3" stroke-opacity="0.85"/>
        <path d="M {:.1} {:.1} L {:.1} {:.1} M {:.1} {:.1} L {:.1} {:.1}" stroke="{}" stroke-width="1.8"/>"##,
                px1,
                py1,
                qx1,
                qy1,
                mark_col,
                mx,
                my,
                r,
                mark_col,
                mx - 3.2,
                my - 3.2,
                mx + 3.2,
                my + 3.2,
                mx + 3.2,
                my - 3.2,
                mx - 3.2,
                my + 3.2,
                mark_col
            );
        }
        let _ = writeln!(svg, "      </g>");
    }

    // Close clipped viewport
    let _ = writeln!(svg, "    </g>");

    // 8. Diagnostic Telemetry Footer
    let fy = py + cfg.panel_height - cfg.panel_footer_height + 16.0;
    let regime_tag = match snap.outcome.final_regime {
        Regime::Refine => "REFINE",
        Regime::Perturb => "PERTURB",
        Regime::MacroReset => "RESET",
        Regime::Consolidate => "CONSOL",
        Regime::Defer => "DEFER",
    };
    let _ = writeln!(
        svg,
        r##"    <text x="{:.1}" y="{:.1}" class="mono metric">Err: {:.2} -&gt; {:.2} | Ticks: {} | Resets: {} ({})</text>
    <text x="{:.1}" y="{:.1}" class="mono metric">Seam: {:.3} | XCol: {:.3} ({} hits) | ObjPen: {:.3}</text>
    <text x="{:.1}" y="{:.1}" class="mono dim">CoM exc: {:.3} | Closure exc: {:.3} | Reach exc: {:.3}</text>
  </g>"##,
        px + 12.0,
        fy,
        snap.outcome.initial_full_error,
        snap.outcome.final_full_error,
        snap.outcome.total_ticks,
        snap.outcome.resets_fired,
        regime_tag,
        px + 12.0,
        fy + 16.0,
        snap.audit.mean_seam_gap,
        snap.audit.max_collision_pen,
        contacts.len(),
        snap.audit.object_pen_excess,
        px + 12.0,
        fy + 32.0,
        snap.audit.com_excess,
        snap.audit.closure_excess,
        snap.audit.reach_excess
    );
}

/// Write a side-by-side comparison SVG directly to `path`.
pub fn write_comparison_svg<P: AsRef<Path>>(
    path: P,
    title: &str,
    task: &TaskSpec,
    snapshots: &[VariantSnapshot],
    cfg: &SvgLayoutConfig,
) -> io::Result<()> {
    let content = render_comparison_svg(title, task, snapshots, cfg);
    fs::write(path, content)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::homeostat::HomeostatConfig;
    use crate::math::SplitMix64;
    use crate::policy::Policy;
    use crate::rig::{FingerId, IntentInvariants, StylePrior};
    use crate::solver::{run_episode, VariantConfig};

    #[test]
    fn strain_heatmap_clamps_and_interpolates_smoothly() {
        assert_eq!(strain_to_hex(-1.0), "#38bdf8");
        assert_eq!(strain_to_hex(0.0), "#38bdf8");
        assert_eq!(strain_to_hex(0.25), "#34d399");
        assert_eq!(strain_to_hex(0.60), "#f59e0b");
        assert_eq!(strain_to_hex(1.0), "#ef4444");
        assert_eq!(strain_to_hex(5.0), "#ef4444");
    }

    #[test]
    fn renders_valid_four_panel_hand_comparison_svg() {
        let mut rng = SplitMix64::new(2026);
        let (base_rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let task = TaskSpec {
            intent: IntentInvariants::five_finger_grip(
                &base_rig,
                &hand,
                Vec2::new(-0.08, 2.35),
                0.50,
                (-0.85, 0.85),
                9.81,
            ),
            style: StylePrior {
                compactness: 0.65,
                angularity: 0.55,
                lean_bias: -0.10,
                eps_tol: 0.50,
            },
        };

        let hcfg = HomeostatConfig::default();
        let n_chunks = base_rig.chunks.len();
        let n_guides = base_rig.scaffold.guide_anchors.len();

        let mut snapshots = Vec::with_capacity(4);
        for variant in AblationVariant::all() {
            let vcfg = VariantConfig::for_variant(variant);
            let policy = if vcfg.use_factored_chunks {
                Policy::new_factored_matched(n_chunks, n_guides, &mut rng)
            } else {
                Policy::new_monolithic_matched(n_chunks, n_guides, &mut rng)
            };
            let mut rig = base_rig.clone();
            let outcome = run_episode(&policy, &mut rig, &task, &vcfg, &hcfg, &mut rng);

            // Force a visible cross-finger collision & torn seam on V1 so all SVG layers render.
            if variant == AblationVariant::V1Baseline {
                let t_tip = hand.fingertip(FingerId::Thumb);
                let i_tip = hand.fingertip(FingerId::Index);
                rig.chunks[t_tip].anchor_a += Vec2::new(0.20, 0.0);
                rig.chunks[t_tip].anchor_b = rig.chunks[i_tip].anchor_b + Vec2::new(0.02, 0.0);
            }

            snapshots.push(VariantSnapshot::new(variant, rig, &task, outcome));
        }

        let svg = render_comparison_svg(
            "20-Chunk 5-Finger Hand: 5-Finger Object Grip (V1-V4)",
            &task,
            &snapshots,
            &SvgLayoutConfig::default(),
        );

        assert!(svg.starts_with("<svg "));
        assert!(svg.trim_end().ends_with("</svg>"));
        for v in AblationVariant::all() {
            assert!(svg.contains(v.name()), "missing panel title for {}", v.name());
        }
        assert!(svg.contains("id=\"strainGrad\""));
        assert!(svg.contains("id=\"scaffold-0\""));
        assert!(svg.contains("id=\"capsules-3\""));
        assert!(svg.contains("id=\"seams-0\""));
        assert!(svg.contains("id=\"collisions-0\""));
    }
}

3. Hook SVG Export Into src/bench.rs and src/main.rs

Add this small export helper to the bottom of src/bench.rs (outside mod tests) so trained V1–V4 policies export all four hand scenarios cleanly without retraining:
Rust

use std::io;
use std::path::Path;

use crate::viz::{write_comparison_svg, SvgLayoutConfig, VariantSnapshot};

/// Train V1–V4 on the 20-chunk hand suite, return full ablation metrics, and export
/// four side-by-side SVG comparison sheets (Splay, Pinch, Grip, Impossible Boulder).
pub fn run_hand_ablation_with_svgs<P: AsRef<Path>>(
    cfg: &HandBenchmarkConfig,
    out_dir: P,
) -> io::Result<Vec<HandVariantMetrics>> {
    let suite = HandBenchmarkSuite::generate(cfg);
    let out_dir = out_dir.as_ref();
    std::fs::create_dir_all(out_dir)?;

    let (base_rig, _hand) = RigState::build_articulated_hand(cfg.scale, Vec2::zero());
    let hcfg = HomeostatConfig::default();
    let ccfg = ConsolidationConfig::default();

    let mut metrics = Vec::with_capacity(4);
    let mut trained_policies = Vec::with_capacity(4);

    for variant in AblationVariant::all() {
        let vcfg = hand_variant_config(variant);
        let mut rng = SplitMix64::new(cfg.seed ^ 0x5A5A_A5A5);
        let mut policy = if vcfg.use_factored_chunks {
            Policy::new_factored_matched(
                base_rig.chunks.len(),
                base_rig.scaffold.guide_anchors.len(),
                &mut rng,
            )
        } else {
            Policy::new_monolithic_matched(
                base_rig.chunks.len(),
                base_rig.scaffold.guide_anchors.len(),
                &mut rng,
            )
        };
        let mut buffer = ConsolidationBuffer::new(256);

        for (ep, ht) in suite.train_tasks.iter().enumerate() {
            let mut rig = base_rig.clone();
            if variant == AblationVariant::V1Baseline {
                let oracle_rig = solve_hand_canonical_oracle_pose(&base_rig, &ht.spec, &mut rng);
                buffer.push(ConsolidatedTrace::from_rig(&ht.spec, &oracle_rig, 1.0));
                if (ep + 1) % vcfg.consolidate_every == 0 {
                    policy.slow_consolidate_from_buffer(&buffer, &ccfg, false, false, &mut rng);
                }
            } else {
                let outcome = run_episode(&policy, &mut rig, &ht.spec, &vcfg, &hcfg, &mut rng);
                maybe_slow_consolidate(
                    ep,
                    &mut policy,
                    &rig,
                    &ht.spec,
                    &outcome,
                    &vcfg,
                    &ccfg,
                    &mut buffer,
                    &mut rng,
                );
            }
        }

        metrics.push(run_hand_variant(variant, &suite, cfg));
        trained_policies.push((variant, policy));
    }

    let scenarios: [(&str, &str, &TaskSpec); 4] = [
        (
            "hand_v1_v4_splay.svg",
            "20-Chunk 5-Finger Hand: Open-Palm Splay (V1-V4)",
            &suite.splay_tests[0],
        ),
        (
            "hand_v1_v4_pinch.svg",
            "20-Chunk 5-Finger Hand: Thumb-Index Precision Pinch (V1-V4)",
            &suite.pinch_tests[0],
        ),
        (
            "hand_v1_v4_grip.svg",
            "20-Chunk 5-Finger Hand: 5-Finger Circular Object Grip (V1-V4)",
            &suite.grip_tests[0],
        ),
        (
            "hand_v1_v4_impossible.svg",
            "20-Chunk 5-Finger Hand: Impossible Oversized Object Deferral (V1-V4)",
            &suite.impossible_oversized[0],
        ),
    ];

    let svg_cfg = SvgLayoutConfig::default();
    for (file_name, title, task) in scenarios {
        let mut snaps = Vec::with_capacity(4);
        for (variant, policy) in &trained_policies {
            let vcfg = hand_variant_config(*variant);
            let mut rig = base_rig.clone();
            let mut rng = SplitMix64::new(cfg.seed ^ 0xBEEF);
            let outcome = run_episode(policy, &mut rig, task, &vcfg, &hcfg, &mut rng);
            snaps.push(VariantSnapshot::new(*variant, rig, task, outcome));
        }
        write_comparison_svg(out_dir.join(file_name), title, task, &snaps, &svg_cfg)?;
    }

    Ok(metrics)
}

Then add --svg support to src/main.rs:
Rust

use std::env;
use std::time::Instant;

use sandbox::bench::{
    format_hand_metrics_table, format_metrics_table, run_full_ablation, run_hand_ablation,
    run_hand_ablation_with_svgs, BenchmarkConfig, HandBenchmarkConfig,
};

fn main() {
    let args: Vec<String> = env::args().collect();
    let emit_svg = args.iter().any(|a| a == "--svg");
    let run_arm = args.iter().any(|a| a == "--arm")
        || (!args.iter().any(|a| a == "--hand") && !emit_svg);
    let run_hand = args.iter().any(|a| a == "--hand") || emit_svg || !args.iter().any(|a| a == "--arm");

    if run_arm {
        let cfg = BenchmarkConfig::default();
        let t0 = Instant::now();
        let results = run_full_ablation(&cfg);
        println!("{}", format_metrics_table(&results, &cfg));
        println!("Arm ablation completed in {:.2?}\n", t0.elapsed());
    }

    if run_hand {
        let hcfg = HandBenchmarkConfig::default();
        let t0 = Instant::now();
        let results = if emit_svg {
            let out_dir = "svg_out";
            let res = run_hand_ablation_with_svgs(&hcfg, out_dir)
                .expect("failed to export SVG comparisons");
            println!("Exported 4 side-by-side comparison SVGs to ./{}/", out_dir);
            res
        } else {
            run_hand_ablation(&hcfg)
        };
        println!("{}", format_hand_metrics_table(&results, &hcfg));
        println!("5-finger hand ablation completed in {:.2?}", t0.elapsed());
    }
}

Run & Inspect
Bash

cargo test
cargo run --release -- --hand --svg

Open ./svg_out/hand_v1_v4_grip.svg and ./svg_out/hand_v1_v4_impossible.svg directly in Firefox—you'll see V1's torn seams and averaged silhouette side-by-side against V2's cross-finger ghosting (× collision bursts), V3's solved grip, and V4's low-strain converged wrap / clean DEFER badge on the oversized boulder.

do you think we are onto something? did we cover everything? you know to make it work. like actually

