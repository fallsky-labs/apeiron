//! Wall #2 unsupervised rig discovery and degraded-sensor black-box stress tests.

use std::collections::{HashMap, HashSet, VecDeque};
use std::f64::consts::{PI, SQRT_2};
use std::fmt::Write;

use crate::bench::{audit_rig_physics, HandBenchmarkConfig, HandBenchmarkSuite, HandTaskKind};
use crate::homeostat::{HomeostatConfig, HomeostatState, Regime};
use crate::idm::{
    run_motor_babbling, sample_hand_babble_task, BabbleConfig, ChunkFrame, ChunkWorldSurrogate,
    DifferentialNoiseFilter, DirectChunkIdm, LearnedIdm, LoopSchedule, TransitionBuffer,
};
use crate::math::{closest_points_segments, wrap_angle, SplitMix64, Vec2, EPS};
use crate::policy::{ConsolidationBuffer, ConsolidationConfig, Policy};
use crate::rig::{
    ChunkEnd, CollisionRule, MacroScaffold, MicroChunk, OverlapTiePoint, RigState, TaskSpec,
};
use crate::senses::{
    evaluate_black_box, BlackBoxReport, BlackBoxVerifier, SenseSwitches, SenseWeights,
    SENSORY_DIFF_DIM,
};
use crate::solver::{
    maybe_update_black_box_learners, run_episode, select_high_strain_chunks,
    sync_scaffold_to_chunks, AblationVariant, BlackBoxArm, BlackBoxSolverConfig, VariantConfig,
};

// ============================================================================
// Frontier 1 — Wall #2: Unsupervised Chunk, Tie-Point & Invariant Discovery
// ============================================================================

/// Configuration for generating an unlabeled 2D landmark motion stream.
#[derive(Clone, Copy, Debug)]
pub struct MotionStreamConfig {
    pub num_frames: usize,
    pub sigma_obs: f64,
    pub root_sway_rad: f64,
    pub seed: u64,
}

impl Default for MotionStreamConfig {
    fn default() -> Self {
        Self {
            num_frames: 500,
            sigma_obs: 0.0,
            root_sway_rad: 0.35,
            seed: 2026_2002,
        }
    }
}

/// Raw unlabeled landmark trajectories: `frames[t][landmark_id] = Vec2`.
#[derive(Clone, Debug)]
pub struct MotionStream {
    pub frames: Vec<Vec<Vec2>>,
}

/// Post-hoc evaluation map held strictly outside the discovery algorithm.
#[derive(Clone, Debug)]
pub struct DiscoveryEvalGroundTruth {
    /// Permutation mapping canonical GT landmark id -> shuffled unlabeled landmark id.
    pub gt_lm_to_obs: Vec<usize>,
    /// Undirected rigid edges in shuffled landmark space, keyed as `(min, max)`.
    pub gt_edges: Vec<(usize, usize)>,
    /// Target length of each GT chunk `i`.
    pub gt_lengths: Vec<f64>,
    /// Pair of GT chunk ids `(chunk_a, chunk_b)` for each GT tie-point.
    pub gt_tie_pairs: Vec<(usize, usize)>,
    /// Ground-truth `[min_rel_angle, max_rel_angle]` for each GT tie-point.
    pub gt_tie_bounds: Vec<(f64, f64)>,
    /// GT chunk index `i` -> shuffled landmark pair `(parent_lm, child_lm)`.
    pub gt_chunk_landmarks: Vec<(usize, usize)>,
    /// Shuffled landmark id of the true root anchor.
    pub gt_root_lm: usize,
}

/// Returns `true` when every non-ignored chunk pair clears its capsule collision radius.
fn is_collision_free_fk(
    rig: &RigState,
    chunk_prox_lm: &[usize],
    chunk_dist_lm: &[usize],
    pts: &[Vec2],
) -> bool {
    let n = rig.chunks.len();
    for i in 0..n {
        let a0 = pts[chunk_prox_lm[i]];
        let a1 = pts[chunk_dist_lm[i]];
        let ri = rig.chunks[i].radius;
        for j in (i + 1)..n {
            let CollisionRule::Collide { extra_margin, .. } = rig.collision_rule(i, j) else {
                continue;
            };
            let b0 = pts[chunk_prox_lm[j]];
            let b1 = pts[chunk_dist_lm[j]];
            let (s, t) = closest_points_segments(a0, a1, b0, b1);
            let p = a0 + (a1 - a0) * s;
            let q = b0 + (b1 - b0) * t;
            if (p - q).norm() < ri + rig.chunks[j].radius + extra_margin {
                return false;
            }
        }
    }
    true
}

/// Extract unique anatomical vertices of `rig` and record `num_frames` valid FK motions
/// with shuffled landmark indices and optional Gaussian observation noise.
pub fn record_unlabeled_motion_stream(
    hidden_rig: &RigState,
    cfg: &MotionStreamConfig,
) -> (MotionStream, DiscoveryEvalGroundTruth) {
    let n_chunks = hidden_rig.chunks.len();
    let n_lm = n_chunks + 1;
    let mut rng = SplitMix64::new(cfg.seed);

    // Build canonical landmark ids: 0 = root_pin, chunk_distal_lm[c] = unique distal vertex.
    let mut chunk_prox_lm = vec![0usize; n_chunks];
    let mut chunk_dist_lm = vec![0usize; n_chunks];
    let mut next_lm = 1usize;
    for &c in &hidden_rig.topo_order {
        if let Some(p) = hidden_rig.parent_chunk[c] {
            chunk_prox_lm[c] = chunk_dist_lm[p];
        } else {
            chunk_prox_lm[c] = 0;
        }
        chunk_dist_lm[c] = next_lm;
        next_lm += 1;
    }
    assert_eq!(
        next_lm, n_lm,
        "hidden rig must form a tree: got {next_lm} landmarks for {n_chunks} chunks"
    );

    // Build random Fisher-Yates permutation so discovery cannot assume any index ordering.
    let mut gt_lm_to_obs: Vec<usize> = (0..n_lm).collect();
    for i in (1..n_lm).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        gt_lm_to_obs.swap(i, j);
    }

    // Index tie-point bounds by child chunk id for FK sampling.
    let mut child_bounds: Vec<Option<(f64, f64)>> = vec![None; n_chunks];
    for tie in &hidden_rig.ties {
        let child = if hidden_rig.chunk_depth[tie.chunk_a] <= hidden_rig.chunk_depth[tie.chunk_b] {
            tie.chunk_b
        } else {
            tie.chunk_a
        };
        child_bounds[child] = Some((tie.min_rel_angle, tie.max_rel_angle));
    }

    let root_chunk = hidden_rig.topo_order[0];
    let root_rest_dir = hidden_rig.rest_chunks[root_chunk].1 - hidden_rig.rest_chunks[root_chunk].0;
    let root_base_angle = root_rest_dir.angle();
    let root_pos = hidden_rig.scaffold.root_pin;

    let mut frames = Vec::with_capacity(cfg.num_frames);
    let mut world_angles = vec![0.0; n_chunks];
    let mut canonical_pts = vec![Vec2::zero(); n_lm];
    let max_attempts = cfg.num_frames.saturating_mul(64).max(cfg.num_frames);
    let mut attempts = 0usize;

    while frames.len() < cfg.num_frames {
        attempts += 1;
        canonical_pts[0] = root_pos;
        for &c in &hidden_rig.topo_order {
            let angle = if let Some(p) = hidden_rig.parent_chunk[c] {
                let (lo, hi) = child_bounds[c].unwrap_or((-0.5, 0.5));
                let rel = rng.uniform(lo, hi);
                wrap_angle(world_angles[p] + rel)
            } else {
                wrap_angle(root_base_angle + rng.uniform(-cfg.root_sway_rad, cfg.root_sway_rad))
            };
            world_angles[c] = angle;
            let len = hidden_rig.chunks[c].target_len;
            let step = Vec2::new(angle.cos(), angle.sin()) * len;
            let p_lm = chunk_prox_lm[c];
            let d_lm = chunk_dist_lm[c];
            canonical_pts[d_lm] = canonical_pts[p_lm] + step;
        }

        // Keep only physically valid (non-self-penetrating) configurations unless the
        // attempt budget is exhausted on an unusually constrained rig.
        if attempts < max_attempts
            && !is_collision_free_fk(hidden_rig, &chunk_prox_lm, &chunk_dist_lm, &canonical_pts)
        {
            continue;
        }

        let mut frame = vec![Vec2::zero(); n_lm];
        for (gt_id, &pos) in canonical_pts.iter().enumerate() {
            let obs_id = gt_lm_to_obs[gt_id];
            let noisy = if cfg.sigma_obs > 0.0 {
                pos + rng.gaussian_vec2(cfg.sigma_obs)
            } else {
                pos
            };
            frame[obs_id] = noisy;
        }
        frames.push(frame);
    }

    let gt_chunk_landmarks: Vec<(usize, usize)> = (0..n_chunks)
        .map(|c| {
            (
                gt_lm_to_obs[chunk_prox_lm[c]],
                gt_lm_to_obs[chunk_dist_lm[c]],
            )
        })
        .collect();
    let gt_edges: Vec<(usize, usize)> = gt_chunk_landmarks
        .iter()
        .map(|&(u, v)| canonical_edge(u, v))
        .collect();
    let gt_lengths: Vec<f64> = hidden_rig.chunks.iter().map(|c| c.target_len).collect();
    let gt_tie_pairs: Vec<(usize, usize)> = hidden_rig
        .ties
        .iter()
        .map(|t| (t.chunk_a, t.chunk_b))
        .collect();
    let gt_tie_bounds: Vec<(f64, f64)> = hidden_rig
        .ties
        .iter()
        .map(|t| (t.min_rel_angle, t.max_rel_angle))
        .collect();
    let gt_root_lm = gt_lm_to_obs[0];

    (
        MotionStream { frames },
        DiscoveryEvalGroundTruth {
            gt_lm_to_obs,
            gt_edges,
            gt_lengths,
            gt_tie_pairs,
            gt_tie_bounds,
            gt_chunk_landmarks,
            gt_root_lm,
        },
    )
}

#[inline]
fn canonical_edge(u: usize, v: usize) -> (usize, usize) {
    if u < v {
        (u, v)
    } else {
        (v, u)
    }
}

/// Hyperparameters for unsupervised kinematic & invariant discovery.
#[derive(Clone, Copy, Debug)]
pub struct DiscoveryConfig {
    /// Minimum rigidity std threshold for clean (zero-noise) motion streams.
    pub min_rigidity_tol: f64,
    /// Multiplier over estimated distance noise floor (`sqrt(2) * sigma_obs`).
    pub noise_floor_mult: f64,
    /// Finite-sample angle bound safety margin when observations are clean.
    pub angle_margin_clean: f64,
    /// Lower/upper tail quantile used when observations carry sensor noise.
    pub noisy_angle_quantile: f64,
    /// Upper cap on generic mass/radius defaults relative to discovered bone length.
    pub radius_ratio: f64,
}

impl Default for DiscoveryConfig {
    fn default() -> Self {
        Self {
            min_rigidity_tol: 2.0e-3,
            noise_floor_mult: 3.5,
            angle_margin_clean: 0.008,
            noisy_angle_quantile: 0.012,
            radius_ratio: 0.11,
        }
    }
}

/// Output of unsupervised structure, tie-point, and invariant discovery.
#[derive(Clone, Debug)]
pub struct DiscoveredRig {
    pub rig: RigState,
    /// Directed landmark edge `(parent_lm, child_lm)` for each discovered chunk `i`.
    pub chunk_landmarks: Vec<(usize, usize)>,
    pub root_landmark: usize,
    pub est_obs_sigma: f64,
    pub rigidity_threshold: f64,
}

struct UnionFind {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
        }
    }

    fn find(&mut self, x: usize) -> usize {
        if self.parent[x] != x {
            self.parent[x] = self.find(self.parent[x]);
        }
        self.parent[x]
    }

    fn union(&mut self, a: usize, b: usize) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }
        match self.rank[ra].cmp(&self.rank[rb]) {
            std::cmp::Ordering::Less => self.parent[ra] = rb,
            std::cmp::Ordering::Greater => self.parent[rb] = ra,
            std::cmp::Ordering::Equal => {
                self.parent[rb] = ra;
                self.rank[ra] += 1;
            }
        }
        true
    }
}

#[derive(Clone, Copy)]
struct PairStats {
    u: usize,
    v: usize,
    mean_d: f64,
    std_d: f64,
}

fn sorted_quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn circular_mean(angles: &[f64]) -> f64 {
    let mut sx = 0.0;
    let mut sy = 0.0;
    for &a in angles {
        sx += a.cos();
        sy += a.sin();
    }
    sy.atan2(sx)
}

/// Empirical default collision clearance prior as a fraction of mean chunk length.
/// Chosen high enough that close non-adjacent pairs are capped downward by observed `d_min(i, j)`
/// rather than systematically underestimating thick distal segments.
const PRIOR_RADIUS_MEAN_LEN_FRAC: f64 = 0.16;
/// Safety multiplier applied when capping a pair's clearance below its observed minimum
/// segment-to-segment distance `d_min(i, j)`.
const EMPIRICAL_CLEARANCE_SAFETY: f64 = 0.95;
/// Minimum absolute separation below which non-adjacent segments are treated as overlapping
/// or hub-converging rays and excluded from self-collision repulsion.
const NEAR_ZERO_DIST_MIN: f64 = 0.015;
/// Multiplier over estimated landmark noise sigma for the near-zero overlap gate.
const NEAR_ZERO_SIGMA_MULT: f64 = 3.0;
/// Upper cap on the near-zero overlap gate as a fraction of mean chunk length.
const NEAR_ZERO_LEN_FRAC: f64 = 0.15;
/// Default repulsion stiffness scale for empirically validated non-adjacent colliding pairs.
const EMPIRICAL_COLLISION_STIFFNESS: f64 = 1.5;

/// Infer per-pair collision rules strictly from observed segment-to-segment distances in `stream`.
///
/// - Adjacent chunks and siblings sharing the same parent pivot stay `CollisionRule::Ignore`.
/// - Non-adjacent pairs observed within `near_zero_tol` (overlapping or hub-converging rays)
///   are marked `CollisionRule::Ignore`.
/// - Non-adjacent pairs whose observed minimum separation `d_min(i, j)` falls below the generic
///   `r_i + r_j` clearance have their effective clearance capped at `0.95 * d_min(i, j)`.
/// - When `est_obs_sigma` indicates sensor noise, a low tail quantile (`noisy_quantile`) is used
///   instead of the single smallest noisy frame to avoid extreme-value downward bias.
/// - Truly separated pairs retain their full default `r_i + r_j` exclusion.
fn infer_empirical_collision_rules(
    rig: &mut RigState,
    stream: &MotionStream,
    chunk_landmarks: &[(usize, usize)],
    est_obs_sigma: f64,
    noisy_quantile: f64,
    mean_len: f64,
) {
    let n_chunks = rig.chunks.len();
    let n_frames = stream.frames.len();
    let use_noisy_quantile = est_obs_sigma > 2.0e-4 && n_frames >= 10;
    let mut d_min = vec![f64::INFINITY; n_chunks * n_chunks];
    let mut dists = Vec::with_capacity(if use_noisy_quantile { n_frames } else { 0 });

    for (i, &(pi, ci)) in chunk_landmarks.iter().enumerate() {
        for (j, &(pj, cj)) in chunk_landmarks.iter().enumerate().skip(i + 1) {
            if rig.is_adjacent(i, j) {
                continue;
            }
            let idx = i * n_chunks + j;
            if use_noisy_quantile {
                dists.clear();
                for frame in &stream.frames {
                    let a0 = frame[pi];
                    let a1 = frame[ci];
                    let b0 = frame[pj];
                    let b1 = frame[cj];
                    let (s, t) = closest_points_segments(a0, a1, b0, b1);
                    let p = a0 + (a1 - a0) * s;
                    let q = b0 + (b1 - b0) * t;
                    dists.push((p - q).norm());
                }
                dists.sort_by(f64::total_cmp);
                d_min[idx] = sorted_quantile(&dists, noisy_quantile);
            } else {
                let mut best = f64::INFINITY;
                for frame in &stream.frames {
                    let a0 = frame[pi];
                    let a1 = frame[ci];
                    let b0 = frame[pj];
                    let b1 = frame[cj];
                    let (s, t) = closest_points_segments(a0, a1, b0, b1);
                    let p = a0 + (a1 - a0) * s;
                    let q = b0 + (b1 - b0) * t;
                    let d = (p - q).norm();
                    if d < best {
                        best = d;
                    }
                }
                d_min[idx] = best;
            }
        }
    }

    let near_zero_tol = NEAR_ZERO_DIST_MIN
        .max(NEAR_ZERO_SIGMA_MULT * est_obs_sigma)
        .min(NEAR_ZERO_LEN_FRAC * mean_len.max(EPS));

    // Identify shared-pivot siblings first (always Ignore).
    let mut is_sibling = vec![false; n_chunks * n_chunks];
    for i in 0..n_chunks {
        for j in (i + 1)..n_chunks {
            if rig.parent_chunk[i].is_some() && rig.parent_chunk[i] == rig.parent_chunk[j] {
                is_sibling[i * n_chunks + j] = true;
            }
        }
    }

    for i in 0..n_chunks {
        for j in (i + 1)..n_chunks {
            if rig.is_adjacent(i, j) {
                continue;
            }
            if is_sibling[i * n_chunks + j] {
                rig.set_collision_rule(i, j, CollisionRule::Ignore);
                continue;
            }
            let dm = d_min[i * n_chunks + j];
            let r_sum = rig.chunks[i].radius + rig.chunks[j].radius;
            if dm <= near_zero_tol {
                rig.set_collision_rule(i, j, CollisionRule::Ignore);
            } else if dm < r_sum {
                let capped_clearance = EMPIRICAL_CLEARANCE_SAFETY * dm;
                rig.set_collision_rule(
                    i,
                    j,
                    CollisionRule::Collide {
                        extra_margin: capped_clearance - r_sum,
                        stiffness_scale: EMPIRICAL_COLLISION_STIFFNESS,
                    },
                );
            } else {
                rig.set_collision_rule(
                    i,
                    j,
                    CollisionRule::Collide {
                        extra_margin: 0.0,
                        stiffness_scale: EMPIRICAL_COLLISION_STIFFNESS,
                    },
                );
            }
        }
    }
}

/// Discover a complete `RigState` solely from unlabeled 2D point-cloud trajectories.
///
/// # Panics
/// Panics if `stream.frames` is empty, has fewer than 3 landmarks, or has inconsistent frame sizes.
pub fn discover_rig_from_stream(stream: &MotionStream, cfg: &DiscoveryConfig) -> DiscoveredRig {
    let n_frames = stream.frames.len();
    assert!(n_frames >= 2, "discovery requires at least 2 motion frames");
    let n_lm = stream.frames[0].len();
    assert!(n_lm >= 3, "discovery requires at least 3 landmarks");
    for (t, f) in stream.frames.iter().enumerate() {
        assert_eq!(
            f.len(),
            n_lm,
            "frame {t} has {} landmarks, expected {n_lm}",
            f.len()
        );
    }

    // 1. Pairwise distance mean/std across frames using Welford's online variance.
    let n_pairs = n_lm * (n_lm - 1) / 2;
    let mut pair_stats = Vec::with_capacity(n_pairs);
    for u in 0..n_lm {
        for v in (u + 1)..n_lm {
            let mut mean = 0.0;
            let mut m2 = 0.0;
            for (t, frame) in stream.frames.iter().enumerate() {
                let d = (frame[v] - frame[u]).norm();
                let delta = d - mean;
                mean += delta / ((t + 1) as f64);
                let delta2 = d - mean;
                m2 += delta * delta2;
            }
            let var = m2 / ((n_frames - 1) as f64);
            pair_stats.push(PairStats {
                u,
                v,
                mean_d: mean,
                std_d: var.max(0.0).sqrt(),
            });
        }
    }

    // 2. Estimate observation noise floor from the M-1 lowest-variance candidate edges.
    let mut stds: Vec<f64> = pair_stats.iter().map(|p| p.std_d).collect();
    stds.sort_by(f64::total_cmp);
    let tree_edges = n_lm - 1;
    let est_dist_noise = stds[tree_edges / 2];
    let est_obs_sigma = est_dist_noise / SQRT_2;
    let rigidity_threshold = cfg
        .min_rigidity_tol
        .max(cfg.noise_floor_mult * est_dist_noise);

    // 3. Shortest-spanning rigid graph (MST sorted by mean length ascending inside rigid gate).
    //    This prunes transitive near-rigid chords (e.g. root_pin -> metacarpal_end) automatically.
    let mut rigid_candidates: Vec<PairStats> = pair_stats
        .iter()
        .copied()
        .filter(|p| p.std_d <= rigidity_threshold)
        .collect();
    rigid_candidates.sort_by(|a, b| {
        a.mean_d
            .total_cmp(&b.mean_d)
            .then_with(|| a.std_d.total_cmp(&b.std_d))
    });

    let mut uf = UnionFind::new(n_lm);
    let mut mst_edges: Vec<PairStats> = Vec::with_capacity(tree_edges);
    for edge in rigid_candidates {
        if uf.union(edge.u, edge.v) {
            mst_edges.push(edge);
            if mst_edges.len() == tree_edges {
                break;
            }
        }
    }
    if mst_edges.len() < tree_edges {
        let mut fallback = pair_stats;
        fallback.sort_by(|a, b| {
            a.std_d
                .total_cmp(&b.std_d)
                .then_with(|| a.mean_d.total_cmp(&b.mean_d))
        });
        for edge in fallback {
            if uf.union(edge.u, edge.v) {
                mst_edges.push(edge);
                if mst_edges.len() == tree_edges {
                    break;
                }
            }
        }
    }

    // 4. Root anchor invariant: landmark with minimal spatial position variance across frames.
    let mut lm_means = vec![Vec2::zero(); n_lm];
    for frame in &stream.frames {
        for (u, &p) in frame.iter().enumerate() {
            lm_means[u] += p;
        }
    }
    for m in &mut lm_means {
        *m = *m / (n_frames as f64);
    }

    let mut root_landmark = 0usize;
    let mut best_var = f64::INFINITY;
    for (u, &mu) in lm_means.iter().enumerate() {
        let var: f64 = stream
            .frames
            .iter()
            .map(|f| (f[u] - mu).norm_sq())
            .sum::<f64>()
            / (n_frames as f64);
        if var < best_var {
            best_var = var;
            root_landmark = u;
        }
    }
    let root_pin = lm_means[root_landmark];

    // 5. BFS from root_landmark to orient edges & reconstruct chunks and parent-child topology.
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_lm];
    for e in &mst_edges {
        adj[e.u].push((e.v, e.mean_d));
        adj[e.v].push((e.u, e.mean_d));
    }

    let mut visited = vec![false; n_lm];
    let mut q = VecDeque::new();
    visited[root_landmark] = true;
    q.push_back(root_landmark);

    let mut chunk_landmarks: Vec<(usize, usize)> = Vec::with_capacity(tree_edges);
    let mut chunk_lengths: Vec<f64> = Vec::with_capacity(tree_edges);
    let mut incoming_chunk: Vec<Option<usize>> = vec![None; n_lm];
    let mut chunk_depth: Vec<usize> = Vec::with_capacity(tree_edges);
    let mut lm_depth = vec![0usize; n_lm];

    while let Some(u) = q.pop_front() {
        for &(v, mean_d) in &adj[u] {
            if !visited[v] {
                visited[v] = true;
                lm_depth[v] = lm_depth[u] + 1;
                let cid = chunk_landmarks.len();
                chunk_landmarks.push((u, v));
                chunk_lengths.push(mean_d);
                chunk_depth.push(lm_depth[u]);
                incoming_chunk[v] = Some(cid);
                q.push_back(v);
            }
        }
    }

    let n_chunks = chunk_landmarks.len();
    let mean_len = chunk_lengths.iter().sum::<f64>() / (n_chunks.max(1) as f64);

    // Compute subtree length sums for generic cantilevered static torque priors.
    let mut children_chunks = vec![Vec::new(); n_chunks];
    for (cid, &(p_lm, _)) in chunk_landmarks.iter().enumerate() {
        if let Some(p_cid) = incoming_chunk[p_lm] {
            children_chunks[p_cid].push(cid);
        }
    }
    let mut subtree_len = vec![0.0; n_chunks];
    for cid in (0..n_chunks).rev() {
        let mut s = chunk_lengths[cid];
        for &ch in &children_chunks[cid] {
            s += subtree_len[ch];
        }
        subtree_len[cid] = s;
    }

    // 6. Overlap tie-point invariants & empirical anatomical joint-angle bounds.
    let mut ties = Vec::with_capacity(n_chunks.saturating_sub(1));
    let mut mean_rel_angles = vec![0.0; n_chunks];
    let mut rel_angles = Vec::with_capacity(n_frames);
    let mut devs = Vec::with_capacity(n_frames);

    for (child_cid, &(pivot_lm, child_lm)) in chunk_landmarks.iter().enumerate() {
        let Some(parent_cid) = incoming_chunk[pivot_lm] else {
            continue;
        };
        let parent_lm = chunk_landmarks[parent_cid].0;
        rel_angles.clear();
        for frame in &stream.frames {
            let da = frame[pivot_lm] - frame[parent_lm];
            let db = frame[child_lm] - frame[pivot_lm];
            rel_angles.push(wrap_angle(db.angle() - da.angle()));
        }
        let mu = circular_mean(&rel_angles);
        mean_rel_angles[child_cid] = mu;

        devs.clear();
        for &th in &rel_angles {
            devs.push(wrap_angle(th - mu));
        }
        devs.sort_by(f64::total_cmp);

        let (lo_dev, hi_dev) = if est_obs_sigma > 2.0e-4 {
            let q = cfg.noisy_angle_quantile;
            (sorted_quantile(&devs, q), sorted_quantile(&devs, 1.0 - q))
        } else {
            (
                devs[0] - cfg.angle_margin_clean,
                devs[devs.len() - 1] + cfg.angle_margin_clean,
            )
        };

        let mut min_ang = wrap_angle(mu + lo_dev);
        let mut max_ang = wrap_angle(mu + hi_dev);
        if min_ang > max_ang {
            // Keep interval ordered cleanly inside (-PI, PI) if centered near the branch cut.
            min_ang = (mu + lo_dev).clamp(-PI + 1e-3, PI - 1e-3);
            max_ang = (mu + hi_dev).clamp(-PI + 1e-3, PI - 1e-3);
            if min_ang > max_ang {
                std::mem::swap(&mut min_ang, &mut max_ang);
            }
        }

        ties.push(OverlapTiePoint {
            chunk_a: parent_cid,
            end_a: ChunkEnd::Distal,
            chunk_b: child_cid,
            end_b: ChunkEnd::Proximal,
            min_rel_angle: min_ang,
            max_rel_angle: max_ang,
            max_torque: (18.0 * subtree_len[child_cid]).max(6.0),
        });
    }

    // 7. Reconstruct seam-clean anatomical rest pose via FK from circular-mean angles.
    let (r_p, r_c) = chunk_landmarks[0];
    let root_angles: Vec<f64> = stream
        .frames
        .iter()
        .map(|f| (f[r_c] - f[r_p]).angle())
        .collect();
    let root_mean_angle = circular_mean(&root_angles);

    let mut world_angles = vec![0.0; n_chunks];
    let mut chunks: Vec<MicroChunk> = Vec::with_capacity(n_chunks);
    for (cid, &(p_lm, _)) in chunk_landmarks.iter().enumerate() {
        let len = chunk_lengths[cid];
        let (start, ang) = if let Some(p_cid) = incoming_chunk[p_lm] {
            (
                chunks[p_cid].anchor_b,
                wrap_angle(world_angles[p_cid] + mean_rel_angles[cid]),
            )
        } else {
            (root_pin, root_mean_angle)
        };
        world_angles[cid] = ang;
        let end = start + Vec2::new(ang.cos(), ang.sin()) * len;
        let depth_taper = (1.0 - 0.12 * (chunk_depth[cid] as f64)).clamp(0.25, 1.0);
        let mass = (0.85 * (len / mean_len.max(EPS)) * depth_taper).clamp(0.14, 1.8);
        let radius = (cfg.radius_ratio * len)
            .max(PRIOR_RADIUS_MEAN_LEN_FRAC * mean_len)
            .clamp(0.055, 0.18);
        chunks.push(MicroChunk::new(cid, start, end, len, mass, radius));
    }

    // 8. Generic MacroScaffold guide anchors: root chunk + branching children + leaves.
    let mut guide_anchors = Vec::new();
    let is_branching = children_chunks.iter().any(|ch| ch.len() > 1);
    for (cid, ch) in children_chunks.iter().enumerate() {
        let is_root = cid == 0;
        let is_leaf = ch.is_empty();
        let is_mid_chain = !is_branching && cid == n_chunks / 2;
        let is_hub_child = chunk_landmarks[cid].0.eq(&chunk_landmarks[0].1) && is_branching;
        if is_root || is_leaf || is_mid_chain || is_hub_child {
            guide_anchors.push((cid, chunks[cid].midpoint()));
        }
    }

    let scaffold = MacroScaffold {
        root_pin,
        guide_anchors,
        global_scale: 1.0,
    };

    let mut rig = RigState::new(chunks, ties, scaffold);

    // 9. Strictly unsupervised empirical collision-margin discovery from observed motion frames.
    infer_empirical_collision_rules(
        &mut rig,
        stream,
        &chunk_landmarks,
        est_obs_sigma,
        cfg.noisy_angle_quantile,
        mean_len,
    );

    DiscoveredRig {
        rig,
        chunk_landmarks,
        root_landmark,
        est_obs_sigma,
        rigidity_threshold,
    }
}

/// Structural recovery accuracy against hidden ground truth.
#[derive(Clone, Copy, Debug)]
pub struct StructuralRecoveryMetrics {
    pub edge_precision: f64,
    pub edge_recall: f64,
    pub tie_precision: f64,
    pub tie_recall: f64,
    pub root_correct: bool,
    pub length_mae: f64,
    pub angle_bound_iou: f64,
    pub angle_bound_mae: f64,
    pub est_obs_sigma: f64,
    pub rigidity_threshold: f64,
}

fn interval_iou(a: (f64, f64), b: (f64, f64)) -> f64 {
    let inter = (a.1.min(b.1) - a.0.max(b.0)).max(0.0);
    let union = (a.1.max(b.1) - a.0.min(b.0)).max(EPS);
    (inter / union).clamp(0.0, 1.0)
}

/// Evaluate discovered topology and invariants against `DiscoveryEvalGroundTruth`.
pub fn evaluate_discovered_structure(
    disc: &DiscoveredRig,
    gt: &DiscoveryEvalGroundTruth,
) -> (StructuralRecoveryMetrics, HashMap<usize, usize>) {
    let gt_edge_map: HashMap<(usize, usize), usize> = gt
        .gt_edges
        .iter()
        .enumerate()
        .map(|(cid, &e)| (e, cid))
        .collect();
    let disc_edge_set: HashSet<(usize, usize)> = disc
        .chunk_landmarks
        .iter()
        .map(|&(u, v)| canonical_edge(u, v))
        .collect();

    let mut matched_edges = 0usize;
    let mut len_err_sum = 0.0;
    let mut gt_to_disc_chunk: HashMap<usize, usize> = HashMap::new();
    let mut disc_to_gt_chunk: HashMap<usize, usize> = HashMap::new();

    for (d_cid, &(u, v)) in disc.chunk_landmarks.iter().enumerate() {
        let key = canonical_edge(u, v);
        if let Some(&g_cid) = gt_edge_map.get(&key) {
            matched_edges += 1;
            len_err_sum += (disc.rig.chunks[d_cid].target_len - gt.gt_lengths[g_cid]).abs();
            gt_to_disc_chunk.insert(g_cid, d_cid);
            disc_to_gt_chunk.insert(d_cid, g_cid);
        }
    }

    let edge_precision = matched_edges as f64 / (disc.chunk_landmarks.len().max(1) as f64);
    let edge_recall = matched_edges as f64 / (gt.gt_edges.len().max(1) as f64);
    let length_mae = if matched_edges > 0 {
        len_err_sum / (matched_edges as f64)
    } else {
        f64::NAN
    };

    let gt_tie_map: HashMap<(usize, usize), (f64, f64)> = gt
        .gt_tie_pairs
        .iter()
        .zip(&gt.gt_tie_bounds)
        .map(|(&(a, b), &bnd)| (canonical_edge(a, b), bnd))
        .collect();

    let mut matched_ties = 0usize;
    let mut iou_sum = 0.0;
    let mut ang_mae_sum = 0.0;

    for tie in &disc.rig.ties {
        let (Some(&ga), Some(&gb)) = (
            disc_to_gt_chunk.get(&tie.chunk_a),
            disc_to_gt_chunk.get(&tie.chunk_b),
        ) else {
            continue;
        };
        let key = canonical_edge(ga, gb);
        if let Some(&gt_bnd) = gt_tie_map.get(&key) {
            matched_ties += 1;
            let disc_bnd = (tie.min_rel_angle, tie.max_rel_angle);
            iou_sum += interval_iou(disc_bnd, gt_bnd);
            ang_mae_sum += 0.5 * ((disc_bnd.0 - gt_bnd.0).abs() + (disc_bnd.1 - gt_bnd.1).abs());
        }
    }

    let tie_precision = matched_ties as f64 / (disc.rig.ties.len().max(1) as f64);
    let tie_recall = matched_ties as f64 / (gt.gt_tie_pairs.len().max(1) as f64);
    let _ = disc_edge_set;

    (
        StructuralRecoveryMetrics {
            edge_precision,
            edge_recall,
            tie_precision,
            tie_recall,
            root_correct: disc.root_landmark == gt.gt_root_lm,
            length_mae,
            angle_bound_iou: if matched_ties > 0 {
                iou_sum / (matched_ties as f64)
            } else {
                0.0
            },
            angle_bound_mae: if matched_ties > 0 {
                ang_mae_sum / (matched_ties as f64)
            } else {
                f64::NAN
            },
            est_obs_sigma: disc.est_obs_sigma,
            rigidity_threshold: disc.rigidity_threshold,
        },
        gt_to_disc_chunk,
    )
}

/// Remap a ground-truth `TaskSpec`'s chunk indices into a discovered rig's chunk indices.
fn remap_task_to_discovered(
    task: &TaskSpec,
    gt_to_disc: &HashMap<usize, usize>,
) -> Option<TaskSpec> {
    let mut remapped = task.clone();
    for pt in &mut remapped.intent.point_targets {
        pt.chunk_id = *gt_to_disc.get(&pt.chunk_id)?;
    }
    for pinch in &mut remapped.intent.pinch_targets {
        pinch.chunk_a = *gt_to_disc.get(&pinch.chunk_a)?;
        pinch.chunk_b = *gt_to_disc.get(&pinch.chunk_b)?;
    }
    if let Some(grip) = &mut remapped.intent.object_grip {
        let mut mapped = Vec::with_capacity(grip.contact_chunks.len());
        for &(cid, end) in &grip.contact_chunks {
            mapped.push((*gt_to_disc.get(&cid)?, end));
        }
        grip.contact_chunks = mapped;
    }
    Some(remapped)
}

/// Copy a discovered rig's solved endpoint pose back into a clean GT rig for honest auditing.
fn copy_pose_to_gt_rig(
    gt_base: &RigState,
    disc_solved: &RigState,
    gt_to_disc: &HashMap<usize, usize>,
) -> RigState {
    let mut probe = gt_base.clone();
    for (g_cid, &d_cid) in gt_to_disc {
        probe.chunks[*g_cid].anchor_a = disc_solved.chunks[d_cid].anchor_a;
        probe.chunks[*g_cid].anchor_b = disc_solved.chunks[d_cid].anchor_b;
    }
    probe
}

/// Closed-loop task-solving comparison between GT rig and Discovered rig.
#[derive(Clone, Copy, Debug)]
pub struct ClosedLoopTaskEval {
    pub tasks_tested: usize,
    pub gt_hard_pass_pct: f64,
    pub gt_mean_seam: f64,
    pub gt_mean_col: f64,
    pub disc_hard_pass_pct: f64,
    pub disc_mean_seam: f64,
    pub disc_mean_col: f64,
    pub disc_fail_seam: usize,
    pub disc_fail_angle: usize,
    pub disc_fail_col: usize,
    pub disc_fail_objpen: usize,
    pub disc_fail_closure: usize,
    pub disc_fail_reach: usize,
}

fn eval_rig_pair_on_tasks(
    gt_base: &RigState,
    disc: &DiscoveredRig,
    gt_to_disc: &HashMap<usize, usize>,
    tasks: &[TaskSpec],
    max_fast_steps: usize,
    fast_lr: f64,
    seed: u64,
) -> ClosedLoopTaskEval {
    let mut vcfg = VariantConfig::for_variant(AblationVariant::V4FullHomeostatic);
    vcfg.max_fast_steps = max_fast_steps;
    vcfg.fast_lr = fast_lr;
    vcfg.max_step_norm = 0.16;
    let hcfg = HomeostatConfig::default();

    let mut rng_gt = SplitMix64::new(seed);
    let mut rng_disc = SplitMix64::new(seed);
    let gt_pol = Policy::new_factored_matched(
        gt_base.chunks.len(),
        gt_base.scaffold.guide_anchors.len(),
        &mut rng_gt,
    );
    let disc_pol = Policy::new_factored_matched(
        disc.rig.chunks.len(),
        disc.rig.scaffold.guide_anchors.len(),
        &mut rng_disc,
    );

    let mut gt_pass = 0usize;
    let mut gt_seam = 0.0;
    let mut gt_col = 0.0;
    let mut disc_pass = 0usize;
    let mut disc_seam = 0.0;
    let mut disc_col = 0.0;
    let mut disc_fail_seam = 0usize;
    let mut disc_fail_angle = 0usize;
    let mut disc_fail_col = 0usize;
    let mut disc_fail_objpen = 0usize;
    let mut disc_fail_closure = 0usize;
    let mut disc_fail_reach = 0usize;
    let mut tested = 0usize;

    for task in tasks {
        let Some(d_task) = remap_task_to_discovered(task, gt_to_disc) else {
            continue;
        };
        tested += 1;

        let mut g_rig = gt_base.clone();
        run_episode(&gt_pol, &mut g_rig, task, &vcfg, &hcfg, &mut rng_gt);
        let g_audit = audit_rig_physics(&g_rig, task);
        if g_audit.hard_pass {
            gt_pass += 1;
        }
        gt_seam += g_audit.mean_seam_gap;
        gt_col += g_audit.max_collision_pen;

        let mut d_rig = disc.rig.clone();
        run_episode(&disc_pol, &mut d_rig, &d_task, &vcfg, &hcfg, &mut rng_disc);
        let probe = copy_pose_to_gt_rig(gt_base, &d_rig, gt_to_disc);
        let d_audit = audit_rig_physics(&probe, task);
        if d_audit.hard_pass {
            disc_pass += 1;
        } else {
            if d_audit.max_seam_gap > 0.12 {
                disc_fail_seam += 1;
            }
            if d_audit.max_angle_excess > 0.14 {
                disc_fail_angle += 1;
            }
            if d_audit.max_collision_pen > 0.045 {
                disc_fail_col += 1;
            }
            if d_audit.object_pen_excess > 0.06 {
                disc_fail_objpen += 1;
            }
            if d_audit.closure_excess > 0.15 {
                disc_fail_closure += 1;
            }
            if d_audit.reach_excess > 0.25 {
                disc_fail_reach += 1;
            }
        }
        disc_seam += d_audit.mean_seam_gap;
        disc_col += d_audit.max_collision_pen;
    }

    let denom = tested.max(1) as f64;
    ClosedLoopTaskEval {
        tasks_tested: tested,
        gt_hard_pass_pct: 100.0 * (gt_pass as f64) / denom,
        gt_mean_seam: gt_seam / denom,
        gt_mean_col: gt_col / denom,
        disc_hard_pass_pct: 100.0 * (disc_pass as f64) / denom,
        disc_mean_seam: disc_seam / denom,
        disc_mean_col: disc_col / denom,
        disc_fail_seam,
        disc_fail_angle,
        disc_fail_col,
        disc_fail_objpen,
        disc_fail_closure,
        disc_fail_reach,
    }
}

/// One row of the `--wall2` benchmark suite.
#[derive(Clone, Debug)]
pub struct Wall2Row {
    pub rig_label: &'static str,
    pub sigma_obs: f64,
    pub num_frames: usize,
    pub struct_metrics: StructuralRecoveryMetrics,
    pub task_eval: ClosedLoopTaskEval,
}

/// Run the full Wall #2 benchmark across 6-chunk arm and 20-chunk hand at `sigma_obs` = 0.0 & 0.005.
pub fn run_wall2_benchmark() -> Vec<Wall2Row> {
    let disc_cfg = DiscoveryConfig::default();
    let arm_base = RigState::build_articulated_arm(6, 1.0, Vec2::zero());
    let (hand_base, _) = RigState::build_articulated_hand(1.0, Vec2::zero());

    let arm_suite = crate::bench::BenchmarkSuite::generate(&crate::bench::BenchmarkConfig {
        unseen_test_tasks: 20,
        ..crate::bench::BenchmarkConfig::default()
    });
    let hand_suite = HandBenchmarkSuite::generate(&HandBenchmarkConfig {
        test_per_category: 10,
        ..HandBenchmarkConfig::default()
    });
    let mut hand_tasks = Vec::with_capacity(30);
    hand_tasks.extend_from_slice(&hand_suite.splay_tests);
    hand_tasks.extend_from_slice(&hand_suite.pinch_tests);
    hand_tasks.extend_from_slice(&hand_suite.grip_tests);

    let mut rows = Vec::with_capacity(4);
    for &sigma_obs in &[0.0_f64, 0.005_f64] {
        // 6-chunk articulated arm
        let arm_mcfg = MotionStreamConfig {
            num_frames: 500,
            sigma_obs,
            root_sway_rad: 0.45,
            seed: 2026_2100 + (sigma_obs * 10000.0) as u64,
        };
        let (arm_stream, arm_gt) = record_unlabeled_motion_stream(&arm_base, &arm_mcfg);
        let arm_disc = discover_rig_from_stream(&arm_stream, &disc_cfg);
        let (arm_sm, arm_map) = evaluate_discovered_structure(&arm_disc, &arm_gt);
        let arm_eval = eval_rig_pair_on_tasks(
            &arm_base,
            &arm_disc,
            &arm_map,
            &arm_suite.unseen_tasks,
            120,
            0.016,
            2026_3100,
        );
        rows.push(Wall2Row {
            rig_label: "6-Chunk Arm",
            sigma_obs,
            num_frames: arm_mcfg.num_frames,
            struct_metrics: arm_sm,
            task_eval: arm_eval,
        });

        // 20-chunk 5-finger branching hand
        let hand_mcfg = MotionStreamConfig {
            num_frames: 500,
            sigma_obs,
            root_sway_rad: 0.35,
            seed: 2026_2200 + (sigma_obs * 10000.0) as u64,
        };
        let (hand_stream, hand_gt) = record_unlabeled_motion_stream(&hand_base, &hand_mcfg);
        let hand_disc = discover_rig_from_stream(&hand_stream, &disc_cfg);
        let (hand_sm, hand_map) = evaluate_discovered_structure(&hand_disc, &hand_gt);
        let hand_eval = eval_rig_pair_on_tasks(
            &hand_base,
            &hand_disc,
            &hand_map,
            &hand_tasks,
            120,
            0.014,
            2026_3200,
        );
        rows.push(Wall2Row {
            rig_label: "20-Chunk Hand",
            sigma_obs,
            num_frames: hand_mcfg.num_frames,
            struct_metrics: hand_sm,
            task_eval: hand_eval,
        });
    }

    rows
}

/// Format the Wall #2 structural recovery & closed-loop solving tables.
pub fn format_wall2_table(rows: &[Wall2Row]) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "=== Wall #2: Unsupervised Chunk, Tie-Point & Invariant Discovery ==="
    );
    let _ = writeln!(
        out,
        "{:<14} | {:>5} | {:>6} | {:>6} | {:>6} | {:>6} | {:>4} | {:>7} | {:>7} | {:>7} | {:>6}",
        "Rig",
        "Sigma",
        "EdgeP",
        "EdgeR",
        "TieP",
        "TieR",
        "Root",
        "LenMAE",
        "AngIoU",
        "AngMAE",
        "EstSig"
    );
    let _ = writeln!(out, "{}", "-".repeat(104));
    for r in rows {
        let s = &r.struct_metrics;
        let _ = writeln!(
            out,
            "{:<14} | {:>5.3} | {:>5.1}% | {:>5.1}% | {:>5.1}% | {:>5.1}% | {:>4} | {:>7.4} | {:>7.3} | {:>7.4} | {:>6.4}",
            r.rig_label,
            r.sigma_obs,
            s.edge_precision * 100.0,
            s.edge_recall * 100.0,
            s.tie_precision * 100.0,
            s.tie_recall * 100.0,
            if s.root_correct { "YES" } else { "NO" },
            s.length_mae,
            s.angle_bound_iou,
            s.angle_bound_mae,
            s.est_obs_sigma
        );
    }

    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "=== Wall #2 Closed-Loop Solving (Audited on Hidden GT Physics) ==="
    );
    let _ = writeln!(
        out,
        "{:<14} | {:>5} | {:>5} | {:>9} | {:>8} | {:>8} | {:>10} | {:>8} | {:>8} | Fail(S/A/C/O/F/R)",
        "Rig",
        "Sigma",
        "Tasks",
        "GT Pass%",
        "GT Seam",
        "GT Col",
        "DiscPass%",
        "DiscSeam",
        "DiscCol"
    );
    let _ = writeln!(out, "{}", "-".repeat(118));
    for r in rows {
        let t = &r.task_eval;
        let fails = format!(
            "{}/{}/{}/{}/{}/{}",
            t.disc_fail_seam,
            t.disc_fail_angle,
            t.disc_fail_col,
            t.disc_fail_objpen,
            t.disc_fail_closure,
            t.disc_fail_reach
        );
        let _ = writeln!(
            out,
            "{:<14} | {:>5.3} | {:>5} | {:>8.1}% | {:>8.4} | {:>8.4} | {:>9.1}% | {:>8.4} | {:>8.4} | {}",
            r.rig_label,
            r.sigma_obs,
            t.tasks_tested,
            t.gt_hard_pass_pct,
            t.gt_mean_seam,
            t.gt_mean_col,
            t.disc_hard_pass_pct,
            t.disc_mean_seam,
            t.disc_mean_col,
            fails
        );
    }
    out
}

// ============================================================================
// Frontier 2 — Strict Noisy / Degraded-Sensor Black-Box Stress Test
// ============================================================================

/// Progressive sensory degradation level applied on every black-box verifier query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SensoryDegradation {
    /// Clean 19-D `BlackBoxVerifier` baseline.
    Level0Clean,
    /// Realistic encoder/force Gaussian noise on `chunk_diffs`, `chunk_violations`, and `v_total`.
    Level1Noisy,
    /// Partial observability: zeroed `closure_vec`/`com_offset_x`/`style_err`, quantized + noisy `reach_delta`, heavier `v_total` noise.
    Level2Degraded,
    /// Adversarial "Noisy-TV": L1 baseline noise + sporadic high-amplitude zero-mean sensory diff
    /// spikes (14% per chunk/eval) and occasional `v_total` outlier spikes (12% per eval).
    NoisyTvSpikes,
}

impl SensoryDegradation {
    pub fn label(self) -> &'static str {
        match self {
            Self::Level0Clean => "L0 Clean 19-D",
            Self::Level1Noisy => "L1 Noisy Sensors",
            Self::Level2Degraded => "L2 Partial+Quant",
            Self::NoisyTvSpikes => "L3 Noisy-TV Spikes",
        }
    }

    pub fn all() -> [Self; 4] {
        [
            Self::Level0Clean,
            Self::Level1Noisy,
            Self::Level2Degraded,
            Self::NoisyTvSpikes,
        ]
    }
}

/// Replay-gate and trust-region mode used for A/B testing inside `--noisy-bb`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HardeningMode {
    /// Default CLS-hardened replay buffer (3-regime noise gate) and trust-region clamping.
    ClsHardened,
    /// Unfiltered replay buffer and unconstrained Jacobian updates (baseline for Noisy-TV A/B).
    RawNoGateNoTr,
}

#[inline]
fn quantize(v: f64, step: f64) -> f64 {
    (v / step).round() * step
}

/// Apply sensory corruption to a `BlackBoxReport` strictly inside the verifier boundary.
pub fn corrupt_black_box_report(
    report: &mut BlackBoxReport,
    eps_tol: f64,
    level: SensoryDegradation,
    rng: &mut SplitMix64,
) {
    if level == SensoryDegradation::Level0Clean {
        return;
    }

    match level {
        SensoryDegradation::Level0Clean => {}
        SensoryDegradation::Level1Noisy => {
            for d in &mut report.chunk_diffs {
                d.prox_seam_gap += rng.gaussian_vec2(0.012);
                d.dist_seam_gap += rng.gaussian_vec2(0.012);
                d.len_error += rng.gaussian(0.010);
                d.parent_angle_ovf += rng.gaussian(0.020);
                d.com_offset_x += rng.gaussian(0.015);
                d.parent_torque_ovf += rng.gaussian(0.15);
                if d.collision_pen > 0.0 {
                    d.collision_pen = (d.collision_pen + rng.gaussian(0.008)).max(0.0);
                    let ang = d.collision_dir.angle() + rng.gaussian(0.08);
                    d.collision_dir = Vec2::new(ang.cos(), ang.sin());
                }
                d.reach_delta += rng.gaussian_vec2(0.015);
                d.grip_shell_err += rng.gaussian(0.012);
                d.closure_vec += rng.gaussian_vec2(0.020);
                for s in &mut d.style_err {
                    *s += rng.gaussian(0.010);
                }
            }
            for v in &mut report.chunk_violations {
                *v = (*v + rng.gaussian(0.015)).max(0.0);
            }
            report.v_total = (report.v_total + rng.gaussian(0.030)).max(0.0);
            report.excess_error = (report.v_total - eps_tol).max(0.0);
        }
        SensoryDegradation::Level2Degraded => {
            let q_step = 0.08;
            for d in &mut report.chunk_diffs {
                d.prox_seam_gap += rng.gaussian_vec2(0.015);
                d.dist_seam_gap += rng.gaussian_vec2(0.015);
                d.len_error += rng.gaussian(0.012);
                d.parent_angle_ovf += rng.gaussian(0.025);
                // Zero out global / privileged signals.
                d.com_offset_x = 0.0;
                d.closure_vec = Vec2::zero();
                d.style_err = [0.0; 3];
                d.parent_torque_ovf += rng.gaussian(0.20);
                if d.collision_pen > 0.0 {
                    d.collision_pen = (d.collision_pen + rng.gaussian(0.010)).max(0.0);
                    let ang = d.collision_dir.angle() + rng.gaussian(0.12);
                    d.collision_dir = Vec2::new(ang.cos(), ang.sin());
                }
                let rx = quantize(d.reach_delta.x, q_step) + rng.gaussian(0.025);
                let ry = quantize(d.reach_delta.y, q_step) + rng.gaussian(0.025);
                d.reach_delta = Vec2::new(rx, ry);
                d.grip_shell_err = quantize(d.grip_shell_err, 0.05) + rng.gaussian(0.018);
            }
            for v in &mut report.chunk_violations {
                *v = (*v + rng.gaussian(0.025)).max(0.0);
            }
            report.v_total = (report.v_total + rng.gaussian(0.060)).max(0.0);
            report.excess_error = (report.v_total - eps_tol).max(0.0);
        }
        SensoryDegradation::NoisyTvSpikes => {
            for (i, d) in report.chunk_diffs.iter_mut().enumerate() {
                // Realistic L1 baseline noise.
                d.prox_seam_gap += rng.gaussian_vec2(0.012);
                d.dist_seam_gap += rng.gaussian_vec2(0.012);
                d.len_error += rng.gaussian(0.010);
                d.parent_angle_ovf += rng.gaussian(0.020);
                d.com_offset_x += rng.gaussian(0.015);
                d.parent_torque_ovf += rng.gaussian(0.15);
                if d.collision_pen > 0.0 {
                    d.collision_pen = (d.collision_pen + rng.gaussian(0.008)).max(0.0);
                    let ang = d.collision_dir.angle() + rng.gaussian(0.08);
                    d.collision_dir = Vec2::new(ang.cos(), ang.sin());
                }
                d.reach_delta += rng.gaussian_vec2(0.015);
                d.grip_shell_err += rng.gaussian(0.012);
                d.closure_vec += rng.gaussian_vec2(0.020);
                for s in &mut d.style_err {
                    *s += rng.gaussian(0.010);
                }
                let mut v_i = report.chunk_violations[i] + rng.gaussian(0.015);

                // Sporadic high-amplitude zero-mean "Noisy-TV" stochastic spike (14% per chunk).
                if rng.next_f64() < 0.14 {
                    d.prox_seam_gap += rng.gaussian_vec2(0.95);
                    d.dist_seam_gap += rng.gaussian_vec2(0.95);
                    d.len_error += rng.gaussian(0.85);
                    d.parent_angle_ovf += rng.gaussian(1.10);
                    d.com_offset_x += rng.gaussian(0.75);
                    d.parent_torque_ovf += rng.gaussian(3.50);
                    d.collision_pen = (d.collision_pen + rng.gaussian(0.85)).max(0.0);
                    d.reach_delta += rng.gaussian_vec2(1.10);
                    d.grip_shell_err += rng.gaussian(0.85);
                    d.closure_vec += rng.gaussian_vec2(0.85);
                    for s in &mut d.style_err {
                        *s += rng.gaussian(0.55);
                    }
                    v_i += rng.gaussian(1.6).abs();
                }
                report.chunk_violations[i] = v_i.max(0.0);
            }
            let mut v_tot = report.v_total + rng.gaussian(0.030);
            // Occasional irreducible scalar outlier spike (12% per eval).
            if rng.next_f64() < 0.12 {
                v_tot += rng.uniform(2.0, 5.0);
            }
            report.v_total = v_tot.max(0.0);
            report.excess_error = (report.v_total - eps_tol).max(0.0);
        }
    }
}

/// Black-box verifier wrapper injecting deterministic per-query sensory degradation.
struct NoisyBlackBoxVerifier {
    switches: SenseSwitches,
    weights: SenseWeights,
    level: SensoryDegradation,
    call_count: usize,
}

impl NoisyBlackBoxVerifier {
    fn new(switches: SenseSwitches, weights: SenseWeights, level: SensoryDegradation) -> Self {
        Self {
            switches,
            weights,
            level,
            call_count: 0,
        }
    }

    fn evaluate(
        &mut self,
        rig: &RigState,
        task: &TaskSpec,
        rng: &mut SplitMix64,
    ) -> BlackBoxReport {
        self.call_count += 1;
        let mut rep = evaluate_black_box(rig, task, self.switches, &self.weights);
        let eps = if self.switches.satisficing_region {
            task.style.eps_tol
        } else {
            0.0
        };
        corrupt_black_box_report(&mut rep, eps, self.level, rng);
        rep
    }
}

#[inline]
fn clamp_vec_norm_local(v: Vec2, max_norm: f64) -> Vec2 {
    let n = v.norm();
    if n > max_norm && max_norm > 0.0 {
        v * (max_norm / n)
    } else {
        v
    }
}

#[inline]
fn rademacher_vec2_local(rng: &mut SplitMix64) -> Vec2 {
    let bits = rng.next_u64();
    Vec2::new(
        if (bits & 1) == 0 { 1.0 } else { -1.0 },
        if (bits & 2) == 0 { 1.0 } else { -1.0 },
    )
}

/// Minimal zero-gradient PBD seam/length/joint-limit/self-collision projection matching `solver.rs`.
fn project_kinematic_seams_local(rig: &mut RigState, iterations: usize) {
    let root = rig.scaffold.root_pin;
    for _ in 0..iterations {
        if !rig.chunks.is_empty() {
            rig.chunks[0].anchor_a = root;
        }
        for (i, chunk) in rig.chunks.iter_mut().enumerate() {
            let d = chunk.anchor_b - chunk.anchor_a;
            let len = d.norm();
            if len > 1e-9 {
                let corr = d * ((len - chunk.target_len) / len);
                if i == 0 {
                    chunk.anchor_b -= corr;
                } else {
                    chunk.anchor_a += corr * 0.5;
                    chunk.anchor_b -= corr * 0.5;
                }
            }
        }
        for tie in &rig.ties {
            let p_a = rig.chunks[tie.chunk_a].end(tie.end_a);
            let p_b = rig.chunks[tie.chunk_b].end(tie.end_b);
            let diff = p_b - p_a;
            let pin_a = tie.chunk_a == 0 && tie.end_a == ChunkEnd::Proximal;
            let pin_b = tie.chunk_b == 0 && tie.end_b == ChunkEnd::Proximal;
            let (wa, wb) = match (pin_a, pin_b) {
                (true, false) => (0.0, 1.0),
                (false, true) => (1.0, 0.0),
                (true, true) => (0.0, 0.0),
                (false, false) => (0.5, 0.5),
            };
            if wa > 0.0 {
                match tie.end_a {
                    ChunkEnd::Proximal => rig.chunks[tie.chunk_a].anchor_a += diff * wa,
                    ChunkEnd::Distal => rig.chunks[tie.chunk_a].anchor_b += diff * wa,
                }
            }
            if wb > 0.0 {
                match tie.end_b {
                    ChunkEnd::Proximal => rig.chunks[tie.chunk_b].anchor_a -= diff * wb,
                    ChunkEnd::Distal => rig.chunks[tie.chunk_b].anchor_b -= diff * wb,
                }
            }
        }
        for tie in &rig.ties {
            let (parent, child) = if rig.chunk_depth[tie.chunk_a] <= rig.chunk_depth[tie.chunk_b] {
                (tie.chunk_a, tie.chunk_b)
            } else {
                (tie.chunk_b, tie.chunk_a)
            };
            let dir_p = rig.chunks[parent].dir();
            let dir_c = rig.chunks[child].dir();
            let len_c = dir_c.norm();
            if dir_p.norm_sq() > 1e-12 && len_c > 1e-9 {
                let ang_p = dir_p.angle();
                let theta_rel = wrap_angle(dir_c.angle() - ang_p);
                let target_rel = theta_rel.clamp(tie.min_rel_angle, tie.max_rel_angle);
                let diff_ang = target_rel - theta_rel;
                if diff_ang.abs() > 1e-6 {
                    let new_ang = ang_p + theta_rel + 0.45 * diff_ang;
                    let a = rig.chunks[child].anchor_a;
                    rig.chunks[child].anchor_b =
                        a + Vec2::new(new_ang.cos(), new_ang.sin()) * len_c;
                }
            }
        }
        let n = rig.chunks.len();
        for i in 0..n {
            for j in (i + 1)..n {
                let CollisionRule::Collide { extra_margin, .. } = rig.collision_rule(i, j) else {
                    continue;
                };
                let ci = &rig.chunks[i];
                let cj = &rig.chunks[j];
                let (s, t) =
                    closest_points_segments(ci.anchor_a, ci.anchor_b, cj.anchor_a, cj.anchor_b);
                let p = ci.anchor_a + ci.dir() * s;
                let q = cj.anchor_a + cj.dir() * t;
                let diff = q - p;
                let dist = diff.norm();
                let r_sum = ci.radius + cj.radius + extra_margin;
                if dist < r_sum && dist > 1e-9 {
                    let push = (diff / dist) * ((r_sum - dist) * 0.40);
                    if i > 0 {
                        rig.chunks[i].anchor_a -= push * (1.0 - s);
                    }
                    rig.chunks[i].anchor_b -= push * s;
                    if j > 0 {
                        rig.chunks[j].anchor_a += push * (1.0 - t);
                    }
                    rig.chunks[j].anchor_b += push * t;
                }
            }
        }
        if !rig.chunks.is_empty() {
            rig.chunks[0].anchor_a = root;
        }
    }
}

/// Process variance per tick for the steady-state 1D Kalman filter (`0.02^2`),
/// matching typical accepted per-step sensory displacement scale.
const KALMAN_PROCESS_VAR: f64 = 0.0004;

/// Measurement variance for the steady-state 1D Kalman filter (`0.03^2`),
/// spanning L1/L2 sensory Gaussian noise (`sigma ~ 0.012-0.034`) without per-seed tuning.
const KALMAN_MEAS_VAR: f64 = 0.0009;

/// Per-chunk 19-D sensory filter plus scalar `v_total` filter built on [`DifferentialNoiseFilter`].
struct ReportKalmanFilter {
    chunk_filters: Vec<DifferentialNoiseFilter>,
    v_total_filter: DifferentialNoiseFilter,
}

impl ReportKalmanFilter {
    fn new(num_chunks: usize, process_var: f64, meas_var: f64) -> Self {
        let chunk_filters = (0..num_chunks)
            .map(|_| DifferentialNoiseFilter::new(SENSORY_DIFF_DIM, process_var, meas_var))
            .collect();
        let v_total_filter = DifferentialNoiseFilter::new(1, process_var, meas_var);
        Self {
            chunk_filters,
            v_total_filter,
        }
    }

    fn reset(&mut self) {
        for f in &mut self.chunk_filters {
            f.reset();
        }
        self.v_total_filter.reset();
    }

    fn filter_report(&mut self, report: &BlackBoxReport, eps_tol: f64) -> BlackBoxReport {
        assert_eq!(
            report.chunk_diffs.len(),
            self.chunk_filters.len(),
            "chunk count mismatch: got {}, expected {}",
            report.chunk_diffs.len(),
            self.chunk_filters.len()
        );
        let mut chunk_diffs = Vec::with_capacity(report.chunk_diffs.len());
        for (diff, filter) in report.chunk_diffs.iter().zip(&mut self.chunk_filters) {
            let col_vec = diff.collision_dir * diff.collision_pen;
            let obs = [
                diff.prox_seam_gap.x,
                diff.prox_seam_gap.y,
                diff.dist_seam_gap.x,
                diff.dist_seam_gap.y,
                diff.len_error,
                diff.parent_angle_ovf,
                diff.com_offset_x,
                diff.parent_torque_ovf,
                diff.collision_pen,
                col_vec.x,
                col_vec.y,
                diff.reach_delta.x,
                diff.reach_delta.y,
                diff.grip_shell_err,
                diff.closure_vec.x,
                diff.closure_vec.y,
                diff.style_err[0],
                diff.style_err[1],
                diff.style_err[2],
            ];
            let s = filter.update(&obs);
            let collision_pen = s[8].max(0.0);
            let filt_col_vec = Vec2::new(s[9], s[10]);
            let collision_dir = if collision_pen > 1e-6 && filt_col_vec.norm_sq() > 1e-12 {
                filt_col_vec.normalized_or_zero()
            } else {
                diff.collision_dir
            };
            let mut out = *diff;
            out.prox_seam_gap = Vec2::new(s[0], s[1]);
            out.dist_seam_gap = Vec2::new(s[2], s[3]);
            out.len_error = s[4];
            out.parent_angle_ovf = s[5];
            out.com_offset_x = s[6];
            out.parent_torque_ovf = s[7];
            out.collision_pen = collision_pen;
            out.collision_dir = collision_dir;
            out.reach_delta = Vec2::new(s[11], s[12]);
            out.grip_shell_err = s[13];
            out.closure_vec = Vec2::new(s[14], s[15]);
            out.style_err = [s[16], s[17], s[18]];
            chunk_diffs.push(out);
        }
        let v_total = self.v_total_filter.update(&[report.v_total])[0].max(0.0);
        let excess_error = (v_total - eps_tol).max(0.0);
        BlackBoxReport {
            v_kinematic: report.v_kinematic,
            v_physics: report.v_physics,
            v_visual: report.v_visual,
            v_total,
            excess_error,
            chunk_violations: report.chunk_violations.clone(),
            chunk_diffs,
        }
    }
}

struct NoisyEpisodeSummary {
    outcome: crate::solver::EpisodeOutcome,
    verifier_calls: usize,
    accepted_steps: usize,
    rejected_steps: usize,
}

#[allow(clippy::too_many_arguments)]
fn run_episode_noisy_bb(
    policy: &Policy,
    rig: &mut RigState,
    task: &TaskSpec,
    bcfg: &BlackBoxSolverConfig,
    hcfg: &HomeostatConfig,
    level: SensoryDegradation,
    idm: Option<&LearnedIdm>,
    mut online_buffer: Option<&mut TransitionBuffer>,
    use_kalman_filter: bool,
    rng: &mut SplitMix64,
) -> NoisyEpisodeSummary {
    let mut verifier = NoisyBlackBoxVerifier::new(bcfg.sense_switches, bcfg.sense_weights, level);
    let eps_tol = if bcfg.sense_switches.satisficing_region {
        task.style.eps_tol
    } else {
        0.0
    };
    let mut kalman = use_kalman_filter
        .then(|| ReportKalmanFilter::new(rig.chunks.len(), KALMAN_PROCESS_VAR, KALMAN_MEAS_VAR));
    policy.predict_into_rig(rig, task);
    let raw_init = verifier.evaluate(rig, task, rng);
    let mut current_report = match kalman.as_mut() {
        Some(kf) => kf.filter_report(&raw_init, eps_tol),
        None => raw_init,
    };
    let initial_full_error = current_report.v_total;

    let mut homeo = HomeostatState::new();
    let mut trust_scale = bcfg.step_scale;
    let mut reject_ema = 0.0_f64;
    let mut steps_to_converge: Option<usize> = None;
    let mut total_ticks = 0usize;
    let mut final_regime = Regime::Refine;
    let mut accepted_steps = 0usize;
    let mut rejected_steps = 0usize;

    let max_budget = bcfg.training_max_budget.max(bcfg.max_fast_steps).max(1);
    let mut phase_tick = 0usize;
    let mut phase_budget = bcfg.max_fast_steps.max(1);

    for tick in 0..bcfg.max_fast_steps {
        total_ticks = tick + 1;
        if steps_to_converge.is_none() && current_report.excess_error == 0.0 {
            steps_to_converge = Some(tick);
        }

        let telemetry = current_report.to_homeostat_telemetry();
        HomeostatState::update_chunk_strains(rig, &telemetry, task.style.eps_tol, hcfg);
        let mut active_owned = None;
        let regime = homeo.tick(rig, &telemetry, hcfg);
        if homeo.revert_recommended {
            homeo.revert_to_best(rig);
            trust_scale = bcfg.step_scale;
            reject_ema = 0.0;
            if let Some(kf) = kalman.as_mut() {
                kf.reset();
            }
            let raw_rev = verifier.evaluate(rig, task, rng);
            active_owned = Some(match kalman.as_mut() {
                Some(kf) => kf.filter_report(&raw_rev, eps_tol),
                None => raw_rev,
            });
        }
        let active_report = active_owned.as_ref().unwrap_or(&current_report);
        final_regime = regime;

        let (next_report, accepted) = match regime {
            Regime::Refine | Regime::Perturb => match bcfg.arm {
                BlackBoxArm::B1BlackBoxSpsa => {
                    let n = rig.chunks.len();
                    let c_k = bcfg.spsa_c0 / ((tick + 1) as f64).powf(0.101);
                    let mut delta_a = Vec::with_capacity(n);
                    let mut delta_b = Vec::with_capacity(n);
                    let mut rig_plus = rig.clone();
                    let mut rig_minus = rig.clone();
                    for i in 0..n {
                        let da = if i == 0 {
                            Vec2::zero()
                        } else {
                            rademacher_vec2_local(rng)
                        };
                        let db = rademacher_vec2_local(rng);
                        delta_a.push(da);
                        delta_b.push(db);
                        rig_plus.chunks[i].anchor_a += da * c_k;
                        rig_plus.chunks[i].anchor_b += db * c_k;
                        rig_minus.chunks[i].anchor_a -= da * c_k;
                        rig_minus.chunks[i].anchor_b -= db * c_k;
                    }
                    rig_plus.chunks[0].anchor_a = rig.scaffold.root_pin;
                    rig_minus.chunks[0].anchor_a = rig.scaffold.root_pin;
                    let v_plus = verifier.evaluate(&rig_plus, task, rng).v_total;
                    let v_minus = verifier.evaluate(&rig_minus, task, rng).v_total;
                    let slope = ((v_plus - v_minus) / (2.0 * c_k)).clamp(-80.0, 80.0);

                    let damping = homeo.momentum_damping(hcfg);
                    let noise_scale = if regime == Regime::Perturb {
                        bcfg.perturb_noise
                    } else {
                        0.0
                    };
                    let mut cand = rig.clone();
                    for i in 0..n {
                        let chunk = &mut cand.chunks[i];
                        let gate = HomeostatState::chunk_plasticity_gate(chunk.local_strain, hcfg);
                        let lr = bcfg.spsa_lr * gate;
                        let mut na = chunk.mom_a * damping - delta_a[i] * (slope * lr);
                        let mut nb = chunk.mom_b * damping - delta_b[i] * (slope * lr);
                        if noise_scale > 0.0 {
                            na += rng.gaussian_vec2(noise_scale * gate);
                            nb += rng.gaussian_vec2(noise_scale * gate);
                        }
                        chunk.mom_a = clamp_vec_norm_local(na, bcfg.max_step_norm);
                        chunk.mom_b = clamp_vec_norm_local(nb, bcfg.max_step_norm);
                        chunk.anchor_a += chunk.mom_a;
                        chunk.anchor_b += chunk.mom_b;
                    }
                    cand.chunks[0].anchor_a = cand.scaffold.root_pin;
                    cand.chunks[0].mom_a = Vec2::zero();
                    project_kinematic_seams_local(&mut cand, 4);
                    if bcfg.scaffold_relax_lr > 0.0 {
                        for (cid, anchor) in &mut cand.scaffold.guide_anchors {
                            *anchor +=
                                (cand.chunks[*cid].midpoint() - *anchor) * bcfg.scaffold_relax_lr;
                        }
                    }
                    let cand_rep = verifier.evaluate(&cand, task, rng);
                    let slack = if regime == Regime::Perturb {
                        bcfg.perturb_accept_slack
                    } else {
                        bcfg.refine_accept_slack * 2.0
                    };
                    if cand_rep.v_total <= active_report.v_total + slack {
                        *rig = cand;
                        (cand_rep, true)
                    } else {
                        for chunk in &mut rig.chunks {
                            chunk.mom_a = Vec2::zero();
                            chunk.mom_b = Vec2::zero();
                        }
                        (active_report.clone(), false)
                    }
                }
                BlackBoxArm::B3AdaptiveDirectIdm | BlackBoxArm::B4AdaptiveSurrogate => {
                    let model = idm.expect("B3/B4 require LearnedIdm");
                    let schedule = LoopSchedule::new(phase_tick, phase_budget, max_budget);
                    let (active_mask, used_thin_fallback) =
                        select_high_strain_chunks(rig, active_report, regime, bcfg);
                    let (proposed, _) = model.propose_chunk_steps_masked_with_damping(
                        rig,
                        active_report,
                        schedule,
                        &active_mask,
                        reject_ema,
                    );

                    let base_damping = bcfg.idm_momentum_frac * homeo.momentum_damping(hcfg);
                    let noise_scale = if regime == Regime::Perturb {
                        bcfg.perturb_noise
                    } else {
                        0.0
                    };
                    let mut cand = rig.clone();
                    for (i, prop) in proposed.into_iter().enumerate() {
                        if !active_mask[i] {
                            cand.chunks[i].mom_a = Vec2::zero();
                            cand.chunks[i].mom_b = Vec2::zero();
                            continue;
                        }
                        let chunk = &mut cand.chunks[i];
                        let frame = ChunkFrame::from_chunk(chunk);
                        let mut homeo_gate =
                            HomeostatState::chunk_plasticity_gate(chunk.local_strain, hcfg);
                        if used_thin_fallback
                            || chunk.local_strain < bcfg.active_chunk_strain_threshold
                        {
                            homeo_gate = homeo_gate.max(0.30);
                        }
                        let eff_scale = trust_scale * homeo_gate;
                        let ma_loc = frame.world_to_local(chunk.mom_a);
                        let mb_loc = frame.world_to_local(chunk.mom_b);
                        let gated_ma = frame.local_to_world(Vec2::new(
                            ma_loc.x * prop.gate_local[0],
                            ma_loc.y * prop.gate_local[1],
                        ));
                        let gated_mb = frame.local_to_world(Vec2::new(
                            mb_loc.x * prop.gate_local[2],
                            mb_loc.y * prop.gate_local[3],
                        ));
                        let mut sa = gated_ma * base_damping + prop.delta_a * eff_scale;
                        let mut sb = gated_mb * base_damping + prop.delta_b * eff_scale;
                        if noise_scale > 0.0 {
                            let ga = 0.5 * (prop.gate_local[0] + prop.gate_local[1]);
                            let gb = 0.5 * (prop.gate_local[2] + prop.gate_local[3]);
                            sa += rng.gaussian_vec2(noise_scale * homeo_gate * ga);
                            sb += rng.gaussian_vec2(noise_scale * homeo_gate * gb);
                        }
                        chunk.mom_a = clamp_vec_norm_local(sa, bcfg.max_step_norm);
                        chunk.mom_b = clamp_vec_norm_local(sb, bcfg.max_step_norm);
                        if i > 0 {
                            chunk.anchor_a += chunk.mom_a;
                        }
                        chunk.anchor_b += chunk.mom_b;
                    }
                    cand.chunks[0].anchor_a = cand.scaffold.root_pin;
                    cand.chunks[0].mom_a = Vec2::zero();
                    project_kinematic_seams_local(&mut cand, 2);
                    if bcfg.scaffold_relax_lr > 0.0 {
                        for (cid, anchor) in &mut cand.scaffold.guide_anchors {
                            if active_mask[*cid] {
                                *anchor += (cand.chunks[*cid].midpoint() - *anchor)
                                    * bcfg.scaffold_relax_lr;
                            }
                        }
                    }
                    let cand_rep = verifier.evaluate(&cand, task, rng);
                    let slack = if regime == Regime::Perturb {
                        bcfg.perturb_accept_slack
                    } else {
                        bcfg.refine_accept_slack
                    };
                    let accepted = cand_rep.v_total <= active_report.v_total + slack;
                    if accepted {
                        let next_rep = match kalman.as_mut() {
                            Some(kf) => kf.filter_report(&cand_rep, eps_tol),
                            None => cand_rep,
                        };
                        if bcfg.online_idm_updates {
                            if let Some(buf) = online_buffer.as_deref_mut() {
                                model.record_step_scheduled_into_buffer(
                                    rig,
                                    active_report,
                                    &cand,
                                    &next_rep,
                                    schedule,
                                    false,
                                    buf,
                                    rng,
                                );
                            }
                        }
                        *rig = cand;
                        trust_scale = (trust_scale * bcfg.trust_grow).min(bcfg.max_trust_scale);
                        reject_ema = model.update_reject_ema(reject_ema, 0.0);
                        (next_rep, true)
                    } else {
                        for chunk in &mut rig.chunks {
                            chunk.mom_a = Vec2::zero();
                            chunk.mom_b = Vec2::zero();
                        }
                        trust_scale = (trust_scale * bcfg.trust_shrink).max(bcfg.min_trust_scale);
                        reject_ema = model.update_reject_ema(reject_ema, 1.0);
                        (active_report.clone(), false)
                    }
                }
                _ => unreachable!("noisy-bb benchmarks B1, B3, and B4 only"),
            },
            Regime::MacroReset => {
                homeo.apply_macro_reset(rig, hcfg, rng);
                trust_scale = bcfg.step_scale;
                reject_ema = 0.0;
                if let Some(kf) = kalman.as_mut() {
                    kf.reset();
                }
                let raw_rst = verifier.evaluate(rig, task, rng);
                let next_rep = match kalman.as_mut() {
                    Some(kf) => kf.filter_report(&raw_rst, eps_tol),
                    None => raw_rst,
                };
                (next_rep, true)
            }
            Regime::Consolidate | Regime::Defer => (active_report.clone(), false),
        };

        if regime == Regime::Refine || regime == Regime::Perturb {
            if accepted {
                accepted_steps += 1;
            } else {
                rejected_steps += 1;
            }
        }
        current_report = next_report;
        if regime == Regime::MacroReset {
            phase_tick = 0;
            phase_budget = (bcfg.max_fast_steps.saturating_sub(tick + 1)).max(1);
        } else {
            phase_tick += 1;
        }
        if steps_to_converge.is_none() && current_report.excess_error == 0.0 {
            steps_to_converge = Some(tick + 1);
        }
        if regime == Regime::Consolidate || regime == Regime::Defer {
            break;
        }
    }

    let final_bb = if final_regime != Regime::Consolidate
        && homeo.best_error + 1e-12 < current_report.excess_error
    {
        homeo.revert_to_best(rig);
        verifier.evaluate(rig, task, rng)
    } else {
        current_report
    };
    let entered_region = steps_to_converge.is_some() || final_bb.excess_error == 0.0;
    let deferred = final_regime == Regime::Defer;
    let consolidated_ready =
        !deferred && (final_regime == Regime::Consolidate || final_bb.excess_error == 0.0);
    if consolidated_ready {
        sync_scaffold_to_chunks(rig);
    }

    NoisyEpisodeSummary {
        outcome: crate::solver::EpisodeOutcome {
            initial_full_error,
            final_full_error: final_bb.v_total,
            final_excess_error: final_bb.excess_error,
            steps_to_converge: steps_to_converge.unwrap_or(bcfg.max_fast_steps),
            total_ticks,
            resets_fired: homeo.resets,
            peak_progress: homeo.peak_progress,
            final_regime,
            entered_region,
            deferred,
            consolidated_ready,
        },
        verifier_calls: verifier.call_count,
        accepted_steps,
        rejected_steps,
    }
}

/// Configuration for the `--noisy-bb` stress test.
#[derive(Clone, Copy, Debug)]
pub struct NoisyBbConfig {
    pub babble_ticks: usize,
    pub babble_train_steps: usize,
    pub babble_batch_size: usize,
    pub train_episodes: usize,
    pub test_per_category: usize,
    pub impossible_tasks: usize,
    pub seed: u64,
}

impl Default for NoisyBbConfig {
    fn default() -> Self {
        Self {
            babble_ticks: 800,
            babble_train_steps: 200,
            babble_batch_size: 32,
            train_episodes: 90,
            test_per_category: 12,
            impossible_tasks: 12,
            seed: 2026_7777,
        }
    }
}

/// One row of the `--noisy-bb` stress-test table.
#[derive(Clone, Copy, Debug)]
pub struct NoisyBbRow {
    pub level: SensoryDegradation,
    pub arm: BlackBoxArm,
    pub hardening: HardeningMode,
    pub use_kalman_filter: bool,
    pub splay_pass_pct: f64,
    pub pinch_pass_pct: f64,
    pub grip_pass_pct: f64,
    pub overall_pass_pct: f64,
    pub mean_seam_gap: f64,
    pub accept_rate_pct: f64,
    pub mean_calls: f64,
    pub deferral_pct: f64,
    pub noise_drops: usize,
    pub trust_clips: usize,
    pub jac_drift: f64,
}

fn build_degraded_babble_buffer(
    cfg: &NoisyBbConfig,
    level: SensoryDegradation,
    hardening: HardeningMode,
) -> TransitionBuffer {
    let (base_rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
    let mut rng = SplitMix64::new(cfg.seed ^ 0xBABB_1E00 ^ (level as u64));
    let mut clean_verifier = BlackBoxVerifier::new(
        SenseSwitches {
            kinematic: true,
            physics: true,
            visual_style: true,
            satisficing_region: false,
        },
        SenseWeights::default(),
    );
    let mut buf = match hardening {
        HardeningMode::ClsHardened => TransitionBuffer::new(16_384),
        HardeningMode::RawNoGateNoTr => TransitionBuffer::without_noise_gate(16_384),
    };
    if level == SensoryDegradation::Level0Clean {
        let babble_cfg = BabbleConfig {
            total_ticks: cfg.babble_ticks,
            ..BabbleConfig::default()
        };
        run_motor_babbling(
            &base_rig,
            &mut clean_verifier,
            |r, r_rng| sample_hand_babble_task(r, &hand, r_rng),
            &babble_cfg,
            &mut buf,
            &mut rng,
        );
        return buf;
    }

    // For degraded levels, babble through the EXACT same corrupted sensory channel.
    let mut rig = base_rig.clone();
    let mut task = sample_hand_babble_task(&base_rig, &hand, &mut rng);
    let mut v = NoisyBlackBoxVerifier::new(
        SenseSwitches {
            kinematic: true,
            physics: true,
            visual_style: true,
            satisficing_region: false,
        },
        SenseWeights::default(),
        level,
    );
    let mut prev_rep = v.evaluate(&rig, &task, &mut rng);
    let mut schedule = LoopSchedule::new(0, 20, 120);
    for tick in 0..cfg.babble_ticks {
        if tick > 0 && tick % 20 == 0 {
            rig.reset_to_rest();
            task = sample_hand_babble_task(&base_rig, &hand, &mut rng);
            prev_rep = v.evaluate(&rig, &task, &mut rng);
        }
        schedule.tick = tick % 20;
        let mut next_rig = rig.clone();
        for (i, c) in next_rig.chunks.iter_mut().enumerate() {
            let amp = 0.08 * c.target_len;
            if i > 0 {
                c.anchor_a += rng.gaussian_vec2(amp);
            }
            c.anchor_b += rng.gaussian_vec2(amp);
        }
        project_kinematic_seams_local(&mut next_rig, 2);
        let next_rep = v.evaluate(&next_rig, &task, &mut rng);
        let trs = crate::idm::ChunkTransition::record_rig_step_scheduled(
            &rig, &prev_rep, &next_rig, &next_rep, schedule, false,
        );
        for tr in trs {
            buf.push(tr, &mut rng);
        }
        rig = next_rig;
        prev_rep = next_rep;
    }
    buf
}

#[allow(clippy::too_many_arguments)]
fn eval_noisy_bb_arm(
    cfg: &NoisyBbConfig,
    suite: &HandBenchmarkSuite,
    base_rig: &RigState,
    hcfg: &HomeostatConfig,
    ccfg: &ConsolidationConfig,
    level: SensoryDegradation,
    arm: BlackBoxArm,
    hardening: HardeningMode,
    use_kalman_filter: bool,
    babble_buf: &TransitionBuffer,
) -> NoisyBbRow {
    let bcfg = BlackBoxSolverConfig::for_arm(arm);
    let mut rng = SplitMix64::new(cfg.seed ^ 0x55AA_1234 ^ ((level as u64) << 8));
    let mut policy = Policy::new_factored_matched(
        base_rig.chunks.len(),
        base_rig.scaffold.guide_anchors.len(),
        &mut rng,
    );
    let mut policy_buf = ConsolidationBuffer::new(256);
    let mut idm_buf = babble_buf.clone();
    let tr_enabled = hardening == HardeningMode::ClsHardened;
    let mut idm = match arm {
        BlackBoxArm::B3AdaptiveDirectIdm => {
            let mut m = DirectChunkIdm::new(&mut rng);
            m.jac.trust_region.enabled = tr_enabled;
            let mut wrapped = LearnedIdm::Direct(m);
            wrapped.train_from_buffer(
                &mut idm_buf,
                cfg.babble_batch_size,
                cfg.babble_train_steps,
                3e-3,
                2.0,
                &mut rng,
            );
            if let LearnedIdm::Direct(ref mut d) = wrapped {
                d.jac.snapshot_anchor();
            }
            Some(wrapped)
        }
        BlackBoxArm::B4AdaptiveSurrogate => {
            let mut m = ChunkWorldSurrogate::new(&mut rng);
            m.jac.trust_region.enabled = tr_enabled;
            let mut wrapped = LearnedIdm::Surrogate(m);
            wrapped.train_from_buffer(
                &mut idm_buf,
                cfg.babble_batch_size,
                cfg.babble_train_steps,
                3e-3,
                2.0,
                &mut rng,
            );
            if let LearnedIdm::Surrogate(ref mut s) = wrapped {
                s.jac.snapshot_anchor();
            }
            Some(wrapped)
        }
        _ => None,
    };

    for (ep, ht) in suite.train_tasks.iter().enumerate() {
        let mut rig = base_rig.clone();
        let res = run_episode_noisy_bb(
            &policy,
            &mut rig,
            &ht.spec,
            &bcfg,
            hcfg,
            level,
            idm.as_ref(),
            Some(&mut idm_buf),
            use_kalman_filter,
            &mut rng,
        );
        maybe_update_black_box_learners(
            ep,
            &mut policy,
            &rig,
            &ht.spec,
            &res.outcome,
            &bcfg,
            ccfg,
            &mut policy_buf,
            idm.as_mut(),
            Some(&mut idm_buf),
            &mut rng,
        );
    }

    let mut eval_bcfg = bcfg.clone();
    eval_bcfg.online_idm_updates = false;

    let mut eval_cat = |tasks: &[TaskSpec]| -> (f64, f64, f64, usize, usize) {
        let mut passes = 0usize;
        let mut seam_sum = 0.0;
        let mut calls_sum = 0.0;
        let mut acc = 0usize;
        let mut rej = 0usize;
        for task in tasks {
            let mut rig = base_rig.clone();
            let res = run_episode_noisy_bb(
                &policy,
                &mut rig,
                task,
                &eval_bcfg,
                hcfg,
                level,
                idm.as_ref(),
                None,
                use_kalman_filter,
                &mut rng,
            );
            // Always audit on CLEAN ground-truth physics.
            let audit = audit_rig_physics(&rig, task);
            if audit.hard_pass {
                passes += 1;
            }
            seam_sum += audit.mean_seam_gap;
            calls_sum += res.verifier_calls as f64;
            acc += res.accepted_steps;
            rej += res.rejected_steps;
        }
        let n = tasks.len().max(1) as f64;
        (
            100.0 * (passes as f64) / n,
            seam_sum / n,
            calls_sum / n,
            acc,
            rej,
        )
    };

    let (sp, ss, sc, sa, sr) = eval_cat(&suite.splay_tests);
    let (pp, ps, pc, pa, pr) = eval_cat(&suite.pinch_tests);
    let (gp, gs, gc, ga, gr) = eval_cat(&suite.grip_tests);
    let tot_acc = sa + pa + ga;
    let tot_rej = sr + pr + gr;
    let accept_rate_pct = if tot_acc + tot_rej > 0 {
        100.0 * (tot_acc as f64) / ((tot_acc + tot_rej) as f64)
    } else {
        100.0
    };

    let mut deferred = 0usize;
    for task in &suite.impossible_oversized {
        let mut rig = base_rig.clone();
        let res = run_episode_noisy_bb(
            &policy,
            &mut rig,
            task,
            &eval_bcfg,
            hcfg,
            level,
            idm.as_ref(),
            None,
            use_kalman_filter,
            &mut rng,
        );
        if res.outcome.deferred {
            deferred += 1;
        }
    }
    let _ = HandTaskKind::OpenPalmSplay;

    let noise_drops = if idm.is_some() {
        idm_buf
            .noise_gate_stats()
            .map_or(0, |s| s.dropped_stochastic)
    } else {
        0
    };
    let (trust_clips, jac_drift) = match &idm {
        Some(LearnedIdm::Direct(d)) => (d.jac.trust_stats.clips, d.jac.drift_from_anchor()),
        Some(LearnedIdm::Surrogate(s)) => (s.jac.trust_stats.clips, s.jac.drift_from_anchor()),
        None => (0, 0.0),
    };

    NoisyBbRow {
        level,
        arm,
        hardening,
        use_kalman_filter,
        splay_pass_pct: sp,
        pinch_pass_pct: pp,
        grip_pass_pct: gp,
        overall_pass_pct: (sp + pp + gp) / 3.0,
        mean_seam_gap: (ss + ps + gs) / 3.0,
        accept_rate_pct,
        mean_calls: (sc + pc + gc) / 3.0,
        deferral_pct: 100.0 * (deferred as f64) / (suite.impossible_oversized.len().max(1) as f64),
        noise_drops,
        trust_clips,
        jac_drift,
    }
}

/// Run the `--noisy-bb` stress test across Levels 0–2 (B1, B3, B4) plus Level 3 Noisy-TV A/B
/// comparing `B4 Raw Surprise (NoGate/NoTR)` against `B4 CLS-Hardened (Gate+TR)`.
pub fn run_noisy_black_box_benchmark(cfg: &NoisyBbConfig) -> Vec<NoisyBbRow> {
    let suite = HandBenchmarkSuite::generate(&HandBenchmarkConfig {
        scale: 1.0,
        train_episodes: cfg.train_episodes,
        test_per_category: cfg.test_per_category,
        style_pairs_per_category: 2,
        impossible_oversized_tasks: cfg.impossible_tasks,
        seed: cfg.seed,
    });
    let (base_rig, _) = RigState::build_articulated_hand(1.0, Vec2::zero());
    let hcfg = HomeostatConfig::default();
    let ccfg = ConsolidationConfig::default();
    let arms = [
        BlackBoxArm::B1BlackBoxSpsa,
        BlackBoxArm::B3AdaptiveDirectIdm,
        BlackBoxArm::B4AdaptiveSurrogate,
    ];

    let mut rows = Vec::with_capacity(15);
    for level in SensoryDegradation::all() {
        if level == SensoryDegradation::NoisyTvSpikes {
            let raw_buf = build_degraded_babble_buffer(cfg, level, HardeningMode::RawNoGateNoTr);
            rows.push(eval_noisy_bb_arm(
                cfg,
                &suite,
                &base_rig,
                &hcfg,
                &ccfg,
                level,
                BlackBoxArm::B4AdaptiveSurrogate,
                HardeningMode::RawNoGateNoTr,
                false,
                &raw_buf,
            ));
            let cls_buf = build_degraded_babble_buffer(cfg, level, HardeningMode::ClsHardened);
            rows.push(eval_noisy_bb_arm(
                cfg,
                &suite,
                &base_rig,
                &hcfg,
                &ccfg,
                level,
                BlackBoxArm::B4AdaptiveSurrogate,
                HardeningMode::ClsHardened,
                false,
                &cls_buf,
            ));
            rows.push(eval_noisy_bb_arm(
                cfg,
                &suite,
                &base_rig,
                &hcfg,
                &ccfg,
                level,
                BlackBoxArm::B4AdaptiveSurrogate,
                HardeningMode::ClsHardened,
                true,
                &cls_buf,
            ));
            continue;
        }
        let babble_buf = build_degraded_babble_buffer(cfg, level, HardeningMode::ClsHardened);
        for arm in arms {
            rows.push(eval_noisy_bb_arm(
                cfg,
                &suite,
                &base_rig,
                &hcfg,
                &ccfg,
                level,
                arm,
                HardeningMode::ClsHardened,
                false,
                &babble_buf,
            ));
        }
        rows.push(eval_noisy_bb_arm(
            cfg,
            &suite,
            &base_rig,
            &hcfg,
            &ccfg,
            level,
            BlackBoxArm::B4AdaptiveSurrogate,
            HardeningMode::ClsHardened,
            true,
            &babble_buf,
        ));
    }
    rows
}

/// Format the `--noisy-bb` degradation stress-test table.
pub fn format_noisy_bb_table(rows: &[NoisyBbRow], cfg: &NoisyBbConfig) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "=== Strict Noisy / Degraded-Sensor Black-Box Stress Test ({} train ep, {} tests/cat, {} babble) ===",
        cfg.train_episodes, cfg.test_per_category, cfg.babble_ticks
    );
    let _ = writeln!(
        out,
        "{:<18} | {:<27} | {:>6} | {:>6} | {:>6} | {:>8} | {:>7} | {:>7} | {:>6} | {:>6} | {:>7} | {:>6} | {:>8}",
        "Degradation",
        "Arm",
        "Splay",
        "Pinch",
        "Grip",
        "Overall",
        "Seam",
        "Accept%",
        "Calls",
        "Defer%",
        "Drops",
        "Clips",
        "JacDrift"
    );
    let _ = writeln!(out, "{}", "-".repeat(150));
    for r in rows {
        let arm_label = match (r.arm, r.hardening, r.use_kalman_filter) {
            (BlackBoxArm::B1BlackBoxSpsa, _, _) => "B1 SPSA",
            (BlackBoxArm::B3AdaptiveDirectIdm, _, _) => "B3 AdaptDirect",
            (BlackBoxArm::B4AdaptiveSurrogate, HardeningMode::RawNoGateNoTr, false) => {
                "B4 Raw (NoGate/NoTR)"
            }
            (BlackBoxArm::B4AdaptiveSurrogate, HardeningMode::ClsHardened, true)
                if r.level == SensoryDegradation::NoisyTvSpikes =>
            {
                "B4+Kalman (CLS Gate+TR)"
            }
            (BlackBoxArm::B4AdaptiveSurrogate, HardeningMode::ClsHardened, false)
                if r.level == SensoryDegradation::NoisyTvSpikes =>
            {
                "B4 CLS-Hardened (Gate+TR)"
            }
            (BlackBoxArm::B4AdaptiveSurrogate, _, true) => "B4+Kalman",
            (BlackBoxArm::B4AdaptiveSurrogate, _, false) => "B4 AdaptSurrogate",
            _ => r.arm.name(),
        };
        let _ = writeln!(
            out,
            "{:<18} | {:<27} | {:>5.1}% | {:>5.1}% | {:>5.1}% | {:>7.1}% | {:>7.4} | {:>6.1}% | {:>6.1} | {:>5.1}% | {:>7} | {:>6} | {:>8.4}",
            r.level.label(),
            arm_label,
            r.splay_pass_pct,
            r.pinch_pass_pct,
            r.grip_pass_pct,
            r.overall_pass_pct,
            r.mean_seam_gap,
            r.accept_rate_pct,
            r.mean_calls,
            r.deferral_pct,
            r.noise_drops,
            r.trust_clips,
            r.jac_drift
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wall2_discovers_clean_6_chunk_arm_exactly() {
        let arm = RigState::build_articulated_arm(6, 1.0, Vec2::zero());
        let (stream, gt) = record_unlabeled_motion_stream(
            &arm,
            &MotionStreamConfig {
                num_frames: 400,
                sigma_obs: 0.0,
                root_sway_rad: 0.4,
                seed: 101,
            },
        );
        let disc = discover_rig_from_stream(&stream, &DiscoveryConfig::default());
        let (m, _) = evaluate_discovered_structure(&disc, &gt);

        assert!(m.root_correct, "root anchor mismatch");
        assert!(
            (m.edge_precision - 1.0).abs() < 1e-12,
            "edgeP={}",
            m.edge_precision
        );
        assert!(
            (m.edge_recall - 1.0).abs() < 1e-12,
            "edgeR={}",
            m.edge_recall
        );
        assert!(
            (m.tie_precision - 1.0).abs() < 1e-12,
            "tieP={}",
            m.tie_precision
        );
        assert!((m.tie_recall - 1.0).abs() < 1e-12, "tieR={}", m.tie_recall);
        assert!(m.length_mae < 1e-10, "length_mae={}", m.length_mae);
        assert!(
            m.angle_bound_iou > 0.96,
            "angle_bound_iou={}",
            m.angle_bound_iou
        );
    }

    #[test]
    fn wall2_discovers_clean_20_chunk_hand_topology_and_bounds() {
        let (hand, _) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let (stream, gt) = record_unlabeled_motion_stream(
            &hand,
            &MotionStreamConfig {
                num_frames: 500,
                sigma_obs: 0.0,
                root_sway_rad: 0.35,
                seed: 202,
            },
        );
        let disc = discover_rig_from_stream(&stream, &DiscoveryConfig::default());
        let (m, map) = evaluate_discovered_structure(&disc, &gt);

        assert_eq!(map.len(), 20, "expected all 20 hand chunks matched");
        assert!(m.root_correct, "hand root anchor mismatch");
        assert!(
            (m.edge_precision - 1.0).abs() < 1e-12,
            "edgeP={}",
            m.edge_precision
        );
        assert!(
            (m.edge_recall - 1.0).abs() < 1e-12,
            "edgeR={}",
            m.edge_recall
        );
        assert!(
            (m.tie_precision - 1.0).abs() < 1e-12,
            "tieP={}",
            m.tie_precision
        );
        assert!((m.tie_recall - 1.0).abs() < 1e-12, "tieR={}", m.tie_recall);
        assert!(m.length_mae < 1e-10, "length_mae={}", m.length_mae);
        assert!(
            m.angle_bound_iou > 0.92,
            "angle_bound_iou={}",
            m.angle_bound_iou
        );
    }

    #[test]
    fn wall2_discovers_noisy_hand_topology_with_mst_chord_pruning() {
        let (hand, _) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let (stream, gt) = record_unlabeled_motion_stream(
            &hand,
            &MotionStreamConfig {
                num_frames: 500,
                sigma_obs: 0.005,
                root_sway_rad: 0.35,
                seed: 303,
            },
        );
        let disc = discover_rig_from_stream(&stream, &DiscoveryConfig::default());
        let (m, _) = evaluate_discovered_structure(&disc, &gt);

        assert!(m.root_correct, "noisy hand root anchor mismatch");
        assert!(m.edge_precision >= 0.99, "noisy edgeP={}", m.edge_precision);
        assert!(m.edge_recall >= 0.99, "noisy edgeR={}", m.edge_recall);
        assert!(m.tie_precision >= 0.99, "noisy tieP={}", m.tie_precision);
        assert!(m.tie_recall >= 0.99, "noisy tieR={}", m.tie_recall);
        assert!(m.length_mae < 0.005, "noisy length_mae={}", m.length_mae);
        assert!(
            m.est_obs_sigma > 0.002 && m.est_obs_sigma < 0.010,
            "est_obs_sigma={}",
            m.est_obs_sigma
        );
    }

    #[test]
    fn wall2_discovered_rig_is_permutation_invariant_and_seam_clean() {
        let arm = RigState::build_articulated_arm(6, 1.0, Vec2::zero());
        let (s1, gt1) = record_unlabeled_motion_stream(
            &arm,
            &MotionStreamConfig {
                num_frames: 300,
                sigma_obs: 0.0,
                root_sway_rad: 0.4,
                seed: 404,
            },
        );
        let disc = discover_rig_from_stream(&s1, &DiscoveryConfig::default());
        let (m, _) = evaluate_discovered_structure(&disc, &gt1);
        assert!((m.edge_recall - 1.0).abs() < 1e-12);

        // Rest pose reconstructed via FK must have zero seam gaps.
        for tie in &disc.rig.ties {
            let gap = (disc.rig.chunks[tie.chunk_a].end(tie.end_a)
                - disc.rig.chunks[tie.chunk_b].end(tie.end_b))
            .norm();
            assert!(gap < 1e-10, "discovered rest seam gap={gap}");
        }
    }

    #[test]
    fn noisy_bb_corruption_levels_behave_as_specified() {
        let (rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let task = crate::rig::TaskSpec {
            intent: crate::rig::IntentInvariants::five_finger_grip(
                &rig,
                &hand,
                Vec2::new(0.0, 3.0),
                0.7,
                (-0.85, 0.85),
                9.81,
            ),
            style: crate::rig::StylePrior {
                compactness: 0.5,
                angularity: 0.5,
                lean_bias: 0.0,
                eps_tol: 0.76,
            },
        };
        let clean = evaluate_black_box(
            &rig,
            &task,
            SenseSwitches::default(),
            &SenseWeights::default(),
        );

        let mut rng = SplitMix64::new(999);
        let mut l0 = clean.clone();
        corrupt_black_box_report(
            &mut l0,
            task.style.eps_tol,
            SensoryDegradation::Level0Clean,
            &mut rng,
        );
        assert_eq!(l0.v_total, clean.v_total, "L0 must be exact identity");

        let mut l1 = clean.clone();
        corrupt_black_box_report(
            &mut l1,
            task.style.eps_tol,
            SensoryDegradation::Level1Noisy,
            &mut rng,
        );
        assert!(
            (l1.v_total - clean.v_total).abs() > 0.0,
            "L1 must perturb v_total"
        );
        assert!(l1.chunk_diffs[0].reach_delta != clean.chunk_diffs[0].reach_delta);

        let mut l2 = clean.clone();
        corrupt_black_box_report(
            &mut l2,
            task.style.eps_tol,
            SensoryDegradation::Level2Degraded,
            &mut rng,
        );
        for d in &l2.chunk_diffs {
            assert_eq!(d.closure_vec, Vec2::zero(), "L2 must zero closure_vec");
            assert_eq!(d.com_offset_x, 0.0, "L2 must zero com_offset_x");
            assert_eq!(d.style_err, [0.0; 3], "L2 must zero style_err");
        }

        let mut max_delta = 0.0_f64;
        for _ in 0..10 {
            let mut l3 = clean.clone();
            corrupt_black_box_report(
                &mut l3,
                task.style.eps_tol,
                SensoryDegradation::NoisyTvSpikes,
                &mut rng,
            );
            for (d, c) in l3.chunk_diffs.iter().zip(&clean.chunk_diffs) {
                max_delta = max_delta.max((d.reach_delta - c.reach_delta).norm());
            }
        }
        assert!(
            max_delta > 0.5,
            "L3 NoisyTvSpikes must inject high-amplitude spikes, got max_delta={max_delta}"
        );
    }

    #[test]
    fn noisy_bb_episode_executes_and_respects_budget() {
        let (base_rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let task = crate::rig::TaskSpec {
            intent: crate::rig::IntentInvariants::thumb_index_pinch(
                &base_rig,
                &hand,
                Some((Vec2::new(0.4, 2.2), 0.3)),
                (-0.85, 0.85),
                9.81,
            ),
            style: crate::rig::StylePrior {
                compactness: 0.5,
                angularity: 0.5,
                lean_bias: 0.0,
                eps_tol: 0.65,
            },
        };
        let mut rng = SplitMix64::new(777);
        let policy = Policy::new_factored_matched(
            base_rig.chunks.len(),
            base_rig.scaffold.guide_anchors.len(),
            &mut rng,
        );
        let idm = LearnedIdm::Direct(DirectChunkIdm::new(&mut rng));
        let mut bcfg = BlackBoxSolverConfig::for_arm(BlackBoxArm::B3AdaptiveDirectIdm);
        bcfg.max_fast_steps = 15;
        let hcfg = HomeostatConfig::default();

        let mut rig = base_rig;
        let res = run_episode_noisy_bb(
            &policy,
            &mut rig,
            &task,
            &bcfg,
            &hcfg,
            SensoryDegradation::Level2Degraded,
            Some(&idm),
            None,
            false,
            &mut rng,
        );
        assert!(res.verifier_calls >= 1);
        assert!(res.outcome.total_ticks <= 15);
    }

    #[test]
    fn report_kalman_filter_smooths_and_resets() {
        let (rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let task = crate::rig::TaskSpec {
            intent: crate::rig::IntentInvariants::thumb_index_pinch(
                &rig,
                &hand,
                Some((Vec2::new(0.4, 2.2), 0.3)),
                (-0.85, 0.85),
                9.81,
            ),
            style: crate::rig::StylePrior {
                compactness: 0.5,
                angularity: 0.5,
                lean_bias: 0.0,
                eps_tol: 0.65,
            },
        };
        let clean = evaluate_black_box(
            &rig,
            &task,
            SenseSwitches::default(),
            &SenseWeights::default(),
        );
        let mut kf = ReportKalmanFilter::new(rig.chunks.len(), KALMAN_PROCESS_VAR, KALMAN_MEAS_VAR);
        let mut rng = SplitMix64::new(42_4242);
        let mut raw_sq = 0.0;
        let mut filt_sq = 0.0;
        for t in 0..80 {
            let mut noisy = clean.clone();
            corrupt_black_box_report(
                &mut noisy,
                task.style.eps_tol,
                SensoryDegradation::Level1Noisy,
                &mut rng,
            );
            let filt = kf.filter_report(&noisy, task.style.eps_tol);
            if t >= 5 {
                let re = noisy.v_total - clean.v_total;
                let fe = filt.v_total - clean.v_total;
                raw_sq += re * re;
                filt_sq += fe * fe;
            }
        }
        assert!(
            filt_sq < raw_sq,
            "expected Kalman filter to lower v_total variance: raw_sq={raw_sq:.6} filt_sq={filt_sq:.6}"
        );
        kf.reset();
        let reinit = kf.filter_report(&clean, task.style.eps_tol);
        assert!(
            (reinit.v_total - clean.v_total).abs() < 1e-12,
            "expected exact re-initialization after reset"
        );
    }

    #[test]
    fn wall2_empirical_collision_rules_cap_close_pairs_and_preserve_separated() {
        // Build a simple 4-chunk branching rig:
        // chunk 0: root -> (0, 1)
        // chunk 1: (0, 1) -> close branch
        // chunk 2: (0, 1) -> sibling branch (shares parent 0 with chunk 1 -> Ignore)
        // chunk 3: child of chunk 1 passing close to chunk 2, far from chunk 0.
        let ties = vec![
            OverlapTiePoint {
                chunk_a: 0,
                end_a: ChunkEnd::Distal,
                chunk_b: 1,
                end_b: ChunkEnd::Proximal,
                min_rel_angle: -0.5,
                max_rel_angle: 0.5,
                max_torque: 10.0,
            },
            OverlapTiePoint {
                chunk_a: 0,
                end_a: ChunkEnd::Distal,
                chunk_b: 2,
                end_b: ChunkEnd::Proximal,
                min_rel_angle: -0.5,
                max_rel_angle: 0.5,
                max_torque: 10.0,
            },
            OverlapTiePoint {
                chunk_a: 1,
                end_a: ChunkEnd::Distal,
                chunk_b: 3,
                end_b: ChunkEnd::Proximal,
                min_rel_angle: -0.5,
                max_rel_angle: 0.5,
                max_torque: 10.0,
            },
        ];
        let mut rig = RigState::new(
            vec![
                MicroChunk::new(0, Vec2::new(0.0, 0.0), Vec2::new(0.0, 1.0), 1.0, 1.0, 0.15),
                MicroChunk::new(1, Vec2::new(0.0, 1.0), Vec2::new(-0.1, 2.0), 1.0, 1.0, 0.15),
                MicroChunk::new(2, Vec2::new(0.0, 1.0), Vec2::new(0.1, 2.0), 1.0, 1.0, 0.15),
                MicroChunk::new(
                    3,
                    Vec2::new(-0.1, 2.0),
                    Vec2::new(-0.1, 3.0),
                    1.0,
                    1.0,
                    0.15,
                ),
            ],
            ties,
            MacroScaffold {
                root_pin: Vec2::new(0.0, 0.0),
                guide_anchors: vec![],
                global_scale: 1.0,
            },
        );
        let chunk_landmarks = vec![(0, 1), (1, 2), (1, 3), (2, 4)];
        // Construct two valid frames:
        // - Pair (0, 3) is far apart (~1.0 > 0.30).
        // - Pair (1, 2) are siblings pinned at landmark 1 -> Ignore.
        // - Pair (2, 3) passes at exact distance 0.12 (< 2*0.15 = 0.30) in frame 1.
        let frame0 = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(0.0, 1.0),
            Vec2::new(-0.3, 2.0),
            Vec2::new(0.3, 2.0),
            Vec2::new(-0.3, 3.0),
        ];
        let frame1 = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(0.0, 1.0),
            Vec2::new(-0.06, 2.0),
            Vec2::new(0.06, 2.0),
            Vec2::new(-0.06, 3.0),
        ];
        let stream = MotionStream {
            frames: vec![frame0, frame1],
        };
        infer_empirical_collision_rules(&mut rig, &stream, &chunk_landmarks, 0.0, 0.012, 1.0);

        // Hub siblings (1, 2) -> Ignore.
        assert_eq!(rig.collision_rule(1, 2), CollisionRule::Ignore);
        // Truly separated pair (0, 3) -> full 2 * radius exclusion (extra_margin == 0.0).
        assert_eq!(
            rig.collision_rule(0, 3),
            CollisionRule::Collide {
                extra_margin: 0.0,
                stiffness_scale: EMPIRICAL_COLLISION_STIFFNESS,
            }
        );
        // Non-adjacent pair (2, 3) observed at segment-to-segment distance
        // d_min = 0.12 / sqrt(1 + 0.06^2) (< 0.30) -> capped at 0.95 * d_min.
        let expected_d_min = 0.12 / (1.0 + 0.06_f64 * 0.06).sqrt();
        let expected_clearance = 0.95 * expected_d_min;
        match rig.collision_rule(2, 3) {
            CollisionRule::Collide { extra_margin, .. } => {
                let eff_clearance = rig.chunks[2].radius + rig.chunks[3].radius + extra_margin;
                assert!(
                    (eff_clearance - expected_clearance).abs() < 1e-10,
                    "expected capped clearance {expected_clearance}, got {eff_clearance}"
                );
            }
            other => panic!("expected capped Collide rule for (2, 3), got {other:?}"),
        }

        // Non-sibling pair observed overlapping (d_min = 0.0) -> Ignore.
        let frame_overlap = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(0.0, 1.0),
            Vec2::new(0.0, 2.0),
            Vec2::new(0.0, 2.0),
            Vec2::new(0.0, 3.0),
        ];
        let overlap_stream = MotionStream {
            frames: vec![frame_overlap],
        };
        infer_empirical_collision_rules(
            &mut rig,
            &overlap_stream,
            &chunk_landmarks,
            0.0,
            0.012,
            1.0,
        );
        assert_eq!(rig.collision_rule(2, 3), CollisionRule::Ignore);
    }
}
