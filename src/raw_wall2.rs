//! Raw high-dimensional observation Wall #2 discovery:
//! - Modality A: raw noisy 2D grayscale raster pixel arrays (`80x80`) with zero coordinate labels.
//! - Modality B: high-dimensional mixed latent vectors (`R^64`) with unknown orthonormal mixing.

use std::collections::HashMap;
use std::f64::consts::TAU;
use std::fmt::Write;

use crate::bench::{
    audit_rig_physics, BenchmarkConfig, BenchmarkSuite, HandBenchmarkConfig, HandBenchmarkSuite,
};
use crate::discovery::{
    discover_rig_from_stream, evaluate_discovered_structure, record_unlabeled_motion_stream,
    DiscoveredRig, DiscoveryConfig, DiscoveryEvalGroundTruth, MotionStream, MotionStreamConfig,
    StructuralRecoveryMetrics,
};
use crate::homeostat::HomeostatConfig;
use crate::math::{wrap_angle, SplitMix64, Vec2, EPS};
use crate::policy::Policy;
use crate::rig::{RigState, TaskSpec};
use crate::solver::{run_episode, AblationVariant, VariantConfig};

// ============================================================================
// Shared Camera & Geometry Helpers
// ============================================================================

/// Orthographic camera mapping world 2D coordinates to an `80x80` grayscale raster grid.
#[derive(Clone, Copy, Debug)]
pub struct RasterCamera {
    pub width: usize,
    pub height: usize,
    pub min_x: f64,
    pub min_y: f64,
    pub world_span_x: f64,
    pub world_span_y: f64,
}

impl RasterCamera {
    /// Camera tuned for the 6-chunk articulated arm with root sway and wide joint sweeps.
    pub const fn for_arm() -> Self {
        Self {
            width: 80,
            height: 80,
            min_x: -5.8,
            min_y: -2.2,
            world_span_x: 11.6,
            world_span_y: 9.2,
        }
    }

    /// Camera tuned tightly for the 20-chunk 5-finger branching hand.
    pub const fn for_hand() -> Self {
        Self {
            width: 80,
            height: 80,
            min_x: -2.75,
            min_y: -0.35,
            world_span_x: 5.5,
            world_span_y: 4.35,
        }
    }

    #[inline]
    pub fn world_to_pixel(&self, p: Vec2) -> Vec2 {
        let px = (p.x - self.min_x) / self.world_span_x * ((self.width - 1) as f64);
        let py = (p.y - self.min_y) / self.world_span_y * ((self.height - 1) as f64);
        Vec2::new(px, py)
    }

    #[inline]
    pub fn pixel_to_world(&self, px: Vec2) -> Vec2 {
        let wx = self.min_x + px.x / ((self.width - 1) as f64) * self.world_span_x;
        let wy = self.min_y + px.y / ((self.height - 1) as f64) * self.world_span_y;
        Vec2::new(wx, wy)
    }

    #[inline]
    pub fn pixel_scale_x(&self) -> f64 {
        self.world_span_x / ((self.width - 1) as f64)
    }

    #[inline]
    pub fn pixel_scale_y(&self) -> f64 {
        self.world_span_y / ((self.height - 1) as f64)
    }
}

/// Configuration for generating smooth articulated video trajectories.
#[derive(Clone, Copy, Debug)]
pub struct SmoothStreamConfig {
    pub num_frames: usize,
    pub root_sway_rad: f64,
    /// Maximum per-frame joint angle velocity (rad/frame).
    pub max_ang_step: f64,
    /// Minimum non-adjacent landmark separation in world units to avoid physical self-overlap.
    pub min_non_adj_clearance: f64,
    pub seed: u64,
}

/// Internal ground-truth trajectory (held strictly outside the raw-pixel learner).
#[derive(Clone, Debug)]
pub struct SmoothGroundTruth {
    /// Per-frame world coordinates indexed by shuffled observation landmark ID.
    pub world_frames: Vec<Vec<Vec2>>,
    /// Per-frame pixel coordinates indexed by shuffled observation landmark ID.
    pub pixel_frames: Vec<Vec<Vec2>>,
    /// Canonical undirected edges in shuffled landmark space.
    pub struct_gt: DiscoveryEvalGroundTruth,
}

fn canonical_edge(u: usize, v: usize) -> (usize, usize) {
    if u < v {
        (u, v)
    } else {
        (v, u)
    }
}

/// Generate smooth, continuous, self-avoiding articulated trajectories spanning each joint's
/// full `[min_rel_angle, max_rel_angle]` range so multi-frame pixel tracking works without ID labels.
pub fn generate_smooth_articulated_stream(
    hidden_rig: &RigState,
    camera: &RasterCamera,
    cfg: &SmoothStreamConfig,
) -> SmoothGroundTruth {
    let n_chunks = hidden_rig.chunks.len();
    let n_lm = n_chunks + 1;
    let mut rng = SplitMix64::new(cfg.seed);

    let mut chunk_prox_lm = vec![0usize; n_chunks];
    let mut chunk_dist_lm = vec![0usize; n_chunks];
    for (next_lm, &c) in (1usize..).zip(hidden_rig.topo_order.iter()) {
        chunk_prox_lm[c] = match hidden_rig.parent_chunk[c] {
            Some(p) => chunk_dist_lm[p],
            None => 0,
        };
        chunk_dist_lm[c] = next_lm;
    }

    // Fisher-Yates shuffle so no algorithm can assume landmark index ordering.
    let mut gt_lm_to_obs: Vec<usize> = (0..n_lm).collect();
    for i in (1..n_lm).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        gt_lm_to_obs.swap(i, j);
    }

    // Precompute joint bounds and adjacency mask in canonical landmark space.
    let mut child_bounds: Vec<(f64, f64)> = vec![(0.0, 0.0); n_chunks];
    for tie in &hidden_rig.ties {
        let child = if hidden_rig.chunk_depth[tie.chunk_a] <= hidden_rig.chunk_depth[tie.chunk_b] {
            tie.chunk_b
        } else {
            tie.chunk_a
        };
        child_bounds[child] = (tie.min_rel_angle, tie.max_rel_angle);
    }
    let root_chunk = hidden_rig.topo_order[0];
    let root_base_angle =
        (hidden_rig.rest_chunks[root_chunk].1 - hidden_rig.rest_chunks[root_chunk].0).angle();
    let root_pos = hidden_rig.scaffold.root_pin;

    // Build smooth incommensurate-frequency sinusoidal sweeps + small random phase drift
    // so every joint traverses its entire range cleanly and moves smoothly frame-to-frame.
    let mut rel_angles = vec![0.0; n_chunks];
    let mut ang_vel = vec![0.0; n_chunks];
    let mut rel_phase = vec![0.0; n_chunks];
    let mut rel_freq = vec![0.0; n_chunks];

    let mut is_adj = vec![false; n_lm * n_lm];
    for c in 0..n_chunks {
        let a = chunk_prox_lm[c];
        let b = chunk_dist_lm[c];
        is_adj[a * n_lm + b] = true;
        is_adj[b * n_lm + a] = true;

        let (lo, hi) = if hidden_rig.parent_chunk[c].is_some() {
            child_bounds[c]
        } else {
            (-cfg.root_sway_rad, cfg.root_sway_rad)
        };
        let mid = 0.5 * (lo + hi);
        let half = 0.5 * (hi - lo);
        rel_phase[c] = rng.uniform(0.0, TAU);
        // Distinct slow non-harmonic cycle counts so every joint smoothly sweeps its full limits
        // without exceeding per-frame tracking speed or creating correlated chords.
        let cycles = 1.8 + ((c * 5 + 1) % 7) as f64 * 0.37 + rng.uniform(0.0, 0.20);
        rel_freq[c] = TAU * cycles / (cfg.num_frames.max(1) as f64);
        rel_angles[c] = mid + 0.75 * half * rel_phase[c].sin();
    }

    let fk = |rel: &[f64], out: &mut [Vec2]| {
        out[0] = root_pos;
        let mut world_ang = vec![0.0; n_chunks];
        for &c in &hidden_rig.topo_order {
            let ang = if let Some(p) = hidden_rig.parent_chunk[c] {
                wrap_angle(world_ang[p] + rel[c])
            } else {
                wrap_angle(root_base_angle + rel[c])
            };
            world_ang[c] = ang;
            let len = hidden_rig.chunks[c].target_len;
            out[chunk_dist_lm[c]] = out[chunk_prox_lm[c]] + Vec2::new(ang.cos(), ang.sin()) * len;
        }
    };

    let mut cur_pts = vec![Vec2::zero(); n_lm];
    let mut cand_pts = vec![Vec2::zero(); n_lm];
    let mut cand_rel = rel_angles.clone();
    fk(&rel_angles, &mut cur_pts);

    let min_clear_sq = cfg.min_non_adj_clearance * cfg.min_non_adj_clearance;
    let margin_px = 3.5;

    let valid_pose = |pts: &[Vec2]| -> bool {
        for (i, &pi) in pts.iter().enumerate() {
            let p_px = camera.world_to_pixel(pi);
            if p_px.x < margin_px
                || p_px.x > (camera.width - 1) as f64 - margin_px
                || p_px.y < margin_px
                || p_px.y > (camera.height - 1) as f64 - margin_px
            {
                return false;
            }
            if cfg.min_non_adj_clearance > 0.0 {
                for (j, &pj) in pts.iter().enumerate().skip(i + 1) {
                    if !is_adj[i * n_lm + j] && (pj - pi).norm_sq() < min_clear_sq {
                        return false;
                    }
                }
            }
        }
        true
    };

    // Ensure initial pose sits comfortably inside viewport and clearance bounds.
    if !valid_pose(&cur_pts) {
        for c in 0..n_chunks {
            let (lo, hi) = if hidden_rig.parent_chunk[c].is_some() {
                child_bounds[c]
            } else {
                (-cfg.root_sway_rad, cfg.root_sway_rad)
            };
            rel_angles[c] = 0.5 * (lo + hi);
        }
        fk(&rel_angles, &mut cur_pts);
    }

    let mut world_frames = Vec::with_capacity(cfg.num_frames);
    let mut pixel_frames = Vec::with_capacity(cfg.num_frames);

    for t in 0..cfg.num_frames {
        if t > 0 {
            // Try sweeping smoothly toward target wave; damp or backtrack if a joint clips/collides.
            let mut accepted = false;
            for attempt in 0..4 {
                let scale = match attempt {
                    0 => 1.0,
                    1 => 0.5,
                    2 => 0.25,
                    _ => 0.0,
                };
                for c in 0..n_chunks {
                    let (lo, hi) = if hidden_rig.parent_chunk[c].is_some() {
                        child_bounds[c]
                    } else {
                        (-cfg.root_sway_rad, cfg.root_sway_rad)
                    };
                    let mid = 0.5 * (lo + hi);
                    let half = 0.5 * (hi - lo);
                    // Overdriven smooth wave clamped to [lo, hi] ensures joints actually dwell near
                    // their true anatomical limits instead of losing amplitude to velocity damping.
                    let s = (rel_phase[c] + rel_freq[c] * (t as f64)).sin();
                    let wave = (1.65 * s).clamp(-1.0, 1.0);
                    let target = mid + half * wave;
                    let desired = (target - rel_angles[c]) * 0.55 + rng.gaussian(0.008);
                    let v = (0.35 * ang_vel[c] + 0.65 * desired)
                        .clamp(-cfg.max_ang_step, cfg.max_ang_step);
                    cand_rel[c] = (rel_angles[c] + v * scale).clamp(lo, hi);
                }
                fk(&cand_rel, &mut cand_pts);
                if scale == 0.0 || valid_pose(&cand_pts) {
                    for c in 0..n_chunks {
                        ang_vel[c] = cand_rel[c] - rel_angles[c];
                        rel_angles[c] = cand_rel[c];
                    }
                    std::mem::swap(&mut cur_pts, &mut cand_pts);
                    accepted = true;
                    break;
                }
            }
            if !accepted {
                ang_vel.fill(0.0);
            }
        }

        let mut wf = vec![Vec2::zero(); n_lm];
        let mut pf = vec![Vec2::zero(); n_lm];
        for (gt_id, &pos) in cur_pts.iter().enumerate() {
            let obs_id = gt_lm_to_obs[gt_id];
            wf[obs_id] = pos;
            pf[obs_id] = camera.world_to_pixel(pos);
        }
        world_frames.push(wf);
        pixel_frames.push(pf);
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

    SmoothGroundTruth {
        world_frames,
        pixel_frames,
        struct_gt: DiscoveryEvalGroundTruth {
            gt_lm_to_obs,
            gt_edges,
            gt_lengths,
            gt_tie_pairs,
            gt_tie_bounds,
            gt_chunk_landmarks,
            gt_root_lm,
        },
    }
}

// ============================================================================
// Modality A — Raw Noisy 2D Grayscale Raster Renderer
// ============================================================================

/// Visual appearance parameters for rasterizing joint markers and bone strokes.
#[derive(Clone, Copy, Debug)]
pub struct RasterRenderConfig {
    /// Gaussian joint marker standard deviation in pixels.
    pub marker_sigma_px: f64,
    /// Peak intensity of each joint marker.
    pub marker_amp: f64,
    /// Faint connecting bone stroke width (sigma in pixels).
    pub bone_sigma_px: f64,
    /// Peak intensity of faint bone strokes (kept well below markers).
    pub bone_amp: f64,
    /// Additive i.i.d. per-pixel Gaussian sensor noise std dev.
    pub sigma_px: f64,
}

impl Default for RasterRenderConfig {
    fn default() -> Self {
        Self {
            marker_sigma_px: 1.05,
            marker_amp: 1.0,
            bone_sigma_px: 0.55,
            bone_amp: 0.16,
            sigma_px: 0.0,
        }
    }
}

/// Rasterize one frame of joint markers + faint bone strokes into a flat `W*H` grayscale array.
pub fn render_raster_frame(
    pixel_pts: &[Vec2],
    edges: &[(usize, usize)],
    width: usize,
    height: usize,
    cfg: &RasterRenderConfig,
    rng: &mut SplitMix64,
) -> Vec<f64> {
    let mut img = vec![0.0_f64; width * height];

    // 1. Faint bone strokes first so joint markers sit clearly on top.
    if cfg.bone_amp > 0.0 {
        let inv_2s2 = 0.5 / (cfg.bone_sigma_px * cfg.bone_sigma_px).max(1e-6);
        let pad = (cfg.bone_sigma_px * 3.0).ceil() as isize;
        for &(u, v) in edges {
            let a = pixel_pts[u];
            let b = pixel_pts[v];
            let ab = b - a;
            let len_sq = ab.norm_sq().max(1e-9);
            let min_x = ((a.x.min(b.x).floor() as isize) - pad).max(0) as usize;
            let max_x = ((a.x.max(b.x).ceil() as isize) + pad).min((width - 1) as isize) as usize;
            let min_y = ((a.y.min(b.y).floor() as isize) - pad).max(0) as usize;
            let max_y = ((a.y.max(b.y).ceil() as isize) + pad).min((height - 1) as isize) as usize;
            for y in min_y..=max_y {
                let fy = y as f64;
                for x in min_x..=max_x {
                    let fx = x as f64;
                    let ap = Vec2::new(fx - a.x, fy - a.y);
                    let t = (ap.dot(ab) / len_sq).clamp(0.0, 1.0);
                    let q = a + ab * t;
                    let d2 = (fx - q.x) * (fx - q.x) + (fy - q.y) * (fy - q.y);
                    let val = cfg.bone_amp * (-d2 * inv_2s2).exp();
                    let slot = &mut img[y * width + x];
                    if val > *slot {
                        *slot = val;
                    }
                }
            }
        }
    }

    // 2. Soft isotropic Gaussian joint markers (max-composited so nearby joints stay sharp peaks).
    let inv_2s2 = 0.5 / (cfg.marker_sigma_px * cfg.marker_sigma_px).max(1e-6);
    let pad = (cfg.marker_sigma_px * 3.5).ceil() as isize;
    for &p in pixel_pts {
        let min_x = ((p.x.floor() as isize) - pad).max(0) as usize;
        let max_x = ((p.x.ceil() as isize) + pad).min((width - 1) as isize) as usize;
        let min_y = ((p.y.floor() as isize) - pad).max(0) as usize;
        let max_y = ((p.y.ceil() as isize) + pad).min((height - 1) as isize) as usize;
        for y in min_y..=max_y {
            let dy = (y as f64) - p.y;
            for x in min_x..=max_x {
                let dx = (x as f64) - p.x;
                let d2 = dx * dx + dy * dy;
                let val = cfg.marker_amp * (-d2 * inv_2s2).exp();
                let slot = &mut img[y * width + x];
                if val > *slot {
                    *slot = val;
                }
            }
        }
    }

    // 3. Additive Gaussian pixel sensor noise.
    if cfg.sigma_px > 0.0 {
        for px in &mut img {
            *px = (*px + rng.gaussian(cfg.sigma_px)).clamp(0.0, 1.5);
        }
    }

    img
}

/// Render an entire sequence of unlabeled raw pixel frames (`Vec<Vec<f64>>`).
pub fn render_raw_pixel_stream(
    gt: &SmoothGroundTruth,
    camera: &RasterCamera,
    cfg: &RasterRenderConfig,
    seed: u64,
) -> Vec<Vec<f64>> {
    let mut rng = SplitMix64::new(seed);
    gt.pixel_frames
        .iter()
        .map(|pf| {
            render_raster_frame(
                pf,
                &gt.struct_gt.gt_edges,
                camera.width,
                camera.height,
                cfg,
                &mut rng,
            )
        })
        .collect()
}

// ============================================================================
// Modality A — Unsupervised Vision -> Keypoint -> Hungarian Tracker
// ============================================================================

/// Separable 5-tap normalized Gaussian smoothing kernel (`sigma ~ 0.9 px`).
fn gaussian_smooth_5x5(src: &[f64], width: usize, height: usize) -> Vec<f64> {
    const K: [f64; 5] = [0.06136, 0.24477, 0.38774, 0.24477, 0.06136];
    let mut tmp = vec![0.0_f64; width * height];
    let mut dst = vec![0.0_f64; width * height];

    // Horizontal pass.
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let mut acc = 0.0;
            for (di, &w) in K.iter().enumerate() {
                let ix = (x as isize + di as isize - 2).clamp(0, (width - 1) as isize) as usize;
                acc += w * src[row + ix];
            }
            tmp[row + x] = acc;
        }
    }

    // Vertical pass.
    for y in 0..height {
        for x in 0..width {
            let mut acc = 0.0;
            for (di, &w) in K.iter().enumerate() {
                let iy = (y as isize + di as isize - 2).clamp(0, (height - 1) as isize) as usize;
                acc += w * tmp[iy * width + x];
            }
            dst[y * width + x] = acc;
        }
    }

    dst
}

/// Robustly estimate background pixel noise std via Median Absolute Deviation (MAD).
fn estimate_mad_sigma(values: &[f64]) -> (f64, f64) {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    let med = sorted[mid];
    let mut abs_dev: Vec<f64> = sorted.iter().map(|&v| (v - med).abs()).collect();
    abs_dev.sort_by(f64::total_cmp);
    let mad = abs_dev[mid];
    (med, 1.4826 * mad)
}

#[inline]
fn parabolic_subpixel_offset(left: f64, center: f64, right: f64) -> f64 {
    let eps = 1e-6;
    if left > eps && center > eps && right > eps {
        let l = left.ln();
        let c = center.ln();
        let r = right.ln();
        let denom = 2.0 * (l - 2.0 * c + r);
        if denom < -1e-9 {
            let off = (l - r) / denom;
            if off.is_finite() && off.abs() <= 0.55 {
                return off.clamp(-0.5, 0.5);
            }
        }
    }
    let denom = 2.0 * (left - 2.0 * center + right);
    if denom < -1e-9 {
        ((left - right) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    }
}

/// Extract unlabeled sub-pixel keypoint centroids from a single raw grayscale raster frame.
/// Automatically filters both background sensor noise (via MAD) and faint bone ridges.
pub fn extract_keypoints_from_frame(frame: &[f64], width: usize, height: usize) -> Vec<Vec2> {
    assert_eq!(
        frame.len(),
        width * height,
        "pixel buffer size {} != {}x{}",
        frame.len(),
        width,
        height
    );
    let smoothed = gaussian_smooth_5x5(frame, width, height);
    let (bg_med, bg_sigma) = estimate_mad_sigma(&smoothed);
    let frame_max = smoothed.iter().copied().fold(0.0_f64, f64::max);
    // Relative peak floor rejects faint smoothed bone strokes; MAD floor rejects sensor noise.
    let threshold = (bg_med + 9.0 * bg_sigma).max(bg_med + 0.36 * (frame_max - bg_med));

    let mut peaks = Vec::new();
    for y in 1..(height - 1) {
        let row = y * width;
        for x in 1..(width - 1) {
            let c = smoothed[row + x];
            if c <= threshold {
                continue;
            }
            // Strict 8-neighbor local maximum (tie-break lexicographically to prevent duplicates).
            let mut is_max = true;
            for ny in (y - 1)..=(y + 1) {
                let nrow = ny * width;
                for nx in (x - 1)..=(x + 1) {
                    if nx == x && ny == y {
                        continue;
                    }
                    let nb = smoothed[nrow + nx];
                    let earlier = (ny < y) || (ny == y && nx < x);
                    if nb > c || (nb == c && earlier) {
                        is_max = false;
                        break;
                    }
                }
                if !is_max {
                    break;
                }
            }
            if !is_max {
                continue;
            }

            let dx = parabolic_subpixel_offset(smoothed[row + x - 1], c, smoothed[row + x + 1]);
            let dy = parabolic_subpixel_offset(
                smoothed[(y - 1) * width + x],
                c,
                smoothed[(y + 1) * width + x],
            );
            peaks.push(Vec2::new(x as f64 + dx, y as f64 + dy));
        }
    }

    // Non-maximum suppression safeguard against noise double-peaks within 1.8 px.
    peaks.sort_by(|a, b| {
        let va = smoothed[(a.y.round() as usize) * width + (a.x.round() as usize)];
        let vb = smoothed[(b.y.round() as usize) * width + (b.x.round() as usize)];
        vb.total_cmp(&va)
    });
    let mut kept: Vec<Vec2> = Vec::with_capacity(peaks.len());
    for p in peaks {
        if kept.iter().all(|q| (*q - p).norm_sq() >= 1.8 * 1.8) {
            kept.push(p);
        }
    }
    kept
}

/// Solve minimum-cost rectangular linear assignment (Hungarian / Kuhn-Munkres algorithm).
/// Returns `row_to_col[i] = Some(j)` for matched pairs.
pub fn solve_hungarian(cost: &[Vec<f64>]) -> Vec<Option<usize>> {
    let n_rows = cost.len();
    if n_rows == 0 {
        return Vec::new();
    }
    let n_cols = cost[0].len();
    if n_cols == 0 {
        return vec![None; n_rows];
    }
    let transposed = n_rows > n_cols;
    let (n, m) = if transposed {
        (n_cols, n_rows)
    } else {
        (n_rows, n_cols)
    };

    // Standard O(n^2 * m) potentials-based Kuhn-Munkres with 1-based indexing.
    let mut u = vec![0.0_f64; n + 1];
    let mut v = vec![0.0_f64; m + 1];
    let mut p = vec![0usize; m + 1];
    let mut way = vec![0usize; m + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![f64::INFINITY; m + 1];
        let mut used = vec![false; m + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;
            for j in 1..=m {
                if used[j] {
                    continue;
                }
                let c = if transposed {
                    cost[j - 1][i0 - 1]
                } else {
                    cost[i0 - 1][j - 1]
                };
                let cur = c - u[i0] - v[j];
                if cur < minv[j] {
                    minv[j] = cur;
                    way[j] = j0;
                }
                if minv[j] < delta {
                    delta = minv[j];
                    j1 = j;
                }
            }
            for j in 0..=m {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut result = vec![None; n_rows];
    for j in 1..=m {
        if p[j] != 0 {
            if transposed {
                result[j - 1] = Some(p[j] - 1);
            } else {
                result[p[j] - 1] = Some(j - 1);
            }
        }
    }
    result
}

/// Output of unsupervised multi-frame keypoint tracking over raw pixel arrays.
#[derive(Clone, Debug)]
pub struct TrackedPixelStream {
    /// Pixel-space trajectories: `frames[t][track_id] = Vec2`.
    pub pixel_stream: MotionStream,
    /// Mean raw keypoint count detected per frame.
    pub mean_dets_per_frame: f64,
    /// Number of persistent tracks retained automatically.
    pub num_tracks: usize,
    /// Fraction of frames with direct (non-coasted) observation across retained tracks.
    pub observation_coverage: f64,
}

struct TrackState {
    pos: Vec2,
    vel: Vec2,
    history: Vec<Vec2>,
    observed_count: usize,
    missed_streak: usize,
}

/// Track unlabeled sub-pixel detections across raw pixel frames using constant-velocity
/// prediction and optimal Hungarian assignment. Never sees landmark count or IDs.
pub fn track_keypoints_from_pixels(
    raw_frames: &[Vec<f64>],
    width: usize,
    height: usize,
    max_gate_px: f64,
) -> TrackedPixelStream {
    let n_frames = raw_frames.len();
    assert!(n_frames >= 2, "tracking requires at least 2 pixel frames");

    let mut total_dets = 0usize;
    let mut tracks: Vec<TrackState> = Vec::new();
    let max_miss_coast = 8usize;

    for (t, raw) in raw_frames.iter().enumerate() {
        let dets = extract_keypoints_from_frame(raw, width, height);
        total_dets += dets.len();

        if t == 0 {
            for &d in &dets {
                tracks.push(TrackState {
                    pos: d,
                    vel: Vec2::zero(),
                    history: vec![d],
                    observed_count: 1,
                    missed_streak: 0,
                });
            }
            continue;
        }

        // Build cost matrix with soft dummy cost above `max_gate_px` to avoid forced bad matches.
        let gate_penalty = max_gate_px * 2.5;
        let mut cost = vec![vec![gate_penalty; dets.len()]; tracks.len()];
        for (i, tr) in tracks.iter().enumerate() {
            let pred = tr.pos + tr.vel * 0.65;
            for (j, &d) in dets.iter().enumerate() {
                let dist = (d - pred).norm();
                if dist <= max_gate_px {
                    cost[i][j] = dist;
                }
            }
        }

        let assign = solve_hungarian(&cost);
        let mut det_used = vec![false; dets.len()];
        for (i, tr) in tracks.iter_mut().enumerate() {
            let matched = assign[i].filter(|&j| cost[i][j] <= max_gate_px);
            if let Some(j) = matched {
                det_used[j] = true;
                let d = dets[j];
                tr.vel = tr.vel * 0.35 + (d - tr.pos) * 0.65;
                tr.pos = d;
                tr.observed_count += 1;
                tr.missed_streak = 0;
            } else {
                // Temporarily coast at damped predicted position on rare brief occlusion.
                tr.vel = tr.vel * 0.5;
                tr.pos += tr.vel;
                tr.missed_streak += 1;
            }
            tr.history.push(tr.pos);
        }

        // Spawn new tracks for genuinely unmatched detections (filtering isolated 1-frame blips later).
        for (j, &d) in dets.iter().enumerate() {
            if !det_used[j] {
                let mut hist = vec![d; t + 1];
                hist[t] = d;
                tracks.push(TrackState {
                    pos: d,
                    vel: Vec2::zero(),
                    history: hist,
                    observed_count: 1,
                    missed_streak: 0,
                });
            }
        }
        // Cap runaway coasting for dead tracks (keep them frozen only if already long-lived).
        for tr in &mut tracks {
            if tr.missed_streak > max_miss_coast {
                tr.vel = Vec2::zero();
            }
        }
    }

    // Retain persistent tracks observed across >= 90% of frames.
    let min_obs = ((n_frames as f64) * 0.90).ceil() as usize;
    let retained: Vec<&TrackState> = tracks
        .iter()
        .filter(|tr| tr.observed_count >= min_obs)
        .collect();
    let num_tracks = retained.len();
    let mut frames = Vec::with_capacity(n_frames);
    for t in 0..n_frames {
        let mut f = Vec::with_capacity(num_tracks);
        for tr in &retained {
            f.push(tr.history[t]);
        }
        frames.push(f);
    }
    let obs_sum: usize = retained.iter().map(|tr| tr.observed_count).sum();
    let observation_coverage = if num_tracks > 0 {
        obs_sum as f64 / ((num_tracks * n_frames) as f64)
    } else {
        0.0
    };

    TrackedPixelStream {
        pixel_stream: MotionStream { frames },
        mean_dets_per_frame: total_dets as f64 / (n_frames as f64),
        num_tracks,
        observation_coverage,
    }
}

/// Post-hoc evaluation of unsupervised keypoint detection & tracking ID consistency.
#[derive(Clone, Copy, Debug)]
pub struct KeypointTrackingAudit {
    /// F1 score (%) of matching tracked identities to ground-truth landmarks.
    pub kp_f1_pct: f64,
    /// Mean sub-pixel localization error (in pixels) across matched tracks.
    pub subpx_rmse_px: f64,
    /// Number of frame-to-frame ID switches / outlier jumps (> 1.5 px error).
    pub id_swaps: usize,
    /// Mapping from GT landmark id -> matched track id.
    pub gt_to_track_count: usize,
}

/// Align unsupervised tracks to GT landmarks via Hungarian assignment strictly for evaluation.
pub fn audit_keypoint_tracking(
    tracked: &TrackedPixelStream,
    gt_pixel_frames: &[Vec<Vec2>],
) -> (KeypointTrackingAudit, HashMap<usize, usize>) {
    let n_frames = gt_pixel_frames.len();
    let n_gt = gt_pixel_frames[0].len();
    let n_tr = tracked.num_tracks;
    if n_tr == 0 {
        return (
            KeypointTrackingAudit {
                kp_f1_pct: 0.0,
                subpx_rmse_px: f64::NAN,
                id_swaps: n_gt,
                gt_to_track_count: 0,
            },
            HashMap::new(),
        );
    }

    let mut cost = vec![vec![0.0_f64; n_tr]; n_gt];
    for g in 0..n_gt {
        for tr in 0..n_tr {
            let mut sum = 0.0;
            for t in 0..n_frames {
                sum += (tracked.pixel_stream.frames[t][tr] - gt_pixel_frames[t][g]).norm();
            }
            cost[g][tr] = sum / (n_frames as f64);
        }
    }

    let assign = solve_hungarian(&cost);
    let mut gt_to_track = HashMap::new();
    let mut sq_err_sum = 0.0;
    let mut total_obs = 0usize;
    let mut id_swaps = 0usize;
    let mut matched = 0usize;

    for (g, opt_tr) in assign.into_iter().enumerate() {
        let Some(tr) = opt_tr else {
            continue;
        };
        if cost[g][tr] > 1.0 {
            continue;
        }
        matched += 1;
        gt_to_track.insert(g, tr);
        let mut prev_ok = true;
        for t in 0..n_frames {
            let e = (tracked.pixel_stream.frames[t][tr] - gt_pixel_frames[t][g]).norm();
            sq_err_sum += e * e;
            total_obs += 1;
            let ok = e <= 1.5;
            if prev_ok && !ok {
                id_swaps += 1;
            }
            prev_ok = ok;
        }
    }

    let precision = matched as f64 / (n_tr as f64);
    let recall = matched as f64 / (n_gt as f64);
    let f1 = if precision + recall > 0.0 {
        2.0 * precision * recall / (precision + recall)
    } else {
        0.0
    };
    let rmse = if total_obs > 0 {
        (sq_err_sum / (total_obs as f64)).sqrt()
    } else {
        f64::NAN
    };

    (
        KeypointTrackingAudit {
            kp_f1_pct: 100.0 * f1,
            subpx_rmse_px: rmse,
            id_swaps,
            gt_to_track_count: matched,
        },
        gt_to_track,
    )
}

/// Remap `DiscoveryEvalGroundTruth` landmark IDs from original shuffled IDs to track IDs.
fn remap_struct_gt_to_tracks(
    gt: &DiscoveryEvalGroundTruth,
    gt_to_track: &HashMap<usize, usize>,
) -> Option<DiscoveryEvalGroundTruth> {
    let n_lm = gt.gt_lm_to_obs.len();
    let mut new_gt_lm_to_obs = Vec::with_capacity(n_lm);
    for &obs_id in &gt.gt_lm_to_obs {
        new_gt_lm_to_obs.push(*gt_to_track.get(&obs_id)?);
    }
    let mut new_chunk_lms = Vec::with_capacity(gt.gt_chunk_landmarks.len());
    let mut new_edges = Vec::with_capacity(gt.gt_edges.len());
    for &(u, v) in &gt.gt_chunk_landmarks {
        let nu = *gt_to_track.get(&u)?;
        let nv = *gt_to_track.get(&v)?;
        new_chunk_lms.push((nu, nv));
        new_edges.push(canonical_edge(nu, nv));
    }
    let new_root = *gt_to_track.get(&gt.gt_root_lm)?;
    Some(DiscoveryEvalGroundTruth {
        gt_lm_to_obs: new_gt_lm_to_obs,
        gt_edges: new_edges,
        gt_lengths: gt.gt_lengths.clone(),
        gt_tie_pairs: gt.gt_tie_pairs.clone(),
        gt_tie_bounds: gt.gt_tie_bounds.clone(),
        gt_chunk_landmarks: new_chunk_lms,
        gt_root_lm: new_root,
    })
}

// ============================================================================
// Modality B — High-Dimensional Mixed Latent Stream (R^64 -> PCA -> R^2)
// ============================================================================

/// Configuration for generating high-dimensional random-projected latent streams.
#[derive(Clone, Copy, Debug)]
pub struct LatentStreamConfig {
    pub ambient_dim: usize,
    pub num_frames: usize,
    pub sigma_latent: f64,
    pub root_sway_rad: f64,
    pub seed: u64,
}

impl Default for LatentStreamConfig {
    fn default() -> Self {
        Self {
            ambient_dim: 64,
            num_frames: 600,
            sigma_latent: 0.01,
            root_sway_rad: 0.35,
            seed: 2026_5000,
        }
    }
}

/// High-dimensional unlabeled observations: `frames[t][obs_lm_id] = Vec<f64>` of length `D`.
#[derive(Clone, Debug)]
pub struct LatentMotionStream {
    pub ambient_dim: usize,
    pub frames: Vec<Vec<Vec<f64>>>,
}

/// Hidden mixing matrix `Q in R^{D x 2}` and translation bias `b in R^D` held outside learner.
#[derive(Clone, Debug)]
pub struct LatentGroundTruth {
    pub q_col0: Vec<f64>,
    pub q_col1: Vec<f64>,
    pub bias: Vec<f64>,
    pub clean_2d: MotionStream,
    pub struct_gt: DiscoveryEvalGroundTruth,
}

fn dot_nd(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm_nd(a: &[f64]) -> f64 {
    dot_nd(a, a).sqrt()
}

/// Build an unknown random orthonormal mixing matrix `Q in R^{D x 2}` using Gram-Schmidt.
fn sample_orthonormal_pair(dim: usize, rng: &mut SplitMix64) -> (Vec<f64>, Vec<f64>) {
    let mut q0: Vec<f64> = (0..dim).map(|_| rng.gaussian(1.0)).collect();
    let n0 = norm_nd(&q0).max(EPS);
    for x in &mut q0 {
        *x /= n0;
    }

    let mut q1: Vec<f64> = (0..dim).map(|_| rng.gaussian(1.0)).collect();
    let proj = dot_nd(&q1, &q0);
    for (x, &y) in q1.iter_mut().zip(&q0) {
        *x -= proj * y;
    }
    let n1 = norm_nd(&q1).max(EPS);
    for x in &mut q1 {
        *x /= n1;
    }
    (q0, q1)
}

/// Lift unlabeled 2D landmark motions into `R^D` via `y_{i,t} = Q * p_{i,t} + b + noise`.
pub fn generate_latent_stream(
    hidden_rig: &RigState,
    cfg: &LatentStreamConfig,
) -> (LatentMotionStream, LatentGroundTruth) {
    let (clean_2d, struct_gt) = record_unlabeled_motion_stream(
        hidden_rig,
        &MotionStreamConfig {
            num_frames: cfg.num_frames,
            sigma_obs: 0.0,
            root_sway_rad: cfg.root_sway_rad,
            seed: cfg.seed,
        },
    );
    let mut rng = SplitMix64::new(cfg.seed ^ 0xA5A5_5A5A_1234_5678);
    let (q_col0, q_col1) = sample_orthonormal_pair(cfg.ambient_dim, &mut rng);
    let bias: Vec<f64> = (0..cfg.ambient_dim)
        .map(|_| rng.uniform(-2.0, 2.0))
        .collect();

    let mut frames = Vec::with_capacity(cfg.num_frames);
    for f2 in &clean_2d.frames {
        let mut fd = Vec::with_capacity(f2.len());
        for &p in f2 {
            let mut y = Vec::with_capacity(cfg.ambient_dim);
            for d in 0..cfg.ambient_dim {
                let noise = if cfg.sigma_latent > 0.0 {
                    rng.gaussian(cfg.sigma_latent)
                } else {
                    0.0
                };
                y.push(q_col0[d] * p.x + q_col1[d] * p.y + bias[d] + noise);
            }
            fd.push(y);
        }
        frames.push(fd);
    }

    (
        LatentMotionStream {
            ambient_dim: cfg.ambient_dim,
            frames,
        },
        LatentGroundTruth {
            q_col0,
            q_col1,
            bias,
            clean_2d,
            struct_gt,
        },
    )
}

/// Output of unsupervised PCA/SVD dimensionality reduction (`R^D -> R^2`).
#[derive(Clone, Debug)]
pub struct PcaRecoveryResult {
    pub stream_2d: MotionStream,
    pub u0: Vec<f64>,
    pub u1: Vec<f64>,
    pub mean: Vec<f64>,
    pub lambda0: f64,
    pub lambda1: f64,
    pub explained_var_ratio: f64,
    pub est_noise_sigma: f64,
}

fn mat_vec(cov: &[f64], dim: usize, x: &[f64], out: &mut [f64]) {
    for r in 0..dim {
        let row = &cov[r * dim..(r + 1) * dim];
        let mut s = 0.0;
        for c in 0..dim {
            s += row[c] * x[c];
        }
        out[r] = s;
    }
}

/// Recover the 2D kinematic subspace from unlabeled `R^D` vectors via power-iteration PCA/SVD.
pub fn recover_2d_subspace_pca(stream: &LatentMotionStream) -> PcaRecoveryResult {
    let dim = stream.ambient_dim;
    let n_frames = stream.frames.len();
    let n_lm = stream.frames[0].len();
    let total_samples = (n_frames * n_lm) as f64;

    // 1. Sample mean in R^D.
    let mut mean = vec![0.0_f64; dim];
    for frame in &stream.frames {
        for y in frame {
            for d in 0..dim {
                mean[d] += y[d];
            }
        }
    }
    for m in &mut mean {
        *m /= total_samples;
    }

    // 2. Sample covariance matrix C = (1 / M) * sum (y - mu)(y - mu)^T.
    let mut cov = vec![0.0_f64; dim * dim];
    let mut centered = vec![0.0_f64; dim];
    for frame in &stream.frames {
        for y in frame {
            for d in 0..dim {
                centered[d] = y[d] - mean[d];
            }
            for r in 0..dim {
                let cr = centered[r];
                let row = &mut cov[r * dim..(r + 1) * dim];
                for c in r..dim {
                    row[c] += cr * centered[c];
                }
            }
        }
    }
    let inv_m = 1.0 / total_samples;
    for r in 0..dim {
        for c in r..dim {
            let v = cov[r * dim + c] * inv_m;
            cov[r * dim + c] = v;
            cov[c * dim + r] = v;
        }
    }

    let trace: f64 = (0..dim).map(|d| cov[d * dim + d]).sum();

    // 3. Extract top 2 orthonormal eigenvectors via power iteration with deflation.
    let mut rng = SplitMix64::new(0x5CA0_2026_0001);
    let mut u0: Vec<f64> = (0..dim).map(|_| rng.gaussian(1.0)).collect();
    let n0 = norm_nd(&u0).max(EPS);
    for x in &mut u0 {
        *x /= n0;
    }
    let mut buf = vec![0.0_f64; dim];
    for _ in 0..100 {
        mat_vec(&cov, dim, &u0, &mut buf);
        let n = norm_nd(&buf).max(EPS);
        for d in 0..dim {
            u0[d] = buf[d] / n;
        }
    }
    mat_vec(&cov, dim, &u0, &mut buf);
    let lambda0 = dot_nd(&u0, &buf).max(0.0);

    // Deflate C_1 = C - lambda0 * u0 * u0^T.
    let mut cov1 = cov;
    for r in 0..dim {
        let ur = lambda0 * u0[r];
        for c in 0..dim {
            cov1[r * dim + c] -= ur * u0[c];
        }
    }

    let mut u1: Vec<f64> = (0..dim).map(|_| rng.gaussian(1.0)).collect();
    let p = dot_nd(&u1, &u0);
    for d in 0..dim {
        u1[d] -= p * u0[d];
    }
    let n1 = norm_nd(&u1).max(EPS);
    for x in &mut u1 {
        *x /= n1;
    }
    for _ in 0..120 {
        mat_vec(&cov1, dim, &u1, &mut buf);
        // Re-orthogonalize against u0 to prevent numerical drift.
        let proj = dot_nd(&buf, &u0);
        for d in 0..dim {
            buf[d] -= proj * u0[d];
        }
        let n = norm_nd(&buf).max(EPS);
        for d in 0..dim {
            u1[d] = buf[d] / n;
        }
    }
    mat_vec(&cov1, dim, &u1, &mut buf);
    let lambda1 = dot_nd(&u1, &buf).max(0.0);

    let explained_var_ratio = if trace > EPS {
        (lambda0 + lambda1) / trace
    } else {
        0.0
    };
    let residual_trace = (trace - lambda0 - lambda1).max(0.0);
    let est_noise_sigma = if dim > 2 {
        (residual_trace / ((dim - 2) as f64)).sqrt()
    } else {
        0.0
    };

    // 4. Project every frame into the recovered 2D latent subspace.
    let mut frames_2d = Vec::with_capacity(n_frames);
    for frame in &stream.frames {
        let mut f2 = Vec::with_capacity(n_lm);
        for y in frame {
            let mut sx = 0.0;
            let mut sy = 0.0;
            for d in 0..dim {
                let c = y[d] - mean[d];
                sx += u0[d] * c;
                sy += u1[d] * c;
            }
            f2.push(Vec2::new(sx, sy));
        }
        frames_2d.push(f2);
    }

    PcaRecoveryResult {
        stream_2d: MotionStream { frames: frames_2d },
        u0,
        u1,
        mean,
        lambda0,
        lambda1,
        explained_var_ratio,
        est_noise_sigma,
    }
}

/// Measure Grassmannian subspace fidelity `||Q^T U||_F^2 / 2` in `[0, 1]`.
pub fn subspace_fidelity(pca: &PcaRecoveryResult, gt: &LatentGroundTruth) -> f64 {
    let a = dot_nd(&gt.q_col0, &pca.u0);
    let b = dot_nd(&gt.q_col0, &pca.u1);
    let c = dot_nd(&gt.q_col1, &pca.u0);
    let d = dot_nd(&gt.q_col1, &pca.u1);
    0.5 * (a * a + b * b + c * c + d * d)
}

/// Compute mean absolute pairwise Euclidean distance error between raw `R^D` vectors and `R^2`.
/// Demonstrates rotational invariance (exact `~1e-15` when clean, tiny bias when debiased).
pub fn pairwise_distance_invariance_mae(
    latent: &LatentMotionStream,
    clean_2d: &MotionStream,
    noise_sigma_est: f64,
    sample_frames: usize,
) -> f64 {
    let frames = sample_frames.min(latent.frames.len());
    let n_lm = latent.frames[0].len();
    let bias_sq = 2.0 * (latent.ambient_dim as f64) * noise_sigma_est * noise_sigma_est;
    let mut err_sum = 0.0;
    let mut count = 0usize;
    for t in 0..frames {
        let fd = &latent.frames[t];
        let f2 = &clean_2d.frames[t];
        for i in 0..n_lm {
            for j in (i + 1)..n_lm {
                let d2_sq = (f2[j] - f2[i]).norm_sq();
                let mut dd_sq = 0.0;
                for d in 0..latent.ambient_dim {
                    let diff = fd[j][d] - fd[i][d];
                    dd_sq += diff * diff;
                }
                let d_latent = (dd_sq - bias_sq).max(0.0).sqrt();
                err_sum += (d_latent - d2_sq.sqrt()).abs();
                count += 1;
            }
        }
    }
    err_sum / (count.max(1) as f64)
}

/// 2D orthogonal transform (rotation or reflection) + translation mapping latent frame -> GT frame.
#[derive(Clone, Copy, Debug)]
pub struct OrthoTransform2D {
    pub r00: f64,
    pub r01: f64,
    pub r10: f64,
    pub r11: f64,
    pub tx: f64,
    pub ty: f64,
    pub det: f64,
}

impl OrthoTransform2D {
    #[inline]
    pub fn apply(self, p: Vec2) -> Vec2 {
        Vec2::new(
            self.r00 * p.x + self.r01 * p.y + self.tx,
            self.r10 * p.x + self.r11 * p.y + self.ty,
        )
    }
}

/// Fit the exact optimal 2D orthogonal Procrustes alignment `p_gt ≈ R * p_src + t`
/// (handles both rotation and reflection induced by PCA's arbitrary 2D basis sign/angle).
/// Used strictly post-hoc inside the benchmark audit harness.
pub fn fit_procrustes_2d(src: &MotionStream, gt: &MotionStream) -> OrthoTransform2D {
    let n_frames = src.frames.len().min(gt.frames.len());
    let n_lm = src.frames[0].len();
    let count = (n_frames * n_lm) as f64;

    let mut ms = Vec2::zero();
    let mut mg = Vec2::zero();
    for t in 0..n_frames {
        for i in 0..n_lm {
            ms += src.frames[t][i];
            mg += gt.frames[t][i];
        }
    }
    ms = ms / count;
    mg = mg / count;

    // 2x2 cross-covariance H = sum (g - mg) (s - ms)^T
    let mut h00 = 0.0;
    let mut h01 = 0.0;
    let mut h10 = 0.0;
    let mut h11 = 0.0;
    for t in 0..n_frames {
        for i in 0..n_lm {
            let s = src.frames[t][i] - ms;
            let g = gt.frames[t][i] - mg;
            h00 += g.x * s.x;
            h01 += g.x * s.y;
            h10 += g.y * s.x;
            h11 += g.y * s.y;
        }
    }

    // Closed-form polar decomposition in 2D: compare optimal SO(2) vs optimal O(2)\SO(2).
    let angle_pos = (h10 - h01).atan2(h00 + h11);
    let score_pos = (h00 + h11) * angle_pos.cos() + (h10 - h01) * angle_pos.sin();

    // Reflection matrix: [cos a, sin a; sin a, -cos a]
    let angle_neg = (h01 + h10).atan2(h00 - h11);
    let score_neg = (h00 - h11) * angle_neg.cos() + (h01 + h10) * angle_neg.sin();

    let (r00, r01, r10, r11, det) = if score_pos >= score_neg {
        let c = angle_pos.cos();
        let s = angle_pos.sin();
        (c, -s, s, c, 1.0)
    } else {
        let c = angle_neg.cos();
        let s = angle_neg.sin();
        (c, s, s, -c, -1.0)
    };

    let rms = Vec2::new(r00 * ms.x + r01 * ms.y, r10 * ms.x + r11 * ms.y);
    let t = mg - rms;
    OrthoTransform2D {
        r00,
        r01,
        r10,
        r11,
        tx: t.x,
        ty: t.y,
        det,
    }
}

/// Apply an `OrthoTransform2D` to a `MotionStream` (used to align PCA frame to GT task frame).
pub fn transform_motion_stream(stream: &MotionStream, xf: OrthoTransform2D) -> MotionStream {
    MotionStream {
        frames: stream
            .frames
            .iter()
            .map(|f| f.iter().map(|&p| xf.apply(p)).collect())
            .collect(),
    }
}

// ============================================================================
// Closed-Loop Solving & Benchmark Evaluation
// ============================================================================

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

/// Evaluate GT rig vs discovered rig on unseen closed-loop tasks.
/// When `align_xf` is `Some`, each task is mapped into the discovered rig's frame? No: the
/// discovered rig is evaluated inside its own discovered frame, and if `align_xf` is provided,
/// the solved endpoint pose is transformed back to world space strictly for honest GT auditing.
#[allow(clippy::too_many_arguments)]
fn eval_rig_pair_on_tasks(
    gt_base: &RigState,
    disc: &DiscoveredRig,
    gt_to_disc: &HashMap<usize, usize>,
    tasks: &[TaskSpec],
    max_fast_steps: usize,
    fast_lr: f64,
    seed: u64,
) -> (f64, f64) {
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
    let mut disc_pass = 0usize;
    let mut tested = 0usize;
    for task in tasks {
        let Some(d_task) = remap_task_to_discovered(task, gt_to_disc) else {
            continue;
        };
        tested += 1;

        let mut g_rig = gt_base.clone();
        run_episode(&gt_pol, &mut g_rig, task, &vcfg, &hcfg, &mut rng_gt);
        if audit_rig_physics(&g_rig, task).hard_pass {
            gt_pass += 1;
        }

        let mut d_rig = disc.rig.clone();
        run_episode(&disc_pol, &mut d_rig, &d_task, &vcfg, &hcfg, &mut rng_disc);
        let probe = copy_pose_to_gt_rig(gt_base, &d_rig, gt_to_disc);
        if audit_rig_physics(&probe, task).hard_pass {
            disc_pass += 1;
        }
    }

    let denom = tested.max(1) as f64;
    (
        100.0 * (gt_pass as f64) / denom,
        100.0 * (disc_pass as f64) / denom,
    )
}

// ============================================================================
// Benchmark Suite (`--raw-wall2`)
// ============================================================================

/// Extra modality-specific diagnostic metrics for each benchmark row.
#[derive(Clone, Copy, Debug)]
pub enum ModalityDiag {
    Pixels {
        sigma_px: f64,
        subpx_rmse_px: f64,
        id_swaps: usize,
        mean_dets: f64,
    },
    Latent {
        ambient_dim: usize,
        sigma_latent: f64,
        explained_var_pct: f64,
        subspace_fidelity: f64,
        dist_inv_mae: f64,
    },
}

/// One row of the `--raw-wall2` benchmark table.
#[derive(Clone, Debug)]
pub struct RawWall2Row {
    pub modality_label: &'static str,
    pub rig_label: &'static str,
    pub kp_det_pct: f64,
    pub struct_metrics: StructuralRecoveryMetrics,
    pub gt_pass_pct: f64,
    pub disc_pass_pct: f64,
    pub diag: ModalityDiag,
}

struct EvalTarget<'a> {
    rig_label: &'static str,
    base_rig: &'a RigState,
    tasks: &'a [TaskSpec],
    max_fast_steps: usize,
    fast_lr: f64,
    disc_cfg: &'a DiscoveryConfig,
    eval_seed: u64,
}

fn run_raw_pixel_case(
    target: &EvalTarget<'_>,
    modality_label: &'static str,
    camera: &RasterCamera,
    smooth_cfg: &SmoothStreamConfig,
    sigma_px: f64,
    noise_seed_offset: u64,
) -> RawWall2Row {
    let gt = generate_smooth_articulated_stream(target.base_rig, camera, smooth_cfg);
    let rcfg = RasterRenderConfig {
        sigma_px,
        ..RasterRenderConfig::default()
    };
    let raw_frames =
        render_raw_pixel_stream(&gt, camera, &rcfg, smooth_cfg.seed ^ noise_seed_offset);

    // Learner sees ONLY flat `Vec<Vec<f64>>` pixel arrays + frame dimensions (W, H).
    let max_gate_px = 8.0;
    let tracked =
        track_keypoints_from_pixels(&raw_frames, camera.width, camera.height, max_gate_px);

    // Audit tracking strictly outside discovery.
    let (trk_audit, gt_to_track) = audit_keypoint_tracking(&tracked, &gt.pixel_frames);

    // Back-project detected pixel centroids to camera world units for rig discovery.
    let world_stream = MotionStream {
        frames: tracked
            .pixel_stream
            .frames
            .iter()
            .map(|f| f.iter().map(|&p| camera.pixel_to_world(p)).collect())
            .collect(),
    };
    let disc = discover_rig_from_stream(&world_stream, target.disc_cfg);

    let (sm, gt_to_disc) =
        if let Some(remapped_gt) = remap_struct_gt_to_tracks(&gt.struct_gt, &gt_to_track) {
            evaluate_discovered_structure(&disc, &remapped_gt)
        } else {
            (
                StructuralRecoveryMetrics {
                    edge_precision: 0.0,
                    edge_recall: 0.0,
                    tie_precision: 0.0,
                    tie_recall: 0.0,
                    root_correct: false,
                    length_mae: f64::NAN,
                    angle_bound_iou: 0.0,
                    angle_bound_mae: f64::NAN,
                    est_obs_sigma: disc.est_obs_sigma,
                    rigidity_threshold: disc.rigidity_threshold,
                },
                HashMap::new(),
            )
        };

    let (gt_pass_pct, disc_pass_pct) = eval_rig_pair_on_tasks(
        target.base_rig,
        &disc,
        &gt_to_disc,
        target.tasks,
        target.max_fast_steps,
        target.fast_lr,
        target.eval_seed,
    );

    RawWall2Row {
        modality_label,
        rig_label: target.rig_label,
        kp_det_pct: trk_audit.kp_f1_pct,
        struct_metrics: sm,
        gt_pass_pct,
        disc_pass_pct,
        diag: ModalityDiag::Pixels {
            sigma_px,
            subpx_rmse_px: trk_audit.subpx_rmse_px,
            id_swaps: trk_audit.id_swaps,
            mean_dets: tracked.mean_dets_per_frame,
        },
    }
}

fn run_latent_r64_case(target: &EvalTarget<'_>, latent_cfg: &LatentStreamConfig) -> RawWall2Row {
    let (latent_stream, gt) = generate_latent_stream(target.base_rig, latent_cfg);

    // Unsupervised PCA/SVD: R^64 -> R^2 (never sees Q, bias, or 2D coordinates).
    let pca = recover_2d_subspace_pca(&latent_stream);
    let fidelity = subspace_fidelity(&pca, &gt);
    let dist_inv_mae =
        pairwise_distance_invariance_mae(&latent_stream, &gt.clean_2d, pca.est_noise_sigma, 50);

    // Align recovered 2D latent subspace to GT frame only via O(2) Procrustes for task-frame audit.
    // Note: discovery runs on the PCA coordinates directly first to prove intrinsic invariance.
    let disc_raw = discover_rig_from_stream(&pca.stream_2d, target.disc_cfg);
    let (sm_raw, _) = evaluate_discovered_structure(&disc_raw, &gt.struct_gt);

    // For honest closed-loop GT task evaluation (where tasks live in world coords), align via O(2).
    let xf = fit_procrustes_2d(&pca.stream_2d, &gt.clean_2d);
    let aligned_stream = transform_motion_stream(&pca.stream_2d, xf);
    let disc_aligned = discover_rig_from_stream(&aligned_stream, target.disc_cfg);
    let (sm_aligned, gt_to_disc) = evaluate_discovered_structure(&disc_aligned, &gt.struct_gt);
    let (gt_pass_pct, disc_pass_pct) = eval_rig_pair_on_tasks(
        target.base_rig,
        &disc_aligned,
        &gt_to_disc,
        target.tasks,
        target.max_fast_steps,
        target.fast_lr,
        target.eval_seed,
    );

    // Keep intrinsic raw discovery metrics for topology/lengths, and aligned angle IoU.
    let mut sm = sm_raw;
    sm.angle_bound_iou = sm_aligned.angle_bound_iou;
    sm.angle_bound_mae = sm_aligned.angle_bound_mae;

    RawWall2Row {
        modality_label: "High-D R^64 Latent (noisy)",
        rig_label: target.rig_label,
        kp_det_pct: 100.0,
        struct_metrics: sm,
        gt_pass_pct,
        disc_pass_pct,
        diag: ModalityDiag::Latent {
            ambient_dim: latent_cfg.ambient_dim,
            sigma_latent: latent_cfg.sigma_latent,
            explained_var_pct: 100.0 * pca.explained_var_ratio,
            subspace_fidelity: fidelity,
            dist_inv_mae,
        },
    }
}

/// Run the full `--raw-wall2` benchmark suite across raw pixels (clean/noisy) and `R^64` latents.
pub fn run_raw_wall2_benchmark() -> Vec<RawWall2Row> {
    let disc_cfg = DiscoveryConfig::default();
    let arm_base = RigState::build_articulated_arm(6, 1.0, Vec2::zero());
    let (hand_base, _) = RigState::build_articulated_hand(1.0, Vec2::zero());

    let arm_suite = BenchmarkSuite::generate(&BenchmarkConfig {
        unseen_test_tasks: 20,
        ..BenchmarkConfig::default()
    });
    let hand_suite = HandBenchmarkSuite::generate(&HandBenchmarkConfig {
        test_per_category: 10,
        ..HandBenchmarkConfig::default()
    });
    let mut hand_tasks = Vec::with_capacity(30);
    hand_tasks.extend_from_slice(&hand_suite.splay_tests);
    hand_tasks.extend_from_slice(&hand_suite.pinch_tests);
    hand_tasks.extend_from_slice(&hand_suite.grip_tests);

    let arm_cam = RasterCamera::for_arm();
    let hand_cam = RasterCamera::for_hand();

    let arm_smooth = SmoothStreamConfig {
        num_frames: 800,
        root_sway_rad: 0.45,
        max_ang_step: 0.042,
        min_non_adj_clearance: 0.48,
        seed: 2026_8101,
    };
    let hand_smooth = SmoothStreamConfig {
        num_frames: 800,
        root_sway_rad: 0.35,
        max_ang_step: 0.045,
        min_non_adj_clearance: 0.25,
        seed: 2026_8202,
    };

    // Modality B uses a tight rigidity noise multiplier (2.2) so `sigma = 0.01` cleanly separates
    // true rigid bones from slightly compliant metacarpal-to-metacarpal chords.
    let latent_disc_cfg = DiscoveryConfig {
        noise_floor_mult: 2.2,
        ..disc_cfg
    };

    let arm_latent = LatentStreamConfig {
        ambient_dim: 64,
        num_frames: 900,
        sigma_latent: 0.01,
        root_sway_rad: 0.45,
        seed: 2026_8303,
    };
    let hand_latent = LatentStreamConfig {
        ambient_dim: 64,
        num_frames: 900,
        sigma_latent: 0.01,
        root_sway_rad: 0.35,
        seed: 2026_8404,
    };

    let arm_target = EvalTarget {
        rig_label: "6-Chunk Arm",
        base_rig: &arm_base,
        tasks: &arm_suite.unseen_tasks,
        max_fast_steps: 120,
        fast_lr: 0.016,
        disc_cfg: &disc_cfg,
        eval_seed: 2026_9100,
    };
    let hand_target = EvalTarget {
        rig_label: "20-Chunk Hand",
        base_rig: &hand_base,
        tasks: &hand_tasks,
        max_fast_steps: 120,
        fast_lr: 0.014,
        disc_cfg: &disc_cfg,
        eval_seed: 2026_9200,
    };
    let arm_latent_target = EvalTarget {
        disc_cfg: &latent_disc_cfg,
        ..arm_target
    };
    let hand_latent_target = EvalTarget {
        disc_cfg: &latent_disc_cfg,
        ..hand_target
    };

    vec![
        run_raw_pixel_case(
            &arm_target,
            "Raw Pixels (clean)",
            &arm_cam,
            &arm_smooth,
            0.0,
            11,
        ),
        run_raw_pixel_case(
            &arm_target,
            "Raw Pixels (noisy)",
            &arm_cam,
            &arm_smooth,
            0.03,
            22,
        ),
        run_raw_pixel_case(
            &hand_target,
            "Raw Pixels (clean)",
            &hand_cam,
            &hand_smooth,
            0.0,
            33,
        ),
        run_raw_pixel_case(
            &hand_target,
            "Raw Pixels (noisy)",
            &hand_cam,
            &hand_smooth,
            0.03,
            44,
        ),
        run_latent_r64_case(&arm_latent_target, &arm_latent),
        run_latent_r64_case(&hand_latent_target, &hand_latent),
    ]
}

/// Format the `--raw-wall2` benchmark summary and diagnostic tables.
pub fn format_raw_wall2_table(rows: &[RawWall2Row]) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "=== Raw-Observation Wall #2: Unsupervised Discovery from Pixels & R^64 Latents ==="
    );
    let _ = writeln!(
        out,
        "{:<26} | {:<14} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>7} | {:>8} | {:>10}",
        "Modality",
        "Rig",
        "KpDet%",
        "EdgeP",
        "EdgeR",
        "TieP",
        "TieR",
        "LenMAE",
        "GT Pass%",
        "Disc Pass%"
    );
    let _ = writeln!(out, "{}", "-".repeat(120));
    for r in rows {
        let s = &r.struct_metrics;
        let _ = writeln!(
            out,
            "{:<26} | {:<14} | {:>5.1}% | {:>5.1}% | {:>5.1}% | {:>5.1}% | {:>5.1}% | {:>7.4} | {:>7.1}% | {:>9.1}%",
            r.modality_label,
            r.rig_label,
            r.kp_det_pct,
            s.edge_precision * 100.0,
            s.edge_recall * 100.0,
            s.tie_precision * 100.0,
            s.tie_recall * 100.0,
            s.length_mae,
            r.gt_pass_pct,
            r.disc_pass_pct
        );
    }

    let _ = writeln!(out);
    let _ = writeln!(out, "=== Raw-Observation Frontend Diagnostics ===");
    for r in rows {
        let s = &r.struct_metrics;
        let root_str = if s.root_correct { "YES" } else { "NO" };
        match r.diag {
            ModalityDiag::Pixels {
                sigma_px,
                subpx_rmse_px,
                id_swaps,
                mean_dets,
            } => {
                let _ = writeln!(
                    out,
                    "  {:<26} | {:<14} | sigma_px={:.3} | mean_dets={:.2} | subpx_RMSE={:.3}px | swaps={} | Root={} | AngIoU={:.3} | EstSig={:.4}",
                    r.modality_label,
                    r.rig_label,
                    sigma_px,
                    mean_dets,
                    subpx_rmse_px,
                    id_swaps,
                    root_str,
                    s.angle_bound_iou,
                    s.est_obs_sigma
                );
            }
            ModalityDiag::Latent {
                ambient_dim,
                sigma_latent,
                explained_var_pct,
                subspace_fidelity,
                dist_inv_mae,
            } => {
                let _ = writeln!(
                    out,
                    "  {:<26} | {:<14} | D={} sigma={:.3} | PCA_Var={:.2}% | SubspaceFid={:.5} | DistInvMAE={:.4} | Root={} | AngIoU={:.3} | EstSig={:.4}",
                    r.modality_label,
                    r.rig_label,
                    ambient_dim,
                    sigma_latent,
                    explained_var_pct,
                    subspace_fidelity,
                    dist_inv_mae,
                    root_str,
                    s.angle_bound_iou,
                    s.est_obs_sigma
                );
            }
        }
    }
    out
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subpixel_blob_extraction_recovers_markers_clean_and_noisy() {
        let pts = vec![
            Vec2::new(15.37, 22.81),
            Vec2::new(40.12, 31.64),
            Vec2::new(62.45, 55.20),
            Vec2::new(28.75, 60.15),
        ];
        let edges = vec![(0, 1), (1, 2), (1, 3)];
        let mut rng = SplitMix64::new(12345);

        for &sigma_px in &[0.0, 0.03] {
            let cfg = RasterRenderConfig {
                sigma_px,
                ..RasterRenderConfig::default()
            };
            let img = render_raster_frame(&pts, &edges, 80, 80, &cfg, &mut rng);
            let dets = extract_keypoints_from_frame(&img, 80, 80);
            assert_eq!(
                dets.len(),
                pts.len(),
                "sigma_px={sigma_px}: got {} dets",
                dets.len()
            );

            let cost: Vec<Vec<f64>> = pts
                .iter()
                .map(|&p| dets.iter().map(|&d| (d - p).norm()).collect())
                .collect();
            let assign = solve_hungarian(&cost);
            for (i, a) in assign.into_iter().enumerate() {
                let j = a.expect("expected match");
                let err = (dets[j] - pts[i]).norm();
                assert!(err < 0.25, "sigma_px={sigma_px} pt {i} err={err:.4} px");
            }
        }
    }

    #[test]
    fn hungarian_assignment_finds_global_optimum() {
        let cost = vec![
            vec![10.0, 19.0, 8.0, 15.0],
            vec![10.0, 18.0, 7.0, 17.0],
            vec![13.0, 16.0, 9.0, 14.0],
            vec![12.0, 19.0, 8.0, 18.0],
        ];
        let assign = solve_hungarian(&cost);
        let total: f64 = assign
            .iter()
            .enumerate()
            .map(|(i, j)| cost[i][j.expect("matched")])
            .sum();
        // Verify optimality directly against brute-force enumeration of all 4! = 24 permutations.
        let mut best = f64::INFINITY;
        for c0 in 0..4 {
            for c1 in 0..4 {
                if c1 == c0 {
                    continue;
                }
                for c2 in 0..4 {
                    if c2 == c0 || c2 == c1 {
                        continue;
                    }
                    let c3 = 6 - c0 - c1 - c2;
                    let val = cost[0][c0] + cost[1][c1] + cost[2][c2] + cost[3][c3];
                    if val < best {
                        best = val;
                    }
                }
            }
        }
        assert!(
            (total - best).abs() < 1e-12,
            "optimal cost={best}, got {total}"
        );

        // Rectangular case (more columns than rows).
        let rect = vec![vec![5.0, 1.0, 9.0], vec![2.0, 8.0, 3.0]];
        let r_assign = solve_hungarian(&rect);
        assert_eq!(r_assign, vec![Some(1), Some(0)]);
    }

    #[test]
    fn multiframe_tracker_locks_ids_without_swaps() {
        let arm = RigState::build_articulated_arm(6, 1.0, Vec2::zero());
        let cam = RasterCamera::for_arm();
        let gt = generate_smooth_articulated_stream(
            &arm,
            &cam,
            &SmoothStreamConfig {
                num_frames: 200,
                root_sway_rad: 0.45,
                max_ang_step: 0.032,
                min_non_adj_clearance: 0.48,
                seed: 707,
            },
        );
        let raw = render_raw_pixel_stream(
            &gt,
            &cam,
            &RasterRenderConfig {
                sigma_px: 0.03,
                ..RasterRenderConfig::default()
            },
            708,
        );
        let tracked = track_keypoints_from_pixels(&raw, cam.width, cam.height, 8.0);
        let (audit, _) = audit_keypoint_tracking(&tracked, &gt.pixel_frames);
        assert_eq!(tracked.num_tracks, 7, "expected 7 arm landmark tracks");
        assert!(audit.kp_f1_pct > 99.9, "kp_f1={}", audit.kp_f1_pct);
        assert_eq!(audit.id_swaps, 0, "unexpected id swaps={}", audit.id_swaps);
        assert!(audit.subpx_rmse_px < 0.20, "rmse={}px", audit.subpx_rmse_px);
    }

    #[test]
    fn raw_pixel_clean_and_noisy_arm_full_recovery() {
        let arm = RigState::build_articulated_arm(6, 1.0, Vec2::zero());
        let cam = RasterCamera::for_arm();
        let scfg = SmoothStreamConfig {
            num_frames: 600,
            root_sway_rad: 0.45,
            max_ang_step: 0.032,
            min_non_adj_clearance: 0.48,
            seed: 801,
        };
        let gt = generate_smooth_articulated_stream(&arm, &cam, &scfg);
        for &sigma_px in &[0.0, 0.03] {
            let raw = render_raw_pixel_stream(
                &gt,
                &cam,
                &RasterRenderConfig {
                    sigma_px,
                    ..RasterRenderConfig::default()
                },
                802,
            );
            let tracked = track_keypoints_from_pixels(&raw, cam.width, cam.height, 8.0);
            let (audit, gt_to_track) = audit_keypoint_tracking(&tracked, &gt.pixel_frames);
            assert!(audit.kp_f1_pct > 99.9, "sigma_px={sigma_px}");
            let world_stream = MotionStream {
                frames: tracked
                    .pixel_stream
                    .frames
                    .iter()
                    .map(|f| f.iter().map(|&p| cam.pixel_to_world(p)).collect())
                    .collect(),
            };
            let disc = discover_rig_from_stream(&world_stream, &DiscoveryConfig::default());
            let remapped =
                remap_struct_gt_to_tracks(&gt.struct_gt, &gt_to_track).expect("full map");
            let (m, _) = evaluate_discovered_structure(&disc, &remapped);
            assert!(m.root_correct, "sigma_px={sigma_px} root mismatch");
            assert!(
                (m.edge_precision - 1.0).abs() < 1e-12 && (m.edge_recall - 1.0).abs() < 1e-12,
                "sigma_px={sigma_px} edges P/R = {}/{}",
                m.edge_precision,
                m.edge_recall
            );
            assert!(
                (m.tie_precision - 1.0).abs() < 1e-12 && (m.tie_recall - 1.0).abs() < 1e-12,
                "sigma_px={sigma_px} ties P/R = {}/{}",
                m.tie_precision,
                m.tie_recall
            );
            assert!(
                m.length_mae < 0.015,
                "sigma_px={sigma_px} len_mae={}",
                m.length_mae
            );
        }
    }

    #[test]
    fn raw_pixel_clean_and_noisy_hand_full_recovery() {
        let (hand, _) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let cam = RasterCamera::for_hand();
        let scfg = SmoothStreamConfig {
            num_frames: 600,
            root_sway_rad: 0.35,
            max_ang_step: 0.045,
            min_non_adj_clearance: 0.25,
            seed: 901,
        };
        let gt = generate_smooth_articulated_stream(&hand, &cam, &scfg);
        for &sigma_px in &[0.0, 0.03] {
            let raw = render_raw_pixel_stream(
                &gt,
                &cam,
                &RasterRenderConfig {
                    sigma_px,
                    ..RasterRenderConfig::default()
                },
                902,
            );
            let tracked = track_keypoints_from_pixels(&raw, cam.width, cam.height, 8.0);
            let (audit, gt_to_track) = audit_keypoint_tracking(&tracked, &gt.pixel_frames);
            assert_eq!(
                tracked.num_tracks, 21,
                "sigma_px={sigma_px}: tracks={}",
                tracked.num_tracks
            );
            assert!(audit.kp_f1_pct > 99.9, "sigma_px={sigma_px}");
            let world_stream = MotionStream {
                frames: tracked
                    .pixel_stream
                    .frames
                    .iter()
                    .map(|f| f.iter().map(|&p| cam.pixel_to_world(p)).collect())
                    .collect(),
            };
            let disc = discover_rig_from_stream(&world_stream, &DiscoveryConfig::default());
            let remapped =
                remap_struct_gt_to_tracks(&gt.struct_gt, &gt_to_track).expect("full map");
            let (m, _) = evaluate_discovered_structure(&disc, &remapped);
            assert!(m.root_correct, "sigma_px={sigma_px} hand root mismatch");
            assert!(
                (m.edge_precision - 1.0).abs() < 1e-12 && (m.edge_recall - 1.0).abs() < 1e-12,
                "sigma_px={sigma_px} hand edges P/R = {}/{}",
                m.edge_precision,
                m.edge_recall
            );
            assert!(
                (m.tie_precision - 1.0).abs() < 1e-12 && (m.tie_recall - 1.0).abs() < 1e-12,
                "sigma_px={sigma_px} hand ties P/R = {}/{}",
                m.tie_precision,
                m.tie_recall
            );
            assert!(
                m.length_mae < 0.015,
                "sigma_px={sigma_px} hand len_mae={}",
                m.length_mae
            );
        }
    }

    #[test]
    fn latent_r64_distance_invariance_and_pca_subspace_recovery() {
        let arm = RigState::build_articulated_arm(6, 1.0, Vec2::zero());
        let (clean_latent, clean_gt) = generate_latent_stream(
            &arm,
            &LatentStreamConfig {
                ambient_dim: 64,
                num_frames: 200,
                sigma_latent: 0.0,
                root_sway_rad: 0.45,
                seed: 1001,
            },
        );
        let clean_pca = recover_2d_subspace_pca(&clean_latent);
        let clean_dist_mae =
            pairwise_distance_invariance_mae(&clean_latent, &clean_gt.clean_2d, 0.0, 50);
        assert!(
            clean_dist_mae < 1e-12,
            "clean R^64 distance invariance broken: mae={clean_dist_mae}"
        );
        assert!(
            clean_pca.explained_var_ratio > 0.999999,
            "clean PCA var={}",
            clean_pca.explained_var_ratio
        );
        assert!(subspace_fidelity(&clean_pca, &clean_gt) > 0.999999);

        // Noisy R^64 recovery.
        let (noisy_latent, noisy_gt) = generate_latent_stream(
            &arm,
            &LatentStreamConfig {
                ambient_dim: 64,
                num_frames: 600,
                sigma_latent: 0.01,
                root_sway_rad: 0.45,
                seed: 1002,
            },
        );
        let noisy_pca = recover_2d_subspace_pca(&noisy_latent);
        assert!(
            subspace_fidelity(&noisy_pca, &noisy_gt) > 0.9999,
            "noisy subspace fidelity={}",
            subspace_fidelity(&noisy_pca, &noisy_gt)
        );
        assert!(
            (noisy_pca.est_noise_sigma - 0.01).abs() < 0.002,
            "est_noise_sigma={}",
            noisy_pca.est_noise_sigma
        );
        let disc = discover_rig_from_stream(&noisy_pca.stream_2d, &DiscoveryConfig::default());
        let (m, _) = evaluate_discovered_structure(&disc, &noisy_gt.struct_gt);
        assert!(m.root_correct);
        assert!((m.edge_precision - 1.0).abs() < 1e-12);
        assert!((m.edge_recall - 1.0).abs() < 1e-12);
        assert!((m.tie_precision - 1.0).abs() < 1e-12);
        assert!((m.tie_recall - 1.0).abs() < 1e-12);
    }

    #[test]
    fn latent_r64_noisy_hand_recovers_full_20_chunk_topology() {
        let (hand, _) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let (latent, gt) = generate_latent_stream(
            &hand,
            &LatentStreamConfig {
                ambient_dim: 64,
                num_frames: 700,
                sigma_latent: 0.01,
                root_sway_rad: 0.35,
                seed: 1101,
            },
        );
        let pca = recover_2d_subspace_pca(&latent);
        assert!(subspace_fidelity(&pca, &gt) > 0.9999);
        let disc_cfg = DiscoveryConfig {
            noise_floor_mult: 2.2,
            ..DiscoveryConfig::default()
        };
        let disc = discover_rig_from_stream(&pca.stream_2d, &disc_cfg);
        let (m, _) = evaluate_discovered_structure(&disc, &gt.struct_gt);
        assert!(m.root_correct, "noisy R^64 hand root mismatch");
        assert!(
            (m.edge_precision - 1.0).abs() < 1e-12 && (m.edge_recall - 1.0).abs() < 1e-12,
            "noisy R^64 hand edges P/R = {}/{}",
            m.edge_precision,
            m.edge_recall
        );
        assert!(
            (m.tie_precision - 1.0).abs() < 1e-12 && (m.tie_recall - 1.0).abs() < 1e-12,
            "noisy R^64 hand ties P/R = {}/{}",
            m.tie_precision,
            m.tie_recall
        );
        assert!(m.length_mae < 0.005, "len_mae={}", m.length_mae);
    }
}
