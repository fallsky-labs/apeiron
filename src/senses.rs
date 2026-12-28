use crate::math::{angle_grad, closest_points_segments, wrap_angle, Vec2, EPS};
use crate::rig::{ChunkEnd, CollisionRule, RigState, TaskSpec};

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
            seam: 20.0,
            length: 14.0,
            joint_angle_limit: 14.0,
            com_balance: 6.0,
            joint_torque: 0.08,
            capsule_collision: 42.0,
            reach_target: 8.0,
            pinch_target: 10.0,
            object_grip: 11.0,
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

    // (a) Center-of-Mass gravity-ray projection onto y = root_pin.y vs. support_base_x
    let tilt = task.intent.gravity_tilt.clamp(-0.65, 0.65);
    let tan_tilt = tilt.tan();
    let root_y = rig.scaffold.root_pin.y;
    let com = rig
        .chunks
        .iter()
        .fold(Vec2::zero(), |acc, c| acc + c.midpoint() * c.mass)
        / rig.total_mass;
    let com_proj_x = com.x + (com.y - root_y) * tan_tilt;

    let (min_x, max_x) = task.intent.support_base_x;
    let com_err = if com_proj_x < min_x {
        com_proj_x - min_x
    } else if com_proj_x > max_x {
        com_proj_x - max_x
    } else {
        0.0
    };
    if com_err != 0.0 {
        let loss_com = 0.5 * w.com_balance * com_err * com_err;
        total += loss_com;
        for (i, chunk) in rig.chunks.iter().enumerate() {
            let frac = chunk.mass / rig.total_mass;
            violations[i] += loss_com * frac;
            let coeff = 0.5 * w.com_balance * com_err * frac;
            let g_end = Vec2::new(coeff, coeff * tan_tilt);
            grads[i].grad_a += g_end;
            grads[i].grad_b += g_end;
        }
    }

    // (b) Static cantilevered joint torque under 2D gravity vector: tau = sum r_k x (m_k * g_vec)
    let g_vec = task.intent.gravity_vec();
    let tau_dir = Vec2::new(g_vec.y, -g_vec.x); // d(r x g_vec) / d(r)
    for (tie_idx, tie) in rig.ties.iter().enumerate() {
        let desc = &rig.tie_descendants[tie_idx];
        if desc.is_empty() {
            continue;
        }
        let p_a = rig.chunks[tie.chunk_a].end(tie.end_a);
        let p_b = rig.chunks[tie.chunk_b].end(tie.end_b);
        let pivot = (p_a + p_b) * 0.5;

        let mut tau = 0.0;
        let mut desc_mass = 0.0;
        for &k in desc {
            let ck = &rig.chunks[k];
            let r = ck.midpoint() - pivot;
            tau += ck.mass * (r.x * g_vec.y - r.y * g_vec.x);
            desc_mass += ck.mass;
        }

        if tau.abs() > tie.max_torque {
            let tau_err = tau.signum() * (tau.abs() - tie.max_torque);
            let loss_t = 0.5 * w.joint_torque * tau_err * tau_err;
            total += loss_t;

            violations[tie.chunk_a] += 0.25 * loss_t;
            violations[tie.chunk_b] += 0.25 * loss_t;

            let d_tau = w.joint_torque * tau_err;
            let pivot_g_half = tau_dir * (-0.5 * d_tau * desc_mass);
            add_end_grad(grads, tie.chunk_a, tie.end_a, pivot_g_half);
            add_end_grad(grads, tie.chunk_b, tie.end_b, pivot_g_half);

            for &k in desc {
                let m_k = rig.chunks[k].mass;
                violations[k] += 0.5 * loss_t * (m_k / desc_mass.max(EPS));
                let g_end = tau_dir * (0.5 * d_tau * m_k);
                grads[k].grad_a += g_end;
                grads[k].grad_b += g_end;
            }
        }
    }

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
            let (s, t) =
                closest_points_segments(ci.anchor_a, ci.anchor_b, cj.anchor_a, cj.anchor_b);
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
                add_end_grad(
                    grads,
                    target.chunk_id,
                    target.end,
                    diff * (eff_w * exc / dist),
                );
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

    let comp_coeff = 0.5 * w.style_compactness * comp_err / (n_f * rig.total_target_len * sqrt_s2);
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

            let d_loss_d_tr = w.style_angularity * ang_err * (thetas[idx] / smooth_abs[idx]) / k_f;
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

// ============================================================================
// Strict Black-Box Verifier Barrier (Zero Analytical Gradients Exposed)
// ============================================================================

pub const SENSORY_DIFF_DIM: usize = 19;

/// Strictly non-differentiable per-chunk sensory reading at tick t.
/// Reports raw local/global measurements (WHAT is off), never partial derivatives.
#[derive(Clone, Copy, Debug, Default)]
pub struct ChunkSensoryDiff {
    // 1. Kinematic overlap readings (local joint & bone gauges)
    pub prox_seam_gap: Vec2, // p_parent_distal - chunk.anchor_a (or root_pin - anchor_a)
    pub dist_seam_gap: Vec2, // mean(child.anchor_a) - chunk.anchor_b (zero for leaves)
    pub len_error: f64,      // ||b - a|| - target_len
    pub parent_angle_ovf: f64, // Signed overflow outside [min_rel_angle, max_rel_angle]

    // 2. Proprioceptive / physics readings ("touch, balance, load")
    pub com_offset_x: f64, // Signed global CoM excess outside support_base_x
    pub parent_torque_ovf: f64, // Signed excess static torque at proximal tie-point
    pub collision_pen: f64, // Max active capsule or solid-object penetration depth (>= 0)
    pub collision_dir: Vec2, // Unit vector pointing toward nearest colliding neighbor/object
    pub collision_s: f64,  // Local contact position along own bone in [0, 1] (0=proximal, 1=distal)

    // 3. Intent & style comparator readings
    pub reach_delta: Vec2, // Target offset vector (reach, pinch, shell, or coarse guide)
    pub grip_shell_err: f64, // Signed radial offset outside object contact shell
    pub closure_vec: Vec2, // Global 2D force-closure residual vector
    pub style_err: [f64; 3], // [compactness_err, angularity_err, lean_err]
}

/// Complete black-box verifier output: intentionally contains NO `chunk_grads` field.
#[derive(Clone, Debug)]
pub struct BlackBoxReport {
    pub v_kinematic: f64,
    pub v_physics: f64,
    pub v_visual: f64,
    pub v_total: f64,
    pub excess_error: f64,
    pub chunk_violations: Vec<f64>,
    pub chunk_diffs: Vec<ChunkSensoryDiff>,
}

impl BlackBoxReport {
    /// Gradient-free telemetry projection so `HomeostatState::tick` and
    /// `HomeostatState::update_chunk_strains` can consume a `BlackBoxReport` directly.
    pub fn to_homeostat_telemetry(&self) -> SenseReport {
        SenseReport {
            v_kinematic: self.v_kinematic,
            v_physics: self.v_physics,
            v_visual: self.v_visual,
            v_total: self.v_total,
            excess_error: self.excess_error,
            chunk_violations: self.chunk_violations.clone(),
            chunk_grads: vec![ChunkGrad::default(); self.chunk_violations.len()],
        }
    }
}

/// Stateful black-box verifier wrapper that tracks exact oracle query counts for B0-B4 ablations.
#[derive(Clone, Debug)]
pub struct BlackBoxVerifier {
    pub switches: SenseSwitches,
    pub weights: SenseWeights,
    call_count: usize,
}

impl BlackBoxVerifier {
    pub fn new(switches: SenseSwitches, weights: SenseWeights) -> Self {
        Self {
            switches,
            weights,
            call_count: 0,
        }
    }

    #[inline]
    pub fn call_count(&self) -> usize {
        self.call_count
    }

    #[inline]
    pub fn reset_call_count(&mut self) {
        self.call_count = 0;
    }

    pub fn evaluate(&mut self, rig: &RigState, task: &TaskSpec) -> BlackBoxReport {
        self.call_count += 1;
        evaluate_black_box(rig, task, self.switches, &self.weights)
    }
}

/// Pure black-box evaluation: identical violation scalars to `evaluate_senses`,
/// zero analytical gradients returned, paired with raw forward sensory diffs.
pub fn evaluate_black_box(
    rig: &RigState,
    task: &TaskSpec,
    switches: SenseSwitches,
    weights: &SenseWeights,
) -> BlackBoxReport {
    let raw = evaluate_senses(rig, task, switches, weights);
    // Explicitly discard analytical gradients inside senses.rs.
    let SenseReport {
        v_kinematic,
        v_physics,
        v_visual,
        v_total,
        excess_error,
        chunk_violations,
        chunk_grads: _,
    } = raw;

    let chunk_diffs = collect_black_box_diffs(rig, task, switches);

    BlackBoxReport {
        v_kinematic,
        v_physics,
        v_visual,
        v_total,
        excess_error,
        chunk_violations,
        chunk_diffs,
    }
}

fn collect_black_box_diffs(
    rig: &RigState,
    task: &TaskSpec,
    switches: SenseSwitches,
) -> Vec<ChunkSensoryDiff> {
    let n = rig.chunks.len();
    let mut diffs = vec![ChunkSensoryDiff::default(); n];
    if n == 0 {
        return diffs;
    }

    // 1. Kinematic overlap gauges
    if switches.kinematic {
        diffs[0].prox_seam_gap = rig.scaffold.root_pin - rig.chunks[0].anchor_a;

        for (i, chunk) in rig.chunks.iter().enumerate() {
            diffs[i].len_error = chunk.dir().norm() - chunk.target_len;
        }

        let mut dist_gap_sum = vec![Vec2::zero(); n];
        let mut dist_gap_cnt = vec![0usize; n];

        for tie in &rig.ties {
            let (parent, p_end, child, c_end) =
                if rig.chunk_depth[tie.chunk_a] <= rig.chunk_depth[tie.chunk_b] {
                    (tie.chunk_a, tie.end_a, tie.chunk_b, tie.end_b)
                } else {
                    (tie.chunk_b, tie.end_b, tie.chunk_a, tie.end_a)
                };

            let p_pos = rig.chunks[parent].end(p_end);
            let c_pos = rig.chunks[child].end(c_end);
            diffs[child].prox_seam_gap = p_pos - c_pos;
            dist_gap_sum[parent] += c_pos - p_pos;
            dist_gap_cnt[parent] += 1;

            let dir_a = rig.chunks[tie.chunk_a].dir();
            let dir_b = rig.chunks[tie.chunk_b].dir();
            let theta_rel = wrap_angle(dir_b.angle() - dir_a.angle());
            let ang_err = if theta_rel > tie.max_rel_angle {
                theta_rel - tie.max_rel_angle
            } else if theta_rel < tie.min_rel_angle {
                theta_rel - tie.min_rel_angle
            } else {
                0.0
            };
            diffs[child].parent_angle_ovf = ang_err;
        }

        for i in 0..n {
            if dist_gap_cnt[i] > 0 {
                diffs[i].dist_seam_gap = dist_gap_sum[i] / (dist_gap_cnt[i] as f64);
            }
        }
    }

    // 2. Proprioceptive / physics gauges (tilted CoM balance, 2D static joint torque, capsule contact)
    if switches.physics {
        let tilt = task.intent.gravity_tilt.clamp(-0.65, 0.65);
        let root_y = rig.scaffold.root_pin.y;
        let com = rig
            .chunks
            .iter()
            .fold(Vec2::zero(), |acc, c| acc + c.midpoint() * c.mass)
            / rig.total_mass;
        let com_proj_x = com.x + (com.y - root_y) * tilt.tan();
        let (min_x, max_x) = task.intent.support_base_x;
        let com_err = if com_proj_x < min_x {
            com_proj_x - min_x
        } else if com_proj_x > max_x {
            com_proj_x - max_x
        } else {
            0.0
        };
        for d in &mut diffs {
            d.com_offset_x = com_err;
        }

        let g_vec = task.intent.gravity_vec();
        for (tie_idx, tie) in rig.ties.iter().enumerate() {
            let desc = &rig.tie_descendants[tie_idx];
            if desc.is_empty() {
                continue;
            }
            let child = if rig.chunk_depth[tie.chunk_a] <= rig.chunk_depth[tie.chunk_b] {
                tie.chunk_b
            } else {
                tie.chunk_a
            };
            let p_a = rig.chunks[tie.chunk_a].end(tie.end_a);
            let p_b = rig.chunks[tie.chunk_b].end(tie.end_b);
            let pivot = (p_a + p_b) * 0.5;
            let mut tau = 0.0;
            for &k in desc {
                let ck = &rig.chunks[k];
                let r = ck.midpoint() - pivot;
                tau += ck.mass * (r.x * g_vec.y - r.y * g_vec.x);
            }
            if tau.abs() > tie.max_torque {
                diffs[child].parent_torque_ovf = tau.signum() * (tau.abs() - tie.max_torque);
            }
        }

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
                if dist < r_sum {
                    let pen = r_sum - dist;
                    let dir_i_to_j = if dist > EPS {
                        diff / dist
                    } else {
                        ci.dir().perp().normalized_or_zero()
                    };
                    if pen > diffs[i].collision_pen {
                        diffs[i].collision_pen = pen;
                        diffs[i].collision_dir = dir_i_to_j;
                        diffs[i].collision_s = s;
                    }
                    if pen > diffs[j].collision_pen {
                        diffs[j].collision_pen = pen;
                        diffs[j].collision_dir = -dir_i_to_j;
                        diffs[j].collision_s = t;
                    }
                }
            }
        }
    }

    // 3. Visual, intent, and style comparator readings (includes object anti-penetration to match eval_visual_style_sense)
    if switches.visual_style {
        const STYLE_EPS_SQ: f64 = 1e-6;
        let n_f = n as f64;

        for target in &task.intent.point_targets {
            let to_target = target.pos - rig.chunks[target.chunk_id].end(target.end);
            let dist = to_target.norm();
            if dist > target.radius && dist > EPS {
                diffs[target.chunk_id].reach_delta += to_target * ((dist - target.radius) / dist);
            }
        }

        for pinch in &task.intent.pinch_targets {
            let p_a = rig.chunks[pinch.chunk_a].end(pinch.end_a);
            let p_b = rig.chunks[pinch.chunk_b].end(pinch.end_b);
            let ab = p_b - p_a;
            let dist = ab.norm();
            let lo = (pinch.target_gap - pinch.gap_tol).max(0.0);
            let hi = pinch.target_gap + pinch.gap_tol;
            if dist > EPS {
                let signed_gap = if dist > hi {
                    dist - hi
                } else if dist < lo {
                    dist - lo
                } else {
                    0.0
                };
                if signed_gap != 0.0 {
                    let delta = (ab / dist) * (0.5 * signed_gap);
                    diffs[pinch.chunk_a].reach_delta += delta;
                    diffs[pinch.chunk_b].reach_delta -= delta;
                }
            }
            if let Some((anc_pos, anc_rad)) = pinch.anchor {
                let mid = (p_a + p_b) * 0.5;
                let to_anc = anc_pos - mid;
                let m_dist = to_anc.norm();
                if m_dist > anc_rad && m_dist > EPS {
                    let shift = to_anc * ((m_dist - anc_rad) / m_dist);
                    diffs[pinch.chunk_a].reach_delta += shift;
                    diffs[pinch.chunk_b].reach_delta += shift;
                }
            }
        }

        if let Some(grip) = &task.intent.object_grip {
            for (i, chunk) in rig.chunks.iter().enumerate() {
                let e = chunk.dir();
                let e2 = e.norm_sq();
                let s = if e2 > EPS {
                    ((grip.center - chunk.anchor_a).dot(e) / e2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let q = chunk.anchor_a + e * s;
                let to_obj = grip.center - q;
                let dist = to_obj.norm();
                let r_min = grip.radius + chunk.radius;
                if dist < r_min {
                    let pen = r_min - dist;
                    if pen > diffs[i].collision_pen {
                        diffs[i].collision_pen = pen;
                        diffs[i].collision_dir = if dist > EPS {
                            to_obj / dist
                        } else {
                            Vec2::new(0.0, -1.0)
                        };
                        diffs[i].collision_s = s;
                    }
                }
            }

            for &(cid, end) in &grip.contact_chunks {
                let d_vec = rig.chunks[cid].end(end) - grip.center;
                let dist = d_vec.norm();
                let r_in = grip.radius + rig.chunks[cid].radius;
                let r_out = r_in + grip.contact_tol;
                let err = if dist > r_out {
                    dist - r_out
                } else if dist < r_in {
                    dist - r_in
                } else {
                    0.0
                };
                diffs[cid].grip_shell_err = err;
                if err != 0.0 && dist > EPS {
                    diffs[cid].reach_delta -= (d_vec / dist) * err;
                }
            }

            if grip.contact_chunks.len() >= 2 {
                let m_f = grip.contact_chunks.len() as f64;
                let mut u_mean = Vec2::zero();
                for &(cid, end) in &grip.contact_chunks {
                    let d = rig.chunks[cid].end(end) - grip.center;
                    let r = (d.norm_sq() + STYLE_EPS_SQ).sqrt();
                    u_mean += d / r;
                }
                u_mean = u_mean / m_f;
                let u_norm = u_mean.norm();
                if u_norm > grip.closure_tol && u_norm > EPS {
                    let res = u_mean * ((u_norm - grip.closure_tol) / u_norm);
                    for &(cid, _) in &grip.contact_chunks {
                        diffs[cid].closure_vec = res;
                    }
                }
            }
        }

        // Mild coarse macro-scaffold cue on guided chunks
        for &(cid, target_mid) in &rig.scaffold.guide_anchors {
            diffs[cid].reach_delta += (target_mid - rig.chunks[cid].midpoint()) * 0.25;
        }

        // Style manifold residuals: compactness, angularity, lean
        let mut centroid = Vec2::zero();
        for c in &rig.chunks {
            centroid += c.midpoint();
        }
        centroid = centroid / n_f;

        let mut sum_dev_sq = 0.0;
        for c in &rig.chunks {
            sum_dev_sq += (c.midpoint() - centroid).norm_sq();
        }
        let sigma_r = (sum_dev_sq / n_f + STYLE_EPS_SQ).sqrt() / rig.total_target_len;
        let sigma_target = 0.34 - task.style.compactness.clamp(0.0, 1.0) * (0.34 - 0.12);
        let comp_err = sigma_r - sigma_target;

        let ang_err = if !rig.ties.is_empty() {
            let mut sum_kappa = 0.0;
            for tie in &rig.ties {
                let da = rig.chunks[tie.chunk_a].dir();
                let db = rig.chunks[tie.chunk_b].dir();
                let tr = wrap_angle(db.angle() - da.angle());
                sum_kappa += (tr * tr + STYLE_EPS_SQ).sqrt();
            }
            let kappa_bar = sum_kappa / (rig.ties.len() as f64);
            let kappa_target = 0.15 + task.style.angularity.clamp(0.0, 1.0) * 1.25;
            kappa_bar - kappa_target
        } else {
            0.0
        };

        let lean = (centroid.x - rig.scaffold.root_pin.x) / rig.total_target_len;
        let lean_target = 0.35 * task.style.lean_bias.clamp(-1.0, 1.0);
        let lean_err = lean - lean_target;

        for d in &mut diffs {
            d.style_err = [comp_err, ang_err, lean_err];
        }
    }

    diffs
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

        // Fold chunk 3, 4, and 5 near chunk 1 (keeping clear of centerlines so no two
        // non-adjacent segments cross at dist == 0, while still activating capsule collisions).
        rig.chunks[1].anchor_b = Vec2::new(0.85, 1.75);
        rig.chunks[2].anchor_a = Vec2::new(0.98, 1.82); // Deliberate seam clash
        rig.chunks[2].anchor_b = Vec2::new(1.90, 1.20);
        rig.chunks[3].anchor_a = Vec2::new(1.85, 1.15);
        rig.chunks[3].anchor_b = Vec2::new(1.05, 1.35); // Near chunk 1 without crossing it
        rig.chunks[4].anchor_a = Vec2::new(1.02, 1.32);
        rig.chunks[4].anchor_b = Vec2::new(0.55, 1.05); // Collides near chunk 1 cleanly
        rig.chunks[5].anchor_a = Vec2::new(0.58, 0.98);
        rig.chunks[5].anchor_b = Vec2::new(1.45, 0.72); // Non-crossing, far from target_pos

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
            intent: IntentInvariants::single_reach(
                5,
                Vec2::new(2.5, 3.2),
                0.25,
                (-0.25, 0.25), // Tight support base triggers CoM balance
                9.81,
            ),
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

            for (coord, &ana_val) in analytical.iter().enumerate() {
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

                let diff = (ana_val - numeric).abs();
                let scale = ana_val.abs().max(numeric.abs()).max(1.0);
                assert!(
                    diff / scale < 1e-5,
                    "grad mismatch at chunk {} coord {}: analytical={}, numeric={}, rel_err={}",
                    i,
                    coord,
                    ana_val,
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

    #[test]
    fn hand_rig_rest_pose_is_valid_and_collision_rules_match_anatomy() {
        use crate::rig::{CollisionRule, FingerId};

        let (rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        assert_eq!(rig.chunks.len(), 20);
        assert_eq!(rig.ties.len(), 19);

        let idx_mc = hand.metacarpal(FingerId::Index);
        let idx_cmc_tie = rig
            .ties
            .iter()
            .position(|t| t.chunk_a == 0 && t.chunk_b == idx_mc)
            .unwrap();
        assert_eq!(rig.tie_descendants[idx_cmc_tie].len(), 4);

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

        let task = TaskSpec {
            intent: IntentInvariants::single_reach(
                hand.fingertip(FingerId::Middle),
                rig.chunks[hand.fingertip(FingerId::Middle)].anchor_b,
                0.25,
                (-0.6, 0.6),
                9.81,
            ),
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

        let t_tip = hand.fingertip(FingerId::Thumb);
        let i_tip = hand.fingertip(FingerId::Index);
        let mid = (rig.chunks[t_tip].anchor_b + rig.chunks[i_tip].anchor_b) * 0.5;
        rig.chunks[t_tip].anchor_b = mid + Vec2::new(-0.04, 0.02);
        rig.chunks[i_tip].anchor_b = mid + Vec2::new(0.04, -0.02);

        let i_p1 = hand.finger(FingerId::Index)[1];
        let m_p1 = hand.finger(FingerId::Middle)[1];
        rig.chunks[i_p1].anchor_b.x += 0.25;
        rig.chunks[m_p1].anchor_b.x -= 0.25;

        for c in &mut rig.chunks {
            c.anchor_a += rng.gaussian_vec2(0.015);
            c.anchor_b += rng.gaussian_vec2(0.015);
        }

        for tie in &mut rig.ties {
            tie.max_torque *= 0.2;
        }

        let mut intent =
            IntentInvariants::single_reach(i_tip, Vec2::new(-0.9, 2.2), 0.15, (-0.05, 0.05), 9.81);
        intent.gravity_tilt = 0.25;

        let task = TaskSpec {
            intent,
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
            for (coord, &ana_val) in analytical.iter().enumerate() {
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
                let diff = (ana_val - numeric).abs();
                let scale = ana_val.abs().max(numeric.abs()).max(1.0);
                assert!(
                    diff / scale < 1e-5,
                    "hand grad mismatch chunk {} coord {}: analytical={}, numeric={}",
                    i,
                    coord,
                    ana_val,
                    numeric
                );
            }
        }
    }

    #[test]
    fn black_box_verifier_counts_calls_and_exposes_zero_gradients() {
        let (rig, task) = make_stressed_fixture();
        let switches = SenseSwitches {
            kinematic: true,
            physics: true,
            visual_style: true,
            satisficing_region: false,
        };
        let weights = SenseWeights::default();

        let exact = evaluate_senses(&rig, &task, switches, &weights);
        let mut verifier = BlackBoxVerifier::new(switches, weights);
        assert_eq!(verifier.call_count(), 0);

        let bb = verifier.evaluate(&rig, &task);
        assert_eq!(verifier.call_count(), 1);
        assert!((bb.v_total - exact.v_total).abs() < 1e-12);
        assert!((bb.v_physics - exact.v_physics).abs() < 1e-12);
        assert_eq!(bb.chunk_diffs.len(), rig.chunks.len());
        assert!(bb.chunk_diffs.iter().any(|d| d.collision_pen > 0.0));
        assert!(bb.chunk_diffs.iter().any(|d| d.prox_seam_gap.norm() > 0.0));

        let telemetry = bb.to_homeostat_telemetry();
        for g in &telemetry.chunk_grads {
            assert_eq!(g.grad_a, Vec2::zero());
            assert_eq!(g.grad_b, Vec2::zero());
        }
    }
}
