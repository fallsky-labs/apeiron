//! Multi-step dynamical trajectory planning with temporal overlap seams.
//!
//! Extends Phialba's static pose solvers into smooth, coupled waypoint
//! sequences (such as `Approach -> Reach -> Lift -> Place` on the 6-chunk arm
//! and `Splay -> Pinch -> Hold` on the 20-chunk hand) without teleporting.
//! Every tick enforces velocity and acceleration continuity bounds across
//! both intra-waypoint motion and inter-waypoint transitions alongside hard
//! kinematic, collision, and physics invariants via [`evaluate_senses`] and
//! [`HomeostatState`].

use std::fmt::Write as _;

use crate::homeostat::{HomeostatConfig, HomeostatState, Regime};
use crate::math::{SplitMix64, Vec2};
use crate::rig::{
    ChunkEnd, FingerId, HandAnatomy, IntentInvariants, PointTarget, RigState, StylePrior, TaskSpec,
};
use crate::senses::{evaluate_senses, SenseSwitches, SenseWeights};
use crate::solver::sync_scaffold_to_chunks;

/// Maximum residual seam gap (world units) considered closed on audit.
const SEAM_PASS_TOL: f64 = 0.08;

/// Floating-point slack for checking velocity and acceleration seam bounds.
const TEMPORAL_TOL: f64 = 1e-9;

/// Residual speed threshold for declaring a rig settled inside the region.
const SETTLE_SPEED_TOL: f64 = 0.015;

/// Velocity damping factor applied once inside the desired region `R(I, S)`.
const SETTLE_DAMPING: f64 = 0.55;

/// Fraction of velocity retained while smoothly accelerating/refining.
const REFINE_DAMPING: f64 = 0.65;

/// Scale factor converting an escaped MacroReset pose delta into an escape velocity target.
const RESET_ESCAPE_GAIN: f64 = 0.25;

/// Default step count cap for static teleport oracle solves.
const NAIVE_STATIC_SOLVE_STEPS: usize = 160;

/// Single target waypoint paired with temporal velocity and acceleration seam caps.
#[derive(Clone, Debug)]
pub struct WaypointSpec {
    /// Human-readable phase label (e.g. `"Approach"`, `"Pinch"`).
    pub label: String,
    /// Hard structural invariants and subjective style prior for this phase.
    pub task: TaskSpec,
    /// Maximum allowed per-endpoint displacement per tick (`||v_t|| <= max_step_displacement`).
    pub max_step_displacement: f64,
    /// Maximum allowed per-endpoint velocity jump per tick (`||v_t - v_{t-1}|| <= max_accel_jump`).
    pub max_accel_jump: f64,
}

/// Ordered sequence of coupled waypoints representing one dynamical task.
#[derive(Clone, Debug)]
pub struct TrajectoryTask {
    /// Benchmark or scenario name.
    pub name: String,
    /// Ordered sequence of phases executed without teleporting.
    pub waypoints: Vec<WaypointSpec>,
    /// Ground-truth flag marking physically infeasible tasks expected to defer.
    pub is_impossible: bool,
}

/// Per-waypoint audit outcome emitted by a trajectory solver.
#[derive(Clone, Debug, PartialEq)]
pub struct WaypointOutcome {
    /// Phase label copied from [`WaypointSpec::label`].
    pub label: String,
    /// True if the waypoint reached `R(I, S)` with closed seams and zero temporal violations.
    pub passed: bool,
    /// True if the homeostat honestly triggered [`Regime::Defer`].
    pub deferred: bool,
    /// Number of simulation ticks executed during this waypoint.
    pub steps: usize,
    /// Worst violation `max(0, ||v_t|| - max_step_displacement)` observed in this phase.
    pub max_vel_violation: f64,
    /// Worst violation `max(0, ||v_t - v_{t-1}|| - max_accel_jump)` observed in this phase.
    pub max_accel_violation: f64,
    /// Maximum spatial overlap tie-point gap at the terminal pose of this phase.
    pub seam_gap: f64,
    /// Terminal total violation scalar (`v_total` from [`evaluate_senses`]).
    pub final_error: f64,
}

/// Aggregate result across every waypoint of a [`TrajectoryTask`].
#[derive(Clone, Debug, PartialEq)]
pub struct TrajectoryOutcome {
    /// Trajectory name copied from [`TrajectoryTask::name`].
    pub name: String,
    /// True if every waypoint passed without deferring.
    pub completed_all: bool,
    /// True if any waypoint emitted [`Regime::Defer`].
    pub deferred: bool,
    /// Sum of ticks executed across all visited waypoints.
    pub total_steps: usize,
    /// Global worst velocity seam violation across all ticks and transitions.
    pub max_vel_violation: f64,
    /// Global worst acceleration seam violation across all ticks and transitions.
    pub max_accel_violation: f64,
    /// Mean squared acceleration energy per chunk-tick (`sum ||a||^2 / max(1, chunk_ticks)`).
    pub smoothness_cost: f64,
    /// Individual outcomes in waypoint execution order.
    pub waypoints: Vec<WaypointOutcome>,
}

/// Hyperparameters controlling dynamical trajectory integration and homeostatic gating.
#[derive(Clone, Debug)]
pub struct TrajectoryConfig {
    /// Maximum fast-loop ticks allocated to each waypoint.
    pub max_steps_per_waypoint: usize,
    /// Base gradient step size before homeostatic plasticity gating.
    pub fast_lr: f64,
    /// Per-tick relaxation rate pulling macro-scaffold guides toward live midpoints.
    pub scaffold_relax_lr: f64,
    /// Exploration noise magnitude during [`Regime::Perturb`].
    pub perturb_noise: f64,
    /// Deterministic PRNG seed for perturbation and macro-reset directions.
    pub seed: u64,
    /// Active sensory modules evaluated each tick.
    pub sense_switches: SenseSwitches,
    /// Penalty weights passed to [`evaluate_senses`].
    pub sense_weights: SenseWeights,
    /// Homeostat configuration enforcing timescale separation and futility deferral.
    pub homeostat_cfg: HomeostatConfig,
}

impl TrajectoryConfig {
    /// Construct the default configuration tuned for rate-limited smooth trajectories.
    #[must_use]
    pub fn new() -> Self {
        let homeostat_cfg = HomeostatConfig {
            // Rate-limited motion drops error slowly relative to teleporting solvers,
            // so calibrate p_min below smooth transit speed while keeping stalls near zero.
            p_min: 0.008,
            e0: 0.65,
            beta_f: 0.09,
            f_perturb_hi: 0.48,
            f_reset_hi: 0.78,
            tau_cool: 8,
            r_max: 3,
            lambda_b: 0.35,
            b_exit_hi: 0.75,
            ..HomeostatConfig::default()
        };

        Self {
            max_steps_per_waypoint: 320,
            fast_lr: 0.022,
            scaffold_relax_lr: 0.14,
            perturb_noise: 0.045,
            seed: 2026_1227,
            sense_switches: SenseSwitches::default(),
            sense_weights: SenseWeights {
                seam: 45.0,
                length: 22.0,
                ..SenseWeights::default()
            },
            homeostat_cfg,
        }
    }
}

impl Default for TrajectoryConfig {
    fn default() -> Self {
        Self::new()
    }
}

/// Side-by-side comparison of naive static teleportation vs. smooth dynamical execution.
#[derive(Clone, Debug)]
pub struct TrajectoryComparison {
    /// Task name shared by both runs.
    pub task_name: String,
    /// Whether this task contains an intentionally infeasible waypoint.
    pub is_impossible: bool,
    /// Outcome when each waypoint is solved statically and jumped to in one tick.
    pub naive: TrajectoryOutcome,
    /// Outcome from [`solve_dynamical_trajectory`].
    pub dynamical: TrajectoryOutcome,
}

/// Complete benchmark suite output comparing naive vs. dynamical solvers.
#[derive(Clone, Debug)]
pub struct TrajectoryBenchmarkReport {
    /// Individual task comparisons in suite order.
    pub comparisons: Vec<TrajectoryComparison>,
    /// Number of feasible trajectories completed by the dynamical solver.
    pub feasible_completed: usize,
    /// Total number of feasible trajectories in the suite.
    pub feasible_total: usize,
    /// Number of impossible trajectories honestly deferred by the dynamical solver.
    pub impossible_deferred: usize,
    /// Total number of impossible trajectories in the suite.
    pub impossible_total: usize,
}

/// Per-chunk linear endpoint velocity carried continuously across ticks and waypoints.
#[derive(Clone, Copy, Debug, Default)]
struct ChunkVelocity {
    vel_a: Vec2,
    vel_b: Vec2,
}

/// Clamp `v` into the Euclidean ball of radius `max_norm`.
#[inline]
fn clamp_norm(v: Vec2, max_norm: f64) -> Vec2 {
    let n = v.norm();
    if max_norm <= 0.0 {
        Vec2::zero()
    } else if n > max_norm {
        let mut scaled = v * (max_norm / n);
        // Back off by a few ULPs only if IEEE-754 rounding lands outside the ball.
        while scaled.norm() > max_norm && scaled.norm_sq() > 0.0 {
            scaled = scaled * (1.0 - 4.0 * f64::EPSILON);
        }
        scaled
    } else {
        v
    }
}

/// Project desired velocity `desired` into the intersection of the acceleration ball
/// centered at `prev` (radius `max_accel`) and the velocity ball centered at zero
/// (radius `max_vel`).
///
/// When `prev` already lies inside the velocity ball, projecting onto the acceleration
/// ball first and then onto the convex velocity ball guarantees both bounds hold
/// simultaneously by firm non-expansiveness. If a waypoint transition tightens
/// `max_vel` below `||prev||`, the function brakes smoothly along `-prev` within
/// `max_accel`.
#[inline]
fn enforce_temporal_seam(prev: Vec2, desired: Vec2, max_vel: f64, max_accel: f64) -> Vec2 {
    let max_v = max_vel.max(0.0);
    let max_a = max_accel.max(0.0);

    if prev.norm() > max_v {
        // Decelerate as fast as acceleration continuity allows without snapping.
        let mut brake = clamp_norm(-prev, max_a);
        while brake.norm() > max_a && brake.norm_sq() > 0.0 {
            brake = brake * (1.0 - 4.0 * f64::EPSILON);
        }
        return prev + brake;
    }

    let delta = clamp_norm(desired - prev, max_a);
    let mut candidate = clamp_norm(prev + delta, max_v);
    // Guard against IEEE-754 rounding pushing `||candidate - prev||` 1 ULP past `max_a`.
    let mut d = candidate - prev;
    while d.norm() > max_a && d.norm_sq() > 0.0 {
        d = d * (1.0 - 4.0 * f64::EPSILON);
        candidate = clamp_norm(prev + d, max_v);
    }
    candidate
}

/// Maximum spatial gap across all overlap tie-points on `rig`.
#[must_use]
fn max_rig_seam_gap(rig: &RigState) -> f64 {
    rig.ties
        .iter()
        .map(|tie| {
            (rig.chunks[tie.chunk_a].end(tie.end_a) - rig.chunks[tie.chunk_b].end(tie.end_b)).norm()
        })
        .fold(0.0_f64, f64::max)
}

/// Maximum endpoint speed currently carried by the rig.
#[inline]
fn max_endpoint_speed(vels: &[ChunkVelocity]) -> f64 {
    vels.iter()
        .map(|v| v.vel_a.norm().max(v.vel_b.norm()))
        .fold(0.0_f64, f64::max)
}

/// Apply bounded endpoint velocities to `rig`, keeping chunk 0's root pin fixed,
/// and return `(vel_violation, accel_violation, accel_energy_sum)`.
fn apply_bounded_step(
    rig: &mut RigState,
    vels: &mut [ChunkVelocity],
    desired: &[ChunkVelocity],
    max_vel: f64,
    max_accel: f64,
) -> (f64, f64, f64) {
    let mut worst_vel_v = 0.0_f64;
    let mut worst_acc_v = 0.0_f64;
    let mut accel_energy = 0.0_f64;
    let root_pin = rig.scaffold.root_pin;

    for (i, ((chunk, vel), des)) in rig
        .chunks
        .iter_mut()
        .zip(vels.iter_mut())
        .zip(desired.iter())
        .enumerate()
    {
        let next_va = if i == 0 {
            Vec2::zero()
        } else {
            enforce_temporal_seam(vel.vel_a, des.vel_a, max_vel, max_accel)
        };
        let next_vb = enforce_temporal_seam(vel.vel_b, des.vel_b, max_vel, max_accel);

        let dv_a = next_va - vel.vel_a;
        let dv_b = next_vb - vel.vel_b;

        worst_vel_v = worst_vel_v
            .max((next_va.norm() - max_vel).max(0.0))
            .max((next_vb.norm() - max_vel).max(0.0));
        worst_acc_v = worst_acc_v
            .max((dv_a.norm() - max_accel).max(0.0))
            .max((dv_b.norm() - max_accel).max(0.0));
        accel_energy += dv_a.norm_sq() + dv_b.norm_sq();

        chunk.anchor_a += next_va;
        chunk.anchor_b += next_vb;
        chunk.mom_a = next_va;
        chunk.mom_b = next_vb;

        vel.vel_a = next_va;
        vel.vel_b = next_vb;
    }

    if !rig.chunks.is_empty() {
        rig.chunks[0].anchor_a = root_pin;
        rig.chunks[0].mom_a = Vec2::zero();
    }

    (worst_vel_v, worst_acc_v, accel_energy)
}

/// Relax macro-scaffold guide anchors gently toward live chunk midpoints.
#[inline]
fn relax_scaffold(rig: &mut RigState, rate: f64) {
    if rate <= 0.0 {
        return;
    }
    for (cid, anchor) in &mut rig.scaffold.guide_anchors {
        let mid = rig.chunks[*cid].midpoint();
        *anchor += (mid - *anchor) * rate;
    }
}

/// Solve a multi-step dynamical trajectory without teleporting between ticks or waypoints.
///
/// Each waypoint begins from the exact terminal [`RigState`] and per-chunk velocities
/// of the preceding waypoint. Velocity and acceleration overlap seams are enforced at
/// every step, including during [`Regime::MacroReset`] escapes (which are converted into
/// bounded escape velocities rather than instantaneous endpoint jumps). Physically
/// impossible waypoints stall cleanly until [`HomeostatState`] emits [`Regime::Defer`].
#[must_use]
pub fn solve_dynamical_trajectory(
    initial_rig: &RigState,
    trajectory: &TrajectoryTask,
    cfg: &TrajectoryConfig,
) -> TrajectoryOutcome {
    let mut rig = initial_rig.clone();
    let n_chunks = rig.chunks.len();
    let mut vels = vec![ChunkVelocity::default(); n_chunks];
    let mut desired = vec![ChunkVelocity::default(); n_chunks];
    let mut rng = SplitMix64::new(cfg.seed);

    let full_switches = SenseSwitches {
        kinematic: true,
        physics: true,
        visual_style: true,
        satisficing_region: false,
    };

    let mut waypoint_outcomes = Vec::with_capacity(trajectory.waypoints.len());
    let mut total_steps = 0usize;
    let mut global_vel_v = 0.0_f64;
    let mut global_acc_v = 0.0_f64;
    let mut total_accel_energy = 0.0_f64;
    let mut total_chunk_ticks = 0usize;
    let mut completed_all = true;
    let mut any_deferred = false;

    for wp in &trajectory.waypoints {
        // Carry live rig geometry and velocities seamlessly from the prior waypoint.
        // Only the episode-level homeostat frustration/boredom integrators reset per phase.
        let mut homeo = HomeostatState::new();
        let mut wp_steps = 0usize;
        let mut wp_vel_v = 0.0_f64;
        let mut wp_acc_v = 0.0_f64;
        let mut wp_deferred = false;
        let mut reached_region = false;
        let mut escape_target: Option<Vec<ChunkVelocity>> = None;
        let mut escape_ticks_left = 0usize;

        for _tick in 0..cfg.max_steps_per_waypoint {
            wp_steps += 1;

            let report = evaluate_senses(&rig, &wp.task, cfg.sense_switches, &cfg.sense_weights);
            HomeostatState::update_chunk_strains(
                &mut rig,
                &report,
                wp.task.style.eps_tol,
                &cfg.homeostat_cfg,
            );
            let regime = homeo.tick(&rig, &report, &cfg.homeostat_cfg);

            if report.excess_error == 0.0 {
                reached_region = true;
            }

            // Compute desired per-endpoint velocity while honoring temporal seam smoothness.
            match regime {
                Regime::Defer => {
                    wp_deferred = true;
                    break;
                }
                Regime::Consolidate => {
                    // Gently brake to rest inside R(I, S); finish once speed settles.
                    for d in &mut desired {
                        d.vel_a = Vec2::zero();
                        d.vel_b = Vec2::zero();
                    }
                    let (vv, av, ae) = apply_bounded_step(
                        &mut rig,
                        &mut vels,
                        &desired,
                        wp.max_step_displacement,
                        wp.max_accel_jump,
                    );
                    wp_vel_v = wp_vel_v.max(vv);
                    wp_acc_v = wp_acc_v.max(av);
                    total_accel_energy += ae;
                    total_chunk_ticks += n_chunks;
                    relax_scaffold(&mut rig, cfg.scaffold_relax_lr);

                    if max_endpoint_speed(&vels) <= SETTLE_SPEED_TOL {
                        break;
                    }
                }
                Regime::MacroReset => {
                    // Compute the tree-aware orthogonal MacroReset on a scratch clone so
                    // we steer smoothly toward the escaped basin without teleporting.
                    let mut escape_rig = rig.clone();
                    homeo.apply_macro_reset(&mut escape_rig, &cfg.homeostat_cfg, &mut rng);
                    let esc_vels: Vec<ChunkVelocity> = rig
                        .chunks
                        .iter()
                        .zip(&escape_rig.chunks)
                        .map(|(cur, esc)| ChunkVelocity {
                            vel_a: (esc.anchor_a - cur.anchor_a) * RESET_ESCAPE_GAIN,
                            vel_b: (esc.anchor_b - cur.anchor_b) * RESET_ESCAPE_GAIN,
                        })
                        .collect();
                    for (d, ev) in desired.iter_mut().zip(&esc_vels) {
                        *d = *ev;
                    }
                    escape_target = Some(esc_vels);
                    escape_ticks_left = 4;

                    let (vv, av, ae) = apply_bounded_step(
                        &mut rig,
                        &mut vels,
                        &desired,
                        wp.max_step_displacement,
                        wp.max_accel_jump,
                    );
                    wp_vel_v = wp_vel_v.max(vv);
                    wp_acc_v = wp_acc_v.max(av);
                    total_accel_energy += ae;
                    total_chunk_ticks += n_chunks;
                    relax_scaffold(&mut rig, cfg.scaffold_relax_lr);
                }
                Regime::Refine | Regime::Perturb => {
                    if escape_ticks_left > 0 {
                        escape_ticks_left -= 1;
                        if let Some(esc) = &escape_target {
                            for (i, ((d, ev), grad)) in desired
                                .iter_mut()
                                .zip(esc.iter())
                                .zip(&report.chunk_grads)
                                .enumerate()
                            {
                                let gate = HomeostatState::chunk_plasticity_gate(
                                    rig.chunks[i].local_strain,
                                    &cfg.homeostat_cfg,
                                );
                                let lr = cfg.fast_lr * gate;
                                d.vel_a = ev.vel_a - grad.grad_a * lr;
                                d.vel_b = ev.vel_b - grad.grad_b * lr;
                            }
                        }
                    } else if report.excess_error == 0.0 {
                        // Already inside desired region R(I, S): decelerate smoothly.
                        for (d, v) in desired.iter_mut().zip(&vels) {
                            d.vel_a = v.vel_a * SETTLE_DAMPING;
                            d.vel_b = v.vel_b * SETTLE_DAMPING;
                        }
                    } else {
                        let noise = if regime == Regime::Perturb {
                            cfg.perturb_noise
                        } else {
                            0.0
                        };
                        let damp = REFINE_DAMPING * (1.0 - 0.35 * homeo.strain);
                        for (i, ((d, v), grad)) in desired
                            .iter_mut()
                            .zip(&vels)
                            .zip(&report.chunk_grads)
                            .enumerate()
                        {
                            let gate = HomeostatState::chunk_plasticity_gate(
                                rig.chunks[i].local_strain,
                                &cfg.homeostat_cfg,
                            );
                            let lr = cfg.fast_lr * gate;
                            let mut va = v.vel_a * damp - grad.grad_a * lr;
                            let mut vb = v.vel_b * damp - grad.grad_b * lr;
                            if noise > 0.0 {
                                va += rng.gaussian_vec2(noise * gate);
                                vb += rng.gaussian_vec2(noise * gate);
                            }
                            d.vel_a = va;
                            d.vel_b = vb;
                        }
                    }

                    let (vv, av, ae) = apply_bounded_step(
                        &mut rig,
                        &mut vels,
                        &desired,
                        wp.max_step_displacement,
                        wp.max_accel_jump,
                    );
                    wp_vel_v = wp_vel_v.max(vv);
                    wp_acc_v = wp_acc_v.max(av);
                    total_accel_energy += ae;
                    total_chunk_ticks += n_chunks;
                    relax_scaffold(&mut rig, cfg.scaffold_relax_lr);

                    if reached_region && max_endpoint_speed(&vels) <= SETTLE_SPEED_TOL {
                        break;
                    }
                }
            }
        }

        let final_report = evaluate_senses(&rig, &wp.task, full_switches, &cfg.sense_weights);
        let seam_gap = max_rig_seam_gap(&rig);
        let final_error = final_report.v_total;
        let region_ok = final_error <= wp.task.style.eps_tol;
        let temporal_ok = wp_vel_v <= TEMPORAL_TOL && wp_acc_v <= TEMPORAL_TOL;
        let wp_passed = !wp_deferred && region_ok && seam_gap <= SEAM_PASS_TOL && temporal_ok;

        total_steps += wp_steps;
        global_vel_v = global_vel_v.max(wp_vel_v);
        global_acc_v = global_acc_v.max(wp_acc_v);
        completed_all &= wp_passed;

        waypoint_outcomes.push(WaypointOutcome {
            label: wp.label.clone(),
            passed: wp_passed,
            deferred: wp_deferred,
            steps: wp_steps,
            max_vel_violation: wp_vel_v,
            max_accel_violation: wp_acc_v,
            seam_gap,
            final_error,
        });

        if wp_deferred {
            any_deferred = true;
            completed_all = false;
            break;
        }
    }

    let smoothness_cost = if total_chunk_ticks == 0 {
        0.0
    } else {
        total_accel_energy / (total_chunk_ticks as f64)
    };

    TrajectoryOutcome {
        name: trajectory.name.clone(),
        completed_all,
        deferred: any_deferred,
        total_steps,
        max_vel_violation: global_vel_v,
        max_accel_violation: global_acc_v,
        smoothness_cost,
        waypoints: waypoint_outcomes,
    }
}

/// Baseline static solver that solves each waypoint independently and teleports
/// the rig directly to each terminal pose in one discontinuous jump.
///
/// Used purely to contrast temporal velocity/acceleration seam violations against
/// [`solve_dynamical_trajectory`].
#[must_use]
pub fn solve_naive_static_teleport(
    initial_rig: &RigState,
    trajectory: &TrajectoryTask,
    cfg: &TrajectoryConfig,
) -> TrajectoryOutcome {
    let mut rig = initial_rig.clone();
    let n_chunks = rig.chunks.len();
    let mut prev_vels = vec![ChunkVelocity::default(); n_chunks];
    let mut rng = SplitMix64::new(cfg.seed);

    let full_switches = SenseSwitches {
        kinematic: true,
        physics: true,
        visual_style: true,
        satisficing_region: false,
    };

    let mut waypoint_outcomes = Vec::with_capacity(trajectory.waypoints.len());
    let mut total_steps = 0usize;
    let mut global_vel_v = 0.0_f64;
    let mut global_acc_v = 0.0_f64;
    let mut total_accel_energy = 0.0_f64;
    let mut total_chunk_ticks = 0usize;
    let mut completed_all = true;
    let mut any_deferred = false;

    for wp in &trajectory.waypoints {
        let mut target_rig = rig.clone();
        let mut homeo = HomeostatState::new();
        let mut wp_deferred = false;

        for _ in 0..NAIVE_STATIC_SOLVE_STEPS {
            let report = evaluate_senses(
                &target_rig,
                &wp.task,
                cfg.sense_switches,
                &cfg.sense_weights,
            );
            HomeostatState::update_chunk_strains(
                &mut target_rig,
                &report,
                wp.task.style.eps_tol,
                &cfg.homeostat_cfg,
            );
            let regime = homeo.tick(&target_rig, &report, &cfg.homeostat_cfg);

            match regime {
                Regime::Consolidate => break,
                Regime::Defer => {
                    wp_deferred = true;
                    break;
                }
                Regime::MacroReset => {
                    homeo.apply_macro_reset(&mut target_rig, &cfg.homeostat_cfg, &mut rng);
                }
                Regime::Refine | Regime::Perturb => {
                    for (chunk, grad) in target_rig.chunks.iter_mut().zip(&report.chunk_grads) {
                        let gate = HomeostatState::chunk_plasticity_gate(
                            chunk.local_strain,
                            &cfg.homeostat_cfg,
                        );
                        let lr = cfg.fast_lr * gate;
                        chunk.mom_a = clamp_norm(chunk.mom_a * 0.60 - grad.grad_a * lr, 0.30);
                        chunk.mom_b = clamp_norm(chunk.mom_b * 0.60 - grad.grad_b * lr, 0.30);
                        chunk.anchor_a += chunk.mom_a;
                        chunk.anchor_b += chunk.mom_b;
                    }
                    target_rig.chunks[0].anchor_a = target_rig.scaffold.root_pin;
                    relax_scaffold(&mut target_rig, cfg.scaffold_relax_lr);
                }
            }
        }

        if !wp_deferred {
            homeo.revert_to_best(&mut target_rig);
            sync_scaffold_to_chunks(&mut target_rig);
        }

        // Single-tick discontinuous jump from `rig` to `target_rig`.
        let mut wp_vel_v = 0.0_f64;
        let mut wp_acc_v = 0.0_f64;
        let mut accel_energy = 0.0_f64;
        for (i, ((cur, tgt), prev_v)) in rig
            .chunks
            .iter()
            .zip(&target_rig.chunks)
            .zip(prev_vels.iter_mut())
            .enumerate()
        {
            let va = if i == 0 {
                Vec2::zero()
            } else {
                tgt.anchor_a - cur.anchor_a
            };
            let vb = tgt.anchor_b - cur.anchor_b;
            let dv_a = va - prev_v.vel_a;
            let dv_b = vb - prev_v.vel_b;

            wp_vel_v = wp_vel_v
                .max((va.norm() - wp.max_step_displacement).max(0.0))
                .max((vb.norm() - wp.max_step_displacement).max(0.0));
            wp_acc_v = wp_acc_v
                .max((dv_a.norm() - wp.max_accel_jump).max(0.0))
                .max((dv_b.norm() - wp.max_accel_jump).max(0.0));
            accel_energy += dv_a.norm_sq() + dv_b.norm_sq();

            prev_v.vel_a = va;
            prev_v.vel_b = vb;
        }

        rig = target_rig;
        let final_report = evaluate_senses(&rig, &wp.task, full_switches, &cfg.sense_weights);
        let seam_gap = max_rig_seam_gap(&rig);
        let wp_passed = !wp_deferred
            && final_report.v_total <= wp.task.style.eps_tol
            && seam_gap <= SEAM_PASS_TOL
            && wp_vel_v <= TEMPORAL_TOL
            && wp_acc_v <= TEMPORAL_TOL;

        total_steps += 1;
        total_accel_energy += accel_energy;
        total_chunk_ticks += n_chunks;
        global_vel_v = global_vel_v.max(wp_vel_v);
        global_acc_v = global_acc_v.max(wp_acc_v);
        completed_all &= wp_passed;

        waypoint_outcomes.push(WaypointOutcome {
            label: wp.label.clone(),
            passed: wp_passed,
            deferred: wp_deferred,
            steps: 1,
            max_vel_violation: wp_vel_v,
            max_accel_violation: wp_acc_v,
            seam_gap,
            final_error: final_report.v_total,
        });

        if wp_deferred {
            any_deferred = true;
            completed_all = false;
            break;
        }
    }

    let smoothness_cost = if total_chunk_ticks == 0 {
        0.0
    } else {
        total_accel_energy / (total_chunk_ticks as f64)
    };

    TrajectoryOutcome {
        name: trajectory.name.clone(),
        completed_all,
        deferred: any_deferred,
        total_steps,
        max_vel_violation: global_vel_v,
        max_accel_violation: global_acc_v,
        smoothness_cost,
        waypoints: waypoint_outcomes,
    }
}

/// Build the 6-chunk arm 4-stage `Approach -> Reach -> Lift -> Place` trajectory.
#[must_use]
pub fn build_arm_four_stage_trajectory() -> (RigState, TrajectoryTask) {
    let rig = RigState::build_articulated_arm(6, 1.0, Vec2::zero());
    let style = StylePrior {
        compactness: 0.30,
        angularity: 0.35,
        lean_bias: 0.0,
        eps_tol: 0.45,
    };

    let make_wp = |label: &str, x: f64, y: f64, radius: f64, lean: f64| WaypointSpec {
        label: label.to_owned(),
        task: TaskSpec {
            intent: IntentInvariants::single_reach(5, Vec2::new(x, y), radius, (-2.2, 2.2), 9.81),
            style: StylePrior {
                lean_bias: lean,
                ..style
            },
        },
        max_step_displacement: 0.14,
        max_accel_jump: 0.04,
    };

    let task = TrajectoryTask {
        name: "Arm-6 Approach->Reach->Lift->Place".to_owned(),
        waypoints: vec![
            make_wp("Approach", 0.9, 5.2, 0.35, 0.12),
            make_wp("Reach", 1.8, 4.4, 0.35, 0.25),
            make_wp("Lift", 0.6, 5.4, 0.35, 0.08),
            make_wp("Place", -1.4, 4.5, 0.35, -0.20),
        ],
        is_impossible: false,
    };

    (rig, task)
}

/// Build the 20-chunk hand 3-stage `Splay -> Pinch -> Hold` trajectory.
#[must_use]
pub fn build_hand_three_stage_trajectory() -> (RigState, HandAnatomy, TrajectoryTask) {
    let (rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());

    let splay_targets: Vec<PointTarget> = FingerId::ALL
        .iter()
        .map(|&f| {
            let tip = hand.fingertip(f);
            let rest = rig.chunks[tip].anchor_b;
            let offset = match f {
                FingerId::Thumb => Vec2::new(-0.32, 0.14),
                FingerId::Index => Vec2::new(-0.14, 0.22),
                FingerId::Middle => Vec2::new(0.0, 0.24),
                FingerId::Ring => Vec2::new(0.16, 0.20),
                FingerId::Pinky => Vec2::new(0.32, 0.12),
            };
            PointTarget {
                chunk_id: tip,
                end: ChunkEnd::Distal,
                pos: rest + offset,
                radius: 0.16,
                weight: 1.0,
            }
        })
        .collect();

    let splay_task = TaskSpec {
        intent: IntentInvariants {
            point_targets: splay_targets,
            pinch_targets: Vec::new(),
            object_grip: None,
            support_base_x: (-2.0, 2.0),
            gravity: 9.81,
            gravity_tilt: 0.0,
        },
        style: StylePrior {
            compactness: 0.25,
            angularity: 0.20,
            lean_bias: 0.0,
            eps_tol: 0.55,
        },
    };

    let t_rest = rig.chunks[hand.fingertip(FingerId::Thumb)].anchor_b;
    let i_rest = rig.chunks[hand.fingertip(FingerId::Index)].anchor_b;
    let natural_mid = (t_rest + i_rest) * 0.5;

    let pinch_task = TaskSpec {
        intent: IntentInvariants::thumb_index_pinch(
            &rig,
            &hand,
            Some((natural_mid + Vec2::new(0.0, 0.10), 0.28)),
            (-2.0, 2.0),
            9.81,
        ),
        style: StylePrior {
            compactness: 0.45,
            angularity: 0.45,
            lean_bias: 0.0,
            eps_tol: 0.65,
        },
    };

    let hold_task = TaskSpec {
        intent: IntentInvariants::thumb_index_pinch(
            &rig,
            &hand,
            Some((natural_mid + Vec2::new(0.55, 0.40), 0.28)),
            (-2.0, 2.0),
            9.81,
        ),
        style: StylePrior {
            compactness: 0.45,
            angularity: 0.45,
            lean_bias: 0.12,
            eps_tol: 0.65,
        },
    };

    let task = TrajectoryTask {
        name: "Hand-20 Splay->Pinch->Hold".to_owned(),
        waypoints: vec![
            WaypointSpec {
                label: "Splay".to_owned(),
                task: splay_task,
                max_step_displacement: 0.10,
                max_accel_jump: 0.03,
            },
            WaypointSpec {
                label: "Pinch".to_owned(),
                task: pinch_task,
                max_step_displacement: 0.10,
                max_accel_jump: 0.03,
            },
            WaypointSpec {
                label: "Hold".to_owned(),
                task: hold_task,
                max_step_displacement: 0.10,
                max_accel_jump: 0.03,
            },
        ],
        is_impossible: false,
    };

    (rig, hand, task)
}

/// Build an impossible 6-chunk arm trajectory whose second waypoint exceeds total arm reach.
#[must_use]
pub fn build_impossible_arm_trajectory() -> (RigState, TrajectoryTask) {
    let rig = RigState::build_articulated_arm(6, 1.0, Vec2::zero());
    let style = StylePrior {
        compactness: 0.30,
        angularity: 0.35,
        lean_bias: 0.0,
        eps_tol: 0.45,
    };

    let task = TrajectoryTask {
        name: "Arm-6 Impossible Reach".to_owned(),
        waypoints: vec![
            WaypointSpec {
                label: "Approach".to_owned(),
                task: TaskSpec {
                    intent: IntentInvariants::single_reach(
                        5,
                        Vec2::new(0.9, 5.2),
                        0.35,
                        (-2.2, 2.2),
                        9.81,
                    ),
                    style,
                },
                max_step_displacement: 0.14,
                max_accel_jump: 0.04,
            },
            WaypointSpec {
                label: "OutOfRadius".to_owned(),
                task: TaskSpec {
                    intent: IntentInvariants::single_reach(
                        5,
                        Vec2::new(9.0, 8.0),
                        0.25,
                        (-2.2, 2.2),
                        9.81,
                    ),
                    style,
                },
                max_step_displacement: 0.14,
                max_accel_jump: 0.04,
            },
        ],
        is_impossible: true,
    };

    (rig, task)
}

/// Build an impossible 20-chunk hand trajectory with an out-of-reach pinch anchor.
#[must_use]
pub fn build_impossible_hand_trajectory() -> (RigState, HandAnatomy, TrajectoryTask) {
    let (rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());

    let task = TrajectoryTask {
        name: "Hand-20 Impossible Pinch".to_owned(),
        waypoints: vec![WaypointSpec {
            label: "FarPinch".to_owned(),
            task: TaskSpec {
                intent: IntentInvariants::thumb_index_pinch(
                    &rig,
                    &hand,
                    Some((Vec2::new(6.0, 8.0), 0.25)),
                    (-2.0, 2.0),
                    9.81,
                ),
                style: StylePrior {
                    compactness: 0.40,
                    angularity: 0.40,
                    lean_bias: 0.0,
                    eps_tol: 0.50,
                },
            },
            max_step_displacement: 0.10,
            max_accel_jump: 0.03,
        }],
        is_impossible: true,
    };

    (rig, hand, task)
}

/// Run the full multi-step dynamical trajectory benchmark suite.
///
/// Compares [`solve_naive_static_teleport`] against [`solve_dynamical_trajectory`]
/// on feasible arm/hand sequences and impossible out-of-reach targets.
#[must_use]
pub fn run_trajectory_benchmark() -> TrajectoryBenchmarkReport {
    let cfg = TrajectoryConfig::new();

    let (arm_rig, arm_task) = build_arm_four_stage_trajectory();
    let (hand_rig, _hand_anat, hand_task) = build_hand_three_stage_trajectory();
    let (imp_arm_rig, imp_arm_task) = build_impossible_arm_trajectory();
    let (imp_hand_rig, _imp_hand_anat, imp_hand_task) = build_impossible_hand_trajectory();

    let suite = [
        (&arm_rig, arm_task),
        (&hand_rig, hand_task),
        (&imp_arm_rig, imp_arm_task),
        (&imp_hand_rig, imp_hand_task),
    ];

    let mut comparisons = Vec::with_capacity(suite.len());
    let mut feasible_completed = 0usize;
    let mut feasible_total = 0usize;
    let mut impossible_deferred = 0usize;
    let mut impossible_total = 0usize;

    for (rig, task) in suite {
        let naive = solve_naive_static_teleport(rig, &task, &cfg);
        let dynamical = solve_dynamical_trajectory(rig, &task, &cfg);

        if task.is_impossible {
            impossible_total += 1;
            if dynamical.deferred {
                impossible_deferred += 1;
            }
        } else {
            feasible_total += 1;
            if dynamical.completed_all {
                feasible_completed += 1;
            }
        }

        comparisons.push(TrajectoryComparison {
            task_name: task.name,
            is_impossible: task.is_impossible,
            naive,
            dynamical,
        });
    }

    TrajectoryBenchmarkReport {
        comparisons,
        feasible_completed,
        feasible_total,
        impossible_deferred,
        impossible_total,
    }
}

/// Render a human-readable comparison table from a [`TrajectoryBenchmarkReport`].
#[must_use]
pub fn format_trajectory_report(report: &TrajectoryBenchmarkReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Phialba Dynamical Trajectory Benchmark (Naive Static Teleport vs. Temporal-Seam Solver)"
    );
    let _ = writeln!(out, "{}", "=".repeat(96));
    let _ = writeln!(
        out,
        "{:<34} {:<10} {:>6} {:>10} {:>10} {:>11} {:>8}",
        "Trajectory", "Solver", "Steps", "VelViol", "AccViol", "SmoothCost", "Status"
    );
    let _ = writeln!(out, "{}", "-".repeat(96));

    for cmp in &report.comparisons {
        let naive_status = if cmp.naive.deferred {
            "DEFER"
        } else if cmp.naive.completed_all {
            "PASS"
        } else {
            "VIOL"
        };
        let dyn_status = if cmp.dynamical.deferred {
            "DEFER"
        } else if cmp.dynamical.completed_all {
            "PASS"
        } else {
            "FAIL"
        };

        let _ = writeln!(
            out,
            "{:<34} {:<10} {:>6} {:>10.4} {:>10.4} {:>11.5} {:>8}",
            cmp.task_name,
            "Naive",
            cmp.naive.total_steps,
            cmp.naive.max_vel_violation,
            cmp.naive.max_accel_violation,
            cmp.naive.smoothness_cost,
            naive_status,
        );
        let _ = writeln!(
            out,
            "{:<34} {:<10} {:>6} {:>10.4} {:>10.4} {:>11.5} {:>8}",
            "",
            "Dynamical",
            cmp.dynamical.total_steps,
            cmp.dynamical.max_vel_violation,
            cmp.dynamical.max_accel_violation,
            cmp.dynamical.smoothness_cost,
            dyn_status,
        );
        for wp in &cmp.dynamical.waypoints {
            let wp_tag = if wp.deferred {
                "DEFER"
            } else if wp.passed {
                "PASS"
            } else {
                "FAIL"
            };
            let _ = writeln!(
                out,
                "   -> {:<14} steps={:>3} err={:>6.3} seam={:>6.4} velV={:>6.4} accV={:>6.4} [{}]",
                wp.label,
                wp.steps,
                wp.final_error,
                wp.seam_gap,
                wp.max_vel_violation,
                wp.max_accel_violation,
                wp_tag,
            );
        }
        let _ = writeln!(out, "{}", "-".repeat(96));
    }

    let _ = writeln!(
        out,
        "Summary: feasible completed {}/{}, impossible deferred {}/{}",
        report.feasible_completed,
        report.feasible_total,
        report.impossible_deferred,
        report.impossible_total,
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamical_arm_trajectory_completes_four_waypoints_within_velocity_and_accel_bounds() {
        let cfg = TrajectoryConfig::new();
        cfg.homeostat_cfg
            .validate()
            .expect("trajectory homeostat config must preserve control invariants");

        let (rig, task) = build_arm_four_stage_trajectory();
        let naive = solve_naive_static_teleport(&rig, &task, &cfg);
        let dynamical = solve_dynamical_trajectory(&rig, &task, &cfg);

        assert_eq!(dynamical.waypoints.len(), 4, "expected 4 arm waypoints");
        assert!(
            !dynamical.deferred,
            "feasible arm trajectory unexpectedly deferred: {:?}",
            dynamical.waypoints
        );
        assert!(
            dynamical.completed_all,
            "arm trajectory did not complete all 4 waypoints: {:?}",
            dynamical.waypoints
        );
        assert_eq!(
            dynamical.max_vel_violation, 0.0,
            "dynamical arm solver violated velocity bound: {}",
            dynamical.max_vel_violation
        );
        assert_eq!(
            dynamical.max_accel_violation, 0.0,
            "dynamical arm solver violated acceleration bound: {}",
            dynamical.max_accel_violation
        );
        assert!(
            naive.max_vel_violation > 0.0 && naive.max_accel_violation > 0.0,
            "naive teleport baseline should violate temporal seams: vel={} acc={}",
            naive.max_vel_violation,
            naive.max_accel_violation
        );
        assert!(
            dynamical.smoothness_cost < naive.smoothness_cost,
            "expected dynamical smoothness {} < naive {}",
            dynamical.smoothness_cost,
            naive.smoothness_cost
        );
    }

    #[test]
    fn dynamical_hand_trajectory_transitions_smoothly_across_regimes() {
        let cfg = TrajectoryConfig::new();
        let (rig, _hand, task) = build_hand_three_stage_trajectory();
        let naive = solve_naive_static_teleport(&rig, &task, &cfg);
        let dynamical = solve_dynamical_trajectory(&rig, &task, &cfg);

        assert_eq!(dynamical.waypoints.len(), 3, "expected 3 hand waypoints");
        assert!(
            !dynamical.deferred,
            "feasible hand trajectory unexpectedly deferred: {:?}",
            dynamical.waypoints
        );
        assert!(
            dynamical.completed_all,
            "hand trajectory did not complete all 3 waypoints: {:?}",
            dynamical.waypoints
        );
        assert_eq!(
            dynamical.max_vel_violation, 0.0,
            "hand velocity bound violated: {}",
            dynamical.max_vel_violation
        );
        assert_eq!(
            dynamical.max_accel_violation, 0.0,
            "hand acceleration bound violated: {}",
            dynamical.max_accel_violation
        );
        assert!(
            naive.max_vel_violation > 0.0,
            "expected naive hand teleport to violate velocity seam"
        );
        for wp in &dynamical.waypoints {
            assert!(
                wp.seam_gap <= SEAM_PASS_TOL,
                "hand waypoint {} exceeded seam tolerance: {}",
                wp.label,
                wp.seam_gap
            );
        }
    }

    #[test]
    fn impossible_trajectory_defers_honestly_without_thrashing() {
        let cfg = TrajectoryConfig::new();

        let (arm_rig, arm_task) = build_impossible_arm_trajectory();
        let arm_out = solve_dynamical_trajectory(&arm_rig, &arm_task, &cfg);
        assert!(
            arm_out.deferred,
            "impossible arm trajectory failed to defer: {:?}",
            arm_out
        );
        assert!(!arm_out.completed_all);
        assert_eq!(arm_out.max_vel_violation, 0.0);
        assert_eq!(arm_out.max_accel_violation, 0.0);
        assert!(
            arm_out.waypoints.last().is_some_and(|w| w.deferred),
            "terminal arm waypoint should record deferred=true"
        );
        assert!(
            arm_out.total_steps < cfg.max_steps_per_waypoint * 2,
            "impossible arm trajectory should defer well before budget exhaustion: steps={}",
            arm_out.total_steps
        );

        let (hand_rig, _hand, hand_task) = build_impossible_hand_trajectory();
        let hand_out = solve_dynamical_trajectory(&hand_rig, &hand_task, &cfg);
        assert!(
            hand_out.deferred,
            "impossible hand trajectory failed to defer: {:?}",
            hand_out
        );
        assert!(!hand_out.completed_all);
        assert_eq!(hand_out.max_vel_violation, 0.0);
        assert_eq!(hand_out.max_accel_violation, 0.0);
        assert!(
            hand_out.total_steps < cfg.max_steps_per_waypoint,
            "impossible hand trajectory should defer before hitting step cap: steps={}",
            hand_out.total_steps
        );
    }
}
