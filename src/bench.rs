use std::f64::consts::FRAC_PI_2;
use std::io;
use std::path::Path;

use crate::curriculum::{
    CurriculumConfig, CurriculumFeedback, CurriculumScheduler, CurriculumStats,
};
use crate::homeostat::{HomeostatConfig, HomeostatState, Regime};
use crate::idm::{
    decode_action_world, encode_action_local, encode_sensory_diff_local, run_motor_babbling,
    sample_hand_babble_task, BabbleConfig, ChunkFrame, ChunkWorldSurrogate, DirectChunkIdm,
    LearnedIdm, LearnedSensoryBasis, TransitionBuffer, ACTION_DIM, DEFAULT_LM_DEADZONE,
    DEFAULT_LM_EMA_ALPHA, DEFAULT_LM_GAMMA, DEFAULT_SURROGATE_WEIGHTS,
};
use crate::math::{closest_points_segments, wrap_angle, SplitMix64, Vec2, EPS};
use crate::mutator::{
    materialize_handicapped_problem, AtomicHandicap, HandicapSpec, MutatorConfig,
    SelfLimitingCurriculum,
};
use crate::policy::{
    CapacityStatus, ConsolidatedTrace, ConsolidationBuffer, ConsolidationConfig, Policy,
};
use crate::rig::{
    ChunkEnd, CollisionRule, FingerId, HandAnatomy, IntentInvariants, PointTarget, RigState,
    StylePrior, TaskSpec,
};
use crate::senses::{
    BlackBoxReport, BlackBoxVerifier, ChunkSensoryDiff, SenseSwitches, SenseWeights,
    SENSORY_DIFF_DIM,
};
use crate::solver::{
    maybe_slow_consolidate, maybe_update_black_box_learners, run_episode, run_episode_black_box,
    select_high_strain_chunks, solve_canonical_oracle_pose, step_fast_loop,
    sync_scaffold_to_chunks, AblationVariant, BlackBoxArm, BlackBoxSolverConfig, VariantConfig,
    WakeSleepConfig, WakeSleepPendulum,
};
use crate::viz::{
    write_black_box_comparison_svg, write_comparison_svg, BlackBoxSnapshot, SvgLayoutConfig,
    VariantSnapshot,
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
    pub max_angle_excess: f64,
    pub com_excess: f64,
    pub max_torque_excess: f64,
    pub max_collision_pen: f64,
    pub object_pen_excess: f64,
    pub closure_excess: f64,
    pub reach_excess: f64,
    pub hard_pass: bool,
}

pub fn audit_rig_physics(rig: &RigState, task: &TaskSpec) -> PhysicalAudit {
    // 1. Overlap tie-point seam gaps & relative joint angle limits (enforces LockedFinger splints)
    let mut seam_sum = 0.0;
    let mut max_seam_gap = 0.0_f64;
    let mut max_angle_excess = 0.0_f64;
    for tie in &rig.ties {
        let gap = (rig.chunks[tie.chunk_a].end(tie.end_a) - rig.chunks[tie.chunk_b].end(tie.end_b))
            .norm();
        seam_sum += gap;
        max_seam_gap = max_seam_gap.max(gap);

        let dir_a = rig.chunks[tie.chunk_a].dir();
        let dir_b = rig.chunks[tie.chunk_b].dir();
        let theta_rel = wrap_angle(dir_b.angle() - dir_a.angle());
        let ang_exc = if theta_rel > tie.max_rel_angle {
            theta_rel - tie.max_rel_angle
        } else if theta_rel < tie.min_rel_angle {
            tie.min_rel_angle - theta_rel
        } else {
            0.0
        };
        max_angle_excess = max_angle_excess.max(ang_exc);
    }
    let mean_seam_gap = if rig.ties.is_empty() {
        0.0
    } else {
        seam_sum / (rig.ties.len() as f64)
    };

    // 2. Center-of-Mass tilted gravity-ray projection onto y = root_pin.y vs. support_base_x
    let tilt = task.intent.gravity_tilt.clamp(-0.65, 0.65);
    let root_y = rig.scaffold.root_pin.y;
    let com = rig
        .chunks
        .iter()
        .fold(Vec2::zero(), |acc, c| acc + c.midpoint() * c.mass)
        / rig.total_mass;
    let com_proj_x = com.x + (com.y - root_y) * tilt.tan();
    let (min_x, max_x) = task.intent.support_base_x;
    let com_excess = if com_proj_x < min_x {
        min_x - com_proj_x
    } else if com_proj_x > max_x {
        com_proj_x - max_x
    } else {
        0.0
    };

    // 3. Static cantilevered gravitational joint torque ceiling under 2D gravity vector
    let mut max_torque_excess = 0.0_f64;
    let g_vec = task.intent.gravity_vec();
    for (tie_idx, tie) in rig.ties.iter().enumerate() {
        let p_a = rig.chunks[tie.chunk_a].end(tie.end_a);
        let p_b = rig.chunks[tie.chunk_b].end(tie.end_b);
        let pivot = (p_a + p_b) * 0.5;
        let mut tau = 0.0;
        for &k in &rig.tie_descendants[tie_idx] {
            let ck = &rig.chunks[k];
            let r = ck.midpoint() - pivot;
            tau += ck.mass * (r.x * g_vec.y - r.y * g_vec.x);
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
            let (s, t) =
                closest_points_segments(ci.anchor_a, ci.anchor_b, cj.anchor_a, cj.anchor_b);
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
        && max_angle_excess <= 0.14
        && com_excess <= 0.12
        && max_torque_excess <= 1.5
        && max_collision_pen <= 0.045
        && object_pen_excess <= 0.06
        && closure_excess <= 0.15
        && reach_excess <= 0.25;

    PhysicalAudit {
        mean_seam_gap,
        max_seam_gap,
        max_angle_excess,
        com_excess,
        max_torque_excess,
        max_collision_pen,
        object_pen_excess,
        closure_excess,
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
        intent: IntentInvariants::single_reach(
            num_chunks - 1,
            Vec2::new(x, y),
            0.25,
            (-base_half, base_half),
            9.81,
        ),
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
        intent: IntentInvariants::single_reach(
            num_chunks - 1,
            Vec2::new(dist * angle.cos(), dist * angle.sin()),
            0.25,
            (-0.20 * max_reach, 0.20 * max_reach),
            9.81,
        ),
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
        Policy::new_monolithic_matched(bcfg.num_chunks, num_guides, &mut rng)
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
            weight: 0.90,
        });
    }

    TaskSpec {
        intent: IntentInvariants {
            point_targets,
            pinch_targets: Vec::new(),
            object_grip: None,
            support_base_x: (-0.85 * scale, 0.85 * scale),
            gravity: 9.81,
            gravity_tilt: 0.0,
        },
        style: StylePrior {
            compactness: rng.uniform(0.15, 0.55),
            angularity: rng.uniform(0.10, 0.60),
            lean_bias: rng.uniform(-0.45, 0.45),
            eps_tol: 0.32,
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
    let obj_r = rng.uniform(0.62, 0.78) * scale;
    let center = Vec2::new(
        rng.uniform(-0.15, 0.05) * scale,
        (2.30 * scale) + obj_r + rng.uniform(0.00, 0.15) * scale,
    );

    let mut intent = IntentInvariants::five_finger_grip(
        base_rig,
        hand,
        center,
        obj_r,
        (-0.85 * scale, 0.85 * scale),
        9.81,
    );
    // 2D 5-finger wrap (3 upper fingers + 2 opposing flank fingers) settles around ||u_mean|| ~ 0.34.
    if let Some(g) = &mut intent.object_grip {
        g.closure_tol = 0.48;
    }

    TaskSpec {
        intent,
        style: StylePrior {
            compactness: rng.uniform(0.35, 0.85),
            angularity: rng.uniform(0.30, 0.85),
            lean_bias: rng.uniform(-0.40, 0.40),
            eps_tol: 0.76,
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
    let center = Vec2::new(rng.uniform(-0.35, 0.35) * scale, (1.80 * scale) + obj_r);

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
            eps_tol: 0.76,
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
                    HandTaskKind::OpenPalmSplay => {
                        sample_hand_splay_task(&base_rig, &hand, &mut rng)
                    }
                    HandTaskKind::ThumbIndexPinch => {
                        sample_hand_pinch_task(&base_rig, &hand, &mut rng)
                    }
                    HandTaskKind::FiveFingerGrip => {
                        sample_hand_grip_task(&base_rig, &hand, &mut rng)
                    }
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
        cfg.fast_lr = 0.014;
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

fn run_hand_variant_with_policy(
    variant: AblationVariant,
    suite: &HandBenchmarkSuite,
    cfg: &HandBenchmarkConfig,
) -> (HandVariantMetrics, Policy) {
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

    let metrics = HandVariantMetrics {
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
    };
    (metrics, policy)
}

pub fn run_hand_variant(
    variant: AblationVariant,
    suite: &HandBenchmarkSuite,
    cfg: &HandBenchmarkConfig,
) -> HandVariantMetrics {
    run_hand_variant_with_policy(variant, suite, cfg).0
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

/// Train V1-V4 ONCE on the 20-chunk hand suite, return full ablation metrics, and export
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

    let mut metrics = Vec::with_capacity(4);
    let mut trained_policies = Vec::with_capacity(4);

    for variant in AblationVariant::all() {
        let (m, policy) = run_hand_variant_with_policy(variant, &suite, cfg);
        metrics.push(m);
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

// ============================================================================
// Wall #1 Showdown: 5-Arm Black-Box 20-Chunk Hand Ablation (B0-B4)
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct BlackBoxHandBenchConfig {
    pub scale: f64,
    pub babble_ticks: usize,
    pub babble_train_steps: usize,
    pub babble_batch_size: usize,
    pub train_episodes: usize,
    pub test_per_category: usize,
    pub style_pairs_per_category: usize,
    pub impossible_oversized_tasks: usize,
    pub seed: u64,
}

impl Default for BlackBoxHandBenchConfig {
    fn default() -> Self {
        Self {
            scale: 1.0,
            babble_ticks: 1200,
            babble_train_steps: 260,
            babble_batch_size: 32,
            train_episodes: 180,
            test_per_category: 20,
            style_pairs_per_category: 6,
            impossible_oversized_tasks: 20,
            seed: 2026_8888,
        }
    }
}

impl BlackBoxHandBenchConfig {
    pub fn to_hand_suite_config(&self) -> HandBenchmarkConfig {
        HandBenchmarkConfig {
            scale: self.scale,
            train_episodes: self.train_episodes,
            test_per_category: self.test_per_category,
            style_pairs_per_category: self.style_pairs_per_category,
            impossible_oversized_tasks: self.impossible_oversized_tasks,
            seed: self.seed,
        }
    }
}

#[derive(Clone, Debug)]
pub struct BlackBoxArmMetrics {
    pub arm: BlackBoxArm,
    pub uses_analytical_grads: bool,
    pub policy_params: usize,
    pub idm_params: usize,
    pub splay_pass_pct: f64,
    pub pinch_pass_pct: f64,
    pub grip_pass_pct: f64,
    pub overall_pass_pct: f64,
    pub mean_seam_clash: f64,
    pub mean_cross_collision: f64,
    pub style_diversity_index: f64,
    pub first_shot_initial_error: f64,
    pub mean_steps_to_converge: f64,
    pub mean_verifier_calls: f64,
    pub accept_rate_pct: f64,
    pub deferral_honesty_pct: f64,
    pub impossible_mean_ticks: f64,
    pub babble_verifier_calls: usize,
    pub total_train_verifier_calls: usize,
    pub train_early_steps: f64,
    pub train_late_steps: f64,
}

fn build_shared_hand_babble_buffer(cfg: &BlackBoxHandBenchConfig) -> (TransitionBuffer, usize) {
    let (base_rig, hand) = RigState::build_articulated_hand(cfg.scale, Vec2::zero());
    let mut babble_rng = SplitMix64::new(cfg.seed ^ 0xBABB_1E00);
    let mut babble_verifier = crate::senses::BlackBoxVerifier::new(
        crate::senses::SenseSwitches {
            kinematic: true,
            physics: true,
            visual_style: true,
            satisficing_region: false,
        },
        crate::senses::SenseWeights::default(),
    );
    let mut babble_buffer = TransitionBuffer::new(16_384);
    let babble_cfg = BabbleConfig {
        total_ticks: cfg.babble_ticks,
        ..BabbleConfig::default()
    };
    run_motor_babbling(
        &base_rig,
        &mut babble_verifier,
        |r, r_rng| sample_hand_babble_task(r, &hand, r_rng),
        &babble_cfg,
        &mut babble_buffer,
        &mut babble_rng,
    );
    let calls = babble_verifier.call_count();
    (babble_buffer, calls)
}

/// Single-pass B0-B4 arm runner returning metrics plus the trained (Policy, Option<LearnedIdm>).
fn run_black_box_hand_arm_with_models(
    arm: BlackBoxArm,
    suite: &HandBenchmarkSuite,
    babble_buffer: &TransitionBuffer,
    babble_calls: usize,
    cfg: &BlackBoxHandBenchConfig,
) -> (BlackBoxArmMetrics, Policy, Option<LearnedIdm>) {
    let bcfg = BlackBoxSolverConfig::for_arm(arm);
    let hcfg = HomeostatConfig::default();
    let ccfg = ConsolidationConfig::default();
    hcfg.validate().expect("invalid HomeostatConfig");

    let mut rng = SplitMix64::new(cfg.seed ^ 0xC0DE_55AA);
    let (base_rig, _hand) = RigState::build_articulated_hand(cfg.scale, Vec2::zero());
    let num_chunks = base_rig.chunks.len();
    let num_guides = base_rig.scaffold.guide_anchors.len();

    let mut policy = Policy::new_factored_matched(num_chunks, num_guides, &mut rng);
    let mut policy_buffer = ConsolidationBuffer::new(256);

    let mut idm_buffer = babble_buffer.clone();
    let mut idm: Option<LearnedIdm> = match arm {
        BlackBoxArm::B2FrozenBabblingIdm | BlackBoxArm::B3AdaptiveDirectIdm => {
            let mut m = LearnedIdm::Direct(DirectChunkIdm::new(&mut rng));
            m.train_from_buffer(
                &mut idm_buffer,
                cfg.babble_batch_size,
                cfg.babble_train_steps,
                3e-3,
                2.0,
                &mut rng,
            );
            Some(m)
        }
        BlackBoxArm::B4AdaptiveSurrogate => {
            let mut m = LearnedIdm::Surrogate(ChunkWorldSurrogate::new(&mut rng));
            m.train_from_buffer(
                &mut idm_buffer,
                cfg.babble_batch_size,
                cfg.babble_train_steps,
                3e-3,
                2.0,
                &mut rng,
            );
            Some(m)
        }
        BlackBoxArm::B0AnalyticalOracle | BlackBoxArm::B1BlackBoxSpsa => None,
    };

    let arm_babble_calls = match arm {
        BlackBoxArm::B2FrozenBabblingIdm
        | BlackBoxArm::B3AdaptiveDirectIdm
        | BlackBoxArm::B4AdaptiveSurrogate => babble_calls,
        _ => 0,
    };

    // Phase 1: Interleaved multi-skill training (starts from residual rest-pose basin at ep 0)
    let mut total_train_calls = 0usize;
    let mut early_steps_sum = 0.0;
    let mut early_count = 0usize;
    let mut late_steps_sum = 0.0;
    let mut late_count = 0usize;
    let window = (suite.train_tasks.len() / 5).max(1);

    for (ep, ht) in suite.train_tasks.iter().enumerate() {
        let mut rig = base_rig.clone();
        let mut ep_bcfg = bcfg.clone();
        if arm == BlackBoxArm::B3AdaptiveDirectIdm {
            ep_bcfg.training_max_budget = bcfg.max_fast_steps;
            ep_bcfg.max_fast_steps = match ep % 6 {
                0 | 4 => 20,
                1 => 40,
                2 => 80,
                _ => bcfg.max_fast_steps,
            };
        }
        let res = run_episode_black_box(
            &policy,
            &mut rig,
            &ht.spec,
            &ep_bcfg,
            &hcfg,
            idm.as_ref(),
            Some(&mut idm_buffer),
            true,
            &mut rng,
        );
        total_train_calls += res.verifier_calls;

        maybe_update_black_box_learners(
            ep,
            &mut policy,
            &rig,
            &ht.spec,
            &res.outcome,
            &bcfg,
            &ccfg,
            &mut policy_buffer,
            idm.as_mut(),
            Some(&mut idm_buffer),
            &mut rng,
        );

        if ep < window {
            early_steps_sum += res.outcome.steps_to_converge as f64;
            early_count += 1;
        }
        if ep + window >= suite.train_tasks.len() {
            late_steps_sum += res.outcome.steps_to_converge as f64;
            late_count += 1;
        }
    }

    // Phase 2: Frozen held-out unseen evaluation
    let mut eval_bcfg = bcfg.clone();
    eval_bcfg.online_idm_updates = false;

    let mut eval_category = |tasks: &[TaskSpec]| -> (f64, f64, f64, f64, f64, f64, usize, usize) {
        let mut passes = 0usize;
        let mut seam_sum = 0.0;
        let mut col_sum = 0.0;
        let mut init_err_sum = 0.0;
        let mut steps_sum = 0.0;
        let mut calls_sum = 0.0;
        let mut acc_total = 0usize;
        let mut rej_total = 0usize;

        for task in tasks {
            let mut rig = base_rig.clone();
            let res = run_episode_black_box(
                &policy,
                &mut rig,
                task,
                &eval_bcfg,
                &hcfg,
                idm.as_ref(),
                None,
                true,
                &mut rng,
            );
            let audit = audit_rig_physics(&rig, task);
            if audit.hard_pass {
                passes += 1;
            }
            seam_sum += audit.mean_seam_gap;
            col_sum += audit.max_collision_pen;
            init_err_sum += res.outcome.initial_full_error;
            steps_sum += res.outcome.steps_to_converge as f64;
            calls_sum += res.verifier_calls as f64;
            acc_total += res.accepted_steps;
            rej_total += res.rejected_steps;
        }

        let n = tasks.len().max(1) as f64;
        (
            100.0 * (passes as f64) / n,
            seam_sum / n,
            col_sum / n,
            init_err_sum / n,
            steps_sum / n,
            calls_sum / n,
            acc_total,
            rej_total,
        )
    };

    let (splay_pct, s_seam, s_col, s_init, s_steps, s_calls, s_acc, s_rej) =
        eval_category(&suite.splay_tests);
    let (pinch_pct, p_seam, p_col, p_init, p_steps, p_calls, p_acc, p_rej) =
        eval_category(&suite.pinch_tests);
    let (grip_pct, g_seam, g_col, g_init, g_steps, g_calls, g_acc, g_rej) =
        eval_category(&suite.grip_tests);

    let total_acc = s_acc + p_acc + g_acc;
    let total_rej = s_rej + p_rej + g_rej;
    let accept_rate_pct = if total_acc + total_rej > 0 {
        100.0 * (total_acc as f64) / ((total_acc + total_rej) as f64)
    } else {
        100.0
    };

    // Phase 3: Style Diversity Index
    let mut div_sum = 0.0;
    for (_kind, task_a, task_b) in &suite.style_pairs {
        let mut rig_a = base_rig.clone();
        let mut rig_b = base_rig.clone();
        run_episode_black_box(
            &policy,
            &mut rig_a,
            task_a,
            &eval_bcfg,
            &hcfg,
            idm.as_ref(),
            None,
            true,
            &mut rng,
        );
        run_episode_black_box(
            &policy,
            &mut rig_b,
            task_b,
            &eval_bcfg,
            &hcfg,
            idm.as_ref(),
            None,
            true,
            &mut rng,
        );
        div_sum += pose_rms_distance(&rig_a, &rig_b);
    }

    // Phase 4: Impossible oversized-object deferral honesty
    let mut deferred_count = 0usize;
    let mut imp_ticks_sum = 0.0;
    for task in &suite.impossible_oversized {
        let mut rig = base_rig.clone();
        let res = run_episode_black_box(
            &policy,
            &mut rig,
            task,
            &eval_bcfg,
            &hcfg,
            idm.as_ref(),
            None,
            true,
            &mut rng,
        );
        if res.outcome.deferred {
            deferred_count += 1;
        }
        imp_ticks_sum += res.outcome.total_ticks as f64;
    }

    let n_pairs = suite.style_pairs.len().max(1) as f64;
    let n_imp = suite.impossible_oversized.len().max(1) as f64;

    let metrics = BlackBoxArmMetrics {
        arm,
        uses_analytical_grads: arm.uses_analytical_grads(),
        policy_params: policy.param_count(),
        idm_params: idm.as_ref().map_or(0, |m| m.param_count()),
        splay_pass_pct: splay_pct,
        pinch_pass_pct: pinch_pct,
        grip_pass_pct: grip_pct,
        overall_pass_pct: (splay_pct + pinch_pct + grip_pct) / 3.0,
        mean_seam_clash: (s_seam + p_seam + g_seam) / 3.0,
        mean_cross_collision: (s_col + p_col + g_col) / 3.0,
        style_diversity_index: div_sum / n_pairs,
        first_shot_initial_error: (s_init + p_init + g_init) / 3.0,
        mean_steps_to_converge: (s_steps + p_steps + g_steps) / 3.0,
        mean_verifier_calls: (s_calls + p_calls + g_calls) / 3.0,
        accept_rate_pct,
        deferral_honesty_pct: 100.0 * (deferred_count as f64) / n_imp,
        impossible_mean_ticks: imp_ticks_sum / n_imp,
        babble_verifier_calls: arm_babble_calls,
        total_train_verifier_calls: total_train_calls,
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
    };

    (metrics, policy, idm)
}

pub fn run_black_box_hand_arm(
    arm: BlackBoxArm,
    suite: &HandBenchmarkSuite,
    babble_buffer: &TransitionBuffer,
    babble_calls: usize,
    cfg: &BlackBoxHandBenchConfig,
) -> BlackBoxArmMetrics {
    run_black_box_hand_arm_with_models(arm, suite, babble_buffer, babble_calls, cfg).0
}

pub fn run_black_box_hand_ablation(cfg: &BlackBoxHandBenchConfig) -> Vec<BlackBoxArmMetrics> {
    let suite = HandBenchmarkSuite::generate(&cfg.to_hand_suite_config());
    let (babble_buffer, babble_calls) = build_shared_hand_babble_buffer(cfg);
    BlackBoxArm::all()
        .into_iter()
        .map(|arm| run_black_box_hand_arm(arm, &suite, &babble_buffer, babble_calls, cfg))
        .collect()
}

/// Run the full 5-arm B0-B4 ablation ONCE and export four 5-panel side-by-side SVGs
/// (Splay, Pinch, Grip, Impossible Oversized Object) to `out_dir`.
pub fn run_black_box_hand_ablation_with_svgs<P: AsRef<Path>>(
    cfg: &BlackBoxHandBenchConfig,
    out_dir: P,
) -> io::Result<Vec<BlackBoxArmMetrics>> {
    let suite = HandBenchmarkSuite::generate(&cfg.to_hand_suite_config());
    let (babble_buffer, babble_calls) = build_shared_hand_babble_buffer(cfg);
    let out_dir = out_dir.as_ref();
    std::fs::create_dir_all(out_dir)?;

    let mut metrics = Vec::with_capacity(5);
    let mut trained_arms: Vec<(BlackBoxArm, Policy, Option<LearnedIdm>)> = Vec::with_capacity(5);

    for arm in BlackBoxArm::all() {
        let (m, pol, idm) =
            run_black_box_hand_arm_with_models(arm, &suite, &babble_buffer, babble_calls, cfg);
        metrics.push(m);
        trained_arms.push((arm, pol, idm));
    }

    let (base_rig, _hand) = RigState::build_articulated_hand(cfg.scale, Vec2::zero());
    let hcfg = HomeostatConfig::default();
    let svg_cfg = SvgLayoutConfig::black_box_five_panel();

    let scenarios: [(&str, &str, &TaskSpec); 4] = [
        (
            "blackbox_b0_b4_splay.svg",
            "Wall #1 Black-Box 20-Chunk Hand: Open-Palm Splay (B0-B4)",
            &suite.splay_tests[0],
        ),
        (
            "blackbox_b0_b4_pinch.svg",
            "Wall #1 Black-Box 20-Chunk Hand: Thumb-Index Precision Pinch (B0-B4)",
            &suite.pinch_tests[0],
        ),
        (
            "blackbox_b0_b4_grip.svg",
            "Wall #1 Black-Box 20-Chunk Hand: 5-Finger Circular Object Grip (B0-B4)",
            &suite.grip_tests[0],
        ),
        (
            "blackbox_b0_b4_impossible.svg",
            "Wall #1 Black-Box 20-Chunk Hand: Impossible Oversized Object Deferral (B0-B4)",
            &suite.impossible_oversized[0],
        ),
    ];

    for (file_name, title, task) in scenarios {
        let mut snaps = Vec::with_capacity(5);
        for (arm, policy, idm) in &trained_arms {
            let mut eval_bcfg = BlackBoxSolverConfig::for_arm(*arm);
            eval_bcfg.online_idm_updates = false;
            let mut rig = base_rig.clone();
            let mut rng = SplitMix64::new(cfg.seed ^ 0xBEEF_5555);
            let ep = run_episode_black_box(
                policy,
                &mut rig,
                task,
                &eval_bcfg,
                &hcfg,
                idm.as_ref(),
                None,
                true,
                &mut rng,
            );
            snaps.push(BlackBoxSnapshot::from_episode(
                *arm,
                rig,
                task,
                &ep,
                idm.as_ref().map_or(0, |m| m.param_count()),
            ));
        }
        write_black_box_comparison_svg(out_dir.join(file_name), title, task, &snaps, &svg_cfg)?;
    }

    Ok(metrics)
}

pub fn format_black_box_metrics_table(
    results: &[BlackBoxArmMetrics],
    cfg: &BlackBoxHandBenchConfig,
) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "=== Wall #1 Black-Box 20-Chunk 5-Finger Hand Ablation (B0-B4) ===\n\
         Phase 0 Babble: {} ticks | Train: {} interleaved | Unseen: {}x3 (Splay/Pinch/Grip) | Style Pairs: {} | Impossible: {}\n\n",
        cfg.babble_ticks,
        cfg.train_episodes,
        cfg.test_per_category,
        cfg.style_pairs_per_category * 3,
        cfg.impossible_oversized_tasks
    ));

    out.push_str(&format!(
        "{:<26} | {:>5} | {:>6} | {:>6} | {:>6} | {:>6} | {:>7} | {:>8} | {:>7} | {:>7} | {:>8} | {:>7} | {:>7} | {:>8}\n",
        "Arm",
        "Grads",
        "IDM_P",
        "Splay",
        "Pinch",
        "Grip",
        "Overall",
        "Calls/Ep",
        "Accept%",
        "SeamGap",
        "StyleDiv",
        "InitErr",
        "Defer%",
        "TrainCll"
    ));
    out.push_str(&"-".repeat(156));
    out.push('\n');

    for m in results {
        out.push_str(&format!(
            "{:<26} | {:>5} | {:>6} | {:>5.1}% | {:>5.1}% | {:>5.1}% | {:>6.1}% | {:>8.1} | {:>6.1}% | {:>7.4} | {:>8.4} | {:>7.2} | {:>6.1}% | {:>8}\n",
            m.arm.name(),
            if m.uses_analytical_grads { "EXACT" } else { "NONE" },
            m.idm_params,
            m.splay_pass_pct,
            m.pinch_pass_pct,
            m.grip_pass_pct,
            m.overall_pass_pct,
            m.mean_verifier_calls,
            m.accept_rate_pct,
            m.mean_seam_clash,
            m.style_diversity_index,
            m.first_shot_initial_error,
            m.deferral_honesty_pct,
            m.total_train_verifier_calls + m.babble_verifier_calls
        ));
    }

    // Wall #1 Diagnostic Summary
    let find = |a: BlackBoxArm| results.iter().find(|m| m.arm == a);
    if let (Some(b0), Some(b1), Some(b2), Some(b3), Some(b4)) = (
        find(BlackBoxArm::B0AnalyticalOracle),
        find(BlackBoxArm::B1BlackBoxSpsa),
        find(BlackBoxArm::B2FrozenBabblingIdm),
        find(BlackBoxArm::B3AdaptiveDirectIdm),
        find(BlackBoxArm::B4AdaptiveSurrogate),
    ) {
        let best_bb = if b4.overall_pass_pct >= b3.overall_pass_pct {
            b4
        } else {
            b3
        };
        let b2_contact = 0.5 * (b2.pinch_pass_pct + b2.grip_pass_pct);
        let b3_contact = 0.5 * (b3.pinch_pass_pct + b3.grip_pass_pct);
        out.push_str(&format!(
            "\n--- Wall #1 Pass-Criteria Check ---\n\
             1. Learned BB ({}) vs SPSA (B1): Overall {:+.1} pp | Calls/Ep {:.1} vs {:.1}\n\
             2. Online Adaptation (B3 vs Frozen B2) on Pinch+Grip: {:.1}% vs {:.1}% ({:+.1} pp)\n\
             3. Gap to Analytical Oracle (B0): {:.1}% vs {:.1}% | Defer Honesty: {:.1}% | Early->Late Steps: {:.1}->{:.1}\n",
            best_bb.arm.name(),
            best_bb.overall_pass_pct - b1.overall_pass_pct,
            best_bb.mean_verifier_calls,
            b1.mean_verifier_calls,
            b3_contact,
            b2_contact,
            b3_contact - b2_contact,
            best_bb.overall_pass_pct,
            b0.overall_pass_pct,
            best_bb.deferral_honesty_pct,
            best_bb.train_early_steps,
            best_bb.train_late_steps
        ));
    }

    out
}

// ============================================================================
// Elastic Inference-Budget Sweep (Dory 2.0 Fig. 1 & Fig. 4 Mirror for B3)
// ============================================================================

pub const DEFAULT_ELASTIC_BUDGETS: [usize; 4] = [20, 40, 80, 120];

#[derive(Clone, Copy, Debug)]
pub struct CategoryBudgetStats {
    pub tasks: usize,
    pub passes: usize,
    pub total_calls: usize,
    pub hard_pass_pct: f64,
    pub mean_calls_per_ep: f64,
    /// Total verifier calls (including failed attempts) divided by passing tasks.
    /// `f64::INFINITY` if zero tasks passed at this budget.
    pub calls_per_solved: f64,
}

impl CategoryBudgetStats {
    fn from_counts(tasks: usize, passes: usize, total_calls: usize) -> Self {
        let n = tasks.max(1) as f64;
        let calls_per_solved = if passes > 0 {
            (total_calls as f64) / (passes as f64)
        } else {
            f64::INFINITY
        };
        Self {
            tasks,
            passes,
            total_calls,
            hard_pass_pct: 100.0 * (passes as f64) / n,
            mean_calls_per_ep: (total_calls as f64) / n,
            calls_per_solved,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ElasticBudgetPoint {
    pub budget_k: usize,
    pub kappa: f64,
    pub splay: CategoryBudgetStats,
    pub pinch: CategoryBudgetStats,
    pub grip: CategoryBudgetStats,
    pub overall: CategoryBudgetStats,
    pub mean_seam_clash: f64,
    pub mean_cross_collision: f64,
    pub mean_steps_to_converge: f64,
    pub accept_rate_pct: f64,
    pub deferral_honesty_pct: f64,
    pub impossible_mean_calls: f64,
}

#[derive(Clone, Debug)]
pub struct ElasticSweepReport {
    pub training_max_budget: usize,
    pub policy_params: usize,
    pub idm_params: usize,
    pub points: Vec<ElasticBudgetPoint>,
}

/// Evaluate a SINGLE frozen trained B3 checkpoint (`policy`, `idm`) across every budget in `budgets`.
pub fn evaluate_elastic_budget_sweep(
    policy: &Policy,
    idm: &LearnedIdm,
    suite: &HandBenchmarkSuite,
    cfg: &BlackBoxHandBenchConfig,
    budgets: &[usize],
) -> ElasticSweepReport {
    let base_bcfg = BlackBoxSolverConfig::for_arm(BlackBoxArm::B3AdaptiveDirectIdm);
    let training_max_budget = base_bcfg.training_max_budget.max(1);
    let hcfg = HomeostatConfig::default();
    let (base_rig, _hand) = RigState::build_articulated_hand(cfg.scale, Vec2::zero());

    let mut points = Vec::with_capacity(budgets.len());

    for &budget_k in budgets {
        let k = budget_k.max(1);
        let mut eval_bcfg = base_bcfg.clone();
        eval_bcfg.max_fast_steps = k;
        eval_bcfg.training_max_budget = training_max_budget;
        eval_bcfg.online_idm_updates = false;

        let eval_cat = |tasks: &[TaskSpec],
                        cat_salt: u64|
         -> (CategoryBudgetStats, f64, f64, f64, usize, usize) {
            let mut passes = 0usize;
            let mut total_calls = 0usize;
            let mut seam_sum = 0.0;
            let mut col_sum = 0.0;
            let mut steps_sum = 0.0;
            let mut acc_sum = 0usize;
            let mut rej_sum = 0usize;

            for (idx, task) in tasks.iter().enumerate() {
                // Deterministic per-task seed shared across all budgets k for clean comparisons.
                let mut rng =
                    SplitMix64::new(cfg.seed ^ cat_salt ^ ((idx as u64).wrapping_mul(0x9E37_79B9)));
                let mut rig = base_rig.clone();
                let res = run_episode_black_box(
                    policy,
                    &mut rig,
                    task,
                    &eval_bcfg,
                    &hcfg,
                    Some(idm),
                    None,
                    true,
                    &mut rng,
                );
                let audit = audit_rig_physics(&rig, task);
                if audit.hard_pass {
                    passes += 1;
                }
                total_calls += res.verifier_calls;
                seam_sum += audit.mean_seam_gap;
                col_sum += audit.max_collision_pen;
                steps_sum += res.outcome.steps_to_converge as f64;
                acc_sum += res.accepted_steps;
                rej_sum += res.rejected_steps;
            }

            let stats = CategoryBudgetStats::from_counts(tasks.len(), passes, total_calls);
            (stats, seam_sum, col_sum, steps_sum, acc_sum, rej_sum)
        };

        let (splay, s_seam, s_col, s_steps, s_acc, s_rej) =
            eval_cat(&suite.splay_tests, 0x1111_0001);
        let (pinch, p_seam, p_col, p_steps, p_acc, p_rej) =
            eval_cat(&suite.pinch_tests, 0x2222_0002);
        let (grip, g_seam, g_col, g_steps, g_acc, g_rej) = eval_cat(&suite.grip_tests, 0x3333_0003);

        let total_tasks = splay.tasks + pinch.tasks + grip.tasks;
        let total_passes = splay.passes + pinch.passes + grip.passes;
        let total_calls = splay.total_calls + pinch.total_calls + grip.total_calls;
        let overall = CategoryBudgetStats::from_counts(total_tasks, total_passes, total_calls);

        let n_all = total_tasks.max(1) as f64;
        let total_acc = s_acc + p_acc + g_acc;
        let total_rej = s_rej + p_rej + g_rej;
        let accept_rate_pct = if total_acc + total_rej > 0 {
            100.0 * (total_acc as f64) / ((total_acc + total_rej) as f64)
        } else {
            100.0
        };

        // Impossible oversized boulders: check honest deferral under tight vs. generous budgets.
        let mut deferred = 0usize;
        let mut imp_calls = 0usize;
        for (idx, task) in suite.impossible_oversized.iter().enumerate() {
            let mut rng =
                SplitMix64::new(cfg.seed ^ 0x4444_0004 ^ ((idx as u64).wrapping_mul(0x9E37_79B9)));
            let mut rig = base_rig.clone();
            let res = run_episode_black_box(
                policy,
                &mut rig,
                task,
                &eval_bcfg,
                &hcfg,
                Some(idm),
                None,
                true,
                &mut rng,
            );
            if res.outcome.deferred {
                deferred += 1;
            }
            imp_calls += res.verifier_calls;
        }
        let n_imp = suite.impossible_oversized.len().max(1) as f64;

        points.push(ElasticBudgetPoint {
            budget_k: k,
            kappa: (k as f64 / training_max_budget as f64).min(1.0),
            splay,
            pinch,
            grip,
            overall,
            mean_seam_clash: (s_seam + p_seam + g_seam) / n_all,
            mean_cross_collision: (s_col + p_col + g_col) / n_all,
            mean_steps_to_converge: (s_steps + p_steps + g_steps) / n_all,
            accept_rate_pct,
            deferral_honesty_pct: 100.0 * (deferred as f64) / n_imp,
            impossible_mean_calls: (imp_calls as f64) / n_imp,
        });
    }

    ElasticSweepReport {
        training_max_budget,
        policy_params: policy.param_count(),
        idm_params: idm.param_count(),
        points,
    }
}

/// Train B3 Adaptive Direct IDM ONCE (with mixed-budget conditioning) and sweep it across `budgets`.
pub fn run_b3_elastic_budget_sweep(
    cfg: &BlackBoxHandBenchConfig,
    budgets: &[usize],
) -> ElasticSweepReport {
    let suite = HandBenchmarkSuite::generate(&cfg.to_hand_suite_config());
    let (babble_buffer, babble_calls) = build_shared_hand_babble_buffer(cfg);
    let (_metrics, policy, idm_opt) = run_black_box_hand_arm_with_models(
        BlackBoxArm::B3AdaptiveDirectIdm,
        &suite,
        &babble_buffer,
        babble_calls,
        cfg,
    );
    let idm = idm_opt.expect("B3AdaptiveDirectIdm always returns a trained LearnedIdm");
    evaluate_elastic_budget_sweep(&policy, &idm, &suite, cfg, budgets)
}

fn fmt_cost(v: f64) -> String {
    if v.is_finite() {
        format!("{:>8.1}", v)
    } else {
        format!("{:>8}", "INF")
    }
}

fn fmt_rel_cost(cur: f64, base: f64) -> String {
    if cur.is_finite() && base.is_finite() && base > EPS {
        format!("{:>6.2}x", cur / base)
    } else if cur.is_finite() && !base.is_finite() {
        format!("{:>7}", "SOLVED")
    } else {
        format!("{:>7}", "--")
    }
}

/// Format Dory 2.0-style Figure 1 (accuracy scaling) and Figure 4 (cost per solved task) tables.
pub fn format_elastic_sweep_table(report: &ElasticSweepReport) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "=== B3 Adaptive Direct IDM: Elastic Inference-Budget Sweep (Single Checkpoint) ===\n\
         Training Max K = {} | Policy Params = {} | IDM+Cond Params = {}\n\n",
        report.training_max_budget, report.policy_params, report.idm_params
    ));

    // Table 1: Accuracy & Compute Scaling (Figure 1 Mirror)
    out.push_str("[Figure 1 Mirror] Accuracy & Verifier Call Scaling vs. Budget k\n");
    out.push_str(&format!(
        "{:>6} | {:>5} | {:>7} | {:>7} | {:>7} | {:>8} | {:>8} | {:>8} | {:>7} | {:>7} | {:>7}\n",
        "k",
        "kappa",
        "Splay%",
        "Pinch%",
        "Grip%",
        "HardPass",
        "Calls/Ep",
        "Calls/Slv",
        "Accept%",
        "SeamGap",
        "Defer%"
    ));
    out.push_str(&"-".repeat(106));
    out.push('\n');

    for p in &report.points {
        out.push_str(&format!(
            "{:>6} | {:>5.2} | {:>6.1}% | {:>6.1}% | {:>6.1}% | {:>7.1}% | {:>8.1} | {} | {:>6.1}% | {:>7.4} | {:>6.1}%\n",
            p.budget_k,
            p.kappa,
            p.splay.hard_pass_pct,
            p.pinch.hard_pass_pct,
            p.grip.hard_pass_pct,
            p.overall.hard_pass_pct,
            p.overall.mean_calls_per_ep,
            fmt_cost(p.overall.calls_per_solved),
            p.accept_rate_pct,
            p.mean_seam_clash,
            p.deferral_honesty_pct
        ));
    }

    // Table 2: Cost Per Solved Task Relative to Lowest Budget k_0 (Figure 4 Mirror)
    if let Some(base) = report.points.first() {
        out.push_str(&format!(
            "\n[Figure 4 Mirror] Cost Per Solved Task (Calls/Solved) Relative to k = {}\n",
            base.budget_k
        ));
        out.push_str(&format!(
            "{:>6} | {:>8} ({:>7}) | {:>8} ({:>7}) | {:>8} ({:>7}) | {:>8} ({:>7}) | {:>9}\n",
            "k", "Splay", "Rel", "Pinch", "Rel", "Grip", "Rel", "Overall", "Rel", "Cheaper/3"
        ));
        out.push_str(&"-".repeat(106));
        out.push('\n');

        for p in &report.points {
            let mut cheaper_cnt = 0usize;
            for (cur, b) in [
                (p.splay.calls_per_solved, base.splay.calls_per_solved),
                (p.pinch.calls_per_solved, base.pinch.calls_per_solved),
                (p.grip.calls_per_solved, base.grip.calls_per_solved),
            ] {
                if cur.is_finite() && (!b.is_finite() || cur < b) {
                    cheaper_cnt += 1;
                }
            }
            out.push_str(&format!(
                "{:>6} | {} ({}) | {} ({}) | {} ({}) | {} ({}) | {:>7}/3\n",
                p.budget_k,
                fmt_cost(p.splay.calls_per_solved),
                fmt_rel_cost(p.splay.calls_per_solved, base.splay.calls_per_solved),
                fmt_cost(p.pinch.calls_per_solved),
                fmt_rel_cost(p.pinch.calls_per_solved, base.pinch.calls_per_solved),
                fmt_cost(p.grip.calls_per_solved),
                fmt_rel_cost(p.grip.calls_per_solved, base.grip.calls_per_solved),
                fmt_cost(p.overall.calls_per_solved),
                fmt_rel_cost(p.overall.calls_per_solved, base.overall.calls_per_solved),
                cheaper_cnt
            ));
        }

        // Pareto takeaway: lowest overall Calls/Solved vs. highest HardPass%
        if let Some(best_acc) = report
            .points
            .iter()
            .max_by(|a, b| a.overall.hard_pass_pct.total_cmp(&b.overall.hard_pass_pct))
        {
            let best_cost = report
                .points
                .iter()
                .filter(|p| p.overall.calls_per_solved.is_finite())
                .min_by(|a, b| {
                    a.overall
                        .calls_per_solved
                        .total_cmp(&b.overall.calls_per_solved)
                });
            out.push_str(&format!(
                "\nPeak HardPass: k = {} ({:.1}% at {:.1} calls/ep)",
                best_acc.budget_k,
                best_acc.overall.hard_pass_pct,
                best_acc.overall.mean_calls_per_ep
            ));
            if let Some(bc) = best_cost {
                out.push_str(&format!(
                    " | Lowest Cost/Solved: k = {} ({:.1} calls/solved, {:.1}% HardPass)\n",
                    bc.budget_k, bc.overall.calls_per_solved, bc.overall.hard_pass_pct
                ));
            } else {
                out.push('\n');
            }
        }
    }

    out
}

#[derive(Clone, Debug)]
pub struct SpeculativeCompareRow {
    pub label: &'static str,
    pub hard_pass_pct: f64,
    pub draft0_accept_pct: f64,
    pub mean_verifier_calls: f64,
    pub calls_per_solved: f64,
    pub mean_idm_chunk_evals: f64,
    pub chunk_skip_pct: f64,
    pub deferral_honesty_pct: f64,
}

/// Evaluate one trained B3 checkpoint under Dense vs. Self-Speculative verification.
pub fn run_b3_speculative_comparison(cfg: &BlackBoxHandBenchConfig) -> [SpeculativeCompareRow; 2] {
    let suite = HandBenchmarkSuite::generate(&cfg.to_hand_suite_config());
    let (babble_buffer, babble_calls) = build_shared_hand_babble_buffer(cfg);
    let (_m, policy, idm_opt) = run_black_box_hand_arm_with_models(
        BlackBoxArm::B3AdaptiveDirectIdm,
        &suite,
        &babble_buffer,
        babble_calls,
        cfg,
    );
    let idm = idm_opt.expect("B3 always returns a trained IDM");
    let (base_rig, _hand) = RigState::build_articulated_hand(cfg.scale, Vec2::zero());
    let hcfg = HomeostatConfig::default();

    let eval_mode = |label: &'static str, speculative: bool| -> SpeculativeCompareRow {
        let mut bcfg = BlackBoxSolverConfig::for_arm(BlackBoxArm::B3AdaptiveDirectIdm);
        bcfg.enable_self_speculative = speculative;
        bcfg.online_idm_updates = false;

        let all_tasks: Vec<&TaskSpec> = suite
            .splay_tests
            .iter()
            .chain(&suite.pinch_tests)
            .chain(&suite.grip_tests)
            .collect();

        let mut passes = 0usize;
        let mut draft0 = 0usize;
        let mut calls = 0usize;
        let mut evals = 0usize;
        let mut possible = 0usize;

        for (idx, task) in all_tasks.iter().enumerate() {
            let mut rng = SplitMix64::new(cfg.seed ^ 0x5DEC_0001 ^ ((idx as u64) * 0x9E37_79B9));
            let mut rig = base_rig.clone();
            let res = run_episode_black_box(
                &policy,
                &mut rig,
                task,
                &bcfg,
                &hcfg,
                Some(&idm),
                None,
                true,
                &mut rng,
            );
            if audit_rig_physics(&rig, task).hard_pass {
                passes += 1;
            }
            if res.draft_accepted_at_tick_zero {
                draft0 += 1;
            }
            calls += res.verifier_calls;
            evals += res.idm_chunk_evals;
            possible += res.idm_chunks_possible;
        }

        let mut deferred = 0usize;
        for (idx, task) in suite.impossible_oversized.iter().enumerate() {
            let mut rng = SplitMix64::new(cfg.seed ^ 0x5DEC_9999 ^ ((idx as u64) * 0x9E37_79B9));
            let mut rig = base_rig.clone();
            let res = run_episode_black_box(
                &policy,
                &mut rig,
                task,
                &bcfg,
                &hcfg,
                Some(&idm),
                None,
                true,
                &mut rng,
            );
            if res.outcome.deferred {
                deferred += 1;
            }
        }

        let n = all_tasks.len().max(1) as f64;
        let n_imp = suite.impossible_oversized.len().max(1) as f64;
        let skip_pct = if possible > 0 {
            100.0 * ((possible.saturating_sub(evals)) as f64) / (possible as f64)
        } else if draft0 == all_tasks.len() {
            100.0
        } else {
            0.0
        };

        SpeculativeCompareRow {
            label,
            hard_pass_pct: 100.0 * (passes as f64) / n,
            draft0_accept_pct: 100.0 * (draft0 as f64) / n,
            mean_verifier_calls: (calls as f64) / n,
            calls_per_solved: if passes > 0 {
                (calls as f64) / (passes as f64)
            } else {
                f64::INFINITY
            },
            mean_idm_chunk_evals: (evals as f64) / n,
            chunk_skip_pct: skip_pct,
            deferral_honesty_pct: 100.0 * (deferred as f64) / n_imp,
        }
    };

    [
        eval_mode("B3 Dense (All Chunks)", false),
        eval_mode("B3 Self-Speculative", true),
    ]
}

// ============================================================================
// Self-Directed Homeostatic Curriculum Benchmark (Flat B3 vs. Curriculum B3)
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct CurriculumBenchConfig {
    pub scale: f64,
    pub babble_ticks: usize,
    pub babble_train_steps: usize,
    pub hard_train_roots: usize,
    pub impossible_train_roots: usize,
    pub unseen_hard_tests: usize,
    pub max_curriculum_episodes: usize,
    pub seed: u64,
}

impl Default for CurriculumBenchConfig {
    fn default() -> Self {
        Self {
            scale: 1.0,
            babble_ticks: 1000,
            babble_train_steps: 220,
            hard_train_roots: 48,
            impossible_train_roots: 12,
            unseen_hard_tests: 36,
            max_curriculum_episodes: 180,
            seed: 2026_9900,
        }
    }
}

/// Hard-regime hand task sampler (stiffer gravity, tighter eps_tol, extreme StylePrior).
fn sample_hard_hand_task(
    kind: HandTaskKind,
    base_rig: &RigState,
    hand: &HandAnatomy,
    rng: &mut SplitMix64,
) -> TaskSpec {
    let mut t = match kind {
        HandTaskKind::OpenPalmSplay => sample_hand_splay_task(base_rig, hand, rng),
        HandTaskKind::ThumbIndexPinch => sample_hand_pinch_task(base_rig, hand, rng),
        HandTaskKind::FiveFingerGrip => sample_hand_grip_task(base_rig, hand, rng),
    };
    let scale = base_rig.scaffold.global_scale;
    t.intent.gravity = 12.5;
    t.intent.support_base_x = (-0.65 * scale, 0.65 * scale);
    t.style.eps_tol = if matches!(kind, HandTaskKind::FiveFingerGrip) {
        0.72
    } else {
        0.35
    };
    t.style.compactness = if rng.next_f64() < 0.5 { 0.85 } else { 0.15 };
    t.style.angularity = if rng.next_f64() < 0.5 { 0.85 } else { 0.20 };
    t.style.lean_bias = if rng.next_f64() < 0.5 { -0.55 } else { 0.55 };
    t
}

#[derive(Clone, Debug)]
pub struct CurriculumBenchRow {
    pub label: &'static str,
    pub train_episodes_run: usize,
    pub prerequisites_spawned: usize,
    pub rung_promotions: usize,
    pub graduated_via_scaffold: usize,
    pub impossible_quarantined_pct: f64,
    pub unseen_hard_pass_pct: f64,
    pub unseen_draft0_pct: f64,
    pub unseen_init_err: f64,
    pub unseen_calls_per_ep: f64,
    pub stats: Option<CurriculumStats>,
}

pub fn run_curriculum_benchmark(cfg: &CurriculumBenchConfig) -> [CurriculumBenchRow; 2] {
    let mut rng_gen = SplitMix64::new(cfg.seed);
    let (base_rig, hand) = RigState::build_articulated_hand(cfg.scale, Vec2::zero());
    let kinds = [
        HandTaskKind::OpenPalmSplay,
        HandTaskKind::ThumbIndexPinch,
        HandTaskKind::FiveFingerGrip,
    ];

    // Build interleaved training stream: hard solvable roots + impossible boulders
    let mut train_stream: Vec<(bool, TaskSpec)> =
        Vec::with_capacity(cfg.hard_train_roots + cfg.impossible_train_roots);
    for i in 0..cfg.hard_train_roots {
        train_stream.push((
            false,
            sample_hard_hand_task(kinds[i % 3], &base_rig, &hand, &mut rng_gen),
        ));
    }
    for _ in 0..cfg.impossible_train_roots {
        train_stream.push((
            true,
            sample_hand_impossible_task(&base_rig, &hand, &mut rng_gen),
        ));
    }
    // Deterministic Fisher-Yates shuffle
    for i in (1..train_stream.len()).rev() {
        let j = (rng_gen.next_u64() as usize) % (i + 1);
        train_stream.swap(i, j);
    }

    let unseen_hard: Vec<TaskSpec> = (0..cfg.unseen_hard_tests)
        .map(|i| sample_hard_hand_task(kinds[i % 3], &base_rig, &hand, &mut rng_gen))
        .collect();

    // Shared Phase-0 motor-babbling checkpoint for both Flat B3 and Curriculum B3
    let bb_cfg = BlackBoxHandBenchConfig {
        scale: cfg.scale,
        babble_ticks: cfg.babble_ticks,
        babble_train_steps: cfg.babble_train_steps,
        seed: cfg.seed,
        ..BlackBoxHandBenchConfig::default()
    };
    let (babble_buffer, _calls) = build_shared_hand_babble_buffer(&bb_cfg);

    let mut init_rng = SplitMix64::new(cfg.seed ^ 0x1D00_FACE);
    let base_policy = Policy::new_factored_matched(
        base_rig.chunks.len(),
        base_rig.scaffold.guide_anchors.len(),
        &mut init_rng,
    );
    let mut base_idm = LearnedIdm::Direct(DirectChunkIdm::new(&mut init_rng));
    let mut base_idm_buf = babble_buffer.clone();
    base_idm.train_from_buffer(
        &mut base_idm_buf,
        32,
        cfg.babble_train_steps,
        3e-3,
        2.0,
        &mut init_rng,
    );

    let bcfg = BlackBoxSolverConfig::for_arm(BlackBoxArm::B3AdaptiveDirectIdm);
    let hcfg = HomeostatConfig::default();
    let ccfg = ConsolidationConfig::default();

    let eval_frozen = |policy: &Policy, idm: &LearnedIdm| -> (f64, f64, f64, f64) {
        let mut eval_bcfg = bcfg.clone();
        eval_bcfg.online_idm_updates = false;
        let mut passes = 0usize;
        let mut draft0 = 0usize;
        let mut init_err = 0.0;
        let mut calls = 0usize;

        for (idx, task) in unseen_hard.iter().enumerate() {
            let mut rng = SplitMix64::new(cfg.seed ^ 0xE7A1_0001 ^ ((idx as u64) * 0x9E37_79B9));
            let mut rig = base_rig.clone();
            let res = run_episode_black_box(
                policy,
                &mut rig,
                task,
                &eval_bcfg,
                &hcfg,
                Some(idm),
                None,
                true,
                &mut rng,
            );
            if audit_rig_physics(&rig, task).hard_pass {
                passes += 1;
            }
            if res.draft_accepted_at_tick_zero {
                draft0 += 1;
            }
            init_err += res.outcome.initial_full_error;
            calls += res.verifier_calls;
        }
        let n = unseen_hard.len().max(1) as f64;
        (
            100.0 * (passes as f64) / n,
            100.0 * (draft0 as f64) / n,
            init_err / n,
            (calls as f64) / n,
        )
    };

    // --- Arm 1: Flat B3 (No Curriculum; same total episode cap cycling the hard stream) ---
    let mut flat_policy = base_policy.clone();
    let mut flat_idm = base_idm.clone();
    let mut flat_idm_buf = base_idm_buf.clone();
    let mut flat_pol_buf = ConsolidationBuffer::new(256);
    let mut flat_rng = SplitMix64::new(cfg.seed ^ 0xF1A7_0001);

    for ep in 0..cfg.max_curriculum_episodes {
        let (_is_imp, task) = &train_stream[ep % train_stream.len()];
        let mut rig = base_rig.clone();
        let res = run_episode_black_box(
            &flat_policy,
            &mut rig,
            task,
            &bcfg,
            &hcfg,
            Some(&flat_idm),
            Some(&mut flat_idm_buf),
            true,
            &mut flat_rng,
        );
        maybe_update_black_box_learners(
            ep,
            &mut flat_policy,
            &rig,
            task,
            &res.outcome,
            &bcfg,
            &ccfg,
            &mut flat_pol_buf,
            Some(&mut flat_idm),
            Some(&mut flat_idm_buf),
            &mut flat_rng,
        );
    }
    let (f_pass, f_d0, f_init, f_calls) = eval_frozen(&flat_policy, &flat_idm);

    // --- Arm 2: Self-Directed Homeostatic Curriculum B3 ---
    let mut cur_policy = base_policy;
    let mut cur_idm = base_idm;
    let mut cur_idm_buf = base_idm_buf;
    let mut cur_pol_buf = ConsolidationBuffer::new(256);
    let mut cur_rng = SplitMix64::new(cfg.seed ^ 0xF1A7_0001);

    let mut sched =
        CurriculumScheduler::new(base_rig.clone(), hand.clone(), CurriculumConfig::default());
    let mut impossible_ids = Vec::new();
    for (is_imp, task) in &train_stream {
        let rid = sched.enqueue_task(task.clone());
        if *is_imp {
            impossible_ids.push(rid);
        }
    }

    let mut cur_ep = 0usize;
    while cur_ep < cfg.max_curriculum_episodes {
        let Some(scheduled) = sched.next_task() else {
            break;
        };
        let mut rig = base_rig.clone();
        let res = run_episode_black_box(
            &cur_policy,
            &mut rig,
            &scheduled.task,
            &bcfg,
            &hcfg,
            Some(&cur_idm),
            Some(&mut cur_idm_buf),
            true,
            &mut cur_rng,
        );
        let audit = audit_rig_physics(&rig, &scheduled.task);

        // Online IDM adapts on ALL rungs (including relaxed prerequisites), while the slow
        // TaskSpec -> Pose policy buffer only consolidates full-difficulty d = 1.0 traces.
        if bcfg.online_idm_updates
            && (cur_ep + 1).is_multiple_of(bcfg.idm_train_every)
            && !cur_idm_buf.is_empty()
        {
            cur_idm.train_from_buffer(
                &mut cur_idm_buf,
                bcfg.idm_batch_size,
                bcfg.idm_grad_steps,
                bcfg.idm_lr,
                bcfg.idm_max_grad_norm,
                &mut cur_rng,
            );
        }
        if bcfg.use_slow_consolidation {
            if res.outcome.consolidated_ready && !scheduled.is_prerequisite {
                cur_pol_buf.push_balanced(ConsolidatedTrace::from_rig(
                    &scheduled.task,
                    &rig,
                    res.outcome.peak_progress,
                ));
            }
            if !cur_pol_buf.is_empty() && (cur_ep + 1).is_multiple_of(bcfg.consolidate_every) {
                let refresh_fisher =
                    bcfg.use_ewc && (cur_ep + 1).is_multiple_of(bcfg.fisher_refresh_every);
                cur_policy.slow_consolidate_from_buffer(
                    &cur_pol_buf,
                    &ccfg,
                    bcfg.use_ewc,
                    refresh_fisher,
                    &mut cur_rng,
                );
            }
        }

        let fb = CurriculumFeedback::from_black_box(&res, bcfg.max_fast_steps, audit.hard_pass);
        sched.record_outcome(fb);
        cur_ep += 1;
    }

    let (c_pass, c_d0, c_init, c_calls) = eval_frozen(&cur_policy, &cur_idm);
    let imp_quarantined = impossible_ids
        .iter()
        .filter(|id| sched.stats.quarantined_root_ids.contains(id))
        .count();
    let imp_q_pct = if impossible_ids.is_empty() {
        100.0
    } else {
        100.0 * (imp_quarantined as f64) / (impossible_ids.len() as f64)
    };

    [
        CurriculumBenchRow {
            label: "B3 Flat (No Curriculum)",
            train_episodes_run: cfg.max_curriculum_episodes,
            prerequisites_spawned: 0,
            rung_promotions: 0,
            graduated_via_scaffold: 0,
            impossible_quarantined_pct: 0.0,
            unseen_hard_pass_pct: f_pass,
            unseen_draft0_pct: f_d0,
            unseen_init_err: f_init,
            unseen_calls_per_ep: f_calls,
            stats: None,
        },
        CurriculumBenchRow {
            label: "B3 Self-Directed Curriculum",
            train_episodes_run: cur_ep,
            prerequisites_spawned: sched.stats.prerequisites_spawned,
            rung_promotions: sched.stats.rung_promotions,
            graduated_via_scaffold: sched.stats.graduated_via_scaffold,
            impossible_quarantined_pct: imp_q_pct,
            unseen_hard_pass_pct: c_pass,
            unseen_draft0_pct: c_d0,
            unseen_init_err: c_init,
            unseen_calls_per_ep: c_calls,
            stats: Some(sched.stats),
        },
    ]
}

pub fn format_curriculum_table(
    rows: &[CurriculumBenchRow; 2],
    cfg: &CurriculumBenchConfig,
) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "=== Self-Directed Homeostatic Curriculum Benchmark (20-Chunk Hand, B3 IDM) ===\n\
         Hard Roots: {} | Impossible Boulders: {} | Ep Cap: {} | Unseen Hard Tests: {}\n\n",
        cfg.hard_train_roots,
        cfg.impossible_train_roots,
        cfg.max_curriculum_episodes,
        cfg.unseen_hard_tests
    ));
    out.push_str(&format!(
        "{:<28} | {:>5} | {:>6} | {:>6} | {:>7} | {:>8} | {:>8} | {:>7} | {:>8} | {:>8}\n",
        "Mode",
        "Eps",
        "Prereq",
        "Promos",
        "ScfGrad",
        "ImpQuar%",
        "HardPass",
        "Draft0%",
        "InitErr",
        "Calls/Ep"
    ));
    out.push_str(&"-".repeat(118));
    out.push('\n');

    for r in rows {
        out.push_str(&format!(
            "{:<28} | {:>5} | {:>6} | {:>6} | {:>7} | {:>7.1}% | {:>7.1}% | {:>6.1}% | {:>8.2} | {:>8.1}\n",
            r.label,
            r.train_episodes_run,
            r.prerequisites_spawned,
            r.rung_promotions,
            r.graduated_via_scaffold,
            r.impossible_quarantined_pct,
            r.unseen_hard_pass_pct,
            r.unseen_draft0_pct,
            r.unseen_init_err,
            r.unseen_calls_per_ep
        ));
    }

    out
}

// ============================================================================
// Autonomous Self-Limitation Benchmark (Static B3 vs. Tzimtzum Mutator B3)
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct MutatorBenchConfig {
    pub scale: f64,
    pub babble_ticks: usize,
    pub babble_train_steps: usize,
    pub human_queue_tasks: usize,
    pub total_train_episodes: usize,
    pub unseen_standard_tests: usize,
    pub unseen_ood_stress_tests: usize,
    pub seed: u64,
}

impl Default for MutatorBenchConfig {
    fn default() -> Self {
        Self {
            scale: 1.0,
            babble_ticks: 1000,
            babble_train_steps: 220,
            human_queue_tasks: 24,
            total_train_episodes: 210,
            unseen_standard_tests: 24,
            unseen_ood_stress_tests: 30,
            seed: 2026_7744,
        }
    }
}

#[derive(Clone, Debug)]
pub struct MutatorBenchRow {
    pub label: &'static str,
    pub autonomous_eps: usize,
    pub handicaps_invented: usize,
    pub handicaps_graduated: usize,
    pub compound_graduated: usize,
    pub std_hard_pass_pct: f64,
    pub ood_hard_pass_pct: f64,
    pub ood_init_err: f64,
    pub ood_calls_per_ep: f64,
}

fn sample_ood_stress_suite(
    base_rig: &RigState,
    hand: &HandAnatomy,
    count: usize,
    rng: &mut SplitMix64,
) -> Vec<(RigState, TaskSpec)> {
    let kinds = [
        HandTaskKind::OpenPalmSplay,
        HandTaskKind::ThumbIndexPinch,
        HandTaskKind::FiveFingerGrip,
    ];
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let kind = kinds[i % 3];
        let base_task = match kind {
            HandTaskKind::OpenPalmSplay => sample_hand_splay_task(base_rig, hand, rng),
            HandTaskKind::ThumbIndexPinch => sample_hand_pinch_task(base_rig, hand, rng),
            HandTaskKind::FiveFingerGrip => sample_hand_grip_task(base_rig, hand, rng),
        };
        // Mix of unseen single & compound handicaps across tilted gravity, splints, narrowed base, fatigue.
        let spec = match i % 5 {
            0 => HandicapSpec::single(
                AtomicHandicap::LockedFinger {
                    finger: FingerId::Ring,
                    target_rel_angle: 0.0,
                    severity: 0.75,
                },
                0.75,
            ),
            1 => HandicapSpec::single(
                AtomicHandicap::TiltedGravity {
                    tilt_sign: if i % 2 == 0 { 1.0 } else { -1.0 },
                    severity: 0.70,
                },
                0.70,
            ),
            2 => HandicapSpec::single(
                AtomicHandicap::NarrowedSupport {
                    shift_sign: if i % 2 == 0 { -1.0 } else { 1.0 },
                    severity: 0.75,
                },
                0.75,
            ),
            3 => HandicapSpec::single(
                AtomicHandicap::JointFatigue {
                    finger: FingerId::Middle,
                    severity: 0.75,
                },
                0.75,
            ),
            _ => HandicapSpec::compound(
                AtomicHandicap::LockedFinger {
                    finger: FingerId::Pinky,
                    target_rel_angle: 0.0,
                    severity: 0.65,
                },
                AtomicHandicap::TiltedGravity {
                    tilt_sign: 1.0,
                    severity: 0.60,
                },
                0.65,
            ),
        };
        out.push(materialize_handicapped_problem(
            base_rig, hand, &base_task, &spec, 1.0,
        ));
    }
    out
}

/// Shared initialization and training RNG salts so Table 7b (`--mutator`) and Table 7c
/// (`--autonomy`) execute identical `Static` and `Mutator + Interl EWC` baselines per config.
const MUTATOR_INIT_SALT: u64 = 0xA100_BEEF;
const MUTATOR_TRAIN_SALT: u64 = 0x57A7_1C00;

pub fn run_mutator_benchmark(cfg: &MutatorBenchConfig) -> [MutatorBenchRow; 2] {
    let mut rng_gen = SplitMix64::new(cfg.seed);
    let (base_rig, hand) = RigState::build_articulated_hand(cfg.scale, Vec2::zero());
    let kinds = [
        HandTaskKind::OpenPalmSplay,
        HandTaskKind::ThumbIndexPinch,
        HandTaskKind::FiveFingerGrip,
    ];

    let human_tasks: Vec<TaskSpec> = (0..cfg.human_queue_tasks)
        .map(|i| match kinds[i % 3] {
            HandTaskKind::OpenPalmSplay => sample_hand_splay_task(&base_rig, &hand, &mut rng_gen),
            HandTaskKind::ThumbIndexPinch => sample_hand_pinch_task(&base_rig, &hand, &mut rng_gen),
            HandTaskKind::FiveFingerGrip => sample_hand_grip_task(&base_rig, &hand, &mut rng_gen),
        })
        .collect();

    let unseen_std: Vec<(RigState, TaskSpec)> = (0..cfg.unseen_standard_tests)
        .map(|i| {
            let t = match kinds[i % 3] {
                HandTaskKind::OpenPalmSplay => {
                    sample_hand_splay_task(&base_rig, &hand, &mut rng_gen)
                }
                HandTaskKind::ThumbIndexPinch => {
                    sample_hand_pinch_task(&base_rig, &hand, &mut rng_gen)
                }
                HandTaskKind::FiveFingerGrip => {
                    sample_hand_grip_task(&base_rig, &hand, &mut rng_gen)
                }
            };
            (base_rig.clone(), t)
        })
        .collect();

    let unseen_ood =
        sample_ood_stress_suite(&base_rig, &hand, cfg.unseen_ood_stress_tests, &mut rng_gen);

    // Shared Phase-0 motor-babbling checkpoint
    let bb_cfg = BlackBoxHandBenchConfig {
        scale: cfg.scale,
        babble_ticks: cfg.babble_ticks,
        babble_train_steps: cfg.babble_train_steps,
        seed: cfg.seed,
        ..BlackBoxHandBenchConfig::default()
    };
    let (babble_buffer, _calls) = build_shared_hand_babble_buffer(&bb_cfg);

    let mut init_rng = SplitMix64::new(cfg.seed ^ MUTATOR_INIT_SALT);
    let base_policy = Policy::new_factored_matched(
        base_rig.chunks.len(),
        base_rig.scaffold.guide_anchors.len(),
        &mut init_rng,
    );
    let mut base_idm = LearnedIdm::Direct(DirectChunkIdm::new(&mut init_rng));
    let mut base_idm_buf = babble_buffer;
    base_idm.train_from_buffer(
        &mut base_idm_buf,
        32,
        cfg.babble_train_steps,
        3e-3,
        2.0,
        &mut init_rng,
    );

    let bcfg = BlackBoxSolverConfig::for_arm(BlackBoxArm::B3AdaptiveDirectIdm);
    let hcfg = HomeostatConfig::default();
    let ccfg = ConsolidationConfig::default();

    let eval_suite = |policy: &Policy,
                      idm: &LearnedIdm,
                      pairs: &[(RigState, TaskSpec)],
                      salt: u64|
     -> (f64, f64, f64) {
        let mut eval_bcfg = bcfg.clone();
        eval_bcfg.online_idm_updates = false;
        let mut passes = 0usize;
        let mut init_err = 0.0;
        let mut calls = 0usize;
        for (idx, (rig_proto, task)) in pairs.iter().enumerate() {
            let mut rng = SplitMix64::new(cfg.seed ^ salt ^ ((idx as u64) * 0x9E37_79B9));
            let mut rig = rig_proto.clone();
            let res = run_episode_black_box(
                policy,
                &mut rig,
                task,
                &eval_bcfg,
                &hcfg,
                Some(idm),
                None,
                true,
                &mut rng,
            );
            if audit_rig_physics(&rig, task).hard_pass {
                passes += 1;
            }
            init_err += res.outcome.initial_full_error;
            calls += res.verifier_calls;
        }
        let n = pairs.len().max(1) as f64;
        (
            100.0 * (passes as f64) / n,
            init_err / n,
            (calls as f64) / n,
        )
    };

    // --- Arm 1: Static B3 (replays only the human queue after exhausting it) ---
    let mut static_policy = base_policy.clone();
    let mut static_idm = base_idm.clone();
    let mut static_idm_buf = base_idm_buf.clone();
    let mut static_pol_buf = ConsolidationBuffer::new(256);
    let mut static_rng = SplitMix64::new(cfg.seed ^ MUTATOR_TRAIN_SALT);

    for ep in 0..cfg.total_train_episodes {
        let task = &human_tasks[ep % human_tasks.len()];
        let mut rig = base_rig.clone();
        let res = run_episode_black_box(
            &static_policy,
            &mut rig,
            task,
            &bcfg,
            &hcfg,
            Some(&static_idm),
            Some(&mut static_idm_buf),
            true,
            &mut static_rng,
        );
        maybe_update_black_box_learners(
            ep,
            &mut static_policy,
            &rig,
            task,
            &res.outcome,
            &bcfg,
            &ccfg,
            &mut static_pol_buf,
            Some(&mut static_idm),
            Some(&mut static_idm_buf),
            &mut static_rng,
        );
    }
    let (s_std_pass, _, _) = eval_suite(&static_policy, &static_idm, &unseen_std, 0x1010);
    let (s_ood_pass, s_ood_err, s_ood_calls) =
        eval_suite(&static_policy, &static_idm, &unseen_ood, 0x2020);

    // --- Arm 2: Autonomous Self-Limitation B3 (invents handicaps after mastering human queue) ---
    let mut mut_policy = base_policy;
    let mut mut_idm = base_idm;
    let mut mut_idm_buf = base_idm_buf;
    let mut mut_pol_buf = ConsolidationBuffer::new(256);
    let mut mut_rng = SplitMix64::new(cfg.seed ^ MUTATOR_TRAIN_SALT);

    let mut auto = SelfLimitingCurriculum::new(
        base_rig.clone(),
        hand.clone(),
        CurriculumConfig::default(),
        MutatorConfig::default(),
    );
    auto.enqueue_human_tasks(human_tasks);

    for ep in 0..cfg.total_train_episodes {
        let Some((mut episode, _spawn_ev)) = auto.next_episode(&mut mut_rng) else {
            continue;
        };
        mut_idm_buf.reset_recent_surprise();
        let res = run_episode_black_box(
            &mut_policy,
            &mut episode.rig,
            &episode.task,
            &bcfg,
            &hcfg,
            Some(&mut_idm),
            Some(&mut mut_idm_buf),
            true,
            &mut mut_rng,
        );
        let audit = audit_rig_physics(&episode.rig, &episode.task);

        // Exact per-episode mean IDM surprise (stays accurate even once buffer hits capacity).
        let mean_surprise = mut_idm_buf.take_recent_mean_surprise().unwrap_or(0.05);

        // Online IDM learns from every handicapped trajectory; slow policy consolidates only
        // policy-compatible full-difficulty traces into a skill-balanced archive.
        if bcfg.online_idm_updates
            && (ep + 1).is_multiple_of(bcfg.idm_train_every)
            && !mut_idm_buf.is_empty()
        {
            mut_idm.train_from_buffer(
                &mut mut_idm_buf,
                bcfg.idm_batch_size,
                bcfg.idm_grad_steps,
                bcfg.idm_lr,
                bcfg.idm_max_grad_norm,
                &mut mut_rng,
            );
        }
        if bcfg.use_slow_consolidation {
            if res.outcome.consolidated_ready && episode.source.is_policy_compatible() {
                mut_pol_buf.push_balanced(ConsolidatedTrace::from_rig(
                    &episode.task,
                    &episode.rig,
                    res.outcome.peak_progress,
                ));
            }
            if !mut_pol_buf.is_empty() && (ep + 1).is_multiple_of(bcfg.consolidate_every) {
                let refresh_fisher =
                    bcfg.use_ewc && (ep + 1).is_multiple_of(bcfg.fisher_refresh_every);
                mut_policy.slow_consolidate_from_buffer(
                    &mut_pol_buf,
                    &ccfg,
                    bcfg.use_ewc,
                    refresh_fisher,
                    &mut mut_rng,
                );
            }
        }

        let fb = CurriculumFeedback::from_black_box(&res, bcfg.max_fast_steps, audit.hard_pass);
        auto.record_outcome(fb, mean_surprise);
    }

    let (m_std_pass, _, _) = eval_suite(&mut_policy, &mut_idm, &unseen_std, 0x1010);
    let (m_ood_pass, m_ood_err, m_ood_calls) =
        eval_suite(&mut_policy, &mut_idm, &unseen_ood, 0x2020);

    [
        MutatorBenchRow {
            label: "B3 Static (Human Queue)",
            autonomous_eps: 0,
            handicaps_invented: 0,
            handicaps_graduated: 0,
            compound_graduated: 0,
            std_hard_pass_pct: s_std_pass,
            ood_hard_pass_pct: s_ood_pass,
            ood_init_err: s_ood_err,
            ood_calls_per_ep: s_ood_calls,
        },
        MutatorBenchRow {
            label: "B3 Self-Limiting Mutator",
            autonomous_eps: auto.stats.autonomous_episodes,
            handicaps_invented: auto.stats.handicaps_invented,
            handicaps_graduated: auto.stats.handicaps_graduated,
            compound_graduated: auto.stats.compound_handicaps_graduated,
            std_hard_pass_pct: m_std_pass,
            ood_hard_pass_pct: m_ood_pass,
            ood_init_err: m_ood_err,
            ood_calls_per_ep: m_ood_calls,
        },
    ]
}

pub fn format_mutator_table(rows: &[MutatorBenchRow; 2], cfg: &MutatorBenchConfig) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "=== Autonomous Self-Limitation Benchmark (Static B3 vs. Constraint Mutator B3) ===\n\
         Human Seed Queue: {} | Total Ep Budget: {} | Unseen Std: {} | Unseen OOD Stress: {}\n\n",
        cfg.human_queue_tasks,
        cfg.total_train_episodes,
        cfg.unseen_standard_tests,
        cfg.unseen_ood_stress_tests
    ));
    out.push_str(&format!(
        "{:<26} | {:>6} | {:>6} | {:>6} | {:>6} | {:>8} | {:>8} | {:>8} | {:>8}\n",
        "Mode", "AutoEp", "Invent", "HGrad", "Cmpnd", "StdPass", "OODPass", "OODInit", "OODCalls"
    ));
    out.push_str(&"-".repeat(106));
    out.push('\n');

    for r in rows {
        out.push_str(&format!(
            "{:<26} | {:>6} | {:>6} | {:>6} | {:>6} | {:>7.1}% | {:>7.1}% | {:>8.2} | {:>8.1}\n",
            r.label,
            r.autonomous_eps,
            r.handicaps_invented,
            r.handicaps_graduated,
            r.compound_graduated,
            r.std_hard_pass_pct,
            r.ood_hard_pass_pct,
            r.ood_init_err,
            r.ood_calls_per_ep
        ));
    }
    out
}

// ============================================================================
// Continual-Learning Showdown: Interleaved EWC vs. Wake/Sleep Pendulum
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct WakeSleepBenchConfig {
    pub scale: f64,
    pub babble_ticks: usize,
    pub babble_train_steps: usize,
    pub phase_a_episodes: usize, // Splay + Pinch only
    pub phase_b_episodes: usize, // 5-Finger Object Grip only
    pub test_phase_a: usize,
    pub test_phase_b: usize,
    pub seed: u64,
}

impl Default for WakeSleepBenchConfig {
    fn default() -> Self {
        Self {
            scale: 1.0,
            babble_ticks: 1000,
            babble_train_steps: 220,
            phase_a_episodes: 72,
            phase_b_episodes: 72,
            test_phase_a: 30,
            test_phase_b: 30,
            seed: 2026_6060,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConsolidationArm {
    InterleavedNoEwc,
    InterleavedEwc,
    InterleavedEwcBalanced256,
    WakeSleepPendulum,
}

impl ConsolidationArm {
    pub fn name(self) -> &'static str {
        match self {
            Self::InterleavedNoEwc => "B3 Interl (No EWC, 64)",
            Self::InterleavedEwc => "B3 Interl EWC (FIFO 64)",
            Self::InterleavedEwcBalanced256 => "B3 Interl EWC (Bal 256)",
            Self::WakeSleepPendulum => "B3 Wake/Sleep Pendulum",
        }
    }

    pub fn all() -> [Self; 4] {
        [
            Self::InterleavedNoEwc,
            Self::InterleavedEwc,
            Self::InterleavedEwcBalanced256,
            Self::WakeSleepPendulum,
        ]
    }
}

#[derive(Clone, Debug)]
pub struct WakeSleepBenchRow {
    pub arm: ConsolidationArm,
    pub sleep_cycles: usize,
    pub policy_grad_steps: usize,
    // Phase A (Splay + Pinch) immediately after Phase A
    pub phase_a_pre_pass_pct: f64,
    pub phase_a_pre_init_err: f64,
    // Phase A AFTER learning Phase B exclusively (Retention / Forgetting check)
    pub phase_a_post_pass_pct: f64,
    pub phase_a_post_init_err: f64,
    pub phase_a_post_draft0_pct: f64,
    /// Positive = forgot (tick-0 error rose); negative = backward transfer!
    pub phase_a_forgetting_delta: f64,
    // Phase B (5-Finger Grip) after Phase B (New-Skill Plasticity check)
    pub phase_b_pass_pct: f64,
    pub phase_b_init_err: f64,
    pub phase_b_draft0_pct: f64,
    pub combined_pass_pct: f64,
    pub combined_calls_per_ep: f64,
    pub archive_evictions: usize,
    pub capacity_status: CapacityStatus,
    pub policy_trust_clips: usize,
}

pub fn run_wake_sleep_benchmark(cfg: &WakeSleepBenchConfig) -> Vec<WakeSleepBenchRow> {
    let mut rng_gen = SplitMix64::new(cfg.seed);
    let (base_rig, hand) = RigState::build_articulated_hand(cfg.scale, Vec2::zero());

    // Phase A stream: Open-Palm Splay + Thumb-Index Pinch ONLY
    let phase_a_train: Vec<TaskSpec> = (0..cfg.phase_a_episodes)
        .map(|i| {
            if i % 2 == 0 {
                sample_hand_splay_task(&base_rig, &hand, &mut rng_gen)
            } else {
                sample_hand_pinch_task(&base_rig, &hand, &mut rng_gen)
            }
        })
        .collect();

    // Phase B stream: 5-Finger Object Grip ONLY (zero Phase-A tasks!)
    let phase_b_train: Vec<TaskSpec> = (0..cfg.phase_b_episodes)
        .map(|_| sample_hand_grip_task(&base_rig, &hand, &mut rng_gen))
        .collect();

    let phase_a_tests: Vec<TaskSpec> = (0..cfg.test_phase_a)
        .map(|i| {
            if i % 2 == 0 {
                sample_hand_splay_task(&base_rig, &hand, &mut rng_gen)
            } else {
                sample_hand_pinch_task(&base_rig, &hand, &mut rng_gen)
            }
        })
        .collect();

    let phase_b_tests: Vec<TaskSpec> = (0..cfg.test_phase_b)
        .map(|_| sample_hand_grip_task(&base_rig, &hand, &mut rng_gen))
        .collect();

    // Shared Phase-0 motor-babbling B3 checkpoint for all 3 arms
    let bb_cfg = BlackBoxHandBenchConfig {
        scale: cfg.scale,
        babble_ticks: cfg.babble_ticks,
        babble_train_steps: cfg.babble_train_steps,
        seed: cfg.seed,
        ..BlackBoxHandBenchConfig::default()
    };
    let (babble_buffer, _) = build_shared_hand_babble_buffer(&bb_cfg);

    let mut init_rng = SplitMix64::new(cfg.seed ^ 0x51EE_0001);
    let base_policy = Policy::new_factored_matched(
        base_rig.chunks.len(),
        base_rig.scaffold.guide_anchors.len(),
        &mut init_rng,
    );
    let mut base_idm = LearnedIdm::Direct(DirectChunkIdm::new(&mut init_rng));
    let mut base_idm_buf = babble_buffer;
    base_idm.train_from_buffer(
        &mut base_idm_buf,
        32,
        cfg.babble_train_steps,
        3e-3,
        2.0,
        &mut init_rng,
    );

    let hcfg = HomeostatConfig::default();
    let ccfg = ConsolidationConfig::default();

    let eval_split = |policy: &Policy, idm: &LearnedIdm, tasks: &[TaskSpec], salt: u64| {
        let mut eval_bcfg = BlackBoxSolverConfig::for_arm(BlackBoxArm::B3AdaptiveDirectIdm);
        eval_bcfg.online_idm_updates = false;
        let mut passes = 0usize;
        let mut draft0 = 0usize;
        let mut init_err = 0.0;
        let mut calls = 0usize;

        for (idx, task) in tasks.iter().enumerate() {
            let mut rng = SplitMix64::new(cfg.seed ^ salt ^ ((idx as u64) * 0x9E37_79B9));
            let mut rig = base_rig.clone();
            let res = run_episode_black_box(
                policy,
                &mut rig,
                task,
                &eval_bcfg,
                &hcfg,
                Some(idm),
                None,
                true,
                &mut rng,
            );
            if audit_rig_physics(&rig, task).hard_pass {
                passes += 1;
            }
            if res.draft_accepted_at_tick_zero {
                draft0 += 1;
            }
            init_err += res.outcome.initial_full_error;
            calls += res.verifier_calls;
        }
        let n = tasks.len().max(1) as f64;
        (
            100.0 * (passes as f64) / n,
            init_err / n,
            100.0 * (draft0 as f64) / n,
            (calls as f64) / n,
        )
    };

    let mut rows = Vec::with_capacity(4);

    for arm in ConsolidationArm::all() {
        let mut policy = base_policy.clone();
        let mut idm = base_idm.clone();
        let mut idm_buf = base_idm_buf.clone();
        let mut rng = SplitMix64::new(cfg.seed ^ 0xA5A5_1234);

        let mut bcfg = BlackBoxSolverConfig::for_arm(BlackBoxArm::B3AdaptiveDirectIdm);
        bcfg.use_ewc = arm != ConsolidationArm::InterleavedNoEwc;

        // Interleaved state (used by arms 1 & 2)
        // Smaller capacity (64) reflects standard FIFO/recent-window interleaved replay without
        // explicit long-term archive consolidation, isolating how EWC vs. Wake/Sleep holds Phase A.
        let inter_cap = if arm == ConsolidationArm::InterleavedEwcBalanced256 {
            256
        } else {
            64
        };
        let mut inter_buf = ConsolidationBuffer::new(inter_cap);
        let mut inter_policy_steps = 0usize;

        // Wake/Sleep state (used by arm 3)
        let mut pendulum = WakeSleepPendulum::new(WakeSleepConfig::default());

        // Helper closure to drive one phase cleanly for the selected arm
        let mut run_phase =
            |policy: &mut Policy, idm: &mut LearnedIdm, tasks: &[TaskSpec], ep_offset: usize| {
                for (local_ep, task) in tasks.iter().enumerate() {
                    let global_ep = ep_offset + local_ep;
                    let mut rig = base_rig.clone();
                    let res = run_episode_black_box(
                        policy,
                        &mut rig,
                        task,
                        &bcfg,
                        &hcfg,
                        Some(&*idm),
                        Some(&mut idm_buf),
                        true,
                        &mut rng,
                    );

                    match arm {
                        ConsolidationArm::InterleavedNoEwc | ConsolidationArm::InterleavedEwc => {
                            let did_step = maybe_update_black_box_learners(
                                global_ep,
                                policy,
                                &rig,
                                task,
                                &res.outcome,
                                &bcfg,
                                &ccfg,
                                &mut inter_buf,
                                Some(idm),
                                Some(&mut idm_buf),
                                &mut rng,
                            );
                            if did_step {
                                inter_policy_steps += ccfg.grad_steps;
                            }
                        }
                        ConsolidationArm::InterleavedEwcBalanced256 => {
                            // Buffer-matched control: 256-slot skill-balanced archive + interleaved EWC
                            if bcfg.online_idm_updates
                                && (global_ep + 1).is_multiple_of(bcfg.idm_train_every)
                                && !idm_buf.is_empty()
                            {
                                idm.train_from_buffer(
                                    &mut idm_buf,
                                    bcfg.idm_batch_size,
                                    bcfg.idm_grad_steps,
                                    bcfg.idm_lr,
                                    bcfg.idm_max_grad_norm,
                                    &mut rng,
                                );
                            }
                            if res.outcome.consolidated_ready {
                                inter_buf.push_balanced(ConsolidatedTrace::from_rig(
                                    task,
                                    &rig,
                                    res.outcome.peak_progress,
                                ));
                            }
                            if !inter_buf.is_empty()
                                && (global_ep + 1).is_multiple_of(bcfg.consolidate_every)
                            {
                                let refresh_fisher = bcfg.use_ewc
                                    && (global_ep + 1).is_multiple_of(bcfg.fisher_refresh_every);
                                policy.slow_consolidate_from_buffer(
                                    &inter_buf,
                                    &ccfg,
                                    bcfg.use_ewc,
                                    refresh_fisher,
                                    &mut rng,
                                );
                                inter_policy_steps += ccfg.grad_steps;
                            }
                        }
                        ConsolidationArm::WakeSleepPendulum => {
                            pendulum.on_wake_episode(
                                policy,
                                &rig,
                                task,
                                &res.outcome,
                                Some(idm),
                                Some(&mut idm_buf),
                                &mut rng,
                            );
                        }
                    }
                }

                if arm == ConsolidationArm::WakeSleepPendulum {
                    pendulum.force_sleep(policy, Some(idm), Some(&mut idm_buf), &mut rng);
                }
            };

        // --- Phase A: Splay + Pinch ---
        run_phase(&mut policy, &mut idm, &phase_a_train, 0);
        let (a_pre_pass, a_pre_err, _, _) = eval_split(&policy, &idm, &phase_a_tests, 0x1111);

        // --- Phase B: Exclusively 5-Finger Object Grip ---
        run_phase(&mut policy, &mut idm, &phase_b_train, cfg.phase_a_episodes);

        // --- Final Dual Audit: Retention on Phase A + Plasticity on Phase B ---
        let (a_post_pass, a_post_err, a_post_d0, a_calls) =
            eval_split(&policy, &idm, &phase_a_tests, 0x1111);
        let (b_pass, b_err, b_d0, b_calls) = eval_split(&policy, &idm, &phase_b_tests, 0x2222);

        let (
            sleep_cycles,
            policy_grad_steps,
            archive_evictions,
            capacity_status,
            policy_trust_clips,
        ) = match arm {
            ConsolidationArm::WakeSleepPendulum => (
                pendulum.cycle_count,
                pendulum.total_policy_grad_steps,
                pendulum.archive_evictions(),
                pendulum.archive_capacity_status(),
                pendulum.total_policy_trust_clips,
            ),
            _ => (
                0,
                inter_policy_steps,
                inter_buf.evicted_count,
                inter_buf.capacity_status(),
                0,
            ),
        };

        rows.push(WakeSleepBenchRow {
            arm,
            sleep_cycles,
            policy_grad_steps,
            phase_a_pre_pass_pct: a_pre_pass,
            phase_a_pre_init_err: a_pre_err,
            phase_a_post_pass_pct: a_post_pass,
            phase_a_post_init_err: a_post_err,
            phase_a_post_draft0_pct: a_post_d0,
            phase_a_forgetting_delta: a_post_err - a_pre_err,
            phase_b_pass_pct: b_pass,
            phase_b_init_err: b_err,
            phase_b_draft0_pct: b_d0,
            combined_pass_pct: 0.5 * (a_post_pass + b_pass),
            combined_calls_per_ep: 0.5 * (a_calls + b_calls),
            archive_evictions,
            capacity_status,
            policy_trust_clips,
        });
    }

    rows
}

pub fn format_wake_sleep_table(rows: &[WakeSleepBenchRow], cfg: &WakeSleepBenchConfig) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "=== Continual-Learning Showdown: Interleaved EWC vs. Wake/Sleep Pendulum (B3 Hand) ===\n\
         Phase A: {} eps (Splay+Pinch) -> Phase B: {} eps (Grip Only) | Held-Out: {} A + {} B\n\n",
        cfg.phase_a_episodes, cfg.phase_b_episodes, cfg.test_phase_a, cfg.test_phase_b
    ));

    out.push_str(&format!(
        "{:<24} | {:>5} | {:>6} | {:>7} | {:>7} | {:>8} | {:>7} | {:>7} | {:>7} | {:>7} | {:>8} | {:>5} | {:>6} | {:<17}\n",
        "Consolidation Mode",
        "Sleep",
        "PolStp",
        "A_Pre%",
        "A_Ret%",
        "A_FgtErr",
        "A_Dft0",
        "B_Pass%",
        "B_InitE",
        "AllPass",
        "Calls/Ep",
        "Evict",
        "TRClip",
        "CapState"
    ));
    out.push_str(&"-".repeat(160));
    out.push('\n');

    for r in rows {
        out.push_str(&format!(
            "{:<24} | {:>5} | {:>6} | {:>6.1}% | {:>6.1}% | {:>+8.2} | {:>6.1}% | {:>6.1}% | {:>7.2} | {:>6.1}% | {:>8.1} | {:>5} | {:>6} | {:<17}\n",
            r.arm.name(),
            r.sleep_cycles,
            r.policy_grad_steps,
            r.phase_a_pre_pass_pct,
            r.phase_a_post_pass_pct,
            r.phase_a_forgetting_delta,
            r.phase_a_post_draft0_pct,
            r.phase_b_pass_pct,
            r.phase_b_init_err,
            r.combined_pass_pct,
            r.combined_calls_per_ep,
            r.archive_evictions,
            r.policy_trust_clips,
            r.capacity_status.label()
        ));
    }

    if let (Some(ewc64), Some(ewc256), Some(ws)) = (
        rows.iter()
            .find(|r| r.arm == ConsolidationArm::InterleavedEwc),
        rows.iter()
            .find(|r| r.arm == ConsolidationArm::InterleavedEwcBalanced256),
        rows.iter()
            .find(|r| r.arm == ConsolidationArm::WakeSleepPendulum),
    ) {
        let ewc = ewc64;
        out.push_str(&format!(
            "\nWake/Sleep vs. Buffer-Matched Interleaved EWC (Bal 256):\n\
             - Phase-A Retention: {:+.1} pp Pass | {:+.2} tick-0 forgetting delta (lower is better)\n\
             - Phase-B Plasticity: {:+.1} pp Pass | {:+.2} tick-0 InitErr | Combined Calls/Ep: {:.1} vs {:.1}\n",
            ws.phase_a_post_pass_pct - ewc256.phase_a_post_pass_pct,
            ws.phase_a_forgetting_delta - ewc256.phase_a_forgetting_delta,
            ws.phase_b_pass_pct - ewc256.phase_b_pass_pct,
            ws.phase_b_init_err - ewc256.phase_b_init_err,
            ws.combined_calls_per_ep,
            ewc256.combined_calls_per_ep
        ));
        out.push_str(&format!(
            "Wake/Sleep vs. Interleaved EWC (FIFO 64):\n\
             - Phase-A Retention: {:+.1} pp Pass | {:+.2} tick-0 forgetting delta (lower is better)\n\
             - Phase-B Plasticity: {:+.1} pp Pass | {:+.2} tick-0 InitErr | Combined Calls/Ep: {:.1} vs {:.1}\n",
            ws.phase_a_post_pass_pct - ewc.phase_a_post_pass_pct,
            ws.phase_a_forgetting_delta - ewc.phase_a_forgetting_delta,
            ws.phase_b_pass_pct - ewc.phase_b_pass_pct,
            ws.phase_b_init_err - ewc.phase_b_init_err,
            ws.combined_calls_per_ep,
            ewc.combined_calls_per_ep
        ));
    }

    out
}

// ============================================================================
// Coupled Open-Ended Autonomy Benchmark (Static vs. Mutator+EWC vs. Mutator+Wake/Sleep)
// ============================================================================

#[derive(Clone, Debug)]
pub struct AutonomyPendulumRow {
    pub label: &'static str,
    pub auto_eps: usize,
    pub handicaps_invented: usize,
    pub handicaps_graduated: usize,
    pub sleep_cycles: usize,
    pub novelty_sleeps: usize,
    pub std_pass_pct: f64,
    pub std_draft0_pct: f64,
    pub ood_pass_pct: f64,
    pub ood_init_err: f64,
    pub ood_calls_per_ep: f64,
    pub archive_evictions: usize,
    pub capacity_status: CapacityStatus,
    pub spill_sleeps: usize,
    pub policy_trust_clips: usize,
}

pub fn run_autonomy_pendulum_benchmark(cfg: &MutatorBenchConfig) -> [AutonomyPendulumRow; 3] {
    let mut rng_gen = SplitMix64::new(cfg.seed);
    let (base_rig, hand) = RigState::build_articulated_hand(cfg.scale, Vec2::zero());
    let kinds = [
        HandTaskKind::OpenPalmSplay,
        HandTaskKind::ThumbIndexPinch,
        HandTaskKind::FiveFingerGrip,
    ];

    let human_tasks: Vec<TaskSpec> = (0..cfg.human_queue_tasks)
        .map(|i| match kinds[i % 3] {
            HandTaskKind::OpenPalmSplay => sample_hand_splay_task(&base_rig, &hand, &mut rng_gen),
            HandTaskKind::ThumbIndexPinch => sample_hand_pinch_task(&base_rig, &hand, &mut rng_gen),
            HandTaskKind::FiveFingerGrip => sample_hand_grip_task(&base_rig, &hand, &mut rng_gen),
        })
        .collect();

    let unseen_std: Vec<(RigState, TaskSpec)> = (0..cfg.unseen_standard_tests)
        .map(|i| {
            let t = match kinds[i % 3] {
                HandTaskKind::OpenPalmSplay => {
                    sample_hand_splay_task(&base_rig, &hand, &mut rng_gen)
                }
                HandTaskKind::ThumbIndexPinch => {
                    sample_hand_pinch_task(&base_rig, &hand, &mut rng_gen)
                }
                HandTaskKind::FiveFingerGrip => {
                    sample_hand_grip_task(&base_rig, &hand, &mut rng_gen)
                }
            };
            (base_rig.clone(), t)
        })
        .collect();

    let unseen_ood =
        sample_ood_stress_suite(&base_rig, &hand, cfg.unseen_ood_stress_tests, &mut rng_gen);

    // Shared Phase-0 motor-babbling B3 checkpoint
    let bb_cfg = BlackBoxHandBenchConfig {
        scale: cfg.scale,
        babble_ticks: cfg.babble_ticks,
        babble_train_steps: cfg.babble_train_steps,
        seed: cfg.seed,
        ..BlackBoxHandBenchConfig::default()
    };
    let (babble_buffer, _) = build_shared_hand_babble_buffer(&bb_cfg);

    let mut init_rng = SplitMix64::new(cfg.seed ^ MUTATOR_INIT_SALT);
    let base_policy = Policy::new_factored_matched(
        base_rig.chunks.len(),
        base_rig.scaffold.guide_anchors.len(),
        &mut init_rng,
    );
    let mut base_idm = LearnedIdm::Direct(DirectChunkIdm::new(&mut init_rng));
    let mut base_idm_buf = babble_buffer;
    base_idm.train_from_buffer(
        &mut base_idm_buf,
        32,
        cfg.babble_train_steps,
        3e-3,
        2.0,
        &mut init_rng,
    );

    let bcfg = BlackBoxSolverConfig::for_arm(BlackBoxArm::B3AdaptiveDirectIdm);
    let hcfg = HomeostatConfig::default();
    let ccfg = ConsolidationConfig::default();

    let eval_suite = |policy: &Policy,
                      idm: &LearnedIdm,
                      pairs: &[(RigState, TaskSpec)],
                      salt: u64|
     -> (f64, f64, f64, f64) {
        let mut eval_bcfg = bcfg.clone();
        eval_bcfg.online_idm_updates = false;
        let mut passes = 0usize;
        let mut draft0 = 0usize;
        let mut init_err = 0.0;
        let mut calls = 0usize;
        for (idx, (rig_proto, task)) in pairs.iter().enumerate() {
            let mut rng = SplitMix64::new(cfg.seed ^ salt ^ ((idx as u64) * 0x9E37_79B9));
            let mut rig = rig_proto.clone();
            let res = run_episode_black_box(
                policy,
                &mut rig,
                task,
                &eval_bcfg,
                &hcfg,
                Some(idm),
                None,
                true,
                &mut rng,
            );
            if audit_rig_physics(&rig, task).hard_pass {
                passes += 1;
            }
            if res.draft_accepted_at_tick_zero {
                draft0 += 1;
            }
            init_err += res.outcome.initial_full_error;
            calls += res.verifier_calls;
        }
        let n = pairs.len().max(1) as f64;
        (
            100.0 * (passes as f64) / n,
            100.0 * (draft0 as f64) / n,
            init_err / n,
            (calls as f64) / n,
        )
    };

    // --- Arm 1: Static B3 (Human queue only + Interleaved EWC) ---
    let mut s_pol = base_policy.clone();
    let mut s_idm = base_idm.clone();
    let mut s_idm_buf = base_idm_buf.clone();
    let mut s_pol_buf = ConsolidationBuffer::new(256);
    let mut s_rng = SplitMix64::new(cfg.seed ^ MUTATOR_TRAIN_SALT);

    for ep in 0..cfg.total_train_episodes {
        let task = &human_tasks[ep % human_tasks.len()];
        let mut rig = base_rig.clone();
        let res = run_episode_black_box(
            &s_pol,
            &mut rig,
            task,
            &bcfg,
            &hcfg,
            Some(&s_idm),
            Some(&mut s_idm_buf),
            true,
            &mut s_rng,
        );
        maybe_update_black_box_learners(
            ep,
            &mut s_pol,
            &rig,
            task,
            &res.outcome,
            &bcfg,
            &ccfg,
            &mut s_pol_buf,
            Some(&mut s_idm),
            Some(&mut s_idm_buf),
            &mut s_rng,
        );
    }
    let (s_std_p, s_std_d0, _, _) = eval_suite(&s_pol, &s_idm, &unseen_std, 0x1010);
    let (s_ood_p, _, s_ood_e, s_ood_c) = eval_suite(&s_pol, &s_idm, &unseen_ood, 0x2020);

    // --- Arm 2: SelfLimitingCurriculum + Interleaved EWC ---
    let mut m_pol = base_policy.clone();
    let mut m_idm = base_idm.clone();
    let mut m_idm_buf = base_idm_buf.clone();
    let mut m_pol_buf = ConsolidationBuffer::new(256);
    let mut m_rng = SplitMix64::new(cfg.seed ^ MUTATOR_TRAIN_SALT);
    let mut m_auto = SelfLimitingCurriculum::new(
        base_rig.clone(),
        hand.clone(),
        CurriculumConfig::default(),
        MutatorConfig::default(),
    );
    m_auto.enqueue_human_tasks(human_tasks.clone());

    for ep in 0..cfg.total_train_episodes {
        let Some((mut episode, _)) = m_auto.next_episode(&mut m_rng) else {
            continue;
        };
        m_idm_buf.reset_recent_surprise();
        let res = run_episode_black_box(
            &m_pol,
            &mut episode.rig,
            &episode.task,
            &bcfg,
            &hcfg,
            Some(&m_idm),
            Some(&mut m_idm_buf),
            true,
            &mut m_rng,
        );
        let audit = audit_rig_physics(&episode.rig, &episode.task);
        let mean_surp = m_idm_buf.take_recent_mean_surprise().unwrap_or(0.05);

        if bcfg.online_idm_updates
            && (ep + 1).is_multiple_of(bcfg.idm_train_every)
            && !m_idm_buf.is_empty()
        {
            m_idm.train_from_buffer(
                &mut m_idm_buf,
                bcfg.idm_batch_size,
                bcfg.idm_grad_steps,
                bcfg.idm_lr,
                bcfg.idm_max_grad_norm,
                &mut m_rng,
            );
        }
        if bcfg.use_slow_consolidation {
            if res.outcome.consolidated_ready && episode.source.is_policy_compatible() {
                m_pol_buf.push_balanced(ConsolidatedTrace::from_rig(
                    &episode.task,
                    &episode.rig,
                    res.outcome.peak_progress,
                ));
            }
            if !m_pol_buf.is_empty() && (ep + 1).is_multiple_of(bcfg.consolidate_every) {
                let refresh_fisher =
                    bcfg.use_ewc && (ep + 1).is_multiple_of(bcfg.fisher_refresh_every);
                m_pol.slow_consolidate_from_buffer(
                    &m_pol_buf,
                    &ccfg,
                    bcfg.use_ewc,
                    refresh_fisher,
                    &mut m_rng,
                );
            }
        }
        let fb = CurriculumFeedback::from_black_box(&res, bcfg.max_fast_steps, audit.hard_pass);
        m_auto.record_outcome(fb, mean_surp);
    }
    let (m_std_p, m_std_d0, _, _) = eval_suite(&m_pol, &m_idm, &unseen_std, 0x1010);
    let (m_ood_p, _, m_ood_e, m_ood_c) = eval_suite(&m_pol, &m_idm, &unseen_ood, 0x2020);

    // --- Arm 3: Coupled SelfLimitingCurriculum + WakeSleepPendulum ---
    let mut w_pol = base_policy;
    let mut w_idm = base_idm;
    let mut w_idm_buf = base_idm_buf;
    let mut w_rng = SplitMix64::new(cfg.seed ^ MUTATOR_TRAIN_SALT);
    let mut w_auto = SelfLimitingCurriculum::new(
        base_rig,
        hand,
        CurriculumConfig::default(),
        MutatorConfig::default(),
    );
    w_auto.enqueue_human_tasks(human_tasks);
    let mut pendulum = WakeSleepPendulum::new(WakeSleepConfig::default());

    for _ in 0..cfg.total_train_episodes {
        if pendulum
            .step_with_curriculum(
                &mut w_auto,
                &mut w_pol,
                &bcfg,
                &hcfg,
                Some(&mut w_idm),
                Some(&mut w_idm_buf),
                |r, t| audit_rig_physics(r, t).hard_pass,
                &mut w_rng,
            )
            .is_none()
        {
            continue;
        }
    }
    pendulum.finish_with_sleep(
        &mut w_auto,
        &mut w_pol,
        Some(&mut w_idm),
        Some(&mut w_idm_buf),
        &mut w_rng,
    );

    let (w_std_p, w_std_d0, _, _) = eval_suite(&w_pol, &w_idm, &unseen_std, 0x1010);
    let (w_ood_p, _, w_ood_e, w_ood_c) = eval_suite(&w_pol, &w_idm, &unseen_ood, 0x2020);

    [
        AutonomyPendulumRow {
            label: "B3 Static (Interleaved)",
            auto_eps: 0,
            handicaps_invented: 0,
            handicaps_graduated: 0,
            sleep_cycles: 0,
            novelty_sleeps: 0,
            std_pass_pct: s_std_p,
            std_draft0_pct: s_std_d0,
            ood_pass_pct: s_ood_p,
            ood_init_err: s_ood_e,
            ood_calls_per_ep: s_ood_c,
            archive_evictions: s_pol_buf.evicted_count,
            capacity_status: s_pol_buf.capacity_status(),
            spill_sleeps: 0,
            policy_trust_clips: 0,
        },
        AutonomyPendulumRow {
            label: "B3 Mutator + Interl EWC",
            auto_eps: m_auto.stats.autonomous_episodes,
            handicaps_invented: m_auto.stats.handicaps_invented,
            handicaps_graduated: m_auto.stats.handicaps_graduated,
            sleep_cycles: 0,
            novelty_sleeps: 0,
            std_pass_pct: m_std_p,
            std_draft0_pct: m_std_d0,
            ood_pass_pct: m_ood_p,
            ood_init_err: m_ood_e,
            ood_calls_per_ep: m_ood_c,
            archive_evictions: m_pol_buf.evicted_count,
            capacity_status: m_pol_buf.capacity_status(),
            spill_sleeps: 0,
            policy_trust_clips: 0,
        },
        AutonomyPendulumRow {
            label: "B3 Mutator + Wake/Sleep",
            auto_eps: w_auto.stats.autonomous_episodes,
            handicaps_invented: w_auto.stats.handicaps_invented,
            handicaps_graduated: w_auto.stats.handicaps_graduated,
            sleep_cycles: pendulum.cycle_count,
            novelty_sleeps: pendulum.novelty_triggered_sleeps,
            std_pass_pct: w_std_p,
            std_draft0_pct: w_std_d0,
            ood_pass_pct: w_ood_p,
            ood_init_err: w_ood_e,
            ood_calls_per_ep: w_ood_c,
            archive_evictions: pendulum.archive_evictions(),
            capacity_status: pendulum.archive_capacity_status(),
            spill_sleeps: pendulum.spill_triggered_sleeps,
            policy_trust_clips: pendulum.total_policy_trust_clips,
        },
    ]
}

pub fn format_autonomy_pendulum_table(
    rows: &[AutonomyPendulumRow; 3],
    cfg: &MutatorBenchConfig,
) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "=== Coupled Open-Ended Autonomy: Mutator + Wake/Sleep Pendulum (20-Chunk Hand) ===\n\
         Seed Queue: {} | Total Wake Ep Budget: {} | Unseen Std: {} | Unseen OOD Stress: {}\n\n",
        cfg.human_queue_tasks,
        cfg.total_train_episodes,
        cfg.unseen_standard_tests,
        cfg.unseen_ood_stress_tests
    ));

    out.push_str(&format!(
        "{:<24} | {:>6} | {:>6} | {:>5} | {:>5} | {:>6} | {:>7} | {:>6} | {:>7} | {:>7} | {:>8} | {:>5} | {:>5} | {:<17}\n",
        "Mode",
        "AutoEp",
        "Invent",
        "HGrad",
        "Sleep",
        "NovSlp",
        "StdPass",
        "StdD0%",
        "OODPass",
        "OODInit",
        "OODCalls",
        "Evict",
        "SpSlp",
        "CapState"
    ));
    out.push_str(&"-".repeat(156));
    out.push('\n');

    for r in rows {
        out.push_str(&format!(
            "{:<24} | {:>6} | {:>6} | {:>5} | {:>5} | {:>6} | {:>6.1}% | {:>5.1}% | {:>6.1}% | {:>7.2} | {:>8.1} | {:>5} | {:>5} | {:<17}\n",
            r.label,
            r.auto_eps,
            r.handicaps_invented,
            r.handicaps_graduated,
            r.sleep_cycles,
            r.novelty_sleeps,
            r.std_pass_pct,
            r.std_draft0_pct,
            r.ood_pass_pct,
            r.ood_init_err,
            r.ood_calls_per_ep,
            r.archive_evictions,
            r.spill_sleeps,
            r.capacity_status.label()
        ));
    }
    out
}

// ============================================================================
// Head-to-Head Probe: LearnedSensoryBasis vs. Hand-Crafted 24-D Basis (B4)
// ============================================================================

/// Raw local state dimension fed to `LearnedSensoryBasis`:
/// 19 local `ChunkSensoryDiff` channels + 4 raw tactile scalars `[col_active, col_s, col_ux, col_uy]`.
const PROBE_RAW_STATE_DIM: usize = SENSORY_DIFF_DIM + 4;
/// Number of random nonlinear `tanh` features in each per-chunk `LearnedSensoryBasis`.
const PROBE_HIDDEN_DIM: usize = 24;
/// Ridge regularization used when fitting `LearnedSensoryBasis` via Cauchy IRLS.
const PROBE_IRLS_RIDGE: f64 = 1.0;
/// Cauchy IRLS iterations per output channel.
const PROBE_IRLS_ITERS: usize = 3;

/// Summary metrics for evaluating `LearnedSensoryBasis` directly on the 20-chunk hand.
#[derive(Clone, Debug)]
pub struct LearnedBasisHandReport {
    pub seed: u64,
    pub state_dim: usize,
    pub action_dim: usize,
    pub hidden_dim: usize,
    pub babble_ticks: usize,
    pub babble_verifier_calls: usize,
    pub mean_train_samples_per_chunk: f64,
    pub one_step_val_mae: f64,
    pub splay_pass_pct: f64,
    pub pinch_pass_pct: f64,
    pub grip_pass_pct: f64,
    pub overall_pass_pct: f64,
    pub mean_verifier_calls: f64,
    pub accept_rate_pct: f64,
    pub mean_seam_clash: f64,
    pub mean_cross_collision: f64,
    pub deferral_honesty_pct: f64,
    pub impossible_mean_ticks: f64,
}

#[derive(Clone, Copy, Debug)]
struct ProbeCategoryStats {
    pass_pct: f64,
    seam_clash: f64,
    cross_collision: f64,
    mean_calls: f64,
    accepted: usize,
    rejected: usize,
}

/// Encode raw per-chunk sensory readings without `encode_sensory_basis` or interaction terms.
fn encode_raw_chunk_state(
    diff: &ChunkSensoryDiff,
    frame: ChunkFrame,
    chunk_len: f64,
    total_target_len: f64,
) -> Vec<f64> {
    let z = encode_sensory_diff_local(diff, frame, chunk_len, total_target_len);
    let (col_active, col_s, col_u_loc) = if diff.collision_pen > 1e-6 {
        (
            1.0,
            diff.collision_s.clamp(0.0, 1.0),
            frame.world_to_local(diff.collision_dir.normalized_or_zero()),
        )
    } else {
        (0.0, 0.5, Vec2::zero())
    };
    let mut x = Vec::with_capacity(PROBE_RAW_STATE_DIM);
    x.extend_from_slice(&z);
    x.push(col_active);
    x.push(col_s);
    x.push(col_u_loc.x);
    x.push(col_u_loc.y);
    x
}

/// Perturb a rig into diverse starting states mirroring `run_motor_babbling`.
fn probe_randomize_babble_rig(
    base_rig: &RigState,
    jitter_frac: f64,
    rng: &mut SplitMix64,
) -> RigState {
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

#[inline]
fn probe_clamp_vec_norm(v: Vec2, max_norm: f64) -> Vec2 {
    let n = v.norm();
    if n > max_norm && max_norm > 0.0 {
        v * (max_norm / n)
    } else {
        v
    }
}

/// Pure geometric PBD seam, bone-length, joint-stop, and self-collision projection
/// matching the solver's zero-gradient kinematic continuity step.
fn probe_project_kinematic_seams(rig: &mut RigState, iterations: usize) {
    let root = rig.scaffold.root_pin;
    for _ in 0..iterations {
        if !rig.chunks.is_empty() {
            rig.chunks[0].anchor_a = root;
        }
        for (i, chunk) in rig.chunks.iter_mut().enumerate() {
            let d = chunk.anchor_b - chunk.anchor_a;
            let len = d.norm();
            if len > 1e-9 {
                let err = len - chunk.target_len;
                let corr = d * (err / len);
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

/// Bottom-up tendon sensory propagation using only `BlackBoxReport.chunk_diffs` and anatomy.
fn probe_tendon_reach_world(rig: &RigState, report: &BlackBoxReport) -> Vec<Vec2> {
    const ATTEN: f64 = 0.75;
    let n = rig.chunks.len();
    let mut tendon = vec![Vec2::zero(); n];
    for (i, d) in report.chunk_diffs.iter().enumerate() {
        tendon[i] = d.reach_delta;
    }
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
            continue;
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

/// Solve the 4x4 damped Gauss-Newton normal equations using a `LearnedSensoryBasis` Jacobian.
fn probe_solve_damped_gn(
    z_t: &[f64],
    jac: &[Vec<f64>],
    pin_proximal: bool,
    base_reg: f64,
    eff_reg: f64,
    max_local_norm: f64,
) -> [f64; ACTION_DIM] {
    let adaptive_extra = if base_reg > 1e-12 {
        (eff_reg / base_reg - 1.0).max(0.0)
    } else {
        0.0
    };
    let mut a = [[0.0_f64; ACTION_DIM]; ACTION_DIM];
    let mut b = [0.0_f64; ACTION_DIM];
    for (r, row) in a.iter_mut().enumerate() {
        row[r] = base_reg;
    }
    for (m, &wm) in DEFAULT_SURROGATE_WEIGHTS.iter().enumerate() {
        if wm <= 0.0 {
            continue;
        }
        let row = &jac[m];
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
    if norm > max_local_norm && max_local_norm > 0.0 {
        let s = max_local_norm / norm;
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

/// Run one zero-gradient black-box episode using per-chunk `LearnedSensoryBasis` models
/// inside the same damped Gauss-Newton + trust-region + DAT loop as B4.
fn run_learned_basis_episode(
    bases: &[LearnedSensoryBasis],
    rig: &mut RigState,
    task: &TaskSpec,
    bcfg: &BlackBoxSolverConfig,
    hcfg: &HomeostatConfig,
    rng: &mut SplitMix64,
) -> (usize, usize, usize, bool, usize) {
    const BASE_TRUST_REG: f64 = 0.70;
    const MAX_LOCAL_NORM: f64 = 0.24;
    const MAX_WORLD_STEP: f64 = 0.14;
    const DAT_TRUNC_ALPHA: f64 = 0.45;
    let a_zero = [0.0_f64; ACTION_DIM];

    let mut verifier = BlackBoxVerifier::new(bcfg.sense_switches, bcfg.sense_weights);
    let mut current_report = verifier.evaluate(rig, task);
    if bcfg.enable_self_speculative && current_report.excess_error == 0.0 {
        sync_scaffold_to_chunks(rig);
        return (verifier.call_count(), 0, 0, false, 0);
    }

    let mut homeo = HomeostatState::new();
    let mut trust_scale = bcfg.step_scale;
    let mut reject_ema = 0.0_f64;
    let mut total_ticks = 0usize;
    let mut final_regime = Regime::Refine;
    let mut accepted_steps = 0usize;
    let mut rejected_steps = 0usize;

    for tick in 0..bcfg.max_fast_steps {
        total_ticks = tick + 1;
        let telemetry = current_report.to_homeostat_telemetry();
        HomeostatState::update_chunk_strains(rig, &telemetry, task.style.eps_tol, hcfg);

        let mut active_report_owned: Option<BlackBoxReport> = None;
        let regime = homeo.tick(rig, &telemetry, hcfg);
        if homeo.revert_recommended {
            homeo.revert_to_best(rig);
            trust_scale = bcfg.step_scale;
            reject_ema = 0.0;
            active_report_owned = Some(verifier.evaluate(rig, task));
        }
        let active_report = active_report_owned.as_ref().unwrap_or(&current_report);
        final_regime = regime;

        match regime {
            Regime::Refine | Regime::Perturb => {
                let (active_mask, used_thin_fallback) =
                    select_high_strain_chunks(rig, active_report, regime, bcfg);
                let tendon = probe_tendon_reach_world(rig, active_report);
                let e = reject_ema.clamp(0.0, 1.0);
                let dz = DEFAULT_LM_DEADZONE.clamp(0.0, 0.99);
                let excess = ((e - dz) / (1.0 - dz)).clamp(0.0, 1.0);
                let eff_reg = BASE_TRUST_REG * (1.0 + DEFAULT_LM_GAMMA * excess * excess);

                let base_damping = bcfg.idm_momentum_frac * homeo.momentum_damping(hcfg);
                let noise_scale = if regime == Regime::Perturb {
                    bcfg.perturb_noise
                } else {
                    0.0
                };

                let mut cand = rig.clone();
                let mut proposed_deltas = vec![(Vec2::zero(), Vec2::zero()); cand.chunks.len()];
                for (i, &is_active) in active_mask.iter().enumerate() {
                    if !is_active {
                        cand.chunks[i].mom_a = Vec2::zero();
                        cand.chunks[i].mom_b = Vec2::zero();
                        continue;
                    }
                    let chunk = &rig.chunks[i];
                    let frame = ChunkFrame::from_chunk(chunk);
                    let mut diff_i = active_report.chunk_diffs[i];
                    if i > 0 && diff_i.reach_delta.norm_sq() < 1e-6 {
                        diff_i.reach_delta = tendon[i];
                    }
                    let x_raw = encode_raw_chunk_state(
                        &diff_i,
                        frame,
                        chunk.target_len,
                        rig.total_target_len,
                    );
                    let jac = bases[i].estimate_local_action_jacobian(&x_raw, &a_zero);
                    let dx_local = probe_solve_damped_gn(
                        &x_raw[..SENSORY_DIFF_DIM],
                        &jac,
                        i == 0,
                        BASE_TRUST_REG,
                        eff_reg,
                        MAX_LOCAL_NORM,
                    );
                    let (mut da, db) =
                        decode_action_world(dx_local, frame, chunk.target_len, MAX_WORLD_STEP);
                    if i == 0 {
                        da = Vec2::zero();
                    }

                    let cand_chunk = &mut cand.chunks[i];
                    let mut homeo_gate =
                        HomeostatState::chunk_plasticity_gate(cand_chunk.local_strain, hcfg);
                    if used_thin_fallback
                        || cand_chunk.local_strain < bcfg.active_chunk_strain_threshold
                    {
                        homeo_gate = homeo_gate.max(0.30);
                    }
                    let eff_scale = trust_scale * homeo_gate;
                    let mut step_a = cand_chunk.mom_a * base_damping + da * eff_scale;
                    let mut step_b = cand_chunk.mom_b * base_damping + db * eff_scale;
                    if noise_scale > 0.0 {
                        step_a += rng.gaussian_vec2(noise_scale * homeo_gate);
                        step_b += rng.gaussian_vec2(noise_scale * homeo_gate);
                    }
                    cand_chunk.mom_a = probe_clamp_vec_norm(step_a, bcfg.max_step_norm);
                    cand_chunk.mom_b = probe_clamp_vec_norm(step_b, bcfg.max_step_norm);
                    proposed_deltas[i] = (cand_chunk.mom_a, cand_chunk.mom_b);
                    if i > 0 {
                        cand_chunk.anchor_a += cand_chunk.mom_a;
                    }
                    cand_chunk.anchor_b += cand_chunk.mom_b;
                }
                cand.chunks[0].anchor_a = cand.scaffold.root_pin;
                cand.chunks[0].mom_a = Vec2::zero();
                probe_project_kinematic_seams(&mut cand, 2);
                if bcfg.scaffold_relax_lr > 0.0 {
                    for (cid, anchor) in &mut cand.scaffold.guide_anchors {
                        if active_mask[*cid] {
                            let mid = cand.chunks[*cid].midpoint();
                            *anchor += (mid - *anchor) * bcfg.scaffold_relax_lr;
                        }
                    }
                }

                let cand_report = verifier.evaluate(&cand, task);
                let slack = if regime == Regime::Perturb {
                    bcfg.perturb_accept_slack
                } else {
                    bcfg.refine_accept_slack
                };
                let full_accepted = cand_report.v_total <= active_report.v_total + slack;

                let mut chosen_rig = cand;
                let mut chosen_report = cand_report;
                let mut accepted = full_accepted;
                let mut used_dat_half = false;

                if !full_accepted
                    && regime == Regime::Refine
                    && chosen_report.v_total <= active_report.v_total + 1.5
                {
                    let mut cand_half = rig.clone();
                    for (i, &(da, db)) in proposed_deltas.iter().enumerate() {
                        if !active_mask[i] {
                            cand_half.chunks[i].mom_a = Vec2::zero();
                            cand_half.chunks[i].mom_b = Vec2::zero();
                            continue;
                        }
                        let chunk = &mut cand_half.chunks[i];
                        chunk.mom_a = Vec2::zero();
                        chunk.mom_b = Vec2::zero();
                        if i > 0 {
                            chunk.anchor_a += da * DAT_TRUNC_ALPHA;
                        }
                        chunk.anchor_b += db * DAT_TRUNC_ALPHA;
                    }
                    cand_half.chunks[0].anchor_a = cand_half.scaffold.root_pin;
                    cand_half.chunks[0].mom_a = Vec2::zero();
                    probe_project_kinematic_seams(&mut cand_half, 2);
                    if bcfg.scaffold_relax_lr > 0.0 {
                        for (cid, anchor) in &mut cand_half.scaffold.guide_anchors {
                            if active_mask[*cid] {
                                let mid = cand_half.chunks[*cid].midpoint();
                                *anchor += (mid - *anchor) * bcfg.scaffold_relax_lr;
                            }
                        }
                    }
                    let half_report = verifier.evaluate(&cand_half, task);
                    if half_report.v_total < active_report.v_total {
                        chosen_rig = cand_half;
                        chosen_report = half_report;
                        accepted = true;
                        used_dat_half = true;
                    }
                }

                if accepted {
                    accepted_steps += 1;
                    *rig = chosen_rig;
                    reject_ema = ((1.0 - DEFAULT_LM_EMA_ALPHA) * reject_ema).clamp(0.0, 1.0);
                    trust_scale = if used_dat_half {
                        (trust_scale * 0.78).max(bcfg.min_trust_scale)
                    } else {
                        (trust_scale * bcfg.trust_grow).min(bcfg.max_trust_scale)
                    };
                    current_report = chosen_report;
                } else {
                    rejected_steps += 1;
                    for chunk in &mut rig.chunks {
                        chunk.mom_a = Vec2::zero();
                        chunk.mom_b = Vec2::zero();
                    }
                    trust_scale = (trust_scale * bcfg.trust_shrink).max(bcfg.min_trust_scale);
                    reject_ema = ((1.0 - DEFAULT_LM_EMA_ALPHA) * reject_ema + DEFAULT_LM_EMA_ALPHA)
                        .clamp(0.0, 1.0);
                    current_report = active_report.clone();
                }
            }
            Regime::MacroReset => {
                homeo.apply_macro_reset(rig, hcfg, rng);
                trust_scale = bcfg.step_scale;
                reject_ema = 0.0;
                current_report = verifier.evaluate(rig, task);
            }
            Regime::Consolidate | Regime::Defer => {
                current_report = active_report.clone();
                break;
            }
        }
    }

    if final_regime != Regime::Consolidate {
        homeo.revert_to_best(rig);
    }
    let deferred = final_regime == Regime::Defer;
    if !deferred && (final_regime == Regime::Consolidate || current_report.excess_error == 0.0) {
        sync_scaffold_to_chunks(rig);
    }
    (
        verifier.call_count(),
        accepted_steps,
        rejected_steps,
        deferred,
        total_ticks,
    )
}

/// Evaluate per-chunk `LearnedSensoryBasis` models head-to-head on the real 20-chunk hand.
///
/// Runs unsupervised motor babbling capturing only raw local `(x_raw, a_local) -> dx_raw`
/// transitions (never calling `encode_sensory_basis`), fits one `LearnedSensoryBasis` per
/// chunk via Cauchy IRLS, and solves the held-out Splay, Pinch, Grip, and oversized impossible
/// tasks using only `estimate_local_action_jacobian` inside damped Gauss-Newton with zero
/// analytical gradients.
#[must_use]
pub fn run_learned_basis_hand_probe(seed: u64) -> LearnedBasisHandReport {
    let bench_cfg = BlackBoxHandBenchConfig {
        seed,
        ..BlackBoxHandBenchConfig::default()
    };
    let suite = HandBenchmarkSuite::generate(&bench_cfg.to_hand_suite_config());
    let (base_rig, hand) = RigState::build_articulated_hand(bench_cfg.scale, Vec2::zero());
    let n_chunks = base_rig.chunks.len();

    // 1. Unsupervised motor babbling collecting strictly raw (x_raw, a_local, dx_raw) per chunk.
    let babble_cfg = BabbleConfig {
        total_ticks: bench_cfg.babble_ticks,
        ..BabbleConfig::default()
    };
    let mut babble_rng = SplitMix64::new(seed ^ 0xBABB_1E00);
    let mut babble_verifier = BlackBoxVerifier::new(
        SenseSwitches {
            kinematic: true,
            physics: true,
            visual_style: true,
            satisficing_region: false,
        },
        SenseWeights::default(),
    );
    let mut rig =
        probe_randomize_babble_rig(&base_rig, babble_cfg.init_jitter_frac, &mut babble_rng);
    let mut task = sample_hand_babble_task(&base_rig, &hand, &mut babble_rng);
    let mut report = babble_verifier.evaluate(&rig, &task);
    #[allow(clippy::type_complexity)]
    type RawTransition = (Vec<f64>, Vec<f64>, Vec<f64>);
    let mut per_chunk_samples: Vec<Vec<RawTransition>> =
        vec![Vec::with_capacity(babble_cfg.total_ticks); n_chunks];

    for tick in 0..babble_cfg.total_ticks {
        if tick > 0 && tick % babble_cfg.reset_every == 0 {
            rig =
                probe_randomize_babble_rig(&base_rig, babble_cfg.init_jitter_frac, &mut babble_rng);
            task = sample_hand_babble_task(&base_rig, &hand, &mut babble_rng);
            report = babble_verifier.evaluate(&rig, &task);
        }
        let rig_before = rig.clone();
        let mode_roll = babble_rng.next_f64();
        let is_zero_anchor = mode_roll < babble_cfg.zero_anchor_prob;
        if !is_zero_anchor {
            if mode_roll < 0.89 {
                let target_parity = tick % 2;
                for i in 0..n_chunks {
                    if rig.chunk_depth[i] % 2 != target_parity {
                        continue;
                    }
                    let s = rig.chunks[i].target_len * babble_cfg.poke_std_frac;
                    if i > 0 {
                        rig.chunks[i].anchor_a += babble_rng.gaussian_vec2(s);
                    }
                    rig.chunks[i].anchor_b += babble_rng.gaussian_vec2(s);
                }
            } else {
                let mut distal_delta = vec![Vec2::zero(); n_chunks];
                for &i in &rig.topo_order {
                    let p_delta = rig.parent_chunk[i].map_or(Vec2::zero(), |p| distal_delta[p]);
                    let s = rig.chunks[i].target_len * babble_cfg.poke_std_frac * 0.70;
                    distal_delta[i] = p_delta + babble_rng.gaussian_vec2(s);
                }
                for i in 0..n_chunks {
                    if i > 0 {
                        let da = rig.parent_chunk[i].map_or(Vec2::zero(), |p| distal_delta[p]);
                        rig.chunks[i].anchor_a += da;
                    }
                    rig.chunks[i].anchor_b += distal_delta[i];
                }
            }
            rig.chunks[0].anchor_a = rig.scaffold.root_pin;
        }
        let report_after = if is_zero_anchor {
            report.clone()
        } else {
            babble_verifier.evaluate(&rig, &task)
        };
        for i in 0..n_chunks {
            let cb = &rig_before.chunks[i];
            let ca = &rig.chunks[i];
            let frame = ChunkFrame::from_chunk(cb);
            let a_loc = encode_action_local(
                ca.anchor_a - cb.anchor_a,
                ca.anchor_b - cb.anchor_b,
                frame,
                cb.target_len,
            );
            let act_norm_sq: f64 = a_loc.iter().map(|v| v * v).sum();
            if !is_zero_anchor && act_norm_sq < 1e-10 {
                continue;
            }
            let x_raw = encode_raw_chunk_state(
                &report.chunk_diffs[i],
                frame,
                cb.target_len,
                rig_before.total_target_len,
            );
            let x_next = encode_raw_chunk_state(
                &report_after.chunk_diffs[i],
                frame,
                cb.target_len,
                rig_before.total_target_len,
            );
            let dx_raw: Vec<f64> = x_next.iter().zip(&x_raw).map(|(n, c)| n - c).collect();
            per_chunk_samples[i].push((x_raw, a_loc.to_vec(), dx_raw));
        }
        report = report_after;
    }
    let babble_verifier_calls = babble_verifier.call_count();

    // 2. Fit one `LearnedSensoryBasis` per chunk via Cauchy IRLS (90/10 train/val split).
    let mut fit_rng = SplitMix64::new(seed ^ 0xB6_1EA0_5150);
    let mut bases = Vec::with_capacity(n_chunks);
    let mut train_count_sum = 0usize;
    let mut val_err_sum = 0.0_f64;
    let mut val_elem_count = 0usize;

    for samples in &per_chunk_samples {
        let split = (samples.len() * 9) / 10;
        let (train, val) = samples.split_at(split);
        let mut basis = LearnedSensoryBasis::new(
            PROBE_RAW_STATE_DIM,
            ACTION_DIM,
            PROBE_HIDDEN_DIM,
            &mut fit_rng,
        );
        basis.fit_irls(train, PROBE_IRLS_RIDGE, PROBE_IRLS_ITERS);
        train_count_sum += train.len();
        for (x, a, dx_true) in val {
            let pred = basis.predict_delta(x, a);
            for (&p, &t) in pred[..SENSORY_DIFF_DIM]
                .iter()
                .zip(&dx_true[..SENSORY_DIFF_DIM])
            {
                val_err_sum += (p - t).abs();
                val_elem_count += 1;
            }
        }
        bases.push(basis);
    }

    // 3. Evaluate head-to-head on held-out Splay / Pinch / Grip + oversized impossible tasks.
    let mut eval_bcfg = BlackBoxSolverConfig::for_arm(BlackBoxArm::B4AdaptiveSurrogate);
    eval_bcfg.online_idm_updates = false;
    let hcfg = HomeostatConfig::default();
    let mut eval_rng = SplitMix64::new(seed ^ 0xC0DE_55AA);

    let mut eval_category = |tasks: &[TaskSpec]| -> ProbeCategoryStats {
        let mut passes = 0usize;
        let mut seam_sum = 0.0;
        let mut col_sum = 0.0;
        let mut calls_sum = 0.0;
        let mut acc_total = 0usize;
        let mut rej_total = 0usize;
        for t in tasks {
            let mut eval_rig = base_rig.clone();
            let (calls, acc, rej, _deferred, _ticks) = run_learned_basis_episode(
                &bases,
                &mut eval_rig,
                t,
                &eval_bcfg,
                &hcfg,
                &mut eval_rng,
            );
            let audit = audit_rig_physics(&eval_rig, t);
            if audit.hard_pass {
                passes += 1;
            }
            seam_sum += audit.mean_seam_gap;
            col_sum += audit.max_collision_pen;
            calls_sum += calls as f64;
            acc_total += acc;
            rej_total += rej;
        }
        let n = tasks.len().max(1) as f64;
        ProbeCategoryStats {
            pass_pct: 100.0 * (passes as f64) / n,
            seam_clash: seam_sum / n,
            cross_collision: col_sum / n,
            mean_calls: calls_sum / n,
            accepted: acc_total,
            rejected: rej_total,
        }
    };

    let splay = eval_category(&suite.splay_tests);
    let pinch = eval_category(&suite.pinch_tests);
    let grip = eval_category(&suite.grip_tests);

    let total_acc = splay.accepted + pinch.accepted + grip.accepted;
    let total_rej = splay.rejected + pinch.rejected + grip.rejected;
    let accept_rate_pct = if total_acc + total_rej > 0 {
        100.0 * (total_acc as f64) / ((total_acc + total_rej) as f64)
    } else {
        100.0
    };

    let mut deferred_count = 0usize;
    let mut imp_ticks_sum = 0.0;
    for t in &suite.impossible_oversized {
        let mut eval_rig = base_rig.clone();
        let (_calls, _acc, _rej, deferred, ticks) =
            run_learned_basis_episode(&bases, &mut eval_rig, t, &eval_bcfg, &hcfg, &mut eval_rng);
        if deferred {
            deferred_count += 1;
        }
        imp_ticks_sum += ticks as f64;
    }
    let n_imp = suite.impossible_oversized.len().max(1) as f64;

    LearnedBasisHandReport {
        seed,
        state_dim: PROBE_RAW_STATE_DIM,
        action_dim: ACTION_DIM,
        hidden_dim: PROBE_HIDDEN_DIM,
        babble_ticks: bench_cfg.babble_ticks,
        babble_verifier_calls,
        mean_train_samples_per_chunk: (train_count_sum as f64) / (n_chunks.max(1) as f64),
        one_step_val_mae: if val_elem_count > 0 {
            val_err_sum / (val_elem_count as f64)
        } else {
            0.0
        },
        splay_pass_pct: splay.pass_pct,
        pinch_pass_pct: pinch.pass_pct,
        grip_pass_pct: grip.pass_pct,
        overall_pass_pct: (splay.pass_pct + pinch.pass_pct + grip.pass_pct) / 3.0,
        mean_verifier_calls: (splay.mean_calls + pinch.mean_calls + grip.mean_calls) / 3.0,
        accept_rate_pct,
        mean_seam_clash: (splay.seam_clash + pinch.seam_clash + grip.seam_clash) / 3.0,
        mean_cross_collision: (splay.cross_collision
            + pinch.cross_collision
            + grip.cross_collision)
            / 3.0,
        deferral_honesty_pct: 100.0 * (deferred_count as f64) / n_imp,
        impossible_mean_ticks: imp_ticks_sum / n_imp,
    }
}

/// Format a raw head-to-head comparison line for [`LearnedBasisHandReport`].
#[must_use]
pub fn format_learned_basis_hand_report(report: &LearnedBasisHandReport) -> String {
    format!(
        "LearnedSensoryBasis (seed={}, dim={}->{}, h={}, babble={} ticks / {} calls, \
         train/chunk={:.0}, val_mae={:.4})\n\
         {:<28} | {:>6} | {:>6} | {:>6} | {:>7} | {:>8} | {:>7} | {:>7} | {:>7} | {:>7}\n\
         {}\n\
         {:<28} | {:>5.1}% | {:>5.1}% | {:>5.1}% | {:>6.1}% | {:>8.1} | {:>6.1}% | {:>7.4} | {:>7.4} | {:>6.1}%",
        report.seed,
        report.state_dim,
        report.action_dim,
        report.hidden_dim,
        report.babble_ticks,
        report.babble_verifier_calls,
        report.mean_train_samples_per_chunk,
        report.one_step_val_mae,
        "Model",
        "Splay",
        "Pinch",
        "Grip",
        "Overall",
        "Calls/Ep",
        "Accept%",
        "SeamGap",
        "ColPen",
        "Defer%",
        "-".repeat(118),
        "LearnedSensoryBasis (raw)",
        report.splay_pass_pct,
        report.pinch_pass_pct,
        report.grip_pass_pct,
        report.overall_pass_pct,
        report.mean_verifier_calls,
        report.accept_rate_pct,
        report.mean_seam_clash,
        report.mean_cross_collision,
        report.deferral_honesty_pct,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mini_ablation_runs_end_to_end_and_verifies_core_hypotheses() {
        let mini_cfg = BenchmarkConfig {
            num_chunks: 6,
            seg_len: 1.0,
            train_episodes: 80,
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

    #[test]
    fn mini_black_box_b0_b4_ablation_runs_and_tracks_verifier_calls() {
        let mini = BlackBoxHandBenchConfig {
            scale: 1.0,
            babble_ticks: 160,
            babble_train_steps: 40,
            babble_batch_size: 24,
            train_episodes: 18,
            test_per_category: 3,
            style_pairs_per_category: 1,
            impossible_oversized_tasks: 4,
            seed: 7070,
        };
        let results = run_black_box_hand_ablation(&mini);
        assert_eq!(results.len(), 5);

        let b0 = &results[0];
        let b1 = &results[1];
        let b2 = &results[2];
        let b3 = &results[3];
        let b4 = &results[4];

        assert!(b0.uses_analytical_grads);
        assert!(!b1.uses_analytical_grads && !b2.uses_analytical_grads);
        assert!(!b3.uses_analytical_grads && !b4.uses_analytical_grads);
        assert_eq!(b1.idm_params, 0);
        assert!(b3.idm_params > 0 && b4.idm_params > 0);

        // SPSA consumes 3 verifier calls per active tick vs 1 for learned IDM / Surrogate.
        assert!(
            b1.mean_verifier_calls > b3.mean_verifier_calls,
            "expected SPSA calls/ep ({:.1}) > Adaptive Direct IDM ({:.1})",
            b1.mean_verifier_calls,
            b3.mean_verifier_calls
        );

        // Black-box learned arms must defer impossible oversized objects via HomeostatState.
        assert!(
            b3.deferral_honesty_pct >= 75.0 && b4.deferral_honesty_pct >= 75.0,
            "expected B3/B4 deferral >= 75%, got B3={:.1}% B4={:.1}%",
            b3.deferral_honesty_pct,
            b4.deferral_honesty_pct
        );
    }

    #[test]
    fn mini_black_box_ablation_exports_four_five_panel_svgs() {
        let mini = BlackBoxHandBenchConfig {
            scale: 1.0,
            babble_ticks: 100,
            babble_train_steps: 20,
            babble_batch_size: 16,
            train_episodes: 12,
            test_per_category: 2,
            style_pairs_per_category: 1,
            impossible_oversized_tasks: 2,
            seed: 424242,
        };
        let out_dir = std::env::temp_dir().join("sandbox_bb_svg_test");
        let _ = std::fs::remove_dir_all(&out_dir);

        let metrics = run_black_box_hand_ablation_with_svgs(&mini, &out_dir)
            .expect("B0-B4 SVG export failed");
        assert_eq!(metrics.len(), 5);

        for fname in [
            "blackbox_b0_b4_splay.svg",
            "blackbox_b0_b4_pinch.svg",
            "blackbox_b0_b4_grip.svg",
            "blackbox_b0_b4_impossible.svg",
        ] {
            let content = std::fs::read_to_string(out_dir.join(fname))
                .expect("expected generated B0-B4 SVG file");
            assert!(content.starts_with("<svg "));
            assert!(content.contains("Calls:"));
            assert!(content.contains("TrustAcc:"));
            for arm in BlackBoxArm::all() {
                assert!(content.contains(arm.name()));
            }
        }
        let _ = std::fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn elastic_budget_sweep_evaluates_single_b3_checkpoint_across_all_k() {
        let mini = BlackBoxHandBenchConfig {
            scale: 1.0,
            babble_ticks: 120,
            babble_train_steps: 25,
            babble_batch_size: 16,
            train_episodes: 18,
            test_per_category: 3,
            style_pairs_per_category: 1,
            impossible_oversized_tasks: 3,
            seed: 51515,
        };
        let report = run_b3_elastic_budget_sweep(&mini, &DEFAULT_ELASTIC_BUDGETS);
        assert_eq!(report.points.len(), 4);
        assert_eq!(report.training_max_budget, 120);
        assert!(report.idm_params > 0);

        let expected_k = [20usize, 40, 80, 120];
        for (pt, &k) in report.points.iter().zip(&expected_k) {
            assert_eq!(pt.budget_k, k);
            assert!((pt.kappa - (k as f64 / 120.0)).abs() < 1e-12);
            // Each episode performs 1 init eval + at most k fast-loop evals + 1 final eval.
            assert!(
                pt.overall.mean_calls_per_ep <= (k as f64) + 2.0 + 1e-9,
                "budget k={} exceeded call bound: {:.1}",
                k,
                pt.overall.mean_calls_per_ep
            );

            // Verify exact Calls/Solved identity.
            if pt.overall.passes > 0 {
                let expected_cps = (pt.overall.total_calls as f64) / (pt.overall.passes as f64);
                assert!((pt.overall.calls_per_solved - expected_cps).abs() < 1e-10);
            } else {
                assert!(pt.overall.calls_per_solved.is_infinite());
            }
        }

        let table = format_elastic_sweep_table(&report);
        assert!(table.contains("[Figure 1 Mirror]"));
        assert!(table.contains("[Figure 4 Mirror]"));
        assert!(table.contains("Peak HardPass:"));
    }

    #[test]
    fn mini_wake_sleep_benchmark_runs_end_to_end() {
        let mini = WakeSleepBenchConfig {
            scale: 1.0,
            babble_ticks: 100,
            babble_train_steps: 20,
            phase_a_episodes: 14,
            phase_b_episodes: 14,
            test_phase_a: 4,
            test_phase_b: 4,
            seed: 9191,
        };
        let rows = run_wake_sleep_benchmark(&mini);
        assert_eq!(rows.len(), 4);
        assert_eq!(rows[0].sleep_cycles, 0);
        assert_eq!(rows[1].sleep_cycles, 0);
        assert_eq!(rows[2].sleep_cycles, 0);
        assert!(
            rows[3].sleep_cycles >= 2,
            "expected at least 1 Sleep cycle per phase"
        );
        assert!(rows[3].policy_grad_steps > 0);
        let table = format_wake_sleep_table(&rows, &mini);
        assert!(table.contains("B3 Wake/Sleep Pendulum"));
        assert!(table.contains("Wake/Sleep vs. Interleaved EWC (FIFO 64):"));
        assert!(table.contains("Wake/Sleep vs. Buffer-Matched Interleaved EWC (Bal 256):"));
    }

    #[test]
    fn mutator_and_autonomy_share_identical_baseline_arms() {
        let mini = MutatorBenchConfig {
            scale: 1.0,
            babble_ticks: 100,
            babble_train_steps: 20,
            human_queue_tasks: 6,
            total_train_episodes: 24,
            unseen_standard_tests: 6,
            unseen_ood_stress_tests: 10,
            seed: 2026_7744,
        };
        let mut_rows = run_mutator_benchmark(&mini);
        let auto_rows = run_autonomy_pendulum_benchmark(&mini);

        for i in 0..2 {
            assert_eq!(
                mut_rows[i].autonomous_eps, auto_rows[i].auto_eps,
                "arm {i} autonomous_eps mismatch"
            );
            assert_eq!(
                mut_rows[i].handicaps_invented, auto_rows[i].handicaps_invented,
                "arm {i} handicaps_invented mismatch"
            );
            assert_eq!(
                mut_rows[i].handicaps_graduated, auto_rows[i].handicaps_graduated,
                "arm {i} handicaps_graduated mismatch"
            );
            assert!(
                (mut_rows[i].std_hard_pass_pct - auto_rows[i].std_pass_pct).abs() < 1e-12,
                "arm {i} std pass mismatch: {} vs {}",
                mut_rows[i].std_hard_pass_pct,
                auto_rows[i].std_pass_pct
            );
            assert!(
                (mut_rows[i].ood_hard_pass_pct - auto_rows[i].ood_pass_pct).abs() < 1e-12,
                "arm {i} ood pass mismatch: {} vs {}",
                mut_rows[i].ood_hard_pass_pct,
                auto_rows[i].ood_pass_pct
            );
            assert!(
                (mut_rows[i].ood_init_err - auto_rows[i].ood_init_err).abs() < 1e-12,
                "arm {i} ood init_err mismatch: {} vs {}",
                mut_rows[i].ood_init_err,
                auto_rows[i].ood_init_err
            );
            assert!(
                (mut_rows[i].ood_calls_per_ep - auto_rows[i].ood_calls_per_ep).abs() < 1e-12,
                "arm {i} ood calls mismatch: {} vs {}",
                mut_rows[i].ood_calls_per_ep,
                auto_rows[i].ood_calls_per_ep
            );
        }
    }

    #[test]
    fn learned_basis_head_to_head_on_real_20_chunk_hand() {
        let cfg = BlackBoxHandBenchConfig::default();
        let learned = run_learned_basis_hand_probe(cfg.seed);
        let suite = HandBenchmarkSuite::generate(&cfg.to_hand_suite_config());
        let (babble_buffer, babble_calls) = build_shared_hand_babble_buffer(&cfg);
        let b4 = run_black_box_hand_arm(
            BlackBoxArm::B4AdaptiveSurrogate,
            &suite,
            &babble_buffer,
            babble_calls,
            &cfg,
        );

        // Also evaluate B4 babble-only (no slow-loop policy, no online updates) on the exact same
        // rest-pose starting state as LearnedSensoryBasis for an unconfounded basis comparison.
        let mut b4_eval_rng = SplitMix64::new(cfg.seed ^ 0xC0DE_55AA);
        let (base_rig, _hand) = RigState::build_articulated_hand(cfg.scale, Vec2::zero());
        let dummy_policy = Policy::new_factored_matched(
            base_rig.chunks.len(),
            base_rig.scaffold.guide_anchors.len(),
            &mut b4_eval_rng,
        );
        let mut b4_buf = babble_buffer.clone();
        let mut b4_idm = LearnedIdm::Surrogate(ChunkWorldSurrogate::new(&mut b4_eval_rng));
        b4_idm.train_from_buffer(
            &mut b4_buf,
            cfg.babble_batch_size,
            cfg.babble_train_steps,
            3e-3,
            2.0,
            &mut b4_eval_rng,
        );
        let mut b4_frozen_cfg = BlackBoxSolverConfig::for_arm(BlackBoxArm::B4AdaptiveSurrogate);
        b4_frozen_cfg.online_idm_updates = false;
        let hcfg = HomeostatConfig::default();
        let eval_b4_rest = |tasks: &[TaskSpec], rng: &mut SplitMix64| -> ProbeCategoryStats {
            let mut passes = 0usize;
            let mut seam_sum = 0.0;
            let mut col_sum = 0.0;
            let mut calls = 0.0;
            let mut accepted = 0usize;
            let mut rejected = 0usize;
            for t in tasks {
                let mut r = base_rig.clone();
                let res = run_episode_black_box(
                    &dummy_policy,
                    &mut r,
                    t,
                    &b4_frozen_cfg,
                    &hcfg,
                    Some(&b4_idm),
                    None,
                    false,
                    rng,
                );
                let audit = audit_rig_physics(&r, t);
                if audit.hard_pass {
                    passes += 1;
                }
                seam_sum += audit.mean_seam_gap;
                col_sum += audit.max_collision_pen;
                calls += res.verifier_calls as f64;
                accepted += res.accepted_steps;
                rejected += res.rejected_steps;
            }
            let n = tasks.len().max(1) as f64;
            ProbeCategoryStats {
                pass_pct: 100.0 * (passes as f64) / n,
                seam_clash: seam_sum / n,
                cross_collision: col_sum / n,
                mean_calls: calls / n,
                accepted,
                rejected,
            }
        };
        let b4r_splay = eval_b4_rest(&suite.splay_tests, &mut b4_eval_rng);
        let b4r_pinch = eval_b4_rest(&suite.pinch_tests, &mut b4_eval_rng);
        let b4r_grip = eval_b4_rest(&suite.grip_tests, &mut b4_eval_rng);
        let mut b4r_def = 0usize;
        for t in &suite.impossible_oversized {
            let mut r = base_rig.clone();
            let res = run_episode_black_box(
                &dummy_policy,
                &mut r,
                t,
                &b4_frozen_cfg,
                &hcfg,
                Some(&b4_idm),
                None,
                false,
                &mut b4_eval_rng,
            );
            if res.outcome.deferred {
                b4r_def += 1;
            }
        }
        let b4r_overall = (b4r_splay.pass_pct + b4r_pinch.pass_pct + b4r_grip.pass_pct) / 3.0;
        let b4r_calls = (b4r_splay.mean_calls + b4r_pinch.mean_calls + b4r_grip.mean_calls) / 3.0;
        let b4r_acc = b4r_splay.accepted + b4r_pinch.accepted + b4r_grip.accepted;
        let b4r_rej = b4r_splay.rejected + b4r_pinch.rejected + b4r_grip.rejected;
        let b4r_accept_pct = if b4r_acc + b4r_rej > 0 {
            100.0 * (b4r_acc as f64) / ((b4r_acc + b4r_rej) as f64)
        } else {
            100.0
        };
        let b4r_seam = (b4r_splay.seam_clash + b4r_pinch.seam_clash + b4r_grip.seam_clash) / 3.0;
        let b4r_col =
            (b4r_splay.cross_collision + b4r_pinch.cross_collision + b4r_grip.cross_collision)
                / 3.0;
        let b4r_defer_pct =
            100.0 * (b4r_def as f64) / (suite.impossible_oversized.len().max(1) as f64);

        println!("\n{}", format_learned_basis_hand_report(&learned));
        println!(
            "{:<28} | {:>5.1}% | {:>5.1}% | {:>5.1}% | {:>6.1}% | {:>8.1} | {:>6.1}% | {:>7.4} | {:>7.4} | {:>6.1}%",
            "B4 24-D (babble-only, rest)",
            b4r_splay.pass_pct,
            b4r_pinch.pass_pct,
            b4r_grip.pass_pct,
            b4r_overall,
            b4r_calls,
            b4r_accept_pct,
            b4r_seam,
            b4r_col,
            b4r_defer_pct
        );
        println!(
            "{:<28} | {:>5.1}% | {:>5.1}% | {:>5.1}% | {:>6.1}% | {:>8.1} | {:>6.1}% | {:>7.4} | {:>7.4} | {:>6.1}%",
            "B4 24-D (full trained arm)",
            b4.splay_pass_pct,
            b4.pinch_pass_pct,
            b4.grip_pass_pct,
            b4.overall_pass_pct,
            b4.mean_verifier_calls,
            b4.accept_rate_pct,
            b4.mean_seam_clash,
            b4.mean_cross_collision,
            b4.deferral_honesty_pct
        );

        assert_eq!(learned.state_dim, PROBE_RAW_STATE_DIM);
        assert_eq!(learned.action_dim, ACTION_DIM);
        assert!(learned.one_step_val_mae.is_finite());
        assert!(learned.mean_verifier_calls > 0.0);
        assert!(learned.overall_pass_pct.is_finite());
        assert!(learned.deferral_honesty_pct.is_finite());
    }
}
