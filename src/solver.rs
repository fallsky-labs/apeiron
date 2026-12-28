use crate::curriculum::CurriculumFeedback;
use crate::homeostat::{HomeostatConfig, HomeostatState, Regime};
use crate::idm::{ChunkFrame, LearnedIdm, LoopSchedule, TransitionBuffer};
use crate::math::{SplitMix64, Vec2};
use crate::mutator::{AutonomyEpisode, AutonomyEvent, EpisodeSource, SelfLimitingCurriculum};
use crate::policy::{
    CapacityStatus, ConsolidatedTrace, ConsolidationBuffer, ConsolidationConfig, Policy,
    SleepConsolidationConfig, SleepCycleReport,
};
use crate::rig::{RigState, TaskSpec};
use crate::senses::{
    evaluate_senses, BlackBoxReport, BlackBoxVerifier, SenseReport, SenseSwitches, SenseWeights,
};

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
                fast_lr: 0.018,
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

/// Purely geometric Position-Based Dynamics (PBD) skeletal seam, bone-length, and
/// mechanical joint-stop projection. Uses ONLY `rig.ties`, `chunk.target_len`, and
/// `rig.scaffold.root_pin` (zero TaskSpec inputs, zero verifier calls, zero sense gradients).
fn project_kinematic_seams(rig: &mut RigState, iterations: usize) {
    use crate::math::wrap_angle;
    use crate::rig::ChunkEnd;

    let root = rig.scaffold.root_pin;
    for _ in 0..iterations {
        if !rig.chunks.is_empty() {
            rig.chunks[0].anchor_a = root;
        }
        // 1. Bone length preservation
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
        // 2. Overlap tie-point seam closure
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
        // 3. Gentle mechanical joint-angle stop projection (rig anatomy only)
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
        // 4. Gentle rigid-body self-collision exclusion between the rig's own bones
        //    (uses ONLY rig geometry & CollisionRule; zero TaskSpec / external object access).
        {
            use crate::math::closest_points_segments;
            use crate::rig::CollisionRule;
            let n = rig.chunks.len();
            for i in 0..n {
                for j in (i + 1)..n {
                    let CollisionRule::Collide { extra_margin, .. } = rig.collision_rule(i, j)
                    else {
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
        }
        if !rig.chunks.is_empty() {
            rig.chunks[0].anchor_a = root;
        }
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
#[allow(clippy::too_many_arguments)]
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

    if !buffer.is_empty() && (episode_idx + 1).is_multiple_of(vcfg.consolidate_every) {
        let refresh_fisher =
            vcfg.use_ewc && (episode_idx + 1).is_multiple_of(vcfg.fisher_refresh_every);
        let loss =
            policy.slow_consolidate_from_buffer(buffer, ccfg, vcfg.use_ewc, refresh_fisher, rng);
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
    let to_target = neutral_task
        .intent
        .primary_focus_pos(root + Vec2::new(0.0, rig.total_target_len * 0.6))
        - root;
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
    oracle_cfg.fast_lr = 0.012;

    let hcfg = HomeostatConfig::default();
    let mut homeo = HomeostatState::new();
    for _ in 0..oracle_cfg.max_fast_steps {
        step_fast_loop(&mut rig, &neutral_task, &oracle_cfg, &mut homeo, &hcfg, rng);
    }
    homeo.revert_to_best(&mut rig);
    sync_scaffold_to_chunks(&mut rig);
    rig
}

// ============================================================================
// Black-Box Fast-Loop Solver (B0-B4: Trust-Region IDM + SPSA + Surprise Replay)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlackBoxArm {
    B0AnalyticalOracle,
    B1BlackBoxSpsa,
    B2FrozenBabblingIdm,
    B3AdaptiveDirectIdm,
    B4AdaptiveSurrogate,
}

impl BlackBoxArm {
    pub fn name(self) -> &'static str {
        match self {
            Self::B0AnalyticalOracle => "B0 Analytical Oracle (V4)",
            Self::B1BlackBoxSpsa => "B1 Black-Box SPSA",
            Self::B2FrozenBabblingIdm => "B2 Frozen Babbling IDM",
            Self::B3AdaptiveDirectIdm => "B3 Adaptive Direct IDM",
            Self::B4AdaptiveSurrogate => "B4 Adaptive Surrogate",
        }
    }

    pub fn uses_analytical_grads(self) -> bool {
        matches!(self, Self::B0AnalyticalOracle)
    }

    pub fn all() -> [Self; 5] {
        [
            Self::B0AnalyticalOracle,
            Self::B1BlackBoxSpsa,
            Self::B2FrozenBabblingIdm,
            Self::B3AdaptiveDirectIdm,
            Self::B4AdaptiveSurrogate,
        ]
    }
}

#[derive(Clone, Debug)]
pub struct BlackBoxSolverConfig {
    pub arm: BlackBoxArm,
    pub max_fast_steps: usize,
    pub training_max_budget: usize,
    pub sense_switches: SenseSwitches,
    pub sense_weights: SenseWeights,

    // Dory 2.0 self-speculative verification controls
    pub enable_self_speculative: bool,
    pub active_chunk_strain_threshold: f64,
    pub speculative_seam_threshold: f64,
    pub speculative_include_neighbors: bool,
    pub speculative_fallback_top_k: usize,

    // Trust-region step gating for learned IDM / Surrogate (B2-B4)
    pub step_scale: f64,
    pub min_trust_scale: f64,
    pub max_trust_scale: f64,
    pub trust_grow: f64,
    pub trust_shrink: f64,
    pub refine_accept_slack: f64,
    pub perturb_accept_slack: f64,
    pub idm_momentum_frac: f64,
    pub max_step_norm: f64,
    pub perturb_noise: f64,
    pub scaffold_relax_lr: f64,

    // 2-point SPSA parameters (B1)
    pub spsa_c0: f64,
    pub spsa_lr: f64,

    // Online surprise-prioritized IDM co-adaptation (B3-B4)
    pub online_idm_updates: bool,
    pub idm_train_every: usize,
    pub idm_batch_size: usize,
    pub idm_grad_steps: usize,
    pub idm_lr: f64,
    pub idm_max_grad_norm: f64,

    // Slow-loop Tree-BPTT + EWC policy consolidation
    pub use_slow_consolidation: bool,
    pub use_ewc: bool,
    pub consolidate_every: usize,
    pub fisher_refresh_every: usize,
}

impl BlackBoxSolverConfig {
    pub fn for_arm(arm: BlackBoxArm) -> Self {
        let online = matches!(
            arm,
            BlackBoxArm::B3AdaptiveDirectIdm | BlackBoxArm::B4AdaptiveSurrogate
        );
        let step_scale = match arm {
            BlackBoxArm::B4AdaptiveSurrogate => 0.50,
            _ => 0.38,
        };

        Self {
            arm,
            max_fast_steps: 120,
            training_max_budget: 120,
            sense_switches: SenseSwitches {
                kinematic: true,
                physics: true,
                visual_style: true,
                satisficing_region: true,
            },
            sense_weights: SenseWeights::default(),
            enable_self_speculative: matches!(
                arm,
                BlackBoxArm::B3AdaptiveDirectIdm | BlackBoxArm::B4AdaptiveSurrogate
            ),
            active_chunk_strain_threshold: 0.04,
            speculative_seam_threshold: 0.02,
            speculative_include_neighbors: true,
            speculative_fallback_top_k: 4,
            step_scale,
            min_trust_scale: 0.12,
            max_trust_scale: 1.15,
            trust_grow: 1.15,
            trust_shrink: 0.60,
            refine_accept_slack: 0.015,
            perturb_accept_slack: 0.35,
            idm_momentum_frac: 0.30,
            max_step_norm: 0.16,
            perturb_noise: 0.055,
            scaffold_relax_lr: 0.08,
            spsa_c0: 0.018,
            spsa_lr: 0.010,
            online_idm_updates: online,
            idm_train_every: 4,
            idm_batch_size: 32,
            idm_grad_steps: 4,
            idm_lr: 8.0e-4,
            idm_max_grad_norm: 2.0,
            use_slow_consolidation: true,
            use_ewc: true,
            consolidate_every: 6,
            fisher_refresh_every: 24,
        }
    }

    /// Matching hand-tuned V4 analytical config used strictly for B0AnalyticalOracle.
    pub fn to_b0_analytical_config(&self) -> VariantConfig {
        let mut cfg = VariantConfig::for_variant(AblationVariant::V4FullHomeostatic);
        cfg.max_fast_steps = self.max_fast_steps;
        cfg.fast_lr = 0.014;
        cfg.max_step_norm = self.max_step_norm;
        cfg.perturb_noise = self.perturb_noise;
        cfg.scaffold_relax_lr = self.scaffold_relax_lr;
        cfg.consolidate_every = self.consolidate_every;
        cfg.fisher_refresh_every = self.fisher_refresh_every;
        cfg
    }
}

#[derive(Clone, Debug)]
pub struct BlackBoxEpisodeOutcome {
    pub outcome: EpisodeOutcome,
    pub verifier_calls: usize,
    pub accepted_steps: usize,
    pub rejected_steps: usize,
    pub transitions_logged: usize,
    pub draft_accepted_at_tick_zero: bool,
    pub idm_chunk_evals: usize,
    pub idm_chunks_possible: usize,
}

impl BlackBoxEpisodeOutcome {
    /// Percentage of chunk IDM forward passes avoided via self-speculative sparsity.
    pub fn idm_chunk_skip_pct(&self) -> f64 {
        if self.draft_accepted_at_tick_zero {
            return 100.0;
        }
        if self.idm_chunks_possible == 0 {
            return 0.0;
        }
        let skipped = self
            .idm_chunks_possible
            .saturating_sub(self.idm_chunk_evals);
        100.0 * (skipped as f64) / (self.idm_chunks_possible as f64)
    }
}

/// Structured output of one sparse black-box IDM tick.
#[derive(Clone, Debug)]
pub struct IdmStepResult {
    pub report: BlackBoxReport,
    pub regime: Regime,
    pub accepted: bool,
    pub transitions_logged: usize,
    pub idm_chunk_evals: usize,
}

#[inline]
fn rademacher_vec2(rng: &mut SplitMix64) -> Vec2 {
    let bits = rng.next_u64();
    let x = if (bits & 1) == 0 { 1.0 } else { -1.0 };
    let y = if (bits & 2) == 0 { 1.0 } else { -1.0 };
    Vec2::new(x, y)
}

/// One fast-loop tick of 2-point SPSA zero-order optimization under `HomeostatState`
/// (costs 3 black-box verifier calls on Refine/Perturb ticks, 1 call on MacroReset).
#[allow(clippy::too_many_arguments)]
pub fn step_fast_loop_spsa(
    rig: &mut RigState,
    task: &TaskSpec,
    tick_idx: usize,
    verifier: &mut BlackBoxVerifier,
    current_report: &BlackBoxReport,
    bcfg: &BlackBoxSolverConfig,
    homeo: &mut HomeostatState,
    hcfg: &HomeostatConfig,
    rng: &mut SplitMix64,
) -> (BlackBoxReport, Regime, bool) {
    let telemetry = current_report.to_homeostat_telemetry();
    HomeostatState::update_chunk_strains(rig, &telemetry, task.style.eps_tol, hcfg);

    let mut active_report_owned: Option<BlackBoxReport> = None;
    let regime = homeo.tick(rig, &telemetry, hcfg);
    if homeo.revert_recommended {
        homeo.revert_to_best(rig);
        active_report_owned = Some(verifier.evaluate(rig, task));
    }
    let active_report = active_report_owned.as_ref().unwrap_or(current_report);

    match regime {
        Regime::Refine | Regime::Perturb => {
            let n = rig.chunks.len();
            let c_k = bcfg.spsa_c0 / ((tick_idx + 1) as f64).powf(0.101);

            let mut delta_a = Vec::with_capacity(n);
            let mut delta_b = Vec::with_capacity(n);
            let mut rig_plus = rig.clone();
            let mut rig_minus = rig.clone();

            for i in 0..n {
                let da = if i == 0 {
                    Vec2::zero()
                } else {
                    rademacher_vec2(rng)
                };
                let db = rademacher_vec2(rng);
                delta_a.push(da);
                delta_b.push(db);

                rig_plus.chunks[i].anchor_a += da * c_k;
                rig_plus.chunks[i].anchor_b += db * c_k;
                rig_minus.chunks[i].anchor_a -= da * c_k;
                rig_minus.chunks[i].anchor_b -= db * c_k;
            }
            rig_plus.chunks[0].anchor_a = rig.scaffold.root_pin;
            rig_minus.chunks[0].anchor_a = rig.scaffold.root_pin;

            let v_plus = verifier.evaluate(&rig_plus, task).v_total;
            let v_minus = verifier.evaluate(&rig_minus, task).v_total;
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
                let ga = delta_a[i] * slope;
                let gb = delta_b[i] * slope;

                let mut next_mom_a = chunk.mom_a * damping - ga * lr;
                let mut next_mom_b = chunk.mom_b * damping - gb * lr;
                if noise_scale > 0.0 {
                    next_mom_a += rng.gaussian_vec2(noise_scale * gate);
                    next_mom_b += rng.gaussian_vec2(noise_scale * gate);
                }

                chunk.mom_a = clamp_vec_norm(next_mom_a, bcfg.max_step_norm);
                chunk.mom_b = clamp_vec_norm(next_mom_b, bcfg.max_step_norm);
                chunk.anchor_a += chunk.mom_a;
                chunk.anchor_b += chunk.mom_b;
            }
            cand.chunks[0].anchor_a = cand.scaffold.root_pin;
            cand.chunks[0].mom_a = Vec2::zero();

            // Zero-gradient skeletal continuity projection (Position-Based Dynamics on rig ties
            // and bone lengths only — reads zero TaskSpec / verifier gradients). Propagates tip
            // IDM pulls smoothly up the finger tree without tearing overlap seams.
            project_kinematic_seams(&mut cand, 4);

            if bcfg.scaffold_relax_lr > 0.0 {
                for (cid, anchor) in &mut cand.scaffold.guide_anchors {
                    let mid = cand.chunks[*cid].midpoint();
                    *anchor += (mid - *anchor) * bcfg.scaffold_relax_lr;
                }
            }

            let cand_report = verifier.evaluate(&cand, task);
            let slack = if regime == Regime::Perturb {
                bcfg.perturb_accept_slack
            } else {
                bcfg.refine_accept_slack * 2.0
            };

            if cand_report.v_total <= active_report.v_total + slack {
                *rig = cand;
                (cand_report, regime, true)
            } else {
                for chunk in &mut rig.chunks {
                    chunk.mom_a = Vec2::zero();
                    chunk.mom_b = Vec2::zero();
                }
                (active_report.clone(), regime, false)
            }
        }
        Regime::MacroReset => {
            homeo.apply_macro_reset(rig, hcfg, rng);
            let next_report = verifier.evaluate(rig, task);
            (next_report, regime, true)
        }
        Regime::Consolidate | Regime::Defer => (active_report.clone(), regime, false),
    }
}

/// Select which chunks require B3/B4 IDM forward passes on this tick.
/// Returns `(active_mask, used_thin_residual_fallback)`.
pub fn select_high_strain_chunks(
    rig: &RigState,
    report: &BlackBoxReport,
    regime: Regime,
    bcfg: &BlackBoxSolverConfig,
) -> (Vec<bool>, bool) {
    let n = rig.chunks.len();
    if !bcfg.enable_self_speculative || regime == Regime::Perturb {
        return (vec![true; n], false);
    }

    let mut active = vec![false; n];
    let seam_thr = bcfg.speculative_seam_threshold;

    for (i, (chunk, diff)) in rig.chunks.iter().zip(&report.chunk_diffs).enumerate() {
        let high_strain = chunk.local_strain >= bcfg.active_chunk_strain_threshold;
        let seam_torn =
            diff.prox_seam_gap.norm() > seam_thr || diff.dist_seam_gap.norm() > seam_thr;
        let active_contact = diff.collision_pen > 1e-4;
        let active_intent = diff.reach_delta.norm() > seam_thr
            || diff.grip_shell_err.abs() > seam_thr
            || diff.closure_vec.norm() > seam_thr
            || diff.parent_angle_ovf.abs() > seam_thr
            || diff.len_error.abs() > seam_thr
            || diff.parent_torque_ovf.abs() > seam_thr
            || diff.com_offset_x.abs() > seam_thr;

        if high_strain || seam_torn || active_contact || active_intent {
            active[i] = true;
        }
    }

    if bcfg.speculative_include_neighbors {
        let seed = active.clone();
        // Propagate activation up the kinematic ancestor chain so active fingers can
        // articulate their proximal/metacarpal joints while idle sibling fingers stay skipped.
        for (i, &is_act) in seed.iter().enumerate() {
            if !is_act {
                continue;
            }
            let mut cur = i;
            while let Some(parent) = rig.parent_chunk[cur] {
                active[parent] = true;
                cur = parent;
            }
        }
        for tie in &rig.ties {
            if !(seed[tie.chunk_a] || seed[tie.chunk_b]) {
                continue;
            }
            let gap = (rig.chunks[tie.chunk_a].end(tie.end_a)
                - rig.chunks[tie.chunk_b].end(tie.end_b))
            .norm();
            if gap > seam_thr {
                active[tie.chunk_a] = true;
                active[tie.chunk_b] = true;
            }
        }
    }

    if report.excess_error > 0.0 && !active.iter().any(|&a| a) && n > 0 {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| report.chunk_violations[b].total_cmp(&report.chunk_violations[a]));
        let k = bcfg.speculative_fallback_top_k.min(n).max(1);
        for &idx in order.iter().take(k) {
            active[idx] = true;
        }
        return (active, true);
    }

    (active, false)
}

#[allow(clippy::too_many_arguments)]
pub fn step_fast_loop_idm(
    rig: &mut RigState,
    task: &TaskSpec,
    schedule: LoopSchedule,
    verifier: &mut BlackBoxVerifier,
    current_report: &BlackBoxReport,
    idm: &LearnedIdm,
    online_buffer: Option<&mut TransitionBuffer>,
    trust_scale: &mut f64,
    bcfg: &BlackBoxSolverConfig,
    homeo: &mut HomeostatState,
    hcfg: &HomeostatConfig,
    rng: &mut SplitMix64,
) -> IdmStepResult {
    let mut reject_ema = 0.0;
    step_fast_loop_idm_adaptive(
        rig,
        task,
        schedule,
        verifier,
        current_report,
        idm,
        online_buffer,
        trust_scale,
        &mut reject_ema,
        bcfg,
        homeo,
        hcfg,
        rng,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn step_fast_loop_idm_adaptive(
    rig: &mut RigState,
    task: &TaskSpec,
    schedule: LoopSchedule,
    verifier: &mut BlackBoxVerifier,
    current_report: &BlackBoxReport,
    idm: &LearnedIdm,
    online_buffer: Option<&mut TransitionBuffer>,
    trust_scale: &mut f64,
    reject_ema: &mut f64,
    bcfg: &BlackBoxSolverConfig,
    homeo: &mut HomeostatState,
    hcfg: &HomeostatConfig,
    rng: &mut SplitMix64,
) -> IdmStepResult {
    let telemetry = current_report.to_homeostat_telemetry();
    HomeostatState::update_chunk_strains(rig, &telemetry, task.style.eps_tol, hcfg);

    let mut active_report_owned: Option<BlackBoxReport> = None;
    let regime = homeo.tick(rig, &telemetry, hcfg);
    if homeo.revert_recommended {
        homeo.revert_to_best(rig);
        *trust_scale = bcfg.step_scale;
        *reject_ema = 0.0;
        active_report_owned = Some(verifier.evaluate(rig, task));
    }
    let active_report = active_report_owned.as_ref().unwrap_or(current_report);

    match regime {
        Regime::Refine | Regime::Perturb => {
            let (active_mask, used_thin_fallback) =
                select_high_strain_chunks(rig, active_report, regime, bcfg);
            let (proposed, idm_chunk_evals) = idm.propose_chunk_steps_masked_with_damping(
                rig,
                active_report,
                schedule,
                &active_mask,
                *reject_ema,
            );

            let base_damping = bcfg.idm_momentum_frac * homeo.momentum_damping(hcfg);
            let noise_scale = if regime == Regime::Perturb {
                bcfg.perturb_noise
            } else {
                0.0
            };

            let mut cand = rig.clone();
            let mut proposed_deltas = vec![(Vec2::zero(), Vec2::zero()); cand.chunks.len()];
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
                if used_thin_fallback || chunk.local_strain < bcfg.active_chunk_strain_threshold {
                    homeo_gate = homeo_gate.max(0.30);
                }
                let eff_scale = (*trust_scale) * homeo_gate;

                let ma_loc = frame.world_to_local(chunk.mom_a);
                let mb_loc = frame.world_to_local(chunk.mom_b);
                let gated_mom_a = frame.local_to_world(Vec2::new(
                    ma_loc.x * prop.gate_local[0],
                    ma_loc.y * prop.gate_local[1],
                ));
                let gated_mom_b = frame.local_to_world(Vec2::new(
                    mb_loc.x * prop.gate_local[2],
                    mb_loc.y * prop.gate_local[3],
                ));

                let mut step_a = gated_mom_a * base_damping + prop.delta_a * eff_scale;
                let mut step_b = gated_mom_b * base_damping + prop.delta_b * eff_scale;

                if noise_scale > 0.0 {
                    let g_a = 0.5 * (prop.gate_local[0] + prop.gate_local[1]);
                    let g_b = 0.5 * (prop.gate_local[2] + prop.gate_local[3]);
                    step_a += rng.gaussian_vec2(noise_scale * homeo_gate * g_a);
                    step_b += rng.gaussian_vec2(noise_scale * homeo_gate * g_b);
                }

                chunk.mom_a = clamp_vec_norm(step_a, bcfg.max_step_norm);
                chunk.mom_b = clamp_vec_norm(step_b, bcfg.max_step_norm);
                proposed_deltas[i] = (chunk.mom_a, chunk.mom_b);
                if i > 0 {
                    chunk.anchor_a += chunk.mom_a;
                }
                chunk.anchor_b += chunk.mom_b;
            }
            cand.chunks[0].anchor_a = cand.scaffold.root_pin;
            cand.chunks[0].mom_a = Vec2::zero();

            // Zero-gradient skeletal continuity projection (2 PBD iters preserve tight seams
            // while letting distal fingertip rays finish wrapping onto grip shells).
            project_kinematic_seams(&mut cand, 2);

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

            // NeDO-inspired black-box Divide-and-Truncate (DAT): when a full step overshoots
            // a contact/seam boundary, bisect once to alpha = 0.45 inside the trust region
            // (counting the extra verifier.evaluate call honestly).
            let mut chosen_rig = cand;
            let mut chosen_report = cand_report;
            let mut accepted = full_accepted;
            let mut used_dat_half = false;

            if !full_accepted
                && regime == Regime::Refine
                && chosen_report.v_total <= active_report.v_total + 1.5
            {
                const DAT_TRUNC_ALPHA: f64 = 0.45;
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
                project_kinematic_seams(&mut cand_half, 2);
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

            let mut logged = 0usize;
            if accepted {
                if let Some(buf) = online_buffer {
                    let before_len = buf.len();
                    idm.record_step_scheduled_into_buffer(
                        rig,
                        active_report,
                        &chosen_rig,
                        &chosen_report,
                        schedule,
                        false,
                        buf,
                        rng,
                    );
                    logged = buf.len().saturating_sub(before_len).max(idm_chunk_evals);
                }
            }

            if accepted {
                *rig = chosen_rig;
                *reject_ema = idm.update_reject_ema(*reject_ema, 0.0);
                if used_dat_half {
                    // Gently contract trust scale on truncated accept to break limit cycles.
                    *trust_scale = (*trust_scale * 0.78).max(bcfg.min_trust_scale);
                } else {
                    *trust_scale = (*trust_scale * bcfg.trust_grow).min(bcfg.max_trust_scale);
                }
                IdmStepResult {
                    report: chosen_report,
                    regime,
                    accepted: true,
                    transitions_logged: logged,
                    idm_chunk_evals,
                }
            } else {
                for chunk in &mut rig.chunks {
                    chunk.mom_a = Vec2::zero();
                    chunk.mom_b = Vec2::zero();
                }
                *trust_scale = (*trust_scale * bcfg.trust_shrink).max(bcfg.min_trust_scale);
                *reject_ema = idm.update_reject_ema(*reject_ema, 1.0);
                IdmStepResult {
                    report: active_report.clone(),
                    regime,
                    accepted: false,
                    transitions_logged: logged,
                    idm_chunk_evals,
                }
            }
        }
        Regime::MacroReset => {
            homeo.apply_macro_reset(rig, hcfg, rng);
            *trust_scale = bcfg.step_scale;
            *reject_ema = 0.0;
            let next_report = verifier.evaluate(rig, task);
            IdmStepResult {
                report: next_report,
                regime,
                accepted: true,
                transitions_logged: 0,
                idm_chunk_evals: 0,
            }
        }
        Regime::Consolidate | Regime::Defer => IdmStepResult {
            report: active_report.clone(),
            regime,
            accepted: false,
            transitions_logged: 0,
            idm_chunk_evals: 0,
        },
    }
}

/// Run a full episode for any of the 5 B0-B4 arms, returning exact metrics & verifier call counts.
#[allow(clippy::too_many_arguments)]
pub fn run_episode_black_box(
    policy: &Policy,
    rig: &mut RigState,
    task: &TaskSpec,
    bcfg: &BlackBoxSolverConfig,
    hcfg: &HomeostatConfig,
    idm: Option<&LearnedIdm>,
    mut online_buffer: Option<&mut TransitionBuffer>,
    use_policy_init: bool,
    rng: &mut SplitMix64,
) -> BlackBoxEpisodeOutcome {
    // B0: Analytical gradient oracle reference (counts 1 oracle call per evaluate_senses tick).
    if bcfg.arm == BlackBoxArm::B0AnalyticalOracle {
        let vcfg = bcfg.to_b0_analytical_config();
        let rest_clone = rig.clone();
        if use_policy_init {
            let outcome = run_episode(policy, rig, task, &vcfg, hcfg, rng);
            let ticks = outcome.total_ticks;
            let calls = 1 + ticks;
            return BlackBoxEpisodeOutcome {
                outcome,
                verifier_calls: calls,
                accepted_steps: ticks,
                rejected_steps: 0,
                transitions_logged: 0,
                draft_accepted_at_tick_zero: false,
                idm_chunk_evals: 0,
                idm_chunks_possible: 0,
            };
        } else {
            let mut probe = rest_clone.clone();
            policy.predict_into_rig(&mut probe, task);
            let full_sw = SenseSwitches {
                kinematic: true,
                physics: true,
                visual_style: true,
                satisficing_region: false,
            };
            let init_err = evaluate_senses(&probe, task, full_sw, &SenseWeights::default()).v_total;

            let mut homeo = HomeostatState::new();
            let mut steps_cvg = None;
            let mut total_ticks = 0usize;
            let mut final_regime = Regime::Refine;
            for tick in 0..vcfg.max_fast_steps {
                total_ticks = tick + 1;
                let (rep, reg) = step_fast_loop(rig, task, &vcfg, &mut homeo, hcfg, rng);
                final_regime = reg;
                if steps_cvg.is_none() && rep.excess_error == 0.0 {
                    steps_cvg = Some(tick);
                }
                if reg == Regime::Consolidate || reg == Regime::Defer {
                    break;
                }
            }
            if final_regime != Regime::Consolidate {
                homeo.revert_to_best(rig);
            }
            let final_rep = evaluate_senses(rig, task, vcfg.sense_switches, &vcfg.sense_weights);
            let final_full = evaluate_senses(rig, task, full_sw, &SenseWeights::default()).v_total;
            let deferred = final_regime == Regime::Defer;
            let ready =
                !deferred && (final_regime == Regime::Consolidate || final_rep.excess_error == 0.0);
            if ready {
                sync_scaffold_to_chunks(rig);
            }
            return BlackBoxEpisodeOutcome {
                outcome: EpisodeOutcome {
                    initial_full_error: init_err,
                    final_full_error: final_full,
                    final_excess_error: final_rep.excess_error,
                    steps_to_converge: steps_cvg.unwrap_or(vcfg.max_fast_steps),
                    total_ticks,
                    resets_fired: homeo.resets,
                    peak_progress: homeo.peak_progress,
                    final_regime,
                    entered_region: steps_cvg.is_some() || final_rep.excess_error == 0.0,
                    deferred,
                    consolidated_ready: ready,
                },
                verifier_calls: 1 + total_ticks,
                accepted_steps: total_ticks,
                rejected_steps: 0,
                transitions_logged: 0,
                draft_accepted_at_tick_zero: false,
                idm_chunk_evals: 0,
                idm_chunks_possible: 0,
            };
        }
    }

    // B1-B4: Strictly non-differentiable black-box verifier loop.
    let mut verifier = BlackBoxVerifier::new(bcfg.sense_switches, bcfg.sense_weights);

    // 1. Run slow-loop residual policy as a 1-call draft (single verifier query, zero redundancy).
    //    If an out-of-distribution slow draft severely violates skeletal kinematics, query the
    //    clean anatomical rest pose (counting the extra verifier call honestly) and fall back.
    let (initial_full_error, mut current_report) = if use_policy_init {
        let rest_pose = rig.clone();
        policy.predict_into_rig(rig, task);
        let draft_rep = verifier.evaluate(rig, task);
        const DRAFT_KIN_FALLBACK_THRESH: f64 = 2.0;
        if bcfg.enable_self_speculative && draft_rep.v_kinematic > DRAFT_KIN_FALLBACK_THRESH {
            let rest_rep = verifier.evaluate(&rest_pose, task);
            if rest_rep.v_kinematic + 0.5 < draft_rep.v_kinematic {
                *rig = rest_pose;
                (draft_rep.v_total, rest_rep)
            } else {
                (draft_rep.v_total, draft_rep)
            }
        } else {
            (draft_rep.v_total, draft_rep)
        }
    } else {
        let mut probe = rig.clone();
        policy.predict_into_rig(&mut probe, task);
        let full_sw = SenseSwitches {
            kinematic: true,
            physics: true,
            visual_style: true,
            satisficing_region: false,
        };
        let init_err = evaluate_senses(&probe, task, full_sw, &SenseWeights::default()).v_total;
        let start_rep = verifier.evaluate(rig, task);
        (init_err, start_rep)
    };

    // 2. Dory 2.0 Self-Speculative Tick-0 Halt
    if bcfg.enable_self_speculative && current_report.excess_error == 0.0 {
        sync_scaffold_to_chunks(rig);
        return BlackBoxEpisodeOutcome {
            outcome: EpisodeOutcome {
                initial_full_error,
                final_full_error: current_report.v_total,
                final_excess_error: 0.0,
                steps_to_converge: 0,
                total_ticks: 0,
                resets_fired: 0,
                peak_progress: 0.0,
                final_regime: Regime::Consolidate,
                entered_region: true,
                deferred: false,
                consolidated_ready: true,
            },
            verifier_calls: verifier.call_count(),
            accepted_steps: 0,
            rejected_steps: 0,
            transitions_logged: 0,
            draft_accepted_at_tick_zero: true,
            idm_chunk_evals: 0,
            idm_chunks_possible: 0,
        };
    }

    // 3. Fast-loop refinement on unresolved high-strain chunks
    let mut homeo = HomeostatState::new();
    let mut trust_scale = bcfg.step_scale;
    let mut reject_ema = 0.0_f64;
    let mut steps_to_converge: Option<usize> = None;
    let mut total_ticks = 0usize;
    let mut final_regime = Regime::Refine;
    let mut accepted_steps = 0usize;
    let mut rejected_steps = 0usize;
    let mut transitions_logged = 0usize;
    let mut idm_chunk_evals = 0usize;
    let mut idm_chunks_possible = 0usize;

    let max_budget = bcfg.training_max_budget.max(bcfg.max_fast_steps).max(1);
    let mut phase_tick = 0usize;
    let mut phase_budget = bcfg.max_fast_steps.max(1);

    for tick in 0..bcfg.max_fast_steps {
        total_ticks = tick + 1;
        if steps_to_converge.is_none() && current_report.excess_error == 0.0 {
            steps_to_converge = Some(tick);
        }

        let schedule = LoopSchedule::new(phase_tick, phase_budget, max_budget);

        let (next_report, regime, accepted, logged, step_evals) = match bcfg.arm {
            BlackBoxArm::B1BlackBoxSpsa => {
                let (r, reg, acc) = step_fast_loop_spsa(
                    rig,
                    task,
                    tick,
                    &mut verifier,
                    &current_report,
                    bcfg,
                    &mut homeo,
                    hcfg,
                    rng,
                );
                (r, reg, acc, 0, 0)
            }
            BlackBoxArm::B2FrozenBabblingIdm
            | BlackBoxArm::B3AdaptiveDirectIdm
            | BlackBoxArm::B4AdaptiveSurrogate => {
                let model = idm.expect("B2-B4 arms require a LearnedIdm instance");
                let buf_opt = if bcfg.online_idm_updates {
                    online_buffer.as_deref_mut()
                } else {
                    None
                };
                let step = step_fast_loop_idm_adaptive(
                    rig,
                    task,
                    schedule,
                    &mut verifier,
                    &current_report,
                    model,
                    buf_opt,
                    &mut trust_scale,
                    &mut reject_ema,
                    bcfg,
                    &mut homeo,
                    hcfg,
                    rng,
                );
                (
                    step.report,
                    step.regime,
                    step.accepted,
                    step.transitions_logged,
                    step.idm_chunk_evals,
                )
            }
            BlackBoxArm::B0AnalyticalOracle => unreachable!(),
        };

        final_regime = regime;
        transitions_logged += logged;
        if regime == Regime::Refine || regime == Regime::Perturb {
            if accepted {
                accepted_steps += 1;
            } else {
                rejected_steps += 1;
            }
            if !matches!(bcfg.arm, BlackBoxArm::B1BlackBoxSpsa) {
                idm_chunk_evals += step_evals;
                idm_chunks_possible += rig.chunks.len();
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

        if bcfg.enable_self_speculative
            && current_report.excess_error == 0.0
            && final_regime != Regime::Defer
        {
            if let Some(prev_e) = homeo.prev_excess_error {
                let final_delta = (prev_e / (prev_e + hcfg.e0)).clamp(0.0, 1.0);
                let next_p = (1.0 - hcfg.alpha_p) * homeo.progress + hcfg.alpha_p * final_delta;
                homeo.peak_progress = homeo.peak_progress.max(next_p);
            }
            final_regime = Regime::Consolidate;
            break;
        }

        if regime == Regime::Consolidate || regime == Regime::Defer {
            break;
        }
    }

    let final_bb = if final_regime != Regime::Consolidate
        && homeo.best_error + 1e-12 < current_report.excess_error
    {
        homeo.revert_to_best(rig);
        verifier.evaluate(rig, task)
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

    BlackBoxEpisodeOutcome {
        outcome: EpisodeOutcome {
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
        verifier_calls: verifier.call_count(),
        accepted_steps,
        rejected_steps,
        transitions_logged,
        draft_accepted_at_tick_zero: false,
        idm_chunk_evals,
        idm_chunks_possible,
    }
}

/// Periodic online surprise-prioritized IDM training + slow-loop Tree-BPTT/EWC consolidation.
#[allow(clippy::too_many_arguments)]
pub fn maybe_update_black_box_learners(
    episode_idx: usize,
    policy: &mut Policy,
    rig: &RigState,
    task: &TaskSpec,
    outcome: &EpisodeOutcome,
    bcfg: &BlackBoxSolverConfig,
    ccfg: &ConsolidationConfig,
    policy_buffer: &mut ConsolidationBuffer,
    idm: Option<&mut LearnedIdm>,
    idm_buffer: Option<&mut TransitionBuffer>,
    rng: &mut SplitMix64,
) -> bool {
    if bcfg.online_idm_updates && (episode_idx + 1).is_multiple_of(bcfg.idm_train_every) {
        if let (Some(model), Some(buf)) = (idm, idm_buffer) {
            if !buf.is_empty() {
                model.train_from_buffer(
                    buf,
                    bcfg.idm_batch_size,
                    bcfg.idm_grad_steps,
                    bcfg.idm_lr,
                    bcfg.idm_max_grad_norm,
                    rng,
                );
            }
        }
    }

    if !bcfg.use_slow_consolidation {
        return false;
    }

    if outcome.consolidated_ready {
        policy_buffer.push(ConsolidatedTrace::from_rig(
            task,
            rig,
            outcome.peak_progress,
        ));
    }

    if !policy_buffer.is_empty() && (episode_idx + 1).is_multiple_of(bcfg.consolidate_every) {
        let refresh_fisher =
            bcfg.use_ewc && (episode_idx + 1).is_multiple_of(bcfg.fisher_refresh_every);
        policy.slow_consolidate_from_buffer(policy_buffer, ccfg, bcfg.use_ewc, refresh_fisher, rng);
        true
    } else {
        false
    }
}

// ============================================================================
// Wake/Sleep Plasticity Pendulum Controller
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PendulumPhase {
    /// Slow core strictly frozen; fast IDM & episodic Wake buffer absorb novel discoveries.
    Wake,
    /// Zero external calls; offline surprise-replay depth distillation + Fisher consolidation.
    Sleep,
}

#[derive(Clone, Copy, Debug)]
pub struct WakeSleepConfig {
    pub min_wake_episodes: usize,
    pub wake_episodes_per_cycle: usize,
    pub sleep_pressure_hi: f64,
    /// Sleep-pressure gain from 1-shot vs. deep-loop distillation surprise on Wake episodes.
    pub distill_pressure_gain: f64,
    /// Sleep-pressure gain from live IDM local physics surprise on novel handicaps.
    pub idm_surprise_pressure_gain: f64,
    /// Extra pressure pulse when a newly invented autonomous handicap graduates at full d = 1.0.
    pub handicap_graduation_pressure: f64,
    /// Fast plastic IDM update cadence during Wake swings.
    pub wake_idm_train_every: usize,
    pub wake_idm_batch_size: usize,
    pub wake_idm_grad_steps: usize,
    pub wake_idm_lr: f64,
    /// Offline surprise-replay IDM sharpening steps executed during each Sleep swing.
    pub sleep_idm_grad_steps: usize,
    pub sleep_idm_lr: f64,
    pub idm_max_grad_norm: f64,
    pub wake_buffer_capacity: usize,
    pub archive_buffer_capacity: usize,
    pub sleep_policy: SleepConsolidationConfig,
}

impl Default for WakeSleepConfig {
    fn default() -> Self {
        Self {
            min_wake_episodes: 6,
            wake_episodes_per_cycle: 12,
            sleep_pressure_hi: 1.0,
            distill_pressure_gain: 0.42,
            idm_surprise_pressure_gain: 0.28,
            handicap_graduation_pressure: 0.14,
            wake_idm_train_every: 4,
            wake_idm_batch_size: 32,
            wake_idm_grad_steps: 4,
            wake_idm_lr: 8.0e-4,
            sleep_idm_grad_steps: 4,
            sleep_idm_lr: 6.0e-4,
            idm_max_grad_norm: 2.0,
            wake_buffer_capacity: 64,
            archive_buffer_capacity: 256,
            sleep_policy: SleepConsolidationConfig::default(),
        }
    }
}

/// Full auditable report of one coupled `SelfLimitingCurriculum` + `WakeSleepPendulum` step.
#[derive(Clone, Debug)]
pub struct CoupledStepReport {
    pub episode: AutonomyEpisode,
    pub black_box: BlackBoxEpisodeOutcome,
    pub hard_pass: bool,
    pub mean_idm_surprise: f64,
    pub distill_surprise: f64,
    pub novelty_pressure_added: f64,
    pub spawn_event: Option<AutonomyEvent>,
    pub outcome_event: Option<AutonomyEvent>,
    pub sleep_report: Option<SleepCycleReport>,
    pub sleep_triggered_by_novelty: bool,
}

/// Explicit Wake/Sleep plasticity pendulum coordinating fast black-box exploration
/// with periodic offline surprise-replay depth distillation and Fisher consolidation.
#[derive(Clone, Debug)]
pub struct WakeSleepPendulum {
    pub cfg: WakeSleepConfig,
    pub phase: PendulumPhase,
    pub cycle_count: usize,
    pub wake_episodes_in_cycle: usize,
    pub total_wake_episodes: usize,
    pub autonomous_wake_episodes: usize,
    pub sleep_pressure: f64,
    pub last_episode_novelty: f64,
    pub novelty_triggered_sleeps: usize,
    pub cap_triggered_sleeps: usize,
    pub spill_triggered_sleeps: usize,
    pub total_policy_grad_steps: usize,
    pub total_policy_trust_clips: usize,
    pub total_idm_grad_steps: usize,
    pub wake_buffer: ConsolidationBuffer,
    pub archive_buffer: ConsolidationBuffer,
    pub history: Vec<SleepCycleReport>,
}

impl WakeSleepPendulum {
    pub fn new(cfg: WakeSleepConfig) -> Self {
        Self {
            wake_buffer: ConsolidationBuffer::new(cfg.wake_buffer_capacity),
            archive_buffer: ConsolidationBuffer::new(cfg.archive_buffer_capacity),
            cfg,
            phase: PendulumPhase::Wake,
            cycle_count: 0,
            wake_episodes_in_cycle: 0,
            total_wake_episodes: 0,
            autonomous_wake_episodes: 0,
            sleep_pressure: 0.0,
            last_episode_novelty: 0.0,
            novelty_triggered_sleeps: 0,
            cap_triggered_sleeps: 0,
            spill_triggered_sleeps: 0,
            total_policy_grad_steps: 0,
            total_policy_trust_clips: 0,
            total_idm_grad_steps: 0,
            history: Vec::new(),
        }
    }

    #[inline]
    pub fn archive_capacity_status(&self) -> CapacityStatus {
        self.archive_buffer.capacity_status()
    }

    #[inline]
    pub fn archive_evictions(&self) -> usize {
        self.archive_buffer.evicted_count
    }

    #[inline]
    pub fn archive_might_have_evicted(&self, task: &TaskSpec) -> bool {
        self.archive_buffer.might_have_evicted(task)
    }

    #[inline]
    pub fn wake_evictions(&self) -> usize {
        self.wake_buffer.evicted_count
    }

    #[inline]
    pub fn can_invent_handicaps(&self) -> bool {
        self.phase == PendulumPhase::Wake
            && self.wake_buffer.capacity_status() == CapacityStatus::Nominal
            && !(self.wake_episodes_in_cycle >= self.cfg.min_wake_episodes
                && self.sleep_pressure >= self.cfg.sleep_pressure_hi
                && !self.wake_buffer.is_empty())
    }

    pub fn compute_novelty_pressure(
        &self,
        source: &EpisodeSource,
        distill_surprise: f64,
        idm_surprise: f64,
        solved: bool,
        graduated_handicap: bool,
    ) -> f64 {
        let surp_clamped = idm_surprise.clamp(0.0, 1.5);
        let dist_clamped = distill_surprise.clamp(0.0, 1.5);

        match source {
            EpisodeSource::AutonomousHandicap {
                spec,
                is_scaffold_rung,
                ..
            } => {
                let arch_mult = spec.archetype.novelty_multiplier();
                let rung_mult = if *is_scaffold_rung { 0.85 } else { 1.10 };
                let base = if solved {
                    0.05 + self.cfg.distill_pressure_gain * dist_clamped
                        + self.cfg.idm_surprise_pressure_gain * surp_clamped
                        + if graduated_handicap {
                            self.cfg.handicap_graduation_pressure
                        } else {
                            0.0
                        }
                } else {
                    0.03 + 0.55 * self.cfg.idm_surprise_pressure_gain * surp_clamped
                };
                (base * arch_mult * rung_mult).min(0.45)
            }
            EpisodeSource::HumanQueue {
                is_prerequisite, ..
            } => {
                let mult = if *is_prerequisite { 0.85 } else { 1.0 };
                let base = if solved {
                    0.04 + 0.80 * self.cfg.distill_pressure_gain * dist_clamped
                        + 0.40 * self.cfg.idm_surprise_pressure_gain * surp_clamped
                } else {
                    0.02 + 0.30 * self.cfg.idm_surprise_pressure_gain * surp_clamped
                };
                (base * mult).min(0.24)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn on_wake_episode(
        &mut self,
        policy: &mut Policy,
        rig: &RigState,
        task: &TaskSpec,
        outcome: &EpisodeOutcome,
        mut idm: Option<&mut LearnedIdm>,
        mut idm_buffer: Option<&mut TransitionBuffer>,
        rng: &mut SplitMix64,
    ) -> Option<SleepCycleReport> {
        self.phase = PendulumPhase::Wake;
        self.wake_episodes_in_cycle += 1;
        self.total_wake_episodes += 1;

        if outcome.consolidated_ready {
            let mut trace = ConsolidatedTrace::from_rig(task, rig, outcome.peak_progress);
            let distill_surprise = policy.trace_distillation_loss(&trace);
            trace.priority = (distill_surprise + 0.15 * outcome.peak_progress.max(0.0)).max(0.05);
            self.wake_buffer.push(trace);

            let pressure_delta = (0.04 + 0.35 * distill_surprise).min(0.22);
            self.sleep_pressure = (self.sleep_pressure + pressure_delta).min(2.0);
        }

        if self.cfg.wake_idm_train_every > 0
            && self
                .wake_episodes_in_cycle
                .is_multiple_of(self.cfg.wake_idm_train_every)
        {
            if let (Some(model), Some(buf)) = (idm.as_deref_mut(), idm_buffer.as_deref_mut()) {
                if !buf.is_empty() {
                    model.train_from_buffer(
                        buf,
                        self.cfg.wake_idm_batch_size,
                        self.cfg.wake_idm_grad_steps,
                        self.cfg.wake_idm_lr,
                        self.cfg.idm_max_grad_norm,
                        rng,
                    );
                    self.total_idm_grad_steps += self.cfg.wake_idm_grad_steps;
                }
            }
        }

        let hit_wake_pressure = self.wake_buffer.capacity_status() != CapacityStatus::Nominal
            && !self.wake_buffer.is_empty();
        let hit_pressure = self.wake_episodes_in_cycle >= self.cfg.min_wake_episodes
            && self.sleep_pressure >= self.cfg.sleep_pressure_hi
            && !self.wake_buffer.is_empty();
        let hit_cycle_cap = self.wake_episodes_in_cycle >= self.cfg.wake_episodes_per_cycle;

        if hit_wake_pressure || hit_pressure || (hit_cycle_cap && !self.wake_buffer.is_empty()) {
            if hit_wake_pressure {
                self.spill_triggered_sleeps += 1;
            } else if hit_pressure {
                self.novelty_triggered_sleeps += 1;
            } else {
                self.cap_triggered_sleeps += 1;
            }
            self.run_sleep_swing(policy, idm, idm_buffer, rng)
        } else if hit_cycle_cap {
            // Zero new Wake memories collected: reset cycle counters without distorting slow weights.
            self.wake_episodes_in_cycle = 0;
            self.sleep_pressure = 0.0;
            None
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_with_curriculum<F>(
        &mut self,
        curriculum: &mut SelfLimitingCurriculum,
        policy: &mut Policy,
        bcfg: &BlackBoxSolverConfig,
        hcfg: &HomeostatConfig,
        mut idm: Option<&mut LearnedIdm>,
        mut idm_buffer: Option<&mut TransitionBuffer>,
        eval_hard_pass: F,
        rng: &mut SplitMix64,
    ) -> Option<CoupledStepReport>
    where
        F: Fn(&RigState, &TaskSpec) -> bool,
    {
        if self.phase != PendulumPhase::Wake {
            return None;
        }

        let allow_invention = self.can_invent_handicaps();
        let (mut episode, spawn_event) = curriculum.next_episode_gated(allow_invention, rng)?;

        if let Some(buf) = idm_buffer.as_deref_mut() {
            buf.reset_recent_surprise();
        }

        let black_box = run_episode_black_box(
            policy,
            &mut episode.rig,
            &episode.task,
            bcfg,
            hcfg,
            idm.as_deref(),
            idm_buffer.as_deref_mut(),
            true,
            rng,
        );
        let hard_pass = eval_hard_pass(&episode.rig, &episode.task);

        let mean_idm_surprise = idm_buffer
            .as_deref_mut()
            .and_then(|buf| buf.take_recent_mean_surprise())
            .unwrap_or(0.05);

        self.wake_episodes_in_cycle += 1;
        self.total_wake_episodes += 1;
        if matches!(episode.source, EpisodeSource::AutonomousHandicap { .. }) {
            self.autonomous_wake_episodes += 1;
        }

        let fb = CurriculumFeedback::from_black_box(&black_box, bcfg.max_fast_steps, hard_pass);
        let outcome_event = curriculum.record_outcome(fb, mean_idm_surprise);
        let graduated_handicap =
            matches!(outcome_event, Some(AutonomyEvent::HandicapGraduated { .. }));

        let distill_surprise = if black_box.outcome.consolidated_ready
            && episode.source.is_policy_compatible()
        {
            let mut trace = ConsolidatedTrace::from_rig(
                &episode.task,
                &episode.rig,
                black_box.outcome.peak_progress,
            );
            let ds = policy.trace_distillation_loss(&trace);
            trace.priority =
                (ds + 0.15 * black_box.outcome.peak_progress.max(0.0) + 0.25 * mean_idm_surprise)
                    .max(0.05);
            self.wake_buffer.push(trace);
            ds
        } else {
            0.0
        };

        let novelty_delta = self.compute_novelty_pressure(
            &episode.source,
            distill_surprise,
            mean_idm_surprise,
            black_box.outcome.consolidated_ready,
            graduated_handicap,
        );
        self.last_episode_novelty = novelty_delta;
        self.sleep_pressure = (self.sleep_pressure + novelty_delta).min(2.5);

        if self.cfg.wake_idm_train_every > 0
            && self
                .wake_episodes_in_cycle
                .is_multiple_of(self.cfg.wake_idm_train_every)
        {
            if let (Some(model), Some(buf)) = (idm.as_deref_mut(), idm_buffer.as_deref_mut()) {
                if !buf.is_empty() {
                    model.train_from_buffer(
                        buf,
                        self.cfg.wake_idm_batch_size,
                        self.cfg.wake_idm_grad_steps,
                        self.cfg.wake_idm_lr,
                        self.cfg.idm_max_grad_norm,
                        rng,
                    );
                    self.total_idm_grad_steps += self.cfg.wake_idm_grad_steps;
                }
            }
        }

        let hit_wake_pressure = self.wake_buffer.capacity_status() != CapacityStatus::Nominal
            && !self.wake_buffer.is_empty();
        let hit_novelty_pressure = self.wake_episodes_in_cycle >= self.cfg.min_wake_episodes
            && self.sleep_pressure >= self.cfg.sleep_pressure_hi
            && !self.wake_buffer.is_empty();
        let hit_cycle_cap = self.wake_episodes_in_cycle >= self.cfg.wake_episodes_per_cycle;

        let mut sleep_report = None;
        let mut sleep_triggered_by_novelty = false;

        if hit_wake_pressure
            || hit_novelty_pressure
            || (hit_cycle_cap && !self.wake_buffer.is_empty())
        {
            if hit_wake_pressure {
                self.spill_triggered_sleeps += 1;
            } else if hit_novelty_pressure {
                self.novelty_triggered_sleeps += 1;
                sleep_triggered_by_novelty = true;
            } else {
                self.cap_triggered_sleeps += 1;
            }
            sleep_report = self.run_sleep_swing(policy, idm, idm_buffer, rng);
            if let Some(sr) = sleep_report {
                curriculum
                    .on_sleep_consolidated(sr.pre_sleep_distill_err, sr.post_sleep_distill_err);
            }
        } else if hit_cycle_cap {
            self.wake_episodes_in_cycle = 0;
            self.sleep_pressure = 0.0;
        }

        Some(CoupledStepReport {
            episode,
            black_box,
            hard_pass,
            mean_idm_surprise,
            distill_surprise,
            novelty_pressure_added: novelty_delta,
            spawn_event,
            outcome_event,
            sleep_report,
            sleep_triggered_by_novelty,
        })
    }

    pub fn force_sleep(
        &mut self,
        policy: &mut Policy,
        idm: Option<&mut LearnedIdm>,
        idm_buffer: Option<&mut TransitionBuffer>,
        rng: &mut SplitMix64,
    ) -> Option<SleepCycleReport> {
        if self.wake_buffer.is_empty() {
            self.wake_episodes_in_cycle = 0;
            self.sleep_pressure = 0.0;
            return None;
        }
        self.run_sleep_swing(policy, idm, idm_buffer, rng)
    }

    pub fn finish_with_sleep(
        &mut self,
        curriculum: &mut SelfLimitingCurriculum,
        policy: &mut Policy,
        idm: Option<&mut LearnedIdm>,
        idm_buffer: Option<&mut TransitionBuffer>,
        rng: &mut SplitMix64,
    ) -> Option<SleepCycleReport> {
        let rep = self.force_sleep(policy, idm, idm_buffer, rng);
        if let Some(sr) = rep {
            curriculum.on_sleep_consolidated(sr.pre_sleep_distill_err, sr.post_sleep_distill_err);
        }
        rep
    }

    fn run_sleep_swing(
        &mut self,
        policy: &mut Policy,
        idm: Option<&mut LearnedIdm>,
        idm_buffer: Option<&mut TransitionBuffer>,
        rng: &mut SplitMix64,
    ) -> Option<SleepCycleReport> {
        self.phase = PendulumPhase::Sleep;

        let mut idm_steps_done = 0usize;
        if self.cfg.sleep_idm_grad_steps > 0 {
            if let (Some(model), Some(buf)) = (idm, idm_buffer) {
                if !buf.is_empty() {
                    model.train_from_buffer(
                        buf,
                        self.cfg.wake_idm_batch_size,
                        self.cfg.sleep_idm_grad_steps,
                        self.cfg.sleep_idm_lr,
                        self.cfg.idm_max_grad_norm,
                        rng,
                    );
                    idm_steps_done = self.cfg.sleep_idm_grad_steps;
                    self.total_idm_grad_steps += idm_steps_done;
                }
            }
        }

        let mut report = policy.sleep_consolidate(
            self.cycle_count,
            &mut self.wake_buffer,
            &mut self.archive_buffer,
            &self.cfg.sleep_policy,
            rng,
        );
        report.idm_grad_steps = idm_steps_done;

        self.total_policy_grad_steps += report.policy_grad_steps;
        self.total_policy_trust_clips += report.trust_region_clips;
        self.cycle_count += 1;
        self.wake_episodes_in_cycle = 0;
        self.sleep_pressure = 0.0;
        self.phase = PendulumPhase::Wake;
        self.history.push(report);

        Some(report)
    }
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
            intent: IntentInvariants::single_reach(5, Vec2::new(1.2, 4.0), 0.25, (-1.4, 1.4), 9.81),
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
            intent: IntentInvariants::single_reach(5, Vec2::new(6.0, 7.5), 0.25, (-1.4, 1.4), 9.81),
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
            out_bad.final_regime, out_bad.resets_fired
        );
        assert_eq!(out_bad.resets_fired, hcfg.r_max);
    }

    #[test]
    fn self_speculative_halts_at_tick_zero_in_one_call_when_draft_lands_in_region() {
        use crate::idm::{DirectChunkIdm, LearnedIdm};
        use crate::rig::{FingerId, IntentInvariants, StylePrior};

        let mut rng = SplitMix64::new(1212);
        let (mut rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let policy = Policy::new_factored_matched(
            rig.chunks.len(),
            rig.scaffold.guide_anchors.len(),
            &mut rng,
        );
        let idm = LearnedIdm::Direct(DirectChunkIdm::with_hidden(16, 16, &mut rng));

        let mid_tip = hand.fingertip(FingerId::Middle);
        let task = TaskSpec {
            intent: IntentInvariants::single_reach(
                mid_tip,
                rig.chunks[mid_tip].anchor_b,
                0.35,
                (-0.85, 0.85),
                9.81,
            ),
            style: StylePrior {
                compactness: 0.45,
                angularity: 0.20,
                lean_bias: 0.0,
                eps_tol: 2.0,
            },
        };

        let mut bcfg = BlackBoxSolverConfig::for_arm(BlackBoxArm::B3AdaptiveDirectIdm);
        bcfg.enable_self_speculative = true;
        let hcfg = HomeostatConfig::default();

        let res = run_episode_black_box(
            &policy,
            &mut rig,
            &task,
            &bcfg,
            &hcfg,
            Some(&idm),
            None,
            true,
            &mut rng,
        );

        assert!(res.draft_accepted_at_tick_zero);
        assert_eq!(res.verifier_calls, 1);
        assert_eq!(res.outcome.total_ticks, 0);
        assert_eq!(res.outcome.steps_to_converge, 0);
        assert_eq!(res.idm_chunk_evals, 0);
        assert_eq!(res.outcome.final_regime, Regime::Consolidate);
        assert_eq!(res.idm_chunk_skip_pct(), 100.0);
    }

    #[test]
    fn self_speculative_engages_idm_only_on_high_strain_chunks() {
        use crate::idm::{DirectChunkIdm, LearnedIdm, LoopSchedule};
        use crate::rig::{FingerId, IntentInvariants, StylePrior};

        let mut rng = SplitMix64::new(3434);
        let (mut rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let idm = LearnedIdm::Direct(DirectChunkIdm::with_hidden(16, 16, &mut rng));

        let t_tip = hand.fingertip(FingerId::Thumb);
        let p_tip = hand.fingertip(FingerId::Pinky);
        let pinky_before = (rig.chunks[p_tip].anchor_a, rig.chunks[p_tip].anchor_b);
        rig.chunks[t_tip].anchor_a += Vec2::new(0.22, -0.10);
        rig.chunks[t_tip].anchor_b += Vec2::new(0.28, -0.15);

        let task = TaskSpec {
            intent: IntentInvariants::single_reach(
                t_tip,
                Vec2::new(-1.3, 1.8),
                0.15,
                (-0.9, 0.9),
                9.81,
            ),
            style: StylePrior {
                compactness: 0.40,
                angularity: 0.25,
                lean_bias: 0.0,
                eps_tol: 0.35,
            },
        };

        let mut bcfg = BlackBoxSolverConfig::for_arm(BlackBoxArm::B3AdaptiveDirectIdm);
        bcfg.enable_self_speculative = true;
        bcfg.sense_switches.visual_style = false;
        let hcfg = HomeostatConfig::default();

        let mut verifier = BlackBoxVerifier::new(bcfg.sense_switches, bcfg.sense_weights);
        let rep = verifier.evaluate(&rig, &task);
        let mut homeo = HomeostatState::new();
        let mut trust_scale = bcfg.step_scale;

        let step = step_fast_loop_idm(
            &mut rig,
            &task,
            LoopSchedule::new(0, 120, 120),
            &mut verifier,
            &rep,
            &idm,
            None,
            &mut trust_scale,
            &bcfg,
            &mut homeo,
            &hcfg,
            &mut rng,
        );

        assert!(
            step.idm_chunk_evals > 0 && step.idm_chunk_evals < 6,
            "expected sparse IDM activation only on strained Thumb + neighbor, got {}/20",
            step.idm_chunk_evals
        );
        assert_eq!(rig.chunks[p_tip].anchor_a, pinky_before.0);
        assert_eq!(rig.chunks[p_tip].anchor_b, pinky_before.1);
    }

    #[test]
    fn thin_residual_safeguard_prevents_zero_active_chunk_deadlock() {
        use crate::senses::ChunkSensoryDiff;

        let (rig, _hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let n = rig.chunks.len();
        let mut viols = vec![0.025; n];
        viols[3] = 0.09;
        viols[7] = 0.08;

        let report = BlackBoxReport {
            v_kinematic: 0.0,
            v_physics: 0.0,
            v_visual: 0.62,
            v_total: 0.62,
            excess_error: 0.12,
            chunk_violations: viols,
            chunk_diffs: vec![ChunkSensoryDiff::default(); n],
        };

        let mut bcfg = BlackBoxSolverConfig::for_arm(BlackBoxArm::B3AdaptiveDirectIdm);
        bcfg.enable_self_speculative = true;
        bcfg.speculative_fallback_top_k = 4;

        let (mask, used_fallback) = select_high_strain_chunks(&rig, &report, Regime::Refine, &bcfg);
        assert!(used_fallback);
        assert_eq!(mask.iter().filter(|&&a| a).count(), 4);
        assert!(mask[3] && mask[7]);
    }

    #[test]
    fn wake_sleep_pendulum_freezes_slow_policy_in_wake_and_distills_in_sleep() {
        use crate::idm::{DirectChunkIdm, LearnedIdm};
        use crate::rig::{FingerId, IntentInvariants, StylePrior};

        let mut rng = SplitMix64::new(2026_5133);
        let (base_rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let mut policy = Policy::new_factored_matched(
            base_rig.chunks.len(),
            base_rig.scaffold.guide_anchors.len(),
            &mut rng,
        );
        let mut idm = LearnedIdm::Direct(DirectChunkIdm::with_hidden(24, 16, &mut rng));
        let mut idm_buf = TransitionBuffer::new(256);

        let mut ws_cfg = WakeSleepConfig {
            min_wake_episodes: 4,
            wake_episodes_per_cycle: 4,
            ..Default::default()
        };
        ws_cfg.sleep_policy.sleep_grad_steps = 12;
        let mut pendulum = WakeSleepPendulum::new(ws_cfg);

        let initial_params = match &policy {
            Policy::Factored(f) => (f.macro_net.params.clone(), f.micro_net.params.clone()),
            Policy::Monolithic(m) => (m.net.params.clone(), Vec::new()),
        };

        let task = TaskSpec {
            intent: IntentInvariants::thumb_index_pinch(
                &base_rig,
                &hand,
                Some((Vec2::new(-0.80, 2.05), 0.25)),
                (-0.85, 0.85),
                9.81,
            ),
            style: StylePrior {
                compactness: 0.60,
                angularity: 0.50,
                lean_bias: -0.15,
                eps_tol: 0.45,
            },
        };

        let mut solved_rig = base_rig.clone();
        let t_tip = hand.fingertip(FingerId::Thumb);
        solved_rig.chunks[t_tip].anchor_b += Vec2::new(0.28, -0.15);
        sync_scaffold_to_chunks(&mut solved_rig);

        let solved_outcome = EpisodeOutcome {
            initial_full_error: 3.5,
            final_full_error: 0.2,
            final_excess_error: 0.0,
            steps_to_converge: 24,
            total_ticks: 24,
            resets_fired: 0,
            peak_progress: 0.20,
            final_regime: Regime::Consolidate,
            entered_region: true,
            deferred: false,
            consolidated_ready: true,
        };

        for _ in 0..3 {
            let sleep_rep = pendulum.on_wake_episode(
                &mut policy,
                &solved_rig,
                &task,
                &solved_outcome,
                Some(&mut idm),
                Some(&mut idm_buf),
                &mut rng,
            );
            assert!(sleep_rep.is_none());
            assert_eq!(pendulum.phase, PendulumPhase::Wake);
            if let Policy::Factored(f) = &policy {
                assert_eq!(f.macro_net.params, initial_params.0);
                assert_eq!(f.micro_net.params, initial_params.1);
            }
        }
        assert_eq!(pendulum.wake_buffer.len(), 3);

        let report = pendulum
            .on_wake_episode(
                &mut policy,
                &solved_rig,
                &task,
                &solved_outcome,
                Some(&mut idm),
                Some(&mut idm_buf),
                &mut rng,
            )
            .expect("expected Sleep swing on episode 4");

        assert_eq!(pendulum.cycle_count, 1);
        assert_eq!(pendulum.phase, PendulumPhase::Wake);
        assert!(pendulum.wake_buffer.is_empty());
        assert_eq!(pendulum.archive_buffer.len(), 4);
        assert!(
            report.post_sleep_distill_err < report.pre_sleep_distill_err,
            "Sleep distillation failed to lower error: pre={} post={}",
            report.pre_sleep_distill_err,
            report.post_sleep_distill_err
        );
    }

    #[test]
    fn coupled_pendulum_blocks_invention_during_sleep_and_triggers_sleep_on_novelty() {
        use crate::curriculum::CurriculumConfig;
        use crate::idm::{DirectChunkIdm, LearnedIdm};
        use crate::mutator::{MutatorConfig, SelfLimitingCurriculum};
        use crate::rig::{FingerId, IntentInvariants, StylePrior};

        let mut rng = SplitMix64::new(2026_8088);
        let (base_rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let mut policy = Policy::new_factored_matched(
            base_rig.chunks.len(),
            base_rig.scaffold.guide_anchors.len(),
            &mut rng,
        );
        let mut idm = LearnedIdm::Direct(DirectChunkIdm::with_hidden(24, 16, &mut rng));
        let mut idm_buf = TransitionBuffer::new(1024);

        let mut cur = SelfLimitingCurriculum::new(
            base_rig.clone(),
            hand.clone(),
            CurriculumConfig::default(),
            MutatorConfig::default(),
        );
        let mid_tip = hand.fingertip(FingerId::Middle);
        let easy_seed = TaskSpec {
            intent: IntentInvariants::single_reach(
                mid_tip,
                base_rig.chunks[mid_tip].anchor_b,
                0.35,
                (-0.85, 0.85),
                9.81,
            ),
            style: StylePrior {
                compactness: 0.45,
                angularity: 0.25,
                lean_bias: 0.0,
                eps_tol: 2.0,
            },
        };
        cur.enqueue_human_tasks([easy_seed]);

        let mut ws_cfg = WakeSleepConfig {
            min_wake_episodes: 2,
            wake_episodes_per_cycle: 20,
            sleep_pressure_hi: 0.25,
            ..Default::default()
        };
        ws_cfg.sleep_policy.sleep_grad_steps = 6;
        ws_cfg.sleep_idm_grad_steps = 4;
        let mut pendulum = WakeSleepPendulum::new(ws_cfg);

        pendulum.phase = PendulumPhase::Sleep;
        assert!(!pendulum.can_invent_handicaps());
        let bcfg = BlackBoxSolverConfig::for_arm(BlackBoxArm::B3AdaptiveDirectIdm);
        let hcfg = HomeostatConfig::default();
        assert!(pendulum
            .step_with_curriculum(
                &mut cur,
                &mut policy,
                &bcfg,
                &hcfg,
                Some(&mut idm),
                Some(&mut idm_buf),
                |_, _| true,
                &mut rng,
            )
            .is_none());
        assert_eq!(cur.stats.handicaps_invented, 0);

        pendulum.phase = PendulumPhase::Wake;
        let mut saw_invention = false;
        let mut saw_novelty_sleep = false;

        for _ in 0..10 {
            let step = pendulum
                .step_with_curriculum(
                    &mut cur,
                    &mut policy,
                    &bcfg,
                    &hcfg,
                    Some(&mut idm),
                    Some(&mut idm_buf),
                    |_, _| true,
                    &mut rng,
                )
                .expect("expected active Wake episode");

            if matches!(
                step.spawn_event,
                Some(AutonomyEvent::InventedHandicap { .. })
            ) {
                saw_invention = true;
            }
            if step.sleep_triggered_by_novelty {
                saw_novelty_sleep = true;
                assert!(step.sleep_report.is_some());
                assert_eq!(pendulum.phase, PendulumPhase::Wake);
                break;
            }
        }

        assert!(
            saw_invention,
            "expected autonomous handicap invention during Wake"
        );
        assert!(
            saw_novelty_sleep,
            "expected handicap novelty pressure to trigger Sleep before cycle cap"
        );
        assert!(pendulum.novelty_triggered_sleeps >= 1);
        assert!(pendulum.autonomous_wake_episodes >= 1);
    }

    #[test]
    fn wake_sleep_pendulum_triggers_early_sleep_before_wake_buffer_spills() {
        use crate::rig::{FingerId, IntentInvariants, StylePrior};

        let mut rng = SplitMix64::new(2026_9191);
        let (base_rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let mut policy = Policy::new_factored_matched(
            base_rig.chunks.len(),
            base_rig.scaffold.guide_anchors.len(),
            &mut rng,
        );

        let ws_cfg = WakeSleepConfig {
            min_wake_episodes: 20,
            wake_episodes_per_cycle: 20,
            sleep_pressure_hi: 100.0,
            wake_buffer_capacity: 5, // 80% pressure threshold triggers at 4 entries
            archive_buffer_capacity: 12,
            ..Default::default()
        };
        let mut pendulum = WakeSleepPendulum::new(ws_cfg);

        let task = TaskSpec {
            intent: IntentInvariants::single_reach(
                hand.fingertip(FingerId::Index),
                Vec2::new(0.4, 2.2),
                0.25,
                (-0.85, 0.85),
                9.81,
            ),
            style: StylePrior {
                compactness: 0.5,
                angularity: 0.4,
                lean_bias: 0.0,
                eps_tol: 0.4,
            },
        };
        let solved_outcome = EpisodeOutcome {
            initial_full_error: 2.0,
            final_full_error: 0.2,
            final_excess_error: 0.0,
            steps_to_converge: 10,
            total_ticks: 10,
            resets_fired: 0,
            peak_progress: 0.5,
            final_regime: Regime::Consolidate,
            entered_region: true,
            deferred: false,
            consolidated_ready: true,
        };

        // First 3 episodes: 3/5 = 60% -> Nominal, inventions still allowed.
        for _ in 0..3 {
            let sr = pendulum.on_wake_episode(
                &mut policy,
                &base_rig,
                &task,
                &solved_outcome,
                None,
                None,
                &mut rng,
            );
            assert!(sr.is_none());
            assert!(pendulum.can_invent_handicaps());
            assert_eq!(pendulum.wake_evictions(), 0);
        }

        // 4th episode: 4/5 = 80% -> Pressure -> fail-closed early Sleep fires before any eviction!
        let sr = pendulum
            .on_wake_episode(
                &mut policy,
                &base_rig,
                &task,
                &solved_outcome,
                None,
                None,
                &mut rng,
            )
            .expect("expected fail-closed early Sleep at 80% wake_buffer fill");
        assert_eq!(pendulum.spill_triggered_sleeps, 1);
        assert_eq!(pendulum.wake_evictions(), 0);
        assert!(pendulum.wake_buffer.is_empty());
        assert_eq!(pendulum.archive_buffer.len(), 4);
        assert_eq!(sr.wake_traces_distilled, 4);
        assert_eq!(pendulum.archive_capacity_status(), CapacityStatus::Nominal);

        // Verify handicap invention pauses if wake_buffer is already at Pressure.
        pendulum
            .wake_buffer
            .push(ConsolidatedTrace::from_rig(&task, &base_rig, 0.5));
        pendulum
            .wake_buffer
            .push(ConsolidatedTrace::from_rig(&task, &base_rig, 0.5));
        pendulum
            .wake_buffer
            .push(ConsolidatedTrace::from_rig(&task, &base_rig, 0.5));
        pendulum
            .wake_buffer
            .push(ConsolidatedTrace::from_rig(&task, &base_rig, 0.5));
        assert_eq!(
            pendulum.wake_buffer.capacity_status(),
            CapacityStatus::Pressure
        );
        assert!(!pendulum.can_invent_handicaps());
    }
}
