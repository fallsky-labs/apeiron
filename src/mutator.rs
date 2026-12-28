use crate::curriculum::{
    synthesize_prerequisite_task, CurriculumConfig, CurriculumEvent, CurriculumFeedback,
    CurriculumScheduler, SkillFamily,
};
use crate::homeostat::Regime;
use crate::math::SplitMix64;
use crate::rig::{FingerId, HandAnatomy, PhalanxKind, RigState, StylePrior, TaskSpec};
use crate::telemetry::{popoviciu_contrast, ContrastGovernorConfig};

/// Six autonomous self-limitation archetypes (5 atomic handicaps + compound 2-handicap synthesis).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HandicapArchetype {
    LockedFinger = 0,
    TiltedGravity = 1,
    NarrowedSupport = 2,
    JointFatigue = 3,
    PrecisionStyle = 4,
    CompoundPair = 5,
}

impl HandicapArchetype {
    pub const COUNT: usize = 6;
    pub const ATOMICS: [Self; 5] = [
        Self::LockedFinger,
        Self::TiltedGravity,
        Self::NarrowedSupport,
        Self::JointFatigue,
        Self::PrecisionStyle,
    ];
    pub const ALL: [Self; 6] = [
        Self::LockedFinger,
        Self::TiltedGravity,
        Self::NarrowedSupport,
        Self::JointFatigue,
        Self::PrecisionStyle,
        Self::CompoundPair,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::LockedFinger => "LockedFinger",
            Self::TiltedGravity => "TiltedGravity",
            Self::NarrowedSupport => "NarrowedSupport",
            Self::JointFatigue => "JointFatigue",
            Self::PrecisionStyle => "PrecisionStyle",
            Self::CompoundPair => "CompoundPair",
        }
    }

    /// Relative sleep-pressure novelty weight for each handicap archetype.
    #[inline]
    pub fn novelty_multiplier(self) -> f64 {
        match self {
            Self::CompoundPair => 1.35,
            Self::LockedFinger | Self::TiltedGravity => 1.15,
            Self::NarrowedSupport | Self::JointFatigue => 1.05,
            Self::PrecisionStyle => 0.95,
        }
    }
}

/// Concrete atomic self-limitation applied to a rig and/or task.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AtomicHandicap {
    /// Splints a finger's phalanx joints near `target_rel_angle` with tight angular play.
    LockedFinger {
        finger: FingerId,
        target_rel_angle: f64,
        severity: f64,
    },
    /// Rotates gravity off vertical and boosts gravitational load.
    TiltedGravity { tilt_sign: f64, severity: f64 },
    /// Shrinks and optionally shifts the horizontal balance zone `support_base_x`.
    NarrowedSupport { shift_sign: f64, severity: f64 },
    /// Reduces static torque ceilings (`max_torque`) along one finger's joints.
    JointFatigue { finger: FingerId, severity: f64 },
    /// Tightens `eps_tol` and pushes `StylePrior` toward extreme manifold corners.
    PrecisionStyle {
        compact_high: bool,
        angular_high: bool,
        lean_sign: f64,
        severity: f64,
    },
}

impl AtomicHandicap {
    pub fn archetype(self) -> HandicapArchetype {
        match self {
            Self::LockedFinger { .. } => HandicapArchetype::LockedFinger,
            Self::TiltedGravity { .. } => HandicapArchetype::TiltedGravity,
            Self::NarrowedSupport { .. } => HandicapArchetype::NarrowedSupport,
            Self::JointFatigue { .. } => HandicapArchetype::JointFatigue,
            Self::PrecisionStyle { .. } => HandicapArchetype::PrecisionStyle,
        }
    }

    pub fn label(self) -> String {
        match self {
            Self::LockedFinger {
                finger,
                target_rel_angle,
                severity,
            } => format!(
                "Lock({:?}@{:+.2},s={:.2})",
                finger, target_rel_angle, severity
            ),
            Self::TiltedGravity {
                tilt_sign,
                severity,
            } => format!(
                "TiltG({:+.2}r,s={:.2})",
                tilt_sign * (0.14 + 0.36 * severity),
                severity
            ),
            Self::NarrowedSupport {
                shift_sign,
                severity,
            } => format!("NarrowSup({:+.0},s={:.2})", shift_sign, severity),
            Self::JointFatigue { finger, severity } => {
                format!("Fatigue({:?},s={:.2})", finger, severity)
            }
            Self::PrecisionStyle { severity, .. } => format!("PrecStyle(s={:.2})", severity),
        }
    }
}

/// Either a single atomic handicap or a compatible pair of handicaps.
#[derive(Clone, Debug, PartialEq)]
pub struct HandicapSpec {
    pub archetype: HandicapArchetype,
    pub atomics: Vec<AtomicHandicap>,
    pub target_severity: f64,
}

impl HandicapSpec {
    pub fn single(h: AtomicHandicap, target_severity: f64) -> Self {
        Self {
            archetype: h.archetype(),
            atomics: vec![h],
            target_severity,
        }
    }

    pub fn compound(a: AtomicHandicap, b: AtomicHandicap, target_severity: f64) -> Self {
        Self {
            archetype: HandicapArchetype::CompoundPair,
            atomics: vec![a, b],
            target_severity,
        }
    }

    pub fn describe(&self) -> String {
        self.atomics
            .iter()
            .map(|a| a.label())
            .collect::<Vec<_>>()
            .join(" + ")
    }
}

/// Apply a `HandicapSpec` scaled by active scaffolding difficulty `d in [0, 1]` to `(base_rig, base_task)`.
/// Always preserves anatomical achievability (clamping splint targets inside original joint ranges).
pub fn materialize_handicapped_problem(
    base_rig: &RigState,
    hand: &HandAnatomy,
    base_task: &TaskSpec,
    spec: &HandicapSpec,
    scaffold_difficulty: f64,
) -> (RigState, TaskSpec) {
    let d = scaffold_difficulty.clamp(0.0, 1.0);
    let mut rig = base_rig.clone();
    let mut task = base_task.clone();
    let scale = rig.scaffold.global_scale.max(1e-6);

    for &atomic in &spec.atomics {
        match atomic {
            AtomicHandicap::LockedFinger {
                finger,
                target_rel_angle,
                severity,
            } => {
                let eff_s = (severity * d).clamp(0.0, 1.0);
                // High severity -> tight splint (+/- 0.025 rad); low scaffold d -> forgiving play (+/- 0.35 rad)
                let play = 0.025 + 0.325 * (1.0 - eff_s);
                let f_chunks = hand.finger(finger);

                for tie in &mut rig.ties {
                    // Lock phalanx joints (MCP, PIP, DIP) on this finger; keep wrist CMC intact.
                    if f_chunks.contains(&tie.chunk_b)
                        && hand.chunk_meta[tie.chunk_b].kind != PhalanxKind::Metacarpal
                    {
                        let orig_min = tie.min_rel_angle;
                        let orig_max = tie.max_rel_angle;
                        let lock = target_rel_angle.clamp(orig_min, orig_max);
                        tie.min_rel_angle = (lock - play).max(orig_min);
                        tie.max_rel_angle = (lock + play).min(orig_max);
                    }
                }
            }
            AtomicHandicap::TiltedGravity {
                tilt_sign,
                severity,
            } => {
                let eff_s = (severity * d).clamp(0.0, 1.0);
                let tilt_mag = 0.14 + 0.36 * eff_s; // Up to ~0.50 rad (~28.6 deg)
                task.intent.gravity_tilt = (tilt_sign * tilt_mag).clamp(-0.55, 0.55);
                task.intent.gravity *= 1.0 + 0.35 * eff_s;
            }
            AtomicHandicap::NarrowedSupport {
                shift_sign,
                severity,
            } => {
                let eff_s = (severity * d).clamp(0.0, 1.0);
                let (lo, hi) = task.intent.support_base_x;
                let center = 0.5 * (lo + hi);
                let half_w = 0.5 * (hi - lo).max(0.2 * scale);
                let new_half_w = (half_w * (1.0 - 0.58 * eff_s)).max(0.18 * scale);
                // Keep shift bounded so root_pin remains physically reachable for CoM balance.
                let max_shift = (half_w - new_half_w).max(0.0) * 0.55;
                let new_center = center + shift_sign * max_shift;
                task.intent.support_base_x = (new_center - new_half_w, new_center + new_half_w);
            }
            AtomicHandicap::JointFatigue { finger, severity } => {
                let eff_s = (severity * d).clamp(0.0, 1.0);
                let torque_mult = (1.0 - 0.62 * eff_s).clamp(0.28, 0.95);
                let f_chunks = hand.finger(finger);
                for tie in &mut rig.ties {
                    if f_chunks.contains(&tie.chunk_b) {
                        tie.max_torque *= torque_mult;
                    }
                }
            }
            AtomicHandicap::PrecisionStyle {
                compact_high,
                angular_high,
                lean_sign,
                severity,
            } => {
                let eff_s = (severity * d).clamp(0.0, 1.0);
                task.style.eps_tol *= (1.0 - 0.38 * eff_s).max(0.55);
                let t_comp = if compact_high { 0.88 } else { 0.12 };
                let t_ang = if angular_high { 0.88 } else { 0.12 };
                let t_lean = lean_sign * 0.68;
                task.style = StylePrior {
                    compactness: task.style.compactness + (t_comp - task.style.compactness) * eff_s,
                    angularity: task.style.angularity + (t_ang - task.style.angularity) * eff_s,
                    lean_bias: task.style.lean_bias + (t_lean - task.style.lean_bias) * eff_s,
                    eps_tol: task.style.eps_tol,
                };
            }
        }
    }

    // If descending a scaffold rung (d < 1.0), also apply standard prerequisite relaxation.
    if d < 1.0 - 1e-9 {
        task = synthesize_prerequisite_task(&task, d, &rig, hand);
    }

    (rig, task)
}

#[derive(Clone, Copy, Debug)]
pub struct MutatorConfig {
    /// Global mastery boredom threshold required to trigger autonomous handicap invention.
    pub boredom_trigger_hi: f64,
    /// UCB1 exploration weight across handicap archetypes.
    pub ucb_exploration: f64,
    /// Starting severity for untested handicap archetypes.
    pub init_severity: f64,
    pub min_severity: f64,
    pub max_severity: f64,
    /// Severity boost after an effortless / fast graduation.
    pub severity_step_up: f64,
    /// Severity retreat after an over-constrained quarantine.
    pub severity_step_down: f64,
    /// Number of distinct atomic archetypes that must graduate before unlocking CompoundPair.
    pub min_atomics_before_compound: usize,
    /// Recency penalty applied to the archetype played on the immediately preceding root.
    pub repeat_penalty: f64,
}

impl Default for MutatorConfig {
    fn default() -> Self {
        Self {
            boredom_trigger_hi: 0.55,
            ucb_exploration: 0.45,
            init_severity: 0.45,
            min_severity: 0.25,
            max_severity: 1.00,
            severity_step_up: 0.16,
            severity_step_down: 0.14,
            min_atomics_before_compound: 2,
            repeat_penalty: 0.18,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ArchetypeArmStats {
    pub attempts: usize,
    pub graduates: usize,
    pub quarantines: usize,
    pub severity: f64,
    pub ema_goldilocks: f64,
}

/// Score a candidate mutation's frontier separation using Popoviciu-normalized contrast in `[0, 1]`.
///
/// Tasks that trivially pass or fail every lineage score `0.0`, while an even split peaks at `1.0`.
#[must_use]
pub fn score_candidate_contrast(lineage_scores: &[f64]) -> f64 {
    popoviciu_contrast(lineage_scores)
}

/// Select the candidate mutation maximizing [`popoviciu_contrast`] across a lineage frontier.
///
/// Returns `(index, contrast)` for the highest-contrast candidate, breaking exact ties
/// deterministically in favor of the lowest index. Returns `None` when `candidates` is empty.
#[must_use]
pub fn select_highest_contrast_task<T, S>(candidates: &[(T, S)]) -> Option<(usize, f64)>
where
    S: AsRef<[f64]>,
{
    let mut best: Option<(usize, f64)> = None;
    for (idx, (_, lineage_scores)) in candidates.iter().enumerate() {
        let contrast = score_candidate_contrast(lineage_scores.as_ref());
        match best {
            None => best = Some((idx, contrast)),
            Some((_, best_contrast)) if contrast > best_contrast => best = Some((idx, contrast)),
            Some(_) => {}
        }
    }
    best
}

/// Goldilocks Learning-Progress UCB1 Constraint Mutator.
/// Invents novel, anatomically compatible handicaps when the agent saturates its current queue.
#[derive(Clone, Debug)]
pub struct ConstraintMutator {
    pub cfg: MutatorConfig,
    pub arms: [ArchetypeArmStats; HandicapArchetype::COUNT],
    pub total_proposals: usize,
    pub last_archetype: Option<HandicapArchetype>,
    pub unique_signatures_tried: usize,
    difficulty_scale: f64,
}

impl ConstraintMutator {
    pub fn new(cfg: MutatorConfig) -> Self {
        let init_arm = ArchetypeArmStats {
            attempts: 0,
            graduates: 0,
            quarantines: 0,
            severity: cfg.init_severity,
            ema_goldilocks: 0.55,
        };
        Self {
            cfg,
            arms: [init_arm; HandicapArchetype::COUNT],
            total_proposals: 0,
            last_archetype: None,
            unique_signatures_tried: 0,
            difficulty_scale: 1.0,
        }
    }

    /// Current proposer-only zoom-lens difficulty multiplier (initialized to `1.0`).
    #[must_use]
    pub fn difficulty_scale(&self) -> f64 {
        self.difficulty_scale
    }

    /// Update the proposer-only `difficulty_scale` using the [`ContrastGovernorConfig`] log-space law.
    ///
    /// Applies `d_{g+1} = (d_g * (kappa_d * (mean_pass_rate - rho_star) + kappa_s * s_sat - kappa_u * u_ema).exp()).clamp(d_min_scale, d_max_scale)`.
    /// Non-finite telemetry inputs are neutralized to `0.0`, keeping the multiplier strictly inside `[d_min_scale, d_max_scale]`.
    pub fn update_difficulty_scale(
        &mut self,
        mean_pass_rate: f64,
        s_sat: f64,
        u_ema: f64,
        cfg: &ContrastGovernorConfig,
    ) -> f64 {
        let pass_rate_c = if mean_pass_rate.is_finite() {
            mean_pass_rate.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let s_sat_c = if s_sat.is_finite() {
            s_sat.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let u_ema_c = if u_ema.is_finite() {
            u_ema.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let delta = cfg.kappa_d * (pass_rate_c - cfg.rho_star) + cfg.kappa_s * s_sat_c
            - cfg.kappa_u * u_ema_c;
        let next = self.difficulty_scale * delta.exp();
        let next = if next.is_finite() {
            next
        } else if delta > 0.0 {
            cfg.d_max_scale
        } else {
            cfg.d_min_scale
        };
        self.difficulty_scale = next.clamp(cfg.d_min_scale, cfg.d_max_scale);
        self.difficulty_scale
    }

    pub fn mastered_atomic_count(&self) -> usize {
        HandicapArchetype::ATOMICS
            .iter()
            .filter(|&&a| self.arms[a as usize].graduates > 0)
            .count()
    }

    pub fn compound_unlocked(&self) -> bool {
        self.mastered_atomic_count() >= self.cfg.min_atomics_before_compound
    }

    /// Select the next handicap archetype using UCB1 over Goldilocks learning progress.
    pub fn select_archetype(&self) -> HandicapArchetype {
        let allow_compound = self.compound_unlocked();
        let total_f = (self.total_proposals + 1) as f64;
        let mut best_arch = HandicapArchetype::LockedFinger;
        let mut best_score = f64::NEG_INFINITY;

        for &arch in &HandicapArchetype::ALL {
            if arch == HandicapArchetype::CompoundPair && !allow_compound {
                continue;
            }
            let st = self.arms[arch as usize];
            let bonus = self.cfg.ucb_exploration
                * (total_f.ln().max(0.0) / ((st.attempts + 1) as f64)).sqrt();
            let repeat_pen = if self.last_archetype == Some(arch) {
                self.cfg.repeat_penalty
            } else {
                0.0
            };
            let score = st.ema_goldilocks + bonus - repeat_pen;
            if score > best_score {
                best_score = score;
                best_arch = arch;
            }
        }
        best_arch
    }

    /// Sample one anatomically compatible atomic handicap for `family` at `severity`.
    fn sample_compatible_atomic(
        arch: HandicapArchetype,
        family: SkillFamily,
        severity: f64,
        rng: &mut SplitMix64,
    ) -> AtomicHandicap {
        match arch {
            HandicapArchetype::LockedFinger => {
                // Compatibility guard:
                // - On ThumbIndexPinch, lock a non-pinching stabilizing finger (Middle/Ring/Pinky)
                //   so opposition remains solvable while altering CoM & cross-finger geometry.
                // - On FiveFingerGrip/OpenPalmSplay, lock one non-thumb ray (Index/Middle/Ring/Pinky)
                //   straight or semi-flexed so the other 4 fingers must compensate.
                let candidates: &[FingerId] = match family {
                    SkillFamily::ThumbIndexPinch => {
                        &[FingerId::Middle, FingerId::Ring, FingerId::Pinky]
                    }
                    SkillFamily::FiveFingerGrip | SkillFamily::OpenPalmSplay => &[
                        FingerId::Index,
                        FingerId::Middle,
                        FingerId::Ring,
                        FingerId::Pinky,
                    ],
                };
                let finger = candidates[(rng.next_u64() as usize) % candidates.len()];
                // Straight splint (0.0) or mildly curled splint (+0.28 rad)
                let target_rel_angle = if rng.next_f64() < 0.65 { 0.0 } else { 0.28 };
                AtomicHandicap::LockedFinger {
                    finger,
                    target_rel_angle,
                    severity,
                }
            }
            HandicapArchetype::TiltedGravity => AtomicHandicap::TiltedGravity {
                tilt_sign: if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 },
                severity,
            },
            HandicapArchetype::NarrowedSupport => AtomicHandicap::NarrowedSupport {
                shift_sign: if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 },
                severity,
            },
            HandicapArchetype::JointFatigue => {
                let finger = FingerId::ALL[(rng.next_u64() as usize) % FingerId::ALL.len()];
                AtomicHandicap::JointFatigue { finger, severity }
            }
            HandicapArchetype::PrecisionStyle | HandicapArchetype::CompoundPair => {
                AtomicHandicap::PrecisionStyle {
                    compact_high: (rng.next_u64() & 1) == 0,
                    angular_high: (rng.next_u64() & 2) == 0,
                    lean_sign: if (rng.next_u64() & 4) == 0 { 1.0 } else { -1.0 },
                    severity,
                }
            }
        }
    }

    /// Synthesize a novel `(base_seed, HandicapSpec)` targeting the active Goldilocks frontier.
    pub fn propose_challenge(
        &mut self,
        mastered_seeds: &[TaskSpec],
        rng: &mut SplitMix64,
    ) -> Option<(TaskSpec, HandicapSpec)> {
        if mastered_seeds.is_empty() {
            return None;
        }
        let seed_idx = (rng.next_u64() as usize) % mastered_seeds.len();
        let base_seed = mastered_seeds[seed_idx].clone();
        let family = SkillFamily::classify(&base_seed);

        let arch = self.select_archetype();
        let raw_sev = self.arms[arch as usize].severity;
        // Preserve exact default behavior when difficulty_scale sits at its 1.0 baseline.
        let sev = if (self.difficulty_scale - 1.0).abs() > 1e-12 {
            (raw_sev * self.difficulty_scale).clamp(self.cfg.min_severity, self.cfg.max_severity)
        } else {
            raw_sev
        };

        let spec = if arch == HandicapArchetype::CompoundPair {
            // Pair two distinct compatible atomic handicaps at 0.80 * severity each.
            let sub_sev = (sev * 0.80).clamp(self.cfg.min_severity, self.cfg.max_severity);
            let i1 = (rng.next_u64() as usize) % HandicapArchetype::ATOMICS.len();
            let offset = 1 + ((rng.next_u64() as usize) % (HandicapArchetype::ATOMICS.len() - 1));
            let i2 = (i1 + offset) % HandicapArchetype::ATOMICS.len();
            let h1 = Self::sample_compatible_atomic(
                HandicapArchetype::ATOMICS[i1],
                family,
                sub_sev,
                rng,
            );
            let h2 = Self::sample_compatible_atomic(
                HandicapArchetype::ATOMICS[i2],
                family,
                sub_sev,
                rng,
            );
            HandicapSpec::compound(h1, h2, sev)
        } else {
            let h = Self::sample_compatible_atomic(arch, family, sev, rng);
            HandicapSpec::single(h, sev)
        };

        self.total_proposals += 1;
        self.unique_signatures_tried += 1;
        self.last_archetype = Some(arch);
        Some((base_seed, spec))
    }

    /// Update the Goldilocks bandit and adapt target severity from the resolved handicap outcome.
    #[allow(clippy::too_many_arguments)]
    pub fn record_outcome(
        &mut self,
        archetype: HandicapArchetype,
        graduated: bool,
        effort_frac: f64,
        peak_progress: f64,
        draft_zero_pass: bool,
        scaffolded: bool,
        mean_idm_surprise: f64,
    ) {
        let arm = &mut self.arms[archetype as usize];
        arm.attempts += 1;

        let goldilocks = if !graduated {
            // Over-constrained / quarantined: pull severity back and penalize arm temporarily.
            arm.quarantines += 1;
            arm.severity = (arm.severity - self.cfg.severity_step_down).max(self.cfg.min_severity);
            0.05
        } else if draft_zero_pass && !scaffolded {
            // Trivial pass at tick 0 -> too easy! Escalate severity to restore real gradient.
            arm.graduates += 1;
            arm.severity = (arm.severity + self.cfg.severity_step_up).min(self.cfg.max_severity);
            0.25
        } else {
            // Genuine Zone of Proximal Development solve: reward bell-curve effort + progress + surprise.
            arm.graduates += 1;
            let eff = effort_frac.clamp(0.0, 1.0);
            let effort_bell = 1.0 - ((eff - 0.35).abs() / 0.45).min(1.0);
            let prog_term = (peak_progress / 0.25).clamp(0.0, 1.0);
            let surp_term = (mean_idm_surprise / 0.35).clamp(0.0, 1.0);
            let scaffold_bonus = if scaffolded { 0.12 } else { 0.0 };

            if eff < 0.22 && !scaffolded {
                arm.severity =
                    (arm.severity + 0.75 * self.cfg.severity_step_up).min(self.cfg.max_severity);
            } else if eff < 0.55 {
                arm.severity =
                    (arm.severity + 0.35 * self.cfg.severity_step_up).min(self.cfg.max_severity);
            }
            (0.45 * effort_bell + 0.30 * prog_term + 0.25 * surp_term + scaffold_bonus)
                .clamp(0.15, 1.0)
        };

        arm.ema_goldilocks = 0.65 * arm.ema_goldilocks + 0.35 * goldilocks;
    }
}

/// Origin of an episode emitted by `SelfLimitingCurriculum`.
#[derive(Clone, Debug)]
pub enum EpisodeSource {
    HumanQueue {
        root_id: usize,
        is_prerequisite: bool,
    },
    AutonomousHandicap {
        handicap_id: usize,
        spec: HandicapSpec,
        is_scaffold_rung: bool,
    },
}

impl EpisodeSource {
    /// True when the episode's solved pose is compatible with the unconditioned `TaskSpec -> Pose`
    /// slow policy (excludes relaxed `d < 1.0` scaffold rungs and rig-only mutations such as
    /// `LockedFinger`/`JointFatigue` that are invisible to `TaskSpec`).
    pub fn is_policy_compatible(&self) -> bool {
        match self {
            Self::HumanQueue {
                is_prerequisite, ..
            } => !*is_prerequisite,
            Self::AutonomousHandicap {
                spec,
                is_scaffold_rung,
                ..
            } => {
                if *is_scaffold_rung {
                    return false;
                }
                !spec.atomics.iter().any(|a| {
                    matches!(
                        a,
                        AtomicHandicap::LockedFinger { .. } | AtomicHandicap::JointFatigue { .. }
                    )
                })
            }
        }
    }
}

/// Complete `(RigState, TaskSpec)` problem ready to execute in `run_episode_black_box`.
#[derive(Clone, Debug)]
pub struct AutonomyEpisode {
    pub rig: RigState,
    pub task: TaskSpec,
    pub difficulty: f64,
    pub family: SkillFamily,
    pub source: EpisodeSource,
}

#[derive(Clone, Debug)]
struct ActiveHandicapLadder {
    handicap_id: usize,
    base_seed: TaskSpec,
    spec: HandicapSpec,
    difficulty: f64,
    rung_boredom: f64,
    consecutive_passes: usize,
    rung_stalls: usize,
    floor_defers: usize,
    descents: usize,
    episodes_spent: usize,
    peak_progress_seen: f64,
    surprise_sum: f64,
}

#[derive(Clone, Debug)]
pub enum AutonomyEvent {
    Human(CurriculumEvent),
    InventedHandicap {
        handicap_id: usize,
        archetype: HandicapArchetype,
        description: String,
    },
    HandicapContinue {
        handicap_id: usize,
        difficulty: f64,
    },
    HandicapScaffoldDown {
        handicap_id: usize,
        from_d: f64,
        to_d: f64,
    },
    HandicapPromoteUp {
        handicap_id: usize,
        from_d: f64,
        to_d: f64,
    },
    HandicapGraduated {
        handicap_id: usize,
        archetype: HandicapArchetype,
        episodes_spent: usize,
        scaffolded: bool,
    },
    HandicapQuarantined {
        handicap_id: usize,
        archetype: HandicapArchetype,
        episodes_spent: usize,
    },
}

#[derive(Clone, Debug, Default)]
pub struct AutonomyStats {
    pub human_episodes: usize,
    pub autonomous_episodes: usize,
    pub handicaps_invented: usize,
    pub handicaps_graduated: usize,
    pub handicaps_graduated_via_scaffold: usize,
    pub handicaps_quarantined: usize,
    pub compound_handicaps_graduated: usize,
    pub per_archetype_graduated: [usize; HandicapArchetype::COUNT],
}

/// Open-ended homeostatic controller combining `CurriculumScheduler` (human queue + prerequisites)
/// with `ConstraintMutator` (autonomous self-limitation once mastery boredom saturates the queue).
#[derive(Clone, Debug)]
pub struct SelfLimitingCurriculum {
    pub scheduler: CurriculumScheduler,
    pub mutator: ConstraintMutator,
    pub mastered_seeds: Vec<TaskSpec>,
    pub global_boredom: f64,
    active_handicap: Option<ActiveHandicapLadder>,
    next_handicap_id: usize,
    pub stats: AutonomyStats,
}

impl SelfLimitingCurriculum {
    pub fn new(
        base_rig: RigState,
        hand: HandAnatomy,
        cur_cfg: CurriculumConfig,
        mut_cfg: MutatorConfig,
    ) -> Self {
        Self {
            scheduler: CurriculumScheduler::new(base_rig, hand, cur_cfg),
            mutator: ConstraintMutator::new(mut_cfg),
            mastered_seeds: Vec::new(),
            global_boredom: 0.0,
            active_handicap: None,
            next_handicap_id: 0,
            stats: AutonomyStats::default(),
        }
    }

    pub fn enqueue_human_tasks<I: IntoIterator<Item = TaskSpec>>(&mut self, tasks: I) {
        self.scheduler.enqueue_many(tasks);
    }

    /// True when the human queue is completely drained and autonomous self-limitation is active.
    pub fn in_autonomous_mode(&self) -> bool {
        self.scheduler.is_finished()
            && !self.mastered_seeds.is_empty()
            && (self.active_handicap.is_some()
                || self.global_boredom >= self.mutator.cfg.boredom_trigger_hi)
    }

    /// Emit the next `(RigState, TaskSpec)` episode:
    /// 1. Drains the human task queue via `CurriculumScheduler` first.
    /// 2. Once mastered & bored, autonomously invents and scaffolds novel handicaps forever.
    #[inline]
    pub fn has_active_handicap(&self) -> bool {
        self.active_handicap.is_some()
    }

    /// Unconditional wrapper retained for backward compatibility.
    pub fn next_episode(
        &mut self,
        rng: &mut SplitMix64,
    ) -> Option<(AutonomyEpisode, Option<AutonomyEvent>)> {
        self.next_episode_gated(true, rng)
    }

    /// Phase-gated episode emission used by `WakeSleepPendulum`:
    /// - Human queue drains normally when active.
    /// - Autonomous handicap invention (`propose_challenge`) ONLY fires when
    ///   `allow_autonomous_invention == true` (strictly `PendulumPhase::Wake`).
    pub fn next_episode_gated(
        &mut self,
        allow_autonomous_invention: bool,
        rng: &mut SplitMix64,
    ) -> Option<(AutonomyEpisode, Option<AutonomyEvent>)> {
        // Phase 1: Drain human-supplied queue first
        if !self.scheduler.is_finished() {
            let st = self.scheduler.next_task()?;
            let ep = AutonomyEpisode {
                rig: self.scheduler.base_rig.clone(),
                task: st.task,
                difficulty: st.difficulty,
                family: st.family,
                source: EpisodeSource::HumanQueue {
                    root_id: st.root_id,
                    is_prerequisite: st.is_prerequisite,
                },
            };
            return Some((ep, None));
        }

        // Phase 2: Autonomous self-limitation (strictly gated on Wake phase)
        if self.mastered_seeds.is_empty() {
            return None;
        }
        if !allow_autonomous_invention && self.active_handicap.is_none() {
            return None;
        }

        if self.active_handicap.is_none() {
            // Once human queue is drained and Wake permits invention, lift equilibrium boredom
            // to the invention threshold instead of returning a spurious None idle tick.
            self.global_boredom = self.global_boredom.max(self.mutator.cfg.boredom_trigger_hi);
        } else {
            self.global_boredom = (self.global_boredom + 0.35).min(1.0);
        }
        if self.global_boredom < self.mutator.cfg.boredom_trigger_hi
            && self.active_handicap.is_none()
        {
            return None;
        }

        let mut spawn_event = None;
        if self.active_handicap.is_none() {
            if !allow_autonomous_invention {
                return None;
            }
            let (base_seed, spec) = self.mutator.propose_challenge(&self.mastered_seeds, rng)?;
            let hid = self.next_handicap_id;
            self.next_handicap_id += 1;
            self.stats.handicaps_invented += 1;
            self.global_boredom *= 0.35;

            spawn_event = Some(AutonomyEvent::InventedHandicap {
                handicap_id: hid,
                archetype: spec.archetype,
                description: spec.describe(),
            });

            self.active_handicap = Some(ActiveHandicapLadder {
                handicap_id: hid,
                base_seed,
                spec,
                difficulty: 1.0,
                rung_boredom: 0.0,
                consecutive_passes: 0,
                rung_stalls: 0,
                floor_defers: 0,
                descents: 0,
                episodes_spent: 0,
                peak_progress_seen: 0.0,
                surprise_sum: 0.0,
            });
        }

        let ladder = self.active_handicap.as_ref()?;
        let (rig, task) = materialize_handicapped_problem(
            &self.scheduler.base_rig,
            &self.scheduler.hand,
            &ladder.base_seed,
            &ladder.spec,
            ladder.difficulty,
        );
        let ep = AutonomyEpisode {
            rig,
            task,
            difficulty: ladder.difficulty,
            family: SkillFamily::classify(&ladder.base_seed),
            source: EpisodeSource::AutonomousHandicap {
                handicap_id: ladder.handicap_id,
                spec: ladder.spec.clone(),
                is_scaffold_rung: ladder.difficulty < 1.0 - 1e-9,
            },
        };
        Some((ep, spawn_event))
    }

    /// Called by `WakeSleepPendulum` immediately after an offline Sleep swing completes.
    /// Strong distillation compression (`post_err < pre_err`) converts consolidated Wake
    /// novelty into renewed mastery boredom so the next Wake swing pushes the frontier further.
    pub fn on_sleep_consolidated(&mut self, pre_err: f64, post_err: f64) {
        if pre_err <= 1e-6 {
            return;
        }
        let compression = ((pre_err - post_err) / pre_err).clamp(0.0, 1.0);
        if self.scheduler.is_finished() && !self.mastered_seeds.is_empty() {
            self.global_boredom = (self.global_boredom + 0.35 * compression).clamp(0.0, 1.0);
        }
    }

    /// Record episode outcome, updating either the human `CurriculumScheduler` or the active
    /// autonomous handicap ladder + Goldilocks UCB1 mutator.
    pub fn record_outcome(
        &mut self,
        fb: CurriculumFeedback,
        mean_idm_surprise: f64,
    ) -> Option<AutonomyEvent> {
        // Active human root takes precedence while queue is draining
        if self.scheduler.active.is_some() {
            self.stats.human_episodes += 1;
            let root_snapshot = self.scheduler.active.as_ref().map(|a| a.root_task.clone());
            let ev = self.scheduler.record_outcome(fb)?;

            match ev {
                CurriculumEvent::Graduated { .. } => {
                    if let Some(root_task) = root_snapshot {
                        self.mastered_seeds.push(root_task);
                    }
                    let ease = if fb.draft_accepted_at_tick_zero {
                        1.0
                    } else {
                        (1.0 - fb.steps_to_converge as f64 / fb.max_fast_steps.max(1) as f64)
                            .clamp(0.0, 1.0)
                    };
                    self.global_boredom =
                        (0.65 * self.global_boredom + 0.45 * ease).clamp(0.0, 1.0);
                }
                CurriculumEvent::SpawnedPrerequisite { .. } => {
                    self.global_boredom *= 0.40;
                }
                _ => {}
            }
            return Some(AutonomyEvent::Human(ev));
        }

        // Otherwise update the active autonomous handicap ladder
        let mut ladder = self.active_handicap.take()?;
        let ccfg = self.scheduler.cfg;
        let at_full = ladder.difficulty >= 1.0 - 1e-9;
        let at_floor = ladder.difficulty <= ccfg.min_difficulty + 1e-6;

        ladder.episodes_spent += 1;
        ladder.peak_progress_seen = ladder.peak_progress_seen.max(fb.peak_progress);
        ladder.surprise_sum += mean_idm_surprise.max(0.0);
        self.stats.autonomous_episodes += 1;

        let solved = fb.final_regime != Regime::Defer
            && (fb.hard_pass || (fb.final_regime == Regime::Consolidate && fb.entered_region));

        if solved {
            ladder.consecutive_passes += 1;
            ladder.rung_stalls = 0;
            ladder.floor_defers = 0;

            let effort = (fb.steps_to_converge as f64) / (fb.max_fast_steps.max(1) as f64);
            let ease = if fb.draft_accepted_at_tick_zero {
                1.0
            } else {
                (1.0 - effort).clamp(0.0, 1.0)
            };
            ladder.rung_boredom =
                (0.70 * ladder.rung_boredom + 0.55 * ease + 0.25 * fb.episode_boredom
                    - 0.12 * fb.peak_progress.max(0.0))
                .clamp(0.0, 1.0);

            // 1. Solved at full proposed handicap severity -> Graduate & feed Goldilocks bandit!
            if at_full {
                let arch = ladder.spec.archetype;
                let scaffolded = ladder.descents > 0;
                let mean_surp = ladder.surprise_sum / (ladder.episodes_spent as f64);
                self.mutator.record_outcome(
                    arch,
                    true,
                    effort,
                    ladder.peak_progress_seen,
                    fb.draft_accepted_at_tick_zero,
                    scaffolded,
                    mean_surp,
                );
                self.stats.handicaps_graduated += 1;
                if scaffolded {
                    self.stats.handicaps_graduated_via_scaffold += 1;
                }
                if arch == HandicapArchetype::CompoundPair {
                    self.stats.compound_handicaps_graduated += 1;
                }
                self.stats.per_archetype_graduated[arch as usize] += 1;
                // Mastery pushes global boredom back up so the pendulum immediately swings to a new handicap.
                self.global_boredom = (0.55 * self.global_boredom + 0.55 * ease).clamp(0.0, 1.0);

                return Some(AutonomyEvent::HandicapGraduated {
                    handicap_id: ladder.handicap_id,
                    archetype: arch,
                    episodes_spent: ladder.episodes_spent,
                    scaffolded,
                });
            }

            // 2. Solved on relaxed handicap rung -> Promote severity back toward d = 1.0
            let fast_track = fb.draft_accepted_at_tick_zero || ease >= 0.72;
            if ladder.rung_boredom >= ccfg.mastery_boredom_hi
                && (ladder.consecutive_passes >= ccfg.min_passes_per_rung || fast_track)
            {
                let from_d = ladder.difficulty;
                let mut next_d = (from_d + ccfg.ramp_up).min(1.0);
                if 1.0 - next_d <= ccfg.snap_to_full_margin {
                    next_d = 1.0;
                }
                ladder.difficulty = next_d;
                ladder.rung_boredom *= ccfg.boredom_discharge;
                ladder.consecutive_passes = 0;
                let hid = ladder.handicap_id;
                self.active_handicap = Some(ladder);
                return Some(AutonomyEvent::HandicapPromoteUp {
                    handicap_id: hid,
                    from_d,
                    to_d: next_d,
                });
            }

            if ladder.episodes_spent >= ccfg.max_episodes_per_root {
                return Some(self.quarantine_handicap(ladder));
            }
            let hid = ladder.handicap_id;
            let d = ladder.difficulty;
            self.active_handicap = Some(ladder);
            return Some(AutonomyEvent::HandicapContinue {
                handicap_id: hid,
                difficulty: d,
            });
        }

        // Unsolved handicap attempt: Regime::Defer or stall
        ladder.consecutive_passes = 0;
        ladder.rung_boredom *= 0.25;
        let deferred = fb.final_regime == Regime::Defer;
        if deferred && at_floor {
            ladder.floor_defers += 1;
        } else if !deferred {
            ladder.rung_stalls += 1;
        }

        let should_descend = deferred || ladder.rung_stalls >= ccfg.max_stalls_before_descend;
        let hit_cap = ladder.episodes_spent >= ccfg.max_episodes_per_root;
        let infeasible_floor = at_floor
            && (ladder.floor_defers >= ccfg.max_floor_defers
                || ladder.rung_stalls >= ccfg.max_stalls_before_descend * 2);
        let max_descents = should_descend && ladder.descents >= ccfg.max_descents_per_root;

        if hit_cap || infeasible_floor || max_descents {
            return Some(self.quarantine_handicap(ladder));
        }

        if should_descend && !at_floor {
            let from_d = ladder.difficulty;
            let mut next_d = (from_d - ccfg.step_down).max(ccfg.min_difficulty);
            if (next_d - ccfg.min_difficulty).abs() < 1e-9 {
                next_d = ccfg.min_difficulty;
            }
            ladder.difficulty = next_d;
            ladder.rung_boredom = 0.0;
            ladder.rung_stalls = 0;
            ladder.descents += 1;
            let hid = ladder.handicap_id;
            self.active_handicap = Some(ladder);
            return Some(AutonomyEvent::HandicapScaffoldDown {
                handicap_id: hid,
                from_d,
                to_d: next_d,
            });
        }

        let hid = ladder.handicap_id;
        let d = ladder.difficulty;
        self.active_handicap = Some(ladder);
        Some(AutonomyEvent::HandicapContinue {
            handicap_id: hid,
            difficulty: d,
        })
    }

    fn quarantine_handicap(&mut self, ladder: ActiveHandicapLadder) -> AutonomyEvent {
        let arch = ladder.spec.archetype;
        let mean_surp = ladder.surprise_sum / (ladder.episodes_spent.max(1) as f64);
        self.mutator.record_outcome(
            arch,
            false,
            1.0,
            ladder.peak_progress_seen,
            false,
            ladder.descents > 0,
            mean_surp,
        );
        self.stats.handicaps_quarantined += 1;
        // Keep boredom high enough so the mutator immediately tries a different archetype next tick.
        self.global_boredom = self.global_boredom.max(self.mutator.cfg.boredom_trigger_hi);
        AutonomyEvent::HandicapQuarantined {
            handicap_id: ladder.handicap_id,
            archetype: arch,
            episodes_spent: ladder.episodes_spent,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::audit_rig_physics;
    use crate::math::Vec2;
    use crate::rig::IntentInvariants;
    use crate::senses::{evaluate_senses, SenseSwitches, SenseWeights};

    fn sample_seed_grip(base_rig: &RigState, hand: &HandAnatomy) -> TaskSpec {
        let mut intent = IntentInvariants::five_finger_grip(
            base_rig,
            hand,
            Vec2::new(-0.08, 2.35),
            0.48,
            (-0.85, 0.85),
            9.81,
        );
        if let Some(g) = &mut intent.object_grip {
            g.closure_tol = 0.48;
        }
        TaskSpec {
            intent,
            style: StylePrior {
                compactness: 0.55,
                angularity: 0.50,
                lean_bias: 0.0,
                eps_tol: 0.48,
            },
        }
    }

    #[test]
    fn tilted_gravity_physics_gradients_match_finite_differences_on_20_chunk_hand() {
        let (mut rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let mut rng = SplitMix64::new(4242);
        for c in &mut rig.chunks {
            c.anchor_a += rng.gaussian_vec2(0.025);
            c.anchor_b += rng.gaussian_vec2(0.025);
        }
        for tie in &mut rig.ties {
            tie.max_torque *= 0.18; // Force active cantilevered torque gradients
        }

        let mut task = sample_seed_grip(&rig, &hand);
        task.intent.gravity_tilt = 0.42; // ~24 deg sideways gravity
        task.intent.support_base_x = (-0.08, 0.08); // Force active CoM gravity-ray gradient

        let switches = SenseSwitches {
            kinematic: false,
            physics: true,
            visual_style: false,
            satisficing_region: false,
        };
        let weights = SenseWeights::default();
        let base = evaluate_senses(&rig, &task, switches, &weights);
        assert!(base.v_physics > 0.0);

        let h = 1e-6;
        for i in 0..rig.chunks.len() {
            let ana = [
                base.chunk_grads[i].grad_a.x,
                base.chunk_grads[i].grad_a.y,
                base.chunk_grads[i].grad_b.x,
                base.chunk_grads[i].grad_b.y,
            ];
            for (coord, &ana_val) in ana.iter().enumerate() {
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
                let diff = (ana_val - num).abs();
                let scale = ana_val.abs().max(num.abs()).max(1.0);
                assert!(
                    diff / scale < 1e-5,
                    "tilted-gravity grad mismatch chunk {} coord {}: ana={} num={}",
                    i,
                    coord,
                    ana_val,
                    num
                );
            }
        }
    }

    #[test]
    fn locked_finger_splint_enforces_joint_limits_and_respects_pinch_compatibility() {
        let (base_rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let seed = sample_seed_grip(&base_rig, &hand);
        let spec = HandicapSpec::single(
            AtomicHandicap::LockedFinger {
                finger: FingerId::Ring,
                target_rel_angle: 0.0,
                severity: 1.0,
            },
            1.0,
        );

        let (mut splinted_rig, task) =
            materialize_handicapped_problem(&base_rig, &hand, &seed, &spec, 1.0);

        // Rest pose stays inside the straight splint (0 angle excess).
        let audit_rest = audit_rig_physics(&splinted_rig, &task);
        assert!(audit_rest.max_angle_excess < 1e-10);

        // Violate the Ring PIP splint by sharply bending Ring middle phalanx -> audit must catch it.
        let ring_mid = hand.finger(FingerId::Ring)[2];
        let dir = splinted_rig.chunks[ring_mid].dir();
        let bent = dir.perp(); // 90 deg bend past +/- 0.025 rad splint
        splinted_rig.chunks[ring_mid].anchor_b = splinted_rig.chunks[ring_mid].anchor_a + bent;
        let audit_bent = audit_rig_physics(&splinted_rig, &task);
        assert!(
            audit_bent.max_angle_excess > 1.0,
            "expected splint violation > 1.0 rad, got {}",
            audit_bent.max_angle_excess
        );
        assert!(!audit_bent.hard_pass);

        // Verify ThumbIndexPinch compatibility guard never splints Thumb or Index.
        let mut rng = SplitMix64::new(77);
        for _ in 0..40 {
            let h = ConstraintMutator::sample_compatible_atomic(
                HandicapArchetype::LockedFinger,
                SkillFamily::ThumbIndexPinch,
                0.7,
                &mut rng,
            );
            if let AtomicHandicap::LockedFinger { finger, .. } = h {
                assert!(finger != FingerId::Thumb && finger != FingerId::Index);
            }
        }
    }

    #[test]
    fn goldilocks_bandit_adapts_severity_and_unlocks_compound_handicaps() {
        let mut mutator = ConstraintMutator::new(MutatorConfig::default());
        assert!(!mutator.compound_unlocked());

        let init_sev = mutator.arms[HandicapArchetype::LockedFinger as usize].severity;

        // Effortless tick-0 pass -> severity escalates
        mutator.record_outcome(
            HandicapArchetype::LockedFinger,
            true,
            0.0,
            0.0,
            true,
            false,
            0.02,
        );
        assert!(mutator.arms[HandicapArchetype::LockedFinger as usize].severity > init_sev);
        assert!(!mutator.compound_unlocked());

        // Second distinct atomic graduates in Goldilocks zone -> CompoundPair unlocks!
        mutator.record_outcome(
            HandicapArchetype::TiltedGravity,
            true,
            0.35,
            0.22,
            false,
            false,
            0.28,
        );
        assert!(mutator.compound_unlocked());

        // Over-constrained quarantine -> severity retreats and Goldilocks EMA drops
        let before_q = mutator.arms[HandicapArchetype::NarrowedSupport as usize].severity;
        mutator.record_outcome(
            HandicapArchetype::NarrowedSupport,
            false,
            1.0,
            0.0,
            false,
            true,
            0.40,
        );
        assert!(mutator.arms[HandicapArchetype::NarrowedSupport as usize].severity < before_q);
        assert!(
            mutator.arms[HandicapArchetype::NarrowedSupport as usize].ema_goldilocks
                < mutator.arms[HandicapArchetype::TiltedGravity as usize].ema_goldilocks
        );
    }

    #[test]
    fn self_limiting_curriculum_transitions_from_human_queue_to_open_ended_handicaps() {
        let (base_rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let seed_a = sample_seed_grip(&base_rig, &hand);
        let seed_b = TaskSpec {
            intent: IntentInvariants::thumb_index_pinch(
                &base_rig,
                &hand,
                Some((Vec2::new(-0.80, 2.05), 0.25)),
                (-0.85, 0.85),
                9.81,
            ),
            style: seed_a.style,
        };

        let mut auto = SelfLimitingCurriculum::new(
            base_rig,
            hand,
            CurriculumConfig::default(),
            MutatorConfig::default(),
        );
        auto.enqueue_human_tasks([seed_a, seed_b]);
        let mut rng = SplitMix64::new(2026_1224);

        let fast_pass = CurriculumFeedback {
            final_regime: Regime::Consolidate,
            hard_pass: true,
            entered_region: true,
            draft_accepted_at_tick_zero: false,
            steps_to_converge: 25,
            max_fast_steps: 120,
            peak_progress: 0.18,
            episode_boredom: 0.85,
        };
        let defer = CurriculumFeedback {
            final_regime: Regime::Defer,
            hard_pass: false,
            entered_region: false,
            draft_accepted_at_tick_zero: false,
            steps_to_converge: 120,
            max_fast_steps: 120,
            peak_progress: 0.0,
            episode_boredom: 0.85,
        };

        // 1. Drain the 2 human tasks effortlessly -> fills mastered_seeds & spikes global_boredom
        for _ in 0..2 {
            let (ep, _) = auto.next_episode(&mut rng).unwrap();
            assert!(matches!(ep.source, EpisodeSource::HumanQueue { .. }));
            let ev = auto.record_outcome(fast_pass, 0.10).unwrap();
            assert!(matches!(
                ev,
                AutonomyEvent::Human(CurriculumEvent::Graduated { .. })
            ));
        }
        assert!(auto.in_autonomous_mode());

        // 2. First invented handicap hits Regime::Defer once -> scaffolds down, then graduates!
        let (ep1, spawn1) = auto.next_episode(&mut rng).unwrap();
        assert!(matches!(
            spawn1,
            Some(AutonomyEvent::InventedHandicap { .. })
        ));
        assert!(matches!(
            ep1.source,
            EpisodeSource::AutonomousHandicap {
                is_scaffold_rung: false,
                ..
            }
        ));
        let ev_down = auto.record_outcome(defer, 0.30).unwrap();
        assert!(matches!(
            ev_down,
            AutonomyEvent::HandicapScaffoldDown { .. }
        ));

        // Pass relaxed rung -> promotes back to d = 1.0 -> graduate!
        let (ep2, _) = auto.next_episode(&mut rng).unwrap();
        assert!(matches!(
            ep2.source,
            EpisodeSource::AutonomousHandicap {
                is_scaffold_rung: true,
                ..
            }
        ));
        let ev_up = auto.record_outcome(fast_pass, 0.20).unwrap();
        assert!(matches!(ev_up, AutonomyEvent::HandicapPromoteUp { .. }));

        let (_ep3, _) = auto.next_episode(&mut rng).unwrap();
        let ev_grad = auto.record_outcome(fast_pass, 0.22).unwrap();
        assert!(matches!(
            ev_grad,
            AutonomyEvent::HandicapGraduated {
                scaffolded: true,
                ..
            }
        ));
        assert_eq!(auto.stats.handicaps_graduated, 1);
        assert_eq!(auto.stats.handicaps_graduated_via_scaffold, 1);

        // 3. Continue open-ended self-play for 10 more episodes -> must invent additional handicaps
        for _ in 0..10 {
            let (ep, _) = auto.next_episode(&mut rng).unwrap();
            assert!(matches!(
                ep.source,
                EpisodeSource::AutonomousHandicap { .. }
            ));
            auto.record_outcome(fast_pass, 0.18);
        }
        assert!(auto.stats.handicaps_invented >= 4);
        assert!(auto.mutator.compound_unlocked());
    }

    #[test]
    fn select_highest_contrast_task_prefers_frontier_split_and_breaks_ties_deterministically() {
        assert_eq!(score_candidate_contrast(&[1.0, 1.0, 1.0, 1.0]), 0.0);
        assert_eq!(score_candidate_contrast(&[0.0, 0.0, 0.0, 0.0]), 0.0);
        assert!((score_candidate_contrast(&[1.0, 1.0, 0.0, 0.0]) - 1.0).abs() < 1e-12);

        let candidates = [
            ("all_pass", [1.0, 1.0, 1.0, 1.0]),
            ("all_fail", [0.0, 0.0, 0.0, 0.0]),
            ("frontier_split", [1.0, 1.0, 0.0, 0.0]),
            ("frontier_split_tie", [0.0, 1.0, 0.0, 1.0]),
        ];
        let (idx, contrast) = select_highest_contrast_task(&candidates).expect("non-empty batch");
        assert_eq!(
            idx, 2,
            "must pick first frontier-splitting candidate on tie"
        );
        assert!((contrast - 1.0).abs() < 1e-12);

        let empty: [(&str, [f64; 0]); 0] = [];
        assert_eq!(select_highest_contrast_task(&empty), None);
    }

    #[test]
    fn update_difficulty_scale_zooms_in_on_saturation_and_pulls_back_under_dilution() {
        let cfg = ContrastGovernorConfig::default();
        let mut mutator = ConstraintMutator::new(MutatorConfig::default());
        assert_eq!(mutator.difficulty_scale(), 1.0);

        // Society of Saints saturation: high pass rate > rho_star and high s_sat zoom in.
        let expected_zoom = (1.0
            * (cfg.kappa_d * (0.95 - cfg.rho_star) + cfg.kappa_s * 0.90 - cfg.kappa_u * 0.0).exp())
        .clamp(cfg.d_min_scale, cfg.d_max_scale);
        let zoomed = mutator.update_difficulty_scale(0.95, 0.90, 0.0, &cfg);
        assert!(zoomed > 1.0, "expected zoom-in > 1.0, got {zoomed}");
        assert!((zoomed - expected_zoom).abs() < 1e-12);

        // Verify proposal severity scales up strictly when difficulty_scale > 1.0.
        let (base_rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let seed = [sample_seed_grip(&base_rig, &hand)];
        let (_, scaled_spec) = mutator
            .propose_challenge(&seed, &mut SplitMix64::new(99))
            .expect("proposal generated");
        let mut baseline_mutator = ConstraintMutator::new(MutatorConfig::default());
        let (_, base_spec) = baseline_mutator
            .propose_challenge(&seed, &mut SplitMix64::new(99))
            .expect("baseline proposal generated");
        assert!(
            scaled_spec.target_severity > base_spec.target_severity,
            "zoomed proposal severity {} should exceed baseline {}",
            scaled_spec.target_severity,
            base_spec.target_severity
        );

        // Repeated saturation stays clamped at d_max_scale.
        for _ in 0..40 {
            let d = mutator.update_difficulty_scale(1.0, 1.0, 0.0, &cfg);
            assert!(
                (cfg.d_min_scale..=cfg.d_max_scale).contains(&d),
                "difficulty_scale {d} escaped bounds [{}, {}]",
                cfg.d_min_scale,
                cfg.d_max_scale
            );
        }
        assert_eq!(mutator.difficulty_scale(), cfg.d_max_scale);

        // Dilution pressure: low pass rate and high u_ema pull back below 1.0 and clamp at d_min_scale.
        let mut diluted = ConstraintMutator::new(MutatorConfig::default());
        let pulled = diluted.update_difficulty_scale(0.05, 0.0, 0.95, &cfg);
        assert!(pulled < 1.0, "expected pullback < 1.0, got {pulled}");
        for _ in 0..40 {
            let d = diluted.update_difficulty_scale(0.0, 0.0, 1.0, &cfg);
            assert!(
                (cfg.d_min_scale..=cfg.d_max_scale).contains(&d),
                "difficulty_scale {d} escaped bounds [{}, {}]",
                cfg.d_min_scale,
                cfg.d_max_scale
            );
        }
        assert_eq!(diluted.difficulty_scale(), cfg.d_min_scale);
    }
}
