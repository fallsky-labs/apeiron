use std::collections::VecDeque;

use crate::homeostat::Regime;
use crate::rig::{
    ChunkEnd, FingerId, HandAnatomy, ObjectGripTarget, PinchTarget, PointTarget, RigState,
    StylePrior, TaskSpec,
};
use crate::solver::{BlackBoxEpisodeOutcome, EpisodeOutcome};

/// Skill family inferred automatically from a `TaskSpec`'s active invariants.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SkillFamily {
    OpenPalmSplay = 0,
    ThumbIndexPinch = 1,
    FiveFingerGrip = 2,
}

impl SkillFamily {
    pub fn classify(task: &TaskSpec) -> Self {
        if task.intent.object_grip.is_some() {
            Self::FiveFingerGrip
        } else if !task.intent.pinch_targets.is_empty() {
            Self::ThumbIndexPinch
        } else {
            Self::OpenPalmSplay
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::OpenPalmSplay => "Splay",
            Self::ThumbIndexPinch => "Pinch",
            Self::FiveFingerGrip => "Grip",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CurriculumConfig {
    /// Easiest allowed prerequisite rung d_min in (0, 1).
    pub min_difficulty: f64,
    /// Difficulty drop applied when Regime::Defer triggers prerequisite spawning.
    pub step_down: f64,
    /// Difficulty ramp applied when cross-episode mastery boredom triggers promotion.
    pub ramp_up: f64,
    /// Snap straight to d = 1.0 when within this distance of full difficulty.
    pub snap_to_full_margin: f64,
    /// Cross-episode mastery boredom threshold for promoting to a harder rung.
    pub mastery_boredom_hi: f64,
    /// Partial boredom retention factor on promotion (hysteresis discharge).
    pub boredom_discharge: f64,
    /// Minimum passes required on a prerequisite rung before promoting (unless tick-0 draft passes).
    pub min_passes_per_rung: usize,
    /// Non-deferred failures allowed on the same rung before descending to an easier prerequisite.
    pub max_stalls_before_descend: usize,
    /// Consecutive defers at `min_difficulty` before declaring the root task infeasible.
    pub max_floor_defers: usize,
    /// Total difficulty descents allowed per root task before quarantine.
    pub max_descents_per_root: usize,
    /// Hard ceiling on curriculum episodes spent on any single root task.
    pub max_episodes_per_root: usize,
    /// EMA update rate for per-skill-family competence frontier.
    pub competence_alpha: f64,
}

impl Default for CurriculumConfig {
    fn default() -> Self {
        Self {
            min_difficulty: 0.30,
            step_down: 0.35,
            ramp_up: 0.35,
            snap_to_full_margin: 0.08,
            mastery_boredom_hi: 0.35,
            boredom_discharge: 0.25,
            min_passes_per_rung: 1,
            max_stalls_before_descend: 1,
            max_floor_defers: 1,
            max_descents_per_root: 2,
            max_episodes_per_root: 5,
            competence_alpha: 0.20,
        }
    }
}

/// Episode feedback fed back into the curriculum scheduler after each attempt.
#[derive(Clone, Copy, Debug)]
pub struct CurriculumFeedback {
    pub final_regime: Regime,
    pub hard_pass: bool,
    pub entered_region: bool,
    pub draft_accepted_at_tick_zero: bool,
    pub steps_to_converge: usize,
    pub max_fast_steps: usize,
    pub peak_progress: f64,
    pub episode_boredom: f64,
}

impl CurriculumFeedback {
    pub fn from_black_box(
        res: &BlackBoxEpisodeOutcome,
        max_fast_steps: usize,
        hard_pass: bool,
    ) -> Self {
        let ep_boredom = if res.draft_accepted_at_tick_zero {
            1.0
        } else if res.outcome.final_regime == Regime::Consolidate {
            0.80
        } else {
            0.0
        };
        Self {
            final_regime: res.outcome.final_regime,
            hard_pass,
            entered_region: res.outcome.entered_region,
            draft_accepted_at_tick_zero: res.draft_accepted_at_tick_zero,
            steps_to_converge: res.outcome.steps_to_converge,
            max_fast_steps: max_fast_steps.max(1),
            peak_progress: res.outcome.peak_progress,
            episode_boredom: ep_boredom,
        }
    }

    pub fn from_episode(outcome: &EpisodeOutcome, max_fast_steps: usize, hard_pass: bool) -> Self {
        let ep_boredom = if outcome.final_regime == Regime::Consolidate {
            0.80
        } else {
            0.0
        };
        Self {
            final_regime: outcome.final_regime,
            hard_pass,
            entered_region: outcome.entered_region,
            draft_accepted_at_tick_zero: false,
            steps_to_converge: outcome.steps_to_converge,
            max_fast_steps: max_fast_steps.max(1),
            peak_progress: outcome.peak_progress,
            episode_boredom: ep_boredom,
        }
    }

    #[inline]
    pub fn with_episode_boredom(mut self, boredom: f64) -> Self {
        self.episode_boredom = boredom.clamp(0.0, 1.0);
        self
    }
}

/// Active scaffolding ladder tracking one root task as it descends to prerequisites and ramps back up.
#[derive(Clone, Debug)]
pub struct ActiveTaskLadder {
    pub root_id: usize,
    pub family: SkillFamily,
    pub root_task: TaskSpec,
    pub difficulty: f64,
    pub rung_boredom: f64,
    pub consecutive_passes: usize,
    pub rung_stalls: usize,
    pub floor_defers: usize,
    pub descents: usize,
    pub promotions: usize,
    pub episodes_spent: usize,
}

/// Concrete task emitted by `CurriculumScheduler::next_task` for the solver to execute.
#[derive(Clone, Debug)]
pub struct ScheduledTask {
    pub root_id: usize,
    pub family: SkillFamily,
    pub difficulty: f64,
    pub is_prerequisite: bool,
    pub task: TaskSpec,
}

/// Auditable transition emitted after every episode update.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CurriculumEvent {
    /// Stay on the current rung for another consolidation rep (not yet bored/effortless).
    ContinueRung {
        root_id: usize,
        difficulty: f64,
        rung_boredom: f64,
    },
    /// Regime::Defer or repeated stall spawned an easier prerequisite rung.
    SpawnedPrerequisite {
        root_id: usize,
        from_difficulty: f64,
        to_difficulty: f64,
    },
    /// Mastery boredom crossed `mastery_boredom_hi`; ramped difficulty upward.
    PromotedRung {
        root_id: usize,
        from_difficulty: f64,
        to_difficulty: f64,
        rung_boredom: f64,
    },
    /// Root task passed cleanly at full difficulty d = 1.0.
    Graduated {
        root_id: usize,
        episodes_spent: usize,
        descents: usize,
    },
    /// Failed even at `min_difficulty` (or exhausted budget); quarantined as infeasible.
    Quarantined {
        root_id: usize,
        episodes_spent: usize,
        descents: usize,
    },
}

#[derive(Clone, Debug, Default)]
pub struct CurriculumStats {
    pub total_episodes: usize,
    pub prerequisite_episodes: usize,
    pub prerequisites_spawned: usize,
    pub rung_promotions: usize,
    pub graduated_roots: usize,
    pub graduated_via_scaffold: usize,
    pub quarantined_roots: usize,
    pub quarantined_root_ids: Vec<usize>,
    pub graduated_root_ids: Vec<usize>,
}

/// Synthesize a structurally relaxed prerequisite `TaskSpec` at difficulty `d in [0, 1]`.
/// - `d == 1.0` returns an exact clone of `root_task`.
/// - `d < 1.0` relaxes gravity, support base, `eps_tol`, `StylePrior` extremes, and finger count
///   (e.g. 3-finger tripod -> 4-finger -> 5-finger grip) WITHOUT shrinking solid object radius,
///   so truly impossible oversized boulders stay infeasible and quarantine cleanly.
pub fn synthesize_prerequisite_task(
    root_task: &TaskSpec,
    difficulty: f64,
    base_rig: &RigState,
    hand: &HandAnatomy,
) -> TaskSpec {
    let d = difficulty.clamp(0.0, 1.0);
    if d >= 1.0 - 1e-9 {
        return root_task.clone();
    }

    let relax = 1.0 - d;
    let scale = base_rig.scaffold.global_scale.max(1e-6);
    let root_pin = base_rig.scaffold.root_pin;

    // 1. Physics & tolerance ramp (lighter cantilevered gravity + wider support base & eps_tol)
    let gravity = root_task.intent.gravity * (0.25 + 0.75 * d);
    let base_expand = 0.45 * scale * relax;
    let support_base_x = (
        root_task.intent.support_base_x.0 - base_expand,
        root_task.intent.support_base_x.1 + base_expand,
    );

    // 2. StylePrior ramp: lock structural invariants near neutral flavor first, then dial in S
    let neutral_compact = 0.50;
    let neutral_angular = 0.35;
    let neutral_lean = 0.0;
    let style = StylePrior {
        compactness: neutral_compact + (root_task.style.compactness - neutral_compact) * d,
        angularity: neutral_angular + (root_task.style.angularity - neutral_angular) * d,
        lean_bias: neutral_lean + (root_task.style.lean_bias - neutral_lean) * d,
        eps_tol: root_task.style.eps_tol * (1.0 + 1.50 * relax),
    };

    // 3. Structural sub-skill decomposition per intent type
    // (a) Multi-point splay targets
    let mut point_targets = Vec::with_capacity(root_task.intent.point_targets.len());
    let isolate_splay_arch = d < 0.38 && root_task.intent.point_targets.len() >= 5;
    let arch_tips = [
        hand.fingertip(FingerId::Thumb),
        hand.fingertip(FingerId::Middle),
        hand.fingertip(FingerId::Pinky),
    ];
    for pt in &root_task.intent.point_targets {
        if isolate_splay_arch && !arch_tips.contains(&pt.chunk_id) {
            continue;
        }
        let rest_end = match pt.end {
            ChunkEnd::Proximal => root_pin + base_rig.rest_chunks[pt.chunk_id].0,
            ChunkEnd::Distal => root_pin + base_rig.rest_chunks[pt.chunk_id].1,
        };
        let reach_blend = 0.35 + 0.65 * d;
        point_targets.push(PointTarget {
            chunk_id: pt.chunk_id,
            end: pt.end,
            pos: rest_end + (pt.pos - rest_end) * reach_blend,
            radius: pt.radius * (1.0 + 0.85 * relax),
            weight: pt.weight,
        });
    }

    // (b) Pairwise opposition / Thumb-Index pinch targets
    let mut pinch_targets = Vec::with_capacity(root_task.intent.pinch_targets.len());
    for pinch in &root_task.intent.pinch_targets {
        let rest_a = match pinch.end_a {
            ChunkEnd::Proximal => root_pin + base_rig.rest_chunks[pinch.chunk_a].0,
            ChunkEnd::Distal => root_pin + base_rig.rest_chunks[pinch.chunk_a].1,
        };
        let rest_b = match pinch.end_b {
            ChunkEnd::Proximal => root_pin + base_rig.rest_chunks[pinch.chunk_b].0,
            ChunkEnd::Distal => root_pin + base_rig.rest_chunks[pinch.chunk_b].1,
        };
        let rest_mid = (rest_a + rest_b) * 0.5;
        let anchor = pinch.anchor.map(|(anc_pos, anc_rad)| {
            let pos = rest_mid + (anc_pos - rest_mid) * (0.40 + 0.60 * d);
            (pos, anc_rad * (1.0 + 1.15 * relax))
        });
        pinch_targets.push(PinchTarget {
            chunk_a: pinch.chunk_a,
            end_a: pinch.end_a,
            chunk_b: pinch.chunk_b,
            end_b: pinch.end_b,
            target_gap: pinch.target_gap,
            gap_tol: pinch.gap_tol * (1.0 + 1.50 * relax),
            anchor,
            weight: pinch.weight,
        });
    }

    // (c) Multi-finger circular object grip: tripod (3) -> quad (4) -> full 5-finger wrap.
    //     Object radius is strictly immutable so physically impossible boulders cannot cheat.
    let object_grip = root_task.intent.object_grip.as_ref().map(|grip| {
        let contact_chunks: Vec<(usize, ChunkEnd)> = if grip.contact_chunks.len() >= 5 && d < 0.40 {
            // Tripod opposition prerequisite: Thumb + Index + Middle
            let keep = [
                hand.fingertip(FingerId::Thumb),
                hand.fingertip(FingerId::Index),
                hand.fingertip(FingerId::Middle),
            ];
            grip.contact_chunks
                .iter()
                .copied()
                .filter(|(cid, _)| keep.contains(cid))
                .collect()
        } else if grip.contact_chunks.len() >= 5 && d < 0.72 {
            // 4-finger intermediate prerequisite: drop Pinky until radial/central wrap locks
            let pinky = hand.fingertip(FingerId::Pinky);
            grip.contact_chunks
                .iter()
                .copied()
                .filter(|&(cid, _)| cid != pinky)
                .collect()
        } else {
            grip.contact_chunks.clone()
        };

        let relaxed_closure = grip.closure_tol + (0.78 - grip.closure_tol).max(0.0) * relax;
        ObjectGripTarget {
            center: grip.center,
            radius: grip.radius, // Immutable physical core!
            contact_chunks,
            contact_tol: grip.contact_tol * (1.0 + 1.60 * relax),
            closure_tol: relaxed_closure,
            contact_weight: grip.contact_weight,
            closure_weight: grip.closure_weight * (0.50 + 0.50 * d),
            penetration_weight: grip.penetration_weight * (0.75 + 0.25 * d),
        }
    });

    let gravity_tilt = root_task.intent.gravity_tilt * d;

    TaskSpec {
        intent: crate::rig::IntentInvariants {
            point_targets,
            pinch_targets,
            object_grip,
            support_base_x,
            gravity,
            gravity_tilt,
        },
        style,
    }
}

/// Self-directed homeostatic curriculum scheduler managing root tasks, prerequisite ladders,
/// boredom-driven difficulty ramping, and impossibility quarantine.
#[derive(Clone, Debug)]
pub struct CurriculumScheduler {
    pub cfg: CurriculumConfig,
    pub base_rig: RigState,
    pub hand: HandAnatomy,
    queue: VecDeque<(usize, TaskSpec)>,
    next_root_id: usize,
    pub active: Option<ActiveTaskLadder>,
    /// Per-skill-family competence estimate in [min_difficulty, 1.0].
    pub family_competence: [f64; 3],
    pub stats: CurriculumStats,
}

impl CurriculumScheduler {
    pub fn new(base_rig: RigState, hand: HandAnatomy, cfg: CurriculumConfig) -> Self {
        Self {
            cfg,
            base_rig,
            hand,
            queue: VecDeque::new(),
            next_root_id: 0,
            active: None,
            // Start optimistic at full difficulty so Regime::Defer genuinely discovers prerequisites.
            family_competence: [1.0; 3],
            stats: CurriculumStats::default(),
        }
    }

    pub fn enqueue_task(&mut self, task: TaskSpec) -> usize {
        let id = self.next_root_id;
        self.next_root_id += 1;
        self.queue.push_back((id, task));
        id
    }

    pub fn enqueue_many<I: IntoIterator<Item = TaskSpec>>(&mut self, tasks: I) {
        for t in tasks {
            self.enqueue_task(t);
        }
    }

    pub fn is_finished(&self) -> bool {
        self.active.is_none() && self.queue.is_empty()
    }

    pub fn remaining_roots(&self) -> usize {
        self.queue.len() + usize::from(self.active.is_some())
    }

    /// Return the next concrete `ScheduledTask` to run (either an active prerequisite rung
    /// or the next queued root task).
    pub fn next_task(&mut self) -> Option<ScheduledTask> {
        if self.active.is_none() {
            let (root_id, root_task) = self.queue.pop_front()?;
            let family = SkillFamily::classify(&root_task);
            // Always probe newly dequeued roots at full difficulty d = 1.0 first so solvable
            // roots graduate directly without burning budget on relaxed rungs; descend only on failure.
            let init_d = 1.0;
            self.active = Some(ActiveTaskLadder {
                root_id,
                family,
                root_task,
                difficulty: init_d,
                rung_boredom: 0.0,
                consecutive_passes: 0,
                rung_stalls: 0,
                floor_defers: 0,
                descents: 0,
                promotions: 0,
                episodes_spent: 0,
            });
        }

        let ladder = self.active.as_ref()?;
        let is_prereq = ladder.difficulty < 1.0 - 1e-9;
        let task = synthesize_prerequisite_task(
            &ladder.root_task,
            ladder.difficulty,
            &self.base_rig,
            &self.hand,
        );

        Some(ScheduledTask {
            root_id: ladder.root_id,
            family: ladder.family,
            difficulty: ladder.difficulty,
            is_prerequisite: is_prereq,
            task,
        })
    }

    /// Update the active scaffolding ladder from the episode's homeostatic outcome.
    pub fn record_outcome(&mut self, fb: CurriculumFeedback) -> Option<CurriculumEvent> {
        let mut ladder = self.active.take()?;
        let f_idx = ladder.family as usize;
        let at_full = ladder.difficulty >= 1.0 - 1e-9;
        let at_floor = ladder.difficulty <= self.cfg.min_difficulty + 1e-6;

        ladder.episodes_spent += 1;
        self.stats.total_episodes += 1;
        if !at_full {
            self.stats.prerequisite_episodes += 1;
        }

        let solved = fb.final_regime != Regime::Defer
            && (fb.hard_pass || (fb.final_regime == Regime::Consolidate && fb.entered_region));

        if solved {
            ladder.consecutive_passes += 1;
            ladder.rung_stalls = 0;
            ladder.floor_defers = 0;

            // Update cross-episode mastery boredom: spikes fast on tick-0 drafts / effortless solves.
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

            // Nudge skill-family competence upward toward this mastered rung.
            let a = self.cfg.competence_alpha;
            let target_c = (ladder.difficulty + 0.15).min(1.0);
            if target_c > self.family_competence[f_idx] {
                self.family_competence[f_idx] =
                    (1.0 - a) * self.family_competence[f_idx] + a * target_c;
            }

            // 1. Full difficulty solved -> Graduate root task!
            if at_full {
                self.stats.graduated_roots += 1;
                if ladder.descents > 0 {
                    self.stats.graduated_via_scaffold += 1;
                }
                self.stats.graduated_root_ids.push(ladder.root_id);
                return Some(CurriculumEvent::Graduated {
                    root_id: ladder.root_id,
                    episodes_spent: ladder.episodes_spent,
                    descents: ladder.descents,
                });
            }

            // 2. Prerequisite rung solved -> Promote when boredom signals mastery (or tick-0 draft)
            let effortless_fast_track = fb.draft_accepted_at_tick_zero || ease >= 0.78;
            let ready_to_promote = ladder.rung_boredom >= self.cfg.mastery_boredom_hi
                && (ladder.consecutive_passes >= self.cfg.min_passes_per_rung
                    || effortless_fast_track);

            if ready_to_promote {
                let from_d = ladder.difficulty;
                let mut next_d = (from_d + self.cfg.ramp_up).min(1.0);
                if 1.0 - next_d <= self.cfg.snap_to_full_margin {
                    next_d = 1.0;
                }
                let peak_b = ladder.rung_boredom;
                ladder.difficulty = next_d;
                ladder.rung_boredom *= self.cfg.boredom_discharge;
                ladder.consecutive_passes = 0;
                ladder.rung_stalls = 0;
                ladder.promotions += 1;
                self.stats.rung_promotions += 1;

                let event = CurriculumEvent::PromotedRung {
                    root_id: ladder.root_id,
                    from_difficulty: from_d,
                    to_difficulty: next_d,
                    rung_boredom: peak_b,
                };
                self.active = Some(ladder);
                return Some(event);
            }

            // Keep drilling this rung until mastery boredom crosses threshold (respect episode cap)
            if ladder.episodes_spent >= self.cfg.max_episodes_per_root {
                self.stats.quarantined_roots += 1;
                self.stats.quarantined_root_ids.push(ladder.root_id);
                return Some(CurriculumEvent::Quarantined {
                    root_id: ladder.root_id,
                    episodes_spent: ladder.episodes_spent,
                    descents: ladder.descents,
                });
            }

            let event = CurriculumEvent::ContinueRung {
                root_id: ladder.root_id,
                difficulty: ladder.difficulty,
                rung_boredom: ladder.rung_boredom,
            };
            self.active = Some(ladder);
            return Some(event);
        }

        // Unsolved episode: Regime::Defer or budget exhaustion stall
        ladder.consecutive_passes = 0;
        ladder.rung_boredom *= 0.25;

        let deferred = fb.final_regime == Regime::Defer;
        if deferred {
            if at_floor {
                ladder.floor_defers += 1;
            }
        } else {
            ladder.rung_stalls += 1;
        }

        let should_descend = deferred || ladder.rung_stalls >= self.cfg.max_stalls_before_descend;
        let hit_budget_cap = ladder.episodes_spent >= self.cfg.max_episodes_per_root;
        let infeasible_at_floor = at_floor
            && (ladder.floor_defers >= self.cfg.max_floor_defers
                || ladder.rung_stalls >= self.cfg.max_stalls_before_descend * 2);
        let exhausted_descents =
            should_descend && ladder.descents >= self.cfg.max_descents_per_root;

        if hit_budget_cap || infeasible_at_floor || exhausted_descents {
            self.stats.quarantined_roots += 1;
            self.stats.quarantined_root_ids.push(ladder.root_id);
            return Some(CurriculumEvent::Quarantined {
                root_id: ladder.root_id,
                episodes_spent: ladder.episodes_spent,
                descents: ladder.descents,
            });
        }

        if should_descend && !at_floor {
            let from_d = ladder.difficulty;
            let mut next_d = (from_d - self.cfg.step_down).max(self.cfg.min_difficulty);
            if (next_d - self.cfg.min_difficulty).abs() < 1e-9 {
                next_d = self.cfg.min_difficulty;
            }
            ladder.difficulty = next_d;
            ladder.rung_boredom = 0.0;
            ladder.rung_stalls = 0;
            ladder.descents += 1;
            self.stats.prerequisites_spawned += 1;

            // Pull family competence gently down toward the newly spawned prerequisite frontier.
            let a = self.cfg.competence_alpha;
            self.family_competence[f_idx] = ((1.0 - a) * self.family_competence[f_idx]
                + a * next_d)
                .clamp(self.cfg.min_difficulty, 1.0);

            let event = CurriculumEvent::SpawnedPrerequisite {
                root_id: ladder.root_id,
                from_difficulty: from_d,
                to_difficulty: next_d,
            };
            self.active = Some(ladder);
            return Some(event);
        }

        let event = CurriculumEvent::ContinueRung {
            root_id: ladder.root_id,
            difficulty: ladder.difficulty,
            rung_boredom: ladder.rung_boredom,
        };
        self.active = Some(ladder);
        Some(event)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Vec2;
    use crate::rig::IntentInvariants;

    fn make_hard_grip_task(base_rig: &RigState, hand: &HandAnatomy, radius: f64) -> TaskSpec {
        let mut intent = IntentInvariants::five_finger_grip(
            base_rig,
            hand,
            Vec2::new(-0.10, 1.85 + radius),
            radius,
            (-0.55, 0.55),
            12.0,
        );
        if let Some(g) = &mut intent.object_grip {
            g.closure_tol = 0.42;
        }
        TaskSpec {
            intent,
            style: StylePrior {
                compactness: 0.85,
                angularity: 0.85,
                lean_bias: -0.50,
                eps_tol: 0.30,
            },
        }
    }

    #[test]
    fn prerequisite_at_full_difficulty_is_exact_identity() {
        let (base_rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let root = make_hard_grip_task(&base_rig, &hand, 0.48);
        let full = synthesize_prerequisite_task(&root, 1.0, &base_rig, &hand);

        assert_eq!(full.intent.gravity, root.intent.gravity);
        assert_eq!(full.style.eps_tol, root.style.eps_tol);
        assert_eq!(full.style.compactness, root.style.compactness);
        assert_eq!(
            full.intent
                .object_grip
                .as_ref()
                .unwrap()
                .contact_chunks
                .len(),
            5
        );
    }

    #[test]
    fn grip_prerequisites_decompose_tripod_to_five_finger_with_immutable_radius() {
        let (base_rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let root = make_hard_grip_task(&base_rig, &hand, 2.25); // Oversized boulder

        let easy = synthesize_prerequisite_task(&root, 0.30, &base_rig, &hand);
        let mid = synthesize_prerequisite_task(&root, 0.65, &base_rig, &hand);
        let full = synthesize_prerequisite_task(&root, 1.00, &base_rig, &hand);

        let g_easy = easy.intent.object_grip.as_ref().unwrap();
        let g_mid = mid.intent.object_grip.as_ref().unwrap();
        let g_full = full.intent.object_grip.as_ref().unwrap();

        assert_eq!(g_easy.contact_chunks.len(), 3); // Tripod (Thumb + Index + Middle)
        assert_eq!(g_mid.contact_chunks.len(), 4); // 4-finger intermediate
        assert_eq!(g_full.contact_chunks.len(), 5); // Full 5-finger wrap

        // Solid object radius MUST remain unchanged so impossible boulders cannot cheat.
        assert_eq!(g_easy.radius, 2.25);
        assert_eq!(g_mid.radius, 2.25);
        assert_eq!(g_full.radius, 2.25);

        // Gravity & tolerance relax monotonically.
        assert!(
            easy.intent.gravity < mid.intent.gravity && mid.intent.gravity < full.intent.gravity
        );
        assert!(easy.style.eps_tol > mid.style.eps_tol && mid.style.eps_tol > full.style.eps_tol);
    }

    #[test]
    fn defer_spawns_prerequisite_and_boredom_ramps_back_to_graduation() {
        let (base_rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let root = make_hard_grip_task(&base_rig, &hand, 0.48);

        let mut sched = CurriculumScheduler::new(base_rig, hand, CurriculumConfig::default());
        let root_id = sched.enqueue_task(root);

        // 1. Hard root task at d = 1.0 hits Regime::Defer -> spawns prerequisite at d = 0.65
        let t0 = sched.next_task().unwrap();
        assert_eq!(t0.difficulty, 1.0);
        assert!(!t0.is_prerequisite);
        let ev1 = sched
            .record_outcome(CurriculumFeedback {
                final_regime: Regime::Defer,
                hard_pass: false,
                entered_region: false,
                draft_accepted_at_tick_zero: false,
                steps_to_converge: 120,
                max_fast_steps: 120,
                peak_progress: 0.0,
                episode_boredom: 0.85,
            })
            .unwrap();
        assert_eq!(
            ev1,
            CurriculumEvent::SpawnedPrerequisite {
                root_id,
                from_difficulty: 1.0,
                to_difficulty: 0.65,
            }
        );

        // 2. d = 0.65 also defers -> descends to tripod prerequisite at d = 0.30
        let t1 = sched.next_task().unwrap();
        assert!(t1.is_prerequisite);
        assert_eq!(
            t1.task
                .intent
                .object_grip
                .as_ref()
                .unwrap()
                .contact_chunks
                .len(),
            4
        );
        let ev2 = sched
            .record_outcome(CurriculumFeedback {
                final_regime: Regime::Defer,
                hard_pass: false,
                entered_region: false,
                draft_accepted_at_tick_zero: false,
                steps_to_converge: 120,
                max_fast_steps: 120,
                peak_progress: 0.0,
                episode_boredom: 0.85,
            })
            .unwrap();
        assert_eq!(
            ev2,
            CurriculumEvent::SpawnedPrerequisite {
                root_id,
                from_difficulty: 0.65,
                to_difficulty: 0.30,
            }
        );

        // 3. Tripod prerequisite solves effortlessly -> mastery boredom promotes back to d = 0.65
        let t2 = sched.next_task().unwrap();
        assert_eq!(
            t2.task
                .intent
                .object_grip
                .as_ref()
                .unwrap()
                .contact_chunks
                .len(),
            3
        );
        let ev3 = sched
            .record_outcome(CurriculumFeedback {
                final_regime: Regime::Consolidate,
                hard_pass: true,
                entered_region: true,
                draft_accepted_at_tick_zero: false,
                steps_to_converge: 18,
                max_fast_steps: 120,
                peak_progress: 0.15,
                episode_boredom: 0.80,
            })
            .unwrap();
        assert!(matches!(
            ev3,
            CurriculumEvent::PromotedRung {
                from_difficulty,
                to_difficulty,
                ..
            } if (from_difficulty - 0.30).abs() < 1e-9 && (to_difficulty - 0.65).abs() < 1e-9
        ));

        // 4. d = 0.65 solves cleanly at tick-0 draft -> promotes straight back to full d = 1.0
        let _ = sched.next_task().unwrap();
        let ev4 = sched
            .record_outcome(CurriculumFeedback {
                final_regime: Regime::Consolidate,
                hard_pass: true,
                entered_region: true,
                draft_accepted_at_tick_zero: true,
                steps_to_converge: 0,
                max_fast_steps: 120,
                peak_progress: 0.0,
                episode_boredom: 1.0,
            })
            .unwrap();
        assert!(matches!(
            ev4,
            CurriculumEvent::PromotedRung { to_difficulty, .. } if (to_difficulty - 1.0).abs() < 1e-9
        ));

        // 5. Full root task at d = 1.0 solves -> Graduates!
        let t_full = sched.next_task().unwrap();
        assert!(!t_full.is_prerequisite);
        let ev5 = sched
            .record_outcome(CurriculumFeedback {
                final_regime: Regime::Consolidate,
                hard_pass: true,
                entered_region: true,
                draft_accepted_at_tick_zero: false,
                steps_to_converge: 32,
                max_fast_steps: 120,
                peak_progress: 0.12,
                episode_boredom: 0.80,
            })
            .unwrap();
        assert!(matches!(
            ev5,
            CurriculumEvent::Graduated {
                root_id: id,
                descents: 2,
                ..
            } if id == root_id
        ));
        assert_eq!(sched.stats.graduated_via_scaffold, 1);
        assert!(sched.is_finished());
    }

    #[test]
    fn impossible_task_is_quarantined_cleanly_at_floor() {
        let (base_rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let boulder = make_hard_grip_task(&base_rig, &hand, 2.45);
        let solvable = make_hard_grip_task(&base_rig, &hand, 0.48);

        let mut sched = CurriculumScheduler::new(base_rig, hand, CurriculumConfig::default());
        let bad_id = sched.enqueue_task(boulder);
        let good_id = sched.enqueue_task(solvable);

        let defer_fb = CurriculumFeedback {
            final_regime: Regime::Defer,
            hard_pass: false,
            entered_region: false,
            draft_accepted_at_tick_zero: false,
            steps_to_converge: 120,
            max_fast_steps: 120,
            peak_progress: 0.0,
            episode_boredom: 0.85,
        };

        let mut quarantined = false;
        for _ in 0..10 {
            let st = sched.next_task().unwrap();
            assert_eq!(st.root_id, bad_id);
            if matches!(
                sched.record_outcome(defer_fb),
                Some(CurriculumEvent::Quarantined { root_id, .. }) if root_id == bad_id
            ) {
                quarantined = true;
                break;
            }
        }

        assert!(quarantined, "impossible boulder was not quarantined");
        assert_eq!(sched.stats.quarantined_roots, 1);
        // Scheduler immediately moves on to the next queued root task.
        let next = sched.next_task().unwrap();
        assert_eq!(next.root_id, good_id);
    }
}
