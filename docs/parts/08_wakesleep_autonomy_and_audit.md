Refactor our slow-loop consolidation in solver.rs and policy.rs into an explicit Wake/Sleep pendulum—plastic fast exploration during Wake swings followed by offline surprise-replay depth distillation and Fisher consolidation during Sleep swings—and benchmark it against interleaved EWC.

Drop the Wake/Sleep consolidation primitives into src/policy.rs, add the WakeSleepPendulum controller to src/solver.rs, append the 2-phase continual-learning benchmark to src/bench.rs, and wire --wakesleep into src/main.rs.
1. Architecture: Interleaved EWC vs. Wake/Sleep Pendulum
Phase / Property	Interleaved EWC (Prior Default)	Wake/Sleep Pendulum
Slow Policy During Exploration	Updated every 6 episodes against a shifting anchor	Strictly frozen during Wake (zero mid-exploration weight drift)
Fast Physics (DirectChunkIdm)	Fixed schedule (every 4 eps, lr = 2.5e-3)	High-plasticity Wake (every 2 eps, lr = 3.5e-3) + fine offline Sleep replay (16 steps, lr = 1.5e-3)
Replay Priority Signal	Static peak_progress from episode end	Live Depth-Distillation Surprise: RMS discrepancy between tick-0 1-shot draft and deep fast-loop solved pose, re-scored before Sleep
Consolidation Schedule	Short 4-step pulses at constant LR	Cosine-tapered Sleep sweeps mixing 65% fresh Wake discoveries + 35% skill-balanced Long-Term Archive
Fisher & Capacity Hygiene	Noisy mid-stream Fisher snapshots; stale Adam moments	Fisher-protected synaptic downscaling (frees low-Fisher capacity) → clean basin Fisher snapshot → Adam moment reset
2. Updates to src/policy.rs
A. Add Optimizer Reset & Fisher-Protected Synaptic Downscaling to impl Mlp

Append these two methods inside impl Mlp in src/policy.rs:
Rust

    /// Clear Adam first/second moments at the end of a Sleep swing so curvature from an
    /// earlier task phase cannot push weights across Fisher walls in the next cycle.
    pub fn reset_adam_state(&mut self) {
        self.adam_m.fill(0.0);
        self.adam_v.fill(0.0);
        self.adam_step = 0;
    }

    /// Homeostatic synaptic downscaling during Sleep: gently shrinks low-Fisher (unused)
    /// weights toward zero to free plastic capacity while protecting high-Fisher anchored weights.
    pub fn synaptic_downscale(&mut self, decay: f64) {
        if decay <= 0.0 || self.params.is_empty() {
            return;
        }
        let mean_f = self.fisher.iter().sum::<f64>() / (self.params.len() as f64);
        let f_scale = mean_f.max(1e-6);

        for j in 0..self.params.len() {
            let protect = if self.has_anchor {
                self.fisher[j] / (self.fisher[j] + f_scale)
            } else {
                0.0
            };
            let shrink = (decay * (1.0 - protect)).clamp(0.0, 0.25);
            self.params[j] *= 1.0 - shrink;
        }
    }

B. Add Skill-Balanced Eviction to ConsolidationBuffer

Add this helper and two methods to impl ConsolidationBuffer in src/policy.rs so the Long-Term Archive never lets a burst of Phase-B (Grip) episodes crowd out consolidated Phase-A (Splay/Pinch) memories:
Rust

#[inline]
fn trace_skill_bucket(task: &TaskSpec) -> usize {
    if task.intent.object_grip.is_some() {
        2 // Grip
    } else if !task.intent.pinch_targets.is_empty() {
        1 // Pinch
    } else {
        0 // Splay / Single-Reach
    }
}

Rust

// Inside `impl ConsolidationBuffer`:

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Skill-balanced insertion for the Long-Term Sleep Archive: when full, evicts the
    /// lowest-priority entry from the most over-represented skill bucket (Splay / Pinch / Grip).
    pub fn push_balanced(&mut self, trace: ConsolidatedTrace) {
        if self.entries.len() < self.capacity {
            self.entries.push(trace);
            return;
        }

        let mut counts = [0usize; 3];
        for e in &self.entries {
            counts[trace_skill_bucket(&e.task)] += 1;
        }
        let max_bucket = counts
            .iter()
            .enumerate()
            .max_by_key(|&(_, &c)| c)
            .map(|(b, _)| b)
            .unwrap_or(0);

        let mut victim_idx = 0usize;
        let mut worst_prio = f64::INFINITY;
        for (i, e) in self.entries.iter().enumerate() {
            if trace_skill_bucket(&e.task) == max_bucket && e.priority < worst_prio {
                worst_prio = e.priority;
                victim_idx = i;
            }
        }
        self.entries.remove(victim_idx);
        self.entries.push(trace);
    }

C. Add Forward-Only Depth-Distillation Discrepancy & sleep_consolidate

Add trace_distillation_loss to MonolithicPolicy and FactoredChunkPolicy, then append SleepConsolidationConfig, SleepCycleReport, and the new Policy methods to src/policy.rs:
Rust

// Inside `impl MonolithicPolicy`:

    /// Forward-only RMS normalized discrepancy between 1-shot draft and deep-loop solved pose.
    pub fn trace_distillation_loss(&self, trace: &ConsolidatedTrace) -> f64 {
        let inv_span = 1.0 / trace.spatial_span.max(EPS);
        let feat = encode_task_features(&trace.task, trace.root_pin, trace.spatial_span);
        let pred = self.net.forward(&feat);
        let mut sq = 0.0;
        let denom = pred.len().max(1) as f64;

        for (i, (&(ta, tb), &(ra, rb))) in trace
            .target_chunks
            .iter()
            .zip(&trace.rest_chunks)
            .enumerate()
        {
            let base = i * 4;
            let base_a = trace.root_pin + ra;
            let base_b = trace.root_pin + rb;
            let targets = [
                (ta.x - base_a.x) * inv_span,
                (ta.y - base_a.y) * inv_span,
                (tb.x - base_b.x) * inv_span,
                (tb.y - base_b.y) * inv_span,
            ];
            for k in 0..4 {
                let err = pred[base + k] - targets[k];
                sq += err * err;
            }
        }
        (sq / denom).sqrt()
    }

Rust

// Inside `impl FactoredChunkPolicy`:

    /// Forward-only RMS normalized discrepancy between 1-shot residual draft (macro + tree micro)
    /// and deep-loop solved pose—measures exact Dory 2.0-style depth-distillation surprise.
    pub fn trace_distillation_loss(&self, trace: &ConsolidatedTrace) -> f64 {
        let span = trace.spatial_span;
        let inv_span = 1.0 / span.max(EPS);
        let root = trace.root_pin;
        let n = trace.target_chunks.len();

        let task_feat = encode_task_features(&trace.task, root, span);
        let m_pred = self.macro_net.forward(&task_feat);
        let mut m_sq = 0.0;
        for (k, (&(_cid, gpos), &(_, rg))) in trace
            .target_guides
            .iter()
            .zip(&trace.rest_guides)
            .enumerate()
        {
            let rest_g = root + rg;
            let ex = m_pred[k * 2] - (gpos.x - rest_g.x) * inv_span;
            let ey = m_pred[k * 2 + 1] - (gpos.y - rest_g.y) * inv_span;
            m_sq += ex * ex + ey * ey;
        }
        let macro_mse = m_sq / (m_pred.len().max(1) as f64);

        let max_depth = trace.chunk_depth.iter().copied().max().unwrap_or(1).max(1);
        let mut pred_msgs = vec![[0.0; MSG_DIM]; n];
        let mut c_sq = 0.0;

        for &i in &trace.topo_order {
            let (parent_distal, parent_dir, parent_shift, parent_msg) = match trace.parent_chunk[i]
            {
                Some(p) => {
                    let (pa, pb) = trace.target_chunks[p];
                    let p_rest_b = root + trace.rest_chunks[p].1;
                    (pb, (pb - pa).normalized_or_zero(), pb - p_rest_b, pred_msgs[p])
                }
                None => (root, Vec2::new(0.0, 1.0), Vec2::zero(), [0.0; MSG_DIM]),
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
                span,
                &trace.task,
            );
            let pred = self.micro_net.forward(&m_feat);
            let (ta, tb) = trace.target_chunks[i];
            let (ra, rb) = trace.rest_chunks[i];
            let base_a = root + ra + parent_shift;
            let base_b = root + rb + parent_shift;
            let targets = [
                (ta.x - base_a.x) * inv_span,
                (ta.y - base_a.y) * inv_span,
                (tb.x - base_b.x) * inv_span,
                (tb.y - base_b.y) * inv_span,
            ];
            for k in 0..4 {
                let err = pred[k] - targets[k];
                c_sq += err * err;
            }
            pred_msgs[i].copy_from_slice(&pred[4..4 + MSG_DIM]);
        }

        let micro_mse = c_sq / ((n * 4).max(1) as f64);
        (0.5 * (macro_mse + micro_mse)).sqrt()
    }

Now append SleepConsolidationConfig, SleepCycleReport, and the Sleep methods on Policy:
Rust

/// Configuration for offline Sleep-swing depth distillation + Fisher consolidation.
#[derive(Clone, Copy, Debug)]
pub struct SleepConsolidationConfig {
    pub lr_max: f64,
    pub lr_min: f64,
    pub lambda_ewc: f64,
    pub fisher_decay: f64,
    pub max_grad_norm: f64,
    pub batch_size: usize,
    pub sleep_grad_steps: usize,
    pub fisher_samples: usize,
    /// Fraction of each Sleep minibatch drawn from fresh Wake discoveries vs. Long-Term Archive.
    pub wake_replay_ratio: f64,
    /// Fisher-protected synaptic downscaling rate applied before refreshing the Fisher anchor.
    pub synaptic_downscale_decay: f64,
    pub reset_adam_after_sleep: bool,
    pub use_ewc: bool,
}

impl Default for SleepConsolidationConfig {
    fn default() -> Self {
        Self {
            lr_max: 3.0e-3,
            lr_min: 6.0e-4,
            lambda_ewc: 32.0,
            fisher_decay: 0.78,
            max_grad_norm: 2.0,
            batch_size: 16,
            sleep_grad_steps: 22,
            fisher_samples: 24,
            wake_replay_ratio: 0.65,
            synaptic_downscale_decay: 0.012,
            reset_adam_after_sleep: true,
            use_ewc: true,
        }
    }
}

/// Telemetry emitted after every completed Sleep swing.
#[derive(Clone, Copy, Debug)]
pub struct SleepCycleReport {
    pub cycle_idx: usize,
    pub wake_traces_distilled: usize,
    pub archive_size_after: usize,
    pub pre_sleep_distill_err: f64,
    pub post_sleep_distill_err: f64,
    pub final_sleep_loss: f64,
    pub policy_grad_steps: usize,
    pub idm_grad_steps: usize,
}

Add these methods inside impl Policy:
Rust

    /// RMS normalized discrepancy between tick-0 1-shot draft and deep-loop solved target.
    pub fn trace_distillation_loss(&self, trace: &ConsolidatedTrace) -> f64 {
        match self {
            Self::Monolithic(p) => p.trace_distillation_loss(trace),
            Self::Factored(p) => p.trace_distillation_loss(trace),
        }
    }

    /// Re-score every trace in `buffer` by live depth-distillation surprise so unresolved
    /// 1-shot blind spots get drilled hardest during Sleep replay.
    pub fn refresh_distillation_priorities(&self, buffer: &mut ConsolidationBuffer) -> f64 {
        if buffer.is_empty() {
            return 0.0;
        }
        let mut err_sum = 0.0;
        for entry in &mut buffer.entries {
            let err = self.trace_distillation_loss(entry);
            err_sum += err;
            entry.priority = (err + 0.15 * entry.priority.min(1.0)).max(0.05);
        }
        err_sum / (buffer.len() as f64)
    }

    fn apply_sleep_hygiene(&mut self, downscale_decay: f64, reset_adam: bool) {
        match self {
            Self::Monolithic(p) => {
                p.net.synaptic_downscale(downscale_decay);
                if reset_adam {
                    p.net.reset_adam_state();
                }
            }
            Self::Factored(p) => {
                p.macro_net.synaptic_downscale(downscale_decay);
                p.micro_net.synaptic_downscale(downscale_decay);
                if reset_adam {
                    p.macro_net.reset_adam_state();
                    p.micro_net.reset_adam_state();
                }
            }
        }
    }

    /// Execute a full offline Sleep swing:
    /// 1. Re-score Wake + Archive traces by live 1-shot vs. deep-loop depth-distillation surprise.
    /// 2. Run cosine-tapered Tree-BPTT + EWC distillation steps mixing fresh Wake & Archive traces.
    /// 3. Apply Fisher-protected synaptic downscaling to reclaim low-importance capacity.
    /// 4. Snapshot clean diagonal Fisher anchor across the merged distribution & reset Adam state.
    /// 5. Promote Wake traces into the skill-balanced Long-Term Archive and drain `wake_buffer`.
    pub fn sleep_consolidate(
        &mut self,
        cycle_idx: usize,
        wake_buffer: &mut ConsolidationBuffer,
        archive_buffer: &mut ConsolidationBuffer,
        cfg: &SleepConsolidationConfig,
        rng: &mut SplitMix64,
    ) -> SleepCycleReport {
        let wake_count = wake_buffer.len();
        if wake_count == 0 && archive_buffer.is_empty() {
            return SleepCycleReport {
                cycle_idx,
                wake_traces_distilled: 0,
                archive_size_after: archive_buffer.len(),
                pre_sleep_distill_err: 0.0,
                post_sleep_distill_err: 0.0,
                final_sleep_loss: 0.0,
                policy_grad_steps: 0,
                idm_grad_steps: 0,
            };
        }

        // 1. Live depth-distillation surprise scoring
        let pre_err = if wake_count > 0 {
            self.refresh_distillation_priorities(wake_buffer)
        } else {
            self.refresh_distillation_priorities(archive_buffer)
        };
        if !archive_buffer.is_empty() {
            self.refresh_distillation_priorities(archive_buffer);
        }

        // 2. Cosine-annealed surprise-replay depth distillation against prior EWC anchor
        let steps = cfg.sleep_grad_steps.max(1);
        let mut last_loss = 0.0;
        let denom_s = (steps.saturating_sub(1)).max(1) as f64;

        for s in 0..steps {
            let frac = (s as f64) / denom_s;
            let lr = cfg.lr_min + 0.5 * (cfg.lr_max - cfg.lr_min) * (1.0 + (PI * frac).cos());

            let (n_wake, n_arch) = if wake_buffer.is_empty() {
                (0, cfg.batch_size.min(archive_buffer.len()))
            } else if archive_buffer.is_empty() {
                (cfg.batch_size.min(wake_buffer.len()), 0)
            } else {
                let nw = ((cfg.batch_size as f64) * cfg.wake_replay_ratio)
                    .round()
                    .clamp(1.0, (cfg.batch_size - 1).max(1) as f64)
                    as usize;
                let na = cfg.batch_size.saturating_sub(nw).max(1);
                (nw.min(wake_buffer.len()), na.min(archive_buffer.len()))
            };

            let w_idxs = wake_buffer.sample_indices(n_wake, rng);
            let a_idxs = archive_buffer.sample_indices(n_arch, rng);
            let mut batch: Vec<&ConsolidatedTrace> = Vec::with_capacity(w_idxs.len() + a_idxs.len());
            for i in w_idxs {
                batch.push(&wake_buffer.entries[i]);
            }
            for i in a_idxs {
                batch.push(&archive_buffer.entries[i]);
            }

            let step_cfg = ConsolidationConfig {
                lr,
                lambda_ewc: cfg.lambda_ewc,
                fisher_decay: cfg.fisher_decay,
                max_grad_norm: cfg.max_grad_norm,
                batch_size: batch.len(),
                grad_steps: 1,
            };
            last_loss = match self {
                Self::Monolithic(p) => p.train_batch(&batch, &step_cfg, cfg.use_ewc),
                Self::Factored(p) => p.train_batch(&batch, &step_cfg, cfg.use_ewc),
            };
        }

        // 3. Fisher-protected synaptic downscaling BEFORE refreshing the new Fisher anchor
        self.apply_sleep_hygiene(cfg.synaptic_downscale_decay, false);

        // Measure post-sleep depth-distillation error on fresh Wake memories
        let post_err = if wake_count > 0 {
            self.refresh_distillation_priorities(wake_buffer)
        } else {
            self.refresh_distillation_priorities(archive_buffer)
        };

        // 4. Promote Wake traces into the skill-balanced Long-Term Archive and drain Wake buffer
        for tr in wake_buffer.entries.drain(..) {
            archive_buffer.push_balanced(tr);
        }

        // 5. Snapshot clean diagonal Fisher anchor across the updated balanced archive
        if cfg.use_ewc && !archive_buffer.is_empty() {
            let f_n = cfg.fisher_samples.min(archive_buffer.len()).max(1);
            let f_idxs = archive_buffer.sample_indices(f_n, rng);
            let f_batch: Vec<&ConsolidatedTrace> =
                f_idxs.iter().map(|&i| &archive_buffer.entries[i]).collect();
            match self {
                Self::Monolithic(p) => p.consolidate_ewc(&f_batch, cfg.fisher_decay),
                Self::Factored(p) => p.consolidate_ewc(&f_batch, cfg.fisher_decay),
            }
        }

        // 6. Reset Adam moments cleanly before swinging back into Wake
        if cfg.reset_adam_after_sleep {
            self.apply_sleep_hygiene(0.0, true);
        }

        SleepCycleReport {
            cycle_idx,
            wake_traces_distilled: wake_count,
            archive_size_after: archive_buffer.len(),
            pre_sleep_distill_err: pre_err,
            post_sleep_distill_err: post_err,
            final_sleep_loss: last_loss,
            policy_grad_steps: steps,
            idm_grad_steps: 0,
        }
    }

3. Add the Explicit WakeSleepPendulum Controller to src/solver.rs

Update the policy import at the top of src/solver.rs:
Rust

use crate::policy::{
    ConsolidatedTrace, ConsolidationBuffer, ConsolidationConfig, Policy, SleepConsolidationConfig,
    SleepCycleReport,
};

Append the WakeSleepPendulum state machine below maybe_update_black_box_learners in src/solver.rs:
Rust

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
    /// Minimum Wake episodes before Sleep pressure can trigger early consolidation.
    pub min_wake_episodes: usize,
    /// Maximum Wake episodes before forcing a Sleep swing.
    pub wake_episodes_per_cycle: usize,
    /// Accumulated distillation-surprise threshold triggering an early Sleep swing.
    pub sleep_pressure_hi: f64,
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
            min_wake_episodes: 8,
            wake_episodes_per_cycle: 18,
            sleep_pressure_hi: 1.0,
            wake_idm_train_every: 2,
            wake_idm_batch_size: 32,
            wake_idm_grad_steps: 4,
            wake_idm_lr: 3.5e-3,
            sleep_idm_grad_steps: 14,
            sleep_idm_lr: 1.5e-3,
            idm_max_grad_norm: 2.0,
            wake_buffer_capacity: 64,
            archive_buffer_capacity: 256,
            sleep_policy: SleepConsolidationConfig::default(),
        }
    }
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
    pub sleep_pressure: f64,
    pub total_policy_grad_steps: usize,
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
            sleep_pressure: 0.0,
            total_policy_grad_steps: 0,
            total_idm_grad_steps: 0,
            history: Vec::new(),
        }
    }

    /// Process one completed Wake episode:
    /// - Slow `policy` weights are NEVER modified during Wake.
    /// - Solved traces enter `wake_buffer` weighted by live depth-distillation surprise.
    /// - Fast `idm` adapts aggressively on fresh transitions.
    /// - When sleep pressure or wake cycle cap triggers, swings through Sleep and back to Wake.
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

        // 1. Capture solved episode into hippocampal Wake buffer scored by distillation surprise
        if outcome.consolidated_ready {
            let mut trace = ConsolidatedTrace::from_rig(task, rig, outcome.peak_progress);
            let distill_surprise = policy.trace_distillation_loss(&trace);
            trace.priority = (distill_surprise + 0.15 * outcome.peak_progress.max(0.0)).max(0.05);
            self.wake_buffer.push(trace);

            // Novel discrepancies build sleep pressure faster than already-mastered tick-0 drafts
            let pressure_delta = (0.04 + 0.35 * distill_surprise).min(0.22);
            self.sleep_pressure = (self.sleep_pressure + pressure_delta).min(2.0);
        }

        // 2. High-plasticity online IDM adaptation during Wake
        if self.cfg.wake_idm_train_every > 0
            && self.wake_episodes_in_cycle % self.cfg.wake_idm_train_every == 0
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

        // 3. Decide whether Wake pressure triggers an offline Sleep swing
        let hit_pressure = self.wake_episodes_in_cycle >= self.cfg.min_wake_episodes
            && self.sleep_pressure >= self.cfg.sleep_pressure_hi
            && !self.wake_buffer.is_empty();
        let hit_cycle_cap = self.wake_episodes_in_cycle >= self.cfg.wake_episodes_per_cycle;

        if hit_pressure || hit_cycle_cap {
            self.run_sleep_swing(policy, idm, idm_buffer, rng)
        } else {
            None
        }
    }

    /// Force an immediate offline Sleep swing (used at phase boundaries or end of training
    /// so no solved Wake memories are left unconsolidated before evaluation).
    pub fn force_sleep(
        &mut self,
        policy: &mut Policy,
        idm: Option<&mut LearnedIdm>,
        idm_buffer: Option<&mut TransitionBuffer>,
        rng: &mut SplitMix64,
    ) -> Option<SleepCycleReport> {
        if self.wake_buffer.is_empty() && self.wake_episodes_in_cycle == 0 {
            return None;
        }
        self.run_sleep_swing(policy, idm, idm_buffer, rng)
    }

    fn run_sleep_swing(
        &mut self,
        policy: &mut Policy,
        mut idm: Option<&mut LearnedIdm>,
        mut idm_buffer: Option<&mut TransitionBuffer>,
        rng: &mut SplitMix64,
    ) -> Option<SleepCycleReport> {
        self.phase = PendulumPhase::Sleep;

        // S1. Offline fine-grained surprise-replay sharpening on DirectChunkIdm
        let mut idm_steps_done = 0usize;
        if self.cfg.sleep_idm_grad_steps > 0 {
            if let (Some(model), Some(buf)) = (idm.as_deref_mut(), idm_buffer.as_deref_mut()) {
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

        // S2. Offline depth-distillation + Fisher consolidation + synaptic downscaling
        let mut report = policy.sleep_consolidate(
            self.cycle_count,
            &mut self.wake_buffer,
            &mut self.archive_buffer,
            &self.cfg.sleep_policy,
            rng,
        );
        report.idm_grad_steps = idm_steps_done;

        self.total_policy_grad_steps += report.policy_grad_steps;
        self.cycle_count += 1;
        self.wake_episodes_in_cycle = 0;
        self.sleep_pressure = 0.0;
        self.phase = PendulumPhase::Wake;
        self.history.push(report);

        Some(report)
    }
}

Add this unit test inside mod tests in src/solver.rs to verify the core Wake/Sleep invariants (strictly frozen slow weights during Wake, distillation-error drop during Sleep, archive retention, and clean Wake buffer drain):
Rust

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

        let mut ws_cfg = WakeSleepConfig::default();
        ws_cfg.min_wake_episodes = 4;
        ws_cfg.wake_episodes_per_cycle = 4;
        ws_cfg.sleep_policy.sleep_grad_steps = 12;
        let mut pendulum = WakeSleepPendulum::new(ws_cfg);

        // Snapshot initial slow policy parameters before Wake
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

        // Create a perturbed solved rig distinct from rest pose so distillation surprise > 0.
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

        // Episodes 1..3: strictly Wake -> slow policy weights must stay bit-for-bit frozen!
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

        // Episode 4 hits wake_episodes_per_cycle -> triggers offline Sleep swing!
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

4. Sequential Continual-Learning Benchmark (--wakesleep) in src/bench.rs & src/main.rs

Add WakeSleepConfig and WakeSleepPendulum to the solver import in src/bench.rs:
Rust

use crate::solver::{
    maybe_slow_consolidate, maybe_update_black_box_learners, run_episode, run_episode_black_box,
    solve_canonical_oracle_pose, step_fast_loop, sync_scaffold_to_chunks, AblationVariant,
    BlackBoxArm, BlackBoxSolverConfig, VariantConfig, WakeSleepConfig, WakeSleepPendulum,
};

Append the 3-arm Phase A (Splay + Pinch) →
→ Phase B (5-Finger Grip) →
→ Dual Retention/Plasticity Audit benchmark to src/bench.rs:
Rust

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
    WakeSleepPendulum,
}

impl ConsolidationArm {
    pub fn name(self) -> &'static str {
        match self {
            Self::InterleavedNoEwc => "B3 Interleaved (No EWC)",
            Self::InterleavedEwc => "B3 Interleaved EWC",
            Self::WakeSleepPendulum => "B3 Wake/Sleep Pendulum",
        }
    }

    pub fn all() -> [Self; 3] {
        [
            Self::InterleavedNoEwc,
            Self::InterleavedEwc,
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

    let mut rows = Vec::with_capacity(3);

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
        let mut inter_buf = ConsolidationBuffer::new(64);
        let mut inter_policy_steps = 0usize;

        // Wake/Sleep state (used by arm 3)
        let mut pendulum = WakeSleepPendulum::new(WakeSleepConfig::default());

        // Helper closure to drive one phase cleanly for the selected arm
        let mut run_phase = |tasks: &[TaskSpec], ep_offset: usize| {
            for (local_ep, task) in tasks.iter().enumerate() {
                let global_ep = ep_offset + local_ep;
                let mut rig = base_rig.clone();
                let res = run_episode_black_box(
                    &policy,
                    &mut rig,
                    task,
                    &bcfg,
                    &hcfg,
                    Some(&idm),
                    Some(&mut idm_buf),
                    true,
                    &mut rng,
                );

                match arm {
                    ConsolidationArm::InterleavedNoEwc | ConsolidationArm::InterleavedEwc => {
                        let did_step = maybe_update_black_box_learners(
                            global_ep,
                            &mut policy,
                            &rig,
                            task,
                            &res.outcome,
                            &bcfg,
                            &ccfg,
                            &mut inter_buf,
                            Some(&mut idm),
                            Some(&mut idm_buf),
                            &mut rng,
                        );
                        if did_step {
                            inter_policy_steps += ccfg.grad_steps;
                        }
                    }
                    ConsolidationArm::WakeSleepPendulum => {
                        pendulum.on_wake_episode(
                            &mut policy,
                            &rig,
                            task,
                            &res.outcome,
                            Some(&mut idm),
                            Some(&mut idm_buf),
                            &mut rng,
                        );
                    }
                }
            }

            if arm == ConsolidationArm::WakeSleepPendulum {
                pendulum.force_sleep(&mut policy, Some(&mut idm), Some(&mut idm_buf), &mut rng);
            }
        };

        // --- Phase A: Splay + Pinch ---
        run_phase(&phase_a_train, 0);
        let (a_pre_pass, a_pre_err, _, _) = eval_split(&policy, &idm, &phase_a_tests, 0x1111);

        // --- Phase B: Exclusively 5-Finger Object Grip ---
        run_phase(&phase_b_train, cfg.phase_a_episodes);

        // --- Final Dual Audit: Retention on Phase A + Plasticity on Phase B ---
        let (a_post_pass, a_post_err, a_post_d0, a_calls) =
            eval_split(&policy, &idm, &phase_a_tests, 0x1111);
        let (b_pass, b_err, b_d0, b_calls) = eval_split(&policy, &idm, &phase_b_tests, 0x2222);

        let (sleep_cycles, policy_grad_steps) = match arm {
            ConsolidationArm::WakeSleepPendulum => {
                (pendulum.cycle_count, pendulum.total_policy_grad_steps)
            }
            _ => (0, inter_policy_steps),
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
        "{:<24} | {:>5} | {:>6} | {:>7} | {:>7} | {:>8} | {:>7} | {:>7} | {:>7} | {:>7} | {:>8}\n",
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
        "Calls/Ep"
    ));
    out.push_str(&"-".repeat(124));
    out.push('\n');

    for r in rows {
        out.push_str(&format!(
            "{:<24} | {:>5} | {:>6} | {:>6.1}% | {:>6.1}% | {:>+8.2} | {:>6.1}% | {:>6.1}% | {:>7.2} | {:>6.1}% | {:>8.1}\n",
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
            r.combined_calls_per_ep
        ));
    }

    if rows.len() == 3 {
        let ewc = &rows[1];
        let ws = &rows[2];
        out.push_str(&format!(
            "\nWake/Sleep vs. Interleaved EWC:\n\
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

Add this fast unit test inside mod tests in src/bench.rs:
Rust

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
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].sleep_cycles, 0);
        assert_eq!(rows[1].sleep_cycles, 0);
        assert!(rows[2].sleep_cycles >= 2, "expected at least 1 Sleep cycle per phase");
        assert!(rows[2].policy_grad_steps > 0);
        let table = format_wake_sleep_table(&rows, &mini);
        assert!(table.contains("B3 Wake/Sleep Pendulum"));
        assert!(table.contains("Wake/Sleep vs. Interleaved EWC:"));
    }

5. Wire --wakesleep Into src/main.rs

Add format_wake_sleep_table, run_wake_sleep_benchmark, and WakeSleepBenchConfig to src/main.rs:
Rust

    let flag_wakesleep = has_flag("--wakesleep");
    // Include `flag_wakesleep` in `any_suite`

    if flag_wakesleep {
        let wscfg = WakeSleepBenchConfig::default();
        let t0 = Instant::now();
        let rows = run_wake_sleep_benchmark(&wscfg);
        println!("{}", format_wake_sleep_table(&rows, &wscfg));
        println!("Wake/Sleep continual-learning benchmark completed in {:.2?}", t0.elapsed());
    }

Run & Inspect
Bash

cargo test
cargo run --release -- --wakesleep

Look closely at three columns in the printed table to see whether the pendulum beats the lukewarm middle ground:

    A_FgtErr (Phase-A post InitErr - pre InitErr): Watch Interleaved (No EWC) drift sharply upward after 72 pure-Grip episodes, Interleaved EWC blunt part of that drift, and Wake/Sleep Pendulum stay near 0.00 (or even slightly negative) because its balanced Sleep archive + Fisher consolidation + Adam reset cleanly anchors Phase-A intuition.

    B_InitE & B_Pass%: Measures whether freezing the slow core during Wake and sharpening DirectChunkIdm aggressively yields stronger Phase-B grip plasticity than interleaved EWC pulling weights back every 6 episodes.

    A_Dft0 & Calls/Ep: Shows whether retained Phase-A first-shot intuition still triggers 1-call self-speculative tick-0 halts after learning a completely new grasp skill.

Wire SelfLimitingCurriculum (mutator.rs) directly into WakeSleepPendulum (solver.rs) so autonomous handicap invention runs exclusively during Wake swings and triggers Sleep consolidation once handicap novelty builds sleep pressure.

Wire SelfLimitingCurriculum directly into WakeSleepPendulum across four surgical touchpoints (idm.rs, mutator.rs, solver.rs, and bench.rs / main.rs), preserving a strict acyclic module graph (idm → curriculum → mutator → solver → bench).

The coupling enforces three hard invariants:

    Wake-Only Handicap Invention: SelfLimitingCurriculum::next_episode_gated(pendulum.can_invent_handicaps(), rng) structurally blocks handicap synthesis whenever phase == PendulumPhase::Sleep or sleep_pressure has already saturated sleep_pressure_hi.

    Novelty-Driven Sleep Pressure: Every Wake episode combines depth-distillation surprise (1-shot frozen policy vs. deep fast-loop solution) with live IDM transition surprise (how badly the new handicap broke DirectChunkIdm's local physics expectations) and an archetype weight (CompoundPair = 1.35×). Trivial mastered reps barely nudge pressure; genuinely novel handicaps trigger Sleep early.

    Post-Sleep Boredom Rebound: When a Sleep swing compresses fresh Wake discrepancies (post_err < pre_err), curriculum.on_sleep_consolidated(pre_err, post_err) translates that compression into fresh mastery boredom—immediately driving the next Wake swing toward a harder or distinct handicap.

1. Exact Per-Episode IDM Surprise Telemetry in src/idm.rs

Add two lightweight accumulator fields to TransitionBuffer so WakeSleepPendulum gets exact per-episode IDM surprise even after the 16,384-slot SumTree fills up and starts evicting old slots:
Rust

// Inside `pub struct TransitionBuffer` in src/idm.rs:
    recent_surprise_sum: f64,
    recent_surprise_count: usize,

Initialize recent_surprise_sum: 0.0, recent_surprise_count: 0 in TransitionBuffer::new, record each pushed transition inside TransitionBuffer::push right after tr.priority = tr.priority.max(self.min_priority);:
Rust

        self.recent_surprise_sum += tr.priority;
        self.recent_surprise_count += 1;

And add these two methods inside impl TransitionBuffer:
Rust

    pub fn reset_recent_surprise(&mut self) {
        self.recent_surprise_sum = 0.0;
        self.recent_surprise_count = 0;
    }

    /// Return the exact mean surprise of all transitions pushed since the last reset,
    /// then clear the accumulator for the next Wake episode.
    pub fn take_recent_mean_surprise(&mut self) -> Option<f64> {
        if self.recent_surprise_count == 0 {
            return None;
        }
        let mean = self.recent_surprise_sum / (self.recent_surprise_count as f64);
        self.reset_recent_surprise();
        Some(mean)
    }

2. Phase-Gated Invention & Post-Sleep Feedback in src/mutator.rs

Add novelty_multiplier to impl HandicapArchetype:
Rust

impl HandicapArchetype {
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

Replace next_episode and add three small hooks inside impl SelfLimitingCurriculum in src/mutator.rs (keeping next_episode(&mut self, rng) 100% backward-compatible):
Rust

impl SelfLimitingCurriculum {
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

        self.global_boredom = (self.global_boredom + 0.35).min(1.0);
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
}

3. Coupled WakeSleepPendulum Driver in src/solver.rs

Add the curriculum and mutator imports at the top of src/solver.rs:
Rust

use crate::curriculum::CurriculumFeedback;
use crate::mutator::{
    AutonomyEpisode, AutonomyEvent, EpisodeSource, SelfLimitingCurriculum,
};

Extend WakeSleepConfig with novelty-pressure parameters (keeping Default backward-compatible):
Rust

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
            wake_episodes_per_cycle: 18,
            sleep_pressure_hi: 1.0,
            distill_pressure_gain: 0.42,
            idm_surprise_pressure_gain: 0.28,
            handicap_graduation_pressure: 0.14,
            wake_idm_train_every: 2,
            wake_idm_batch_size: 32,
            wake_idm_grad_steps: 4,
            wake_idm_lr: 3.5e-3,
            sleep_idm_grad_steps: 14,
            sleep_idm_lr: 1.5e-3,
            idm_max_grad_norm: 2.0,
            wake_buffer_capacity: 64,
            archive_buffer_capacity: 256,
            sleep_policy: SleepConsolidationConfig::default(),
        }
    }
}

Extend WakeSleepPendulum with novelty telemetry fields (initialized to 0 / 0.0 inside WakeSleepPendulum::new):
Rust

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
    pub total_policy_grad_steps: usize,
    pub total_idm_grad_steps: usize,
    pub wake_buffer: ConsolidationBuffer,
    pub archive_buffer: ConsolidationBuffer,
    pub history: Vec<SleepCycleReport>,
}

Add CoupledStepReport and the coupled Wake/Sleep + SelfLimitingCurriculum methods inside impl WakeSleepPendulum:
Rust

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

Rust

// Inside `impl WakeSleepPendulum`:

    /// True strictly when the pendulum is in `PendulumPhase::Wake` and has headroom
    /// below `sleep_pressure_hi` to invent a brand-new autonomous handicap.
    #[inline]
    pub fn can_invent_handicaps(&self) -> bool {
        self.phase == PendulumPhase::Wake
            && !(self.wake_episodes_in_cycle >= self.cfg.min_wake_episodes
                && self.sleep_pressure >= self.cfg.sleep_pressure_hi
                && !self.wake_buffer.is_empty())
    }

    /// Quantify how much sleep pressure a Wake episode contributes from:
    /// - 1-shot vs. deep-loop depth-distillation discrepancy,
    /// - live IDM physics surprise on novel contacts/splints/tilted gravity,
    /// - handicap archetype novelty multiplier & graduation bonus.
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
                    0.05
                        + self.cfg.distill_pressure_gain * dist_clamped
                        + self.cfg.idm_surprise_pressure_gain * surp_clamped
                        + if graduated_handicap {
                            self.cfg.handicap_graduation_pressure
                        } else {
                            0.0
                        }
                } else {
                    // Unsolved novel handicaps still accumulate IDM surprise pressure so Sleep
                    // sharpens local physics before retrying the frontier.
                    0.03 + 0.55 * self.cfg.idm_surprise_pressure_gain * surp_clamped
                };
                (base * arch_mult * rung_mult).min(0.45)
            }
            EpisodeSource::HumanQueue {
                is_prerequisite, ..
            } => {
                let mult = if *is_prerequisite { 0.85 } else { 1.0 };
                let base = if solved {
                    0.04
                        + 0.80 * self.cfg.distill_pressure_gain * dist_clamped
                        + 0.40 * self.cfg.idm_surprise_pressure_gain * surp_clamped
                } else {
                    0.02 + 0.30 * self.cfg.idm_surprise_pressure_gain * surp_clamped
                };
                (base * mult).min(0.24)
            }
        }
    }

    /// Execute one coupled Wake episode driven by `SelfLimitingCurriculum`:
    /// 1. Enforces Wake-only handicap invention (`self.can_invent_handicaps()`).
    ///    If called while `phase == PendulumPhase::Sleep`, refuses to invent/run external
    ///    episodes and returns `None` until Sleep finishes.
    /// 2. Runs strictly black-box B3/B4 fast-loop inference with frozen slow `policy`.
    /// 3. Measures exact IDM transition surprise + 1-shot distillation surprise, updates
    ///    `curriculum` and plastic Wake IDM, and accumulates novelty sleep pressure.
    /// 4. Triggers an offline Sleep swing once handicap novelty crosses `sleep_pressure_hi`
    ///    (or hits `wake_episodes_per_cycle`) and feeds compression back to `curriculum`.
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
        // Structural invariant: zero external episodes or handicap invention during Sleep.
        if self.phase != PendulumPhase::Wake {
            return None;
        }

        let allow_invention = self.can_invent_handicaps();
        let (mut episode, spawn_event) = curriculum.next_episode_gated(allow_invention, rng)?;

        // Reset per-episode IDM surprise accumulator before fast-loop rollout.
        if let Some(buf) = idm_buffer.as_deref_mut() {
            buf.reset_recent_surprise();
        }

        // Slow `policy` is strictly read-only (&*policy) during Wake!
        let black_box = run_episode_black_box(
            &*policy,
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

        // Update curriculum / mutator Goldilocks bandit BEFORE computing sleep trigger.
        let fb = CurriculumFeedback::from_black_box(&black_box, bcfg.max_fast_steps, hard_pass);
        let outcome_event = curriculum.record_outcome(fb, mean_idm_surprise);
        let graduated_handicap =
            matches!(outcome_event, Some(AutonomyEvent::HandicapGraduated { .. }));

        // Capture solved Wake trace & score live depth-distillation discrepancy.
        let distill_surprise = if black_box.outcome.consolidated_ready {
            let mut trace = ConsolidatedTrace::from_rig(
                &episode.task,
                &episode.rig,
                black_box.outcome.peak_progress,
            );
            let ds = policy.trace_distillation_loss(&trace);
            trace.priority = (ds + 0.15 * black_box.outcome.peak_progress.max(0.0)
                + 0.25 * mean_idm_surprise)
                .max(0.05);
            self.wake_buffer.push(trace);
            ds
        } else {
            0.0
        };

        // Accumulate handicap-novelty sleep pressure.
        let novelty_delta = self.compute_novelty_pressure(
            &episode.source,
            distill_surprise,
            mean_idm_surprise,
            black_box.outcome.consolidated_ready,
            graduated_handicap,
        );
        self.last_episode_novelty = novelty_delta;
        self.sleep_pressure = (self.sleep_pressure + novelty_delta).min(2.5);

        // High-plasticity Wake IDM adaptation on fresh transitions.
        if self.cfg.wake_idm_train_every > 0
            && self.wake_episodes_in_cycle % self.cfg.wake_idm_train_every == 0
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

        // Trigger offline Sleep swing when novelty pressure saturates or cycle cap hits.
        let hit_novelty_pressure = self.wake_episodes_in_cycle >= self.cfg.min_wake_episodes
            && self.sleep_pressure >= self.cfg.sleep_pressure_hi
            && !self.wake_buffer.is_empty();
        let hit_cycle_cap = self.wake_episodes_in_cycle >= self.cfg.wake_episodes_per_cycle;

        let mut sleep_report = None;
        let mut sleep_triggered_by_novelty = false;

        if hit_novelty_pressure || hit_cycle_cap {
            if hit_novelty_pressure {
                self.novelty_triggered_sleeps += 1;
                sleep_triggered_by_novelty = true;
            } else {
                self.cap_triggered_sleeps += 1;
            }
            sleep_report = self.run_sleep_swing(policy, idm, idm_buffer, rng);
            if let Some(sr) = sleep_report {
                curriculum.on_sleep_consolidated(sr.pre_sleep_distill_err, sr.post_sleep_distill_err);
            }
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

    /// Flush any remaining Wake memories through a final offline Sleep swing and notify curriculum.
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

Verification Unit Tests (Add inside mod tests in src/solver.rs)
Rust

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
        // Seed 1 easy rest-pose task so the agent immediately enters autonomous handicap mode.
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

        let mut ws_cfg = WakeSleepConfig::default();
        ws_cfg.min_wake_episodes = 2;
        ws_cfg.wake_episodes_per_cycle = 20; // High cap so novelty pressure must trigger Sleep
        ws_cfg.sleep_pressure_hi = 0.25;
        ws_cfg.sleep_policy.sleep_grad_steps = 6;
        ws_cfg.sleep_idm_grad_steps = 4;
        let mut pendulum = WakeSleepPendulum::new(ws_cfg);

        // 1. Structural gate check: while phase == Sleep, zero episodes or handicaps may spawn.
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

        // 2. Swing back to Wake: drain seed, invent autonomous handicaps, trigger novelty Sleep!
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

            if matches!(step.spawn_event, Some(AutonomyEvent::InventedHandicap { .. })) {
                saw_invention = true;
            }
            if step.sleep_triggered_by_novelty {
                saw_novelty_sleep = true;
                assert!(step.sleep_report.is_some());
                assert_eq!(pendulum.phase, PendulumPhase::Wake);
                break;
            }
        }

        assert!(saw_invention, "expected autonomous handicap invention during Wake");
        assert!(
            saw_novelty_sleep,
            "expected handicap novelty pressure to trigger Sleep before cycle cap"
        );
        assert!(pendulum.novelty_triggered_sleeps >= 1);
        assert!(pendulum.autonomous_wake_episodes >= 1);
    }

4. 3-Arm Coupled Autonomy Benchmark (--autonomy) in src/bench.rs & src/main.rs

Append this controlled 3-arm benchmark below format_wake_sleep_table in src/bench.rs. All three arms share one Phase-0 motor-babbling B3 checkpoint and one 36-task human seed queue over the same 180-episode Wake budget:

    B3 Static (Interleaved EWC) — replays human queue only.

    B3 Mutator + Interleaved EWC — autonomous handicaps + lukewarm interleaved EWC.

    B3 Mutator + Wake/Sleep — autonomous handicaps gated strictly to Wake swings + novelty-triggered offline Sleep distillation.

Rust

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

    let mut init_rng = SplitMix64::new(cfg.seed ^ 0xA070_51EE);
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
    let mut s_rng = SplitMix64::new(cfg.seed ^ 0x57A7_0001);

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
    let mut m_rng = SplitMix64::new(cfg.seed ^ 0x57A7_0001);
    let mut m_auto = SelfLimitingCurriculum::new(
        base_rig.clone(),
        hand.clone(),
        CurriculumConfig::default(),
        MutatorConfig::default(),
    );
    m_auto.enqueue_human_tasks(human_tasks.clone());

    for ep in 0..cfg.total_train_episodes {
        let Some((mut episode, _)) = m_auto.next_episode(&mut m_rng) else {
            break;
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

        maybe_update_black_box_learners(
            ep,
            &mut m_pol,
            &episode.rig,
            &episode.task,
            &res.outcome,
            &bcfg,
            &ccfg,
            &mut m_pol_buf,
            Some(&mut m_idm),
            Some(&mut m_idm_buf),
            &mut m_rng,
        );
        let fb = CurriculumFeedback::from_black_box(&res, bcfg.max_fast_steps, audit.hard_pass);
        m_auto.record_outcome(fb, mean_surp);
    }
    let (m_std_p, m_std_d0, _, _) = eval_suite(&m_pol, &m_idm, &unseen_std, 0x1010);
    let (m_ood_p, _, m_ood_e, m_ood_c) = eval_suite(&m_pol, &m_idm, &unseen_ood, 0x2020);

    // --- Arm 3: Coupled SelfLimitingCurriculum + WakeSleepPendulum ---
    let mut w_pol = base_policy;
    let mut w_idm = base_idm;
    let mut w_idm_buf = base_idm_buf;
    let mut w_rng = SplitMix64::new(cfg.seed ^ 0x57A7_0001);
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
            break;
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
        "{:<24} | {:>6} | {:>6} | {:>5} | {:>5} | {:>6} | {:>7} | {:>6} | {:>7} | {:>7} | {:>8}\n",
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
        "OODCalls"
    ));
    out.push_str(&"-".repeat(120));
    out.push('\n');

    for r in rows {
        out.push_str(&format!(
            "{:<24} | {:>6} | {:>6} | {:>5} | {:>5} | {:>6} | {:>6.1}% | {:>5.1}% | {:>6.1}% | {:>7.2} | {:>8.1}\n",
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
            r.ood_calls_per_ep
        ));
    }
    out
}

Wire --autonomy into src/main.rs:
Rust

    // Import `format_autonomy_pendulum_table` and `run_autonomy_pendulum_benchmark` from `sandbox::bench`
    let flag_autonomy = has_flag("--autonomy");
    // Include `flag_autonomy` in `any_suite`

    if flag_autonomy {
        let acfg = MutatorBenchConfig::default();
        let t0 = Instant::now();
        let rows = run_autonomy_pendulum_benchmark(&acfg);
        println!("{}", format_autonomy_pendulum_table(&rows, &acfg));
        println!("Coupled Mutator + Wake/Sleep benchmark completed in {:.2?}", t0.elapsed());
    }

Run & Inspect
Bash

cargo test
cargo run --release -- --autonomy

Watch three signals in the 3-row table:

    NovSlp vs Sleep: Shows how many Sleep swings were triggered organically by handicap novelty saturating sleep_pressure_hi rather than waiting for the hard wake_episodes_per_cycle cap.

    StdPass & StdD0%: Verifies that spending 140+ Wake episodes inventing splinted-finger and tilted-gravity handicaps doesn't erode standard 5-finger hand mastery or tick-0 self-speculative draft halts.

    OODPass, OODInit, OODCalls: Measures whether separating plastic Wake handicap exploration from offline Sleep depth distillation compresses OOD stress skills better than interleaved EWC.

Audit all 10 modules (math, rig, senses, homeostat, policy, idm, curriculum, mutator, solver, bench, viz, main) for any mismatched struct fields, visibility gaps, or subtle edge cases before running the full release benchmark suite.

Here is the module-by-module audit across lib.rs, math.rs, rig.rs, senses.rs, homeostat.rs, policy.rs, idm.rs, curriculum.rs, mutator.rs, solver.rs, bench.rs, viz.rs, and main.rs.

Because the structs evolved incrementally across phases, there are 9 hard compile blockers (mostly missing fields from later upgrades), 5 silent logic/math bugs that would compile but corrupt measurements, and 3 minor cleanup items.
Audit Summary by Module
Module	Status	Findings
math.rs	Check visibility	wrap_angle must be pub so both senses.rs and bench.rs can share it.
rig.rs	Clean (verify gravity_tilt)	Ensure single_reach, thumb_index_pinch, five_finger_grip all set gravity_tilt: 0.0.
senses.rs	2 Compile / 2 Logic	Stale IntentInvariants in unit tests; SenseSwitches::default() hazard; tilted-gravity sync in collect_black_box_diffs; object anti-penetration switch mismatch.
homeostat.rs	Clean	Tree-reset, Gram-Schmidt orthogonality, and branch strain isolation all align with rig.rs.
policy.rs	1 Compile / 2 Logic	TASK_FEAT_DIM = 19 + gravity_tilt slot; batch_size == 0 underflow in sleep_consolidate; rig-only handicaps (LockedFinger/JointFatigue) polluting unconditioned policy traces.
idm.rs	3 Compile / 1 Logic	Missing tau/kappa/gate_damp_mask in test literal; missing gravity_tilt in sample_hand_babble_task; run_motor_babbling schedule call; off-by-one +1 in transition_surprise.
curriculum.rs	1 Compile / 1 Logic	Missing gravity_tilt in synthesize_prerequisite_task; non-deferred floor stalls burn max_episodes_per_root.
mutator.rs	1 Warning / 1 Logic	Unused Vec2 import outside #[cfg(test)]; same non-deferred floor stall edge case.
solver.rs	2 Compile / 1 Logic	Missing 4 fields in WakeSleepPendulum::new; missing 3 fields in B0AnalyticalOracle returns; stale current_report logged after homeo.revert_recommended.
bench.rs	3 Compile / 1 Perf	Missing gravity_tilt in sample_hand_splay_task; missing wrap_angle import; buf_before slicing breaks at capacity in run_mutator_benchmark; duplicate training in run_hand_ablation_with_svgs.
viz.rs	1 Visual	CoM plumb line draws vertical com.x instead of tilted gravity projection when gravity_tilt != 0.0.
main.rs	Check flags	Verify Cargo.toml package name is "sandbox" and all 9 CLI flags sit in any_suite.
P0: Hard Compile Blockers (Fix First)
1. Missing gravity_tilt in 3 IntentInvariants Struct Literals

When pub gravity_tilt: f64 was added to IntentInvariants in rig.rs, three direct struct literals outside rig.rs need the new field:

    src/idm.rs (sample_hand_babble_task, arm 0): add gravity_tilt: 0.0,.

    src/bench.rs (sample_hand_splay_task): add gravity_tilt: 0.0,.

    src/curriculum.rs (synthesize_prerequisite_task): compute let gravity_tilt = root_task.intent.gravity_tilt * d; and add gravity_tilt, inside crate::rig::IntentInvariants { ... }.

2. Stale IntentInvariants Literals in src/senses.rs mod tests

hand_rig_rest_pose_is_valid_and_collision_rules_match_anatomy, hand_rig_cross_finger_collision_and_gradients_match_finite_differences, and make_stressed_fixture still construct the pre-branching fields (end_effector_chunk, target_pos, target_radius). Replace them with IntentInvariants::single_reach(...):
Rust

// Example replacement in src/senses.rs `mod tests`:
intent: IntentInvariants::single_reach(
    hand.fingertip(FingerId::Middle),
    rig.chunks[hand.fingertip(FingerId::Middle)].anchor_b,
    0.25,
    (-0.6, 0.6),
    9.81,
),

3. SenseSwitches::default() Missing or All-False (src/senses.rs)

Tests in src/idm.rs call SenseSwitches::default(). Do not use #[derive(Default)] (which silently disables all 3 senses by defaulting every bool to false). Implement it explicitly in src/senses.rs:
Rust

impl Default for SenseSwitches {
    fn default() -> Self {
        Self {
            kinematic: true,
            physics: true,
            visual_style: true,
            satisficing_region: false,
        }
    }
}

4. Missing Dory 2.0 Fields in src/idm.rs Unit Test & Babbling

In src/idm.rs::tests::sum_tree_buffer_samples_high_surprise_preferentially_and_evicts_cleanly, add the 3 fields introduced by loop conditioning:
Rust

let dummy = ChunkTransition {
    ctx: [0.0; CHUNK_CTX_DIM],
    z_t: [0.0; SENSORY_DIFF_DIM],
    delta_x_local: [0.1, 0.0, 0.0, 0.0],
    delta_z: [0.0; SENSORY_DIFF_DIM],
    tau: 0.5,
    kappa: 1.0,
    gate_damp_mask: [0.0; ACTION_DIM],
    priority: 0.05,
};

Also inside run_motor_babbling (src/idm.rs), stamp randomized schedules (budgets = [20, 40, 80, 120]) using ChunkTransition::record_rig_step_scheduled(..., sched, false) so Phase-0 babbling covers the full (τ,κ)
(τ,κ) grid.
5. Missing Fields in WakeSleepPendulum::new & B0AnalyticalOracle (src/solver.rs)

    Inside WakeSleepPendulum::new, initialize the 4 novelty-tracking fields added in the coupling pass:
    Rust

    autonomous_wake_episodes: 0,
    last_episode_novelty: 0.0,
    novelty_triggered_sleeps: 0,
    cap_triggered_sleeps: 0,

    Inside BOTH B0AnalyticalOracle return literals in run_episode_black_box, add:
    Rust

    draft_accepted_at_tick_zero: false,
    idm_chunk_evals: 0,
    idm_chunks_possible: 0,

6. TASK_FEAT_DIM & encode_task_features Sync (src/policy.rs)

Confirm pub const TASK_FEAT_DIM: usize = 19; and that encode_task_features returns the 19-element array with task.intent.gravity_tilt.clamp(-0.65, 0.65) immediately after task.intent.gravity * 0.1.
7. wrap_angle Visibility for audit_rig_physics (src/math.rs & src/bench.rs)

Make pub fn wrap_angle(a: f64) -> f64 public in src/math.rs (if it currently lives privately in senses.rs, move it to math.rs) and import it at the top of src/bench.rs alongside closest_points_segments for max_angle_excess.
P1: Silent Logic & Math Bugs (Compiles, But Corrupts Results)
1. Stale current_report After homeo.revert_recommended (src/solver.rs)

In step_fast_loop_idm, if homeo.revert_recommended fires, homeo.revert_to_best(rig) rewinds rig back to best_snapshot, but current_report still holds the pre-revert sensory diffs and v_total. The IDM then proposes actions from mismatched geometry/diffs and logs a corrupted transition into TransitionBuffer.

Fix in step_fast_loop_idm:
Rust

let mut active_report_owned: Option<BlackBoxReport> = None;
let regime = homeo.tick(rig, &telemetry, hcfg);
if homeo.revert_recommended {
    homeo.revert_to_best(rig);
    *trust_scale = bcfg.step_scale;
    active_report_owned = Some(verifier.evaluate(rig, task));
}
let active_report = active_report_owned.as_ref().unwrap_or(current_report);

Use active_report everywhere inside the match regime block instead of current_report.
2. Off-by-One +1 Quantization in DirectChunkIdm::transition_surprise (src/idm.rs)

transition_surprise reconstructs a LoopSchedule via LoopSchedule::new((tr.tau * 100.0).round() as usize, ...), which adds + 1 inside LoopSchedule::tau(), shifting every stored tau upward by +0.01 and distorting kappa.

Fix: Add a direct evaluator on LoopConditioner and call it from transition_surprise:
Rust

// Inside `impl LoopConditioner`:
pub fn eval_tau_kappa(&self, tau: f64, kappa: f64) -> ConditioningVec {
    let emb = LoopSchedule::from_tau_kappa(tau, kappa);
    let raw = self.net.forward(&emb);
    let mut in_scale = [1.0; DIRECT_IDM_IN_DIM];
    let mut in_shift = [0.0; DIRECT_IDM_IN_DIM];
    let mut exit_gate = [0.0; ACTION_DIM];
    for k in 0..DIRECT_IDM_IN_DIM {
        in_scale[k] = 1.0 + raw[k];
        in_shift[k] = raw[DIRECT_IDM_IN_DIM + k];
    }
    for c in 0..ACTION_DIM {
        exit_gate[c] = sigmoid(raw[DIRECT_IDM_IN_DIM * 2 + c] + EXIT_GATE_BIAS);
    }
    ConditioningVec { in_scale, in_shift, exit_gate }
}

3. Tilted Gravity & Object Anti-Penetration Sync in collect_black_box_diffs (src/senses.rs)

Verify two exact matches between eval_physics_sense and collect_black_box_diffs:

    CoM & Torque: collect_black_box_diffs must use the tilted projection com.x + (com.y - root_y) * tilt.tan() and full 2D cross-product tau += ck.mass * (r.x * g_vec.y - r.y * g_vec.x) with 2D pivot = (p_a + p_b) * 0.5, matching eval_physics_sense sign-for-sign.

    Object penetration switch: eval_visual_style_sense evaluates ObjectGripTarget anti-penetration under switches.visual_style, whereas collect_black_box_diffs placed it under switches.physics. Gate object anti-penetration in collect_black_box_diffs on switches.visual_style so both functions stay strictly aligned under partial switch ablations.

4. Unconditioned Rig-Only Handicaps (LockedFinger / JointFatigue) in Slow-Policy Traces (src/solver.rs)

TiltedGravity, NarrowedSupport, and PrecisionStyle live inside TaskSpec, so FactoredChunkPolicy can condition on them at tick 0. LockedFinger and JointFatigue mutate rig.ties only—leaving TaskSpec unchanged. Consolidating those solved splinted poses into wake_buffer teaches the tick-0 policy conflicting targets for the same TaskSpec.

Fix in WakeSleepPendulum::step_with_curriculum (src/solver.rs): Still train DirectChunkIdm on every transition (because DirectChunkIdm sees live parent_angle_ovf and parent_torque_ovf), but skip pushing rig-only handicaps into self.wake_buffer:
Rust

let mutates_rig_only = matches!(
    &episode.source,
    EpisodeSource::AutonomousHandicap { spec, .. }
    if spec.atomics.iter().any(|a| matches!(
        a,
        crate::mutator::AtomicHandicap::LockedFinger { .. }
            | crate::mutator::AtomicHandicap::JointFatigue { .. }
    ))
);
if black_box.outcome.consolidated_ready && !mutates_rig_only {
    // push to self.wake_buffer ...
}

5. TransitionBuffer Wrap-Around & Non-Deferred Floor Stalls

    src/bench.rs (run_mutator_benchmark): Replace the buf_before slice surprise calculation (which returns 0.10 once mut_idm_buf reaches its 16,384 capacity and stops growing) with mut_idm_buf.reset_recent_surprise() before run_episode_black_box and mut_idm_buf.take_recent_mean_surprise().unwrap_or(0.05) after.

    src/curriculum.rs & src/mutator.rs: Change infeasible_at_floor to catch repeated non-deferred stalls at min_difficulty too:
    Rust

    let infeasible_at_floor = at_floor
        && (ladder.floor_defers >= ccfg.max_floor_defers
            || ladder.rung_stalls >= ccfg.max_stalls_before_descend * 2);

    src/policy.rs (sleep_consolidate): Guard let bs = cfg.batch_size.max(1); and use bs.saturating_sub(1).max(1) so a misconfigured batch_size <= 1 can never underflow.

P2: Performance, Visual & Hygiene Cleanups

    2× Speedup in run_hand_ablation_with_svgs (src/bench.rs): Currently trains V1–V4 once inside run_hand_ablation_with_svgs, then calls run_hand_variant which trains all four variants a second time. Factor out run_hand_variant_with_policy (exactly like run_black_box_hand_arm_with_models) to cut --hand --svg runtime in half.

    Tilted CoM Plumb Line in src/viz.rs: In render_panel step 2, compute let com_proj_x = com.x + (com.y - root.y) * task.intent.gravity_tilt.clamp(-0.65, 0.65).tan(); and draw the dashed plumb line from (com_sx, com_sy) to (xf.to_svg(Vec2::new(com_proj_x, root.y)).0, sb_y) so tilted-gravity SVGs show the true angled gravity ray.

    Clean cargo test warnings & main.rs CLI flags:

        Move use crate::mutator::{...}; to the top of src/bench.rs.

        Remove unused StylePrior in solver.rs::tests::thin_residual_safeguard_prevents_zero_active_chunk_deadlock, unused FingerId in policy.rs::tests, and scope Vec2 inside #[cfg(test)] in mutator.rs.

        Verify Cargo.toml sets name = "sandbox" and src/main.rs wires all flags (--arm, --hand, --svg, --blackbox, --elastic, --curriculum, --mutator, --wakesleep, --autonomy) into any_suite.

Recommended Release Verification Order
Bash

# 1. Catch every compile error, warning, and gradient/homeostat unit test
cargo test

# 2. Run the core Wall #1 showdown + 5-panel SVGs
cargo run --release -- --blackbox --svg

# 3. Verify Dory 2.0 compute scaling & cost-per-solved-task
cargo run --release -- --elastic

# 4. Run the full continual-learning + open-ended autonomy benchmarks
cargo run --release -- --curriculum --wakesleep --autonomy

Pick what you want me to emit next so you can build and run cleanly:
Generate a complete, clean main.rs and Cargo.toml wiring all 9 benchmark flags
Emit exact drop-in patched versions of senses.rs and idm.rs with all P0/P1 fixes applied
Design Wall #2: automatic discovery of overlapping chunks and tie-points


NeonHigh

Gemini is AI and can make mistakes, including about people. Your privacy & Gemini 