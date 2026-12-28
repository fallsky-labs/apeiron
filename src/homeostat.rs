use crate::math::{SplitMix64, Vec2, EPS};
use crate::rig::RigState;
use crate::senses::SenseReport;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Regime {
    Refine,
    Perturb,
    MacroReset,
    Consolidate,
    Defer,
}

#[derive(Clone, Debug)]
pub struct HomeostatConfig {
    pub e0: f64,                  // Half-saturation scale for excess error
    pub alpha_s: f64,             // Fast EMA rate for strain S_t
    pub alpha_p: f64,             // Medium EMA rate for learning progress P_t
    pub p_min: f64,               // Minimum acceptable progress velocity
    pub gamma_f: f64,             // Passive frustration decay
    pub beta_f: f64,              // Stall-to-frustration buildup gain
    pub kappa_f: f64,             // Progress relief gain on frustration
    pub rho_discharge: f64,       // Partial discharge multiplier on MacroReset
    pub gamma_b: f64,             // Passive boredom decay
    pub beta_b: f64,              // Mastery-to-boredom buildup gain
    pub lambda_b: f64,            // Futility jump once resets >= r_max
    pub kappa_b: f64,             // Progress relief gain on boredom
    pub f_perturb_hi: f64,        // Schmitt entry threshold for Perturb
    pub f_perturb_lo: f64,        // Schmitt exit threshold for Perturb
    pub f_reset_hi: f64,          // Entry threshold for MacroReset
    pub f_reset_lo: f64,          // Lower reference threshold for reset exit
    pub b_exit_hi: f64,           // Threshold for Consolidate or Defer
    pub s_mastery_max: f64,       // Max strain allowed for Consolidate
    pub tau_cool: usize,          // Refractory cooldown ticks after MacroReset
    pub r_max: usize,             // Max macro-resets before futility deferral
    pub s_gate: f64,              // Quadratic local-strain plasticity gate scale
    pub mu_max: f64,              // Base momentum before strain damping
    pub reset_radius_base: f64,   // Initial macro-reset perturbation radius
    pub reset_radius_growth: f64, // Geometric escalation per reset
    pub reset_radius_max: f64,    // Cap on macro-reset perturbation radius
    pub local_tol_fraction: f64,  // Fraction of global eps_tol allocated per chunk
}

impl Default for HomeostatConfig {
    fn default() -> Self {
        Self {
            e0: 0.50,
            alpha_s: 0.50,
            alpha_p: 0.20,
            p_min: 0.08,
            gamma_f: 0.05,
            beta_f: 0.08,
            kappa_f: 0.35,
            rho_discharge: 0.40,
            gamma_b: 0.02,
            beta_b: 0.06,
            lambda_b: 0.35,
            kappa_b: 0.40,
            f_perturb_hi: 0.45,
            f_perturb_lo: 0.20,
            f_reset_hi: 0.75,
            f_reset_lo: 0.40,
            b_exit_hi: 0.75,
            s_mastery_max: 0.10,
            tau_cool: 8,
            r_max: 3,
            s_gate: 0.15,
            mu_max: 0.75,
            reset_radius_base: 0.25,
            reset_radius_growth: 1.6,
            reset_radius_max: 1.20,
            local_tol_fraction: 0.0,
        }
    }
}

impl HomeostatConfig {
    /// Enforce core control invariants (timescale separation + Schmitt hysteresis ordering).
    pub fn validate(&self) -> Result<(), &'static str> {
        if !(self.alpha_s > self.alpha_p && self.alpha_p > self.beta_f && self.beta_f > self.beta_b)
        {
            return Err(
                "timescale separation violated: require alpha_s > alpha_p > beta_f > beta_b",
            );
        }
        if !(0.0 < self.f_perturb_lo
            && self.f_perturb_lo < self.f_perturb_hi
            && self.f_perturb_hi < self.f_reset_hi
            && self.f_reset_hi <= 1.0)
        {
            return Err("invalid Schmitt-trigger frustration thresholds");
        }
        if self.f_reset_lo.partial_cmp(&self.f_reset_hi) != Some(std::cmp::Ordering::Less) {
            return Err("f_reset_lo must be strictly below f_reset_hi");
        }
        if !(self.rho_discharge > 0.0 && self.rho_discharge < 1.0) {
            return Err("rho_discharge must lie strictly in (0, 1)");
        }
        if self.e0 <= 0.0 || self.p_min <= 0.0 || self.r_max == 0 {
            return Err("e0, p_min, and r_max must be strictly positive");
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct HomeostatState {
    pub strain: f64,
    pub progress: f64,
    pub frustration: f64,
    pub boredom: f64,
    pub peak_progress: f64,
    pub prev_excess_error: Option<f64>,
    pub cooldown: usize,
    pub resets: usize,
    pub tick_count: usize,
    pub in_perturb: bool,
    pub regime: Regime,
    pub best_error: f64,
    pub best_snapshot: Option<RigState>,
    pub pre_reset_error: Option<f64>,
    pub revert_recommended: bool,
    last_reset_dirs: Vec<Vec2>,
}

impl Default for HomeostatState {
    fn default() -> Self {
        Self::new()
    }
}

impl HomeostatState {
    pub fn new() -> Self {
        Self {
            strain: 0.0,
            progress: 0.0,
            frustration: 0.0,
            boredom: 0.0,
            peak_progress: 0.0,
            prev_excess_error: None,
            cooldown: 0,
            resets: 0,
            tick_count: 0,
            in_perturb: false,
            regime: Regime::Refine,
            best_error: f64::INFINITY,
            best_snapshot: None,
            pre_reset_error: None,
            revert_recommended: false,
            last_reset_dirs: Vec::new(),
        }
    }

    pub fn reset_episode(&mut self) {
        *self = Self::new();
    }

    /// Update per-chunk local strain s_{i,t} from localized sense violations,
    /// propagating attenuated descendant strain up parent links so supporting
    /// proximal segments can articulate to relieve distal leaf strain while
    /// unstrained sibling branches remain frozen.
    pub fn update_chunk_strains(
        rig: &mut RigState,
        report: &SenseReport,
        eps_tol: f64,
        cfg: &HomeostatConfig,
    ) {
        let local_tol = eps_tol * cfg.local_tol_fraction;
        let n = rig.chunks.len();
        let mut eff_e = vec![0.0; n];
        for (i, &v_i) in report.chunk_violations.iter().enumerate() {
            let e_i = (v_i - local_tol).max(0.0);
            eff_e[i] = e_i / (e_i + cfg.e0);
        }
        // Bottom-up propagation along kinematic tree (child -> parent only; never leaks to siblings).
        for &u in rig.topo_order.iter().rev() {
            if let Some(p) = rig.parent_chunk[u] {
                let propagated = eff_e[u] * 0.80;
                if propagated > eff_e[p] {
                    eff_e[p] = propagated;
                }
            }
        }
        for (chunk, e_tilde) in rig.chunks.iter_mut().zip(eff_e) {
            chunk.local_strain = (1.0 - cfg.alpha_s) * chunk.local_strain + cfg.alpha_s * e_tilde;
        }
    }

    /// Quadratic plasticity gate: chunks already within tolerance lock near zero movement.
    #[inline]
    pub fn chunk_plasticity_gate(local_strain: f64, cfg: &HomeostatConfig) -> f64 {
        let s2 = local_strain * local_strain;
        s2 / (s2 + cfg.s_gate * cfg.s_gate)
    }

    /// Strain-damped momentum coefficient: high strain adds friction to prevent seam ping-pong.
    #[inline]
    pub fn momentum_damping(&self, cfg: &HomeostatConfig) -> f64 {
        cfg.mu_max * (1.0 - 0.5 * self.strain)
    }

    /// Escalating perturbation radius for the current reset count.
    #[inline]
    pub fn current_reset_radius(&self, cfg: &HomeostatConfig) -> f64 {
        let exp = self.resets.saturating_sub(1) as i32;
        (cfg.reset_radius_base * cfg.reset_radius_growth.powi(exp)).min(cfg.reset_radius_max)
    }

    /// Advance the 4-signal dynamical system by one fast-loop tick and emit the active regime.
    pub fn tick(&mut self, rig: &RigState, report: &SenseReport, cfg: &HomeostatConfig) -> Regime {
        let e_t = report.excess_error.max(0.0);
        self.revert_recommended = false;

        // 1. Elitist best-state ratchet snapshot
        if e_t < self.best_error {
            self.best_error = e_t;
            self.best_snapshot = Some(rig.clone());
        }

        // 2. Strain S_t in [0, 1] (fast EMA of half-saturated excess error)
        let e_tilde = e_t / (e_t + cfg.e0);
        if self.tick_count == 0 {
            self.strain = e_tilde;
        } else {
            self.strain = (1.0 - cfg.alpha_s) * self.strain + cfg.alpha_s * e_tilde;
        }

        // 3. Learning Progress P_t in [-1, 1] (medium EMA of normalized error drop)
        if let Some(prev_e) = self.prev_excess_error {
            let delta = ((prev_e - e_t) / (prev_e + cfg.e0)).clamp(-1.0, 1.0);
            self.progress = (1.0 - cfg.alpha_p) * self.progress + cfg.alpha_p * delta;
        } else {
            self.progress = 0.0;
        }
        self.prev_excess_error = Some(e_t);
        if self.progress > self.peak_progress {
            self.peak_progress = self.progress;
        }

        // 4. Frustration F_t in [0, 1] (slow stall integrator with active progress relief)
        let stall_drive = self.strain * (1.0 - self.progress / cfg.p_min).clamp(0.0, 2.0);
        let progress_pos = self.progress.max(0.0);
        self.frustration = ((1.0 - cfg.gamma_f) * self.frustration + cfg.beta_f * stall_drive
            - cfg.kappa_f * progress_pos)
            .clamp(0.0, 1.0);

        // 5. Decrement refractory cooldown; check post-reset ratchet condition on expiry
        let just_finished_cooldown = if self.cooldown > 0 {
            self.cooldown -= 1;
            self.cooldown == 0
        } else {
            false
        };

        if just_finished_cooldown {
            if let Some(pre_e) = self.pre_reset_error.take() {
                if e_t >= pre_e && self.progress <= 0.0 {
                    self.revert_recommended = true;
                }
            }
        }

        // 6. Decide whether MacroReset fires (strictly gated by cooldown and r_max)
        let mut fired_macro_reset = false;
        if self.frustration >= cfg.f_reset_hi && self.cooldown == 0 && self.resets < cfg.r_max {
            self.resets += 1;
            self.frustration *= cfg.rho_discharge; // Partial discharge preserves stall memory
            self.cooldown = cfg.tau_cool;
            self.in_perturb = false;
            self.pre_reset_error = Some(e_t);
            fired_macro_reset = true;
        }

        // 7. Boredom B_t in [0, 1] (slowest mastery + futility regulator)
        let easy_drive = (1.0 - self.strain) * (1.0 - (self.progress.abs() / cfg.p_min).min(1.0));
        let futility_drive = if self.resets >= cfg.r_max && self.cooldown == 0 {
            1.0
        } else {
            0.0
        };
        self.boredom = ((1.0 - cfg.gamma_b) * self.boredom
            + cfg.beta_b * easy_drive
            + cfg.lambda_b * futility_drive
            - cfg.kappa_b * progress_pos)
            .clamp(0.0, 1.0);

        // 8. Schmitt-trigger hysteresis for Perturb state
        if !fired_macro_reset {
            if self.in_perturb {
                if self.frustration <= cfg.f_perturb_lo {
                    self.in_perturb = false;
                }
            } else if self.frustration >= cfg.f_perturb_hi && self.resets < cfg.r_max {
                self.in_perturb = true;
            }
        }

        // 9. Select final Regime
        self.regime = if fired_macro_reset {
            Regime::MacroReset
        } else if self.boredom >= cfg.b_exit_hi && self.strain <= cfg.s_mastery_max {
            Regime::Consolidate
        } else if self.boredom >= cfg.b_exit_hi && self.resets >= cfg.r_max {
            Regime::Defer
        } else if self.in_perturb {
            Regime::Perturb
        } else {
            Regime::Refine
        };

        self.tick_count += 1;
        self.regime
    }

    /// Revert `rig` back to the best snapshot seen so far (zeroing stale momentum).
    pub fn revert_to_best(&self, rig: &mut RigState) -> bool {
        if let Some(best) = &self.best_snapshot {
            *rig = best.clone();
            for c in &mut rig.chunks {
                c.mom_a = Vec2::zero();
                c.mom_b = Vec2::zero();
            }
            true
        } else {
            false
        }
    }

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
            let (anc_level, anc_shift) = Self::nearest_ancestor_guide(
                cid,
                &guide_shift,
                &rig.parent_chunk,
                &rig.chunk_depth,
            );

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
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_report(excess_error: f64, n_chunks: usize) -> SenseReport {
        SenseReport {
            v_kinematic: excess_error,
            v_physics: 0.0,
            v_visual: 0.0,
            v_total: excess_error,
            excess_error,
            chunk_violations: vec![excess_error / (n_chunks as f64); n_chunks],
            chunk_grads: vec![Default::default(); n_chunks],
        }
    }

    #[test]
    fn config_timescale_separation_invariant() {
        let cfg = HomeostatConfig::default();
        assert!(cfg.validate().is_ok());

        let mut bad = cfg.clone();
        bad.beta_f = bad.alpha_p + 0.05;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn smooth_convergence_reaches_consolidate_with_zero_resets() {
        let cfg = HomeostatConfig::default();
        let mut h = HomeostatState::new();
        let rig = RigState::build_articulated_arm(6, 1.0, Vec2::zero());

        let mut v = 1.20_f64;
        let eps_tol = 0.15;
        let mut final_regime = Regime::Refine;

        for _ in 0..80 {
            let e = (v - eps_tol).max(0.0);
            final_regime = h.tick(&rig, &fake_report(e, 6), &cfg);
            if final_regime == Regime::Consolidate {
                break;
            }
            v = 0.05 + (v - 0.05) * 0.84;
        }

        assert_eq!(final_regime, Regime::Consolidate);
        assert_eq!(h.resets, 0);
        assert!(h.peak_progress > 0.0);
    }

    #[test]
    fn local_trap_triggers_macro_reset_and_recovers() {
        let cfg = HomeostatConfig::default();
        let mut h = HomeostatState::new();
        let mut rig = RigState::build_articulated_arm(6, 1.0, Vec2::zero());
        let mut rng = SplitMix64::new(7);

        let mut v = 1.20_f64;
        let eps_tol = 0.15;
        let mut escaped = false;
        let mut final_regime = Regime::Refine;

        for _ in 0..80 {
            let e = (v - eps_tol).max(0.0);
            final_regime = h.tick(&rig, &fake_report(e, 6), &cfg);
            if final_regime == Regime::MacroReset {
                h.apply_macro_reset(&mut rig, &cfg, &mut rng);
                escaped = true;
                v = 0.85;
                continue;
            }
            if final_regime == Regime::Consolidate {
                break;
            }
            if !escaped {
                v = 0.70 + (v - 0.70) * 0.72; // Trapped above eps_tol
            } else {
                v = 0.05 + (v - 0.05) * 0.84; // Converging basin after escape
            }
        }

        assert!(escaped, "expected MacroReset to escape local trap");
        assert_eq!(h.resets, 1);
        assert_eq!(final_regime, Regime::Consolidate);
    }

    #[test]
    fn unsolvable_noise_caps_resets_and_defers_without_thrashing() {
        let cfg = HomeostatConfig::default();
        let mut h = HomeostatState::new();
        let rig = RigState::build_articulated_arm(6, 1.0, Vec2::zero());

        let mut final_regime = Regime::Refine;
        let mut reset_ticks = Vec::new();

        for t in 0..80 {
            let v = 0.90 + 0.08 * (1.3 * t as f64).sin();
            let e = (v - 0.15).max(0.0);
            final_regime = h.tick(&rig, &fake_report(e, 6), &cfg);
            if final_regime == Regime::MacroReset {
                reset_ticks.push(t);
            }
            if final_regime == Regime::Defer {
                break;
            }
        }

        assert_eq!(final_regime, Regime::Defer);
        assert_eq!(h.resets, cfg.r_max);
        for w in reset_ticks.windows(2) {
            assert!(
                w[1] - w[0] >= cfg.tau_cool,
                "refractory cooldown violated: reset ticks {:?}",
                reset_ticks
            );
        }
    }

    #[test]
    fn schmitt_hysteresis_prevents_boundary_chatter() {
        let cfg = HomeostatConfig::default();
        let mut h = HomeostatState::new();
        let rig = RigState::build_articulated_arm(6, 1.0, Vec2::zero());

        // Drive frustration just past f_perturb_hi (0.45)
        h.frustration = 0.48;
        h.strain = 0.40;
        let r1 = h.tick(&rig, &fake_report(0.40, 6), &cfg);
        assert_eq!(r1, Regime::Perturb);

        // Drop frustration into hysteresis deadband (0.20 < F < 0.45): must stay in Perturb
        h.frustration = 0.32;
        h.strain = 0.0;
        let r2 = h.tick(&rig, &fake_report(0.0, 6), &cfg);
        assert_eq!(r2, Regime::Perturb);

        // Drop below f_perturb_lo (0.20): now exits cleanly to Refine
        h.frustration = 0.15;
        let r3 = h.tick(&rig, &fake_report(0.0, 6), &cfg);
        assert_eq!(r3, Regime::Refine);
    }

    #[test]
    fn quadratic_strain_gate_freezes_valid_chunks() {
        let cfg = HomeostatConfig::default();
        let g_zero = HomeostatState::chunk_plasticity_gate(0.0, &cfg);
        let g_low = HomeostatState::chunk_plasticity_gate(0.03, &cfg);
        let g_high = HomeostatState::chunk_plasticity_gate(0.80, &cfg);
        assert_eq!(g_zero, 0.0);
        assert!(g_low < 0.05);
        assert!(g_high > 0.95);
    }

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
}
