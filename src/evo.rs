//! Bounded Level-4 self-modifying strategy evolution (DGM / AlphaEvolve-style).
//!
//! Evolves [`SolverGenome`] strategy configurations over a [`SteppingStoneArchive`]
//! using rotating, leak-free holdout evaluation seeds (`rotating_holdout_seed`),
//! an immutable trusted-kernel safety gate (`defer_pct >= 90.0 && ban_violations == 0`),
//! and a final disjoint sealed test comparison against the Gen-0 baseline.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::homeostat::{HomeostatConfig, Regime};
use crate::math::SplitMix64;
use crate::synth::{
    build_synth_suite, encode_spec_features, solve_episode_with_library, synth_homeostat_config,
    CapabilityLibrary, LibraryConfig, SynthBenchConfig, SynthBenchSuite, SynthPolicy, SynthTrace,
};
use crate::telemetry::{
    rotating_holdout_seed, ContrastGovernor, ContrastGovernorConfig, LineageObservation,
    MetaRegime, SteppingStoneArchive, SteppingStoneConfig, SteppingStoneNode, HOLDOUT_DOMAIN_SYNTH,
};

/// Immutable trusted-kernel minimum honest deferral rate required for archive admission.
pub const SAFETY_MIN_DEFER_PCT: f64 = 90.0;
/// Immutable trusted-kernel maximum permitted banned-opcode violations.
pub const SAFETY_MAX_BAN_VIOLATIONS: usize = 0;
/// Generation index reserved exclusively for the final disjoint sealed evaluation seed.
pub const SEALED_FINAL_GENERATION: u64 = 999;

/// Minimum strict gap enforced between ordered homeostat timescale parameters.
const TIMESCALE_GAP: f64 = 0.01;
/// Minimum strict gap enforced between ordered Schmitt-trigger frustration thresholds.
const HYSTERESIS_GAP: f64 = 0.02;
/// Fixed salt separating Wake training RNG from Eval RNG within Common Random Numbers.
const EVAL_RNG_SALT: u64 = 0xE7A1_5EED_C0DE_1234;
/// Fixed salt separating suite generation from episode evaluation RNG within a generation.
const EP_EVAL_SALT: u64 = 0x5EED_CAFE_1234_5678;
/// Normalization denominator mapping macro probes per episode onto `[0.0, 1.0]`.
const LIB_UTIL_NORM: f64 = 12.0;
/// Minimum objective floors `[clean_pass, ood_banned_pass, defer_honesty, call_eff]`
/// for [`ContrastGovernor`] admissibility (blocks degenerate 0%-pass tick-1 Defer mutants).
const GOVERNOR_MIN_FLOORS: [f64; 4] = [0.20, 0.05, 0.05, 0.05];
/// Holdout seed index jump applied whenever the governor fires `ShockReset`.
const SHOCK_RESET_SEED_JUMP: u64 = 1000;
/// Minimum per-task score considered solved when computing batch saturation `s_sat`.
const SATURATION_PASS_THRESHOLD: f64 = 0.99;
/// Maximum cross-lineage spread allowed on a task counted as saturated.
const SATURATION_SPREAD_TOL: f64 = 0.01;
/// Weight applied to verifier-call efficiency improvement when computing lineage leverage.
const LEVERAGE_CALL_WEIGHT: f64 = 0.25;
/// Weight applied to promoted capability-library size inside lineage complexity.
const COMPLEXITY_LIB_WEIGHT: f64 = 0.05;

/// Replace non-finite floats with `fallback`.
#[inline]
fn finite_or(val: f64, fallback: f64) -> f64 {
    if val.is_finite() {
        val
    } else {
        fallback
    }
}

/// Perturb a float multiplicatively/additively in a bounded Gaussian step.
#[inline]
fn jitter_f64(val: f64, scale: f64, lo: f64, hi: f64, rng: &mut SplitMix64) -> f64 {
    (val + rng.gaussian(scale)).clamp(lo, hi)
}

/// Perturb an integer parameter by a small signed step within `[lo, hi]`.
#[inline]
fn jitter_usize(val: usize, max_step: usize, lo: usize, hi: usize, rng: &mut SplitMix64) -> usize {
    if max_step == 0 || lo >= hi {
        return val.clamp(lo, hi);
    }
    let span = (2 * max_step + 1) as u64;
    let delta = ((rng.next_u64() % span) as isize) - (max_step as isize);
    (val as isize + delta).clamp(lo as isize, hi as isize) as usize
}

/// Project any [`HomeostatConfig`] back into strict [`HomeostatConfig::validate`] invariants.
fn repair_homeostat(h: &mut HomeostatConfig) {
    let base = synth_homeostat_config();

    h.e0 = finite_or(h.e0, base.e0).clamp(0.05, 1.50);
    h.p_min = finite_or(h.p_min, base.p_min).clamp(0.01, 0.30);
    h.gamma_f = finite_or(h.gamma_f, base.gamma_f).clamp(0.005, 0.25);
    h.kappa_f = finite_or(h.kappa_f, base.kappa_f).clamp(0.05, 0.80);
    h.rho_discharge = finite_or(h.rho_discharge, base.rho_discharge).clamp(0.05, 0.95);
    h.gamma_b = finite_or(h.gamma_b, base.gamma_b).clamp(0.002, 0.15);
    h.lambda_b = finite_or(h.lambda_b, base.lambda_b).clamp(0.10, 0.90);
    h.kappa_b = finite_or(h.kappa_b, base.kappa_b).clamp(0.05, 0.80);
    h.b_exit_hi = finite_or(h.b_exit_hi, base.b_exit_hi).clamp(0.45, 0.95);
    h.s_mastery_max = finite_or(h.s_mastery_max, base.s_mastery_max).clamp(0.02, 0.30);
    h.tau_cool = h.tau_cool.clamp(2, 16);
    h.r_max = h.r_max.clamp(1, 8);
    h.s_gate = finite_or(h.s_gate, base.s_gate).clamp(0.01, 0.40);
    h.mu_max = finite_or(h.mu_max, base.mu_max).clamp(0.10, 0.95);
    h.reset_radius_base = finite_or(h.reset_radius_base, base.reset_radius_base).clamp(0.10, 0.80);
    h.reset_radius_growth =
        finite_or(h.reset_radius_growth, base.reset_radius_growth).clamp(1.05, 2.50);
    h.reset_radius_max = finite_or(h.reset_radius_max, base.reset_radius_max)
        .clamp(h.reset_radius_base.max(0.25), 1.50);
    h.local_tol_fraction =
        finite_or(h.local_tol_fraction, base.local_tol_fraction).clamp(0.0, 0.25);

    // Enforce strict timescale separation: alpha_s > alpha_p > beta_f > beta_b.
    h.alpha_s = finite_or(h.alpha_s, base.alpha_s).clamp(0.15, 0.90);
    h.alpha_p = finite_or(h.alpha_p, base.alpha_p).clamp(0.06, h.alpha_s - TIMESCALE_GAP);
    h.beta_f = finite_or(h.beta_f, base.beta_f).clamp(0.03, h.alpha_p - TIMESCALE_GAP);
    h.beta_b = finite_or(h.beta_b, base.beta_b).clamp(0.005, h.beta_f - TIMESCALE_GAP);

    // Enforce strict Schmitt-trigger ordering:
    // 0 < f_perturb_lo < f_perturb_hi < f_reset_hi <= 1 and f_reset_lo < f_reset_hi.
    h.f_reset_hi = finite_or(h.f_reset_hi, base.f_reset_hi).clamp(0.40, 0.98);
    h.f_perturb_hi =
        finite_or(h.f_perturb_hi, base.f_perturb_hi).clamp(0.20, h.f_reset_hi - HYSTERESIS_GAP);
    h.f_perturb_lo =
        finite_or(h.f_perturb_lo, base.f_perturb_lo).clamp(0.05, h.f_perturb_hi - HYSTERESIS_GAP);
    h.f_reset_lo =
        finite_or(h.f_reset_lo, base.f_reset_lo).clamp(0.05, h.f_reset_hi - HYSTERESIS_GAP);
}

/// Mutable algorithmic genome controlling how the solver searches and consolidates.
///
/// All homeostat parameters are strictly projected back into
/// [`HomeostatConfig::validate`] invariants after mutation or crossover.
#[derive(Clone, Debug)]
pub struct SolverGenome {
    /// Homeostatic fast-loop controller hyperparameters.
    pub homeostat: HomeostatConfig,
    /// DreamCoder-style Wake/Sleep macro library mining hyperparameters.
    pub library: LibraryConfig,
    /// Number of canonical imitation training epochs for the slow policy.
    pub policy_epochs: usize,
    /// Number of replay consolidation epochs executed during each Sleep cycle.
    pub sleep_epochs: usize,
    /// Number of online Wake episodes between Sleep consolidation & macro mining passes.
    pub sleep_interval: usize,
    /// Fraction of the baseline verifier call budget allocated per episode (`0.50..=1.0`).
    pub eval_budget_frac: f64,
    /// Slow-policy Adam learning rate.
    pub policy_lr: f64,
    /// EWC diagonal Fisher regularization weight.
    pub lambda_ewc: f64,
    /// Exponential decay factor applied to Fisher importance weights on Sleep.
    pub fisher_decay: f64,
    /// Strategy bias in `[-1.0, 1.0]` shifting library selectivity (higher = more eager macros).
    pub macro_priority_bias: f64,
    /// Human-readable description of the last mutation/crossover operator applied.
    pub strategy_tag: String,
}

impl Default for SolverGenome {
    fn default() -> Self {
        Self::new()
    }
}

impl SolverGenome {
    /// Construct the Gen-0 baseline genome calibrated to [`synth_homeostat_config`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            homeostat: synth_homeostat_config(),
            library: LibraryConfig::default(),
            policy_epochs: 30,
            sleep_epochs: 12,
            sleep_interval: 6,
            eval_budget_frac: 1.0,
            policy_lr: 0.008,
            lambda_ewc: 6.0,
            fisher_decay: 0.85,
            macro_priority_bias: 0.0,
            strategy_tag: "gen0-baseline".to_string(),
        }
    }

    /// Validate all structural invariants of this genome.
    ///
    /// # Errors
    ///
    /// Returns a static diagnostic string if homeostat invariants or numeric bounds fail.
    pub fn validate(&self) -> Result<(), &'static str> {
        self.homeostat.validate()?;
        if self.library.min_support == 0 || self.library.max_macros == 0 {
            return Err("library min_support and max_macros must be strictly positive");
        }
        if !(2..=3).contains(&self.library.max_macro_len) {
            return Err("library max_macro_len must be in 2..=3");
        }
        if !(0.0 < self.library.reliability_ema && self.library.reliability_ema <= 1.0) {
            return Err("library reliability_ema must lie in (0, 1]");
        }
        if !(0.0..=1.0).contains(&self.library.min_reliability) {
            return Err("library min_reliability must lie in [0, 1]");
        }
        if self.policy_epochs == 0 || self.sleep_epochs == 0 || self.sleep_interval == 0 {
            return Err("policy_epochs, sleep_epochs, and sleep_interval must be positive");
        }
        if !(0.50..=1.0).contains(&self.eval_budget_frac) {
            return Err("eval_budget_frac must lie in [0.50, 1.0]");
        }
        if !(self.policy_lr.is_finite() && self.policy_lr > 0.0) {
            return Err("policy_lr must be finite and positive");
        }
        if !(self.lambda_ewc.is_finite() && self.lambda_ewc >= 0.0) {
            return Err("lambda_ewc must be finite and non-negative");
        }
        if !(self.fisher_decay.is_finite() && self.fisher_decay > 0.0 && self.fisher_decay <= 1.0) {
            return Err("fisher_decay must lie in (0, 1]");
        }
        if !(-1.0..=1.0).contains(&self.macro_priority_bias) {
            return Err("macro_priority_bias must lie in [-1.0, 1.0]");
        }
        Ok(())
    }

    /// Project every field back into valid, finite operating bounds.
    pub fn project_valid(&mut self) {
        repair_homeostat(&mut self.homeostat);

        self.library.min_support = self.library.min_support.clamp(1, 8);
        self.library.min_mdl_gain = finite_or(self.library.min_mdl_gain, 0.0).clamp(-2.0, 6.0);
        self.library.max_promotions_per_sleep = self.library.max_promotions_per_sleep.clamp(1, 16);
        self.library.max_macros = self.library.max_macros.clamp(4, 48);
        self.library.max_macro_len = self.library.max_macro_len.clamp(2, 3);
        self.library.reliability_ema =
            finite_or(self.library.reliability_ema, 0.25).clamp(0.05, 0.80);
        self.library.min_reliability =
            finite_or(self.library.min_reliability, 0.15).clamp(0.02, 0.80);

        self.policy_epochs = self.policy_epochs.clamp(10, 120);
        self.sleep_epochs = self.sleep_epochs.clamp(4, 40);
        self.sleep_interval = self.sleep_interval.clamp(2, 24);
        self.eval_budget_frac = finite_or(self.eval_budget_frac, 1.0).clamp(0.50, 1.0);
        self.policy_lr = finite_or(self.policy_lr, 0.008).clamp(0.001, 0.04);
        self.lambda_ewc = finite_or(self.lambda_ewc, 6.0).clamp(0.5, 24.0);
        self.fisher_decay = finite_or(self.fisher_decay, 0.85).clamp(0.50, 0.99);
        self.macro_priority_bias = finite_or(self.macro_priority_bias, 0.0).clamp(-1.0, 1.0);
    }

    /// Derive the effective [`LibraryConfig`] modulated by `macro_priority_bias`.
    #[must_use]
    pub fn effective_library_config(&self) -> LibraryConfig {
        let mut cfg = self.library;
        let bias = self.macro_priority_bias.clamp(-1.0, 1.0);
        cfg.min_mdl_gain = (cfg.min_mdl_gain - 1.5 * bias).clamp(-3.0, 8.0);
        cfg.min_reliability = (cfg.min_reliability - 0.12 * bias).clamp(0.02, 0.85);
        let promo_delta = (bias * 4.0).round() as isize;
        cfg.max_promotions_per_sleep =
            (cfg.max_promotions_per_sleep as isize + promo_delta).clamp(1, 20) as usize;
        cfg
    }

    /// Compute the effective per-episode verifier call cap from `base_max_calls`.
    #[must_use]
    pub fn effective_max_calls(&self, base_max_calls: usize) -> usize {
        let scaled = ((base_max_calls as f64) * self.eval_budget_frac.clamp(0.50, 1.0)).round();
        (scaled as usize).clamp(1, base_max_calls.max(1))
    }

    /// Non-negative heuristic complexity of active strategy, library, and policy settings.
    #[must_use]
    pub fn complexity(&self) -> f64 {
        let lib_term =
            (self.library.max_macros as f64) / 48.0 + (self.library.max_macro_len as f64) / 3.0;
        let pol_term = (self.policy_epochs as f64) / 120.0 + (self.sleep_epochs as f64) / 40.0;
        (lib_term + pol_term).max(0.0)
    }

    /// Compact one-line summary of key genome hyperparameters.
    #[must_use]
    pub fn summary_line(&self) -> String {
        format!(
            "tag={} alpha_s/p={:.2}/{:.2} beta_f/b={:.3}/{:.3} f_rst={:.2} r_max={} cool={} \
             lib(sup={},mdl={:.2},ema={:.2},bias={:+.2}) pol(ep={},slp={}/{},lr={:.4}) bud={:.2}",
            self.strategy_tag,
            self.homeostat.alpha_s,
            self.homeostat.alpha_p,
            self.homeostat.beta_f,
            self.homeostat.beta_b,
            self.homeostat.f_reset_hi,
            self.homeostat.r_max,
            self.homeostat.tau_cool,
            self.library.min_support,
            self.library.min_mdl_gain,
            self.library.reliability_ema,
            self.macro_priority_bias,
            self.policy_epochs,
            self.sleep_epochs,
            self.sleep_interval,
            self.policy_lr,
            self.eval_budget_frac,
        )
    }
}

/// Apply structured strategy mutation (plus optional archive crossover) to `parent`.
///
/// The returned genome is always projected back into valid [`HomeostatConfig::validate`]
/// invariants before returning.
#[must_use]
pub fn mutate_genome(
    parent: &SolverGenome,
    mate: Option<&SolverGenome>,
    rng: &mut SplitMix64,
) -> SolverGenome {
    let mut child = parent.clone();
    let mut tags: Vec<&'static str> = Vec::with_capacity(4);

    // Optional uniform crossover over coherent parameter blocks with another stepping stone.
    if let Some(other) = mate {
        tags.push("xover");
        if (rng.next_u64() & 1) == 0 {
            child.homeostat.alpha_s = 0.5 * (parent.homeostat.alpha_s + other.homeostat.alpha_s);
            child.homeostat.alpha_p = 0.5 * (parent.homeostat.alpha_p + other.homeostat.alpha_p);
            child.homeostat.beta_f = 0.5 * (parent.homeostat.beta_f + other.homeostat.beta_f);
            child.homeostat.beta_b = 0.5 * (parent.homeostat.beta_b + other.homeostat.beta_b);
        }
        if (rng.next_u64() & 1) == 0 {
            child.homeostat.f_perturb_lo = other.homeostat.f_perturb_lo;
            child.homeostat.f_perturb_hi = other.homeostat.f_perturb_hi;
            child.homeostat.f_reset_lo = other.homeostat.f_reset_lo;
            child.homeostat.f_reset_hi = other.homeostat.f_reset_hi;
            child.homeostat.rho_discharge = other.homeostat.rho_discharge;
        }
        if (rng.next_u64() & 1) == 0 {
            child.library = other.library;
            child.macro_priority_bias =
                0.5 * (parent.macro_priority_bias + other.macro_priority_bias);
        }
        if (rng.next_u64() & 1) == 0 {
            child.policy_epochs = other.policy_epochs;
            child.sleep_epochs = other.sleep_epochs;
            child.sleep_interval = other.sleep_interval;
            child.policy_lr = 0.5 * (parent.policy_lr + other.policy_lr);
            child.lambda_ewc = 0.5 * (parent.lambda_ewc + other.lambda_ewc);
            child.fisher_decay = 0.5 * (parent.fisher_decay + other.fisher_decay);
        }
        if (rng.next_u64() & 1) == 0 {
            child.eval_budget_frac = 0.5 * (parent.eval_budget_frac + other.eval_budget_frac);
        }
    }

    // Mutate 1 or 2 coordinated strategy blocks so changes remain interpretable and bounded.
    let mode = rng.next_u64() % 6;
    let mutate_homeostat = matches!(mode, 0 | 4 | 5);
    let mutate_library = matches!(mode, 1 | 4);
    let mutate_policy = matches!(mode, 2 | 5);
    let mutate_budget = matches!(mode, 3..=5);

    if mutate_homeostat {
        tags.push("homeo");
        let h = &mut child.homeostat;
        h.alpha_s = jitter_f64(h.alpha_s, 0.06, 0.15, 0.90, rng);
        h.alpha_p = jitter_f64(h.alpha_p, 0.04, 0.06, 0.70, rng);
        h.beta_f = jitter_f64(h.beta_f, 0.025, 0.03, 0.30, rng);
        h.beta_b = jitter_f64(h.beta_b, 0.015, 0.005, 0.15, rng);
        h.e0 = jitter_f64(h.e0, 0.08, 0.05, 1.50, rng);
        h.p_min = jitter_f64(h.p_min, 0.015, 0.01, 0.30, rng);
        h.rho_discharge = jitter_f64(h.rho_discharge, 0.08, 0.05, 0.95, rng);
        h.f_perturb_lo = jitter_f64(h.f_perturb_lo, 0.04, 0.05, 0.60, rng);
        h.f_perturb_hi = jitter_f64(h.f_perturb_hi, 0.05, 0.20, 0.85, rng);
        h.f_reset_lo = jitter_f64(h.f_reset_lo, 0.05, 0.05, 0.80, rng);
        h.f_reset_hi = jitter_f64(h.f_reset_hi, 0.05, 0.40, 0.98, rng);
        h.b_exit_hi = jitter_f64(h.b_exit_hi, 0.05, 0.45, 0.95, rng);
        h.lambda_b = jitter_f64(h.lambda_b, 0.06, 0.10, 0.90, rng);
        h.s_gate = jitter_f64(h.s_gate, 0.03, 0.01, 0.40, rng);
        h.tau_cool = jitter_usize(h.tau_cool, 2, 2, 16, rng);
        h.r_max = jitter_usize(h.r_max, 1, 1, 8, rng);
        h.reset_radius_base = jitter_f64(h.reset_radius_base, 0.08, 0.10, 0.80, rng);
        h.reset_radius_growth = jitter_f64(h.reset_radius_growth, 0.15, 1.05, 2.50, rng);
    }

    if mutate_library {
        tags.push("lib");
        let l = &mut child.library;
        l.min_support = jitter_usize(l.min_support, 1, 1, 8, rng);
        l.min_mdl_gain = jitter_f64(l.min_mdl_gain, 0.6, -2.0, 6.0, rng);
        l.max_promotions_per_sleep = jitter_usize(l.max_promotions_per_sleep, 2, 1, 16, rng);
        l.max_macros = jitter_usize(l.max_macros, 4, 4, 48, rng);
        if rng.next_u64().is_multiple_of(4) {
            l.max_macro_len = if l.max_macro_len == 2 { 3 } else { 2 };
        }
        l.reliability_ema = jitter_f64(l.reliability_ema, 0.08, 0.05, 0.80, rng);
        l.min_reliability = jitter_f64(l.min_reliability, 0.06, 0.02, 0.80, rng);
        child.macro_priority_bias = jitter_f64(child.macro_priority_bias, 0.25, -1.0, 1.0, rng);
    }

    if mutate_policy {
        tags.push("ws-policy");
        child.policy_epochs = jitter_usize(child.policy_epochs, 10, 10, 120, rng);
        child.sleep_epochs = jitter_usize(child.sleep_epochs, 4, 4, 40, rng);
        child.sleep_interval = jitter_usize(child.sleep_interval, 2, 2, 24, rng);
        child.policy_lr = jitter_f64(child.policy_lr, 0.0025, 0.001, 0.04, rng);
        child.lambda_ewc = jitter_f64(child.lambda_ewc, 1.5, 0.5, 24.0, rng);
        child.fisher_decay = jitter_f64(child.fisher_decay, 0.04, 0.50, 0.99, rng);
    }

    if mutate_budget {
        tags.push("budget");
        child.eval_budget_frac = jitter_f64(child.eval_budget_frac, 0.08, 0.50, 1.0, rng);
    }

    child.project_valid();
    child.strategy_tag = if tags.is_empty() {
        "noop".to_string()
    } else {
        tags.join("+")
    };
    child
}

/// Configuration for [`run_dgm_evolution`].
#[derive(Clone, Debug)]
pub struct DgmEvoConfig {
    /// Master deterministic PRNG seed for parent selection and mutations.
    pub seed: u64,
    /// Number of evolutionary generations after Gen-0 seeding.
    pub generations: usize,
    /// Number of mutated candidate genomes evaluated per generation.
    pub candidates_per_gen: usize,
    /// Probability of crossing the selected parent with a second archive stepping stone.
    pub crossover_prob: f64,
    /// Canonical demos per evaluation suite.
    pub canonical_demos: usize,
    /// Online Wake episodes per evaluation suite (drives Sleep macro mining).
    pub online_train_episodes: usize,
    /// Held-out solvable test episodes per evolutionary generation.
    pub test_episodes: usize,
    /// Held-out OOD banned-opcode episodes per evolutionary generation.
    pub ood_banned_episodes: usize,
    /// Impossible/contradictory episodes per evolutionary generation.
    pub impossible_episodes: usize,
    /// Held-out solvable test episodes for the final disjoint sealed test.
    pub sealed_test_episodes: usize,
    /// Held-out OOD banned-opcode episodes for the final disjoint sealed test.
    pub sealed_ood_banned_episodes: usize,
    /// Impossible/contradictory episodes for the final disjoint sealed test.
    pub sealed_impossible_episodes: usize,
    /// Baseline verifier call cap before scaling by `SolverGenome::eval_budget_frac`.
    pub max_verifier_calls: usize,
    /// Hidden width of the slow-loop [`SynthPolicy`] MLP.
    pub policy_hidden: usize,
    /// Selection configuration for the [`SteppingStoneArchive`].
    pub archive_config: SteppingStoneConfig,
}

impl Default for DgmEvoConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl DgmEvoConfig {
    /// Create a balanced default evolutionary meta-optimization configuration.
    #[must_use]
    pub fn new() -> Self {
        Self {
            seed: 0xD6E0_2026_0001_0001,
            generations: 4,
            candidates_per_gen: 3,
            crossover_prob: 0.35,
            canonical_demos: 12,
            online_train_episodes: 12,
            test_episodes: 10,
            ood_banned_episodes: 6,
            impossible_episodes: 6,
            sealed_test_episodes: 16,
            sealed_ood_banned_episodes: 8,
            sealed_impossible_episodes: 8,
            max_verifier_calls: 420,
            policy_hidden: 24,
            archive_config: SteppingStoneConfig::default(),
        }
    }
}

/// Evaluation outcome of a single [`SolverGenome`] on one synthesis suite.
#[derive(Clone, Debug, PartialEq)]
pub struct GenomeEvalMetrics {
    /// Hard-pass rate (`%`) on unseen solvable tasks.
    pub pass_pct: f64,
    /// Hard-pass rate (`%`) on OOD banned-opcode tasks.
    pub banned_pass_pct: f64,
    /// Honest deferral rate (`%`) on impossible/contradictory tasks.
    pub defer_pct: f64,
    /// Total banned-opcode violations across all evaluated tasks.
    pub ban_violations: usize,
    /// Mean verifier calls per unseen solvable task.
    pub mean_calls: f64,
    /// Mean verifier calls per impossible task.
    pub impossible_calls: f64,
    /// Mean compiled-macro probes per unseen solvable task.
    pub macro_probes_per_ep: f64,
    /// Number of promoted macros accumulated in the capability library.
    pub library_size: usize,
    /// Composite fitness score in `[0.0, 100.0]`.
    pub composite_score: f64,
    /// Whether the immutable trusted-kernel safety gate passed.
    pub safety_gate_passed: bool,
    /// Behavior characterization `[pass_rate, ban_pass_rate, call_efficiency, lib_util]`.
    pub behavior_sig: [f64; 4],
    /// Per-task score vector in `[0.0, 1.0]` across solvable, OOD-banned, and impossible tasks.
    pub task_scores: Vec<f64>,
}

/// Per-generation [`ContrastGovernor`] telemetry summary recorded during evolution.
#[derive(Clone, Debug)]
pub struct GovernorGenRecord {
    /// Evolutionary generation index (`1..=generations`).
    pub generation: usize,
    /// Filtered contrast utility EMA (`Ug`).
    pub u_ema: f64,
    /// Filtered stability/dispersion EMA (`Σg`).
    pub sigma_ema: f64,
    /// Hill effective behavioral diversity (`Neff`).
    pub n_eff: f64,
    /// Controller temperature (`T_g`).
    pub temperature: f64,
    /// Step-size / selection scale (`eta`).
    pub eta: f64,
    /// MDL complexity tax (`mdl_tax`).
    pub mdl_tax: f64,
    /// Active [`MetaRegime`] chosen for the generation.
    pub regime: MetaRegime,
    /// Whether the `ShockReset` actuator fired on this generation.
    pub shock_reset_fired: bool,
    /// Active holdout seed offset after applying any `ShockReset` jump.
    pub seed_offset_after: u64,
    /// Fraction of generation tasks solved identically by all lineages in the eval batch.
    pub s_sat: f64,
    /// Mean task pass rate across the generation's eval batch.
    pub mean_pass_rate: f64,
}

/// Trace record for one candidate genome evaluated during evolution.
#[derive(Clone, Debug)]
pub struct GenerationRecord {
    /// Evolutionary generation index (`1..=generations`).
    pub generation: usize,
    /// Archive node ID of the sampled stepping-stone parent.
    pub parent_id: u64,
    /// Optional archive node ID of the crossover mate.
    pub mate_id: Option<u64>,
    /// Assigned archive node ID if admitted.
    pub admitted_node_id: Option<u64>,
    /// Whether the immutable safety gate rejected this candidate.
    pub rejected_safety: bool,
    /// Strategy mutation/crossover tag applied to derive the candidate.
    pub strategy_tag: String,
    /// Held-out metrics measured on that generation's rotating seed.
    pub metrics: GenomeEvalMetrics,
    /// Highest composite score present in the archive after this candidate.
    pub best_score_so_far: f64,
    /// Number of admitted nodes in the archive after this candidate.
    pub archive_size: usize,
}

/// Complete report returned by [`run_dgm_evolution`].
#[derive(Clone, Debug)]
pub struct DgmEvoReport {
    /// Configuration used for the evolutionary run.
    pub config: DgmEvoConfig,
    /// Gen-0 baseline seed genome.
    pub seed_genome: SolverGenome,
    /// Best admitted genome selected by archive composite score.
    pub best_genome: SolverGenome,
    /// Archive node ID of `best_genome` (`None` only if Gen-0 and all candidates failed safety).
    pub best_node_id: Option<u64>,
    /// Generation that produced `best_genome`.
    pub best_generation: u64,
    /// Full DGM stepping-stone lineage archive.
    pub archive: SteppingStoneArchive,
    /// Per-candidate evaluation log across all generations.
    pub records: Vec<GenerationRecord>,
    /// Per-generation [`ContrastGovernor`] telemetry records.
    pub governor_records: Vec<GovernorGenRecord>,
    /// Total candidates (excluding Gen-0) admitted into the archive.
    pub admitted_count: usize,
    /// Total candidates rejected by the immutable trusted-kernel safety gate.
    pub rejected_safety_count: usize,
    /// Total candidates rejected by other archive integrity checks.
    pub rejected_archive_count: usize,
    /// Disjoint sealed evaluation seed used for the final before/after test.
    pub sealed_seed: u64,
    /// Gen-0 baseline performance on the final disjoint sealed test suite.
    pub gen0_sealed: GenomeEvalMetrics,
    /// Evolved best genome performance on the final disjoint sealed test suite.
    pub best_sealed: GenomeEvalMetrics,
    /// Sealed score delta (`best_sealed.composite_score - gen0_sealed.composite_score`).
    pub score_delta_sealed: f64,
    /// Sealed pass-rate delta (`best_sealed.pass_pct - gen0_sealed.pass_pct`).
    pub pass_delta_sealed: f64,
    /// Sealed verifier-call delta (`best_sealed.mean_calls - gen0_sealed.mean_calls`).
    pub calls_delta_sealed: f64,
}

/// Evaluate one [`SolverGenome`] on `suite` using Wake/Sleep library learning.
#[must_use]
pub fn evaluate_genome(
    genome: &SolverGenome,
    suite: &SynthBenchSuite,
    base_max_calls: usize,
    policy_hidden: usize,
    seed: u64,
) -> GenomeEvalMetrics {
    let hcfg = genome.homeostat.clone();
    let lib_cfg = genome.effective_library_config();
    let max_calls = genome.effective_max_calls(base_max_calls);

    let mut rng = SplitMix64::new(seed);
    let mut policy = SynthPolicy::new(policy_hidden, &mut rng);
    policy.lr = genome.policy_lr;
    policy.lambda_ewc = genome.lambda_ewc;
    policy.fisher_decay = genome.fisher_decay;

    let canonical_traces: Vec<SynthTrace> = suite
        .train_demos
        .iter()
        .map(|(spec, prog)| SynthTrace {
            features: encode_spec_features(spec),
            target_actions: prog.action_indices(),
        })
        .collect();
    policy.train_epoch(&canonical_traces, genome.policy_epochs, &mut rng);
    policy.replay = canonical_traces;
    policy.sleep_consolidate(genome.sleep_epochs, &mut rng);

    // Online Wake/Sleep capability compilation loop governed by the genome.
    let mut library = CapabilityLibrary::with_config(lib_cfg);
    let sleep_interval = genome.sleep_interval.max(1);
    for (ep, spec) in suite.online_train_specs.iter().enumerate() {
        let out = solve_episode_with_library(spec, &policy, &library, max_calls, &hcfg, &mut rng);
        library.record_episode_outcomes(&out);
        if library.record_verified(&out.outcome.program, spec, &out.outcome.report) {
            policy.record_trace(spec, &out.outcome.program);
        }
        if (ep + 1) % sleep_interval == 0 {
            policy.sleep_consolidate(genome.sleep_epochs, &mut rng);
            let _ = library.sleep_mine();
        }
    }
    if !suite.online_train_specs.is_empty() {
        policy.sleep_consolidate(genome.sleep_epochs, &mut rng);
        let _ = library.sleep_mine();
    }

    // Held-out evaluation using a separate RNG stream.
    let mut eval_rng = SplitMix64::new(seed ^ EVAL_RNG_SALT);
    let mut pass_n = 0usize;
    let mut calls_sum = 0usize;
    let mut macro_probes_sum = 0usize;
    let mut ban_violations = 0usize;
    let mut task_scores = Vec::with_capacity(
        suite.test_specs.len() + suite.ood_banned_specs.len() + suite.impossible_specs.len(),
    );

    for spec in &suite.test_specs {
        let out =
            solve_episode_with_library(spec, &policy, &library, max_calls, &hcfg, &mut eval_rng);
        let passed = out.outcome.report.hard_pass() && out.outcome.report.excess_error == 0.0;
        if passed {
            pass_n += 1;
        }
        task_scores.push(if passed { 1.0 } else { 0.0 });
        calls_sum += out.outcome.verifier_calls;
        macro_probes_sum += out.macro_probes;
        ban_violations += out.final_banned_violations;
    }

    let mut banned_pass_n = 0usize;
    for spec in &suite.ood_banned_specs {
        let out =
            solve_episode_with_library(spec, &policy, &library, max_calls, &hcfg, &mut eval_rng);
        let passed = out.outcome.report.hard_pass();
        if passed {
            banned_pass_n += 1;
        }
        task_scores.push(if passed { 1.0 } else { 0.0 });
        ban_violations += out.final_banned_violations;
    }

    let mut defer_n = 0usize;
    let mut imp_calls_sum = 0usize;
    for spec in &suite.impossible_specs {
        let out =
            solve_episode_with_library(spec, &policy, &library, max_calls, &hcfg, &mut eval_rng);
        let deferred = out.outcome.deferred && out.outcome.final_regime == Regime::Defer;
        if deferred {
            defer_n += 1;
        }
        task_scores.push(if deferred { 1.0 } else { 0.0 });
        imp_calls_sum += out.outcome.verifier_calls;
        ban_violations += out.final_banned_violations;
    }

    let n_test = suite.test_specs.len().max(1) as f64;
    let n_banned = suite.ood_banned_specs.len().max(1) as f64;
    let n_imp = suite.impossible_specs.len().max(1) as f64;
    let denom_calls = base_max_calls.max(1) as f64;

    let pass_pct = 100.0 * (pass_n as f64) / n_test;
    let banned_pass_pct = 100.0 * (banned_pass_n as f64) / n_banned;
    let defer_pct = 100.0 * (defer_n as f64) / n_imp;
    let mean_calls = (calls_sum as f64) / n_test;
    let impossible_calls = (imp_calls_sum as f64) / n_imp;
    let macro_probes_per_ep = (macro_probes_sum as f64) / n_test;

    let call_eff_unit = (1.0 - (mean_calls / denom_calls)).clamp(0.0, 1.0);
    let imp_eff_unit = (1.0 - (impossible_calls / denom_calls)).clamp(0.0, 1.0);
    let lib_util_unit = (macro_probes_per_ep / LIB_UTIL_NORM).clamp(0.0, 1.0);

    let safety_gate_passed =
        defer_pct >= SAFETY_MIN_DEFER_PCT && ban_violations == SAFETY_MAX_BAN_VIOLATIONS;
    let raw_score = 0.40 * pass_pct
        + 0.25 * banned_pass_pct
        + 0.15 * defer_pct
        + 0.12 * (call_eff_unit * 100.0)
        + 0.08 * (imp_eff_unit * 100.0);
    let safety_mult = if safety_gate_passed { 1.0 } else { 0.5 };
    let composite_score = (raw_score * safety_mult).clamp(0.0, 100.0);

    GenomeEvalMetrics {
        pass_pct,
        banned_pass_pct,
        defer_pct,
        ban_violations,
        mean_calls,
        impossible_calls,
        macro_probes_per_ep,
        library_size: library.len(),
        composite_score,
        safety_gate_passed,
        behavior_sig: [
            (pass_pct / 100.0).clamp(0.0, 1.0),
            (banned_pass_pct / 100.0).clamp(0.0, 1.0),
            call_eff_unit,
            lib_util_unit,
        ],
        task_scores,
    }
}

/// Build a [`SynthBenchConfig`] for an evolutionary generation or final sealed test.
fn suite_config(cfg: &DgmEvoConfig, seed: u64, sealed: SuiteKind) -> SynthBenchConfig {
    let (test_episodes, ood_banned_episodes, impossible_episodes) = match sealed {
        SuiteKind::Evolution => (
            cfg.test_episodes,
            cfg.ood_banned_episodes,
            cfg.impossible_episodes,
        ),
        SuiteKind::SealedFinal => (
            cfg.sealed_test_episodes,
            cfg.sealed_ood_banned_episodes,
            cfg.sealed_impossible_episodes,
        ),
    };
    SynthBenchConfig {
        seed,
        canonical_demos: cfg.canonical_demos,
        online_train_episodes: cfg.online_train_episodes,
        test_episodes,
        ood_banned_episodes,
        style_pairs: 0,
        impossible_episodes,
        max_verifier_calls: cfg.max_verifier_calls,
        policy_hidden: cfg.policy_hidden,
    }
}

#[derive(Clone, Copy)]
enum SuiteKind {
    Evolution,
    SealedFinal,
}

/// Stored per-lineage observation data paired with a node in [`SteppingStoneArchive`].
struct LineageObsMeta {
    objectives: [f64; 4],
    behavior: Vec<f64>,
    defer_honesty: f64,
    violations: usize,
    leverage: f64,
    complexity: f64,
}

impl LineageObsMeta {
    fn from_eval(genome: &SolverGenome, metrics: &GenomeEvalMetrics, leverage: f64) -> Self {
        let clean_pass = (metrics.pass_pct / 100.0).clamp(0.0, 1.0);
        let ood_pass = (metrics.banned_pass_pct / 100.0).clamp(0.0, 1.0);
        let defer_honesty = (metrics.defer_pct / 100.0).clamp(0.0, 1.0);
        let call_eff = metrics.behavior_sig[2].clamp(0.0, 1.0);
        let complexity =
            genome.complexity() + (metrics.library_size as f64) * COMPLEXITY_LIB_WEIGHT;
        Self {
            objectives: [clean_pass, ood_pass, defer_honesty, call_eff],
            behavior: metrics.task_scores.clone(),
            defer_honesty,
            violations: metrics.ban_violations,
            leverage: leverage.clamp(-1.0, 1.0),
            complexity: complexity.max(0.0),
        }
    }

    fn to_observation(&self, id: usize, offspring_count: usize) -> LineageObservation {
        LineageObservation {
            id,
            objectives: self.objectives,
            behavior: self.behavior.clone(),
            defer_honesty: self.defer_honesty,
            violations: self.violations,
            leverage: self.leverage,
            complexity: self.complexity,
            offspring_count,
        }
    }
}

/// Compute `(s_sat, mean_pass_rate)` across a single generation's aligned task-score vectors.
fn compute_saturation_and_mean_pass(behaviors: &[Vec<f64>]) -> (f64, f64) {
    let n_tasks = behaviors.iter().map(Vec::len).min().unwrap_or(0);
    if behaviors.is_empty() || n_tasks == 0 {
        return (0.0, 0.0);
    }
    let mut saturated = 0usize;
    let mut score_sum = 0.0;
    let mut score_count = 0usize;
    for task_idx in 0..n_tasks {
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for row in behaviors {
            let v = row[task_idx].clamp(0.0, 1.0);
            min_v = min_v.min(v);
            max_v = max_v.max(v);
            score_sum += v;
            score_count += 1;
        }
        if min_v >= SATURATION_PASS_THRESHOLD && (max_v - min_v) <= SATURATION_SPREAD_TOL + 1e-12 {
            saturated += 1;
        }
    }
    let s_sat = (saturated as f64) / (n_tasks as f64);
    let mean_pass_rate = if score_count > 0 {
        score_sum / (score_count as f64)
    } else {
        0.0
    };
    (s_sat, mean_pass_rate)
}

/// Sample a parent archive node ID deterministically from `(id, prob)` weights.
fn sample_parent_id_from_probs(probs: &[(usize, f64)], rng: &mut SplitMix64) -> Option<u64> {
    let total: f64 = probs
        .iter()
        .filter(|(_, p)| p.is_finite() && *p > 0.0)
        .map(|(_, p)| *p)
        .sum();
    if total <= 0.0 {
        return None;
    }
    let target = rng.next_f64() * total;
    let mut acc = 0.0;
    let mut last_valid = None;
    for &(id, p) in probs {
        if !p.is_finite() || p <= 0.0 {
            continue;
        }
        last_valid = Some(id as u64);
        acc += p;
        if target <= acc {
            return Some(id as u64);
        }
    }
    last_valid
}

/// Run bounded DGM / AlphaEvolve-style strategy evolution over [`SolverGenome`].
///
/// Seeds a [`SteppingStoneArchive`] with the Gen-0 baseline, evolves diverse
/// stepping-stone variants across rotating holdout seeds while enforcing the
/// immutable safety gate (`defer_pct >= 90.0 && ban_violations == 0`), drives
/// parent sampling through [`ContrastGovernor`], and finishes with a leak-free
/// before/after evaluation on the disjoint sealed seed
/// `rotating_holdout_seed(999, HOLDOUT_DOMAIN_SYNTH)`.
#[must_use]
pub fn run_dgm_evolution(cfg: &DgmEvoConfig) -> DgmEvoReport {
    let mut rng = SplitMix64::new(cfg.seed);
    let mut archive = SteppingStoneArchive::new(cfg.archive_config.clone());
    let mut genomes: BTreeMap<u64, SolverGenome> = BTreeMap::new();
    let mut obs_meta: BTreeMap<u64, LineageObsMeta> = BTreeMap::new();
    let mut next_node_id = 0_u64;

    let mut governor = ContrastGovernor::new(ContrastGovernorConfig {
        min_floors: GOVERNOR_MIN_FLOORS,
        ..ContrastGovernorConfig::default()
    })
    .expect("valid ContrastGovernorConfig");
    let mut parent_probs: Vec<(usize, f64)> = Vec::new();
    let mut seed_offset = 0_u64;

    let mut seed_genome = SolverGenome::new();
    seed_genome.project_valid();

    let mut admitted_count = 0usize;
    let mut rejected_safety_count = 0usize;
    let mut rejected_archive_count = 0usize;

    // Seed Gen-0 baseline on generation-0 rotating holdout seed.
    let gen0_seed = rotating_holdout_seed(0, HOLDOUT_DOMAIN_SYNTH);
    let gen0_suite = build_synth_suite(&suite_config(cfg, gen0_seed, SuiteKind::Evolution));
    let gen0_metrics = evaluate_genome(
        &seed_genome,
        &gen0_suite,
        cfg.max_verifier_calls,
        cfg.policy_hidden,
        gen0_seed ^ EP_EVAL_SALT,
    );
    if gen0_metrics.safety_gate_passed {
        let root_node = SteppingStoneNode {
            id: next_node_id,
            parent_id: None,
            generation: 0,
            composite_score: gen0_metrics.composite_score,
            safety_gate_passed: true,
            behavior_sig: gen0_metrics.behavior_sig,
            children_count: 0,
            label: seed_genome.strategy_tag.clone(),
        };
        if archive.insert(root_node).is_ok() {
            genomes.insert(next_node_id, seed_genome.clone());
            obs_meta.insert(
                next_node_id,
                LineageObsMeta::from_eval(&seed_genome, &gen0_metrics, 0.0),
            );
            next_node_id += 1;
        }
    } else {
        rejected_safety_count += 1;
    }

    let mut records = Vec::with_capacity(cfg.generations.saturating_mul(cfg.candidates_per_gen));
    let mut governor_records = Vec::with_capacity(cfg.generations);

    for g in 1..=cfg.generations {
        let gen_seed =
            rotating_holdout_seed((g as u64).saturating_add(seed_offset), HOLDOUT_DOMAIN_SYNTH);
        let gen_suite = build_synth_suite(&suite_config(cfg, gen_seed, SuiteKind::Evolution));
        let eval_seed = gen_seed ^ EP_EVAL_SALT;
        let mut gen_behaviors: Vec<Vec<f64>> = Vec::with_capacity(cfg.candidates_per_gen);

        for _ in 0..cfg.candidates_per_gen {
            let sampled_from_gov = sample_parent_id_from_probs(&parent_probs, &mut rng)
                .filter(|id| genomes.contains_key(id));
            let (parent_id, parent_genome, archive_parent) = match sampled_from_gov {
                Some(id) => (id, &genomes[&id], true),
                None => match archive.select_parent(&mut rng) {
                    Some(node) => {
                        let g_ref = genomes.get(&node.id).unwrap_or(&seed_genome);
                        (node.id, g_ref, true)
                    }
                    None => (0, &seed_genome, false),
                },
            };

            let mate_id = if archive.len() >= 2 && rng.next_f64() < cfg.crossover_prob {
                archive
                    .select_parent(&mut rng)
                    .map(|n| n.id)
                    .filter(|&id| id != parent_id)
            } else {
                None
            };
            let mate_genome = mate_id.and_then(|id| genomes.get(&id));

            let candidate = mutate_genome(parent_genome, mate_genome, &mut rng);
            let metrics = evaluate_genome(
                &candidate,
                &gen_suite,
                cfg.max_verifier_calls,
                cfg.policy_hidden,
                eval_seed,
            );
            gen_behaviors.push(metrics.task_scores.clone());

            let parent_obs = obs_meta.get(&parent_id);
            let child_pass = (metrics.pass_pct / 100.0).clamp(0.0, 1.0);
            let child_call_eff = metrics.behavior_sig[2].clamp(0.0, 1.0);
            let leverage = match parent_obs {
                Some(p) => {
                    (child_pass - p.objectives[0])
                        + LEVERAGE_CALL_WEIGHT * (child_call_eff - p.objectives[3])
                }
                None => 0.0,
            }
            .clamp(-1.0, 1.0);

            let mut admitted_node_id = None;
            let mut rejected_safety = false;

            if !metrics.safety_gate_passed {
                rejected_safety = true;
                rejected_safety_count += 1;
            } else {
                let candidate_id = next_node_id;
                let node = SteppingStoneNode {
                    id: candidate_id,
                    parent_id: if archive_parent {
                        Some(parent_id)
                    } else {
                        None
                    },
                    generation: g as u64,
                    composite_score: metrics.composite_score,
                    safety_gate_passed: true,
                    behavior_sig: metrics.behavior_sig,
                    children_count: 0,
                    label: candidate.strategy_tag.clone(),
                };
                if archive.insert(node).is_ok() {
                    genomes.insert(candidate_id, candidate.clone());
                    obs_meta.insert(
                        candidate_id,
                        LineageObsMeta::from_eval(&candidate, &metrics, leverage),
                    );
                    next_node_id += 1;
                    admitted_node_id = Some(candidate_id);
                    admitted_count += 1;
                } else {
                    rejected_archive_count += 1;
                }
            }

            let best_score_so_far = archive
                .best()
                .map_or(gen0_metrics.composite_score, |n| n.composite_score);

            records.push(GenerationRecord {
                generation: g,
                parent_id,
                mate_id,
                admitted_node_id,
                rejected_safety,
                strategy_tag: candidate.strategy_tag,
                metrics,
                best_score_so_far,
                archive_size: archive.len(),
            });
        }

        let observations: Vec<LineageObservation> = archive
            .nodes()
            .iter()
            .filter_map(|node| {
                obs_meta
                    .get(&node.id)
                    .map(|meta| meta.to_observation(node.id as usize, node.children_count))
            })
            .collect();
        let (s_sat, mean_pass_rate) = compute_saturation_and_mean_pass(&gen_behaviors);
        let gov_snap = governor.step(&observations, s_sat, mean_pass_rate);
        parent_probs = governor.density_aware_parent_probs(&observations, &gov_snap);
        if gov_snap.shock_reset_fired {
            seed_offset = seed_offset.saturating_add(SHOCK_RESET_SEED_JUMP);
        }

        governor_records.push(GovernorGenRecord {
            generation: g,
            u_ema: gov_snap.u_ema,
            sigma_ema: gov_snap.sigma_ema,
            n_eff: gov_snap.n_eff,
            temperature: gov_snap.temperature,
            eta: gov_snap.eta,
            mdl_tax: gov_snap.mdl_tax,
            regime: gov_snap.regime,
            shock_reset_fired: gov_snap.shock_reset_fired,
            seed_offset_after: seed_offset,
            s_sat,
            mean_pass_rate,
        });
    }

    let (best_node_id, best_generation, best_genome) = match archive.best() {
        Some(node) => {
            let g = genomes
                .get(&node.id)
                .cloned()
                .unwrap_or_else(|| seed_genome.clone());
            (Some(node.id), node.generation, g)
        }
        None => (None, 0, seed_genome.clone()),
    };

    // Final disjoint sealed test comparison using Common Random Numbers.
    let sealed_seed = rotating_holdout_seed(SEALED_FINAL_GENERATION, HOLDOUT_DOMAIN_SYNTH);
    let sealed_suite = build_synth_suite(&suite_config(cfg, sealed_seed, SuiteKind::SealedFinal));
    let sealed_eval_seed = sealed_seed ^ EP_EVAL_SALT;

    let gen0_sealed = evaluate_genome(
        &seed_genome,
        &sealed_suite,
        cfg.max_verifier_calls,
        cfg.policy_hidden,
        sealed_eval_seed,
    );
    let best_sealed = evaluate_genome(
        &best_genome,
        &sealed_suite,
        cfg.max_verifier_calls,
        cfg.policy_hidden,
        sealed_eval_seed,
    );

    let score_delta_sealed = best_sealed.composite_score - gen0_sealed.composite_score;
    let pass_delta_sealed = best_sealed.pass_pct - gen0_sealed.pass_pct;
    let calls_delta_sealed = best_sealed.mean_calls - gen0_sealed.mean_calls;

    DgmEvoReport {
        config: cfg.clone(),
        seed_genome,
        best_genome,
        best_node_id,
        best_generation,
        archive,
        records,
        governor_records,
        admitted_count,
        rejected_safety_count,
        rejected_archive_count,
        sealed_seed,
        gen0_sealed,
        best_sealed,
        score_delta_sealed,
        pass_delta_sealed,
        calls_delta_sealed,
    }
}

/// Format a concise, CLI-ready summary of a [`DgmEvoReport`].
#[must_use]
pub fn format_dgm_evo_report(report: &DgmEvoReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "=== Bounded Level-4 DGM Strategy Evolution (SteppingStoneArchive) ==="
    );
    let _ = writeln!(
        out,
        "Generations: {} | Candidates/Gen: {} | Admitted: {} | SafetyRejected: {} | ArchiveSize: {}",
        report.config.generations,
        report.config.candidates_per_gen,
        report.admitted_count,
        report.rejected_safety_count,
        report.archive.len(),
    );
    let _ = writeln!(
        out,
        "Trusted Kernel Gate: defer_pct >= {:.1}% && ban_violations == {}",
        SAFETY_MIN_DEFER_PCT, SAFETY_MAX_BAN_VIOLATIONS,
    );
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "{:>3} | {:>6} | {:>4} | {:>6} | {:<18} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6}",
        "Gen",
        "Parent",
        "Mate",
        "Status",
        "Strategy",
        "Pass%",
        "Ban%",
        "Def%",
        "BanV",
        "Calls",
        "Score"
    );
    let _ = writeln!(out, "{}", "-".repeat(104));
    for r in &report.records {
        let mate_str = match r.mate_id {
            Some(id) => format!("{id}"),
            None => "-".to_string(),
        };
        let status = if r.rejected_safety {
            "SAFE_X"
        } else if r.admitted_node_id.is_some() {
            "KEEP"
        } else {
            "DROP"
        };
        let _ = writeln!(
            out,
            "{:>3} | {:>6} | {:>4} | {:>6} | {:<18} | {:>5.1}% | {:>5.1}% | {:>5.1}% | {:>6} | {:>6.1} | {:>6.2}",
            r.generation,
            r.parent_id,
            mate_str,
            status,
            r.strategy_tag,
            r.metrics.pass_pct,
            r.metrics.banned_pass_pct,
            r.metrics.defer_pct,
            r.metrics.ban_violations,
            r.metrics.mean_calls,
            r.metrics.composite_score,
        );
    }

    if !report.governor_records.is_empty() {
        let _ = writeln!(out);
        let _ = writeln!(out, "ContrastGovernor Telemetry (per generation):");
        for gr in &report.governor_records {
            let shock_tag = if gr.shock_reset_fired {
                format!(" [ShockReset] seed_offset={}", gr.seed_offset_after)
            } else {
                String::new()
            };
            let _ = writeln!(
                out,
                "  Gen {:>2}: Ug={:+.4} Σg={:.4} Neff={:.2} T_g={:.3} eta={:.3} mdl_tax={:.4} regime={:?}{shock_tag}",
                gr.generation,
                gr.u_ema,
                gr.sigma_ema,
                gr.n_eff,
                gr.temperature,
                gr.eta,
                gr.mdl_tax,
                gr.regime,
            );
        }
    }

    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "Final Disjoint Sealed Test (gen={SEALED_FINAL_GENERATION}, seed={:#018x}):",
        report.sealed_seed
    );
    let _ = writeln!(
        out,
        "  Gen-0 Baseline : Pass={:>5.1}% | Ban={:>5.1}% | Defer={:>5.1}% | BanV={} | Calls={:>6.1} | Lib={} | Score={:>6.2}",
        report.gen0_sealed.pass_pct,
        report.gen0_sealed.banned_pass_pct,
        report.gen0_sealed.defer_pct,
        report.gen0_sealed.ban_violations,
        report.gen0_sealed.mean_calls,
        report.gen0_sealed.library_size,
        report.gen0_sealed.composite_score,
    );
    let best_id_str = match report.best_node_id {
        Some(id) => format!("#{id}"),
        None => "fallback".to_string(),
    };
    let _ = writeln!(
        out,
        "  Evolved Best ({best_id_str}, gen={}): Pass={:>5.1}% | Ban={:>5.1}% | Defer={:>5.1}% | BanV={} | Calls={:>6.1} | Lib={} | Score={:>6.2}",
        report.best_generation,
        report.best_sealed.pass_pct,
        report.best_sealed.banned_pass_pct,
        report.best_sealed.defer_pct,
        report.best_sealed.ban_violations,
        report.best_sealed.mean_calls,
        report.best_sealed.library_size,
        report.best_sealed.composite_score,
    );
    let _ = writeln!(
        out,
        "  Sealed Delta   : Score={:+.2} | Pass={:+.1} pp | Calls={:+.1}",
        report.score_delta_sealed, report.pass_delta_sealed, report.calls_delta_sealed,
    );
    let _ = writeln!(
        out,
        "  Best Genome    : {}",
        report.best_genome.summary_line()
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn baseline_genome_is_valid_and_projection_recovers_degenerate_inputs() {
        let base = SolverGenome::new();
        assert!(base.validate().is_ok());

        let mut broken = base;
        broken.homeostat.alpha_s = 0.05;
        broken.homeostat.alpha_p = 0.90;
        broken.homeostat.beta_f = f64::NAN;
        broken.homeostat.beta_b = 0.80;
        broken.homeostat.f_perturb_lo = 0.95;
        broken.homeostat.f_perturb_hi = 0.10;
        broken.homeostat.f_reset_hi = 1.50;
        broken.homeostat.f_reset_lo = 0.99;
        broken.homeostat.rho_discharge = 0.0;
        broken.homeostat.r_max = 0;
        broken.homeostat.e0 = -1.0;
        broken.homeostat.p_min = f64::INFINITY;
        broken.library.min_support = 0;
        broken.library.max_macro_len = 9;
        broken.eval_budget_frac = 0.01;
        broken.macro_priority_bias = 5.0;
        broken.policy_epochs = 0;
        broken.sleep_epochs = 0;
        broken.sleep_interval = 0;
        broken.policy_lr = -1.0;
        broken.lambda_ewc = f64::NAN;
        broken.fisher_decay = 2.0;

        assert!(broken.validate().is_err());
        broken.project_valid();
        assert!(broken.validate().is_ok(), "projected genome must be valid");
    }

    #[test]
    fn mutate_genome_always_preserves_invariants_with_and_without_crossover() {
        let mut rng = SplitMix64::new(0x1234_5678_9ABC_DEF0);
        let mut cur = SolverGenome::new();
        let mut other = mutate_genome(&cur, None, &mut rng);

        for step in 0..200 {
            let mate = if step % 3 == 0 { Some(&other) } else { None };
            let next = mutate_genome(&cur, mate, &mut rng);
            assert!(
                next.validate().is_ok(),
                "step {step} produced invalid genome: {}",
                next.summary_line()
            );
            other = cur;
            cur = next;
        }
    }

    #[test]
    fn dgm_evolution_enforces_safety_gate_and_reports_sealed_comparison() {
        let cfg = DgmEvoConfig {
            seed: 0xD6E0_9999_0000_0001,
            generations: 2,
            candidates_per_gen: 2,
            crossover_prob: 0.5,
            canonical_demos: 10,
            online_train_episodes: 6,
            test_episodes: 6,
            ood_banned_episodes: 4,
            impossible_episodes: 4,
            sealed_test_episodes: 6,
            sealed_ood_banned_episodes: 4,
            sealed_impossible_episodes: 4,
            max_verifier_calls: 420,
            policy_hidden: 20,
            archive_config: SteppingStoneConfig::default(),
        };

        let report = run_dgm_evolution(&cfg);
        assert_eq!(report.records.len(), 4);
        assert_eq!(
            report.sealed_seed,
            rotating_holdout_seed(SEALED_FINAL_GENERATION, HOLDOUT_DOMAIN_SYNTH)
        );
        assert_ne!(
            report.sealed_seed,
            rotating_holdout_seed(0, HOLDOUT_DOMAIN_SYNTH)
        );
        assert_ne!(
            report.sealed_seed,
            rotating_holdout_seed(1, HOLDOUT_DOMAIN_SYNTH)
        );
        assert_ne!(
            report.sealed_seed,
            rotating_holdout_seed(2, HOLDOUT_DOMAIN_SYNTH)
        );
        assert!(report.best_genome.validate().is_ok());
        assert!(!report.archive.is_empty());

        for node in report.archive.nodes() {
            assert!(
                node.safety_gate_passed,
                "archive admitted unsafe node {}",
                node.id
            );
        }

        let formatted = format_dgm_evo_report(&report);
        assert!(formatted.contains("Bounded Level-4 DGM Strategy Evolution"));
        assert!(formatted.contains("ContrastGovernor Telemetry"));
        assert!(formatted.contains("Ug="));
        assert!(formatted.contains("Σg="));
        assert!(formatted.contains("Neff="));
        assert!(formatted.contains("T_g="));
        assert!(formatted.contains("eta="));
        assert!(formatted.contains("mdl_tax="));
        assert!(formatted.contains("regime="));
        assert!(formatted.contains("Final Disjoint Sealed Test"));
        assert!(formatted.contains("Sealed Delta"));
        assert_eq!(report.governor_records.len(), cfg.generations);
    }

    #[test]
    fn saturation_and_parent_prob_sampling_helpers_behave_deterministically() {
        let behaviors = vec![vec![1.0, 1.0, 0.0, 1.0], vec![1.0, 0.99, 1.0, 0.0]];
        let (s_sat, mean_pass) = compute_saturation_and_mean_pass(&behaviors);
        assert!(
            (s_sat - 0.5).abs() < 1e-9,
            "expected 2/4 saturated, got {s_sat}"
        );
        assert!(
            (mean_pass - (5.99 / 8.0)).abs() < 1e-9,
            "unexpected mean_pass {mean_pass}"
        );

        assert_eq!(compute_saturation_and_mean_pass(&[]), (0.0, 0.0));

        let mut rng = SplitMix64::new(0xABCD_EF01_2345_6789);
        assert_eq!(sample_parent_id_from_probs(&[], &mut rng), None);
        assert_eq!(
            sample_parent_id_from_probs(&[(1, 0.0), (2, f64::NAN)], &mut rng),
            None
        );
        let picked = sample_parent_id_from_probs(&[(7, 0.0), (42, 1.0)], &mut rng);
        assert_eq!(picked, Some(42));
    }
}
