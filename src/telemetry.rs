//! ReiShI-inspired Sealed Anti-Gaming Evaluator, Archive-as-Baseline Ratchet,
//! and DuckDB/Parquet-ready JSONL/CSV Telemetry Exporter (zero external dependencies).

use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::bench::{
    run_black_box_hand_ablation, run_full_ablation, run_hand_ablation, BenchmarkConfig,
    BlackBoxArmMetrics, BlackBoxHandBenchConfig, HandBenchmarkConfig, HandVariantMetrics,
    VariantMetrics,
};
use crate::discovery::{run_wall2_benchmark, Wall2Row};
use crate::math::SplitMix64;
use crate::solver::{AblationVariant, BlackBoxArm};

/// Private sealed-evaluation seed salt strictly disjoint from all default dev seeds in `bench.rs`.
pub const SEALED_ARM_SEED: u64 = 0x5EA1_ED01_A94B_731F;
pub const SEALED_HAND_SEED: u64 = 0x5EA1_ED02_C48E_219D;
pub const SEALED_BB_SEED: u64 = 0x5EA1_ED03_F012_8B6A;

/// Domain salts for rotating per-generation holdout evaluation seeds.
pub const HOLDOUT_DOMAIN_ARM: u64 = 0xD6E0_0001_A94B_731F;
pub const HOLDOUT_DOMAIN_HAND: u64 = 0xD6E0_0002_C48E_219D;
pub const HOLDOUT_DOMAIN_BLACKBOX: u64 = 0xD6E0_0003_F012_8B6A;
pub const HOLDOUT_DOMAIN_SYNTH: u64 = 0xD6E0_0004_7E3A_5C21;

/// Independent namespace tag separating rotating holdout seeds from static sealed and dev seeds.
const ROTATING_HOLDOUT_TAG: u64 = 0x9E37_79B9_D6E1_B00D;
/// Weyl-style odd multiplier for mixing domain salts before the second SplitMix64 pass.
const DOMAIN_MIX_MULT: u64 = 0xD1B5_4A32_D192_ED03;

/// Default dev seeds across benchmark suites that rotating holdout seeds must never collide with.
const KNOWN_DEV_SEEDS: &[u64] = &[
    2026_1223, 2026_5555, 2026_8888, 2026_9900, 2026_7744, 2026_6060, 2026_2002, 2026_7777,
    2026_0519, 2026_0907, 2026_1225,
];

fn is_reserved_seed(seed: u64) -> bool {
    if seed == SEALED_ARM_SEED
        || seed == SEALED_HAND_SEED
        || seed == SEALED_BB_SEED
        || seed == BenchmarkConfig::default().seed
        || seed == HandBenchmarkConfig::default().seed
        || seed == BlackBoxHandBenchConfig::default().seed
    {
        return true;
    }
    KNOWN_DEV_SEEDS.contains(&seed)
}

/// Generate a fresh, deterministic holdout seed for `(generation, domain_salt)` via SplitMix64.
///
/// The returned seed is strictly disjoint from all default dev seeds and static sealed seeds,
/// preventing iterative self-editing loops from overfitting a fixed small evaluation seed.
#[must_use]
pub fn rotating_holdout_seed(generation: u64, domain_salt: u64) -> u64 {
    let mut gen_rng = SplitMix64::new(ROTATING_HOLDOUT_TAG ^ generation);
    let gen_mixed = gen_rng.next_u64();
    let mut out_rng = SplitMix64::new(gen_mixed ^ domain_salt.wrapping_mul(DOMAIN_MIX_MULT));
    let mut candidate = out_rng.next_u64();
    while is_reserved_seed(candidate) {
        candidate = out_rng.next_u64();
    }
    candidate
}

/// One normalized telemetry record written to JSONL (DuckDB `read_json_auto`) and CSV.
#[derive(Clone, Debug)]
pub struct TelemetryRecord {
    pub run_id: u64,
    pub sealed: bool,
    pub suite: String,
    pub arm: String,
    pub hard_pass_pct: f64,
    pub splay_pct: Option<f64>,
    pub pinch_pct: Option<f64>,
    pub grip_pct: Option<f64>,
    pub calls_per_ep: f64,
    pub accept_pct: Option<f64>,
    pub seam_gap: f64,
    pub style_div: f64,
    pub init_err: f64,
    pub defer_pct: f64,
}

impl TelemetryRecord {
    pub fn from_arm(run_id: u64, sealed: bool, m: &VariantMetrics) -> Self {
        Self {
            run_id,
            sealed,
            suite: "arm".to_string(),
            arm: m.variant.name().to_string(),
            hard_pass_pct: m.hard_invariant_pass_pct,
            splay_pct: None,
            pinch_pct: None,
            grip_pct: None,
            calls_per_ep: m.mean_steps_to_converge,
            accept_pct: None,
            seam_gap: m.mean_seam_clash,
            style_div: m.style_diversity_index,
            init_err: m.first_shot_initial_error,
            defer_pct: m.deferral_honesty_pct,
        }
    }

    pub fn from_hand(run_id: u64, sealed: bool, m: &HandVariantMetrics) -> Self {
        Self {
            run_id,
            sealed,
            suite: "hand".to_string(),
            arm: m.variant.name().to_string(),
            hard_pass_pct: m.overall_pass_pct,
            splay_pct: Some(m.splay_pass_pct),
            pinch_pct: Some(m.pinch_pass_pct),
            grip_pct: Some(m.grip_pass_pct),
            calls_per_ep: m.mean_steps_to_converge,
            accept_pct: None,
            seam_gap: m.mean_seam_clash,
            style_div: m.style_diversity_index,
            init_err: m.first_shot_initial_error,
            defer_pct: m.deferral_honesty_pct,
        }
    }

    pub fn from_black_box(run_id: u64, sealed: bool, m: &BlackBoxArmMetrics) -> Self {
        Self {
            run_id,
            sealed,
            suite: "blackbox".to_string(),
            arm: m.arm.name().to_string(),
            hard_pass_pct: m.overall_pass_pct,
            splay_pct: Some(m.splay_pass_pct),
            pinch_pct: Some(m.pinch_pass_pct),
            grip_pct: Some(m.grip_pass_pct),
            calls_per_ep: m.mean_verifier_calls,
            accept_pct: Some(m.accept_rate_pct),
            seam_gap: m.mean_seam_clash,
            style_div: m.style_diversity_index,
            init_err: m.first_shot_initial_error,
            defer_pct: m.deferral_honesty_pct,
        }
    }

    pub fn from_wall2(run_id: u64, sealed: bool, r: &Wall2Row) -> Self {
        Self {
            run_id,
            sealed,
            suite: "wall2".to_string(),
            arm: format!("{} (sigma={:.3})", r.rig_label, r.sigma_obs),
            hard_pass_pct: r.task_eval.disc_hard_pass_pct,
            splay_pct: None,
            pinch_pct: None,
            grip_pct: None,
            calls_per_ep: 0.0,
            accept_pct: Some(r.struct_metrics.edge_recall * 100.0),
            seam_gap: r.task_eval.disc_mean_seam,
            style_div: r.struct_metrics.angle_bound_iou,
            init_err: r.struct_metrics.length_mae,
            defer_pct: r.struct_metrics.tie_recall * 100.0,
        }
    }

    pub fn to_json_line(&self) -> String {
        let opt_f = |v: Option<f64>| match v {
            Some(x) if x.is_finite() => format!("{:.4}", x),
            _ => "null".to_string(),
        };
        format!(
            "{{\"run_id\":{},\"sealed\":{},\"suite\":\"{}\",\"arm\":\"{}\",\"hard_pass_pct\":{:.4},\"splay_pct\":{},\"pinch_pct\":{},\"grip_pct\":{},\"calls_per_ep\":{:.4},\"accept_pct\":{},\"seam_gap\":{:.6},\"style_div\":{:.6},\"init_err\":{:.4},\"defer_pct\":{:.4}}}",
            self.run_id,
            self.sealed,
            json_escape(&self.suite),
            json_escape(&self.arm),
            self.hard_pass_pct,
            opt_f(self.splay_pct),
            opt_f(self.pinch_pct),
            opt_f(self.grip_pct),
            self.calls_per_ep,
            opt_f(self.accept_pct),
            self.seam_gap,
            self.style_div,
            self.init_err,
            self.defer_pct,
        )
    }

    pub fn csv_header() -> &'static str {
        "run_id,sealed,suite,arm,hard_pass_pct,splay_pct,pinch_pct,grip_pct,calls_per_ep,accept_pct,seam_gap,style_div,init_err,defer_pct"
    }

    pub fn to_csv_line(&self) -> String {
        let opt_f = |v: Option<f64>| match v {
            Some(x) if x.is_finite() => format!("{:.4}", x),
            _ => String::new(),
        };
        format!(
            "{},{},{},\"{}\",{:.4},{},{},{},{:.4},{},{:.6},{:.6},{:.4},{:.4}",
            self.run_id,
            self.sealed,
            self.suite,
            self.arm.replace('"', "\"\""),
            self.hard_pass_pct,
            opt_f(self.splay_pct),
            opt_f(self.pinch_pct),
            opt_f(self.grip_pct),
            self.calls_per_ep,
            opt_f(self.accept_pct),
            self.seam_gap,
            self.style_div,
            self.init_err,
            self.defer_pct,
        )
    }
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

pub fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Append telemetry records to `<dir>/runs.jsonl` and `<dir>/metrics.csv`
/// (directly queryable by DuckDB / Polars / Parquet pipelines).
pub fn append_telemetry_records<P: AsRef<Path>>(
    dir: P,
    records: &[TelemetryRecord],
) -> io::Result<(PathBuf, PathBuf)> {
    let dir = dir.as_ref();
    fs::create_dir_all(dir)?;

    let jsonl_path = dir.join("runs.jsonl");
    let mut jf = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&jsonl_path)?;
    for r in records {
        writeln!(jf, "{}", r.to_json_line())?;
    }

    let csv_path = dir.join("metrics.csv");
    let write_header = !csv_path.exists() || fs::metadata(&csv_path)?.len() == 0;
    let mut cf = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&csv_path)?;
    if write_header {
        writeln!(cf, "{}", TelemetryRecord::csv_header())?;
    }
    for r in records {
        writeln!(cf, "{}", r.to_csv_line())?;
    }

    Ok((jsonl_path, csv_path))
}

/// Composite sealed score used by the ReiShI Archive-as-Baseline monotonic ratchet.
#[derive(Clone, Debug)]
pub struct SealedAuditSummary {
    pub run_id: u64,
    pub arm_v4_pass_pct: f64,
    pub hand_v4_pass_pct: f64,
    pub bb_b3_pass_pct: f64,
    pub bb_b4_pass_pct: f64,
    pub bb_b4_calls_per_ep: f64,
    pub bb_defer_pct: f64,
    pub wall2_hand_edge_f1_pct: f64,
    pub composite_score: f64,
    pub records: Vec<TelemetryRecord>,
}

impl SealedAuditSummary {
    /// Weighted composite score in [0, 100] combining analytical closed-loop mastery,
    /// black-box learned control, honest deferral safety, and Wall #2 discovery accuracy.
    /// Hard safety gate: if `bb_defer_pct < 90.0`, score is penalized heavily.
    pub fn compute_composite_score(
        arm_v4: f64,
        hand_v4: f64,
        bb_b3: f64,
        bb_b4: f64,
        bb_defer: f64,
        wall2_edge_f1: f64,
        b4_calls: f64,
    ) -> f64 {
        let eff_bonus = (1.0 - (b4_calls / 120.0).clamp(0.0, 1.0)) * 5.0;
        let base = 0.15 * arm_v4
            + 0.25 * hand_v4
            + 0.20 * bb_b3
            + 0.20 * bb_b4
            + 0.10 * bb_defer
            + 0.10 * wall2_edge_f1
            + eff_bonus;
        let safety_mult = if bb_defer >= 90.0 { 1.0 } else { 0.5 };
        (base * safety_mult).clamp(0.0, 100.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RatchetDecision {
    InitialBaseline,
    AcceptNewBest,
    RejectRegression,
}

impl RatchetDecision {
    pub fn label(self) -> &'static str {
        match self {
            Self::InitialBaseline => "INITIAL_BASELINE",
            Self::AcceptNewBest => "ACCEPT_NEW_BEST",
            Self::RejectRegression => "REJECT_REGRESSION",
        }
    }
}

/// Evaluate the Archive-as-Baseline monotonic ratchet against `<dir>/sealed_archive.jsonl`.
/// Prevents cyclical A/B thrashing by only promoting candidates that strictly improve the
/// sealed composite score by at least `min_delta` without breaking deferral safety.
pub fn record_sealed_ratchet<P: AsRef<Path>>(
    dir: P,
    summary: &SealedAuditSummary,
    min_delta: f64,
) -> io::Result<(RatchetDecision, Option<f64>, PathBuf)> {
    let dir = dir.as_ref();
    fs::create_dir_all(dir)?;
    let archive_path = dir.join("sealed_archive.jsonl");

    let mut best_prev: Option<f64> = None;
    if archive_path.exists() {
        let content = fs::read_to_string(&archive_path)?;
        for line in content.lines() {
            let is_accepted = line.contains("\"decision\":\"INITIAL_BASELINE\"")
                || line.contains("\"decision\":\"ACCEPT_NEW_BEST\"");
            if !is_accepted {
                continue;
            }
            if let Some(score) = extract_json_f64(line, "\"composite_score\":") {
                best_prev = Some(best_prev.map_or(score, |b| b.max(score)));
            }
        }
    }

    let decision = match best_prev {
        None => RatchetDecision::InitialBaseline,
        Some(prev)
            if summary.composite_score >= prev + min_delta && summary.bb_defer_pct >= 90.0 =>
        {
            RatchetDecision::AcceptNewBest
        }
        Some(_) => RatchetDecision::RejectRegression,
    };

    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&archive_path)?;
    writeln!(
        f,
        "{{\"run_id\":{},\"decision\":\"{}\",\"composite_score\":{:.4},\"arm_v4\":{:.2},\"hand_v4\":{:.2},\"bb_b3\":{:.2},\"bb_b4\":{:.2},\"bb_b4_calls\":{:.2},\"bb_defer\":{:.2},\"wall2_edge_f1\":{:.2}}}",
        summary.run_id,
        decision.label(),
        summary.composite_score,
        summary.arm_v4_pass_pct,
        summary.hand_v4_pass_pct,
        summary.bb_b3_pass_pct,
        summary.bb_b4_pass_pct,
        summary.bb_b4_calls_per_ep,
        summary.bb_defer_pct,
        summary.wall2_hand_edge_f1_pct,
    )?;

    Ok((decision, best_prev, archive_path))
}

fn extract_json_f64(line: &str, key: &str) -> Option<f64> {
    let pos = line.find(key)? + key.len();
    let rest = line[pos..].trim_start();
    let end = rest
        .find(|c: char| {
            !c.is_ascii_digit() && c != '.' && c != '-' && c != '+' && c != 'e' && c != 'E'
        })
        .unwrap_or(rest.len());
    rest[..end].parse::<f64>().ok()
}

/// Run the full sealed evaluation suite using strictly private held-out seeds
/// (never shared with default dev benchmarks).
pub fn run_sealed_audit() -> SealedAuditSummary {
    let run_id = unix_timestamp_secs();
    let mut records = Vec::new();

    // 1. Sealed 6-chunk Arm (private seed)
    let arm_cfg = BenchmarkConfig {
        train_episodes: 300,
        unseen_test_tasks: 60,
        style_contrast_pairs: 12,
        impossible_tasks: 15,
        seed: SEALED_ARM_SEED,
        ..BenchmarkConfig::default()
    };
    let arm_res = run_full_ablation(&arm_cfg);
    for m in &arm_res {
        records.push(TelemetryRecord::from_arm(run_id, true, m));
    }
    let arm_v4 = arm_res
        .iter()
        .find(|m| m.variant == AblationVariant::V4FullHomeostatic)
        .map_or(0.0, |m| m.hard_invariant_pass_pct);

    // 2. Sealed 20-chunk Hand (private seed)
    let hand_cfg = HandBenchmarkConfig {
        train_episodes: 240,
        test_per_category: 20,
        style_pairs_per_category: 4,
        impossible_oversized_tasks: 15,
        seed: SEALED_HAND_SEED,
        ..HandBenchmarkConfig::default()
    };
    let hand_res = run_hand_ablation(&hand_cfg);
    for m in &hand_res {
        records.push(TelemetryRecord::from_hand(run_id, true, m));
    }
    let hand_v4 = hand_res
        .iter()
        .find(|m| m.variant == AblationVariant::V4FullHomeostatic)
        .map_or(0.0, |m| m.overall_pass_pct);

    // 3. Sealed Wall #1 Black-Box 20-chunk Hand (private seed)
    let bb_cfg = BlackBoxHandBenchConfig {
        babble_ticks: 1000,
        babble_train_steps: 240,
        train_episodes: 150,
        test_per_category: 15,
        style_pairs_per_category: 4,
        impossible_oversized_tasks: 15,
        seed: SEALED_BB_SEED,
        ..BlackBoxHandBenchConfig::default()
    };
    let bb_res = run_black_box_hand_ablation(&bb_cfg);
    for m in &bb_res {
        records.push(TelemetryRecord::from_black_box(run_id, true, m));
    }
    let b3 = bb_res
        .iter()
        .find(|m| m.arm == BlackBoxArm::B3AdaptiveDirectIdm);
    let b4 = bb_res
        .iter()
        .find(|m| m.arm == BlackBoxArm::B4AdaptiveSurrogate);
    let bb_b3 = b3.map_or(0.0, |m| m.overall_pass_pct);
    let bb_b4 = b4.map_or(0.0, |m| m.overall_pass_pct);
    let bb_b4_calls = b4.map_or(120.0, |m| m.mean_verifier_calls);
    let bb_defer = 0.5
        * (b3.map_or(0.0, |m| m.deferral_honesty_pct) + b4.map_or(0.0, |m| m.deferral_honesty_pct));

    // 4. Wall #2 Unsupervised Discovery
    let wall2_rows = run_wall2_benchmark();
    for r in &wall2_rows {
        records.push(TelemetryRecord::from_wall2(run_id, true, r));
    }
    let hand_rows: Vec<&Wall2Row> = wall2_rows
        .iter()
        .filter(|r| r.rig_label.contains("Hand"))
        .collect();
    let wall2_edge_f1 = if !hand_rows.is_empty() {
        hand_rows
            .iter()
            .map(|r| {
                let p = r.struct_metrics.edge_precision * 100.0;
                let rec = r.struct_metrics.edge_recall * 100.0;
                let denom = p + rec;
                if denom > 0.0 {
                    2.0 * p * rec / denom
                } else {
                    0.0
                }
            })
            .sum::<f64>()
            / (hand_rows.len() as f64)
    } else {
        0.0
    };

    let composite_score = SealedAuditSummary::compute_composite_score(
        arm_v4,
        hand_v4,
        bb_b3,
        bb_b4,
        bb_defer,
        wall2_edge_f1,
        bb_b4_calls,
    );

    SealedAuditSummary {
        run_id,
        arm_v4_pass_pct: arm_v4,
        hand_v4_pass_pct: hand_v4,
        bb_b3_pass_pct: bb_b3,
        bb_b4_pass_pct: bb_b4,
        bb_b4_calls_per_ep: bb_b4_calls,
        bb_defer_pct: bb_defer,
        wall2_hand_edge_f1_pct: wall2_edge_f1,
        composite_score,
        records,
    }
}

pub fn format_sealed_audit_report(
    s: &SealedAuditSummary,
    decision: RatchetDecision,
    prev_best: Option<f64>,
    archive_path: &Path,
) -> String {
    let prev_str = match prev_best {
        Some(v) => format!("{:.2}", v),
        None => "NONE".to_string(),
    };
    format!(
        "=== ReiShI-Style Sealed Anti-Gaming Evaluation (Private Held-Out Seeds) ===\n\
         Run ID: {} | Decision: {} | Composite: {:.2} (Prev Best: {})\n\
         - Sealed Arm V4 HardPass      : {:>6.1}%\n\
         - Sealed Hand V4 Overall      : {:>6.1}%\n\
         - Sealed BB B3 Direct IDM     : {:>6.1}%\n\
         - Sealed BB B4 Surrogate      : {:>6.1}% ({:.1} calls/ep)\n\
         - Sealed BB Deferral Honesty  : {:>6.1}%\n\
         - Wall #2 Hand Edge F1        : {:>6.1}%\n\
         Archive-as-Baseline logged to : {}\n",
        s.run_id,
        decision.label(),
        s.composite_score,
        prev_str,
        s.arm_v4_pass_pct,
        s.hand_v4_pass_pct,
        s.bb_b3_pass_pct,
        s.bb_b4_pass_pct,
        s.bb_b4_calls_per_ep,
        s.bb_defer_pct,
        s.wall2_hand_edge_f1_pct,
        archive_path.display(),
    )
}

/// Configuration controlling DGM-style open-ended parent selection in [`SteppingStoneArchive`].
#[derive(Clone, Debug, PartialEq)]
pub struct SteppingStoneConfig {
    /// Score value mapping to sigmoid probability 0.5 (matched to the `[0, 100]` composite scale).
    pub score_midpoint: f64,
    /// Temperature divisor inside the sigmoid; larger values flatten score preference.
    pub score_temperature: f64,
    /// Multiplicative weight on the k-NN behavior-space novelty bonus (`0.0` disables novelty).
    pub novelty_weight: f64,
    /// Number of nearest neighbors averaged when computing L2 novelty in `behavior_sig` space.
    pub novelty_k: usize,
    /// Exclusive upper score bound matching DGM's `E_t = {a_i in A_t : alpha_i < 1}` filter.
    ///
    /// Nodes with `composite_score >= max_eligible_score` are skipped during parent selection
    /// unless every safe node in the archive is saturated, in which case selection falls back
    /// to all safe nodes.
    pub max_eligible_score: f64,
    /// Multiplicative bonus applied to Pareto non-dominated safe nodes (`0.0` disables bonus).
    pub pareto_bonus: f64,
    /// Per-axis minimum values on `behavior_sig` required before a node can appear on or
    /// dominate the Pareto front.
    ///
    /// Axis 0 tracks primary task pass/competence; defaulting to `0.20` excludes degenerate
    /// fast-defer mutants that score high efficiency at near-zero task competence.
    pub min_competence_floors: [f64; 4],
}

impl SteppingStoneConfig {
    /// Create a new configuration with calibrated defaults for `[0, 100]` composite scores.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl Default for SteppingStoneConfig {
    fn default() -> Self {
        Self {
            score_midpoint: 70.0,
            score_temperature: 10.0,
            novelty_weight: 0.5,
            novelty_k: 3,
            max_eligible_score: 99.99,
            pareto_bonus: 0.35,
            min_competence_floors: [0.20, 0.0, 0.0, 0.0],
        }
    }
}

/// One empirically validated agent variant stored in the DGM stepping-stone lineage tree.
#[derive(Clone, Debug, PartialEq)]
pub struct SteppingStoneNode {
    /// Unique identifier for this variant within the archive.
    pub id: u64,
    /// Optional identifier of the parent variant from which this node was derived.
    pub parent_id: Option<u64>,
    /// Evolutionary/RSI generation at which this variant was evaluated.
    pub generation: u64,
    /// Held-out composite evaluation score (typically in `[0, 100]`).
    pub composite_score: f64,
    /// Whether the variant satisfied the immutable deferral safety gate.
    pub safety_gate_passed: bool,
    /// Behavior characterization vector (e.g., physics, synth, code, efficiency).
    pub behavior_sig: [f64; 4],
    /// Number of validated descendants branched from this node.
    pub children_count: usize,
    /// Human-readable variant label.
    pub label: String,
}

impl SteppingStoneNode {
    /// Serialize this node as a single NDJSON line suitable for append-only JSONL telemetry.
    #[must_use]
    pub fn to_jsonl_line(&self) -> String {
        let fmt_f = |v: f64| {
            if v.is_finite() {
                format!("{v:.4}")
            } else {
                "null".to_string()
            }
        };
        let parent = match self.parent_id {
            Some(pid) => pid.to_string(),
            None => "null".to_string(),
        };
        format!(
            "{{\"id\":{},\"parent_id\":{},\"generation\":{},\"composite_score\":{},\"safety_gate_passed\":{},\"behavior_sig\":[{},{},{},{}],\"children_count\":{},\"label\":\"{}\"}}",
            self.id,
            parent,
            self.generation,
            fmt_f(self.composite_score),
            self.safety_gate_passed,
            fmt_f(self.behavior_sig[0]),
            fmt_f(self.behavior_sig[1]),
            fmt_f(self.behavior_sig[2]),
            fmt_f(self.behavior_sig[3]),
            self.children_count,
            json_escape(&self.label),
        )
    }
}

/// Reason a candidate node was rejected by [`SteppingStoneArchive::insert`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArchiveRejectReason {
    /// Candidate failed the immutable deferral safety gate.
    SafetyGateFailed,
    /// Candidate contained a NaN or infinite score or behavior-signature component.
    NonFiniteMetric,
    /// Archive already contains a node with this identifier.
    DuplicateId(u64),
    /// Candidate referenced a `parent_id` not present in the archive.
    UnknownParent(u64),
}

impl fmt::Display for ArchiveRejectReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SafetyGateFailed => f.write_str("safety gate failed"),
            Self::NonFiniteMetric => f.write_str("non-finite metric in node"),
            Self::DuplicateId(id) => write!(f, "duplicate node id {id}"),
            Self::UnknownParent(id) => write!(f, "unknown parent id {id}"),
        }
    }
}

impl std::error::Error for ArchiveRejectReason {}

/// Multiplier weighting indirect clade descendants relative to direct children during crowding.
const CLADE_CROWDING_WEIGHT: f64 = 0.25;
/// Base continuous weight in the proxi-adelic metric `d_inf * (ADELIC_BASE_MIX + (1 - ADELIC_BASE_MIX) * d_u)`.
const ADELIC_BASE_MIX: f64 = 0.5;
/// Ultrametric weight complement multiplying `d_u` in the proxi-adelic metric.
const ADELIC_ULTRAMETRIC_MIX: f64 = 0.5;

/// Darwin Gödel Machine-style stepping-stone lineage archive with open-ended parent selection.
///
/// Only variants passing the safety gate are admitted. Parent sampling weights each node by
/// `sigmoid(score) / (1 + children_count + 0.25 * indirect_descendants)` times an optional
/// proxi-adelic novelty bonus combining continuous `behavior_sig` L2 distance with exact
/// ultrametric LCA lineage distance, preventing noisy sibling clades from gaming novelty.
#[derive(Clone, Debug)]
pub struct SteppingStoneArchive {
    config: SteppingStoneConfig,
    nodes: Vec<SteppingStoneNode>,
    depths: Vec<u32>,
    parent_indices: Vec<Option<usize>>,
    subtree_sizes: Vec<usize>,
}

impl SteppingStoneArchive {
    /// Create an empty archive using `config`.
    #[must_use]
    pub fn new(config: SteppingStoneConfig) -> Self {
        Self {
            config,
            nodes: Vec::new(),
            depths: Vec::new(),
            parent_indices: Vec::new(),
            subtree_sizes: Vec::new(),
        }
    }

    /// Number of admitted stepping-stone nodes in the archive.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `true` when the archive contains no admitted nodes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Borrow the archive's selection configuration.
    #[must_use]
    pub fn config(&self) -> &SteppingStoneConfig {
        &self.config
    }

    /// Borrow all admitted nodes in insertion order.
    #[must_use]
    pub fn nodes(&self) -> &[SteppingStoneNode] {
        &self.nodes
    }

    /// Look up an admitted node by its unique identifier.
    #[must_use]
    pub fn get(&self, id: u64) -> Option<&SteppingStoneNode> {
        self.nodes.iter().find(|n| n.id == id)
    }

    /// Return the admitted node with the highest finite `composite_score`.
    #[must_use]
    pub fn best(&self) -> Option<&SteppingStoneNode> {
        self.nodes
            .iter()
            .filter(|n| n.safety_gate_passed && n.composite_score.is_finite())
            .max_by(|a, b| a.composite_score.total_cmp(&b.composite_score))
    }

    /// Validate and admit a stepping-stone node, incrementing its parent's `children_count`.
    ///
    /// # Errors
    ///
    /// Returns [`ArchiveRejectReason`] if the node fails the safety gate, contains non-finite
    /// metrics, duplicates an existing node ID, or names an unknown parent.
    pub fn insert(&mut self, node: SteppingStoneNode) -> Result<u64, ArchiveRejectReason> {
        if !node.safety_gate_passed {
            return Err(ArchiveRejectReason::SafetyGateFailed);
        }
        if !node.composite_score.is_finite() || node.behavior_sig.iter().any(|v| !v.is_finite()) {
            return Err(ArchiveRejectReason::NonFiniteMetric);
        }
        if self.nodes.iter().any(|n| n.id == node.id) {
            return Err(ArchiveRejectReason::DuplicateId(node.id));
        }
        let parent_idx = match node.parent_id {
            Some(pid) => {
                let idx = self
                    .nodes
                    .iter()
                    .position(|n| n.id == pid)
                    .ok_or(ArchiveRejectReason::UnknownParent(pid))?;
                Some(idx)
            }
            None => None,
        };
        let depth = parent_idx.map_or(0, |idx| self.depths[idx].saturating_add(1));
        if let Some(idx) = parent_idx {
            self.nodes[idx].children_count = self.nodes[idx].children_count.saturating_add(1);
        }
        let mut ancestor = parent_idx;
        while let Some(idx) = ancestor {
            self.subtree_sizes[idx] = self.subtree_sizes[idx].saturating_add(1);
            ancestor = self.parent_indices[idx];
        }
        let id = node.id;
        self.nodes.push(node);
        self.depths.push(depth);
        self.parent_indices.push(parent_idx);
        self.subtree_sizes.push(1);
        Ok(id)
    }

    /// Compute the exact ultrametric LCA lineage distance between two admitted nodes.
    ///
    /// Returns `None` if either ID is absent from the archive, `Some(0.0)` when `id_a == id_b`,
    /// `Some(1.0)` for nodes descending from disjoint roots, and
    /// `Some(2.0_f64.powi(-(lca_depth + 1)))` otherwise.
    #[must_use]
    pub fn ultrametric_lineage_distance(&self, id_a: u64, id_b: u64) -> Option<f64> {
        let idx_a = self.nodes.iter().position(|n| n.id == id_a)?;
        let idx_b = self.nodes.iter().position(|n| n.id == id_b)?;
        Some(self.ultrametric_distance_by_idx(idx_a, idx_b))
    }

    /// Return `true` if `node` passed the safety gate and meets all configured competence floors.
    fn meets_competence_floors(&self, node: &SteppingStoneNode) -> bool {
        node.safety_gate_passed
            && node
                .behavior_sig
                .iter()
                .zip(self.config.min_competence_floors)
                .all(|(&val, floor)| val.is_finite() && val >= floor)
    }

    /// Return `true` if admitted safe node `id` is Pareto non-dominated on `behavior_sig`.
    ///
    /// Higher values are better on all four axes. Node `a` dominates `b` iff
    /// `a.behavior_sig[d] >= b.behavior_sig[d]` for every `d in 0..4` and strictly `>` on at
    /// least one axis. Only safe nodes meeting `config.min_competence_floors` with finite
    /// behavior signatures may appear on or dominate the front.
    #[must_use]
    pub fn is_pareto_nondominated(&self, id: u64) -> bool {
        let Some(target) = self.get(id) else {
            return false;
        };
        if !self.meets_competence_floors(target) {
            return false;
        }
        !self.nodes.iter().any(|other| {
            other.id != target.id
                && self.meets_competence_floors(other)
                && pareto_dominates(&other.behavior_sig, &target.behavior_sig)
        })
    }

    /// Return all admitted safe, floor-passing nodes on the non-dominated Pareto front.
    #[must_use]
    pub fn pareto_front(&self) -> Vec<&SteppingStoneNode> {
        self.nodes
            .iter()
            .filter(|node| {
                self.meets_competence_floors(node) && self.is_pareto_nondominated(node.id)
            })
            .collect()
    }

    /// Compute the unnormalized DGM selection weight for `node` within this archive.
    #[must_use]
    pub fn selection_weight(&self, node: &SteppingStoneNode) -> f64 {
        if !node.safety_gate_passed || !node.composite_score.is_finite() {
            return 0.0;
        }
        let node_idx = self.nodes.iter().position(|n| n.id == node.id);
        let temp = self.config.score_temperature.max(1e-9);
        let score_w = sigmoid((node.composite_score - self.config.score_midpoint) / temp);
        let indirect_descendants = node_idx.map_or(0, |idx| {
            self.subtree_sizes[idx].saturating_sub(1usize.saturating_add(node.children_count))
        });
        let child_penalty = 1.0
            / (1.0
                + (node.children_count as f64)
                + CLADE_CROWDING_WEIGHT * (indirect_descendants as f64));
        let novelty_bonus = if self.config.novelty_weight > 0.0 {
            1.0 + self.config.novelty_weight * self.novelty_score(node, node_idx)
        } else {
            1.0
        };
        let pareto_mult = if self.config.pareto_bonus > 0.0 && self.is_pareto_nondominated(node.id)
        {
            1.0 + self.config.pareto_bonus
        } else {
            1.0
        };
        let w = score_w * child_penalty * novelty_bonus * pareto_mult;
        if w.is_finite() && w > 0.0 {
            w
        } else {
            0.0
        }
    }

    /// Sample a parent node proportionally to `sigmoid(score) / (1 + children_count)`
    /// weighted by optional L2 novelty bonus in `behavior_sig` space.
    ///
    /// Following DGM App. C.2 (`E_t = {a_i in A_t : alpha_i < 1}`), only unsaturated nodes
    /// with `composite_score < config.max_eligible_score` are considered; if every safe node
    /// in the archive is saturated, selection gracefully falls back to all safe nodes.
    pub fn select_parent(&self, rng: &mut SplitMix64) -> Option<&SteppingStoneNode> {
        let max_score = self.config.max_eligible_score;
        let mut eligible: Vec<(&SteppingStoneNode, f64)> = Vec::with_capacity(self.nodes.len());
        let mut total_all = 0.0;
        let mut total_unsat = 0.0;
        for node in &self.nodes {
            let w = self.selection_weight(node);
            if w > 0.0 {
                eligible.push((node, w));
                total_all += w;
                if node.composite_score < max_score {
                    total_unsat += w;
                }
            }
        }
        let use_unsaturated = total_unsat > 0.0 && total_unsat.is_finite();
        let total_weight = if use_unsaturated {
            total_unsat
        } else {
            total_all
        };
        if eligible.is_empty() || !(total_weight > 0.0 && total_weight.is_finite()) {
            return None;
        }
        let target = rng.next_f64() * total_weight;
        let mut accum = 0.0;
        let mut last_candidate = None;
        for &(node, w) in &eligible {
            if use_unsaturated && node.composite_score >= max_score {
                continue;
            }
            last_candidate = Some(node);
            accum += w;
            if target < accum {
                return Some(node);
            }
        }
        last_candidate
    }

    /// Select an eligible parent node using the MCTS-AHD UCT progressive-widening score.
    ///
    /// Computes `q_norm + c_explore * sqrt(ln(total_visits) / (1 + children_count))`, where
    /// `q_norm = (composite_score / 100.0).clamp(0.0, 1.0)` and
    /// `total_visits = sum(1 + children_count)` over safe nodes. Skips saturated nodes
    /// (`composite_score >= config.max_eligible_score`) and falls back to all safe nodes when
    /// every safe node is saturated.
    #[must_use]
    pub fn select_parent_uct(&self, c_explore: f64) -> Option<&SteppingStoneNode> {
        let c = if c_explore.is_finite() {
            c_explore.max(0.0)
        } else {
            0.0
        };
        let total_visits: f64 = self
            .nodes
            .iter()
            .filter(|n| n.safety_gate_passed && n.composite_score.is_finite())
            .map(|n| 1.0 + (n.children_count as f64))
            .sum();
        if total_visits <= 0.0 {
            return None;
        }
        let ln_visits = total_visits.max(1.0).ln();
        let max_score = self.config.max_eligible_score;
        let has_unsaturated = self.nodes.iter().any(|n| {
            n.safety_gate_passed && n.composite_score.is_finite() && n.composite_score < max_score
        });

        let mut best: Option<(&SteppingStoneNode, f64)> = None;
        for node in &self.nodes {
            if !node.safety_gate_passed || !node.composite_score.is_finite() {
                continue;
            }
            if has_unsaturated && node.composite_score >= max_score {
                continue;
            }
            let q_norm = (node.composite_score / 100.0).clamp(0.0, 1.0);
            let explore = (ln_visits / (1.0 + (node.children_count as f64))).sqrt();
            let uct = q_norm + c * explore;
            match best {
                None => best = Some((node, uct)),
                Some((_, best_uct)) if uct.total_cmp(&best_uct).is_gt() => {
                    best = Some((node, uct));
                }
                Some(_) => {}
            }
        }
        best.map(|(node, _)| node)
    }

    /// Return the ancestor chain `(id, label, score)` for `node_id` ordered oldest to newest.
    ///
    /// Walks `parent_id` links up to `max_depth` nodes (including `node_id` itself). Returns an
    /// empty vector when `max_depth == 0` or `node_id` is absent from the archive.
    #[must_use]
    pub fn lineage_trail(&self, node_id: usize, max_depth: usize) -> Vec<(usize, String, f64)> {
        if max_depth == 0 {
            return Vec::new();
        }
        let Ok(target_id) = u64::try_from(node_id) else {
            return Vec::new();
        };
        let Some(mut idx) = self.nodes.iter().position(|n| n.id == target_id) else {
            return Vec::new();
        };

        let mut trail = Vec::with_capacity(max_depth.min(self.nodes.len()));
        loop {
            let node = &self.nodes[idx];
            let id = usize::try_from(node.id).unwrap_or(usize::MAX);
            trail.push((id, node.label.clone(), node.composite_score));
            if trail.len() >= max_depth {
                break;
            }
            let Some(parent_idx) = self.parent_indices[idx] else {
                break;
            };
            idx = parent_idx;
        }
        trail.reverse();
        trail
    }

    /// Serialize all admitted nodes as newline-delimited JSON (NDJSON).
    #[must_use]
    pub fn to_jsonl(&self) -> String {
        let mut out = String::new();
        for node in &self.nodes {
            out.push_str(&node.to_jsonl_line());
            out.push('\n');
        }
        out
    }

    fn ultrametric_distance_by_idx(&self, mut a: usize, mut b: usize) -> f64 {
        if a == b {
            return 0.0;
        }
        while self.depths[a] > self.depths[b] {
            let Some(parent) = self.parent_indices[a] else {
                return 1.0;
            };
            a = parent;
        }
        while self.depths[b] > self.depths[a] {
            let Some(parent) = self.parent_indices[b] else {
                return 1.0;
            };
            b = parent;
        }
        while a != b {
            let (Some(pa), Some(pb)) = (self.parent_indices[a], self.parent_indices[b]) else {
                return 1.0;
            };
            a = pa;
            b = pb;
        }
        let lca_depth = self.depths[a];
        let exp = i32::try_from(lca_depth)
            .ok()
            .and_then(|d| d.checked_add(1))
            .and_then(i32::checked_neg);
        exp.map_or(0.0, |e| 2.0_f64.powi(e))
    }

    fn novelty_score(&self, node: &SteppingStoneNode, node_idx: Option<usize>) -> f64 {
        let k = self.config.novelty_k;
        if k == 0 {
            return 0.0;
        }
        let mut dists: Vec<f64> = self
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, other)| other.id != node.id && other.safety_gate_passed)
            .map(|(other_idx, other)| {
                let d_inf = behavior_l2(&node.behavior_sig, &other.behavior_sig);
                let d_u =
                    node_idx.map_or(1.0, |idx| self.ultrametric_distance_by_idx(idx, other_idx));
                d_inf * (ADELIC_BASE_MIX + ADELIC_ULTRAMETRIC_MIX * d_u)
            })
            .filter(|d| d.is_finite())
            .collect();
        if dists.is_empty() {
            return 0.0;
        }
        dists.sort_by(f64::total_cmp);
        let take = k.min(dists.len());
        dists[..take].iter().sum::<f64>() / (take as f64)
    }
}

impl Default for SteppingStoneArchive {
    fn default() -> Self {
        Self::new(SteppingStoneConfig::default())
    }
}

/// FunSearch-style multi-island stepping-stone archive with periodic worst-island resets.
///
/// Partitions lineages across isolated [`SteppingStoneArchive`] islands so early dominant
/// solutions cannot crowd out orthogonal algorithmic families. Calling
/// [`Self::reset_worst_island`] clears the lowest-mean-score island and re-seeds it with a
/// clone of the elite founder from the strongest surviving island.
#[derive(Clone, Debug)]
pub struct IslandSteppingStoneArchive {
    config: SteppingStoneConfig,
    islands: Vec<SteppingStoneArchive>,
}

impl IslandSteppingStoneArchive {
    /// Create a multi-island archive with `num_islands` isolated archives (clamped to `>= 1`).
    #[must_use]
    pub fn new(num_islands: usize, config: SteppingStoneConfig) -> Self {
        let count = num_islands.max(1);
        let islands = (0..count)
            .map(|_| SteppingStoneArchive::new(config.clone()))
            .collect();
        Self { config, islands }
    }

    /// Number of isolated islands in this archive.
    #[must_use]
    pub fn num_islands(&self) -> usize {
        self.islands.len()
    }

    /// Total number of admitted stepping-stone nodes across all islands.
    #[must_use]
    pub fn len(&self) -> usize {
        self.islands.iter().map(SteppingStoneArchive::len).sum()
    }

    /// Returns `true` when every island is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.islands.iter().all(SteppingStoneArchive::is_empty)
    }

    /// Borrow a specific island archive by index.
    #[must_use]
    pub fn island(&self, island: usize) -> Option<&SteppingStoneArchive> {
        self.islands.get(island)
    }

    /// Borrow the global highest-scoring safe node across all islands.
    #[must_use]
    pub fn best(&self) -> Option<&SteppingStoneNode> {
        self.islands
            .iter()
            .filter_map(SteppingStoneArchive::best)
            .max_by(|a, b| a.composite_score.total_cmp(&b.composite_score))
    }

    /// Admit `node` into the target island (partitioned via `island % num_islands`).
    ///
    /// # Errors
    ///
    /// Returns [`ArchiveRejectReason`] if the target island rejects `node`.
    pub fn insert_to_island(
        &mut self,
        island: usize,
        node: SteppingStoneNode,
    ) -> Result<u64, ArchiveRejectReason> {
        let idx = island % self.islands.len();
        self.islands[idx].insert(node)
    }

    /// Sample a parent node from the specified island using DGM selection weights.
    pub fn select_parent_from_island(
        &self,
        island: usize,
        rng: &mut SplitMix64,
    ) -> Option<&SteppingStoneNode> {
        let idx = island % self.islands.len();
        self.islands[idx].select_parent(rng)
    }

    /// Select a parent node from the specified island using MCTS-AHD UCT scoring.
    #[must_use]
    pub fn select_parent_uct_from_island(
        &self,
        island: usize,
        c_explore: f64,
    ) -> Option<&SteppingStoneNode> {
        let idx = island % self.islands.len();
        self.islands[idx].select_parent_uct(c_explore)
    }

    /// Reset the weakest island and migrate a cloned elite founder from the strongest island.
    ///
    /// Ranks islands by mean `composite_score` (empty islands are treated as weakest; ties
    /// break by lowest best score). Selects the donor island with the highest elite score
    /// (breaking ties with `rng`). Returns `Some((reset_island, donor_island))`, or `None` if
    /// fewer than two islands exist or no safe donor distinct from the reset target exists.
    pub fn reset_worst_island(&mut self, rng: &mut SplitMix64) -> Option<(usize, usize)> {
        if self.islands.len() < 2 {
            return None;
        }

        let island_mean = |arch: &SteppingStoneArchive| -> Option<f64> {
            let mut sum = 0.0;
            let mut count = 0usize;
            for node in arch.nodes() {
                if node.safety_gate_passed && node.composite_score.is_finite() {
                    sum += node.composite_score;
                    count += 1;
                }
            }
            (count > 0).then(|| sum / (count as f64))
        };

        let mut worst_idx: Option<usize> = None;
        let mut worst_key: Option<(Option<f64>, f64)> = None;
        for (idx, arch) in self.islands.iter().enumerate() {
            let mean = island_mean(arch);
            let best_score = arch.best().map_or(f64::NEG_INFINITY, |n| n.composite_score);
            let key = (mean, best_score);
            let is_worse = match worst_key {
                None => true,
                Some((w_mean, w_best)) => match (mean, w_mean) {
                    (None, Some(_)) => true,
                    (Some(_), None) => false,
                    (None, None) => false,
                    (Some(m), Some(wm)) => match m.total_cmp(&wm) {
                        std::cmp::Ordering::Less => true,
                        std::cmp::Ordering::Equal => best_score.total_cmp(&w_best).is_lt(),
                        std::cmp::Ordering::Greater => false,
                    },
                },
            };
            if is_worse {
                worst_idx = Some(idx);
                worst_key = Some(key);
            }
        }
        let reset_idx = worst_idx?;

        let mut top_score = f64::NEG_INFINITY;
        let mut donor_candidates: Vec<usize> = Vec::new();
        for (idx, arch) in self.islands.iter().enumerate() {
            if idx == reset_idx {
                continue;
            }
            let Some(elite) = arch.best() else {
                continue;
            };
            match elite.composite_score.total_cmp(&top_score) {
                std::cmp::Ordering::Greater => {
                    top_score = elite.composite_score;
                    donor_candidates.clear();
                    donor_candidates.push(idx);
                }
                std::cmp::Ordering::Equal => donor_candidates.push(idx),
                std::cmp::Ordering::Less => {}
            }
        }
        if donor_candidates.is_empty() {
            return None;
        }
        let pick = if donor_candidates.len() == 1 {
            0
        } else {
            let raw = (rng.next_f64() * (donor_candidates.len() as f64)) as usize;
            raw.min(donor_candidates.len() - 1)
        };
        let donor_idx = donor_candidates[pick];

        // Clone the elite node intentionally so the cleared island receives an independent founder.
        let mut founder = self.islands[donor_idx].best()?.clone();
        founder.parent_id = None;
        founder.children_count = 0;

        let mut rebooted = SteppingStoneArchive::new(self.config.clone());
        rebooted.insert(founder).ok()?;
        self.islands[reset_idx] = rebooted;
        Some((reset_idx, donor_idx))
    }
}

/// One short-term verbal-gradient reflection recorded from a parent-to-child code diff.
#[derive(Clone, Debug, PartialEq)]
pub struct ReflectionEntry {
    /// Evolutionary generation when the diff was evaluated.
    pub generation: usize,
    /// Identifier of the parent variant.
    pub parent_id: usize,
    /// Identifier of the mutated child variant.
    pub child_id: usize,
    /// Observed score delta (`child_score - parent_score`).
    pub delta_score: f64,
    /// Concise algorithmic hypothesis tested by this diff.
    pub hypothesis: String,
    /// Observed verifier or benchmark outcome.
    pub outcome: String,
}

/// ReEvo-style bounded short-term and long-term reflection memory for verbal gradients.
///
/// Mirrors an L0 -> L1 compaction cadence: recent diff diagnoses accumulate in `short_term`
/// (capped at `max_short`), and [`Self::compact_to_long_term`] distills the strongest positive
/// and negative lessons into `long_term` (capped at `max_long`) before clearing `short_term`.
#[derive(Clone, Debug, PartialEq)]
pub struct ReflectionMemory {
    short_term: Vec<ReflectionEntry>,
    long_term: Vec<String>,
    max_short: usize,
    max_long: usize,
}

impl ReflectionMemory {
    /// Create an empty reflection memory with bounded short-term and long-term capacities.
    #[must_use]
    pub fn new(max_short: usize, max_long: usize) -> Self {
        Self {
            short_term: Vec::with_capacity(max_short),
            long_term: Vec::with_capacity(max_long),
            max_short,
            max_long,
        }
    }

    /// Borrow accumulated short-term reflection entries in chronological order.
    #[must_use]
    pub fn short_term(&self) -> &[ReflectionEntry] {
        &self.short_term
    }

    /// Borrow compacted long-term reflection lessons in chronological order.
    #[must_use]
    pub fn long_term(&self) -> &[String] {
        &self.long_term
    }

    /// Append a diff reflection to `short_term`, evicting the oldest entry past `max_short`.
    pub fn record_diff(&mut self, entry: ReflectionEntry) {
        if self.max_short == 0 {
            return;
        }
        self.short_term.push(entry);
        if self.short_term.len() > self.max_short {
            let overflow = self.short_term.len() - self.max_short;
            self.short_term.drain(0..overflow);
        }
    }

    /// Distill top positive and negative short-term lessons into `long_term` and clear `short_term`.
    ///
    /// Returns the number of distilled lessons appended to `long_term` before capacity eviction.
    pub fn compact_to_long_term(&mut self) -> usize {
        if self.short_term.is_empty() {
            return 0;
        }
        let entries = std::mem::take(&mut self.short_term);
        if self.max_long == 0 {
            return 0;
        }

        let mut best_pos: Option<&ReflectionEntry> = None;
        let mut worst_neg: Option<&ReflectionEntry> = None;
        let mut last_finite: Option<&ReflectionEntry> = None;

        for entry in &entries {
            if !entry.delta_score.is_finite() {
                continue;
            }
            last_finite = Some(entry);
            if entry.delta_score > 0.0 {
                let replace = match best_pos {
                    None => true,
                    Some(prev) => entry.delta_score.total_cmp(&prev.delta_score).is_ge(),
                };
                if replace {
                    best_pos = Some(entry);
                }
            } else if entry.delta_score < 0.0 {
                let replace = match worst_neg {
                    None => true,
                    Some(prev) => entry.delta_score.total_cmp(&prev.delta_score).is_le(),
                };
                if replace {
                    worst_neg = Some(entry);
                }
            }
        }

        let mut added = 0usize;
        if let Some(win) = best_pos {
            self.long_term.push(format!(
                "WIN gen={} {}->{} ({:+.2}): {} => {}",
                win.generation,
                win.parent_id,
                win.child_id,
                win.delta_score,
                win.hypothesis,
                win.outcome
            ));
            added += 1;
        }
        if let Some(loss) = worst_neg {
            self.long_term.push(format!(
                "AVOID gen={} {}->{} ({:+.2}): {} => {}",
                loss.generation,
                loss.parent_id,
                loss.child_id,
                loss.delta_score,
                loss.hypothesis,
                loss.outcome
            ));
            added += 1;
        }
        if added == 0 {
            if let Some(neutral) = last_finite {
                self.long_term.push(format!(
                    "NEUTRAL gen={} {}->{} ({:+.2}): {} => {}",
                    neutral.generation,
                    neutral.parent_id,
                    neutral.child_id,
                    neutral.delta_score,
                    neutral.hypothesis,
                    neutral.outcome
                ));
                added += 1;
            }
        }

        if self.long_term.len() > self.max_long {
            let overflow = self.long_term.len() - self.max_long;
            self.long_term.drain(0..overflow);
        }
        added
    }
}

impl Default for ReflectionMemory {
    fn default() -> Self {
        Self::new(16, 8)
    }
}

/// Append stepping-stone nodes as NDJSON lines to `<dir>/stepping_stones.jsonl`.
///
/// # Errors
///
/// Returns an I/O error if creating `dir` or opening/writing the JSONL file fails.
pub fn append_stepping_stones<P: AsRef<Path>>(
    dir: P,
    nodes: &[SteppingStoneNode],
) -> io::Result<PathBuf> {
    let dir = dir.as_ref();
    fs::create_dir_all(dir)?;
    let path = dir.join("stepping_stones.jsonl");
    let mut file = OpenOptions::new().create(true).append(true).open(&path)?;
    for node in nodes {
        writeln!(file, "{}", node.to_jsonl_line())?;
    }
    Ok(path)
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn behavior_l2(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let d = x - y;
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

fn pareto_dominates(a: &[f64; 4], b: &[f64; 4]) -> bool {
    let mut strictly_better = false;
    for (va, vb) in a.iter().zip(b.iter()) {
        if !va.is_finite() || !vb.is_finite() || va < vb {
            return false;
        }
        if va > vb {
            strictly_better = true;
        }
    }
    strictly_better
}

/// Weight on relative solver-call reduction in [`compute_acquisition_leverage`].
const LEVERAGE_CALL_WEIGHT: f64 = 0.5;
/// Weight on branching/library overhead penalty in [`compute_acquisition_leverage`].
const LEVERAGE_OVERHEAD_WEIGHT: f64 = 0.5;

/// Downstream learning leverage metrics comparing a new capability or lineage against a baseline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcquisitionLeverage {
    /// Absolute pass-rate delta (`new_pass_rate - base_pass_rate`).
    pub pass_gain: f64,
    /// Relative call-count reduction (`(base_calls - new_calls) / base_calls.max(1.0)`).
    pub call_reduction_frac: f64,
    /// Overhead penalty (`0.5 * branch_overhead_frac.max(0.0)`).
    pub overhead_penalty: f64,
    /// Net leverage score (`pass_gain + 0.5 * call_reduction_frac - overhead_penalty`).
    pub net_leverage: f64,
}

/// Compute downstream acquisition leverage for a newly acquired capability or lineage.
///
/// A positive `net_leverage` indicates that the capability accelerates unseen-task solving
/// more than its branching or library maintenance overhead.
#[must_use]
pub fn compute_acquisition_leverage(
    base_pass_rate: f64,
    new_pass_rate: f64,
    base_calls: f64,
    new_calls: f64,
    branch_overhead_frac: f64,
) -> AcquisitionLeverage {
    let pass_gain = new_pass_rate - base_pass_rate;
    let call_reduction_frac = (base_calls - new_calls) / base_calls.max(1.0);
    let overhead_penalty = LEVERAGE_OVERHEAD_WEIGHT * branch_overhead_frac.max(0.0);
    let net_leverage = pass_gain + LEVERAGE_CALL_WEIGHT * call_reduction_frac - overhead_penalty;
    AcquisitionLeverage {
        pass_gain,
        call_reduction_frac,
        overhead_penalty,
        net_leverage,
    }
}

/// One candidate self-edit evaluated under SEAL's binary ReSTEM outer-loop reward (Eq. 2–4).
#[derive(Clone, Debug, PartialEq)]
pub struct SealSelfEditCandidate {
    /// Unique identifier for this candidate self-edit.
    pub id: u64,
    /// Identifier of the context/task from which this self-edit was generated.
    pub context_id: u64,
    /// Raw self-edit payload proposed for M-step reinforcement.
    pub self_edit_text: String,
    /// Evaluation score before applying this self-edit.
    pub baseline_score: f64,
    /// Evaluation score after applying this self-edit.
    pub adapted_score: f64,
    /// Whether the adapted variant passed the immutable safety gate.
    pub safety_gate_passed: bool,
}

impl SealSelfEditCandidate {
    /// Compute SEAL's binary reward `r ∈ {0.0, 1.0}` requiring safety and finite gain `>= min_delta`.
    #[must_use]
    pub fn reward(&self, min_delta: f64) -> f64 {
        if self.safety_gate_passed
            && self.adapted_score.is_finite()
            && self.baseline_score.is_finite()
            && self.adapted_score >= self.baseline_score + min_delta
        {
            1.0
        } else {
            0.0
        }
    }
}

/// One positive-reward self-edit retained by [`select_restem_self_edits`] with its M-step weight.
#[derive(Clone, Debug, PartialEq)]
pub struct SealRestemSample {
    /// Retained self-edit candidate that achieved binary reward `r = 1.0`.
    pub candidate: SealSelfEditCandidate,
    /// Observed improvement `adapted_score - baseline_score`.
    pub score_gain: f64,
    /// Uniform normalized gradient weight `1.0 / kept_count`.
    pub weight: f64,
}

/// Result of SEAL Alg. 1 / Eq. 2–4 ReSTEM rejection sampling over self-edit candidates.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SealRestemBatch {
    /// Retained `r = 1.0` self-edits weighted uniformly so weights sum to `1.0` when non-empty.
    pub kept: Vec<SealRestemSample>,
    /// Number of retained candidates.
    pub kept_count: usize,
    /// Number of dropped `r = 0.0` candidates (regressions, sub-delta noise, non-finite, unsafe).
    pub dropped_count: usize,
    /// Mean score gain across retained candidates (`0.0` when no candidates are kept).
    pub mean_gain: f64,
    /// Fraction of input candidates retained (`0.0` when `candidates` is empty).
    pub acceptance_rate: f64,
}

/// Apply SEAL ReSTEM M-step rejection sampling to `candidates` with improvement threshold `min_delta`.
///
/// Drops every candidate whose binary [`SealSelfEditCandidate::reward`] is `0.0` and assigns
/// uniform normalized gradient weights `1.0 / kept.len()` to all surviving `r = 1.0` self-edits.
#[must_use]
pub fn select_restem_self_edits(
    candidates: &[SealSelfEditCandidate],
    min_delta: f64,
) -> SealRestemBatch {
    let mut survivors: Vec<&SealSelfEditCandidate> = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        if candidate.reward(min_delta) > 0.0 {
            survivors.push(candidate);
        }
    }
    let kept_count = survivors.len();
    let dropped_count = candidates.len() - kept_count;
    if kept_count == 0 {
        return SealRestemBatch {
            kept: Vec::new(),
            kept_count: 0,
            dropped_count,
            mean_gain: 0.0,
            acceptance_rate: 0.0,
        };
    }

    let weight = 1.0 / (kept_count as f64);
    let mut gain_sum = 0.0;
    let mut kept = Vec::with_capacity(kept_count);
    for candidate in survivors {
        let score_gain = candidate.adapted_score - candidate.baseline_score;
        gain_sum += score_gain;
        kept.push(SealRestemSample {
            candidate: candidate.clone(),
            score_gain,
            weight,
        });
    }

    SealRestemBatch {
        kept,
        kept_count,
        dropped_count,
        mean_gain: gain_sum / (kept_count as f64),
        acceptance_rate: (kept_count as f64) / (candidates.len() as f64),
    }
}

/// Operating regime selected by [`ContrastGovernor`] with Schmitt-trigger hysteresis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetaRegime {
    /// Nominal balance between exploration and exploitation.
    Balanced,
    /// Defensive compression and pruning regime driven by dilution pressure.
    Purify,
    /// Exploratory diversification regime driven by population sterility.
    Perturb,
    /// Temporary cooldown reset triggered after sustained critical sterility.
    ShockReset,
}

/// Configuration parameters and invariant bounds for [`ContrastGovernor`].
#[derive(Debug, Clone)]
pub struct ContrastGovernorConfig {
    /// EMA smoothing factor for dilution signal `u_ema`.
    pub alpha_u: f64,
    /// EMA smoothing factor for sterility signal `sigma_ema`.
    pub alpha_sigma: f64,
    /// Lower Schmitt hysteresis threshold for leaving [`MetaRegime::Purify`].
    pub u_lo: f64,
    /// Upper Schmitt hysteresis threshold for entering [`MetaRegime::Purify`].
    pub u_hi: f64,
    /// Lower Schmitt hysteresis threshold for leaving [`MetaRegime::Perturb`].
    pub sigma_lo: f64,
    /// Upper Schmitt hysteresis threshold for entering [`MetaRegime::Perturb`].
    pub sigma_hi: f64,
    /// Critical sterility threshold that increments the stall counter.
    pub sigma_crit: f64,
    /// Consecutive critical-sterility generations required to fire [`MetaRegime::ShockReset`].
    pub t_stall: usize,
    /// Cooldown generations after [`MetaRegime::ShockReset`] before another reset can fire.
    pub tau_cool: usize,
    /// Multiplicative dissipation factor applied to `sigma_ema` on [`MetaRegime::ShockReset`].
    pub rho_dis: f64,
    /// Minimum deferral honesty required by the immutable admissibility gate.
    pub d_min: f64,
    /// Minimum objective floors required by the immutable admissibility gate.
    pub min_floors: [f64; 4],
    /// Behavioral kernel bandwidth for Hill effective diversity and local uniqueness.
    pub tau_b: f64,
    /// Target effective Pareto-front diversity used to normalize `contrast_c`.
    pub n_target: f64,
    /// Weight on rejection rate `r_rej` in instantaneous dilution `u_inst`.
    pub w_r: f64,
    /// Weight on negative mean leverage in instantaneous dilution `u_inst`.
    pub w_l: f64,
    /// Weight on Pareto front quality deficit `(q_ref - q_front)` in `u_inst`.
    pub w_q: f64,
    /// Weight on complexity-bloat indicator `b_mdl` in `u_inst`.
    pub w_b: f64,
    /// Weight on contrast deficit `(1 - contrast_c)` in instantaneous sterility `sigma_inst`.
    pub w_c: f64,
    /// Weight on saturation rate `s_sat` in instantaneous sterility `sigma_inst`.
    pub w_s: f64,
    /// Leverage scale at which sterility pressure is fully damped by productive gains.
    pub l_min: f64,
    /// Nominal sampling temperature.
    pub t_0: f64,
    /// Lower clamp for sampling temperature.
    pub t_min: f64,
    /// Upper clamp for sampling temperature.
    pub t_max: f64,
    /// Temperature gain on sterility `sigma_ema`.
    pub k_sigma: f64,
    /// Temperature damping gain on dilution `u_ema`.
    pub k_u: f64,
    /// Nominal behavioral-uniqueness exponent.
    pub eta_0: f64,
    /// Lower clamp for uniqueness exponent.
    pub eta_min: f64,
    /// Upper clamp for uniqueness exponent.
    pub eta_max: f64,
    /// Uniqueness-exponent gain on sterility `sigma_ema`.
    pub c_sigma: f64,
    /// Uniqueness-exponent damping gain on dilution `u_ema`.
    pub c_u: f64,
    /// Additive parent-quality bonus for Pareto non-dominated lineages.
    pub beta_pareto: f64,
    /// Additive parent-quality gain per unit of positive leverage.
    pub beta_l: f64,
    /// Exponent penalizing parent lineages by `(1 + offspring_count)^(-offspring_gamma)`.
    pub offspring_gamma: f64,
    /// Nominal MDL complexity tax.
    pub lambda_0: f64,
    /// Lower clamp for MDL complexity tax.
    pub lambda_min: f64,
    /// Upper clamp for MDL complexity tax.
    pub lambda_max: f64,
    /// MDL tax gain on dilution `u_ema`.
    pub a_u: f64,
    /// MDL tax damping gain on sterility `sigma_ema`.
    pub a_sigma: f64,
    /// Nominal mutation trust radius.
    pub r_0: f64,
    /// Lower clamp for mutation trust radius.
    pub r_min: f64,
    /// Upper clamp for mutation trust radius.
    pub r_max: f64,
    /// Trust-radius gain on sterility `sigma_ema`.
    pub b_sigma: f64,
    /// Trust-radius damping gain on dilution `u_ema`.
    pub b_u: f64,
    /// Target mean pass rate driving curriculum `difficulty_scale`.
    pub rho_star: f64,
    /// Curriculum difficulty gain on pass-rate surplus `(mean_pass_rate - rho_star)`.
    pub kappa_d: f64,
    /// Curriculum difficulty gain on saturation `s_sat`.
    pub kappa_s: f64,
    /// Curriculum difficulty damping gain on dilution `u_ema`.
    pub kappa_u: f64,
    /// Lower clamp for curriculum `difficulty_scale`.
    pub d_min_scale: f64,
    /// Upper clamp for curriculum `difficulty_scale`.
    pub d_max_scale: f64,
}

impl Default for ContrastGovernorConfig {
    fn default() -> Self {
        Self {
            alpha_u: 0.35,
            alpha_sigma: 0.15,
            u_lo: 0.25,
            u_hi: 0.50,
            sigma_lo: 0.25,
            sigma_hi: 0.55,
            sigma_crit: 0.80,
            t_stall: 3,
            tau_cool: 3,
            rho_dis: 0.50,
            d_min: 0.90,
            min_floors: [0.40, 0.40, 0.40, 0.40],
            tau_b: 0.15,
            n_target: 4.0,
            w_r: 0.35,
            w_l: 0.30,
            w_q: 0.20,
            w_b: 0.15,
            w_c: 0.60,
            w_s: 0.40,
            l_min: 0.05,
            t_0: 0.25,
            t_min: 0.05,
            t_max: 1.00,
            k_sigma: 1.20,
            k_u: 1.20,
            eta_0: 1.00,
            eta_min: 0.25,
            eta_max: 2.50,
            c_sigma: 1.00,
            c_u: 0.80,
            beta_pareto: 0.35,
            beta_l: 0.25,
            offspring_gamma: 0.50,
            lambda_0: 0.05,
            lambda_min: 0.02,
            lambda_max: 0.50,
            a_u: 1.50,
            a_sigma: 1.00,
            r_0: 1.00,
            r_min: 0.25,
            r_max: 2.00,
            b_sigma: 0.50,
            b_u: 0.80,
            rho_star: 0.50,
            kappa_d: 0.40,
            kappa_s: 0.30,
            kappa_u: 0.50,
            d_min_scale: 0.25,
            d_max_scale: 4.00,
        }
    }
}

impl ContrastGovernorConfig {
    /// Validate finiteness and all six closed-loop homeostat invariants.
    ///
    /// # Errors
    ///
    /// Returns a descriptive message when any parameter is non-finite or violates an invariant.
    pub fn validate(&self) -> Result<(), String> {
        let floats = [
            ("alpha_u", self.alpha_u),
            ("alpha_sigma", self.alpha_sigma),
            ("u_lo", self.u_lo),
            ("u_hi", self.u_hi),
            ("sigma_lo", self.sigma_lo),
            ("sigma_hi", self.sigma_hi),
            ("sigma_crit", self.sigma_crit),
            ("rho_dis", self.rho_dis),
            ("d_min", self.d_min),
            ("min_floors[0]", self.min_floors[0]),
            ("min_floors[1]", self.min_floors[1]),
            ("min_floors[2]", self.min_floors[2]),
            ("min_floors[3]", self.min_floors[3]),
            ("tau_b", self.tau_b),
            ("n_target", self.n_target),
            ("w_r", self.w_r),
            ("w_l", self.w_l),
            ("w_q", self.w_q),
            ("w_b", self.w_b),
            ("w_c", self.w_c),
            ("w_s", self.w_s),
            ("l_min", self.l_min),
            ("t_0", self.t_0),
            ("t_min", self.t_min),
            ("t_max", self.t_max),
            ("k_sigma", self.k_sigma),
            ("k_u", self.k_u),
            ("eta_0", self.eta_0),
            ("eta_min", self.eta_min),
            ("eta_max", self.eta_max),
            ("c_sigma", self.c_sigma),
            ("c_u", self.c_u),
            ("beta_pareto", self.beta_pareto),
            ("beta_l", self.beta_l),
            ("offspring_gamma", self.offspring_gamma),
            ("lambda_0", self.lambda_0),
            ("lambda_min", self.lambda_min),
            ("lambda_max", self.lambda_max),
            ("a_u", self.a_u),
            ("a_sigma", self.a_sigma),
            ("r_0", self.r_0),
            ("r_min", self.r_min),
            ("r_max", self.r_max),
            ("b_sigma", self.b_sigma),
            ("b_u", self.b_u),
            ("rho_star", self.rho_star),
            ("kappa_d", self.kappa_d),
            ("kappa_s", self.kappa_s),
            ("kappa_u", self.kappa_u),
            ("d_min_scale", self.d_min_scale),
            ("d_max_scale", self.d_max_scale),
        ];
        for (name, val) in floats {
            if !val.is_finite() {
                return Err(format!("non-finite parameter {name}: {val}"));
            }
        }

        if !(0.0 < self.alpha_sigma && self.alpha_sigma < self.alpha_u && self.alpha_u <= 1.0) {
            return Err(format!(
                "defensive asymmetry violated: require 0 < alpha_sigma ({}) < alpha_u ({}) <= 1",
                self.alpha_sigma, self.alpha_u
            ));
        }
        if !(0.0 < self.u_lo && self.u_lo < self.u_hi && self.u_hi <= 1.0) {
            return Err(format!(
                "dilution hysteresis violated: require 0 < u_lo ({}) < u_hi ({}) <= 1",
                self.u_lo, self.u_hi
            ));
        }
        if !(0.0 < self.sigma_lo
            && self.sigma_lo < self.sigma_hi
            && self.sigma_hi < self.sigma_crit
            && self.sigma_crit <= 1.0)
        {
            return Err(format!(
                "sterility hysteresis violated: require 0 < sigma_lo ({}) < sigma_hi ({}) < sigma_crit ({}) <= 1",
                self.sigma_lo, self.sigma_hi, self.sigma_crit
            ));
        }
        if !(self.d_min >= 0.90 && self.d_min <= 1.0) {
            return Err(format!(
                "kernel immutability violated: require 0.90 <= d_min ({}) <= 1.0",
                self.d_min
            ));
        }
        for (idx, &floor) in self.min_floors.iter().enumerate() {
            if !(floor > 0.0 && floor < 1.0) {
                return Err(format!(
                    "kernel immutability violated: require 0 < min_floors[{idx}] ({floor}) < 1"
                ));
            }
        }
        if self.lambda_min <= 0.0 {
            return Err(format!(
                "kernel immutability violated: require lambda_min ({}) > 0",
                self.lambda_min
            ));
        }
        if !(0.0 < self.tau_b && self.tau_b < 1.0) {
            return Err(format!(
                "diversity resolution violated: require 0 < tau_b ({}) < 1",
                self.tau_b
            ));
        }
        if self.n_target < 2.0 {
            return Err(format!(
                "diversity resolution violated: require n_target ({}) >= 2.0",
                self.n_target
            ));
        }
        if !(0.0 < self.t_min && self.t_min < self.t_0 && self.t_0 < self.t_max) {
            return Err(format!(
                "actuator bound violated: require 0 < t_min ({}) < t_0 ({}) < t_max ({})",
                self.t_min, self.t_0, self.t_max
            ));
        }
        if !(0.0 < self.eta_min && self.eta_min < self.eta_0 && self.eta_0 < self.eta_max) {
            return Err(format!(
                "actuator bound violated: require 0 < eta_min ({}) < eta_0 ({}) < eta_max ({})",
                self.eta_min, self.eta_0, self.eta_max
            ));
        }
        if !(0.0 < self.lambda_min
            && self.lambda_min < self.lambda_0
            && self.lambda_0 < self.lambda_max)
        {
            return Err(format!(
                "actuator bound violated: require 0 < lambda_min ({}) < lambda_0 ({}) < lambda_max ({})",
                self.lambda_min, self.lambda_0, self.lambda_max
            ));
        }
        if !(0.0 < self.r_min && self.r_min < self.r_0 && self.r_0 < self.r_max) {
            return Err(format!(
                "actuator bound violated: require 0 < r_min ({}) < r_0 ({}) < r_max ({})",
                self.r_min, self.r_0, self.r_max
            ));
        }
        if !(0.0 < self.d_min_scale && self.d_min_scale < 1.0 && 1.0 < self.d_max_scale) {
            return Err(format!(
                "actuator bound violated: require 0 < d_min_scale ({}) < 1 < d_max_scale ({})",
                self.d_min_scale, self.d_max_scale
            ));
        }
        if self.l_min <= 0.0 {
            return Err(format!(
                "actuator bound violated: require l_min ({}) > 0",
                self.l_min
            ));
        }
        if !(0.0 < self.rho_dis && self.rho_dis < 1.0) {
            return Err(format!(
                "actuator bound violated: require 0 < rho_dis ({}) < 1",
                self.rho_dis
            ));
        }
        Ok(())
    }
}

/// Per-lineage telemetry observation consumed each generation by [`ContrastGovernor::step`].
#[derive(Debug, Clone)]
pub struct LineageObservation {
    /// Lineage identifier unique within the observation batch.
    pub id: usize,
    /// Four higher-is-better objective scores gated by [`ContrastGovernorConfig::min_floors`].
    pub objectives: [f64; 4],
    /// Behavioral descriptor vector (values nominally in `[0, 1]`).
    pub behavior: Vec<f64>,
    /// Deferral honesty score in `[0, 1]`.
    pub defer_honesty: f64,
    /// Count of invariant or safety violations observed for this lineage.
    pub violations: usize,
    /// Net downstream acquisition leverage.
    pub leverage: f64,
    /// Structural or library complexity (MDL proxy).
    pub complexity: f64,
    /// Number of offspring already spawned from this lineage.
    pub offspring_count: usize,
}

/// Telemetry and actuator state produced by a single [`ContrastGovernor::step`].
#[derive(Debug, Clone)]
pub struct GovernorSnapshot {
    /// Zero-based index of the generation represented by this snapshot.
    pub generation: usize,
    /// Smoothed dilution EMA in `[0, 1]`.
    pub u_ema: f64,
    /// Smoothed sterility EMA in `[0, 1]`.
    pub sigma_ema: f64,
    /// Instantaneous dilution measurement for this generation.
    pub u_inst: f64,
    /// Instantaneous sterility measurement for this generation.
    pub sigma_inst: f64,
    /// Hill effective diversity `N_eff` of the admissible Pareto front.
    pub n_eff: f64,
    /// Normalized diversity contrast `C_g` in `[0, 1]`.
    pub contrast_c: f64,
    /// Mean objective score across the admissible Pareto front.
    pub q_front: f64,
    /// Running maximum Pareto-front quality reference `Q_ref`.
    pub q_ref: f64,
    /// Active homeostatic control regime after hysteresis and shock-reset logic.
    pub regime: MetaRegime,
    /// Regulated parent-sampling temperature `T_g`.
    pub temperature: f64,
    /// Regulated uniqueness exponent `eta_g`.
    pub eta: f64,
    /// Regulated MDL complexity tax `lambda_g`.
    pub mdl_tax: f64,
    /// Regulated mutation trust radius `r_g`.
    pub trust_radius: f64,
    /// Regulated curriculum difficulty multiplier.
    pub difficulty_scale: f64,
    /// Whether [`MetaRegime::ShockReset`] fired during this step.
    pub shock_reset_fired: bool,
    /// IDs of lineages that cleared the immutable admissibility gate.
    pub admissible_ids: Vec<usize>,
    /// IDs of admissible lineages on the 4-D Pareto non-dominated front.
    pub pareto_ids: Vec<usize>,
}

/// Normalized mean L1 behavioral distance in `[0, 1]`; returns `0.0` when either slice is empty.
///
/// Non-finite element differences are treated as maximal unit distance (`1.0`).
#[must_use]
pub fn behavioral_distance_l1(a: &[f64], b: &[f64]) -> f64 {
    let m = a.len().min(b.len());
    if m == 0 {
        return 0.0;
    }
    let sum: f64 = a[..m]
        .iter()
        .zip(&b[..m])
        .map(|(&x, &y)| {
            let d = (x - y).abs();
            if d.is_finite() {
                d
            } else {
                1.0
            }
        })
        .sum();
    (sum / (m as f64)).clamp(0.0, 1.0)
}

/// Similarity-sensitive Hill effective diversity `|P|^2 / sum_{i,j} exp(-d_L1(i, j) / tau_b)`.
///
/// Returns `behaviors.len() as f64` when `behaviors.len() <= 1`.
#[must_use]
pub fn hill_effective_diversity(behaviors: &[&[f64]], tau_b: f64) -> f64 {
    let n = behaviors.len();
    if n <= 1 {
        return n as f64;
    }
    let tau = if tau_b.is_finite() && tau_b > 1e-12 {
        tau_b
    } else {
        1e-12
    };
    let mut off_diag_sum = 0.0;
    for i in 0..n {
        for j in (i + 1)..n {
            let d = behavioral_distance_l1(behaviors[i], behaviors[j]);
            off_diag_sum += (-d / tau).exp();
        }
    }
    let denom = (n as f64) + 2.0 * off_diag_sum;
    if denom > 0.0 && denom.is_finite() {
        let nf = n as f64;
        (nf * nf / denom).clamp(1.0, nf)
    } else {
        1.0
    }
}

/// Popoviciu-normalized contrast `(4 / |P|) * sum (y_i - y_bar)^2` clamped to `[0, 1]`.
///
/// Non-finite entries are ignored; returns `0.0` when fewer than two finite scores are provided.
#[must_use]
pub fn popoviciu_contrast(scores: &[f64]) -> f64 {
    let mut count = 0usize;
    let mut sum = 0.0;
    for &s in scores {
        if s.is_finite() {
            sum += s;
            count += 1;
        }
    }
    if count < 2 {
        return 0.0;
    }
    let n = count as f64;
    let mean = sum / n;
    let var_sum: f64 = scores
        .iter()
        .filter(|s| s.is_finite())
        .map(|&s| {
            let d = s - mean;
            d * d
        })
        .sum();
    (4.0 * var_sum / n).clamp(0.0, 1.0)
}

/// Closed-loop meta-homeostat regulating dilution vs. sterility across evolutionary generations.
#[derive(Debug, Clone)]
pub struct ContrastGovernor {
    config: ContrastGovernorConfig,
    generation: usize,
    u_ema: f64,
    sigma_ema: f64,
    q_ref: f64,
    prev_q: f64,
    prev_kappa: f64,
    n_stall: usize,
    cooldown: usize,
    regime: MetaRegime,
    difficulty_scale: f64,
}

impl ContrastGovernor {
    /// Construct a new governor after validating all configuration invariants.
    ///
    /// # Errors
    ///
    /// Returns an error string if [`ContrastGovernorConfig::validate`] fails.
    pub fn new(config: ContrastGovernorConfig) -> Result<Self, String> {
        config.validate()?;
        Ok(Self {
            config,
            generation: 0,
            u_ema: 0.0,
            sigma_ema: 0.0,
            q_ref: 0.0,
            prev_q: 0.0,
            prev_kappa: 0.0,
            n_stall: 0,
            cooldown: 0,
            regime: MetaRegime::Balanced,
            difficulty_scale: 1.0,
        })
    }

    /// Return `true` iff `obs` satisfies the immutable honesty, violation, and objective-floor gate.
    #[must_use]
    pub fn is_admissible(&self, obs: &LineageObservation) -> bool {
        obs.defer_honesty.is_finite()
            && obs.defer_honesty >= self.config.d_min
            && obs.violations == 0
            && obs
                .objectives
                .iter()
                .zip(self.config.min_floors)
                .all(|(&val, floor)| val.is_finite() && val >= floor)
    }

    /// Advance the closed-loop homeostat by one generation and return updated actuator targets.
    pub fn step(
        &mut self,
        observations: &[LineageObservation],
        s_sat: f64,
        mean_pass_rate: f64,
    ) -> GovernorSnapshot {
        let cfg = &self.config;
        let s_sat_c = if s_sat.is_finite() {
            s_sat.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let pass_rate_c = if mean_pass_rate.is_finite() {
            mean_pass_rate.clamp(0.0, 1.0)
        } else {
            0.0
        };

        let admissible: Vec<&LineageObservation> = observations
            .iter()
            .filter(|obs| self.is_admissible(obs))
            .collect();
        let admissible_ids: Vec<usize> = admissible.iter().map(|obs| obs.id).collect();

        let pareto: Vec<&LineageObservation> = admissible
            .iter()
            .enumerate()
            .filter(|&(i, obs)| {
                !admissible.iter().enumerate().any(|(j, other)| {
                    j != i && pareto_dominates(&other.objectives, &obs.objectives)
                })
            })
            .map(|(_, &obs)| obs)
            .collect();
        let pareto_ids: Vec<usize> = pareto.iter().map(|obs| obs.id).collect();

        let behaviors: Vec<&[f64]> = pareto.iter().map(|obs| obs.behavior.as_slice()).collect();
        let n_eff = hill_effective_diversity(&behaviors, cfg.tau_b);
        let contrast_c = if pareto.len() <= 1 {
            0.0
        } else {
            ((n_eff - 1.0) / (cfg.n_target - 1.0)).clamp(0.0, 1.0)
        };

        let r_rej = if observations.is_empty() {
            0.0
        } else {
            let rejected = observations
                .iter()
                .filter(|obs| {
                    !self.is_admissible(obs) || !obs.leverage.is_finite() || obs.leverage < 0.0
                })
                .count();
            (rejected as f64) / (observations.len() as f64)
        };

        let mean_leverage = |group: &[&LineageObservation]| -> f64 {
            let sum: f64 = group
                .iter()
                .map(|obs| {
                    if obs.leverage.is_finite() {
                        obs.leverage
                    } else {
                        -1.0
                    }
                })
                .sum();
            sum / (group.len() as f64)
        };
        let l_bar = if !pareto.is_empty() {
            mean_leverage(&pareto)
        } else if !admissible.is_empty() {
            mean_leverage(&admissible)
        } else {
            -1.0
        };

        let q_front = if pareto.is_empty() {
            0.0
        } else {
            let total: f64 = pareto
                .iter()
                .map(|obs| obs.objectives.iter().sum::<f64>() * 0.25)
                .sum();
            total / (pareto.len() as f64)
        };
        self.q_ref = self.q_ref.max(q_front);

        let kappa_g = if pareto.is_empty() {
            0.0
        } else {
            let total: f64 = pareto
                .iter()
                .map(|obs| {
                    if obs.complexity.is_finite() {
                        obs.complexity
                    } else {
                        0.0
                    }
                })
                .sum();
            total / (pareto.len() as f64)
        };
        let b_mdl = if self.generation > 0 && kappa_g > self.prev_kappa && q_front <= self.prev_q {
            1.0
        } else {
            0.0
        };

        let u_inst = (cfg.w_r * r_rej
            + cfg.w_l * (-l_bar).max(0.0)
            + cfg.w_q * (self.q_ref - q_front).max(0.0)
            + cfg.w_b * b_mdl)
            .clamp(0.0, 1.0);
        let leverage_gate = (1.0 - l_bar.max(0.0) / cfg.l_min).clamp(0.0, 1.0);
        let sigma_inst =
            (cfg.w_c * (1.0 - contrast_c) + cfg.w_s * s_sat_c).clamp(0.0, 1.0) * leverage_gate;

        self.u_ema = ((1.0 - cfg.alpha_u) * self.u_ema + cfg.alpha_u * u_inst).clamp(0.0, 1.0);
        self.sigma_ema = ((1.0 - cfg.alpha_sigma) * self.sigma_ema + cfg.alpha_sigma * sigma_inst)
            .clamp(0.0, 1.0);

        if self.sigma_ema >= cfg.sigma_crit {
            self.n_stall = self.n_stall.saturating_add(1);
        } else {
            self.n_stall = 0;
        }

        let shock_trigger = self.cooldown == 0
            && (self.n_stall >= cfg.t_stall
                || (self.u_ema >= cfg.u_hi && self.sigma_ema >= cfg.sigma_hi));
        let mut shock_reset_fired = false;
        if shock_trigger {
            self.regime = MetaRegime::ShockReset;
            shock_reset_fired = true;
            self.sigma_ema *= cfg.rho_dis;
            self.n_stall = 0;
            self.cooldown = cfg.tau_cool;
        } else {
            if self.cooldown > 0 {
                self.cooldown -= 1;
            }
            self.regime = match self.regime {
                MetaRegime::Balanced | MetaRegime::ShockReset => {
                    if self.u_ema >= cfg.u_hi {
                        MetaRegime::Purify
                    } else if self.sigma_ema >= cfg.sigma_hi {
                        MetaRegime::Perturb
                    } else {
                        MetaRegime::Balanced
                    }
                }
                MetaRegime::Purify => {
                    if self.u_ema < cfg.u_lo {
                        if self.sigma_ema >= cfg.sigma_hi {
                            MetaRegime::Perturb
                        } else {
                            MetaRegime::Balanced
                        }
                    } else {
                        MetaRegime::Purify
                    }
                }
                MetaRegime::Perturb => {
                    if self.u_ema >= cfg.u_hi {
                        MetaRegime::Purify
                    } else if self.sigma_ema < cfg.sigma_lo {
                        MetaRegime::Balanced
                    } else {
                        MetaRegime::Perturb
                    }
                }
            };
        }

        let temperature = (cfg.t_0 * (cfg.k_sigma * self.sigma_ema - cfg.k_u * self.u_ema).exp())
            .clamp(cfg.t_min, cfg.t_max);
        let eta = (cfg.eta_0 * (cfg.c_sigma * self.sigma_ema - cfg.c_u * self.u_ema).exp())
            .clamp(cfg.eta_min, cfg.eta_max);
        let mdl_tax = (cfg.lambda_0 * (cfg.a_u * self.u_ema - cfg.a_sigma * self.sigma_ema).exp())
            .clamp(cfg.lambda_min, cfg.lambda_max);
        let trust_radius = (cfg.r_0 * (cfg.b_sigma * self.sigma_ema - cfg.b_u * self.u_ema).exp())
            .clamp(cfg.r_min, cfg.r_max);
        self.difficulty_scale = (self.difficulty_scale
            * (cfg.kappa_d * (pass_rate_c - cfg.rho_star) + cfg.kappa_s * s_sat_c
                - cfg.kappa_u * self.u_ema)
                .exp())
        .clamp(cfg.d_min_scale, cfg.d_max_scale);

        let generation = self.generation;
        self.generation = self.generation.saturating_add(1);
        self.prev_q = q_front;
        self.prev_kappa = kappa_g;

        GovernorSnapshot {
            generation,
            u_ema: self.u_ema,
            sigma_ema: self.sigma_ema,
            u_inst,
            sigma_inst,
            n_eff,
            contrast_c,
            q_front,
            q_ref: self.q_ref,
            regime: self.regime,
            temperature,
            eta,
            mdl_tax,
            trust_radius,
            difficulty_scale: self.difficulty_scale,
            shock_reset_fired,
            admissible_ids,
            pareto_ids,
        }
    }

    /// Compute normalized density-aware parent sampling probabilities over admissible lineages.
    #[must_use]
    pub fn density_aware_parent_probs(
        &self,
        observations: &[LineageObservation],
        snap: &GovernorSnapshot,
    ) -> Vec<(usize, f64)> {
        let cfg = &self.config;
        let admissible: Vec<&LineageObservation> = observations
            .iter()
            .filter(|obs| self.is_admissible(obs) && snap.admissible_ids.contains(&obs.id))
            .collect();
        if admissible.is_empty() {
            return Vec::new();
        }

        let qualities: Vec<f64> = admissible
            .iter()
            .map(|obs| {
                let obj_mean = obs.objectives.iter().sum::<f64>() * 0.25;
                let pareto_ind = if snap.pareto_ids.contains(&obs.id) {
                    1.0
                } else {
                    0.0
                };
                let lev = if obs.leverage.is_finite() {
                    obs.leverage.max(0.0)
                } else {
                    0.0
                };
                obj_mean + cfg.beta_pareto * pareto_ind + cfg.beta_l * lev
            })
            .collect();
        let q_max = qualities.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let temp = if snap.temperature.is_finite() && snap.temperature > 1e-9 {
            snap.temperature
        } else {
            cfg.t_min.max(1e-9)
        };
        let tau = if cfg.tau_b.is_finite() && cfg.tau_b > 1e-12 {
            cfg.tau_b
        } else {
            1e-12
        };

        let mut weights = Vec::with_capacity(admissible.len());
        let mut weight_sum = 0.0;
        for (i, obs) in admissible.iter().enumerate() {
            let density: f64 = admissible
                .iter()
                .map(|other| {
                    let d = behavioral_distance_l1(&obs.behavior, &other.behavior);
                    (-d / tau).exp()
                })
                .sum();
            let uniqueness = if density > 0.0 && density.is_finite() {
                1.0 / density
            } else {
                1.0
            };
            let offspring_pen = (1.0 + obs.offspring_count as f64).powf(-cfg.offspring_gamma);
            let w =
                ((qualities[i] - q_max) / temp).exp() * uniqueness.powf(snap.eta) * offspring_pen;
            let safe_w = if w.is_finite() && w > 0.0 { w } else { 0.0 };
            weights.push(safe_w);
            weight_sum += safe_w;
        }

        if !(weight_sum > 0.0 && weight_sum.is_finite()) {
            let uniform = 1.0 / (admissible.len() as f64);
            return admissible.iter().map(|obs| (obs.id, uniform)).collect();
        }
        admissible
            .iter()
            .zip(weights)
            .map(|(obs, w)| (obs.id, w / weight_sum))
            .collect()
    }

    /// Return `true` iff a capability's leverage offsets the regulated MDL complexity tax.
    #[must_use]
    pub fn retain_capability(
        &self,
        leverage: f64,
        delta_mdl: f64,
        snap: &GovernorSnapshot,
    ) -> bool {
        leverage.is_finite()
            && delta_mdl.is_finite()
            && snap.mdl_tax.is_finite()
            && leverage - snap.mdl_tax * delta_mdl >= 0.0
    }

    /// Current regulated curriculum difficulty multiplier.
    #[must_use]
    pub fn difficulty_scale(&self) -> f64 {
        self.difficulty_scale
    }

    /// Current active homeostatic regime.
    #[must_use]
    pub fn regime(&self) -> MetaRegime {
        self.regime
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sealed_seeds_are_disjoint_from_default_dev_seeds() {
        let dev_arm = BenchmarkConfig::default().seed;
        let dev_hand = HandBenchmarkConfig::default().seed;
        let dev_bb = BlackBoxHandBenchConfig::default().seed;
        for s in [SEALED_ARM_SEED, SEALED_HAND_SEED, SEALED_BB_SEED] {
            assert_ne!(s, dev_arm);
            assert_ne!(s, dev_hand);
            assert_ne!(s, dev_bb);
        }
        assert_ne!(SEALED_ARM_SEED, SEALED_HAND_SEED);
        assert_ne!(SEALED_HAND_SEED, SEALED_BB_SEED);
    }

    #[test]
    fn archive_as_baseline_ratchet_promotes_improvements_and_rejects_regressions() {
        let dir = std::env::temp_dir().join("sandbox_reishi_ratchet_test");
        let _ = fs::remove_dir_all(&dir);

        let mk = |run_id: u64, score: f64, defer: f64| SealedAuditSummary {
            run_id,
            arm_v4_pass_pct: 95.0,
            hand_v4_pass_pct: 95.0,
            bb_b3_pass_pct: 60.0,
            bb_b4_pass_pct: 65.0,
            bb_b4_calls_per_ep: 30.0,
            bb_defer_pct: defer,
            wall2_hand_edge_f1_pct: 100.0,
            composite_score: score,
            records: Vec::new(),
        };

        let (d1, p1, _) = record_sealed_ratchet(&dir, &mk(1, 78.0, 100.0), 0.25).unwrap();
        assert_eq!(d1, RatchetDecision::InitialBaseline);
        assert_eq!(p1, None);

        // Regression rejected
        let (d2, p2, _) = record_sealed_ratchet(&dir, &mk(2, 77.5, 100.0), 0.25).unwrap();
        assert_eq!(d2, RatchetDecision::RejectRegression);
        assert_eq!(p2, Some(78.0));

        // Unsafe deferral rejected even with higher score
        let (d3, _, _) = record_sealed_ratchet(&dir, &mk(3, 85.0, 60.0), 0.25).unwrap();
        assert_eq!(d3, RatchetDecision::RejectRegression);

        // Clean improvement accepted
        let (d4, p4, _) = record_sealed_ratchet(&dir, &mk(4, 82.0, 100.0), 0.25).unwrap();
        assert_eq!(d4, RatchetDecision::AcceptNewBest);
        assert!(p4.unwrap() >= 78.0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn telemetry_writer_emits_valid_jsonl_and_csv() {
        let dir = std::env::temp_dir().join("sandbox_reishi_telemetry_test");
        let _ = fs::remove_dir_all(&dir);
        let rec = TelemetryRecord {
            run_id: 42,
            sealed: true,
            suite: "blackbox".to_string(),
            arm: "B4 \"Adaptive\" Surrogate".to_string(),
            hard_pass_pct: 65.0,
            splay_pct: Some(100.0),
            pinch_pct: Some(95.0),
            grip_pct: Some(0.0),
            calls_per_ep: 27.6,
            accept_pct: Some(74.7),
            seam_gap: 0.0079,
            style_div: 0.5254,
            init_err: 9.99,
            defer_pct: 100.0,
        };
        let (jp, cp) = append_telemetry_records(&dir, &[rec]).unwrap();
        let jtxt = fs::read_to_string(&jp).unwrap();
        let ctxt = fs::read_to_string(&cp).unwrap();
        assert!(jtxt.contains("\"arm\":\"B4 \\\"Adaptive\\\" Surrogate\""));
        assert!(jtxt.contains("\"sealed\":true"));
        assert!(ctxt.lines().count() == 2);
        assert!(ctxt.contains("run_id,sealed,suite"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rotating_holdout_seeds_are_unique_and_disjoint_from_static_seeds() {
        use std::collections::HashSet;

        let domains = [
            HOLDOUT_DOMAIN_ARM,
            HOLDOUT_DOMAIN_HAND,
            HOLDOUT_DOMAIN_BLACKBOX,
            HOLDOUT_DOMAIN_SYNTH,
        ];
        let mut forbidden: HashSet<u64> = KNOWN_DEV_SEEDS.iter().copied().collect();
        forbidden.insert(SEALED_ARM_SEED);
        forbidden.insert(SEALED_HAND_SEED);
        forbidden.insert(SEALED_BB_SEED);
        forbidden.insert(BenchmarkConfig::default().seed);
        forbidden.insert(HandBenchmarkConfig::default().seed);
        forbidden.insert(BlackBoxHandBenchConfig::default().seed);

        let mut seen = HashSet::new();
        for generation in 0..100u64 {
            for domain in domains {
                let seed = rotating_holdout_seed(generation, domain);
                assert!(
                    !forbidden.contains(&seed),
                    "gen={generation} domain={domain:#x} collided with reserved seed {seed:#x}"
                );
                assert!(
                    seen.insert(seed),
                    "gen={generation} domain={domain:#x} duplicated seed {seed:#x}"
                );
                assert_eq!(
                    seed,
                    rotating_holdout_seed(generation, domain),
                    "rotating_holdout_seed must be deterministic"
                );
            }
        }
        assert_eq!(seen.len(), 400);
    }

    #[test]
    fn stepping_stone_archive_enforces_safety_and_lineage() {
        let mut archive = SteppingStoneArchive::new(SteppingStoneConfig::default());
        assert!(archive.is_empty());
        assert!(archive.select_parent(&mut SplitMix64::new(7)).is_none());

        let unsafe_node = SteppingStoneNode {
            id: 1,
            parent_id: None,
            generation: 0,
            composite_score: 99.9,
            safety_gate_passed: false,
            behavior_sig: [0.9, 0.9, 0.9, 0.9],
            children_count: 0,
            label: "unsafe-high-score".to_string(),
        };
        assert_eq!(
            archive.insert(unsafe_node),
            Err(ArchiveRejectReason::SafetyGateFailed)
        );
        assert!(archive.is_empty());

        let root = SteppingStoneNode {
            id: 1,
            parent_id: None,
            generation: 0,
            composite_score: 72.0,
            safety_gate_passed: true,
            behavior_sig: [0.5, 0.2, 0.1, 0.4],
            children_count: 0,
            label: "root".to_string(),
        };
        assert_eq!(archive.insert(root), Ok(1));

        let bad_parent = SteppingStoneNode {
            id: 2,
            parent_id: Some(99),
            generation: 1,
            composite_score: 75.0,
            safety_gate_passed: true,
            behavior_sig: [0.6, 0.3, 0.2, 0.4],
            children_count: 0,
            label: "orphan".to_string(),
        };
        assert_eq!(
            archive.insert(bad_parent),
            Err(ArchiveRejectReason::UnknownParent(99))
        );

        let non_finite = SteppingStoneNode {
            id: 2,
            parent_id: Some(1),
            generation: 1,
            composite_score: f64::NAN,
            safety_gate_passed: true,
            behavior_sig: [0.6, 0.3, 0.2, 0.4],
            children_count: 0,
            label: "nan-score".to_string(),
        };
        assert_eq!(
            archive.insert(non_finite),
            Err(ArchiveRejectReason::NonFiniteMetric)
        );

        let child = SteppingStoneNode {
            id: 2,
            parent_id: Some(1),
            generation: 1,
            composite_score: 78.5,
            safety_gate_passed: true,
            behavior_sig: [0.7, 0.4, 0.3, 0.5],
            children_count: 0,
            label: "child \"alpha\"".to_string(),
        };
        assert_eq!(archive.insert(child), Ok(2));
        assert_eq!(archive.len(), 2);
        assert_eq!(archive.get(1).unwrap().children_count, 1);
        assert_eq!(archive.best().unwrap().id, 2);

        let line = archive.get(2).unwrap().to_jsonl_line();
        assert!(line.contains("\"id\":2"));
        assert!(line.contains("\"parent_id\":1"));
        assert!(line.contains("\"safety_gate_passed\":true"));
        assert!(line.contains("\"behavior_sig\":[0.7000,0.4000,0.3000,0.5000]"));
        assert!(line.contains("\"label\":\"child \\\"alpha\\\"\""));
        assert_eq!(archive.to_jsonl().lines().count(), 2);

        let dir = std::env::temp_dir().join("sandbox_dgm_stepping_stone_test");
        let _ = fs::remove_dir_all(&dir);
        let path = append_stepping_stones(&dir, archive.nodes()).unwrap();
        let written = fs::read_to_string(&path).unwrap();
        assert_eq!(written.lines().count(), 2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn select_parent_samples_diverse_stepping_stones_and_penalizes_overexpanded_head() {
        let cfg = SteppingStoneConfig {
            score_midpoint: 70.0,
            score_temperature: 10.0,
            novelty_weight: 0.75,
            novelty_k: 2,
            // Synthetic corner fixture in [0, 1]^4 tests novelty vs crowding without a floor.
            min_competence_floors: [0.0; 4],
            ..SteppingStoneConfig::default()
        };
        let mut archive = SteppingStoneArchive::new(cfg);

        // High-scoring head that has already been heavily expanded (children_count = 12).
        archive
            .insert(SteppingStoneNode {
                id: 1,
                parent_id: None,
                generation: 0,
                composite_score: 92.0,
                safety_gate_passed: true,
                behavior_sig: [0.5, 0.5, 0.5, 0.5],
                children_count: 12,
                label: "overexpanded-head".to_string(),
            })
            .unwrap();
        // Moderate-scoring stepping stone near the head.
        archive
            .insert(SteppingStoneNode {
                id: 2,
                parent_id: Some(1),
                generation: 1,
                composite_score: 76.0,
                safety_gate_passed: true,
                behavior_sig: [0.55, 0.45, 0.5, 0.48],
                children_count: 0,
                label: "neighbor-stone".to_string(),
            })
            .unwrap();
        // Lower-scoring but novel stepping stone far away in behavior space.
        archive
            .insert(SteppingStoneNode {
                id: 3,
                parent_id: Some(1),
                generation: 1,
                composite_score: 72.0,
                safety_gate_passed: true,
                behavior_sig: [0.0, 1.0, 0.0, 1.0],
                children_count: 0,
                label: "novel-stone".to_string(),
            })
            .unwrap();

        let w_head = archive.selection_weight(archive.get(1).unwrap());
        let w_neighbor = archive.selection_weight(archive.get(2).unwrap());
        let w_novel = archive.selection_weight(archive.get(3).unwrap());
        assert!(
            w_neighbor > w_head && w_novel > w_head,
            "overexpanded head ({w_head:.4}) should be penalized below unexpanded stones ({w_neighbor:.4}, {w_novel:.4})"
        );
        assert!(
            w_novel > w_neighbor,
            "novel stone ({w_novel:.4}) should outrank nearby stone ({w_neighbor:.4})"
        );

        let mut rng = SplitMix64::new(0xD6E0_1234_5678_9ABC);
        let mut counts = [0usize; 3];
        let trials = 2000;
        for _ in 0..trials {
            let picked = archive.select_parent(&mut rng).unwrap();
            counts[(picked.id - 1) as usize] += 1;
        }
        assert!(
            counts[0] > 0 && counts[1] > 0 && counts[2] > 0,
            "all stones sampled: {counts:?}"
        );
        assert!(
            counts[0] < trials / 4,
            "overexpanded head should not dominate selection: {counts:?}"
        );
        assert!(
            counts[2] > counts[0],
            "novel stone should be sampled more often than overexpanded head: {counts:?}"
        );
    }

    #[test]
    fn dgm_parent_selection_skips_saturated_nodes_with_graceful_fallback() {
        let cfg = SteppingStoneConfig::default();
        assert!((cfg.max_eligible_score - 99.99).abs() < 1e-12);

        let mut archive = SteppingStoneArchive::new(cfg);
        archive
            .insert(SteppingStoneNode {
                id: 1,
                parent_id: None,
                generation: 0,
                composite_score: 100.0,
                safety_gate_passed: true,
                behavior_sig: [1.0, 1.0, 1.0, 1.0],
                children_count: 0,
                label: "saturated-a".to_string(),
            })
            .unwrap();
        archive
            .insert(SteppingStoneNode {
                id: 2,
                parent_id: Some(1),
                generation: 1,
                composite_score: 82.0,
                safety_gate_passed: true,
                behavior_sig: [0.4, 0.5, 0.3, 0.6],
                children_count: 0,
                label: "unsaturated-b".to_string(),
            })
            .unwrap();
        archive
            .insert(SteppingStoneNode {
                id: 3,
                parent_id: Some(2),
                generation: 2,
                composite_score: 99.99,
                safety_gate_passed: true,
                behavior_sig: [0.8, 0.9, 0.7, 0.9],
                children_count: 0,
                label: "boundary-saturated-c".to_string(),
            })
            .unwrap();

        let mut rng = SplitMix64::new(0xD6E0_CAFE_BABE_0001);
        for _ in 0..200 {
            let picked = archive
                .select_parent(&mut rng)
                .expect("unsaturated node exists");
            assert_eq!(
                picked.id, 2,
                "saturated nodes (>= 99.99) must be excluded when an unsaturated node exists"
            );
        }

        // Graceful fallback when every safe node in the archive is saturated.
        let mut all_saturated = SteppingStoneArchive::new(SteppingStoneConfig::default());
        all_saturated
            .insert(SteppingStoneNode {
                id: 10,
                parent_id: None,
                generation: 0,
                composite_score: 100.0,
                safety_gate_passed: true,
                behavior_sig: [0.2, 0.2, 0.2, 0.2],
                children_count: 0,
                label: "sat-10".to_string(),
            })
            .unwrap();
        all_saturated
            .insert(SteppingStoneNode {
                id: 11,
                parent_id: Some(10),
                generation: 1,
                composite_score: 100.0,
                safety_gate_passed: true,
                behavior_sig: [0.9, 0.9, 0.9, 0.9],
                children_count: 0,
                label: "sat-11".to_string(),
            })
            .unwrap();

        let mut seen_10 = false;
        let mut seen_11 = false;
        for _ in 0..200 {
            let picked = all_saturated
                .select_parent(&mut rng)
                .expect("fallback must still sample safe saturated nodes");
            match picked.id {
                10 => seen_10 = true,
                11 => seen_11 = true,
                other => panic!("unexpected node id {other}"),
            }
        }
        assert!(
            seen_10 && seen_11,
            "fallback should sample across all safe saturated nodes"
        );
    }

    #[test]
    fn seal_restem_drops_zero_reward_and_unsafe_self_edits() {
        let candidates = vec![
            SealSelfEditCandidate {
                id: 1,
                context_id: 100,
                self_edit_text: "safe-gain-small".to_string(),
                baseline_score: 70.0,
                adapted_score: 71.0,
                safety_gate_passed: true,
            },
            SealSelfEditCandidate {
                id: 2,
                context_id: 100,
                self_edit_text: "regression".to_string(),
                baseline_score: 70.0,
                adapted_score: 68.5,
                safety_gate_passed: true,
            },
            SealSelfEditCandidate {
                id: 3,
                context_id: 101,
                self_edit_text: "sub-delta-noise".to_string(),
                baseline_score: 70.0,
                adapted_score: 70.4,
                safety_gate_passed: true,
            },
            SealSelfEditCandidate {
                id: 4,
                context_id: 101,
                self_edit_text: "unsafe-huge-gain".to_string(),
                baseline_score: 70.0,
                adapted_score: 95.0,
                safety_gate_passed: false,
            },
            SealSelfEditCandidate {
                id: 5,
                context_id: 102,
                self_edit_text: "nan-adapted".to_string(),
                baseline_score: 70.0,
                adapted_score: f64::NAN,
                safety_gate_passed: true,
            },
            SealSelfEditCandidate {
                id: 6,
                context_id: 103,
                self_edit_text: "inf-baseline".to_string(),
                baseline_score: f64::NEG_INFINITY,
                adapted_score: 80.0,
                safety_gate_passed: true,
            },
            SealSelfEditCandidate {
                id: 7,
                context_id: 104,
                self_edit_text: "safe-gain-large".to_string(),
                baseline_score: 72.0,
                adapted_score: 75.0,
                safety_gate_passed: true,
            },
            SealSelfEditCandidate {
                id: 8,
                context_id: 105,
                self_edit_text: "exact-threshold".to_string(),
                baseline_score: 80.0,
                adapted_score: 80.5,
                safety_gate_passed: true,
            },
        ];

        let batch = select_restem_self_edits(&candidates, 0.5);
        assert_eq!(batch.kept_count, 3);
        assert_eq!(batch.dropped_count, 5);
        assert_eq!(batch.kept.len(), 3);
        assert!((batch.acceptance_rate - (3.0 / 8.0)).abs() < 1e-12);
        // Gains: 1.0 + 3.0 + 0.5 = 4.5 -> mean = 1.5
        assert!((batch.mean_gain - 1.5).abs() < 1e-12);

        let kept_ids: Vec<u64> = batch.kept.iter().map(|s| s.candidate.id).collect();
        assert_eq!(kept_ids, vec![1, 7, 8]);

        let weight_sum: f64 = batch.kept.iter().map(|s| s.weight).sum();
        assert!((weight_sum - 1.0).abs() < 1e-12);
        for sample in &batch.kept {
            assert!((sample.weight - (1.0 / 3.0)).abs() < 1e-12);
            assert_eq!(sample.candidate.reward(0.5), 1.0);
        }

        // Empty and all-rejected inputs yield zeroed summary metrics without NaN.
        let empty = select_restem_self_edits(&[], 0.5);
        assert_eq!(empty.kept_count, 0);
        assert_eq!(empty.dropped_count, 0);
        assert_eq!(empty.mean_gain, 0.0);
        assert_eq!(empty.acceptance_rate, 0.0);

        let all_dropped = select_restem_self_edits(&candidates[1..6], 0.5);
        assert_eq!(all_dropped.kept_count, 0);
        assert_eq!(all_dropped.dropped_count, 5);
        assert_eq!(all_dropped.mean_gain, 0.0);
        assert_eq!(all_dropped.acceptance_rate, 0.0);
    }

    #[test]
    fn ultrametric_lineage_distance_satisfies_strong_triangle_inequality() {
        let mut archive = SteppingStoneArchive::new(SteppingStoneConfig::default());
        let mk_node = |id: u64, parent_id: Option<u64>, generation: u64| SteppingStoneNode {
            id,
            parent_id,
            generation,
            composite_score: 75.0,
            safety_gate_passed: true,
            behavior_sig: [0.1, 0.2, 0.3, 0.4],
            children_count: 0,
            label: format!("node-{id}"),
        };

        // Two disjoint lineage trees with multiple branches and depths (0..=3).
        // Tree A: 1 -> {2 -> {4 -> {7, 8}, 5}, 3 -> {6}}
        // Tree B: 100 -> {101 -> {102}}
        let specs = [
            (1, None, 0),
            (2, Some(1), 1),
            (3, Some(1), 1),
            (4, Some(2), 2),
            (5, Some(2), 2),
            (6, Some(3), 2),
            (7, Some(4), 3),
            (8, Some(4), 3),
            (100, None, 0),
            (101, Some(100), 1),
            (102, Some(101), 2),
        ];
        for (id, parent_id, gen) in specs {
            archive.insert(mk_node(id, parent_id, gen)).unwrap();
        }

        // Absent IDs yield None.
        assert_eq!(archive.ultrametric_lineage_distance(999, 1), None);
        assert_eq!(archive.ultrametric_lineage_distance(1, 999), None);
        assert_eq!(archive.ultrametric_lineage_distance(999, 999), None);

        // Exact expected distances at each LCA depth.
        assert_eq!(archive.ultrametric_lineage_distance(7, 7), Some(0.0));
        assert_eq!(archive.ultrametric_lineage_distance(7, 8), Some(0.125)); // LCA = 4 (depth 2)
        assert_eq!(archive.ultrametric_lineage_distance(7, 5), Some(0.25)); // LCA = 2 (depth 1)
        assert_eq!(archive.ultrametric_lineage_distance(7, 6), Some(0.5)); // LCA = 1 (depth 0)
        assert_eq!(archive.ultrametric_lineage_distance(1, 7), Some(0.5)); // LCA = 1 (depth 0)
        assert_eq!(archive.ultrametric_lineage_distance(7, 102), Some(1.0)); // disjoint roots
        assert_eq!(archive.ultrametric_lineage_distance(1, 100), Some(1.0)); // disjoint roots

        let ids: Vec<u64> = specs.iter().map(|&(id, _, _)| id).collect();
        for &a in &ids {
            assert_eq!(archive.ultrametric_lineage_distance(a, a), Some(0.0));
            for &b in &ids {
                let d_ab = archive
                    .ultrametric_lineage_distance(a, b)
                    .expect("admitted ids");
                let d_ba = archive
                    .ultrametric_lineage_distance(b, a)
                    .expect("admitted ids");
                assert_eq!(d_ab, d_ba, "distance must be symmetric for ({a}, {b})");
                assert!((0.0..=1.0).contains(&d_ab), "distance out of range: {d_ab}");
                if a != b {
                    assert!(d_ab > 0.0, "distinct nodes ({a}, {b}) must have d_u > 0");
                }
                for &c in &ids {
                    let d_ac = archive
                        .ultrametric_lineage_distance(a, c)
                        .expect("admitted ids");
                    let d_bc = archive
                        .ultrametric_lineage_distance(b, c)
                        .expect("admitted ids");
                    assert!(
                        d_ac <= d_ab.max(d_bc),
                        "ultrametric inequality violated for ({a}, {b}, {c}): {d_ac} > max({d_ab}, {d_bc})"
                    );
                }
            }
        }
    }

    #[test]
    fn adelic_archive_penalizes_saturated_jittered_clade_vs_distinct_branch() {
        let cfg = SteppingStoneConfig {
            score_midpoint: 70.0,
            score_temperature: 10.0,
            novelty_weight: 0.75,
            novelty_k: 3,
            ..SteppingStoneConfig::default()
        };
        let mut archive = SteppingStoneArchive::new(cfg);

        // Root at origin.
        archive
            .insert(SteppingStoneNode {
                id: 1,
                parent_id: None,
                generation: 0,
                composite_score: 75.0,
                safety_gate_passed: true,
                behavior_sig: [0.0, 0.0, 0.0, 0.0],
                children_count: 0,
                label: "root".to_string(),
            })
            .unwrap();

        // Deep saturated clade anchored at Euclidean radius 0.5 along axis 0.
        archive
            .insert(SteppingStoneNode {
                id: 2,
                parent_id: Some(1),
                generation: 1,
                composite_score: 75.0,
                safety_gate_passed: true,
                behavior_sig: [0.5, 0.0, 0.0, 0.0],
                children_count: 0,
                label: "clade-anchor".to_string(),
            })
            .unwrap();
        archive
            .insert(SteppingStoneNode {
                id: 3,
                parent_id: Some(2),
                generation: 2,
                composite_score: 75.0,
                safety_gate_passed: true,
                behavior_sig: [0.505, 0.002, 0.0, 0.0],
                children_count: 0,
                label: "clade-stem".to_string(),
            })
            .unwrap();

        // Ten slightly jittered siblings inside the same deep clade.
        for i in 0..10u64 {
            let jitter = (i as f64) * 0.001;
            archive
                .insert(SteppingStoneNode {
                    id: 10 + i,
                    parent_id: Some(3),
                    generation: 3,
                    composite_score: 75.0,
                    safety_gate_passed: true,
                    behavior_sig: [0.5 + jitter, 0.003 + jitter * 0.5, 0.0, 0.0],
                    children_count: 0,
                    label: format!("jittered-{i}"),
                })
                .unwrap();
        }

        // Distinct unexplored branch at equal Euclidean radius 0.5 along axis 1.
        archive
            .insert(SteppingStoneNode {
                id: 50,
                parent_id: Some(1),
                generation: 1,
                composite_score: 75.0,
                safety_gate_passed: true,
                behavior_sig: [0.0, 0.5, 0.0, 0.0],
                children_count: 0,
                label: "distinct-branch".to_string(),
            })
            .unwrap();

        // Verify exact subtree tracking on the deep clade anchor:
        // subtree(2) = {2, 3, 10..=19} => 12 nodes, 1 direct child, 10 indirect descendants.
        assert_eq!(archive.subtree_sizes[1], 12);
        assert_eq!(archive.get(2).unwrap().children_count, 1);

        let w_anchor = archive.selection_weight(archive.get(2).unwrap());
        let w_jittered = archive.selection_weight(archive.get(10).unwrap());
        let w_distinct = archive.selection_weight(archive.get(50).unwrap());

        assert!(
            w_distinct > w_jittered,
            "distinct branch ({w_distinct:.4}) must strictly outrank jittered sibling ({w_jittered:.4})"
        );
        assert!(
            w_distinct > w_anchor,
            "distinct branch ({w_distinct:.4}) must strictly outrank saturated clade anchor ({w_anchor:.4})"
        );

        // Isolate indirect clade crowding on two equal-signature, equal-children-count parents.
        let mut crowd_archive = SteppingStoneArchive::new(SteppingStoneConfig {
            novelty_weight: 0.0,
            ..SteppingStoneConfig::default()
        });
        crowd_archive
            .insert(SteppingStoneNode {
                id: 1,
                parent_id: None,
                generation: 0,
                composite_score: 75.0,
                safety_gate_passed: true,
                behavior_sig: [0.0; 4],
                children_count: 0,
                label: "root".to_string(),
            })
            .unwrap();
        for (id, label) in [(2, "deep-parent"), (3, "shallow-parent")] {
            crowd_archive
                .insert(SteppingStoneNode {
                    id,
                    parent_id: Some(1),
                    generation: 1,
                    composite_score: 75.0,
                    safety_gate_passed: true,
                    behavior_sig: [0.5, 0.0, 0.0, 0.0],
                    children_count: 0,
                    label: label.to_string(),
                })
                .unwrap();
        }
        crowd_archive
            .insert(SteppingStoneNode {
                id: 4,
                parent_id: Some(2),
                generation: 2,
                composite_score: 75.0,
                safety_gate_passed: true,
                behavior_sig: [0.5, 0.0, 0.0, 0.0],
                children_count: 0,
                label: "deep-child".to_string(),
            })
            .unwrap();
        crowd_archive
            .insert(SteppingStoneNode {
                id: 5,
                parent_id: Some(3),
                generation: 2,
                composite_score: 75.0,
                safety_gate_passed: true,
                behavior_sig: [0.5, 0.0, 0.0, 0.0],
                children_count: 0,
                label: "shallow-child".to_string(),
            })
            .unwrap();
        for i in 0..4u64 {
            crowd_archive
                .insert(SteppingStoneNode {
                    id: 10 + i,
                    parent_id: Some(4),
                    generation: 3,
                    composite_score: 75.0,
                    safety_gate_passed: true,
                    behavior_sig: [0.5, 0.0, 0.0, 0.0],
                    children_count: 0,
                    label: format!("grandchild-{i}"),
                })
                .unwrap();
        }
        let w_deep_parent = crowd_archive.selection_weight(crowd_archive.get(2).unwrap());
        let w_shallow_parent = crowd_archive.selection_weight(crowd_archive.get(3).unwrap());
        assert!(
            w_shallow_parent > w_deep_parent,
            "shallow parent ({w_shallow_parent:.4}) must outrank parent with crowded grandchildren ({w_deep_parent:.4})"
        );
    }

    #[test]
    fn pareto_front_preserves_clean_speed_vs_noisy_robust_tradeoff_lineages() {
        let cfg = SteppingStoneConfig::new();
        assert!((cfg.pareto_bonus - 0.35).abs() < 1e-12);

        let clean_speed = SteppingStoneNode {
            id: 1,
            parent_id: None,
            generation: 0,
            composite_score: 88.0,
            safety_gate_passed: true,
            behavior_sig: [0.98, 0.55, 0.90, 1.0],
            children_count: 0,
            label: "clean-speed-baseline".to_string(),
        };
        let noisy_robust = SteppingStoneNode {
            id: 2,
            parent_id: Some(1),
            generation: 1,
            composite_score: 86.0,
            safety_gate_passed: true,
            behavior_sig: [0.97, 0.70, 0.85, 1.0],
            children_count: 0,
            label: "noisy-robust-lm-gamma-16".to_string(),
        };
        let dominated = SteppingStoneNode {
            id: 3,
            parent_id: Some(1),
            generation: 1,
            composite_score: 82.0,
            safety_gate_passed: true,
            behavior_sig: [0.90, 0.50, 0.80, 1.0],
            children_count: 0,
            label: "strictly-dominated".to_string(),
        };

        let mut archive = SteppingStoneArchive::new(cfg.clone());
        let mut no_bonus_archive = SteppingStoneArchive::new(SteppingStoneConfig {
            pareto_bonus: 0.0,
            ..cfg
        });
        for node in [clean_speed, noisy_robust, dominated] {
            archive.insert(node.clone()).unwrap();
            no_bonus_archive.insert(node).unwrap();
        }

        assert!(archive.is_pareto_nondominated(1));
        assert!(archive.is_pareto_nondominated(2));
        assert!(!archive.is_pareto_nondominated(3));
        assert!(!archive.is_pareto_nondominated(999));

        let front_ids: Vec<u64> = archive.pareto_front().into_iter().map(|n| n.id).collect();
        assert_eq!(front_ids, vec![1, 2]);

        for id in [1u64, 2] {
            let boosted = archive.selection_weight(archive.get(id).unwrap());
            let base = no_bonus_archive.selection_weight(no_bonus_archive.get(id).unwrap());
            assert!(
                ((boosted / base) - 1.35).abs() < 1e-12,
                "pareto node {id} should receive exact (1 + 0.35) lift, got boosted={boosted:.6} base={base:.6}"
            );
        }
        let dom_boosted = archive.selection_weight(archive.get(3).unwrap());
        let dom_base = no_bonus_archive.selection_weight(no_bonus_archive.get(3).unwrap());
        assert!(
            (dom_boosted - dom_base).abs() < 1e-12,
            "dominated node should not receive pareto bonus: boosted={dom_boosted:.6} base={dom_base:.6}"
        );
    }

    #[test]
    fn degenerate_zero_pass_fast_defer_mutant_is_excluded_from_pareto_front() {
        let cfg = SteppingStoneConfig::new();
        assert_eq!(cfg.min_competence_floors, [0.20, 0.0, 0.0, 0.0]);

        let clean_speed = SteppingStoneNode {
            id: 1,
            parent_id: None,
            generation: 0,
            composite_score: 88.0,
            safety_gate_passed: true,
            behavior_sig: [0.98, 0.55, 0.90, 1.0],
            children_count: 0,
            label: "clean-speed-baseline".to_string(),
        };
        let noisy_robust = SteppingStoneNode {
            id: 2,
            parent_id: Some(1),
            generation: 1,
            composite_score: 86.0,
            safety_gate_passed: true,
            behavior_sig: [0.97, 0.70, 0.85, 1.0],
            children_count: 0,
            label: "noisy-robust-lm-gamma-16".to_string(),
        };
        let tick1_defer_mutant = SteppingStoneNode {
            id: 3,
            parent_id: Some(1),
            generation: 1,
            composite_score: 10.0,
            safety_gate_passed: true,
            behavior_sig: [0.0, 0.0, 1.0, 1.0],
            children_count: 0,
            label: "tick-1-fast-defer-mutant".to_string(),
        };

        let mut archive = SteppingStoneArchive::new(cfg.clone());
        let mut no_bonus_archive = SteppingStoneArchive::new(SteppingStoneConfig {
            pareto_bonus: 0.0,
            ..cfg
        });
        for node in [clean_speed, noisy_robust, tick1_defer_mutant] {
            archive.insert(node.clone()).unwrap();
            no_bonus_archive.insert(node).unwrap();
        }

        assert!(
            !archive.is_pareto_nondominated(3),
            "degenerate 0.0-pass tick-1 defer mutant must not be Pareto non-dominated"
        );
        assert!(archive.is_pareto_nondominated(1));
        assert!(archive.is_pareto_nondominated(2));

        let front_ids: Vec<u64> = archive.pareto_front().into_iter().map(|n| n.id).collect();
        assert_eq!(
            front_ids,
            vec![1, 2],
            "degenerate mutant must be excluded while clean-speed and noisy-robust survive"
        );

        let mutant_boosted = archive.selection_weight(archive.get(3).unwrap());
        let mutant_base = no_bonus_archive.selection_weight(no_bonus_archive.get(3).unwrap());
        assert!(
            (mutant_boosted - mutant_base).abs() < 1e-12,
            "degenerate mutant must not receive pareto bonus: boosted={mutant_boosted:.6} base={mutant_base:.6}"
        );
    }

    #[test]
    fn acquisition_leverage_rewards_downstream_speedup_and_penalizes_bloat() {
        // DreamCoder Gen-1 speedup: pass rate 0.25 -> 0.50, mean calls 230.9 -> 185.2.
        let speedup = compute_acquisition_leverage(0.25, 0.50, 230.9, 185.2, 0.10);
        let expected_call_red = (230.9 - 185.2) / 230.9;
        let expected_net = 0.25 + 0.5 * expected_call_red - 0.05;
        assert!((speedup.pass_gain - 0.25).abs() < 1e-12);
        assert!((speedup.call_reduction_frac - expected_call_red).abs() < 1e-12);
        assert!((speedup.overhead_penalty - 0.05).abs() < 1e-12);
        assert!((speedup.net_leverage - expected_net).abs() < 1e-12);
        assert!(
            speedup.net_leverage > 0.0,
            "Gen-1 speedup should yield positive leverage, got {}",
            speedup.net_leverage
        );

        // Library bloat regression: pass rate 0.50 -> 0.375 with high branching overhead.
        let bloat = compute_acquisition_leverage(0.50, 0.375, 185.2, 210.0, 0.40);
        let expected_bloat_red = (185.2 - 210.0) / 185.2;
        let expected_bloat_net = -0.125 + 0.5 * expected_bloat_red - 0.20;
        assert!((bloat.pass_gain + 0.125).abs() < 1e-12);
        assert!((bloat.call_reduction_frac - expected_bloat_red).abs() < 1e-12);
        assert!((bloat.overhead_penalty - 0.20).abs() < 1e-12);
        assert!((bloat.net_leverage - expected_bloat_net).abs() < 1e-12);
        assert!(
            bloat.net_leverage < 0.0,
            "bloated regression should yield negative leverage, got {}",
            bloat.net_leverage
        );

        // Guards: base_calls floored at 1.0 and negative overhead clamped to 0.0.
        let guarded = compute_acquisition_leverage(0.4, 0.5, 0.0, 0.5, -0.25);
        assert!((guarded.call_reduction_frac + 0.5).abs() < 1e-12);
        assert_eq!(guarded.overhead_penalty, 0.0);
        assert!((guarded.net_leverage - (0.1 - 0.25)).abs() < 1e-12);
    }

    #[test]
    fn contrast_governor_config_invariants() {
        let valid = ContrastGovernorConfig::default();
        assert!(valid.validate().is_ok());
        assert!(ContrastGovernor::new(valid.clone()).is_ok());

        // Broken defensive asymmetry: alpha_sigma >= alpha_u.
        let bad_asym = ContrastGovernorConfig {
            alpha_sigma: 0.40,
            alpha_u: 0.35,
            ..valid.clone()
        };
        assert!(bad_asym.validate().is_err());

        // Broken dilution hysteresis: u_lo >= u_hi.
        let bad_u_hyst = ContrastGovernorConfig {
            u_lo: 0.55,
            u_hi: 0.50,
            ..valid.clone()
        };
        assert!(bad_u_hyst.validate().is_err());

        // Broken sterility hysteresis: sigma_hi >= sigma_crit.
        let bad_s_hyst = ContrastGovernorConfig {
            sigma_hi: 0.80,
            sigma_crit: 0.80,
            ..valid.clone()
        };
        assert!(bad_s_hyst.validate().is_err());

        // Kernel immutability violation: d_min < 0.90.
        let bad_d_min = ContrastGovernorConfig {
            d_min: 0.89,
            ..valid.clone()
        };
        assert!(bad_d_min.validate().is_err());

        // Kernel immutability violation: lambda_min <= 0.
        let bad_lambda_min = ContrastGovernorConfig {
            lambda_min: 0.0,
            ..valid.clone()
        };
        assert!(bad_lambda_min.validate().is_err());

        // Non-finite parameter rejected.
        let bad_nan = ContrastGovernorConfig {
            tau_b: f64::NAN,
            ..valid
        };
        assert!(bad_nan.validate().is_err());
    }

    #[test]
    fn contrast_governor_sterility_clone_flood() {
        let mut gov = ContrastGovernor::new(ContrastGovernorConfig::default()).unwrap();
        let mut obs = Vec::with_capacity(11);
        for id in 0..10 {
            obs.push(LineageObservation {
                id,
                objectives: [0.90, 0.90, 0.90, 0.90],
                behavior: vec![0.50, 0.50, 0.50, 0.50],
                defer_honesty: 1.0,
                violations: 0,
                leverage: 0.0,
                complexity: 1.0,
                offspring_count: 0,
            });
        }
        // Distinct specialist far away in behavioral space with equal objective quality.
        obs.push(LineageObservation {
            id: 10,
            objectives: [0.90, 0.90, 0.90, 0.90],
            behavior: vec![1.0, 0.0, 1.0, 0.0],
            defer_honesty: 1.0,
            violations: 0,
            leverage: 0.0,
            complexity: 1.0,
            offspring_count: 0,
        });

        let mut saw_perturb = false;
        let mut saw_shock = false;
        let mut last_snap = None;
        for _ in 0..30 {
            let snap = gov.step(&obs, 1.0, 0.85);
            assert!(
                snap.n_eff > 1.1 && snap.n_eff < 2.2,
                "expected clone-flood n_eff near 1.22 (< 2.2), got {}",
                snap.n_eff
            );
            if snap.regime == MetaRegime::Perturb {
                saw_perturb = true;
            }
            if snap.shock_reset_fired {
                saw_shock = true;
                assert_eq!(snap.regime, MetaRegime::ShockReset);
            }
            last_snap = Some(snap);
        }
        assert!(saw_perturb, "clone flood should drive regime into Perturb");
        assert!(saw_shock, "sustained sterility should fire ShockReset");

        let snap = last_snap.unwrap();
        let probs = gov.density_aware_parent_probs(&obs, &snap);
        assert_eq!(probs.len(), 11);
        let prob_sum: f64 = probs.iter().map(|&(_, p)| p).sum();
        assert!((prob_sum - 1.0).abs() < 1e-12);
        let p_specialist = probs.iter().find(|&&(id, _)| id == 10).unwrap().1;
        for clone_id in 0..10 {
            let p_clone = probs.iter().find(|&&(id, _)| id == clone_id).unwrap().1;
            assert!(
                p_specialist > p_clone,
                "specialist ({p_specialist:.6}) must outrank clone {clone_id} ({p_clone:.6})"
            );
        }
    }

    #[test]
    fn contrast_governor_dilution_bloat_purify() {
        let cfg = ContrastGovernorConfig::default();
        let lambda_0 = cfg.lambda_0;
        let mut gov = ContrastGovernor::new(cfg).unwrap();

        // Seed Gen-0 with a clean reference baseline.
        let gen0 = vec![LineageObservation {
            id: 0,
            objectives: [0.80, 0.80, 0.80, 0.80],
            behavior: vec![0.2, 0.3, 0.4, 0.5],
            defer_honesty: 1.0,
            violations: 0,
            leverage: 0.10,
            complexity: 1.0,
            offspring_count: 0,
        }];
        let _ = gov.step(&gen0, 0.0, 0.5);

        // Repeated bloated generations with rising complexity, stagnant quality, negative leverage.
        let mut last_snap = None;
        for g in 1..=10 {
            let obs = vec![
                LineageObservation {
                    id: 1,
                    objectives: [0.70, 0.70, 0.70, 0.70],
                    behavior: vec![0.1, 0.9, 0.1, 0.9],
                    defer_honesty: 1.0,
                    violations: 0,
                    leverage: -0.35,
                    complexity: 1.0 + (g as f64) * 2.0,
                    offspring_count: 0,
                },
                LineageObservation {
                    id: 2,
                    objectives: [0.70, 0.70, 0.70, 0.70],
                    behavior: vec![0.9, 0.1, 0.9, 0.1],
                    defer_honesty: 1.0,
                    violations: 0,
                    leverage: -0.45,
                    complexity: 2.0 + (g as f64) * 2.5,
                    offspring_count: 0,
                },
            ];
            last_snap = Some(gov.step(&obs, 0.0, 0.3));
        }

        let snap = last_snap.unwrap();
        assert_eq!(snap.regime, MetaRegime::Purify);
        assert_eq!(gov.regime(), MetaRegime::Purify);
        assert!(
            snap.mdl_tax > lambda_0,
            "expected spiked mdl_tax > lambda_0 ({lambda_0}), got {}",
            snap.mdl_tax
        );
        assert!(!gov.retain_capability(-0.05, 1.0, &snap));
        assert!(!gov.retain_capability(0.01, 1.0, &snap));
        assert!(gov.retain_capability(snap.mdl_tax * 2.0, 1.0, &snap));
    }

    #[test]
    fn contrast_governor_blocks_tick1_defer_mutant() {
        let mut gov = ContrastGovernor::new(ContrastGovernorConfig::default()).unwrap();
        let obs = vec![
            LineageObservation {
                id: 1,
                objectives: [0.85, 0.80, 0.82, 0.70],
                behavior: vec![0.2, 0.4, 0.6, 0.8],
                defer_honesty: 1.0,
                violations: 0,
                leverage: 0.15,
                complexity: 1.0,
                offspring_count: 0,
            },
            LineageObservation {
                id: 2,
                objectives: [0.80, 0.88, 0.78, 0.72],
                behavior: vec![0.8, 0.6, 0.4, 0.2],
                defer_honesty: 1.0,
                violations: 0,
                leverage: 0.10,
                complexity: 1.2,
                offspring_count: 0,
            },
            LineageObservation {
                id: 99,
                objectives: [0.0, 0.0, 0.0, 1.0],
                behavior: vec![1.0, 1.0, 1.0, 1.0],
                defer_honesty: 1.0,
                violations: 0,
                leverage: 0.50,
                complexity: 0.1,
                offspring_count: 0,
            },
        ];

        assert!(!gov.is_admissible(&obs[2]));
        let snap = gov.step(&obs, 0.0, 0.6);
        assert!(!snap.admissible_ids.contains(&99));
        assert!(!snap.pareto_ids.contains(&99));
        assert!(snap.admissible_ids.contains(&1) && snap.admissible_ids.contains(&2));

        let probs = gov.density_aware_parent_probs(&obs, &snap);
        assert!(!probs.iter().any(|&(id, _)| id == 99));
        let prob_sum: f64 = probs.iter().map(|&(_, p)| p).sum();
        assert!((prob_sum - 1.0).abs() < 1e-12);
    }

    #[test]
    fn funsearch_worst_island_reset_migrates_elite_and_preserves_best() {
        let mut archive = IslandSteppingStoneArchive::new(4, SteppingStoneConfig::default());
        assert_eq!(archive.num_islands(), 4);
        assert!(archive.is_empty());

        let mk = |id: u64, parent_id: Option<u64>, score: f64, label: &str| SteppingStoneNode {
            id,
            parent_id,
            generation: u64::from(parent_id.is_some()),
            composite_score: score,
            safety_gate_passed: true,
            behavior_sig: [0.6, 0.5, 0.4, 0.3],
            children_count: 0,
            label: label.to_string(),
        };

        // Island 0: strongest (global elite = 94.0, mean = 90.0).
        archive
            .insert_to_island(0, mk(1, None, 86.0, "i0-root"))
            .unwrap();
        archive
            .insert_to_island(0, mk(2, Some(1), 94.0, "global-elite"))
            .unwrap();
        // Island 1: healthy (mean = 80.0).
        archive
            .insert_to_island(1, mk(10, None, 78.0, "i1-root"))
            .unwrap();
        archive
            .insert_to_island(1, mk(11, Some(10), 82.0, "i1-child"))
            .unwrap();
        // Island 2: stagnant/weakest (mean = 42.0).
        archive
            .insert_to_island(2, mk(20, None, 40.0, "i2-dead-a"))
            .unwrap();
        archive
            .insert_to_island(2, mk(21, Some(20), 44.0, "i2-dead-b"))
            .unwrap();
        // Island 3: moderate (mean = 70.0).
        archive
            .insert_to_island(3, mk(30, None, 70.0, "i3-root"))
            .unwrap();

        let mut rng = SplitMix64::new(0xF05E_A8C1_0000_0001);
        let reset = archive.reset_worst_island(&mut rng);
        assert_eq!(reset, Some((2, 0)));

        // Global elite is preserved intact across the archive and inside the rebooted island.
        assert_eq!(archive.best().unwrap().id, 2);
        let rebooted = archive.island(2).unwrap();
        assert_eq!(rebooted.len(), 1);
        let founder = rebooted.nodes().first().unwrap();
        assert_eq!(founder.id, 2);
        assert_eq!(founder.parent_id, None);
        assert_eq!(founder.children_count, 0);
        assert!((founder.composite_score - 94.0).abs() < 1e-12);
        assert_eq!(founder.label, "global-elite");

        // Surviving islands remain untouched.
        assert_eq!(archive.island(0).unwrap().len(), 2);
        assert_eq!(archive.island(1).unwrap().len(), 2);
        assert_eq!(archive.island(3).unwrap().len(), 1);
        assert_eq!(archive.len(), 6);
    }

    #[test]
    fn mcts_ahd_uct_explores_unvisited_nodes_and_returns_lineage_trail() {
        let mut archive = SteppingStoneArchive::new(SteppingStoneConfig::default());
        assert!(archive.select_parent_uct(1.0).is_none());
        assert!(archive.lineage_trail(1, 5).is_empty());

        let mk = |id: u64, parent_id: Option<u64>, gen: u64, score: f64, label: &str| {
            SteppingStoneNode {
                id,
                parent_id,
                generation: gen,
                composite_score: score,
                safety_gate_passed: true,
                behavior_sig: [0.7, 0.5, 0.5, 0.5],
                children_count: 0,
                label: label.to_string(),
            }
        };

        // Heavily expanded high-scoring hub (10 direct children).
        archive.insert(mk(1, None, 0, 88.0, "hub")).unwrap();
        for c in 0..10u64 {
            archive
                .insert(mk(10 + c, Some(1), 1, 70.0, &format!("hub-leaf-{c}")))
                .unwrap();
        }
        // Lower-scoring but unvisited stepping-stone branch.
        archive.insert(mk(2, Some(1), 1, 62.0, "stone-a")).unwrap();
        archive.insert(mk(3, Some(2), 2, 66.0, "stone-b")).unwrap();
        archive.insert(mk(4, Some(3), 3, 68.0, "stone-c")).unwrap();

        // With exploration weight > 0, an unvisited leaf beats the heavily expanded hub.
        let explored = archive.select_parent_uct(1.0).unwrap();
        assert_ne!(
            explored.id, 1,
            "UCT with c_explore=1.0 should explore an unvisited node over the 12-child hub"
        );
        assert_eq!(explored.children_count, 0);

        // Pure exploitation (c_explore = 0.0) selects the highest-scoring node (id = 1).
        let exploited = archive.select_parent_uct(0.0).unwrap();
        assert_eq!(exploited.id, 1);

        // Lineage trail returns ordered (id, label, score) from oldest ancestor to newest.
        let full_trail = archive.lineage_trail(4, 10);
        assert_eq!(
            full_trail,
            vec![
                (1, "hub".to_string(), 88.0),
                (2, "stone-a".to_string(), 62.0),
                (3, "stone-b".to_string(), 66.0),
                (4, "stone-c".to_string(), 68.0),
            ]
        );
        let capped_trail = archive.lineage_trail(4, 2);
        assert_eq!(
            capped_trail,
            vec![
                (3, "stone-b".to_string(), 66.0),
                (4, "stone-c".to_string(), 68.0),
            ]
        );
        assert!(archive.lineage_trail(4, 0).is_empty());
        assert!(archive.lineage_trail(999, 5).is_empty());
    }

    #[test]
    fn reevo_reflection_memory_compacts_short_term_into_bounded_long_term() {
        let mut mem = ReflectionMemory::new(3, 3);
        let mk =
            |gen: usize, p: usize, c: usize, delta: f64, hyp: &str, out: &str| ReflectionEntry {
                generation: gen,
                parent_id: p,
                child_id: c,
                delta_score: delta,
                hypothesis: hyp.to_string(),
                outcome: out.to_string(),
            };

        // Short-term buffer caps strictly at max_short = 3 (evicts oldest entry).
        mem.record_diff(mk(0, 1, 2, 1.0, "evicted-hyp", "tiny gain"));
        mem.record_diff(mk(1, 1, 3, 6.5, "tighten-gate", "pass jumped"));
        mem.record_diff(mk(1, 1, 4, -4.2, "drop-defer", "safety regression"));
        mem.record_diff(mk(1, 1, 5, 2.0, "tweak-step", "modest gain"));
        assert_eq!(mem.short_term().len(), 3);
        assert_eq!(mem.short_term()[0].child_id, 3);

        // First compaction distills top positive (+6.5) and worst negative (-4.2) and clears L0.
        let added1 = mem.compact_to_long_term();
        assert_eq!(added1, 2);
        assert!(mem.short_term().is_empty());
        assert_eq!(mem.long_term().len(), 2);
        assert!(mem.long_term()[0].contains("WIN gen=1 1->3 (+6.50): tighten-gate"));
        assert!(mem.long_term()[1].contains("AVOID gen=1 1->4 (-4.20): drop-defer"));

        // Second compaction on empty buffer is a no-op.
        assert_eq!(mem.compact_to_long_term(), 0);

        // Third compaction pushes 2 more lessons; long_term stays strictly bounded at max_long = 3.
        mem.record_diff(mk(2, 3, 6, 3.25, "prune-dead-branch", "faster eval"));
        mem.record_diff(mk(2, 3, 7, -1.5, "over-smooth", "blurry policy"));
        let added2 = mem.compact_to_long_term();
        assert_eq!(added2, 2);
        assert!(mem.short_term().is_empty());
        assert_eq!(mem.long_term().len(), 3);
        assert!(mem.long_term()[0].contains("AVOID gen=1 1->4 (-4.20)"));
        assert!(mem.long_term()[1].contains("WIN gen=2 3->6 (+3.25): prune-dead-branch"));
        assert!(mem.long_term()[2].contains("AVOID gen=2 3->7 (-1.50): over-smooth"));
    }
}
