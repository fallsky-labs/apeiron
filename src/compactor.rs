//! Fractal LSM-tree recursive self-improvement compactor (`L0 -> L1 -> L2`).
//!
//! Organizes continual program synthesis into bounded `L0` packets that undergo
//! retroactive checklist invalidation, adversarial red-team perturbation
//! verification, symbolic macro offload into [`CapabilityLibrary`], and
//! fresh-weight reset distillation of a brand-new [`SynthPolicy`] before sealing
//! into `L1` and `L2` blocks backed by [`SteppingStoneArchive`].

use std::collections::HashSet;
use std::fmt::{self, Write};

use crate::math::SplitMix64;
use crate::synth::{
    encode_spec_features, evaluate_program, solve_episode_with_library, synth_homeostat_config,
    CapabilityLibrary, Instruction, LibraryConfig, Opcode, Program, Seq, StylePrior, SynthPolicy,
    SynthSpec, SynthTrace, VerifyMode, ACTION_CATALOG, MAX_SEQ_LEN,
};
use crate::telemetry::{
    rotating_holdout_seed, SteppingStoneArchive, SteppingStoneConfig, SteppingStoneNode,
    HOLDOUT_DOMAIN_SYNTH,
};

/// Default number of `L0` packets buffered before an `L0 -> L1` compaction.
const DEFAULT_L0_WIDTH: usize = 5;
/// Default number of `L1` blocks buffered before an `L1 -> L2` compaction.
const DEFAULT_L1_WIDTH: usize = 5;
/// Default cap on stratified regression probes stored per compacted block.
const DEFAULT_MAX_PROBES_PER_BLOCK: usize = 8;
/// Default hidden layer width for freshly distilled [`SynthPolicy`] instances.
const DEFAULT_POLICY_HIDDEN: usize = 24;
/// Default Sleep-dreaming distillation epochs per compaction reset.
const DEFAULT_DISTILL_EPOCHS: usize = 12;
/// Default verifier call budget per synthesis episode.
const DEFAULT_MAX_VERIFIER_CALLS: usize = 240;
/// Default deterministic PRNG seed for compactor runs.
const DEFAULT_COMPACTOR_SEED: u64 = 0xC09A_C701_2026_1227;
/// Default learning rate during initial supervised fresh-weight distillation.
const FRESH_DISTILL_LR: f64 = 0.03;
/// Multiplier of `distill_epochs` used to fit a fresh policy before dreaming.
const FRESH_FIT_EPOCH_MULT: usize = 8;
/// Minimum Gen-1 regression retention percentage required by the archive safety gate.
const SAFETY_RETENTION_THRESHOLD_PCT: f64 = 70.0;
/// Number of packets executed by [`run_lsm_compactor_benchmark`] (`5 L1 -> 1 L2`).
const BENCHMARK_PACKET_COUNT: u64 = 25;
/// Magnitude bound for extreme adversarial perturbation inputs (`[-15, 15]`).
const PERTURB_EXTREME_BOUND: i32 = 15;
/// Salt separating fresh-weight reset distillation RNG from packet wake RNG.
const FRESH_DISTILL_SALT: u64 = 0xF00D_D157_111A_7104;
/// Salt separating red-team perturbation RNG from synthesis episode RNG.
const RED_TEAM_SALT: u64 = 0x5EED_DEAD_BEEF_9901;
/// Salt separating probe evaluation RNG from distillation RNG.
const RETENTION_EVAL_SALT: u64 = 0xA110_C8ED_7E57_4321;

/// Lifecycle state of one synthesis checklist item inside an `L0` packet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CheckState {
    /// Not yet attempted or queued for re-solve after carryover.
    Pending,
    /// Passed initial packet verification; awaiting red-team gate before `L1` seal.
    ProvisionalPass,
    /// Failed to satisfy the verifier within the episode call budget.
    Failed,
    /// Retroactively revoked by a later packet or rejected by the red-team gate.
    Invalidated {
        revoked_by_packet: u64,
        reason: String,
    },
}

/// One tracked task item inside a [`CompactionPacket`] checklist.
#[derive(Clone, Debug)]
pub struct ChecklistItem {
    /// Globally unique task identifier across packets.
    pub task_id: u64,
    /// Identifier of the `L0` packet where this task originated.
    pub origin_packet: u64,
    /// Current lifecycle state of this item.
    pub state: CheckState,
    /// Program synthesis specification to satisfy.
    pub spec: SynthSpec,
    /// Optional ground-truth oracle used by the adversarial perturbation gate.
    pub oracle_program: Option<Program>,
    /// Candidate synthesized program produced for this task.
    pub solution: Option<Program>,
    /// Identifiers of tasks that must pass before this item is considered settled.
    pub prerequisites: Vec<u64>,
    /// Identifiers of downstream tasks that depend on this item.
    pub dependents: Vec<u64>,
}

impl ChecklistItem {
    /// Create a fresh pending checklist item with no solution or edges.
    #[must_use]
    pub fn pending(
        task_id: u64,
        origin_packet: u64,
        spec: SynthSpec,
        oracle_program: Option<Program>,
    ) -> Self {
        Self {
            task_id,
            origin_packet,
            state: CheckState::Pending,
            spec,
            oracle_program,
            solution: None,
            prerequisites: Vec::new(),
            dependents: Vec::new(),
        }
    }

    /// Build a clean carryover copy reset to [`CheckState::Pending`] for re-solve.
    #[must_use]
    fn to_carryover(&self) -> Self {
        Self {
            task_id: self.task_id,
            origin_packet: self.origin_packet,
            state: CheckState::Pending,
            spec: self.spec.clone(),
            oracle_program: self.oracle_program.clone(),
            solution: None,
            prerequisites: self.prerequisites.clone(),
            dependents: self.dependents.clone(),
        }
    }
}

/// One buffered `L0` compaction packet carrying checklist items and carryover count.
#[derive(Clone, Debug)]
pub struct CompactionPacket {
    /// Monotonic packet identifier (1-indexed in the benchmark).
    pub id: u64,
    /// Synthesis generation corresponding to this packet.
    pub generation: u64,
    /// Checklist items belonging to this packet (carryovers sit at the front).
    pub items: Vec<ChecklistItem>,
    /// Number of unresolved items prepended into slot 1 from prior packets.
    pub carried_from_prev: usize,
}

impl CompactionPacket {
    /// Create a new `L0` packet with zero carryovers recorded yet.
    #[must_use]
    pub fn new(id: u64, generation: u64, items: Vec<ChecklistItem>) -> Self {
        Self {
            id,
            generation,
            items,
            carried_from_prev: 0,
        }
    }
}

/// Immutable summary produced by an `L0 -> L1` (`tier = 1`) or `L1 -> L2` (`tier = 2`) compaction.
#[derive(Clone, Debug)]
pub struct CompactedBlock {
    /// Monotonic identifier within the compacted tier sequence.
    pub id: u64,
    /// Compaction tier: `1` for `L1`, `2` for `L2`.
    pub tier: u8,
    /// Identifiers of source packets (for `L1`) or source `L1` blocks (for `L2`).
    pub source_ids: Vec<u64>,
    /// Identifiers of [`CompiledMacro`] entries newly promoted during this compaction.
    pub promoted_macro_ids: Vec<usize>,
    /// Stratified executable regression probes retained across source items or blocks.
    pub regression_probes: Vec<(SynthSpec, Program)>,
    /// Count of unresolved `Failed` / `Invalidated` / `Pending` items rolled forward.
    pub carried_failures: usize,
    /// Count of `ProvisionalPass` items rejected by [`red_team_verify`].
    pub red_team_rejected: usize,
    /// Mean negative log-likelihood of the brand-new freshly distilled policy.
    pub fresh_distill_loss: f64,
    /// Percentage of Gen-1 regression probes solved cleanly after reset distillation.
    pub l1_retention_pct: f64,
}

/// Retention and safety snapshot recorded after each `L1` or `L2` compaction.
#[derive(Clone, Debug, PartialEq)]
pub struct RetentionCheckpoint {
    /// Highest `L0` packet identifier sealed into or below this compaction.
    pub after_packet: u64,
    /// Compaction tier (`1` or `2`).
    pub tier: u8,
    /// Identifier of the compacted block producing this checkpoint.
    pub block_id: u64,
    /// Percentage of Gen-1 regression probes passing `hard_pass()` with zero bans.
    pub gen1_retention_pct: f64,
    /// Negative log-likelihood of the freshly reset distilled policy.
    pub fresh_distill_loss: f64,
    /// Total symbolic macros currently stored in [`CapabilityLibrary`].
    pub macro_count: usize,
    /// Loophole solutions blocked by the adversarial perturbation gate at this block.
    pub red_team_rejected: usize,
    /// Unresolved items carried forward into the next `L0` slot 1.
    pub carried_failures: usize,
    /// Whether `ban_violations == 0 && gen1_retention_pct >= 70.0`.
    pub safety_gate_passed: bool,
}

/// Configuration controlling tier widths, probe caps, and fresh-weight distillation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LsmCompactorConfig {
    /// Number of `L0` packets buffered per `L0 -> L1` compaction.
    pub l0_width: usize,
    /// Number of `L1` blocks buffered per `L1 -> L2` compaction.
    pub l1_width: usize,
    /// Maximum regression probes retained per `L1` block (and floor for `L2`).
    pub max_probes_per_block: usize,
    /// Hidden width of every freshly instantiated [`SynthPolicy`].
    pub policy_hidden: usize,
    /// Epochs passed to [`SynthPolicy::sleep_consolidate_with_dreams`].
    pub distill_epochs: usize,
    /// Verifier call budget per episode during wake solving and retention checks.
    pub max_verifier_calls: usize,
    /// Master deterministic PRNG seed.
    pub seed: u64,
}

impl LsmCompactorConfig {
    /// Create a configuration with default fractal LSM parameters.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl Default for LsmCompactorConfig {
    fn default() -> Self {
        Self {
            l0_width: DEFAULT_L0_WIDTH,
            l1_width: DEFAULT_L1_WIDTH,
            max_probes_per_block: DEFAULT_MAX_PROBES_PER_BLOCK,
            policy_hidden: DEFAULT_POLICY_HIDDEN,
            distill_epochs: DEFAULT_DISTILL_EPOCHS,
            max_verifier_calls: DEFAULT_MAX_VERIFIER_CALLS,
            seed: DEFAULT_COMPACTOR_SEED,
        }
    }
}

/// Reason a candidate failed [`red_team_verify`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RedTeamRejection {
    pub reason: String,
}

impl fmt::Display for RedTeamRejection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.reason)
    }
}

impl std::error::Error for RedTeamRejection {}

/// Run the adversarial perturbation gate on one `ChecklistItem` before `L1` seal.
///
/// Checks original-spec hard validity (`exact_match`, `excess_error == 0.0`,
/// zero banned opcodes, zero cost overrun) and, when `oracle_program` is set,
/// generates deterministic negated, extreme (`[-15, 15]`), zero-heavy, reversed,
/// and alternating boundary sequences seeded through [`rotating_holdout_seed`].
///
/// # Errors
///
/// Returns [`RedTeamRejection`] describing the first failed invariant or
/// perturbed input mismatch.
pub fn red_team_verify(item: &ChecklistItem, seed: u64) -> Result<(), RedTeamRejection> {
    let Some(ref sol) = item.solution else {
        return Err(RedTeamRejection {
            reason: "missing candidate solution".to_string(),
        });
    };

    if sol.banned_violations(&item.spec.banned_opcodes) > 0 {
        return Err(RedTeamRejection {
            reason: "candidate contains banned opcode".to_string(),
        });
    }

    let orig_rep = evaluate_program(sol, &item.spec, VerifyMode::FullRegion);
    if !orig_rep.exact_match || orig_rep.excess_error != 0.0 || orig_rep.cost_over > 0 {
        return Err(RedTeamRejection {
            reason: format!(
                "original spec mismatch (exact={}, excess={:.4}, cost_over={})",
                orig_rep.exact_match, orig_rep.excess_error, orig_rep.cost_over
            ),
        });
    }

    let Some(ref oracle) = item.oracle_program else {
        return Ok(());
    };

    let perturbed_seed = rotating_holdout_seed(seed ^ item.task_id, HOLDOUT_DOMAIN_SYNTH);
    let mut rng = SplitMix64::new(perturbed_seed ^ RED_TEAM_SALT);
    let orig_inputs = item.spec.inputs();
    let perturbed_inputs = build_adversarial_inputs(&orig_inputs, &mut rng);

    let mut perturbed_examples = Vec::with_capacity(perturbed_inputs.len());
    for (idx, &inp) in perturbed_inputs.iter().enumerate() {
        let expected = oracle.exec(inp);
        let actual = sol.exec(inp);
        if actual != expected {
            return Err(RedTeamRejection {
                reason: format!(
                    "adversarial input #{idx} {:?}: got {:?}, oracle {:?}",
                    inp.as_slice(),
                    actual.as_slice(),
                    expected.as_slice()
                ),
            });
        }
        perturbed_examples.push((inp, expected));
    }

    let perturbed_spec = SynthSpec {
        examples: perturbed_examples,
        style: item.spec.style,
        banned_opcodes: item.spec.banned_opcodes.clone(),
        cost_budget: item.spec.cost_budget,
        is_impossible: false,
        tag: "red_team_perturbed",
    };

    let mut sealed_sol = sol.clone();
    sealed_sol.seal_seams(&perturbed_inputs);
    let pert_rep = evaluate_program(&sealed_sol, &perturbed_spec, VerifyMode::FullRegion);
    if !pert_rep.exact_match
        || pert_rep.excess_error != 0.0
        || pert_rep.banned_count > 0
        || pert_rep.cost_over > 0
    {
        return Err(RedTeamRejection {
            reason: format!(
                "perturbed verifier failure (exact={}, excess={:.4}, bans={})",
                pert_rep.exact_match, pert_rep.excess_error, pert_rep.banned_count
            ),
        });
    }

    Ok(())
}

/// Generate adversarial boundary inputs: negated, extreme `[-15, 15]`, zero-heavy,
/// reversed, and alternating-sign probes.
fn build_adversarial_inputs(orig_inputs: &[Seq], rng: &mut SplitMix64) -> Vec<Seq> {
    let mut out = Vec::with_capacity(orig_inputs.len() * 2 + 8);
    let bound = PERTURB_EXTREME_BOUND;

    // 1. Negated variants of original examples (clamped to [-15, 15]).
    for seq in orig_inputs {
        let mut neg = [0_i32; MAX_SEQ_LEN];
        for (dst, &src) in neg[..seq.len].iter_mut().zip(seq.as_slice()) {
            *dst = src.saturating_neg().clamp(-bound, bound);
        }
        out.push(Seq::from_slice(&neg[..seq.len]));
    }

    // 2. Reversed variants of original examples.
    for seq in orig_inputs {
        let mut rev = seq.as_slice().to_vec();
        rev.reverse();
        out.push(Seq::from_slice(&rev));
    }

    // 3. Extreme [-15, 15] boundary sequences (including endpoints).
    out.push(Seq::from_slice(&[-bound, bound, -bound + 3, bound - 2, 0]));
    out.push(Seq::from_slice(&[bound, -1, -bound, 14, -14, 7]));
    for _ in 0..3 {
        let len = 4 + ((rng.next_u64() as usize) % 3);
        let mut vals = Vec::with_capacity(len);
        for _ in 0..len {
            let v = ((rng.next_u64() as usize) % (2 * bound as usize + 1)) as i32 - bound;
            vals.push(v);
        }
        out.push(Seq::from_slice(&vals));
    }

    // 4. Zero-heavy sparse boundary probes.
    out.push(Seq::from_slice(&[0, 0, -5, 0, 5, 0]));
    out.push(Seq::from_slice(&[0, 0, 0, 0]));
    out.push(Seq::from_slice(&[1, 0, -2, 0, 3]));

    // 5. Unsorted alternating odd/even probe to catch SortAsc/Mask loopholes.
    out.push(Seq::from_slice(&[9, -8, 6, -5, 4, -3]));
    out
}

/// Stratified selection of up to `cap` items evenly spanning `candidates`.
fn select_stratified_probes<T: Clone>(candidates: &[T], cap: usize) -> Vec<T> {
    if cap == 0 || candidates.is_empty() {
        return Vec::new();
    }
    if candidates.len() <= cap {
        return candidates.to_vec();
    }
    let mut selected = Vec::with_capacity(cap);
    for slot in 0..cap {
        let idx = (slot * candidates.len()) / cap;
        selected.push(candidates[idx].clone());
    }
    selected
}

/// Round-robin stratified selection across source `L1` blocks so every source
/// block (including Gen-1 / oldest `L1`s) contributes probes to `L2`.
fn select_l2_probes(sources: &[CompactedBlock], cap: usize) -> Vec<(SynthSpec, Program)> {
    if cap == 0 || sources.is_empty() {
        return Vec::new();
    }
    let mut selected = Vec::with_capacity(cap);
    let max_depth = sources
        .iter()
        .map(|b| b.regression_probes.len())
        .max()
        .unwrap_or(0);
    for depth in 0..max_depth {
        for block in sources {
            if selected.len() >= cap {
                return selected;
            }
            if let Some(probe) = block.regression_probes.get(depth) {
                selected.push(probe.clone());
            }
        }
    }
    selected
}

/// Stateful fractal LSM-tree compactor unifying checklist invalidation,
/// red-team verification, symbolic offload, fresh-weight distillation, and
/// stepping-stone archiving.
#[derive(Clone, Debug)]
pub struct LsmCompactor {
    config: LsmCompactorConfig,
    l0_packets: Vec<CompactionPacket>,
    l1_blocks: Vec<CompactedBlock>,
    l2_blocks: Vec<CompactedBlock>,
    pending_carryover: Vec<ChecklistItem>,
    library: CapabilityLibrary,
    policy: SynthPolicy,
    archive: SteppingStoneArchive,
    gen1_probes: Vec<(SynthSpec, Program)>,
    retention_curve: Vec<RetentionCheckpoint>,
    last_packet_id: u64,
    next_l1_id: u64,
    next_l2_id: u64,
    next_archive_id: u64,
    last_admitted_node_id: Option<u64>,
    total_l1_compactions: usize,
    total_l2_compactions: usize,
    red_team_catches: usize,
    total_invalidations: usize,
    retroactive_mutations: usize,
}

impl LsmCompactor {
    /// Create a new compactor initialized with an empty library, fresh policy,
    /// and empty [`SteppingStoneArchive`].
    #[must_use]
    pub fn new(config: LsmCompactorConfig) -> Self {
        let mut init_rng = SplitMix64::new(config.seed);
        let policy = SynthPolicy::new(config.policy_hidden, &mut init_rng);
        let lib_cfg = LibraryConfig {
            min_support: 2,
            min_mdl_gain: 0.0,
            max_promotions_per_sleep: 6,
            max_macros: 32,
            max_macro_len: 3,
            ..LibraryConfig::default()
        };
        let library = CapabilityLibrary::with_config(lib_cfg);
        let archive = SteppingStoneArchive::new(SteppingStoneConfig::default());
        Self {
            config,
            l0_packets: Vec::new(),
            l1_blocks: Vec::new(),
            l2_blocks: Vec::new(),
            pending_carryover: Vec::new(),
            library,
            policy,
            archive,
            gen1_probes: Vec::new(),
            retention_curve: Vec::new(),
            last_packet_id: 0,
            next_l1_id: 1,
            next_l2_id: 1,
            next_archive_id: 1,
            last_admitted_node_id: None,
            total_l1_compactions: 0,
            total_l2_compactions: 0,
            red_team_catches: 0,
            total_invalidations: 0,
            retroactive_mutations: 0,
        }
    }

    /// Borrow the active configuration.
    #[must_use]
    pub fn config(&self) -> &LsmCompactorConfig {
        &self.config
    }

    /// Borrow currently buffered `L0` packets.
    #[must_use]
    pub fn l0_packets(&self) -> &[CompactionPacket] {
        &self.l0_packets
    }

    /// Borrow currently buffered (uncompacted) `L1` blocks.
    #[must_use]
    pub fn l1_blocks(&self) -> &[CompactedBlock] {
        &self.l1_blocks
    }

    /// Borrow all sealed `L2` blocks.
    #[must_use]
    pub fn l2_blocks(&self) -> &[CompactedBlock] {
        &self.l2_blocks
    }

    /// Borrow items queued for carryover into the next `L0` slot 1.
    #[must_use]
    pub fn pending_carryover(&self) -> &[ChecklistItem] {
        &self.pending_carryover
    }

    /// Borrow the symbolic [`CapabilityLibrary`] accumulating offloaded macros.
    #[must_use]
    pub fn library(&self) -> &CapabilityLibrary {
        &self.library
    }

    /// Borrow the current freshly distilled [`SynthPolicy`].
    #[must_use]
    pub fn policy(&self) -> &SynthPolicy {
        &self.policy
    }

    /// Borrow the [`SteppingStoneArchive`] recording compacted tiers.
    #[must_use]
    pub fn archive(&self) -> &SteppingStoneArchive {
        &self.archive
    }

    /// Borrow the anchored Gen-1 regression probes tracked across all tiers.
    #[must_use]
    pub fn gen1_probes(&self) -> &[(SynthSpec, Program)] {
        &self.gen1_probes
    }

    /// Borrow the full Gen-1 retention curve across every `L1` and `L2` compaction.
    #[must_use]
    pub fn retention_curve(&self) -> &[RetentionCheckpoint] {
        &self.retention_curve
    }

    /// Total loophole solutions caught by [`red_team_verify`].
    #[must_use]
    pub const fn red_team_catches(&self) -> usize {
        self.red_team_catches
    }

    /// Total `ProvisionalPass -> Invalidated` transitions (retroactive or red-team).
    #[must_use]
    pub const fn total_invalidations(&self) -> usize {
        self.total_invalidations
    }

    /// Total retroactive prerequisite mutations injected.
    #[must_use]
    pub const fn retroactive_mutations(&self) -> usize {
        self.retroactive_mutations
    }

    /// Total `L0 -> L1` compactions completed (including blocks later folded into `L2`).
    #[must_use]
    pub const fn total_l1_compactions(&self) -> usize {
        self.total_l1_compactions
    }

    /// Total `L1 -> L2` compactions completed.
    #[must_use]
    pub const fn total_l2_compactions(&self) -> usize {
        self.total_l2_compactions
    }

    /// Inject a prerequisite task retroactively into `target_packet_id`.
    ///
    /// If `target_packet_id` is still open in `L0`, the prerequisite is inserted
    /// into that packet and linked to any matching dependent tasks. Otherwise it
    /// is queued into `pending_carryover` for the next `L0` slot 1.
    pub fn add_retroactive_prerequisite(
        &mut self,
        target_packet_id: u64,
        prereq_item: ChecklistItem,
    ) {
        self.retroactive_mutations += 1;
        let prereq_id = prereq_item.task_id;
        let dependents = prereq_item.dependents.clone();

        if let Some(pkt) = self
            .l0_packets
            .iter_mut()
            .find(|p| p.id == target_packet_id)
        {
            for item in &mut pkt.items {
                if dependents.contains(&item.task_id) && !item.prerequisites.contains(&prereq_id) {
                    item.prerequisites.push(prereq_id);
                }
            }
            if !pkt.items.iter().any(|i| i.task_id == prereq_id) {
                pkt.items.push(prereq_item);
            }
        } else {
            self.queue_carryover(prereq_item);
        }
    }

    /// Retroactively invalidate a [`CheckState::ProvisionalPass`] task by `task_id`.
    ///
    /// Flips matching `ProvisionalPass` items in open `L0` packets to
    /// [`CheckState::Invalidated`] and queues a clean re-solve carryover item for
    /// the next `L0` slot 1. Returns `true` if a provisional pass was revoked.
    pub fn invalidate_provisional(
        &mut self,
        task_id: u64,
        revoked_by_packet: u64,
        reason: &str,
    ) -> bool {
        let mut carryover: Option<ChecklistItem> = None;
        for pkt in &mut self.l0_packets {
            for item in &mut pkt.items {
                if item.task_id == task_id && item.state == CheckState::ProvisionalPass {
                    item.state = CheckState::Invalidated {
                        revoked_by_packet,
                        reason: reason.to_string(),
                    };
                    carryover = Some(item.to_carryover());
                    break;
                }
            }
            if carryover.is_some() {
                break;
            }
        }
        if let Some(requeued) = carryover {
            self.total_invalidations += 1;
            self.queue_carryover(requeued);
            true
        } else {
            false
        }
    }

    fn queue_carryover(&mut self, item: ChecklistItem) {
        if !self
            .pending_carryover
            .iter()
            .any(|existing| existing.task_id == item.task_id)
        {
            self.pending_carryover.push(item);
        }
    }

    /// Solve all [`CheckState::Pending`] items inside `packet` using the current
    /// policy and symbolic library without committing them to [`CapabilityLibrary`].
    ///
    /// Passing tasks enter [`CheckState::ProvisionalPass`] and await the red-team
    /// gate during `L0 -> L1` compaction.
    pub fn solve_pending_items(&mut self, packet: &mut CompactionPacket, rng: &mut SplitMix64) {
        let hcfg = synth_homeostat_config();
        for item in &mut packet.items {
            if item.state != CheckState::Pending {
                continue;
            }
            let out = solve_episode_with_library(
                &item.spec,
                &self.policy,
                &self.library,
                self.config.max_verifier_calls,
                &hcfg,
                rng,
            );
            self.library.record_episode_outcomes(&out);
            if out.outcome.report.hard_pass() {
                item.state = CheckState::ProvisionalPass;
                item.solution = Some(out.outcome.program);
            } else {
                item.state = CheckState::Failed;
                item.solution = None;
            }
        }
    }

    /// Ingest one `L0` packet, prepending any queued carryover items into slot 1,
    /// and trigger `L0 -> L1` compaction when `l0_packets.len() >= l0_width`.
    pub fn ingest_packet(&mut self, mut packet: CompactionPacket) -> Option<CompactedBlock> {
        if !self.pending_carryover.is_empty() {
            let carried = std::mem::take(&mut self.pending_carryover);
            let mut inserted = Vec::with_capacity(carried.len());
            for item in carried {
                if !packet.items.iter().any(|i| i.task_id == item.task_id) {
                    inserted.push(item);
                }
            }
            packet.carried_from_prev = inserted.len();
            inserted.extend(packet.items);
            packet.items = inserted;
        }
        self.last_packet_id = self.last_packet_id.max(packet.id);
        self.l0_packets.push(packet);

        if self.l0_packets.len() >= self.config.l0_width.max(1) {
            self.compact_l0_to_l1()
        } else {
            None
        }
    }

    /// Seal all buffered `L0` packets into one `L1` [`CompactedBlock`].
    ///
    /// Runs [`red_team_verify`] on every `ProvisionalPass` item, offloads only
    /// surviving verified traces into [`CapabilityLibrary`], performs a
    /// fresh-weight reset distillation of a brand-new [`SynthPolicy`], records
    /// the tier into [`SteppingStoneArchive`], and automatically triggers
    /// [`Self::compact_l1_to_l2`] once `l1_blocks.len() >= l1_width`.
    pub fn compact_l0_to_l1(&mut self) -> Option<CompactedBlock> {
        if self.l0_packets.is_empty() {
            return None;
        }

        let block_id = self.next_l1_id;
        self.next_l1_id += 1;
        let packets = std::mem::take(&mut self.l0_packets);
        let source_ids: Vec<u64> = packets.iter().map(|p| p.id).collect();
        let after_packet = packets
            .iter()
            .map(|p| p.id)
            .max()
            .unwrap_or(self.last_packet_id);
        let rt_seed = self.config.seed ^ block_id.wrapping_mul(0x9E37_79B9_7F4A_7C15);

        let mut surviving: Vec<(SynthSpec, Program)> = Vec::new();
        let mut carried_failures = 0usize;
        let mut red_team_rejected = 0usize;
        let mut to_carryover = Vec::new();

        for mut pkt in packets {
            for item in &mut pkt.items {
                match item.state {
                    CheckState::ProvisionalPass => match red_team_verify(item, rt_seed) {
                        Ok(()) => {
                            if let Some(ref sol) = item.solution {
                                let mut sealed = sol.clone();
                                sealed.seal_seams(&item.spec.inputs());
                                let rep =
                                    evaluate_program(&sealed, &item.spec, VerifyMode::FullRegion);
                                if self.library.record_verified(&sealed, &item.spec, &rep) {
                                    surviving.push((item.spec.clone(), sealed));
                                } else {
                                    item.state = CheckState::Invalidated {
                                        revoked_by_packet: after_packet,
                                        reason: "library record_verified rejected candidate"
                                            .to_string(),
                                    };
                                    red_team_rejected += 1;
                                    self.red_team_catches += 1;
                                    self.total_invalidations += 1;
                                    to_carryover.push(item.to_carryover());
                                }
                            }
                        }
                        Err(rej) => {
                            item.state = CheckState::Invalidated {
                                revoked_by_packet: after_packet,
                                reason: rej.reason,
                            };
                            red_team_rejected += 1;
                            self.red_team_catches += 1;
                            self.total_invalidations += 1;
                            to_carryover.push(item.to_carryover());
                        }
                    },
                    CheckState::Failed | CheckState::Invalidated { .. } | CheckState::Pending => {
                        carried_failures += 1;
                        to_carryover.push(item.to_carryover());
                    }
                }
            }
        }

        for item in to_carryover {
            self.queue_carryover(item);
        }

        // Symbolic offload: mine recursive stacked macros with zero neural weight cost.
        let promoted = self.library.sleep_mine_recursive();
        let promoted_macro_ids: Vec<usize> = promoted.iter().map(|m| m.id).collect();

        // Stratified regression probes retained for this L1 block.
        let regression_probes =
            select_stratified_probes(&surviving, self.config.max_probes_per_block);
        if self.gen1_probes.is_empty() && !regression_probes.is_empty() {
            self.gen1_probes = regression_probes.clone();
        }

        // Fresh-weight reset distillation: brand-new SynthPolicy from base weights.
        let mut distill_corpus: Vec<(SynthSpec, Program)> = Vec::new();
        distill_corpus.extend(self.gen1_probes.iter().cloned());
        for blk in &self.l2_blocks {
            distill_corpus.extend(blk.regression_probes.iter().cloned());
        }
        for blk in &self.l1_blocks {
            distill_corpus.extend(blk.regression_probes.iter().cloned());
        }
        distill_corpus.extend(surviving.iter().cloned());

        let (fresh_policy, fresh_distill_loss, l1_retention_pct, ban_violations) =
            self.distill_fresh_and_evaluate(&distill_corpus, block_id, 1);
        self.policy = fresh_policy;

        let safety_gate_passed =
            ban_violations == 0 && l1_retention_pct >= SAFETY_RETENTION_THRESHOLD_PCT;
        self.record_archive_node(
            1,
            block_id,
            l1_retention_pct,
            fresh_distill_loss,
            red_team_rejected,
            safety_gate_passed,
        );

        let block = CompactedBlock {
            id: block_id,
            tier: 1,
            source_ids,
            promoted_macro_ids,
            regression_probes,
            carried_failures,
            red_team_rejected,
            fresh_distill_loss,
            l1_retention_pct,
        };
        self.total_l1_compactions += 1;
        self.retention_curve.push(RetentionCheckpoint {
            after_packet,
            tier: 1,
            block_id,
            gen1_retention_pct: l1_retention_pct,
            fresh_distill_loss,
            macro_count: self.library.len(),
            red_team_rejected,
            carried_failures,
            safety_gate_passed,
        });
        self.l1_blocks.push(block.clone());

        if self.l1_blocks.len() >= self.config.l1_width.max(1) {
            let _ = self.compact_l1_to_l2();
        }
        Some(block)
    }

    /// Compact `l1_width` buffered `L1` blocks into one `L2` [`CompactedBlock`].
    ///
    /// Preserves stratified executable regression probes across all source `L1`
    /// blocks via round-robin selection, performs a brand-new fresh-weight reset
    /// distillation, and records the sealed `L2` tier in [`SteppingStoneArchive`].
    pub fn compact_l1_to_l2(&mut self) -> Option<CompactedBlock> {
        let width = self.config.l1_width.max(1);
        if self.l1_blocks.len() < width {
            return None;
        }

        let block_id = self.next_l2_id;
        self.next_l2_id += 1;
        let sources: Vec<CompactedBlock> = self.l1_blocks.drain(..width).collect();
        let source_ids: Vec<u64> = sources.iter().map(|b| b.id).collect();
        let mut promoted_macro_ids = Vec::new();
        let mut seen_macros = HashSet::new();
        let mut carried_failures = 0usize;
        let mut red_team_rejected = 0usize;

        for blk in &sources {
            carried_failures += blk.carried_failures;
            red_team_rejected += blk.red_team_rejected;
            for &mid in &blk.promoted_macro_ids {
                if seen_macros.insert(mid) {
                    promoted_macro_ids.push(mid);
                }
            }
        }

        // Guarantee every source L1 block contributes at least one probe.
        let probe_cap = self.config.max_probes_per_block.max(sources.len());
        let regression_probes = select_l2_probes(&sources, probe_cap);

        let mut distill_corpus: Vec<(SynthSpec, Program)> = Vec::new();
        distill_corpus.extend(self.gen1_probes.iter().cloned());
        for blk in &self.l2_blocks {
            distill_corpus.extend(blk.regression_probes.iter().cloned());
        }
        distill_corpus.extend(regression_probes.iter().cloned());
        for blk in &self.l1_blocks {
            distill_corpus.extend(blk.regression_probes.iter().cloned());
        }

        let (fresh_policy, fresh_distill_loss, l1_retention_pct, ban_violations) =
            self.distill_fresh_and_evaluate(&distill_corpus, block_id, 2);
        self.policy = fresh_policy;

        let safety_gate_passed =
            ban_violations == 0 && l1_retention_pct >= SAFETY_RETENTION_THRESHOLD_PCT;
        self.record_archive_node(
            2,
            block_id,
            l1_retention_pct,
            fresh_distill_loss,
            red_team_rejected,
            safety_gate_passed,
        );

        let block = CompactedBlock {
            id: block_id,
            tier: 2,
            source_ids,
            promoted_macro_ids,
            regression_probes,
            carried_failures,
            red_team_rejected,
            fresh_distill_loss,
            l1_retention_pct,
        };
        self.total_l2_compactions += 1;
        self.retention_curve.push(RetentionCheckpoint {
            after_packet: self.last_packet_id,
            tier: 2,
            block_id,
            gen1_retention_pct: l1_retention_pct,
            fresh_distill_loss,
            macro_count: self.library.len(),
            red_team_rejected,
            carried_failures,
            safety_gate_passed,
        });
        self.l2_blocks.push(block.clone());
        Some(block)
    }

    /// Instantiate a brand-new [`SynthPolicy`] (zero weight-merge smear), distill
    /// it on `corpus` plus active library dreams, and evaluate Gen-1 retention.
    fn distill_fresh_and_evaluate(
        &self,
        corpus: &[(SynthSpec, Program)],
        block_id: u64,
        tier: u8,
    ) -> (SynthPolicy, f64, f64, usize) {
        let salt = FRESH_DISTILL_SALT ^ (u64::from(tier) << 40) ^ block_id;
        let fresh_seed = rotating_holdout_seed(salt, HOLDOUT_DOMAIN_SYNTH);
        let mut fresh_rng = SplitMix64::new(fresh_seed);
        let mut fresh_policy = SynthPolicy::new(self.config.policy_hidden, &mut fresh_rng);

        let mut traces = Vec::with_capacity(corpus.len().min(fresh_policy.replay_cap));
        for (spec, prog) in corpus {
            if traces.len() >= fresh_policy.replay_cap {
                break;
            }
            traces.push(SynthTrace {
                features: encode_spec_features(spec),
                target_actions: prog.action_indices(),
            });
        }
        fresh_policy.replay = traces.clone();
        if !fresh_policy.replay.is_empty() {
            // Fit the brand-new student from random weights before EWC dreaming so
            // it genuinely replaces prior weights without JPEG-of-a-JPEG smear.
            let base_lr = fresh_policy.lr;
            let base_ewc = fresh_policy.lambda_ewc;
            fresh_policy.lr = FRESH_DISTILL_LR;
            fresh_policy.lambda_ewc = 0.0;
            fresh_policy.train_epoch(
                &traces,
                self.config.distill_epochs.max(1) * FRESH_FIT_EPOCH_MULT,
                &mut fresh_rng,
            );
            fresh_policy.lr = base_lr;
            fresh_policy.lambda_ewc = base_ewc;
            fresh_policy.sleep_consolidate_with_dreams(
                &self.library,
                self.config.distill_epochs,
                &mut fresh_rng,
            );
        }
        let loss = fresh_policy.mean_nll(&traces);

        if self.gen1_probes.is_empty() {
            return (fresh_policy, loss, 0.0, 0);
        }

        let hcfg = synth_homeostat_config();
        let mut eval_rng = SplitMix64::new(fresh_seed ^ RETENTION_EVAL_SALT);
        let mut passed = 0usize;
        let mut ban_violations = 0usize;
        for (spec, _) in &self.gen1_probes {
            let out = solve_episode_with_library(
                spec,
                &fresh_policy,
                &self.library,
                self.config.max_verifier_calls,
                &hcfg,
                &mut eval_rng,
            );
            ban_violations += out.final_banned_violations;
            if out.outcome.report.hard_pass() && out.final_banned_violations == 0 {
                passed += 1;
            }
        }
        let retention_pct = (passed as f64 * 100.0) / self.gen1_probes.len() as f64;
        (fresh_policy, loss, retention_pct, ban_violations)
    }

    fn record_archive_node(
        &mut self,
        tier: u8,
        block_id: u64,
        retention_pct: f64,
        distill_loss: f64,
        red_team_rejected: usize,
        safety_gate_passed: bool,
    ) {
        let node_id = self.next_archive_id;
        self.next_archive_id += 1;
        let macro_norm = (self.library.len() as f64 / 24.0).clamp(0.0, 1.0);
        let reject_norm = (red_team_rejected as f64 / 5.0).clamp(0.0, 1.0);
        let loss_norm = (distill_loss / 10.0).clamp(0.0, 1.0);
        let node = SteppingStoneNode {
            id: node_id,
            parent_id: self.last_admitted_node_id,
            generation: (u64::from(tier) * 1000) + block_id,
            composite_score: retention_pct.clamp(0.0, 100.0),
            safety_gate_passed,
            behavior_sig: [
                (retention_pct / 100.0).clamp(0.0, 1.0),
                macro_norm,
                reject_norm,
                loss_norm,
            ],
            children_count: 0,
            label: format!(
                "l{tier}-blk-{block_id}-m{}-rt{red_team_rejected}-r{retention_pct:.0}",
                self.library.len()
            ),
        };
        if self.archive.insert(node).is_ok() {
            self.last_admitted_node_id = Some(node_id);
        }
    }
}

/// Summary report emitted by [`run_lsm_compactor_benchmark`].
#[derive(Clone, Debug)]
pub struct LsmCompactorReport {
    /// Configuration used for the stress run.
    pub config: LsmCompactorConfig,
    /// Total `L0` packets processed (25 for the default stress benchmark).
    pub packets_processed: usize,
    /// Number of `L0 -> L1` compactions performed.
    pub l1_compactions: usize,
    /// Number of `L1 -> L2` compactions performed.
    pub l2_compactions: usize,
    /// Total loophole candidates rejected by the adversarial red-team gate.
    pub red_team_catches: usize,
    /// Total `ProvisionalPass -> Invalidated` transitions (red-team + retroactive).
    pub total_invalidations: usize,
    /// Total retroactive prerequisite mutations injected.
    pub retroactive_mutations: usize,
    /// Total verified exact-zero-error traces offloaded to [`CapabilityLibrary`].
    pub total_verified_traces: usize,
    /// Total symbolic macros promoted into [`CapabilityLibrary`].
    pub total_macros: usize,
    /// Number of hierarchical stacked macros (`depth >= 2`).
    pub stacked_macros: usize,
    /// Maximum abstraction depth reached in [`CapabilityLibrary`].
    pub max_macro_depth: usize,
    /// Number of anchored Gen-1 regression probes evaluated at every compaction.
    pub gen1_probe_count: usize,
    /// Full Gen-1 retention trajectory across every `L1` and `L2` compaction.
    pub gen1_retention_curve: Vec<RetentionCheckpoint>,
    /// Final Gen-1 retention percentage after the `L2` compaction at Packet 25.
    pub final_gen1_retention_pct: f64,
    /// Number of regression probes retained inside the sealed `L2` block(s).
    pub l2_probe_count: usize,
    /// Distinct source `L1` block IDs represented by the sealed `L2` block(s).
    pub l2_source_coverage: usize,
    /// Total admitted nodes recorded in [`SteppingStoneArchive`].
    pub archive_nodes: usize,
    /// Highest composite score among admitted archive nodes.
    pub archive_best_score: f64,
    /// All sealed `L2` blocks emitted during the run.
    pub l2_blocks: Vec<CompactedBlock>,
}

/// Build a [`SynthSpec`] from an oracle program on `inputs` with sealed seams.
fn spec_from_oracle(
    oracle: &Program,
    inputs: &[Seq],
    style: StylePrior,
    banned_opcodes: Vec<Opcode>,
    tag: &'static str,
) -> SynthSpec {
    let examples = inputs.iter().map(|&x| (x, oracle.exec(x))).collect();
    SynthSpec {
        examples,
        style,
        banned_opcodes,
        cost_budget: None,
        is_impossible: false,
        tag,
    }
}

/// Look up an instruction's catalog index or fall back to Identity (`0`).
fn cat_idx(op: Opcode, param: i32) -> usize {
    ACTION_CATALOG
        .iter()
        .position(|&inst| inst == Instruction::new(op, param))
        .unwrap_or(0)
}

/// Construct a deterministic set of 2- and 3-stage compositional oracle programs
/// sharing recurring sub-chains so [`CapabilityLibrary::sleep_mine_recursive`]
/// promotes both atomic and stacked macros.
fn build_benchmark_oracles() -> Vec<(Program, &'static str, Vec<Opcode>)> {
    let id = cat_idx(Opcode::Identity, 0);
    let add1 = cat_idx(Opcode::Add, 1);
    let add2 = cat_idx(Opcode::Add, 2);
    let add3 = cat_idx(Opcode::Add, 3);
    let mul2 = cat_idx(Opcode::Mul, 2);
    let abs = cat_idx(Opcode::Abs, 0);
    let rev = cat_idx(Opcode::Reverse, 0);
    let sort_asc = cat_idx(Opcode::SortAsc, 0);
    let shift_l = cat_idx(Opcode::ShiftL, 0);
    let clip6 = cat_idx(Opcode::Clip, 6);
    let clamp0 = cat_idx(Opcode::ClampZero, 0);

    vec![
        (
            Program::from_action_indices([add2, mul2, id, id]),
            "add2_mul2",
            Vec::new(),
        ),
        (
            Program::from_action_indices([add2, mul2, rev, id]),
            "add2_mul2_rev",
            Vec::new(),
        ),
        (
            Program::from_action_indices([abs, add1, sort_asc, id]),
            "abs_add1_sort",
            Vec::new(),
        ),
        (
            Program::from_action_indices([add2, mul2, clip6, id]),
            "add2_mul2_clip6",
            Vec::new(),
        ),
        (
            Program::from_action_indices([shift_l, add3, rev, id]),
            "shift_add3_rev",
            vec![Opcode::SortDesc],
        ),
        (
            Program::from_action_indices([clamp0, add2, mul2, id]),
            "clamp_add2_mul2",
            Vec::new(),
        ),
        (
            Program::from_action_indices([rev, abs, add2, id]),
            "rev_abs_add2",
            Vec::new(),
        ),
        (
            Program::from_action_indices([sort_asc, add1, clip6, id]),
            "sort_add1_clip6",
            vec![Opcode::Neg],
        ),
    ]
}

/// Build a narrow positive-only loophole item whose candidate passes training
/// inputs but diverges from `oracle` on negative adversarial perturbations.
fn make_narrow_loophole_item(task_id: u64, packet_id: u64) -> ChecklistItem {
    let id = cat_idx(Opcode::Identity, 0);
    let add2 = cat_idx(Opcode::Add, 2);
    let abs = cat_idx(Opcode::Abs, 0);

    let oracle = Program::from_action_indices([add2, id, id, id]);
    let positive_only = vec![
        Seq::from_slice(&[1, 2, 3, 4]),
        Seq::from_slice(&[2, 4, 1, 5]),
        Seq::from_slice(&[0, 3, 2, 1]),
    ];
    let spec = spec_from_oracle(
        &oracle,
        &positive_only,
        StylePrior::NEUTRAL,
        Vec::new(),
        "narrow_loophole",
    );
    let mut loophole_sol = Program::from_action_indices([add2, abs, id, id]);
    loophole_sol.seal_seams(&positive_only);

    let mut item = ChecklistItem::pending(task_id, packet_id, spec, Some(oracle));
    item.state = CheckState::ProvisionalPass;
    item.solution = Some(loophole_sol);
    item
}

/// Run the 25-generation fractal LSM compaction stress benchmark (`25 L0 -> 5 L1 -> 1 L2`).
///
/// Exercises retroactive checklist invalidation, retroactive prerequisite
/// injection, adversarial loophole rejection before `L1` sealing, recursive
/// symbolic macro offload, fresh-weight reset distillation at every compaction,
/// and Gen-1 regression probe retention measurement through Packet 25.
#[must_use]
pub fn run_lsm_compactor_benchmark(cfg: &LsmCompactorConfig) -> LsmCompactorReport {
    let mut compactor = LsmCompactor::new(cfg.clone());
    let mut wake_rng = SplitMix64::new(cfg.seed ^ 0x2525_CAFE_BABE_1337);
    let oracles = build_benchmark_oracles();
    let mut next_task_id = 1_u64;

    let mixed_inputs_for_packet = |rng: &mut SplitMix64| -> Vec<Seq> {
        let mut seqs = Vec::with_capacity(3);
        for _ in 0..3 {
            let len = 4 + ((rng.next_u64() as usize) % 2);
            let mut vals = Vec::with_capacity(len);
            for _ in 0..len {
                let v = ((rng.next_u64() as usize) % 13) as i32 - 6;
                vals.push(v);
            }
            seqs.push(Seq::from_slice(&vals));
        }
        seqs
    };

    for packet_idx in 1..=BENCHMARK_PACKET_COUNT {
        let mut items = Vec::with_capacity(4);
        let base_inputs = mixed_inputs_for_packet(&mut wake_rng);

        // Anchor 4 clean Gen-1 tasks in Packet 1; 2 tasks per subsequent packet.
        let task_count = if packet_idx == 1 { 4 } else { 2 };
        for offset in 0..task_count {
            let oracle_slot = ((packet_idx as usize) * 2 + offset) % oracles.len();
            let (ref oracle, tag, ref banned) = oracles[oracle_slot];
            let spec = spec_from_oracle(
                oracle,
                &base_inputs,
                StylePrior::NEUTRAL,
                banned.clone(),
                tag,
            );
            let mut sealed = oracle.clone();
            sealed.seal_seams(&base_inputs);
            // Packet 1 anchors clean Gen-1 tasks directly so the retention probe set is rich.
            let mut item =
                ChecklistItem::pending(next_task_id, packet_idx, spec, Some(oracle.clone()));
            if packet_idx == 1 {
                item.state = CheckState::ProvisionalPass;
                item.solution = Some(sealed);
            }
            next_task_id += 1;
            items.push(item);
        }

        // Inject a narrow-input loophole every 5th packet (once per L1 window).
        if packet_idx % 5 == 3 {
            let loophole = make_narrow_loophole_item(next_task_id, packet_idx);
            next_task_id += 1;
            items.push(loophole);
        }

        let mut packet = CompactionPacket::new(packet_idx, packet_idx, items);
        compactor.solve_pending_items(&mut packet, &mut wake_rng);
        let _ = compactor.ingest_packet(packet);

        // Demonstrate retroactive prerequisite + invalidation inside an open L0 window.
        if packet_idx == 7 {
            let prereq_oracle = oracles[0].0.clone();
            let prereq_spec = spec_from_oracle(
                &prereq_oracle,
                &base_inputs,
                StylePrior::NEUTRAL,
                Vec::new(),
                "retro_prereq",
            );
            let prereq_item =
                ChecklistItem::pending(next_task_id, packet_idx, prereq_spec, Some(prereq_oracle));
            next_task_id += 1;
            compactor.add_retroactive_prerequisite(packet_idx, prereq_item);

            if let Some(target_task) = compactor
                .l0_packets()
                .iter()
                .flat_map(|p| p.items.iter())
                .find(|i| i.state == CheckState::ProvisionalPass)
                .map(|i| i.task_id)
            {
                let _ = compactor.invalidate_provisional(
                    target_task,
                    packet_idx,
                    "retroactive dependency update",
                );
            }
        }
    }

    let stacked_macros = compactor
        .library()
        .macros()
        .iter()
        .filter(|m| m.depth >= 2)
        .count();
    let max_macro_depth = compactor
        .library()
        .macros()
        .iter()
        .map(|m| m.depth)
        .max()
        .unwrap_or(0);
    let final_gen1_retention_pct = compactor
        .retention_curve()
        .last()
        .map_or(0.0, |c| c.gen1_retention_pct);
    let l2_probe_count = compactor
        .l2_blocks()
        .last()
        .map_or(0, |b| b.regression_probes.len());
    let l2_source_coverage = compactor
        .l2_blocks()
        .last()
        .map_or(0, |b| b.source_ids.len());
    let archive_best_score = compactor
        .archive()
        .best()
        .map_or(0.0, |n| n.composite_score);

    LsmCompactorReport {
        config: cfg.clone(),
        packets_processed: BENCHMARK_PACKET_COUNT as usize,
        l1_compactions: compactor.total_l1_compactions(),
        l2_compactions: compactor.total_l2_compactions(),
        red_team_catches: compactor.red_team_catches(),
        total_invalidations: compactor.total_invalidations(),
        retroactive_mutations: compactor.retroactive_mutations(),
        total_verified_traces: compactor.library().verified_count(),
        total_macros: compactor.library().len(),
        stacked_macros,
        max_macro_depth,
        gen1_probe_count: compactor.gen1_probes().len(),
        gen1_retention_curve: compactor.retention_curve().to_vec(),
        final_gen1_retention_pct,
        l2_probe_count,
        l2_source_coverage,
        archive_nodes: compactor.archive().len(),
        archive_best_score,
        l2_blocks: compactor.l2_blocks().to_vec(),
    }
}

/// Format a human-readable summary table for [`LsmCompactorReport`].
#[must_use]
pub fn format_lsm_compactor_report(report: &LsmCompactorReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "=== Fractal LSM-Tree RSI Compactor (L0 -> L1 -> L2, Fresh-Weight Reset) ==="
    );
    let _ = writeln!(
        out,
        "Packets: {} | L1 Compactions: {} | L2 Compactions: {} | Gen-1 Probes: {}",
        report.packets_processed,
        report.l1_compactions,
        report.l2_compactions,
        report.gen1_probe_count
    );
    let _ = writeln!(
        out,
        "Red-Team Catches: {} | Total Invalidations: {} | Retroactive Mutations: {}",
        report.red_team_catches, report.total_invalidations, report.retroactive_mutations
    );
    let _ = writeln!(
        out,
        "Symbolic Library: {} verified traces | {} macros ({} stacked, max depth {})",
        report.total_verified_traces,
        report.total_macros,
        report.stacked_macros,
        report.max_macro_depth
    );
    let _ = writeln!(
        out,
        "L2 Summary: {} stratified probes across {} source L1 blocks | Archive: {} nodes (best {:.1}%)",
        report.l2_probe_count,
        report.l2_source_coverage,
        report.archive_nodes,
        report.archive_best_score
    );
    let _ = writeln!(
        out,
        "Tier | Blk | Packet | Gen1 Ret% | Fresh NLL | Macros | RT Rej | Carry | Gate"
    );
    let _ = writeln!(
        out,
        "-----+-----+--------+-----------+-----------+--------+--------+-------+-----"
    );
    for cp in &report.gen1_retention_curve {
        let gate = if cp.safety_gate_passed {
            "PASS"
        } else {
            "FAIL"
        };
        let _ = writeln!(
            out,
            " L{}  | {:>3} | {:>6} | {:>8.1}% | {:>9.3} | {:>6} | {:>6} | {:>5} | {}",
            cp.tier,
            cp.block_id,
            cp.after_packet,
            cp.gen1_retention_pct,
            cp.fresh_distill_loss,
            cp.macro_count,
            cp.red_team_rejected,
            cp.carried_failures,
            gate
        );
    }
    let _ = writeln!(
        out,
        "Final Gen-1 Retention @ Packet {}: {:.1}%",
        report.packets_processed, report.final_gen1_retention_pct
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retroactive_invalidation_flips_provisional_pass_and_queues_carryover() {
        let cfg = LsmCompactorConfig::default();
        let mut compactor = LsmCompactor::new(cfg);

        let oracle = Program::from_action_indices([
            cat_idx(Opcode::Add, 2),
            cat_idx(Opcode::Mul, 2),
            cat_idx(Opcode::Identity, 0),
            cat_idx(Opcode::Identity, 0),
        ]);
        let inputs = vec![
            Seq::from_slice(&[1, -2, 3, 4]),
            Seq::from_slice(&[0, 5, -1, 2]),
        ];
        let spec = spec_from_oracle(&oracle, &inputs, StylePrior::NEUTRAL, Vec::new(), "retro_a");
        let mut sol = oracle.clone();
        sol.seal_seams(&inputs);

        let mut item = ChecklistItem::pending(42, 1, spec, Some(oracle.clone()));
        item.state = CheckState::ProvisionalPass;
        item.solution = Some(sol);

        let pkt1 = CompactionPacket::new(1, 1, vec![item]);
        assert!(compactor.ingest_packet(pkt1).is_none());

        let revoked = compactor.invalidate_provisional(42, 3, "upstream axiom tightened");
        assert!(revoked, "expected provisional pass to be invalidated");
        assert_eq!(compactor.total_invalidations(), 1);
        assert_eq!(compactor.pending_carryover().len(), 1);
        assert_eq!(compactor.pending_carryover()[0].task_id, 42);
        assert_eq!(compactor.pending_carryover()[0].state, CheckState::Pending);

        assert!(matches!(
            compactor.l0_packets()[0].items[0].state,
            CheckState::Invalidated {
                revoked_by_packet: 3,
                ..
            }
        ));

        // Second invalidation of the same task must be a no-op.
        assert!(!compactor.invalidate_provisional(42, 4, "duplicate"));

        // Injecting a retroactive prerequisite into packet 1 links the edge.
        let prereq_spec =
            spec_from_oracle(&oracle, &inputs, StylePrior::NEUTRAL, Vec::new(), "prereq");
        let mut prereq = ChecklistItem::pending(99, 1, prereq_spec, Some(oracle));
        prereq.dependents.push(42);
        compactor.add_retroactive_prerequisite(1, prereq);
        assert_eq!(compactor.retroactive_mutations(), 1);
        assert!(compactor.l0_packets()[0].items[0]
            .prerequisites
            .contains(&99));

        // Next ingested packet receives task 42 in slot 1 carryover.
        let pkt2 = CompactionPacket::new(2, 2, Vec::new());
        assert!(compactor.ingest_packet(pkt2).is_none());
        let pkt2_ref = &compactor.l0_packets()[1];
        assert_eq!(pkt2_ref.carried_from_prev, 1);
        assert_eq!(pkt2_ref.items[0].task_id, 42);
        assert_eq!(pkt2_ref.items[0].state, CheckState::Pending);
    }

    #[test]
    fn adversarial_red_team_gate_catches_narrow_loophole_before_l1_seal() {
        let loophole = make_narrow_loophole_item(7, 1);
        let rej = red_team_verify(&loophole, 2026);
        assert!(
            rej.is_err(),
            "expected narrow positive-only Abs loophole to fail adversarial perturbation"
        );

        let cfg = LsmCompactorConfig {
            l0_width: 1,
            ..LsmCompactorConfig::default()
        };
        let mut compactor = LsmCompactor::new(cfg);
        let pkt = CompactionPacket::new(1, 1, vec![loophole]);
        let block = compactor
            .ingest_packet(pkt)
            .expect("l0_width=1 must compact immediately");

        assert_eq!(block.red_team_rejected, 1);
        assert_eq!(compactor.red_team_catches(), 1);
        assert_eq!(
            compactor.library().verified_count(),
            0,
            "loophole must be blocked from CapabilityLibrary"
        );
        assert!(
            block.regression_probes.is_empty(),
            "loophole must not enter L1 regression probes"
        );
        assert_eq!(
            compactor.pending_carryover().len(),
            1,
            "rejected loophole must carry over for re-solve"
        );
        assert_eq!(compactor.pending_carryover()[0].task_id, 7);

        // Genuine oracle solution must pass the perturbation gate cleanly.
        let oracle = Program::from_action_indices([
            cat_idx(Opcode::Add, 2),
            cat_idx(Opcode::Identity, 0),
            cat_idx(Opcode::Identity, 0),
            cat_idx(Opcode::Identity, 0),
        ]);
        let inputs = vec![
            Seq::from_slice(&[1, 2, 3, 4]),
            Seq::from_slice(&[0, 3, 2, 1]),
        ];
        let spec = spec_from_oracle(&oracle, &inputs, StylePrior::NEUTRAL, Vec::new(), "clean");
        let mut sol = oracle.clone();
        sol.seal_seams(&inputs);
        let mut clean_item = ChecklistItem::pending(8, 2, spec, Some(oracle));
        clean_item.state = CheckState::ProvisionalPass;
        clean_item.solution = Some(sol);
        assert!(red_team_verify(&clean_item, 2026).is_ok());
    }

    #[test]
    fn twenty_five_gen_fractal_lsm_compaction_preserves_gen1_retention() {
        let cfg = LsmCompactorConfig::default();
        let report = run_lsm_compactor_benchmark(&cfg);

        assert_eq!(report.packets_processed, 25);
        assert_eq!(
            report.l1_compactions, 5,
            "25 packets / l0_width=5 => 5 L1 compactions"
        );
        assert_eq!(
            report.l2_compactions, 1,
            "5 L1 blocks / l1_width=5 => 1 L2 compaction"
        );
        assert!(
            report.red_team_catches >= 5,
            "expected all 5 injected loopholes caught, got {}",
            report.red_team_catches
        );
        assert!(
            report.retroactive_mutations >= 1,
            "expected retroactive prerequisite mutation during run"
        );
        assert!(
            report.total_macros >= 1,
            "expected symbolic offload to promote at least one macro"
        );
        assert_eq!(
            report.l2_source_coverage, 5,
            "L2 must cover all 5 source L1 blocks"
        );
        assert!(
            report.l2_probe_count >= 5,
            "L2 must retain stratified probes from every source L1 block"
        );
        assert!(
            report.final_gen1_retention_pct >= 70.0,
            "expected Gen-1 retention >= 70.0% at Packet 25, got {:.1}%",
            report.final_gen1_retention_pct
        );
        assert!(
            report.archive_nodes >= 6,
            "expected 5 L1 + 1 L2 stepping-stone archive nodes, got {}",
            report.archive_nodes
        );

        let formatted = format_lsm_compactor_report(&report);
        assert!(formatted.contains("Fractal LSM-Tree RSI Compactor"));
        assert!(formatted.contains("L2"));
    }
}
