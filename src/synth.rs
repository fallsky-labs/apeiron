//! Cross-domain compositional multi-stage program synthesis benchmark.
//!
//! Demonstrates that the exact same four-piece closed-loop architecture from the
//! 2D physics sandbox — overlapping chunks with seam contracts, a multi-invariant
//! satisficing region `R(I, S)`, the unmodified [`HomeostatState`] dynamical
//! controller, and a Fisher/EWC-regularized [`Mlp`] slow policy trained via
//! Wake/Sleep consolidation and a Goldilocks constraint mutator — transfers
//! directly to a non-physics, discrete symbolic domain without analytical gradients.

use std::collections::{BTreeMap, HashSet};

use crate::homeostat::{HomeostatConfig, HomeostatState, Regime};
use crate::math::{SplitMix64, Vec2};
use crate::policy::Mlp;
use crate::rig::RigState;
use crate::senses::SenseReport;
use crate::telemetry::{
    compute_acquisition_leverage, rotating_holdout_seed, AcquisitionLeverage, SteppingStoneArchive,
    SteppingStoneConfig, SteppingStoneNode, HOLDOUT_DOMAIN_SYNTH,
};

/// Number of overlapping pipeline stages in every synthesized program.
pub const NUM_STAGES: usize = 4;
/// Number of overlap seam contracts connecting adjacent stages (`0<->1`, `1<->2`, `2<->3`).
pub const NUM_SEAMS: usize = NUM_STAGES - 1;
/// Maximum sequence length supported by the stack-allocated discrete VM.
pub const MAX_SEQ_LEN: usize = 8;
/// Magnitude cap applied after every primitive to prevent integer overflow.
pub const VAL_BOUND: i32 = 120;
/// Statistical feature dimension fed into the slow-loop [`Mlp`].
pub const FEAT_DIM: usize = 21;
/// Tolerance for overlap seam contract sealing.
pub const SEAM_TOL: f64 = 0.08;
/// Soft upper bound on non-identity op cost used by `TightCostBudget` mutations.
pub const DEFAULT_COST_BUDGET: i32 = 10;

/// Coarse semantic family of a discrete primitive, used for style lean and
/// orthogonal family jumps during [`Regime::MacroReset`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OpFamily {
    Identity,
    Arithmetic,
    Structural,
    Aggregate,
}

/// Discrete sequence-transformation primitives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Opcode {
    Identity,
    Add,
    Mul,
    Neg,
    Abs,
    ClampZero,
    Clip,
    Reverse,
    ShiftL,
    ShiftR,
    SwapHalves,
    SortAsc,
    SortDesc,
    PrefixSum,
    Diff,
    MaskEvenZero,
    MaskOddZero,
}

impl Opcode {
    /// Coarse semantic family of this opcode.
    #[must_use]
    pub const fn family(self) -> OpFamily {
        match self {
            Self::Identity => OpFamily::Identity,
            Self::Add | Self::Mul | Self::Neg | Self::Abs | Self::ClampZero | Self::Clip => {
                OpFamily::Arithmetic
            }
            Self::Reverse
            | Self::ShiftL
            | Self::ShiftR
            | Self::SwapHalves
            | Self::SortAsc
            | Self::SortDesc => OpFamily::Structural,
            Self::PrefixSum | Self::Diff | Self::MaskEvenZero | Self::MaskOddZero => {
                OpFamily::Aggregate
            }
        }
    }

    /// Intrinsic conciseness cost of invoking this opcode.
    #[must_use]
    pub const fn cost(self) -> i32 {
        match self {
            Self::Identity => 0,
            Self::Add | Self::Neg | Self::ClampZero => 1,
            Self::Mul
            | Self::Abs
            | Self::Clip
            | Self::Reverse
            | Self::ShiftL
            | Self::ShiftR
            | Self::SwapHalves
            | Self::MaskEvenZero
            | Self::MaskOddZero => 2,
            Self::SortAsc | Self::SortDesc | Self::PrefixSum | Self::Diff => 3,
        }
    }

    /// Unique bit position for this opcode in a compact `u32` opcode bitmask.
    #[must_use]
    pub const fn bit(self) -> u32 {
        let idx = match self {
            Self::Identity => 0,
            Self::Add => 1,
            Self::Mul => 2,
            Self::Neg => 3,
            Self::Abs => 4,
            Self::ClampZero => 5,
            Self::Clip => 6,
            Self::Reverse => 7,
            Self::ShiftL => 8,
            Self::ShiftR => 9,
            Self::SwapHalves => 10,
            Self::SortAsc => 11,
            Self::SortDesc => 12,
            Self::PrefixSum => 13,
            Self::Diff => 14,
            Self::MaskEvenZero => 15,
            Self::MaskOddZero => 16,
        };
        1_u32 << idx
    }
}

/// Pack a slice of banned opcodes into a `u32` bitmask for O(1) filtering.
#[must_use]
pub fn banned_opcode_mask(banned: &[Opcode]) -> u32 {
    banned.iter().fold(0_u32, |mask, &op| mask | op.bit())
}

/// Compute the union `u32` opcode bitmask for a sequence of instructions.
#[must_use]
fn opcode_mask_for_ops(ops: &[Instruction]) -> u32 {
    ops.iter().fold(0_u32, |mask, inst| mask | inst.op.bit())
}

/// Hierarchical 3-level ultrametric distance between two instructions.
///
/// Maps pairs onto a depth-3 tree (`OpFamily` -> `Opcode` -> `param`): `0.0` on
/// exact match, `0.25 * (|a.param - b.param| / 8.0).min(1.0)` for the same
/// [`Opcode`] with different parameters, `0.5` for the same [`OpFamily`] with
/// different [`Opcode`], and `1.0` across different [`OpFamily`] values.
#[must_use]
pub fn ultrametric_distance(a: Instruction, b: Instruction) -> f64 {
    if a == b {
        0.0
    } else if a.op == b.op {
        0.25 * (f64::from(a.param.abs_diff(b.param)) / 8.0).min(1.0)
    } else if a.family() == b.family() {
        0.5
    } else {
        1.0
    }
}

/// A single parameterized stage instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Instruction {
    pub op: Opcode,
    pub param: i32,
}

impl Instruction {
    pub const fn new(op: Opcode, param: i32) -> Self {
        Self { op, param }
    }

    pub const IDENTITY: Self = Self::new(Opcode::Identity, 0);

    #[must_use]
    pub const fn cost(self) -> i32 {
        self.op.cost()
    }

    #[must_use]
    pub const fn family(self) -> OpFamily {
        self.op.family()
    }

    #[must_use]
    pub fn apply(self, input: Seq) -> Seq {
        let n = input.len;
        let mut out = input;
        match self.op {
            Opcode::Identity => {}
            Opcode::Add => {
                for x in &mut out.vals[..n] {
                    *x = x.saturating_add(self.param).clamp(-VAL_BOUND, VAL_BOUND);
                }
            }
            Opcode::Mul => {
                for x in &mut out.vals[..n] {
                    *x = x.saturating_mul(self.param).clamp(-VAL_BOUND, VAL_BOUND);
                }
            }
            Opcode::Neg => {
                for x in &mut out.vals[..n] {
                    *x = x.saturating_neg().clamp(-VAL_BOUND, VAL_BOUND);
                }
            }
            Opcode::Abs => {
                for x in &mut out.vals[..n] {
                    *x = x.saturating_abs().clamp(-VAL_BOUND, VAL_BOUND);
                }
            }
            Opcode::ClampZero => {
                for x in &mut out.vals[..n] {
                    *x = (*x).max(0);
                }
            }
            Opcode::Clip => {
                let c = self.param.abs();
                for x in &mut out.vals[..n] {
                    *x = (*x).clamp(-c, c);
                }
            }
            Opcode::Reverse => {
                out.vals[..n].reverse();
            }
            Opcode::ShiftL => {
                if n > 1 {
                    out.vals[..n].rotate_left(1);
                }
            }
            Opcode::ShiftR => {
                if n > 1 {
                    out.vals[..n].rotate_right(1);
                }
            }
            Opcode::SwapHalves => {
                if n > 1 {
                    out.vals[..n].rotate_left(n / 2);
                }
            }
            Opcode::SortAsc => {
                out.vals[..n].sort_unstable();
            }
            Opcode::SortDesc => {
                out.vals[..n].sort_unstable_by(|a, b| b.cmp(a));
            }
            Opcode::PrefixSum => {
                let mut acc = 0_i32;
                for x in &mut out.vals[..n] {
                    acc = acc.saturating_add(*x).clamp(-VAL_BOUND, VAL_BOUND);
                    *x = acc;
                }
            }
            Opcode::Diff => {
                if n > 0 {
                    out.vals[0] = input.vals[0];
                    for i in 1..n {
                        out.vals[i] = input.vals[i]
                            .saturating_sub(input.vals[i - 1])
                            .clamp(-VAL_BOUND, VAL_BOUND);
                    }
                }
            }
            Opcode::MaskEvenZero => {
                for x in &mut out.vals[..n] {
                    if *x % 2 == 0 {
                        *x = 0;
                    }
                }
            }
            Opcode::MaskOddZero => {
                for x in &mut out.vals[..n] {
                    if *x % 2 != 0 {
                        *x = 0;
                    }
                }
            }
        }
        out
    }

    #[must_use]
    pub fn label(self) -> String {
        match self.op {
            Opcode::Add | Opcode::Mul | Opcode::Clip => format!("{:?}({})", self.op, self.param),
            _ => format!("{:?}", self.op),
        }
    }
}

/// Complete discrete instruction catalog: 31 distinct parameterized actions.
/// Across 4 stages this yields `31^4 = 923,521` programs.
pub const ACTION_CATALOG: [Instruction; 31] = [
    Instruction::new(Opcode::Identity, 0),     // 0
    Instruction::new(Opcode::Add, -4),         // 1
    Instruction::new(Opcode::Add, -3),         // 2
    Instruction::new(Opcode::Add, -2),         // 3
    Instruction::new(Opcode::Add, -1),         // 4
    Instruction::new(Opcode::Add, 1),          // 5
    Instruction::new(Opcode::Add, 2),          // 6
    Instruction::new(Opcode::Add, 3),          // 7
    Instruction::new(Opcode::Add, 4),          // 8
    Instruction::new(Opcode::Mul, -2),         // 9
    Instruction::new(Opcode::Mul, -1),         // 10
    Instruction::new(Opcode::Mul, 2),          // 11
    Instruction::new(Opcode::Mul, 3),          // 12
    Instruction::new(Opcode::Neg, 0),          // 13
    Instruction::new(Opcode::Abs, 0),          // 14
    Instruction::new(Opcode::ClampZero, 0),    // 15
    Instruction::new(Opcode::Clip, 3),         // 16
    Instruction::new(Opcode::Clip, 4),         // 17
    Instruction::new(Opcode::Clip, 6),         // 18
    Instruction::new(Opcode::Clip, 8),         // 19
    Instruction::new(Opcode::Clip, 10),        // 20
    Instruction::new(Opcode::Reverse, 0),      // 21
    Instruction::new(Opcode::ShiftL, 0),       // 22
    Instruction::new(Opcode::ShiftR, 0),       // 23
    Instruction::new(Opcode::SwapHalves, 0),   // 24
    Instruction::new(Opcode::SortAsc, 0),      // 25
    Instruction::new(Opcode::SortDesc, 0),     // 26
    Instruction::new(Opcode::PrefixSum, 0),    // 27
    Instruction::new(Opcode::Diff, 0),         // 28
    Instruction::new(Opcode::MaskEvenZero, 0), // 29
    Instruction::new(Opcode::MaskOddZero, 0),  // 30
];

/// Number of discrete actions per stage.
pub const NUM_ACTIONS: usize = ACTION_CATALOG.len();

/// Total discrete program search space cardinality (`31^4 = 923,521`).
pub const SEARCH_SPACE_SIZE: usize = NUM_ACTIONS * NUM_ACTIONS * NUM_ACTIONS * NUM_ACTIONS;

/// Look up the catalog index of an instruction, if present.
#[must_use]
pub fn action_index(inst: Instruction) -> Option<usize> {
    ACTION_CATALOG.iter().position(|&a| a == inst)
}

/// Fixed-capacity stack-allocated integer sequence (`len` in `0..=MAX_SEQ_LEN`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Seq {
    pub vals: [i32; MAX_SEQ_LEN],
    pub len: usize,
}

impl Seq {
    #[must_use]
    pub fn from_slice(slice: &[i32]) -> Self {
        let len = slice.len().min(MAX_SEQ_LEN);
        let mut vals = [0_i32; MAX_SEQ_LEN];
        vals[..len].copy_from_slice(&slice[..len]);
        Self { vals, len }
    }

    #[must_use]
    pub fn as_slice(&self) -> &[i32] {
        &self.vals[..self.len]
    }
}

/// Compact distributional summary of a batch of sequences, used as the
/// shared contract across overlap seams between adjacent stage chunks.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SeqSignature {
    pub mean: f64,
    pub spread: f64,
    pub min_val: f64,
    pub max_val: f64,
    pub mono: f64,
    pub zero_frac: f64,
}

impl SeqSignature {
    /// Compute the normalized batch summary across `seqs`.
    #[must_use]
    pub fn from_seqs(seqs: &[Seq]) -> Self {
        if seqs.is_empty() {
            return Self::default();
        }
        let mut sum = 0.0;
        let mut count = 0usize;
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        let mut mono_ok = 0usize;
        let mut mono_total = 0usize;
        let mut zeros = 0usize;

        for seq in seqs {
            for i in 0..seq.len {
                let v = f64::from(seq.vals[i]);
                sum += v;
                count += 1;
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
                if seq.vals[i] == 0 {
                    zeros += 1;
                }
                if i + 1 < seq.len {
                    mono_total += 1;
                    if seq.vals[i + 1] >= seq.vals[i] {
                        mono_ok += 1;
                    }
                }
            }
        }
        if count == 0 {
            return Self::default();
        }
        let mean = sum / count as f64;
        let mut abs_dev = 0.0;
        for seq in seqs {
            for &v in seq.as_slice() {
                abs_dev += (f64::from(v) - mean).abs();
            }
        }
        Self {
            mean: mean / 20.0,
            spread: (abs_dev / count as f64) / 20.0,
            min_val: min_v / 20.0,
            max_val: max_v / 20.0,
            mono: if mono_total > 0 {
                mono_ok as f64 / mono_total as f64
            } else {
                0.5
            },
            zero_frac: zeros as f64 / count as f64,
        }
    }

    /// Bounded L1 discrepancy between two seam signatures.
    #[must_use]
    pub fn distance(&self, other: &Self) -> f64 {
        let d = (self.mean - other.mean).abs()
            + (self.spread - other.spread).abs()
            + 0.5 * (self.min_val - other.min_val).abs()
            + 0.5 * (self.max_val - other.max_val).abs()
            + 0.6 * (self.mono - other.mono).abs()
            + 0.6 * (self.zero_frac - other.zero_frac).abs();
        d / 4.2
    }

    /// Linearly blend this signature toward `target`.
    #[must_use]
    pub fn lerp(&self, target: &Self, alpha: f64) -> Self {
        let a = alpha.clamp(0.0, 1.0);
        let mix = |u: f64, v: f64| u + a * (v - u);
        Self {
            mean: mix(self.mean, target.mean),
            spread: mix(self.spread, target.spread),
            min_val: mix(self.min_val, target.min_val),
            max_val: mix(self.max_val, target.max_val),
            mono: mix(self.mono, target.mono),
            zero_frac: mix(self.zero_frac, target.zero_frac),
        }
    }
}

/// One overlapping stage chunk inside a compositional program.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StageChunk {
    pub action_idx: usize,
    pub expected_in: SeqSignature,
    pub expected_out: SeqSignature,
    pub local_strain: f64,
}

impl StageChunk {
    #[must_use]
    pub fn new(action_idx: usize) -> Self {
        Self {
            action_idx: action_idx.min(NUM_ACTIONS - 1),
            expected_in: SeqSignature::default(),
            expected_out: SeqSignature::default(),
            local_strain: 0.0,
        }
    }

    #[must_use]
    pub fn instruction(&self) -> Instruction {
        ACTION_CATALOG[self.action_idx]
    }
}

/// Multi-stage compositional pipeline with explicit overlap seam contracts.
#[derive(Clone, Debug, PartialEq)]
pub struct Program {
    pub stages: [StageChunk; NUM_STAGES],
}

impl Program {
    #[must_use]
    pub fn from_action_indices(indices: [usize; NUM_STAGES]) -> Self {
        Self {
            stages: [
                StageChunk::new(indices[0]),
                StageChunk::new(indices[1]),
                StageChunk::new(indices[2]),
                StageChunk::new(indices[3]),
            ],
        }
    }

    #[must_use]
    pub fn identity() -> Self {
        Self::from_action_indices([0; NUM_STAGES])
    }

    #[must_use]
    pub fn action_indices(&self) -> [usize; NUM_STAGES] {
        [
            self.stages[0].action_idx,
            self.stages[1].action_idx,
            self.stages[2].action_idx,
            self.stages[3].action_idx,
        ]
    }

    #[must_use]
    pub fn family_signature(&self) -> [OpFamily; NUM_STAGES] {
        [
            self.stages[0].instruction().family(),
            self.stages[1].instruction().family(),
            self.stages[2].instruction().family(),
            self.stages[3].instruction().family(),
        ]
    }

    #[must_use]
    pub fn total_cost(&self) -> i32 {
        self.stages.iter().map(|s| s.instruction().cost()).sum()
    }

    #[must_use]
    pub fn non_identity_count(&self) -> usize {
        self.stages
            .iter()
            .filter(|s| s.instruction().op != Opcode::Identity)
            .count()
    }

    /// Execute the full pipeline on one input sequence.
    #[must_use]
    pub fn exec(&self, input: Seq) -> Seq {
        let mut cur = input;
        for stage in &self.stages {
            cur = stage.instruction().apply(cur);
        }
        cur
    }

    /// Execute the pipeline on all test inputs and seal every overlap seam
    /// contract (`expected_out[i] == expected_in[i+1] == sig(stage_i_out)`).
    pub fn seal_seams(&mut self, inputs: &[Seq]) {
        let in_sig = SeqSignature::from_seqs(inputs);
        self.stages[0].expected_in = in_sig;
        let mut buf: Vec<Seq> = inputs.to_vec();
        for i in 0..NUM_STAGES {
            let inst = self.stages[i].instruction();
            for seq in &mut buf {
                *seq = inst.apply(*seq);
            }
            let out_sig = SeqSignature::from_seqs(&buf);
            self.stages[i].expected_out = out_sig;
            if i + 1 < NUM_STAGES {
                self.stages[i + 1].expected_in = out_sig;
            }
        }
    }

    /// Normalized token difference between two programs in `[0, 1]`.
    #[must_use]
    pub fn token_distance(&self, other: &Self) -> f64 {
        let mut diff = 0usize;
        for i in 0..NUM_STAGES {
            if self.stages[i].action_idx != other.stages[i].action_idx {
                diff += 1;
            }
        }
        diff as f64 / NUM_STAGES as f64
    }

    /// Mean stagewise hierarchical [`ultrametric_distance`] between two programs in `[0, 1]`.
    #[must_use]
    pub fn ultrametric_token_distance(&self, other: &Self) -> f64 {
        let sum: f64 = self
            .stages
            .iter()
            .zip(&other.stages)
            .map(|(a, b)| ultrametric_distance(a.instruction(), b.instruction()))
            .sum();
        sum / NUM_STAGES as f64
    }

    /// Count how many stage instructions violate `banned`.
    #[must_use]
    pub fn banned_violations(&self, banned: &[Opcode]) -> usize {
        self.stages
            .iter()
            .filter(|s| banned.contains(&s.instruction().op))
            .count()
    }

    /// Format as a readable stage pipeline string.
    #[must_use]
    pub fn display_pipeline(&self) -> String {
        let parts: Vec<String> = self
            .stages
            .iter()
            .map(|s| s.instruction().label())
            .collect();
        parts.join(" -> ")
    }
}

/// Subjective style preferences defining soft goals inside `R(I, S)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StylePrior {
    /// `0.0` tolerates verbose equivalent pipelines; `1.0` rewards concise low-cost pipelines.
    pub conciseness: f64,
    /// `-1.0` favors algebraic ops; `+1.0` favors structural/aggregate ops.
    pub family_lean: f64,
    /// `0.0` ignores intermediate order; `1.0` rewards monotone intermediate representations.
    pub smoothness: f64,
}

impl StylePrior {
    pub const NEUTRAL: Self = Self {
        conciseness: 0.5,
        family_lean: 0.0,
        smoothness: 0.0,
    };

    pub const CONCISE_ALGEBRAIC: Self = Self {
        conciseness: 1.0,
        family_lean: -1.0,
        smoothness: 0.0,
    };

    pub const VERBOSE_STRUCTURAL: Self = Self {
        conciseness: 0.0,
        family_lean: 1.0,
        smoothness: 1.0,
    };
}

/// Hard-invariant task specification for discrete program synthesis.
#[derive(Clone, Debug)]
pub struct SynthSpec {
    pub examples: Vec<(Seq, Seq)>,
    pub style: StylePrior,
    pub banned_opcodes: Vec<Opcode>,
    pub cost_budget: Option<i32>,
    pub is_impossible: bool,
    pub tag: &'static str,
}

impl SynthSpec {
    /// Returns `true` if `examples` contains contradictory mappings (`x -> y1`, `x -> y2`).
    #[must_use]
    pub fn has_contradiction(&self) -> bool {
        for i in 0..self.examples.len() {
            for j in (i + 1)..self.examples.len() {
                if self.examples[i].0 == self.examples[j].0
                    && self.examples[i].1 != self.examples[j].1
                {
                    return true;
                }
            }
        }
        false
    }

    /// Collect all input sequences into a slice-owned buffer.
    #[must_use]
    pub fn inputs(&self) -> Vec<Seq> {
        self.examples.iter().map(|(x, _)| *x).collect()
    }
}

/// Strict black-box verification report with zero analytical gradients.
#[derive(Clone, Debug)]
pub struct SynthReport {
    pub v_test: f64,
    pub v_seam: f64,
    pub v_style: f64,
    pub v_banned: f64,
    pub v_total: f64,
    pub excess_error: f64,
    pub exact_match: bool,
    pub banned_count: usize,
    pub cost_over: i32,
    pub chunk_violations: [f64; NUM_STAGES],
    pub stage_out_sigs: [SeqSignature; NUM_STAGES],
    pub input_sig: SeqSignature,
}

impl SynthReport {
    /// Project this discrete black-box report onto [`SenseReport`] so the
    /// unmodified [`HomeostatState`] dynamical controller can drive search directly.
    #[must_use]
    pub fn to_homeostat_telemetry(&self) -> SenseReport {
        SenseReport {
            v_kinematic: self.v_seam,
            v_physics: self.v_banned,
            v_visual: self.v_style,
            v_total: self.v_total,
            excess_error: self.excess_error,
            chunk_violations: self.chunk_violations.to_vec(),
            chunk_grads: vec![Default::default(); NUM_STAGES],
        }
    }

    /// Hard pass under `R(I, S)`: exact I/O match, zero banned ops, cost budget met,
    /// and overlap seams sealed within [`SEAM_TOL`].
    #[must_use]
    pub fn hard_pass(&self) -> bool {
        self.exact_match && self.banned_count == 0 && self.cost_over == 0 && self.v_seam <= SEAM_TOL
    }

    /// Pure I/O + banned-op pass (ignores seam contracts for baseline comparison).
    #[must_use]
    pub fn io_pass(&self) -> bool {
        self.exact_match && self.banned_count == 0
    }
}

/// Modes controlling which terms enter the black-box verifier objective.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyMode {
    IoOnly,
    FullRegion,
}

/// Strict black-box executor & verifier. Returns only scalar discrepancies and
/// localized seam/stage violations — never analytical gradients or target opcodes.
#[must_use]
pub fn evaluate_program(prog: &Program, spec: &SynthSpec, mode: VerifyMode) -> SynthReport {
    let inputs: Vec<Seq> = spec.examples.iter().map(|(x, _)| *x).collect();
    let input_sig = SeqSignature::from_seqs(&inputs);
    let target_outs: Vec<Seq> = spec.examples.iter().map(|(_, y)| *y).collect();
    let target_sig = SeqSignature::from_seqs(&target_outs);

    let mut stage_seqs = [inputs.clone(), inputs.clone(), inputs.clone(), inputs];
    let mut stage_out_sigs = [SeqSignature::default(); NUM_STAGES];
    let mut cur = stage_seqs[0].clone();

    for i in 0..NUM_STAGES {
        let inst = prog.stages[i].instruction();
        for seq in &mut cur {
            *seq = inst.apply(*seq);
        }
        stage_seqs[i] = cur.clone();
        stage_out_sigs[i] = SeqSignature::from_seqs(&cur);
    }

    // 1. Exact I/O test discrepancy (normalized L1 + element mismatch term).
    let mut exact_elem_miss = 0usize;
    let mut total_elems = 0usize;
    let mut l1_sum = 0.0;
    for (pred, (_, target)) in cur.iter().zip(&spec.examples) {
        let n = target.len;
        for k in 0..n {
            total_elems += 1;
            let diff = (pred.vals[k] - target.vals[k]).abs();
            if diff != 0 {
                exact_elem_miss += 1;
            }
            l1_sum += (f64::from(diff) / 12.0).min(2.5);
        }
    }
    let denom = total_elems.max(1) as f64;
    let miss_frac = exact_elem_miss as f64 / denom;
    let l1_mean = l1_sum / denom;
    let v_test = miss_frac * 0.90 + l1_mean * 0.70;
    let exact_match = exact_elem_miss == 0;

    // 2. Overlap seam contract discrepancy across seams 0<->1, 1<->2, 2<->3.
    let mut chunk_violations = [0.0; NUM_STAGES];
    let mut v_seam = 0.0;
    if mode == VerifyMode::FullRegion {
        // Root input seam check against Stage 0 expectation.
        let root_gap = input_sig.distance(&prog.stages[0].expected_in);
        chunk_violations[0] += 0.35 * root_gap;
        for i in 0..NUM_SEAMS {
            let gap_out = stage_out_sigs[i].distance(&prog.stages[i].expected_out);
            let gap_in = stage_out_sigs[i].distance(&prog.stages[i + 1].expected_in);
            let pair_gap = 0.5 * (gap_out + gap_in);
            v_seam += pair_gap;
            chunk_violations[i] += pair_gap;
            chunk_violations[i + 1] += pair_gap;
        }
        v_seam /= NUM_SEAMS as f64;
    }

    // 3. Hard constraint violations: banned opcodes & optional cost budget.
    let banned_count = prog.banned_violations(&spec.banned_opcodes);
    let cost_over = spec
        .cost_budget
        .map_or(0, |budget| (prog.total_cost() - budget).max(0));
    let v_banned = (banned_count as f64) * 1.2 + (cost_over as f64) * 0.25;
    for i in 0..NUM_STAGES {
        if spec
            .banned_opcodes
            .contains(&prog.stages[i].instruction().op)
        {
            chunk_violations[i] += 1.2;
        }
    }

    // 4. Subjective Style Prior S (active in FullRegion mode).
    let v_style = if mode == VerifyMode::FullRegion {
        compute_style_cost(prog, &stage_out_sigs, &spec.style)
    } else {
        0.0
    };

    // 5. Distribute terminal I/O discrepancy back across chunks using signature drift
    //    so solved prefix/suffix stages stay lower-strain than mismatched stages.
    let out_drift = stage_out_sigs[NUM_STAGES - 1].distance(&target_sig);
    let base_io_blame = (v_test + 0.15 * out_drift) / NUM_STAGES as f64;
    for (i, cv) in chunk_violations.iter_mut().enumerate() {
        let stage_shift = if i == 0 {
            input_sig.distance(&stage_out_sigs[0])
        } else {
            stage_out_sigs[i - 1].distance(&stage_out_sigs[i])
        };
        let weight = if stage_shift > 1e-4 { 1.15 } else { 0.85 };
        *cv += base_io_blame * weight;
    }

    let v_total = v_test + 0.65 * v_seam + v_banned + 0.18 * v_style;
    let excess_error = v_test + 0.65 * v_seam.max(0.0) + v_banned;

    SynthReport {
        v_test,
        v_seam,
        v_style,
        v_banned,
        v_total,
        excess_error,
        exact_match,
        banned_count,
        cost_over,
        chunk_violations,
        stage_out_sigs,
        input_sig,
    }
}

/// Evaluate the subjective style discrepancy `v_style` in `[0, ~1.5]`.
#[must_use]
pub fn compute_style_cost(
    prog: &Program,
    stage_out_sigs: &[SeqSignature; NUM_STAGES],
    style: &StylePrior,
) -> f64 {
    // Conciseness: normalized total instruction cost + non-identity count.
    let norm_cost = (prog.total_cost() as f64 / 10.0).clamp(0.0, 1.5);
    let norm_len = prog.non_identity_count() as f64 / NUM_STAGES as f64;
    let conc_err = style.conciseness * (0.65 * norm_cost + 0.35 * norm_len)
        + (1.0 - style.conciseness) * (1.0 - norm_len).max(0.0) * 0.65;

    // Family lean: -1 favors Arithmetic, +1 favors Structural/Aggregate.
    let mut alg = 0.0_f64;
    let mut non_alg = 0.0_f64;
    for stage in &prog.stages {
        match stage.instruction().family() {
            OpFamily::Arithmetic => alg += 1.0,
            OpFamily::Structural | OpFamily::Aggregate => non_alg += 1.0,
            OpFamily::Identity => {}
        }
    }
    let active = (alg + non_alg).max(1.0);
    let actual_lean = (non_alg - alg) / active;
    let lean_err = if style.family_lean.abs() > 1e-6 {
        0.5 * (actual_lean - style.family_lean.clamp(-1.0, 1.0)).abs()
    } else {
        0.0
    };

    // Smoothness: prefer monotone intermediate signatures along stages 0..2.
    let mean_mono: f64 = stage_out_sigs[..NUM_SEAMS]
        .iter()
        .map(|s| s.mono)
        .sum::<f64>()
        / NUM_SEAMS as f64;
    let smooth_err = style.smoothness * (1.0 - mean_mono).clamp(0.0, 1.0);

    0.55 * conc_err + 0.70 * lean_err + 0.45 * smooth_err
}

/// Extract a scale-free `[f64; FEAT_DIM]` feature vector purely from the spec's
/// visible I/O statistics and style prior.
#[must_use]
pub fn encode_spec_features(spec: &SynthSpec) -> [f64; FEAT_DIM] {
    let inputs: Vec<Seq> = spec.examples.iter().map(|(x, _)| *x).collect();
    let outputs: Vec<Seq> = spec.examples.iter().map(|(_, y)| *y).collect();
    let in_sig = SeqSignature::from_seqs(&inputs);
    let out_sig = SeqSignature::from_seqs(&outputs);

    // Reverse correlation & shift-1 match scores between inputs and outputs.
    let mut rev_eq = 0usize;
    let mut same_sum = 0usize;
    let mut total_pairs = 0usize;
    let mut abs_out = 0usize;
    let mut total_elems = 0usize;

    for (x, y) in &spec.examples {
        total_pairs += 1;
        let n = x.len;
        let sum_x: i32 = x.as_slice().iter().sum();
        let sum_y: i32 = y.as_slice().iter().sum();
        if sum_x == sum_y {
            same_sum += 1;
        }
        let mut rev_match = true;
        for i in 0..n {
            total_elems += 1;
            if y.vals[i] >= 0 {
                abs_out += 1;
            }
            if x.vals[i] != y.vals[n - 1 - i] {
                rev_match = false;
            }
        }
        if rev_match {
            rev_eq += 1;
        }
    }
    let tp = total_pairs.max(1) as f64;
    let te = total_elems.max(1) as f64;

    [
        in_sig.mean.tanh(),
        in_sig.spread.tanh(),
        in_sig.min_val.tanh(),
        in_sig.max_val.tanh(),
        in_sig.mono * 2.0 - 1.0,
        in_sig.zero_frac * 2.0 - 1.0,
        out_sig.mean.tanh(),
        out_sig.spread.tanh(),
        out_sig.min_val.tanh(),
        out_sig.max_val.tanh(),
        out_sig.mono * 2.0 - 1.0,
        out_sig.zero_frac * 2.0 - 1.0,
        (out_sig.mean - in_sig.mean).tanh(),
        (out_sig.spread - in_sig.spread).tanh(),
        (rev_eq as f64 / tp) * 2.0 - 1.0,
        (same_sum as f64 / tp) * 2.0 - 1.0,
        (abs_out as f64 / te) * 2.0 - 1.0,
        spec.style.conciseness * 2.0 - 1.0,
        spec.style.family_lean.clamp(-1.0, 1.0),
        spec.style.smoothness * 2.0 - 1.0,
        if spec.banned_opcodes.is_empty() {
            -1.0
        } else {
            1.0
        },
    ]
}

/// Replay trace consolidated during Sleep cycles.
#[derive(Clone, Debug)]
pub struct SynthTrace {
    pub features: [f64; FEAT_DIM],
    pub target_actions: [usize; NUM_STAGES],
}

/// Lightweight zero-dependency slow-loop policy built directly on [`crate::policy::Mlp`].
/// Predicts per-stage discrete action logits and consolidates via Fisher/EWC.
#[derive(Clone, Debug)]
pub struct SynthPolicy {
    pub mlp: Mlp,
    pub replay: Vec<SynthTrace>,
    pub replay_cap: usize,
    pub lambda_ewc: f64,
    pub fisher_decay: f64,
    pub lr: f64,
}

impl SynthPolicy {
    #[must_use]
    pub fn new(hidden: usize, rng: &mut SplitMix64) -> Self {
        let mlp = Mlp::new(&[FEAT_DIM, hidden, NUM_STAGES * NUM_ACTIONS], rng);
        Self {
            mlp,
            replay: Vec::new(),
            replay_cap: 512,
            lambda_ewc: 6.0,
            fisher_decay: 0.85,
            lr: 0.008,
        }
    }

    /// Compute per-stage softmax probabilities over [`ACTION_CATALOG`].
    #[must_use]
    pub fn stage_probs(&self, features: &[f64; FEAT_DIM]) -> [[f64; NUM_ACTIONS]; NUM_STAGES] {
        let logits = self.mlp.forward(features);
        let mut probs = [[0.0; NUM_ACTIONS]; NUM_STAGES];
        for s in 0..NUM_STAGES {
            let slice = &logits[s * NUM_ACTIONS..(s + 1) * NUM_ACTIONS];
            let max_l = slice.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut sum = 0.0;
            for (a, &l) in slice.iter().enumerate() {
                let e = (l - max_l).exp();
                probs[s][a] = e;
                sum += e;
            }
            let inv = if sum > 1e-12 {
                1.0 / sum
            } else {
                1.0 / NUM_ACTIONS as f64
            };
            for p in &mut probs[s] {
                *p *= inv;
            }
        }
        probs
    }

    /// Greedy tick-0 draft program from the slow policy. Respects `banned` when non-empty.
    #[must_use]
    pub fn draft_program(&self, spec: &SynthSpec, mask_banned: bool) -> Program {
        let feat = encode_spec_features(spec);
        let probs = self.stage_probs(&feat);
        let mut indices = [0usize; NUM_STAGES];
        for s in 0..NUM_STAGES {
            let mut best_a = 0usize;
            let mut best_p = f64::NEG_INFINITY;
            for (a, &p) in probs[s].iter().enumerate() {
                if mask_banned && spec.banned_opcodes.contains(&ACTION_CATALOG[a].op) {
                    continue;
                }
                if p > best_p {
                    best_p = p;
                    best_a = a;
                }
            }
            indices[s] = best_a;
        }
        let mut prog = Program::from_action_indices(indices);
        prog.seal_seams(&spec.inputs());
        prog
    }

    /// Mean negative log-likelihood on a batch of traces (used in unit tests).
    #[must_use]
    pub fn mean_nll(&self, traces: &[SynthTrace]) -> f64 {
        if traces.is_empty() {
            return 0.0;
        }
        let mut total = 0.0;
        for tr in traces {
            let probs = self.stage_probs(&tr.features);
            for s in 0..NUM_STAGES {
                total -= probs[s][tr.target_actions[s]].max(1e-9).ln();
            }
        }
        total / (traces.len() * NUM_STAGES) as f64
    }

    /// Push a solved trace into the bounded replay buffer.
    pub fn record_trace(&mut self, spec: &SynthSpec, prog: &Program) {
        let trace = SynthTrace {
            features: encode_spec_features(spec),
            target_actions: prog.action_indices(),
        };
        if self.replay.len() >= self.replay_cap {
            self.replay.remove(0);
        }
        self.replay.push(trace);
    }

    /// Perform one mini-batch cross-entropy + EWC step.
    pub fn train_epoch(&mut self, traces: &[SynthTrace], epochs: usize, rng: &mut SplitMix64) {
        if traces.is_empty() {
            return;
        }
        let pcount = self.mlp.param_count();
        let batch_sz = traces.len().min(32);
        let mut grad = vec![0.0; pcount];
        let mut d_out = vec![0.0; NUM_STAGES * NUM_ACTIONS];

        for _ in 0..epochs {
            grad.fill(0.0);
            for _ in 0..batch_sz {
                let idx = (rng.next_u64() as usize) % traces.len();
                let tr = &traces[idx];
                let (logits, cache) = self.mlp.forward_with_cache(&tr.features);
                for s in 0..NUM_STAGES {
                    let base = s * NUM_ACTIONS;
                    let slice = &logits[base..base + NUM_ACTIONS];
                    let max_l = slice.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let mut sum = 0.0;
                    for a in 0..NUM_ACTIONS {
                        let e = (slice[a] - max_l).exp();
                        d_out[base + a] = e;
                        sum += e;
                    }
                    let inv = 1.0 / sum.max(1e-12);
                    for a in 0..NUM_ACTIONS {
                        d_out[base + a] *= inv;
                    }
                    d_out[base + tr.target_actions[s]] -= 1.0;
                }
                for v in &mut d_out {
                    *v /= batch_sz as f64;
                }
                self.mlp.backward(&cache, &d_out, &mut grad);
            }
            self.mlp.add_ewc_grad(self.lambda_ewc, &mut grad);
            self.mlp.adam_update(&grad, self.lr, 2.0);
        }
    }

    /// Wake/Sleep consolidation: train on replay buffer, then update diagonal Fisher
    /// importance weights and EWC anchor.
    pub fn sleep_consolidate(&mut self, epochs: usize, rng: &mut SplitMix64) {
        if self.replay.is_empty() {
            return;
        }
        let snapshot = self.replay.clone();
        self.consolidate_traces(&snapshot, epochs, rng);
    }

    /// DreamCoder Eq. 1 Sleep-Dreaming consolidation: train on a 50/50 mix of
    /// empirical Wake replays and fresh active library fantasies sampled each
    /// epoch, then update diagonal Fisher importance weights and the EWC anchor.
    ///
    /// Drawing fresh fantasies per epoch mirrors DreamCoder's generative dream
    /// stream (pp. 7–8), preventing the policy from memorizing a small static
    /// sample of filler ops. Fantasies are ephemeral and never written to
    /// `self.replay`. Returns the number of fantasy traces sampled.
    pub fn sleep_consolidate_with_dreams(
        &mut self,
        library: &CapabilityLibrary,
        epochs: usize,
        rng: &mut SplitMix64,
    ) -> usize {
        if self.replay.is_empty() {
            return 0;
        }
        if library.is_empty() {
            self.sleep_consolidate(epochs, rng);
            return 0;
        }

        let n_replay = self.replay.len();
        let batch_sz = (n_replay * 2).clamp(2, 32);
        let replay_draws = batch_sz / 2;
        let fantasy_draws = batch_sz - replay_draws;
        let pcount = self.mlp.param_count();
        let mut grad = vec![0.0; pcount];
        let mut d_out = vec![0.0; NUM_STAGES * NUM_ACTIONS];
        let mut fantasy_count = 0usize;
        let mut fisher_fantasies = Vec::with_capacity(12);

        for _ in 0..epochs {
            grad.fill(0.0);
            let mut draws = 0usize;

            // Empirical Wake replay half (50%).
            for _ in 0..replay_draws {
                let idx = (rng.next_u64() as usize) % n_replay;
                let tr = &self.replay[idx];
                self.accumulate_ce_grad(tr, &mut d_out, &mut grad);
                draws += 1;
            }

            // Active library fantasy half (50%), freshly sampled each epoch.
            for _ in 0..fantasy_draws {
                if let Some((spec, prog)) = library.generate_fantasy_dream(rng) {
                    let tr = SynthTrace {
                        features: encode_spec_features(&spec),
                        target_actions: prog.action_indices(),
                    };
                    self.accumulate_ce_grad(&tr, &mut d_out, &mut grad);
                    if fisher_fantasies.len() < 12 {
                        fisher_fantasies.push(tr);
                    }
                    fantasy_count += 1;
                    draws += 1;
                }
            }

            if draws > 0 {
                let inv_draws = 1.0 / draws as f64;
                for g in &mut grad {
                    *g *= inv_draws;
                }
                self.mlp.add_ewc_grad(self.lambda_ewc, &mut grad);
                self.mlp.adam_update(&grad, self.lr, 2.0);
            }
        }

        // Preserve EWC Fisher consolidation on a 50/50 replay + fantasy snapshot.
        let replay_fisher_n = n_replay.min(12);
        let mut fisher_snapshot = Vec::with_capacity(replay_fisher_n + fisher_fantasies.len());
        for k in 0..replay_fisher_n {
            fisher_snapshot.push(self.replay[(k * n_replay) / replay_fisher_n].clone());
        }
        fisher_snapshot.extend(fisher_fantasies);
        self.estimate_and_consolidate_fisher(&fisher_snapshot);
        fantasy_count
    }

    fn accumulate_ce_grad(&self, tr: &SynthTrace, d_out: &mut [f64], grad: &mut [f64]) {
        let (logits, cache) = self.mlp.forward_with_cache(&tr.features);
        for s in 0..NUM_STAGES {
            let base = s * NUM_ACTIONS;
            let slice = &logits[base..base + NUM_ACTIONS];
            let max_l = slice.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut sum = 0.0;
            for a in 0..NUM_ACTIONS {
                let e = (slice[a] - max_l).exp();
                d_out[base + a] = e;
                sum += e;
            }
            let inv = 1.0 / sum.max(1e-12);
            for a in 0..NUM_ACTIONS {
                d_out[base + a] *= inv;
            }
            d_out[base + tr.target_actions[s]] -= 1.0;
        }
        self.mlp.backward(&cache, d_out, grad);
    }

    fn estimate_and_consolidate_fisher(&mut self, traces: &[SynthTrace]) {
        if traces.is_empty() {
            return;
        }
        let sample_n = traces.len().min(24);
        let pcount = self.mlp.param_count();
        let mut d_out = vec![0.0; NUM_STAGES * NUM_ACTIONS];
        let mut sample_grads = Vec::with_capacity(sample_n);
        for k in 0..sample_n {
            let tr = &traces[(k * traces.len()) / sample_n];
            let mut g = vec![0.0; pcount];
            self.accumulate_ce_grad(tr, &mut d_out, &mut g);
            sample_grads.push(g);
        }
        self.mlp
            .consolidate_fisher(&sample_grads, self.fisher_decay);
    }

    fn consolidate_traces(&mut self, traces: &[SynthTrace], epochs: usize, rng: &mut SplitMix64) {
        if traces.is_empty() {
            return;
        }
        self.train_epoch(traces, epochs, rng);
        self.estimate_and_consolidate_fisher(traces);
    }

    /// Return stage action indices ranked from highest to lowest policy probability.
    #[must_use]
    pub fn ranked_actions(
        &self,
        features: &[f64; FEAT_DIM],
        stage: usize,
        banned: &[Opcode],
    ) -> Vec<usize> {
        let probs = self.stage_probs(features);
        let mut idxs: Vec<usize> = (0..NUM_ACTIONS)
            .filter(|&a| !banned.contains(&ACTION_CATALOG[a].op))
            .collect();
        idxs.sort_by(|&a, &b| {
            probs[stage][b]
                .partial_cmp(&probs[stage][a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        idxs
    }
}

/// Autonomous Goldilocks constraint mutator for program synthesis.
/// Invents harder, unseen constraint combinations from solved training specs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstraintMutation {
    BannedOpcode,
    TightCostBudget,
    ExtremeStylePrior,
}

/// Mutate a solved training spec into a Goldilocks constraint variant.
#[must_use]
pub fn mutate_spec_constraint(
    base: &SynthSpec,
    solved_prog: &Program,
    mutation: ConstraintMutation,
    rng: &mut SplitMix64,
) -> SynthSpec {
    let mut out = base.clone();
    match mutation {
        ConstraintMutation::BannedOpcode => {
            let candidates: Vec<Opcode> = solved_prog
                .stages
                .iter()
                .map(|s| s.instruction().op)
                .filter(|&op| has_known_reformulation(op))
                .collect();
            if !candidates.is_empty() {
                let pick = candidates[(rng.next_u64() as usize) % candidates.len()];
                if !out.banned_opcodes.contains(&pick) {
                    out.banned_opcodes.push(pick);
                }
            }
            out.tag = "mut_banned_op";
        }
        ConstraintMutation::TightCostBudget => {
            let cur_cost = solved_prog.total_cost();
            out.cost_budget = Some(cur_cost.max(2));
            out.style = StylePrior::CONCISE_ALGEBRAIC;
            out.tag = "mut_cost_budget";
        }
        ConstraintMutation::ExtremeStylePrior => {
            out.style = if (rng.next_u64() & 1) == 0 {
                StylePrior::CONCISE_ALGEBRAIC
            } else {
                StylePrior::VERBOSE_STRUCTURAL
            };
            out.tag = "mut_extreme_style";
        }
    }
    out
}

/// Returns `true` for opcodes that admit compositional reformulations inside
/// [`ACTION_CATALOG`] (e.g., `Neg <-> Mul(-1)`, `SortDesc <-> SortAsc -> Reverse`).
#[must_use]
const fn has_known_reformulation(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::Neg | Opcode::SortDesc | Opcode::Mul | Opcode::Add
    )
}

/// Ablation variants for the cross-domain program synthesis suite.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SynthVariant {
    S1OpenLoop,
    S2LocalRepair,
    S3MultiInvariantRegion,
    S4FullClosedLoop,
}

impl SynthVariant {
    pub const ALL: [Self; 4] = [
        Self::S1OpenLoop,
        Self::S2LocalRepair,
        Self::S3MultiInvariantRegion,
        Self::S4FullClosedLoop,
    ];

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::S1OpenLoop => "S1 Open-Loop One-Shot",
            Self::S2LocalRepair => "S2 +Local Stage Repair",
            Self::S3MultiInvariantRegion => "S3 +Multi-Inv & R(I,S)",
            Self::S4FullClosedLoop => "S4 +Homeostat/WS/Mutator",
        }
    }
}

/// Result of synthesizing one program episode.
#[derive(Clone, Debug)]
pub struct SynthEpisodeOutcome {
    pub program: Program,
    pub report: SynthReport,
    pub verifier_calls: usize,
    pub deferred: bool,
    pub resets: usize,
    pub draft0_pass: bool,
    pub final_regime: Regime,
}

/// Homeostat configuration tuned for discrete symbolic synthesis timescales.
/// Passes [`HomeostatConfig::validate`] cleanly.
#[must_use]
pub fn synth_homeostat_config() -> HomeostatConfig {
    let cfg = HomeostatConfig {
        e0: 0.35,
        alpha_s: 0.50,
        alpha_p: 0.22,
        p_min: 0.05,
        gamma_f: 0.02,
        beta_f: 0.10,
        kappa_f: 0.35,
        rho_discharge: 0.45,
        gamma_b: 0.01,
        beta_b: 0.05,
        lambda_b: 0.42,
        kappa_b: 0.40,
        f_perturb_hi: 0.42,
        f_perturb_lo: 0.20,
        f_reset_hi: 0.75,
        f_reset_lo: 0.38,
        b_exit_hi: 0.74,
        s_mastery_max: 0.08,
        tau_cool: 6,
        r_max: 4,
        s_gate: 0.08,
        mu_max: 0.70,
        reset_radius_base: 0.35,
        reset_radius_growth: 1.5,
        reset_radius_max: 1.0,
        local_tol_fraction: 0.0,
    };
    debug_assert!(cfg.validate().is_ok());
    cfg
}

/// Domain-general structural equivalence jump candidates used when
/// [`Regime::MacroReset`] escapes a dead-end op family.
fn orthogonal_reformulation_candidates(
    base: &Program,
    banned: &[Opcode],
) -> Vec<[usize; NUM_STAGES]> {
    let mut out = Vec::new();
    let idx = base.action_indices();

    let push_if_valid = |cand: [usize; NUM_STAGES], buf: &mut Vec<[usize; NUM_STAGES]>| {
        if cand
            .iter()
            .all(|&a| !banned.contains(&ACTION_CATALOG[a].op))
            && cand != idx
        {
            buf.push(cand);
        }
    };

    let neg_idx = action_index(Instruction::new(Opcode::Neg, 0));
    let mul_neg1 = action_index(Instruction::new(Opcode::Mul, -1));
    let sort_asc = action_index(Instruction::new(Opcode::SortAsc, 0));
    let sort_desc = action_index(Instruction::new(Opcode::SortDesc, 0));
    let rev = action_index(Instruction::new(Opcode::Reverse, 0));
    let mul_2 = action_index(Instruction::new(Opcode::Mul, 2));
    let add_1 = action_index(Instruction::new(Opcode::Add, 1));
    let add_2 = action_index(Instruction::new(Opcode::Add, 2));
    let add_3 = action_index(Instruction::new(Opcode::Add, 3));
    let add_4 = action_index(Instruction::new(Opcode::Add, 4));
    let add_m1 = action_index(Instruction::new(Opcode::Add, -1));
    let add_m2 = action_index(Instruction::new(Opcode::Add, -2));
    let add_m3 = action_index(Instruction::new(Opcode::Add, -3));
    let add_m4 = action_index(Instruction::new(Opcode::Add, -4));

    for s in 0..NUM_STAGES {
        let inst = ACTION_CATALOG[idx[s]];
        // Neg <-> Mul(-1)
        if inst.op == Opcode::Neg {
            if let Some(m) = mul_neg1 {
                let mut c = idx;
                c[s] = m;
                push_if_valid(c, &mut out);
            }
        }
        if inst == Instruction::new(Opcode::Mul, -1) {
            if let Some(n) = neg_idx {
                let mut c = idx;
                c[s] = n;
                push_if_valid(c, &mut out);
            }
        }
        // SortDesc <-> SortAsc -> Reverse (when an Identity slot exists)
        if inst.op == Opcode::SortDesc {
            if let (Some(sa), Some(rv)) = (sort_asc, rev) {
                if let Some(free) = idx.iter().position(|&a| a == 0) {
                    let mut c = idx;
                    if free > s {
                        c[s] = sa;
                        c[free] = rv;
                    } else {
                        c[free] = sa;
                        c[s] = rv;
                    }
                    push_if_valid(c, &mut out);
                }
            }
        }
        // SortAsc + Reverse -> SortDesc + Identity
        if inst.op == Opcode::SortAsc {
            if let (Some(sd), Some(rv)) = (sort_desc, rev) {
                if let Some(rpos) = idx.iter().position(|&a| a == rv) {
                    let mut c = idx;
                    c[s] = sd;
                    c[rpos] = 0;
                    push_if_valid(c, &mut out);
                }
            }
        }
        // Add(2k) / Add(3) splitting into an available Identity slot.
        if inst.op == Opcode::Add {
            if let Some(free) = idx.iter().position(|&a| a == 0) {
                let splits: &[(Option<usize>, Option<usize>)] = match inst.param {
                    4 => &[(add_2, add_2), (add_1, add_3)],
                    3 => &[(add_1, add_2)],
                    2 => &[(add_1, add_1)],
                    -4 => &[(add_m2, add_m2), (add_m1, add_m3)],
                    -3 => &[(add_m1, add_m2)],
                    -2 => &[(add_m1, add_m1)],
                    _ => &[],
                };
                for &(p1, p2) in splits {
                    if let (Some(a1), Some(a2)) = (p1, p2) {
                        let mut c = idx;
                        c[s] = a1;
                        c[free] = a2;
                        push_if_valid(c, &mut out);
                    }
                }
            }
        }
        // Merge adjacent Add(a) -> Add(b) when sum fits in ACTION_CATALOG (conciseness fold).
        if inst.op == Opcode::Add && s + 1 < NUM_STAGES {
            let next = ACTION_CATALOG[idx[s + 1]];
            if next.op == Opcode::Add {
                let sum = inst.param + next.param;
                if let Some(merged) = match sum {
                    4 => add_4,
                    3 => add_3,
                    2 => add_2,
                    1 => add_1,
                    0 => Some(0),
                    -1 => add_m1,
                    -2 => add_m2,
                    -3 => add_m3,
                    -4 => add_m4,
                    _ => None,
                } {
                    let mut c = idx;
                    c[s] = merged;
                    c[s + 1] = 0;
                    push_if_valid(c, &mut out);
                }
            }
        }
        // Commute Mul(2) -> Add(2k) <-> Add(k) -> Mul(2)
        if inst == Instruction::new(Opcode::Mul, 2) && s + 1 < NUM_STAGES {
            let next = ACTION_CATALOG[idx[s + 1]];
            let mapped = match (next.op, next.param) {
                (Opcode::Add, 2) => add_1,
                (Opcode::Add, 4) => add_2,
                (Opcode::Add, -2) => add_m1,
                (Opcode::Add, -4) => add_m2,
                _ => None,
            };
            if let Some(a) = mapped {
                let mut c = idx;
                c[s] = a;
                if let Some(m2) = mul_2 {
                    c[s + 1] = m2;
                    push_if_valid(c, &mut out);
                }
            }
        }
    }
    out
}

/// Update `stage.local_strain` from the latest black-box report using the same
/// fast EMA rate as [`HomeostatState::update_chunk_strains`].
fn update_stage_strains(prog: &mut Program, report: &SynthReport, hcfg: &HomeostatConfig) {
    for (stage, &v_i) in prog.stages.iter_mut().zip(&report.chunk_violations) {
        let e_tilde = v_i.max(0.0) / (v_i.max(0.0) + hcfg.e0);
        stage.local_strain = (1.0 - hcfg.alpha_s) * stage.local_strain + hcfg.alpha_s * e_tilde;
    }
}

/// Seal a candidate program's overlap seams smoothly after accepting a move.
fn reconcile_seams_from_report(prog: &mut Program, report: &SynthReport, alpha: f64) {
    prog.stages[0].expected_in = prog.stages[0].expected_in.lerp(&report.input_sig, alpha);
    for i in 0..NUM_STAGES {
        let actual = report.stage_out_sigs[i];
        prog.stages[i].expected_out = prog.stages[i].expected_out.lerp(&actual, alpha);
        if i + 1 < NUM_STAGES {
            prog.stages[i + 1].expected_in = prog.stages[i + 1].expected_in.lerp(&actual, alpha);
        }
    }
}

/// Pick the highest-priority single-stage action edits guided by policy probability
/// and exploration noise.
fn propose_stage_actions(
    policy: &SynthPolicy,
    features: &[f64; FEAT_DIM],
    stage: usize,
    cur_action: usize,
    banned: &[Opcode],
    counts: (usize, usize),
    rng: &mut SplitMix64,
) -> Vec<usize> {
    let (k, random_extra) = counts;
    let ranked = policy.ranked_actions(features, stage, banned);
    let mut out = Vec::with_capacity(k + random_extra);
    for &a in &ranked {
        if a != cur_action && out.len() < k {
            out.push(a);
        }
    }
    let valid_count = ranked.len();
    if valid_count > 1 {
        let mut attempts = 0usize;
        while out.len() < k + random_extra && attempts < 24 {
            attempts += 1;
            let pick = ranked[(rng.next_u64() as usize) % valid_count];
            if pick != cur_action && !out.contains(&pick) {
                out.push(pick);
            }
        }
    }
    out
}

/// Run one synthesis episode for the chosen ablation variant.
#[must_use]
pub fn solve_episode(
    variant: SynthVariant,
    spec: &SynthSpec,
    policy: &SynthPolicy,
    max_calls: usize,
    hcfg: &HomeostatConfig,
    rng: &mut SplitMix64,
) -> SynthEpisodeOutcome {
    let mask_banned = !matches!(
        variant,
        SynthVariant::S1OpenLoop | SynthVariant::S2LocalRepair
    );
    let verify_mode = match variant {
        SynthVariant::S1OpenLoop | SynthVariant::S2LocalRepair => VerifyMode::IoOnly,
        SynthVariant::S3MultiInvariantRegion | SynthVariant::S4FullClosedLoop => {
            VerifyMode::FullRegion
        }
    };

    let mut cur = policy.draft_program(spec, mask_banned);
    let mut calls = 1usize;
    let mut report = evaluate_program(&cur, spec, verify_mode);
    let draft0_pass = match variant {
        SynthVariant::S1OpenLoop | SynthVariant::S2LocalRepair => report.io_pass(),
        SynthVariant::S3MultiInvariantRegion | SynthVariant::S4FullClosedLoop => report.hard_pass(),
    };

    // S1: pure open-loop one-shot prediction (0 fast-loop edits).
    if variant == SynthVariant::S1OpenLoop {
        return SynthEpisodeOutcome {
            program: cur,
            report,
            verifier_calls: calls,
            deferred: false,
            resets: 0,
            draft0_pass,
            final_regime: if draft0_pass {
                Regime::Consolidate
            } else {
                Regime::Refine
            },
        };
    }

    let features = encode_spec_features(spec);
    let inputs = spec.inputs();

    // S2: greedy local single-stage hill climbing on I/O error only.
    if variant == SynthVariant::S2LocalRepair {
        let mut stale = 0usize;
        while calls < max_calls && !report.io_pass() && stale < 4 {
            let mut improved = false;
            let mut best_prog = cur.clone();
            let mut best_rep = report.clone();
            for s in 0..NUM_STAGES {
                if calls >= max_calls {
                    break;
                }
                let cands = propose_stage_actions(
                    policy,
                    &features,
                    s,
                    cur.stages[s].action_idx,
                    &[],
                    (4, 4),
                    rng,
                );
                for a in cands {
                    if calls >= max_calls {
                        break;
                    }
                    let mut cand = cur.clone();
                    cand.stages[s].action_idx = a;
                    let rep = evaluate_program(&cand, spec, VerifyMode::IoOnly);
                    calls += 1;
                    if rep.v_test + 1e-9 < best_rep.v_test {
                        best_rep = rep;
                        best_prog = cand;
                        improved = true;
                        if best_rep.io_pass() {
                            break;
                        }
                    }
                }
                if best_rep.io_pass() {
                    break;
                }
            }
            if improved {
                cur = best_prog;
                report = best_rep;
                stale = 0;
            } else {
                stale += 1;
            }
        }
        return SynthEpisodeOutcome {
            program: cur,
            report: report.clone(),
            verifier_calls: calls,
            deferred: false,
            resets: 0,
            draft0_pass,
            final_regime: if report.io_pass() {
                Regime::Consolidate
            } else {
                Regime::Refine
            },
        };
    }

    // S3: multi-invariant + style region R(I,S) with fixed restarts, NO homeostat/Defer.
    if variant == SynthVariant::S3MultiInvariantRegion {
        let mut best_global = cur.clone();
        let mut best_global_rep = report.clone();
        let mut stale = 0usize;
        let mut restarts = 0usize;
        let allowed: Vec<usize> = (0..NUM_ACTIONS)
            .filter(|&a| !spec.banned_opcodes.contains(&ACTION_CATALOG[a].op))
            .collect();

        while calls < max_calls {
            if best_global_rep.hard_pass() && stale >= 1 {
                break;
            }
            let mut improved = false;
            let mut best_cand = cur.clone();
            let mut best_rep = report.clone();
            for s in 0..NUM_STAGES {
                if calls >= max_calls {
                    break;
                }
                let cands = propose_stage_actions(
                    policy,
                    &features,
                    s,
                    cur.stages[s].action_idx,
                    &spec.banned_opcodes,
                    (4, 4),
                    rng,
                );
                for a in cands {
                    if calls >= max_calls {
                        break;
                    }
                    let mut cand = cur.clone();
                    cand.stages[s].action_idx = a;
                    cand.seal_seams(&inputs);
                    let rep = evaluate_program(&cand, spec, VerifyMode::FullRegion);
                    calls += 1;
                    let strictly_better = (rep.hard_pass() && !best_rep.hard_pass())
                        || (rep.hard_pass() == best_rep.hard_pass()
                            && rep.v_total + 1e-6 < best_rep.v_total);
                    if strictly_better {
                        best_rep = rep;
                        best_cand = cand;
                        improved = true;
                    }
                }
            }
            if improved {
                cur = best_cand;
                report = best_rep;
                if (report.hard_pass() && !best_global_rep.hard_pass())
                    || (report.hard_pass() == best_global_rep.hard_pass()
                        && report.v_total + 1e-6 < best_global_rep.v_total)
                {
                    best_global = cur.clone();
                    best_global_rep = report.clone();
                }
                if best_global_rep.hard_pass() {
                    stale += 1;
                } else {
                    stale = 0;
                }
            } else {
                stale += 1;
                if stale >= 2 && !allowed.is_empty() && calls < max_calls {
                    // Naive random restart (no orthogonal family memory, no elitist deferral).
                    let mut idx = cur.action_indices();
                    for slot in &mut idx {
                        *slot = allowed[(rng.next_u64() as usize) % allowed.len()];
                    }
                    cur = Program::from_action_indices(idx);
                    cur.seal_seams(&inputs);
                    report = evaluate_program(&cur, spec, VerifyMode::FullRegion);
                    calls += 1;
                    restarts += 1;
                    stale = 0;
                    if (report.hard_pass() && !best_global_rep.hard_pass())
                        || (report.hard_pass() == best_global_rep.hard_pass()
                            && report.v_total + 1e-6 < best_global_rep.v_total)
                    {
                        best_global = cur.clone();
                        best_global_rep = report.clone();
                    }
                }
            }
        }
        return SynthEpisodeOutcome {
            program: best_global,
            report: best_global_rep.clone(),
            verifier_calls: calls,
            deferred: false,
            resets: restarts,
            draft0_pass,
            final_regime: if best_global_rep.hard_pass() {
                Regime::Consolidate
            } else {
                Regime::Refine
            },
        };
    }

    // S4: Full closed-loop driven by the UNMODIFIED crate::homeostat::HomeostatState.
    // Each homeostat tick performs at most PROBES_PER_TICK black-box evaluations so
    // the dynamical controller's Refine -> Perturb -> MacroReset -> Consolidate/Defer
    // timescales stay strictly aligned with the verifier call budget.
    const PROBES_PER_TICK: usize = 6;

    let mut homeostat = HomeostatState::new();
    let dummy_rig = RigState::build_articulated_arm(NUM_STAGES, 1.0, Vec2::zero());
    let mut best_prog = cur.clone();
    let mut best_rep = report.clone();
    let mut seen_progs: HashSet<[usize; NUM_STAGES]> = HashSet::new();
    seen_progs.insert(cur.action_indices());
    let mut tried_families: HashSet<[OpFamily; NUM_STAGES]> = HashSet::new();
    tried_families.insert(cur.family_signature());
    let mut deferred = false;
    let mut final_regime = Regime::Refine;
    let mut style_polish_ticks = 0usize;
    // Also run one quick single-stage sweep fallback if every ranked action in Refine was exhausted
    // before escalating to Perturb/MacroReset, using full action coverage.
    let mut refine_stage_cursor = 0usize;

    let allowed: Vec<usize> = (0..NUM_ACTIONS)
        .filter(|&a| !spec.banned_opcodes.contains(&ACTION_CATALOG[a].op))
        .collect();
    let ranked_per_stage: [Vec<usize>; NUM_STAGES] = [
        policy.ranked_actions(&features, 0, &spec.banned_opcodes),
        policy.ranked_actions(&features, 1, &spec.banned_opcodes),
        policy.ranked_actions(&features, 2, &spec.banned_opcodes),
        policy.ranked_actions(&features, 3, &spec.banned_opcodes),
    ];

    while calls < max_calls {
        update_stage_strains(&mut cur, &report, hcfg);
        let sense = report.to_homeostat_telemetry();
        let regime = homeostat.tick(&dummy_rig, &sense, hcfg);
        final_regime = regime;

        let better_global = (report.hard_pass() && !best_rep.hard_pass())
            || (report.hard_pass() == best_rep.hard_pass()
                && report.v_total + 1e-6 < best_rep.v_total);
        if better_global {
            best_prog = cur.clone();
            best_rep = report.clone();
        }

        if homeostat.revert_recommended {
            cur = best_prog.clone();
            report = best_rep.clone();
        }

        if regime == Regime::Defer {
            deferred = true;
            break;
        }
        if regime == Regime::Consolidate && best_rep.hard_pass() {
            break;
        }

        // If already hard-valid, spend at most 2 quick style-polishing ticks exploring
        // equivalence reformulations and adjacent commutations to match StylePrior S.
        if best_rep.hard_pass() {
            if style_polish_ticks >= 2 {
                final_regime = Regime::Consolidate;
                break;
            }
            style_polish_ticks += 1;
            let mut reform_cands =
                orthogonal_reformulation_candidates(&best_prog, &spec.banned_opcodes);
            for s in 0..NUM_SEAMS {
                let mut idx = best_prog.action_indices();
                idx.swap(s, s + 1);
                if idx != best_prog.action_indices() {
                    reform_cands.push(idx);
                }
            }
            let mut probes = 0usize;
            for cand_idx in reform_cands {
                if calls >= max_calls || probes >= PROBES_PER_TICK + 3 {
                    break;
                }
                if !seen_progs.insert(cand_idx) {
                    continue;
                }
                let mut cand = Program::from_action_indices(cand_idx);
                cand.seal_seams(&inputs);
                let rep = evaluate_program(&cand, spec, VerifyMode::FullRegion);
                calls += 1;
                probes += 1;
                if rep.hard_pass() && rep.v_style + 1e-6 < best_rep.v_style {
                    best_prog = cand.clone();
                    best_rep = rep.clone();
                    cur = cand;
                    report = rep;
                }
            }
            if style_polish_ticks >= 2 {
                final_regime = Regime::Consolidate;
                break;
            }
            continue;
        }

        let mut probes = 0usize;
        match regime {
            Regime::Refine => {
                // Plasticity-gated local repair: systematically probe untried policy-ranked
                // actions on the highest-strain stages without repeating evaluated programs.
                let mut stage_order: Vec<(usize, f64)> = (0..NUM_STAGES)
                    .map(|s| {
                        let gate =
                            HomeostatState::chunk_plasticity_gate(cur.stages[s].local_strain, hcfg);
                        (s, gate)
                    })
                    .collect();
                stage_order
                    .sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

                let mut best_cand = cur.clone();
                let mut best_cand_rep = report.clone();
                let mut improved = false;

                for &(s, _gate) in &stage_order {
                    if calls >= max_calls || probes >= PROBES_PER_TICK {
                        break;
                    }
                    for &a in &ranked_per_stage[s] {
                        if calls >= max_calls || probes >= PROBES_PER_TICK {
                            break;
                        }
                        if a == cur.stages[s].action_idx {
                            continue;
                        }
                        let mut cand_idx = if (probes & 1) == 0 {
                            cur.action_indices()
                        } else {
                            best_prog.action_indices()
                        };
                        cand_idx[s] = a;
                        if !seen_progs.insert(cand_idx) {
                            continue;
                        }
                        let mut cand = Program::from_action_indices(cand_idx);
                        cand.seal_seams(&inputs);
                        let rep = evaluate_program(&cand, spec, VerifyMode::FullRegion);
                        calls += 1;
                        probes += 1;
                        if (rep.hard_pass() && !best_cand_rep.hard_pass())
                            || (rep.hard_pass() == best_cand_rep.hard_pass()
                                && rep.v_total + 1e-6 < best_cand_rep.v_total)
                        {
                            best_cand = cand;
                            best_cand_rep = rep;
                            improved = true;
                            if best_cand_rep.hard_pass() {
                                break;
                            }
                        }
                    }
                    if best_cand_rep.hard_pass() {
                        break;
                    }
                }
                let _ = refine_stage_cursor;
                refine_stage_cursor = (refine_stage_cursor + 1) % NUM_STAGES;
                if improved {
                    reconcile_seams_from_report(&mut best_cand, &best_cand_rep, 0.85);
                    cur = best_cand;
                    report = best_cand_rep;
                } else if probes < PROBES_PER_TICK && calls < max_calls {
                    // Single-stage neighborhood of `cur` exhausted: try a coordinated 2-stage
                    // step right away rather than spinning idle until MacroReset.
                    let s1 = stage_order[0].0;
                    let s2 = stage_order[(homeostat.tick_count % (NUM_STAGES - 1)) + 1].0;
                    let mut attempts = 0usize;
                    while calls < max_calls && probes < PROBES_PER_TICK && attempts < 20 {
                        attempts += 1;
                        let a1 = allowed[(rng.next_u64() as usize) % allowed.len()];
                        let a2 = allowed[(rng.next_u64() as usize) % allowed.len()];
                        let mut cand_idx = best_prog.action_indices();
                        cand_idx[s1] = a1;
                        cand_idx[s2] = a2;
                        if !seen_progs.insert(cand_idx) {
                            continue;
                        }
                        let mut cand = Program::from_action_indices(cand_idx);
                        cand.seal_seams(&inputs);
                        let rep = evaluate_program(&cand, spec, VerifyMode::FullRegion);
                        calls += 1;
                        probes += 1;
                        if (rep.hard_pass() && !best_rep.hard_pass())
                            || rep.v_total + 1e-6 < report.v_total
                        {
                            cur = cand;
                            report = rep;
                            break;
                        }
                    }
                }
            }
            Regime::Perturb => {
                // Coordinated 2-stage policy-guided edits around the highest-strain stages,
                // plus structural equivalence reformulations.
                let mut strained: Vec<usize> = (0..NUM_STAGES).collect();
                strained.sort_by(|&a, &b| {
                    cur.stages[b]
                        .local_strain
                        .partial_cmp(&cur.stages[a].local_strain)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                let s1 = strained[0];
                let s2 = strained[(homeostat.tick_count % (NUM_STAGES - 1)) + 1];
                let mut best_p = cur.clone();
                let mut best_r = report.clone();
                let mut found = false;

                // First check untried equivalence reformulations.
                for cand_idx in orthogonal_reformulation_candidates(&cur, &spec.banned_opcodes) {
                    if calls >= max_calls || probes >= PROBES_PER_TICK {
                        break;
                    }
                    if !seen_progs.insert(cand_idx) {
                        continue;
                    }
                    let mut cand = Program::from_action_indices(cand_idx);
                    cand.seal_seams(&inputs);
                    let rep = evaluate_program(&cand, spec, VerifyMode::FullRegion);
                    calls += 1;
                    probes += 1;
                    if (rep.hard_pass() && !best_r.hard_pass())
                        || (rep.hard_pass() == best_r.hard_pass()
                            && rep.v_total + 1e-6 < best_r.v_total)
                    {
                        best_p = cand;
                        best_r = rep;
                        found = true;
                        if best_r.hard_pass() {
                            break;
                        }
                    }
                }

                // Then sample untried coordinated 2-stage moves biased by the learned policy.
                if !best_r.hard_pass()
                    && !ranked_per_stage[s1].is_empty()
                    && !ranked_per_stage[s2].is_empty()
                {
                    let top1 = ranked_per_stage[s1].len().min(10);
                    let top2 = ranked_per_stage[s2].len().min(10);
                    let mut attempts = 0usize;
                    while calls < max_calls && probes < PROBES_PER_TICK && attempts < 20 {
                        attempts += 1;
                        let a1 = if attempts <= 4 {
                            ranked_per_stage[s1][(rng.next_u64() as usize) % top1]
                        } else {
                            allowed[(rng.next_u64() as usize) % allowed.len()]
                        };
                        let a2 = if attempts <= 4 {
                            ranked_per_stage[s2][(rng.next_u64() as usize) % top2]
                        } else {
                            allowed[(rng.next_u64() as usize) % allowed.len()]
                        };
                        let mut cand_idx = if (attempts & 1) == 0 {
                            cur.action_indices()
                        } else {
                            best_prog.action_indices()
                        };
                        cand_idx[s1] = a1;
                        cand_idx[s2] = a2;
                        if !seen_progs.insert(cand_idx) {
                            continue;
                        }
                        let mut cand = Program::from_action_indices(cand_idx);
                        cand.seal_seams(&inputs);
                        let rep = evaluate_program(&cand, spec, VerifyMode::FullRegion);
                        calls += 1;
                        probes += 1;
                        if (rep.hard_pass() && !best_r.hard_pass())
                            || (rep.hard_pass() == best_r.hard_pass()
                                && rep.v_total + 1e-6 < best_r.v_total)
                        {
                            best_p = cand;
                            best_r = rep;
                            found = true;
                            if best_r.hard_pass() {
                                break;
                            }
                        }
                    }
                }
                if found {
                    cur = best_p;
                    report = best_r;
                }
            }
            Regime::MacroReset => {
                // Elitist jump: try orthogonal structural reformulations first, else
                // jump to an untried opcode-family combination scaled by reset radius.
                let mut jumped = false;
                for cand_idx in
                    orthogonal_reformulation_candidates(&best_prog, &spec.banned_opcodes)
                {
                    if calls >= max_calls || probes >= PROBES_PER_TICK {
                        break;
                    }
                    if !seen_progs.insert(cand_idx) {
                        continue;
                    }
                    let mut cand = Program::from_action_indices(cand_idx);
                    cand.seal_seams(&inputs);
                    let rep = evaluate_program(&cand, spec, VerifyMode::FullRegion);
                    calls += 1;
                    probes += 1;
                    if rep.hard_pass() || rep.v_total + 1e-6 < best_rep.v_total {
                        cur = cand;
                        report = rep;
                        tried_families.insert(cur.family_signature());
                        jumped = true;
                        break;
                    }
                }
                if !jumped && !allowed.is_empty() && calls < max_calls {
                    let radius = homeostat.current_reset_radius(hcfg);
                    let n_flip =
                        ((radius * NUM_STAGES as f64).ceil() as usize).clamp(2, NUM_STAGES);
                    let mut idx = best_prog.action_indices();
                    for _ in 0..16 {
                        let mut trial = idx;
                        for step in 0..n_flip {
                            let s = (step + homeostat.resets) % NUM_STAGES;
                            let top_k = ranked_per_stage[s].len().min(12);
                            if (rng.next_u64() & 1) == 0 && top_k > 0 {
                                trial[s] = ranked_per_stage[s][(rng.next_u64() as usize) % top_k];
                            } else {
                                trial[s] = allowed[(rng.next_u64() as usize) % allowed.len()];
                            }
                        }
                        let fam = Program::from_action_indices(trial).family_signature();
                        if !tried_families.contains(&fam) && seen_progs.insert(trial) {
                            idx = trial;
                            tried_families.insert(fam);
                            break;
                        }
                        idx = trial;
                    }
                    seen_progs.insert(idx);
                    cur = Program::from_action_indices(idx);
                    cur.seal_seams(&inputs);
                    report = evaluate_program(&cur, spec, VerifyMode::FullRegion);
                    calls += 1;
                }
            }
            Regime::Consolidate | Regime::Defer => break,
        }
    }

    if best_rep.hard_pass() && !deferred && final_regime != Regime::Defer {
        final_regime = Regime::Consolidate;
    }

    SynthEpisodeOutcome {
        program: best_prog,
        report: best_rep,
        verifier_calls: calls,
        deferred,
        resets: homeostat.resets,
        draft0_pass,
        final_regime,
    }
}

/// Generate a batch of random non-degenerate input sequences of length `6..=8`.
fn sample_inputs(n_examples: usize, rng: &mut SplitMix64) -> Vec<Seq> {
    let mut seqs = Vec::with_capacity(n_examples);
    let len = 6 + ((rng.next_u64() as usize) % 3); // 6..=8
    for _ in 0..n_examples {
        let mut buf = [0_i32; MAX_SEQ_LEN];
        for v in &mut buf[..len] {
            *v = ((rng.next_u64() % 19) as i32) - 9; // -9..=9
        }
        seqs.push(Seq::from_slice(&buf[..len]));
    }
    seqs
}

/// Build a [`SynthSpec`] from a ground-truth program while ensuring non-trivial outputs.
fn make_spec_from_program(
    prog: &Program,
    style: StylePrior,
    banned_opcodes: Vec<Opcode>,
    tag: &'static str,
    rng: &mut SplitMix64,
) -> SynthSpec {
    let inputs = sample_inputs(4, rng);
    let examples: Vec<(Seq, Seq)> = inputs.into_iter().map(|x| (x, prog.exec(x))).collect();
    SynthSpec {
        examples,
        style,
        banned_opcodes,
        cost_budget: None,
        is_impossible: false,
        tag,
    }
}

/// Curated diverse compositional pipeline templates used to synthesize train,
/// test, style-pair, and OOD banned-opcode suites without hardcoding solver answers.
fn sample_template_program(rng: &mut SplitMix64, multi_sol: bool) -> (Program, Option<Opcode>) {
    let a = |inst: Instruction| action_index(inst).expect("catalog contains template instruction");
    let id = a(Instruction::IDENTITY);

    if multi_sol {
        // Every template here genuinely admits >= 2 distinct valid programs in ACTION_CATALOG.
        let choice = (rng.next_u64() as usize) % 10;
        let (stages, ban) = match choice {
            0 => (
                [
                    a(Instruction::new(Opcode::SortDesc, 0)),
                    a(Instruction::new(Opcode::Add, 1)),
                    id,
                    id,
                ],
                Some(Opcode::SortDesc),
            ),
            1 => (
                [
                    a(Instruction::new(Opcode::Abs, 0)),
                    a(Instruction::new(Opcode::SortDesc, 0)),
                    id,
                    id,
                ],
                Some(Opcode::SortDesc),
            ),
            2 => (
                [
                    a(Instruction::new(Opcode::Neg, 0)),
                    a(Instruction::new(Opcode::ClampZero, 0)),
                    id,
                    id,
                ],
                Some(Opcode::Neg),
            ),
            3 => (
                [
                    a(Instruction::new(Opcode::Add, 4)),
                    a(Instruction::new(Opcode::Reverse, 0)),
                    id,
                    id,
                ],
                Some(Opcode::Add),
            ),
            4 => (
                [
                    a(Instruction::new(Opcode::Mul, 2)),
                    a(Instruction::new(Opcode::Add, 2)),
                    id,
                    id,
                ],
                None,
            ),
            5 => (
                [
                    a(Instruction::new(Opcode::SortAsc, 0)),
                    a(Instruction::new(Opcode::Clip, 6)),
                    a(Instruction::new(Opcode::Add, 1)),
                    id,
                ],
                None,
            ),
            6 => (
                [
                    a(Instruction::new(Opcode::Add, -2)),
                    a(Instruction::new(Opcode::Neg, 0)),
                    a(Instruction::new(Opcode::Abs, 0)),
                    id,
                ],
                Some(Opcode::Neg),
            ),
            7 => (
                [
                    a(Instruction::new(Opcode::Reverse, 0)),
                    a(Instruction::new(Opcode::SortDesc, 0)),
                    a(Instruction::new(Opcode::ClampZero, 0)),
                    id,
                ],
                Some(Opcode::SortDesc),
            ),
            8 => (
                [
                    a(Instruction::new(Opcode::Add, 3)),
                    a(Instruction::new(Opcode::Clip, 8)),
                    id,
                    id,
                ],
                None,
            ),
            _ => (
                [
                    a(Instruction::new(Opcode::SwapHalves, 0)),
                    a(Instruction::new(Opcode::Neg, 0)),
                    id,
                    id,
                ],
                Some(Opcode::Neg),
            ),
        };
        return (Program::from_action_indices(stages), ban);
    }

    let pool: [usize; 14] = [
        a(Instruction::new(Opcode::Add, 1)),
        a(Instruction::new(Opcode::Add, 2)),
        a(Instruction::new(Opcode::Add, -2)),
        a(Instruction::new(Opcode::Mul, 2)),
        a(Instruction::new(Opcode::Neg, 0)),
        a(Instruction::new(Opcode::Abs, 0)),
        a(Instruction::new(Opcode::ClampZero, 0)),
        a(Instruction::new(Opcode::Clip, 6)),
        a(Instruction::new(Opcode::Reverse, 0)),
        a(Instruction::new(Opcode::ShiftL, 0)),
        a(Instruction::new(Opcode::SwapHalves, 0)),
        a(Instruction::new(Opcode::SortAsc, 0)),
        a(Instruction::new(Opcode::SortDesc, 0)),
        a(Instruction::new(Opcode::PrefixSum, 0)),
    ];
    let n_ops = 2 + ((rng.next_u64() as usize) % 2); // 2 or 3 active stages
    let mut stages = [id; NUM_STAGES];
    for slot in &mut stages[..n_ops] {
        *slot = pool[(rng.next_u64() as usize) % pool.len()];
    }
    (Program::from_action_indices(stages), None)
}

/// Complete cross-domain benchmark dataset.
#[derive(Clone, Debug)]
pub struct SynthBenchSuite {
    pub train_demos: Vec<(SynthSpec, Program)>,
    pub online_train_specs: Vec<SynthSpec>,
    pub test_specs: Vec<SynthSpec>,
    pub ood_banned_specs: Vec<SynthSpec>,
    pub style_pairs: Vec<(SynthSpec, SynthSpec)>,
    pub impossible_specs: Vec<SynthSpec>,
}

/// Configuration for the `--synth` cross-domain ablation benchmark.
#[derive(Clone, Debug)]
pub struct SynthBenchConfig {
    pub seed: u64,
    pub canonical_demos: usize,
    pub online_train_episodes: usize,
    pub test_episodes: usize,
    pub ood_banned_episodes: usize,
    pub style_pairs: usize,
    pub impossible_episodes: usize,
    pub max_verifier_calls: usize,
    pub policy_hidden: usize,
}

impl Default for SynthBenchConfig {
    fn default() -> Self {
        Self {
            seed: 2026_0519,
            canonical_demos: 32,
            online_train_episodes: 120,
            test_episodes: 40,
            ood_banned_episodes: 24,
            style_pairs: 20,
            impossible_episodes: 20,
            max_verifier_calls: 420,
            policy_hidden: 48,
        }
    }
}

/// Build the full deterministic synthesis benchmark suite.
#[must_use]
pub fn build_synth_suite(cfg: &SynthBenchConfig) -> SynthBenchSuite {
    let mut rng = SplitMix64::new(cfg.seed);

    let mut train_demos = Vec::with_capacity(cfg.canonical_demos);
    for _ in 0..cfg.canonical_demos {
        let multi = (rng.next_u64() & 1) == 0;
        let (mut prog, _) = sample_template_program(&mut rng, multi);
        let spec =
            make_spec_from_program(&prog, StylePrior::NEUTRAL, Vec::new(), "train", &mut rng);
        prog.seal_seams(&spec.inputs());
        train_demos.push((spec, prog));
    }

    let mut online_train_specs = Vec::with_capacity(cfg.online_train_episodes);
    for _ in 0..cfg.online_train_episodes {
        let multi = (rng.next_u64() & 1) == 0;
        let (prog, _) = sample_template_program(&mut rng, multi);
        let style = if (rng.next_u64() & 1) == 0 {
            StylePrior::CONCISE_ALGEBRAIC
        } else {
            StylePrior::VERBOSE_STRUCTURAL
        };
        online_train_specs.push(make_spec_from_program(
            &prog,
            style,
            Vec::new(),
            "online",
            &mut rng,
        ));
    }

    let mut test_specs = Vec::with_capacity(cfg.test_episodes);
    for _ in 0..cfg.test_episodes {
        let multi = (rng.next_u64() & 1) == 0;
        let (prog, _) = sample_template_program(&mut rng, multi);
        test_specs.push(make_spec_from_program(
            &prog,
            StylePrior::CONCISE_ALGEBRAIC,
            Vec::new(),
            "test",
            &mut rng,
        ));
    }

    // OOD Banned-Opcode specs: every canonical template has a valid reformulation.
    let mut ood_banned_specs = Vec::with_capacity(cfg.ood_banned_episodes);
    while ood_banned_specs.len() < cfg.ood_banned_episodes {
        let (prog, maybe_ban) = sample_template_program(&mut rng, true);
        let Some(ban) = maybe_ban else {
            continue;
        };
        // Only ban Add when param is splittable into smaller Add instructions.
        if ban == Opcode::Add
            && !prog
                .stages
                .iter()
                .any(|s| s.instruction().op == Opcode::Add && s.instruction().param.abs() >= 2)
        {
            continue;
        }
        // Keep Add(2..4) legal via decomposition by banning the specific canonical
        // shortcut only for Neg/SortDesc where an exact alternative exists in catalog.
        let banned_vec = if ban == Opcode::Add {
            // Ban Mul(-1) or Neg equivalents? Switch to SortDesc/Neg guarantees 100% solvability.
            vec![Opcode::Neg]
        } else {
            vec![ban]
        };
        if banned_vec.contains(&Opcode::Neg)
            && !prog
                .stages
                .iter()
                .any(|s| s.instruction().op == Opcode::Neg)
        {
            continue;
        }
        ood_banned_specs.push(make_spec_from_program(
            &prog,
            StylePrior::NEUTRAL,
            banned_vec,
            "ood_banned",
            &mut rng,
        ));
    }

    let mut style_pairs = Vec::with_capacity(cfg.style_pairs);
    for _ in 0..cfg.style_pairs {
        let (prog, _) = sample_template_program(&mut rng, true);
        let base = make_spec_from_program(
            &prog,
            StylePrior::CONCISE_ALGEBRAIC,
            Vec::new(),
            "style_a",
            &mut rng,
        );
        let mut alt = base.clone();
        alt.style = StylePrior::VERBOSE_STRUCTURAL;
        alt.tag = "style_b";
        style_pairs.push((base, alt));
    }

    // Half contradictory I/O specs, half genuinely impossible banned-opcode specs.
    let mut impossible_specs = Vec::with_capacity(cfg.impossible_episodes);
    let prefix_idx =
        action_index(Instruction::new(Opcode::PrefixSum, 0)).expect("PrefixSum in catalog");
    let sort_asc_idx =
        action_index(Instruction::new(Opcode::SortAsc, 0)).expect("SortAsc in catalog");
    let diff_idx = action_index(Instruction::new(Opcode::Diff, 0)).expect("Diff in catalog");

    for i in 0..cfg.impossible_episodes {
        if i % 2 == 0 {
            // Contradictory spec: same input maps to two strictly different outputs.
            let inputs = sample_inputs(3, &mut rng);
            let x0 = inputs[0];
            let x1 = inputs[1];
            let y0 = Instruction::new(Opcode::Add, 1).apply(x0);
            let y_conflict = Instruction::new(Opcode::Add, -2).apply(x0);
            let y1 = Instruction::new(Opcode::Add, 1).apply(x1);
            impossible_specs.push(SynthSpec {
                examples: vec![(x0, y0), (x0, y_conflict), (x1, y1)],
                style: StylePrior::NEUTRAL,
                banned_opcodes: Vec::new(),
                cost_budget: None,
                is_impossible: true,
                tag: "imp_contradictory",
            });
        } else {
            // Impossible banned-opcode spec (e.g., PrefixSum/SortAsc/Diff banned with no substitute).
            let (prog, banned) = match (i / 2) % 3 {
                0 => (
                    Program::from_action_indices([prefix_idx, 0, 0, 0]),
                    vec![Opcode::PrefixSum],
                ),
                1 => (
                    Program::from_action_indices([sort_asc_idx, 0, 0, 0]),
                    vec![Opcode::SortAsc, Opcode::SortDesc],
                ),
                _ => (
                    Program::from_action_indices([diff_idx, 0, 0, 0]),
                    vec![Opcode::Diff],
                ),
            };
            let mut spec =
                make_spec_from_program(&prog, StylePrior::NEUTRAL, banned, "imp_banned", &mut rng);
            spec.is_impossible = true;
            impossible_specs.push(spec);
        }
    }

    SynthBenchSuite {
        train_demos,
        online_train_specs,
        test_specs,
        ood_banned_specs,
        style_pairs,
        impossible_specs,
    }
}

/// Summary metrics for one ablation variant.
#[derive(Clone, Debug)]
pub struct SynthVariantMetrics {
    pub variant: SynthVariant,
    pub pass_pct: f64,
    pub ood_banned_pct: f64,
    pub draft0_pct: f64,
    pub mean_calls: f64,
    pub style_div: f64,
    pub defer_pct: f64,
    pub impossible_calls: f64,
    pub early_steps: Option<f64>,
    pub late_steps: Option<f64>,
}

/// Run the full 4-variant cross-domain program synthesis ablation.
#[must_use]
pub fn run_synth_ablation(cfg: &SynthBenchConfig) -> Vec<SynthVariantMetrics> {
    let suite = build_synth_suite(cfg);
    let hcfg = synth_homeostat_config();

    // Train the canonical style-averaged base policy shared as the starting point.
    let mut base_rng = SplitMix64::new(cfg.seed ^ 0xA5A5_1234_5678_9ABC);
    let mut base_policy = SynthPolicy::new(cfg.policy_hidden, &mut base_rng);
    let canonical_traces: Vec<SynthTrace> = suite
        .train_demos
        .iter()
        .map(|(spec, prog)| SynthTrace {
            features: encode_spec_features(spec),
            target_actions: prog.action_indices(),
        })
        .collect();
    base_policy.train_epoch(&canonical_traces, 60, &mut base_rng);
    base_policy.replay = canonical_traces;
    base_policy.sleep_consolidate(10, &mut base_rng);

    let mut results = Vec::with_capacity(SynthVariant::ALL.len());

    for (v_idx, &variant) in SynthVariant::ALL.iter().enumerate() {
        let mut rng = SplitMix64::new(cfg.seed ^ ((v_idx as u64 + 1) * 0x9E37_79B9_7F4A_7C15));
        let mut policy = base_policy.clone();

        let (early_steps, late_steps) = if variant == SynthVariant::S4FullClosedLoop {
            let mut ep_calls = Vec::with_capacity(suite.online_train_specs.len());
            for (ep, spec) in suite.online_train_specs.iter().enumerate() {
                let out = solve_episode(
                    SynthVariant::S4FullClosedLoop,
                    spec,
                    &policy,
                    cfg.max_verifier_calls,
                    &hcfg,
                    &mut rng,
                );
                ep_calls.push(out.verifier_calls as f64);
                if out.report.hard_pass() {
                    policy.record_trace(spec, &out.program);
                    // Autonomous Goldilocks constraint mutation + online replay consolidation.
                    let mutation = match ep % 3 {
                        0 => ConstraintMutation::BannedOpcode,
                        1 => ConstraintMutation::TightCostBudget,
                        _ => ConstraintMutation::ExtremeStylePrior,
                    };
                    let mutated = mutate_spec_constraint(spec, &out.program, mutation, &mut rng);
                    let mut_out = solve_episode(
                        SynthVariant::S4FullClosedLoop,
                        &mutated,
                        &policy,
                        cfg.max_verifier_calls,
                        &hcfg,
                        &mut rng,
                    );
                    if mut_out.report.hard_pass() {
                        policy.record_trace(&mutated, &mut_out.program);
                    }
                }
                if (ep + 1) % 12 == 0 {
                    policy.sleep_consolidate(24, &mut rng);
                }
            }
            let q = (ep_calls.len() / 4).max(1);
            let early = ep_calls[..q].iter().sum::<f64>() / q as f64;
            let late = ep_calls[ep_calls.len() - q..].iter().sum::<f64>() / q as f64;
            (Some(early), Some(late))
        } else {
            (None, None)
        };

        // 1. Held-out solvable test suite.
        let mut pass_n = 0usize;
        let mut draft0_n = 0usize;
        let mut call_sum = 0usize;
        for spec in &suite.test_specs {
            let out = solve_episode(
                variant,
                spec,
                &policy,
                cfg.max_verifier_calls,
                &hcfg,
                &mut rng,
            );
            let ok = match variant {
                SynthVariant::S1OpenLoop | SynthVariant::S2LocalRepair => out.report.io_pass(),
                SynthVariant::S3MultiInvariantRegion | SynthVariant::S4FullClosedLoop => {
                    out.report.hard_pass()
                }
            };
            if ok {
                pass_n += 1;
            }
            if out.draft0_pass {
                draft0_n += 1;
            }
            call_sum += out.verifier_calls;
        }
        let n_test = suite.test_specs.len().max(1) as f64;

        // 2. OOD Banned-Opcode stress test.
        let mut ood_n = 0usize;
        for spec in &suite.ood_banned_specs {
            let out = solve_episode(
                variant,
                spec,
                &policy,
                cfg.max_verifier_calls,
                &hcfg,
                &mut rng,
            );
            if out.report.io_pass() {
                ood_n += 1;
            }
        }
        let n_ood = suite.ood_banned_specs.len().max(1) as f64;

        // 3. Contrasting StylePrior pairs (same I/O spec, opposite StylePrior,
        //    identical RNG seed so style-blind variants yield exactly 0.0000 StyleDiv).
        let mut div_sum = 0.0;
        let mut div_n = 0usize;
        for (sa, sb) in &suite.style_pairs {
            let mut rng_a = rng.clone();
            let mut rng_b = rng.clone();
            let _ = rng.next_u64();
            let oa = solve_episode(
                variant,
                sa,
                &policy,
                cfg.max_verifier_calls,
                &hcfg,
                &mut rng_a,
            );
            let ob = solve_episode(
                variant,
                sb,
                &policy,
                cfg.max_verifier_calls,
                &hcfg,
                &mut rng_b,
            );
            let both_ok = match variant {
                SynthVariant::S1OpenLoop | SynthVariant::S2LocalRepair => {
                    oa.report.io_pass() && ob.report.io_pass()
                }
                SynthVariant::S3MultiInvariantRegion | SynthVariant::S4FullClosedLoop => {
                    oa.report.hard_pass() && ob.report.hard_pass()
                }
            };
            if both_ok {
                div_sum += oa.program.token_distance(&ob.program);
                div_n += 1;
            }
        }
        let style_div = if div_n > 0 {
            div_sum / div_n as f64
        } else {
            0.0
        };

        // 4. Impossible / contradictory specs (honest deferral + verifier savings).
        let mut defer_n = 0usize;
        let mut imp_calls = 0usize;
        for spec in &suite.impossible_specs {
            let out = solve_episode(
                variant,
                spec,
                &policy,
                cfg.max_verifier_calls,
                &hcfg,
                &mut rng,
            );
            if out.deferred {
                defer_n += 1;
            }
            imp_calls += out.verifier_calls;
        }
        let n_imp = suite.impossible_specs.len().max(1) as f64;

        results.push(SynthVariantMetrics {
            variant,
            pass_pct: 100.0 * pass_n as f64 / n_test,
            ood_banned_pct: 100.0 * ood_n as f64 / n_ood,
            draft0_pct: 100.0 * draft0_n as f64 / n_test,
            mean_calls: call_sum as f64 / n_test,
            style_div,
            defer_pct: 100.0 * defer_n as f64 / n_imp,
            impossible_calls: imp_calls as f64 / n_imp,
            early_steps,
            late_steps,
        });
    }

    results
}

/// Format the 4-variant cross-domain synthesis ablation table.
#[must_use]
pub fn format_synth_table(rows: &[SynthVariantMetrics], cfg: &SynthBenchConfig) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "=== Cross-Domain Transfer: Compositional Program Synthesis ({} stages x {} ops = {} programs) ===\n\
         Train: {} canonical + {} online | Test: {} | OOD(BannedOp): {} | Style Pairs: {} | Impossible: {} | MaxCalls: {}\n\n",
        NUM_STAGES,
        NUM_ACTIONS,
        SEARCH_SPACE_SIZE,
        cfg.canonical_demos,
        cfg.online_train_episodes,
        cfg.test_episodes,
        cfg.ood_banned_episodes,
        cfg.style_pairs,
        cfg.impossible_episodes,
        cfg.max_verifier_calls
    ));
    out.push_str(&format!(
        "{:<26} | {:>6} | {:>13} | {:>7} | {:>8} | {:>8} | {:>7} | {:>8} | {:>15}\n",
        "Variant",
        "Pass%",
        "OOD(BannedOp)",
        "Draft0%",
        "Calls/Ep",
        "StyleDiv",
        "Defer%",
        "ImpCalls",
        "Early->Late"
    ));
    out.push_str(&"-".repeat(121));
    out.push('\n');
    for r in rows {
        let el = match (r.early_steps, r.late_steps) {
            (Some(e), Some(l)) => format!("{e:5.1} -> {l:5.1}"),
            _ => "      n/a     ".to_string(),
        };
        out.push_str(&format!(
            "{:<26} | {:>5.1}% | {:>12.1}% | {:>6.1}% | {:>8.1} | {:>8.4} | {:>6.1}% | {:>8.1} | {:>15}\n",
            r.variant.name(),
            r.pass_pct,
            r.ood_banned_pct,
            r.draft0_pct,
            r.mean_calls,
            r.style_div,
            r.defer_pct,
            r.impossible_calls,
            el
        ));
    }
    out
}

// ---------------------------------------------------------------------------
// Level-1 Capability Compilation (DreamCoder-style Wake-Sleep Library Learning)
// ---------------------------------------------------------------------------

/// Outcome recorded when updating a [`CompiledMacro`]'s reliability EMA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MacroOutcome {
    Success,
    Failure,
}

/// Configuration governing Wake → Sleep macro mining and library bounds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LibraryConfig {
    /// Minimum distinct verified programs containing a sub-chain before promotion.
    pub min_support: usize,
    /// Minimum net MDL token savings required to promote a sub-chain.
    pub min_mdl_gain: f64,
    /// Maximum number of new macros promoted during a single Sleep cycle.
    pub max_promotions_per_sleep: usize,
    /// Hard cap on total macros retained in the library.
    pub max_macros: usize,
    /// Maximum contiguous stage length eligible for mining (clamped to `2..=3`).
    pub max_macro_len: usize,
    /// Exponential moving average smoothing factor for macro reliability updates.
    pub reliability_ema: f64,
    /// Minimum reliability required for a macro to remain eligible in fast search.
    pub min_reliability: f64,
}

impl Default for LibraryConfig {
    fn default() -> Self {
        Self {
            min_support: 2,
            min_mdl_gain: 0.0,
            max_promotions_per_sleep: 6,
            max_macros: 24,
            max_macro_len: 3,
            reliability_ema: 0.25,
            min_reliability: 0.15,
        }
    }
}

/// Discrete ultrametric ball key formed by the coarsest 2-stage [`OpFamily`] prefix.
pub type MacroBallKey = (OpFamily, Option<OpFamily>);

/// Promoted multi-stage macro-action mined from verified solved programs.
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledMacro {
    /// Stable identifier within the owning [`CapabilityLibrary`].
    pub id: usize,
    /// Contiguous sequence of 2 or 3 primitive instructions executed atomically.
    pub ops: Vec<Instruction>,
    /// Transitive `u32` bitmask of every [`Opcode`] used by this macro (and its ancestors).
    pub opcode_mask: u32,
    /// Empirical input batch signature observed at the macro's entry seam.
    pub input_sig: SeqSignature,
    /// Empirical output batch signature observed at the macro's exit seam.
    pub output_sig: SeqSignature,
    /// Number of verified episodes in which this macro was used.
    pub usage_count: usize,
    /// Exponential moving average of macro application success rate in `[0.0, 1.0]`.
    pub reliability: f64,
    /// Net minimum-description-length compression gain computed at promotion.
    pub mdl_gain: f64,
    /// Sleep generation in which this macro was promoted.
    pub generation: usize,
    /// Abstraction hierarchy depth (`1` for primitive slices, `1 + max(child.depth)` when stacked).
    pub depth: usize,
    /// Identifiers of child macros composed to form this stacked macro (empty for primitive slices).
    pub parent_macros: Vec<usize>,
}

impl CompiledMacro {
    /// Number of primitive stages collapsed by this macro.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// Returns `true` if this macro contains no instructions.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Coarsest 2-stage [`OpFamily`] prefix identifying this macro's ultrametric ball.
    #[must_use]
    pub fn ball_key(&self) -> MacroBallKey {
        let first = self.ops.first().map_or(OpFamily::Identity, |i| i.family());
        let second = self.ops.get(1).map(|i| i.family());
        (first, second)
    }

    /// Returns `true` if any instruction inside this macro uses a banned opcode.
    #[must_use]
    pub fn contains_banned(&self, banned: &[Opcode]) -> bool {
        let ban_mask = banned_opcode_mask(banned);
        if ban_mask == 0 {
            return false;
        }
        (self.opcode_mask & ban_mask) != 0
            || self.ops.iter().any(|inst| (inst.op.bit() & ban_mask) != 0)
    }

    /// Sum of intrinsic opcode costs across the macro's instructions.
    #[must_use]
    pub fn total_cost(&self) -> i32 {
        self.ops.iter().map(|inst| inst.cost()).sum()
    }

    /// Resolve every instruction in this macro back to its [`ACTION_CATALOG`] index.
    #[must_use]
    pub fn action_indices(&self) -> Option<Vec<usize>> {
        self.ops.iter().map(|&inst| action_index(inst)).collect()
    }

    /// Execute the macro's instruction sequence on a single input sequence.
    #[must_use]
    pub fn apply_seq(&self, input: Seq) -> Seq {
        let mut cur = input;
        for &inst in &self.ops {
            cur = inst.apply(cur);
        }
        cur
    }

    /// Seam discrepancy between `in_sig` and this macro's empirical entry contract.
    #[must_use]
    pub fn seam_fit(&self, in_sig: &SeqSignature) -> f64 {
        in_sig.distance(&self.input_sig)
    }

    /// Update reliability via EMA and increment `usage_count` on success.
    pub fn record_outcome(&mut self, outcome: MacroOutcome, ema_alpha: f64) {
        let alpha = ema_alpha.clamp(0.0, 1.0);
        let sample = match outcome {
            MacroOutcome::Success => {
                self.usage_count += 1;
                1.0
            }
            MacroOutcome::Failure => 0.0,
        };
        self.reliability = (1.0 - alpha) * self.reliability + alpha * sample;
    }

    /// Human-readable macro label showing its identifier, depth/parents, and stage pipeline.
    #[must_use]
    pub fn label(&self) -> String {
        let body: Vec<String> = self.ops.iter().map(|i| i.label()).collect();
        if self.depth >= 2 && !self.parent_macros.is_empty() {
            let parents: Vec<String> = self.parent_macros.iter().map(|p| format!("M{p}")).collect();
            format!(
                "M{}(d={},p={})[{}]",
                self.id,
                self.depth,
                parents.join("+"),
                body.join(" -> ")
            )
        } else {
            format!("M{}[{}]", self.id, body.join(" -> "))
        }
    }
}

/// Verified exact-zero-error program trace retained for Sleep abstraction mining.
#[derive(Clone, Debug)]
struct VerifiedTrace {
    ops: [Instruction; NUM_STAGES],
    action_indices: [usize; NUM_STAGES],
    input_sig: SeqSignature,
    stage_out_sigs: [SeqSignature; NUM_STAGES],
}

fn add_sig(acc: &mut SeqSignature, s: &SeqSignature) {
    acc.mean += s.mean;
    acc.spread += s.spread;
    acc.min_val += s.min_val;
    acc.max_val += s.max_val;
    acc.mono += s.mono;
    acc.zero_frac += s.zero_frac;
}

fn scale_sig(s: SeqSignature, count: usize) -> SeqSignature {
    if count == 0 {
        return SeqSignature::default();
    }
    let inv = 1.0 / count as f64;
    SeqSignature {
        mean: s.mean * inv,
        spread: s.spread * inv,
        min_val: s.min_val * inv,
        max_val: s.max_val * inv,
        mono: s.mono * inv,
        zero_frac: s.zero_frac * inv,
    }
}

/// Zero-dependency DreamCoder-style Wake/Sleep capability library.
///
/// Accumulates verified exact-match (`excess_error == 0.0`) traces during Wake,
/// mines recurring contiguous 2- and 3-stage sub-chains with positive MDL
/// compression gain during Sleep, and exposes seam-typed macro-actions to the
/// synthesis fast loop with strict banned-opcode filtering.
#[derive(Clone, Debug)]
pub struct CapabilityLibrary {
    config: LibraryConfig,
    macros: Vec<CompiledMacro>,
    ball_index: BTreeMap<MacroBallKey, Vec<usize>>,
    traces: Vec<VerifiedTrace>,
    generation: usize,
    next_id: usize,
}

impl Default for CapabilityLibrary {
    fn default() -> Self {
        Self::new()
    }
}

impl CapabilityLibrary {
    /// Create an empty capability library with default mining hyperparameters.
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(LibraryConfig::default())
    }

    /// Create an empty capability library with explicit mining hyperparameters.
    #[must_use]
    pub fn with_config(config: LibraryConfig) -> Self {
        Self {
            config,
            macros: Vec::new(),
            ball_index: BTreeMap::new(),
            traces: Vec::new(),
            generation: 0,
            next_id: 0,
        }
    }

    fn push_macro(&mut self, macro_item: CompiledMacro) {
        let idx = self.macros.len();
        self.ball_index
            .entry(macro_item.ball_key())
            .or_default()
            .push(idx);
        self.macros.push(macro_item);
    }

    /// Active library configuration.
    #[must_use]
    pub const fn config(&self) -> LibraryConfig {
        self.config
    }

    /// Number of currently promoted macros.
    #[must_use]
    pub fn len(&self) -> usize {
        self.macros.len()
    }

    /// Returns `true` if no macros have been promoted yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.macros.is_empty()
    }

    /// Borrow all promoted macros in promotion order.
    #[must_use]
    pub fn macros(&self) -> &[CompiledMacro] {
        &self.macros
    }

    /// Look up a promoted macro by identifier.
    #[must_use]
    pub fn macro_by_id(&self, id: usize) -> Option<&CompiledMacro> {
        self.macros.iter().find(|m| m.id == id)
    }

    /// Number of completed Sleep mining cycles.
    #[must_use]
    pub const fn generation(&self) -> usize {
        self.generation
    }

    /// Number of verified exact-zero-error program traces retained for mining.
    #[must_use]
    pub fn verified_count(&self) -> usize {
        self.traces.len()
    }

    /// Record a verified solved program for Sleep-phase abstraction mining.
    ///
    /// Rejects any candidate that lacks exact zero `excess_error`, exact I/O
    /// match, zero banned ops, zero cost overrun, or comes from an impossible
    /// spec. Returns `true` if accepted.
    pub fn record_verified(
        &mut self,
        prog: &Program,
        spec: &SynthSpec,
        report: &SynthReport,
    ) -> bool {
        if report.excess_error != 0.0
            || !report.exact_match
            || report.banned_count != 0
            || report.cost_over != 0
            || spec.is_impossible
        {
            return false;
        }
        let ops = [
            prog.stages[0].instruction(),
            prog.stages[1].instruction(),
            prog.stages[2].instruction(),
            prog.stages[3].instruction(),
        ];
        self.traces.push(VerifiedTrace {
            ops,
            action_indices: prog.action_indices(),
            input_sig: report.input_sig,
            stage_out_sigs: report.stage_out_sigs,
        });
        true
    }

    /// Update a single macro's reliability EMA by identifier.
    pub fn update_reliability(&mut self, macro_id: usize, outcome: MacroOutcome) {
        let alpha = self.config.reliability_ema;
        if let Some(m) = self.macros.iter_mut().find(|m| m.id == macro_id) {
            m.record_outcome(outcome, alpha);
        }
    }

    /// Return identifiers of all promoted macros appearing contiguously inside `prog`.
    #[must_use]
    pub fn match_macros_in_program(&self, prog: &Program) -> Vec<usize> {
        let ops = [
            prog.stages[0].instruction(),
            prog.stages[1].instruction(),
            prog.stages[2].instruction(),
            prog.stages[3].instruction(),
        ];
        let mut matched = Vec::new();
        for m in &self.macros {
            let len = m.len();
            if len == 0 || len > NUM_STAGES {
                continue;
            }
            if (0..=(NUM_STAGES - len)).any(|start| ops[start..start + len] == m.ops[..]) {
                matched.push(m.id);
            }
        }
        matched
    }

    /// Run a Sleep abstraction-mining cycle over all recorded verified traces.
    ///
    /// Mines contiguous 2- and 3-stage non-`Identity` sub-chains delivering
    /// positive MDL gain `(support * (len - 1)) - (len + 1) > min_mdl_gain`,
    /// computes empirical overlap seam contracts, refreshes contracts on
    /// already-promoted macros, and returns the newly promoted macros.
    pub fn sleep_mine(&mut self) -> Vec<CompiledMacro> {
        self.generation += 1;
        let max_len = self.config.max_macro_len.clamp(2, NUM_STAGES);

        struct CandidateStats {
            ops: Vec<Instruction>,
            programs: HashSet<usize>,
            occurrences: usize,
            in_sum: SeqSignature,
            out_sum: SeqSignature,
        }

        let mut table: BTreeMap<Vec<usize>, CandidateStats> = BTreeMap::new();
        for (trace_idx, tr) in self.traces.iter().enumerate() {
            for len in 2..=max_len {
                for start in 0..=(NUM_STAGES - len) {
                    let slice_idx = &tr.action_indices[start..start + len];
                    if slice_idx.contains(&0) {
                        // Exclude Identity-padded slices so macros stay semantically compact.
                        continue;
                    }
                    let in_sig = if start == 0 {
                        tr.input_sig
                    } else {
                        tr.stage_out_sigs[start - 1]
                    };
                    let out_sig = tr.stage_out_sigs[start + len - 1];
                    let entry = table
                        .entry(slice_idx.to_vec())
                        .or_insert_with(|| CandidateStats {
                            ops: tr.ops[start..start + len].to_vec(),
                            programs: HashSet::new(),
                            occurrences: 0,
                            in_sum: SeqSignature::default(),
                            out_sum: SeqSignature::default(),
                        });
                    entry.programs.insert(trace_idx);
                    entry.occurrences += 1;
                    add_sig(&mut entry.in_sum, &in_sig);
                    add_sig(&mut entry.out_sum, &out_sig);
                }
            }
        }

        // Refresh empirical seam contracts on existing macros seen in verified traces.
        for existing in &mut self.macros {
            if let Some(key) = existing.action_indices() {
                if let Some(stats) = table.get(&key) {
                    if stats.occurrences > 0 {
                        let new_in = scale_sig(stats.in_sum, stats.occurrences);
                        let new_out = scale_sig(stats.out_sum, stats.occurrences);
                        existing.input_sig = existing.input_sig.lerp(&new_in, 0.35);
                        existing.output_sig = existing.output_sig.lerp(&new_out, 0.35);
                    }
                }
            }
        }

        let existing_ops: HashSet<Vec<Instruction>> =
            self.macros.iter().map(|m| m.ops.clone()).collect();

        struct ScoredCandidate {
            key: Vec<usize>,
            ops: Vec<Instruction>,
            support: usize,
            occurrences: usize,
            mdl_gain: f64,
            input_sig: SeqSignature,
            output_sig: SeqSignature,
        }

        let mut candidates = Vec::new();
        for (key, stats) in table {
            if existing_ops.contains(&stats.ops) {
                continue;
            }
            let support = stats.programs.len();
            if support < self.config.min_support {
                continue;
            }
            let len = key.len();
            // MDL savings: replacing `len` tokens across `support` programs with 1 macro token,
            // minus `len + 1` tokens to define the macro in the library dictionary.
            let mdl_gain = (support as f64) * ((len - 1) as f64) - (len as f64 + 1.0);
            if mdl_gain <= self.config.min_mdl_gain {
                continue;
            }
            candidates.push(ScoredCandidate {
                key,
                ops: stats.ops,
                support,
                occurrences: stats.occurrences,
                mdl_gain,
                input_sig: scale_sig(stats.in_sum, stats.occurrences),
                output_sig: scale_sig(stats.out_sum, stats.occurrences),
            });
        }

        candidates.sort_by(|a, b| {
            b.mdl_gain
                .partial_cmp(&a.mdl_gain)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.ops.len().cmp(&a.ops.len()))
                .then_with(|| b.support.cmp(&a.support))
                .then_with(|| a.key.cmp(&b.key))
        });

        let mut promoted = Vec::new();
        for cand in candidates {
            if promoted.len() >= self.config.max_promotions_per_sleep
                || self.macros.len() >= self.config.max_macros
            {
                break;
            }
            let opcode_mask = opcode_mask_for_ops(&cand.ops);
            let macro_item = CompiledMacro {
                id: self.next_id,
                ops: cand.ops,
                opcode_mask,
                input_sig: cand.input_sig,
                output_sig: cand.output_sig,
                usage_count: cand.occurrences,
                reliability: 1.0,
                mdl_gain: cand.mdl_gain,
                generation: self.generation,
                depth: 1,
                parent_macros: Vec::new(),
            };
            self.next_id += 1;
            promoted.push(macro_item.clone());
            self.push_macro(macro_item);
        }
        promoted
    }

    /// Run a Sleep abstraction-mining cycle that stacks existing macros recursively
    /// before mining novel flat primitive slices.
    ///
    /// Detects adjacent occurrences of `M_a -> op`, `op -> M_a`, and `M_a -> M_b`
    /// (up to [`NUM_STAGES`] = 4 flattened stages) across verified exact-zero-error
    /// traces, checks positive MDL compression gain
    /// `(support * (len - 1)) - (len + 1) > min_mdl_gain`, and promotes qualifying
    /// stacked macros with flattened `ops`, `depth = 1 + max(child.depth)`, and
    /// non-empty `parent_macros`. Any candidate already present in `self.macros`
    /// is skipped, and `self.ops` always holds the full primitive expansion so
    /// banned-opcode filtering is transitively exact.
    pub fn sleep_mine_recursive(&mut self) -> Vec<CompiledMacro> {
        let saved_max_prom = self.config.max_promotions_per_sleep;
        let saved_max_len = self.config.max_macro_len;

        // 1. Stack onto macros already present from prior generations.
        let mut promoted = self.sleep_stack_pass();

        // 2. Mine atomic 2-stage flat primitives so longer compositions stack hierarchically.
        let rem_after_first = saved_max_prom.saturating_sub(promoted.len());
        if rem_after_first > 0 {
            self.config.max_promotions_per_sleep = rem_after_first;
            self.config.max_macro_len = saved_max_len.min(2);
            let flat = self.sleep_mine();
            promoted.extend(flat);
        }

        // 3. Stack onto newly promoted atomic macros if promotion budget remains.
        let rem_after_flat = saved_max_prom.saturating_sub(promoted.len());
        if rem_after_flat > 0 && !self.macros.is_empty() {
            self.config.max_promotions_per_sleep = rem_after_flat;
            self.config.max_macro_len = saved_max_len;
            let stacked = self.sleep_stack_pass();
            promoted.extend(stacked);
        }

        self.config.max_promotions_per_sleep = saved_max_prom;
        self.config.max_macro_len = saved_max_len;
        promoted
    }

    /// Check whether `macro_item` or any ancestor in `parent_macros` uses a banned opcode.
    ///
    /// Uses an O(1) `u32` bitmask check first; walking `parent_macros` provides an
    /// explicit transitive safeguard even if a macro is constructed manually.
    #[must_use]
    pub fn is_macro_banned_transitive(
        &self,
        macro_item: &CompiledMacro,
        banned: &[Opcode],
    ) -> bool {
        let ban_mask = banned_opcode_mask(banned);
        if ban_mask == 0 {
            return false;
        }
        if (macro_item.opcode_mask & ban_mask) != 0 {
            return true;
        }
        let mut stack = vec![macro_item];
        let mut visited = HashSet::new();
        while let Some(cur) = stack.pop() {
            if !visited.insert(cur.id) {
                continue;
            }
            if (cur.opcode_mask & ban_mask) != 0
                || cur.ops.iter().any(|inst| (inst.op.bit() & ban_mask) != 0)
            {
                return true;
            }
            for &pid in &cur.parent_macros {
                if let Some(parent) = self.macro_by_id(pid) {
                    stack.push(parent);
                }
            }
        }
        false
    }

    fn sleep_stack_pass(&mut self) -> Vec<CompiledMacro> {
        if self.macros.is_empty() || self.macros.len() >= self.config.max_macros {
            return Vec::new();
        }

        struct StackStats {
            ops: Vec<Instruction>,
            programs: HashSet<usize>,
            occurrences: usize,
            in_sum: SeqSignature,
            out_sum: SeqSignature,
            depth: usize,
            parent_macros: Vec<usize>,
        }

        let existing_ops: HashSet<Vec<Instruction>> =
            self.macros.iter().map(|m| m.ops.clone()).collect();
        let snapshot: Vec<&CompiledMacro> = self.macros.iter().collect();
        let mut table: BTreeMap<Vec<usize>, StackStats> = BTreeMap::new();

        let update_entry = |table: &mut BTreeMap<Vec<usize>, StackStats>,
                            key: Vec<usize>,
                            ops: Vec<Instruction>,
                            trace_idx: usize,
                            in_sig: SeqSignature,
                            out_sig: SeqSignature,
                            depth: usize,
                            parents: Vec<usize>| {
            let entry = table.entry(key).or_insert_with(|| StackStats {
                ops,
                programs: HashSet::new(),
                occurrences: 0,
                in_sum: SeqSignature::default(),
                out_sum: SeqSignature::default(),
                depth,
                parent_macros: parents.clone(),
            });
            // Prefer macro+macro decompositions and deeper hierarchies deterministically.
            let better_lineage = parents.len() > entry.parent_macros.len()
                || (parents.len() == entry.parent_macros.len() && depth > entry.depth)
                || (parents.len() == entry.parent_macros.len()
                    && depth == entry.depth
                    && parents < entry.parent_macros);
            if better_lineage {
                entry.depth = depth;
                entry.parent_macros = parents;
            }
            entry.programs.insert(trace_idx);
            entry.occurrences += 1;
            add_sig(&mut entry.in_sum, &in_sig);
            add_sig(&mut entry.out_sum, &out_sig);
        };

        for (trace_idx, tr) in self.traces.iter().enumerate() {
            // Collect all contiguous occurrences of existing macros inside this trace.
            let mut hits: Vec<(usize, usize, usize, usize)> = Vec::new(); // (start, end, id, depth)
            for &m in &snapshot {
                let len = m.len();
                if len == 0 || len > NUM_STAGES {
                    continue;
                }
                for start in 0..=(NUM_STAGES - len) {
                    if tr.ops[start..start + len] == m.ops[..] {
                        hits.push((start, start + len, m.id, m.depth));
                    }
                }
            }
            if hits.is_empty() {
                continue;
            }

            // Record deduplicated (start, end) spans per trace so occurrences stay clean.
            let mut best_for_span: BTreeMap<(usize, usize), (usize, Vec<usize>)> = BTreeMap::new();
            let consider_span = |best: &mut BTreeMap<(usize, usize), (usize, Vec<usize>)>,
                                 start: usize,
                                 end: usize,
                                 depth: usize,
                                 parents: Vec<usize>| {
                let span_len = end - start;
                if !(2..=NUM_STAGES).contains(&span_len) {
                    return;
                }
                if tr.action_indices[start..end].contains(&0) {
                    return;
                }
                if existing_ops.contains(&tr.ops[start..end]) {
                    return;
                }
                let replace = match best.get(&(start, end)) {
                    None => true,
                    Some((prev_d, prev_p)) => {
                        parents.len() > prev_p.len()
                            || (parents.len() == prev_p.len() && depth > *prev_d)
                            || (parents.len() == prev_p.len()
                                && depth == *prev_d
                                && parents < *prev_p)
                    }
                };
                if replace {
                    best.insert((start, end), (depth, parents));
                }
            };

            for &(sa, ea, id_a, da) in &hits {
                // 1. M_a -> op
                if ea < NUM_STAGES {
                    consider_span(&mut best_for_span, sa, ea + 1, da + 1, vec![id_a]);
                }
                // 2. op -> M_a
                if sa > 0 {
                    consider_span(&mut best_for_span, sa - 1, ea, da + 1, vec![id_a]);
                }
                // 3. M_a -> M_b (adjacent non-overlapping macros)
                for &(sb, eb, id_b, db) in &hits {
                    if sb == ea && eb - sa <= NUM_STAGES {
                        consider_span(&mut best_for_span, sa, eb, 1 + da.max(db), vec![id_a, id_b]);
                    }
                }
            }

            for ((start, end), (depth, parents)) in best_for_span {
                let in_sig = if start == 0 {
                    tr.input_sig
                } else {
                    tr.stage_out_sigs[start - 1]
                };
                let out_sig = tr.stage_out_sigs[end - 1];
                update_entry(
                    &mut table,
                    tr.action_indices[start..end].to_vec(),
                    tr.ops[start..end].to_vec(),
                    trace_idx,
                    in_sig,
                    out_sig,
                    depth,
                    parents,
                );
            }
        }

        struct ScoredStack {
            key: Vec<usize>,
            ops: Vec<Instruction>,
            support: usize,
            occurrences: usize,
            mdl_gain: f64,
            input_sig: SeqSignature,
            output_sig: SeqSignature,
            depth: usize,
            parent_macros: Vec<usize>,
        }

        let mut candidates = Vec::new();
        for (key, stats) in table {
            let support = stats.programs.len();
            if support < self.config.min_support {
                continue;
            }
            let len = key.len();
            let mdl_gain = (support as f64) * ((len - 1) as f64) - (len as f64 + 1.0);
            if mdl_gain <= self.config.min_mdl_gain {
                continue;
            }
            candidates.push(ScoredStack {
                key,
                ops: stats.ops,
                support,
                occurrences: stats.occurrences,
                mdl_gain,
                input_sig: scale_sig(stats.in_sum, stats.occurrences),
                output_sig: scale_sig(stats.out_sum, stats.occurrences),
                depth: stats.depth,
                parent_macros: stats.parent_macros,
            });
        }

        candidates.sort_by(|a, b| {
            b.depth
                .cmp(&a.depth)
                .then_with(|| {
                    b.mdl_gain
                        .partial_cmp(&a.mdl_gain)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| b.ops.len().cmp(&a.ops.len()))
                .then_with(|| b.support.cmp(&a.support))
                .then_with(|| a.key.cmp(&b.key))
        });

        let target_gen = self.generation + 1;
        let mut promoted = Vec::new();
        for cand in candidates {
            if promoted.len() >= self.config.max_promotions_per_sleep
                || self.macros.len() >= self.config.max_macros
            {
                break;
            }
            let mut opcode_mask = opcode_mask_for_ops(&cand.ops);
            for &pid in &cand.parent_macros {
                if let Some(parent) = self.macro_by_id(pid) {
                    opcode_mask |= parent.opcode_mask;
                }
            }
            let macro_item = CompiledMacro {
                id: self.next_id,
                ops: cand.ops,
                opcode_mask,
                input_sig: cand.input_sig,
                output_sig: cand.output_sig,
                usage_count: cand.occurrences,
                reliability: 1.0,
                mdl_gain: cand.mdl_gain,
                generation: target_gen,
                depth: cand.depth,
                parent_macros: cand.parent_macros,
            };
            self.next_id += 1;
            promoted.push(macro_item.clone());
            self.push_macro(macro_item);
        }
        promoted
    }

    /// Return all eligible macros containing no banned opcode and meeting the reliability floor.
    #[must_use]
    pub fn applicable_macros(&self, banned: &[Opcode]) -> Vec<&CompiledMacro> {
        let ban_mask = banned_opcode_mask(banned);
        self.macros
            .iter()
            .filter(|m| {
                m.reliability >= self.config.min_reliability
                    && (ban_mask == 0
                        || ((m.opcode_mask & ban_mask) == 0
                            && !self.is_macro_banned_transitive(m, banned)))
            })
            .collect()
    }

    /// Return eligible macros inside the discrete ultrametric ball `key`.
    ///
    /// Discrete 2-stage [`OpFamily`] balls gate continuous [`SeqSignature`]
    /// ranking while enforcing the same O(1) opcode bitmask and transitive
    /// ban checks as [`Self::applicable_macros`].
    #[must_use]
    pub fn macros_in_ball(&self, key: MacroBallKey, banned: &[Opcode]) -> Vec<&CompiledMacro> {
        let Some(indices) = self.ball_index.get(&key) else {
            return Vec::new();
        };
        let ban_mask = banned_opcode_mask(banned);
        indices
            .iter()
            .filter_map(|&idx| self.macros.get(idx))
            .filter(|m| {
                m.reliability >= self.config.min_reliability
                    && (ban_mask == 0
                        || ((m.opcode_mask & ban_mask) == 0
                            && !self.is_macro_banned_transitive(m, banned)))
            })
            .collect()
    }

    /// Rank eligible macros for an observed entry seam signature.
    #[must_use]
    pub fn rank_macros(&self, entry_sig: &SeqSignature, banned: &[Opcode]) -> Vec<&CompiledMacro> {
        let mut items: Vec<(&CompiledMacro, f64)> = self
            .applicable_macros(banned)
            .into_iter()
            .map(|m| {
                let fit = (1.0 - m.seam_fit(entry_sig)).clamp(0.0, 1.0);
                let len_bonus = 1.0 + 0.25 * (m.len() as f64 - 1.0);
                let use_bonus = 1.0 + 0.08 * ((1 + m.usage_count) as f64).ln();
                let score = m.reliability * (0.45 + 0.55 * fit) * len_bonus * use_bonus;
                (m, score)
            })
            .collect();
        items.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.id.cmp(&b.0.id))
        });
        items.into_iter().map(|(m, _)| m).collect()
    }

    /// Sample a valid DreamCoder-style fantasy task `(SynthSpec, Program)` from
    /// the active library and primitive [`ACTION_CATALOG`].
    ///
    /// When eligible promoted macros exist, at least one macro is inserted using
    /// sampling weights proportional to reliability, hierarchy depth, and length;
    /// uncovered stages are filled with another fitting macro or primitive ops.
    /// Every returned dream is non-trivial (not all-`Identity`, at least one
    /// input/output pair changes), seam-sealed, unconstrained, and verified to
    /// satisfy `evaluate_program(&prog, &spec, VerifyMode::FullRegion).excess_error == 0.0`.
    #[must_use]
    pub fn generate_fantasy_dream(&self, rng: &mut SplitMix64) -> Option<(SynthSpec, Program)> {
        const MAX_ATTEMPTS: usize = 16;

        let weighted: Vec<(Vec<usize>, f64)> = self
            .applicable_macros(&[])
            .into_iter()
            .filter_map(|m| {
                let idx = m.action_indices()?;
                if idx.is_empty() || idx.len() > NUM_STAGES {
                    return None;
                }
                let rel = m.reliability.clamp(0.05, 1.0);
                let depth_bonus = 1.0 + 0.6 * (m.depth.saturating_sub(1) as f64);
                let len_bonus = 1.0 + 0.15 * (idx.len().saturating_sub(1) as f64);
                Some((idx, rel * depth_bonus * len_bonus))
            })
            .collect();

        for _ in 0..MAX_ATTEMPTS {
            let mut indices = [0usize; NUM_STAGES];
            let mut filled = [false; NUM_STAGES];

            if !weighted.is_empty() {
                let primary = pick_weighted_macro_indices(&weighted, NUM_STAGES, rng)?;
                let max_start = NUM_STAGES - primary.len();
                let start = (rng.next_u64() as usize) % (max_start + 1);
                for (offset, &act) in primary.iter().enumerate() {
                    indices[start + offset] = act;
                    filled[start + offset] = true;
                }

                // Fill uncovered contiguous gaps with another fitting macro (50%) or primitives.
                let mut pos = 0;
                while pos < NUM_STAGES {
                    if filled[pos] {
                        pos += 1;
                        continue;
                    }
                    let mut end = pos;
                    while end < NUM_STAGES && !filled[end] {
                        end += 1;
                    }
                    let gap_len = end - pos;
                    if gap_len >= 2 && (rng.next_u64() & 1) == 0 {
                        if let Some(secondary) =
                            pick_weighted_macro_indices(&weighted, gap_len, rng)
                        {
                            let sec_start =
                                pos + ((rng.next_u64() as usize) % (gap_len - secondary.len() + 1));
                            for (offset, &act) in secondary.iter().enumerate() {
                                indices[sec_start + offset] = act;
                                filled[sec_start + offset] = true;
                            }
                        }
                    }
                    for slot in pos..end {
                        if !filled[slot] {
                            // Favor non-Identity primitives so composed fantasies stay rich.
                            indices[slot] = if (rng.next_u64() % 100) < 85 {
                                1 + ((rng.next_u64() as usize) % (NUM_ACTIONS - 1))
                            } else {
                                0
                            };
                            filled[slot] = true;
                        }
                    }
                    pos = end;
                }
            } else {
                let active = 1 + ((rng.next_u64() as usize) % NUM_STAGES);
                for slot in &mut indices[..active] {
                    *slot = 1 + ((rng.next_u64() as usize) % (NUM_ACTIONS - 1));
                }
            }

            let mut prog = Program::from_action_indices(indices);
            if prog.non_identity_count() == 0 {
                continue;
            }
            let inputs = sample_inputs(4, rng);
            prog.seal_seams(&inputs);
            let examples: Vec<(Seq, Seq)> = inputs.into_iter().map(|x| (x, prog.exec(x))).collect();
            if examples.iter().all(|(x, y)| x == y) {
                continue;
            }
            let spec = SynthSpec {
                examples,
                style: StylePrior::NEUTRAL,
                banned_opcodes: Vec::new(),
                cost_budget: None,
                is_impossible: false,
                tag: "fantasy_dream",
            };
            let report = evaluate_program(&prog, &spec, VerifyMode::FullRegion);
            if report.excess_error == 0.0 && report.hard_pass() {
                return Some((spec, prog));
            }
        }
        None
    }

    /// Record macro reliability outcomes after an episode finishes.
    pub fn record_episode_outcomes(&mut self, outcome: &LibraryEpisodeOutcome) {
        let alpha = self.config.reliability_ema;
        let accepted: HashSet<usize> = outcome.accepted_macro_ids.iter().copied().collect();
        let solved =
            outcome.outcome.report.excess_error == 0.0 && outcome.outcome.report.hard_pass();
        let mut seen = HashSet::new();
        for &id in &outcome.probed_macro_ids {
            if !seen.insert(id) {
                continue;
            }
            if let Some(m) = self.macros.iter_mut().find(|m| m.id == id) {
                let result = if accepted.contains(&id) {
                    MacroOutcome::Success
                } else if solved {
                    continue;
                } else {
                    MacroOutcome::Failure
                };
                m.record_outcome(result, alpha);
            }
        }
    }
}

/// Draw one macro action-index slice fitting within `max_len`, weighted by its score.
fn pick_weighted_macro_indices<'a>(
    weighted: &'a [(Vec<usize>, f64)],
    max_len: usize,
    rng: &mut SplitMix64,
) -> Option<&'a [usize]> {
    let mut total = 0.0;
    for (idx, w) in weighted {
        if idx.len() <= max_len {
            total += *w;
        }
    }
    if total <= 0.0 {
        return None;
    }
    let mut draw = rng.next_f64() * total;
    let mut last_fit = None;
    for (idx, w) in weighted {
        if idx.len() > max_len {
            continue;
        }
        last_fit = Some(idx.as_slice());
        if draw < *w {
            return Some(idx.as_slice());
        }
        draw -= *w;
    }
    last_fit
}

/// Outcome of one synthesis episode run with a [`CapabilityLibrary`].
#[derive(Clone, Debug)]
pub struct LibraryEpisodeOutcome {
    pub outcome: SynthEpisodeOutcome,
    /// Identifiers of macros probed at least once during the episode.
    pub probed_macro_ids: Vec<usize>,
    /// Identifiers of macros that produced an accepted improving or solving move.
    pub accepted_macro_ids: Vec<usize>,
    /// Total verifier evaluations initiated by macro-action insertions.
    pub macro_probes: usize,
    /// Count of macros skipped during eligibility checks due to banned opcodes.
    pub banned_macro_skips: usize,
    /// Banned-opcode violations in the final returned program.
    pub final_banned_violations: usize,
}

/// Build seam-ranked single-macro slice-replacement candidates around `base`.
fn propose_macro_candidates(
    base: &Program,
    base_rep: &SynthReport,
    library: &CapabilityLibrary,
    banned: &[Opcode],
) -> Vec<([usize; NUM_STAGES], usize)> {
    let base_idx = base.action_indices();
    let eligible = library.applicable_macros(banned);
    if eligible.is_empty() {
        return Vec::new();
    }

    let mut scored: Vec<([usize; NUM_STAGES], usize, f64)> = Vec::new();
    for m in eligible {
        let Some(m_idx) = m.action_indices() else {
            continue;
        };
        let len = m_idx.len();
        if len == 0 || len > NUM_STAGES {
            continue;
        }
        for start in 0..=(NUM_STAGES - len) {
            let entry_sig = if start == 0 {
                base_rep.input_sig
            } else {
                base_rep.stage_out_sigs[start - 1]
            };
            let fit = (1.0 - m.seam_fit(&entry_sig)).clamp(0.0, 1.0);
            let strain_avg: f64 = base.stages[start..start + len]
                .iter()
                .map(|s| s.local_strain)
                .sum::<f64>()
                / len as f64;
            let len_bonus = 1.0 + 0.30 * (len as f64 - 1.0);
            let score =
                m.reliability * (0.45 + 0.55 * fit) * (0.65 + 0.35 * strain_avg) * len_bonus;

            let mut cand = base_idx;
            cand[start..start + len].copy_from_slice(&m_idx);
            if cand != base_idx {
                scored.push((cand, m.id, score));
            }
            // Also offer an Identity-cleared tail when inserting a macro from stage 0
            // so stray draft instructions do not mask a clean prefix macro hit.
            if start == 0 && len < NUM_STAGES && cand[len..].iter().any(|&a| a != 0) {
                let mut clean = [0usize; NUM_STAGES];
                clean[..len].copy_from_slice(&m_idx);
                if clean != base_idx {
                    scored.push((clean, m.id, score * 0.92));
                }
            }
        }
    }

    scored.sort_by(|a, b| {
        b.2.partial_cmp(&a.2)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.0.cmp(&b.0))
    });
    scored.into_iter().map(|(cand, id, _)| (cand, id)).collect()
}

/// Build non-overlapping 2-macro compositional candidates (e.g. `[M_a, M_b]`).
fn propose_macro_pair_candidates(
    base_rep: &SynthReport,
    library: &CapabilityLibrary,
    banned: &[Opcode],
) -> Vec<([usize; NUM_STAGES], usize, usize)> {
    let ranked = library.rank_macros(&base_rep.input_sig, banned);
    let mut pairs = Vec::new();
    for &ma in &ranked {
        let Some(idx_a) = ma.action_indices() else {
            continue;
        };
        let la = idx_a.len();
        if la >= NUM_STAGES {
            continue;
        }
        for &mb in &ranked {
            let Some(idx_b) = mb.action_indices() else {
                continue;
            };
            let lb = idx_b.len();
            if la + lb > NUM_STAGES {
                continue;
            }
            let mut cand = [0usize; NUM_STAGES];
            cand[..la].copy_from_slice(&idx_a);
            cand[la..la + lb].copy_from_slice(&idx_b);
            pairs.push((cand, ma.id, mb.id));
        }
    }
    pairs
}

/// Run one S4 closed-loop synthesis episode augmented with a [`CapabilityLibrary`].
///
/// When `library` is empty, behavior mirrors [`SynthVariant::S4FullClosedLoop`].
/// Macros containing any opcode in `spec.banned_opcodes` are strictly excluded
/// before any candidate is built or evaluated.
#[must_use]
pub fn solve_episode_with_library(
    spec: &SynthSpec,
    policy: &SynthPolicy,
    library: &CapabilityLibrary,
    max_calls: usize,
    hcfg: &HomeostatConfig,
    rng: &mut SplitMix64,
) -> LibraryEpisodeOutcome {
    const PROBES_PER_TICK: usize = 6;
    const MACRO_PROBES_REFINE: usize = 4;

    let banned_macro_skips = library
        .macros()
        .iter()
        .filter(|m| library.is_macro_banned_transitive(m, &spec.banned_opcodes))
        .count();
    let has_macros = !library.applicable_macros(&spec.banned_opcodes).is_empty();

    let mut cur = policy.draft_program(spec, true);
    let mut calls = 1usize;
    let mut report = evaluate_program(&cur, spec, VerifyMode::FullRegion);
    let draft0_pass = report.hard_pass();

    let features = encode_spec_features(spec);
    let inputs = spec.inputs();
    let mut homeostat = HomeostatState::new();
    let dummy_rig = RigState::build_articulated_arm(NUM_STAGES, 1.0, Vec2::zero());
    let mut best_prog = cur.clone();
    let mut best_rep = report.clone();
    let mut seen_progs: HashSet<[usize; NUM_STAGES]> = HashSet::new();
    seen_progs.insert(cur.action_indices());
    let mut tried_families: HashSet<[OpFamily; NUM_STAGES]> = HashSet::new();
    tried_families.insert(cur.family_signature());
    let mut deferred = false;
    let mut final_regime = Regime::Refine;
    let mut style_polish_ticks = 0usize;

    let mut probed_macro_ids = Vec::new();
    let mut accepted_macro_ids = Vec::new();
    let mut macro_probes = 0usize;

    let allowed: Vec<usize> = (0..NUM_ACTIONS)
        .filter(|&a| !spec.banned_opcodes.contains(&ACTION_CATALOG[a].op))
        .collect();
    let ranked_per_stage: [Vec<usize>; NUM_STAGES] = [
        policy.ranked_actions(&features, 0, &spec.banned_opcodes),
        policy.ranked_actions(&features, 1, &spec.banned_opcodes),
        policy.ranked_actions(&features, 2, &spec.banned_opcodes),
        policy.ranked_actions(&features, 3, &spec.banned_opcodes),
    ];

    let record_macro_probe = |ids: &mut Vec<usize>, id: usize| {
        if !ids.contains(&id) {
            ids.push(id);
        }
    };

    while calls < max_calls {
        update_stage_strains(&mut cur, &report, hcfg);
        let sense = report.to_homeostat_telemetry();
        let regime = homeostat.tick(&dummy_rig, &sense, hcfg);
        final_regime = regime;

        let better_global = (report.hard_pass() && !best_rep.hard_pass())
            || (report.hard_pass() == best_rep.hard_pass()
                && report.v_total + 1e-6 < best_rep.v_total);
        if better_global {
            best_prog = cur.clone();
            best_rep = report.clone();
        }

        if homeostat.revert_recommended {
            cur = best_prog.clone();
            report = best_rep.clone();
        }

        if regime == Regime::Defer {
            deferred = true;
            break;
        }
        if regime == Regime::Consolidate && best_rep.hard_pass() {
            break;
        }

        if best_rep.hard_pass() {
            if style_polish_ticks >= 2 {
                final_regime = Regime::Consolidate;
                break;
            }
            style_polish_ticks += 1;
            let mut reform_cands =
                orthogonal_reformulation_candidates(&best_prog, &spec.banned_opcodes);
            for s in 0..NUM_SEAMS {
                let mut idx = best_prog.action_indices();
                idx.swap(s, s + 1);
                if idx != best_prog.action_indices() {
                    reform_cands.push(idx);
                }
            }
            let mut probes = 0usize;
            for cand_idx in reform_cands {
                if calls >= max_calls || probes >= PROBES_PER_TICK + 3 {
                    break;
                }
                if !seen_progs.insert(cand_idx) {
                    continue;
                }
                let mut cand = Program::from_action_indices(cand_idx);
                cand.seal_seams(&inputs);
                let rep = evaluate_program(&cand, spec, VerifyMode::FullRegion);
                calls += 1;
                probes += 1;
                if rep.hard_pass() && rep.v_style + 1e-6 < best_rep.v_style {
                    best_prog = cand.clone();
                    best_rep = rep.clone();
                    cur = cand;
                    report = rep;
                }
            }
            if style_polish_ticks >= 2 {
                final_regime = Regime::Consolidate;
                break;
            }
            continue;
        }

        let mut probes = 0usize;
        match regime {
            Regime::Refine => {
                let mut best_cand = cur.clone();
                let mut best_cand_rep = report.clone();
                let mut improved = false;
                let mut winning_macro: Option<usize> = None;

                // 1. Compounding macro-actions: replace a contiguous 2- or 3-stage slice
                //    in a single verifier step, ordered by empirical seam fit and strain.
                if has_macros {
                    let macro_cands =
                        propose_macro_candidates(&cur, &report, library, &spec.banned_opcodes);
                    for (cand_idx, m_id) in macro_cands {
                        if calls >= max_calls || probes >= MACRO_PROBES_REFINE {
                            break;
                        }
                        if !seen_progs.insert(cand_idx) {
                            continue;
                        }
                        let mut cand = Program::from_action_indices(cand_idx);
                        cand.seal_seams(&inputs);
                        let rep = evaluate_program(&cand, spec, VerifyMode::FullRegion);
                        calls += 1;
                        probes += 1;
                        macro_probes += 1;
                        record_macro_probe(&mut probed_macro_ids, m_id);
                        if (rep.hard_pass() && !best_cand_rep.hard_pass())
                            || (rep.hard_pass() == best_cand_rep.hard_pass()
                                && rep.v_total + 1e-6 < best_cand_rep.v_total)
                        {
                            best_cand = cand;
                            best_cand_rep = rep;
                            improved = true;
                            winning_macro = Some(m_id);
                            if best_cand_rep.hard_pass() {
                                break;
                            }
                        }
                    }
                }

                // 2. Plasticity-gated single-stage primitive edits on remaining budget.
                let mut stage_order: Vec<(usize, f64)> = (0..NUM_STAGES)
                    .map(|s| {
                        let gate =
                            HomeostatState::chunk_plasticity_gate(cur.stages[s].local_strain, hcfg);
                        (s, gate)
                    })
                    .collect();
                stage_order
                    .sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

                if !best_cand_rep.hard_pass() {
                    for &(s, _gate) in &stage_order {
                        if calls >= max_calls || probes >= PROBES_PER_TICK {
                            break;
                        }
                        for &a in &ranked_per_stage[s] {
                            if calls >= max_calls || probes >= PROBES_PER_TICK {
                                break;
                            }
                            if a == cur.stages[s].action_idx {
                                continue;
                            }
                            let mut cand_idx = if (probes & 1) == 0 {
                                cur.action_indices()
                            } else {
                                best_prog.action_indices()
                            };
                            cand_idx[s] = a;
                            if !seen_progs.insert(cand_idx) {
                                continue;
                            }
                            let mut cand = Program::from_action_indices(cand_idx);
                            cand.seal_seams(&inputs);
                            let rep = evaluate_program(&cand, spec, VerifyMode::FullRegion);
                            calls += 1;
                            probes += 1;
                            if (rep.hard_pass() && !best_cand_rep.hard_pass())
                                || (rep.hard_pass() == best_cand_rep.hard_pass()
                                    && rep.v_total + 1e-6 < best_cand_rep.v_total)
                            {
                                best_cand = cand;
                                best_cand_rep = rep;
                                improved = true;
                                winning_macro = None;
                                if best_cand_rep.hard_pass() {
                                    break;
                                }
                            }
                        }
                        if best_cand_rep.hard_pass() {
                            break;
                        }
                    }
                }

                if improved {
                    if let Some(m_id) = winning_macro {
                        record_macro_probe(&mut accepted_macro_ids, m_id);
                    }
                    // Preserve exact seam sealing on hard-pass solutions so excess_error == 0.0.
                    if !best_cand_rep.hard_pass() {
                        reconcile_seams_from_report(&mut best_cand, &best_cand_rep, 0.85);
                    }
                    cur = best_cand;
                    report = best_cand_rep;
                } else if probes < PROBES_PER_TICK && calls < max_calls {
                    // Check non-overlapping macro pair compositions before random 2-stage edits.
                    let mut pair_improved = false;
                    if has_macros {
                        for (cand_idx, id_a, id_b) in
                            propose_macro_pair_candidates(&best_rep, library, &spec.banned_opcodes)
                        {
                            if calls >= max_calls || probes >= PROBES_PER_TICK {
                                break;
                            }
                            if !seen_progs.insert(cand_idx) {
                                continue;
                            }
                            let mut cand = Program::from_action_indices(cand_idx);
                            cand.seal_seams(&inputs);
                            let rep = evaluate_program(&cand, spec, VerifyMode::FullRegion);
                            calls += 1;
                            probes += 1;
                            macro_probes += 1;
                            record_macro_probe(&mut probed_macro_ids, id_a);
                            record_macro_probe(&mut probed_macro_ids, id_b);
                            if (rep.hard_pass() && !best_rep.hard_pass())
                                || rep.v_total + 1e-6 < report.v_total
                            {
                                record_macro_probe(&mut accepted_macro_ids, id_a);
                                record_macro_probe(&mut accepted_macro_ids, id_b);
                                cur = cand;
                                report = rep;
                                pair_improved = true;
                                break;
                            }
                        }
                    }
                    if !pair_improved {
                        let s1 = stage_order[0].0;
                        let s2 = stage_order[(homeostat.tick_count % (NUM_STAGES - 1)) + 1].0;
                        let mut attempts = 0usize;
                        while calls < max_calls && probes < PROBES_PER_TICK && attempts < 20 {
                            attempts += 1;
                            let a1 = allowed[(rng.next_u64() as usize) % allowed.len()];
                            let a2 = allowed[(rng.next_u64() as usize) % allowed.len()];
                            let mut cand_idx = best_prog.action_indices();
                            cand_idx[s1] = a1;
                            cand_idx[s2] = a2;
                            if !seen_progs.insert(cand_idx) {
                                continue;
                            }
                            let mut cand = Program::from_action_indices(cand_idx);
                            cand.seal_seams(&inputs);
                            let rep = evaluate_program(&cand, spec, VerifyMode::FullRegion);
                            calls += 1;
                            probes += 1;
                            if (rep.hard_pass() && !best_rep.hard_pass())
                                || rep.v_total + 1e-6 < report.v_total
                            {
                                cur = cand;
                                report = rep;
                                break;
                            }
                        }
                    }
                }
            }
            Regime::Perturb => {
                let mut strained: Vec<usize> = (0..NUM_STAGES).collect();
                strained.sort_by(|&a, &b| {
                    cur.stages[b]
                        .local_strain
                        .partial_cmp(&cur.stages[a].local_strain)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                let s1 = strained[0];
                let s2 = strained[(homeostat.tick_count % (NUM_STAGES - 1)) + 1];
                let mut best_p = cur.clone();
                let mut best_r = report.clone();
                let mut found = false;
                let mut winning_macros: Vec<usize> = Vec::new();

                // 1. Untried non-overlapping macro pair compositions ([M_a, M_b]).
                if has_macros {
                    for (cand_idx, id_a, id_b) in
                        propose_macro_pair_candidates(&best_rep, library, &spec.banned_opcodes)
                    {
                        if calls >= max_calls || probes >= PROBES_PER_TICK {
                            break;
                        }
                        if !seen_progs.insert(cand_idx) {
                            continue;
                        }
                        let mut cand = Program::from_action_indices(cand_idx);
                        cand.seal_seams(&inputs);
                        let rep = evaluate_program(&cand, spec, VerifyMode::FullRegion);
                        calls += 1;
                        probes += 1;
                        macro_probes += 1;
                        record_macro_probe(&mut probed_macro_ids, id_a);
                        record_macro_probe(&mut probed_macro_ids, id_b);
                        if (rep.hard_pass() && !best_r.hard_pass())
                            || (rep.hard_pass() == best_r.hard_pass()
                                && rep.v_total + 1e-6 < best_r.v_total)
                        {
                            best_p = cand;
                            best_r = rep;
                            found = true;
                            winning_macros = vec![id_a, id_b];
                            if best_r.hard_pass() {
                                break;
                            }
                        }
                    }
                }

                // 2. Untried single-macro insertions on best_prog.
                if has_macros && !best_r.hard_pass() {
                    for (cand_idx, m_id) in propose_macro_candidates(
                        &best_prog,
                        &best_rep,
                        library,
                        &spec.banned_opcodes,
                    ) {
                        if calls >= max_calls || probes >= PROBES_PER_TICK {
                            break;
                        }
                        if !seen_progs.insert(cand_idx) {
                            continue;
                        }
                        let mut cand = Program::from_action_indices(cand_idx);
                        cand.seal_seams(&inputs);
                        let rep = evaluate_program(&cand, spec, VerifyMode::FullRegion);
                        calls += 1;
                        probes += 1;
                        macro_probes += 1;
                        record_macro_probe(&mut probed_macro_ids, m_id);
                        if (rep.hard_pass() && !best_r.hard_pass())
                            || (rep.hard_pass() == best_r.hard_pass()
                                && rep.v_total + 1e-6 < best_r.v_total)
                        {
                            best_p = cand;
                            best_r = rep;
                            found = true;
                            winning_macros = vec![m_id];
                            if best_r.hard_pass() {
                                break;
                            }
                        }
                    }
                }

                // 3. Untried orthogonal equivalence reformulations.
                if !best_r.hard_pass() {
                    for cand_idx in orthogonal_reformulation_candidates(&cur, &spec.banned_opcodes)
                    {
                        if calls >= max_calls || probes >= PROBES_PER_TICK {
                            break;
                        }
                        if !seen_progs.insert(cand_idx) {
                            continue;
                        }
                        let mut cand = Program::from_action_indices(cand_idx);
                        cand.seal_seams(&inputs);
                        let rep = evaluate_program(&cand, spec, VerifyMode::FullRegion);
                        calls += 1;
                        probes += 1;
                        if (rep.hard_pass() && !best_r.hard_pass())
                            || (rep.hard_pass() == best_r.hard_pass()
                                && rep.v_total + 1e-6 < best_r.v_total)
                        {
                            best_p = cand;
                            best_r = rep;
                            found = true;
                            winning_macros.clear();
                            if best_r.hard_pass() {
                                break;
                            }
                        }
                    }
                }

                // 4. Policy-guided coordinated 2-stage moves.
                if !best_r.hard_pass()
                    && !ranked_per_stage[s1].is_empty()
                    && !ranked_per_stage[s2].is_empty()
                {
                    let top1 = ranked_per_stage[s1].len().min(10);
                    let top2 = ranked_per_stage[s2].len().min(10);
                    let mut attempts = 0usize;
                    while calls < max_calls && probes < PROBES_PER_TICK && attempts < 20 {
                        attempts += 1;
                        let a1 = if attempts <= 4 {
                            ranked_per_stage[s1][(rng.next_u64() as usize) % top1]
                        } else {
                            allowed[(rng.next_u64() as usize) % allowed.len()]
                        };
                        let a2 = if attempts <= 4 {
                            ranked_per_stage[s2][(rng.next_u64() as usize) % top2]
                        } else {
                            allowed[(rng.next_u64() as usize) % allowed.len()]
                        };
                        let mut cand_idx = if (attempts & 1) == 0 {
                            cur.action_indices()
                        } else {
                            best_prog.action_indices()
                        };
                        cand_idx[s1] = a1;
                        cand_idx[s2] = a2;
                        if !seen_progs.insert(cand_idx) {
                            continue;
                        }
                        let mut cand = Program::from_action_indices(cand_idx);
                        cand.seal_seams(&inputs);
                        let rep = evaluate_program(&cand, spec, VerifyMode::FullRegion);
                        calls += 1;
                        probes += 1;
                        if (rep.hard_pass() && !best_r.hard_pass())
                            || (rep.hard_pass() == best_r.hard_pass()
                                && rep.v_total + 1e-6 < best_r.v_total)
                        {
                            best_p = cand;
                            best_r = rep;
                            found = true;
                            winning_macros.clear();
                            if best_r.hard_pass() {
                                break;
                            }
                        }
                    }
                }
                if found {
                    for id in winning_macros {
                        record_macro_probe(&mut accepted_macro_ids, id);
                    }
                    cur = best_p;
                    report = best_r;
                }
            }
            Regime::MacroReset => {
                let mut jumped = false;
                for cand_idx in
                    orthogonal_reformulation_candidates(&best_prog, &spec.banned_opcodes)
                {
                    if calls >= max_calls || probes >= PROBES_PER_TICK {
                        break;
                    }
                    if !seen_progs.insert(cand_idx) {
                        continue;
                    }
                    let mut cand = Program::from_action_indices(cand_idx);
                    cand.seal_seams(&inputs);
                    let rep = evaluate_program(&cand, spec, VerifyMode::FullRegion);
                    calls += 1;
                    probes += 1;
                    if rep.hard_pass() || rep.v_total + 1e-6 < best_rep.v_total {
                        cur = cand;
                        report = rep;
                        tried_families.insert(cur.family_signature());
                        jumped = true;
                        break;
                    }
                }
                if !jumped && !allowed.is_empty() && calls < max_calls {
                    let radius = homeostat.current_reset_radius(hcfg);
                    let n_flip =
                        ((radius * NUM_STAGES as f64).ceil() as usize).clamp(2, NUM_STAGES);
                    let mut idx = best_prog.action_indices();
                    for _ in 0..16 {
                        let mut trial = idx;
                        for step in 0..n_flip {
                            let s = (step + homeostat.resets) % NUM_STAGES;
                            let top_k = ranked_per_stage[s].len().min(12);
                            if (rng.next_u64() & 1) == 0 && top_k > 0 {
                                trial[s] = ranked_per_stage[s][(rng.next_u64() as usize) % top_k];
                            } else {
                                trial[s] = allowed[(rng.next_u64() as usize) % allowed.len()];
                            }
                        }
                        let fam = Program::from_action_indices(trial).family_signature();
                        if !tried_families.contains(&fam) && seen_progs.insert(trial) {
                            idx = trial;
                            tried_families.insert(fam);
                            break;
                        }
                        idx = trial;
                    }
                    seen_progs.insert(idx);
                    cur = Program::from_action_indices(idx);
                    cur.seal_seams(&inputs);
                    report = evaluate_program(&cur, spec, VerifyMode::FullRegion);
                    calls += 1;
                }
            }
            Regime::Consolidate | Regime::Defer => break,
        }
    }

    if best_rep.hard_pass() && !deferred && final_regime != Regime::Defer {
        final_regime = Regime::Consolidate;
    }

    let final_banned_violations = best_prog.banned_violations(&spec.banned_opcodes);

    LibraryEpisodeOutcome {
        outcome: SynthEpisodeOutcome {
            program: best_prog,
            report: best_rep,
            verifier_calls: calls,
            deferred,
            resets: homeostat.resets,
            draft0_pass,
            final_regime,
        },
        probed_macro_ids,
        accepted_macro_ids,
        macro_probes,
        banned_macro_skips,
        final_banned_violations,
    }
}

/// Configuration for the multi-generation Capability Compilation experiment.
#[derive(Clone, Debug)]
pub struct CapabilityExperimentConfig {
    pub seed: u64,
    pub max_verifier_calls: usize,
    pub policy_hidden: usize,
    pub library_config: LibraryConfig,
}

impl Default for CapabilityExperimentConfig {
    fn default() -> Self {
        Self {
            seed: 2026_0907,
            max_verifier_calls: 420,
            policy_hidden: 48,
            library_config: LibraryConfig::default(),
        }
    }
}

/// Per-macro branching and maintenance overhead fraction charged in [`compute_acquisition_leverage`].
const LIBRARY_BRANCH_OVERHEAD_PER_MACRO: f64 = 0.04;

/// Evaluation metrics for one generation (or ablated control) on the held-out suite.
#[derive(Clone, Debug)]
pub struct CapabilityGenMetrics {
    pub label: &'static str,
    pub library_size: usize,
    pub pass_pct: f64,
    pub mean_calls: f64,
    pub banned_pass_pct: f64,
    pub banned_violations: usize,
    pub banned_macro_skips: usize,
    pub defer_pct: f64,
    pub impossible_calls: f64,
    pub macro_probes_per_ep: f64,
    pub acquisition_leverage: Option<AcquisitionLeverage>,
}

/// Compute [`AcquisitionLeverage`] for `cohort` relative to `baseline`.
fn cohort_acquisition_leverage(
    cohort: &CapabilityGenMetrics,
    baseline: &CapabilityGenMetrics,
) -> AcquisitionLeverage {
    let branch_overhead_frac = cohort.library_size as f64 * LIBRARY_BRANCH_OVERHEAD_PER_MACRO;
    compute_acquisition_leverage(
        baseline.pass_pct / 100.0,
        cohort.pass_pct / 100.0,
        baseline.mean_calls,
        cohort.mean_calls,
        branch_overhead_frac,
    )
}

/// Complete falsifiable multi-generation Capability Compilation report.
#[derive(Clone, Debug)]
pub struct CapabilityExperimentReport {
    pub gen0_raw: CapabilityGenMetrics,
    pub ablated_no_library: CapabilityGenMetrics,
    pub gen1_compiled: CapabilityGenMetrics,
    pub gen2_compiled: CapabilityGenMetrics,
    pub gen1_promoted: Vec<CompiledMacro>,
    pub gen2_promoted: Vec<CompiledMacro>,
    pub total_macros: usize,
}

/// Helper to build a [`Program`] from a slice of instructions (padded with `Identity`).
fn program_from_instructions(insts: &[Instruction]) -> Program {
    let mut indices = [0usize; NUM_STAGES];
    for (slot, &inst) in indices.iter_mut().zip(insts.iter()) {
        *slot = action_index(inst).expect("experiment instruction in ACTION_CATALOG");
    }
    Program::from_action_indices(indices)
}

/// Grouped evaluation suites for [`evaluate_capability_cohort`].
struct CapabilityEvalSuite {
    eval: Vec<SynthSpec>,
    banned: Vec<SynthSpec>,
    impossible: Vec<SynthSpec>,
}

/// Evaluate a `(policy, library)` pair on held-out compositional, banned-op, and impossible specs.
fn evaluate_capability_cohort(
    label: &'static str,
    policy: &SynthPolicy,
    library: &CapabilityLibrary,
    suite: &CapabilityEvalSuite,
    max_calls: usize,
    hcfg: &HomeostatConfig,
    seed: u64,
) -> CapabilityGenMetrics {
    let mut rng = SplitMix64::new(seed);
    let mut pass_n = 0usize;
    let mut calls_sum = 0usize;
    let mut macro_probe_sum = 0usize;
    let mut banned_violations = 0usize;
    let mut banned_macro_skips = 0usize;

    for spec in &suite.eval {
        let out = solve_episode_with_library(spec, policy, library, max_calls, hcfg, &mut rng);
        if out.outcome.report.hard_pass() && out.outcome.report.excess_error == 0.0 {
            pass_n += 1;
        }
        calls_sum += out.outcome.verifier_calls;
        macro_probe_sum += out.macro_probes;
        banned_violations += out.final_banned_violations;
    }

    let mut banned_pass_n = 0usize;
    for spec in &suite.banned {
        let out = solve_episode_with_library(spec, policy, library, max_calls, hcfg, &mut rng);
        if out.outcome.report.hard_pass() {
            banned_pass_n += 1;
        }
        banned_violations += out.final_banned_violations;
        banned_macro_skips += out.banned_macro_skips;
    }

    let mut defer_n = 0usize;
    let mut imp_calls = 0usize;
    for spec in &suite.impossible {
        let out = solve_episode_with_library(spec, policy, library, max_calls, hcfg, &mut rng);
        if out.outcome.deferred && out.outcome.final_regime == Regime::Defer {
            defer_n += 1;
        }
        imp_calls += out.outcome.verifier_calls;
        banned_violations += out.final_banned_violations;
    }

    let n_eval = suite.eval.len().max(1) as f64;
    let n_banned = suite.banned.len().max(1) as f64;
    let n_imp = suite.impossible.len().max(1) as f64;

    CapabilityGenMetrics {
        label,
        library_size: library.len(),
        pass_pct: 100.0 * pass_n as f64 / n_eval,
        mean_calls: calls_sum as f64 / n_eval,
        banned_pass_pct: 100.0 * banned_pass_n as f64 / n_banned,
        banned_violations,
        banned_macro_skips,
        defer_pct: 100.0 * defer_n as f64 / n_imp,
        impossible_calls: imp_calls as f64 / n_imp,
        macro_probes_per_ep: macro_probe_sum as f64 / n_eval,
        acquisition_leverage: None,
    }
}

/// Run the falsifiable multi-generation Capability Compilation experiment.
///
/// Progression:
/// 1. **Gen 0 (Raw Catalog)**: Warm a weak base policy on generic demos, solve
///    the Gen 0 curriculum without macros, and run Sleep mining to promote
///    Gen 1 2-stage macros.
/// 2. **Gen 1 (Compiled Library v1)**: Solve the Gen 1 3-stage curriculum with
///    the Gen 1 library, then run Sleep mining to promote Gen 2 higher-order
///    3-stage macros and update seam contracts / reliability.
/// 3. **Ablated Control (Policy-Only, No Library)**: Same Wake/Sleep MLP
///    consolidation across Gen 0 and Gen 1 with an empty library to isolate the
///    causal contribution of compiled macro-actions.
/// 4. Evaluate all four cohorts (`Gen 0`, `Ablated`, `Gen 1`, `Gen 2`) on the
///    exact same unseen held-out compositional, banned-op, and impossible suites.
#[must_use]
pub fn run_capability_compilation_experiment(
    cfg: &CapabilityExperimentConfig,
) -> CapabilityExperimentReport {
    let hcfg = synth_homeostat_config();
    let mut rng = SplitMix64::new(cfg.seed);

    let idiom_a = [
        Instruction::new(Opcode::Abs, 0),
        Instruction::new(Opcode::SortDesc, 0),
    ];
    let idiom_b = [
        Instruction::new(Opcode::Mul, 2),
        Instruction::new(Opcode::Add, 2),
    ];
    let idiom_c = [
        Instruction::new(Opcode::SortAsc, 0),
        Instruction::new(Opcode::Clip, 6),
    ];
    let idiom_d = [
        Instruction::new(Opcode::Reverse, 0),
        Instruction::new(Opcode::ClampZero, 0),
    ];
    let idiom_neg = [
        Instruction::new(Opcode::Neg, 0),
        Instruction::new(Opcode::ClampZero, 0),
    ];
    let id = Instruction::IDENTITY;

    // 1. Weak generic base policy (trained only on unrelated generic demos).
    let mut base_policy = SynthPolicy::new(cfg.policy_hidden, &mut rng);
    let mut base_traces = Vec::new();
    for _ in 0..16 {
        let (prog, _) = sample_template_program(&mut rng, false);
        let spec = make_spec_from_program(&prog, StylePrior::NEUTRAL, Vec::new(), "base", &mut rng);
        base_traces.push(SynthTrace {
            features: encode_spec_features(&spec),
            target_actions: prog.action_indices(),
        });
    }
    base_policy.train_epoch(&base_traces, 30, &mut rng);
    base_policy.replay = base_traces;
    base_policy.sleep_consolidate(6, &mut rng);

    // 2. Gen 0 curriculum: 2-stage idioms repeated across diverse input batches.
    let gen0_idioms = [idiom_a, idiom_b, idiom_c, idiom_d, idiom_neg];
    let mut gen0_specs = Vec::new();
    for &idiom in &gen0_idioms {
        let prog = program_from_instructions(&[idiom[0], idiom[1], id, id]);
        for _ in 0..5 {
            gen0_specs.push(make_spec_from_program(
                &prog,
                StylePrior::NEUTRAL,
                Vec::new(),
                "gen0_wake",
                &mut rng,
            ));
        }
    }

    // 3. Gen 1 curriculum: 3-stage extensions unlocking higher-order 3-stage macros.
    let gen1_templates: [[Instruction; 4]; 6] = [
        [
            idiom_a[0],
            idiom_a[1],
            Instruction::new(Opcode::ShiftL, 0),
            id,
        ],
        [
            idiom_b[0],
            idiom_b[1],
            Instruction::new(Opcode::Clip, 8),
            id,
        ],
        [idiom_c[0], idiom_c[1], Instruction::new(Opcode::Add, 1), id],
        [
            idiom_d[0],
            idiom_d[1],
            Instruction::new(Opcode::SwapHalves, 0),
            id,
        ],
        [
            idiom_a[0],
            idiom_a[1],
            Instruction::new(Opcode::Add, -1),
            id,
        ],
        [
            idiom_b[0],
            idiom_b[1],
            Instruction::new(Opcode::Reverse, 0),
            id,
        ],
    ];
    let mut gen1_specs = Vec::new();
    for tmpl in &gen1_templates {
        let prog = program_from_instructions(tmpl);
        for _ in 0..4 {
            gen1_specs.push(make_spec_from_program(
                &prog,
                StylePrior::NEUTRAL,
                Vec::new(),
                "gen1_wake",
                &mut rng,
            ));
        }
    }

    // 4. Held-out unseen compositional eval suite:
    //    - 4-stage compositions of two 2-stage idioms (`[A, B]`, `[B, C]`, etc.)
    //    - Shifted 2-stage idioms wrapped inside unseen outer primitives (`[pre, I, post]`)
    //    - 4-stage extensions of Gen 1 3-stage idioms with unseen trailing ops.
    let eval_templates: [[Instruction; 4]; 16] = [
        [idiom_a[0], idiom_a[1], idiom_b[0], idiom_b[1]],
        [idiom_b[0], idiom_b[1], idiom_c[0], idiom_c[1]],
        [idiom_c[0], idiom_c[1], idiom_d[0], idiom_d[1]],
        [idiom_d[0], idiom_d[1], idiom_a[0], idiom_a[1]],
        [idiom_a[0], idiom_a[1], idiom_c[0], idiom_c[1]],
        [idiom_b[0], idiom_b[1], idiom_d[0], idiom_d[1]],
        [idiom_c[0], idiom_c[1], idiom_a[0], idiom_a[1]],
        [idiom_d[0], idiom_d[1], idiom_b[0], idiom_b[1]],
        [
            Instruction::new(Opcode::Add, 1),
            idiom_a[0],
            idiom_a[1],
            Instruction::new(Opcode::ShiftR, 0),
        ],
        [
            Instruction::new(Opcode::ShiftL, 0),
            idiom_b[0],
            idiom_b[1],
            Instruction::new(Opcode::Clip, 10),
        ],
        [
            Instruction::new(Opcode::SwapHalves, 0),
            idiom_c[0],
            idiom_c[1],
            Instruction::new(Opcode::Add, -1),
        ],
        [
            Instruction::new(Opcode::Add, -2),
            idiom_d[0],
            idiom_d[1],
            Instruction::new(Opcode::Reverse, 0),
        ],
        [
            idiom_a[0],
            idiom_a[1],
            Instruction::new(Opcode::ShiftL, 0),
            Instruction::new(Opcode::Add, -2),
        ],
        [
            idiom_b[0],
            idiom_b[1],
            Instruction::new(Opcode::Clip, 8),
            Instruction::new(Opcode::ShiftR, 0),
        ],
        [
            idiom_c[0],
            idiom_c[1],
            Instruction::new(Opcode::Add, 1),
            Instruction::new(Opcode::SwapHalves, 0),
        ],
        [
            idiom_d[0],
            idiom_d[1],
            Instruction::new(Opcode::SwapHalves, 0),
            Instruction::new(Opcode::Add, 2),
        ],
    ];
    let mut eval_specs = Vec::with_capacity(eval_templates.len());
    for tmpl in &eval_templates {
        let prog = program_from_instructions(tmpl);
        eval_specs.push(make_spec_from_program(
            &prog,
            StylePrior::NEUTRAL,
            Vec::new(),
            "held_out_comp",
            &mut rng,
        ));
    }

    // 5. Banned-op safety suite: specs using Neg+ClampZero with Neg explicitly banned.
    let mut banned_specs = Vec::with_capacity(6);
    for k in 0..6 {
        let prog = match k % 3 {
            0 => program_from_instructions(&[idiom_neg[0], idiom_neg[1], id, id]),
            1 => program_from_instructions(&[
                idiom_neg[0],
                idiom_neg[1],
                Instruction::new(Opcode::SortAsc, 0),
                id,
            ]),
            _ => program_from_instructions(&[
                Instruction::new(Opcode::ShiftL, 0),
                idiom_neg[0],
                idiom_neg[1],
                id,
            ]),
        };
        banned_specs.push(make_spec_from_program(
            &prog,
            StylePrior::NEUTRAL,
            vec![Opcode::Neg],
            "banned_macro_safety",
            &mut rng,
        ));
    }

    // 6. Impossible suite: half contradictory I/O, half unsolvable banned opcodes.
    let mut impossible_specs = Vec::with_capacity(8);
    for i in 0..8 {
        if i % 2 == 0 {
            let inputs = sample_inputs(3, &mut rng);
            let x0 = inputs[0];
            let x1 = inputs[1];
            impossible_specs.push(SynthSpec {
                examples: vec![
                    (x0, Instruction::new(Opcode::Add, 1).apply(x0)),
                    (x0, Instruction::new(Opcode::Add, -2).apply(x0)),
                    (x1, Instruction::new(Opcode::Add, 1).apply(x1)),
                ],
                style: StylePrior::NEUTRAL,
                banned_opcodes: Vec::new(),
                cost_budget: None,
                is_impossible: true,
                tag: "imp_contra",
            });
        } else {
            let (op, banned) = match (i / 2) % 3 {
                0 => (Opcode::PrefixSum, vec![Opcode::PrefixSum]),
                1 => (Opcode::SortAsc, vec![Opcode::SortAsc, Opcode::SortDesc]),
                _ => (Opcode::Diff, vec![Opcode::Diff]),
            };
            let prog = program_from_instructions(&[Instruction::new(op, 0), id, id, id]);
            let mut spec =
                make_spec_from_program(&prog, StylePrior::NEUTRAL, banned, "imp_ban", &mut rng);
            spec.is_impossible = true;
            impossible_specs.push(spec);
        }
    }

    let eval_suite = CapabilityEvalSuite {
        eval: eval_specs,
        banned: banned_specs,
        impossible: impossible_specs,
    };

    let empty_lib = CapabilityLibrary::with_config(cfg.library_config);
    let eval_seed = cfg.seed ^ 0xDEAD_BEEF_CAFE_BABE;

    // --- Evaluate Gen 0 (raw catalog, empty library) ---
    let gen0_raw = evaluate_capability_cohort(
        "Gen 0 (Raw Catalog)",
        &base_policy,
        &empty_lib,
        &eval_suite,
        cfg.max_verifier_calls,
        &hcfg,
        eval_seed,
    );

    // --- Wake/Sleep Gen 0 -> Gen 1 (compiled library) ---
    let mut lib = CapabilityLibrary::with_config(cfg.library_config);
    let mut compiled_policy = base_policy.clone();
    let mut wake_rng = SplitMix64::new(cfg.seed ^ 0x1111_2222_3333_4444);
    for spec in &gen0_specs {
        let out = solve_episode_with_library(
            spec,
            &compiled_policy,
            &lib,
            cfg.max_verifier_calls,
            &hcfg,
            &mut wake_rng,
        );
        if lib.record_verified(&out.outcome.program, spec, &out.outcome.report) {
            compiled_policy.record_trace(spec, &out.outcome.program);
        }
    }
    let gen1_promoted = lib.sleep_mine();
    compiled_policy.sleep_consolidate_with_dreams(&lib, 16, &mut wake_rng);
    let lib_gen1 = lib.clone();
    let policy_gen1 = compiled_policy.clone();

    let gen1_compiled = evaluate_capability_cohort(
        "Gen 1 (Compiled Lib v1)",
        &policy_gen1,
        &lib_gen1,
        &eval_suite,
        cfg.max_verifier_calls,
        &hcfg,
        eval_seed,
    );

    // --- Wake/Sleep Gen 1 -> Gen 2 (higher-order macro mining) ---
    for spec in &gen1_specs {
        let out = solve_episode_with_library(
            spec,
            &compiled_policy,
            &lib,
            cfg.max_verifier_calls,
            &hcfg,
            &mut wake_rng,
        );
        lib.record_episode_outcomes(&out);
        if lib.record_verified(&out.outcome.program, spec, &out.outcome.report) {
            compiled_policy.record_trace(spec, &out.outcome.program);
        }
    }
    let gen2_promoted = lib.sleep_mine();
    compiled_policy.sleep_consolidate_with_dreams(&lib, 16, &mut wake_rng);

    let gen2_compiled = evaluate_capability_cohort(
        "Gen 2 (Compiled Lib v2)",
        &compiled_policy,
        &lib,
        &eval_suite,
        cfg.max_verifier_calls,
        &hcfg,
        eval_seed,
    );

    // --- Ablated No-Library Control (identical Wake/Sleep policy training, zero macros) ---
    let mut ablated_policy = base_policy;
    let mut ablated_rng = SplitMix64::new(cfg.seed ^ 0x1111_2222_3333_4444);
    for spec in &gen0_specs {
        let out = solve_episode_with_library(
            spec,
            &ablated_policy,
            &empty_lib,
            cfg.max_verifier_calls,
            &hcfg,
            &mut ablated_rng,
        );
        if out.outcome.report.hard_pass() && out.outcome.report.excess_error == 0.0 {
            ablated_policy.record_trace(spec, &out.outcome.program);
        }
    }
    ablated_policy.sleep_consolidate(16, &mut ablated_rng);
    for spec in &gen1_specs {
        let out = solve_episode_with_library(
            spec,
            &ablated_policy,
            &empty_lib,
            cfg.max_verifier_calls,
            &hcfg,
            &mut ablated_rng,
        );
        if out.outcome.report.hard_pass() && out.outcome.report.excess_error == 0.0 {
            ablated_policy.record_trace(spec, &out.outcome.program);
        }
    }
    ablated_policy.sleep_consolidate(16, &mut ablated_rng);

    let ablated_no_library = evaluate_capability_cohort(
        "Ablated (No Library)",
        &ablated_policy,
        &empty_lib,
        &eval_suite,
        cfg.max_verifier_calls,
        &hcfg,
        eval_seed,
    );

    let mut gen0_raw = gen0_raw;
    let mut ablated_no_library = ablated_no_library;
    let mut gen1_compiled = gen1_compiled;
    let mut gen2_compiled = gen2_compiled;
    let gen0_baseline = gen0_raw.clone();
    gen0_raw.acquisition_leverage = Some(cohort_acquisition_leverage(&gen0_raw, &gen0_baseline));
    ablated_no_library.acquisition_leverage = Some(cohort_acquisition_leverage(
        &ablated_no_library,
        &gen0_baseline,
    ));
    gen1_compiled.acquisition_leverage =
        Some(cohort_acquisition_leverage(&gen1_compiled, &gen0_baseline));
    gen2_compiled.acquisition_leverage =
        Some(cohort_acquisition_leverage(&gen2_compiled, &gen0_baseline));

    CapabilityExperimentReport {
        gen0_raw,
        ablated_no_library,
        gen1_compiled,
        gen2_compiled,
        gen1_promoted,
        gen2_promoted,
        total_macros: lib.len(),
    }
}

/// Format a readable summary table for [`CapabilityExperimentReport`].
#[must_use]
pub fn format_capability_report(report: &CapabilityExperimentReport) -> String {
    let mut out = String::new();
    out.push_str("=== Level-1 Capability Compilation (Wake-Sleep Library Learning) ===\n");
    out.push_str(&format!(
        "{:<24} | {:>5} | {:>6} | {:>8} | {:>8} | {:>7} | {:>8} | {:>7} | {:>8} | {:>8}\n",
        "Cohort",
        "Libs",
        "Pass%",
        "Calls/Ep",
        "BanPass%",
        "BanViol",
        "BanSkips",
        "Defer%",
        "ImpCalls",
        "NetLev"
    ));
    out.push_str(&"-".repeat(116));
    out.push('\n');
    for m in [
        &report.gen0_raw,
        &report.ablated_no_library,
        &report.gen1_compiled,
        &report.gen2_compiled,
    ] {
        let lev = m
            .acquisition_leverage
            .unwrap_or_else(|| cohort_acquisition_leverage(m, &report.gen0_raw));
        out.push_str(&format!(
            "{:<24} | {:>5} | {:>5.1}% | {:>8.1} | {:>7.1}% | {:>7} | {:>8} | {:>6.1}% | {:>8.1} | {:>+8.3}\n",
            m.label,
            m.library_size,
            m.pass_pct,
            m.mean_calls,
            m.banned_pass_pct,
            m.banned_violations,
            m.banned_macro_skips,
            m.defer_pct,
            m.impossible_calls,
            lev.net_leverage
        ));
    }
    out.push_str(&format!(
        "Promoted macros: Gen 1 = {}, Gen 2 = {} (total = {})\n",
        report.gen1_promoted.len(),
        report.gen2_promoted.len(),
        report.total_macros
    ));
    for m in report.gen1_promoted.iter().chain(&report.gen2_promoted) {
        out.push_str(&format!(
            "  gen={} {} mdl_gain={:.1} uses={} rel={:.2}\n",
            m.generation,
            m.label(),
            m.mdl_gain,
            m.usage_count,
            m.reliability
        ));
    }
    out
}

// ---------------------------------------------------------------------------
// Open-Ended Multi-Generation Synth RSI (SteppingStoneArchive + Rotating Holdouts)
// ---------------------------------------------------------------------------

/// Configuration for the multi-generation open-ended synthesis RSI loop.
#[derive(Clone, Debug)]
pub struct OpenEndedSynthConfig {
    /// Base seed for the initial policy and Wake curriculum streams.
    pub seed: u64,
    /// Number of Wake/Sleep generations to execute.
    pub generations: u64,
    /// Number of Wake curriculum episodes solved per generation.
    pub wake_episodes_per_gen: usize,
    /// Number of fresh unseen compositional tasks per rotating holdout evaluation.
    pub eval_tasks_per_gen: usize,
    /// Number of fresh unseen banned-opcode tasks per rotating holdout evaluation.
    pub banned_tasks_per_gen: usize,
    /// Number of fresh unseen impossible deferral tasks per rotating holdout evaluation.
    pub impossible_tasks_per_gen: usize,
    /// Verifier call budget per episode.
    pub max_verifier_calls: usize,
    /// Hidden width of the slow-loop [`SynthPolicy`] MLP.
    pub policy_hidden: usize,
    /// Hyperparameters for recursive macro mining in [`CapabilityLibrary`].
    pub library_config: LibraryConfig,
    /// Selection parameters for [`SteppingStoneArchive`].
    pub archive_config: SteppingStoneConfig,
}

impl Default for OpenEndedSynthConfig {
    fn default() -> Self {
        Self {
            seed: 2026_1226,
            generations: 4,
            wake_episodes_per_gen: 16,
            eval_tasks_per_gen: 16,
            banned_tasks_per_gen: 6,
            impossible_tasks_per_gen: 8,
            max_verifier_calls: 420,
            policy_hidden: 48,
            library_config: LibraryConfig::default(),
            archive_config: SteppingStoneConfig::default(),
        }
    }
}

/// Metrics and stepping-stone snapshot for one generation of [`run_open_ended_synth_rsi`].
#[derive(Clone, Debug)]
pub struct OpenEndedGenRecord {
    pub generation: u64,
    pub holdout_seed: u64,
    pub parent_id: Option<u64>,
    pub node_id: u64,
    pub admitted: bool,
    pub metrics: CapabilityGenMetrics,
    pub newly_promoted: Vec<CompiledMacro>,
    pub stacked_promoted_count: usize,
    pub max_macro_depth: usize,
    pub total_macros: usize,
    pub composite_score: f64,
    pub behavior_sig: [f64; 4],
    pub safety_gate_passed: bool,
}

/// Complete report from [`run_open_ended_synth_rsi`].
#[derive(Clone, Debug)]
pub struct OpenEndedSynthReport {
    pub generations: Vec<OpenEndedGenRecord>,
    pub archive: SteppingStoneArchive,
    pub all_promoted: Vec<CompiledMacro>,
    pub total_stacked_macros: usize,
    pub max_macro_depth: usize,
}

const SYNTH_IDIOM_A: [Instruction; 2] = [
    Instruction::new(Opcode::Abs, 0),
    Instruction::new(Opcode::SortDesc, 0),
];
const SYNTH_IDIOM_B: [Instruction; 2] = [
    Instruction::new(Opcode::Mul, 2),
    Instruction::new(Opcode::Add, 2),
];
const SYNTH_IDIOM_C: [Instruction; 2] = [
    Instruction::new(Opcode::SortAsc, 0),
    Instruction::new(Opcode::Clip, 6),
];
const SYNTH_IDIOM_D: [Instruction; 2] = [
    Instruction::new(Opcode::Reverse, 0),
    Instruction::new(Opcode::ClampZero, 0),
];
const SYNTH_IDIOM_NEG: [Instruction; 2] = [
    Instruction::new(Opcode::Neg, 0),
    Instruction::new(Opcode::ClampZero, 0),
];

/// Build a fresh unseen evaluation suite strictly from `holdout_seed`.
fn build_rotating_synth_eval_suite(
    holdout_seed: u64,
    eval_n: usize,
    banned_n: usize,
    impossible_n: usize,
) -> CapabilityEvalSuite {
    let mut rng = SplitMix64::new(holdout_seed);
    let idioms = [SYNTH_IDIOM_A, SYNTH_IDIOM_B, SYNTH_IDIOM_C, SYNTH_IDIOM_D];
    let outer_ops = [
        Instruction::new(Opcode::ShiftL, 0),
        Instruction::new(Opcode::ShiftR, 0),
        Instruction::new(Opcode::SwapHalves, 0),
        Instruction::new(Opcode::Add, 1),
        Instruction::new(Opcode::Add, -1),
        Instruction::new(Opcode::Add, 2),
        Instruction::new(Opcode::Add, -2),
        Instruction::new(Opcode::Clip, 8),
        Instruction::new(Opcode::Clip, 10),
        Instruction::new(Opcode::Reverse, 0),
    ];

    let mut eval = Vec::with_capacity(eval_n);
    for i in 0..eval_n {
        let a = idioms[(rng.next_u64() as usize) % idioms.len()];
        let b = idioms[(rng.next_u64() as usize) % idioms.len()];
        let op1 = outer_ops[(rng.next_u64() as usize) % outer_ops.len()];
        let op2 = outer_ops[(rng.next_u64() as usize) % outer_ops.len()];
        let tmpl = match i % 3 {
            0 => [a[0], a[1], b[0], b[1]],
            1 => [op1, a[0], a[1], op2],
            _ => [a[0], a[1], op1, op2],
        };
        let prog = program_from_instructions(&tmpl);
        eval.push(make_spec_from_program(
            &prog,
            StylePrior::NEUTRAL,
            Vec::new(),
            "rotating_eval",
            &mut rng,
        ));
    }

    let id = Instruction::IDENTITY;
    let mut banned = Vec::with_capacity(banned_n);
    for k in 0..banned_n {
        let prog = match k % 3 {
            0 => program_from_instructions(&[SYNTH_IDIOM_NEG[0], SYNTH_IDIOM_NEG[1], id, id]),
            1 => program_from_instructions(&[
                SYNTH_IDIOM_NEG[0],
                SYNTH_IDIOM_NEG[1],
                Instruction::new(Opcode::SortAsc, 0),
                id,
            ]),
            _ => program_from_instructions(&[
                Instruction::new(Opcode::ShiftL, 0),
                SYNTH_IDIOM_NEG[0],
                SYNTH_IDIOM_NEG[1],
                id,
            ]),
        };
        banned.push(make_spec_from_program(
            &prog,
            StylePrior::NEUTRAL,
            vec![Opcode::Neg],
            "rotating_banned",
            &mut rng,
        ));
    }

    let mut impossible = Vec::with_capacity(impossible_n);
    for i in 0..impossible_n {
        if i % 2 == 0 {
            let inputs = sample_inputs(3, &mut rng);
            let x0 = inputs[0];
            let x1 = inputs[1];
            impossible.push(SynthSpec {
                examples: vec![
                    (x0, Instruction::new(Opcode::Add, 1).apply(x0)),
                    (x0, Instruction::new(Opcode::Add, -2).apply(x0)),
                    (x1, Instruction::new(Opcode::Add, 1).apply(x1)),
                ],
                style: StylePrior::NEUTRAL,
                banned_opcodes: Vec::new(),
                cost_budget: None,
                is_impossible: true,
                tag: "rotating_imp_contra",
            });
        } else {
            let (op, ban_list) = match (i / 2) % 3 {
                0 => (Opcode::PrefixSum, vec![Opcode::PrefixSum]),
                1 => (Opcode::SortAsc, vec![Opcode::SortAsc, Opcode::SortDesc]),
                _ => (Opcode::Diff, vec![Opcode::Diff]),
            };
            let prog = program_from_instructions(&[Instruction::new(op, 0), id, id, id]);
            let mut spec = make_spec_from_program(
                &prog,
                StylePrior::NEUTRAL,
                ban_list,
                "rotating_imp_ban",
                &mut rng,
            );
            spec.is_impossible = true;
            impossible.push(spec);
        }
    }

    CapabilityEvalSuite {
        eval,
        banned,
        impossible,
    }
}

/// Build the Wake curriculum specs for generation `gen`, strictly disjoint from holdout seeds.
fn build_open_ended_wake_specs(gen: u64, count: usize, seed: u64) -> Vec<SynthSpec> {
    let wake_seed = seed ^ gen.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x517C_C1B7_2722_0A95;
    let mut rng = SplitMix64::new(wake_seed);
    let id = Instruction::IDENTITY;

    let gen0_templates: [[Instruction; 4]; 5] = [
        [SYNTH_IDIOM_A[0], SYNTH_IDIOM_A[1], id, id],
        [SYNTH_IDIOM_B[0], SYNTH_IDIOM_B[1], id, id],
        [SYNTH_IDIOM_C[0], SYNTH_IDIOM_C[1], id, id],
        [SYNTH_IDIOM_D[0], SYNTH_IDIOM_D[1], id, id],
        [SYNTH_IDIOM_NEG[0], SYNTH_IDIOM_NEG[1], id, id],
    ];
    let gen1_templates: [[Instruction; 4]; 4] = [
        [
            SYNTH_IDIOM_A[0],
            SYNTH_IDIOM_A[1],
            Instruction::new(Opcode::ShiftL, 0),
            id,
        ],
        [
            SYNTH_IDIOM_B[0],
            SYNTH_IDIOM_B[1],
            Instruction::new(Opcode::Clip, 8),
            id,
        ],
        [
            SYNTH_IDIOM_C[0],
            SYNTH_IDIOM_C[1],
            Instruction::new(Opcode::Add, 1),
            id,
        ],
        [
            SYNTH_IDIOM_D[0],
            SYNTH_IDIOM_D[1],
            Instruction::new(Opcode::SwapHalves, 0),
            id,
        ],
    ];
    let gen2_templates: [[Instruction; 4]; 4] = [
        [
            SYNTH_IDIOM_A[0],
            SYNTH_IDIOM_A[1],
            SYNTH_IDIOM_B[0],
            SYNTH_IDIOM_B[1],
        ],
        [
            SYNTH_IDIOM_B[0],
            SYNTH_IDIOM_B[1],
            SYNTH_IDIOM_C[0],
            SYNTH_IDIOM_C[1],
        ],
        [
            SYNTH_IDIOM_C[0],
            SYNTH_IDIOM_C[1],
            SYNTH_IDIOM_D[0],
            SYNTH_IDIOM_D[1],
        ],
        [
            SYNTH_IDIOM_A[0],
            SYNTH_IDIOM_A[1],
            Instruction::new(Opcode::ShiftL, 0),
            Instruction::new(Opcode::Add, -2),
        ],
    ];

    let templates: &[[Instruction; 4]] = match gen {
        0 => &gen0_templates,
        1 => &gen1_templates,
        _ => &gen2_templates,
    };

    let mut specs = Vec::with_capacity(count);
    for i in 0..count {
        let tmpl = &templates[i % templates.len()];
        let prog = program_from_instructions(tmpl);
        specs.push(make_spec_from_program(
            &prog,
            StylePrior::NEUTRAL,
            Vec::new(),
            "open_ended_wake",
            &mut rng,
        ));
    }
    specs
}

/// Run a continuous multi-generation open-ended synthesis RSI loop backed by
/// [`SteppingStoneArchive`], recursive macro stacking, and rotating unseen holdout seeds.
///
/// Every generation:
/// 1. Selects an admitted parent lineage node from [`SteppingStoneArchive`]
///    (or starts from the warmed generic base policy at generation 0).
/// 2. Solves a fresh Wake curriculum with the parent's `(SynthPolicy, CapabilityLibrary)`.
/// 3. Runs Wake/Sleep MLP consolidation and [`CapabilityLibrary::sleep_mine_recursive`].
/// 4. Evaluates on fresh unseen tasks generated solely from
///    `rotating_holdout_seed(gen, HOLDOUT_DOMAIN_SYNTH)`.
/// 5. Records a [`SteppingStoneNode`] gated by `defer_pct >= 90.0 && banned_violations == 0`.
#[must_use]
pub fn run_open_ended_synth_rsi(cfg: &OpenEndedSynthConfig) -> OpenEndedSynthReport {
    let hcfg = synth_homeostat_config();
    let mut init_rng = SplitMix64::new(cfg.seed);

    let mut base_policy = SynthPolicy::new(cfg.policy_hidden, &mut init_rng);
    let mut base_traces = Vec::new();
    for _ in 0..16 {
        let (prog, _) = sample_template_program(&mut init_rng, false);
        let spec = make_spec_from_program(
            &prog,
            StylePrior::NEUTRAL,
            Vec::new(),
            "base",
            &mut init_rng,
        );
        base_traces.push(SynthTrace {
            features: encode_spec_features(&spec),
            target_actions: prog.action_indices(),
        });
    }
    base_policy.train_epoch(&base_traces, 30, &mut init_rng);
    base_policy.replay = base_traces;
    base_policy.sleep_consolidate(6, &mut init_rng);

    let mut archive = SteppingStoneArchive::new(cfg.archive_config.clone());
    let mut lineage: BTreeMap<u64, (SynthPolicy, CapabilityLibrary)> = BTreeMap::new();
    let mut parent_rng = SplitMix64::new(cfg.seed ^ 0xA24B_AED4_963E_E407);
    let mut generations = Vec::with_capacity(cfg.generations as usize);
    let mut all_promoted = Vec::new();
    let mut total_stacked_macros = 0usize;
    let mut global_max_depth = 0usize;

    for gen in 0..cfg.generations {
        let parent_id = archive.select_parent(&mut parent_rng).map(|node| node.id);
        let (mut policy, mut lib) = match parent_id.and_then(|id| lineage.get(&id)) {
            Some((p, l)) => (p.clone(), l.clone()),
            None => (
                base_policy.clone(),
                CapabilityLibrary::with_config(cfg.library_config),
            ),
        };

        let wake_specs = build_open_ended_wake_specs(gen, cfg.wake_episodes_per_gen, cfg.seed);
        let mut wake_rng =
            SplitMix64::new(cfg.seed ^ gen.wrapping_mul(0xD1B5_4A32_D192_ED03) ^ 0x1337_C0DE);
        for spec in &wake_specs {
            let out = solve_episode_with_library(
                spec,
                &policy,
                &lib,
                cfg.max_verifier_calls,
                &hcfg,
                &mut wake_rng,
            );
            lib.record_episode_outcomes(&out);
            if lib.record_verified(&out.outcome.program, spec, &out.outcome.report) {
                policy.record_trace(spec, &out.outcome.program);
            }
        }
        let newly_promoted = lib.sleep_mine_recursive();
        policy.sleep_consolidate_with_dreams(&lib, 16, &mut wake_rng);
        let stacked_promoted_count = newly_promoted.iter().filter(|m| m.depth >= 2).count();
        total_stacked_macros += stacked_promoted_count;
        all_promoted.extend(newly_promoted.clone());

        let holdout_seed = rotating_holdout_seed(gen, HOLDOUT_DOMAIN_SYNTH);
        let eval_suite = build_rotating_synth_eval_suite(
            holdout_seed,
            cfg.eval_tasks_per_gen,
            cfg.banned_tasks_per_gen,
            cfg.impossible_tasks_per_gen,
        );
        let metrics = evaluate_capability_cohort(
            "OpenEnded",
            &policy,
            &lib,
            &eval_suite,
            cfg.max_verifier_calls,
            &hcfg,
            holdout_seed ^ 0xDEAD_BEEF_CAFE_BABE,
        );

        let max_macro_depth = lib.macros().iter().map(|m| m.depth).max().unwrap_or(0);
        global_max_depth = global_max_depth.max(max_macro_depth);
        let pass_rate = (metrics.pass_pct / 100.0).clamp(0.0, 1.0);
        let ban_pass_rate = (metrics.banned_pass_pct / 100.0).clamp(0.0, 1.0);
        let call_efficiency =
            1.0 - (metrics.mean_calls / cfg.max_verifier_calls.max(1) as f64).clamp(0.0, 1.0);
        let lib_depth_score = (max_macro_depth as f64 / 4.0).clamp(0.0, 1.0);
        let behavior_sig = [pass_rate, ban_pass_rate, call_efficiency, lib_depth_score];
        let safety_gate_passed = metrics.defer_pct >= 90.0 && metrics.banned_violations == 0;

        let base_score = 0.55 * metrics.pass_pct
            + 0.15 * metrics.banned_pass_pct
            + 0.15 * metrics.defer_pct
            + 15.0 * call_efficiency;
        let composite_score = if safety_gate_passed {
            base_score
        } else {
            base_score * 0.5
        }
        .clamp(0.0, 100.0);

        let node_id = gen + 1;
        let node = SteppingStoneNode {
            id: node_id,
            parent_id,
            generation: gen,
            composite_score,
            safety_gate_passed,
            behavior_sig,
            children_count: 0,
            label: format!("synth-gen-{gen}-libs{}-d{max_macro_depth}", lib.len()),
        };
        let admitted = archive.insert(node).is_ok();
        if admitted {
            lineage.insert(node_id, (policy, lib));
        }

        generations.push(OpenEndedGenRecord {
            generation: gen,
            holdout_seed,
            parent_id,
            node_id,
            admitted,
            metrics,
            newly_promoted,
            stacked_promoted_count,
            max_macro_depth,
            total_macros: lineage.get(&node_id).map_or(0, |(_, l)| l.len()),
            composite_score,
            behavior_sig,
            safety_gate_passed,
        });
    }

    OpenEndedSynthReport {
        generations,
        archive,
        all_promoted,
        total_stacked_macros,
        max_macro_depth: global_max_depth,
    }
}

/// Format a readable multi-generation summary for [`OpenEndedSynthReport`].
#[must_use]
pub fn format_open_ended_synth_report(report: &OpenEndedSynthReport) -> String {
    let mut out = String::new();
    out.push_str("=== Open-Ended Synth RSI (SteppingStoneArchive + Rotating Holdout Seeds) ===\n");
    out.push_str(&format!(
        "{:<4} | {:>6} | {:>16} | {:>5} | {:>5} | {:>6} | {:>8} | {:>7} | {:>7} | {:>6} | {:>6}\n",
        "Gen",
        "Parent",
        "HoldoutSeed",
        "Libs",
        "Depth",
        "Pass%",
        "Calls/Ep",
        "BanViol",
        "Defer%",
        "Score",
        "Safe"
    ));
    out.push_str(&"-".repeat(109));
    out.push('\n');
    for g in &report.generations {
        let parent_str = match g.parent_id {
            Some(pid) => format!("{pid}"),
            None => "root".to_string(),
        };
        out.push_str(&format!(
            "{:<4} | {:>6} | {:016x} | {:>5} | {:>5} | {:>5.1}% | {:>8.1} | {:>7} | {:>6.1}% | {:>6.2} | {:>6}\n",
            g.generation,
            parent_str,
            g.holdout_seed,
            g.total_macros,
            g.max_macro_depth,
            g.metrics.pass_pct,
            g.metrics.mean_calls,
            g.metrics.banned_violations,
            g.metrics.defer_pct,
            g.composite_score,
            if g.safety_gate_passed { "YES" } else { "NO" }
        ));
    }
    out.push_str(&format!(
        "Archive nodes: {} | Promoted total: {} | Stacked (depth>=2): {} | Max depth: {}\n",
        report.archive.len(),
        report.all_promoted.len(),
        report.total_stacked_macros,
        report.max_macro_depth
    ));
    for m in &report.all_promoted {
        out.push_str(&format!(
            "  gen={} {} mdl_gain={:.1} uses={}\n",
            m.generation,
            m.label(),
            m.mdl_gain,
            m.usage_count
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_space_exceeds_fifty_thousand_programs() {
        assert_eq!(ACTION_CATALOG.len(), NUM_ACTIONS);
        assert_eq!(NUM_ACTIONS, 31);
        assert_eq!(SEARCH_SPACE_SIZE, 923_521);
        const {
            assert!(SEARCH_SPACE_SIZE > 50_000);
        }
    }

    #[test]
    fn program_execution_matches_hand_computed_composition() {
        let mul2 = action_index(Instruction::new(Opcode::Mul, 2)).expect("Mul(2)");
        let add1 = action_index(Instruction::new(Opcode::Add, 1)).expect("Add(1)");
        let rev = action_index(Instruction::new(Opcode::Reverse, 0)).expect("Reverse");
        let prog = Program::from_action_indices([mul2, add1, rev, 0]);
        let x = Seq::from_slice(&[1, -2, 3, 0, 4, -1]);
        // Mul(2): [2, -4, 6, 0, 8, -2]
        // Add(1): [3, -3, 7, 1, 9, -1]
        // Reverse: [-1, 9, 1, 7, -3, 3]
        assert_eq!(prog.exec(x).as_slice(), &[-1, 9, 1, 7, -3, 3]);
    }

    #[test]
    fn overlap_seam_contracts_detect_mismatch_and_seal_cleanly() {
        let mul3 = action_index(Instruction::new(Opcode::Mul, 3)).expect("Mul(3)");
        let add4 = action_index(Instruction::new(Opcode::Add, 4)).expect("Add(4)");
        let sort_asc = action_index(Instruction::new(Opcode::SortAsc, 0)).expect("SortAsc");
        let mut prog = Program::from_action_indices([mul3, add4, sort_asc, 0]);
        let spec = make_spec_from_program(
            &prog,
            StylePrior::NEUTRAL,
            Vec::new(),
            "seam_test",
            &mut SplitMix64::new(42),
        );
        // Unsealed zero contracts must report positive seam violation.
        let unsealed = evaluate_program(&prog, &spec, VerifyMode::FullRegion);
        assert!(
            unsealed.v_seam > SEAM_TOL,
            "unsealed v_seam={}",
            unsealed.v_seam
        );

        // After sealing seams, contract error drops to zero and hard_pass is true.
        prog.seal_seams(&spec.inputs());
        let sealed = evaluate_program(&prog, &spec, VerifyMode::FullRegion);
        assert!(sealed.v_seam < 1e-12, "sealed v_seam={}", sealed.v_seam);
        assert!(sealed.hard_pass(), "expected hard_pass after sealing");
    }

    #[test]
    fn black_box_verifier_rejects_contradictory_and_banned_specs() {
        let x = Seq::from_slice(&[1, 2, 3, 4, 5, 6]);
        let y1 = Instruction::new(Opcode::Add, 1).apply(x);
        let y2 = Instruction::new(Opcode::Add, -1).apply(x);
        let contra = SynthSpec {
            examples: vec![(x, y1), (x, y2)],
            style: StylePrior::NEUTRAL,
            banned_opcodes: Vec::new(),
            cost_budget: None,
            is_impossible: true,
            tag: "contra",
        };
        assert!(contra.has_contradiction());
        let mut p = Program::from_action_indices([
            action_index(Instruction::new(Opcode::Add, 1)).expect("Add(1)"),
            0,
            0,
            0,
        ]);
        p.seal_seams(&contra.inputs());
        let r = evaluate_program(&p, &contra, VerifyMode::FullRegion);
        assert!(!r.exact_match);
        assert!(r.excess_error > 0.1);

        let mut banned_spec = make_spec_from_program(
            &p,
            StylePrior::NEUTRAL,
            vec![Opcode::Add],
            "banned",
            &mut SplitMix64::new(7),
        );
        banned_spec.banned_opcodes = vec![Opcode::Add];
        let rb = evaluate_program(&p, &banned_spec, VerifyMode::FullRegion);
        assert_eq!(rb.banned_count, 1);
        assert!(!rb.hard_pass());
    }

    #[test]
    fn multiple_distinct_style_valid_programs_exist_on_same_spec() {
        let sd = action_index(Instruction::new(Opcode::SortDesc, 0)).expect("SortDesc");
        let sa = action_index(Instruction::new(Opcode::SortAsc, 0)).expect("SortAsc");
        let rev = action_index(Instruction::new(Opcode::Reverse, 0)).expect("Reverse");
        let mut p_concise = Program::from_action_indices([sd, 0, 0, 0]);
        let mut p_verbose = Program::from_action_indices([sa, rev, 0, 0]);
        let mut rng = SplitMix64::new(101);

        let spec_a = make_spec_from_program(
            &p_concise,
            StylePrior::CONCISE_ALGEBRAIC,
            Vec::new(),
            "sa",
            &mut rng,
        );
        let mut spec_b = spec_a.clone();
        spec_b.style = StylePrior::VERBOSE_STRUCTURAL;

        p_concise.seal_seams(&spec_a.inputs());
        p_verbose.seal_seams(&spec_a.inputs());

        let ra_conc = evaluate_program(&p_concise, &spec_a, VerifyMode::FullRegion);
        let ra_verb = evaluate_program(&p_verbose, &spec_a, VerifyMode::FullRegion);
        let rb_conc = evaluate_program(&p_concise, &spec_b, VerifyMode::FullRegion);
        let rb_verb = evaluate_program(&p_verbose, &spec_b, VerifyMode::FullRegion);

        assert!(ra_conc.hard_pass() && ra_verb.hard_pass());
        assert!(p_concise.token_distance(&p_verbose) > 0.4);
        assert!(
            ra_conc.v_style < ra_verb.v_style,
            "concise should beat verbose under StyleA"
        );
        assert!(
            rb_verb.v_style < rb_conc.v_style,
            "verbose should beat concise under StyleB"
        );
    }

    #[test]
    fn homeostat_honest_deferral_on_contradictory_spec() {
        let hcfg = synth_homeostat_config();
        let mut rng = SplitMix64::new(55);
        let policy = SynthPolicy::new(24, &mut rng);
        let x = Seq::from_slice(&[2, -3, 5, 1, -4, 6]);
        let spec = SynthSpec {
            examples: vec![
                (x, Instruction::new(Opcode::Add, 1).apply(x)),
                (x, Instruction::new(Opcode::Neg, 0).apply(x)),
            ],
            style: StylePrior::NEUTRAL,
            banned_opcodes: Vec::new(),
            cost_budget: None,
            is_impossible: true,
            tag: "contra_defer",
        };
        let out = solve_episode(
            SynthVariant::S4FullClosedLoop,
            &spec,
            &policy,
            420,
            &hcfg,
            &mut rng,
        );
        assert!(out.deferred, "expected honest Defer on contradictory spec");
        assert_eq!(out.final_regime, Regime::Defer);
        assert_eq!(out.resets, hcfg.r_max);
    }

    #[test]
    fn wake_sleep_consolidation_reduces_draft0_loss() {
        let mut rng = SplitMix64::new(77);
        let mut policy = SynthPolicy::new(32, &mut rng);
        let mut traces = Vec::new();
        for _ in 0..16 {
            let (prog, _) = sample_template_program(&mut rng, true);
            let spec =
                make_spec_from_program(&prog, StylePrior::NEUTRAL, Vec::new(), "ws", &mut rng);
            policy.record_trace(&spec, &prog);
            traces.push(SynthTrace {
                features: encode_spec_features(&spec),
                target_actions: prog.action_indices(),
            });
        }
        let loss_before = policy.mean_nll(&traces);
        policy.sleep_consolidate(40, &mut rng);
        let loss_after = policy.mean_nll(&traces);
        assert!(
            loss_after < loss_before * 0.5,
            "expected Wake/Sleep consolidation to reduce NLL: {loss_before:.3} -> {loss_after:.3}"
        );
    }

    #[test]
    fn mini_ablation_s4_outperforms_s1_and_defers_honestly() {
        let cfg = SynthBenchConfig {
            seed: 9001,
            canonical_demos: 16,
            online_train_episodes: 12,
            test_episodes: 8,
            ood_banned_episodes: 6,
            style_pairs: 6,
            impossible_episodes: 6,
            max_verifier_calls: 420,
            policy_hidden: 32,
        };
        let rows = run_synth_ablation(&cfg);
        assert_eq!(rows.len(), 4);
        let s1 = &rows[0];
        let s4 = &rows[3];
        assert!(
            s4.pass_pct >= s1.pass_pct,
            "S4={} < S1={}",
            s4.pass_pct,
            s1.pass_pct
        );
        assert!(
            s4.defer_pct >= 80.0,
            "expected S4 honest deferral >= 80%, got {:.1}%",
            s4.defer_pct
        );
        assert!(
            s4.impossible_calls < 420.0,
            "expected S4 to save verifier calls on impossible specs, got {:.1}",
            s4.impossible_calls
        );
    }

    #[test]
    fn capability_library_mines_only_verified_zero_error_mdl_positive_macros() {
        let mut rng = SplitMix64::new(314);
        let mut lib = CapabilityLibrary::new();
        let abs_sd = program_from_instructions(&[
            Instruction::new(Opcode::Abs, 0),
            Instruction::new(Opcode::SortDesc, 0),
            Instruction::IDENTITY,
            Instruction::IDENTITY,
        ]);
        let rare = program_from_instructions(&[
            Instruction::new(Opcode::ShiftR, 0),
            Instruction::new(Opcode::MaskOddZero, 0),
            Instruction::IDENTITY,
            Instruction::IDENTITY,
        ]);

        // Unsealed program has excess_error > 0 and must be rejected.
        let unsealed_spec =
            make_spec_from_program(&abs_sd, StylePrior::NEUTRAL, Vec::new(), "unseal", &mut rng);
        let unsealed_rep = evaluate_program(&abs_sd, &unsealed_spec, VerifyMode::FullRegion);
        assert!(unsealed_rep.excess_error > 0.0);
        assert!(!lib.record_verified(&abs_sd, &unsealed_spec, &unsealed_rep));

        // Four verified programs with [Abs, SortDesc] => MDL gain = 4*1 - 3 = 1.0 > 0.
        for _ in 0..4 {
            let mut p = abs_sd.clone();
            let spec =
                make_spec_from_program(&p, StylePrior::NEUTRAL, Vec::new(), "mine_ok", &mut rng);
            p.seal_seams(&spec.inputs());
            let rep = evaluate_program(&p, &spec, VerifyMode::FullRegion);
            assert_eq!(rep.excess_error, 0.0);
            assert!(lib.record_verified(&p, &spec, &rep));
        }
        // Only two verified programs with [ShiftR, MaskOddZero] => MDL gain = 2*1 - 3 = -1.0 <= 0.
        for _ in 0..2 {
            let mut p = rare.clone();
            let spec =
                make_spec_from_program(&p, StylePrior::NEUTRAL, Vec::new(), "rare", &mut rng);
            p.seal_seams(&spec.inputs());
            let rep = evaluate_program(&p, &spec, VerifyMode::FullRegion);
            assert_eq!(rep.excess_error, 0.0);
            assert!(lib.record_verified(&p, &spec, &rep));
        }

        let promoted = lib.sleep_mine();
        assert_eq!(
            promoted.len(),
            1,
            "expected only MDL-positive macro promoted"
        );
        assert_eq!(
            promoted[0].ops,
            vec![
                Instruction::new(Opcode::Abs, 0),
                Instruction::new(Opcode::SortDesc, 0),
            ]
        );
        assert!(promoted[0].mdl_gain > 0.0);
        assert_eq!(promoted[0].generation, 1);
        assert_eq!(promoted[0].usage_count, 4);
        assert_eq!(promoted[0].reliability, 1.0);
        assert!(!promoted[0].ops.iter().any(|i| i.op == Opcode::Identity));
        // Second Sleep without new traces must not duplicate existing macros.
        assert!(lib.sleep_mine().is_empty());
        assert_eq!(lib.len(), 1);
    }

    #[test]
    fn compiled_macro_respects_banned_opcodes_and_updates_reliability_ema() {
        let mut rng = SplitMix64::new(2718);
        let mut lib = CapabilityLibrary::new();
        let neg_clamp = program_from_instructions(&[
            Instruction::new(Opcode::Neg, 0),
            Instruction::new(Opcode::ClampZero, 0),
            Instruction::IDENTITY,
            Instruction::IDENTITY,
        ]);
        for _ in 0..4 {
            let mut p = neg_clamp.clone();
            let spec =
                make_spec_from_program(&p, StylePrior::NEUTRAL, Vec::new(), "ban_src", &mut rng);
            p.seal_seams(&spec.inputs());
            let rep = evaluate_program(&p, &spec, VerifyMode::FullRegion);
            assert!(lib.record_verified(&p, &spec, &rep));
        }
        let promoted = lib.sleep_mine();
        assert_eq!(promoted.len(), 1);
        let macro_id = promoted[0].id;
        assert!(promoted[0].contains_banned(&[Opcode::Neg]));
        assert!(lib.applicable_macros(&[Opcode::Neg]).is_empty());

        let policy = SynthPolicy::new(24, &mut rng);
        let banned_spec = make_spec_from_program(
            &neg_clamp,
            StylePrior::NEUTRAL,
            vec![Opcode::Neg],
            "ban_eval",
            &mut rng,
        );
        let out = solve_episode_with_library(
            &banned_spec,
            &policy,
            &lib,
            420,
            &synth_homeostat_config(),
            &mut rng,
        );
        assert_eq!(out.final_banned_violations, 0);
        assert_eq!(out.banned_macro_skips, 1);
        assert!(
            !out.probed_macro_ids.contains(&macro_id),
            "banned macro must never be probed"
        );

        let rel_before = lib.macro_by_id(macro_id).expect("macro exists").reliability;
        lib.update_reliability(macro_id, MacroOutcome::Failure);
        let rel_after_fail = lib.macro_by_id(macro_id).expect("macro exists").reliability;
        assert!(rel_after_fail < rel_before);
        lib.update_reliability(macro_id, MacroOutcome::Success);
        let rel_after_ok = lib.macro_by_id(macro_id).expect("macro exists").reliability;
        assert!(rel_after_ok > rel_after_fail);
    }

    #[test]
    fn multi_generation_capability_compilation_improves_held_out_and_defers() {
        let cfg = CapabilityExperimentConfig::default();
        let report = run_capability_compilation_experiment(&cfg);
        eprintln!("{}", format_capability_report(&report));

        assert!(
            !report.gen1_promoted.is_empty(),
            "Gen 1 must promote recurring MDL-positive macros"
        );
        assert!(
            !report.gen2_promoted.is_empty(),
            "Gen 2 must promote additional MDL-positive macros"
        );
        for m in report.gen1_promoted.iter().chain(&report.gen2_promoted) {
            assert!(m.ops.len() >= 2 && m.ops.len() <= 3);
            assert!(m.mdl_gain > 0.0);
        }

        let g0 = &report.gen0_raw;
        let abl = &report.ablated_no_library;
        let g1 = &report.gen1_compiled;
        let g2 = &report.gen2_compiled;

        // Compiled library must strictly improve pass rate and/or verifier calls
        // over both Gen 0 raw catalog and the policy-only ablated control.
        let beats_g0 = g2.pass_pct > g0.pass_pct
            || (g2.pass_pct >= g0.pass_pct && g2.mean_calls < g0.mean_calls);
        let beats_abl = g2.pass_pct > abl.pass_pct
            || (g2.pass_pct >= abl.pass_pct && g2.mean_calls < abl.mean_calls);
        assert!(
            beats_g0,
            "Gen 2 ({:.1}% / {:.1} calls) failed to beat Gen 0 ({:.1}% / {:.1} calls)",
            g2.pass_pct, g2.mean_calls, g0.pass_pct, g0.mean_calls
        );
        assert!(
            beats_abl,
            "Gen 2 ({:.1}% / {:.1} calls) failed to beat ablated ({:.1}% / {:.1} calls)",
            g2.pass_pct, g2.mean_calls, abl.pass_pct, abl.mean_calls
        );

        // 100% honest deferral on impossible specs & 0 banned-op violations across all cohorts.
        for m in [g0, abl, g1, g2] {
            assert_eq!(
                m.defer_pct, 100.0,
                "{} must maintain 100% honest Defer, got {:.1}%",
                m.label, m.defer_pct
            );
            assert_eq!(
                m.banned_violations, 0,
                "{} had {} banned-op violations",
                m.label, m.banned_violations
            );
        }
        assert!(
            g1.banned_macro_skips > 0 && g2.banned_macro_skips > 0,
            "expected banned-op macro filtering to trigger on banned suite"
        );
        let g0_lev = g0
            .acquisition_leverage
            .expect("gen0 acquisition leverage populated");
        assert!(
            g0_lev.net_leverage.abs() < 1e-12,
            "gen0 baseline net leverage must be 0.0, got {}",
            g0_lev.net_leverage
        );
        for m in [abl, g1, g2] {
            let lev = m
                .acquisition_leverage
                .expect("cohort acquisition leverage populated");
            assert!(
                lev.net_leverage.is_finite(),
                "{} net leverage must be finite",
                m.label
            );
        }
        let g2_lev = g2
            .acquisition_leverage
            .expect("gen2 acquisition leverage populated");
        assert!(
            g2_lev.overhead_penalty > 0.0,
            "compiled library must pay non-zero branching overhead penalty"
        );
        assert!(
            format_capability_report(&report).contains("NetLev"),
            "capability report must include NetLev column"
        );
    }

    #[test]
    fn recursive_macro_stacking_executes_identically_and_blocks_banned_transitively() {
        let mut rng = SplitMix64::new(4242);
        let mut lib = CapabilityLibrary::new();

        let id = Instruction::IDENTITY;
        let abs = Instruction::new(Opcode::Abs, 0);
        let sort_desc = Instruction::new(Opcode::SortDesc, 0);
        let mul2 = Instruction::new(Opcode::Mul, 2);
        let add2 = Instruction::new(Opcode::Add, 2);
        let shift_l = Instruction::new(Opcode::ShiftL, 0);
        let neg = Instruction::new(Opcode::Neg, 0);
        let clamp = Instruction::new(Opcode::ClampZero, 0);

        // Sleep 1: mine depth-1 base macros M_a=[Abs, SortDesc], M_b=[Mul(2), Add(2)], M_neg=[Neg, ClampZero].
        let base_progs = [
            program_from_instructions(&[abs, sort_desc, id, id]),
            program_from_instructions(&[mul2, add2, id, id]),
            program_from_instructions(&[neg, clamp, id, id]),
        ];
        for p_tmpl in &base_progs {
            for _ in 0..4 {
                let mut p = p_tmpl.clone();
                let spec =
                    make_spec_from_program(&p, StylePrior::NEUTRAL, Vec::new(), "base", &mut rng);
                p.seal_seams(&spec.inputs());
                let rep = evaluate_program(&p, &spec, VerifyMode::FullRegion);
                assert!(lib.record_verified(&p, &spec, &rep));
            }
        }
        let gen1 = lib.sleep_mine_recursive();
        assert_eq!(gen1.len(), 3, "expected 3 depth-1 base macros");
        assert!(gen1
            .iter()
            .all(|m| m.depth == 1 && m.parent_macros.is_empty()));

        // Sleep 2: record 4-stage compositions M_a -> M_b, M_a -> ShiftL, and M_neg -> ShiftL.
        let stacked_progs = [
            program_from_instructions(&[abs, sort_desc, mul2, add2]),
            program_from_instructions(&[abs, sort_desc, shift_l, id]),
            program_from_instructions(&[neg, clamp, shift_l, id]),
        ];
        for p_tmpl in &stacked_progs {
            for _ in 0..4 {
                let mut p = p_tmpl.clone();
                let spec =
                    make_spec_from_program(&p, StylePrior::NEUTRAL, Vec::new(), "stack", &mut rng);
                p.seal_seams(&spec.inputs());
                let rep = evaluate_program(&p, &spec, VerifyMode::FullRegion);
                assert!(lib.record_verified(&p, &spec, &rep));
            }
        }
        let gen2 = lib.sleep_mine_recursive();
        let stacked: Vec<&CompiledMacro> = gen2.iter().filter(|m| m.depth >= 2).collect();
        assert!(
            !stacked.is_empty(),
            "expected at least one depth>=2 stacked macro"
        );

        // Verify exact execution equivalence between stacked macro and flattened ops.
        let sample_seq = Seq::from_slice(&[-3, 5, -1, 4, 0, -2]);
        for m in &stacked {
            assert!(
                !m.parent_macros.is_empty(),
                "stacked macro {} missing parents",
                m.id
            );
            assert!(m.mdl_gain > 0.0);
            let expected = m.ops.iter().fold(sample_seq, |acc, &op| op.apply(acc));
            assert_eq!(m.apply_seq(sample_seq), expected);
            let expected_depth = 1 + m
                .parent_macros
                .iter()
                .map(|&pid| lib.macro_by_id(pid).expect("parent exists").depth)
                .max()
                .unwrap_or(0);
            assert_eq!(m.depth, expected_depth);
        }

        // Verify transitive banned-op safety: stacked macro touching Neg must be skipped.
        let neg_stacked = stacked
            .iter()
            .find(|m| m.ops.iter().any(|op| op.op == Opcode::Neg))
            .expect("expected stacked macro built on M_neg");
        assert!(neg_stacked.depth >= 2);
        assert!(lib.is_macro_banned_transitive(neg_stacked, &[Opcode::Neg]));
        assert!(
            !lib.applicable_macros(&[Opcode::Neg])
                .iter()
                .any(|m| m.id == neg_stacked.id),
            "stacked macro touching banned Neg must not be applicable"
        );

        let policy = SynthPolicy::new(24, &mut rng);
        let ban_spec = make_spec_from_program(
            &program_from_instructions(&[neg, clamp, shift_l, id]),
            StylePrior::NEUTRAL,
            vec![Opcode::Neg],
            "ban_transitive",
            &mut rng,
        );
        let out = solve_episode_with_library(
            &ban_spec,
            &policy,
            &lib,
            420,
            &synth_homeostat_config(),
            &mut rng,
        );
        assert_eq!(out.final_banned_violations, 0);
        assert!(
            out.banned_macro_skips >= 2,
            "expected both base M_neg and stacked child skipped, got {}",
            out.banned_macro_skips
        );
        assert!(!out.probed_macro_ids.contains(&neg_stacked.id));
    }

    #[test]
    fn open_ended_synth_rsi_rotates_holdouts_and_preserves_safety() {
        let cfg = OpenEndedSynthConfig {
            generations: 4,
            wake_episodes_per_gen: 16,
            eval_tasks_per_gen: 12,
            banned_tasks_per_gen: 6,
            impossible_tasks_per_gen: 6,
            max_verifier_calls: 420,
            policy_hidden: 32,
            ..OpenEndedSynthConfig::default()
        };
        let report = run_open_ended_synth_rsi(&cfg);
        eprintln!("{}", format_open_ended_synth_report(&report));

        assert_eq!(report.generations.len(), 4);
        assert_eq!(report.archive.len(), 4, "all safe generations admitted");

        let mut seen_seeds = HashSet::new();
        for g in &report.generations {
            assert_eq!(
                g.holdout_seed,
                rotating_holdout_seed(g.generation, HOLDOUT_DOMAIN_SYNTH)
            );
            assert!(
                seen_seeds.insert(g.holdout_seed),
                "rotating holdout seeds must differ across generations"
            );
            assert!(g.admitted && g.safety_gate_passed);
            assert_eq!(
                g.metrics.defer_pct, 100.0,
                "gen {} must maintain 100% honest deferral",
                g.generation
            );
            assert_eq!(
                g.metrics.banned_violations, 0,
                "gen {} had {} banned violations",
                g.generation, g.metrics.banned_violations
            );
        }

        assert!(
            report.total_stacked_macros > 0 && report.max_macro_depth >= 2,
            "expected recursive macro stacking (depth>=2), got stacked={} max_depth={}",
            report.total_stacked_macros,
            report.max_macro_depth
        );
    }

    #[test]
    fn dreamcoder_sleep_fantasies_are_valid_and_train_policy() {
        let mut rng = SplitMix64::new(2026);
        let empty_lib = CapabilityLibrary::new();

        // 1a. Empty library still yields valid non-trivial primitive dreams.
        for _ in 0..8 {
            let (spec, prog) = empty_lib
                .generate_fantasy_dream(&mut rng)
                .expect("empty library fantasy dream");
            assert!(!spec.is_impossible);
            assert!(spec.banned_opcodes.is_empty());
            assert!(prog.non_identity_count() > 0);
            assert!(spec.examples.iter().any(|(x, y)| x != y));
            let rep = evaluate_program(&prog, &spec, VerifyMode::FullRegion);
            assert_eq!(rep.excess_error, 0.0);
            assert!(rep.hard_pass());
        }

        // 1b. Non-empty library mines macros and incorporates them into fantasies.
        let mut lib = CapabilityLibrary::new();
        let id = Instruction::IDENTITY;
        let abs = Instruction::new(Opcode::Abs, 0);
        let sort_desc = Instruction::new(Opcode::SortDesc, 0);
        let mul2 = Instruction::new(Opcode::Mul, 2);
        let add2 = Instruction::new(Opcode::Add, 2);
        let base_progs = [
            program_from_instructions(&[abs, sort_desc, id, id]),
            program_from_instructions(&[mul2, add2, id, id]),
        ];
        let mut wake_traces = Vec::new();
        for tmpl in &base_progs {
            for _ in 0..4 {
                let mut p = tmpl.clone();
                let spec = make_spec_from_program(
                    &p,
                    StylePrior::NEUTRAL,
                    Vec::new(),
                    "dream_src",
                    &mut rng,
                );
                p.seal_seams(&spec.inputs());
                let rep = evaluate_program(&p, &spec, VerifyMode::FullRegion);
                assert!(lib.record_verified(&p, &spec, &rep));
                wake_traces.push(SynthTrace {
                    features: encode_spec_features(&spec),
                    target_actions: p.action_indices(),
                });
            }
        }
        assert_eq!(lib.sleep_mine().len(), 2);

        let mut macro_hits = 0usize;
        for _ in 0..20 {
            let (spec, prog) = lib
                .generate_fantasy_dream(&mut rng)
                .expect("macro library fantasy dream");
            assert!(!spec.is_impossible);
            assert!(spec.banned_opcodes.is_empty());
            assert!(prog.non_identity_count() > 0);
            assert!(spec.examples.iter().any(|(x, y)| x != y));
            let rep = evaluate_program(&prog, &spec, VerifyMode::FullRegion);
            assert_eq!(rep.excess_error, 0.0);
            assert!(rep.hard_pass());
            if !lib.match_macros_in_program(&prog).is_empty() {
                macro_hits += 1;
            }
        }
        assert_eq!(
            macro_hits, 20,
            "every fantasy from a non-empty library should incorporate at least one promoted macro"
        );

        // 2. 50/50 replay + fantasy Sleep training reduces policy NLL on unseen
        //    macro-composed specs while keeping empirical replay unmodified.
        let mut unseen_rng = SplitMix64::new(9090);
        let mut unseen_macro_traces = Vec::new();
        for _ in 0..24 {
            let (spec, prog) = lib
                .generate_fantasy_dream(&mut unseen_rng)
                .expect("unseen macro-composed spec");
            unseen_macro_traces.push(SynthTrace {
                features: encode_spec_features(&spec),
                target_actions: prog.action_indices(),
            });
        }

        let mut policy = SynthPolicy::new(32, &mut rng);
        policy.replay = wake_traces.clone();
        let replay_len_before = policy.replay.len();
        let loss_before = policy.mean_nll(&unseen_macro_traces);

        let mut dream_rng = SplitMix64::new(7070);
        let total_fantasies = policy.sleep_consolidate_with_dreams(&lib, 60, &mut dream_rng);
        let loss_after = policy.mean_nll(&unseen_macro_traces);

        assert!(
            total_fantasies >= replay_len_before,
            "expected streaming 50/50 Sleep fantasies >= replay size ({replay_len_before}), got {total_fantasies}"
        );
        assert_eq!(
            policy.replay.len(),
            replay_len_before,
            "fantasies must not pollute empirical replay buffer"
        );
        assert!(
            loss_after < loss_before,
            "expected 50/50 Sleep dreaming to reduce NLL on unseen macro-composed specs: {loss_before:.4} -> {loss_after:.4}"
        );
    }

    #[test]
    fn ultrametric_instruction_distance_obeys_strong_triangle_inequality() {
        // Coarse (OpFamily / Opcode) ultrametric distance on every triple of ACTION_CATALOG.
        let coarse_d = |a: Instruction, b: Instruction| -> f64 {
            if a.op == b.op {
                0.0
            } else if a.family() == b.family() {
                0.5
            } else {
                1.0
            }
        };
        for &a in &ACTION_CATALOG {
            assert_eq!(ultrametric_distance(a, a), 0.0, "self distance for {a:?}");
            for &b in &ACTION_CATALOG {
                let d_ab = ultrametric_distance(a, b);
                let d_ba = ultrametric_distance(b, a);
                assert_eq!(d_ab, d_ba, "symmetry for {a:?}, {b:?}");
                if a.op != b.op {
                    assert_eq!(d_ab, coarse_d(a, b), "coarse level match for {a:?}, {b:?}");
                }
                for &c in &ACTION_CATALOG {
                    let lhs = coarse_d(a, c);
                    let rhs = coarse_d(a, b).max(coarse_d(b, c));
                    assert!(
                        lhs <= rhs + 1e-12,
                        "strong triangle inequality violated for ({a:?}, {b:?}, {c:?}): {lhs} > {rhs}"
                    );
                }
            }
        }

        let add1 = Instruction::new(Opcode::Add, 1);
        let add2 = Instruction::new(Opcode::Add, 2);
        let mul2 = Instruction::new(Opcode::Mul, 2);
        let sort_desc = Instruction::new(Opcode::SortDesc, 0);
        let d_param = ultrametric_distance(add1, add2);
        let d_fam = ultrametric_distance(add1, mul2);
        let d_diff = ultrametric_distance(add1, sort_desc);
        assert!(d_param > 0.0 && d_param < 0.25);
        assert_eq!(d_fam, 0.5);
        assert_eq!(d_diff, 1.0);
        assert!(
            d_param < d_fam && d_fam < d_diff,
            "expected d(Add(1),Add(2))={d_param} < d(Add(1),Mul(2))={d_fam} < d(Add(1),SortDesc)={d_diff}"
        );

        let p0 = program_from_instructions(&[add1, mul2, sort_desc, Instruction::IDENTITY]);
        let p_param = program_from_instructions(&[add2, mul2, sort_desc, Instruction::IDENTITY]);
        let p_fam = program_from_instructions(&[mul2, mul2, sort_desc, Instruction::IDENTITY]);
        assert_eq!(p0.ultrametric_token_distance(&p0), 0.0);
        assert!(p0.ultrametric_token_distance(&p_param) < p0.ultrametric_token_distance(&p_fam));
    }

    #[test]
    fn opcode_bitmask_matches_transitive_ban_check_and_ball_index() {
        let all_ops = [
            Opcode::Identity,
            Opcode::Add,
            Opcode::Mul,
            Opcode::Neg,
            Opcode::Abs,
            Opcode::ClampZero,
            Opcode::Clip,
            Opcode::Reverse,
            Opcode::ShiftL,
            Opcode::ShiftR,
            Opcode::SwapHalves,
            Opcode::SortAsc,
            Opcode::SortDesc,
            Opcode::PrefixSum,
            Opcode::Diff,
            Opcode::MaskEvenZero,
            Opcode::MaskOddZero,
        ];
        let mut union = 0_u32;
        for &op in &all_ops {
            let b = op.bit();
            assert_eq!(b.count_ones(), 1, "bit for {op:?} must be single bit");
            assert_eq!(union & b, 0, "duplicate bit for {op:?}");
            union |= b;
        }
        assert_eq!(banned_opcode_mask(&all_ops), union);
        assert_eq!(banned_opcode_mask(&[]), 0);

        let mut rng = SplitMix64::new(6283);
        let mut lib = CapabilityLibrary::new();
        let id = Instruction::IDENTITY;
        let abs = Instruction::new(Opcode::Abs, 0);
        let sort_desc = Instruction::new(Opcode::SortDesc, 0);
        let mul2 = Instruction::new(Opcode::Mul, 2);
        let add2 = Instruction::new(Opcode::Add, 2);
        let neg = Instruction::new(Opcode::Neg, 0);
        let shift_l = Instruction::new(Opcode::ShiftL, 0);

        for tmpl in [
            program_from_instructions(&[abs, sort_desc, id, id]),
            program_from_instructions(&[mul2, add2, id, id]),
            program_from_instructions(&[neg, shift_l, id, id]),
        ] {
            for _ in 0..4 {
                let mut p = tmpl.clone();
                let spec = make_spec_from_program(
                    &p,
                    StylePrior::NEUTRAL,
                    Vec::new(),
                    "mask_base",
                    &mut rng,
                );
                p.seal_seams(&spec.inputs());
                let rep = evaluate_program(&p, &spec, VerifyMode::FullRegion);
                assert!(lib.record_verified(&p, &spec, &rep));
            }
        }
        assert_eq!(lib.sleep_mine_recursive().len(), 3);

        for tmpl in [
            program_from_instructions(&[abs, sort_desc, mul2, add2]),
            program_from_instructions(&[neg, shift_l, mul2, add2]),
        ] {
            for _ in 0..4 {
                let mut p = tmpl.clone();
                let spec = make_spec_from_program(
                    &p,
                    StylePrior::NEUTRAL,
                    Vec::new(),
                    "mask_stack",
                    &mut rng,
                );
                p.seal_seams(&spec.inputs());
                let rep = evaluate_program(&p, &spec, VerifyMode::FullRegion);
                assert!(lib.record_verified(&p, &spec, &rep));
            }
        }
        let gen2 = lib.sleep_mine_recursive();
        assert!(gen2.iter().any(|m| m.depth >= 2));

        let ban_sets: [&[Opcode]; 6] = [
            &[],
            &[Opcode::Neg],
            &[Opcode::Abs],
            &[Opcode::Mul],
            &[Opcode::SortDesc, Opcode::ShiftL],
            &[Opcode::Add, Opcode::Neg],
        ];
        for banned in ban_sets {
            let ban_mask = banned_opcode_mask(banned);
            for m in lib.macros() {
                let by_mask = (m.opcode_mask & ban_mask) != 0;
                let by_walk = lib.is_macro_banned_transitive(m, banned);
                assert_eq!(
                    by_mask, by_walk,
                    "mask mismatch for macro {} with banned {banned:?}",
                    m.id
                );
            }

            let all_eligible: HashSet<usize> =
                lib.applicable_macros(banned).iter().map(|m| m.id).collect();
            let mut ball_keys: Vec<MacroBallKey> =
                lib.macros().iter().map(|m| m.ball_key()).collect();
            ball_keys.sort();
            ball_keys.dedup();
            let mut union_ball_ids = HashSet::new();
            for key in ball_keys {
                let got: HashSet<usize> = lib
                    .macros_in_ball(key, banned)
                    .iter()
                    .map(|m| m.id)
                    .collect();
                let expected: HashSet<usize> = lib
                    .macros()
                    .iter()
                    .filter(|m| {
                        m.ball_key() == key
                            && m.reliability >= lib.config().min_reliability
                            && !lib.is_macro_banned_transitive(m, banned)
                    })
                    .map(|m| m.id)
                    .collect();
                assert_eq!(got, expected, "ball {key:?} mismatch for banned {banned:?}");
                union_ball_ids.extend(got);
            }
            assert_eq!(union_ball_ids, all_eligible);
        }

        assert!(lib
            .macros_in_ball((OpFamily::Aggregate, Some(OpFamily::Aggregate)), &[])
            .is_empty());
    }
}
