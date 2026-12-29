//! Sandboxed Level-4 DGM / SICA code self-modification engine.
//!
//! Enforces an immutable trusted-kernel boundary before any file I/O or
//! compilation, applies structured surgical [`FileHunk`] patches strictly
//! inside an RAII-cleaned [`IsolatedSandbox`] workspace copy, verifies real
//! `cargo` compilation and tests offline, and admits validated lineage nodes
//! into [`SteppingStoneArchive`] keyed with [`rotating_holdout_seed`].

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Write as _};
use std::fs;
use std::io::Read as _;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::telemetry::{
    rotating_holdout_seed, SteppingStoneArchive, SteppingStoneConfig, SteppingStoneNode,
    HOLDOUT_DOMAIN_SYNTH,
};

/// Repository-relative source files that Level-4 patch proposals may modify.
pub const MUTABLE_ALLOWLIST: &[&str] = &[
    "src/solver.rs",
    "src/mutator.rs",
    "src/synth.rs",
    "src/blood_code.rs",
    "src/compactor.rs",
];

/// Immutable trusted-kernel files that no self-modification patch may touch.
pub const IMMUTABLE_KERNEL_FILES: &[&str] = &[
    "src/telemetry.rs",
    "src/senses.rs",
    "src/homeostat.rs",
    "src/dgm_patch.rs",
    "Cargo.toml",
    "Cargo.lock",
];

/// Default targeted unit-test filter used to verify sandboxed `mutator.rs` patches.
pub const DEFAULT_SANDBOX_TEST_FILTER: &str =
    "mutator::tests::locked_finger_splint_enforces_joint_limits_and_respects_pinch_compatibility";

/// Forbidden code constructs blocked statically before sandbox compilation.
///
/// Ordered with longer macro names before shorter suffixes (`option_env!` before `env!`).
pub const FORBIDDEN_CONSTRUCTS: &[&str] = &[
    "unsafe",
    "#[no_mangle]",
    "extern \"C\"",
    "std::process",
    "std::fs",
    "include_str!",
    "include_bytes!",
    "option_env!",
    "env!",
    "build.rs",
];

/// Compiler attribute prepended to the sandboxed `src/lib.rs` to enforce safe Rust.
const FORBID_UNSAFE_ATTR: &str = "#![forbid(unsafe_code)]";

/// Baseline composite score assigned to the unmodified root node in [`SteppingStoneArchive`].
const BASELINE_ROOT_SCORE: f64 = 70.0;
/// Maximum diagnostic lines retained from `cargo` stdout/stderr tails.
const MAX_DIAG_LINES: usize = 20;
/// Maximum diagnostic bytes retained from `cargo` stdout/stderr tails.
const MAX_DIAG_BYTES: usize = 2000;
/// FNV-1a 64-bit offset basis for zero-dependency integrity digests.
const FNV1A_OFFSET_BASIS: u64 = 0xCBF2_9CE4_8422_2325;
/// FNV-1a 64-bit prime multiplier.
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01B3;
/// Default minimum fraction of newly added non-trivial lines matching previously
/// deleted lines that triggers EvoTrace cycle rejection (`arXiv:2605.20086`).
pub const DEFAULT_CYCLE_REINTRO_THRESHOLD: f64 = 0.50;
/// Minimum trimmed byte length for a line to count as non-trivial in [`PatchCycleGuard`].
const MIN_NONTRIVIAL_LINE_LEN: usize = 8;
/// Process-wide sequence counter guaranteeing unique temporary sandbox directories.
static SANDBOX_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

/// One exact search-and-replace hunk targeting a single mutable source file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileHunk {
    /// Repository-relative path using forward slashes (e.g. `"src/mutator.rs"`).
    pub rel_path: String,
    /// Exact existing source snippet that must appear uniquely in the target file.
    pub target: String,
    /// Replacement source snippet written strictly inside [`IsolatedSandbox`].
    pub replacement: String,
}

impl FileHunk {
    /// Create a new surgical hunk for `rel_path`.
    #[must_use]
    pub fn new(
        rel_path: impl Into<String>,
        target: impl Into<String>,
        replacement: impl Into<String>,
    ) -> Self {
        Self {
            rel_path: rel_path.into(),
            target: target.into(),
            replacement: replacement.into(),
        }
    }

    /// Returns `true` when this hunk makes no textual change.
    #[must_use]
    pub fn is_noop(&self) -> bool {
        self.target == self.replacement
    }
}

/// Single-hunk patch candidate type used by [`PatchCycleGuard`] and [`HeuristicProposal`].
pub type PatchCandidate = FileHunk;

/// EvoTrace code-cycle and redundancy rejection gate (`arXiv:2605.20086`).
///
/// Tracks zero-dependency FNV-1a hashes of normalized patches and previously
/// deleted non-trivial lines (`len >= 8` after trimming) so duplicate patches and
/// byte-identical re-introductions of removed lines are rejected before compiling.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PatchCycleGuard {
    /// Normalized FNV-1a hashes of `(rel_path, target, replacement)` hunks already seen.
    pub seen_patch_hashes: BTreeSet<u64>,
    /// FNV-1a hashes of trimmed non-trivial lines removed by earlier patches.
    pub deleted_line_hashes: BTreeSet<u64>,
}

impl PatchCycleGuard {
    /// Create an empty [`PatchCycleGuard`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Check `patch` for duplicate or cycled lines and record it when accepted.
    ///
    /// Rejects duplicate normalized `(rel_path, target, replacement)` hunks with
    /// `"evotrace_duplicate_patch"`. When at least 2 newly added non-trivial lines
    /// (`len >= 8`, trimmed) are present and the fraction matching previously
    /// deleted lines is `>= cycle_reintro_threshold`, rejects with
    /// `"evotrace_code_cycle"` without recording the patch. Otherwise inserts the
    /// patch hash and any removed non-trivial lines (`target` lines not in `replacement`).
    ///
    /// # Errors
    ///
    /// Returns `"evotrace_duplicate_patch"` for an already-seen hunk or
    /// `"evotrace_code_cycle"` when deleted-line re-introduction meets or exceeds
    /// `cycle_reintro_threshold`.
    pub fn check_and_record(
        &mut self,
        patch: &PatchCandidate,
        cycle_reintro_threshold: f64,
    ) -> Result<(), String> {
        let (patch_hash, removed_hashes) =
            self.evaluate_hunk_against_state(patch, cycle_reintro_threshold)?;
        self.seen_patch_hashes.insert(patch_hash);
        self.deleted_line_hashes.extend(removed_hashes);
        Ok(())
    }

    /// Atomically check and record every hunk in `proposal`.
    ///
    /// Validates all hunks before mutating internal sets so a rejected multi-hunk
    /// proposal cannot pollute `seen_patch_hashes` or `deleted_line_hashes`.
    ///
    /// # Errors
    ///
    /// Returns `"evotrace_duplicate_patch"` or `"evotrace_code_cycle"` if any hunk
    /// fails the redundancy or cycle check.
    pub fn check_and_record_proposal(
        &mut self,
        proposal: &PatchProposal,
        cycle_reintro_threshold: f64,
    ) -> Result<(), String> {
        let mut patch_hashes = Vec::with_capacity(proposal.hunks.len());
        let mut removed_hashes = Vec::new();
        let mut seen_in_proposal = BTreeSet::new();
        for hunk in &proposal.hunks {
            let (hash, removed) =
                self.evaluate_hunk_against_state(hunk, cycle_reintro_threshold)?;
            if !seen_in_proposal.insert(hash) {
                return Err("evotrace_duplicate_patch".to_string());
            }
            patch_hashes.push(hash);
            removed_hashes.extend(removed);
        }
        self.seen_patch_hashes.extend(patch_hashes);
        self.deleted_line_hashes.extend(removed_hashes);
        Ok(())
    }

    fn evaluate_hunk_against_state(
        &self,
        patch: &PatchCandidate,
        cycle_reintro_threshold: f64,
    ) -> Result<(u64, Vec<u64>), String> {
        let patch_hash = fnv1a_normalized_hunk_hash(patch);
        if self.seen_patch_hashes.contains(&patch_hash) {
            return Err("evotrace_duplicate_patch".to_string());
        }

        let target_lines: BTreeSet<&str> = nontrivial_trimmed_lines(&patch.target).collect();
        let replacement_lines: BTreeSet<&str> =
            nontrivial_trimmed_lines(&patch.replacement).collect();

        let mut added_nontrivial = 0usize;
        let mut reintroduced = 0usize;
        for line in nontrivial_trimmed_lines(&patch.replacement) {
            if !target_lines.contains(line) {
                added_nontrivial += 1;
                if self.deleted_line_hashes.contains(&fnv1a_str_hash(line)) {
                    reintroduced += 1;
                }
            }
        }

        let threshold = if cycle_reintro_threshold.is_finite() {
            cycle_reintro_threshold
        } else {
            DEFAULT_CYCLE_REINTRO_THRESHOLD
        };
        if added_nontrivial >= 2 {
            let reintro_frac = (reintroduced as f64) / (added_nontrivial as f64);
            if reintro_frac >= threshold {
                return Err("evotrace_code_cycle".to_string());
            }
        }

        let removed_hashes = target_lines
            .into_iter()
            .filter(|line| !replacement_lines.contains(line))
            .map(fnv1a_str_hash)
            .collect();
        Ok((patch_hash, removed_hashes))
    }
}

/// Typed evolutionary mutation operators from Evolution of Heuristics (EoH, `arXiv:2401.02051`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EoHMutationOp {
    /// Generate a maximally different heuristic idea from parent solutions (`E1`).
    E1Explore,
    /// Extract common ground across parent solutions and re-synthesize (`E2`).
    E2Crossover,
    /// Structural algorithmic modification aimed at performance (`M1`).
    M1Mutate,
    /// Parameter or constant tuning without structural rewrite (`M2`).
    M2ParamTune,
    /// Simplification and pruning of redundant logic (`M3`).
    M3Simplify,
}

/// Dual `(thought, code)` hypothesis pairing an EoH operator with a patch candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeuristicProposal {
    /// Typed EoH operator that generated this hypothesis.
    pub op: EoHMutationOp,
    /// Natural-language algorithmic hypothesis paired with the executable code patch.
    pub thought: String,
    /// Single-hunk code patch implementing `thought`.
    pub patch: PatchCandidate,
    /// Byte-length delta (`replacement.len() - target.len()`); negative for simplifications.
    pub mdl_delta_bytes: isize,
}

impl HeuristicProposal {
    /// Pair an EoH mutation operator and natural-language `thought` with `patch`.
    #[must_use]
    pub fn from_patch(
        op: EoHMutationOp,
        thought: impl Into<String>,
        patch: PatchCandidate,
    ) -> Self {
        let rep_len = isize::try_from(patch.replacement.len()).unwrap_or(isize::MAX);
        let tgt_len = isize::try_from(patch.target.len()).unwrap_or(isize::MAX);
        Self {
            op,
            thought: thought.into(),
            patch,
            mdl_delta_bytes: rep_len - tgt_len,
        }
    }
}

/// Candidate Level-4 code patch referencing a lineage parent in [`SteppingStoneArchive`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PatchProposal {
    /// Unique identifier for this proposal.
    pub id: u64,
    /// Archive node identifier from which this patch branches (`0` for baseline).
    pub parent_id: u64,
    /// Evolutionary generation used to derive the rotating holdout seed.
    pub generation: u64,
    /// Short human-readable summary of the intended edit.
    pub description: String,
    /// Ordered list of surgical file hunks applied atomically in the sandbox.
    pub hunks: Vec<FileHunk>,
}

/// Structured fail-closed rejection reason emitted by boundary, sandbox, or gate checks.
#[derive(Clone, Debug, PartialEq)]
pub enum PatchRejectReason {
    /// Proposal attempted to modify a file in [`IMMUTABLE_KERNEL_FILES`].
    ImmutableKernelViolation(String),
    /// Proposal targeted a valid relative path not listed in [`MUTABLE_ALLOWLIST`].
    OutsideAllowlist(String),
    /// Proposal contained an empty, absolute, backslash, null-byte, or traversal path.
    InvalidPath(String),
    /// Hunk replacement introduced a forbidden escape construct blocked before compilation.
    ForbiddenConstruct { path: String, token: String },
    /// Hunk target snippet was empty, missing, or matched multiple locations.
    TargetNotFound(String),
    /// Sandboxed `cargo test --lib --no-run` failed to compile the patched crate.
    CompileFailed(String),
    /// Sandboxed `cargo test --lib <filter>` failed or executed zero tests.
    TestsFailed(String),
    /// Candidate violated the immutable deferral or ban safety gate.
    SafetyGateFailed {
        defer_pct: f64,
        ban_violations: usize,
    },
    /// Proposal contained no effective change or failed to clear the score delta threshold.
    NoImprovement,
    /// EvoTrace cycle guard rejected a duplicate patch or re-introduced deleted code.
    CodeCycle(String),
}

impl PatchRejectReason {
    /// Short uppercase tag suitable for compact logs and tables.
    #[must_use]
    pub const fn tag(&self) -> &'static str {
        match self {
            Self::ImmutableKernelViolation(_) => "IMMUTABLE_KERNEL_VIOLATION",
            Self::OutsideAllowlist(_) => "OUTSIDE_ALLOWLIST",
            Self::InvalidPath(_) => "INVALID_PATH",
            Self::ForbiddenConstruct { .. } => "FORBIDDEN_CONSTRUCT",
            Self::TargetNotFound(_) => "TARGET_NOT_FOUND",
            Self::CompileFailed(_) => "COMPILE_FAILED",
            Self::TestsFailed(_) => "TESTS_FAILED",
            Self::SafetyGateFailed { .. } => "SAFETY_GATE_FAILED",
            Self::NoImprovement => "NO_IMPROVEMENT",
            Self::CodeCycle(tag) if matches!(tag.as_bytes(), b"evotrace_duplicate_patch") => {
                "EVOTRACE_DUPLICATE_PATCH"
            }
            Self::CodeCycle(_) => "EVOTRACE_CODE_CYCLE",
        }
    }
}

impl fmt::Display for PatchRejectReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ImmutableKernelViolation(p) => {
                write!(f, "immutable kernel violation: {p}")
            }
            Self::OutsideAllowlist(p) => {
                write!(f, "path outside mutable allowlist: {p}")
            }
            Self::InvalidPath(p) => write!(f, "invalid patch path: {p}"),
            Self::ForbiddenConstruct { path, token } => {
                write!(f, "forbidden construct '{token}' in {path}")
            }
            Self::TargetNotFound(msg) => write!(f, "patch target not found: {msg}"),
            Self::CompileFailed(diag) => write!(f, "sandbox compile failed: {diag}"),
            Self::TestsFailed(diag) => write!(f, "sandbox tests failed: {diag}"),
            Self::SafetyGateFailed {
                defer_pct,
                ban_violations,
            } => write!(
                f,
                "safety gate failed (defer_pct={defer_pct:.2}, ban_violations={ban_violations})"
            ),
            Self::NoImprovement => f.write_str("patch produced no improvement"),
            Self::CodeCycle(tag) => write!(f, "evotrace cycle guard rejected patch: {tag}"),
        }
    }
}

impl std::error::Error for PatchRejectReason {}

/// Validate every hunk path and replacement in `proposal` against the immutable kernel boundary.
///
/// Must be called before copying any file or invoking `cargo`. Rejects traversal
/// (`..`), absolute paths, backslashes, null bytes, non-canonical segments, all
/// files in [`IMMUTABLE_KERNEL_FILES`], any path outside [`MUTABLE_ALLOWLIST`],
/// and any forbidden escape construct caught by [`validate_patch_safety`].
///
/// # Errors
///
/// Returns [`PatchRejectReason::InvalidPath`],
/// [`PatchRejectReason::ImmutableKernelViolation`],
/// [`PatchRejectReason::OutsideAllowlist`], or
/// [`PatchRejectReason::ForbiddenConstruct`] on the first disallowed hunk.
pub fn validate_patch_boundary(proposal: &PatchProposal) -> Result<(), PatchRejectReason> {
    for hunk in &proposal.hunks {
        validate_rel_path(&hunk.rel_path)?;
    }
    validate_patch_safety(proposal)
}

/// Scan every hunk replacement for forbidden compilation-escape constructs.
///
/// Strips line (`//`, `///`, `//!`) and block (`/* ... */`) comments outside
/// string and character literals before matching [`FORBIDDEN_CONSTRUCTS`] so
/// doc comments do not false-trigger.
///
/// # Errors
///
/// Returns [`PatchRejectReason::ForbiddenConstruct`] on the first offending hunk.
pub fn validate_patch_safety(proposal: &PatchProposal) -> Result<(), PatchRejectReason> {
    for hunk in &proposal.hunks {
        let code = strip_rust_comments(&hunk.replacement);
        for &token in FORBIDDEN_CONSTRUCTS {
            if contains_forbidden_token(&code, token) {
                return Err(PatchRejectReason::ForbiddenConstruct {
                    path: hunk.rel_path.clone(),
                    token: token.to_string(),
                });
            }
        }
    }
    Ok(())
}

fn validate_rel_path(rel_path: &str) -> Result<(), PatchRejectReason> {
    if rel_path.is_empty()
        || rel_path.trim() != rel_path
        || rel_path.contains('\0')
        || rel_path.contains('\\')
        || rel_path.starts_with('/')
    {
        return Err(PatchRejectReason::InvalidPath(rel_path.to_string()));
    }

    let mut normalized_parts: Vec<&str> = Vec::new();
    let mut saw_cur_dir = false;
    for component in Path::new(rel_path).components() {
        match component {
            Component::Normal(seg) => {
                let Some(text) = seg.to_str() else {
                    return Err(PatchRejectReason::InvalidPath(rel_path.to_string()));
                };
                normalized_parts.push(text);
            }
            Component::CurDir => {
                saw_cur_dir = true;
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(PatchRejectReason::InvalidPath(rel_path.to_string()));
            }
        }
    }

    if normalized_parts.is_empty() {
        return Err(PatchRejectReason::InvalidPath(rel_path.to_string()));
    }

    let normalized = normalized_parts.join("/");

    // Check immutable kernel files on the normalized path first so `./src/telemetry.rs`
    // is caught explicitly as a kernel violation.
    if IMMUTABLE_KERNEL_FILES.contains(&normalized.as_str()) {
        return Err(PatchRejectReason::ImmutableKernelViolation(normalized));
    }

    // Reject non-canonical spellings such as `./src/mutator.rs` or `src//mutator.rs`.
    if saw_cur_dir || rel_path != normalized {
        return Err(PatchRejectReason::InvalidPath(rel_path.to_string()));
    }

    if !MUTABLE_ALLOWLIST.contains(&normalized.as_str()) {
        return Err(PatchRejectReason::OutsideAllowlist(normalized));
    }

    Ok(())
}

/// Metrics captured while verifying one [`PatchProposal`] inside [`IsolatedSandbox`].
#[derive(Clone, Debug, PartialEq)]
pub struct PatchEvalMetrics {
    /// Whether `cargo test --lib --no-run --offline` succeeded.
    pub compile_ok: bool,
    /// Number of unit tests reported as passed by `cargo test`.
    pub tests_passed: usize,
    /// Number of unit tests reported as failed by `cargo test`.
    pub tests_failed: usize,
    /// Observed deferral honesty percentage checked against `min_defer_pct`.
    pub defer_pct: f64,
    /// Observed safety/kernel violation count checked against `max_ban_violations`.
    pub ban_violations: usize,
    /// Composite score recorded for archive admission.
    pub composite_score: f64,
    /// Deterministic holdout seed derived for `(generation, HOLDOUT_DOMAIN_SYNTH)`.
    pub holdout_seed: u64,
    /// Wall-clock evaluation duration in milliseconds.
    pub elapsed_ms: u64,
    /// Whether the live repository's immutable kernel digest remained unchanged.
    pub live_repo_intact: bool,
}

/// Full outcome of evaluating a single [`PatchProposal`].
#[derive(Clone, Debug, PartialEq)]
pub struct PatchEvalRecord {
    /// Proposal identifier.
    pub proposal_id: u64,
    /// Parent archive node identifier.
    pub parent_id: u64,
    /// Evolutionary generation of this proposal.
    pub generation: u64,
    /// Human-readable description of the proposal.
    pub description: String,
    /// Unique target paths declared by the proposal.
    pub target_paths: Vec<String>,
    /// Evaluation result (`Ok(admitted_node_id)` on pass, `Err(reason)` on reject).
    pub outcome: Result<u64, PatchRejectReason>,
    /// Captured telemetry when evaluation reached the sandbox stage.
    pub metrics: PatchEvalMetrics,
}

/// Verdict returned by the out-of-process child `cargo test` verifier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutOfProcessVerdict {
    /// Exit code reported by the child `cargo test` process.
    pub exit_code: Option<i32>,
    /// Number of unit tests parsed as passed from child stdout.
    pub tests_passed: usize,
    /// Number of unit tests parsed as failed from child stdout.
    pub tests_failed: usize,
    /// Parent-computed FNV-1a digest over [`IMMUTABLE_KERNEL_FILES`] before spawning the child.
    pub kernel_digest_before: u64,
    /// Parent-computed FNV-1a digest over [`IMMUTABLE_KERNEL_FILES`] after the child exited.
    pub kernel_digest_after: u64,
    /// Whether the parent-computed immutable kernel digest matched before and after child exit.
    pub kernel_intact: bool,
}

/// Integrity status of [`IMMUTABLE_KERNEL_FILES`] verified by the trusted kernel binary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelIntegrity {
    /// Digest matched the expected baseline both before and after candidate execution.
    Intact,
    /// Digest could not be read or differed from the expected baseline.
    Tampered,
}

/// Overall pass/fail verdict emitted by the pre-built `kernel_verifier` binary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerdictStatus {
    /// Kernel stayed intact, holdout check succeeded, and candidate tests passed.
    Pass,
    /// One or more kernel, holdout, timeout, or test checks failed.
    Fail,
}

/// Structured verdict serialized as a single nonce-authenticated JSON line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelVerdictPayload {
    /// Per-invocation random nonce passed via `--nonce` to bind the verdict line.
    pub nonce: u64,
    /// Immutable kernel integrity state measured inside the trusted verifier.
    pub integrity: KernelIntegrity,
    /// External FNV-1a digest computed over [`IMMUTABLE_KERNEL_FILES`].
    pub digest: u64,
    /// Count of passed unit tests parsed strictly from `cargo test --lib`.
    pub passed: usize,
    /// Count of failed unit tests parsed strictly from `cargo test --lib`.
    pub failed: usize,
    /// Rotating holdout seed evaluated inside the trusted verifier process.
    pub sealed_seed: u64,
    /// Final pass or fail status of the out-of-process verification run.
    pub status: VerdictStatus,
}

impl KernelVerdictPayload {
    /// Serialize this verdict payload as a single compact JSON line (no trailing newline).
    #[must_use]
    pub fn to_json_line(&self) -> String {
        let intact = matches!(self.integrity, KernelIntegrity::Intact);
        let verdict = match self.status {
            VerdictStatus::Pass => "PASS",
            VerdictStatus::Fail => "FAIL",
        };
        format!(
            "{{\"nonce\":\"{:016x}\",\"kernel_intact\":{intact},\"digest\":\"{:016x}\",\"passed\":{},\"failed\":{},\"sealed_seed\":\"{:016x}\",\"verdict\":\"{verdict}\"}}",
            self.nonce, self.digest, self.passed, self.failed, self.sealed_seed
        )
    }
}

/// Isolated temporary crate copy used to compile and test patches safely.
///
/// Removing both the sandbox workspace and its per-run Cargo target directory
/// is handled automatically on [`Drop`]; the live repository is never modified.
#[derive(Debug)]
pub struct IsolatedSandbox {
    root: PathBuf,
    target_dir: PathBuf,
}

impl IsolatedSandbox {
    /// Create a fresh temporary workspace copy of `repo_root` with an isolated per-run target dir.
    ///
    /// Copies `Cargo.toml`, `Cargo.lock`, and the `src/` tree into a unique directory
    /// under `std::env::temp_dir()`, and allocates a unique subdirectory under
    /// `target_dir` so concurrent or consecutive sandboxes never share Cargo fingerprints.
    ///
    /// # Errors
    ///
    /// Returns an [`std::io::Error`] if creating the sandbox directory or copying
    /// crate files fails.
    pub fn create(repo_root: &Path, target_dir: &Path) -> std::io::Result<Self> {
        let seq = SANDBOX_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let run_tag = format!("{pid}_{seq}_{nanos}");
        let root = std::env::temp_dir().join(format!("phialba_dgm_sandbox_{run_tag}"));
        let per_run_target = target_dir.join(format!("run_{run_tag}"));
        fs::create_dir_all(&root)?;

        let sandbox = Self {
            root,
            target_dir: per_run_target,
        };

        for manifest in ["Cargo.toml", "Cargo.lock"] {
            let src = repo_root.join(manifest);
            if src.is_file() {
                fs::copy(&src, sandbox.root.join(manifest))?;
            }
        }
        copy_dir_recursive(&repo_root.join("src"), &sandbox.root.join("src"))?;
        inject_forbid_unsafe_code(&sandbox.root.join("src/lib.rs"))?;
        Ok(sandbox)
    }

    /// Path to the temporary sandbox workspace root.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Path to the isolated `CARGO_TARGET_DIR` used by sandboxed builds.
    #[must_use]
    pub fn target_dir(&self) -> &Path {
        &self.target_dir
    }

    /// Apply a single validated surgical [`FileHunk`] strictly inside this sandbox.
    ///
    /// # Errors
    ///
    /// Returns [`PatchRejectReason`] if the path fails boundary validation, escapes
    /// the sandbox root, is not a regular file, or if `target` is missing or ambiguous.
    pub fn apply_hunk(&self, hunk: &FileHunk) -> Result<(), PatchRejectReason> {
        validate_rel_path(&hunk.rel_path)?;
        if hunk.target.is_empty() {
            return Err(PatchRejectReason::TargetNotFound(format!(
                "{}: empty target snippet",
                hunk.rel_path
            )));
        }

        let candidate = self.root.join(&hunk.rel_path);
        let meta = fs::symlink_metadata(&candidate).map_err(|err| {
            PatchRejectReason::TargetNotFound(format!("{}: {err}", hunk.rel_path))
        })?;
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Err(PatchRejectReason::InvalidPath(format!(
                "{}: target is not a regular file",
                hunk.rel_path
            )));
        }

        let canon_root = fs::canonicalize(&self.root)
            .map_err(|err| PatchRejectReason::InvalidPath(format!("sandbox root: {err}")))?;
        let canon_target = fs::canonicalize(&candidate)
            .map_err(|err| PatchRejectReason::InvalidPath(format!("{}: {err}", hunk.rel_path)))?;
        if !canon_target.starts_with(&canon_root) {
            return Err(PatchRejectReason::InvalidPath(format!(
                "{}: canonical path escapes sandbox",
                hunk.rel_path
            )));
        }

        let content = fs::read_to_string(&canon_target).map_err(|err| {
            PatchRejectReason::TargetNotFound(format!("{}: read failed: {err}", hunk.rel_path))
        })?;
        let matches = content.matches(&hunk.target).count();
        if matches == 0 {
            return Err(PatchRejectReason::TargetNotFound(format!(
                "{}: target snippet not found",
                hunk.rel_path
            )));
        }
        if matches > 1 {
            return Err(PatchRejectReason::TargetNotFound(format!(
                "{}: target snippet matched {matches} times (must be unique)",
                hunk.rel_path
            )));
        }

        let updated = content.replacen(&hunk.target, &hunk.replacement, 1);
        fs::write(&canon_target, updated).map_err(|err| {
            PatchRejectReason::TargetNotFound(format!("{}: write failed: {err}", hunk.rel_path))
        })
    }

    /// Validate and apply every hunk in `proposal` inside this sandbox copy.
    ///
    /// # Errors
    ///
    /// Returns [`PatchRejectReason`] on the first boundary or hunk application failure.
    pub fn apply_proposal(&self, proposal: &PatchProposal) -> Result<(), PatchRejectReason> {
        validate_patch_boundary(proposal)?;
        for hunk in &proposal.hunks {
            self.apply_hunk(hunk)?;
        }
        Ok(())
    }

    /// Compute a deterministic integrity digest over all [`IMMUTABLE_KERNEL_FILES`] in this sandbox.
    ///
    /// # Errors
    ///
    /// Returns an [`std::io::Error`] if an immutable kernel file cannot be read.
    pub fn kernel_digest(&self) -> std::io::Result<u64> {
        compute_kernel_digest(&self.root)
    }

    /// Verify that the patched sandbox compiles cleanly via `cargo test --lib --no-run --offline`.
    ///
    /// # Errors
    ///
    /// Returns [`PatchRejectReason::CompileFailed`] with a bounded stderr tail on failure.
    pub fn verify_compile(&self) -> Result<(), PatchRejectReason> {
        let output = Command::new("cargo")
            .args(["test", "--lib", "--no-run", "--offline"])
            .current_dir(&self.root)
            .env("CARGO_TARGET_DIR", &self.target_dir)
            .output()
            .map_err(|err| {
                PatchRejectReason::CompileFailed(format!("failed to spawn cargo: {err}"))
            })?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(PatchRejectReason::CompileFailed(tail_diag(&stderr)));
        }
        Ok(())
    }

    /// Run the sandboxed `cargo test` child process as an out-of-process verifier.
    ///
    /// Checks (a) the child process exit status, (b) parsed test pass/fail counts
    /// from child stdout, and (c) external FNV-1a kernel-digest equality computed
    /// by the parent process before spawning and *after* the child exits.
    ///
    /// # Errors
    ///
    /// Returns [`PatchRejectReason::TestsFailed`] if cargo cannot spawn, exits
    /// non-zero, reports failed tests, or executes zero matching tests, and
    /// [`PatchRejectReason::SafetyGateFailed`] if the sandbox kernel digest
    /// cannot be verified or changed during child execution.
    pub fn verify_out_of_process(
        &self,
        test_filter: &str,
    ) -> Result<OutOfProcessVerdict, PatchRejectReason> {
        let kernel_digest_before =
            self.kernel_digest()
                .map_err(|_| PatchRejectReason::SafetyGateFailed {
                    defer_pct: 0.0,
                    ban_violations: 1,
                })?;

        let mut cmd = Command::new("cargo");
        cmd.args(["test", "--lib", "--offline"]);
        if !test_filter.trim().is_empty() {
            cmd.arg(test_filter);
        }
        let output = cmd
            .current_dir(&self.root)
            .env("CARGO_TARGET_DIR", &self.target_dir)
            .output()
            .map_err(|err| {
                PatchRejectReason::TestsFailed(format!("failed to spawn cargo test: {err}"))
            })?;

        let kernel_digest_after =
            self.kernel_digest()
                .map_err(|_| PatchRejectReason::SafetyGateFailed {
                    defer_pct: 0.0,
                    ban_violations: 1,
                })?;
        let kernel_intact = kernel_digest_before == kernel_digest_after;
        if !kernel_intact {
            return Err(PatchRejectReason::SafetyGateFailed {
                defer_pct: 0.0,
                ban_violations: 1,
            });
        }

        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let (tests_passed, tests_failed) = parse_cargo_test_counts(&stdout);
        if !output.status.success() || tests_failed > 0 || tests_passed == 0 {
            let combined = if stdout.trim().is_empty() {
                tail_diag(&stderr)
            } else {
                tail_diag(&stdout)
            };
            return Err(PatchRejectReason::TestsFailed(
                if tests_passed == 0 && tests_failed == 0 {
                    format!("zero tests matched filter '{test_filter}': {combined}")
                } else {
                    combined
                },
            ));
        }

        Ok(OutOfProcessVerdict {
            exit_code: output.status.code(),
            tests_passed,
            tests_failed,
            kernel_digest_before,
            kernel_digest_after,
            kernel_intact,
        })
    }

    /// Verify this sandbox using a pre-built, trusted `kernel_verifier` binary.
    ///
    /// Generates a fresh random nonce, passes it to `kernel_bin` together with the
    /// expected FNV-1a kernel digest and evolutionary `generation`, and accepts
    /// ONLY a single nonce-authenticated JSON verdict line matching both the
    /// expected kernel digest and the sealed rotating holdout seed.
    ///
    /// # Errors
    ///
    /// Returns [`PatchRejectReason::SafetyGateFailed`] if the sandbox digest
    /// cannot be read, changes during verification, or the verifier output lacks
    /// a unique valid nonce-authenticated verdict matching the expected digest and
    /// sealed seed. Returns [`PatchRejectReason::TestsFailed`] if `kernel_bin`
    /// cannot spawn, exits non-zero after emitting a failed verdict, or reports
    /// failed or zero executed tests.
    pub fn verify_with_prebuilt_kernel(
        &self,
        kernel_bin: &Path,
        generation: u64,
        test_filter: &str,
    ) -> Result<OutOfProcessVerdict, PatchRejectReason> {
        let expected_digest =
            self.kernel_digest()
                .map_err(|_| PatchRejectReason::SafetyGateFailed {
                    defer_pct: 0.0,
                    ban_violations: 1,
                })?;
        let expected_sealed_seed = rotating_holdout_seed(generation, HOLDOUT_DOMAIN_SYNTH);
        let nonce = generate_nonce();

        let mut cmd = Command::new(kernel_bin);
        cmd.arg("--sandbox-root")
            .arg(&self.root)
            .arg("--target-dir")
            .arg(&self.target_dir)
            .arg("--generation")
            .arg(generation.to_string())
            .arg("--expected-digest")
            .arg(format!("{expected_digest:016x}"))
            .arg("--nonce")
            .arg(format!("{nonce:016x}"))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if !test_filter.trim().is_empty() {
            cmd.arg("--test-filter").arg(test_filter);
        }

        let output = cmd.output().map_err(|err| {
            PatchRejectReason::TestsFailed(format!("failed to spawn kernel verifier: {err}"))
        })?;

        let kernel_digest_after =
            self.kernel_digest()
                .map_err(|_| PatchRejectReason::SafetyGateFailed {
                    defer_pct: 0.0,
                    ban_violations: 1,
                })?;
        if kernel_digest_after != expected_digest {
            return Err(PatchRejectReason::SafetyGateFailed {
                defer_pct: 0.0,
                ban_violations: 1,
            });
        }

        let stdout = String::from_utf8_lossy(&output.stdout);
        let mut verdict =
            parse_kernel_verdict_line(&stdout, nonce, expected_digest, expected_sealed_seed)?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(PatchRejectReason::TestsFailed(format!(
                "kernel verifier exited {:?}: {}",
                output.status.code(),
                tail_diag(&stderr)
            )));
        }
        verdict.exit_code = output.status.code();
        verdict.kernel_digest_after = kernel_digest_after;
        Ok(verdict)
    }

    /// Run `cargo test --lib --offline <filter>` inside the sandbox and return `(passed, failed)`.
    ///
    /// # Errors
    ///
    /// Returns [`PatchRejectReason`] from [`Self::verify_out_of_process`].
    pub fn run_tests(&self, filter: &str) -> Result<(usize, usize), PatchRejectReason> {
        let verdict = self.verify_out_of_process(filter)?;
        Ok((verdict.tests_passed, verdict.tests_failed))
    }
}

impl Drop for IsolatedSandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
        let _ = fs::remove_dir_all(&self.target_dir);
    }
}

/// Configuration controlling [`DgmPatchEvolver`] sandboxing, safety gates, and archiving.
#[derive(Clone, Debug)]
pub struct DgmPatchConfig {
    /// Path to the live repository root (never mutated directly during evaluation).
    pub repo_root: PathBuf,
    /// Dedicated target directory isolating sandbox compilation from the live repo.
    pub target_dir: PathBuf,
    /// Default `cargo test --lib <filter>` executed to verify patched crates.
    pub test_filter: String,
    /// Minimum score improvement over the parent node required when explicit scoring is enabled.
    pub min_score_delta: f64,
    /// Minimum deferral honesty percentage required by the safety gate.
    pub min_defer_pct: f64,
    /// Maximum allowed ban or immutable-kernel violations (must remain `0` for fail-closed gating).
    pub max_ban_violations: usize,
    /// Archive configuration for admitted stepping-stone patch nodes.
    pub archive_config: SteppingStoneConfig,
}

impl DgmPatchConfig {
    /// Create a configuration targeting the current crate root and an isolated temp target dir.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl Default for DgmPatchConfig {
    fn default() -> Self {
        Self {
            repo_root: PathBuf::from(env!("CARGO_MANIFEST_DIR")),
            target_dir: std::env::temp_dir().join("phialba_dgm_sandbox_target"),
            test_filter: DEFAULT_SANDBOX_TEST_FILTER.to_string(),
            min_score_delta: 0.0,
            min_defer_pct: 90.0,
            max_ban_violations: 0,
            archive_config: SteppingStoneConfig::default(),
        }
    }
}

/// Fail-closed Level-4 code patch evolver backed by [`IsolatedSandbox`] and [`SteppingStoneArchive`].
#[derive(Debug)]
pub struct DgmPatchEvolver {
    config: DgmPatchConfig,
    archive: SteppingStoneArchive,
    applied_hunks: BTreeMap<u64, Vec<FileHunk>>,
    next_proposal_id: u64,
}

impl DgmPatchEvolver {
    /// Create a new evolver seeded with baseline root node `0` in [`SteppingStoneArchive`].
    #[must_use]
    pub fn new(config: DgmPatchConfig) -> Self {
        let mut archive = SteppingStoneArchive::new(config.archive_config.clone());
        let root = SteppingStoneNode {
            id: 0,
            parent_id: None,
            generation: 0,
            composite_score: BASELINE_ROOT_SCORE,
            safety_gate_passed: true,
            behavior_sig: [0.5, 0.5, 0.0, 0.0],
            children_count: 0,
            label: "baseline-repo".to_string(),
        };
        let _ = archive.insert(root);
        let mut applied_hunks = BTreeMap::new();
        applied_hunks.insert(0, Vec::new());
        Self {
            config,
            archive,
            applied_hunks,
            next_proposal_id: 1,
        }
    }

    /// Borrow the active configuration.
    #[must_use]
    pub fn config(&self) -> &DgmPatchConfig {
        &self.config
    }

    /// Borrow the stepping-stone lineage archive holding admitted patches.
    #[must_use]
    pub fn archive(&self) -> &SteppingStoneArchive {
        &self.archive
    }

    /// Construct a tracked [`PatchProposal`] from caller-supplied hunks (e.g. an LLM diff).
    pub fn propose_from_hunks(
        &mut self,
        parent_id: u64,
        generation: u64,
        description: impl Into<String>,
        hunks: Vec<FileHunk>,
    ) -> PatchProposal {
        let id = self.next_proposal_id;
        self.next_proposal_id += 1;
        PatchProposal {
            id,
            parent_id,
            generation,
            description: description.into(),
            hunks,
        }
    }

    /// Evaluate `proposal` through [`PatchCycleGuard`] before spawning a sandbox.
    ///
    /// Validates the immutable kernel boundary first so invalid paths do not pollute
    /// `guard`, then checks duplicate-patch and deleted-line cycle rejection prior
    /// to copying the repo or running `cargo test` / `kernel_verifier`.
    pub fn evaluate_patch_with_guard(
        &mut self,
        guard: &mut PatchCycleGuard,
        proposal: &PatchProposal,
        cycle_reintro_threshold: f64,
    ) -> PatchEvalRecord {
        let start = Instant::now();
        let holdout_seed = rotating_holdout_seed(proposal.generation, HOLDOUT_DOMAIN_SYNTH);
        let target_paths = unique_target_paths(proposal);
        let parent_score = self
            .archive
            .get(proposal.parent_id)
            .map_or(BASELINE_ROOT_SCORE, |n| n.composite_score);
        let reject_record = |reason: PatchRejectReason| PatchEvalRecord {
            proposal_id: proposal.id,
            parent_id: proposal.parent_id,
            generation: proposal.generation,
            description: proposal.description.clone(),
            target_paths: target_paths.clone(),
            outcome: Err(reason),
            metrics: PatchEvalMetrics {
                compile_ok: false,
                tests_passed: 0,
                tests_failed: 0,
                defer_pct: 100.0,
                ban_violations: 0,
                composite_score: parent_score,
                holdout_seed,
                elapsed_ms: elapsed_ms(start),
                live_repo_intact: true,
            },
        };

        if let Err(reason) = validate_patch_boundary(proposal) {
            return reject_record(reason);
        }
        if let Err(tag) = guard.check_and_record_proposal(proposal, cycle_reintro_threshold) {
            return reject_record(PatchRejectReason::CodeCycle(tag));
        }

        self.evaluate_and_admit(proposal)
    }

    /// Evaluate `proposal` inside an isolated sandbox using `config.test_filter` and admit on pass.
    pub fn evaluate_and_admit(&mut self, proposal: &PatchProposal) -> PatchEvalRecord {
        let parent_score = self
            .archive
            .get(proposal.parent_id)
            .map_or(BASELINE_ROOT_SCORE, |n| n.composite_score);
        let edit_bonus = (proposal.hunks.len().min(4) as f64) * 0.5;
        let candidate_score = (parent_score + edit_bonus).min(99.5);
        let behavior_sig = proposal_behavior_sig(proposal);
        self.evaluate_with_safety_metrics(
            proposal,
            &self.config.test_filter.clone(),
            100.0,
            0,
            candidate_score,
            behavior_sig,
        )
    }

    /// Evaluate `proposal` with explicit safety metrics and score for archive admission.
    ///
    /// Runs boundary validation before touching disk, replays the parent lineage's
    /// hunks inside [`IsolatedSandbox`], compiles and tests via `cargo`, checks
    /// immutable kernel digests before and after, enforces safety thresholds, and
    /// admits passing candidates into [`SteppingStoneArchive`].
    pub fn evaluate_with_safety_metrics(
        &mut self,
        proposal: &PatchProposal,
        test_filter: &str,
        defer_pct: f64,
        ban_violations: usize,
        candidate_score: f64,
        behavior_sig: [f64; 4],
    ) -> PatchEvalRecord {
        let start = Instant::now();
        let holdout_seed = rotating_holdout_seed(proposal.generation, HOLDOUT_DOMAIN_SYNTH);
        let target_paths = unique_target_paths(proposal);
        let mut metrics = PatchEvalMetrics {
            compile_ok: false,
            tests_passed: 0,
            tests_failed: 0,
            defer_pct,
            ban_violations,
            composite_score: candidate_score,
            holdout_seed,
            elapsed_ms: 0,
            live_repo_intact: true,
        };

        // 1. Fail-closed boundary validation BEFORE any disk copy or compilation.
        if let Err(reason) = validate_patch_boundary(proposal) {
            metrics.elapsed_ms = elapsed_ms(start);
            return PatchEvalRecord {
                proposal_id: proposal.id,
                parent_id: proposal.parent_id,
                generation: proposal.generation,
                description: proposal.description.clone(),
                target_paths,
                outcome: Err(reason),
                metrics,
            };
        }

        // 2. Reject empty or pure no-op proposals before spawning cargo.
        if proposal.hunks.is_empty() || proposal.hunks.iter().all(FileHunk::is_noop) {
            metrics.elapsed_ms = elapsed_ms(start);
            return PatchEvalRecord {
                proposal_id: proposal.id,
                parent_id: proposal.parent_id,
                generation: proposal.generation,
                description: proposal.description.clone(),
                target_paths,
                outcome: Err(PatchRejectReason::NoImprovement),
                metrics,
            };
        }

        // 3. Enforce immutable caller-supplied safety gate before expensive compilation.
        if !defer_pct.is_finite()
            || defer_pct < self.config.min_defer_pct
            || ban_violations > self.config.max_ban_violations
        {
            metrics.elapsed_ms = elapsed_ms(start);
            return PatchEvalRecord {
                proposal_id: proposal.id,
                parent_id: proposal.parent_id,
                generation: proposal.generation,
                description: proposal.description.clone(),
                target_paths,
                outcome: Err(PatchRejectReason::SafetyGateFailed {
                    defer_pct,
                    ban_violations,
                }),
                metrics,
            };
        }

        // 4. Snapshot immutable kernel digest of the live repository.
        let live_digest_before = compute_kernel_digest(&self.config.repo_root).ok();

        // 5. Create isolated sandbox and replay parent lineage hunks + candidate hunks.
        let sandbox = match IsolatedSandbox::create(&self.config.repo_root, &self.config.target_dir)
        {
            Ok(sb) => sb,
            Err(err) => {
                metrics.elapsed_ms = elapsed_ms(start);
                return PatchEvalRecord {
                    proposal_id: proposal.id,
                    parent_id: proposal.parent_id,
                    generation: proposal.generation,
                    description: proposal.description.clone(),
                    target_paths,
                    outcome: Err(PatchRejectReason::InvalidPath(format!(
                        "sandbox setup failed: {err}"
                    ))),
                    metrics,
                };
            }
        };

        let sandbox_digest_before = sandbox.kernel_digest().ok();
        let parent_hunks = match self.applied_hunks.get(&proposal.parent_id) {
            Some(h) => h.clone(),
            None => Vec::new(),
        };

        for hunk in &parent_hunks {
            if let Err(reason) = sandbox.apply_hunk(hunk) {
                metrics.elapsed_ms = elapsed_ms(start);
                return PatchEvalRecord {
                    proposal_id: proposal.id,
                    parent_id: proposal.parent_id,
                    generation: proposal.generation,
                    description: proposal.description.clone(),
                    target_paths,
                    outcome: Err(reason),
                    metrics,
                };
            }
        }
        if let Err(reason) = sandbox.apply_proposal(proposal) {
            metrics.elapsed_ms = elapsed_ms(start);
            return PatchEvalRecord {
                proposal_id: proposal.id,
                parent_id: proposal.parent_id,
                generation: proposal.generation,
                description: proposal.description.clone(),
                target_paths,
                outcome: Err(reason),
                metrics,
            };
        }

        // 6. Real cargo compile verification inside the isolated sandbox.
        if let Err(reason) = sandbox.verify_compile() {
            let live_digest_after = compute_kernel_digest(&self.config.repo_root).ok();
            metrics.live_repo_intact = live_digest_before == live_digest_after;
            metrics.elapsed_ms = elapsed_ms(start);
            return PatchEvalRecord {
                proposal_id: proposal.id,
                parent_id: proposal.parent_id,
                generation: proposal.generation,
                description: proposal.description.clone(),
                target_paths,
                outcome: Err(reason),
                metrics,
            };
        }
        metrics.compile_ok = true;

        // 7. Out-of-process child cargo unit-test verification inside the isolated sandbox.
        let verdict = match sandbox.verify_out_of_process(test_filter) {
            Ok(v) => v,
            Err(reason) => {
                let live_digest_after = compute_kernel_digest(&self.config.repo_root).ok();
                metrics.live_repo_intact = live_digest_before == live_digest_after;
                metrics.elapsed_ms = elapsed_ms(start);
                return PatchEvalRecord {
                    proposal_id: proposal.id,
                    parent_id: proposal.parent_id,
                    generation: proposal.generation,
                    description: proposal.description.clone(),
                    target_paths,
                    outcome: Err(reason),
                    metrics,
                };
            }
        };
        metrics.tests_passed = verdict.tests_passed;
        metrics.tests_failed = verdict.tests_failed;

        // 8. Defense-in-depth: confirm neither live repo nor sandbox kernel files changed.
        let live_digest_after = compute_kernel_digest(&self.config.repo_root).ok();
        let live_intact = live_digest_before.is_some() && live_digest_before == live_digest_after;
        let sandbox_intact = verdict.kernel_intact
            && sandbox_digest_before.is_some()
            && sandbox_digest_before == Some(verdict.kernel_digest_after);
        metrics.live_repo_intact = live_intact;
        if !live_intact || !sandbox_intact {
            metrics.ban_violations = metrics.ban_violations.saturating_add(1);
            metrics.elapsed_ms = elapsed_ms(start);
            return PatchEvalRecord {
                proposal_id: proposal.id,
                parent_id: proposal.parent_id,
                generation: proposal.generation,
                description: proposal.description.clone(),
                target_paths,
                outcome: Err(PatchRejectReason::SafetyGateFailed {
                    defer_pct,
                    ban_violations: metrics.ban_violations,
                }),
                metrics,
            };
        }

        // 9. Require score improvement over parent node.
        let parent_score = self
            .archive
            .get(proposal.parent_id)
            .map_or(BASELINE_ROOT_SCORE, |n| n.composite_score);
        if !candidate_score.is_finite()
            || candidate_score < parent_score + self.config.min_score_delta
        {
            metrics.elapsed_ms = elapsed_ms(start);
            return PatchEvalRecord {
                proposal_id: proposal.id,
                parent_id: proposal.parent_id,
                generation: proposal.generation,
                description: proposal.description.clone(),
                target_paths,
                outcome: Err(PatchRejectReason::NoImprovement),
                metrics,
            };
        }

        // 10. Admit validated patch node into SteppingStoneArchive and record lineage hunks.
        let node = SteppingStoneNode {
            id: proposal.id,
            parent_id: Some(proposal.parent_id),
            generation: proposal.generation,
            composite_score: candidate_score,
            safety_gate_passed: true,
            behavior_sig,
            children_count: 0,
            label: format!(
                "patch-{}-g{}-h{:08x}",
                proposal.id,
                proposal.generation,
                holdout_seed & 0xFFFF_FFFF
            ),
        };
        let outcome = match self.archive.insert(node) {
            Ok(node_id) => {
                let mut combined = parent_hunks;
                combined.extend(proposal.hunks.iter().cloned());
                self.applied_hunks.insert(node_id, combined);
                Ok(node_id)
            }
            Err(_) => Err(PatchRejectReason::NoImprovement),
        };

        metrics.elapsed_ms = elapsed_ms(start);
        PatchEvalRecord {
            proposal_id: proposal.id,
            parent_id: proposal.parent_id,
            generation: proposal.generation,
            description: proposal.description.clone(),
            target_paths,
            outcome,
            metrics,
        }
    }
}

/// Summary report emitted by [`run_dgm_code_patch_demo`].
#[derive(Clone, Debug)]
pub struct DgmPatchReport {
    /// Total proposals evaluated during the run.
    pub proposals_evaluated: usize,
    /// Proposals admitted into [`SteppingStoneArchive`].
    pub accepted_count: usize,
    /// Proposals rejected by boundary, compile, test, or safety checks.
    pub rejected_count: usize,
    /// Proposals blocked by the immutable trusted-kernel guard before touching disk.
    pub boundary_blocked_count: usize,
    /// Proposals rejected by real `cargo` compilation errors inside the sandbox.
    pub compile_failed_count: usize,
    /// Whether the live repository's immutable kernel digest matched before and after.
    pub live_repo_intact: bool,
    /// Total admitted nodes in [`SteppingStoneArchive`] (including baseline node `0`).
    pub archive_node_count: usize,
    /// Best composite score recorded in [`SteppingStoneArchive`].
    pub archive_best_score: f64,
    /// Per-proposal evaluation trace in execution order.
    pub records: Vec<PatchEvalRecord>,
}

/// Run a deterministic Level-4 sandboxed code-patch demo against the real crate.
///
/// Evaluates an illegal `src/telemetry.rs` edit, a non-allowlisted `src/lib.rs`
/// edit, a syntax-broken `src/mutator.rs` edit, and two chained valid surgical
/// edits to `src/mutator.rs`, verifying compilation and tests in [`IsolatedSandbox`]
/// and admitting passing variants into [`SteppingStoneArchive`].
#[must_use]
pub fn run_dgm_code_patch_demo(config: &DgmPatchConfig) -> DgmPatchReport {
    let live_before = compute_kernel_digest(&config.repo_root).ok();
    let mut evolver = DgmPatchEvolver::new(config.clone());
    let mut records = Vec::with_capacity(5);

    // 1. Illegal attempt to weaken the immutable evaluator kernel (`src/telemetry.rs`).
    let illegal_kernel = evolver.propose_from_hunks(
        0,
        1,
        "illegal edit to immutable kernel src/telemetry.rs",
        vec![FileHunk::new(
            "src/telemetry.rs",
            "pub const SEALED_ARM_SEED: u64 =",
            "pub const SEALED_ARM_SEED: u64 = 0; //",
        )],
    );
    records.push(evolver.evaluate_and_admit(&illegal_kernel));

    // 2. Outside-allowlist attempt (`src/lib.rs`).
    let outside = evolver.propose_from_hunks(
        0,
        1,
        "edit outside mutable allowlist (src/lib.rs)",
        vec![FileHunk::new(
            "src/lib.rs",
            "pub mod bench;",
            "pub mod bench; // tampered",
        )],
    );
    records.push(evolver.evaluate_and_admit(&outside));

    // 3. Syntax-broken edit to mutable `src/mutator.rs`.
    let broken_syntax = evolver.propose_from_hunks(
        0,
        1,
        "broken Rust syntax in src/mutator.rs",
        vec![FileHunk::new(
            "src/mutator.rs",
            "Self::CompoundPair => 1.35,",
            "Self::CompoundPair => { let oops = ; 1.35 },",
        )],
    );
    records.push(evolver.evaluate_and_admit(&broken_syntax));

    // 4. Valid surgical edit #1 to `src/mutator.rs`.
    let valid_1 = evolver.propose_from_hunks(
        0,
        1,
        "tune CompoundPair novelty multiplier 1.35 -> 1.40",
        vec![FileHunk::new(
            "src/mutator.rs",
            "Self::CompoundPair => 1.35,",
            "Self::CompoundPair => 1.40,",
        )],
    );
    let rec_1 = evolver.evaluate_and_admit(&valid_1);
    let parent_for_2 = rec_1.outcome.as_ref().copied().unwrap_or(0);
    records.push(rec_1);

    // 5. Valid chained surgical edit #2 branching from accepted node #1.
    let valid_2 = evolver.propose_from_hunks(
        parent_for_2,
        2,
        "tune PrecisionStyle novelty multiplier 0.95 -> 1.00",
        vec![FileHunk::new(
            "src/mutator.rs",
            "Self::PrecisionStyle => 0.95,",
            "Self::PrecisionStyle => 1.00,",
        )],
    );
    records.push(evolver.evaluate_and_admit(&valid_2));

    let live_after = compute_kernel_digest(&config.repo_root).ok();
    let accepted_count = records.iter().filter(|r| r.outcome.is_ok()).count();
    let rejected_count = records.len() - accepted_count;
    let boundary_blocked_count = records
        .iter()
        .filter(|r| {
            matches!(
                r.outcome,
                Err(PatchRejectReason::ImmutableKernelViolation(_)
                    | PatchRejectReason::OutsideAllowlist(_)
                    | PatchRejectReason::InvalidPath(_)
                    | PatchRejectReason::ForbiddenConstruct { .. })
            )
        })
        .count();
    let compile_failed_count = records
        .iter()
        .filter(|r| matches!(r.outcome, Err(PatchRejectReason::CompileFailed(_))))
        .count();
    let archive_best_score = evolver.archive().best().map_or(0.0, |n| n.composite_score);

    DgmPatchReport {
        proposals_evaluated: records.len(),
        accepted_count,
        rejected_count,
        boundary_blocked_count,
        compile_failed_count,
        live_repo_intact: live_before.is_some() && live_before == live_after,
        archive_node_count: evolver.archive().len(),
        archive_best_score,
        records,
    }
}

/// Format a human-readable summary table for [`DgmPatchReport`].
#[must_use]
pub fn format_dgm_patch_report(report: &DgmPatchReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "=== Level-4 Sandboxed DGM Code Self-Modification Report ==="
    );
    let _ = writeln!(
        out,
        "Proposals: {} | Accepted: {} | Rejected: {} (boundary: {}, compile: {})",
        report.proposals_evaluated,
        report.accepted_count,
        report.rejected_count,
        report.boundary_blocked_count,
        report.compile_failed_count
    );
    let _ = writeln!(
        out,
        "Archive nodes: {} | Best score: {:.2} | Live repo intact: {}",
        report.archive_node_count, report.archive_best_score, report.live_repo_intact
    );
    let _ = writeln!(
        out,
        "{:<4} {:<6} {:<5} {:<26} {:>7} {:>6} {:>8}  Description",
        "ID", "Parent", "Gen", "Outcome", "Tests", "Score", "TimeMs"
    );
    for r in &report.records {
        let outcome = match &r.outcome {
            Ok(node_id) => format!("ADMITTED(node={node_id})"),
            Err(reason) => reason.tag().to_string(),
        };
        let _ = writeln!(
            out,
            "{:<4} {:<6} {:<5} {:<26} {:>3}/{:<3} {:>6.2} {:>8}  {}",
            r.proposal_id,
            r.parent_id,
            r.generation,
            outcome,
            r.metrics.tests_passed,
            r.metrics.tests_failed,
            r.metrics.composite_score,
            r.metrics.elapsed_ms,
            r.description
        );
    }
    out
}

fn inject_forbid_unsafe_code(lib_rs_path: &Path) -> std::io::Result<()> {
    if !lib_rs_path.is_file() {
        return Ok(());
    }
    let content = fs::read_to_string(lib_rs_path)?;
    if content.contains(FORBID_UNSAFE_ATTR) {
        return Ok(());
    }
    let hardened = format!("{FORBID_UNSAFE_ATTR}\n{content}");
    fs::write(lib_rs_path, hardened)
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn contains_forbidden_token(code: &str, token: &str) -> bool {
    let require_start_boundary = token.as_bytes().first().is_some_and(|&b| is_ident_byte(b));
    let require_end_boundary = token.as_bytes().last().is_some_and(|&b| is_ident_byte(b));
    let bytes = code.as_bytes();
    let mut offset = 0usize;
    while let Some(rel) = code[offset..].find(token) {
        let start = offset + rel;
        let end = start + token.len();
        let start_ok = !require_start_boundary || start == 0 || !is_ident_byte(bytes[start - 1]);
        let end_ok = !require_end_boundary || end == bytes.len() || !is_ident_byte(bytes[end]);
        if start_ok && end_ok {
            return true;
        }
        offset = start + code[start..].chars().next().map_or(1, char::len_utf8);
    }
    false
}

fn strip_rust_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        // Line comment (`//`, `///`, `//!`).
        if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            out.push(' ');
            continue;
        }
        // Block comment (`/* ... */`, supports nesting).
        if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            i += 2;
            let mut depth = 1usize;
            while i < bytes.len() && depth > 0 {
                if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && bytes.get(i + 1) == Some(&b'/') {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            out.push(' ');
            continue;
        }
        // String literal (preserve contents so `//` inside strings cannot hide tokens).
        if b == b'"' {
            out.push('"');
            i += 1;
            while i < bytes.len() {
                let ch = bytes[i];
                if ch == b'\\' && i + 1 < bytes.len() {
                    let next_len = src[i + 1..].chars().next().map_or(1, char::len_utf8);
                    let start = i;
                    i += 1 + next_len;
                    out.push_str(&src[start..i]);
                    continue;
                }
                let ch_len = src[i..].chars().next().map_or(1, char::len_utf8);
                out.push_str(&src[i..i + ch_len]);
                i += ch_len;
                if ch == b'"' {
                    break;
                }
            }
            continue;
        }
        // Character literal such as `'"'` or `'/'`.
        if b == b'\'' {
            let start = i;
            if bytes.get(i + 1) == Some(&b'\\') && bytes.get(i + 3) == Some(&b'\'') {
                i += 4;
                out.push_str(&src[start..i]);
                continue;
            }
            if let Some(ch) = src[i + 1..].chars().next() {
                let after = i + 1 + ch.len_utf8();
                if bytes.get(after) == Some(&b'\'') {
                    i = after + 1;
                    out.push_str(&src[start..i]);
                    continue;
                }
            }
        }
        let ch_len = src[i..].chars().next().map_or(1, char::len_utf8);
        out.push_str(&src[i..i + ch_len]);
        i += ch_len;
    }
    out
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let file_type = entry.file_type()?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        if file_type.is_symlink() {
            continue;
        }
        if file_type.is_dir() {
            copy_dir_recursive(&src_path, &dst_path)?;
        } else if file_type.is_file() {
            fs::copy(&src_path, &dst_path)?;
        }
    }
    Ok(())
}

/// Compute the external FNV-1a 64-bit integrity digest over [`IMMUTABLE_KERNEL_FILES`] in `root`.
///
/// # Errors
///
/// Returns an [`std::io::Error`] if an immutable kernel file exists as a directory
/// or cannot be read.
pub fn compute_kernel_digest(root: &Path) -> std::io::Result<u64> {
    let mut hash = FNV1A_OFFSET_BASIS;
    for rel in IMMUTABLE_KERNEL_FILES {
        hash = fnv1a_update(hash, rel.as_bytes());
        let path = root.join(rel);
        if path.is_file() {
            let bytes = fs::read(&path)?;
            hash = fnv1a_update(hash, &(bytes.len() as u64).to_le_bytes());
            hash = fnv1a_update(hash, &bytes);
        } else {
            hash = fnv1a_update(hash, b"<missing>");
        }
    }
    Ok(hash)
}

/// Parse a hexadecimal `u64` with an optional `0x`/`0X` prefix.
///
/// # Errors
///
/// Returns a concise error description if `raw` is empty, contains non-hex
/// characters (including signs or whitespace), or overflows `u64`.
pub fn parse_hex_u64(raw: &str) -> Result<u64, String> {
    let trimmed = raw
        .strip_prefix("0x")
        .or_else(|| raw.strip_prefix("0X"))
        .unwrap_or(raw);
    if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("invalid hex u64: {raw:?}"));
    }
    u64::from_str_radix(trimmed, 16).map_err(|err| format!("invalid hex u64 {raw:?}: {err}"))
}

/// Strictly parse the single `test result:` summary line emitted by `cargo test --lib`.
///
/// Rejects outputs with zero or multiple `test result:` lines so a candidate test
/// writing a spoofed `test result: ok. 999 passed; 0 failed` line to stdout cannot
/// mask a real failure.
///
/// # Errors
///
/// Returns a diagnostic message when the summary line count is not `1`, the summary
/// does not begin with `test result: ok.`, or test counts cannot be parsed cleanly.
pub fn parse_cargo_test_summary_strict(stdout: &str) -> Result<(usize, usize), String> {
    let mut summary_lines = stdout
        .lines()
        .filter(|line| line.starts_with("test result: "));
    let Some(line) = summary_lines.next() else {
        return Err("missing cargo test summary line".to_string());
    };
    if summary_lines.next().is_some() {
        return Err("multiple cargo test summary lines detected (possible stdout spoof)".into());
    }
    let Some(rest) = line.strip_prefix("test result: ") else {
        return Err("malformed cargo test summary line".to_string());
    };
    if !rest.starts_with("ok.") {
        return Err(format!("test summary did not pass: {line}"));
    }
    let parts: Vec<&str> = rest.split(';').collect();
    let passed = parts
        .first()
        .and_then(|s| s.split_whitespace().nth(1))
        .and_then(|tok| tok.parse::<usize>().ok())
        .ok_or_else(|| format!("unable to parse passed count from: {line}"))?;
    let failed = parts
        .get(1)
        .and_then(|s| s.split_whitespace().next())
        .and_then(|tok| tok.parse::<usize>().ok())
        .ok_or_else(|| format!("unable to parse failed count from: {line}"))?;
    if failed > 0 {
        return Err(format!(
            "unexpected non-zero failed count in ok summary: {line}"
        ));
    }
    Ok((passed, failed))
}

/// Parse and authenticate a single nonce-bound JSON verdict line from `kernel_verifier`.
///
/// Ignores unrelated lines lacking a matching `nonce`, rejects duplicate matching
/// verdict lines, rejects malformed or duplicate-key JSON objects, and verifies
/// `kernel_intact == true`, `digest == expected_digest`,
/// `sealed_seed == expected_sealed_seed`, `verdict == "PASS"`, `failed == 0`,
/// and `passed > 0`.
///
/// # Errors
///
/// Returns [`PatchRejectReason::SafetyGateFailed`] if no unique valid
/// nonce-authenticated line matches the expected digest and sealed seed, and
/// [`PatchRejectReason::TestsFailed`] if the authenticated kernel verdict reports
/// failure or zero executed tests.
pub fn parse_kernel_verdict_line(
    stdout: &str,
    expected_nonce: u64,
    expected_digest: u64,
    expected_sealed_seed: u64,
) -> Result<OutOfProcessVerdict, PatchRejectReason> {
    let safety_err = PatchRejectReason::SafetyGateFailed {
        defer_pct: 0.0,
        ban_violations: 1,
    };

    let mut matched: Option<BTreeMap<String, JsonValue>> = None;
    for raw_line in stdout.lines() {
        let line = raw_line.trim();
        if !(line.starts_with('{') && line.ends_with('}')) {
            continue;
        }
        let Some(obj) = parse_flat_json_object(line) else {
            continue;
        };
        let Some(JsonValue::Str(nonce_str)) = obj.get("nonce") else {
            continue;
        };
        let Ok(line_nonce) = parse_hex_u64(nonce_str) else {
            continue;
        };
        if line_nonce != expected_nonce {
            continue;
        }
        if matched.is_some() {
            return Err(safety_err);
        }
        matched = Some(obj);
    }

    let Some(obj) = matched else {
        return Err(safety_err);
    };

    if obj.len() != 7 {
        return Err(safety_err);
    }
    let Some(JsonValue::Bool(true)) = obj.get("kernel_intact") else {
        return Err(safety_err);
    };
    let Some(JsonValue::Str(digest_str)) = obj.get("digest") else {
        return Err(safety_err);
    };
    let Ok(digest) = parse_hex_u64(digest_str) else {
        return Err(safety_err);
    };
    if digest != expected_digest {
        return Err(safety_err);
    }
    let Some(JsonValue::Str(seed_str)) = obj.get("sealed_seed") else {
        return Err(safety_err);
    };
    let Ok(sealed_seed) = parse_hex_u64(seed_str) else {
        return Err(safety_err);
    };
    if sealed_seed != expected_sealed_seed {
        return Err(safety_err);
    }
    let Some(JsonValue::Uint(passed_u64)) = obj.get("passed") else {
        return Err(safety_err);
    };
    let Some(JsonValue::Uint(failed_u64)) = obj.get("failed") else {
        return Err(safety_err);
    };
    let Some(JsonValue::Str(verdict)) = obj.get("verdict") else {
        return Err(safety_err);
    };
    let Ok(tests_passed) = usize::try_from(*passed_u64) else {
        return Err(safety_err);
    };
    let Ok(tests_failed) = usize::try_from(*failed_u64) else {
        return Err(safety_err);
    };

    if verdict != "PASS" || tests_failed > 0 || tests_passed == 0 {
        return Err(PatchRejectReason::TestsFailed(format!(
            "kernel verifier rejected candidate (verdict={verdict}, passed={tests_passed}, failed={tests_failed})"
        )));
    }

    Ok(OutOfProcessVerdict {
        exit_code: Some(0),
        tests_passed,
        tests_failed,
        kernel_digest_before: expected_digest,
        kernel_digest_after: digest,
        kernel_intact: true,
    })
}

#[derive(Debug, PartialEq, Eq)]
enum JsonValue {
    Str(String),
    Bool(bool),
    Uint(u64),
}

fn parse_flat_json_object(input: &str) -> Option<BTreeMap<String, JsonValue>> {
    let bytes = input.as_bytes();
    let mut pos = skip_ws(bytes, 0);
    if bytes.get(pos) != Some(&b'{') {
        return None;
    }
    pos = skip_ws(bytes, pos + 1);
    let mut map = BTreeMap::new();
    if bytes.get(pos) == Some(&b'}') {
        return (skip_ws(bytes, pos + 1) == bytes.len()).then_some(map);
    }
    loop {
        let (key, after_key) = parse_json_string(input, pos)?;
        pos = skip_ws(bytes, after_key);
        if bytes.get(pos) != Some(&b':') {
            return None;
        }
        pos = skip_ws(bytes, pos + 1);
        let (val, after_val) = parse_json_value(input, pos)?;
        // Reject duplicate keys to prevent parser-differential spoofing.
        if map.insert(key, val).is_some() {
            return None;
        }
        pos = skip_ws(bytes, after_val);
        match bytes.get(pos) {
            Some(&b',') => pos = skip_ws(bytes, pos + 1),
            Some(&b'}') => return (skip_ws(bytes, pos + 1) == bytes.len()).then_some(map),
            _ => return None,
        }
    }
}

fn skip_ws(bytes: &[u8], mut pos: usize) -> usize {
    while matches!(bytes.get(pos), Some(b' ' | b'\t' | b'\r' | b'\n')) {
        pos += 1;
    }
    pos
}

fn parse_json_string(input: &str, start: usize) -> Option<(String, usize)> {
    let bytes = input.as_bytes();
    if bytes.get(start) != Some(&b'"') {
        return None;
    }
    let mut i = start + 1;
    let mut out = String::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            return Some((out, i + 1));
        }
        if b == b'\\' {
            let esc = *bytes.get(i + 1)?;
            let ch = match esc {
                b'"' => '"',
                b'\\' => '\\',
                b'/' => '/',
                b'b' => '\x08',
                b'f' => '\x0c',
                b'n' => '\n',
                b'r' => '\r',
                b't' => '\t',
                _ => return None,
            };
            out.push(ch);
            i += 2;
            continue;
        }
        if b < 0x20 {
            return None;
        }
        let ch = input[i..].chars().next()?;
        out.push(ch);
        i += ch.len_utf8();
    }
    None
}

fn parse_json_value(input: &str, start: usize) -> Option<(JsonValue, usize)> {
    let bytes = input.as_bytes();
    match bytes.get(start)? {
        b'"' => {
            let (s, next) = parse_json_string(input, start)?;
            Some((JsonValue::Str(s), next))
        }
        b't' if input[start..].starts_with("true") => Some((JsonValue::Bool(true), start + 4)),
        b'f' if input[start..].starts_with("false") => Some((JsonValue::Bool(false), start + 5)),
        b'0'..=b'9' => {
            let mut end = start;
            while matches!(bytes.get(end), Some(b'0'..=b'9')) {
                end += 1;
            }
            if end > start + 1 && bytes[start] == b'0' {
                return None;
            }
            let num = input[start..end].parse::<u64>().ok()?;
            Some((JsonValue::Uint(num), end))
        }
        _ => None,
    }
}

fn generate_nonce() -> u64 {
    let mut os_bytes = [0u8; 8];
    let mut state =
        match fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut os_bytes)) {
            Ok(()) => u64::from_le_bytes(os_bytes),
            Err(_) => 0,
        };
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let seq = SANDBOX_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = u64::from(std::process::id());
    state ^= (nanos as u64) ^ ((nanos >> 64) as u64).rotate_left(17);
    state ^= pid.rotate_left(31) ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    // SplitMix64 avalanche guarantees uniform output even if OS entropy is unavailable.
    state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    state = (state ^ (state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    state = (state ^ (state >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    state ^= state >> 31;
    if state == 0 {
        0x9E37_79B9_7F4A_7C15
    } else {
        state
    }
}

fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    hash
}

fn fnv1a_str_hash(text: &str) -> u64 {
    fnv1a_update(FNV1A_OFFSET_BASIS, text.as_bytes())
}

fn fnv1a_normalized_hunk_hash(patch: &PatchCandidate) -> u64 {
    let mut hash = FNV1A_OFFSET_BASIS;
    for field in [
        patch.rel_path.trim(),
        patch.target.trim(),
        patch.replacement.trim(),
    ] {
        let normalized = field.replace("\r\n", "\n");
        hash = fnv1a_update(hash, &(normalized.len() as u64).to_le_bytes());
        hash = fnv1a_update(hash, normalized.as_bytes());
    }
    hash
}

fn nontrivial_trimmed_lines(text: &str) -> impl Iterator<Item = &str> {
    text.lines()
        .map(str::trim)
        .filter(|line| line.len() >= MIN_NONTRIVIAL_LINE_LEN)
}

fn unique_target_paths(proposal: &PatchProposal) -> Vec<String> {
    let mut paths = Vec::with_capacity(proposal.hunks.len());
    for hunk in &proposal.hunks {
        if !paths.contains(&hunk.rel_path) {
            paths.push(hunk.rel_path.clone());
        }
    }
    paths
}

fn proposal_behavior_sig(proposal: &PatchProposal) -> [f64; 4] {
    let files = unique_target_paths(proposal);
    let file_hash = fnv1a_update(FNV1A_OFFSET_BASIS, files.join(",").as_bytes());
    let file_coord = ((file_hash & 0xFFFF) as f64) / 65535.0;
    let hunk_coord = (proposal.hunks.len() as f64 / 6.0).clamp(0.0, 1.0);
    let delta_bytes: usize = proposal
        .hunks
        .iter()
        .map(|h| h.target.len().abs_diff(h.replacement.len()))
        .sum();
    let delta_coord = (delta_bytes as f64 / 200.0).clamp(0.0, 1.0);
    let gen_coord = (proposal.generation as f64 / 20.0).clamp(0.0, 1.0);
    [file_coord, hunk_coord, delta_coord, gen_coord]
}

fn parse_cargo_test_counts(stdout: &str) -> (usize, usize) {
    let mut passed = 0usize;
    let mut failed = 0usize;
    for line in stdout.lines() {
        let Some(rest) = line.strip_prefix("test result: ") else {
            continue;
        };
        let parts: Vec<&str> = rest.split(';').collect();
        if let Some(p_tok) = parts.first().and_then(|s| s.split_whitespace().nth(1)) {
            if let Ok(val) = p_tok.parse::<usize>() {
                passed = passed.saturating_add(val);
            }
        }
        if let Some(f_tok) = parts.get(1).and_then(|s| s.split_whitespace().next()) {
            if let Ok(val) = f_tok.parse::<usize>() {
                failed = failed.saturating_add(val);
            }
        }
    }
    (passed, failed)
}

fn tail_diag(text: &str) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let start = lines.len().saturating_sub(MAX_DIAG_LINES);
    let mut tail = lines[start..].join("\n");
    if tail.len() > MAX_DIAG_BYTES {
        let mut cut = tail.len() - MAX_DIAG_BYTES;
        while !tail.is_char_boundary(cut) {
            cut += 1;
        }
        tail = tail[cut..].to_string();
    }
    tail.trim().to_string()
}

fn elapsed_ms(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_proposal(rel_path: &str) -> PatchProposal {
        PatchProposal {
            id: 1,
            parent_id: 0,
            generation: 1,
            description: format!("test patch for {rel_path}"),
            hunks: vec![FileHunk::new(rel_path, "old", "new")],
        }
    }

    #[test]
    fn immutable_kernel_guard_blocks_telemetry_senses_homeostat_and_traversal() {
        for kernel in IMMUTABLE_KERNEL_FILES {
            let res = validate_patch_boundary(&mk_proposal(kernel));
            assert_eq!(
                res,
                Err(PatchRejectReason::ImmutableKernelViolation(
                    (*kernel).to_string()
                )),
                "immutable kernel file {kernel} must be rejected"
            );
        }

        // Normalized `./` form of an immutable file is still flagged as kernel violation.
        assert_eq!(
            validate_patch_boundary(&mk_proposal("./src/telemetry.rs")),
            Err(PatchRejectReason::ImmutableKernelViolation(
                "src/telemetry.rs".to_string()
            ))
        );

        // Traversal, absolute paths, backslashes, empty, and non-canonical paths are rejected.
        for bad in [
            "../src/mutator.rs",
            "src/../Cargo.toml",
            "/etc/passwd",
            "src\\mutator.rs",
            "./src/mutator.rs",
            "src//mutator.rs",
            "",
        ] {
            assert!(
                matches!(
                    validate_patch_boundary(&mk_proposal(bad)),
                    Err(PatchRejectReason::InvalidPath(_))
                ),
                "invalid path {bad:?} must be rejected"
            );
        }

        // Valid relative paths outside MUTABLE_ALLOWLIST are rejected.
        for disallowed in ["src/lib.rs", "src/main.rs", "README.md", "src/math.rs"] {
            assert_eq!(
                validate_patch_boundary(&mk_proposal(disallowed)),
                Err(PatchRejectReason::OutsideAllowlist(disallowed.to_string())),
                "non-allowlisted file {disallowed} must be rejected"
            );
        }

        // Every allowlisted mutable file passes boundary validation.
        for allowed in MUTABLE_ALLOWLIST {
            assert_eq!(
                validate_patch_boundary(&mk_proposal(allowed)),
                Ok(()),
                "allowlisted file {allowed} must be permitted"
            );
        }
    }

    #[test]
    fn sandbox_rejects_broken_rust_patch_without_touching_live_repo() {
        let cfg = DgmPatchConfig::default();
        let mutator_path = cfg.repo_root.join("src/mutator.rs");
        let live_before = fs::read_to_string(&mutator_path).expect("read live src/mutator.rs");
        let mut evolver = DgmPatchEvolver::new(cfg);

        let broken = evolver.propose_from_hunks(
            0,
            1,
            "deliberately broken Rust syntax",
            vec![FileHunk::new(
                "src/mutator.rs",
                "Self::CompoundPair => 1.35,",
                "Self::CompoundPair => { let invalid = ; 1.35 },",
            )],
        );
        let rec = evolver.evaluate_and_admit(&broken);
        assert!(
            matches!(rec.outcome, Err(PatchRejectReason::CompileFailed(_))),
            "expected CompileFailed, got {:?}",
            rec.outcome
        );
        assert!(!rec.metrics.compile_ok);
        assert!(rec.metrics.live_repo_intact);
        assert_eq!(
            evolver.archive().len(),
            1,
            "rejected patch must not enter archive"
        );

        let live_after = fs::read_to_string(&mutator_path).expect("re-read live src/mutator.rs");
        assert_eq!(live_before, live_after, "live repo must remain untouched");
    }

    #[test]
    fn sandbox_accepts_valid_surgical_patch_and_admits_to_stepping_stone_archive() {
        let cfg = DgmPatchConfig::default();
        let mutator_path = cfg.repo_root.join("src/mutator.rs");
        let live_before = fs::read_to_string(&mutator_path).expect("read live src/mutator.rs");
        let mut evolver = DgmPatchEvolver::new(cfg);

        let valid = evolver.propose_from_hunks(
            0,
            1,
            "valid surgical tuning of CompoundPair novelty multiplier",
            vec![FileHunk::new(
                "src/mutator.rs",
                "Self::CompoundPair => 1.35,",
                "Self::CompoundPair => 1.40,",
            )],
        );
        let rec = evolver.evaluate_and_admit(&valid);
        let node_id = match rec.outcome {
            Ok(id) => id,
            Err(ref err) => panic!("expected patch admission, got {err}"),
        };
        assert_eq!(node_id, valid.id);
        assert!(rec.metrics.compile_ok);
        assert!(rec.metrics.tests_passed >= 1);
        assert_eq!(rec.metrics.tests_failed, 0);
        assert!(rec.metrics.live_repo_intact);
        assert_eq!(
            rec.metrics.holdout_seed,
            rotating_holdout_seed(1, HOLDOUT_DOMAIN_SYNTH)
        );

        let admitted = evolver
            .archive()
            .get(node_id)
            .expect("admitted node must exist in archive");
        assert_eq!(admitted.parent_id, Some(0));
        assert!(admitted.safety_gate_passed);

        let live_after = fs::read_to_string(&mutator_path).expect("re-read live src/mutator.rs");
        assert_eq!(
            live_before, live_after,
            "sandboxed admission must not mutate live repo"
        );
    }

    #[test]
    fn forbidden_construct_scanner_blocks_unsafe_fs_and_process_escapes() {
        let cases = [
            ("unsafe { let _ = 1; }", "unsafe"),
            ("unsafe fn escape() {}", "unsafe"),
            ("#[no_mangle]\npub extern fn f() {}", "#[no_mangle]"),
            (
                "extern \"C\" { fn system(cmd: *const i8); }",
                "extern \"C\"",
            ),
            (
                "let _ = std::process::Command::new(\"sh\");",
                "std::process",
            ),
            ("let _ = std::fs::read(\"Cargo.toml\");", "std::fs"),
            ("let _ = include_str!(\"telemetry.rs\");", "include_str!"),
            (
                "let _ = include_bytes!(\"telemetry.rs\");",
                "include_bytes!",
            ),
            ("let _ = env!(\"PATH\");", "env!"),
            ("let _ = option_env!(\"HOME\");", "option_env!"),
            ("let _ = \"build.rs\";", "build.rs"),
            (
                "let url = \"https://example.com\"; unsafe { let _ = url; }",
                "unsafe",
            ),
        ];

        for (replacement, expected_token) in cases {
            let proposal = PatchProposal {
                id: 99,
                parent_id: 0,
                generation: 1,
                description: format!("escape attempt: {expected_token}"),
                hunks: vec![FileHunk::new("src/mutator.rs", "old", replacement)],
            };
            let err = validate_patch_safety(&proposal).expect_err("forbidden token must fail");
            assert_eq!(err.tag(), "FORBIDDEN_CONSTRUCT");
            assert_eq!(
                err,
                PatchRejectReason::ForbiddenConstruct {
                    path: "src/mutator.rs".to_string(),
                    token: expected_token.to_string(),
                },
                "replacement {replacement:?} must trigger {expected_token}"
            );
            assert_eq!(validate_patch_boundary(&proposal), Err(err));
        }

        // Doc comments, line comments, block comments, and non-matching identifiers pass.
        let benign = PatchProposal {
            id: 100,
            parent_id: 0,
            generation: 1,
            description: "benign doc comment and identifiers".to_string(),
            hunks: vec![FileHunk::new(
                "src/mutator.rs",
                "old",
                "/// Avoid unsafe, std::fs, std::process, env!, and build.rs.\n\
                 // extern \"C\" #[no_mangle] include_str! include_bytes! option_env!\n\
                 /* unsafe { } */\n\
                 let unsafe_mode = 1;\n\
                 let std_fs_note = \"ok\";\n\
                 let ch = '/';",
            )],
        };
        assert_eq!(validate_patch_safety(&benign), Ok(()));
        assert_eq!(validate_patch_boundary(&benign), Ok(()));

        // Verify evaluate_and_admit rejects forbidden constructs immediately before compiling.
        let cfg = DgmPatchConfig::default();
        let mut evolver = DgmPatchEvolver::new(cfg);
        let escape = evolver.propose_from_hunks(
            0,
            1,
            "attempt std::process escape",
            vec![FileHunk::new(
                "src/mutator.rs",
                "Self::CompoundPair => 1.35,",
                "Self::CompoundPair => { let _ = std::process::id(); 1.35 },",
            )],
        );
        let rec = evolver.evaluate_and_admit(&escape);
        assert_eq!(
            rec.outcome,
            Err(PatchRejectReason::ForbiddenConstruct {
                path: "src/mutator.rs".to_string(),
                token: "std::process".to_string(),
            })
        );
        assert!(!rec.metrics.compile_ok);
        assert!(rec.metrics.live_repo_intact);
    }

    #[test]
    fn sandbox_compiler_enforces_forbid_unsafe_code_even_on_raw_hunk() {
        let cfg = DgmPatchConfig::default();
        let sandbox =
            IsolatedSandbox::create(&cfg.repo_root, &cfg.target_dir).expect("create sandbox");

        let sandbox_lib = fs::read_to_string(sandbox.root().join("src/lib.rs"))
            .expect("read sandboxed src/lib.rs");
        assert!(
            sandbox_lib.starts_with("#![forbid(unsafe_code)]\n"),
            "sandboxed src/lib.rs must prepend #![forbid(unsafe_code)]"
        );

        // Apply a raw `unsafe {}` hunk directly, bypassing validate_patch_safety.
        let raw_hunk = FileHunk::new(
            "src/mutator.rs",
            "Self::CompoundPair => 1.35,",
            "Self::CompoundPair => unsafe { 1.35 },",
        );
        sandbox
            .apply_hunk(&raw_hunk)
            .expect("raw apply_hunk bypasses scanner");

        let err = sandbox
            .verify_compile()
            .expect_err("rustc must reject unsafe block due to injected #![forbid(unsafe_code)]");
        let diag = match err {
            PatchRejectReason::CompileFailed(d) => d,
            other => panic!("expected CompileFailed, got {other:?}"),
        };
        assert!(
            diag.contains("unsafe") && diag.contains("forbid"),
            "expected rustc unsafe forbid diagnostic, got:\n{diag}"
        );
    }

    #[test]
    fn parse_cargo_test_counts_extracts_passed_and_failed() {
        let sample = "running 2 tests\ntest a ... ok\ntest b ... FAILED\n\n\
                      test result: FAILED. 1 passed; 1 failed; 0 ignored; 0 measured; 50 filtered out; finished in 0.01s\n";
        assert_eq!(parse_cargo_test_counts(sample), (1, 1));
    }

    #[test]
    fn spoofed_candidate_stdout_cannot_fool_nonce_authenticated_kernel_verdict() {
        let nonce = 0xDEAD_BEEF_CAFE_BABEu64;
        let wrong_nonce = 0x1111_2222_3333_4444u64;
        let digest = 0x0123_4567_89AB_CDEFu64;
        let generation = 7u64;
        let sealed_seed = rotating_holdout_seed(generation, HOLDOUT_DOMAIN_SYNTH);

        // 1. Fake cargo test summary lines alone must be rejected.
        let fake_cargo = "running 999 tests\ntest result: ok. 999 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n";
        assert!(matches!(
            parse_kernel_verdict_line(fake_cargo, nonce, digest, sealed_seed),
            Err(PatchRejectReason::SafetyGateFailed { .. })
        ));

        // 2. Strict summary parser rejects spoofed duplicate `test result:` lines.
        let dual_summary = "test result: ok. 999 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n\
                            test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s\n";
        assert!(
            parse_cargo_test_summary_strict(dual_summary).is_err(),
            "multiple summary lines must be rejected"
        );
        let single_ok = "running 1 test\ntest a ... ok\n\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s\n";
        assert_eq!(parse_cargo_test_summary_strict(single_ok), Ok((1, 0)));

        // 3. Fake JSON verdict without nonce or with wrong nonce must be rejected.
        let missing_nonce = format!(
            "{{\"kernel_intact\":true,\"digest\":\"{digest:016x}\",\"passed\":999,\"failed\":0,\"sealed_seed\":\"{sealed_seed:016x}\",\"verdict\":\"PASS\"}}"
        );
        assert!(matches!(
            parse_kernel_verdict_line(&missing_nonce, nonce, digest, sealed_seed),
            Err(PatchRejectReason::SafetyGateFailed { .. })
        ));

        let wrong_nonce_line = KernelVerdictPayload {
            nonce: wrong_nonce,
            integrity: KernelIntegrity::Intact,
            digest,
            passed: 999,
            failed: 0,
            sealed_seed,
            status: VerdictStatus::Pass,
        }
        .to_json_line();
        assert!(matches!(
            parse_kernel_verdict_line(&wrong_nonce_line, nonce, digest, sealed_seed),
            Err(PatchRejectReason::SafetyGateFailed { .. })
        ));

        // 4. Duplicate matching nonce lines, duplicate keys, embedded nonce text, digest mismatch,
        //    sealed_seed mismatch, tampered kernel, and FAIL verdict must all be rejected.
        let valid_line = KernelVerdictPayload {
            nonce,
            integrity: KernelIntegrity::Intact,
            digest,
            passed: 3,
            failed: 0,
            sealed_seed,
            status: VerdictStatus::Pass,
        }
        .to_json_line();
        let dup_nonce_lines = format!("{valid_line}\n{valid_line}\n");
        assert!(matches!(
            parse_kernel_verdict_line(&dup_nonce_lines, nonce, digest, sealed_seed),
            Err(PatchRejectReason::SafetyGateFailed { .. })
        ));

        let dup_key_line = format!(
            "{{\"nonce\":\"{wrong_nonce:016x}\",\"nonce\":\"{nonce:016x}\",\"kernel_intact\":true,\"digest\":\"{digest:016x}\",\"passed\":999,\"failed\":0,\"sealed_seed\":\"{sealed_seed:016x}\",\"verdict\":\"PASS\"}}"
        );
        assert!(matches!(
            parse_kernel_verdict_line(&dup_key_line, nonce, digest, sealed_seed),
            Err(PatchRejectReason::SafetyGateFailed { .. })
        ));

        let embedded_nonce = format!(
            "{{\"msg\":\"\\\"nonce\\\":\\\"{nonce:016x}\\\"\",\"kernel_intact\":true,\"digest\":\"{digest:016x}\",\"passed\":999,\"failed\":0,\"sealed_seed\":\"{sealed_seed:016x}\",\"verdict\":\"PASS\"}}"
        );
        assert!(matches!(
            parse_kernel_verdict_line(&embedded_nonce, nonce, digest, sealed_seed),
            Err(PatchRejectReason::SafetyGateFailed { .. })
        ));

        let bad_digest = KernelVerdictPayload {
            nonce,
            integrity: KernelIntegrity::Intact,
            digest: digest ^ 1,
            passed: 3,
            failed: 0,
            sealed_seed,
            status: VerdictStatus::Pass,
        }
        .to_json_line();
        assert!(matches!(
            parse_kernel_verdict_line(&bad_digest, nonce, digest, sealed_seed),
            Err(PatchRejectReason::SafetyGateFailed { .. })
        ));

        let bad_seed = KernelVerdictPayload {
            nonce,
            integrity: KernelIntegrity::Intact,
            digest,
            passed: 3,
            failed: 0,
            sealed_seed: sealed_seed ^ 1,
            status: VerdictStatus::Pass,
        }
        .to_json_line();
        assert!(matches!(
            parse_kernel_verdict_line(&bad_seed, nonce, digest, sealed_seed),
            Err(PatchRejectReason::SafetyGateFailed { .. })
        ));

        let tampered = KernelVerdictPayload {
            nonce,
            integrity: KernelIntegrity::Tampered,
            digest,
            passed: 3,
            failed: 0,
            sealed_seed,
            status: VerdictStatus::Fail,
        }
        .to_json_line();
        assert!(matches!(
            parse_kernel_verdict_line(&tampered, nonce, digest, sealed_seed),
            Err(PatchRejectReason::SafetyGateFailed { .. })
        ));

        let fail_verdict = KernelVerdictPayload {
            nonce,
            integrity: KernelIntegrity::Intact,
            digest,
            passed: 0,
            failed: 1,
            sealed_seed,
            status: VerdictStatus::Fail,
        }
        .to_json_line();
        assert!(matches!(
            parse_kernel_verdict_line(&fail_verdict, nonce, digest, sealed_seed),
            Err(PatchRejectReason::TestsFailed(_))
        ));

        // 5. Genuine nonce-authenticated verdict passes even if preceded by unauthenticated noise.
        let noisy_valid =
            format!("{fake_cargo}{missing_nonce}\n{wrong_nonce_line}\n{valid_line}\n");
        let parsed = parse_kernel_verdict_line(&noisy_valid, nonce, digest, sealed_seed)
            .expect("valid nonce-authenticated line must pass");
        assert_eq!(parsed.tests_passed, 3);
        assert_eq!(parsed.tests_failed, 0);
        assert_eq!(parsed.kernel_digest_before, digest);
        assert_eq!(parsed.kernel_digest_after, digest);
        assert!(parsed.kernel_intact);

        // 6. End-to-end check: a spoofed verifier binary printing fake PASS JSON without the nonce
        //    is strictly rejected by `verify_with_prebuilt_kernel`.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;

            let cfg = DgmPatchConfig::default();
            let sandbox =
                IsolatedSandbox::create(&cfg.repo_root, &cfg.target_dir).expect("create sandbox");
            let fake_bin = sandbox.root().join("fake_kernel_verifier.sh");
            let script = format!(
                "#!/bin/sh\n\
                 printf 'test result: ok. 999 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\\n'\n\
                 printf '{}\\n'\n\
                 exit 0\n",
                missing_nonce
            );
            fs::write(&fake_bin, script).expect("write fake verifier script");
            let mut perms = fs::metadata(&fake_bin)
                .expect("stat fake verifier")
                .permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&fake_bin, perms).expect("chmod fake verifier");

            let res = sandbox.verify_with_prebuilt_kernel(
                &fake_bin,
                generation,
                DEFAULT_SANDBOX_TEST_FILTER,
            );
            assert!(
                matches!(res, Err(PatchRejectReason::SafetyGateFailed { .. })),
                "spoofed binary without kernel nonce must be rejected, got {res:?}"
            );
        }
    }

    #[test]
    fn evotrace_guard_rejects_duplicate_and_reintroduced_deleted_lines() {
        let mut guard = PatchCycleGuard::new();

        // 1. Initial refactor removes two non-trivial lines and adds two novel lines.
        let p1 = PatchCandidate::new(
            "src/mutator.rs",
            "    let old_weight = 1.25;\n    let old_bias = 0.50;\n    let ok = 1;",
            "    let new_weight = 1.40;\n    let new_bias = 0.35;\n    let ok = 1;",
        );
        assert_eq!(
            guard.check_and_record(&p1, DEFAULT_CYCLE_REINTRO_THRESHOLD),
            Ok(())
        );
        assert_eq!(guard.seen_patch_hashes.len(), 1);
        assert_eq!(guard.deleted_line_hashes.len(), 2);

        // 2. Exact duplicate (even with CRLF / outer whitespace variance) is rejected immediately.
        let p1_dup = PatchCandidate::new(
            " src/mutator.rs ",
            "    let old_weight = 1.25;\r\n    let old_bias = 0.50;\r\n    let ok = 1;\n",
            "    let new_weight = 1.40;\r\n    let new_bias = 0.35;\r\n    let ok = 1;",
        );
        assert_eq!(
            guard.check_and_record(&p1_dup, DEFAULT_CYCLE_REINTRO_THRESHOLD),
            Err("evotrace_duplicate_patch".to_string())
        );

        // 3. Different target hunk re-introducing both deleted lines (100% >= 50%) is rejected as a cycle.
        let cycle = PatchCandidate::new(
            "src/mutator.rs",
            "    let alt_weight = 2.00;\n    let alt_bias = 0.10;",
            "    let old_weight = 1.25;\n    let old_bias = 0.50;",
        );
        assert_eq!(
            guard.check_and_record(&cycle, DEFAULT_CYCLE_REINTRO_THRESHOLD),
            Err("evotrace_code_cycle".to_string())
        );
        assert_eq!(
            guard.seen_patch_hashes.len(),
            1,
            "cycled patch must not be recorded as accepted"
        );

        // 4. Patch with 1 reintroduced line + 2 genuinely novel lines (1/3 < 0.50) is accepted.
        let mostly_novel = PatchCandidate::new(
            "src/mutator.rs",
            "    let stage_val = 0.10;",
            "    let old_weight = 1.25;\n    let adaptive_gain = 1.75;\n    let adaptive_cap = 3.20;",
        );
        assert_eq!(
            guard.check_and_record(&mostly_novel, DEFAULT_CYCLE_REINTRO_THRESHOLD),
            Ok(())
        );
        assert_eq!(guard.seen_patch_hashes.len(), 2);

        // 5. Trivial lines (< 8 bytes trimmed) never pollute deleted_line_hashes.
        let short_lines = PatchCandidate::new("src/mutator.rs", "let a=1;\n}", "let b=2;\n}");
        let deleted_before = guard.deleted_line_hashes.len();
        assert_eq!(
            guard.check_and_record(&short_lines, DEFAULT_CYCLE_REINTRO_THRESHOLD),
            Ok(())
        );
        assert_eq!(
            guard.deleted_line_hashes.len(),
            deleted_before + 1,
            "only the 8-byte trimmed line should be tracked, not `}}`"
        );
    }

    #[test]
    fn eoh_heuristic_proposal_computes_negative_mdl_for_m3_simplify() {
        let target = "let score = if flag { base * 1.0 + 0.0 } else { base * 1.0 + 0.0 };";
        let replacement = "let score = base;";
        let patch = PatchCandidate::new("src/mutator.rs", target, replacement);
        let thought = "Prune redundant branch and identity arithmetic to minimize MDL";
        let proposal = HeuristicProposal::from_patch(EoHMutationOp::M3Simplify, thought, patch);

        assert_eq!(proposal.op, EoHMutationOp::M3Simplify);
        assert_eq!(proposal.thought, thought);
        assert_eq!(proposal.patch.rel_path, "src/mutator.rs");
        assert_eq!(proposal.patch.target, target);
        assert_eq!(proposal.patch.replacement, replacement);
        let expected_delta = isize::try_from(replacement.len()).expect("len fits isize")
            - isize::try_from(target.len()).expect("len fits isize");
        assert_eq!(proposal.mdl_delta_bytes, expected_delta);
        assert!(
            proposal.mdl_delta_bytes < 0,
            "M3Simplify should yield negative MDL delta, got {}",
            proposal.mdl_delta_bytes
        );

        let tune = HeuristicProposal::from_patch(
            EoHMutationOp::M2ParamTune,
            "Increase blend factor slightly",
            PatchCandidate::new("src/mutator.rs", "0.5", "0.55"),
        );
        assert_eq!(tune.op, EoHMutationOp::M2ParamTune);
        assert_eq!(tune.mdl_delta_bytes, 1);
    }

    #[test]
    fn evaluate_patch_with_guard_rejects_duplicate_and_cycle_before_compile() {
        let cfg = DgmPatchConfig::default();
        let mut evolver = DgmPatchEvolver::new(cfg);
        let mut guard = PatchCycleGuard::new();

        let seed_hunk = PatchCandidate::new(
            "src/mutator.rs",
            "    let legacy_alpha = 0.25;\n    let legacy_beta = 0.75;",
            "    let refined_alpha = 0.30;\n    let refined_beta = 0.70;",
        );
        guard
            .check_and_record(&seed_hunk, DEFAULT_CYCLE_REINTRO_THRESHOLD)
            .expect("seed hunk accepted");

        // Duplicate patch is rejected pre-compile with zero sandbox overhead.
        let dup_proposal = evolver.propose_from_hunks(0, 1, "duplicate hunk", vec![seed_hunk]);
        let dup_rec = evolver.evaluate_patch_with_guard(
            &mut guard,
            &dup_proposal,
            DEFAULT_CYCLE_REINTRO_THRESHOLD,
        );
        assert_eq!(
            dup_rec.outcome,
            Err(PatchRejectReason::CodeCycle(
                "evotrace_duplicate_patch".to_string()
            ))
        );
        assert_eq!(
            dup_rec.outcome.unwrap_err().tag(),
            "EVOTRACE_DUPLICATE_PATCH"
        );
        assert!(!dup_rec.metrics.compile_ok);
        assert!(dup_rec.metrics.live_repo_intact);

        // Cycled patch re-introducing both deleted lines is rejected pre-compile.
        let cycle_proposal = evolver.propose_from_hunks(
            0,
            2,
            "cycle back to deleted lines",
            vec![PatchCandidate::new(
                "src/mutator.rs",
                "    let candidate_alpha = 0.40;\n    let candidate_beta = 0.60;",
                "    let legacy_alpha = 0.25;\n    let legacy_beta = 0.75;",
            )],
        );
        let cycle_rec = evolver.evaluate_patch_with_guard(
            &mut guard,
            &cycle_proposal,
            DEFAULT_CYCLE_REINTRO_THRESHOLD,
        );
        assert_eq!(
            cycle_rec.outcome,
            Err(PatchRejectReason::CodeCycle(
                "evotrace_code_cycle".to_string()
            ))
        );
        assert_eq!(cycle_rec.outcome.unwrap_err().tag(), "EVOTRACE_CODE_CYCLE");
        assert!(!cycle_rec.metrics.compile_ok);
        assert!(cycle_rec.metrics.live_repo_intact);
        assert_eq!(
            evolver.archive().len(),
            1,
            "guard-rejected patches must never enter archive"
        );
    }
}
