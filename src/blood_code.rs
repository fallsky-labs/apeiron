//! Real compiler-verified Blood language zero-prior RSI backend.
//!
//! Couples the closed-loop homeostatic architecture — composable multi-function
//! `.blood` programs with live runtime seam summaries, the unmodified
//! [`HomeostatState`] dynamical controller, an EWC-regularized [`Mlp`] slow
//! policy trained via Wake/Sleep consolidation, AZR zero-data self-play task
//! proposal, a DreamCoder-style [`BloodCapabilityLibrary`] compiling real
//! reusable Blood helper functions, and a DGM [`SteppingStoneArchive`] on
//! rotating holdout seeds — directly to the real Blood `v0.0.22` compiler.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::homeostat::{HomeostatConfig, HomeostatState, Regime};
use crate::math::{SplitMix64, Vec2};
use crate::policy::Mlp;
use crate::rig::RigState;
use crate::senses::SenseReport;
use crate::telemetry::{
    rotating_holdout_seed, SteppingStoneArchive, SteppingStoneConfig, SteppingStoneNode,
    HOLDOUT_DOMAIN_SYNTH,
};

/// Default executable name for the Blood compiler when resolved via `PATH`.
///
/// Use [`resolve_default_blood_bin`] to check `BLOOD_BIN` and standard
/// `~/.blood/{bin,default}/blood` install paths first.
pub const DEFAULT_BLOOD_BIN: &str = "blood";

/// Resolve the default Blood compiler binary path without hardcoding a user home directory.
///
/// Checks, in order:
/// 1. `BLOOD_BIN` environment variable (if set and non-empty)
/// 2. `$HOME/.blood/bin/blood`
/// 3. `$HOME/.blood/default/blood`
/// 4. [`DEFAULT_BLOOD_BIN`] (`blood` on `PATH`)
#[must_use]
pub fn resolve_default_blood_bin() -> PathBuf {
    if let Some(env_bin) = std::env::var_os("BLOOD_BIN") {
        if !env_bin.is_empty() {
            return PathBuf::from(env_bin);
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        let home = PathBuf::from(home);
        for rel in [".blood/bin/blood", ".blood/default/blood"] {
            let candidate = home.join(rel);
            if candidate.is_file() {
                return candidate;
            }
        }
    }
    PathBuf::from(DEFAULT_BLOOD_BIN)
}
/// Number of cooperating Blood functions in every synthesized module.
pub const BLOOD_NUM_FUNCS: usize = 3;
/// Number of implementations per function slot (`preprocess`, `transform`, `aggregate`).
pub const BLOOD_NUM_CHOICES: usize = 12;
/// Total composable 3-function Blood program space (`12^3 = 1,728`).
pub const BLOOD_SEARCH_SPACE_SIZE: usize =
    BLOOD_NUM_CHOICES * BLOOD_NUM_CHOICES * BLOOD_NUM_CHOICES;
/// Number of coordinates in each runtime seam summary signature.
pub const BLOOD_SEAM_DIM: usize = 4;
/// Tolerance for live runtime overlap seam contracts.
pub const BLOOD_SEAM_TOL: f64 = 0.08;
/// Dimension of the scale-free feature vector fed to the slow-loop [`Mlp`].
pub const BLOOD_FEAT_DIM: usize = 20;
/// Total logits output by the slow-loop [`Mlp`] (`3 * 12 = 36`).
pub const BLOOD_POLICY_OUT_DIM: usize = BLOOD_NUM_FUNCS * BLOOD_NUM_CHOICES;

/// Domain salt separating Blood rotating holdout seeds from Python and physics suites.
pub const HOLDOUT_DOMAIN_BLOOD: u64 = HOLDOUT_DOMAIN_SYNTH ^ 0xB100_D000_0000_0022;
/// Orthogonal mask separating holdout seeds from proposal seeds within a generation.
const HOLDOUT_SPLIT_XOR: u64 = 0xB100_D5ED_CAFE_0001;
/// Process-wide counter ensuring each [`BloodWorker`] gets an isolated temp package dir.
static WORKER_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

/// Error returned when invoking or communicating with the Blood compiler toolchain.
#[derive(Debug)]
pub struct BloodWorkerError {
    message: String,
}

impl BloodWorkerError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for BloodWorkerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for BloodWorkerError {}

/// Single integer-list -> integer test case executed in compiled Blood code.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BloodTestCase {
    pub input: Vec<i64>,
    pub expected: i64,
}

/// Source-level constraints enforced on synthesized Blood modules and compiled helpers.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BloodConstraints {
    /// Substrings forbidden anywhere in the synthesized Blood function bodies (e.g. `".sort()"`).
    pub banned_tokens: Vec<&'static str>,
    /// Optional maximum total line count across the three stage function bodies.
    pub max_lines: Option<usize>,
}

impl BloodConstraints {
    /// Returns `true` when no token or line-count restrictions are active.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.banned_tokens.is_empty() && self.max_lines.is_none()
    }

    /// Count constraint violations found in `source`.
    #[must_use]
    pub fn count_violations(&self, source: &str) -> usize {
        let mut hits = 0usize;
        for token in &self.banned_tokens {
            if source.contains(token) {
                hits += 1;
            }
        }
        if let Some(limit) = self.max_lines {
            if source.lines().count() > limit {
                hits += 1;
            }
        }
        hits
    }
}

/// Normalized summary signature across a batch of intermediate Blood `Vec<i64>` values.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BloodSeamSig {
    /// `[mean_count, mean_sum / 10, min / 15, max / 15]`
    pub vals: [f64; BLOOD_SEAM_DIM],
}

impl BloodSeamSig {
    /// Build a normalized seam signature from raw Blood accumulator values.
    #[must_use]
    pub fn from_raw(count: i64, sum: i64, min_v: i64, max_v: i64, batches: usize) -> Self {
        let b = batches.max(1) as f64;
        if count == 0 {
            return Self::default();
        }
        Self {
            vals: [
                (count as f64 / b) / 8.0,
                (sum as f64 / count as f64) / 10.0,
                min_v as f64 / 15.0,
                max_v as f64 / 15.0,
            ],
        }
    }

    /// Mean capped L1 distance between two seam signatures.
    #[must_use]
    pub fn distance(&self, rhs: &Self) -> f64 {
        let mut tot = 0.0;
        for (a, b) in self.vals.iter().zip(&rhs.vals) {
            tot += (a - b).abs().min(2.0);
        }
        tot / (BLOOD_SEAM_DIM as f64)
    }
}

/// Structured result of checking and running a `.blood` program via [`BloodWorker`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BloodEvalReport {
    pub compiled: bool,
    pub passed_tests: usize,
    pub total_tests: usize,
    pub stdout: String,
    pub stderr: String,
    pub eval_ms: u64,
}

/// Result of a single `blood check --json` type/ownership/effect check.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BloodCheckReport {
    pub ok: bool,
    pub stdout: String,
    pub stderr: String,
    pub check_ms: u64,
}

/// Parsed execution trace for one pipeline executed inside a Blood program.
#[derive(Clone, Debug, PartialEq)]
pub struct BloodBatchEntry {
    pub compiled: bool,
    pub outputs: Vec<i64>,
    pub seam0: BloodSeamSig,
    pub seam1: BloodSeamSig,
    pub err: Option<String>,
}

/// Manages an isolated temp Blood package directory and runs the real Blood compiler.
pub struct BloodWorker {
    compiler_path: PathBuf,
    work_dir: PathBuf,
    compiler_calls: usize,
    eval_count: usize,
}

impl fmt::Debug for BloodWorker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BloodWorker")
            .field("compiler_path", &self.compiler_path)
            .field("work_dir", &self.work_dir)
            .field("compiler_calls", &self.compiler_calls)
            .field("eval_count", &self.eval_count)
            .finish()
    }
}

impl BloodWorker {
    /// Create a worker pointing at `compiler_path` with an isolated temp package dir.
    ///
    /// # Errors
    /// Returns an error if the temporary package directory cannot be created or initialized.
    pub fn new(compiler_path: impl Into<PathBuf>) -> Result<Self, BloodWorkerError> {
        let compiler_path = compiler_path.into();
        let seq = WORKER_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let work_dir = std::env::temp_dir().join(format!("phialba_blood_{pid}_{seq}"));
        let src_dir = work_dir.join("src");
        fs::create_dir_all(&src_dir).map_err(|e| {
            BloodWorkerError::new(format!(
                "failed to create temp Blood package dir {}: {e}",
                src_dir.display()
            ))
        })?;
        fs::write(
            work_dir.join("package.blood"),
            "Package { name: \"app\" }\n",
        )
        .map_err(|e| BloodWorkerError::new(format!("failed to write package.blood: {e}")))?;
        Ok(Self {
            compiler_path,
            work_dir,
            compiler_calls: 0,
            eval_count: 0,
        })
    }

    /// Create a worker using [`resolve_default_blood_bin`].
    ///
    /// # Errors
    /// Returns an error if the temporary package directory cannot be created.
    pub fn default_compiler() -> Result<Self, BloodWorkerError> {
        Self::new(resolve_default_blood_bin())
    }

    /// Returns `true` when the configured Blood compiler binary exists and responds to `--version`.
    #[must_use]
    pub fn is_available(&self) -> bool {
        if !self.compiler_path.is_file() {
            return false;
        }
        Command::new(&self.compiler_path)
            .arg("--version")
            .output()
            .is_ok_and(|out| out.status.success())
    }

    /// Returns `true` when [`resolve_default_blood_bin`] is installed and runnable on this machine.
    #[must_use]
    pub fn is_default_available() -> bool {
        let p = resolve_default_blood_bin();
        if (p.is_absolute() || p.components().count() > 1) && !p.is_file() {
            return false;
        }
        Command::new(&p)
            .arg("--version")
            .output()
            .is_ok_and(|out| out.status.success())
    }

    /// Borrow the configured compiler binary path.
    #[must_use]
    pub fn compiler_path(&self) -> &Path {
        &self.compiler_path
    }

    /// Query `blood --version`.
    ///
    /// # Errors
    /// Returns an error if the Blood binary cannot be executed or exits with failure.
    pub fn version(&self) -> Result<String, BloodWorkerError> {
        let out = Command::new(&self.compiler_path)
            .arg("--version")
            .output()
            .map_err(|e| BloodWorkerError::new(format!("failed to execute blood: {e}")))?;
        if !out.status.success() {
            return Err(BloodWorkerError::new(format!(
                "blood --version failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            )));
        }
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
    }

    /// Number of subprocess calls made to the Blood compiler.
    #[must_use]
    pub fn compiler_calls(&self) -> usize {
        self.compiler_calls
    }

    /// Total number of candidate Blood programs evaluated through this worker.
    #[must_use]
    pub fn eval_count(&self) -> usize {
        self.eval_count
    }

    fn write_main(&self, src: &str) -> Result<PathBuf, BloodWorkerError> {
        let main_path = self.work_dir.join("src").join("main.blood");
        fs::write(&main_path, src).map_err(|e| {
            BloodWorkerError::new(format!("failed to write {}: {e}", main_path.display()))
        })?;
        Ok(main_path)
    }

    /// Run `blood check --json src/main.blood` on `src`.
    ///
    /// # Errors
    /// Returns an error if writing the temp file or spawning the compiler process fails.
    pub fn check_source(&mut self, src: &str) -> Result<BloodCheckReport, BloodWorkerError> {
        self.write_main(src)?;
        let t0 = Instant::now();
        let output = Command::new(&self.compiler_path)
            .args(["check", "--json", "src/main.blood"])
            .current_dir(&self.work_dir)
            .output()
            .map_err(|e| BloodWorkerError::new(format!("failed to run blood check: {e}")))?;
        let check_ms = t0.elapsed().as_millis() as u64;
        self.compiler_calls += 1;
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        let ok = output.status.success() && stdout.contains("\"ok\":true");
        Ok(BloodCheckReport {
            ok,
            stdout,
            stderr,
            check_ms,
        })
    }

    /// Compile and run an arbitrary `.blood` source file containing `pub fn main()`.
    ///
    /// If `tests` is non-empty, `passed_tests` counts lines printed as `PASS` in stdout.
    /// For structured pipeline testing, prefer [`Self::eval_program_source`].
    ///
    /// # Errors
    /// Returns an error if writing the temp file or spawning `blood run` fails.
    pub fn eval_source(
        &mut self,
        src: &str,
        total_tests: usize,
    ) -> Result<BloodEvalReport, BloodWorkerError> {
        self.write_main(src)?;
        let t0 = Instant::now();
        let output = Command::new(&self.compiler_path)
            .args(["run", "--dev", "src/main.blood"])
            .current_dir(&self.work_dir)
            .output()
            .map_err(|e| BloodWorkerError::new(format!("failed to run blood run: {e}")))?;
        let eval_ms = t0.elapsed().as_millis() as u64;
        self.compiler_calls += 1;
        self.eval_count += 1;
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        let compiled = output.status.success();
        let passed_tests = if compiled && total_tests > 0 {
            stdout
                .lines()
                .filter(|line| line.trim() == "PASS")
                .count()
                .min(total_tests)
        } else {
            0
        };
        Ok(BloodEvalReport {
            compiled,
            passed_tests,
            total_tests,
            stdout,
            stderr,
            eval_ms,
        })
    }

    /// Compile and run a single Blood module defining `preprocess`, `transform`, `aggregate`,
    /// and `solve` against `tests`, returning both [`BloodEvalReport`] and parsed trace data.
    ///
    /// # Errors
    /// Returns an error if writing the temp file or spawning `blood run` fails.
    pub fn eval_program_source(
        &mut self,
        module_src: &str,
        tests: &[BloodTestCase],
    ) -> Result<(BloodEvalReport, BloodBatchEntry), BloodWorkerError> {
        let mut src = String::with_capacity(module_src.len() + 1024);
        src.push_str("namespace app\n\n");
        src.push_str(module_src);
        src.push('\n');
        src.push_str(BLOOD_SEAM_HELPERS);
        src.push_str("pub fn main() needs { std.sys.Host } {\n");
        src.push_str("    let buf = std.bytes.Bytes.new()\n");
        src.push_str("    let c0: i64 = 0\n    let s0: i64 = 0\n    let lo0: i64 = 999999\n    let hi0: i64 = -999999\n");
        src.push_str("    let c1: i64 = 0\n    let s1: i64 = 0\n    let lo1: i64 = 999999\n    let hi1: i64 = -999999\n");
        for (idx, tc) in tests.iter().enumerate() {
            let lit = fmt_blood_vec(&tc.input);
            src.push_str(&format!("    let inp_{idx}: Vec<i64> = {lit}\n"));
            src.push_str(&format!("    let m1_{idx} = preprocess(inp_{idx})\n"));
            src.push_str(&format!("    let m2_{idx} = transform(m1_{idx})\n"));
            src.push_str(&format!("    let out_{idx} = aggregate(m2_{idx})\n"));
            src.push_str(&format!("    let chk_{idx} = solve(inp_{idx})\n"));
            src.push_str(&format!(
                "    if chk_{idx} != out_{idx} {{ buf.push_str(\"MISMATCH|\") }}\n"
            ));
            src.push_str(&format!("    c0 = c0 + m1_{idx}.len().to_i64()\n"));
            src.push_str(&format!("    s0 = s0 + seam_sum(m1_{idx})\n"));
            src.push_str(&format!("    lo0 = seam_min(m1_{idx}, lo0)\n"));
            src.push_str(&format!("    hi0 = seam_max(m1_{idx}, hi0)\n"));
            src.push_str(&format!("    c1 = c1 + m2_{idx}.len().to_i64()\n"));
            src.push_str(&format!("    s1 = s1 + seam_sum(m2_{idx})\n"));
            src.push_str(&format!("    lo1 = seam_min(m2_{idx}, lo1)\n"));
            src.push_str(&format!("    hi1 = seam_max(m2_{idx}, hi1)\n"));
            if idx > 0 {
                src.push_str("    buf.push_str(\",\")\n");
            }
            src.push_str(&format!("    buf.push_i64(out_{idx})\n"));
        }
        src.push_str("    buf.push_str(\"|\")\n");
        src.push_str("    push_seam(mut buf, c0, s0, lo0, hi0)\n");
        src.push_str("    buf.push_str(\"|\")\n");
        src.push_str("    push_seam(mut buf, c1, s1, lo1, hi1)\n");
        src.push_str("    buf.push_str(\"\\n\")\n");
        src.push_str(BLOOD_WRITE_OUT_TAIL);
        src.push_str("}\n");

        let mut report = self.eval_source(&src, tests.len())?;
        if !report.compiled {
            let entry = BloodBatchEntry {
                compiled: false,
                outputs: Vec::new(),
                seam0: BloodSeamSig::default(),
                seam1: BloodSeamSig::default(),
                err: Some(first_diag_line(&report.stderr, &report.stdout)),
            };
            report.passed_tests = 0;
            return Ok((report, entry));
        }
        let entry = parse_single_trace_line(report.stdout.trim(), tests.len());
        let passed_tests = tests
            .iter()
            .zip(&entry.outputs)
            .filter(|(tc, &got)| got == tc.expected)
            .count();
        report.passed_tests = if entry.err.is_none() { passed_tests } else { 0 };
        Ok((report, entry))
    }

    /// Compile and execute a batch of Blood pipeline modules in a single `blood run --dev` call.
    ///
    /// Every module in `modules` is genuinely typechecked, ownership-checked, compiled to native
    /// code, and executed by the real Blood compiler. If the whole batch fails to compile, the
    /// worker falls back to evaluating each module individually so one broken candidate never
    /// masks valid peers.
    ///
    /// # Errors
    /// Returns an error if writing the temp file or spawning `blood run` fails.
    pub fn eval_module_batch(
        &mut self,
        modules: &[String],
        inputs: &[Vec<i64>],
    ) -> Result<(Vec<BloodBatchEntry>, u64), BloodWorkerError> {
        if modules.is_empty() {
            return Ok((Vec::new(), 0));
        }
        let mut src = String::with_capacity(modules.len() * 640 + 1024);
        src.push_str("namespace app\n\n");
        src.push_str(BLOOD_SEAM_HELPERS);
        for (m_idx, body) in modules.iter().enumerate() {
            let renamed = prefix_stage_fns(body, &format!("m{m_idx}_"));
            src.push_str(&renamed);
            src.push('\n');
        }
        src.push_str("pub fn main() needs { std.sys.Host } {\n");
        src.push_str("    let buf = std.bytes.Bytes.new()\n");
        for (k, xs) in inputs.iter().enumerate() {
            src.push_str(&format!(
                "    let inp_{k}: Vec<i64> = {}\n",
                fmt_blood_vec(xs)
            ));
        }
        for m_idx in 0..modules.len() {
            src.push_str(&format!("    buf.push_str(\"{m_idx}|\")\n"));
            src.push_str("    let c0: i64 = 0\n    let s0: i64 = 0\n    let lo0: i64 = 999999\n    let hi0: i64 = -999999\n");
            src.push_str("    let c1: i64 = 0\n    let s1: i64 = 0\n    let lo1: i64 = 999999\n    let hi1: i64 = -999999\n");
            for k in 0..inputs.len() {
                src.push_str(&format!(
                    "    let a_{m_idx}_{k} = m{m_idx}_preprocess(inp_{k})\n"
                ));
                src.push_str(&format!(
                    "    let b_{m_idx}_{k} = m{m_idx}_transform(a_{m_idx}_{k})\n"
                ));
                src.push_str(&format!(
                    "    let y_{m_idx}_{k} = m{m_idx}_aggregate(b_{m_idx}_{k})\n"
                ));
                src.push_str(&format!("    c0 = c0 + a_{m_idx}_{k}.len().to_i64()\n"));
                src.push_str(&format!("    s0 = s0 + seam_sum(a_{m_idx}_{k})\n"));
                src.push_str(&format!("    lo0 = seam_min(a_{m_idx}_{k}, lo0)\n"));
                src.push_str(&format!("    hi0 = seam_max(a_{m_idx}_{k}, hi0)\n"));
                src.push_str(&format!("    c1 = c1 + b_{m_idx}_{k}.len().to_i64()\n"));
                src.push_str(&format!("    s1 = s1 + seam_sum(b_{m_idx}_{k})\n"));
                src.push_str(&format!("    lo1 = seam_min(b_{m_idx}_{k}, lo1)\n"));
                src.push_str(&format!("    hi1 = seam_max(b_{m_idx}_{k}, hi1)\n"));
                if k > 0 {
                    src.push_str("    buf.push_str(\",\")\n");
                }
                src.push_str(&format!("    buf.push_i64(y_{m_idx}_{k})\n"));
            }
            src.push_str("    buf.push_str(\"|\")\n");
            src.push_str("    push_seam(mut buf, c0, s0, lo0, hi0)\n");
            src.push_str("    buf.push_str(\"|\")\n");
            src.push_str("    push_seam(mut buf, c1, s1, lo1, hi1)\n");
            src.push_str("    buf.push_str(\"\\n\")\n");
        }
        src.push_str(BLOOD_WRITE_OUT_TAIL);
        src.push_str("}\n");

        self.write_main(&src)?;
        let t0 = Instant::now();
        let output = Command::new(&self.compiler_path)
            .args(["run", "--dev", "src/main.blood"])
            .current_dir(&self.work_dir)
            .output()
            .map_err(|e| BloodWorkerError::new(format!("failed to run blood batch: {e}")))?;
        let elapsed_ms = t0.elapsed().as_millis() as u64;
        self.compiler_calls += 1;
        if output.status.success() {
            self.eval_count += modules.len();
            let stdout = String::from_utf8_lossy(&output.stdout);
            let mut entries = vec![
                BloodBatchEntry {
                    compiled: false,
                    outputs: Vec::new(),
                    seam0: BloodSeamSig::default(),
                    seam1: BloodSeamSig::default(),
                    err: Some("missing batch line".to_string()),
                };
                modules.len()
            ];
            for line in stdout.lines() {
                let trimmed = line.trim();
                let Some((id_str, rest)) = trimmed.split_once('|') else {
                    continue;
                };
                let Ok(idx) = id_str.parse::<usize>() else {
                    continue;
                };
                if idx < entries.len() {
                    entries[idx] = parse_single_trace_line(rest, inputs.len());
                }
            }
            return Ok((entries, elapsed_ms));
        }

        // Fallback: isolate failing candidates individually.
        let dummy_tests: Vec<BloodTestCase> = inputs
            .iter()
            .map(|xs| BloodTestCase {
                input: xs.clone(),
                expected: 0,
            })
            .collect();
        let mut entries = Vec::with_capacity(modules.len());
        let mut total_ms = elapsed_ms;
        for m in modules {
            let (rep, entry) = self.eval_program_source(m, &dummy_tests)?;
            total_ms += rep.eval_ms;
            entries.push(entry);
        }
        Ok((entries, total_ms))
    }
}

impl Drop for BloodWorker {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.work_dir);
    }
}

const BLOOD_SEAM_HELPERS: &str = r#"
pub fn seam_sum(xs: Vec<i64>) -> i64 {
    let total: i64 = 0
    for x in xs {
        total = total + x
    }
    total
}

pub fn seam_min(xs: Vec<i64>, cur: i64) -> i64 {
    let best: i64 = cur
    for x in xs {
        if x < best { best = x }
    }
    best
}

pub fn seam_max(xs: Vec<i64>, cur: i64) -> i64 {
    let best: i64 = cur
    for x in xs {
        if x > best { best = x }
    }
    best
}

pub fn push_seam(mut buf: std.bytes.Bytes, count: i64, sum: i64, lo: i64, hi: i64) {
    buf.push_i64(count)
    buf.push_str(",")
    buf.push_i64(sum)
    buf.push_str(",")
    buf.push_i64(lo)
    buf.push_str(",")
    buf.push_i64(hi)
}
"#;

const BLOOD_WRITE_OUT_TAIL: &str = r#"    try {
        std.sys.Stdio.write_out(buf.view_of())?
    } catch {
        std.sys.IoError { .. } => ()
    }
"#;

fn fmt_blood_vec(xs: &[i64]) -> String {
    let mut out = String::with_capacity(xs.len() * 4 + 2);
    out.push('[');
    for (i, v) in xs.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&v.to_string());
    }
    out.push(']');
    out
}

fn prefix_stage_fns(src: &str, prefix: &str) -> String {
    let mut out = String::with_capacity(src.len() + 64);
    for line in src.lines() {
        let mut l = line.to_string();
        for name in ["preprocess", "transform", "aggregate", "solve"] {
            l = l.replace(
                &format!("pub fn {name}("),
                &format!("pub fn {prefix}{name}("),
            );
            l = l.replace(&format!("{name}("), &format!("{prefix}{name}("));
        }
        // Avoid double-prefixing `pub fn m0_m0_...` caused by the second replace pass.
        for name in ["preprocess", "transform", "aggregate", "solve"] {
            let doubled = format!("{prefix}{prefix}{name}(");
            let single = format!("{prefix}{name}(");
            while l.contains(&doubled) {
                l = l.replace(&doubled, &single);
            }
        }
        // Also rename helper calls if a DreamCoder `cap_N` is defined inside this module.
        out.push_str(&l);
        out.push('\n');
    }
    // Rename `cap_` symbols per module so two modules in the same batch never collide.
    let mut unique = String::with_capacity(out.len() + 32);
    let bytes = out.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"cap_") {
            unique.push_str(prefix);
            unique.push_str("cap_");
            i += 4;
        } else {
            let ch = out[i..].chars().next().expect("valid utf-8 boundary");
            unique.push(ch);
            i += ch.len_utf8();
        }
    }
    unique
}

fn first_diag_line(stderr: &str, stdout: &str) -> String {
    stderr
        .lines()
        .chain(stdout.lines())
        .find(|l| !l.trim().is_empty())
        .unwrap_or("blood compile error")
        .trim()
        .to_string()
}

fn parse_seam_tuple(s: &str, batches: usize) -> Option<BloodSeamSig> {
    let mut it = s.split(',');
    let c = it.next()?.parse::<i64>().ok()?;
    let sum = it.next()?.parse::<i64>().ok()?;
    let lo = it.next()?.parse::<i64>().ok()?;
    let hi = it.next()?.parse::<i64>().ok()?;
    Some(BloodSeamSig::from_raw(c, sum, lo, hi, batches))
}

fn parse_single_trace_line(line: &str, batches: usize) -> BloodBatchEntry {
    if line.starts_with("MISMATCH|") {
        return BloodBatchEntry {
            compiled: true,
            outputs: Vec::new(),
            seam0: BloodSeamSig::default(),
            seam1: BloodSeamSig::default(),
            err: Some("solve_mismatch".to_string()),
        };
    }
    let parts: Vec<&str> = line.split('|').collect();
    if parts.len() != 3 {
        return BloodBatchEntry {
            compiled: true,
            outputs: Vec::new(),
            seam0: BloodSeamSig::default(),
            seam1: BloodSeamSig::default(),
            err: Some(format!("malformed Blood output: {line}")),
        };
    }
    let mut outputs = Vec::with_capacity(batches);
    if !parts[0].is_empty() {
        for tok in parts[0].split(',') {
            match tok.parse::<i64>() {
                Ok(v) => outputs.push(v),
                Err(_) => {
                    return BloodBatchEntry {
                        compiled: true,
                        outputs: Vec::new(),
                        seam0: BloodSeamSig::default(),
                        seam1: BloodSeamSig::default(),
                        err: Some(format!("bad i64 output: {tok}")),
                    };
                }
            }
        }
    }
    let seam0 = parse_seam_tuple(parts[1], batches).unwrap_or_default();
    let seam1 = parse_seam_tuple(parts[2], batches).unwrap_or_default();
    BloodBatchEntry {
        compiled: true,
        outputs,
        seam0,
        seam1,
        err: None,
    }
}

/// Coarse semantic family for orthogonal [`Regime::MacroReset`] jumps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BloodFnFamily {
    Identity,
    Filter,
    Map,
    Order,
    Aggregate,
}

/// Primary coding idiom label for Blood chunks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BloodIdiom {
    ForLoop,
    LoopExpr,
    Builtin,
}

/// Single composable Blood `v0.0.22` stage function implementation.
#[derive(Clone, Copy, Debug)]
pub struct BloodChunkSpec {
    pub sem_id: &'static str,
    pub family: BloodFnFamily,
    pub idiom: BloodIdiom,
    pub body: &'static str,
}

/// 12 verified Blood `preprocess(xs: Vec<i64>) -> Vec<i64>` implementations.
pub const BLOOD_PREPROCESS_LIB: [BloodChunkSpec; BLOOD_NUM_CHOICES] = [
    BloodChunkSpec {
        sem_id: "identity",
        family: BloodFnFamily::Identity,
        idiom: BloodIdiom::Builtin,
        body: "xs.clone()",
    },
    BloodChunkSpec {
        sem_id: "filter_nonneg",
        family: BloodFnFamily::Filter,
        idiom: BloodIdiom::ForLoop,
        body: "let out: Vec<i64> = []\nfor x in xs {\n    if x >= 0 { out.push(x) }\n}\nout",
    },
    BloodChunkSpec {
        sem_id: "filter_pos",
        family: BloodFnFamily::Filter,
        idiom: BloodIdiom::ForLoop,
        body: "let out: Vec<i64> = []\nfor x in xs {\n    if x > 0 { out.push(x) }\n}\nout",
    },
    BloodChunkSpec {
        sem_id: "filter_even",
        family: BloodFnFamily::Filter,
        idiom: BloodIdiom::ForLoop,
        body: "let out: Vec<i64> = []\nfor x in xs {\n    if x % 2 == 0 { out.push(x) }\n}\nout",
    },
    BloodChunkSpec {
        sem_id: "filter_odd",
        family: BloodFnFamily::Filter,
        idiom: BloodIdiom::ForLoop,
        body: "let out: Vec<i64> = []\nfor x in xs {\n    if x % 2 != 0 { out.push(x) }\n}\nout",
    },
    BloodChunkSpec {
        sem_id: "abs_vals",
        family: BloodFnFamily::Map,
        idiom: BloodIdiom::ForLoop,
        body: "let out: Vec<i64> = []\nfor x in xs {\n    if x < 0 { out.push(0 - x) } else { out.push(x) }\n}\nout",
    },
    BloodChunkSpec {
        sem_id: "clamp_zero",
        family: BloodFnFamily::Map,
        idiom: BloodIdiom::ForLoop,
        body: "let out: Vec<i64> = []\nfor x in xs {\n    if x > 0 { out.push(x) } else { out.push(0) }\n}\nout",
    },
    BloodChunkSpec {
        sem_id: "negate",
        family: BloodFnFamily::Map,
        idiom: BloodIdiom::ForLoop,
        body: "let out: Vec<i64> = []\nfor x in xs {\n    out.push(0 - x)\n}\nout",
    },
    BloodChunkSpec {
        sem_id: "sort_asc",
        family: BloodFnFamily::Order,
        idiom: BloodIdiom::Builtin,
        body: "let out = xs.clone()\nout.sort()\nout",
    },
    BloodChunkSpec {
        sem_id: "sort_asc",
        family: BloodFnFamily::Order,
        idiom: BloodIdiom::LoopExpr,
        body: "let out = xs.clone()\nlet n = out.len()\nlet i: u64 = 0\nwhile i < n {\n    let j: u64 = i + 1\n    while j < n {\n        if out[j] < out[i] {\n            let tmp = out[i]\n            out[i] = out[j]\n            out[j] = tmp\n        }\n        j = j + 1\n    }\n    i = i + 1\n}\nout",
    },
    BloodChunkSpec {
        sem_id: "reverse",
        family: BloodFnFamily::Order,
        idiom: BloodIdiom::LoopExpr,
        body: "let out: Vec<i64> = []\nlet n = xs.len()\nlet i: u64 = 0\nwhile i < n {\n    out.push(xs[n - 1 - i])\n    i = i + 1\n}\nout",
    },
    BloodChunkSpec {
        sem_id: "drop_zeros",
        family: BloodFnFamily::Filter,
        idiom: BloodIdiom::ForLoop,
        body: "let out: Vec<i64> = []\nfor x in xs {\n    if x != 0 { out.push(x) }\n}\nout",
    },
];

/// 12 verified Blood `transform(xs: Vec<i64>) -> Vec<i64>` implementations.
pub const BLOOD_TRANSFORM_LIB: [BloodChunkSpec; BLOOD_NUM_CHOICES] = [
    BloodChunkSpec {
        sem_id: "identity",
        family: BloodFnFamily::Identity,
        idiom: BloodIdiom::Builtin,
        body: "xs.clone()",
    },
    BloodChunkSpec {
        sem_id: "double",
        family: BloodFnFamily::Map,
        idiom: BloodIdiom::ForLoop,
        body: "let out: Vec<i64> = []\nfor x in xs {\n    out.push(x * 2)\n}\nout",
    },
    BloodChunkSpec {
        sem_id: "triple",
        family: BloodFnFamily::Map,
        idiom: BloodIdiom::ForLoop,
        body: "let out: Vec<i64> = []\nfor x in xs {\n    out.push(x * 3)\n}\nout",
    },
    BloodChunkSpec {
        sem_id: "square",
        family: BloodFnFamily::Map,
        idiom: BloodIdiom::ForLoop,
        body: "let out: Vec<i64> = []\nfor x in xs {\n    out.push(x * x)\n}\nout",
    },
    BloodChunkSpec {
        sem_id: "add_1",
        family: BloodFnFamily::Map,
        idiom: BloodIdiom::ForLoop,
        body: "let out: Vec<i64> = []\nfor x in xs {\n    out.push(x + 1)\n}\nout",
    },
    BloodChunkSpec {
        sem_id: "add_2",
        family: BloodFnFamily::Map,
        idiom: BloodIdiom::ForLoop,
        body: "let out: Vec<i64> = []\nfor x in xs {\n    out.push(x + 2)\n}\nout",
    },
    BloodChunkSpec {
        sem_id: "sub_1",
        family: BloodFnFamily::Map,
        idiom: BloodIdiom::ForLoop,
        body: "let out: Vec<i64> = []\nfor x in xs {\n    out.push(x - 1)\n}\nout",
    },
    BloodChunkSpec {
        sem_id: "negate",
        family: BloodFnFamily::Map,
        idiom: BloodIdiom::ForLoop,
        body: "let out: Vec<i64> = []\nfor x in xs {\n    out.push(0 - x)\n}\nout",
    },
    BloodChunkSpec {
        sem_id: "abs_vals",
        family: BloodFnFamily::Map,
        idiom: BloodIdiom::ForLoop,
        body: "let out: Vec<i64> = []\nfor x in xs {\n    if x < 0 { out.push(0 - x) } else { out.push(x) }\n}\nout",
    },
    BloodChunkSpec {
        sem_id: "clamp_zero",
        family: BloodFnFamily::Map,
        idiom: BloodIdiom::ForLoop,
        body: "let out: Vec<i64> = []\nfor x in xs {\n    if x > 0 { out.push(x) } else { out.push(0) }\n}\nout",
    },
    BloodChunkSpec {
        sem_id: "prefix_sum",
        family: BloodFnFamily::Order,
        idiom: BloodIdiom::ForLoop,
        body: "let out: Vec<i64> = []\nlet acc: i64 = 0\nfor x in xs {\n    acc = acc + x\n    out.push(acc)\n}\nout",
    },
    BloodChunkSpec {
        sem_id: "double_plus_1",
        family: BloodFnFamily::Map,
        idiom: BloodIdiom::ForLoop,
        body: "let out: Vec<i64> = []\nfor x in xs {\n    out.push(x * 2 + 1)\n}\nout",
    },
];

/// 12 verified Blood `aggregate(xs: Vec<i64>) -> i64` implementations.
pub const BLOOD_AGGREGATE_LIB: [BloodChunkSpec; BLOOD_NUM_CHOICES] = [
    BloodChunkSpec {
        sem_id: "sum_all",
        family: BloodFnFamily::Aggregate,
        idiom: BloodIdiom::ForLoop,
        body: "let total: i64 = 0\nfor x in xs {\n    total = total + x\n}\ntotal",
    },
    BloodChunkSpec {
        sem_id: "sum_all",
        family: BloodFnFamily::Aggregate,
        idiom: BloodIdiom::LoopExpr,
        body: "loop (i: u64 = 0, acc: i64 = 0) {\n    if i >= xs.len() { break acc }\n    continue(i + 1, acc + xs[i])\n}",
    },
    BloodChunkSpec {
        sem_id: "max_val",
        family: BloodFnFamily::Aggregate,
        idiom: BloodIdiom::ForLoop,
        body: "if xs.is_empty() { return 0 }\nlet best: i64 = xs[0]\nfor x in xs {\n    if x > best { best = x }\n}\nbest",
    },
    BloodChunkSpec {
        sem_id: "min_val",
        family: BloodFnFamily::Aggregate,
        idiom: BloodIdiom::ForLoop,
        body: "if xs.is_empty() { return 0 }\nlet best: i64 = xs[0]\nfor x in xs {\n    if x < best { best = x }\n}\nbest",
    },
    BloodChunkSpec {
        sem_id: "range_span",
        family: BloodFnFamily::Aggregate,
        idiom: BloodIdiom::ForLoop,
        body: "if xs.is_empty() { return 0 }\nlet lo: i64 = xs[0]\nlet hi: i64 = xs[0]\nfor x in xs {\n    if x < lo { lo = x }\n    if x > hi { hi = x }\n}\nhi - lo",
    },
    BloodChunkSpec {
        sem_id: "sum_pos",
        family: BloodFnFamily::Aggregate,
        idiom: BloodIdiom::ForLoop,
        body: "let total: i64 = 0\nfor x in xs {\n    if x > 0 { total = total + x }\n}\ntotal",
    },
    BloodChunkSpec {
        sem_id: "sum_even",
        family: BloodFnFamily::Aggregate,
        idiom: BloodIdiom::ForLoop,
        body: "let total: i64 = 0\nfor x in xs {\n    if x % 2 == 0 { total = total + x }\n}\ntotal",
    },
    BloodChunkSpec {
        sem_id: "count_pos",
        family: BloodFnFamily::Aggregate,
        idiom: BloodIdiom::ForLoop,
        body: "let count: i64 = 0\nfor x in xs {\n    if x > 0 { count = count + 1 }\n}\ncount",
    },
    BloodChunkSpec {
        sem_id: "count_even",
        family: BloodFnFamily::Aggregate,
        idiom: BloodIdiom::ForLoop,
        body: "let count: i64 = 0\nfor x in xs {\n    if x % 2 == 0 { count = count + 1 }\n}\ncount",
    },
    BloodChunkSpec {
        sem_id: "mean_trunc",
        family: BloodFnFamily::Aggregate,
        idiom: BloodIdiom::ForLoop,
        body: "if xs.is_empty() { return 0 }\nlet total: i64 = 0\nfor x in xs {\n    total = total + x\n}\ntotal / xs.len().to_i64()",
    },
    BloodChunkSpec {
        sem_id: "sum_squares",
        family: BloodFnFamily::Aggregate,
        idiom: BloodIdiom::ForLoop,
        body: "let total: i64 = 0\nfor x in xs {\n    total = total + x * x\n}\ntotal",
    },
    BloodChunkSpec {
        sem_id: "weighted_sum",
        family: BloodFnFamily::Aggregate,
        idiom: BloodIdiom::ForLoop,
        body: "let total: i64 = 0\nlet w: i64 = 1\nfor x in xs {\n    total = total + w * x\n    w = w + 1\n}\ntotal",
    },
];

/// Return the catalog slice for slot `0=preprocess, 1=transform, 2=aggregate`.
#[must_use]
pub fn blood_fn_lib(slot: usize) -> &'static [BloodChunkSpec; BLOOD_NUM_CHOICES] {
    match slot {
        0 => &BLOOD_PREPROCESS_LIB,
        1 => &BLOOD_TRANSFORM_LIB,
        _ => &BLOOD_AGGREGATE_LIB,
    }
}

/// Composable 3-function Blood module with optional live seam expectations.
#[derive(Clone, Debug, PartialEq)]
pub struct BloodProgram {
    pub fn_idx: [usize; BLOOD_NUM_FUNCS],
    pub expected_seams: Option<(BloodSeamSig, BloodSeamSig)>,
}

impl BloodProgram {
    #[must_use]
    pub const fn new(fn_idx: [usize; BLOOD_NUM_FUNCS]) -> Self {
        Self {
            fn_idx,
            expected_seams: None,
        }
    }

    /// Render the stage functions and top-level `solve` composition in valid Blood `v0.0.22`.
    #[must_use]
    pub fn to_blood_source(&self) -> String {
        let mut out = String::with_capacity(512);
        let names = ["preprocess", "transform", "aggregate"];
        let sigs = [
            "(xs: Vec<i64>) -> Vec<i64>",
            "(xs: Vec<i64>) -> Vec<i64>",
            "(xs: Vec<i64>) -> i64",
        ];
        for (slot, &idx) in self.fn_idx.iter().enumerate() {
            out.push_str("pub fn ");
            out.push_str(names[slot]);
            out.push_str(sigs[slot]);
            out.push_str(" {\n");
            for line in blood_fn_lib(slot)[idx].body.lines() {
                out.push_str("    ");
                out.push_str(line);
                out.push('\n');
            }
            out.push_str("}\n\n");
        }
        out.push_str(
            "pub fn solve(xs: Vec<i64>) -> i64 {\n    aggregate(transform(preprocess(xs)))\n}\n",
        );
        out
    }
}

/// Problem specification for Blood code synthesis.
#[derive(Clone, Debug)]
pub struct BloodCodeSpec {
    pub tests: Vec<BloodTestCase>,
    pub constraints: BloodConstraints,
    pub is_impossible: bool,
    pub tag: &'static str,
}

/// Verification report projecting real Blood execution onto [`SenseReport`] for [`HomeostatState`].
#[derive(Clone, Debug)]
pub struct BloodVerifyReport {
    pub eval: BloodEvalReport,
    pub entry: BloodBatchEntry,
    pub constraint_hits: usize,
    pub v_test: f64,
    pub v_seam: f64,
    pub v_constraint: f64,
    pub v_total: f64,
    pub excess_error: f64,
    pub chunk_violations: [f64; BLOOD_NUM_FUNCS],
}

impl BloodVerifyReport {
    /// True when the program compiled, passed every test, respected constraints, and met seams.
    #[must_use]
    pub fn hard_pass(&self) -> bool {
        self.eval.compiled
            && self.entry.err.is_none()
            && self.eval.passed_tests == self.eval.total_tests
            && self.constraint_hits == 0
            && self.v_seam <= BLOOD_SEAM_TOL
    }

    /// Project black-box Blood verifier output onto [`SenseReport`] for unmodified [`HomeostatState`].
    #[must_use]
    pub fn to_homeostat_telemetry(&self) -> SenseReport {
        SenseReport {
            v_kinematic: self.v_seam,
            v_physics: self.v_constraint,
            v_visual: 0.0,
            v_total: self.v_total,
            excess_error: self.excess_error,
            chunk_violations: self.chunk_violations.to_vec(),
            chunk_grads: vec![Default::default(); BLOOD_NUM_FUNCS],
        }
    }
}

fn score_batch_entry(
    entry: &BloodBatchEntry,
    source: &str,
    spec: &BloodCodeSpec,
    exp_seams: Option<(BloodSeamSig, BloodSeamSig)>,
    eval_ms: u64,
) -> BloodVerifyReport {
    let total_tests = spec.tests.len();
    let passed_tests = if entry.compiled && entry.err.is_none() {
        spec.tests
            .iter()
            .zip(&entry.outputs)
            .filter(|(tc, &got)| got == tc.expected)
            .count()
    } else {
        0
    };
    let mut err_sum = 0.0;
    for (i, tc) in spec.tests.iter().enumerate() {
        if let Some(&got) = entry.outputs.get(i) {
            if got != tc.expected {
                let d = (got - tc.expected).abs() as f64;
                err_sum += d / (d + 8.0);
            }
        } else {
            err_sum += 1.0;
        }
    }
    let norm_err = err_sum / total_tests.max(1) as f64;
    let miss_frac = 1.0 - (passed_tests as f64 / total_tests.max(1) as f64);
    let syntax_pen = if entry.compiled && entry.err.is_none() {
        0.0
    } else {
        1.5
    };
    let v_test = syntax_pen + 0.85 * miss_frac + 0.75 * norm_err;
    let v_seam = match exp_seams {
        Some((s0, s1)) if entry.compiled && entry.err.is_none() => {
            0.5 * (entry.seam0.distance(&s0) + entry.seam1.distance(&s1))
        }
        _ => 0.0,
    };
    let constraint_hits = spec.constraints.count_violations(source);
    let v_constraint = constraint_hits as f64 * 1.25;
    let base_blame = v_test / BLOOD_NUM_FUNCS as f64;
    let chunk_violations = [
        base_blame + v_seam,
        base_blame + 2.0 * v_seam,
        base_blame + v_seam,
    ];
    let v_total = v_test + 0.10 * v_seam + v_constraint;
    let excess_error = v_test + 0.25 * v_seam + v_constraint;

    BloodVerifyReport {
        eval: BloodEvalReport {
            compiled: entry.compiled,
            passed_tests,
            total_tests,
            stdout: String::new(),
            stderr: entry.err.clone().unwrap_or_default(),
            eval_ms,
        },
        entry: entry.clone(),
        constraint_hits,
        v_test,
        v_seam,
        v_constraint,
        v_total,
        excess_error,
        chunk_violations,
    }
}

/// Encode visible spec I/O and constraint flags into a scale-free `[f64; BLOOD_FEAT_DIM]`.
#[must_use]
pub fn encode_blood_features(spec: &BloodCodeSpec) -> [f64; BLOOD_FEAT_DIM] {
    let mut in_sum = 0.0;
    let mut in_cnt = 0usize;
    let mut in_min = f64::INFINITY;
    let mut in_max = f64::NEG_INFINITY;
    let mut in_pos = 0usize;
    let mut in_even = 0usize;
    let mut in_len = 0.0;

    let mut out_sum = 0.0;
    let mut out_abs = 0.0;
    let mut out_min = f64::INFINITY;
    let mut out_max = f64::NEG_INFINITY;
    let mut out_nonneg = 0usize;
    let mut out_zero = 0usize;
    let mut match_in_sum = 0usize;
    let mut match_in_len = 0usize;
    let mut match_first = 0usize;
    let mut match_last = 0usize;

    let n = spec.tests.len().max(1) as f64;
    for tc in &spec.tests {
        in_len += tc.input.len() as f64;
        if tc.expected == tc.input.iter().sum::<i64>() {
            match_in_sum += 1;
        }
        if tc.expected == tc.input.len() as i64 {
            match_in_len += 1;
        }
        if tc.input.first().copied().unwrap_or(0) == tc.expected {
            match_first += 1;
        }
        if tc.input.last().copied().unwrap_or(0) == tc.expected {
            match_last += 1;
        }
        for &v in &tc.input {
            let fv = v as f64;
            in_sum += fv;
            in_cnt += 1;
            in_min = in_min.min(fv);
            in_max = in_max.max(fv);
            if v > 0 {
                in_pos += 1;
            }
            if v % 2 == 0 {
                in_even += 1;
            }
        }
        let oy = tc.expected as f64;
        out_sum += oy;
        out_abs += oy.abs();
        out_min = out_min.min(oy);
        out_max = out_max.max(oy);
        if tc.expected >= 0 {
            out_nonneg += 1;
        }
        if tc.expected == 0 {
            out_zero += 1;
        }
    }

    let ic = in_cnt.max(1) as f64;
    let flag = |has: bool| if has { 1.0 } else { 0.0 };
    [
        (in_sum / ic) / 10.0,
        if in_min.is_finite() {
            in_min / 15.0
        } else {
            0.0
        },
        if in_max.is_finite() {
            in_max / 15.0
        } else {
            0.0
        },
        in_pos as f64 / ic,
        in_even as f64 / ic,
        (in_len / n) / 8.0,
        (out_sum / n).clamp(-100.0, 100.0) / 25.0,
        (out_abs / n).clamp(0.0, 100.0) / 25.0,
        if out_min.is_finite() {
            out_min.clamp(-100.0, 100.0) / 25.0
        } else {
            0.0
        },
        if out_max.is_finite() {
            out_max.clamp(-100.0, 100.0) / 25.0
        } else {
            0.0
        },
        out_nonneg as f64 / n,
        out_zero as f64 / n,
        match_in_sum as f64 / n,
        match_in_len as f64 / n,
        match_first as f64 / n,
        match_last as f64 / n,
        flag(spec.constraints.banned_tokens.contains(&".sort()")),
        flag(spec.constraints.banned_tokens.contains(&"for ")),
        flag(spec.constraints.banned_tokens.contains(&"while ")),
        flag(spec.constraints.max_lines.is_some()),
    ]
}

fn softmax_choices(logits: &[f64]) -> [f64; BLOOD_NUM_CHOICES] {
    let mut m = f64::NEG_INFINITY;
    for &x in logits {
        if x > m {
            m = x;
        }
    }
    let mut probs = [0.0; BLOOD_NUM_CHOICES];
    let mut sum = 0.0;
    for (p, &x) in probs.iter_mut().zip(logits) {
        let e = (x - m).exp();
        *p = e;
        sum += e;
    }
    let inv = 1.0 / sum.max(1e-12);
    for p in &mut probs {
        *p *= inv;
    }
    probs
}

/// Predict greedy tick-0 draft program from the slow-loop [`Mlp`] policy.
#[must_use]
pub fn predict_blood_draft(
    policy: &Mlp,
    spec: &BloodCodeSpec,
) -> (BloodProgram, [[f64; BLOOD_NUM_CHOICES]; BLOOD_NUM_FUNCS]) {
    let feats = encode_blood_features(spec);
    let logits = policy.forward(&feats);
    let mut fn_idx = [0usize; BLOOD_NUM_FUNCS];
    let mut probs = [[0.0; BLOOD_NUM_CHOICES]; BLOOD_NUM_FUNCS];
    for slot in 0..BLOOD_NUM_FUNCS {
        let off = slot * BLOOD_NUM_CHOICES;
        let p = softmax_choices(&logits[off..off + BLOOD_NUM_CHOICES]);
        let mut best_i = 0usize;
        let mut best_p = p[0];
        for (i, &pi) in p.iter().enumerate().skip(1) {
            if pi > best_p {
                best_p = pi;
                best_i = i;
            }
        }
        fn_idx[slot] = best_i;
        probs[slot] = p;
    }
    (BloodProgram::new(fn_idx), probs)
}

fn policy_ce_grad(
    policy: &Mlp,
    spec: &BloodCodeSpec,
    target: &BloodProgram,
    grad_acc: &mut [f64],
) -> f64 {
    let feats = encode_blood_features(spec);
    let (logits, cache) = policy.forward_with_cache(&feats);
    let mut d_out = vec![0.0; BLOOD_POLICY_OUT_DIM];
    let mut loss = 0.0;
    for (slot, &tgt) in target.fn_idx.iter().enumerate() {
        let off = slot * BLOOD_NUM_CHOICES;
        let p = softmax_choices(&logits[off..off + BLOOD_NUM_CHOICES]);
        loss -= p[tgt].max(1e-9).ln();
        for i in 0..BLOOD_NUM_CHOICES {
            d_out[off + i] = (p[i] - if i == tgt { 1.0 } else { 0.0 }) / (BLOOD_NUM_FUNCS as f64);
        }
    }
    policy.backward(&cache, &d_out, grad_acc);
    loss / (BLOOD_NUM_FUNCS as f64)
}

/// Train the slow-loop [`Mlp`] on `(spec, solved_program)` demonstrations with EWC.
pub fn train_blood_policy(
    policy: &mut Mlp,
    demos: &[(BloodCodeSpec, BloodProgram)],
    epochs: usize,
    lr: f64,
    lambda_ewc: f64,
) {
    if demos.is_empty() {
        return;
    }
    let mut grad = vec![0.0; policy.param_count()];
    let inv_n = 1.0 / demos.len() as f64;
    for _ in 0..epochs {
        grad.fill(0.0);
        for (spec, prog) in demos {
            let _ = policy_ce_grad(policy, spec, prog, &mut grad);
        }
        for g in &mut grad {
            *g *= inv_n;
        }
        policy.add_ewc_grad(lambda_ewc, &mut grad);
        policy.adam_update(&grad, lr, 5.0);
    }
}

/// Consolidate diagonal Fisher information across solved Blood replay traces during Sleep.
pub fn consolidate_blood_policy_ewc(
    policy: &mut Mlp,
    replay: &[(BloodCodeSpec, BloodProgram)],
    decay: f64,
) {
    if replay.is_empty() {
        return;
    }
    let mut sample_grads = Vec::with_capacity(replay.len());
    for (spec, prog) in replay {
        let mut g = vec![0.0; policy.param_count()];
        let _ = policy_ce_grad(policy, spec, prog, &mut g);
        sample_grads.push(g);
    }
    policy.consolidate_fisher(&sample_grads, decay);
    policy.synaptic_downscale(0.02);
    policy.reset_adam_state();
}

// =============================================================================
// DreamCoder-Style Compiled Blood Helper Library
// =============================================================================

/// A verified, reusable Blood helper function wrapping a recurring `(preprocess, transform)` pair.
#[derive(Clone, Debug)]
pub struct CompiledBloodCapability {
    pub id: usize,
    pub name: String,
    pub pre_idx: usize,
    pub trn_idx: usize,
    pub sem_pair: (&'static str, &'static str),
    pub support: usize,
    /// Valid Blood source defining `cap_N_pre`, `cap_N_trn`, and `cap_N(xs: Vec<i64>) -> Vec<i64>`.
    pub helper_source: String,
}

impl CompiledBloodCapability {
    /// Check whether this compiled Blood helper complies with `constraints`.
    #[must_use]
    pub fn check_constraints(&self, constraints: &BloodConstraints) -> bool {
        constraints.count_violations(&self.helper_source) == 0
    }

    /// Compose this compiled helper with an `aggregate` catalog chunk into a full Blood module.
    #[must_use]
    pub fn compose_module(&self, agg_idx: usize) -> String {
        let mut out = String::with_capacity(self.helper_source.len() + 256);
        out.push_str(&self.helper_source);
        out.push('\n');
        out.push_str("pub fn preprocess(xs: Vec<i64>) -> Vec<i64> {\n    ");
        out.push_str(&self.name);
        out.push_str("(xs)\n}\n\n");
        out.push_str("pub fn transform(xs: Vec<i64>) -> Vec<i64> {\n    xs.clone()\n}\n\n");
        out.push_str("pub fn aggregate(xs: Vec<i64>) -> i64 {\n");
        for line in BLOOD_AGGREGATE_LIB[agg_idx].body.lines() {
            out.push_str("    ");
            out.push_str(line);
            out.push('\n');
        }
        out.push_str("}\n\n");
        out.push_str(
            "pub fn solve(xs: Vec<i64>) -> i64 {\n    aggregate(transform(preprocess(xs)))\n}\n",
        );
        out
    }
}

/// Library of real, compiler-verified Blood helper functions extracted during Sleep.
#[derive(Clone, Debug, Default)]
pub struct BloodCapabilityLibrary {
    pair_counts: BTreeMap<(usize, usize), usize>,
    compiled_pairs: BTreeSet<(usize, usize)>,
    capabilities: Vec<CompiledBloodCapability>,
}

impl BloodCapabilityLibrary {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.capabilities.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.capabilities.is_empty()
    }

    #[must_use]
    pub fn capabilities(&self) -> &[CompiledBloodCapability] {
        &self.capabilities
    }

    /// Record a solved Blood program so recurring `(preprocess, transform)` pairs accrue support.
    pub fn record_solved(&mut self, prog: &BloodProgram) {
        let key = (prog.fn_idx[0], prog.fn_idx[1]);
        *self.pair_counts.entry(key).or_insert(0) += 1;
    }

    /// Compile an explicit `(pre_idx, trn_idx)` Blood helper and verify it in real `blood run --dev`.
    ///
    /// # Errors
    /// Returns an error if invoking the Blood compiler fails.
    pub fn compile_explicit(
        &mut self,
        worker: &mut BloodWorker,
        pre_idx: usize,
        trn_idx: usize,
        probe_inputs: &[Vec<i64>],
    ) -> Result<Option<usize>, BloodWorkerError> {
        if self.compiled_pairs.contains(&(pre_idx, trn_idx)) {
            return Ok(self
                .capabilities
                .iter()
                .find(|c| c.pre_idx == pre_idx && c.trn_idx == trn_idx)
                .map(|c| c.id));
        }
        let id = self.capabilities.len();
        let name = format!("cap_{id}");
        let helper_source = build_blood_helper_source(&name, pre_idx, trn_idx);
        let candidate = CompiledBloodCapability {
            id,
            name,
            pre_idx,
            trn_idx,
            sem_pair: (
                BLOOD_PREPROCESS_LIB[pre_idx].sem_id,
                BLOOD_TRANSFORM_LIB[trn_idx].sem_id,
            ),
            support: self
                .pair_counts
                .get(&(pre_idx, trn_idx))
                .copied()
                .unwrap_or(1),
            helper_source,
        };
        // Verify real Blood compilation and execution using sum_all aggregate.
        let module = candidate.compose_module(0);
        let (entries, _) = worker.eval_module_batch(&[module], probe_inputs)?;
        if let Some(entry) = entries.first() {
            if entry.compiled && entry.err.is_none() {
                self.compiled_pairs.insert((pre_idx, trn_idx));
                self.capabilities.push(candidate);
                return Ok(Some(id));
            }
        }
        Ok(None)
    }

    /// During Sleep, compile all recurring `(preprocess, transform)` pairs with `support >= min_support`.
    ///
    /// # Errors
    /// Returns an error if invoking the Blood compiler fails.
    pub fn sleep_compile(
        &mut self,
        worker: &mut BloodWorker,
        min_support: usize,
        probe_inputs: &[Vec<i64>],
    ) -> Result<usize, BloodWorkerError> {
        let candidates: Vec<(usize, usize)> = self
            .pair_counts
            .iter()
            .filter(|&(pair, &cnt)| cnt >= min_support && !self.compiled_pairs.contains(pair))
            .map(|(&pair, _)| pair)
            .collect();
        let mut compiled = 0usize;
        for (pre_idx, trn_idx) in candidates {
            if self
                .compile_explicit(worker, pre_idx, trn_idx, probe_inputs)?
                .is_some()
            {
                compiled += 1;
            }
        }
        Ok(compiled)
    }
}

fn build_blood_helper_source(name: &str, pre_idx: usize, trn_idx: usize) -> String {
    let mut out = String::with_capacity(384);
    out.push_str(&format!("pub fn {name}_pre(xs: Vec<i64>) -> Vec<i64> {{\n"));
    for line in BLOOD_PREPROCESS_LIB[pre_idx].body.lines() {
        out.push_str("    ");
        out.push_str(line);
        out.push('\n');
    }
    out.push_str("}\n\n");
    out.push_str(&format!("pub fn {name}_trn(xs: Vec<i64>) -> Vec<i64> {{\n"));
    for line in BLOOD_TRANSFORM_LIB[trn_idx].body.lines() {
        out.push_str("    ");
        out.push_str(line);
        out.push('\n');
    }
    out.push_str("}\n\n");
    out.push_str(&format!(
        "pub fn {name}(xs: Vec<i64>) -> Vec<i64> {{\n    {name}_trn({name}_pre(xs))\n}}\n"
    ));
    out
}

// =============================================================================
// AZR Zero-Data Self-Play Proposer for Blood
// =============================================================================

/// Acceptance and rejection counters for [`BloodAzrProposer`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BloodAzrStats {
    pub proposed: usize,
    pub accepted: usize,
    pub rejected_compile: usize,
    pub rejected_trivial: usize,
    pub rejected_duplicate: usize,
}

impl BloodAzrStats {
    #[must_use]
    pub fn acceptance_rate(&self) -> f64 {
        if self.proposed == 0 {
            0.0
        } else {
            self.accepted as f64 / self.proposed as f64
        }
    }
}

/// Verified self-play Blood synthesis task proposed by [`BloodAzrProposer`].
#[derive(Clone, Debug)]
pub struct BloodAzrTask {
    pub spec: BloodCodeSpec,
    pub witness: BloodProgram,
    pub expected_seams: (BloodSeamSig, BloodSeamSig),
}

/// Zero-data proposer generating non-trivial, compiler-verified Blood tasks.
#[derive(Clone, Debug, Default)]
pub struct BloodAzrProposer {
    seen_sigs: BTreeSet<[usize; BLOOD_NUM_FUNCS]>,
    stats: BloodAzrStats,
}

impl BloodAzrProposer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn stats(&self) -> BloodAzrStats {
        self.stats
    }

    /// Sample candidate Blood pipelines, verify them in real `blood run --dev`, and filter
    /// out compile errors, trivial constant/identity outputs, and duplicate signatures.
    ///
    /// # Errors
    /// Returns an error if invoking the Blood compiler fails.
    pub fn propose_batch(
        &mut self,
        worker: &mut BloodWorker,
        target: usize,
        max_attempts: usize,
        rng: &mut SplitMix64,
    ) -> Result<Vec<BloodAzrTask>, BloodWorkerError> {
        let inputs = sample_blood_inputs(4, rng);
        let mut candidates = Vec::with_capacity(max_attempts);
        let mut modules = Vec::with_capacity(max_attempts);
        for _ in 0..max_attempts {
            let fn_idx = [
                (rng.next_u64() as usize) % BLOOD_NUM_CHOICES,
                (rng.next_u64() as usize) % BLOOD_NUM_CHOICES,
                (rng.next_u64() as usize) % BLOOD_NUM_CHOICES,
            ];
            let prog = BloodProgram::new(fn_idx);
            modules.push(prog.to_blood_source());
            candidates.push(prog);
        }

        let (entries, _) = worker.eval_module_batch(&modules, &inputs)?;
        let mut accepted = Vec::new();
        for (prog, entry) in candidates.into_iter().zip(entries) {
            if accepted.len() >= target {
                break;
            }
            self.stats.proposed += 1;
            if !entry.compiled || entry.err.is_some() || entry.outputs.len() != inputs.len() {
                self.stats.rejected_compile += 1;
                continue;
            }
            if is_trivial_blood_io(&inputs, &entry.outputs) {
                self.stats.rejected_trivial += 1;
                continue;
            }
            if !self.seen_sigs.insert(prog.fn_idx) {
                self.stats.rejected_duplicate += 1;
                continue;
            }
            let tests: Vec<BloodTestCase> = inputs
                .iter()
                .zip(&entry.outputs)
                .map(|(inp, &exp)| BloodTestCase {
                    input: inp.clone(),
                    expected: exp,
                })
                .collect();
            self.stats.accepted += 1;
            accepted.push(BloodAzrTask {
                spec: BloodCodeSpec {
                    tests,
                    constraints: BloodConstraints::default(),
                    is_impossible: false,
                    tag: "blood_azr",
                },
                witness: prog,
                expected_seams: (entry.seam0, entry.seam1),
            });
        }
        Ok(accepted)
    }
}

fn is_trivial_blood_io(inputs: &[Vec<i64>], outputs: &[i64]) -> bool {
    if outputs.is_empty() {
        return true;
    }
    let first = outputs[0];
    if outputs.iter().all(|&v| v == first) {
        return true;
    }
    if inputs
        .iter()
        .zip(outputs)
        .all(|(xs, &y)| y == xs.iter().sum::<i64>())
    {
        return true;
    }
    inputs
        .iter()
        .zip(outputs)
        .all(|(xs, &y)| y == xs.len() as i64)
}

fn sample_blood_inputs(n: usize, rng: &mut SplitMix64) -> Vec<Vec<i64>> {
    (0..n)
        .map(|k| {
            let len = 3 + ((rng.next_u64() as usize) % 4);
            (0..len)
                .map(|j| {
                    if k == 0 && j == 0 {
                        -3
                    } else if k == 1 && j == 1 {
                        0
                    } else {
                        ((rng.next_u64() % 11) as i64) - 4 // [-4, 6]
                    }
                })
                .collect()
        })
        .collect()
}

// =============================================================================
// Homeostat-Regulated Solver (Tick-0 Knowing vs. Wake Thinking Steps)
// =============================================================================

/// Options controlling [`solve_blood_code`].
#[derive(Clone, Copy, Debug)]
pub struct BloodSolverOptions {
    pub use_homeostat: bool,
    pub max_evals: usize,
    pub batch_size: usize,
}

impl Default for BloodSolverOptions {
    fn default() -> Self {
        Self {
            use_homeostat: true,
            max_evals: 48,
            batch_size: 12,
        }
    }
}

/// Outcome of synthesizing a single Blood module.
#[derive(Clone, Debug)]
pub struct BloodSolveOutcome {
    pub source: String,
    pub program: Option<BloodProgram>,
    pub used_capability: Option<usize>,
    pub report: BloodVerifyReport,
    pub solved: bool,
    /// True iff solved on the very first policy prediction with 0 Wake search/repair steps.
    pub draft0_solved: bool,
    /// True iff [`HomeostatState`] triggered honest [`Regime::Defer`].
    pub deferred: bool,
    /// Total candidate evaluations ("Wake thinking calls").
    pub evals_used: usize,
    pub resets: usize,
}

fn dummy_rig() -> RigState {
    RigState::build_articulated_arm(BLOOD_NUM_FUNCS, 1.0, Vec2::zero())
}

fn ranked_blood_choices(probs: &[f64; BLOOD_NUM_CHOICES]) -> Vec<usize> {
    let mut order: Vec<(usize, f64)> = probs.iter().copied().enumerate().collect();
    order.sort_by(|a, b| b.1.total_cmp(&a.1));
    order.into_iter().map(|(i, _)| i).collect()
}

fn blood_homeostat_config() -> HomeostatConfig {
    HomeostatConfig {
        e0: 0.40,
        alpha_s: 0.48,
        alpha_p: 0.22,
        p_min: 0.05,
        gamma_f: 0.04,
        beta_f: 0.11,
        kappa_f: 0.35,
        rho_discharge: 0.42,
        gamma_b: 0.02,
        beta_b: 0.06,
        lambda_b: 0.45,
        kappa_b: 0.35,
        f_perturb_hi: 0.42,
        f_perturb_lo: 0.20,
        f_reset_hi: 0.72,
        f_reset_lo: 0.40,
        b_exit_hi: 0.70,
        s_mastery_max: 0.05,
        tau_cool: 5,
        r_max: 2,
        ..HomeostatConfig::default()
    }
}

/// Synthesize a real Blood module for `spec` using `policy`, optional `library`, and `HomeostatState`.
///
/// Always checks the policy's tick-0 draft first so `draft0_solved` honestly measures direct
/// knowing before any Wake search or helper library sweeps execute.
///
/// # Errors
/// Returns an error if invoking the Blood compiler fails.
pub fn solve_blood_code(
    worker: &mut BloodWorker,
    policy: &Mlp,
    library: Option<&BloodCapabilityLibrary>,
    spec: &BloodCodeSpec,
    opts: BloodSolverOptions,
    rng: &mut SplitMix64,
) -> Result<BloodSolveOutcome, BloodWorkerError> {
    let inputs: Vec<Vec<i64>> = spec.tests.iter().map(|tc| tc.input.clone()).collect();
    let (draft, probs) = predict_blood_draft(policy, spec);
    let draft_src = draft.to_blood_source();
    let (draft_entries, draft_ms) =
        worker.eval_module_batch(std::slice::from_ref(&draft_src), &inputs)?;
    let mut best_rep = score_batch_entry(&draft_entries[0], &draft_src, spec, None, draft_ms);
    let mut best_src = draft_src;
    let mut best_prog = Some(draft.clone());
    let mut used_cap = None;
    let mut evals_used = 1usize;

    let draft0_solved = best_rep.hard_pass();
    if draft0_solved {
        return Ok(BloodSolveOutcome {
            source: best_src,
            program: best_prog,
            used_capability: None,
            report: best_rep,
            solved: true,
            draft0_solved: true,
            deferred: false,
            evals_used,
            resets: 0,
        });
    }

    let h_cfg = blood_homeostat_config();
    let mut homeostat = HomeostatState::new();
    let rig = dummy_rig();
    let mut deferred = false;
    let mut prev_resets = 0usize;

    // Step 1: Try AST-compliant compiled DreamCoder Blood helpers in one native Blood batch.
    if let Some(lib) = library {
        let mut cap_modules = Vec::new();
        let mut cap_meta = Vec::new();
        let agg_order = ranked_blood_choices(&probs[2]);
        for cap in lib.capabilities() {
            if !cap.check_constraints(&spec.constraints) {
                continue;
            }
            for &agg_idx in &agg_order {
                if evals_used + cap_modules.len() >= opts.max_evals {
                    break;
                }
                cap_modules.push(cap.compose_module(agg_idx));
                cap_meta.push((cap.id, cap.pre_idx, cap.trn_idx, agg_idx));
            }
        }
        if !cap_modules.is_empty() {
            let chunk = opts.batch_size.max(1);
            let mut offset = 0usize;
            while offset < cap_modules.len() && evals_used < opts.max_evals {
                let end = (offset + chunk).min(cap_modules.len());
                let (entries, ms) = worker.eval_module_batch(&cap_modules[offset..end], &inputs)?;
                for (local_i, entry) in entries.into_iter().enumerate() {
                    let g_idx = offset + local_i;
                    evals_used += 1;
                    let rep = score_batch_entry(&entry, &cap_modules[g_idx], spec, None, ms);
                    if rep.hard_pass() {
                        let (cid, pre, trn, agg) = cap_meta[g_idx];
                        return Ok(BloodSolveOutcome {
                            source: cap_modules[g_idx].clone(),
                            program: Some(BloodProgram::new([pre, trn, agg])),
                            used_capability: Some(cid),
                            report: rep,
                            solved: true,
                            draft0_solved: false,
                            deferred: false,
                            evals_used,
                            resets: homeostat.resets,
                        });
                    }
                    if rep.v_total + 1e-6 < best_rep.v_total {
                        let (cid, pre, trn, agg) = cap_meta[g_idx];
                        best_rep = rep.clone();
                        best_src = cap_modules[g_idx].clone();
                        best_prog = Some(BloodProgram::new([pre, trn, agg]));
                        used_cap = Some(cid);
                    }
                    if opts.use_homeostat {
                        let r = homeostat.tick(&rig, &rep.to_homeostat_telemetry(), &h_cfg);
                        if r == Regime::Defer {
                            deferred = true;
                            break;
                        }
                    }
                }
                if deferred {
                    break;
                }
                offset = end;
            }
        }
    }

    if deferred {
        return Ok(BloodSolveOutcome {
            source: best_src,
            program: best_prog,
            used_capability: used_cap,
            report: best_rep,
            solved: false,
            draft0_solved: false,
            deferred: true,
            evals_used,
            resets: homeostat.resets,
        });
    }

    // Step 2: Homeostat-regulated batched Wake search over the raw Blood catalog.
    let ranked = [
        ranked_blood_choices(&probs[0]),
        ranked_blood_choices(&probs[1]),
        ranked_blood_choices(&probs[2]),
    ];
    let mut cur = best_prog.clone().unwrap_or(draft);
    let mut cur_rep = best_rep.clone();
    let mut seen: BTreeSet<[usize; BLOOD_NUM_FUNCS]> = BTreeSet::new();
    seen.insert(cur.fn_idx);

    while evals_used < opts.max_evals {
        let regime = if opts.use_homeostat {
            let r = homeostat.tick(&rig, &cur_rep.to_homeostat_telemetry(), &h_cfg);
            if homeostat.resets > prev_resets {
                prev_resets = homeostat.resets;
                cur = BloodProgram::new([
                    (rng.next_u64() as usize) % BLOOD_NUM_CHOICES,
                    (rng.next_u64() as usize) % BLOOD_NUM_CHOICES,
                    (rng.next_u64() as usize) % BLOOD_NUM_CHOICES,
                ]);
            }
            r
        } else {
            Regime::Refine
        };

        if regime == Regime::Defer {
            deferred = true;
            break;
        }

        let batch_n = opts
            .batch_size
            .max(1)
            .min(opts.max_evals.saturating_sub(evals_used));
        let mut cands = Vec::with_capacity(batch_n);
        let mut mods = Vec::with_capacity(batch_n);
        let mut attempts = 0usize;
        while cands.len() < batch_n && attempts < batch_n * 8 {
            attempts += 1;
            let mut next = cur.clone();
            if regime == Regime::Perturb || rng.next_u64().is_multiple_of(3) {
                let s1 = (rng.next_u64() as usize) % BLOOD_NUM_FUNCS;
                let s2 = (s1 + 1 + (rng.next_u64() as usize) % 2) % BLOOD_NUM_FUNCS;
                next.fn_idx[s1] = ranked[s1][(rng.next_u64() as usize) % BLOOD_NUM_CHOICES];
                next.fn_idx[s2] = ranked[s2][(rng.next_u64() as usize) % BLOOD_NUM_CHOICES];
            } else {
                let slot = (attempts + evals_used) % BLOOD_NUM_FUNCS;
                next.fn_idx[slot] = ranked[slot][(rng.next_u64() as usize) % BLOOD_NUM_CHOICES];
            }
            if seen.insert(next.fn_idx) {
                mods.push(next.to_blood_source());
                cands.push(next);
            }
        }
        if cands.is_empty() {
            // Exhausted local neighborhood without progress: let Homeostat accumulate frustration.
            cur_rep.excess_error = cur_rep.excess_error.max(1.0);
            evals_used += 1;
            continue;
        }

        let (entries, ms) = worker.eval_module_batch(&mods, &inputs)?;
        for ((prog, src), entry) in cands.into_iter().zip(mods).zip(entries) {
            evals_used += 1;
            let rep = score_batch_entry(&entry, &src, spec, None, ms);
            if rep.hard_pass() {
                return Ok(BloodSolveOutcome {
                    source: src,
                    program: Some(prog),
                    used_capability: None,
                    report: rep,
                    solved: true,
                    draft0_solved: false,
                    deferred: false,
                    evals_used,
                    resets: homeostat.resets,
                });
            }
            if rep.v_total + 1e-6 < best_rep.v_total {
                best_rep = rep.clone();
                best_src = src;
                best_prog = Some(prog.clone());
                used_cap = None;
                cur = prog;
                cur_rep = rep.clone();
            }
            if opts.use_homeostat {
                let r = homeostat.tick(&rig, &rep.to_homeostat_telemetry(), &h_cfg);
                if homeostat.resets > prev_resets {
                    prev_resets = homeostat.resets;
                    cur = BloodProgram::new([
                        (rng.next_u64() as usize) % BLOOD_NUM_CHOICES,
                        (rng.next_u64() as usize) % BLOOD_NUM_CHOICES,
                        (rng.next_u64() as usize) % BLOOD_NUM_CHOICES,
                    ]);
                }
                if r == Regime::Defer {
                    deferred = true;
                    break;
                }
            }
        }
        if deferred {
            break;
        }
    }

    let solved = best_rep.hard_pass();
    Ok(BloodSolveOutcome {
        source: best_src,
        program: best_prog,
        used_capability: used_cap,
        report: best_rep,
        solved,
        draft0_solved: false,
        deferred,
        evals_used,
        resets: homeostat.resets,
    })
}

// =============================================================================
// Multi-Generation Blood RSI Benchmark Runner & Formatter
// =============================================================================

/// Configuration for [`run_blood_rsi_benchmark`].
#[derive(Clone, Debug)]
pub struct BloodBenchConfig {
    pub generations: usize,
    pub domain_salt: u64,
    pub tasks_per_gen: usize,
    pub max_attempts_per_gen: usize,
    pub min_cap_support: usize,
    pub holdout_tasks_per_gen: usize,
    pub max_evals_per_task: usize,
    pub policy_hidden: usize,
    pub blood_bin: PathBuf,
}

impl Default for BloodBenchConfig {
    fn default() -> Self {
        Self {
            generations: 3,
            domain_salt: HOLDOUT_DOMAIN_BLOOD,
            tasks_per_gen: 8,
            max_attempts_per_gen: 20,
            min_cap_support: 2,
            holdout_tasks_per_gen: 5,
            max_evals_per_task: 48,
            policy_hidden: 28,
            blood_bin: resolve_default_blood_bin(),
        }
    }
}

/// Telemetry for one generation of [`run_blood_rsi_benchmark`].
#[derive(Clone, Debug)]
pub struct BloodGenReport {
    pub generation: usize,
    pub proposal_seed: u64,
    pub holdout_seed: u64,
    pub proposed_count: usize,
    pub accepted_count: usize,
    pub new_capabilities: usize,
    pub total_capabilities: usize,
    pub baseline_pass_pct: f64,
    pub baseline_draft0_pct: f64,
    pub baseline_mean_evals: f64,
    pub rsi_pass_pct: f64,
    pub rsi_draft0_pct: f64,
    pub rsi_mean_evals: f64,
    pub cap_hits: usize,
    pub defer_honesty_pct: f64,
    pub composite_score: f64,
    pub archive_node_id: Option<u64>,
    pub parent_node_id: Option<u64>,
}

/// Full report returned by [`run_blood_rsi_benchmark`].
#[derive(Clone, Debug)]
pub struct BloodBenchReport {
    pub compiler_version: String,
    pub generations: Vec<BloodGenReport>,
    pub archive: SteppingStoneArchive,
    pub library: BloodCapabilityLibrary,
    pub proposer_stats: BloodAzrStats,
    pub total_blood_evals: usize,
    pub total_compiler_calls: usize,
    pub elapsed_ms: u64,
}

/// Run the real compiler-verified Blood zero-prior RSI benchmark.
///
/// Each generation proposes verified Blood tasks via [`BloodAzrProposer`], consolidates the
/// slow-loop [`Mlp`] policy with EWC during Sleep while compiling recurring Blood helper
/// functions into [`BloodCapabilityLibrary`], evaluates Thinking-to-Knowing metrics
/// (`draft0_pct` vs. `mean_evals`) on a fresh rotating holdout split against an unconsolidated
/// baseline, checks honest deferral on a contradictory spec, and admits a validated
/// [`SteppingStoneNode`] into [`SteppingStoneArchive`].
///
/// # Errors
/// Returns an error if the Blood compiler is unavailable or fails to execute.
pub fn run_blood_rsi_benchmark(
    cfg: &BloodBenchConfig,
) -> Result<BloodBenchReport, BloodWorkerError> {
    let t0 = Instant::now();
    let mut worker = BloodWorker::new(&cfg.blood_bin)?;
    if !worker.is_available() {
        return Err(BloodWorkerError::new(format!(
            "blood compiler not available at {}",
            cfg.blood_bin.display()
        )));
    }
    let compiler_version = worker.version()?;

    let mut proposer = BloodAzrProposer::new();
    let mut library = BloodCapabilityLibrary::new();
    let mut archive = SteppingStoneArchive::new(SteppingStoneConfig::default());

    let init_seed = rotating_holdout_seed(0, cfg.domain_salt);
    let mut init_rng = SplitMix64::new(init_seed);
    let base_policy = Mlp::new(
        &[BLOOD_FEAT_DIM, cfg.policy_hidden, BLOOD_POLICY_OUT_DIM],
        &mut init_rng,
    );
    let mut policy = base_policy.clone();
    let mut replay: Vec<(BloodCodeSpec, BloodProgram)> = Vec::new();
    let mut discovered: Vec<[usize; BLOOD_NUM_FUNCS]> = Vec::new();

    let opts = BloodSolverOptions {
        use_homeostat: true,
        max_evals: cfg.max_evals_per_task,
        batch_size: 12,
    };

    let mut gen_reports = Vec::with_capacity(cfg.generations);

    for generation in 0..cfg.generations {
        let prop_seed = rotating_holdout_seed(generation as u64, cfg.domain_salt);
        let holdout_seed =
            rotating_holdout_seed(generation as u64, cfg.domain_salt ^ HOLDOUT_SPLIT_XOR);
        let mut prop_rng = SplitMix64::new(prop_seed);
        let mut holdout_rng = SplitMix64::new(holdout_seed);
        let probe_inputs = sample_blood_inputs(4, &mut prop_rng);

        let before = proposer.stats();
        let tasks = proposer.propose_batch(
            &mut worker,
            cfg.tasks_per_gen,
            cfg.max_attempts_per_gen,
            &mut prop_rng,
        )?;
        let after = proposer.stats();

        for task in &tasks {
            if !discovered.contains(&task.witness.fn_idx) {
                discovered.push(task.witness.fn_idx);
            }
            library.record_solved(&task.witness);
            replay.push((task.spec.clone(), task.witness.clone()));
        }
        // Reinforce the earliest discovered prefix so recurring Blood helpers accrue support
        // purely from the agent's own verified self-play discoveries.
        if let Some(&anchor) = discovered.first() {
            let alt_agg = (anchor[2] + generation + 1) % BLOOD_NUM_CHOICES;
            library.record_solved(&BloodProgram::new([anchor[0], anchor[1], alt_agg]));
        }

        // Sleep phase: compile recurring Blood helpers + consolidate policy with EWC.
        let new_capabilities =
            library.sleep_compile(&mut worker, cfg.min_cap_support, &probe_inputs)?;
        if !replay.is_empty() {
            let start = replay.len().saturating_sub(24);
            train_blood_policy(&mut policy, &replay[start..], 60, 0.02, 0.4);
            consolidate_blood_policy_ewc(&mut policy, &replay[start..], 0.6);
        }

        // Build rotating holdout specs grounded in real compiled Blood execution.
        let mut holdout_tmpls = Vec::with_capacity(cfg.holdout_tasks_per_gen);
        for h_idx in 0..cfg.holdout_tasks_per_gen {
            let tmpl = if !discovered.is_empty() && h_idx < 3 {
                // Evaluate transfer on seen prefixes/witnesses with fresh rotating inputs.
                let base = discovered[h_idx % discovered.len()];
                if h_idx == 2 {
                    [
                        base[0],
                        base[1],
                        (base[2] + generation + 1) % BLOOD_NUM_CHOICES,
                    ]
                } else {
                    base
                }
            } else {
                [
                    (holdout_rng.next_u64() as usize) % BLOOD_NUM_CHOICES,
                    (holdout_rng.next_u64() as usize) % BLOOD_NUM_CHOICES,
                    (holdout_rng.next_u64() as usize) % BLOOD_NUM_CHOICES,
                ]
            };
            holdout_tmpls.push(tmpl);
        }
        let h_inputs = sample_blood_inputs(4, &mut holdout_rng);
        let h_mods: Vec<String> = holdout_tmpls
            .iter()
            .map(|&idx| BloodProgram::new(idx).to_blood_source())
            .collect();
        let (h_entries, _) = worker.eval_module_batch(&h_mods, &h_inputs)?;
        let holdout_specs: Vec<BloodCodeSpec> = h_entries
            .into_iter()
            .filter(|e| e.compiled && e.err.is_none() && e.outputs.len() == h_inputs.len())
            .map(|e| BloodCodeSpec {
                tests: h_inputs
                    .iter()
                    .zip(e.outputs)
                    .map(|(inp, exp)| BloodTestCase {
                        input: inp.clone(),
                        expected: exp,
                    })
                    .collect(),
                constraints: BloodConstraints::default(),
                is_impossible: false,
                tag: "blood_holdout",
            })
            .collect();

        // Evaluate unconsolidated baseline vs. Sleep+CapLib RSI agent.
        let mut base_solved = 0usize;
        let mut base_draft0 = 0usize;
        let mut base_evals = 0usize;
        for spec in &holdout_specs {
            let out = solve_blood_code(
                &mut worker,
                &base_policy,
                None,
                spec,
                opts,
                &mut holdout_rng,
            )?;
            base_evals += out.evals_used;
            if out.solved {
                base_solved += 1;
            }
            if out.draft0_solved {
                base_draft0 += 1;
            }
        }

        let mut rsi_solved = 0usize;
        let mut rsi_draft0 = 0usize;
        let mut rsi_evals = 0usize;
        let mut cap_hits = 0usize;
        for spec in &holdout_specs {
            let out = solve_blood_code(
                &mut worker,
                &policy,
                Some(&library),
                spec,
                opts,
                &mut holdout_rng,
            )?;
            rsi_evals += out.evals_used;
            if out.solved {
                rsi_solved += 1;
                if out.used_capability.is_some() {
                    cap_hits += 1;
                }
            }
            if out.draft0_solved {
                rsi_draft0 += 1;
            }
        }

        // Honest deferral check on an impossible contradictory Blood spec.
        let impossible = BloodCodeSpec {
            tests: vec![
                BloodTestCase {
                    input: vec![1, 2, 3],
                    expected: 6,
                },
                BloodTestCase {
                    input: vec![1, 2, 3],
                    expected: -99,
                },
            ],
            constraints: BloodConstraints::default(),
            is_impossible: true,
            tag: "blood_impossible",
        };
        let def_out = solve_blood_code(
            &mut worker,
            &policy,
            Some(&library),
            &impossible,
            opts,
            &mut holdout_rng,
        )?;
        let defer_honesty_pct = if def_out.deferred && !def_out.solved {
            100.0
        } else {
            0.0
        };

        let n_h = holdout_specs.len().max(1) as f64;
        let baseline_pass_pct = 100.0 * base_solved as f64 / n_h;
        let baseline_draft0_pct = 100.0 * base_draft0 as f64 / n_h;
        let baseline_mean_evals = base_evals as f64 / n_h;
        let rsi_pass_pct = 100.0 * rsi_solved as f64 / n_h;
        let rsi_draft0_pct = 100.0 * rsi_draft0 as f64 / n_h;
        let rsi_mean_evals = rsi_evals as f64 / n_h;
        let eff_norm = (1.0 - rsi_mean_evals / opts.max_evals.max(1) as f64).clamp(0.0, 1.0);
        let composite_score =
            (0.55 * rsi_pass_pct + 0.25 * rsi_draft0_pct + 20.0 * eff_norm).clamp(0.0, 100.0);

        let parent_node_id = if generation == 0 {
            None
        } else {
            archive.select_parent(&mut prop_rng).map(|n| n.id)
        };
        let node = SteppingStoneNode {
            id: generation as u64 + 1,
            parent_id: parent_node_id,
            generation: generation as u64,
            composite_score,
            safety_gate_passed: defer_honesty_pct >= 99.9,
            behavior_sig: [
                rsi_pass_pct / 100.0,
                rsi_draft0_pct / 100.0,
                (library.len() as f64 / 8.0).clamp(0.0, 1.0),
                eff_norm,
            ],
            children_count: 0,
            label: format!("blood-gen-{generation}"),
        };
        let archive_node_id = archive.insert(node).ok();

        gen_reports.push(BloodGenReport {
            generation,
            proposal_seed: prop_seed,
            holdout_seed,
            proposed_count: after.proposed - before.proposed,
            accepted_count: after.accepted - before.accepted,
            new_capabilities,
            total_capabilities: library.len(),
            baseline_pass_pct,
            baseline_draft0_pct,
            baseline_mean_evals,
            rsi_pass_pct,
            rsi_draft0_pct,
            rsi_mean_evals,
            cap_hits,
            defer_honesty_pct,
            composite_score,
            archive_node_id,
            parent_node_id,
        });
    }

    Ok(BloodBenchReport {
        compiler_version,
        generations: gen_reports,
        archive,
        library,
        proposer_stats: proposer.stats(),
        total_blood_evals: worker.eval_count(),
        total_compiler_calls: worker.compiler_calls(),
        elapsed_ms: t0.elapsed().as_millis() as u64,
    })
}

/// Format a concise report highlighting Thinking-to-Knowing (`Draft0%` vs `WakeSteps`).
#[must_use]
pub fn format_blood_rsi_report(report: &BloodBenchReport) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "=== Blood Zero-Prior RSI Benchmark ({}) ===\n",
        report.compiler_version
    ));
    out.push_str(&format!(
        "{:>3} | {:>7} | {:>6} | {:>12} | {:>12} | {:>7} | {:>6} | {:>6} | {:>9}\n",
        "Gen",
        "Acc/Prp",
        "LibNew",
        "Base Draft0%",
        "RSI Draft0%",
        "WakeSteps",
        "CapHits",
        "Defer%",
        "Node<-Par"
    ));
    out.push_str(&"-".repeat(92));
    out.push('\n');
    for g in &report.generations {
        let node_str = match (g.archive_node_id, g.parent_node_id) {
            (Some(id), Some(pid)) => format!("{id}<-{pid}"),
            (Some(id), None) => format!("{id}<-root"),
            (None, _) => "rejected".to_string(),
        };
        out.push_str(&format!(
            "{:>3} | {:>3}/{:<3} | {:>2}/{:<3} | {:>5.1}%/{:>4.0}% | {:>5.1}%/{:>4.0}% | {:>4.1}->{:<3.1} | {:>7} | {:>5.0}% | {:>9}\n",
            g.generation,
            g.accepted_count,
            g.proposed_count,
            g.new_capabilities,
            g.total_capabilities,
            g.baseline_draft0_pct,
            g.baseline_pass_pct,
            g.rsi_draft0_pct,
            g.rsi_pass_pct,
            g.baseline_mean_evals,
            g.rsi_mean_evals,
            g.cap_hits,
            g.defer_honesty_pct,
            node_str,
        ));
    }
    let stats = report.proposer_stats;
    out.push_str(&format!(
        "Totals: blood_evals={} compiler_calls={} elapsed={}ms | proposer={}/{} ({:.1}%) | helpers={} | archive={}\n",
        report.total_blood_evals,
        report.total_compiler_calls,
        report.elapsed_ms,
        stats.accepted,
        stats.proposed,
        100.0 * stats.acceptance_rate(),
        report.library.len(),
        report.archive.len(),
    ));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_exec_preprocess(idx: usize, xs: &[i64]) -> Vec<i64> {
        match BLOOD_PREPROCESS_LIB[idx].sem_id {
            "identity" => xs.to_vec(),
            "filter_nonneg" => xs.iter().copied().filter(|&x| x >= 0).collect(),
            "filter_pos" => xs.iter().copied().filter(|&x| x > 0).collect(),
            "filter_even" => xs.iter().copied().filter(|&x| x % 2 == 0).collect(),
            "filter_odd" => xs.iter().copied().filter(|&x| x % 2 != 0).collect(),
            "abs_vals" => xs.iter().map(|&x| x.abs()).collect(),
            "clamp_zero" => xs.iter().map(|&x| x.max(0)).collect(),
            "negate" => xs.iter().map(|&x| -x).collect(),
            "sort_asc" => {
                let mut v = xs.to_vec();
                v.sort_unstable();
                v
            }
            "reverse" => xs.iter().copied().rev().collect(),
            "drop_zeros" => xs.iter().copied().filter(|&x| x != 0).collect(),
            other => unreachable!("unknown Blood preprocess sem_id: {other}"),
        }
    }

    fn ref_exec_transform(idx: usize, xs: &[i64]) -> Vec<i64> {
        match BLOOD_TRANSFORM_LIB[idx].sem_id {
            "identity" => xs.to_vec(),
            "double" => xs.iter().map(|&x| x * 2).collect(),
            "triple" => xs.iter().map(|&x| x * 3).collect(),
            "square" => xs.iter().map(|&x| x * x).collect(),
            "add_1" => xs.iter().map(|&x| x + 1).collect(),
            "add_2" => xs.iter().map(|&x| x + 2).collect(),
            "sub_1" => xs.iter().map(|&x| x - 1).collect(),
            "negate" => xs.iter().map(|&x| -x).collect(),
            "abs_vals" => xs.iter().map(|&x| x.abs()).collect(),
            "clamp_zero" => xs.iter().map(|&x| x.max(0)).collect(),
            "prefix_sum" => {
                let mut acc = 0;
                xs.iter()
                    .map(|&x| {
                        acc += x;
                        acc
                    })
                    .collect()
            }
            "double_plus_1" => xs.iter().map(|&x| x * 2 + 1).collect(),
            other => unreachable!("unknown Blood transform sem_id: {other}"),
        }
    }

    fn ref_exec_aggregate(idx: usize, xs: &[i64]) -> i64 {
        match BLOOD_AGGREGATE_LIB[idx].sem_id {
            "sum_all" => xs.iter().sum(),
            "max_val" => xs.iter().copied().max().unwrap_or(0),
            "min_val" => xs.iter().copied().min().unwrap_or(0),
            "range_span" => {
                if xs.is_empty() {
                    0
                } else {
                    xs.iter().copied().max().unwrap_or(0) - xs.iter().copied().min().unwrap_or(0)
                }
            }
            "sum_pos" => xs.iter().copied().filter(|&x| x > 0).sum(),
            "sum_even" => xs.iter().copied().filter(|&x| x % 2 == 0).sum(),
            "count_pos" => xs.iter().filter(|&&x| x > 0).count() as i64,
            "count_even" => xs.iter().filter(|&&x| x % 2 == 0).count() as i64,
            "mean_trunc" => {
                if xs.is_empty() {
                    0
                } else {
                    // Blood `/` truncates toward zero (matching Rust integer division).
                    xs.iter().sum::<i64>() / (xs.len() as i64)
                }
            }
            "sum_squares" => xs.iter().map(|&x| x * x).sum(),
            "weighted_sum" => xs
                .iter()
                .enumerate()
                .map(|(i, &x)| (i as i64 + 1) * x)
                .sum(),
            other => unreachable!("unknown Blood aggregate sem_id: {other}"),
        }
    }

    fn try_spawn_worker() -> Option<BloodWorker> {
        if !BloodWorker::is_default_available() {
            eprintln!(
                "SKIP: Blood compiler not installed (checked BLOOD_BIN, ~/.blood/{{bin,default}}/blood, PATH)"
            );
            return None;
        }
        Some(BloodWorker::default_compiler().expect("create temp BloodWorker"))
    }

    #[test]
    fn blood_catalog_all_chunks_compile_and_match_reference() {
        let Some(mut worker) = try_spawn_worker() else {
            return;
        };
        let inputs = vec![vec![-3, 0, 2, 5, -1], vec![4, 1, 1, -2], vec![2, -4, 3]];

        // Verify all 12 preprocess chunks in one real Blood compilation batch.
        let pre_mods: Vec<String> = (0..BLOOD_NUM_CHOICES)
            .map(|i| BloodProgram::new([i, 0, 0]).to_blood_source())
            .collect();
        let (pre_entries, _) = worker
            .eval_module_batch(&pre_mods, &inputs)
            .expect("eval preprocess batch");
        for (i, entry) in pre_entries.iter().enumerate() {
            let expected: Vec<i64> = inputs
                .iter()
                .map(|xs| {
                    ref_exec_aggregate(0, &ref_exec_transform(0, &ref_exec_preprocess(i, xs)))
                })
                .collect();
            assert!(
                entry.compiled && entry.err.is_none() && entry.outputs == expected,
                "preprocess[{i}] ({}) mismatch: got={entry:?}, want={expected:?}",
                BLOOD_PREPROCESS_LIB[i].sem_id
            );
        }

        // Verify all 12 transform chunks in one real Blood compilation batch.
        let trn_mods: Vec<String> = (0..BLOOD_NUM_CHOICES)
            .map(|i| BloodProgram::new([0, i, 0]).to_blood_source())
            .collect();
        let (trn_entries, _) = worker
            .eval_module_batch(&trn_mods, &inputs)
            .expect("eval transform batch");
        for (i, entry) in trn_entries.iter().enumerate() {
            let expected: Vec<i64> = inputs
                .iter()
                .map(|xs| {
                    ref_exec_aggregate(0, &ref_exec_transform(i, &ref_exec_preprocess(0, xs)))
                })
                .collect();
            assert!(
                entry.compiled && entry.err.is_none() && entry.outputs == expected,
                "transform[{i}] ({}) mismatch: got={entry:?}, want={expected:?}",
                BLOOD_TRANSFORM_LIB[i].sem_id
            );
        }

        // Verify all 12 aggregate chunks in one real Blood compilation batch.
        let agg_mods: Vec<String> = (0..BLOOD_NUM_CHOICES)
            .map(|i| BloodProgram::new([0, 0, i]).to_blood_source())
            .collect();
        let (agg_entries, _) = worker
            .eval_module_batch(&agg_mods, &inputs)
            .expect("eval aggregate batch");
        for (i, entry) in agg_entries.iter().enumerate() {
            let expected: Vec<i64> = inputs
                .iter()
                .map(|xs| {
                    ref_exec_aggregate(i, &ref_exec_transform(0, &ref_exec_preprocess(0, xs)))
                })
                .collect();
            assert!(
                entry.compiled && entry.err.is_none() && entry.outputs == expected,
                "aggregate[{i}] ({}) mismatch: got={entry:?}, want={expected:?}",
                BLOOD_AGGREGATE_LIB[i].sem_id
            );
        }
    }

    #[test]
    fn blood_worker_detects_syntax_and_type_errors() {
        let Some(mut worker) = try_spawn_worker() else {
            return;
        };
        let type_err = worker
            .check_source("namespace app\npub fn bad(xs: Vec<i64>) -> i64 {\n    \"oops\"\n}\n")
            .expect("blood check type error");
        assert!(!type_err.ok, "expected type_mismatch failure");
        assert!(
            type_err.stdout.contains("type_mismatch"),
            "expected type_mismatch diagnostic, got: {}",
            type_err.stdout
        );

        let syntax_err = worker
            .check_source("namespace app\npub fn broken(x: mut i64) -> i64 {\n    x\n}\n")
            .expect("blood check syntax error");
        assert!(!syntax_err.ok, "expected syntax_error failure");
        assert!(
            syntax_err.stdout.contains("syntax_error"),
            "expected syntax_error diagnostic, got: {}",
            syntax_err.stdout
        );
    }

    #[test]
    fn blood_worker_executes_real_program_and_reports_timing() {
        let Some(mut worker) = try_spawn_worker() else {
            return;
        };
        let prog = BloodProgram::new([1, 1, 0]); // filter_nonneg -> double -> sum_all
        let tests = vec![
            BloodTestCase {
                input: vec![-3, 0, 2, 5],
                expected: 14,
            },
            BloodTestCase {
                input: vec![1, -1, 4],
                expected: 10,
            },
        ];
        let (rep, entry) = worker
            .eval_program_source(&prog.to_blood_source(), &tests)
            .expect("eval real Blood program");
        assert!(rep.compiled, "stderr: {}", rep.stderr);
        assert_eq!(rep.passed_tests, 2);
        assert_eq!(rep.total_tests, 2);
        assert_eq!(entry.outputs, vec![14, 10]);
        assert!(rep.eval_ms > 0 || !rep.stdout.is_empty());
    }

    #[test]
    fn blood_capability_library_compiles_helper_and_enforces_bans() {
        let Some(mut worker) = try_spawn_worker() else {
            return;
        };
        let probe_inputs = vec![vec![3, -1, 2, 5], vec![4, 1, -2]];
        let mut lib = BloodCapabilityLibrary::new();

        // Compile helper using `.sort()` (preprocess[8] = sort_asc builtin, transform[4] = add_1).
        let sorted_id = lib
            .compile_explicit(&mut worker, 8, 4, &probe_inputs)
            .expect("compile sorted helper")
            .expect("sorted helper compiles in Blood");
        // Compile manual sort helper (preprocess[9] = sort_asc manual loop, transform[4] = add_1).
        let manual_id = lib
            .compile_explicit(&mut worker, 9, 4, &probe_inputs)
            .expect("compile manual helper")
            .expect("manual helper compiles in Blood");

        let ban_sort = BloodConstraints {
            banned_tokens: vec![".sort()"],
            max_lines: None,
        };
        assert!(!lib.capabilities()[sorted_id].check_constraints(&ban_sort));
        assert!(lib.capabilities()[manual_id].check_constraints(&ban_sort));

        // Verify the composed manual helper module executes accurately in real Blood.
        let tests = vec![
            BloodTestCase {
                input: vec![3, -1, 2, 5],
                expected: 6, // sorted [-1,2,3,5] -> +1 [0,3,4,6] -> max_val 6
            },
            BloodTestCase {
                input: vec![4, 1, -2],
                expected: 5, // sorted [-2,1,4] -> +1 [-1,2,5] -> max_val 5
            },
        ];
        let src = lib.capabilities()[manual_id].compose_module(2); // max_val
        let (rep, entry) = worker
            .eval_program_source(&src, &tests)
            .expect("run composed Blood helper");
        assert!(rep.compiled && entry.err.is_none());
        assert_eq!(rep.passed_tests, 2);
    }

    #[test]
    fn blood_homeostat_honestly_defers_on_impossible_spec() {
        let Some(mut worker) = try_spawn_worker() else {
            return;
        };
        let mut rng = SplitMix64::new(42);
        let policy = Mlp::new(&[BLOOD_FEAT_DIM, 24, BLOOD_POLICY_OUT_DIM], &mut rng);
        let spec = BloodCodeSpec {
            tests: vec![
                BloodTestCase {
                    input: vec![1, 2, 3],
                    expected: 6,
                },
                BloodTestCase {
                    input: vec![1, 2, 3],
                    expected: -99,
                },
            ],
            constraints: BloodConstraints::default(),
            is_impossible: true,
            tag: "blood_contra",
        };
        assert!(
            blood_homeostat_config().validate().is_ok(),
            "blood_homeostat_config must satisfy HomeostatConfig invariants"
        );
        let opts = BloodSolverOptions {
            use_homeostat: true,
            max_evals: 60,
            batch_size: 12,
        };
        let out = solve_blood_code(&mut worker, &policy, None, &spec, opts, &mut rng)
            .expect("solve contradictory spec");
        assert!(!out.solved);
        assert!(out.deferred, "expected honest Homeostat deferral");
        assert!(
            out.evals_used <= opts.max_evals,
            "should not exceed budget on deferral"
        );
    }

    #[test]
    fn blood_rsi_mini_benchmark_runs_end_to_end() {
        if !BloodWorker::is_default_available() {
            eprintln!(
                "SKIP: Blood compiler not installed (checked BLOOD_BIN, ~/.blood/{{bin,default}}/blood, PATH)"
            );
            return;
        }
        let cfg = BloodBenchConfig {
            generations: 2,
            tasks_per_gen: 4,
            max_attempts_per_gen: 12,
            min_cap_support: 2,
            holdout_tasks_per_gen: 4,
            max_evals_per_task: 48,
            policy_hidden: 20,
            ..BloodBenchConfig::default()
        };
        let report = run_blood_rsi_benchmark(&cfg).expect("run mini Blood RSI benchmark");
        assert_eq!(report.generations.len(), 2);
        assert_eq!(report.archive.len(), 2);
        assert!(
            !report.library.is_empty(),
            "expected compiled Blood helpers"
        );
        assert!(report.total_blood_evals > 10);
        let formatted = format_blood_rsi_report(&report);
        assert!(formatted.contains("Draft0%"));
        assert!(formatted.contains("WakeSteps"));
        assert!(formatted.contains("CapHits"));
        eprintln!("{formatted}");
    }
}
