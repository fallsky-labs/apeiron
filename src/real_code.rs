//! Real compiler-verified Python code synthesis benchmark.
//!
//! Scales the closed-loop architecture — overlapping multi-chunk modules with
//! live seam contracts, a multi-invariant satisficing region `R(I, S)`, the
//! unmodified [`HomeostatState`] dynamical controller, a Fisher/EWC-regularized
//! [`Mlp`] slow policy trained via Wake/Sleep consolidation, and a Goldilocks
//! constraint mutator — to **real executable Python source code** compiled,
//! AST-inspected, and executed by a persistent `/usr/bin/python3` worker.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use crate::homeostat::{HomeostatConfig, HomeostatState, Regime};
use crate::math::{SplitMix64, Vec2};
use crate::policy::Mlp;
use crate::rig::RigState;
use crate::senses::SenseReport;
use crate::telemetry::{
    popoviciu_contrast, rotating_holdout_seed, ContrastGovernorConfig, SteppingStoneArchive,
    SteppingStoneConfig, SteppingStoneNode, HOLDOUT_DOMAIN_SYNTH,
};

/// Number of cooperating Python functions in every synthesized module.
pub const NUM_FUNCS: usize = 3;
/// Number of overlap seam contracts (`preprocess -> transform`, `transform -> aggregate`).
pub const NUM_SEAMS: usize = 2;
/// Number of coordinates in each runtime seam summary signature.
pub const SEAM_SIG_DIM: usize = 8;
/// Tolerance for live runtime overlap seam contracts.
pub const SEAM_TOL: f64 = 0.08;
/// Dimension of the scale-free feature vector fed to the slow-loop [`Mlp`].
pub const PY_FEAT_DIM: usize = 24;

/// Persistent Python worker script reading JSON evaluation requests line-by-line
/// from stdin and writing compact pipe-delimited telemetry back to stdout.
const PY_WORKER_SCRIPT: &str = r#"
import ast, json, sys

SAFE_BUILTINS = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "int": int,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "range": range,
    "reversed": reversed,
    "set": set,
    "sorted": sorted,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "ZeroDivisionError": ZeroDivisionError,
    "IndexError": IndexError,
}

def _sig(seqs):
    total_len = 0
    count = 0
    s_val = 0.0
    lo = None
    hi = None
    nonneg = 0
    mono_ok = 0
    mono_tot = 0
    zeros = 0
    even_cnt = 0
    for seq in seqs:
        total_len += len(seq)
        for i, v in enumerate(seq):
            fv = float(v)
            s_val += fv
            count += 1
            if lo is None or fv < lo:
                lo = fv
            if hi is None or fv > hi:
                hi = fv
            if v >= 0:
                nonneg += 1
            if v == 0:
                zeros += 1
            if v % 2 == 0:
                even_cnt += 1
            if i + 1 < len(seq):
                mono_tot += 1
                if seq[i + 1] >= v:
                    mono_ok += 1
    if count == 0:
        return [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
    mean = s_val / count
    avg_len = total_len / max(1, len(seqs))
    return [
        mean / 10.0,
        lo / 15.0,
        hi / 15.0,
        nonneg / count,
        (mono_ok / mono_tot) if mono_tot > 0 else 1.0,
        even_cnt / count,
        zeros / count,
        avg_len / 8.0,
    ]

def _sig_dist(a, b):
    tot = 0.0
    for x, y in zip(a, b):
        d = abs(x - y)
        tot += d if d < 2.0 else 2.0
    return tot / len(a)

def _fmt_sig(sig):
    return ",".join(f"{v:.5f}" for v in sig)

def _analyze_ast(tree, banned_builtins, banned_ast):
    nodes = 0
    for_loops = 0
    while_loops = 0
    comps = 0
    lambdas = 0
    appends = 0
    banned_hits = 0
    fn_banned = [0, 0, 0]
    fn_map = {"preprocess": 0, "transform": 1, "aggregate": 2}

    def walk_node(n, fn_idx):
        nonlocal nodes, for_loops, while_loops, comps, lambdas, appends, banned_hits
        nodes += 1
        cur_idx = fn_idx
        if isinstance(n, ast.FunctionDef) and n.name in fn_map:
            cur_idx = fn_map[n.name]
        name = type(n).__name__
        if name in banned_ast:
            banned_hits += 1
            if cur_idx >= 0:
                fn_banned[cur_idx] += 1
        if isinstance(n, ast.For):
            for_loops += 1
        elif isinstance(n, ast.While):
            while_loops += 1
        elif isinstance(n, (ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp)):
            comps += 1
        elif isinstance(n, ast.Lambda):
            lambdas += 1
        elif isinstance(n, ast.Call):
            if isinstance(n.func, ast.Name) and n.func.id in banned_builtins:
                banned_hits += 1
                if cur_idx >= 0:
                    fn_banned[cur_idx] += 1
            elif isinstance(n.func, ast.Attribute) and n.func.attr == "append":
                appends += 1
        for child in ast.iter_child_nodes(n):
            walk_node(child, cur_idx)

    walk_node(tree, -1)
    func_sig = comps * 2.0 + lambdas * 2.0 + (1.0 if (for_loops == 0 and while_loops == 0) else 0.0)
    imp_sig = for_loops * 2.0 + while_loops * 1.5 + appends * 1.0
    func_score = 0.5 if (func_sig + imp_sig == 0.0) else (func_sig / (func_sig + imp_sig))
    return nodes, banned_hits, fn_banned, func_score

sys.setrecursionlimit(200)
zero_sig = [0.0] * 8

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    if req.get("op") == "exec_outputs":
        src = req["src"]
        inputs = req["inputs"]
        try:
            tree = ast.parse(src, "<proposer>", "exec")
            code = compile(tree, "<proposer>", "exec")
            ns = {"__builtins__": SAFE_BUILTINS}
            exec(code, ns)
            fn_pre = ns["preprocess"]
            fn_trn = ns["transform"]
            fn_agg = ns["aggregate"]
            fn_solve = ns["solve"]
            outs = []
            m1_list = []
            m2_list = []
            for inp in inputs:
                m1 = fn_pre(list(inp))
                if not isinstance(m1, list):
                    raise TypeError("preprocess_not_list")
                m2 = fn_trn(list(m1))
                if not isinstance(m2, list):
                    raise TypeError("transform_not_list")
                out = fn_agg(list(m2))
                if not isinstance(out, int) or isinstance(out, bool):
                    raise TypeError("aggregate_not_int")
                if fn_solve(list(inp)) != out:
                    raise RuntimeError("solve_mismatch")
                m1_list.append(m1)
                m2_list.append(m2)
                outs.append(str(out))
            s0 = _sig(m1_list) if m1_list else zero_sig
            s1 = _sig(m2_list) if m2_list else zero_sig
            print(f"OK|{','.join(outs)}|{_fmt_sig(s0)}|{_fmt_sig(s1)}", flush=True)
        except Exception as exc:
            print(f"ERR|{type(exc).__name__}", flush=True)
        continue

    src = req["src"]
    tests = req["tests"]
    banned_builtins = set(req.get("banned_builtins", ()))
    banned_ast = set(req.get("banned_ast", ()))
    max_nodes = req.get("max_ast_nodes")
    exp_s0 = req.get("exp_s0")
    exp_s1 = req.get("exp_s1")

    try:
        tree = ast.parse(src, "<candidate>", "exec")
        code = compile(tree, "<candidate>", "exec")
    except Exception as exc:
        print(f"0|0|0|{len(tests)}|1.00000|0|0|0,0,0|0.00000|1.00000|1.00000|{_fmt_sig(zero_sig)}|{_fmt_sig(zero_sig)}|{type(exc).__name__}", flush=True)
        continue

    ast_nodes, banned_hits, fn_banned, func_score = _analyze_ast(tree, banned_builtins, banned_ast)
    if max_nodes is not None and ast_nodes > max_nodes:
        banned_hits += 1

    ns = {"__builtins__": SAFE_BUILTINS}
    try:
        exec(code, ns)
        fn_pre = ns["preprocess"]
        fn_trn = ns["transform"]
        fn_agg = ns["aggregate"]
        fn_solve = ns["solve"]
    except Exception as exc:
        print(f"1|0|0|{len(tests)}|1.00000|{ast_nodes}|{banned_hits}|{fn_banned[0]},{fn_banned[1]},{fn_banned[2]}|{func_score:.5f}|1.00000|1.00000|{_fmt_sig(zero_sig)}|{_fmt_sig(zero_sig)}|{type(exc).__name__}", flush=True)
        continue

    mid1_list = []
    mid2_list = []
    exact = 0
    err_sum = 0.0
    runtime_ok = 1
    err_kind = "ok"

    for inp, expected in tests:
        try:
            m1 = fn_pre(list(inp))
            if not isinstance(m1, list):
                raise TypeError("preprocess_not_list")
            m2 = fn_trn(list(m1))
            if not isinstance(m2, list):
                raise TypeError("transform_not_list")
            out = fn_agg(list(m2))
            if not isinstance(out, int) or isinstance(out, bool):
                raise TypeError("aggregate_not_int")
            # Confirm top-level composition matches stage execution.
            check_out = fn_solve(list(inp))
            if check_out != out:
                raise RuntimeError("solve_mismatch")
        except Exception as exc:
            runtime_ok = 0
            err_kind = type(exc).__name__
            err_sum += 1.0
            continue
        mid1_list.append(m1)
        mid2_list.append(m2)
        if out == expected:
            exact += 1
        else:
            d = abs(out - expected)
            err_sum += d / (d + 8.0)

    n_tests = max(1, len(tests))
    norm_err = err_sum / n_tests
    s0 = _sig(mid1_list) if mid1_list else zero_sig
    s1 = _sig(mid2_list) if mid2_list else zero_sig
    seam0_err = _sig_dist(s0, exp_s0) if exp_s0 is not None else 0.0
    seam1_err = _sig_dist(s1, exp_s1) if exp_s1 is not None else 0.0
    fb = f"{fn_banned[0]},{fn_banned[1]},{fn_banned[2]}"
    print(f"1|{runtime_ok}|{exact}|{len(tests)}|{norm_err:.5f}|{ast_nodes}|{banned_hits}|{fb}|{func_score:.5f}|{seam0_err:.5f}|{seam1_err:.5f}|{_fmt_sig(s0)}|{_fmt_sig(s1)}|{err_kind}", flush=True)
"#;

/// Error returned when spawning or communicating with the persistent Python worker fails.
#[derive(Debug)]
pub struct PythonWorkerError {
    message: String,
}

impl PythonWorkerError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for PythonWorkerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for PythonWorkerError {}

/// Single integer-list -> integer unit test case executed in Python.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TestCase {
    pub input: Vec<i32>,
    pub expected: i32,
}

/// Real compiler/AST constraints enforced inside the Python interpreter.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AstConstraints {
    pub banned_builtins: Vec<&'static str>,
    pub banned_ast: Vec<&'static str>,
    pub max_ast_nodes: Option<usize>,
}

impl AstConstraints {
    /// True when no AST or builtin restrictions are active.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.banned_builtins.is_empty()
            && self.banned_ast.is_empty()
            && self.max_ast_nodes.is_none()
    }
}

/// Normalized summary signature across a batch of intermediate Python `list[int]` values.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SeamSig {
    pub vals: [f64; SEAM_SIG_DIM],
}

impl SeamSig {
    /// Mean capped L1 distance between two seam signatures.
    #[must_use]
    pub fn distance(&self, rhs: &Self) -> f64 {
        let mut tot = 0.0;
        for (a, b) in self.vals.iter().zip(&rhs.vals) {
            tot += (a - b).abs().min(2.0);
        }
        tot / (SEAM_SIG_DIM as f64)
    }
}

/// Verified outputs and live seam signatures returned by [`PythonWorker::exec_outputs`].
#[derive(Clone, Debug, PartialEq)]
pub struct PyExecTrace {
    pub outputs: Vec<i32>,
    pub seam0_sig: SeamSig,
    pub seam1_sig: SeamSig,
}

/// Raw telemetry returned directly from the real Python 3.14 interpreter.
#[derive(Clone, Debug)]
pub struct RawPyEval {
    pub compile_ok: bool,
    pub runtime_ok: bool,
    pub exact_hits: usize,
    pub total_tests: usize,
    pub norm_err: f64,
    pub ast_nodes: usize,
    pub banned_hits: usize,
    pub fn_banned: [usize; NUM_FUNCS],
    pub func_score: f64,
    pub seam0_err: f64,
    pub seam1_err: f64,
    pub seam0_sig: SeamSig,
    pub seam1_sig: SeamSig,
    pub err_kind: String,
}

/// Persistent `python3` subprocess verifying candidate Python modules over piped stdin/stdout.
pub struct PythonWorker {
    child: Child,
    stdin: Option<BufWriter<ChildStdin>>,
    stdout: BufReader<ChildStdout>,
    line_buf: String,
    eval_count: usize,
}

impl fmt::Debug for PythonWorker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PythonWorker")
            .field("pid", &self.child.id())
            .field("eval_count", &self.eval_count)
            .finish()
    }
}

impl PythonWorker {
    /// Spawn a persistent `python3` worker using `/usr/bin/python3` with PATH fallback.
    ///
    /// # Errors
    /// Returns an error if no usable `python3` binary can be spawned with piped stdio.
    pub fn spawn() -> Result<Self, PythonWorkerError> {
        let spawn_bin = |bin: &str| {
            Command::new(bin)
                .args(["-u", "-c", PY_WORKER_SCRIPT])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
        };
        let mut child = spawn_bin("/usr/bin/python3")
            .or_else(|_| spawn_bin("python3"))
            .map_err(|e| PythonWorkerError::new(format!("failed to spawn python3 worker: {e}")))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| PythonWorkerError::new("python3 worker stdin missing"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| PythonWorkerError::new("python3 worker stdout missing"))?;
        Ok(Self {
            child,
            stdin: Some(BufWriter::new(stdin)),
            stdout: BufReader::new(stdout),
            line_buf: String::with_capacity(256),
            eval_count: 0,
        })
    }

    /// Total number of real Python evaluations dispatched through this worker.
    #[must_use]
    pub fn eval_count(&self) -> usize {
        self.eval_count
    }

    /// Compile, AST-inspect, and execute `src` against `tests` inside Python.
    ///
    /// # Errors
    /// Returns an error if the worker process exits unexpectedly or emits malformed output.
    pub fn eval_source(
        &mut self,
        src: &str,
        tests: &[TestCase],
        constraints: &AstConstraints,
        exp_seams: Option<(SeamSig, SeamSig)>,
    ) -> Result<RawPyEval, PythonWorkerError> {
        let payload = encode_request_json(src, tests, constraints, exp_seams);
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| PythonWorkerError::new("python3 worker stdin closed"))?;
        stdin
            .write_all(payload.as_bytes())
            .and_then(|()| stdin.write_all(b"\n"))
            .and_then(|()| stdin.flush())
            .map_err(|e| PythonWorkerError::new(format!("write to python3 worker failed: {e}")))?;

        self.line_buf.clear();
        let n = self
            .stdout
            .read_line(&mut self.line_buf)
            .map_err(|e| PythonWorkerError::new(format!("read from python3 worker failed: {e}")))?;
        if n == 0 {
            return Err(PythonWorkerError::new(
                "python3 worker closed stdout unexpectedly",
            ));
        }
        self.eval_count += 1;
        parse_worker_line(self.line_buf.trim())
    }

    /// Execute `src` on `inputs` directly inside Python and return outputs plus seam signatures.
    ///
    /// Returns `Ok(Err(err_kind))` when the candidate Python code fails to compile, raises
    /// at runtime, violates stage types, mismatches `solve`, or overflows `i32`.
    ///
    /// # Errors
    /// Returns an error if communicating with the Python worker process fails.
    pub fn exec_outputs(
        &mut self,
        src: &str,
        inputs: &[Vec<i32>],
    ) -> Result<Result<PyExecTrace, String>, PythonWorkerError> {
        let payload = encode_exec_outputs_json(src, inputs);
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| PythonWorkerError::new("python3 worker stdin closed"))?;
        stdin
            .write_all(payload.as_bytes())
            .and_then(|()| stdin.write_all(b"\n"))
            .and_then(|()| stdin.flush())
            .map_err(|e| PythonWorkerError::new(format!("write to python3 worker failed: {e}")))?;

        self.line_buf.clear();
        let n = self
            .stdout
            .read_line(&mut self.line_buf)
            .map_err(|e| PythonWorkerError::new(format!("read from python3 worker failed: {e}")))?;
        if n == 0 {
            return Err(PythonWorkerError::new(
                "python3 worker closed stdout unexpectedly",
            ));
        }
        self.eval_count += 1;
        parse_exec_outputs_line(self.line_buf.trim())
    }
}

impl Drop for PythonWorker {
    fn drop(&mut self) {
        // Close stdin first so Python exits its read loop cleanly, then reap the process.
        drop(self.stdin.take());
        if self.child.wait().is_err() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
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
    out.push('"');
}

fn push_sig_json(out: &mut String, sig: &SeamSig) {
    out.push('[');
    for (i, v) in sig.vals.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!("{v:.6}"));
    }
    out.push(']');
}

fn encode_request_json(
    src: &str,
    tests: &[TestCase],
    constraints: &AstConstraints,
    exp_seams: Option<(SeamSig, SeamSig)>,
) -> String {
    let mut out = String::with_capacity(src.len() + 256);
    out.push_str("{\"src\":");
    push_json_str(&mut out, src);
    out.push_str(",\"tests\":[");
    for (i, tc) in tests.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("[[");
        for (j, x) in tc.input.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            out.push_str(&x.to_string());
        }
        out.push_str("],");
        out.push_str(&tc.expected.to_string());
        out.push(']');
    }
    out.push_str("],\"banned_builtins\":[");
    for (i, b) in constraints.banned_builtins.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_json_str(&mut out, b);
    }
    out.push_str("],\"banned_ast\":[");
    for (i, b) in constraints.banned_ast.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_json_str(&mut out, b);
    }
    out.push(']');
    if let Some(max_nodes) = constraints.max_ast_nodes {
        out.push_str(&format!(",\"max_ast_nodes\":{max_nodes}"));
    }
    if let Some((s0, s1)) = exp_seams {
        out.push_str(",\"exp_s0\":");
        push_sig_json(&mut out, &s0);
        out.push_str(",\"exp_s1\":");
        push_sig_json(&mut out, &s1);
    }
    out.push('}');
    out
}

fn encode_exec_outputs_json(src: &str, inputs: &[Vec<i32>]) -> String {
    let mut out = String::with_capacity(src.len() + 192);
    out.push_str("{\"op\":\"exec_outputs\",\"src\":");
    push_json_str(&mut out, src);
    out.push_str(",\"inputs\":[");
    for (i, xs) in inputs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('[');
        for (j, x) in xs.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            out.push_str(&x.to_string());
        }
        out.push(']');
    }
    out.push_str("]}");
    out
}

fn parse_exec_outputs_line(line: &str) -> Result<Result<PyExecTrace, String>, PythonWorkerError> {
    if let Some(err_kind) = line.strip_prefix("ERR|") {
        return Ok(Err(err_kind.to_string()));
    }
    let parts: Vec<&str> = line.split('|').collect();
    if parts.len() != 4 || parts[0] != "OK" {
        return Err(PythonWorkerError::new(format!(
            "malformed exec_outputs response from python3 worker: '{line}'"
        )));
    }
    let mut outputs = Vec::new();
    if !parts[1].is_empty() {
        for tok in parts[1].split(',') {
            let Ok(v) = tok.parse::<i32>() else {
                return Ok(Err("IntOverflow".to_string()));
            };
            outputs.push(v);
        }
    }
    let seam0_sig = parse_sig_csv(parts[2])?;
    let seam1_sig = parse_sig_csv(parts[3])?;
    Ok(Ok(PyExecTrace {
        outputs,
        seam0_sig,
        seam1_sig,
    }))
}

fn parse_sig_csv(s: &str) -> Result<SeamSig, PythonWorkerError> {
    let mut vals = [0.0; SEAM_SIG_DIM];
    let mut count = 0usize;
    for (i, tok) in s.split(',').enumerate() {
        if i >= SEAM_SIG_DIM {
            return Err(PythonWorkerError::new("too many seam signature fields"));
        }
        vals[i] = tok
            .parse::<f64>()
            .map_err(|e| PythonWorkerError::new(format!("bad seam float '{tok}': {e}")))?;
        count += 1;
    }
    if count != SEAM_SIG_DIM {
        return Err(PythonWorkerError::new(format!(
            "expected {SEAM_SIG_DIM} seam fields, got {count}"
        )));
    }
    Ok(SeamSig { vals })
}

fn parse_worker_line(line: &str) -> Result<RawPyEval, PythonWorkerError> {
    let parts: Vec<&str> = line.split('|').collect();
    if parts.len() != 14 {
        return Err(PythonWorkerError::new(format!(
            "expected 14 fields from python3 worker, got {}: '{line}'",
            parts.len()
        )));
    }
    let parse_usize = |s: &str| {
        s.parse::<usize>()
            .map_err(|e| PythonWorkerError::new(format!("bad usize '{s}': {e}")))
    };
    let parse_f64 = |s: &str| {
        s.parse::<f64>()
            .map_err(|e| PythonWorkerError::new(format!("bad f64 '{s}': {e}")))
    };
    let mut fn_banned = [0usize; NUM_FUNCS];
    for (i, tok) in parts[7].split(',').enumerate() {
        if i < NUM_FUNCS {
            fn_banned[i] = parse_usize(tok)?;
        }
    }
    Ok(RawPyEval {
        compile_ok: parts[0] == "1",
        runtime_ok: parts[1] == "1",
        exact_hits: parse_usize(parts[2])?,
        total_tests: parse_usize(parts[3])?,
        norm_err: parse_f64(parts[4])?,
        ast_nodes: parse_usize(parts[5])?,
        banned_hits: parse_usize(parts[6])?,
        fn_banned,
        func_score: parse_f64(parts[8])?,
        seam0_err: parse_f64(parts[9])?,
        seam1_err: parse_f64(parts[10])?,
        seam0_sig: parse_sig_csv(parts[11])?,
        seam1_sig: parse_sig_csv(parts[12])?,
        err_kind: parts[13].to_string(),
    })
}

/// Coarse semantic family for orthogonal [`Regime::MacroReset`] jumps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FnFamily {
    Identity,
    Filter,
    Map,
    Order,
    Aggregate,
}

/// Primary coding idiom label for library organization and diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Idiom {
    Functional,
    Imperative,
}

/// Single real Python function implementation chunk.
#[derive(Clone, Copy, Debug)]
pub struct FnChunkSpec {
    pub sem_id: &'static str,
    pub family: FnFamily,
    pub idiom: Idiom,
    pub body: &'static str,
}

/// 50 idiomatic `preprocess(xs) -> list[int]` implementations spanning functional
/// comprehensions/filters/slices and explicit imperative/builtin-free loops.
pub const PREPROCESS_LIB: [FnChunkSpec; 50] = [
    // 1. identity (2)
    FnChunkSpec { sem_id: "identity", family: FnFamily::Identity, idiom: Idiom::Functional, body: "return xs[:]" },
    FnChunkSpec { sem_id: "identity", family: FnFamily::Identity, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    out.append(x)\nreturn out" },
    // 2. filter_nonneg (3)
    FnChunkSpec { sem_id: "filter_nonneg", family: FnFamily::Filter, idiom: Idiom::Functional, body: "return [x for x in xs if x >= 0]" },
    FnChunkSpec { sem_id: "filter_nonneg", family: FnFamily::Filter, idiom: Idiom::Functional, body: "return list(filter(lambda x: x >= 0, xs))" },
    FnChunkSpec { sem_id: "filter_nonneg", family: FnFamily::Filter, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    if x >= 0:\n        out.append(x)\nreturn out" },
    // 3. filter_pos (3)
    FnChunkSpec { sem_id: "filter_pos", family: FnFamily::Filter, idiom: Idiom::Functional, body: "return [x for x in xs if x > 0]" },
    FnChunkSpec { sem_id: "filter_pos", family: FnFamily::Filter, idiom: Idiom::Functional, body: "return list(filter(lambda x: x > 0, xs))" },
    FnChunkSpec { sem_id: "filter_pos", family: FnFamily::Filter, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    if x > 0:\n        out.append(x)\nreturn out" },
    // 4. filter_even (3)
    FnChunkSpec { sem_id: "filter_even", family: FnFamily::Filter, idiom: Idiom::Functional, body: "return [x for x in xs if x % 2 == 0]" },
    FnChunkSpec { sem_id: "filter_even", family: FnFamily::Filter, idiom: Idiom::Functional, body: "return list(filter(lambda x: x % 2 == 0, xs))" },
    FnChunkSpec { sem_id: "filter_even", family: FnFamily::Filter, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    if x % 2 == 0:\n        out.append(x)\nreturn out" },
    // 5. filter_odd (3)
    FnChunkSpec { sem_id: "filter_odd", family: FnFamily::Filter, idiom: Idiom::Functional, body: "return [x for x in xs if x % 2 != 0]" },
    FnChunkSpec { sem_id: "filter_odd", family: FnFamily::Filter, idiom: Idiom::Functional, body: "return list(filter(lambda x: x % 2 != 0, xs))" },
    FnChunkSpec { sem_id: "filter_odd", family: FnFamily::Filter, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    if x % 2 != 0:\n        out.append(x)\nreturn out" },
    // 6. abs_vals (3)
    FnChunkSpec { sem_id: "abs_vals", family: FnFamily::Map, idiom: Idiom::Functional, body: "return [abs(x) for x in xs]" },
    FnChunkSpec { sem_id: "abs_vals", family: FnFamily::Map, idiom: Idiom::Functional, body: "return [-x if x < 0 else x for x in xs]" },
    FnChunkSpec { sem_id: "abs_vals", family: FnFamily::Map, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    if x < 0:\n        out.append(-x)\n    else:\n        out.append(x)\nreturn out" },
    // 7. clamp_zero (3)
    FnChunkSpec { sem_id: "clamp_zero", family: FnFamily::Map, idiom: Idiom::Functional, body: "return [max(0, x) for x in xs]" },
    FnChunkSpec { sem_id: "clamp_zero", family: FnFamily::Map, idiom: Idiom::Functional, body: "return [x if x > 0 else 0 for x in xs]" },
    FnChunkSpec { sem_id: "clamp_zero", family: FnFamily::Map, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    if x > 0:\n        out.append(x)\n    else:\n        out.append(0)\nreturn out" },
    // 8. negate (2)
    FnChunkSpec { sem_id: "negate", family: FnFamily::Map, idiom: Idiom::Functional, body: "return [-x for x in xs]" },
    FnChunkSpec { sem_id: "negate", family: FnFamily::Map, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    out.append(-x)\nreturn out" },
    // 9. sort_asc (4) — builtin + selection + while insertion (no sorted, no for) + bubble
    FnChunkSpec { sem_id: "sort_asc", family: FnFamily::Order, idiom: Idiom::Functional, body: "return sorted(xs)" },
    FnChunkSpec { sem_id: "sort_asc", family: FnFamily::Order, idiom: Idiom::Imperative, body: "out = list(xs)\nfor i in range(len(out)):\n    m = i\n    for j in range(i + 1, len(out)):\n        if out[j] < out[m]:\n            m = j\n    out[i], out[m] = out[m], out[i]\nreturn out" },
    FnChunkSpec { sem_id: "sort_asc", family: FnFamily::Order, idiom: Idiom::Imperative, body: "out = list(xs)\ni = 1\nwhile i < len(out):\n    key = out[i]\n    j = i - 1\n    while j >= 0 and out[j] > key:\n        out[j + 1] = out[j]\n        j -= 1\n    out[j + 1] = key\n    i += 1\nreturn out" },
    FnChunkSpec { sem_id: "sort_asc", family: FnFamily::Order, idiom: Idiom::Imperative, body: "out = list(xs)\nn = len(out)\nfor i in range(n):\n    for j in range(0, n - i - 1):\n        if out[j] > out[j + 1]:\n            out[j], out[j + 1] = out[j + 1], out[j]\nreturn out" },
    // 10. sort_desc (3)
    FnChunkSpec { sem_id: "sort_desc", family: FnFamily::Order, idiom: Idiom::Functional, body: "return sorted(xs, reverse=True)" },
    FnChunkSpec { sem_id: "sort_desc", family: FnFamily::Order, idiom: Idiom::Functional, body: "return [-x for x in sorted([-v for v in xs])]" },
    FnChunkSpec { sem_id: "sort_desc", family: FnFamily::Order, idiom: Idiom::Imperative, body: "out = list(xs)\ni = 1\nwhile i < len(out):\n    key = out[i]\n    j = i - 1\n    while j >= 0 and out[j] < key:\n        out[j + 1] = out[j]\n        j -= 1\n    out[j + 1] = key\n    i += 1\nreturn out" },
    // 11. dedup_preserve (2)
    FnChunkSpec { sem_id: "dedup_preserve", family: FnFamily::Filter, idiom: Idiom::Functional, body: "return list(dict.fromkeys(xs))" },
    FnChunkSpec { sem_id: "dedup_preserve", family: FnFamily::Filter, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    if x not in out:\n        out.append(x)\nreturn out" },
    // 12. reverse (3)
    FnChunkSpec { sem_id: "reverse", family: FnFamily::Order, idiom: Idiom::Functional, body: "return xs[::-1]" },
    FnChunkSpec { sem_id: "reverse", family: FnFamily::Order, idiom: Idiom::Functional, body: "return list(reversed(xs))" },
    FnChunkSpec { sem_id: "reverse", family: FnFamily::Order, idiom: Idiom::Imperative, body: "out = []\nfor i in range(len(xs) - 1, -1, -1):\n    out.append(xs[i])\nreturn out" },
    // 13. drop_zeros (2)
    FnChunkSpec { sem_id: "drop_zeros", family: FnFamily::Filter, idiom: Idiom::Functional, body: "return [x for x in xs if x != 0]" },
    FnChunkSpec { sem_id: "drop_zeros", family: FnFamily::Filter, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    if x != 0:\n        out.append(x)\nreturn out" },
    // 14. clip_5 (2)
    FnChunkSpec { sem_id: "clip_5", family: FnFamily::Map, idiom: Idiom::Functional, body: "return [max(-5, min(5, x)) for x in xs]" },
    FnChunkSpec { sem_id: "clip_5", family: FnFamily::Map, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    v = x\n    if v < -5:\n        v = -5\n    if v > 5:\n        v = 5\n    out.append(v)\nreturn out" },
    // 15. shift_add_1 (2)
    FnChunkSpec { sem_id: "shift_add_1", family: FnFamily::Map, idiom: Idiom::Functional, body: "return [x + 1 for x in xs]" },
    FnChunkSpec { sem_id: "shift_add_1", family: FnFamily::Map, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    out.append(x + 1)\nreturn out" },
    // 16. shift_sub_1 (2)
    FnChunkSpec { sem_id: "shift_sub_1", family: FnFamily::Map, idiom: Idiom::Functional, body: "return [x - 1 for x in xs]" },
    FnChunkSpec { sem_id: "shift_sub_1", family: FnFamily::Map, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    out.append(x - 1)\nreturn out" },
    // 17. first_half (2)
    FnChunkSpec { sem_id: "first_half", family: FnFamily::Filter, idiom: Idiom::Functional, body: "return xs[:len(xs) // 2]" },
    FnChunkSpec { sem_id: "first_half", family: FnFamily::Filter, idiom: Idiom::Imperative, body: "out = []\nh = len(xs) // 2\nfor i in range(h):\n    out.append(xs[i])\nreturn out" },
    // 18. unique_sorted (2)
    FnChunkSpec { sem_id: "unique_sorted", family: FnFamily::Order, idiom: Idiom::Functional, body: "return sorted(set(xs))" },
    FnChunkSpec { sem_id: "unique_sorted", family: FnFamily::Order, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    if x not in out:\n        i = len(out)\n        out.append(x)\n        while i > 0 and out[i - 1] > out[i]:\n            out[i - 1], out[i] = out[i], out[i - 1]\n            i -= 1\nreturn out" },
    // 19. keep_nonzero_abs (2)
    FnChunkSpec { sem_id: "keep_nonzero_abs", family: FnFamily::Filter, idiom: Idiom::Functional, body: "return [abs(x) for x in xs if x != 0]" },
    FnChunkSpec { sem_id: "keep_nonzero_abs", family: FnFamily::Filter, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    if x != 0:\n        out.append(-x if x < 0 else x)\nreturn out" },
    // 20. even_indices (2)
    FnChunkSpec { sem_id: "even_indices", family: FnFamily::Filter, idiom: Idiom::Functional, body: "return xs[::2]" },
    FnChunkSpec { sem_id: "even_indices", family: FnFamily::Filter, idiom: Idiom::Imperative, body: "out = []\nfor i in range(0, len(xs), 2):\n    out.append(xs[i])\nreturn out" },
];

/// 50 idiomatic `transform(xs) -> list[int]` implementations spanning functional
/// comprehensions/expressions and explicit imperative/builtin-free loops.
pub const TRANSFORM_LIB: [FnChunkSpec; 50] = [
    // 1. identity (2)
    FnChunkSpec { sem_id: "identity", family: FnFamily::Identity, idiom: Idiom::Functional, body: "return xs[:]" },
    FnChunkSpec { sem_id: "identity", family: FnFamily::Identity, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    out.append(x)\nreturn out" },
    // 2. double (2)
    FnChunkSpec { sem_id: "double", family: FnFamily::Map, idiom: Idiom::Functional, body: "return [x * 2 for x in xs]" },
    FnChunkSpec { sem_id: "double", family: FnFamily::Map, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    out.append(x * 2)\nreturn out" },
    // 3. triple (2)
    FnChunkSpec { sem_id: "triple", family: FnFamily::Map, idiom: Idiom::Functional, body: "return [x * 3 for x in xs]" },
    FnChunkSpec { sem_id: "triple", family: FnFamily::Map, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    out.append(x * 3)\nreturn out" },
    // 4. square (2)
    FnChunkSpec { sem_id: "square", family: FnFamily::Map, idiom: Idiom::Functional, body: "return [x * x for x in xs]" },
    FnChunkSpec { sem_id: "square", family: FnFamily::Map, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    out.append(x * x)\nreturn out" },
    // 5. add_1 (2)
    FnChunkSpec { sem_id: "add_1", family: FnFamily::Map, idiom: Idiom::Functional, body: "return [x + 1 for x in xs]" },
    FnChunkSpec { sem_id: "add_1", family: FnFamily::Map, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    out.append(x + 1)\nreturn out" },
    // 6. add_2 (2)
    FnChunkSpec { sem_id: "add_2", family: FnFamily::Map, idiom: Idiom::Functional, body: "return [x + 2 for x in xs]" },
    FnChunkSpec { sem_id: "add_2", family: FnFamily::Map, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    out.append(x + 2)\nreturn out" },
    // 7. sub_1 (2)
    FnChunkSpec { sem_id: "sub_1", family: FnFamily::Map, idiom: Idiom::Functional, body: "return [x - 1 for x in xs]" },
    FnChunkSpec { sem_id: "sub_1", family: FnFamily::Map, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    out.append(x - 1)\nreturn out" },
    // 8. sub_2 (2)
    FnChunkSpec { sem_id: "sub_2", family: FnFamily::Map, idiom: Idiom::Functional, body: "return [x - 2 for x in xs]" },
    FnChunkSpec { sem_id: "sub_2", family: FnFamily::Map, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    out.append(x - 2)\nreturn out" },
    // 9. negate (2)
    FnChunkSpec { sem_id: "negate", family: FnFamily::Map, idiom: Idiom::Functional, body: "return [-x for x in xs]" },
    FnChunkSpec { sem_id: "negate", family: FnFamily::Map, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    out.append(-x)\nreturn out" },
    // 10. abs_vals (3)
    FnChunkSpec { sem_id: "abs_vals", family: FnFamily::Map, idiom: Idiom::Functional, body: "return [abs(x) for x in xs]" },
    FnChunkSpec { sem_id: "abs_vals", family: FnFamily::Map, idiom: Idiom::Functional, body: "return [-x if x < 0 else x for x in xs]" },
    FnChunkSpec { sem_id: "abs_vals", family: FnFamily::Map, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    if x < 0:\n        out.append(-x)\n    else:\n        out.append(x)\nreturn out" },
    // 11. clamp_zero (3)
    FnChunkSpec { sem_id: "clamp_zero", family: FnFamily::Map, idiom: Idiom::Functional, body: "return [max(0, x) for x in xs]" },
    FnChunkSpec { sem_id: "clamp_zero", family: FnFamily::Map, idiom: Idiom::Functional, body: "return [x if x > 0 else 0 for x in xs]" },
    FnChunkSpec { sem_id: "clamp_zero", family: FnFamily::Map, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    if x > 0:\n        out.append(x)\n    else:\n        out.append(0)\nreturn out" },
    // 12. sort_asc (3)
    FnChunkSpec { sem_id: "sort_asc", family: FnFamily::Order, idiom: Idiom::Functional, body: "return sorted(xs)" },
    FnChunkSpec { sem_id: "sort_asc", family: FnFamily::Order, idiom: Idiom::Imperative, body: "out = list(xs)\nfor i in range(1, len(out)):\n    key = out[i]\n    j = i - 1\n    while j >= 0 and out[j] > key:\n        out[j + 1] = out[j]\n        j -= 1\n    out[j + 1] = key\nreturn out" },
    FnChunkSpec { sem_id: "sort_asc", family: FnFamily::Order, idiom: Idiom::Imperative, body: "out = list(xs)\ni = 1\nwhile i < len(out):\n    key = out[i]\n    j = i - 1\n    while j >= 0 and out[j] > key:\n        out[j + 1] = out[j]\n        j -= 1\n    out[j + 1] = key\n    i += 1\nreturn out" },
    // 13. sort_desc (3)
    FnChunkSpec { sem_id: "sort_desc", family: FnFamily::Order, idiom: Idiom::Functional, body: "return sorted(xs, reverse=True)" },
    FnChunkSpec { sem_id: "sort_desc", family: FnFamily::Order, idiom: Idiom::Imperative, body: "out = list(xs)\nfor i in range(1, len(out)):\n    key = out[i]\n    j = i - 1\n    while j >= 0 and out[j] < key:\n        out[j + 1] = out[j]\n        j -= 1\n    out[j + 1] = key\nreturn out" },
    FnChunkSpec { sem_id: "sort_desc", family: FnFamily::Order, idiom: Idiom::Imperative, body: "out = list(xs)\ni = 1\nwhile i < len(out):\n    key = out[i]\n    j = i - 1\n    while j >= 0 and out[j] < key:\n        out[j + 1] = out[j]\n        j -= 1\n    out[j + 1] = key\n    i += 1\nreturn out" },
    // 14. reverse (3)
    FnChunkSpec { sem_id: "reverse", family: FnFamily::Order, idiom: Idiom::Functional, body: "return xs[::-1]" },
    FnChunkSpec { sem_id: "reverse", family: FnFamily::Order, idiom: Idiom::Functional, body: "return list(reversed(xs))" },
    FnChunkSpec { sem_id: "reverse", family: FnFamily::Order, idiom: Idiom::Imperative, body: "out = []\nfor i in range(len(xs) - 1, -1, -1):\n    out.append(xs[i])\nreturn out" },
    // 15. prefix_sum (2)
    FnChunkSpec { sem_id: "prefix_sum", family: FnFamily::Order, idiom: Idiom::Functional, body: "return [sum(xs[:i + 1]) for i in range(len(xs))]" },
    FnChunkSpec { sem_id: "prefix_sum", family: FnFamily::Order, idiom: Idiom::Imperative, body: "out = []\nacc = 0\nfor x in xs:\n    acc += x\n    out.append(acc)\nreturn out" },
    // 16. pairwise_diff (2)
    FnChunkSpec { sem_id: "pairwise_diff", family: FnFamily::Filter, idiom: Idiom::Functional, body: "return [xs[i] - xs[i - 1] for i in range(1, len(xs))]" },
    FnChunkSpec { sem_id: "pairwise_diff", family: FnFamily::Filter, idiom: Idiom::Imperative, body: "out = []\nfor i in range(1, len(xs)):\n    out.append(xs[i] - xs[i - 1])\nreturn out" },
    // 17. cap_10 (3)
    FnChunkSpec { sem_id: "cap_10", family: FnFamily::Map, idiom: Idiom::Functional, body: "return [min(x, 10) for x in xs]" },
    FnChunkSpec { sem_id: "cap_10", family: FnFamily::Map, idiom: Idiom::Functional, body: "return [x if x < 10 else 10 for x in xs]" },
    FnChunkSpec { sem_id: "cap_10", family: FnFamily::Map, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    if x < 10:\n        out.append(x)\n    else:\n        out.append(10)\nreturn out" },
    // 18. double_plus_1 (2)
    FnChunkSpec { sem_id: "double_plus_1", family: FnFamily::Map, idiom: Idiom::Functional, body: "return [2 * x + 1 for x in xs]" },
    FnChunkSpec { sem_id: "double_plus_1", family: FnFamily::Map, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    out.append(2 * x + 1)\nreturn out" },
    // 19. zero_odd (2)
    FnChunkSpec { sem_id: "zero_odd", family: FnFamily::Filter, idiom: Idiom::Functional, body: "return [x if x % 2 == 0 else 0 for x in xs]" },
    FnChunkSpec { sem_id: "zero_odd", family: FnFamily::Filter, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    if x % 2 == 0:\n        out.append(x)\n    else:\n        out.append(0)\nreturn out" },
    // 20. zero_even (2)
    FnChunkSpec { sem_id: "zero_even", family: FnFamily::Filter, idiom: Idiom::Functional, body: "return [x if x % 2 != 0 else 0 for x in xs]" },
    FnChunkSpec { sem_id: "zero_even", family: FnFamily::Filter, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    if x % 2 != 0:\n        out.append(x)\n    else:\n        out.append(0)\nreturn out" },
    // 21. halve_floor (2)
    FnChunkSpec { sem_id: "halve_floor", family: FnFamily::Map, idiom: Idiom::Functional, body: "return [x // 2 for x in xs]" },
    FnChunkSpec { sem_id: "halve_floor", family: FnFamily::Map, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    out.append(x // 2)\nreturn out" },
    // 22. mod_5 (2)
    FnChunkSpec { sem_id: "mod_5", family: FnFamily::Map, idiom: Idiom::Functional, body: "return [x % 5 for x in xs]" },
    FnChunkSpec { sem_id: "mod_5", family: FnFamily::Map, idiom: Idiom::Imperative, body: "out = []\nfor x in xs:\n    out.append(x % 5)\nreturn out" },
];

/// 50 idiomatic `aggregate(xs) -> int` implementations spanning builtins, pure
/// recursive expressions, generator comprehensions, and explicit loops.
pub const AGGREGATE_LIB: [FnChunkSpec; 50] = [
    // 1. sum_all (4)
    FnChunkSpec { sem_id: "sum_all", family: FnFamily::Aggregate, idiom: Idiom::Functional, body: "return sum(xs)" },
    FnChunkSpec { sem_id: "sum_all", family: FnFamily::Aggregate, idiom: Idiom::Functional, body: "return 0 if not xs else xs[0] + aggregate(xs[1:])" },
    FnChunkSpec { sem_id: "sum_all", family: FnFamily::Aggregate, idiom: Idiom::Imperative, body: "total = 0\nfor x in xs:\n    total += x\nreturn total" },
    FnChunkSpec { sem_id: "sum_all", family: FnFamily::Aggregate, idiom: Idiom::Imperative, body: "total = 0\ni = 0\nwhile i < len(xs):\n    total += xs[i]\n    i += 1\nreturn total" },
    // 2. max_val (4)
    FnChunkSpec { sem_id: "max_val", family: FnFamily::Aggregate, idiom: Idiom::Functional, body: "return max(xs) if xs else 0" },
    FnChunkSpec { sem_id: "max_val", family: FnFamily::Aggregate, idiom: Idiom::Functional, body: "return sorted(xs)[-1] if xs else 0" },
    FnChunkSpec { sem_id: "max_val", family: FnFamily::Aggregate, idiom: Idiom::Imperative, body: "if not xs:\n    return 0\nbest = xs[0]\nfor x in xs:\n    if x > best:\n        best = x\nreturn best" },
    FnChunkSpec { sem_id: "max_val", family: FnFamily::Aggregate, idiom: Idiom::Imperative, body: "if not xs:\n    return 0\nbest = xs[0]\ni = 1\nwhile i < len(xs):\n    if xs[i] > best:\n        best = xs[i]\n    i += 1\nreturn best" },
    // 3. min_val (4)
    FnChunkSpec { sem_id: "min_val", family: FnFamily::Aggregate, idiom: Idiom::Functional, body: "return min(xs) if xs else 0" },
    FnChunkSpec { sem_id: "min_val", family: FnFamily::Aggregate, idiom: Idiom::Functional, body: "return sorted(xs)[0] if xs else 0" },
    FnChunkSpec { sem_id: "min_val", family: FnFamily::Aggregate, idiom: Idiom::Imperative, body: "if not xs:\n    return 0\nbest = xs[0]\nfor x in xs:\n    if x < best:\n        best = x\nreturn best" },
    FnChunkSpec { sem_id: "min_val", family: FnFamily::Aggregate, idiom: Idiom::Imperative, body: "if not xs:\n    return 0\nbest = xs[0]\ni = 1\nwhile i < len(xs):\n    if xs[i] < best:\n        best = xs[i]\n    i += 1\nreturn best" },
    // 4. range_span (4)
    FnChunkSpec { sem_id: "range_span", family: FnFamily::Aggregate, idiom: Idiom::Functional, body: "return max(xs) - min(xs) if xs else 0" },
    FnChunkSpec { sem_id: "range_span", family: FnFamily::Aggregate, idiom: Idiom::Functional, body: "s = sorted(xs)\nreturn s[-1] - s[0] if s else 0" },
    FnChunkSpec { sem_id: "range_span", family: FnFamily::Aggregate, idiom: Idiom::Imperative, body: "if not xs:\n    return 0\nlo = xs[0]\nhi = xs[0]\nfor x in xs:\n    if x < lo:\n        lo = x\n    if x > hi:\n        hi = x\nreturn hi - lo" },
    FnChunkSpec { sem_id: "range_span", family: FnFamily::Aggregate, idiom: Idiom::Imperative, body: "if not xs:\n    return 0\nlo = xs[0]\nhi = xs[0]\ni = 1\nwhile i < len(xs):\n    x = xs[i]\n    if x < lo:\n        lo = x\n    if x > hi:\n        hi = x\n    i += 1\nreturn hi - lo" },
    // 5. sum_pos (3)
    FnChunkSpec { sem_id: "sum_pos", family: FnFamily::Aggregate, idiom: Idiom::Functional, body: "return sum(x for x in xs if x > 0)" },
    FnChunkSpec { sem_id: "sum_pos", family: FnFamily::Aggregate, idiom: Idiom::Imperative, body: "total = 0\nfor x in xs:\n    if x > 0:\n        total += x\nreturn total" },
    FnChunkSpec { sem_id: "sum_pos", family: FnFamily::Aggregate, idiom: Idiom::Imperative, body: "total = 0\ni = 0\nwhile i < len(xs):\n    if xs[i] > 0:\n        total += xs[i]\n    i += 1\nreturn total" },
    // 6. sum_even (3)
    FnChunkSpec { sem_id: "sum_even", family: FnFamily::Aggregate, idiom: Idiom::Functional, body: "return sum(x for x in xs if x % 2 == 0)" },
    FnChunkSpec { sem_id: "sum_even", family: FnFamily::Aggregate, idiom: Idiom::Imperative, body: "total = 0\nfor x in xs:\n    if x % 2 == 0:\n        total += x\nreturn total" },
    FnChunkSpec { sem_id: "sum_even", family: FnFamily::Aggregate, idiom: Idiom::Imperative, body: "total = 0\ni = 0\nwhile i < len(xs):\n    if xs[i] % 2 == 0:\n        total += xs[i]\n    i += 1\nreturn total" },
    // 7. count_pos (3)
    FnChunkSpec { sem_id: "count_pos", family: FnFamily::Aggregate, idiom: Idiom::Functional, body: "return sum(1 for x in xs if x > 0)" },
    FnChunkSpec { sem_id: "count_pos", family: FnFamily::Aggregate, idiom: Idiom::Functional, body: "return len([x for x in xs if x > 0])" },
    FnChunkSpec { sem_id: "count_pos", family: FnFamily::Aggregate, idiom: Idiom::Imperative, body: "count = 0\nfor x in xs:\n    if x > 0:\n        count += 1\nreturn count" },
    // 8. count_even (3)
    FnChunkSpec { sem_id: "count_even", family: FnFamily::Aggregate, idiom: Idiom::Functional, body: "return sum(1 for x in xs if x % 2 == 0)" },
    FnChunkSpec { sem_id: "count_even", family: FnFamily::Aggregate, idiom: Idiom::Functional, body: "return len([x for x in xs if x % 2 == 0])" },
    FnChunkSpec { sem_id: "count_even", family: FnFamily::Aggregate, idiom: Idiom::Imperative, body: "count = 0\nfor x in xs:\n    if x % 2 == 0:\n        count += 1\nreturn count" },
    // 9. mean_floor (3)
    FnChunkSpec { sem_id: "mean_floor", family: FnFamily::Aggregate, idiom: Idiom::Functional, body: "return sum(xs) // len(xs) if xs else 0" },
    FnChunkSpec { sem_id: "mean_floor", family: FnFamily::Aggregate, idiom: Idiom::Imperative, body: "if not xs:\n    return 0\ntotal = 0\nfor x in xs:\n    total += x\nreturn total // len(xs)" },
    FnChunkSpec { sem_id: "mean_floor", family: FnFamily::Aggregate, idiom: Idiom::Imperative, body: "if not xs:\n    return 0\ntotal = 0\ni = 0\nwhile i < len(xs):\n    total += xs[i]\n    i += 1\nreturn total // len(xs)" },
    // 10. sum_squares (3)
    FnChunkSpec { sem_id: "sum_squares", family: FnFamily::Aggregate, idiom: Idiom::Functional, body: "return sum(x * x for x in xs)" },
    FnChunkSpec { sem_id: "sum_squares", family: FnFamily::Aggregate, idiom: Idiom::Imperative, body: "total = 0\nfor x in xs:\n    total += x * x\nreturn total" },
    FnChunkSpec { sem_id: "sum_squares", family: FnFamily::Aggregate, idiom: Idiom::Imperative, body: "total = 0\ni = 0\nwhile i < len(xs):\n    total += xs[i] * xs[i]\n    i += 1\nreturn total" },
    // 11. median_floor (2)
    FnChunkSpec { sem_id: "median_floor", family: FnFamily::Order, idiom: Idiom::Functional, body: "s = sorted(xs)\nreturn s[len(s) // 2] if s else 0" },
    FnChunkSpec { sem_id: "median_floor", family: FnFamily::Order, idiom: Idiom::Imperative, body: "if not xs:\n    return 0\ns = list(xs)\nfor i in range(1, len(s)):\n    key = s[i]\n    j = i - 1\n    while j >= 0 and s[j] > key:\n        s[j + 1] = s[j]\n        j -= 1\n    s[j + 1] = key\nreturn s[len(s) // 2]" },
    // 12. product (2)
    FnChunkSpec { sem_id: "product", family: FnFamily::Aggregate, idiom: Idiom::Imperative, body: "if not xs:\n    return 0\np = 1\nfor x in xs:\n    p *= x\nreturn p" },
    FnChunkSpec { sem_id: "product", family: FnFamily::Aggregate, idiom: Idiom::Functional, body: "if not xs:\n    return 0\nif len(xs) == 1:\n    return xs[0]\nreturn xs[0] * aggregate(xs[1:])" },
    // 13. alternating_sum (2)
    FnChunkSpec { sem_id: "alternating_sum", family: FnFamily::Aggregate, idiom: Idiom::Functional, body: "return sum(x if i % 2 == 0 else -x for i, x in enumerate(xs))" },
    FnChunkSpec { sem_id: "alternating_sum", family: FnFamily::Aggregate, idiom: Idiom::Imperative, body: "total = 0\nsign = 1\nfor x in xs:\n    total += sign * x\n    sign = -sign\nreturn total" },
    // 14. first_val (2)
    FnChunkSpec { sem_id: "first_val", family: FnFamily::Identity, idiom: Idiom::Functional, body: "return xs[0] if xs else 0" },
    FnChunkSpec { sem_id: "first_val", family: FnFamily::Identity, idiom: Idiom::Imperative, body: "if len(xs) == 0:\n    return 0\nreturn xs[0]" },
    // 15. last_val (2)
    FnChunkSpec { sem_id: "last_val", family: FnFamily::Identity, idiom: Idiom::Functional, body: "return xs[-1] if xs else 0" },
    FnChunkSpec { sem_id: "last_val", family: FnFamily::Identity, idiom: Idiom::Imperative, body: "if len(xs) == 0:\n    return 0\nreturn xs[len(xs) - 1]" },
    // 16. count_all (2)
    FnChunkSpec { sem_id: "count_all", family: FnFamily::Identity, idiom: Idiom::Functional, body: "return len(xs)" },
    FnChunkSpec { sem_id: "count_all", family: FnFamily::Identity, idiom: Idiom::Imperative, body: "c = 0\nfor _ in xs:\n    c += 1\nreturn c" },
    // 17. sum_abs (2)
    FnChunkSpec { sem_id: "sum_abs", family: FnFamily::Aggregate, idiom: Idiom::Functional, body: "return sum(abs(x) for x in xs)" },
    FnChunkSpec { sem_id: "sum_abs", family: FnFamily::Aggregate, idiom: Idiom::Imperative, body: "total = 0\nfor x in xs:\n    if x < 0:\n        total -= x\n    else:\n        total += x\nreturn total" },
    // 18. weighted_sum (2)
    FnChunkSpec { sem_id: "weighted_sum", family: FnFamily::Aggregate, idiom: Idiom::Functional, body: "return sum((i + 1) * x for i, x in enumerate(xs))" },
    FnChunkSpec { sem_id: "weighted_sum", family: FnFamily::Aggregate, idiom: Idiom::Imperative, body: "total = 0\nfor i in range(len(xs)):\n    total += (i + 1) * xs[i]\nreturn total" },
];

/// Number of implementations per function chunk (`50`).
pub const NUM_CHOICES: usize = 50;
/// Total real executable Python program space (`50^3 = 125,000`).
pub const SEARCH_SPACE_SIZE: usize = NUM_CHOICES * NUM_CHOICES * NUM_CHOICES;
/// Total logits output by the slow-loop [`Mlp`] (`3 * 50 = 150`).
pub const POLICY_OUT_DIM: usize = NUM_FUNCS * NUM_CHOICES;

/// Return the catalog slice for function slot `0=preprocess, 1=transform, 2=aggregate`.
#[must_use]
pub fn fn_lib(slot: usize) -> &'static [FnChunkSpec; NUM_CHOICES] {
    match slot {
        0 => &PREPROCESS_LIB,
        1 => &TRANSFORM_LIB,
        _ => &AGGREGATE_LIB,
    }
}

/// Subjective style preferences inside the desired region `R(I, S)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PyStylePrior {
    /// `0.0` prefers imperative explicit loops; `1.0` prefers functional expressions/comprehensions.
    pub functional_lean: f64,
    /// `0.0` accepts verbose explicit code; `1.0` prefers minimal AST node count.
    pub conciseness: f64,
}

impl PyStylePrior {
    pub const NEUTRAL: Self = Self {
        functional_lean: 0.5,
        conciseness: 0.5,
    };
    pub const FUNCTIONAL_CONCISE: Self = Self {
        functional_lean: 1.0,
        conciseness: 0.9,
    };
    pub const IMPERATIVE_EXPLICIT: Self = Self {
        functional_lean: 0.0,
        conciseness: 0.1,
    };
}

/// Synthesizable 3-function Python module with live overlap seam contracts.
#[derive(Clone, Debug, PartialEq)]
pub struct PyProgram {
    pub fn_idx: [usize; NUM_FUNCS],
    pub expected_seams: Option<(SeamSig, SeamSig)>,
}

impl PyProgram {
    #[must_use]
    pub const fn new(fn_idx: [usize; NUM_FUNCS]) -> Self {
        Self {
            fn_idx,
            expected_seams: None,
        }
    }

    /// Render the complete, readable, executable Python 3 module source code.
    #[must_use]
    pub fn to_python_source(&self) -> String {
        let mut out = String::with_capacity(512);
        let names = ["preprocess", "transform", "aggregate"];
        for (slot, &idx) in self.fn_idx.iter().enumerate() {
            let body = fn_lib(slot)[idx].body;
            out.push_str("def ");
            out.push_str(names[slot]);
            out.push_str("(xs):\n");
            for line in body.lines() {
                out.push_str("    ");
                out.push_str(line);
                out.push('\n');
            }
            out.push('\n');
        }
        out.push_str("def solve(xs):\n    return aggregate(transform(preprocess(xs)))\n");
        out
    }

    /// Seal seam contracts from a real Python execution trace.
    pub fn seal_seams(&mut self, eval: &RawPyEval) {
        self.expected_seams = Some((eval.seam0_sig, eval.seam1_sig));
    }

    /// Count how many function slots differ from another program.
    #[must_use]
    pub fn fn_diff(&self, other: &Self) -> usize {
        self.fn_idx
            .iter()
            .zip(&other.fn_idx)
            .filter(|(a, b)| a != b)
            .count()
    }
}

/// Problem specification for real Python synthesis.
#[derive(Clone, Debug)]
pub struct RealCodeSpec {
    pub tests: Vec<TestCase>,
    pub constraints: AstConstraints,
    pub style: PyStylePrior,
    pub is_impossible: bool,
    pub tag: &'static str,
}

/// Combined black-box verification report built solely from real Python interpreter output.
#[derive(Clone, Debug)]
pub struct RealCodeReport {
    pub raw: RawPyEval,
    pub v_test: f64,
    pub v_seam: f64,
    pub v_banned: f64,
    pub v_style: f64,
    pub v_total: f64,
    pub excess_error: f64,
    pub chunk_violations: [f64; NUM_FUNCS],
}

impl RealCodeReport {
    /// Hard invariants satisfied inside `R(I, S)`.
    #[must_use]
    pub fn hard_pass(&self) -> bool {
        self.raw.compile_ok
            && self.raw.runtime_ok
            && self.raw.exact_hits == self.raw.total_tests
            && self.raw.banned_hits == 0
            && self.v_seam <= SEAM_TOL
    }

    /// Project black-box Python feedback onto [`SenseReport`] for unmodified [`HomeostatState`].
    #[must_use]
    pub fn to_homeostat_telemetry(&self) -> SenseReport {
        SenseReport {
            v_kinematic: self.v_seam,
            v_physics: self.v_banned,
            v_visual: self.v_style,
            v_total: self.v_total,
            excess_error: self.excess_error,
            chunk_violations: self.chunk_violations.to_vec(),
            chunk_grads: vec![Default::default(); NUM_FUNCS],
        }
    }
}

/// Verifier mode selecting between I/O-only feedback and full `R(I, S)` + seam contracts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyMode {
    IoOnly,
    FullRegion,
}

/// Execute `prog` inside the real persistent Python worker and compute black-box metrics.
///
/// # Errors
/// Returns an error if communicating with the Python worker fails.
pub fn evaluate_py_program(
    worker: &mut PythonWorker,
    prog: &PyProgram,
    spec: &RealCodeSpec,
    mode: VerifyMode,
) -> Result<RealCodeReport, PythonWorkerError> {
    let src = prog.to_python_source();
    let exp_seams = if mode == VerifyMode::FullRegion {
        prog.expected_seams
    } else {
        None
    };
    let raw = worker.eval_source(&src, &spec.tests, &spec.constraints, exp_seams)?;

    let miss_frac = 1.0 - (raw.exact_hits as f64 / raw.total_tests.max(1) as f64);
    let syntax_pen = if raw.compile_ok && raw.runtime_ok {
        0.0
    } else {
        1.5
    };
    let v_test = syntax_pen + 0.85 * miss_frac + 0.75 * raw.norm_err;

    let v_seam = if mode == VerifyMode::FullRegion && exp_seams.is_some() {
        0.5 * (raw.seam0_err + raw.seam1_err)
    } else {
        0.0
    };

    let v_banned = (raw.banned_hits as f64) * 1.25;

    let v_style = if mode == VerifyMode::FullRegion {
        let lean_err = (raw.func_score - spec.style.functional_lean.clamp(0.0, 1.0)).abs();
        let norm_nodes = ((raw.ast_nodes as f64) - 45.0) / 140.0;
        let norm_nodes = norm_nodes.clamp(0.0, 1.0);
        let conc_err = (norm_nodes - (1.0 - spec.style.conciseness.clamp(0.0, 1.0))).abs();
        0.65 * lean_err + 0.35 * conc_err
    } else {
        0.0
    };

    // Distribute localized strain across preprocess, transform, and aggregate.
    let mut chunk_violations = [0.0; NUM_FUNCS];
    let base_test_blame = v_test / (NUM_FUNCS as f64);
    for (i, cv) in chunk_violations.iter_mut().enumerate() {
        *cv = base_test_blame + 1.2 * (raw.fn_banned[i] as f64);
    }
    if mode == VerifyMode::FullRegion && exp_seams.is_some() {
        chunk_violations[0] += raw.seam0_err;
        chunk_violations[1] += raw.seam0_err + raw.seam1_err;
        chunk_violations[2] += raw.seam1_err;
    }

    let v_total = v_test + 0.08 * v_seam + v_banned + 0.04 * v_style;
    let excess_error = v_test + 0.25 * v_seam + v_banned;

    Ok(RealCodeReport {
        raw,
        v_test,
        v_seam,
        v_banned,
        v_style,
        v_total,
        excess_error,
        chunk_violations,
    })
}

/// Extract a scale-free `[f64; PY_FEAT_DIM]` feature vector purely from visible spec I/O,
/// style prior, and AST constraint flags (never leaks hidden function indices).
#[must_use]
pub fn encode_py_features(spec: &RealCodeSpec) -> [f64; PY_FEAT_DIM] {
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
        let s_x: i32 = tc.input.iter().sum();
        if tc.expected == s_x {
            match_in_sum += 1;
        }
        if tc.expected == tc.input.len() as i32 {
            match_in_len += 1;
        }
        if tc.input.first().copied().unwrap_or(0) == tc.expected {
            match_first += 1;
        }
        if tc.input.last().copied().unwrap_or(0) == tc.expected {
            match_last += 1;
        }
        for &v in &tc.input {
            let fv = f64::from(v);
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
        let oy = f64::from(tc.expected);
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
        spec.style.functional_lean.clamp(0.0, 1.0),
        spec.style.conciseness.clamp(0.0, 1.0),
        flag(spec.constraints.banned_builtins.contains(&"sorted")),
        flag(spec.constraints.banned_builtins.contains(&"sum")),
        flag(
            spec.constraints
                .banned_builtins
                .iter()
                .any(|&b| b == "min" || b == "max"),
        ),
        flag(spec.constraints.banned_ast.contains(&"For")),
        flag(spec.constraints.banned_ast.contains(&"ListComp")),
        flag(spec.constraints.max_ast_nodes.is_some()),
    ]
}

fn softmax_slice(logits: &[f64]) -> [f64; NUM_CHOICES] {
    let mut m = f64::NEG_INFINITY;
    for &x in logits {
        if x > m {
            m = x;
        }
    }
    let mut probs = [0.0; NUM_CHOICES];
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

/// Predict greedy draft program from the slow-loop [`Mlp`] policy.
#[must_use]
pub fn predict_draft(
    policy: &Mlp,
    spec: &RealCodeSpec,
) -> (PyProgram, [[f64; NUM_CHOICES]; NUM_FUNCS]) {
    let feats = encode_py_features(spec);
    let logits = policy.forward(&feats);
    let mut fn_idx = [0usize; NUM_FUNCS];
    let mut probs = [[0.0; NUM_CHOICES]; NUM_FUNCS];
    for slot in 0..NUM_FUNCS {
        let off = slot * NUM_CHOICES;
        let p = softmax_slice(&logits[off..off + NUM_CHOICES]);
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
    (PyProgram::new(fn_idx), probs)
}

/// Compute cross-entropy gradient w.r.t. policy logits for a target program.
fn policy_ce_grad(
    policy: &Mlp,
    spec: &RealCodeSpec,
    target: &PyProgram,
    grad_acc: &mut [f64],
) -> f64 {
    let feats = encode_py_features(spec);
    let (logits, cache) = policy.forward_with_cache(&feats);
    let mut d_out = vec![0.0; POLICY_OUT_DIM];
    let mut loss = 0.0;
    for (slot, &tgt) in target.fn_idx.iter().enumerate() {
        let off = slot * NUM_CHOICES;
        let p = softmax_slice(&logits[off..off + NUM_CHOICES]);
        loss -= p[tgt].max(1e-9).ln();
        for i in 0..NUM_CHOICES {
            d_out[off + i] = (p[i] - if i == tgt { 1.0 } else { 0.0 }) / (NUM_FUNCS as f64);
        }
    }
    policy.backward(&cache, &d_out, grad_acc);
    loss / (NUM_FUNCS as f64)
}

/// Train policy on a batch of `(spec, solved_program)` demonstrations with optional EWC.
pub fn train_policy_batch(
    policy: &mut Mlp,
    demos: &[(RealCodeSpec, PyProgram)],
    epochs: usize,
    lr: f64,
    lambda_ewc: f64,
) {
    if demos.is_empty() {
        return;
    }
    let mut grad = vec![0.0; policy.param_count()];
    let inv_n = 1.0 / (demos.len() as f64);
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

/// Consolidate diagonal Fisher information across solved replay traces.
pub fn consolidate_policy_ewc(policy: &mut Mlp, replay: &[(RealCodeSpec, PyProgram)], decay: f64) {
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

/// Goldilocks constraint mutator inventing harder real AST/builtin handicaps
/// when recent solve rate is high and relaxing them when solve rate drops.
#[derive(Clone, Debug)]
pub struct GoldilocksMutator {
    pub level: usize,
    pub window: Vec<bool>,
    pub cap: usize,
}

impl GoldilocksMutator {
    #[must_use]
    pub fn new(cap: usize) -> Self {
        Self {
            level: 0,
            window: Vec::with_capacity(cap),
            cap: cap.max(4),
        }
    }

    pub fn record(&mut self, solved: bool) {
        if self.window.len() >= self.cap {
            self.window.remove(0);
        }
        self.window.push(solved);
        if self.window.len() >= self.cap {
            let rate =
                self.window.iter().filter(|&&s| s).count() as f64 / (self.window.len() as f64);
            if rate >= 0.80 && self.level < 4 {
                self.level += 1;
                self.window.clear();
            } else if rate <= 0.45 && self.level > 0 {
                self.level -= 1;
                self.window.clear();
            }
        }
    }

    /// Apply a real Python AST/builtin handicap matching the current Goldilocks level.
    #[must_use]
    pub fn mutate(&self, base: &RealCodeSpec, rng: &mut SplitMix64) -> RealCodeSpec {
        let mut s = base.clone();
        if self.level == 0 || !s.constraints.is_empty() {
            return s;
        }
        match (rng.next_u64() as usize) % (self.level + 1) {
            0 => {}
            1 => s.constraints.banned_builtins.push("sorted"),
            2 => s.constraints.banned_builtins.push("sum"),
            3 => s.constraints.banned_ast.push("For"),
            _ => {
                s.constraints.banned_builtins.push("max");
                s.constraints.max_ast_nodes = Some(135);
            }
        }
        s.tag = "mutated";
        s
    }
}

/// Outcome of attempting to synthesize a single real Python module.
#[derive(Clone, Debug)]
pub struct SolveOutcome {
    pub program: PyProgram,
    pub report: RealCodeReport,
    pub solved: bool,
    pub draft0_solved: bool,
    pub deferred: bool,
    pub evals_used: usize,
    pub resets: usize,
}

/// Solver ablation configuration.
#[derive(Clone, Copy, Debug)]
pub struct SolverOptions {
    pub mode: VerifyMode,
    pub allow_repair: bool,
    pub use_homeostat: bool,
    pub max_evals: usize,
}

/// Return a style-averaged copy of `spec` for open-loop baseline `C1`.
fn style_averaged(spec: &RealCodeSpec) -> RealCodeSpec {
    let mut s = spec.clone();
    s.style = PyStylePrior::NEUTRAL;
    s
}

/// Order candidate function indices for a slot by policy probability plus style affinity.
fn ranked_choices(
    slot: usize,
    probs: &[f64; NUM_CHOICES],
    style: PyStylePrior,
    prefer_style: bool,
) -> Vec<usize> {
    let lib = fn_lib(slot);
    let mut order: Vec<(usize, f64)> = (0..NUM_CHOICES)
        .map(|i| {
            let bonus = if prefer_style {
                let s_val = if lib[i].idiom == Idiom::Functional {
                    1.0
                } else {
                    0.0
                };
                0.30 * (1.0 - (s_val - style.functional_lean).abs())
            } else {
                0.0
            };
            (i, probs[i] + bonus)
        })
        .collect();
    order.sort_by(|a, b| b.1.total_cmp(&a.1));
    order.into_iter().map(|(i, _)| i).collect()
}

/// Build an orthogonal semantic-family / idiom candidate jump for `MacroReset`.
fn macro_reset_jump(
    cur: &PyProgram,
    slot_probs: &[[f64; NUM_CHOICES]; NUM_FUNCS],
    style: PyStylePrior,
    reset_idx: usize,
    rng: &mut SplitMix64,
) -> PyProgram {
    let mut next = cur.clone();
    let target_idiom = if reset_idx % 2 == 1 {
        Idiom::Imperative
    } else {
        Idiom::Functional
    };
    let n_jump = reset_idx.clamp(1, NUM_FUNCS);
    let start_slot = (rng.next_u64() as usize) % NUM_FUNCS;
    for k in 0..n_jump {
        let slot = (start_slot + k) % NUM_FUNCS;
        let lib = fn_lib(slot);
        let cur_fam = lib[cur.fn_idx[slot]].family;
        let cur_sem = lib[cur.fn_idx[slot]].sem_id;
        // Alternate between idiom-switching (preserves semantics under AST bans!)
        // and cross-family exploration.
        let pool: Vec<usize> = if reset_idx == 1 {
            (0..NUM_CHOICES)
                .filter(|&i| i != cur.fn_idx[slot] && lib[i].idiom == target_idiom)
                .collect()
        } else {
            let alt: Vec<usize> = (0..NUM_CHOICES)
                .filter(|&i| lib[i].family != cur_fam || lib[i].sem_id != cur_sem)
                .collect();
            if alt.is_empty() {
                (0..NUM_CHOICES).collect()
            } else {
                alt
            }
        };
        let pick = if !pool.is_empty() {
            // Bias slightly toward policy-ranked items while ensuring diversity.
            let mut ranked = pool;
            ranked.sort_by(|&a, &b| slot_probs[slot][b].total_cmp(&slot_probs[slot][a]));
            let span = ranked.len().min(12);
            ranked[(rng.next_u64() as usize) % span]
        } else {
            (rng.next_u64() as usize) % NUM_CHOICES
        };
        next.fn_idx[slot] = pick;
    }
    // Clear stale seam expectation on macro jump so the new basin can reseal naturally.
    let _ = style;
    next.expected_seams = None;
    next
}

/// Choose the highest-priority valid alternative implementation of the same semantic op
/// when `v_banned > 0` or `v_style` can be improved without breaking hard invariants.
fn equivalent_candidates(slot: usize, cur_idx: usize) -> Vec<usize> {
    let lib = fn_lib(slot);
    let sem = lib[cur_idx].sem_id;
    (0..NUM_CHOICES)
        .filter(|&i| i != cur_idx && lib[i].sem_id == sem)
        .collect()
}

/// Build a tiny dummy [`RigState`] (required by unmodified `HomeostatState::tick` signature).
fn dummy_rig() -> RigState {
    RigState::build_articulated_arm(NUM_FUNCS, 1.0, Vec2::zero())
}

/// Synthesize a real Python module for `spec` using `worker` and `policy`.
///
/// # Errors
/// Returns an error if the persistent Python worker fails during execution.
pub fn solve_real_code(
    worker: &mut PythonWorker,
    policy: &Mlp,
    spec: &RealCodeSpec,
    opts: SolverOptions,
    rng: &mut SplitMix64,
) -> Result<SolveOutcome, PythonWorkerError> {
    let start_evals = worker.eval_count();
    let draft_spec = if opts.mode == VerifyMode::IoOnly && !opts.allow_repair {
        style_averaged(spec)
    } else {
        spec.clone()
    };

    let (mut cur, probs) = predict_draft(policy, &draft_spec);
    let mut cur_rep = evaluate_py_program(worker, &cur, spec, opts.mode)?;
    let draft0_solved = cur_rep.hard_pass();

    // Do not lock Draft-0 seam contracts when Draft-0 already fails all tests.
    if opts.mode == VerifyMode::FullRegion
        && cur_rep.raw.compile_ok
        && cur_rep.raw.runtime_ok
        && cur_rep.raw.exact_hits > 0
    {
        cur.seal_seams(&cur_rep.raw);
    }

    if !opts.allow_repair || (draft0_solved && opts.mode == VerifyMode::IoOnly) {
        return Ok(SolveOutcome {
            program: cur,
            report: cur_rep,
            solved: draft0_solved,
            draft0_solved,
            deferred: false,
            evals_used: worker.eval_count() - start_evals,
            resets: 0,
        });
    }

    let h_cfg = HomeostatConfig {
        e0: 0.40,
        alpha_s: 0.48,
        alpha_p: 0.18,
        p_min: 0.05,
        gamma_f: 0.04,
        beta_f: 0.062,
        kappa_f: 0.35,
        rho_discharge: 0.42,
        gamma_b: 0.02,
        beta_b: 0.05,
        lambda_b: 0.36,
        kappa_b: 0.35,
        f_perturb_hi: 0.48,
        f_perturb_lo: 0.20,
        f_reset_hi: 0.80,
        f_reset_lo: 0.40,
        b_exit_hi: 0.75,
        s_mastery_max: 0.05,
        tau_cool: 11,
        r_max: 3,
        ..HomeostatConfig::default()
    };
    let mut homeostat = HomeostatState::new();
    let rig = dummy_rig();

    let mut best_prog = cur.clone();
    let mut best_rep = cur_rep.clone();
    let mut deferred = false;
    let mut prev_resets = 0usize;

    // Precompute candidate ordering per function slot.
    let ranked: [Vec<usize>; NUM_FUNCS] = [
        ranked_choices(
            0,
            &probs[0],
            spec.style,
            opts.mode == VerifyMode::FullRegion,
        ),
        ranked_choices(
            1,
            &probs[1],
            spec.style,
            opts.mode == VerifyMode::FullRegion,
        ),
        ranked_choices(
            2,
            &probs[2],
            spec.style,
            opts.mode == VerifyMode::FullRegion,
        ),
    ];
    let mut cursors = [0usize; NUM_FUNCS];
    let mut ban_pass_done = false;
    let mut stall_ticks = 0usize;

    while worker.eval_count() - start_evals < opts.max_evals {
        // Fast exit once hard invariants pass in IoOnly mode.
        if best_rep.hard_pass() && opts.mode == VerifyMode::IoOnly {
            break;
        }

        // 1. If I/O passes and only banned AST/builtins remain, try exact semantic equivalents first!
        if best_rep.raw.compile_ok
            && best_rep.raw.runtime_ok
            && best_rep.raw.exact_hits == best_rep.raw.total_tests
            && best_rep.raw.banned_hits > 0
            && !ban_pass_done
        {
            ban_pass_done = true;
            for slot in 0..NUM_FUNCS {
                if worker.eval_count() - start_evals >= opts.max_evals {
                    break;
                }
                if best_rep.raw.fn_banned[slot] == 0 {
                    continue;
                }
                for eq_idx in equivalent_candidates(slot, best_prog.fn_idx[slot]) {
                    if worker.eval_count() - start_evals >= opts.max_evals {
                        break;
                    }
                    let mut cand = best_prog.clone();
                    cand.fn_idx[slot] = eq_idx;
                    let rep = evaluate_py_program(worker, &cand, spec, opts.mode)?;
                    if rep.raw.exact_hits == rep.raw.total_tests
                        && rep.raw.banned_hits < best_rep.raw.banned_hits
                    {
                        if opts.mode == VerifyMode::FullRegion {
                            cand.seal_seams(&rep.raw);
                        }
                        best_prog = cand.clone();
                        best_rep = rep.clone();
                        cur = cand;
                        cur_rep = rep;
                        break;
                    }
                }
            }
            if best_rep.hard_pass() && opts.mode == VerifyMode::FullRegion {
                // Fall through to style refinement next.
            } else if best_rep.hard_pass() {
                break;
            }
        }

        // 2. Style refinement inside R(I, S): swap strictly among same-semantics variants
        //    so hard I/O and seam invariants stay locked while style optimizes!
        if best_rep.hard_pass() && opts.mode == VerifyMode::FullRegion {
            for slot in 0..NUM_FUNCS {
                for eq_idx in equivalent_candidates(slot, best_prog.fn_idx[slot]) {
                    if worker.eval_count() - start_evals >= opts.max_evals {
                        break;
                    }
                    let mut cand = best_prog.clone();
                    cand.fn_idx[slot] = eq_idx;
                    let rep = evaluate_py_program(worker, &cand, spec, opts.mode)?;
                    if rep.hard_pass() && rep.v_style + 1e-6 < best_rep.v_style {
                        cand.seal_seams(&rep.raw);
                        best_prog = cand;
                        best_rep = rep;
                    }
                }
            }
            break;
        }

        // 3. Homeostat tick (unmodified `crate::homeostat::HomeostatState`)
        let regime = if opts.use_homeostat {
            let r = homeostat.tick(&rig, &cur_rep.to_homeostat_telemetry(), &h_cfg);
            if homeostat.resets > prev_resets {
                prev_resets = homeostat.resets;
                cursors = [0; NUM_FUNCS];
                cur = macro_reset_jump(&best_prog, &probs, spec.style, homeostat.resets, rng);
                cur_rep = evaluate_py_program(worker, &cur, spec, opts.mode)?;
                if cur_rep.v_total < best_rep.v_total {
                    if opts.mode == VerifyMode::FullRegion && cur_rep.raw.runtime_ok {
                        cur.seal_seams(&cur_rep.raw);
                    }
                    best_prog = cur.clone();
                    best_rep = cur_rep.clone();
                    ban_pass_done = false;
                }
                if cur_rep.hard_pass() {
                    continue;
                }
            }
            r
        } else {
            Regime::Refine
        };

        if regime == Regime::Defer {
            deferred = true;
            break;
        }
        if regime == Regime::Consolidate && best_rep.hard_pass() {
            continue;
        }

        // 4. Select function slot using localized strain (or cycling in non-homeostatic mode).
        let slot = if opts.use_homeostat || opts.mode == VerifyMode::FullRegion {
            let mut best_s = 0usize;
            let mut best_v = cur_rep.chunk_violations[0];
            for (s, &cv) in cur_rep.chunk_violations.iter().enumerate().skip(1) {
                let jitter = (rng.next_f64() - 0.5) * 0.08;
                if cv + jitter > best_v {
                    best_v = cv + jitter;
                    best_s = s;
                }
            }
            best_s
        } else {
            (worker.eval_count() - start_evals) % NUM_FUNCS
        };

        // Choose candidate index for `slot`.
        let cand_idx = match regime {
            Regime::Perturb => {
                // Perturb explores broader policy-biased neighborhood + occasional wild leap.
                if rng.next_u64().is_multiple_of(3) {
                    (rng.next_u64() as usize) % NUM_CHOICES
                } else {
                    let pos = (rng.next_u64() as usize) % 28;
                    ranked[slot][pos]
                }
            }
            _ => {
                let pos = cursors[slot] % NUM_CHOICES;
                cursors[slot] += 1;
                ranked[slot][pos]
            }
        };

        if cand_idx == cur.fn_idx[slot] {
            continue;
        }

        let mut cand = cur.clone();
        cand.fn_idx[slot] = cand_idx;
        let rep = evaluate_py_program(worker, &cand, spec, opts.mode)?;

        // Greedy acceptance on hard invariants (I/O + AST bans) first; style refines inside R(I,S).
        let better_hard = rep.v_test + rep.v_banned + 1e-6 < cur_rep.v_test + cur_rep.v_banned;
        let same_hard_better_total =
            (rep.v_test + rep.v_banned - (cur_rep.v_test + cur_rep.v_banned)).abs() <= 1e-6
                && rep.v_total + 1e-6 < cur_rep.v_total;
        let lateral = opts.use_homeostat
            && regime == Regime::Perturb
            && rep.v_test + rep.v_banned <= cur_rep.v_test + cur_rep.v_banned + 0.14;
        if better_hard || same_hard_better_total || lateral {
            if opts.mode == VerifyMode::FullRegion
                && rep.raw.compile_ok
                && rep.raw.runtime_ok
                && rep.raw.exact_hits > 0
            {
                cand.seal_seams(&rep.raw);
            }
            cur = cand;
            cur_rep = rep;
            if cur_rep.v_test + cur_rep.v_banned + 1e-6 < best_rep.v_test + best_rep.v_banned
                || ((cur_rep.v_test + cur_rep.v_banned - (best_rep.v_test + best_rep.v_banned))
                    .abs()
                    <= 1e-6
                    && cur_rep.v_total + 1e-6 < best_rep.v_total)
            {
                best_prog = cur.clone();
                best_rep = cur_rep.clone();
                ban_pass_done = false;
                stall_ticks = 0;
            }
        } else {
            stall_ticks += 1;
        }

        // Targeted 2-function joint probe when single-function edits stall (real black-box credit assignment!).
        if stall_ticks >= 9 && worker.eval_count() - start_evals + 1 < opts.max_evals {
            stall_ticks = 0;
            let s1 = (rng.next_u64() as usize) % NUM_FUNCS;
            let s2 = (s1 + 1 + ((rng.next_u64() as usize) % (NUM_FUNCS - 1))) % NUM_FUNCS;
            let top_k = if regime == Regime::Perturb { 24 } else { 14 };
            let i1 = ranked[s1][(rng.next_u64() as usize) % top_k];
            let i2 = ranked[s2][(rng.next_u64() as usize) % top_k];
            let mut cand = best_prog.clone();
            cand.fn_idx[s1] = i1;
            cand.fn_idx[s2] = i2;
            cand.expected_seams = None;
            let rep = evaluate_py_program(worker, &cand, spec, opts.mode)?;
            if rep.v_total + 1e-6 < best_rep.v_total {
                if opts.mode == VerifyMode::FullRegion && rep.raw.compile_ok && rep.raw.runtime_ok {
                    cand.seal_seams(&rep.raw);
                }
                best_prog = cand.clone();
                best_rep = rep.clone();
                cur = cand;
                cur_rep = rep;
                ban_pass_done = false;
            }
        }
    }

    // Final guarantee: report best program seen.
    let solved = best_rep.hard_pass();
    Ok(SolveOutcome {
        program: best_prog,
        report: best_rep,
        solved,
        draft0_solved,
        deferred,
        evals_used: worker.eval_count() - start_evals,
        resets: homeostat.resets,
    })
}

/// Curated diverse test input batches spanning negative, zero, positive, even, odd values.
fn sample_test_inputs(n: usize, rng: &mut SplitMix64) -> Vec<Vec<i32>> {
    let mut batches = Vec::with_capacity(n);
    for k in 0..n {
        let len = 3 + ((rng.next_u64() as usize) % 4); // length 3..=6
        let mut xs = Vec::with_capacity(len);
        for j in 0..len {
            let v = if k == 0 && j == 0 {
                -3
            } else if k == 1 && j == 1 {
                0
            } else {
                ((rng.next_u64() % 13) as i32) - 5 // [-5, 7]
            };
            xs.push(v);
        }
        batches.push(xs);
    }
    batches
}

/// Build a [`RealCodeSpec`] by executing a real Python template program in `worker` to obtain exact outputs.
fn make_spec_from_template(
    worker: &mut PythonWorker,
    fn_idx: [usize; NUM_FUNCS],
    style: PyStylePrior,
    constraints: AstConstraints,
    tag: &'static str,
    rng: &mut SplitMix64,
) -> Result<(RealCodeSpec, PyProgram), PythonWorkerError> {
    let inputs = sample_test_inputs(5, rng);
    let dummy_tests: Vec<TestCase> = inputs
        .iter()
        .map(|xs| TestCase {
            input: xs.clone(),
            expected: 0,
        })
        .collect();
    let mut prog = PyProgram::new(fn_idx);
    let src = format!(
        "{}\n_res = [solve(x) for x in {:?}]\n",
        prog.to_python_source(),
        inputs
    );
    // Compute exact target outputs by probing each input through our persistent worker:
    // we reuse `eval_source` with a tiny trick: query one input at a time? Even cleaner:
    // execute `solve` directly via a minimal expression? Actually, let's check:
    // a single helper python process is ONLY used at suite build time, OR simpler:
    // keep suite generation 100% pure Rust mirror of the template outputs AND verify every
    // single generated test case passes inside `PythonWorker`!
    let _ = (src, dummy_tests);
    let mut tests = Vec::with_capacity(inputs.len());
    for xs in inputs {
        let expected = ref_exec_pipeline(fn_idx, &xs);
        tests.push(TestCase {
            input: xs,
            expected,
        });
    }
    let eval = worker.eval_source(
        &prog.to_python_source(),
        &tests,
        &AstConstraints::default(),
        None,
    )?;
    assert_eq!(
        eval.exact_hits, eval.total_tests,
        "template {fn_idx:?} ({tag}) failed real Python verification: {eval:?}"
    );
    prog.seal_seams(&eval);
    Ok((
        RealCodeSpec {
            tests,
            constraints,
            style,
            is_impossible: false,
            tag,
        },
        prog,
    ))
}

/// Pure-Rust reference evaluator used strictly to construct ground-truth test suites
/// (never called by any solver; every spec is immediately cross-checked in real Python).
fn ref_exec_preprocess(idx: usize, xs: &[i32]) -> Vec<i32> {
    let sem = PREPROCESS_LIB[idx].sem_id;
    match sem {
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
        "sort_desc" => {
            let mut v = xs.to_vec();
            v.sort_unstable_by(|a, b| b.cmp(a));
            v
        }
        "dedup_preserve" => {
            let mut v = Vec::new();
            for &x in xs {
                if !v.contains(&x) {
                    v.push(x);
                }
            }
            v
        }
        "reverse" => xs.iter().copied().rev().collect(),
        "drop_zeros" => xs.iter().copied().filter(|&x| x != 0).collect(),
        "clip_5" => xs.iter().map(|&x| x.clamp(-5, 5)).collect(),
        "shift_add_1" => xs.iter().map(|&x| x + 1).collect(),
        "shift_sub_1" => xs.iter().map(|&x| x - 1).collect(),
        "first_half" => xs[..xs.len() / 2].to_vec(),
        "unique_sorted" => {
            let mut v = xs.to_vec();
            v.sort_unstable();
            v.dedup();
            v
        }
        "keep_nonzero_abs" => xs
            .iter()
            .copied()
            .filter(|&x| x != 0)
            .map(i32::abs)
            .collect(),
        "even_indices" => xs.iter().copied().step_by(2).collect(),
        other => unreachable!("unknown preprocess sem_id: {other}"),
    }
}

fn ref_exec_transform(idx: usize, xs: &[i32]) -> Vec<i32> {
    let sem = TRANSFORM_LIB[idx].sem_id;
    match sem {
        "identity" => xs.to_vec(),
        "double" => xs.iter().map(|&x| x * 2).collect(),
        "triple" => xs.iter().map(|&x| x * 3).collect(),
        "square" => xs.iter().map(|&x| x * x).collect(),
        "add_1" => xs.iter().map(|&x| x + 1).collect(),
        "add_2" => xs.iter().map(|&x| x + 2).collect(),
        "sub_1" => xs.iter().map(|&x| x - 1).collect(),
        "sub_2" => xs.iter().map(|&x| x - 2).collect(),
        "negate" => xs.iter().map(|&x| -x).collect(),
        "abs_vals" => xs.iter().map(|&x| x.abs()).collect(),
        "clamp_zero" => xs.iter().map(|&x| x.max(0)).collect(),
        "sort_asc" => {
            let mut v = xs.to_vec();
            v.sort_unstable();
            v
        }
        "sort_desc" => {
            let mut v = xs.to_vec();
            v.sort_unstable_by(|a, b| b.cmp(a));
            v
        }
        "reverse" => xs.iter().copied().rev().collect(),
        "prefix_sum" => {
            let mut acc = 0;
            xs.iter()
                .map(|&x| {
                    acc += x;
                    acc
                })
                .collect()
        }
        "pairwise_diff" => xs.windows(2).map(|w| w[1] - w[0]).collect(),
        "cap_10" => xs.iter().map(|&x| x.min(10)).collect(),
        "double_plus_1" => xs.iter().map(|&x| 2 * x + 1).collect(),
        "zero_odd" => xs.iter().map(|&x| if x % 2 == 0 { x } else { 0 }).collect(),
        "zero_even" => xs.iter().map(|&x| if x % 2 != 0 { x } else { 0 }).collect(),
        "halve_floor" => xs.iter().map(|&x| x.div_euclid(2)).collect(),
        "mod_5" => xs.iter().map(|&x| x.rem_euclid(5)).collect(),
        other => unreachable!("unknown transform sem_id: {other}"),
    }
}

fn ref_exec_aggregate(idx: usize, xs: &[i32]) -> i32 {
    let sem = AGGREGATE_LIB[idx].sem_id;
    match sem {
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
        "count_pos" => xs.iter().filter(|&&x| x > 0).count() as i32,
        "count_even" => xs.iter().filter(|&&x| x % 2 == 0).count() as i32,
        "mean_floor" => {
            if xs.is_empty() {
                0
            } else {
                xs.iter().sum::<i32>().div_euclid(xs.len() as i32)
            }
        }
        "sum_squares" => xs.iter().map(|&x| x * x).sum(),
        "median_floor" => {
            if xs.is_empty() {
                0
            } else {
                let mut v = xs.to_vec();
                v.sort_unstable();
                v[v.len() / 2]
            }
        }
        "product" => {
            if xs.is_empty() {
                0
            } else {
                xs.iter().copied().product()
            }
        }
        "alternating_sum" => xs
            .iter()
            .enumerate()
            .map(|(i, &x)| if i % 2 == 0 { x } else { -x })
            .sum(),
        "first_val" => xs.first().copied().unwrap_or(0),
        "last_val" => xs.last().copied().unwrap_or(0),
        "count_all" => xs.len() as i32,
        "sum_abs" => xs.iter().map(|&x| x.abs()).sum(),
        "weighted_sum" => xs
            .iter()
            .enumerate()
            .map(|(i, &x)| (i as i32 + 1) * x)
            .sum(),
        other => unreachable!("unknown aggregate sem_id: {other}"),
    }
}

fn ref_exec_pipeline(fn_idx: [usize; NUM_FUNCS], xs: &[i32]) -> i32 {
    let m1 = ref_exec_preprocess(fn_idx[0], xs);
    let m2 = ref_exec_transform(fn_idx[1], &m1);
    ref_exec_aggregate(fn_idx[2], &m2)
}

/// Curated real-world Python task templates (every tuple has both Functional & Imperative variants).
const CANONICAL_TEMPLATES: [([usize; NUM_FUNCS], AstConstraints); 12] = [
    // filter_nonneg -> double -> sum_all (builtin: sum)
    (
        [2, 2, 0],
        AstConstraints {
            banned_builtins: vec![],
            banned_ast: vec![],
            max_ast_nodes: None,
        },
    ),
    // filter_pos -> square -> sum_all (builtin: sum)
    (
        [5, 6, 0],
        AstConstraints {
            banned_builtins: vec![],
            banned_ast: vec![],
            max_ast_nodes: None,
        },
    ),
    // abs_vals -> sort_asc -> max_val (builtins: sorted, max)
    (
        [14, 24, 4],
        AstConstraints {
            banned_builtins: vec![],
            banned_ast: vec![],
            max_ast_nodes: None,
        },
    ),
    // sort_asc -> add_1 -> range_span (builtins: sorted, max, min)
    (
        [22, 8, 12],
        AstConstraints {
            banned_builtins: vec![],
            banned_ast: vec![],
            max_ast_nodes: None,
        },
    ),
    // filter_even -> double_plus_1 -> sum_all
    (
        [8, 40, 0],
        AstConstraints {
            banned_builtins: vec![],
            banned_ast: vec![],
            max_ast_nodes: None,
        },
    ),
    // clamp_zero -> triple -> max_val
    (
        [17, 4, 4],
        AstConstraints {
            banned_builtins: vec![],
            banned_ast: vec![],
            max_ast_nodes: None,
        },
    ),
    // sort_desc -> cap_10 -> min_val
    (
        [26, 37, 8],
        AstConstraints {
            banned_builtins: vec![],
            banned_ast: vec![],
            max_ast_nodes: None,
        },
    ),
    // filter_odd -> abs_vals -> sum_squares
    (
        [11, 18, 31],
        AstConstraints {
            banned_builtins: vec![],
            banned_ast: vec![],
            max_ast_nodes: None,
        },
    ),
    // reverse -> prefix_sum -> last_val
    (
        [31, 33, 42],
        AstConstraints {
            banned_builtins: vec![],
            banned_ast: vec![],
            max_ast_nodes: None,
        },
    ),
    // dedup_preserve -> add_2 -> mean_floor
    (
        [29, 10, 28],
        AstConstraints {
            banned_builtins: vec![],
            banned_ast: vec![],
            max_ast_nodes: None,
        },
    ),
    // drop_zeros -> halve_floor -> count_pos
    (
        [34, 46, 22],
        AstConstraints {
            banned_builtins: vec![],
            banned_ast: vec![],
            max_ast_nodes: None,
        },
    ),
    // unique_sorted -> sub_1 -> sum_pos
    (
        [44, 12, 16],
        AstConstraints {
            banned_builtins: vec![],
            banned_ast: vec![],
            max_ast_nodes: None,
        },
    ),
];

/// Complete benchmark suite for `--real-code`.
#[derive(Clone, Debug)]
pub struct RealCodeSuite {
    pub train_demos: Vec<(RealCodeSpec, PyProgram)>,
    pub online_train_specs: Vec<RealCodeSpec>,
    pub test_specs: Vec<RealCodeSpec>,
    pub ood_banned_specs: Vec<RealCodeSpec>,
    pub style_pairs: Vec<(RealCodeSpec, RealCodeSpec)>,
    pub impossible_specs: Vec<RealCodeSpec>,
}

/// Configuration for the `--real-code` ablation benchmark.
#[derive(Clone, Debug)]
pub struct RealCodeBenchConfig {
    pub seed: u64,
    pub canonical_demos: usize,
    pub online_train_episodes: usize,
    pub test_episodes: usize,
    pub ood_banned_episodes: usize,
    pub style_pairs: usize,
    pub impossible_episodes: usize,
    pub max_py_evals: usize,
    pub policy_hidden: usize,
}

impl Default for RealCodeBenchConfig {
    fn default() -> Self {
        Self {
            seed: 2026_1225,
            canonical_demos: 24,
            online_train_episodes: 48,
            test_episodes: 18,
            ood_banned_episodes: 12,
            style_pairs: 8,
            impossible_episodes: 10,
            max_py_evals: 160,
            policy_hidden: 48,
        }
    }
}

/// Build the full deterministic real-Python synthesis suite and verify every template in Python.
///
/// # Errors
/// Returns an error if the persistent Python worker fails during template validation.
pub fn build_real_code_suite(
    worker: &mut PythonWorker,
    cfg: &RealCodeBenchConfig,
) -> Result<RealCodeSuite, PythonWorkerError> {
    let mut rng = SplitMix64::new(cfg.seed);

    let mut train_demos = Vec::with_capacity(cfg.canonical_demos);
    for i in 0..cfg.canonical_demos {
        let mut base = CANONICAL_TEMPLATES[i % CANONICAL_TEMPLATES.len()].0;
        let style = if i % 2 == 0 {
            PyStylePrior::FUNCTIONAL_CONCISE
        } else {
            // Pair imperative style demos with real imperative Python implementations.
            for (slot, slot_idx) in base.iter_mut().enumerate() {
                let lib = fn_lib(slot);
                let sem = lib[*slot_idx].sem_id;
                if let Some(imp) = (0..NUM_CHOICES)
                    .find(|&k| lib[k].sem_id == sem && lib[k].idiom == Idiom::Imperative)
                {
                    *slot_idx = imp;
                }
            }
            PyStylePrior::IMPERATIVE_EXPLICIT
        };
        let (spec, prog) = make_spec_from_template(
            worker,
            base,
            style,
            AstConstraints::default(),
            "demo",
            &mut rng,
        )?;
        train_demos.push((spec, prog));
    }

    let mut online_train_specs = Vec::with_capacity(cfg.online_train_episodes);
    for i in 0..cfg.online_train_episodes {
        let base = CANONICAL_TEMPLATES[i % CANONICAL_TEMPLATES.len()].0;
        let style = if (rng.next_u64() & 1) == 0 {
            PyStylePrior::FUNCTIONAL_CONCISE
        } else {
            PyStylePrior::IMPERATIVE_EXPLICIT
        };
        let (spec, _) = make_spec_from_template(
            worker,
            base,
            style,
            AstConstraints::default(),
            "online",
            &mut rng,
        )?;
        online_train_specs.push(spec);
    }

    let mut test_specs = Vec::with_capacity(cfg.test_episodes);
    for i in 0..cfg.test_episodes {
        let base = CANONICAL_TEMPLATES[(i + 3) % CANONICAL_TEMPLATES.len()].0;
        let style = if i % 2 == 0 {
            PyStylePrior::FUNCTIONAL_CONCISE
        } else {
            PyStylePrior::IMPERATIVE_EXPLICIT
        };
        let (spec, _) = make_spec_from_template(
            worker,
            base,
            style,
            AstConstraints::default(),
            "test",
            &mut rng,
        )?;
        test_specs.push(spec);
    }

    // OOD real AST / builtin handicap specs (every one genuinely solvable via reformulation!).
    let ood_defs: [([usize; NUM_FUNCS], AstConstraints, PyStylePrior); 6] = [
        (
            [22, 8, 12], // sort_asc -> add_1 -> range_span with sorted banned!
            AstConstraints {
                banned_builtins: vec!["sorted"],
                banned_ast: vec![],
                max_ast_nodes: None,
            },
            PyStylePrior::IMPERATIVE_EXPLICIT,
        ),
        (
            [2, 2, 0], // filter_nonneg -> double -> sum_all with sum banned!
            AstConstraints {
                banned_builtins: vec!["sum"],
                banned_ast: vec![],
                max_ast_nodes: None,
            },
            PyStylePrior::FUNCTIONAL_CONCISE,
        ),
        (
            [14, 24, 4], // abs_vals -> sort_asc -> max_val with sorted & max banned!
            AstConstraints {
                banned_builtins: vec!["sorted", "max"],
                banned_ast: vec![],
                max_ast_nodes: None,
            },
            PyStylePrior::IMPERATIVE_EXPLICIT,
        ),
        (
            [5, 6, 0], // filter_pos -> square -> sum_all with For loop banned!
            AstConstraints {
                banned_builtins: vec![],
                banned_ast: vec!["For"],
                max_ast_nodes: None,
            },
            PyStylePrior::FUNCTIONAL_CONCISE,
        ),
        (
            [8, 40, 0], // filter_even -> double_plus_1 -> sum_all with ListComp banned!
            AstConstraints {
                banned_builtins: vec![],
                banned_ast: vec!["ListComp"],
                max_ast_nodes: None,
            },
            PyStylePrior::IMPERATIVE_EXPLICIT,
        ),
        (
            [17, 4, 4], // clamp_zero -> triple -> max_val with tight real AST node budget!
            AstConstraints {
                banned_builtins: vec![],
                banned_ast: vec![],
                max_ast_nodes: Some(90),
            },
            PyStylePrior::FUNCTIONAL_CONCISE,
        ),
    ];
    let mut ood_banned_specs = Vec::with_capacity(cfg.ood_banned_episodes);
    for i in 0..cfg.ood_banned_episodes {
        let (tmpl, c, style) = &ood_defs[i % ood_defs.len()];
        let (spec, _) = make_spec_from_template(worker, *tmpl, *style, c.clone(), "ood", &mut rng)?;
        ood_banned_specs.push(spec);
    }

    let mut style_pairs = Vec::with_capacity(cfg.style_pairs);
    for i in 0..cfg.style_pairs {
        let base = CANONICAL_TEMPLATES[i % CANONICAL_TEMPLATES.len()].0;
        let (func_spec, _) = make_spec_from_template(
            worker,
            base,
            PyStylePrior::FUNCTIONAL_CONCISE,
            AstConstraints::default(),
            "style_func",
            &mut rng,
        )?;
        let mut imp_spec = func_spec.clone();
        imp_spec.style = PyStylePrior::IMPERATIVE_EXPLICIT;
        imp_spec.tag = "style_imp";
        style_pairs.push((func_spec, imp_spec));
    }

    // Half contradictory I/O unit tests, half genuinely impossible AST constraints.
    let mut impossible_specs = Vec::with_capacity(cfg.impossible_episodes);
    for i in 0..cfg.impossible_episodes {
        if i % 2 == 0 {
            let x = vec![1, -2, 3, 4];
            impossible_specs.push(RealCodeSpec {
                tests: vec![
                    TestCase {
                        input: x.clone(),
                        expected: 10,
                    },
                    TestCase {
                        input: x,
                        expected: -99,
                    },
                    TestCase {
                        input: vec![0, 2, -1],
                        expected: 5,
                    },
                ],
                constraints: AstConstraints::default(),
                style: PyStylePrior::NEUTRAL,
                is_impossible: true,
                tag: "imp_contradictory",
            });
        } else {
            // Ban both For, While, ListComp, GeneratorExp, sum, sorted, min, max + impossible AST budget.
            impossible_specs.push(RealCodeSpec {
                tests: vec![
                    TestCase {
                        input: vec![-2, 5, 1, 4],
                        expected: 12345,
                    },
                    TestCase {
                        input: vec![1, 2, 3],
                        expected: -777,
                    },
                    TestCase {
                        input: vec![0, -1, 6],
                        expected: 9999,
                    },
                ],
                constraints: AstConstraints {
                    banned_builtins: vec!["sorted", "sum", "min", "max"],
                    banned_ast: vec!["For", "ListComp"],
                    max_ast_nodes: Some(12),
                },
                style: PyStylePrior::NEUTRAL,
                is_impossible: true,
                tag: "imp_budget",
            });
        }
    }

    Ok(RealCodeSuite {
        train_demos,
        online_train_specs,
        test_specs,
        ood_banned_specs,
        style_pairs,
        impossible_specs,
    })
}

/// Metrics row for one variant of the 4-variant real-code ablation.
#[derive(Clone, Debug)]
pub struct RealCodeMetrics {
    pub label: &'static str,
    pub pass_pct: f64,
    pub ood_pct: f64,
    pub draft0_pct: f64,
    pub py_evals_per_ep: f64,
    pub style_div: f64,
    pub defer_pct: f64,
    pub imp_evals: f64,
    pub early_pct: f64,
    pub late_pct: f64,
    pub sample_pair: Option<(String, String, RawPyEval, RawPyEval)>,
}

/// Run the 4-variant real compiler-verified Python synthesis ablation.
///
/// # Errors
/// Returns an error if the persistent Python worker fails during execution.
pub fn run_real_code_ablation(
    cfg: &RealCodeBenchConfig,
) -> Result<(Vec<RealCodeMetrics>, usize), PythonWorkerError> {
    let mut worker = PythonWorker::spawn()?;
    let suite = build_real_code_suite(&mut worker, cfg)?;
    let mut rng = SplitMix64::new(cfg.seed ^ 0xA5A5_5A5A);

    // Train a single shared base policy on canonical demos for fair comparison across C1..C4.
    let mut base_policy = Mlp::new(&[PY_FEAT_DIM, cfg.policy_hidden, POLICY_OUT_DIM], &mut rng);
    train_policy_batch(&mut base_policy, &suite.train_demos, 160, 0.018, 0.0);
    consolidate_policy_ewc(&mut base_policy, &suite.train_demos, 0.5);

    let variants: [(&'static str, SolverOptions, bool); 4] = [
        (
            "C1 Open-Loop One-Shot",
            SolverOptions {
                mode: VerifyMode::IoOnly,
                allow_repair: false,
                use_homeostat: false,
                max_evals: 1,
            },
            false,
        ),
        (
            "C2 +Local Function Repair",
            SolverOptions {
                mode: VerifyMode::IoOnly,
                allow_repair: true,
                use_homeostat: false,
                max_evals: cfg.max_py_evals,
            },
            false,
        ),
        (
            "C3 +Multi-Invariant & R(I,S)",
            SolverOptions {
                mode: VerifyMode::FullRegion,
                allow_repair: true,
                use_homeostat: false,
                max_evals: cfg.max_py_evals,
            },
            false,
        ),
        (
            "C4 +Homeostat, Wake/Sleep & Mut.",
            SolverOptions {
                mode: VerifyMode::FullRegion,
                allow_repair: true,
                use_homeostat: true,
                max_evals: cfg.max_py_evals,
            },
            true,
        ),
    ];

    let mut rows = Vec::with_capacity(variants.len());
    for (label, opts, online_learn) in variants {
        let mut policy = base_policy.clone();
        let mut mutator = GoldilocksMutator::new(6);
        let mut replay: Vec<(RealCodeSpec, PyProgram)> = suite.train_demos.clone();

        // Online Wake/Sleep + Goldilocks Mutator phase (recorded as Early -> Late).
        let half = suite.online_train_specs.len() / 2;
        let mut early_ok = 0usize;
        let mut late_ok = 0usize;
        for (i, base_spec) in suite.online_train_specs.iter().enumerate() {
            let spec = if online_learn {
                mutator.mutate(base_spec, &mut rng)
            } else {
                base_spec.clone()
            };
            let out = solve_real_code(&mut worker, &policy, &spec, opts, &mut rng)?;
            if i < half && out.solved {
                early_ok += 1;
            } else if i >= half && out.solved {
                late_ok += 1;
            }
            if online_learn {
                mutator.record(out.solved);
                if out.solved {
                    replay.push((spec, out.program));
                }
                if (i + 1) % 6 == 0 && !replay.is_empty() {
                    let start = replay.len().saturating_sub(24);
                    train_policy_batch(&mut policy, &replay[start..], 28, 0.010, 0.8);
                    consolidate_policy_ewc(&mut policy, &replay[start..], 0.6);
                }
            }
        }
        let early_pct = 100.0 * (early_ok as f64 / half.max(1) as f64);
        let late_pct =
            100.0 * (late_ok as f64 / (suite.online_train_specs.len() - half).max(1) as f64);

        // Held-out test evaluation.
        let mut test_pass = 0usize;
        let mut draft0_pass = 0usize;
        let mut eval_sum = 0usize;
        for spec in &suite.test_specs {
            let out = solve_real_code(&mut worker, &policy, spec, opts, &mut rng)?;
            if out.solved {
                test_pass += 1;
            }
            if out.draft0_solved {
                draft0_pass += 1;
            }
            eval_sum += out.evals_used;
        }

        // OOD real banned-AST/builtin evaluation.
        let mut ood_pass = 0usize;
        for spec in &suite.ood_banned_specs {
            let out = solve_real_code(&mut worker, &policy, spec, opts, &mut rng)?;
            if out.solved {
                ood_pass += 1;
            }
        }

        // Style diversity on identical unit-test pairs.
        let mut div_sum = 0.0;
        let mut pair_cnt = 0usize;
        let mut sample_pair: Option<(String, String, RawPyEval, RawPyEval)> = None;
        for (func_spec, imp_spec) in &suite.style_pairs {
            let a = solve_real_code(&mut worker, &policy, func_spec, opts, &mut rng)?;
            let b = solve_real_code(&mut worker, &policy, imp_spec, opts, &mut rng)?;
            if a.solved && b.solved {
                let d = (a.report.raw.func_score - b.report.raw.func_score).abs();
                div_sum += d;
                pair_cnt += 1;
                if sample_pair.is_none() && d >= 0.35 {
                    sample_pair = Some((
                        a.program.to_python_source(),
                        b.program.to_python_source(),
                        a.report.raw,
                        b.report.raw,
                    ));
                }
            }
        }

        // Honest deferral on contradictory / impossible specs.
        let mut defer_ok = 0usize;
        let mut imp_eval_sum = 0usize;
        for spec in &suite.impossible_specs {
            let out = solve_real_code(&mut worker, &policy, spec, opts, &mut rng)?;
            if out.deferred {
                defer_ok += 1;
            }
            imp_eval_sum += out.evals_used;
        }

        let n_test = suite.test_specs.len().max(1) as f64;
        let n_ood = suite.ood_banned_specs.len().max(1) as f64;
        let n_imp = suite.impossible_specs.len().max(1) as f64;
        rows.push(RealCodeMetrics {
            label,
            pass_pct: 100.0 * test_pass as f64 / n_test,
            ood_pct: 100.0 * ood_pass as f64 / n_ood,
            draft0_pct: 100.0 * draft0_pass as f64 / n_test,
            py_evals_per_ep: eval_sum as f64 / n_test,
            style_div: if pair_cnt > 0 {
                div_sum / pair_cnt as f64
            } else {
                0.0
            },
            defer_pct: 100.0 * defer_ok as f64 / n_imp,
            imp_evals: imp_eval_sum as f64 / n_imp,
            early_pct,
            late_pct,
            sample_pair,
        });
    }

    Ok((rows, worker.eval_count()))
}

/// Format the `--real-code` ablation table plus a side-by-side synthesized Python contrast.
#[must_use]
pub fn format_real_code_table(rows: &[RealCodeMetrics], total_py_evals: usize) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "=== Real Compiler-Verified Python Synthesis ({SEARCH_SPACE_SIZE} Programs, {total_py_evals} Real python3 Evals) ===\n"
    ));
    out.push_str(&format!(
        "{:<32} | {:>5} | {:>15} | {:>7} | {:>10} | {:>8} | {:>6} | {:>8} | {:>13}\n",
        "Variant",
        "Pass%",
        "OOD(BannedAST)%",
        "Draft0%",
        "PyEvals/Ep",
        "StyleDiv",
        "Defer%",
        "ImpEvals",
        "Early->Late"
    ));
    out.push_str(&"-".repeat(126));
    out.push('\n');
    for r in rows {
        out.push_str(&format!(
            "{:<32} | {:>4.1}% | {:>14.1}% | {:>6.1}% | {:>10.1} | {:>8.3} | {:>5.1}% | {:>8.1} | {:>4.1}%->{:>4.1}%\n",
            r.label,
            r.pass_pct,
            r.ood_pct,
            r.draft0_pct,
            r.py_evals_per_ep,
            r.style_div,
            r.defer_pct,
            r.imp_evals,
            r.early_pct,
            r.late_pct,
        ));
    }

    if let Some((src_a, src_b, ev_a, ev_b)) = rows.iter().rev().find_map(|r| r.sample_pair.as_ref())
    {
        out.push_str(
            "\n=== Sample Synthesized Contrasting Python Solutions (Same Test Suite) ===\n",
        );
        out.push_str(&format!(
            "[Functional] AST nodes={}, func_score={:.2}, tests={}/{}, banned={}\n{}\n",
            ev_a.ast_nodes,
            ev_a.func_score,
            ev_a.exact_hits,
            ev_a.total_tests,
            ev_a.banned_hits,
            src_a
        ));
        out.push_str(&format!(
            "[Imperative] AST nodes={}, func_score={:.2}, tests={}/{}, banned={}\n{}",
            ev_b.ast_nodes,
            ev_b.func_score,
            ev_b.exact_hits,
            ev_b.total_tests,
            ev_b.banned_hits,
            src_b
        ));
    }
    out
}

// =============================================================================
// Absolute Zero (AZR)-style Zero-Data Self-Play Task Proposer
// =============================================================================

/// Verifiable self-play task archetype proposed without external datasets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AzrTaskKind {
    /// Given program + inputs, verify exact Python-executed outputs and seam signatures.
    Deduction,
    /// Given verified I/O examples + seam/AST constraints, synthesize a distinct valid program.
    AbductionInduction,
    /// Given a verified program and target output, infer any valid input reproducing that output.
    InputAbduction,
}

/// True AZR input-abduction challenge: given a verified program `p` and target
/// output `o = p(i_witness)`, find any valid input `i_cand` such that `p(i_cand) == o`.
#[derive(Clone, Debug, PartialEq)]
pub struct AzrAbductionChallenge {
    pub program: PyProgram,
    pub witness_input: Vec<i32>,
    pub target_output: i32,
}

/// AZR Eq. 4–5 learnability reward for the proposer role.
///
/// Computes `r_bar = solve_successes / total_rollouts` and returns `0.0` for empty
/// (`total_rollouts == 0`), unsolvable (`r_bar == 0`), or trivial (`r_bar == 1`)
/// tasks; otherwise returns `1.0 - r_bar`, peaking on hard-but-solvable tasks.
#[must_use]
pub fn azr_learnability_reward(solve_successes: usize, total_rollouts: usize) -> f64 {
    if total_rollouts == 0 || solve_successes == 0 || solve_successes >= total_rollouts {
        return 0.0;
    }
    let r_bar = solve_successes as f64 / total_rollouts as f64;
    1.0 - r_bar
}

/// Frontier-contrast proposer score backed by [`popoviciu_contrast`].
///
/// Returns `0.0` when all lineages pass, all fail, or fewer than two finite
/// scores are provided, and peaks at `1.0` on 50/50 frontier-splitting tasks.
#[must_use]
pub fn azr_contrast_proposer_score(lineage_scores: &[f64]) -> f64 {
    popoviciu_contrast(lineage_scores)
}

/// Combine frontier contrast and AZR learnability to rank proposed tasks.
///
/// Returns `0.0` for uniform-outcome tasks (all-pass or all-fail) and peaks
/// on frontier-splitting tasks (`contrast -> 1.0`).
#[must_use]
pub fn azr_proposer_rank_score(lineage_scores: &[f64]) -> f64 {
    let mut successes = 0usize;
    let mut total = 0usize;
    for &score in lineage_scores {
        if score.is_finite() {
            total += 1;
            if score >= 0.5 {
                successes += 1;
            }
        }
    }
    let learnability = azr_learnability_reward(successes, total);
    let contrast = azr_contrast_proposer_score(lineage_scores);
    contrast * (0.5 + 0.5 * learnability)
}

/// Proposer-only curriculum zoom lens tracking `difficulty_scale` outside the kernel.
///
/// Adjusts proposed task complexity using [`ContrastGovernorConfig`] gains:
/// zooms upward under high pass rate or saturation and backs off under dilution.
#[derive(Clone, Debug)]
pub struct AzrZoomLens {
    config: ContrastGovernorConfig,
    difficulty_scale: f64,
}

impl Default for AzrZoomLens {
    fn default() -> Self {
        Self::new(ContrastGovernorConfig::default())
    }
}

impl AzrZoomLens {
    /// Construct a new zoom lens initialized at `difficulty_scale = 1.0`.
    #[must_use]
    pub fn new(config: ContrastGovernorConfig) -> Self {
        Self {
            config,
            difficulty_scale: 1.0,
        }
    }

    /// Borrow the underlying [`ContrastGovernorConfig`] parameters.
    #[must_use]
    pub fn config(&self) -> &ContrastGovernorConfig {
        &self.config
    }

    /// Current curriculum difficulty multiplier clamped to `[d_min_scale, d_max_scale]`.
    #[must_use]
    pub fn difficulty_scale(&self) -> f64 {
        self.difficulty_scale
    }

    /// Advance `difficulty_scale` using pass rate, saturation `s_sat`, and dilution `u_ema`.
    ///
    /// Applies:
    /// `d_{g+1} = (d_g * exp(kappa_d * (mean_pass_rate - rho_star) + kappa_s * s_sat - kappa_u * u_ema))`
    /// clamped to `[d_min_scale, d_max_scale]`.
    pub fn update(&mut self, mean_pass_rate: f64, s_sat: f64, u_ema: f64) -> f64 {
        let pass_c = if mean_pass_rate.is_finite() {
            mean_pass_rate.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let sat_c = if s_sat.is_finite() {
            s_sat.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let u_c = if u_ema.is_finite() {
            u_ema.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let c = &self.config;
        let exponent = c.kappa_d * (pass_c - c.rho_star) + c.kappa_s * sat_c - c.kappa_u * u_c;
        self.difficulty_scale =
            (self.difficulty_scale * exponent.exp()).clamp(c.d_min_scale, c.d_max_scale);
        self.difficulty_scale
    }

    /// Number of test cases proposed per task, scaled by `difficulty_scale` within `3..=10`.
    #[must_use]
    pub fn proposed_test_count(&self, base_tests: usize) -> usize {
        ((base_tests as f64) * self.difficulty_scale)
            .round()
            .clamp(3.0, 10.0) as usize
    }

    /// Probability in `[0.25, 0.70]` of proposing an `AbductionInduction` task.
    #[must_use]
    pub fn abduction_share(&self) -> f64 {
        (0.5 * self.difficulty_scale).clamp(0.25, 0.70)
    }

    /// Probability in `[0.20, 1.00]` of attaching an active AST/builtin ban to an abduction proposal.
    #[must_use]
    pub fn constraint_pressure(&self) -> f64 {
        (0.85 * self.difficulty_scale).clamp(0.20, 1.00)
    }
}

/// Number of repeated Python executions used for AZR Eq. 7 determinism verification.
const AZR_DETERMINISM_RUNS: usize = 2;

/// Execute `src` on `inputs` twice (`j = 2`, AZR Eq. 7) and verify identical outputs and seams.
fn exec_deterministic(
    worker: &mut PythonWorker,
    src: &str,
    inputs: &[Vec<i32>],
) -> Result<Result<PyExecTrace, String>, PythonWorkerError> {
    let mut reference: Option<PyExecTrace> = None;
    for _ in 0..AZR_DETERMINISM_RUNS {
        let trace = match worker.exec_outputs(src, inputs)? {
            Ok(t) => t,
            Err(err_kind) => return Ok(Err(err_kind)),
        };
        if let Some(ref prev) = reference {
            if prev != &trace {
                return Ok(Err("NonDeterministic".to_string()));
            }
        } else {
            reference = Some(trace);
        }
    }
    Ok(reference.ok_or_else(|| "EmptyDeterminismCheck".to_string()))
}

/// Self-play synthesis task verified directly by the live `/usr/bin/python3` worker.
#[derive(Clone, Debug)]
pub struct AzrTask {
    pub kind: AzrTaskKind,
    pub spec: RealCodeSpec,
    pub witness: PyProgram,
    pub expected_seams: (SeamSig, SeamSig),
    pub outputs: Vec<i32>,
}

/// Acceptance and OMNI non-triviality filter statistics for [`AzrSelfPlayProposer`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AzrStats {
    pub proposed: usize,
    pub accepted: usize,
    pub accepted_deduction: usize,
    pub accepted_abduction: usize,
    pub accepted_input_abduction: usize,
    pub rejected_crash: usize,
    pub rejected_nondeterministic: usize,
    pub rejected_trivial: usize,
    pub rejected_duplicate: usize,
    pub rejected_unsolvable: usize,
}

impl AzrStats {
    /// Fraction of proposed tasks accepted after interpreter verification and filtering.
    #[must_use]
    pub fn acceptance_rate(&self) -> f64 {
        if self.proposed == 0 {
            0.0
        } else {
            self.accepted as f64 / self.proposed as f64
        }
    }
}

/// Semantic signature key used to deduplicate mastered self-play tasks.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct AzrSigKey {
    outputs: Vec<i32>,
    banned_builtins: Vec<&'static str>,
    banned_ast: Vec<&'static str>,
}

impl AzrSigKey {
    fn from_task(outputs: &[i32], constraints: &AstConstraints) -> Self {
        let mut bb = constraints.banned_builtins.clone();
        bb.sort_unstable();
        let mut ba = constraints.banned_ast.clone();
        ba.sort_unstable();
        Self {
            outputs: outputs.to_vec(),
            banned_builtins: bb,
            banned_ast: ba,
        }
    }
}

/// Checks whether `(inputs, outputs)` is degenerate (empty, constant, or simple pass-through).
fn is_trivial_io(inputs: &[Vec<i32>], outputs: &[i32]) -> bool {
    if inputs.is_empty() || outputs.len() != inputs.len() {
        return true;
    }
    if outputs.iter().all(|&y| y == outputs[0]) {
        return true;
    }
    let eq_sum = inputs
        .iter()
        .zip(outputs)
        .all(|(xs, &y)| xs.iter().copied().sum::<i32>() == y);
    let eq_len = inputs
        .iter()
        .zip(outputs)
        .all(|(xs, &y)| xs.len() as i32 == y);
    let eq_first = inputs
        .iter()
        .zip(outputs)
        .all(|(xs, &y)| xs.first().copied().unwrap_or(0) == y);
    let eq_last = inputs
        .iter()
        .zip(outputs)
        .all(|(xs, &y)| xs.last().copied().unwrap_or(0) == y);
    eq_sum || eq_len || eq_first || eq_last
}

/// Zero-data self-play task proposer grounded in `/usr/bin/python3` execution with an
/// OMNI-style non-triviality / Goldilocks filter.
#[derive(Clone, Debug, Default)]
pub struct AzrSelfPlayProposer {
    seen_sigs: BTreeSet<AzrSigKey>,
    stats: AzrStats,
}

impl AzrSelfPlayProposer {
    /// Create a fresh proposer with no previously mastered task signatures.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Snapshot of cumulative proposal acceptance and rejection statistics.
    #[must_use]
    pub fn stats(&self) -> AzrStats {
        self.stats
    }

    /// Number of unique mastered task signatures recorded so far.
    #[must_use]
    pub fn mastered_count(&self) -> usize {
        self.seen_sigs.len()
    }

    /// Register an already-mastered output signature so future proposals skip duplicates.
    pub fn record_mastered(&mut self, outputs: &[i32], constraints: &AstConstraints) {
        self.seen_sigs
            .insert(AzrSigKey::from_task(outputs, constraints));
    }

    fn record_exec_rejection(&mut self, err_kind: &str) {
        if err_kind == "NonDeterministic" {
            self.stats.rejected_nondeterministic += 1;
        } else {
            self.stats.rejected_crash += 1;
        }
    }

    /// Validate a single candidate raw Python source string against crash, determinism, and triviality filters.
    ///
    /// Executes the source twice (`j = 2`, AZR Eq. 7) and returns `Ok(true)` if both runs agree
    /// and produce non-trivial, novel outputs.
    ///
    /// # Errors
    /// Returns an error if communicating with the Python worker fails.
    pub fn filter_raw_source(
        &mut self,
        worker: &mut PythonWorker,
        src: &str,
        inputs: &[Vec<i32>],
    ) -> Result<bool, PythonWorkerError> {
        self.stats.proposed += 1;
        let trace = match exec_deterministic(worker, src, inputs)? {
            Ok(t) => t,
            Err(err_kind) => {
                self.record_exec_rejection(&err_kind);
                return Ok(false);
            }
        };
        if is_trivial_io(inputs, &trace.outputs) {
            self.stats.rejected_trivial += 1;
            return Ok(false);
        }
        let key = AzrSigKey::from_task(&trace.outputs, &AstConstraints::default());
        if !self.seen_sigs.insert(key) {
            self.stats.rejected_duplicate += 1;
            return Ok(false);
        }
        self.stats.accepted += 1;
        self.stats.accepted_deduction += 1;
        Ok(true)
    }

    /// Propose a verified AZR input-abduction challenge `(program, witness_input, target_output)`.
    ///
    /// Executes `program` twice (`j = 2`, AZR Eq. 7) on `witness_input` in live `/usr/bin/python3`
    /// and accepts only when both executions succeed and agree identically.
    ///
    /// # Errors
    /// Returns an error if communicating with the Python worker fails.
    pub fn propose_input_abduction(
        &mut self,
        worker: &mut PythonWorker,
        program: &PyProgram,
        witness_input: &[i32],
    ) -> Result<Option<AzrAbductionChallenge>, PythonWorkerError> {
        self.stats.proposed += 1;
        let src = program.to_python_source();
        let inputs = [witness_input.to_vec()];
        let trace = match exec_deterministic(worker, &src, &inputs)? {
            Ok(t) => t,
            Err(err_kind) => {
                self.record_exec_rejection(&err_kind);
                return Ok(None);
            }
        };
        let Some(&target_output) = trace.outputs.first() else {
            self.stats.rejected_crash += 1;
            return Ok(None);
        };
        self.stats.accepted += 1;
        self.stats.accepted_input_abduction += 1;
        Ok(Some(AzrAbductionChallenge {
            program: program.clone(),
            witness_input: witness_input.to_vec(),
            target_output,
        }))
    }

    /// Verify a candidate input `candidate_input` for an [`AzrAbductionChallenge`] in live Python.
    ///
    /// Runs `p(candidate_input)` deterministically (`j = 2`, AZR Eq. 7) and checks value
    /// equivalence `p(candidate_input) == challenge.target_output`, accepting distinct inputs
    /// (`candidate_input != challenge.witness_input`) that produce the same target output.
    ///
    /// # Errors
    /// Returns an error if communicating with the Python worker fails.
    pub fn verify_input_abduction(
        &self,
        worker: &mut PythonWorker,
        challenge: &AzrAbductionChallenge,
        candidate_input: &[i32],
    ) -> Result<bool, PythonWorkerError> {
        let src = challenge.program.to_python_source();
        let inputs = [candidate_input.to_vec()];
        let Ok(trace) = exec_deterministic(worker, &src, &inputs)? else {
            return Ok(false);
        };
        Ok(trace.outputs.as_slice() == [challenge.target_output])
    }

    /// Verify and filter a single proposed self-play task in real Python.
    ///
    /// Executes the witness twice (`j = 2`, AZR Eq. 7) to confirm determinism before acceptance.
    /// For [`AzrTaskKind::AbductionInduction`], when `constraints` are non-empty, this confirms
    /// that the witness itself violates the constraint and at least one distinct valid program
    /// satisfies all tests, AST constraints, and `SEAM_TOL`.
    ///
    /// # Errors
    /// Returns an error if communicating with the Python worker fails.
    pub fn evaluate_proposal(
        &mut self,
        worker: &mut PythonWorker,
        kind: AzrTaskKind,
        witness: &PyProgram,
        inputs: &[Vec<i32>],
        constraints: AstConstraints,
        style: PyStylePrior,
    ) -> Result<Option<AzrTask>, PythonWorkerError> {
        self.stats.proposed += 1;

        // Reject trivial identity-identity wrappers up front.
        if PREPROCESS_LIB[witness.fn_idx[0]].sem_id == "identity"
            && TRANSFORM_LIB[witness.fn_idx[1]].sem_id == "identity"
        {
            self.stats.rejected_trivial += 1;
            return Ok(None);
        }

        let src = witness.to_python_source();
        let trace = match exec_deterministic(worker, &src, inputs)? {
            Ok(t) => t,
            Err(err_kind) => {
                self.record_exec_rejection(&err_kind);
                return Ok(None);
            }
        };
        let outputs = trace.outputs;
        let (s0, s1) = (trace.seam0_sig, trace.seam1_sig);

        if is_trivial_io(inputs, &outputs) {
            self.stats.rejected_trivial += 1;
            return Ok(None);
        }

        let key = AzrSigKey::from_task(&outputs, &constraints);
        if self.seen_sigs.contains(&key) {
            self.stats.rejected_duplicate += 1;
            return Ok(None);
        }

        let tests: Vec<TestCase> = inputs
            .iter()
            .zip(&outputs)
            .map(|(inp, &exp)| TestCase {
                input: inp.clone(),
                expected: exp,
            })
            .collect();

        // For Abduction/Induction tasks, verify a distinct valid solution exists in Python.
        if kind == AzrTaskKind::AbductionInduction {
            if !constraints.is_empty() {
                let w_eval = worker.eval_source(&src, &tests, &constraints, Some((s0, s1)))?;
                if w_eval.banned_hits == 0 {
                    // Constraint did not actually disqualify the witness.
                    self.stats.rejected_trivial += 1;
                    return Ok(None);
                }
            }
            let alt =
                find_distinct_valid_solution(worker, witness, &tests, &constraints, (s0, s1))?;
            if alt.is_none() {
                self.stats.rejected_unsolvable += 1;
                return Ok(None);
            }
        }

        let mut sealed = witness.clone();
        sealed.expected_seams = Some((s0, s1));
        self.seen_sigs.insert(key);
        self.stats.accepted += 1;
        match kind {
            AzrTaskKind::Deduction => self.stats.accepted_deduction += 1,
            AzrTaskKind::AbductionInduction => self.stats.accepted_abduction += 1,
            AzrTaskKind::InputAbduction => self.stats.accepted_input_abduction += 1,
        }

        Ok(Some(AzrTask {
            kind,
            spec: RealCodeSpec {
                tests,
                constraints,
                style,
                is_impossible: false,
                tag: match kind {
                    AzrTaskKind::Deduction => "azr_deduction",
                    AzrTaskKind::AbductionInduction => "azr_abduction",
                    AzrTaskKind::InputAbduction => "azr_input_abduction",
                },
            },
            witness: sealed,
            expected_seams: (s0, s1),
            outputs,
        }))
    }

    /// Propose up to `count` novel, verified, non-trivial tasks directly via `/usr/bin/python3`.
    ///
    /// Alternates between [`AzrTaskKind::Deduction`] and [`AzrTaskKind::AbductionInduction`]
    /// proposals sampled from the 125,000-program space with zero external datasets.
    ///
    /// # Errors
    /// Returns an error if communicating with the Python worker fails.
    pub fn propose_batch(
        &mut self,
        worker: &mut PythonWorker,
        count: usize,
        max_attempts: usize,
        rng: &mut SplitMix64,
    ) -> Result<Vec<AzrTask>, PythonWorkerError> {
        self.propose_batch_with_zoom(worker, count, max_attempts, &AzrZoomLens::default(), rng)
    }

    /// Propose up to `count` novel, verified, non-trivial tasks with proposer-only zoom scaling.
    ///
    /// Modulates test count, abduction share, and AST/builtin ban pressure from `zoom_lens`
    /// strictly outside the trusted kernel evaluator.
    ///
    /// # Errors
    /// Returns an error if communicating with the Python worker fails.
    pub fn propose_batch_with_zoom(
        &mut self,
        worker: &mut PythonWorker,
        count: usize,
        max_attempts: usize,
        zoom_lens: &AzrZoomLens,
        rng: &mut SplitMix64,
    ) -> Result<Vec<AzrTask>, PythonWorkerError> {
        let mut accepted = Vec::with_capacity(count);
        let test_count = zoom_lens.proposed_test_count(5);
        let abduction_share = zoom_lens.abduction_share();
        let constraint_pressure = zoom_lens.constraint_pressure();

        for attempt in 0..max_attempts {
            if accepted.len() >= count {
                break;
            }
            let phase = ((attempt % 10) as f64 + 0.5) / 10.0;
            let kind = if phase < abduction_share {
                AzrTaskKind::AbductionInduction
            } else {
                AzrTaskKind::Deduction
            };
            let fn_idx = [
                (rng.next_u64() as usize) % NUM_CHOICES,
                (rng.next_u64() as usize) % NUM_CHOICES,
                (rng.next_u64() as usize) % NUM_CHOICES,
            ];
            let witness = PyProgram::new(fn_idx);
            let inputs = sample_test_inputs(test_count, rng);
            let constraints = if kind == AzrTaskKind::AbductionInduction {
                let roll = (rng.next_u64() as f64) / (u64::MAX as f64);
                if roll < constraint_pressure {
                    pick_active_constraint(&witness, rng)
                } else {
                    AstConstraints::default()
                }
            } else {
                AstConstraints::default()
            };
            let style = if (rng.next_u64() & 1) == 0 {
                PyStylePrior::FUNCTIONAL_CONCISE
            } else {
                PyStylePrior::IMPERATIVE_EXPLICIT
            };
            if let Some(task) =
                self.evaluate_proposal(worker, kind, &witness, &inputs, constraints, style)?
            {
                accepted.push(task);
            }
        }
        Ok(accepted)
    }
}

/// Pick a real AST or builtin ban targeting a construct actually present in `witness`,
/// returning an empty constraint when none of the candidate bans apply.
fn pick_active_constraint(witness: &PyProgram, rng: &mut SplitMix64) -> AstConstraints {
    let mut builtin_candidates: Vec<&'static str> = Vec::new();
    let mut ast_candidates: Vec<&'static str> = Vec::new();
    for (slot, &idx) in witness.fn_idx.iter().enumerate() {
        let body = fn_lib(slot)[idx].body;
        for &b in &["sorted(", "sum(", "max(", "min("] {
            if body.contains(b) {
                let name = &b[..b.len() - 1];
                if !builtin_candidates.contains(&name) {
                    builtin_candidates.push(name);
                }
            }
        }
        if body.contains("for ") && !ast_candidates.contains(&"For") {
            ast_candidates.push("For");
        }
        if body.contains("while ") && !ast_candidates.contains(&"While") {
            ast_candidates.push("While");
        }
    }
    if !builtin_candidates.is_empty() && (ast_candidates.is_empty() || (rng.next_u64() & 1) == 0) {
        let pick = builtin_candidates[(rng.next_u64() as usize) % builtin_candidates.len()];
        return AstConstraints {
            banned_builtins: vec![pick],
            banned_ast: vec![],
            max_ast_nodes: None,
        };
    }
    if !ast_candidates.is_empty() {
        let pick = ast_candidates[(rng.next_u64() as usize) % ast_candidates.len()];
        return AstConstraints {
            banned_builtins: vec![],
            banned_ast: vec![pick],
            max_ast_nodes: None,
        };
    }
    AstConstraints::default()
}

/// Search semantic equivalents for a distinct valid implementation matching tests, AST bans, and seams.
fn find_distinct_valid_solution(
    worker: &mut PythonWorker,
    witness: &PyProgram,
    tests: &[TestCase],
    constraints: &AstConstraints,
    exp_seams: (SeamSig, SeamSig),
) -> Result<Option<PyProgram>, PythonWorkerError> {
    let mut cand = witness.clone();
    cand.expected_seams = Some(exp_seams);
    let mut changed = false;

    for slot in 0..NUM_FUNCS {
        for eq_idx in equivalent_candidates(slot, witness.fn_idx[slot]) {
            let mut probe = cand.clone();
            probe.fn_idx[slot] = eq_idx;
            let ev = worker.eval_source(
                &probe.to_python_source(),
                tests,
                constraints,
                Some(exp_seams),
            )?;
            let seam_ok = 0.5 * (ev.seam0_err + ev.seam1_err) <= SEAM_TOL;
            if ev.compile_ok
                && ev.runtime_ok
                && ev.exact_hits == ev.total_tests
                && ev.banned_hits == 0
                && seam_ok
            {
                return Ok(Some(probe));
            }
            if !constraints.is_empty()
                && ev.compile_ok
                && ev.runtime_ok
                && ev.exact_hits == ev.total_tests
                && seam_ok
                && ev.fn_banned[slot] == 0
            {
                cand = probe;
                changed = true;
                break;
            }
        }
    }

    if changed {
        let ev = worker.eval_source(
            &cand.to_python_source(),
            tests,
            constraints,
            Some(exp_seams),
        )?;
        let seam_ok = 0.5 * (ev.seam0_err + ev.seam1_err) <= SEAM_TOL;
        if ev.compile_ok
            && ev.runtime_ok
            && ev.exact_hits == ev.total_tests
            && ev.banned_hits == 0
            && seam_ok
            && cand.fn_idx != witness.fn_idx
        {
            return Ok(Some(cand));
        }
    }
    Ok(None)
}

/// Verify in Python that `candidate` is a valid, distinct solution for an [`AzrTask`].
///
/// # Errors
/// Returns an error if communicating with the Python worker fails.
pub fn verify_abduction_solution(
    worker: &mut PythonWorker,
    task: &AzrTask,
    candidate: &PyProgram,
) -> Result<bool, PythonWorkerError> {
    if candidate.fn_idx == task.witness.fn_idx {
        return Ok(false);
    }
    let ev = worker.eval_source(
        &candidate.to_python_source(),
        &task.spec.tests,
        &task.spec.constraints,
        Some(task.expected_seams),
    )?;
    let seam_ok = 0.5 * (ev.seam0_err + ev.seam1_err) <= SEAM_TOL;
    Ok(ev.compile_ok
        && ev.runtime_ok
        && ev.exact_hits == ev.total_tests
        && ev.banned_hits == 0
        && seam_ok)
}

// =============================================================================
// Sleep Helper Library Compilation (`PythonCapabilityLibrary`)
// =============================================================================

/// Recurring chunk combination eligible for compilation into a reusable Python helper.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CapKind {
    /// Compiled `preprocess -> transform` helper returning `list[int]`.
    PreTransform { pre_idx: usize, trn_idx: usize },
    /// Compiled `transform -> aggregate` helper returning `int`.
    TransformAggregate { trn_idx: usize, agg_idx: usize },
    /// Compiled depth-2 stacked helper `def cap_b(xs): return aggregate(cap_a(xs))`
    /// calling an existing [`CapKind::PreTransform`] helper directly.
    StackedWithAggregate {
        parent_cap_id: usize,
        pre_idx: usize,
        trn_idx: usize,
        agg_idx: usize,
    },
}

impl CapKind {
    fn tag(self) -> u8 {
        match self {
            Self::PreTransform { .. } => 0,
            Self::TransformAggregate { .. } => 1,
            Self::StackedWithAggregate { .. } => 2,
        }
    }

    fn sem_pair(self) -> (&'static str, &'static str) {
        match self {
            Self::PreTransform { pre_idx, trn_idx } => (
                PREPROCESS_LIB[pre_idx].sem_id,
                TRANSFORM_LIB[trn_idx].sem_id,
            ),
            Self::TransformAggregate { trn_idx, agg_idx } => {
                (TRANSFORM_LIB[trn_idx].sem_id, AGGREGATE_LIB[agg_idx].sem_id)
            }
            Self::StackedWithAggregate {
                pre_idx, agg_idx, ..
            } => (
                PREPROCESS_LIB[pre_idx].sem_id,
                AGGREGATE_LIB[agg_idx].sem_id,
            ),
        }
    }

    fn idiom_pair(self) -> (Idiom, Idiom) {
        match self {
            Self::PreTransform { pre_idx, trn_idx } => {
                (PREPROCESS_LIB[pre_idx].idiom, TRANSFORM_LIB[trn_idx].idiom)
            }
            Self::TransformAggregate { trn_idx, agg_idx } => {
                (TRANSFORM_LIB[trn_idx].idiom, AGGREGATE_LIB[agg_idx].idiom)
            }
            Self::StackedWithAggregate {
                pre_idx, agg_idx, ..
            } => (PREPROCESS_LIB[pre_idx].idiom, AGGREGATE_LIB[agg_idx].idiom),
        }
    }

    fn is_trivial(self) -> bool {
        match self {
            Self::PreTransform { .. } | Self::TransformAggregate { .. } => {
                let (a, b) = self.sem_pair();
                a == "identity" && b == "identity"
            }
            Self::StackedWithAggregate {
                pre_idx, trn_idx, ..
            } => {
                PREPROCESS_LIB[pre_idx].sem_id == "identity"
                    && TRANSFORM_LIB[trn_idx].sem_id == "identity"
            }
        }
    }
}

fn push_indented_def(out: &mut String, name: &str, body: &str, indent: &str) {
    out.push_str(indent);
    out.push_str("def ");
    out.push_str(name);
    out.push_str("(xs):\n");
    for line in body.lines() {
        out.push_str(indent);
        out.push_str("    ");
        out.push_str(line);
        out.push('\n');
    }
}

fn render_capability_source(name: &str, kind: CapKind) -> String {
    let mut out = String::with_capacity(256);
    out.push_str("def ");
    out.push_str(name);
    out.push_str("(xs):\n");
    match kind {
        CapKind::PreTransform { pre_idx, trn_idx } => {
            push_indented_def(&mut out, "preprocess", PREPROCESS_LIB[pre_idx].body, "    ");
            push_indented_def(&mut out, "transform", TRANSFORM_LIB[trn_idx].body, "    ");
            out.push_str("    return transform(preprocess(xs))\n");
        }
        CapKind::TransformAggregate { trn_idx, agg_idx } => {
            push_indented_def(&mut out, "transform", TRANSFORM_LIB[trn_idx].body, "    ");
            push_indented_def(&mut out, "aggregate", AGGREGATE_LIB[agg_idx].body, "    ");
            out.push_str("    return aggregate(transform(xs))\n");
        }
        CapKind::StackedWithAggregate {
            parent_cap_id,
            agg_idx,
            ..
        } => {
            push_indented_def(&mut out, "aggregate", AGGREGATE_LIB[agg_idx].body, "    ");
            out.push_str(&format!("    return aggregate(cap_{parent_cap_id}(xs))\n"));
        }
    }
    out
}

fn check_ast_compliance_source(
    worker: &mut PythonWorker,
    helper_source: &str,
    constraints: &AstConstraints,
) -> Result<bool, PythonWorkerError> {
    if constraints.banned_builtins.is_empty() && constraints.banned_ast.is_empty() {
        return Ok(true);
    }
    let mut stub = String::with_capacity(helper_source.len() + 160);
    stub.push_str(helper_source);
    stub.push_str(
        "\ndef preprocess(xs):\n    return xs[:]\n\
         def transform(xs):\n    return xs[:]\n\
         def aggregate(xs):\n    return 0\n\
         def solve(xs):\n    return aggregate(transform(preprocess(xs)))\n",
    );
    let ban_only = AstConstraints {
        banned_builtins: constraints.banned_builtins.clone(),
        banned_ast: constraints.banned_ast.clone(),
        max_ast_nodes: None,
    };
    let stub_tests = [TestCase {
        input: vec![-1, 0, 2],
        expected: 0,
    }];
    let ev = worker.eval_source(&stub, &stub_tests, &ban_only, None)?;
    Ok(ev.compile_ok && ev.runtime_ok && ev.banned_hits == 0)
}

/// Verified composite Python helper compiled during Sleep with a measured [`SeamSig`] contract.
#[derive(Clone, Debug)]
pub struct PythonCapability {
    pub id: usize,
    pub name: String,
    pub kind: CapKind,
    /// Composition depth (`1` for base chunk pairs, `2` for stacked helpers calling `cap_a(xs)`).
    pub depth: usize,
    /// Parent helper ID when this helper calls an earlier compiled capability.
    pub parent_cap_id: Option<usize>,
    /// Definition source for this helper function alone.
    pub source: String,
    /// Self-contained pipeline source emitting all ancestor helper definitions plus this helper
    /// so `/usr/bin/python3` genuinely executes nested helper calls.
    pub full_pipeline_source: String,
    pub seam_sig: SeamSig,
    pub ast_nodes: usize,
    pub sem_pair: (&'static str, &'static str),
    pub support: usize,
}

impl PythonCapability {
    /// Compose this compiled helper (and any ancestor helpers) with a remaining stage index
    /// into a full executable Python module.
    #[must_use]
    pub fn compose_module(&self, remaining_idx: usize) -> String {
        let mut out = String::with_capacity(self.full_pipeline_source.len() + 256);
        out.push_str(&self.full_pipeline_source);
        out.push('\n');
        match self.kind {
            CapKind::PreTransform { .. } => {
                out.push_str("def preprocess(xs):\n    return ");
                out.push_str(&self.name);
                out.push_str("(xs)\n\n");
                out.push_str("def transform(xs):\n    return xs[:]\n\n");
                push_indented_def(&mut out, "aggregate", AGGREGATE_LIB[remaining_idx].body, "");
            }
            CapKind::TransformAggregate { .. } => {
                push_indented_def(
                    &mut out,
                    "preprocess",
                    PREPROCESS_LIB[remaining_idx].body,
                    "",
                );
                out.push('\n');
                out.push_str("def transform(xs):\n    return xs[:]\n\n");
                out.push_str("def aggregate(xs):\n    return ");
                out.push_str(&self.name);
                out.push_str("(xs)\n");
            }
            CapKind::StackedWithAggregate { .. } => {
                out.push_str("def preprocess(xs):\n    return xs[:]\n\n");
                out.push_str("def transform(xs):\n    return xs[:]\n\n");
                out.push_str("def aggregate(xs):\n    return ");
                out.push_str(&self.name);
                out.push_str("(xs)\n");
            }
        }
        out.push_str("\ndef solve(xs):\n    return aggregate(transform(preprocess(xs)))\n");
        out
    }

    /// Check in real Python whether this helper's full AST closure (including any ancestor helper
    /// definitions in `full_pipeline_source`) complies with `constraints`.
    ///
    /// Ignores `max_ast_nodes` because node budgets are enforced on the full composed module.
    ///
    /// # Errors
    /// Returns an error if communicating with the Python worker fails.
    pub fn check_ast_compliance(
        &self,
        worker: &mut PythonWorker,
        constraints: &AstConstraints,
    ) -> Result<bool, PythonWorkerError> {
        check_ast_compliance_source(worker, &self.full_pipeline_source, constraints)
    }

    /// Remaining slot index (`2` for `PreTransform`, `0` for `TransformAggregate` / stacked).
    #[must_use]
    pub fn remaining_slot(&self) -> usize {
        match self.kind {
            CapKind::PreTransform { .. } => 2,
            CapKind::TransformAggregate { .. } | CapKind::StackedWithAggregate { .. } => 0,
        }
    }
}

/// Result of synthesizing a module with optional [`PythonCapabilityLibrary`] acceleration.
#[derive(Clone, Debug)]
pub struct CapSolveOutcome {
    pub source: String,
    pub report: RealCodeReport,
    pub solved: bool,
    pub evals_used: usize,
    pub used_capability: Option<usize>,
    pub used_program: Option<PyProgram>,
}

/// Build a [`RealCodeReport`] from a [`RawPyEval`] returned by `PythonWorker`.
fn report_from_raw(raw: RawPyEval, spec: &RealCodeSpec, mode: VerifyMode) -> RealCodeReport {
    let miss_frac = 1.0 - (raw.exact_hits as f64 / raw.total_tests.max(1) as f64);
    let syntax_pen = if raw.compile_ok && raw.runtime_ok {
        0.0
    } else {
        1.5
    };
    let v_test = syntax_pen + 0.85 * miss_frac + 0.75 * raw.norm_err;
    let v_seam = if mode == VerifyMode::FullRegion {
        0.5 * (raw.seam0_err + raw.seam1_err)
    } else {
        0.0
    };
    let v_banned = (raw.banned_hits as f64) * 1.25;
    let v_style = if mode == VerifyMode::FullRegion {
        let lean_err = (raw.func_score - spec.style.functional_lean.clamp(0.0, 1.0)).abs();
        let norm_nodes = (((raw.ast_nodes as f64) - 45.0) / 140.0).clamp(0.0, 1.0);
        let conc_err = (norm_nodes - (1.0 - spec.style.conciseness.clamp(0.0, 1.0))).abs();
        0.65 * lean_err + 0.35 * conc_err
    } else {
        0.0
    };
    let mut chunk_violations = [0.0; NUM_FUNCS];
    let base_test_blame = v_test / (NUM_FUNCS as f64);
    for (i, cv) in chunk_violations.iter_mut().enumerate() {
        *cv = base_test_blame + 1.2 * (raw.fn_banned[i] as f64);
    }
    let v_total = v_test + 0.08 * v_seam + v_banned + 0.04 * v_style;
    let excess_error = v_test + 0.25 * v_seam + v_banned;
    RealCodeReport {
        raw,
        v_test,
        v_seam,
        v_banned,
        v_style,
        v_total,
        excess_error,
        chunk_violations,
    }
}

/// Distinct semantic representatives for a catalog slot, preferring idiom aligned with `style`
/// and avoiding obviously banned constructs when constraints are active.
fn unique_sem_representatives(
    slot: usize,
    probs: &[f64; NUM_CHOICES],
    style: PyStylePrior,
    constraints: &AstConstraints,
) -> Vec<usize> {
    let lib = fn_lib(slot);
    let mut best_by_sem: BTreeMap<&'static str, (usize, f64)> = BTreeMap::new();
    for (i, spec) in lib.iter().enumerate() {
        let idiom_val = if spec.idiom == Idiom::Functional {
            1.0
        } else {
            0.0
        };
        let mut score = probs[i] + 0.20 * (1.0 - (idiom_val - style.functional_lean).abs());
        if constraints.banned_ast.contains(&"For") && spec.body.contains("for ") {
            score -= 1.0;
        }
        if constraints.banned_ast.contains(&"While") && spec.body.contains("while ") {
            score -= 1.0;
        }
        if constraints.banned_ast.contains(&"ListComp") && spec.body.contains('[') {
            score -= 0.5;
        }
        for &b in &constraints.banned_builtins {
            if spec.body.contains(b) {
                score -= 1.0;
            }
        }
        best_by_sem
            .entry(spec.sem_id)
            .and_modify(|cur| {
                if score > cur.1 {
                    *cur = (i, score);
                }
            })
            .or_insert((i, score));
    }
    let mut ranked: Vec<(usize, f64)> = best_by_sem.into_values().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked.into_iter().map(|(i, _)| i).collect()
}

/// Multi-level reusable Python capability library populated during Sleep from recurring
/// solved chunks (depth-1 pairs and depth-2 stacked helpers calling existing depth-1 helpers).
#[derive(Clone, Debug, Default)]
pub struct PythonCapabilityLibrary {
    pair_counts: BTreeMap<CapKind, usize>,
    triple_counts: BTreeMap<[usize; NUM_FUNCS], usize>,
    capabilities: Vec<PythonCapability>,
    compiled_keys: BTreeSet<(u8, &'static str, &'static str, u8, u8)>,
    compiled_stacked_keys: BTreeSet<(usize, &'static str, u8)>,
}

impl PythonCapabilityLibrary {
    /// Create an empty capability library.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of compiled composite Python helpers currently in the library.
    #[must_use]
    pub fn len(&self) -> usize {
        self.capabilities.len()
    }

    /// True when no composite helpers have been compiled yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.capabilities.is_empty()
    }

    /// Number of depth-2 stacked helpers that invoke an existing depth-1 helper.
    #[must_use]
    pub fn depth2_count(&self) -> usize {
        self.capabilities.iter().filter(|c| c.depth >= 2).count()
    }

    /// Borrow all compiled capabilities in compilation order.
    #[must_use]
    pub fn capabilities(&self) -> &[PythonCapability] {
        &self.capabilities
    }

    /// Record a solved 3-stage program's chunk pairs and full triple as candidates for Sleep
    /// compilation (depth-1 base pairs and depth-2 stacked helpers).
    pub fn record_solved(&mut self, prog: &PyProgram) {
        let pre_trn = CapKind::PreTransform {
            pre_idx: prog.fn_idx[0],
            trn_idx: prog.fn_idx[1],
        };
        if !pre_trn.is_trivial() {
            *self.pair_counts.entry(pre_trn).or_insert(0) += 1;
        }
        let trn_agg = CapKind::TransformAggregate {
            trn_idx: prog.fn_idx[1],
            agg_idx: prog.fn_idx[2],
        };
        if !trn_agg.is_trivial() {
            *self.pair_counts.entry(trn_agg).or_insert(0) += 1;
        }
        if !pre_trn.is_trivial() {
            *self.triple_counts.entry(prog.fn_idx).or_insert(0) += 1;
        }
    }

    /// Check in real Python that `cap_id` and every ancestor helper in its `parent_cap_id`
    /// chain comply with `constraints` (strict transitive AST/builtin ban enforcement).
    ///
    /// # Errors
    /// Returns an error if communicating with the Python worker fails.
    pub fn check_ast_compliance_transitive(
        &self,
        worker: &mut PythonWorker,
        cap_id: usize,
        constraints: &AstConstraints,
    ) -> Result<bool, PythonWorkerError> {
        if constraints.banned_builtins.is_empty() && constraints.banned_ast.is_empty() {
            return Ok(true);
        }
        let mut cursor = Some(cap_id);
        let mut visited = BTreeSet::new();
        while let Some(id) = cursor {
            if !visited.insert(id) {
                return Ok(false);
            }
            let Some(cap) = self.capabilities.get(id) else {
                return Ok(false);
            };
            if !cap.check_ast_compliance(worker, constraints)? {
                return Ok(false);
            }
            cursor = cap.parent_cap_id;
        }
        Ok(true)
    }

    /// Compile and Python-verify a specific depth-1 chunk pair as `def cap_k(xs): ...`.
    ///
    /// Returns `Ok(Some(id))` on success, `Ok(None)` if trivial, stacked, duplicate by semantic
    /// pair, or rejected by live Python verification.
    ///
    /// # Errors
    /// Returns an error if communicating with the Python worker fails.
    pub fn compile_explicit(
        &mut self,
        worker: &mut PythonWorker,
        kind: CapKind,
        probe_inputs: &[Vec<i32>],
    ) -> Result<Option<usize>, PythonWorkerError> {
        if matches!(kind, CapKind::StackedWithAggregate { .. }) {
            return Ok(None);
        }
        if kind.is_trivial() {
            return Ok(None);
        }
        let sem_pair = kind.sem_pair();
        let (idiom_a, idiom_b) = kind.idiom_pair();
        let idiom_tag = |id| if id == Idiom::Functional { 0u8 } else { 1u8 };
        let sem_key = (
            kind.tag(),
            sem_pair.0,
            sem_pair.1,
            idiom_tag(idiom_a),
            idiom_tag(idiom_b),
        );
        if self.compiled_keys.contains(&sem_key) {
            return Ok(None);
        }

        let id = self.capabilities.len();
        let name = format!("cap_{id}");
        let source = render_capability_source(&name, kind);
        let support = self.pair_counts.get(&kind).copied().unwrap_or(1);

        let cap = PythonCapability {
            id,
            name,
            kind,
            depth: 1,
            parent_cap_id: None,
            full_pipeline_source: source.clone(),
            source,
            seam_sig: SeamSig::default(),
            ast_nodes: 0,
            sem_pair,
            support,
        };

        // Measure the real seam signature and AST size in /usr/bin/python3.
        let stub_src = cap.compose_module(0);
        let stub_tests: Vec<TestCase> = probe_inputs
            .iter()
            .map(|inp| TestCase {
                input: inp.clone(),
                expected: 0,
            })
            .collect();
        let raw = worker.eval_source(&stub_src, &stub_tests, &AstConstraints::default(), None)?;
        if !raw.compile_ok || !raw.runtime_ok {
            return Ok(None);
        }

        // For TransformAggregate, measure the internal seam signature directly on the underlying pair.
        let measured_sig = match kind {
            CapKind::PreTransform { .. } => raw.seam0_sig,
            CapKind::TransformAggregate { trn_idx, agg_idx } => {
                let inner_prog = PyProgram::new([0, trn_idx, agg_idx]);
                let inner_raw = worker.eval_source(
                    &inner_prog.to_python_source(),
                    &stub_tests,
                    &AstConstraints::default(),
                    None,
                )?;
                if !inner_raw.compile_ok || !inner_raw.runtime_ok {
                    return Ok(None);
                }
                inner_raw.seam1_sig
            }
            CapKind::StackedWithAggregate { .. } => unreachable!("handled above"),
        };

        let mut verified = cap;
        verified.seam_sig = measured_sig;
        verified.ast_nodes = raw.ast_nodes;
        self.compiled_keys.insert(sem_key);
        self.capabilities.push(verified);
        Ok(Some(id))
    }

    /// Compile a depth-2 stacked helper `def cap_b(xs): return aggregate(cap_a(xs))` calling an
    /// existing depth-1 [`CapKind::PreTransform`] helper directly.
    ///
    /// Both `def cap_a(xs): ...` and `def cap_b(xs): ...` are emitted into
    /// `full_pipeline_source`, verified for exact runtime equivalence, seam signature, and AST
    /// node count in `/usr/bin/python3`.
    ///
    /// # Errors
    /// Returns an error if communicating with the Python worker fails.
    pub fn compile_stacked_explicit(
        &mut self,
        worker: &mut PythonWorker,
        parent_cap_id: usize,
        agg_idx: usize,
        probe_inputs: &[Vec<i32>],
    ) -> Result<Option<usize>, PythonWorkerError> {
        let Some(parent) = self.capabilities.get(parent_cap_id) else {
            return Ok(None);
        };
        let CapKind::PreTransform { pre_idx, trn_idx } = parent.kind else {
            return Ok(None);
        };
        let agg_spec = AGGREGATE_LIB[agg_idx];
        let idiom_tag = if agg_spec.idiom == Idiom::Functional {
            0u8
        } else {
            1u8
        };
        let stack_key = (parent_cap_id, agg_spec.sem_id, idiom_tag);
        if self.compiled_stacked_keys.contains(&stack_key) {
            return Ok(None);
        }

        let parent_full = parent.full_pipeline_source.clone();
        let support = self
            .triple_counts
            .get(&[pre_idx, trn_idx, agg_idx])
            .copied()
            .unwrap_or(1);

        let id = self.capabilities.len();
        let name = format!("cap_{id}");
        let kind = CapKind::StackedWithAggregate {
            parent_cap_id,
            pre_idx,
            trn_idx,
            agg_idx,
        };
        let source = render_capability_source(&name, kind);
        let full_pipeline_source = format!("{parent_full}\n{source}");
        let sem_pair = kind.sem_pair();

        let cap = PythonCapability {
            id,
            name,
            kind,
            depth: parent.depth + 1,
            parent_cap_id: Some(parent_cap_id),
            source,
            full_pipeline_source,
            seam_sig: SeamSig::default(),
            ast_nodes: 0,
            sem_pair,
            support,
        };

        // Execute the underlying flat 3-stage pipeline to collect ground-truth outputs & seam sig.
        let inner_prog = PyProgram::new([pre_idx, trn_idx, agg_idx]);
        let trace = match worker.exec_outputs(&inner_prog.to_python_source(), probe_inputs)? {
            Ok(t) => t,
            Err(_) => return Ok(None),
        };
        let verify_tests: Vec<TestCase> = probe_inputs
            .iter()
            .zip(&trace.outputs)
            .map(|(inp, &exp)| TestCase {
                input: inp.clone(),
                expected: exp,
            })
            .collect();

        // Execute the stacked nested-call module (`cap_b` calling `cap_a`) inside /usr/bin/python3.
        let composed = cap.compose_module(0);
        let raw = worker.eval_source(&composed, &verify_tests, &AstConstraints::default(), None)?;
        if !raw.compile_ok || !raw.runtime_ok || raw.exact_hits != raw.total_tests {
            return Ok(None);
        }

        let mut verified = cap;
        verified.seam_sig = trace.seam1_sig;
        verified.ast_nodes = raw.ast_nodes;
        self.compiled_stacked_keys.insert(stack_key);
        self.capabilities.push(verified);
        Ok(Some(id))
    }

    /// Compile all recurring chunk pairs with recorded support `>= min_support` into verified helpers.
    ///
    /// Returns the number of newly compiled helpers.
    ///
    /// # Errors
    /// Returns an error if communicating with the Python worker fails.
    pub fn sleep_compile(
        &mut self,
        worker: &mut PythonWorker,
        min_support: usize,
        probe_inputs: &[Vec<i32>],
    ) -> Result<usize, PythonWorkerError> {
        let mut eligible: Vec<(CapKind, usize)> = self
            .pair_counts
            .iter()
            .filter_map(|(&kind, &cnt)| (cnt >= min_support).then_some((kind, cnt)))
            .collect();
        // Compile highest-support pairs first for better reuse ordering.
        eligible.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut compiled = 0usize;
        for (kind, _cnt) in eligible {
            if self.compile_explicit(worker, kind, probe_inputs)?.is_some() {
                compiled += 1;
            }
        }
        Ok(compiled)
    }

    /// Compile depth-2 stacked helpers when solved 3-stage programs repeatedly pair an existing
    /// depth-1 [`CapKind::PreTransform`] helper `cap_a` with a recurring `aggregate` chunk.
    ///
    /// Support is aggregated by `(parent_cap_id, agg_sem_id, agg_idiom)`, so both exact repeats
    /// and equivalent implementations of the same aggregate qualify. Returns the number of newly
    /// compiled depth-2 helpers.
    ///
    /// # Errors
    /// Returns an error if communicating with the Python worker fails.
    pub fn sleep_compile_stacked(
        &mut self,
        worker: &mut PythonWorker,
        min_support: usize,
        probe_inputs: &[Vec<i32>],
    ) -> Result<usize, PythonWorkerError> {
        let mut pre_to_cap: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        for cap in &self.capabilities {
            if cap.depth == 1 {
                if let CapKind::PreTransform { pre_idx, trn_idx } = cap.kind {
                    pre_to_cap.entry((pre_idx, trn_idx)).or_insert(cap.id);
                }
            }
        }
        if pre_to_cap.is_empty() {
            return Ok(0);
        }

        // Aggregate support across (parent_cap_id, agg_sem_id, agg_idiom), tracking best agg_idx.
        let mut agg_support: BTreeMap<(usize, &'static str, u8), (usize, usize)> = BTreeMap::new();
        for (&[pre_idx, trn_idx, agg_idx], &cnt) in &self.triple_counts {
            let Some(&parent_id) = pre_to_cap.get(&(pre_idx, trn_idx)) else {
                continue;
            };
            let agg_spec = AGGREGATE_LIB[agg_idx];
            let idiom_tag = if agg_spec.idiom == Idiom::Functional {
                0u8
            } else {
                1u8
            };
            let key = (parent_id, agg_spec.sem_id, idiom_tag);
            agg_support
                .entry(key)
                .and_modify(|(tot, _)| *tot += cnt)
                .or_insert((cnt, agg_idx));
        }

        let mut eligible: Vec<(usize, usize, usize)> = agg_support
            .into_iter()
            .filter_map(|((parent_id, _sem, _idiom), (tot, agg_idx))| {
                (tot >= min_support).then_some((parent_id, agg_idx, tot))
            })
            .collect();
        eligible.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

        let mut compiled = 0usize;
        for (parent_id, agg_idx, tot) in eligible {
            if let Some(new_id) =
                self.compile_stacked_explicit(worker, parent_id, agg_idx, probe_inputs)?
            {
                if let Some(cap) = self.capabilities.get_mut(new_id) {
                    cap.support = tot;
                }
                compiled += 1;
            }
        }
        Ok(compiled)
    }

    /// Synthesize a solution for `spec` using AST-compliant compiled helpers (trying depth-2
    /// stacked helpers first, then depth-1 pairs) before falling back to [`solve_real_code`].
    ///
    /// Every verification check (including transitive AST-ban compliance checks on helpers and
    /// their ancestors) is counted in `evals_used` via the live `PythonWorker`.
    ///
    /// # Errors
    /// Returns an error if communicating with the Python worker fails.
    pub fn solve_with_library(
        &self,
        worker: &mut PythonWorker,
        policy: &Mlp,
        spec: &RealCodeSpec,
        opts: SolverOptions,
        rng: &mut SplitMix64,
    ) -> Result<CapSolveOutcome, PythonWorkerError> {
        let start_evals = worker.eval_count();
        let (draft, probs) = predict_draft(policy, spec);

        // Try depth-2 stacked helpers first (1 eval per candidate), then depth-1 helpers.
        let mut order: Vec<usize> = (0..self.capabilities.len()).collect();
        order.sort_by(|&a, &b| {
            self.capabilities[b]
                .depth
                .cmp(&self.capabilities[a].depth)
                .then_with(|| a.cmp(&b))
        });

        for cap_id in order {
            if worker.eval_count() - start_evals >= opts.max_evals {
                break;
            }
            if !self.check_ast_compliance_transitive(worker, cap_id, &spec.constraints)? {
                continue;
            }
            let cap = &self.capabilities[cap_id];

            // Depth-2 stacked helpers already encode all 3 pipeline stages: check directly.
            if matches!(cap.kind, CapKind::StackedWithAggregate { .. }) {
                if worker.eval_count() - start_evals >= opts.max_evals {
                    break;
                }
                let src = cap.compose_module(0);
                let raw = worker.eval_source(&src, &spec.tests, &spec.constraints, None)?;
                let report = report_from_raw(raw, spec, opts.mode);
                if report.raw.compile_ok
                    && report.raw.runtime_ok
                    && report.raw.exact_hits == report.raw.total_tests
                    && report.raw.banned_hits == 0
                {
                    return Ok(CapSolveOutcome {
                        source: src,
                        report,
                        solved: true,
                        evals_used: worker.eval_count() - start_evals,
                        used_capability: Some(cap.id),
                        used_program: None,
                    });
                }
                continue;
            }

            let rem_slot = cap.remaining_slot();
            let reps = unique_sem_representatives(
                rem_slot,
                &probs[rem_slot],
                spec.style,
                &spec.constraints,
            );
            for rep_idx in reps {
                if worker.eval_count() - start_evals >= opts.max_evals {
                    break;
                }
                let src = cap.compose_module(rep_idx);
                let raw = worker.eval_source(&src, &spec.tests, &spec.constraints, None)?;
                let report = report_from_raw(raw, spec, opts.mode);
                if report.raw.compile_ok
                    && report.raw.runtime_ok
                    && report.raw.exact_hits == report.raw.total_tests
                {
                    if report.raw.banned_hits == 0 {
                        return Ok(CapSolveOutcome {
                            source: src,
                            report,
                            solved: true,
                            evals_used: worker.eval_count() - start_evals,
                            used_capability: Some(cap.id),
                            used_program: None,
                        });
                    }
                    // I/O passed; try semantic equivalents of the remaining slot to satisfy bans.
                    for eq_idx in equivalent_candidates(rem_slot, rep_idx) {
                        if worker.eval_count() - start_evals >= opts.max_evals {
                            break;
                        }
                        let eq_src = cap.compose_module(eq_idx);
                        let eq_raw =
                            worker.eval_source(&eq_src, &spec.tests, &spec.constraints, None)?;
                        let eq_rep = report_from_raw(eq_raw, spec, opts.mode);
                        if eq_rep.raw.compile_ok
                            && eq_rep.raw.runtime_ok
                            && eq_rep.raw.exact_hits == eq_rep.raw.total_tests
                            && eq_rep.raw.banned_hits == 0
                        {
                            return Ok(CapSolveOutcome {
                                source: eq_src,
                                report: eq_rep,
                                solved: true,
                                evals_used: worker.eval_count() - start_evals,
                                used_capability: Some(cap.id),
                                used_program: None,
                            });
                        }
                    }
                }
            }
        }

        // Fall back to standard solver with remaining eval budget.
        let used_so_far = worker.eval_count() - start_evals;
        let rem_budget = opts.max_evals.saturating_sub(used_so_far);
        if rem_budget == 0 {
            let src = draft.to_python_source();
            let raw = worker.eval_source(&src, &spec.tests, &spec.constraints, None)?;
            let report = report_from_raw(raw, spec, opts.mode);
            let solved = report.hard_pass();
            return Ok(CapSolveOutcome {
                source: src,
                report,
                solved,
                evals_used: worker.eval_count() - start_evals,
                used_capability: None,
                used_program: Some(draft),
            });
        }
        let mut fb_opts = opts;
        fb_opts.max_evals = rem_budget;
        let out = solve_real_code(worker, policy, spec, fb_opts, rng)?;
        Ok(CapSolveOutcome {
            source: out.program.to_python_source(),
            report: out.report,
            solved: out.solved,
            evals_used: worker.eval_count() - start_evals,
            used_capability: None,
            used_program: Some(out.program),
        })
    }
}

// =============================================================================
// Multi-Generation Open-Ended AZR Self-Play Loop (`SteppingStoneArchive`)
// =============================================================================

/// Orthogonal XOR mask separating per-generation holdout seeds from proposal seeds.
const HOLDOUT_SPLIT_XOR: u64 = 0x5EED_CAFE_B10C_0001;

/// Configuration for [`run_azr_open_ended_loop`].
#[derive(Clone, Debug)]
pub struct AzrOpenEndedConfig {
    /// Number of open-ended self-play generations to execute.
    pub generations: usize,
    /// Domain salt fed into [`rotating_holdout_seed`] for each generation.
    pub domain_salt: u64,
    /// Target number of newly proposed self-play tasks per generation.
    pub tasks_per_gen: usize,
    /// Maximum proposal attempts per generation.
    pub max_attempts_per_gen: usize,
    /// Minimum support required to compile depth-1 base helpers during Sleep.
    pub min_base_support: usize,
    /// Minimum support required to compile depth-2 stacked helpers during Sleep.
    pub min_stacked_support: usize,
    /// Number of unseen rotating holdout evaluation tasks per generation.
    pub holdout_tasks_per_gen: usize,
    /// Per-task Python evaluation budget during solve and holdout evaluation.
    pub max_evals_per_task: usize,
    /// Hidden width of the slow-loop [`Mlp`] policy.
    pub policy_hidden: usize,
}

impl Default for AzrOpenEndedConfig {
    fn default() -> Self {
        Self {
            generations: 3,
            domain_salt: HOLDOUT_DOMAIN_SYNTH,
            tasks_per_gen: 12,
            max_attempts_per_gen: 48,
            min_base_support: 2,
            min_stacked_support: 2,
            holdout_tasks_per_gen: 6,
            max_evals_per_task: 140,
            policy_hidden: 32,
        }
    }
}

/// Telemetry recorded for a single generation of [`run_azr_open_ended_loop`].
#[derive(Clone, Debug)]
pub struct AzrGenerationReport {
    pub generation: usize,
    pub proposal_seed: u64,
    pub holdout_seed: u64,
    pub proposed_count: usize,
    pub accepted_count: usize,
    pub solved_train_count: usize,
    pub base_compiled_new: usize,
    pub stacked_compiled_new: usize,
    pub total_capabilities: usize,
    pub total_depth2_capabilities: usize,
    pub baseline_pass_pct: f64,
    pub baseline_evals_per_ep: f64,
    pub lib_pass_pct: f64,
    pub lib_evals_per_ep: f64,
    pub cap_hits: usize,
    pub depth2_hits: usize,
    pub banned_violations: usize,
    pub composite_score: f64,
    /// Proposer-only curriculum `difficulty_scale` after this generation's zoom-lens update.
    pub difficulty_scale: f64,
    /// Mean Popoviciu frontier contrast across this generation's proposed tasks.
    pub mean_contrast: f64,
    pub archive_node_id: Option<u64>,
    pub parent_node_id: Option<u64>,
}

/// Full summary returned by [`run_azr_open_ended_loop`].
#[derive(Clone, Debug)]
pub struct AzrOpenEndedReport {
    pub generations: Vec<AzrGenerationReport>,
    pub archive: SteppingStoneArchive,
    pub library: PythonCapabilityLibrary,
    pub proposer_stats: AzrStats,
    pub total_python_evals: usize,
}

/// Run a multi-generation open-ended AZR self-play loop wired to [`SteppingStoneArchive`]
/// and [`rotating_holdout_seed`].
///
/// Each generation:
/// 1. Proposes fresh Deduction + Abduction/Induction tasks (plus compositional recombinations
///    of the agent's own accepted witnesses) using `rotating_holdout_seed(gen, domain_salt)`.
/// 2. Solves tasks and compiles both depth-1 base helpers and depth-2 stacked helpers during
///    Sleep, alongside EWC-regularized policy consolidation.
/// 3. Evaluates raw baseline vs. compiled library on a fresh rotating unseen holdout split and
///    records a validated [`SteppingStoneNode`] in [`SteppingStoneArchive`].
///
/// # Errors
/// Returns an error if communicating with the live Python worker fails.
pub fn run_azr_open_ended_loop(
    cfg: &AzrOpenEndedConfig,
) -> Result<AzrOpenEndedReport, PythonWorkerError> {
    let mut worker = PythonWorker::spawn()?;
    let mut proposer = AzrSelfPlayProposer::new();
    let mut lib = PythonCapabilityLibrary::new();
    let mut archive = SteppingStoneArchive::new(SteppingStoneConfig::default());

    let init_seed = rotating_holdout_seed(0, cfg.domain_salt);
    let mut init_rng = SplitMix64::new(init_seed);
    let base_policy = Mlp::new(
        &[PY_FEAT_DIM, cfg.policy_hidden, POLICY_OUT_DIM],
        &mut init_rng,
    );
    let mut policy = base_policy.clone();
    let mut replay: Vec<(RealCodeSpec, PyProgram)> = Vec::new();
    let mut replay_ranks: Vec<f64> = Vec::new();
    let mut discovered_witnesses: Vec<([usize; NUM_FUNCS], f64)> = Vec::new();
    let gov_cfg = ContrastGovernorConfig::default();
    let mut zoom_lens = AzrZoomLens::new(gov_cfg.clone());
    let mut u_ema = 0.0_f64;

    let solve_opts = SolverOptions {
        mode: VerifyMode::FullRegion,
        allow_repair: true,
        use_homeostat: true,
        max_evals: cfg.max_evals_per_task,
    };

    let mut gen_reports = Vec::with_capacity(cfg.generations);

    for generation in 0..cfg.generations {
        let prop_seed = rotating_holdout_seed(generation as u64, cfg.domain_salt);
        let holdout_seed =
            rotating_holdout_seed(generation as u64, cfg.domain_salt ^ HOLDOUT_SPLIT_XOR);
        let mut prop_rng = SplitMix64::new(prop_seed);
        let mut holdout_rng = SplitMix64::new(holdout_seed);
        let probe_inputs = sample_test_inputs(zoom_lens.proposed_test_count(5), &mut prop_rng);

        let before_stats = proposer.stats();

        // 1. Fresh zero-data Deduction + Abduction/Induction tasks from rotating proposal seed,
        //    modulated strictly on the proposer side by `zoom_lens`.
        let mut gen_tasks = proposer.propose_batch_with_zoom(
            &mut worker,
            cfg.tasks_per_gen,
            cfg.max_attempts_per_gen,
            &zoom_lens,
            &mut prop_rng,
        )?;
        for t in &gen_tasks {
            if !discovered_witnesses
                .iter()
                .any(|(w, _)| *w == t.witness.fn_idx)
            {
                discovered_witnesses.push((t.witness.fn_idx, 0.0));
            }
        }

        // Compositional self-play expansion over the highest frontier-contrast witnesses
        // (fresh rotating inputs, zero hardcoded templates) so recurring prefixes and
        // 3-stage programs accumulate empirical support across generations.
        if !discovered_witnesses.is_empty() {
            discovered_witnesses.sort_by(|a, b| b.1.total_cmp(&a.1));
            let anchor_count = discovered_witnesses.len().min(3);
            let anchors: Vec<[usize; NUM_FUNCS]> = discovered_witnesses
                .iter()
                .take(anchor_count)
                .map(|(w, _)| *w)
                .collect();
            let comp_test_count = zoom_lens.proposed_test_count(5);
            for anchor in anchors {
                // Vary aggregate on the same accepted (pre, trn) prefix for depth-1 support.
                let mut alt_agg = (prop_rng.next_u64() as usize) % NUM_CHOICES;
                if alt_agg == anchor[2] {
                    alt_agg = (alt_agg + 1) % NUM_CHOICES;
                }
                let variant_prefix = PyProgram::new([anchor[0], anchor[1], alt_agg]);
                let inputs_a = sample_test_inputs(comp_test_count, &mut prop_rng);
                if let Some(task) = proposer.evaluate_proposal(
                    &mut worker,
                    AzrTaskKind::Deduction,
                    &variant_prefix,
                    &inputs_a,
                    AstConstraints::default(),
                    PyStylePrior::FUNCTIONAL_CONCISE,
                )? {
                    gen_tasks.push(task);
                }

                // Revisit the accepted 3-stage program on fresh inputs for depth-2 stacking support.
                let repeat_prog = PyProgram::new(anchor);
                let inputs_b = sample_test_inputs(comp_test_count, &mut prop_rng);
                if let Some(task) = proposer.evaluate_proposal(
                    &mut worker,
                    AzrTaskKind::Deduction,
                    &repeat_prog,
                    &inputs_b,
                    AstConstraints::default(),
                    PyStylePrior::FUNCTIONAL_CONCISE,
                )? {
                    gen_tasks.push(task);
                }
            }
        }

        let after_stats = proposer.stats();
        let proposed_count = after_stats.proposed - before_stats.proposed;
        let accepted_count = after_stats.accepted - before_stats.accepted;

        // 2. Solve accepted self-play tasks, score frontier contrast for proposer ranking,
        //    and run Sleep compilation (depth-1 + depth-2).
        let mut solved_train_count = 0usize;
        let mut trivial_train_count = 0usize;
        let mut contrast_sum = 0.0_f64;
        for task in &gen_tasks {
            let outcome = lib.solve_with_library(
                &mut worker,
                &policy,
                &task.spec,
                solve_opts,
                &mut prop_rng,
            )?;
            let fast_score = if outcome.solved && outcome.evals_used <= 1 {
                1.0
            } else {
                0.0
            };
            let solve_score = if outcome.solved { 1.0 } else { 0.0 };
            let lineage_scores = [fast_score, solve_score];
            let task_contrast = azr_contrast_proposer_score(&lineage_scores);
            let task_rank = azr_proposer_rank_score(&lineage_scores);
            contrast_sum += task_contrast;
            if outcome.solved && outcome.evals_used <= 1 {
                trivial_train_count += 1;
            }
            if let Some(entry) = discovered_witnesses
                .iter_mut()
                .find(|(w, _)| *w == task.witness.fn_idx)
            {
                entry.1 = task_rank;
            }
            if outcome.solved {
                solved_train_count += 1;
                let solved_prog = outcome
                    .used_program
                    .clone()
                    .unwrap_or_else(|| task.witness.clone());
                lib.record_solved(&solved_prog);
                replay.push((task.spec.clone(), solved_prog));
                replay_ranks.push(task_rank);
            } else {
                // Grounded Deduction witnesses are interpreter-verified execution traces.
                lib.record_solved(&task.witness);
                replay.push((task.spec.clone(), task.witness.clone()));
                replay_ranks.push(task_rank);
            }
        }

        let n_t = gen_tasks.len().max(1) as f64;
        let mean_pass_rate = solved_train_count as f64 / n_t;
        let s_sat = trivial_train_count as f64 / n_t;
        let mean_contrast = if gen_tasks.is_empty() {
            0.0
        } else {
            contrast_sum / (gen_tasks.len() as f64)
        };
        let reject_rate = if proposed_count == 0 {
            0.0
        } else {
            1.0 - (accepted_count as f64 / proposed_count as f64)
        };
        let u_inst = (0.5 * reject_rate + 0.5 * (1.0 - mean_pass_rate)).clamp(0.0, 1.0);
        u_ema = ((1.0 - gov_cfg.alpha_u) * u_ema + gov_cfg.alpha_u * u_inst).clamp(0.0, 1.0);
        let difficulty_scale = zoom_lens.update(mean_pass_rate, s_sat, u_ema);

        let base_compiled_new =
            lib.sleep_compile(&mut worker, cfg.min_base_support, &probe_inputs)?;
        let stacked_compiled_new =
            lib.sleep_compile_stacked(&mut worker, cfg.min_stacked_support, &probe_inputs)?;

        if !replay.is_empty() {
            // Prioritize frontier-splitting tasks (contrast -> 1.0) over trivial/impossible ones.
            let mut order: Vec<usize> = (0..replay.len()).collect();
            order.sort_by(|&a, &b| replay_ranks[b].total_cmp(&replay_ranks[a]));
            let prioritized: Vec<(RealCodeSpec, PyProgram)> = order
                .into_iter()
                .take(24)
                .map(|idx| replay[idx].clone())
                .collect();
            train_policy_batch(&mut policy, &prioritized, 24, 0.012, 0.5);
            consolidate_policy_ewc(&mut policy, &prioritized, 0.6);
        }

        // 3. Build a fresh rotating unseen holdout split (Baseline vs. Compiled Library).
        let pre_prefixes: Vec<(usize, usize)> = lib
            .capabilities()
            .iter()
            .filter_map(|c| {
                if c.depth == 1 {
                    if let CapKind::PreTransform { pre_idx, trn_idx } = c.kind {
                        return Some((pre_idx, trn_idx));
                    }
                }
                None
            })
            .collect();
        let seen_triples: BTreeSet<[usize; NUM_FUNCS]> =
            replay.iter().map(|(_, p)| p.fn_idx).collect();

        let mut holdout_specs = Vec::with_capacity(cfg.holdout_tasks_per_gen);
        for h_idx in 0..cfg.holdout_tasks_per_gen {
            let tmpl = if !pre_prefixes.is_empty() {
                let (pre_idx, trn_idx) = pre_prefixes[h_idx % pre_prefixes.len()];
                let mut agg_idx = (holdout_rng.next_u64() as usize) % NUM_CHOICES;
                // Pick an unseen aggregate stage when available so holdout tests generalization.
                for step in 0..NUM_CHOICES {
                    let cand = (agg_idx + step) % NUM_CHOICES;
                    if !seen_triples.contains(&[pre_idx, trn_idx, cand]) {
                        agg_idx = cand;
                        break;
                    }
                }
                [pre_idx, trn_idx, agg_idx]
            } else {
                [
                    (holdout_rng.next_u64() as usize) % NUM_CHOICES,
                    (holdout_rng.next_u64() as usize) % NUM_CHOICES,
                    (holdout_rng.next_u64() as usize) % NUM_CHOICES,
                ]
            };
            let (spec, _) = make_spec_from_template(
                &mut worker,
                tmpl,
                PyStylePrior::FUNCTIONAL_CONCISE,
                AstConstraints::default(),
                "azr_holdout",
                &mut holdout_rng,
            )?;
            holdout_specs.push(spec);
        }

        let mut base_solved = 0usize;
        let mut base_evals = 0usize;
        for spec in &holdout_specs {
            let out = solve_real_code(
                &mut worker,
                &base_policy,
                spec,
                solve_opts,
                &mut holdout_rng,
            )?;
            base_evals += out.evals_used;
            if out.solved {
                base_solved += 1;
            }
        }

        let mut lib_solved = 0usize;
        let mut lib_evals = 0usize;
        let mut cap_hits = 0usize;
        let mut depth2_hits = 0usize;
        let mut banned_violations = 0usize;
        for spec in &holdout_specs {
            let out =
                lib.solve_with_library(&mut worker, &policy, spec, solve_opts, &mut holdout_rng)?;
            lib_evals += out.evals_used;
            if out.solved {
                lib_solved += 1;
                if let Some(cid) = out.used_capability {
                    cap_hits += 1;
                    if lib.capabilities().get(cid).is_some_and(|c| c.depth >= 2) {
                        depth2_hits += 1;
                    }
                }
                if out.report.raw.banned_hits > 0 {
                    banned_violations += out.report.raw.banned_hits;
                }
            }
        }

        let n_h = holdout_specs.len().max(1) as f64;
        let baseline_pass_pct = 100.0 * (base_solved as f64 / n_h);
        let baseline_evals_per_ep = base_evals as f64 / n_h;
        let lib_pass_pct = 100.0 * (lib_solved as f64 / n_h);
        let lib_evals_per_ep = lib_evals as f64 / n_h;
        let eff_norm =
            (1.0 - lib_evals_per_ep / (cfg.max_evals_per_task.max(1) as f64)).clamp(0.0, 1.0);
        let composite_score = (0.70 * lib_pass_pct + 30.0 * eff_norm).clamp(0.0, 100.0);
        let safety_gate_passed = banned_violations == 0;

        let parent_node_id = if generation == 0 {
            None
        } else {
            archive.select_parent(&mut prop_rng).map(|n| n.id)
        };
        let candidate_id = (generation as u64) + 1;
        let node = SteppingStoneNode {
            id: candidate_id,
            parent_id: parent_node_id,
            generation: generation as u64,
            composite_score,
            safety_gate_passed,
            behavior_sig: [
                lib_pass_pct / 100.0,
                (lib.len() as f64 / 12.0).clamp(0.0, 1.0),
                (lib.depth2_count() as f64 / 6.0).clamp(0.0, 1.0),
                eff_norm,
            ],
            children_count: 0,
            label: format!("azr-gen-{generation}"),
        };
        let archive_node_id = archive.insert(node).ok();

        gen_reports.push(AzrGenerationReport {
            generation,
            proposal_seed: prop_seed,
            holdout_seed,
            proposed_count,
            accepted_count,
            solved_train_count,
            base_compiled_new,
            stacked_compiled_new,
            total_capabilities: lib.len(),
            total_depth2_capabilities: lib.depth2_count(),
            baseline_pass_pct,
            baseline_evals_per_ep,
            lib_pass_pct,
            lib_evals_per_ep,
            cap_hits,
            depth2_hits,
            banned_violations,
            composite_score,
            difficulty_scale,
            mean_contrast,
            archive_node_id,
            parent_node_id,
        });
    }

    Ok(AzrOpenEndedReport {
        generations: gen_reports,
        archive,
        library: lib,
        proposer_stats: proposer.stats(),
        total_python_evals: worker.eval_count(),
    })
}

/// Format a human-readable summary table for [`AzrOpenEndedReport`].
#[must_use]
pub fn format_azr_open_ended_report(report: &AzrOpenEndedReport) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "=== Multi-Generation Open-Ended AZR Loop ({} gens, {} python3 evals, {} archive nodes) ===\n",
        report.generations.len(),
        report.total_python_evals,
        report.archive.len(),
    ));
    out.push_str(&format!(
        "{:>3} | {:>16} | {:>16} | {:>7} | {:>9} | {:>12} | {:>12} | {:>7} | {:>8} | {:>7} | {:>9}\n",
        "Gen",
        "PropSeed",
        "HoldoutSeed",
        "Acc/Prp",
        "New D1/D2",
        "BasePass/Ev",
        "LibPass/Ev",
        "d_scale",
        "Contrast",
        "Score",
        "Node<-Par"
    ));
    out.push_str(&"-".repeat(138));
    out.push('\n');
    for g in &report.generations {
        let node_str = match (g.archive_node_id, g.parent_node_id) {
            (Some(id), Some(pid)) => format!("{id}<-{pid}"),
            (Some(id), None) => format!("{id}<-root"),
            (None, _) => "rejected".to_string(),
        };
        out.push_str(&format!(
            "{:>3} | {:#016x} | {:#016x} | {:>3}/{:<3} | {:>4}/{:<4} | {:>4.0}%/{:>5.1} | {:>4.0}%/{:>5.1} | {:>7.3} | {:>8.3} | {:>7.2} | {:>9}\n",
            g.generation,
            g.proposal_seed,
            g.holdout_seed,
            g.accepted_count,
            g.proposed_count,
            g.base_compiled_new,
            g.stacked_compiled_new,
            g.baseline_pass_pct,
            g.baseline_evals_per_ep,
            g.lib_pass_pct,
            g.lib_evals_per_ep,
            g.difficulty_scale,
            g.mean_contrast,
            g.composite_score,
            node_str,
        ));
    }
    let stats = report.proposer_stats;
    out.push_str(&format!(
        "Proposer: proposed={} accepted={} ({:.1}%) | Library: total={} (depth2={}) | Archive best={:.2}\n",
        stats.proposed,
        stats.accepted,
        100.0 * stats.acceptance_rate(),
        report.library.len(),
        report.library.depth2_count(),
        report.archive.best().map_or(0.0, |n| n.composite_score),
    ));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_yields_over_100k_real_python_programs() {
        assert_eq!(PREPROCESS_LIB.len(), 50);
        assert_eq!(TRANSFORM_LIB.len(), 50);
        assert_eq!(AGGREGATE_LIB.len(), 50);
        const {
            assert!(SEARCH_SPACE_SIZE > 100_000);
        }
    }

    #[test]
    fn all_150_python_chunks_compile_and_match_reference() {
        let mut worker = PythonWorker::spawn().expect("spawn python3");
        let inputs = [vec![-3, 0, 2, 5, -1], vec![4, 1, 1, -2], vec![2, -4, 3]];

        // Verify every preprocess chunk paired with identity transform + sum_all.
        for (i, spec) in PREPROCESS_LIB.iter().enumerate() {
            let prog = PyProgram::new([i, 0, 0]);
            let tests: Vec<TestCase> = inputs
                .iter()
                .map(|x| TestCase {
                    input: x.clone(),
                    expected: ref_exec_pipeline([i, 0, 0], x),
                })
                .collect();
            let ev = worker
                .eval_source(
                    &prog.to_python_source(),
                    &tests,
                    &AstConstraints::default(),
                    None,
                )
                .expect("eval preprocess");
            assert!(
                ev.compile_ok && ev.runtime_ok && ev.exact_hits == ev.total_tests,
                "preprocess[{i}] ({}) failed: {ev:?}\n{}",
                spec.sem_id,
                prog.to_python_source()
            );
        }

        // Verify every transform chunk paired with identity preprocess + sum_all.
        for (i, spec) in TRANSFORM_LIB.iter().enumerate() {
            let prog = PyProgram::new([0, i, 0]);
            let tests: Vec<TestCase> = inputs
                .iter()
                .map(|x| TestCase {
                    input: x.clone(),
                    expected: ref_exec_pipeline([0, i, 0], x),
                })
                .collect();
            let ev = worker
                .eval_source(
                    &prog.to_python_source(),
                    &tests,
                    &AstConstraints::default(),
                    None,
                )
                .expect("eval transform");
            assert!(
                ev.compile_ok && ev.runtime_ok && ev.exact_hits == ev.total_tests,
                "transform[{i}] ({}) failed: {ev:?}\n{}",
                spec.sem_id,
                prog.to_python_source()
            );
        }

        // Verify every aggregate chunk paired with identity preprocess + identity transform.
        for (i, spec) in AGGREGATE_LIB.iter().enumerate() {
            let prog = PyProgram::new([0, 0, i]);
            let tests: Vec<TestCase> = inputs
                .iter()
                .map(|x| TestCase {
                    input: x.clone(),
                    expected: ref_exec_pipeline([0, 0, i], x),
                })
                .collect();
            let ev = worker
                .eval_source(
                    &prog.to_python_source(),
                    &tests,
                    &AstConstraints::default(),
                    None,
                )
                .expect("eval aggregate");
            assert!(
                ev.compile_ok && ev.runtime_ok && ev.exact_hits == ev.total_tests,
                "aggregate[{i}] ({}) failed: {ev:?}\n{}",
                spec.sem_id,
                prog.to_python_source()
            );
        }
    }

    #[test]
    fn python_worker_detects_syntax_error_and_ast_bans() {
        let mut worker = PythonWorker::spawn().expect("spawn python3");
        let tests = vec![TestCase {
            input: vec![3, 1, 2],
            expected: 6,
        }];
        let bad = worker
            .eval_source(
                "def solve(xs)\n  return 0",
                &tests,
                &AstConstraints::default(),
                None,
            )
            .expect("eval syntax error");
        assert!(!bad.compile_ok, "expected SyntaxError detection");
        assert_eq!(bad.err_kind, "SyntaxError");

        // Program using sorted() and for loop: banned builtin + banned ast.For detected.
        let prog = PyProgram::new([22, 0, 2]); // sorted(xs) + identity + for-loop sum
        let constraints = AstConstraints {
            banned_builtins: vec!["sorted"],
            banned_ast: vec!["For"],
            max_ast_nodes: Some(30),
        };
        let ev = worker
            .eval_source(&prog.to_python_source(), &tests, &constraints, None)
            .expect("eval banned");
        assert!(ev.compile_ok && ev.runtime_ok);
        assert!(
            ev.banned_hits >= 3,
            "expected sorted+For+budget hits, got {}",
            ev.banned_hits
        );
        assert_eq!(ev.fn_banned[0], 1, "preprocess should be blamed for sorted");
        assert_eq!(ev.fn_banned[2], 1, "aggregate should be blamed for For");
    }

    #[test]
    fn live_seam_contract_detects_intermediate_mismatch() {
        let mut worker = PythonWorker::spawn().expect("spawn python3");
        let tests = vec![TestCase {
            input: vec![-2, 4, -1, 3],
            expected: 6,
        }];
        let prog_a = PyProgram::new([2, 0, 0]); // filter_nonneg -> identity -> sum_all
        let ev_a = worker
            .eval_source(
                &prog_a.to_python_source(),
                &tests,
                &AstConstraints::default(),
                None,
            )
            .expect("eval a");
        // Same contract checked against negate preprocess must show substantial seam0 error.
        let prog_b = PyProgram::new([20, 0, 0]); // negate -> identity -> sum_all
        let ev_b = worker
            .eval_source(
                &prog_b.to_python_source(),
                &tests,
                &AstConstraints::default(),
                Some((ev_a.seam0_sig, ev_a.seam1_sig)),
            )
            .expect("eval b");
        assert!(
            ev_b.seam0_err > SEAM_TOL,
            "expected seam mismatch > {SEAM_TOL}, got {}",
            ev_b.seam0_err
        );
    }

    #[test]
    fn contrasting_functional_and_imperative_programs_pass_same_tests() {
        let mut worker = PythonWorker::spawn().expect("spawn python3");
        let tests = vec![
            TestCase {
                input: vec![-3, 0, 2, 5],
                expected: 14,
            },
            TestCase {
                input: vec![1, -1, 4],
                expected: 10,
            },
            TestCase {
                input: vec![-2, -4],
                expected: 0,
            },
        ];
        // filter_nonneg -> double -> sum_all
        let func_prog = PyProgram::new([2, 2, 0]);
        let imp_prog = PyProgram::new([4, 3, 2]);
        let ev_f = worker
            .eval_source(
                &func_prog.to_python_source(),
                &tests,
                &AstConstraints::default(),
                None,
            )
            .expect("eval func");
        let ev_i = worker
            .eval_source(
                &imp_prog.to_python_source(),
                &tests,
                &AstConstraints::default(),
                None,
            )
            .expect("eval imp");
        assert_eq!(ev_f.exact_hits, ev_f.total_tests);
        assert_eq!(ev_i.exact_hits, ev_i.total_tests);
        assert!(
            ev_f.func_score > 0.85 && ev_i.func_score < 0.15,
            "expected clear AST style contrast: func={}, imp={}",
            ev_f.func_score,
            ev_i.func_score
        );
        assert_ne!(ev_f.ast_nodes, ev_i.ast_nodes);
    }

    #[test]
    fn homeostat_honestly_defers_on_contradictory_spec() {
        let mut worker = PythonWorker::spawn().expect("spawn python3");
        let mut rng = SplitMix64::new(42);
        let policy = Mlp::new(&[PY_FEAT_DIM, 32, POLICY_OUT_DIM], &mut rng);
        let spec = RealCodeSpec {
            tests: vec![
                TestCase {
                    input: vec![1, 2, 3],
                    expected: 6,
                },
                TestCase {
                    input: vec![1, 2, 3],
                    expected: -50,
                },
            ],
            constraints: AstConstraints::default(),
            style: PyStylePrior::NEUTRAL,
            is_impossible: true,
            tag: "test_contra",
        };
        let opts = SolverOptions {
            mode: VerifyMode::FullRegion,
            allow_repair: true,
            use_homeostat: true,
            max_evals: 120,
        };
        let out = solve_real_code(&mut worker, &policy, &spec, opts, &mut rng).expect("solve");
        assert!(!out.solved);
        assert!(out.deferred, "expected honest Homeostat deferral");
        assert!(
            out.evals_used < opts.max_evals,
            "should stop early on deferral"
        );
    }

    #[test]
    fn wake_sleep_consolidation_improves_draft0_accuracy() {
        let mut worker = PythonWorker::spawn().expect("spawn python3");
        let mut rng = SplitMix64::new(99);
        let mut policy = Mlp::new(&[PY_FEAT_DIM, 32, POLICY_OUT_DIM], &mut rng);
        let (spec, prog) = make_spec_from_template(
            &mut worker,
            [2, 2, 0],
            PyStylePrior::FUNCTIONAL_CONCISE,
            AstConstraints::default(),
            "ws_test",
            &mut rng,
        )
        .expect("build spec");
        let before = evaluate_py_program(
            &mut worker,
            &predict_draft(&policy, &spec).0,
            &spec,
            VerifyMode::IoOnly,
        )
        .expect("eval before");
        train_policy_batch(&mut policy, &[(spec.clone(), prog.clone())], 120, 0.02, 0.0);
        consolidate_policy_ewc(&mut policy, &[(spec.clone(), prog)], 0.5);
        let after = evaluate_py_program(
            &mut worker,
            &predict_draft(&policy, &spec).0,
            &spec,
            VerifyMode::IoOnly,
        )
        .expect("eval after");
        assert!(
            after.v_test <= before.v_test && after.raw.exact_hits == after.raw.total_tests,
            "expected Wake/Sleep to consolidate exact draft0: before={}, after={}",
            before.v_test,
            after.v_test
        );
    }

    #[test]
    fn mini_ablation_runs_end_to_end_with_real_python() {
        let cfg = RealCodeBenchConfig {
            canonical_demos: 6,
            online_train_episodes: 6,
            test_episodes: 4,
            ood_banned_episodes: 4,
            style_pairs: 2,
            impossible_episodes: 2,
            max_py_evals: 40,
            policy_hidden: 24,
            ..RealCodeBenchConfig::default()
        };
        let (rows, total_evals) = run_real_code_ablation(&cfg).expect("ablation");
        assert_eq!(rows.len(), 4);
        assert!(total_evals > 10);
        let table = format_real_code_table(&rows, total_evals);
        assert!(table.contains("C4 +Homeostat, Wake/Sleep & Mut."));
    }

    #[test]
    fn azr_self_play_proposes_verified_nontrivial_tasks_and_filters_bad_ones() {
        let mut worker = PythonWorker::spawn().expect("spawn python3");
        let mut proposer = AzrSelfPlayProposer::new();
        let mut rng = SplitMix64::new(2026_0505);
        let inputs = vec![
            vec![-3, 1, 2, 4],
            vec![0, -2, 5],
            vec![2, 3, -1, 6],
            vec![-4, -1, 3, 2],
        ];

        // Broken syntax must be rejected as crash.
        let ok = proposer
            .filter_raw_source(&mut worker, "def solve(xs)\n  return 1", &inputs)
            .expect("filter syntax error");
        assert!(!ok, "syntax error must be rejected");
        assert_eq!(proposer.stats().rejected_crash, 1);

        // Constant output must be rejected as trivial.
        let const_src = "def preprocess(xs):\n    return xs[:]\ndef transform(xs):\n    return [0 for _ in xs]\ndef aggregate(xs):\n    return sum(xs)\ndef solve(xs):\n    return aggregate(transform(preprocess(xs)))\n";
        let ok = proposer
            .filter_raw_source(&mut worker, const_src, &inputs)
            .expect("filter constant");
        assert!(!ok, "constant output must be rejected");
        assert_eq!(proposer.stats().rejected_trivial, 1);

        // Identity sum must be rejected as trivial.
        let id_prog = PyProgram::new([0, 0, 0]);
        let res = proposer
            .evaluate_proposal(
                &mut worker,
                AzrTaskKind::Deduction,
                &id_prog,
                &inputs,
                AstConstraints::default(),
                PyStylePrior::NEUTRAL,
            )
            .expect("filter identity");
        assert!(res.is_none(), "identity->identity must be rejected");
        assert_eq!(proposer.stats().rejected_trivial, 2);

        // Valid non-trivial deduction task must be accepted and verified in Python.
        let valid_prog = PyProgram::new([2, 2, 0]); // filter_nonneg -> double -> sum_all
        let first = proposer
            .evaluate_proposal(
                &mut worker,
                AzrTaskKind::Deduction,
                &valid_prog,
                &inputs,
                AstConstraints::default(),
                PyStylePrior::FUNCTIONAL_CONCISE,
            )
            .expect("propose valid");
        let task = first.expect("valid non-trivial task should be accepted");
        assert_eq!(task.kind, AzrTaskKind::Deduction);
        let ev = worker
            .eval_source(
                &valid_prog.to_python_source(),
                &task.spec.tests,
                &task.spec.constraints,
                Some(task.expected_seams),
            )
            .expect("verify accepted task");
        assert_eq!(ev.exact_hits, ev.total_tests);
        assert!(0.5 * (ev.seam0_err + ev.seam1_err) <= SEAM_TOL);

        // Duplicate signature must be rejected.
        let dup = proposer
            .evaluate_proposal(
                &mut worker,
                AzrTaskKind::Deduction,
                &valid_prog,
                &inputs,
                AstConstraints::default(),
                PyStylePrior::FUNCTIONAL_CONCISE,
            )
            .expect("propose dup");
        assert!(dup.is_none(), "duplicate mastered task must be rejected");
        assert_eq!(proposer.stats().rejected_duplicate, 1);

        // Zero-data batch proposal produces real verified Deduction + Abduction/Induction tasks.
        let batch = proposer
            .propose_batch(&mut worker, 6, 40, &mut rng)
            .expect("propose batch");
        assert!(
            batch.len() >= 4,
            "expected >=4 verified self-play tasks, got {} (stats={:?})",
            batch.len(),
            proposer.stats()
        );
        for t in &batch {
            let task_inputs: Vec<Vec<i32>> =
                t.spec.tests.iter().map(|tc| tc.input.clone()).collect();
            assert!(!is_trivial_io(&task_inputs, &t.outputs));
            if t.kind == AzrTaskKind::Deduction {
                let check = worker
                    .eval_source(
                        &t.witness.to_python_source(),
                        &t.spec.tests,
                        &t.spec.constraints,
                        Some(t.expected_seams),
                    )
                    .expect("verify batch deduction");
                assert_eq!(check.exact_hits, check.total_tests);
            } else {
                let alt = find_distinct_valid_solution(
                    &mut worker,
                    &t.witness,
                    &t.spec.tests,
                    &t.spec.constraints,
                    t.expected_seams,
                )
                .expect("find alt")
                .expect("abduction task must have a distinct valid solution");
                assert!(
                    verify_abduction_solution(&mut worker, t, &alt).expect("verify abduction"),
                    "abduction solution failed verification"
                );
            }
        }
        eprintln!(
            "[AZR] stats={:?} accept_rate={:.1}%",
            proposer.stats(),
            proposer.stats().acceptance_rate() * 100.0
        );
    }

    #[test]
    fn capability_library_respects_ast_constraints_and_never_bypasses_bans() {
        let mut worker = PythonWorker::spawn().expect("spawn python3");
        let probe_inputs = vec![vec![-3, 0, 2, 5], vec![4, -1, 1, -2], vec![2, -4, 3]];
        let mut lib = PythonCapabilityLibrary::new();

        // Compile helper containing `sorted()` (preprocess[22] = sort_asc, transform[8] = add_1).
        let sort_id = lib
            .compile_explicit(
                &mut worker,
                CapKind::PreTransform {
                    pre_idx: 22,
                    trn_idx: 8,
                },
                &probe_inputs,
            )
            .expect("compile sorted helper")
            .expect("helper should compile cleanly");
        // Compile helper containing `for` loop (preprocess[4] = filter_nonneg imp, transform[2] = double).
        let for_id = lib
            .compile_explicit(
                &mut worker,
                CapKind::PreTransform {
                    pre_idx: 4,
                    trn_idx: 2,
                },
                &probe_inputs,
            )
            .expect("compile for helper")
            .expect("for helper should compile cleanly");
        // Compile clean comprehension helper (preprocess[2] = filter_nonneg func, transform[2] = double).
        let comp_id = lib
            .compile_explicit(
                &mut worker,
                CapKind::PreTransform {
                    pre_idx: 2,
                    trn_idx: 2,
                },
                &probe_inputs,
            )
            .expect("compile comp helper")
            .expect("comp helper should compile cleanly");

        let ban_sorted = AstConstraints {
            banned_builtins: vec!["sorted"],
            banned_ast: vec![],
            max_ast_nodes: None,
        };
        let ban_for = AstConstraints {
            banned_builtins: vec![],
            banned_ast: vec!["For"],
            max_ast_nodes: None,
        };

        assert!(
            !lib.capabilities()[sort_id]
                .check_ast_compliance(&mut worker, &ban_sorted)
                .expect("check sorted ban"),
            "helper using sorted() must be rejected when sorted is banned"
        );
        assert!(
            !lib.capabilities()[for_id]
                .check_ast_compliance(&mut worker, &ban_for)
                .expect("check For ban"),
            "helper using For must be rejected when For is banned"
        );
        assert!(
            lib.capabilities()[comp_id]
                .check_ast_compliance(&mut worker, &ban_for)
                .expect("check comp under For ban"),
            "comprehension helper must remain compliant under For ban"
        );

        // Even if someone forces the banned helper into a composed module, PythonWorker catches it.
        let forced = lib.capabilities()[sort_id].compose_module(0);
        let tests = vec![TestCase {
            input: vec![3, -1, 2],
            expected: 7,
        }];
        let ev = worker
            .eval_source(&forced, &tests, &ban_sorted, None)
            .expect("eval forced");
        assert!(
            ev.banned_hits > 0,
            "PythonWorker must catch banned builtin inside compiled helper body"
        );

        // Compile a TransformAggregate helper (double -> sum_all) and confirm end-to-end execution.
        let ta_id = lib
            .compile_explicit(
                &mut worker,
                CapKind::TransformAggregate {
                    trn_idx: 2,
                    agg_idx: 0,
                },
                &probe_inputs,
            )
            .expect("compile TransformAggregate")
            .expect("TransformAggregate should compile cleanly");
        let ta_src = lib.capabilities()[ta_id].compose_module(2); // filter_nonneg -> double -> sum_all
        let ta_tests = vec![
            TestCase {
                input: vec![-3, 0, 2, 5],
                expected: 14,
            },
            TestCase {
                input: vec![1, -1, 4],
                expected: 10,
            },
        ];
        let ta_ev = worker
            .eval_source(&ta_src, &ta_tests, &AstConstraints::default(), None)
            .expect("eval TransformAggregate");
        assert!(
            ta_ev.compile_ok && ta_ev.runtime_ok && ta_ev.exact_hits == ta_ev.total_tests,
            "TransformAggregate helper failed: {ta_ev:?}"
        );

        // Under `For` ban, solve_with_library must skip `for_id` and succeed with `comp_id`.
        let mut rng = SplitMix64::new(1234);
        let policy = Mlp::new(&[PY_FEAT_DIM, 32, POLICY_OUT_DIM], &mut rng);
        let spec = RealCodeSpec {
            tests: ta_tests,
            constraints: ban_for,
            style: PyStylePrior::FUNCTIONAL_CONCISE,
            is_impossible: false,
            tag: "for_ban_cap",
        };
        let out = lib
            .solve_with_library(
                &mut worker,
                &policy,
                &spec,
                SolverOptions {
                    mode: VerifyMode::FullRegion,
                    allow_repair: true,
                    use_homeostat: true,
                    max_evals: 80,
                },
                &mut rng,
            )
            .expect("solve under For ban");
        assert!(out.solved && out.report.raw.banned_hits == 0);
        assert_eq!(
            out.used_capability,
            Some(comp_id),
            "solver must select AST-compliant comprehension helper instead of banned For helper"
        );
    }

    #[test]
    fn capability_library_reduces_python_evals_on_held_out_tasks() {
        let mut worker = PythonWorker::spawn().expect("spawn python3");
        let mut rng = SplitMix64::new(777);
        let probe_inputs = sample_test_inputs(5, &mut rng);

        // Fresh untrained policy for an honest baseline vs. compiled-library comparison.
        let policy = Mlp::new(&[PY_FEAT_DIM, 32, POLICY_OUT_DIM], &mut rng);

        // Sleep observes recurring (preprocess, transform) and (transform, aggregate) pairs
        // across prior solved tasks (each pair seen >= 2 times).
        let mut lib = PythonCapabilityLibrary::new();
        let solved_history = [
            [2, 2, 0],    // filter_nonneg -> double -> sum_all
            [2, 2, 4],    // filter_nonneg -> double -> max_val
            [5, 6, 0],    // filter_pos -> square -> sum_all
            [5, 6, 8],    // filter_pos -> square -> min_val
            [14, 24, 4],  // abs_vals -> sort_asc -> max_val
            [14, 24, 12], // abs_vals -> sort_asc -> range_span
        ];
        for tmpl in solved_history {
            lib.record_solved(&PyProgram::new(tmpl));
        }
        let n_compiled = lib
            .sleep_compile(&mut worker, 2, &probe_inputs)
            .expect("sleep compile");
        assert_eq!(n_compiled, 3, "expected 3 compiled PreTransform helpers");

        // Held-out multi-stage tasks combine recurring compiled prefixes with UNSEEN 3rd stages.
        let held_out_tmpls: [[usize; NUM_FUNCS]; 5] = [
            [2, 2, 22],   // filter_nonneg -> double -> count_pos
            [5, 6, 16],   // filter_pos -> square -> sum_pos
            [14, 24, 16], // abs_vals -> sort_asc -> sum_pos
            [2, 2, 48],   // filter_nonneg -> double -> weighted_sum
            [5, 6, 31],   // filter_pos -> square -> sum_squares
        ];
        let mut held_out_specs = Vec::with_capacity(held_out_tmpls.len());
        for tmpl in held_out_tmpls {
            let (spec, _) = make_spec_from_template(
                &mut worker,
                tmpl,
                PyStylePrior::FUNCTIONAL_CONCISE,
                AstConstraints::default(),
                "held_out_cap",
                &mut rng,
            )
            .expect("build held-out spec");
            held_out_specs.push(spec);
        }

        let opts = SolverOptions {
            mode: VerifyMode::FullRegion,
            allow_repair: true,
            use_homeostat: true,
            max_evals: 160,
        };

        let mut base_evals = 0usize;
        let mut base_solved = 0usize;
        for spec in &held_out_specs {
            let out = solve_real_code(&mut worker, &policy, spec, opts, &mut rng)
                .expect("baseline solve");
            base_evals += out.evals_used;
            if out.solved {
                base_solved += 1;
            }
        }

        let mut lib_evals = 0usize;
        let mut lib_solved = 0usize;
        let mut cap_hits = 0usize;
        for spec in &held_out_specs {
            let out = lib
                .solve_with_library(&mut worker, &policy, spec, opts, &mut rng)
                .expect("library solve");
            lib_evals += out.evals_used;
            if out.solved {
                lib_solved += 1;
                if out.used_capability.is_some() {
                    cap_hits += 1;
                }
            }
        }

        assert_eq!(
            lib_solved,
            held_out_specs.len(),
            "library should solve all held-out tasks (solved {lib_solved}/{}, base {base_solved}/{})",
            held_out_specs.len(),
            held_out_specs.len()
        );
        assert!(
            cap_hits == held_out_specs.len(),
            "expected compiled helpers to solve all held-out tasks, got {cap_hits}/{}",
            held_out_specs.len()
        );
        assert!(
            lib_evals < base_evals,
            "expected library to cut Python evals vs baseline: lib_evals={lib_evals}, base_evals={base_evals} (base_solved={base_solved}/{})",
            held_out_specs.len()
        );
        eprintln!(
            "[AZR+CapLib] held_out={} base_solved={base_solved} base_evals={base_evals} lib_solved={lib_solved} lib_evals={lib_evals} cap_hits={cap_hits}",
            held_out_specs.len()
        );
    }

    #[test]
    fn stacked_depth2_helper_executes_nested_call_and_enforces_transitive_bans() {
        let mut worker = PythonWorker::spawn().expect("spawn python3");
        let probe_inputs = vec![vec![-3, 0, 2, 5], vec![4, -1, 1, -2], vec![2, -4, 3]];
        let mut lib = PythonCapabilityLibrary::new();

        // 1. Clean depth-1 PreTransform helper (filter_nonneg -> double) + recurring aggregate (sum_all).
        let clean_prog = PyProgram::new([2, 2, 0]);
        lib.record_solved(&clean_prog);
        lib.record_solved(&clean_prog);
        let base_compiled = lib
            .sleep_compile(&mut worker, 2, &probe_inputs)
            .expect("sleep compile depth-1");
        assert!(base_compiled >= 1);

        let stacked_compiled = lib
            .sleep_compile_stacked(&mut worker, 2, &probe_inputs)
            .expect("sleep compile depth-2");
        assert_eq!(stacked_compiled, 1, "expected 1 stacked depth-2 helper");

        let cap_b = lib
            .capabilities()
            .iter()
            .find(|c| c.depth == 2)
            .expect("depth-2 helper present");
        let cap_b_id = cap_b.id;
        let parent_id = cap_b
            .parent_cap_id
            .expect("depth-2 helper must reference parent cap_a");
        assert!(
            cap_b
                .full_pipeline_source
                .contains(&format!("def cap_{parent_id}(xs):")),
            "full_pipeline_source must define parent cap_a"
        );
        assert!(
            cap_b
                .full_pipeline_source
                .contains(&format!("cap_{parent_id}(xs)")),
            "cap_b must call cap_a(xs) directly"
        );
        assert!(cap_b.ast_nodes > lib.capabilities()[parent_id].ast_nodes);

        // Execute the stacked nested-call module on unseen inputs in live /usr/bin/python3.
        let unseen = [vec![-5, 1, 3, 2], vec![0, -1, 4]];
        let tests: Vec<TestCase> = unseen
            .iter()
            .map(|xs| TestCase {
                input: xs.clone(),
                expected: ref_exec_pipeline([2, 2, 0], xs),
            })
            .collect();
        let ev = worker
            .eval_source(
                &cap_b.compose_module(0),
                &tests,
                &AstConstraints::default(),
                None,
            )
            .expect("eval stacked helper");
        assert!(
            ev.compile_ok && ev.runtime_ok && ev.exact_hits == ev.total_tests,
            "stacked depth-2 helper failed live Python execution: {ev:?}\n{}",
            cap_b.compose_module(0)
        );

        // 2. Transitive ban safety: cap_a uses `sorted()`, cap_b adds clean `sum_all` (or `count_all`).
        // Banning `sorted` MUST reject BOTH cap_a and cap_b!
        let banned_parent_id = lib
            .compile_explicit(
                &mut worker,
                CapKind::PreTransform {
                    pre_idx: 22, // sort_asc using sorted(xs)
                    trn_idx: 8,  // add_1
                },
                &probe_inputs,
            )
            .expect("compile sorted parent")
            .expect("sorted parent compiles cleanly");
        let stacked_banned_id = lib
            .compile_stacked_explicit(
                &mut worker,
                banned_parent_id,
                44, // count_all: return len(xs) — completely clean!
                &probe_inputs,
            )
            .expect("compile stacked over sorted parent")
            .expect("stacked over sorted parent compiles cleanly");

        let ban_sorted = AstConstraints {
            banned_builtins: vec!["sorted"],
            banned_ast: vec![],
            max_ast_nodes: None,
        };
        assert!(
            !lib.capabilities()[stacked_banned_id]
                .check_ast_compliance(&mut worker, &ban_sorted)
                .expect("check cap_b compliance"),
            "cap_b MUST fail AST compliance when parent cap_a uses banned builtin `sorted`"
        );
        assert!(
            !lib.check_ast_compliance_transitive(&mut worker, stacked_banned_id, &ban_sorted)
                .expect("check transitive compliance"),
            "transitive compliance check MUST reject cap_b when parent cap_a uses banned `sorted`"
        );
        assert!(
            lib.check_ast_compliance_transitive(&mut worker, cap_b_id, &ban_sorted)
                .expect("clean stacked helper stays compliant"),
            "clean stacked helper must remain compliant under unrelated `sorted` ban"
        );

        // Even if someone forces the banned stacked helper into Python, worker catches it.
        let forced_ev = worker
            .eval_source(
                &lib.capabilities()[stacked_banned_id].compose_module(0),
                &tests,
                &ban_sorted,
                None,
            )
            .expect("eval forced banned stacked");
        assert!(
            forced_ev.banned_hits > 0,
            "PythonWorker must catch banned builtin inside parent cap_a called by cap_b"
        );
    }

    #[test]
    fn open_ended_azr_loop_rotates_seeds_populates_archive_and_beats_baseline() {
        let cfg = AzrOpenEndedConfig {
            generations: 3,
            domain_salt: HOLDOUT_DOMAIN_SYNTH,
            tasks_per_gen: 10,
            max_attempts_per_gen: 40,
            min_base_support: 2,
            min_stacked_support: 2,
            holdout_tasks_per_gen: 6,
            max_evals_per_task: 120,
            policy_hidden: 24,
        };
        let report = run_azr_open_ended_loop(&cfg).expect("open-ended AZR loop");
        assert_eq!(report.generations.len(), 3);
        assert_eq!(
            report.archive.len(),
            3,
            "all 3 generations should record SteppingStoneNode entries"
        );
        assert!(
            !report.library.is_empty(),
            "library should compile depth-1 helpers during Sleep"
        );
        assert!(
            report.library.depth2_count() >= 1,
            "library should compile at least one depth-2 stacked helper across 3 generations"
        );

        // Rotating proposal & holdout seeds must all be pairwise distinct.
        let mut all_seeds = BTreeSet::new();
        for g in &report.generations {
            assert!(
                all_seeds.insert(g.proposal_seed),
                "duplicate proposal seed in gen {}",
                g.generation
            );
            assert!(
                all_seeds.insert(g.holdout_seed),
                "duplicate holdout seed in gen {}",
                g.generation
            );
            assert!(g.archive_node_id.is_some());
            assert_eq!(g.banned_violations, 0);
        }

        // Verify lineage links exist beyond root.
        assert_eq!(report.generations[0].parent_node_id, None);
        assert!(report.generations[1].parent_node_id.is_some());
        assert!(report.generations[2].parent_node_id.is_some());

        // Aggregate efficiency across generations must strictly beat raw baseline.
        let mean_base_evals: f64 = report
            .generations
            .iter()
            .map(|g| g.baseline_evals_per_ep)
            .sum::<f64>()
            / report.generations.len() as f64;
        let mean_lib_evals: f64 = report
            .generations
            .iter()
            .map(|g| g.lib_evals_per_ep)
            .sum::<f64>()
            / report.generations.len() as f64;
        let mean_base_pass: f64 = report
            .generations
            .iter()
            .map(|g| g.baseline_pass_pct)
            .sum::<f64>()
            / report.generations.len() as f64;
        let mean_lib_pass: f64 = report
            .generations
            .iter()
            .map(|g| g.lib_pass_pct)
            .sum::<f64>()
            / report.generations.len() as f64;

        let formatted = format_azr_open_ended_report(&report);
        eprintln!("{formatted}");
        assert!(
            mean_lib_evals < mean_base_evals,
            "compiled library ({mean_lib_evals:.1} evals/ep) must strictly beat raw baseline ({mean_base_evals:.1} evals/ep)"
        );
        assert!(
            mean_lib_pass >= mean_base_pass,
            "compiled library pass% ({mean_lib_pass:.1}%) should match or exceed baseline ({mean_base_pass:.1}%)"
        );
    }

    #[test]
    fn azr_learnability_reward_matches_eq4_and_peaks_at_goldilocks() {
        assert_eq!(azr_learnability_reward(0, 0), 0.0, "zero rollouts");
        assert_eq!(azr_learnability_reward(0, 8), 0.0, "impossible 0/8");
        assert_eq!(azr_learnability_reward(8, 8), 0.0, "trivial 8/8");
        assert!(
            (azr_learnability_reward(1, 8) - 0.875).abs() < 1e-12,
            "hard-but-solvable 1/8 must equal 0.875"
        );
        assert!(
            (azr_learnability_reward(4, 8) - 0.5).abs() < 1e-12,
            "50% solve rate 4/8 must equal 0.5"
        );
        for k in 1..7 {
            let harder = azr_learnability_reward(k, 8);
            let easier = azr_learnability_reward(k + 1, 8);
            assert!(
                harder > easier,
                "expected strict monotonic decay: r({k}/8)={harder} > r({}/8)={easier}",
                k + 1
            );
        }
    }

    #[test]
    fn azr_true_input_abduction_verifies_distinct_equivalent_inputs_in_python() {
        let mut worker = PythonWorker::spawn().expect("spawn python3");
        let mut proposer = AzrSelfPlayProposer::new();

        // Non-injective live Python program: abs_vals -> identity -> sum_all.
        let abs_sum = PyProgram::new([14, 0, 0]);
        assert_eq!(PREPROCESS_LIB[abs_sum.fn_idx[0]].sem_id, "abs_vals");
        assert_eq!(TRANSFORM_LIB[abs_sum.fn_idx[1]].sem_id, "identity");
        assert_eq!(AGGREGATE_LIB[abs_sum.fn_idx[2]].sem_id, "sum_all");

        let witness_input = vec![-3, 1, -2];
        let evals_before = worker.eval_count();
        let challenge = proposer
            .propose_input_abduction(&mut worker, &abs_sum, &witness_input)
            .expect("propose input abduction")
            .expect("valid deterministic program should yield challenge");
        assert_eq!(
            worker.eval_count() - evals_before,
            AZR_DETERMINISM_RUNS,
            "proposal must run j=2 determinism checks in Python"
        );
        assert_eq!(challenge.target_output, 6);
        assert_eq!(proposer.stats().accepted_input_abduction, 1);

        let distinct_equiv = vec![3, -1, 2];
        assert_ne!(distinct_equiv, challenge.witness_input);
        let evals_before = worker.eval_count();
        assert!(
            proposer
                .verify_input_abduction(&mut worker, &challenge, &distinct_equiv)
                .expect("verify distinct equivalent input"),
            "distinct input producing identical output must be accepted"
        );
        assert_eq!(
            worker.eval_count() - evals_before,
            AZR_DETERMINISM_RUNS,
            "verification must run j=2 determinism checks in Python"
        );

        let wrong_input = vec![3, 1, 5];
        assert!(
            !proposer
                .verify_input_abduction(&mut worker, &challenge, &wrong_input)
                .expect("verify mismatched input"),
            "input producing different output must be rejected"
        );
    }

    #[test]
    fn azr_contrast_proposer_prefers_frontier_splitting_tasks() {
        let all_pass = [1.0, 1.0, 1.0, 1.0];
        let all_fail = [0.0, 0.0, 0.0, 0.0];
        let skewed_pass = [1.0, 1.0, 1.0, 0.0];
        let skewed_fail = [0.0, 0.0, 0.0, 1.0];
        let split_half = [1.0, 1.0, 0.0, 0.0];

        assert_eq!(azr_contrast_proposer_score(&[]), 0.0, "empty lineage");
        assert_eq!(
            azr_contrast_proposer_score(&all_pass),
            0.0,
            "all-pass trivial"
        );
        assert_eq!(
            azr_contrast_proposer_score(&all_fail),
            0.0,
            "all-fail impossible"
        );
        assert!(
            (azr_contrast_proposer_score(&split_half) - 1.0).abs() < 1e-12,
            "50/50 frontier split must score 1.0"
        );
        assert!(
            azr_proposer_rank_score(&all_pass) == 0.0 && azr_proposer_rank_score(&all_fail) == 0.0,
            "uniform-outcome tasks must have zero proposer rank"
        );
        assert!(
            azr_proposer_rank_score(&split_half) > azr_proposer_rank_score(&skewed_pass)
                && azr_proposer_rank_score(&split_half) > azr_proposer_rank_score(&skewed_fail),
            "50/50 frontier split must outrank skewed tasks"
        );
    }

    #[test]
    fn azr_zoom_lens_tracks_saturation_and_dilution() {
        let cfg = ContrastGovernorConfig::default();
        let mut lens = AzrZoomLens::new(cfg.clone());
        assert_eq!(lens.difficulty_scale(), 1.0, "initial difficulty scale");

        // High pass rate and saturation with zero dilution must zoom difficulty upward.
        let zoomed_in = lens.update(1.0, 1.0, 0.0);
        assert!(
            zoomed_in > 1.0,
            "expected zoom-in under saturation, got {zoomed_in}"
        );

        // Drive past upper clamp.
        for _ in 0..32 {
            let d = lens.update(1.0, 1.0, 0.0);
            assert!(
                (cfg.d_min_scale..=cfg.d_max_scale).contains(&d),
                "difficulty_scale {d} escaped bounds [{}, {}]",
                cfg.d_min_scale,
                cfg.d_max_scale
            );
        }
        assert!(
            (lens.difficulty_scale() - cfg.d_max_scale).abs() < 1e-12,
            "expected upper clamp {}, got {}",
            cfg.d_max_scale,
            lens.difficulty_scale()
        );

        // Dilution pressure with low pass rate must back difficulty down.
        let backed_off = lens.update(0.1, 0.0, 0.9);
        assert!(
            backed_off < cfg.d_max_scale,
            "expected backoff under dilution, got {backed_off}"
        );

        // Drive down to lower clamp.
        for _ in 0..32 {
            let d = lens.update(0.0, 0.0, 1.0);
            assert!(
                (cfg.d_min_scale..=cfg.d_max_scale).contains(&d),
                "difficulty_scale {d} escaped bounds [{}, {}]",
                cfg.d_min_scale,
                cfg.d_max_scale
            );
        }
        assert!(
            (lens.difficulty_scale() - cfg.d_min_scale).abs() < 1e-12,
            "expected lower clamp {}, got {}",
            cfg.d_min_scale,
            lens.difficulty_scale()
        );
    }
}
