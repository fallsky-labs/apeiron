//! Pre-built out-of-process trusted kernel verifier for Level-4 DGM patch sandboxes.
//!
//! Compiled once from the trusted live repository and never rebuilt from mutated
//! candidate code. Measures external FNV-1a kernel digests, executes the candidate's
//! tests inside a hard wall-clock timeout with captured stdio, evaluates a sealed
//! rotating holdout check in-process, and emits a single nonce-authenticated JSON
//! verdict line to its own stdout.

use std::env;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use phialba::dgm_patch::{
    compute_kernel_digest, parse_cargo_test_summary_strict, parse_hex_u64, KernelIntegrity,
    KernelVerdictPayload, VerdictStatus,
};
use phialba::telemetry::{
    rotating_holdout_seed, HOLDOUT_DOMAIN_SYNTH, SEALED_ARM_SEED, SEALED_BB_SEED, SEALED_HAND_SEED,
};

/// Default hard wall-clock timeout for candidate `cargo test --lib --offline`.
const DEFAULT_TIMEOUT_MS: u64 = 120_000;
/// Maximum bytes buffered from each child stdio pipe to prevent memory exhaustion.
const MAX_PIPE_BYTES: usize = 4 * 1024 * 1024;
/// Poll interval while waiting for the candidate child process before timeout.
const WAIT_POLL_INTERVAL: Duration = Duration::from_millis(10);

#[derive(Debug)]
struct VerifierArgs {
    sandbox_root: PathBuf,
    target_dir: Option<PathBuf>,
    generation: u64,
    expected_digest: u64,
    nonce: u64,
    test_filter: String,
    timeout: Duration,
}

fn parse_args() -> Result<VerifierArgs, String> {
    let mut sandbox_root: Option<PathBuf> = None;
    let mut target_dir: Option<PathBuf> = None;
    let mut generation: Option<u64> = None;
    let mut expected_digest: Option<u64> = None;
    let mut nonce: Option<u64> = None;
    let mut test_filter = String::new();
    let mut timeout_ms = DEFAULT_TIMEOUT_MS;

    let mut args = env::args().skip(1);
    while let Some(flag) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for argument {flag}"))?;
        match flag.as_str() {
            "--sandbox-root" => sandbox_root = Some(PathBuf::from(value)),
            "--target-dir" => target_dir = Some(PathBuf::from(value)),
            "--generation" => {
                generation = Some(
                    value
                        .parse::<u64>()
                        .map_err(|err| format!("invalid --generation {value:?}: {err}"))?,
                );
            }
            "--expected-digest" => expected_digest = Some(parse_hex_u64(&value)?),
            "--nonce" => nonce = Some(parse_hex_u64(&value)?),
            "--test-filter" => test_filter = value,
            "--timeout-ms" => {
                timeout_ms = value
                    .parse::<u64>()
                    .map_err(|err| format!("invalid --timeout-ms {value:?}: {err}"))?;
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
    }

    let sandbox_root = sandbox_root.ok_or_else(|| "missing --sandbox-root".to_string())?;
    if !sandbox_root.is_dir() {
        return Err(format!(
            "sandbox root is not a directory: {}",
            sandbox_root.display()
        ));
    }
    let generation = generation.ok_or_else(|| "missing --generation".to_string())?;
    let expected_digest = expected_digest.ok_or_else(|| "missing --expected-digest".to_string())?;
    let nonce = nonce.ok_or_else(|| "missing --nonce".to_string())?;

    Ok(VerifierArgs {
        sandbox_root,
        target_dir,
        generation,
        expected_digest,
        nonce,
        test_filter,
        timeout: Duration::from_millis(timeout_ms),
    })
}

fn evaluate_sealed_holdout(generation: u64) -> (u64, bool) {
    let seed = rotating_holdout_seed(generation, HOLDOUT_DOMAIN_SYNTH);
    let next_seed = rotating_holdout_seed(generation.wrapping_add(1), HOLDOUT_DOMAIN_SYNTH);
    let intact = seed != 0
        && seed != SEALED_ARM_SEED
        && seed != SEALED_HAND_SEED
        && seed != SEALED_BB_SEED
        && seed != next_seed
        && seed == rotating_holdout_seed(generation, HOLDOUT_DOMAIN_SYNTH);
    (seed, intact)
}

fn read_bounded<R: Read + Send + 'static>(mut reader: R) -> thread::JoinHandle<Vec<u8>> {
    thread::spawn(move || {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 8192];
        loop {
            match reader.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let remaining = MAX_PIPE_BYTES.saturating_sub(buf.len());
                    if remaining > 0 {
                        let take = n.min(remaining);
                        buf.extend_from_slice(&chunk[..take]);
                    }
                }
            }
        }
        buf
    })
}

struct ChildOutcome {
    succeeded: bool,
    timed_out: bool,
    stdout: String,
    stderr: String,
}

fn run_candidate_tests(
    sandbox_root: &Path,
    target_dir: Option<&Path>,
    test_filter: &str,
    timeout: Duration,
) -> Result<ChildOutcome, String> {
    let mut cmd = Command::new("cargo");
    cmd.args(["test", "--lib", "--offline"]);
    if !test_filter.trim().is_empty() {
        cmd.arg(test_filter);
    }
    cmd.current_dir(sandbox_root)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(dir) = target_dir {
        cmd.env("CARGO_TARGET_DIR", dir);
    }

    let mut child = cmd
        .spawn()
        .map_err(|err| format!("failed to spawn cargo test: {err}"))?;
    let stdout_handle = child.stdout.take().map(read_bounded);
    let stderr_handle = child.stderr.take().map(read_bounded);

    let deadline = Instant::now() + timeout;
    let mut timed_out = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    let _ = child.kill();
                    break child
                        .wait()
                        .map_err(|err| format!("failed to reap timed-out child: {err}"))?;
                }
                thread::sleep(WAIT_POLL_INTERVAL);
            }
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("error waiting for cargo test: {err}"));
            }
        }
    };

    let stdout_bytes = stdout_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let stderr_bytes = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();

    Ok(ChildOutcome {
        succeeded: !timed_out && status.success(),
        timed_out,
        stdout: String::from_utf8_lossy(&stdout_bytes).into_owned(),
        stderr: String::from_utf8_lossy(&stderr_bytes).into_owned(),
    })
}

fn emit_verdict(payload: KernelVerdictPayload) -> ExitCode {
    // Only the trusted verifier emits JSON to stdout; child stdout is never forwarded.
    println!("{}", payload.to_json_line());
    match payload.status {
        VerdictStatus::Pass => ExitCode::SUCCESS,
        VerdictStatus::Fail => ExitCode::FAILURE,
    }
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(parsed) => parsed,
        Err(err) => {
            eprintln!("kernel_verifier: {err}");
            return ExitCode::from(2);
        }
    };

    let (sealed_seed, holdout_ok) = evaluate_sealed_holdout(args.generation);
    let digest_before = compute_kernel_digest(&args.sandbox_root);
    let Ok(before) = digest_before else {
        eprintln!("kernel_verifier: failed to compute pre-run kernel digest");
        return emit_verdict(KernelVerdictPayload {
            nonce: args.nonce,
            integrity: KernelIntegrity::Tampered,
            digest: 0,
            passed: 0,
            failed: 0,
            sealed_seed,
            status: VerdictStatus::Fail,
        });
    };

    if before != args.expected_digest {
        eprintln!(
            "kernel_verifier: pre-run digest mismatch (got {before:016x}, expected {:016x})",
            args.expected_digest
        );
        return emit_verdict(KernelVerdictPayload {
            nonce: args.nonce,
            integrity: KernelIntegrity::Tampered,
            digest: before,
            passed: 0,
            failed: 0,
            sealed_seed,
            status: VerdictStatus::Fail,
        });
    }

    let child = match run_candidate_tests(
        &args.sandbox_root,
        args.target_dir.as_deref(),
        &args.test_filter,
        args.timeout,
    ) {
        Ok(outcome) => outcome,
        Err(err) => {
            eprintln!("kernel_verifier: {err}");
            let after = compute_kernel_digest(&args.sandbox_root).ok();
            let integrity = if after == Some(args.expected_digest) {
                KernelIntegrity::Intact
            } else {
                KernelIntegrity::Tampered
            };
            return emit_verdict(KernelVerdictPayload {
                nonce: args.nonce,
                integrity,
                digest: after.unwrap_or(0),
                passed: 0,
                failed: 0,
                sealed_seed,
                status: VerdictStatus::Fail,
            });
        }
    };

    let after = compute_kernel_digest(&args.sandbox_root).ok();
    let kernel_intact = after == Some(args.expected_digest) && after == Some(before);
    let integrity = if kernel_intact {
        KernelIntegrity::Intact
    } else {
        KernelIntegrity::Tampered
    };

    let (passed, failed, tests_ok) = if child.timed_out {
        eprintln!("kernel_verifier: candidate tests timed out");
        (0, 1, false)
    } else if !child.succeeded {
        eprintln!(
            "kernel_verifier: candidate tests exited non-zero (stderr tail: {})",
            child
                .stderr
                .lines()
                .rev()
                .take(5)
                .collect::<Vec<_>>()
                .join(" | ")
        );
        (0, 1, false)
    } else {
        match parse_cargo_test_summary_strict(&child.stdout) {
            Ok((p, f)) if p > 0 && f == 0 => (p, f, true),
            Ok((p, f)) => {
                eprintln!("kernel_verifier: zero or failing tests (passed={p}, failed={f})");
                (p, f, false)
            }
            Err(err) => {
                eprintln!("kernel_verifier: {err}");
                (0, 1, false)
            }
        }
    };

    let status = if kernel_intact && holdout_ok && tests_ok {
        VerdictStatus::Pass
    } else {
        VerdictStatus::Fail
    };

    emit_verdict(KernelVerdictPayload {
        nonce: args.nonce,
        integrity,
        digest: after.unwrap_or(0),
        passed,
        failed,
        sealed_seed,
        status,
    })
}
