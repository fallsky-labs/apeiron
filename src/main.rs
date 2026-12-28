use std::env;
use std::path::PathBuf;
use std::time::Instant;

use phialba::bench::{
    format_autonomy_pendulum_table, format_black_box_metrics_table, format_curriculum_table,
    format_elastic_sweep_table, format_hand_metrics_table, format_metrics_table,
    format_mutator_table, format_wake_sleep_table, run_autonomy_pendulum_benchmark,
    run_b3_elastic_budget_sweep, run_b3_speculative_comparison, run_black_box_hand_ablation,
    run_black_box_hand_ablation_with_svgs, run_curriculum_benchmark, run_full_ablation,
    run_hand_ablation, run_hand_ablation_with_svgs, run_mutator_benchmark,
    run_wake_sleep_benchmark, BenchmarkConfig, BlackBoxHandBenchConfig, CurriculumBenchConfig,
    HandBenchmarkConfig, MutatorBenchConfig, WakeSleepBenchConfig, DEFAULT_ELASTIC_BUDGETS,
};
use phialba::blood_code::{format_blood_rsi_report, run_blood_rsi_benchmark, BloodBenchConfig};
use phialba::compactor::{
    format_lsm_compactor_report, run_lsm_compactor_benchmark, LsmCompactorConfig,
};
use phialba::dgm_patch::{format_dgm_patch_report, run_dgm_code_patch_demo, DgmPatchConfig};
use phialba::discovery::{
    format_noisy_bb_table, format_wall2_table, run_noisy_black_box_benchmark, run_wall2_benchmark,
    NoisyBbConfig,
};
use phialba::evo::{format_dgm_evo_report, run_dgm_evolution, DgmEvoConfig};
use phialba::masonry::run_masonry_demo;
use phialba::math::SplitMix64;
use phialba::policy::Mlp;
use phialba::raw_wall2::{format_raw_wall2_table, run_raw_wall2_benchmark};
use phialba::real_code::{
    format_azr_open_ended_report, format_real_code_table, run_azr_open_ended_loop,
    run_real_code_ablation, solve_real_code, AstConstraints, AzrOpenEndedConfig,
    AzrSelfPlayProposer, PyProgram, PyStylePrior, PythonCapabilityLibrary, PythonWorker,
    PythonWorkerError, RealCodeBenchConfig, RealCodeSpec, SolverOptions, TestCase, VerifyMode,
    NUM_FUNCS, POLICY_OUT_DIM, PY_FEAT_DIM,
};
use phialba::sim3d::run_sim3d_benchmark;
use phialba::synth::{
    format_capability_report, format_open_ended_synth_report, format_synth_table,
    run_capability_compilation_experiment, run_open_ended_synth_rsi, run_synth_ablation,
    CapabilityExperimentConfig, OpenEndedSynthConfig, SynthBenchConfig,
};
use phialba::telemetry::{
    append_telemetry_records, format_sealed_audit_report, record_sealed_ratchet, run_sealed_audit,
    unix_timestamp_secs, TelemetryRecord,
};
use phialba::trajectory::{format_trajectory_report, run_trajectory_benchmark};

fn main() {
    let args: Vec<String> = env::args().collect();
    let has_flag = |f: &str| args.iter().any(|a| a == f);

    let flag_arm = has_flag("--arm");
    let flag_hand = has_flag("--hand");
    let flag_blackbox = has_flag("--blackbox");
    let flag_elastic = has_flag("--elastic");
    let flag_curriculum = has_flag("--curriculum");
    let flag_mutator = has_flag("--mutator");
    let flag_wakesleep = has_flag("--wakesleep");
    let flag_autonomy = has_flag("--autonomy");
    let flag_wall2 = has_flag("--wall2");
    let flag_raw_wall2 = has_flag("--raw-wall2");
    let flag_synth = has_flag("--synth");
    let flag_synth_rsi = has_flag("--synth-rsi");
    let flag_synth_rsi_loop = has_flag("--synth-rsi-loop");
    let flag_sim3d = has_flag("--sim3d");
    let flag_real_code = has_flag("--real-code");
    let flag_azr = has_flag("--azr");
    let flag_azr_loop = has_flag("--azr-loop");
    let flag_blood = has_flag("--blood");
    let flag_compactor = has_flag("--compactor");
    let flag_dgm_patch = has_flag("--dgm-patch");
    let flag_evo = has_flag("--evo");
    let flag_masonry = has_flag("--masonry");
    let flag_trajectory = has_flag("--trajectory");
    let flag_noisy_bb = has_flag("--noisy-bb");
    let flag_sealed_eval = has_flag("--sealed-eval");
    let flag_telemetry = has_flag("--telemetry") || has_flag("--json");
    let flag_svg = has_flag("--svg");
    let flag_all = has_flag("--all");
    let flag_help = has_flag("--help") || has_flag("-h");

    if flag_help {
        print_usage();
        return;
    }

    let any_suite = flag_arm
        || flag_hand
        || flag_blackbox
        || flag_elastic
        || flag_curriculum
        || flag_mutator
        || flag_wakesleep
        || flag_autonomy
        || flag_wall2
        || flag_raw_wall2
        || flag_synth
        || flag_synth_rsi
        || flag_synth_rsi_loop
        || flag_sim3d
        || flag_real_code
        || flag_azr
        || flag_azr_loop
        || flag_blood
        || flag_compactor
        || flag_dgm_patch
        || flag_evo
        || flag_masonry
        || flag_trajectory
        || flag_noisy_bb
        || flag_sealed_eval;

    let run_arm = flag_arm || flag_all;
    let run_hand = flag_hand || flag_all || (!any_suite && flag_svg);
    let run_blackbox = flag_blackbox || flag_all || (!any_suite && !flag_svg);

    let svg_dir = PathBuf::from("svgs");
    let telemetry_dir = PathBuf::from("telemetry");
    let run_id = unix_timestamp_secs();
    let mut telemetry_records: Vec<TelemetryRecord> = Vec::new();

    if run_arm {
        let cfg = BenchmarkConfig::default();
        let t0 = Instant::now();
        let results = run_full_ablation(&cfg);
        if flag_telemetry {
            for m in &results {
                telemetry_records.push(TelemetryRecord::from_arm(run_id, false, m));
            }
        }
        println!("{}", format_metrics_table(&results, &cfg));
        println!("6-chunk arm suite completed in {:.2?}\n", t0.elapsed());
    }

    if run_hand {
        let hcfg = HandBenchmarkConfig::default();
        let t0 = Instant::now();
        let results = if flag_svg {
            run_hand_ablation_with_svgs(&hcfg, &svg_dir).expect("failed to export V1-V4 SVGs")
        } else {
            run_hand_ablation(&hcfg)
        };
        if flag_telemetry {
            for m in &results {
                telemetry_records.push(TelemetryRecord::from_hand(run_id, false, m));
            }
        }
        println!("{}", format_hand_metrics_table(&results, &hcfg));
        if flag_svg {
            println!("Exported V1-V4 comparison SVGs to {}/", svg_dir.display());
        }
        println!("20-chunk hand suite completed in {:.2?}\n", t0.elapsed());
    }

    if run_blackbox {
        let bb_cfg = BlackBoxHandBenchConfig::default();
        let t0 = Instant::now();
        let results = if flag_svg {
            run_black_box_hand_ablation_with_svgs(&bb_cfg, &svg_dir)
                .expect("failed to export B0-B4 SVGs")
        } else {
            run_black_box_hand_ablation(&bb_cfg)
        };
        if flag_telemetry {
            for m in &results {
                telemetry_records.push(TelemetryRecord::from_black_box(run_id, false, m));
            }
        }
        println!("{}", format_black_box_metrics_table(&results, &bb_cfg));
        if flag_svg {
            println!(
                "Exported 5-panel B0-B4 black-box SVGs to {}/",
                svg_dir.display()
            );
        }
        println!(
            "Wall #1 B0-B4 black-box suite completed in {:.2?}\n",
            t0.elapsed()
        );
    }

    if flag_elastic || flag_all {
        let bb_cfg = BlackBoxHandBenchConfig::default();
        let t0 = Instant::now();
        let report = run_b3_elastic_budget_sweep(&bb_cfg, &DEFAULT_ELASTIC_BUDGETS);
        println!("{}", format_elastic_sweep_table(&report));

        let spec_rows = run_b3_speculative_comparison(&bb_cfg);
        println!("\n=== B3 Dense vs. Self-Speculative Verification ===");
        println!(
            "{:<24} | {:>8} | {:>7} | {:>8} | {:>9} | {:>9} | {:>7} | {:>7}",
            "Mode", "HardPass", "Draft0%", "Calls/Ep", "Calls/Slv", "IDMChunk", "Skip%", "Defer%"
        );
        println!("{}", "-".repeat(98));
        for r in &spec_rows {
            let cps = if r.calls_per_solved.is_finite() {
                format!("{:>9.1}", r.calls_per_solved)
            } else {
                format!("{:>9}", "INF")
            };
            println!(
                "{:<24} | {:>7.1}% | {:>6.1}% | {:>8.1} | {} | {:>9.1} | {:>6.1}% | {:>6.1}%",
                r.label,
                r.hard_pass_pct,
                r.draft0_accept_pct,
                r.mean_verifier_calls,
                cps,
                r.mean_idm_chunk_evals,
                r.chunk_skip_pct,
                r.deferral_honesty_pct
            );
        }
        println!(
            "Elastic & self-speculative benchmark completed in {:.2?}\n",
            t0.elapsed()
        );
    }

    if flag_curriculum || flag_all {
        let ccfg = CurriculumBenchConfig::default();
        let t0 = Instant::now();
        let rows = run_curriculum_benchmark(&ccfg);
        println!("{}", format_curriculum_table(&rows, &ccfg));
        println!("Curriculum benchmark completed in {:.2?}\n", t0.elapsed());
    }

    if flag_mutator || flag_all {
        let mcfg = MutatorBenchConfig::default();
        let t0 = Instant::now();
        let rows = run_mutator_benchmark(&mcfg);
        println!("{}", format_mutator_table(&rows, &mcfg));
        println!("Mutator benchmark completed in {:.2?}\n", t0.elapsed());
    }

    if flag_wakesleep || flag_all {
        let wcfg = WakeSleepBenchConfig::default();
        let t0 = Instant::now();
        let rows = run_wake_sleep_benchmark(&wcfg);
        println!("{}", format_wake_sleep_table(&rows, &wcfg));
        println!("Wake/Sleep benchmark completed in {:.2?}\n", t0.elapsed());
    }

    if flag_autonomy || flag_all {
        let acfg = MutatorBenchConfig::default();
        let t0 = Instant::now();
        let rows = run_autonomy_pendulum_benchmark(&acfg);
        println!("{}", format_autonomy_pendulum_table(&rows, &acfg));
        println!(
            "Coupled Mutator + Wake/Sleep benchmark completed in {:.2?}\n",
            t0.elapsed()
        );
    }

    if flag_wall2 || flag_all {
        let t0 = Instant::now();
        let rows = run_wall2_benchmark();
        if flag_telemetry {
            for r in &rows {
                telemetry_records.push(TelemetryRecord::from_wall2(run_id, false, r));
            }
        }
        println!("{}", format_wall2_table(&rows));
        println!(
            "Wall #2 unsupervised discovery benchmark completed in {:.2?}\n",
            t0.elapsed()
        );
    }

    if flag_raw_wall2 || flag_all {
        let t0 = Instant::now();
        let rows = run_raw_wall2_benchmark();
        println!("{}", format_raw_wall2_table(&rows));
        println!(
            "Raw-observation Wall #2 benchmark completed in {:.2?}\n",
            t0.elapsed()
        );
    }

    if flag_synth || flag_all {
        let scfg = SynthBenchConfig::default();
        let t0 = Instant::now();
        let rows = run_synth_ablation(&scfg);
        println!("{}", format_synth_table(&rows, &scfg));
        println!(
            "Cross-domain program synthesis suite completed in {:.2?}\n",
            t0.elapsed()
        );
    }

    if flag_synth_rsi {
        let cfg = CapabilityExperimentConfig::default();
        let t0 = Instant::now();
        let report = run_capability_compilation_experiment(&cfg);
        println!("{}", format_capability_report(&report));
        println!(
            "Capability compilation (--synth-rsi) completed in {:.2?}\n",
            t0.elapsed()
        );
    }

    if flag_synth_rsi_loop {
        let cfg = OpenEndedSynthConfig::default();
        let t0 = Instant::now();
        let report = run_open_ended_synth_rsi(&cfg);
        println!("{}", format_open_ended_synth_report(&report));
        println!(
            "Open-ended recursive synth RSI (--synth-rsi-loop) completed in {:.2?}\n",
            t0.elapsed()
        );
    }

    if flag_sim3d || flag_all {
        run_sim3d_benchmark(Some(&svg_dir));
        println!();
    }

    if flag_real_code || flag_all {
        let rcfg = RealCodeBenchConfig::default();
        let t0 = Instant::now();
        let (rows, total_py_evals) =
            run_real_code_ablation(&rcfg).expect("real Python synthesis worker failed");
        println!("{}", format_real_code_table(&rows, total_py_evals));
        println!(
            "Real compiler-verified Python synthesis suite completed in {:.2?}\n",
            t0.elapsed()
        );
    }

    if flag_azr {
        let t0 = Instant::now();
        run_azr_summary().expect("AZR self-play summary failed");
        println!(
            "AZR self-play + capability library (--azr) completed in {:.2?}\n",
            t0.elapsed()
        );
    }

    if flag_azr_loop {
        let cfg = AzrOpenEndedConfig::default();
        let t0 = Instant::now();
        let report = run_azr_open_ended_loop(&cfg).expect("open-ended AZR loop failed");
        println!("{}", format_azr_open_ended_report(&report));
        println!(
            "Open-ended AZR Python RSI (--azr-loop) completed in {:.2?}\n",
            t0.elapsed()
        );
    }

    if flag_blood {
        let cfg = BloodBenchConfig::default();
        let t0 = Instant::now();
        let report = run_blood_rsi_benchmark(&cfg).expect("Blood RSI benchmark failed");
        println!("{}", format_blood_rsi_report(&report));
        println!(
            "Real compiler-verified Blood RSI suite (--blood) completed in {:.2?}\n",
            t0.elapsed()
        );
    }

    if flag_compactor {
        let cfg = LsmCompactorConfig::default();
        let t0 = Instant::now();
        let report = run_lsm_compactor_benchmark(&cfg);
        println!("{}", format_lsm_compactor_report(&report));
        println!(
            "Fractal LSM-Tree RSI Compactor (--compactor) completed in {:.2?}\n",
            t0.elapsed()
        );
    }

    if flag_dgm_patch {
        let cfg = DgmPatchConfig::default();
        let t0 = Instant::now();
        let report = run_dgm_code_patch_demo(&cfg);
        println!("{}", format_dgm_patch_report(&report));
        println!(
            "Level-4 DGM Code Self-Modifier (--dgm-patch) completed in {:.2?}\n",
            t0.elapsed()
        );
    }

    if flag_evo {
        let cfg = DgmEvoConfig::default();
        let t0 = Instant::now();
        let report = run_dgm_evolution(&cfg);
        println!("{}", format_dgm_evo_report(&report));
        println!(
            "DGM Level-4 strategy evolution (--evo) completed in {:.2?}\n",
            t0.elapsed()
        );
    }

    if flag_masonry {
        print!("{}", run_masonry_demo());
    }

    if flag_trajectory {
        let t0 = Instant::now();
        let report = run_trajectory_benchmark();
        println!("{}", format_trajectory_report(&report));
        println!(
            "Multi-step dynamical trajectories (--trajectory) completed in {:.2?}\n",
            t0.elapsed()
        );
    }

    if flag_noisy_bb || flag_all {
        let ncfg = NoisyBbConfig::default();
        let t0 = Instant::now();
        let rows = run_noisy_black_box_benchmark(&ncfg);
        println!("{}", format_noisy_bb_table(&rows, &ncfg));
        println!(
            "Noisy/degraded black-box stress test completed in {:.2?}\n",
            t0.elapsed()
        );
    }

    if flag_sealed_eval {
        let t0 = Instant::now();
        let summary = run_sealed_audit();
        let (decision, prev_best, archive_path) =
            record_sealed_ratchet(&telemetry_dir, &summary, 0.25)
                .expect("failed to record sealed ratchet archive");
        let (jsonl_path, csv_path) = append_telemetry_records(&telemetry_dir, &summary.records)
            .expect("failed to append sealed telemetry");
        println!(
            "{}",
            format_sealed_audit_report(&summary, decision, prev_best, &archive_path)
        );
        println!(
            "Telemetry appended to {} and {} (completed in {:.2?})\n",
            jsonl_path.display(),
            csv_path.display(),
            t0.elapsed()
        );
    }

    if flag_telemetry && !telemetry_records.is_empty() {
        let (jsonl_path, csv_path) = append_telemetry_records(&telemetry_dir, &telemetry_records)
            .expect("failed to export telemetry records");
        println!(
            "Exported {} telemetry records to {} and {}",
            telemetry_records.len(),
            jsonl_path.display(),
            csv_path.display()
        );
    }
}

fn print_usage() {
    println!(
        "\
phialba benchmark CLI

Usage:
  phialba [FLAGS]

Suites:
  --arm           6-chunk arm ablation suite
  --hand          20-chunk hand ablation suite
  --blackbox      Wall #1 B0-B4 black-box suite (default when no suite flag is passed)
  --elastic       Elastic budget sweep and self-speculative verification
  --curriculum    Curriculum benchmark
  --mutator       Goldilocks mutator benchmark
  --wakesleep     Wake/Sleep consolidation benchmark
  --autonomy      Coupled mutator + Wake/Sleep benchmark
  --wall2         Wall #2 unsupervised discovery benchmark
  --raw-wall2     Raw-observation Wall #2 benchmark
  --synth           Cross-domain program synthesis ablation suite
  --synth-rsi       Multi-generation Wake-Sleep capability compilation experiment
  --synth-rsi-loop  Open-ended recursive macro-stacking RSI loop (rotating holdouts + DGM archive)
  --sim3d           3D physics benchmark (exports SVGs to svgs/)
  --real-code       Compiler-verified Python synthesis ablation suite
  --azr             AZR zero-data self-play + compiled Python helper library summary
  --azr-loop        Multi-generation AZR self-play + nested Python helpers + DGM archive
  --blood           Zero-prior Blood v0.0.22 compiler-verified RSI (Thinking -> Knowing)
  --compactor       25-gen Fractal LSM-Tree RSI Compactor (L0 -> L1 -> L2, red-team gate)
  --dgm-patch       Level-4 DGM Sandboxed Rust Code Self-Modifier (Immutable Kernel guard)
  --evo             Bounded Level-4 DGM strategy/genome evolution on rotating holdouts
  --masonry         Deterministic byte-indexed Masonry Lattice Compiler & Seam Localizer demo
  --trajectory      Multi-step dynamical trajectories (temporal velocity/accel seams)
  --noisy-bb        Noisy/degraded black-box stress test
  --sealed-eval     Run sealed evaluation audit and update ratchet archive
  --all             Run the core benchmark suites (excluding --sealed-eval and RSI/evo flags)

Options:
  --svg           Export SVG plots to svgs/ where supported
  --telemetry     Append telemetry records to telemetry/ (alias: --json)
  --help, -h      Show this help message"
    );
}

fn sample_azr_inputs(n: usize, rng: &mut SplitMix64) -> Vec<Vec<i32>> {
    (0..n)
        .map(|_| {
            let len = 3 + ((rng.next_u64() as usize) % 5);
            (0..len)
                .map(|_| ((rng.next_u64() as i64) % 15) as i32 - 5)
                .collect()
        })
        .collect()
}

fn build_spec_from_template(
    worker: &mut PythonWorker,
    tmpl: [usize; NUM_FUNCS],
    rng: &mut SplitMix64,
) -> Result<RealCodeSpec, PythonWorkerError> {
    let prog = PyProgram::new(tmpl);
    let inputs = sample_azr_inputs(5, rng);
    let src = prog.to_python_source();
    let trace = worker
        .exec_outputs(&src, &inputs)?
        .expect("template program should execute cleanly in python3");
    let tests = inputs
        .into_iter()
        .zip(trace.outputs)
        .map(|(input, expected)| TestCase { input, expected })
        .collect();
    Ok(RealCodeSpec {
        tests,
        constraints: AstConstraints::default(),
        style: PyStylePrior::FUNCTIONAL_CONCISE,
        is_impossible: false,
        tag: "azr_held_out",
    })
}

fn run_azr_summary() -> Result<(), PythonWorkerError> {
    const AZR_SEED: u64 = 2026_0907;
    const TARGET_TASKS: usize = 16;
    const MAX_ATTEMPTS: usize = 48;
    const MIN_CAP_SUPPORT: usize = 2;

    let mut worker = PythonWorker::spawn()?;
    let mut rng = SplitMix64::new(AZR_SEED);
    let mut proposer = AzrSelfPlayProposer::new();

    // 1. Zero-data self-play task proposal & interpreter verification.
    let tasks = proposer.propose_batch(&mut worker, TARGET_TASKS, MAX_ATTEMPTS, &mut rng)?;
    let stats = proposer.stats();
    let proposer_evals = worker.eval_count();

    println!("=== AZR Zero-Data Self-Play + Compiled Python Helper Library ===");
    println!(
        "Proposer: proposed={} accepted={} ({:.1}%) | deduction={} abduction={} | mastered={}",
        stats.proposed,
        stats.accepted,
        100.0 * stats.acceptance_rate(),
        stats.accepted_deduction,
        stats.accepted_abduction,
        proposer.mastered_count(),
    );
    println!(
        "Rejected: crash={} trivial={} duplicate={} unsolvable={} | python_evals={proposer_evals}",
        stats.rejected_crash,
        stats.rejected_trivial,
        stats.rejected_duplicate,
        stats.rejected_unsolvable,
    );

    // 2. Sleep compilation from recurring solved chunk pairs + accepted AZR witnesses.
    let probe_inputs = sample_azr_inputs(5, &mut rng);
    let mut lib = PythonCapabilityLibrary::new();
    let prior_solved = [
        [2, 2, 0],    // filter_nonneg -> double -> sum_all
        [2, 2, 4],    // filter_nonneg -> double -> max_val
        [5, 6, 0],    // filter_pos -> square -> sum_all
        [5, 6, 8],    // filter_pos -> square -> min_val
        [14, 24, 4],  // abs_vals -> sort_asc -> max_val
        [14, 24, 12], // abs_vals -> sort_asc -> range_span
    ];
    for tmpl in prior_solved {
        lib.record_solved(&PyProgram::new(tmpl));
    }
    for task in &tasks {
        lib.record_solved(&task.witness);
    }
    let compile_start_evals = worker.eval_count();
    let compiled_count = lib.sleep_compile(&mut worker, MIN_CAP_SUPPORT, &probe_inputs)?;
    let compile_evals = worker.eval_count() - compile_start_evals;

    println!(
        "Sleep compile: compiled={compiled_count} (min_support={MIN_CAP_SUPPORT}) | library_len={} | python_evals={compile_evals}",
        lib.len()
    );
    for cap in lib.capabilities() {
        println!(
            "  {} ({} -> {}) ast_nodes={} support={}",
            cap.name, cap.sem_pair.0, cap.sem_pair.1, cap.ast_nodes, cap.support
        );
    }

    // 3. Held-out Baseline vs. Compiled Library evaluation with an untrained policy.
    let held_out_tmpls: [[usize; NUM_FUNCS]; 5] = [
        [2, 2, 22],   // filter_nonneg -> double -> count_pos
        [5, 6, 16],   // filter_pos -> square -> sum_pos
        [14, 24, 16], // abs_vals -> sort_asc -> sum_pos
        [2, 2, 48],   // filter_nonneg -> double -> weighted_sum
        [5, 6, 31],   // filter_pos -> square -> sum_squares
    ];
    let mut held_out_specs = Vec::with_capacity(held_out_tmpls.len());
    for tmpl in held_out_tmpls {
        held_out_specs.push(build_spec_from_template(&mut worker, tmpl, &mut rng)?);
    }

    let policy = Mlp::new(&[PY_FEAT_DIM, 32, POLICY_OUT_DIM], &mut rng);
    let opts = SolverOptions {
        mode: VerifyMode::FullRegion,
        allow_repair: true,
        use_homeostat: true,
        max_evals: 160,
    };

    let mut base_rng = SplitMix64::new(AZR_SEED ^ 0xB10C);
    let mut base_solved = 0usize;
    let mut base_evals = 0usize;
    for spec in &held_out_specs {
        let out = solve_real_code(&mut worker, &policy, spec, opts, &mut base_rng)?;
        base_evals += out.evals_used;
        if out.solved {
            base_solved += 1;
        }
    }

    let mut lib_rng = SplitMix64::new(AZR_SEED ^ 0xB10C);
    let mut lib_solved = 0usize;
    let mut lib_evals = 0usize;
    let mut cap_hits = 0usize;
    for spec in &held_out_specs {
        let out = lib.solve_with_library(&mut worker, &policy, spec, opts, &mut lib_rng)?;
        lib_evals += out.evals_used;
        if out.solved {
            lib_solved += 1;
            if out.used_capability.is_some() {
                cap_hits += 1;
            }
        }
    }

    let n = held_out_specs.len();
    let n_f = n.max(1) as f64;
    println!(
        "{:<24} | {:>9} | {:>7} | {:>10} | {:>9} | {:>8}",
        "Cohort", "Solved", "Rate", "TotalEvals", "MeanEvals", "CapHits"
    );
    println!("{}", "-".repeat(80));
    println!(
        "{:<24} | {:>6}/{:<2} | {:>6.1}% | {:>10} | {:>9.1} | {:>8}",
        "Baseline (raw catalog)",
        base_solved,
        n,
        100.0 * base_solved as f64 / n_f,
        base_evals,
        base_evals as f64 / n_f,
        0
    );
    println!(
        "{:<24} | {:>6}/{:<2} | {:>6.1}% | {:>10} | {:>9.1} | {:>8}",
        "Compiled Library",
        lib_solved,
        n,
        100.0 * lib_solved as f64 / n_f,
        lib_evals,
        lib_evals as f64 / n_f,
        cap_hits
    );
    println!("Total Python worker evals: {}", worker.eval_count());
    Ok(())
}
