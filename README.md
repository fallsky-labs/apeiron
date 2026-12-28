<p align="center">
  <img src="assets/apeiron-banner.svg" alt="Apeiron — Open-ended learning architecture" width="100%" />
</p>

# Apeiron

Zero-dependency Rust research suite (and PyTorch/Colab GPU harnesses) for **homeostatically regulated, closed-loop recursive self-improvement (RSI)** and **Thinking → Knowing** skill acquisition — evolving from the Phialba foundation into an open-ended architecture with `166` unit tests (`0` clippy warnings), a two-binary isolated Trusted Kernel (`kernel_verifier`), Contrast Governor, Fractal LSM Compactor, Masonry-LM interlocking byte lattice, and real compiler-verified zero-prior language acquisition (**Kres** & **Blood**).

- **Brand & Architecture Assets (`Solar Aureate #EAB74D` / `#24211B`)**:
  - Hero Banner & Marks: `assets/apeiron-banner.svg` · `assets/apeiron-lockup.svg` · `assets/apeiron-mark.svg` · `assets/apeiron-mark-light.svg`
  - Architecture Diagrams: `assets/apeiron-architecture.svg` · `assets/apeiron-capability-cycle.svg` · `assets/apeiron-capability-graph.svg` · `assets/apeiron-trusted-kernel.svg`
- **Technical Report (Draft)**: [`docs/PAPER.md`](docs/PAPER.md)
- **RSI Literature Mapping**: [`docs/RSI_PAPERS.md`](docs/RSI_PAPERS.md)

<p align="center">
  <img src="assets/apeiron-architecture.svg" alt="Apeiron system architecture" width="100%" />
</p>

## Key Verified Results (`166` Rust Tests + Live GPU Runs)

| Suite | Command / Script | Headline Verified Result |
|---|---|---|
| **Kres Zero-Prior RSI (v5 Pure)** | `kres/apeiron/run_kres_rsi.py` (`ABLATION_MODE=pure_rsi`) | **0 teacher code / 0 defer anchors** on `Qwen2.5-Coder-3B`: **`0.0% → 50.0%`** disjoint Sealed `gen=999` Tick-0 Knowing (`100%` Defer, `0` violations), **`50.0%` Wake Std / `56.2%` All**, `50.0%` AZR, compiled `ring 0` `fnv1a-step`, **`L0 → L1` Fresh Reset `45.83` (`100%` Gen-1 Retention)** |
| **Masonry-LM vs Flat Byte (Kres)** | `scripts/masonry_bpb_bakeoff.py --with-prefix-cache` | Matched `2.45M` params (`0.0` causality leak): **`FrozenMasonry + PostHocCache` (`162` gate params)** beats every arm at **`2.2257` Val BPB / `2.4224` OOD BPB** (vs `FlatByte+Cache` `2.3195 / 2.5757`); pure `Masonry-LM` matches `FlatByte` in `59.7%` of bytes |
| **Fractal LSM Compactor** | `--compactor` | 25-packet stress run (`137.5 ms`): `5` L1 + `1` L2 compactions, `20` macros (`11` stacked), `6` red-team loophole catches, **`100.0%` Gen-1 Retention @ Packet 25** |
| **Contrast Governor + DGM Evo** | `--evo` | Closed-loop Dilution ($U_g$) vs Sterility ($\Sigma_g$) meta-homeostat (Hill $N_{\text{eff}}$, Popoviciu contrast, immutable `I(i)` floor); disjoint `gen=999` sealed test **`+12.5 pp` Pass (`68.8% → 81.2%`)**, **`-47.1` calls**, **`+7.45` Score** |
| **Two-Binary Kernel Isolation** | `--dgm-patch` + `kernel_verifier` | Pre-built `kernel_verifier` binary with `/dev/urandom` nonce-authenticated verdicts + `#![forbid(unsafe_code)]`; spoofed candidate stdout rejected |
| **Sealed Anti-Gaming Audit** | `--sealed-eval` | **`98.78` (`ACCEPT_NEW_BEST`)**, `B3` **`86.7%`**, `B4` **`88.9%`** at **`15.9 calls/ep`**, `100.0%` Defer, `100.0%` Wall #2 Edge F1 |
| **Continual Learning** | `--wakesleep` | `Wake/Sleep` **`B_Pass 76.7%`**, **`AllPass 85.0%`**, **`17.1` calls/ep** (`5.1×` fewer than Interl EWC), `93.3%` Phase-A retention, `0` evictions |
| **Wall #2 Discovery & Learned Basis** | `--wall2` / `--raw-wall2` | Unsupervised `0.95 * d_min` collision margins lift 20-chunk Hand `66.7% → 90.0%`; raw `LearnedSensoryBasis` (zero hand-crafted basis) hits **`86.7%`** (`100%` Defer) on real 20-chunk hand |
| **3D 6-DOF Articulated Hand** | `--sim3d` | `B4 3D` **`100.0%`** clean (`24.7` calls/ep) & **`100.0%`** Noisy-TV (`24.0` calls, `9.25×` drift reduction) |

Full tables, ablations, pre-hardening progression, and honest limitations are in [`docs/PAPER.md`](docs/PAPER.md).

## Layout

- `src/` — 17 library modules + `lib.rs` + CLI binary `main.rs` (19 files, `39,828` LOC, `104`+ tests):
  - `math.rs` — 2D vector math, exact angle gradients, Christer Ericson segment distance, `SplitMix64` PRNG
  - `rig.rs` — Independent `MicroChunk`s, `OverlapTiePoint`s, `MacroScaffold`, 6-chunk arm & 20-chunk 5-finger branching hand
  - `senses.rs` — Kinematic, tilted-gravity Physics, Visual/Style analytical senses + strict zero-gradient `BlackBoxVerifier`
  - `homeostat.rs` — 4-signal homeostatic controller (`Strain`, `Progress`, `Frustration`, `Boredom`), bottom-up tree strain propagation, Schmitt hysteresis, orthogonal `MacroReset`
  - `policy.rs` — Rest-pose residual `MonolithicPolicy` vs. `FactoredChunkPolicy` (Tree-BPTT), EWC Fisher consolidation, L2 Sleep trust-region clamping, 128-byte `ArchiveSpillFilter` Bloom spillover & `CapacityStatus`
  - `idm.rs` — Pure black-box `BilinearJacobian` (Cauchy IRLS + L2 trust-region anchor + isolated bipartite babbling), 3-regime `AmbientNoiseGate` (Noisy-TV filter), Dory 2.0 `(tau, kappa)` loop-conditioned `DirectChunkIdm`, damped Gauss-Newton `ChunkWorldSurrogate`, SumTree replay
  - `curriculum.rs` — Homeostatic prerequisite scaffolding + impossible-task quarantine
  - `mutator.rs` — Goldilocks UCB1 `ConstraintMutator` (LockedFinger, TiltedGravity, NarrowedSupport, JointFatigue, PrecisionStyle, CompoundPair)
  - `solver.rs` — Analytical + black-box trust-region fast loops with NeDO-inspired Divide-and-Truncate (DAT) step bisection, tick-0 kinematic-integrity fallback, self-speculative sparse IDM, `WakeSleepPendulum`
  - `bench.rs` — All ablation, elastic, curriculum, mutator, buffer-matched wake/sleep, and autonomy benchmarks
  - `discovery.rs` — Wall #2 unsupervised chunk/tie-point/invariant & empirical `0.95 * d_min(i, j)` collision-margin discovery from raw unlabeled 2D trajectories (`--wall2`) + degraded/noisy-sensor black-box stress test (`--noisy-bb`)
  - `raw_wall2.rs` — Raw-observation Wall #2 discovery from noisy `80×80` grayscale pixel frames (blob detection + Hungarian tracker) and noisy `R^64` random-projected latents (`--raw-wall2`)
  - `real_code.rs` — Real `/usr/bin/python3`-compiled & executed multi-function Python synthesis with live seam contracts, AST/builtin bans, unmodified `HomeostatState` (`--real-code`), and AZR self-play + Sleep-compiled Python helpers (`--azr`)
  - `sim3d.rs` — Full 3D 6-DOF articulated 20-chunk hand, 3D sphere grasping & force closure, 3D `BilinearJacobian` + 6×6 Gauss-Newton + NeDO-DAT, 3D Wall #2, and isometric 3D SVG (`--sim3d`)
  - `synth.rs` — Cross-domain discrete Compositional Program Synthesis (`923,521`-program search space) reusing unmodified `HomeostatState`, Wake/Sleep EWC `Mlp`, Goldilocks Mutator (`--synth`), and DreamCoder Wake-Sleep capability compilation (`--synth-rsi`)
  - `telemetry.rs` — ReiShI-inspired sealed held-out evaluator (`--sealed-eval`), Archive-as-Baseline monotonic ratchet (`telemetry/sealed_archive.jsonl`), and DuckDB/Parquet-ready NDJSON/CSV exporter (`--telemetry` / `--json`)
  - `viz.rs` — Zero-dependency 4-panel (V1–V4) and 5-panel (B0–B4) SVG comparison renderer with tilted CoM plumb lines
  - `main.rs` — CLI entrypoint wiring all benchmark flags
- `docs/RSI_PAPERS.md` — Literature mapping for Level-1+ RSI (DreamCoder, Voyager, AZR, OMNI-EPIC, SEAL, DGM)
- `docs/ideaML.md` — Original full ~24.7k-line source document
- `docs/parts/` — Clean 8-part thematic split of `ideaML.md` with `README.md` index
- `svgs/` — Rendered 4-panel V1–V4 and 5-panel B0–B4 comparison SVGs

## Usage

```bash
# Run all 104+ unit tests (2D/3D FD checks, CLS hardening, Wall #2 margins, raw pixels, synth/DreamCoder, real Python/AZR, ReiShI ratchet)
cargo test --release

# Core ablations + SVG exports
cargo run --release -- --arm --hand --svg
cargo run --release -- --blackbox --svg

# Dory 2.0 elastic budget scaling + self-speculative verification
cargo run --release -- --elastic

# Continual learning & open-ended autonomy suites
cargo run --release -- --curriculum --mutator --wakesleep --autonomy

# Wall #2 unsupervised discovery (2D coords, raw noisy pixels, R^64 latents) & noisy black-box
cargo run --release -- --wall2 --raw-wall2
cargo run --release -- --noisy-bb

# Cross-domain non-physics proofs: Compositional DSL + Real Python 3.14 Interpreter Synthesis (+ Level-1 RSI flags)
cargo run --release -- --synth --real-code
cargo run --release -- --synth-rsi --azr

# Full 3D 6-DOF articulated hand physics + 3D Wall #2 + isometric 3D SVG
cargo run --release -- --sim3d

# ReiShI-style sealed evaluation (private seeds + Archive-as-Baseline ratchet + JSONL/CSV telemetry)
cargo run --release -- --sealed-eval
cargo run --release -- --arm --hand --blackbox --telemetry

# Run everything
cargo run --release -- --all --svg
```
