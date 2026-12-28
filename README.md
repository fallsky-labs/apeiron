![Phialba — Radiant (03 Solar Aureate)](assets/phialba_radiant_banner.png)

# Phialba ($\Phi$ + *Alba*)

Zero-dependency Rust research suite for homeostatically regulated, closed-loop active skill acquisition — originally extracted, patched, compiled, and expanded from `docs/ideaML.md` (~24.7k lines) into a zero-dependency crate (17 library modules + `lib.rs` + `main.rs`, `39,828` LOC, `104`+ unit tests, `0` clippy warnings) covering 2D/3D articulated physics, CLS-hardened noise gating / trust-region bounds / 128-byte spillover Bloom filters, Wall #2 raw-pixel/latent discovery with unsupervised empirical collision margins, real Python 3.14 interpreter-verified code synthesis, Level-1 RSI (DreamCoder Wake-Sleep compilation + Absolute Zero self-play), and ReiShI-style sealed anti-gaming telemetry.

- **Brand Kit (`Radiant · 03 Solar Aureate`: `#FFFFFF`, `#FFF8E5`, `#F9DE94`, `#E8B94F`, `#C68F1D`)**:
  - 1:1 Square Icon: `assets/phialba_radiant_icon.png` · `assets/phialba_radiant_icon.svg`
  - 16:9 Horizontal Banner: `assets/phialba_radiant_banner.png` · `assets/phialba_radiant_banner.svg`
- **Technical Report (Draft)**: [`docs/PAPER.md`](docs/PAPER.md)
- **RSI Literature Mapping**: [`docs/RSI_PAPERS.md`](docs/RSI_PAPERS.md)

## Key Verified Results (`phialba v0.1.0`, CLS-Hardened)

| Suite | Command | Headline Verified Result |
|---|---|---|
| **Sealed Anti-Gaming Audit** | `--sealed-eval` | **`98.78` (`ACCEPT_NEW_BEST`)**, up from `90.70 → 97.98`; `B3` **`86.7%`**, `B4` **`88.9%`** at **`15.9 calls/ep`**, `100.0%` Defer, `100.0%` Wall #2 Edge F1 |
| **2D Wall #1 Black-Box** | `--blackbox` | `B4` **`93.3%`** (`80.0%` Grip, `30.5 calls/ep`) · `B3` **`83.3%`** (`60.0%` Grip, `80.5 calls/ep`) vs. `B1 SPSA` `66.7%` (`0.0%` Grip, `94.0 calls/ep`) |
| **2D Noisy-TV Stress (L3)** | `--noisy-bb` | CLS-hardened `B4` **`47.2%`** (`100.0%` Splay, `57.7` calls, `16,925` drops, `48` clips, `0.1200` drift) vs. Raw `44.4%` (`75.0%` Splay, `65.2` calls, `0.1871` drift); opt-in `lm_gamma = 16.0` lifts dev `B4` to `96.7%` and `L1/L2/L3` to `69.4% / 69.4% / 52.8%`, kept opt-in (`DEFAULT_LM_GAMMA = 0.0`) after sealed regression (`97.47` vs `98.78`) |
| **Continual Learning** | `--wakesleep` | `Wake/Sleep` **`0` evictions (`NOMINAL`)**, **`26.9`** vs `87.3` calls/ep (`3.25×` fewer), `B_InitE` **`12.12`** vs `22.40`, `B_Pass` **`56.7%`** vs `53.3%` (`Bal 256` `76.7%` vs `73.3%` AllPass) |
| **Mutator & Coupled Autonomy** | `--mutator` / `--autonomy` | Aligned RNG salts (`MUTATOR_INIT_SALT`/`MUTATOR_TRAIN_SALT`): 7b & 7c Arm 1/2 match bit-for-bit (`83.3%/83.3%`, `83.3%/76.7%`); **`B3 Mutator + Wake/Sleep`** **`87.5%` StdPass / `90.0%` OODPass** (`OODInit 9.36`, `66.3` calls, `0` evicts, `NOMINAL`); across 5 fresh seeds `Mutator` beats `Static` 4/5 (`+6.7 pp` Std, `+4.0 pp` OOD) |
| **Wall #2 Discovery** | `--wall2` / `--raw-wall2` | **`100.0%`** Edge/Tie P/R, `Root=YES`, `0` ID swaps; unsupervised `0.95 * d_min(i, j)` empirical collision margins lift 20-chunk Hand **`66.7% → 90.0%`** ($\sigma=0.000$, `Fail(C) 10→2`), **`66.7% → 86.7%`** ($\sigma=0.005$, `Fail(C) 10→0`), and noisy $\mathbb{R}^{64}$ latent **`66.7% → 83.3%`** (`100.0%` Arm) |
| **Real Python 3.14 Synthesis** | `--real-code` | `C4` **`100.0%`** OOD (`BannedAST`), **`100.0%`** Defer (`87.3` vs `160.0` evals), **`1.000`** StyleDiv, `66.7%` Std Pass (`56.7` evals/ep) |
| **Level-1 RSI (DreamCoder + AZR)** | `--synth-rsi` / `--azr` | DreamCoder (`src/synth.rs`): `Gen 0: 25.0% / 230.9c → Gen 1: 50.0% / 185.2c`, `Gen 2: 37.5% / 187.0c`, **`83.3%` BanPass**, **`100%` Defer**, `0` violations · AZR (`src/real_code.rs`): **`53.8%`** accept (deduction/abduction + OMNI filter) + Sleep helpers **`2/5 → 5/5` solved**, **`310 → 111` evals (`2.79×`)**, strict AST-ban compliance |
| **3D 6-DOF Articulated Hand** | `--sim3d` | `B4 3D` **`100.0%`** clean (`24.7` calls/ep, `11.8×` fewer than SPSA `292.1`) & **`100.0%`** Noisy-TV (`24.0` calls, `135/135` drops, **`9.25×`** drift reduction `3.2379 → 0.3500`) |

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
