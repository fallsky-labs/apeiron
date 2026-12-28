# RSI & Open-Ended Capability Literature Reference (Phialba -> Apeiron)

Curated, high-signal papers directly mapped onto concrete mechanisms in `phialba` (candidate future name: **Apeiron**).

---

## 1. Level-1 Capability Compilation & Library Learning

### DreamCoder (Ellis et al., 2020 — `arXiv:2006.08381`)
- **Title**: *DreamCoder: Growing generalizable, interpretable knowledge with wake-sleep Bayesian program learning*
- **Core Algorithm**:
  - **Wake**: Solve tasks via neurally guided program search over the current library.
  - **Sleep — Abstraction (Compression)**: Refactor recurring sub-expressions across solved programs into new named primitives maximizing Bayesian MDL / description-length compression.
  - **Sleep — Dreaming**: Synthesize imagined tasks from the expanded library to train the recognition model.
- **Integration Target**: `src/synth.rs` (`CapabilityLibrary` / `CompiledMacro` mining recurring 2–3 stage `Instruction` sub-chains with `SeqSignature` overlap contracts + banned-op safety) and `src/real_code.rs` (`PythonCapabilityLibrary` compiling recurring chunk compositions into verified Python helpers).

### Voyager (Wang et al., 2023)
- **Title**: *Voyager: An Open-Ended Embodied Agent with Large Language Models*
- **Core Algorithm**: Automatic curriculum + executable code action space + retrievable skill library indexed by descriptions/outcomes.
- **Integration Target**: Composable skill contracts (`CapabilityContract`: preconditions, expected `SeqSignature`/`SeamSig` delta, empirical reliability, cost in verifier calls).

---

## 2. Zero-Data Self-Play & Open-Ended Curricula

### Absolute Zero / AZR (Zhao et al., 2025 — `arXiv:2505.03335`)
- **Title**: *Absolute Zero: Reinforced Self-play Reasoning with Zero Data*
- **Core Algorithm**:
  - Single agent alternates **Proposer** (curriculum generator) and **Solver** using a real code executor as objective verifier over `(program p, input i, output o)` triplets.
  - Covers three reasoning modes: **Deduction** (`p, i -> o`), **Abduction** (`p, o -> i`), and **Induction** (`(i, o) pairs -> p`).
  - Task validation filters out invalid, trivial, or unsolvable proposals via learnability reward.
- **Integration Target**: `src/real_code.rs` (`AzrSelfPlayProposer` backed by live `/usr/bin/python3` `PythonWorker`) + `src/mutator.rs` (upgrading from 6 fixed handicap archetypes to open-ended verifiable task proposal).

### POET -> OMNI -> OMNI-EPIC (Wang, Zhang, Faldor, Cully, Stanley, Clune, 2019–2025, ICLR 2025)
- **Title**: *OMNI-EPIC: Open-endedness via Models of human Notions of Interestingness with Environments Programmed in Code*
- **Core Algorithm**: Co-evolves environments and reward functions *in code* while filtering by both **learnability** (Goldilocks learning progress) and **interestingness/novelty** (preventing infinite farming of trivial learnable variations).
- **Integration Target**: `HomeostatState` `Boredom` signal + `AzrSelfPlayProposer` non-triviality/novelty gate (rejecting identity/constant outputs and duplicate signatures).

---

## 3. Weight-Space Self-Adaptation (Sleep Consolidation)

### SEAL (Zweiger, Pari, Guo, Akyürek, Kim, Agrawal, MIT, 2025 — `arXiv:2506.10943`)
- **Title**: *Self-Adapting Language Models*
- **Core Algorithm**: Instead of raw SFT on transcripts, the model generates structured **"self-edits"** (synthetic study notes, restructured derivations, optimization directives), applies them as persistent weight updates, and rewards self-edits via RL based on **downstream held-out task gain**.
- **Integration Target**: Future `sleep_lora` / local-LLM Sleep consolidation (replace raw solved-draft SFT with structured self-edits scored against held-out sealed probes).

### STaR (Zelikman et al., 2022)
- **Title**: *STaR: Self-Taught Reasoner Bootstrapping Reasoning With Reasoning*
- **Core Algorithm**: Iterative rationale generation filtered by exact verifier outcomes + rationalization on failures.
- **Integration Target**: Hindsight failure-to-fix distillation during Sleep.

---

## 4. Empirical Self-Modification & Anti-Gaming Archives

### Darwin Gödel Machine / DGM (Zhang, Hu, Lu, Lange, Clune / Sakana AI, 2025 — `arXiv:2505.22954`, ICLR 2026)
- **Title**: *Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents*
- **Core Algorithm**: Replaces Schmidhuber's intractable formal-proof Gödel Machine with an **open-ended evolutionary archive (tree)** of empirically validated self-modifying coding agents. Samples diverse stepping-stone parents rather than greedy single-head hill-climbing; boosted SWE-bench `20.0% -> 50.0%` and Polyglot `14.2% -> 30.7%`.
- **Integration Target**: `src/telemetry.rs` — upgrade single-head `sealed_archive.jsonl` ratchet into a **stepping-stone archive** with rotating unseen holdout splits so L4 self-edits cannot overfit static sealed seeds.

### STOP (Zelikman et al., 2023), ADAS (Hu, Lu, Clune, 2024), Gödel Agent (Yin et al., ACL 2025), SICA (Robeyns et al., 2025 — `arXiv:2504.15228`)
- **Core Algorithm**: Self-referential code/scaffolding optimizers that rewrite their own orchestration, search heuristics, and tools under empirical benchmark evaluation.
- **Integration Target**: Bounded Level-4 harness evolution (proposing Rust patches to `solver.rs` / `mutator.rs` / `policy.rs` gated by `cargo test --release` + rotating sealed holdouts).

### AlphaEvolve (Novikov et al., Google DeepMind, 2025) & AIDE² (Srikanth et al., 2026)
- **Core Algorithm**: Evolutionary code mutation gated by fast automated evaluators (AlphaEvolve) and multi-day autonomous research-agent self-editing with explicit **reward-hacking suppression** and OOD transfer checks (AIDE²).
- **Integration Target**: Keep the **Immutable Trusted Kernel** (`senses.rs` verifiers, `PythonWorker`, `telemetry.rs` sealed holdouts, `Regime::Defer >= 90%` safety floor) strictly read-only to any self-modifying outer loop.
