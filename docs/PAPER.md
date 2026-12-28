![Phialba — Radiant (03 Solar Aureate)](../assets/phialba_radiant_banner.png)

# Phialba: Homeostatically Regulated Closed-Loop Skill Acquisition via Overlapping Local Invariants and Black-Box Inverse Models

**Status:** Internal Technical Report Draft (Pre-Publication)  
**Codebase:** Zero-dependency Rust (`phialba` v0.1.0, `edition = "2021"`, `opt-level = 3`, `lto = "thin"`, 39,828 LOC across 19 source files, 104+ unit tests, 0 clippy warnings)  
**Primary Artifacts:** `src/*.rs`, `telemetry/runs.jsonl`, `telemetry/metrics.csv`, `telemetry/sealed_archive.jsonl`, `svgs/*.svg`, `assets/phialba_radiant_*`, [`docs/RSI_PAPERS.md`](RSI_PAPERS.md)

---

## Abstract

Frozen one-shot predictors fail systematically under contact-rich physical constraints, subjective style multiplicity, unsolvable goals, and non-stationary continual learning: averaging across valid solutions collapses onto invalid poses, open-loop inference cannot detect constraint violation, and monolithic models offer no principled mechanism to defer impossible tasks or adapt online without forgetting. We present **Phialba**, an online, homeostatically regulated closed-loop control-and-learning architecture implemented in zero-dependency Rust. The system replaces frozen one-shot regression with five coupled primitives: (1) multi-scale **overlapping local chunks** bound by horizontal seam tie-points and a vertical macro-scaffold; (2) a **satisficing desired region** $R(I, S)$ that enforces hard invariants $I$ while zeroing gradients once inside tolerance to preserve subjective style $S$; (3) a four-signal **homeostatic controller** separating fast strain $S_t$, medium progress $P_t$, slow frustration $F_t$, and slowest boredom $B_t$ with strict timescale ordering, Schmitt-trigger hysteresis, orthogonal tree-aware `MacroReset`, and honest `Regime::Defer`; (4) **factorized black-box local sensitivity models** (`BilinearJacobian`, 1,824 parameters learned from zero via isolated bipartite motor babbling and Cauchy IRLS) paired with 4×4 damped Gauss-Newton planning and NeDO-inspired step bisection; and (5) **Wake/Sleep EWC consolidation** coupled to a Goldilocks UCB1 constraint mutator.

On a strict zero-gradient 20-chunk, 5-finger articulated hand benchmark verified by a private held-out evaluation suite (ReiShI-style Archive-as-Baseline monotonic ratchet), the proposed adaptive forward surrogate (`B4`) and direct inverse model (`B3`) raise the composite sealed score across three ratified snapshots from **90.70 → 97.98 → 98.78 (`ACCEPT_NEW_BEST`)**. On the CLS-hardened sealed run (`run_id 1798226074`), `B4` achieves **88.9% overall pass** (**66.7% Grip**, **15.9 verifier calls/ep**, **100.0% deferral honesty**) and `B3` achieves **86.7% overall pass** (**60.0% Grip**, **88.1 calls/ep**), compared to **64.4%** (**0.0% Grip**, **142.0 calls/ep**) for 2-point SPSA (`B1`) and **66.7%** (**0.0% Grip**) for frozen offline motor babbling (`B2`). On the dev split, `B4` reaches **93.3% overall pass** (**80.0% Grip**, **30.5 calls/ep**) and `B3` reaches **83.3%** (**60.0% Grip**, **80.5 calls/ep**) versus **66.7%** (**0.0% Grip**, **94.0 calls/ep**) for `B1` (an opt-in adaptive Levenberg-Marquardt damping candidate `lm_gamma = 16.0` lifts dev `B4` to **96.7%** and noisy `L1/L2/L3-CLS` to **69.4% / 69.4% / 52.8%**, but regresses `--sealed-eval` to `97.47`, so the ratchet retains `DEFAULT_LM_GAMMA = 0.0`). Under sequential continual learning (Phase A: Splay+Pinch → Phase B: Grip only), the CLS-hardened `Wake/Sleep Pendulum` maintains **0 evictions (`NOMINAL`)**, **3.25× fewer verifier calls** (**26.9 vs. 87.3 calls/ep**), and lower Phase-B tick-0 error (**12.12 vs. 22.40 `B_InitE`**) with **+3.3 pp Phase-B plasticity** (`56.7% vs. 53.3%`) over buffer-matched Interleaved EWC (`Bal 256`), though CLS-hardened `B3` also boosts `Bal 256` to **76.7% combined / 100.0% Phase-A retention** (versus **73.3% / 90.0%** for Wake/Sleep). Under RNG-aligned coupled autonomy (`--mutator` / `--autonomy`), `B3 Mutator + Wake/Sleep` reaches **87.5% StdPass / 90.0% OODPass** (`OODInit 9.36`, `66.3` calls, `0` evictions, `NOMINAL`), and across 5 fresh seeds `Mutator` outperforms `Static` on 4/5 (**+6.7 pp StdPass, +4.0 pp OODPass**). We further validate unsupervised topology discovery from shuffled 2D coordinates, raw noisy `80×80` pixels, and noisy $\mathbb{R}^{64}$ random-projected latents (**100.0% Edge/Tie precision and recall, 0 ID swaps**), with unsupervised empirical `0.95 * d_min(i, j)` collision-margin capping lifting 20-chunk hand blind pass from **66.7% → 90.0%** ($\sigma=0.000$), **66.7% → 86.7%** ($\sigma=0.005$), and **66.7% → 83.3%** (noisy $\mathbb{R}^{64}$ latent). Beyond physics, we verify cross-domain transfer of the unmodified `HomeostatState` to discrete compositional program synthesis ($31^4 = 923{,}521$ programs, **100.0% Defer**, **41.7% OOD BannedOp**, **0.5000 StyleDiv**), real `/usr/bin/python3`-executed Python 3.14 code synthesis (**100.0% OOD BannedAST**, **100.0% Defer**, **1.000 StyleDiv**), Level-1 RSI additions via DreamCoder Wake-Sleep capability compilation (`--synth-rsi`: `Gen 0: 25.0% / 230.9c → Gen 1: 50.0% / 185.2c`, `83.3%` BanPass, `100%` Defer) and Absolute Zero self-play + Sleep-compiled Python helpers (`--azr`: `53.8%` acceptance, `2/5 → 5/5` solved, `310 → 111` evals, `2.79×` reduction), and full **3D 6-DOF articulated hand grasping** (**100.0% clean** and **100.0% Noisy-TV** pass with **9.25× drift reduction** and **11.8× fewer calls** than 3D SPSA). We close with a candid analysis of remaining domain engineering, sensor-noise degradation, buffer-starvation effects under `is_policy_compatible()`, and residual discovery limits.

---

## 1. Introduction

Standard end-to-end visuomotor and sequence-prediction pipelines frame skill execution as a frozen, single-pass mapping $f_\theta: x \mapsto \hat{y}$. This formulation creates four concrete failure modes documented throughout our ablations:

1. **Mode averaging over valid manifolds:** When a task admits multiple distinct valid configurations satisfying hard physical invariants $I$ under different subjective styles $S$ (e.g., compact-coiled vs. stretched-lanky grasp silhouettes), supervised regression on canonical labels collapses style diversity to near zero (`StyleDiv = 0.031–0.038` on the 20-chunk hand `V1` baseline).
2. **Open-loop fragility under hard contact constraints:** On 5-finger grasping, an open-loop monolithic baseline fails almost every grasp (`0.0–4.0%` Grip pass), and even naive local repair without multi-sense triangulation (`V2`) degrades to `0.0%` Grip pass by violating cross-finger collision and torque invariants.
3. **Inability to refuse impossible goals:** Standard predictors emit a plausible-looking hallucination for geometrically impossible tasks (e.g., oversized boulders exceeding finger span), yielding `0.0%` deferral honesty and polluting replay buffers during continual learning.
4. **Black-box blindness (Wall #1) and fixed topology (Wall #2):** Real environments do not expose exact analytical derivatives $\nabla_x \phi(x)$ or ground-truth kinematic graphs.

**Phialba** addresses these failures by treating skill acquisition as a *coupled two-timescale closed-loop system*: a slow policy proposes an inexpensive tick-0 residual draft, a fast loop negotiates overlapping local constraints against a strict black-box verifier regulated by a homeostatic controller, and solved episodes distill back into slow weights during isolated Sleep swings.

### Summary of Contributions
- **Formal Architecture (`src/rig.rs`, `src/senses.rs`, `src/homeostat.rs`):** Multi-scale overlapping chunks, satisficing region $R(I, S)$, and a validated 4-signal homeostatic controller with tree-local strain propagation and orthogonal `MacroReset`.
- **Factorized Black-Box Inverse Physics (`src/idm.rs`, `src/solver.rs`):** A compile-time gradient barrier (`BlackBoxReport`) cracked via isolated bipartite depth-parity babbling, 1,824-parameter Cauchy IRLS `BilinearJacobian`, tendon propagation, damped Gauss-Newton planning, NeDO-inspired DAT step bisection, and Dory 2.0 self-speculative sparsity.
- **Continual Learning & Open-Ended Autonomy (`src/policy.rs`, `src/curriculum.rs`, `src/mutator.rs`):** Parameter-matched Tree-BPTT residual policies, Wake/Sleep Pendulum with novelty-triggered sleep pressure, prerequisite scaffolding with immutable physical cores, and a Goldilocks UCB1 `ConstraintMutator`.
- **Structure Discovery & Cross-Domain Transfer (`src/discovery.rs`, `src/raw_wall2.rs`, `src/synth.rs`):** Unsupervised recovery of rigid chunks, seams, and joint bounds from shuffled 2D coordinates, raw noisy `80×80` pixels, and $\mathbb{R}^{64}$ latents; transfer of the unmodified `HomeostatState` to a 923,521-program discrete synthesis VM.
- **Anti-Gaming Evaluation (`src/telemetry.rs`):** Disjoint sealed seeds, a safety-gated composite score, an Archive-as-Baseline monotonic ratchet, and DuckDB-ready NDJSON/CSV telemetry.

---

## 2. Formal Architecture

Every component below maps one-to-one to modules and symbols under `src/`.

### 2.1 Multi-Scale Overlapping Primitives (`src/rig.rs`)

Rather than storing a single joint-angle chain where local errors drift down the tree, `RigState` decomposes an articulated body into $N$ independent spatial primitives (`MicroChunk`):

- **`MicroChunk`**: Owns both world-space endpoints `(anchor_a, anchor_b)`, rest `target_len`, `mass`, capsule `radius`, heavy-ball momentum `(mom_a, mom_b)`, and per-chunk homeostatic strain $s_{i,t} \in [0, 1]$. Owning both endpoints permits temporary seam clashes that are negotiated explicitly rather than hidden inside forward kinematics.
- **`OverlapTiePoint`**: Horizontal validation contract joining `(chunk_a, end_a)` and `(chunk_b, end_b)` with angular bounds $[\theta_{\min}, \theta_{\max}]$ and maximum static cantilevered torque $\tau_{\max}$.
- **`MacroScaffold`**: Vertical express anchors (`root_pin`, `guide_anchors`, `global_scale`) that prevent long-chain "telephone-game" drift across branching hierarchies.
- **Collision Matrix (`CollisionRule`)**: Symmetric pairwise table specifying `Ignore` (directly joined or fused palm bones) or `Collide { extra_margin, stiffness_scale }`.
- **Task Decomposition (`TaskSpec`)**: Splits every task into hard **`IntentInvariants`** ($I$: `point_targets`, `pinch_targets`, optional `object_grip`, `support_base_x`, `gravity`, `gravity_tilt`) and subjective **`StylePrior`** ($S$: `compactness`, `angularity`, `lean_bias`, satisficing radius `eps_tol`).

Two canonical rigs are evaluated:
- **6-Chunk Arm** (`RigState::build_articulated_arm`): 6 tapered segments (`seg_len = 1.0`), 5 tie-points, 2 guide anchors.
- **20-Chunk 5-Finger Hand** (`RigState::build_articulated_hand`): Carpal wrist hub (chunk 0), 5 metacarpals, 14 phalanges (2 Thumb, 3 each Index/Middle/Ring/Pinky), 19 tie-points, 11 guide anchors, and explicit 5-tier cross-finger capsule collision rules.

Both `RigState` and `Policy` store immutable rest poses (`rest_chunks`, `rest_guides`) and `spatial_span` relative to `root_pin`, plus BFS-derived tree metadata (`parent_chunk`, `topo_order`, `chunk_depth`, `sibling_frac`, `is_leaf`, `tie_descendants`).

### 2.2 Multi-Sense Verification & Desired Region $R(I, S)$ (`src/senses.rs`)

`evaluate_senses` evaluates three independent mathematical senses and attributes conserved scalar violations `chunk_violations[i]` to each chunk:

1. **Kinematic Sense (`eval_kinematic_sense`)**: Segment length stretch, overlap tie-point seam gap $\frac{1}{2} w_{\text{seam}} \|p_A - p_B\|^2$, and hinged relative joint-angle overflow outside $[\theta_{\min}, \theta_{\max}]$.
2. **Physics / Proprioceptive Sense (`eval_physics_sense`)**:
   - Center-of-Mass projection along tilted gravity vector $\mathbf{g}(\theta) = g_0(\sin\theta, -\cos\theta)$ onto $y = y_{\text{root}}$, clamped against `support_base_x`.
   - Static cantilevered joint torque $\tau_j = \sum_{k \in \text{desc}(j)} m_k (\mathbf{r}_k \times \mathbf{g}(\theta))$ exceeding `max_torque`.
   - Pairwise capsule-to-capsule penetration via Christer Ericson's segment-distance solver (`closest_points_segments` in `src/math.rs`), differentiated cleanly via the envelope theorem.
3. **Visual / Style Sense (`eval_visual_style_sense`)**: Point reach targets, pairwise opposition pinch (gap band + optional midpoint anchor), 5-finger circular object grip (surface shell, solid anti-penetration across all 20 chunks, and 2D force closure $\|\frac{1}{m}\sum_k \hat{\mathbf{u}}_k\| \le \text{closure\_tol}$), macro-scaffold guides, and three smooth style coordinates: normalized radius of gyration $\sigma_r$ (compactness), mean smooth absolute bend $\bar{\kappa}$ (angularity), and horizontal centroid offset (lean).

**Satisficing Desired Region $R(I, S)$.** Let $V_{\text{total}} = V_{\text{kin}} + V_{\text{phys}} + V_{\text{vis}}$. The excess error is:

$$E_t = \max\bigl(0,\; V_{\text{total}} - \varepsilon_{\text{tol}}\bigr).$$

When $E_t = 0$, the configuration resides inside $R(I, S)$ and `evaluate_senses` **zeroes all gradients**, halting optimization so subjective style $S$ is preserved rather than collapsed toward a single global minimum.

**Strict Black-Box Verifier Barrier (`BlackBoxVerifier` / `BlackBoxReport`).** For Wall #1 (`B1–B4`), `evaluate_black_box` computes scalar violations internally, **discards `chunk_grads` inside `src/senses.rs`**, and returns a `BlackBoxReport` type that contains no gradient field at compile time. Alongside the scalar losses, it emits a 19-D forward sensory residual per chunk (`ChunkSensoryDiff`, `SENSORY_DIFF_DIM = 19`):

| Group | Channels (Total = 19) | Dim |
|---|---|---:|
| Kinematic overlap gauges | `prox_seam_gap`, `dist_seam_gap`, `len_error`, `parent_angle_ovf` | 6 |
| Proprioceptive / physics | `com_offset_x`, `parent_torque_ovf`, `collision_pen`, `collision_dir` (+ local `collision_s` in context) | 5 |
| Intent & style comparator | `reach_delta`, `grip_shell_err`, `closure_vec`, `style_err[3]` | 8 |

Every query increments `BlackBoxVerifier::call_count`, ensuring exact, uncheated sample-efficiency accounting.

### 2.3 Four-Signal Homeostatic Controller (`src/homeostat.rs`)

`HomeostatState::tick` executes a four-state dynamical system driven strictly by excess error $e_t = \max(0, E_t)$ (gradient-free):

1. **Strain $S_t \in [0, 1]$** (fast EMA of half-saturated excess error; initialized to $\tilde{e}_0$ at tick 0):
   $$\tilde{e}_t = \frac{e_t}{e_t + e_0}, \qquad S_t = (1 - \alpha_s) S_{t-1} + \alpha_s \tilde{e}_t.$$
2. **Learning Progress $P_t \in [-1, 1]$** (medium EMA of normalized error drop; $P_0 = 0$):
   $$\delta_t = \operatorname{clip}\!\left(\frac{e_{t-1} - e_t}{e_{t-1} + e_0},\; -1,\; 1\right), \qquad P_t = (1 - \alpha_p) P_{t-1} + \alpha_p \delta_t.$$
3. **Frustration $F_t \in [0, 1]$** (slow stall integrator with active progress relief):
   $$d^{\text{stall}}_t = S_t \operatorname{clip}\!\left(1 - \frac{P_t}{p_{\min}},\; 0,\; 2\right), \qquad F_t = \operatorname{clip}\!\Bigl((1 - \gamma_f) F_{t-1} + \beta_f d^{\text{stall}}_t - \kappa_f \max(P_t, 0),\; 0,\; 1\Bigr).$$
   On a `MacroReset`, frustration undergoes **partial discharge** $F_t \leftarrow \rho_{\text{discharge}} F_t$ (retaining stall memory), sets refractory cooldown $\tau_{\text{cool}}$, increments reset count $r$, and snapshots `pre_reset_error`. Upon cooldown expiry, if $e_t \ge e_{\text{pre}}$ and $P_t \le 0$, `revert_recommended` restores the elitist `best_snapshot`.
4. **Boredom $B_t \in [0, 1]$** (slowest mastery and futility regulator):
   $$d^{\text{easy}}_t = (1 - S_t)\!\left(1 - \min\!\left(\frac{|P_t|}{p_{\min}}, 1\right)\right), \qquad d^{\text{fut}}_t = \mathbb{1}[r \ge r_{\max} \land c = 0],$$
   $$B_t = \operatorname{clip}\!\Bigl((1 - \gamma_b) B_{t-1} + \beta_b d^{\text{easy}}_t + \lambda_b d^{\text{fut}}_t - \kappa_b \max(P_t, 0),\; 0,\; 1\Bigr).$$

**Validated Control Invariants (`HomeostatConfig::validate`).** Default constants enforce strict timescale separation and Schmitt-trigger hysteresis ordering:

$$\alpha_s (0.50) > \alpha_p (0.20) > \beta_f (0.08) > \beta_b (0.06), \qquad 0 < F_{\text{pert,lo}} (0.20) < F_{\text{pert,hi}} (0.45) < F_{\text{reset,hi}} (0.75) \le 1.0.$$

Remaining defaults: $e_0 = 0.50$, $p_{\min} = 0.08$, $\gamma_f = 0.05$, $\kappa_f = 0.35$, $\rho_{\text{discharge}} = 0.40$, $\gamma_b = 0.02$, $\lambda_b = 0.35$, $\kappa_b = 0.40$, $F_{\text{reset,lo}} = 0.40$, $B_{\text{exit,hi}} = 0.75$, $S_{\text{mastery,max}} = 0.10$, $\tau_{\text{cool}} = 8$, $r_{\max} = 3$, $s_{\text{gate}} = 0.15$, $\mu_{\max} = 0.75$, and escalating reset radius $r_{\text{base}} = 0.25$, growth $1.6\times$, cap $1.20$.

**Bottom-Up Tree Strain Propagation & Plasticity Gating.** `HomeostatState::update_chunk_strains` computes saturated per-chunk violation $\tilde{e}_i$, then sweeps `topo_order.rev()` propagating $0.80 \cdot \tilde{e}_u$ from child $u$ to parent $p$ *only* (never leaking into unstrained sibling fingers). Each chunk's update is scaled by the quadratic plasticity gate $g(s_i) = s_i^2 / (s_i^2 + s_{\text{gate}}^2)$, freezing settled chunks, while momentum damping scales as $\mu(S_t) = \mu_{\max}(1 - 0.5 S_t)$ to suppress seam oscillation.

**Tree-Aware Orthogonal `MacroReset` (`apply_macro_reset`).** Before rewinding geometry to `best_snapshot`, the controller snapshots live jammed-branch strains. For each macro-scaffold guide ordered shallow-to-deep, it applies Gram-Schmidt orthogonalization against that guide's previous failed jump direction, scales amplitude by geometric reset radius, relative depth span, and branch strain gain ($0.65 + 0.55 s_{\text{sub}}$), and propagates coupled `(parent → child)` endpoint shifts down `topo_order` so **all overlap tie-point seams stay intact to $< 10^{-10}$**. When $r \ge r_{\max}$ and $B_t \ge B_{\text{exit,hi}}$, the controller emits `Regime::Defer`, terminating futile compute without contaminating slow weights.

```mermaid
stateDiagram-v2
    [*] --> Refine
    Refine --> Perturb : "F_t >= 0.45 (r < r_max)"
    Perturb --> Refine : "F_t <= 0.20 (Schmitt exit)"
    Refine --> MacroReset : "F_t >= 0.75 & cd == 0 & r < r_max"
    Perturb --> MacroReset : "F_t >= 0.75 & cd == 0 & r < r_max"
    MacroReset --> Refine : "rho_discharge * F_t, cd = tau_cool"
    Refine --> Consolidate : "B_t >= 0.75 & S_t <= 0.10"
    Perturb --> Consolidate : "B_t >= 0.75 & S_t <= 0.10"
    Refine --> Defer : "B_t >= 0.75 & r >= r_max"
    Perturb --> Defer : "B_t >= 0.75 & r >= r_max"
    Consolidate --> [*]
    Defer --> [*]
```

### 2.4 Wall #1: Black-Box Local Inverse Dynamics (`src/idm.rs`, `src/solver.rs`)

Earlier exploratory black-box baselines—including blind zero-order perturbation (`B1 SPSA`), frozen offline babbling (`B2`), and naive unfactored black-box regression over confounded multi-joint moves—all collapsed to **0.0% pass on 5-finger object grasping** due to two structural traps: (i) non-convex action averaging across finger orientations and (ii) confounded credit assignment when adjacent chunks move simultaneously inside discontinuous capsule-contact switching boundaries.

We resolve both traps with a strictly zero-gradient, zero-`TaskSpec`-peeking pipeline:

1. **Chunk-Local Orthonormal Frame (`ChunkFrame`) & Tactile Context**: Each chunk transforms `ChunkSensoryDiff` and actions $(\Delta a, \Delta b) \in \mathbb{R}^4$ into its own bone frame $(\hat{u}, \hat{v})$, achieving rotational equivariance across all 5 finger angles. `encode_chunk_context_with_diff` supplies 16 features: 12 geometry/anatomy values + 4 local tactile readings (`col_active`, `col_s`, `col_u.x`, `col_u.y`).
2. **Pure Sensory Bilinear Basis (`encode_sensory_basis`, `PHI_DIM = 24`)**: Constructs 24 basis features $\phi(c, z_t)$ purely from active contact geometry, reach unit direction, shell sign, closure flags, joint overflow flag, bone length fraction, `is_leaf`, and `is_root`—containing zero hardcoded physics weights or signs.
3. **Zero-Initialized `BilinearJacobian` (1,824 params)**: Maps $\phi \mapsto J_\theta(\phi) \in \mathbb{R}^{19 \times 4}$ (`19 × 24 × 4 = 1,824` weights). Sensor-modality masking (`channel_phi_active`) prevents collinear cross-talk between unrelated channels, and interior ReLU-kink gating (`channel_active_for_fit`) excludes exit boundaries from slope regression.
4. **Isolated Bipartite Depth-Parity Motor Babbling (`run_motor_babbling`)**: Phase 0 runs `1,200` ticks (dev; `1,000` sealed) using **`4%` zero-anchor**, **`85%` isolated bipartite depth-parity poking** (`chunk_depth[i] % 2 == tick % 2`) so adjacent chunks never confound each other's seam causality, and **`11%` correlated branch pokes**. Transitions enter an $O(\log N)$ SumTree `TransitionBuffer` whose tournament eviction **protects isolated babbling entries** from being overwritten by confounded online post-PBD steps.
5. **Cauchy IRLS Robust Ridge Fit (`BilinearJacobian::fit_ridge`)**: Fits each channel from zero with ridge regularization (`eff_reg >= 1e-2`) and 3-iteration Cauchy IRLS (`robust_scale = 0.03` for contact/angle/shell channels, `0.25` for reach) to reject discontinuous nearest-collider switching outliers.
6. **Bottom-Up Tendon Sensory Propagation (`compute_tendon_reach_world`)**: Uses only `BlackBoxReport.chunk_diffs` and rig anatomy to propagate distal fingertip `reach_delta` upward (`ATTEN = 0.75`, averaged at branching hubs, stopping before wrist hub 0) so inner phalanges assist fingertip reach rather than fighting PBD seams.
7. **Two Head-to-Head Learned Controllers (`LearnedIdm`)**:
   - **`DirectChunkIdm` (`B3`, 4,048 params with `LoopConditioner`)**: Combines `BilinearJacobian` (1,824), a 4-DOF adaptive gate MLP (`[24, 16, 4]`), and a zero-initialized Dory 2.0 `LoopConditioner` (`[18, 24, 52]`) over 4-band Fourier-encoded $(\tau, \kappa)$ coordinates ($\tau = (t+1)/k$, $\kappa = k/K_{\max}$). Outputs gated first-order reflex $\Delta x = \hat{\beta} \odot (J_\theta^\top \Delta z_{\text{des}})$, modulating the desired reduction fraction $\beta(\tau, \kappa)$ with budget urgency.
   - **`ChunkWorldSurrogate` (`B4`, 1,824 params)**: Uses `BilinearJacobian` as a learned forward world model and solves the 4×4 damped Gauss-Newton normal equations exactly per chunk:
     $$\bigl(J_\theta^\top W J_\theta + \lambda_{\text{tr}} I\bigr)\Delta x = -J_\theta^\top W z_t, \qquad \lambda_{\text{tr}} = 0.70,$$
     using `DEFAULT_SURROGATE_WEIGHTS` (zeroing discontinuous `collision_pen_vec` channels 9–10 while keeping smooth `collision_pen` = 260, `grip_shell_err` = 60, `closure_vec` = 1,500). An opt-in step-norm-preserving adaptive Levenberg-Marquardt damping hook (`ChunkWorldSurrogate::lm_gamma`, driven by `reject_ema`) is also provided, with `DEFAULT_LM_GAMMA = 0.0` preserved by the ReiShI sealed ratchet (see §3 Table 4 note).

**Black-Box Fast-Loop Stabilization (`src/solver.rs`):**
- **Zero-gradient PBD continuity (`project_kinematic_seams`)**: Runs 2 iterations (4 for SPSA) on rig ties, bone lengths, joint stops, and self-collision exclusion only (zero `TaskSpec` or verifier reads).
- **NeDO-inspired 1-shot Divide-and-Truncate (DAT)**: When a full `Refine` step overshoots ($V_{\text{cand}} > V_{\text{cur}} + \text{slack}$ but within $+1.5$), `step_fast_loop_idm` bisects once to `DAT_TRUNC_ALPHA = 0.45`, counts the extra `verifier.evaluate` call honestly, accepts strictly improving truncated steps, and gently contracts `trust_scale` by `0.78×` to break limit cycles.
- **Dory 2.0 Self-Speculative Sparsity (`select_high_strain_chunks`)**: Halts at tick 0 in 1 verifier call if the policy draft lands inside $R(I, S)$; otherwise evaluates `LearnedIdm` only on strained/active chunks and their ancestor chain (with a top-$k$ thin-residual fallback preventing zero-active deadlock).
- **Tick-0 Kinematic-Integrity Fallback**: If an out-of-distribution slow-policy draft enters `run_episode_black_box` with `v_kinematic > 2.0` (`DRAFT_KIN_FALLBACK_THRESH`), the solver queries the clean rest pose (counting the extra verifier call honestly) and starts from rest if kinematic violation drops by more than `0.5`.

### 2.5 Continual Learning & Open-Ended Autonomy (`src/policy.rs`, `src/curriculum.rs`, `src/mutator.rs`, `src/solver.rs`)

- **Parameter-Matched Policies (`src/policy.rs`)**: `MonolithicPolicy` (`V1`) is sized analytically to match `FactoredChunkPolicy` (`V2–V4`, `B0–B4`: `macro_net` hidden 64 + shared tree-recurrent `micro_net` hidden 110 with 4-D latent parent→child messages, **22,608 params** on the 20-chunk hand). Both predict **rest-pose residuals** (`RESIDUAL_OUT_GAIN = 0.015`) to eliminate cold-start pretzel tangles. `FactoredChunkPolicy` trains via exact reverse-mode Tree-BPTT (`trace_grads`) regularized by online diagonal Fisher EWC (`consolidate_fisher`, `ewc_penalty`).
- **Wake/Sleep Pendulum (`WakeSleepPendulum` in `src/solver.rs`)**: Enforces strict phase separation. During `PendulumPhase::Wake`, slow policy weights stay **frozen** while the plastic IDM updates every 4 episodes and solved policy-compatible traces enter `wake_buffer` (cap 64), scored by live depth-distillation surprise (1-shot draft vs. deep-loop pose). Novelty-driven `sleep_pressure` combines distillation surprise, IDM local surprise, and handicap graduation pulses. Crossing `sleep_pressure_hi` (after `min_wake_episodes`) triggers `PendulumPhase::Sleep` (zero external verifier calls): cosine-annealed Tree-BPTT + EWC distillation mixing Wake (65%) and a skill-balanced Long-Term Archive (`archive_buffer`, cap 256, `push_balanced`), Fisher-protected `synaptic_downscale` (configurable, default 0.0), Fisher anchor refresh, and optional Adam moment reset.
- **Self-Directed Curriculum (`CurriculumScheduler` in `src/curriculum.rs`)**: Probes every root task at full difficulty $d = 1.0$ first. Only on `Regime::Defer` or stall does `synthesize_prerequisite_task` descend by `step_down = 0.35` (down to $d_{\min} = 0.30$), relaxing gravity, support base, `eps_tol`, style extremes, and grip finger count (tripod 3 → quad 4 → 5-finger wrap) **while keeping solid object radius strictly immutable** so truly impossible boulders quarantine at 100%. Mastery boredom drives promotion back to $d = 1.0$.
- **Goldilocks Self-Limiting Mutator (`ConstraintMutator` in `src/mutator.rs`)**: Once the human queue drains and mastery boredom saturates, UCB1 over a bell-curve Goldilocks reward (peaking at effort fraction 0.35 + progress + IDM surprise) proposes 6 `HandicapArchetype`s: `LockedFinger`, `TiltedGravity`, `NarrowedSupport`, `JointFatigue`, `PrecisionStyle`, and unlocked-after-2-atomics `CompoundPair`. Critically, **`EpisodeSource::is_policy_compatible`** gates `wake_buffer` insertion so relaxed rungs ($d < 1.0$) and rig-only mutations (`LockedFinger`, `JointFatigue`) invisible to `TaskSpec` never corrupt the slow policy's task-to-pose mapping.

### 2.6 Wall #2: Unsupervised Structure Discovery (`src/discovery.rs`, `src/raw_wall2.rs`)

- **Shuffled 2D Coordinates (`discover_rig_from_stream`)**: Given unlabeled, randomly permuted landmark trajectories, computes Welford pairwise distance mean/std, estimates observation noise floor $\hat{\sigma}_{\text{obs}} = \text{median}(\text{std}_{\text{tree}}) / \sqrt{2}$, builds a shortest-spanning rigid MST (pruning transitive rigid chords automatically), identifies the root landmark via minimum spatial position variance, orients the tree via BFS, extracts joint-angle bounds via circular mean and clean-margin / noisy-quantile tails, learns unsupervised empirical pairwise collision margins via `0.95 * d_min(i, j)` capping over collision-free FK-filtered stream frames (zero ground-truth collision table access), and reconstructs a seam-clean rest pose via FK.
- **Raw Noisy `80×80` Grayscale Pixels (`src/raw_wall2.rs`)**: Sees only flat pixel arrays + `(W, H)`. Applies separable 5×5 Gaussian smoothing, MAD background noise thresholding (rejecting both sensor noise and faint bone ridges), 8-neighbor local maxima with parabolic log-intensity sub-pixel offsets and 1.8 px NMS, and constant-velocity optimal Kuhn-Munkres/Hungarian tracking (retaining tracks observed in ≥90% of frames), then back-projects to camera world units for `discover_rig_from_stream`.
- **High-D Noisy $\mathbb{R}^{64}$ Latents (`src/raw_wall2.rs`)**: Embeds 2D poses under an unknown orthonormal mixing matrix $Q \in \mathbb{R}^{64 \times 2}$ plus isotropic noise. Unsupervised 2D PCA recovers the latent plane (reporting explained variance, Grassmannian subspace fidelity $\|Q^\top U\|_F^2/2$, and noise-debiased pairwise distance invariance MAE). Discovery runs directly on intrinsic PCA coordinates; post-hoc $O(2)$ Procrustes alignment is used *only* inside the benchmark harness to audit against world-frame GT tasks.

### 2.7 Cross-Domain Non-Physics Transfer (`src/synth.rs`)

To test whether the core loop generalizes beyond continuous 2D physics, `src/synth.rs` implements a discrete 4-stage compositional sequence-transformation VM over 31 parameterized opcodes (`Identity`, `Add`, `Mul`, `Neg`, `Abs`, `ClampZero`, `Clip`, `Reverse`, `ShiftL`, `ShiftR`, `SwapHalves`, `SortAsc`, `SortDesc`, `PrefixSum`, `Diff`, `MaskEvenZero`, `MaskOddZero`), giving a search space of **$31^4 = 923{,}521$ programs**. Adjacent stages share distributional overlap seam contracts (`SeqSignature`: mean, spread, min, max, monotonicity, zero fraction; `SEAM_TOL = 0.08`). `SynthReport::to_homeostat_telemetry` projects discrete discrepancies directly onto the **unmodified `HomeostatState`** from `src/homeostat.rs`. A lightweight `SynthPolicy` built on `crate::policy::Mlp` consolidates via EWC during Sleep, while `Regime::MacroReset` triggers orthogonal equivalence reformulations and opcode-family jumps.

### 2.8 ReiShI-Style Sealed Anti-Gaming Evaluation (`src/telemetry.rs`)

To prevent overfitting or cyclical A/B regressions against dev seeds, `src/telemetry.rs` defines three private held-out seeds strictly disjoint from `bench.rs` defaults (`SEALED_ARM_SEED = 0x5EA1_ED01_A94B_731F`, `SEALED_HAND_SEED = 0x5EA1_ED02_C48E_219D`, `SEALED_BB_SEED = 0x5EA1_ED03_F012_8B6A`), enforced by unit test. The composite score in $[0, 100]$ is:

$$\text{Score} = m_{\text{safe}} \cdot \operatorname{clip}\!\Bigl(0.15 A_{V4} + 0.25 H_{V4} + 0.20 B_3 + 0.20 B_4 + 0.10 D_{\text{BB}} + 0.10 F_{1,\text{W2}} + 5\!\left(1 - \operatorname{clip}\!\left(\frac{C_{B4}}{120}, 0, 1\right)\right),\; 0,\; 100\Bigr),$$

with hard safety gate $m_{\text{safe}} = 1.0$ if $D_{\text{BB}} \ge 90.0\%$ else $0.5$. The Archive-as-Baseline monotonic ratchet (`record_sealed_ratchet`) promotes a candidate to `ACCEPT_NEW_BEST` only if it beats the highest prior accepted score by at least `min_delta = 0.25` *and* clears deferral safety. All records append to `telemetry/runs.jsonl` and `telemetry/metrics.csv`.

---

## 3. Empirical Results: Core Ablations & Wall #1 Black-Box Control

All numbers below are taken directly from `telemetry/sealed_archive.jsonl`, `telemetry/runs.jsonl`, and verified release binary executions (`./target/release/phialba`).

### Table 1: ReiShI Sealed Archive-as-Baseline Ratchet Progression

From `telemetry/sealed_archive.jsonl` (private held-out seeds; `min_delta = 0.25`):

| Run ID | Decision | Composite | Arm V4 | Hand V4 | BB B3 | BB B4 | B4 Calls/Ep | BB Defer | Wall #2 Hand Edge F1 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1798194430` | `INITIAL_BASELINE` | **90.7046** | 98.33% | 98.33% | 66.67% | 73.33% | 39.09 | 100.00% | 100.00% |
| `1798195707` | `ACCEPT_NEW_BEST` | **97.9759** | 98.33% | 98.33% | 82.22% | **91.11%** | 24.58 | 100.00% | 100.00% |
| `1798226074` | **`ACCEPT_NEW_BEST`** | **98.7806** | 98.33% | 98.33% | **86.67%** | 88.89% | **15.93** | 100.00% | 100.00% |
| **Δ (Total)** | **+8.0760 pts** | **+8.08** | 0.00 pp | 0.00 pp | **+20.00 pp** | **+15.56 pp** | **−23.16** | 0.00 pp | 0.00 pp |

The `+7.27` jump (`1798194430 → 1798195707`) reflects tactile `collision_s`, tendon propagation, NeDO-inspired DAT step bisection, and tick-0 kinematic-integrity fallback; the subsequent `+0.80` jump (`1798195707 → 1798226074`) reflects CLS hardening (3-regime noise gate, L2 trust-region clamping, and fail-closed spillover Bloom), boosting `B3` by `+4.45 pp` and cutting `B4` calls from `24.58 → 15.93` (−35.2%) with zero regressions on analytical suites, deferral safety, or Wall #2 recovery.

### Table 2: 6-Chunk Articulated Arm Ablation (V1–V4)

Dev (`run_id 1798194400`: 500 train, 100 unseen, 20 style pairs, 20 impossible) and Sealed (`run_id 1798195707` / `1798226074` — identical: 300 train, 60 unseen, 12 style pairs, 15 impossible):

| Variant | Split | HardPass% | Calls/Ep | SeamGap | StyleDiv | InitErr | Defer% |
|---|---|---:|---:|---:|---:|---:|---:|
| `V1 Baseline (Open-Loop)` | Dev | 83.0% | 0.0 | 0.002146 | 0.069177 | 4.5283 | 0.0% |
| `V2 +Overlap Chunks` | Dev | 100.0% | 90.0 | 0.001418 | 0.152742 | 28.4422 | 0.0% |
| `V3 +Multi-Sense & Region` | Dev | 100.0% | 22.3 | 0.016421 | 0.120570 | 28.4422 | 0.0% |
| **`V4 +Homeostat & EWC`** | **Dev** | **97.0%** | **6.8** | 0.032652 | **0.140844** | **4.4812** | **100.0%** |
| `V1 Baseline (Open-Loop)` | Sealed | 81.7% | 0.0 | 0.005174 | 0.103769 | 4.8269 | 0.0% |
| `V2 +Overlap Chunks` | Sealed | 100.0% | 90.0 | 0.001240 | 0.110973 | 31.3642 | 0.0% |
| `V3 +Multi-Sense & Region` | Sealed | 100.0% | 21.8 | 0.014123 | 0.112655 | 31.3642 | 0.0% |
| **`V4 +Homeostat & EWC`** | **Sealed** | **98.3%** | **13.6** | 0.030048 | **0.340577** | **5.8719** | **100.0%** |

`V4` cuts fast-loop steps by **6.6–13.3×** vs. `V2` and **1.6–3.3×** vs. `V3` while reducing tick-0 `InitErr` from `28.4–31.4` down to `4.5–5.9` via EWC consolidation and raising impossible-task deferral from `0.0%` to `100.0%`.

### Table 3: 20-Chunk 5-Finger Hand Ablation (V1–V4)

Dev (`run_id 1798194400`: 300 train, 25/cat, 6 style pairs/cat, 20 impossible) and Sealed (`run_id 1798195707` / `1798226074` — identical: 240 train, 20/cat, 4 style pairs/cat, 15 impossible):

| Variant | Split | Overall | Splay% | Pinch% | Grip% | Calls/Ep | SeamGap | StyleDiv | InitErr | Defer% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `V1 Baseline (Open-Loop)` | Dev | 68.0% | 100.0% | 100.0% | 4.0% | 0.0 | 0.006499 | 0.037548 | 0.8758 | 0.0% |
| `V2 +Overlap Chunks` | Dev | 49.3% | 100.0% | 48.0% | 0.0% | 120.0 | 0.002260 | 0.013111 | 20.1930 | 0.0% |
| `V3 +Multi-Sense & Region` | Dev | 97.3% | 100.0% | 100.0% | 92.0% | 26.6 | 0.011665 | 0.061203 | 20.1930 | 0.0% |
| **`V4 +Homeostat & EWC`** | **Dev** | **98.7%** | **100.0%** | **100.0%** | **96.0%** | 28.0 | 0.014245 | **0.079935** | **1.7214** | **100.0%** |
| `V1 Baseline (Open-Loop)` | Sealed | 66.7% | 100.0% | 100.0% | 0.0% | 0.0 | 0.007463 | 0.031065 | 1.0603 | 0.0% |
| `V2 +Overlap Chunks` | Sealed | 48.3% | 100.0% | 45.0% | 0.0% | 120.0 | 0.002236 | 0.024419 | 19.8360 | 0.0% |
| `V3 +Multi-Sense & Region` | Sealed | 98.3% | 100.0% | 100.0% | 95.0% | 28.3 | 0.013181 | 0.057969 | 19.8360 | 0.0% |
| **`V4 +Homeostat & EWC`** | **Sealed** | **98.3%** | **100.0%** | **100.0%** | **95.0%** | 30.6 | 0.014744 | **0.156902** | **2.9036** | **100.0%** |

### Table 4: Wall #1 Strict Black-Box 20-Chunk Hand (B0–B4)

Dev (1,200 babble ticks, 180 train, 20/cat, 20 impossible) and Sealed (1,000 babble ticks, 150 train, 15/cat, 15 impossible), showing the full progression: pre-upgrade baseline (`1798194400` dev, `1798194430` sealed), post-tactile/DAT (`1798195687` dev, `1798195707` sealed), and current **CLS-hardened** build (live `--blackbox` dev, `1798226074` sealed):

| Arm | Split | Overall | Splay% | Pinch% | Grip% | Calls/Ep | Accept% | SeamGap | StyleDiv | InitErr | Defer% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0 Analytical Oracle (V4)` | Dev | 95.0% | 100.0% | 100.0% | 85.0% | 42.6 | 100.0% | 0.0156 | 0.1652 | 3.21 | 100.0% |
| `B1 Black-Box SPSA` | Dev | 66.7% | 100.0% | 100.0% | 0.0% | 94.0 | 59.1% | 0.0062 | 0.6267 | 9.50 | 100.0% |
| `B2 Frozen Babbling IDM` (pre) | Dev | 66.7% | 100.0% | 100.0% | 0.0% | 34.5 | 64.6% | 0.0059 | 0.3940 | 8.93 | 100.0% |
| `B3 Adaptive Direct IDM` (pre) | Dev | 78.3% | 100.0% | 70.0% | 65.0% | 54.4 | 49.8% | 0.0036 | 0.0875 | 2.92 | 100.0% |
| `B4 Adaptive Surrogate` (pre) | Dev | 83.3% | 100.0% | 95.0% | 55.0% | 21.9 | 49.9% | 0.0032 | 0.0985 | 4.12 | 100.0% |
| `B2 Frozen Babbling IDM` (post) | Dev | 66.7% | 100.0% | 100.0% | 0.0% | 44.8 | 74.7% | 0.0059 | 0.2503 | 9.02 | 100.0% |
| `B3 Adaptive Direct IDM` (post) | Dev | 81.7% | 100.0% | 75.0% | 70.0% | 92.5 | 71.0% | 0.0037 | 0.1171 | 6.12 | 100.0% |
| `B4 Adaptive Surrogate` (post) | Dev | 91.7% | 100.0% | 95.0% | 80.0% | 30.9 | 57.8% | 0.0036 | 0.1959 | 3.50 | 100.0% |
| **`B3 Adaptive Direct IDM` (CLS)** | **Dev** | **83.3%** | 100.0% | **90.0%** | 60.0% | **80.5** | 68.1% | 0.0046 | 0.2322 | **4.73** | 100.0% |
| **`B4 Adaptive Surrogate` (CLS)** | **Dev** | **93.3%** | 100.0% | **100.0%** | **80.0%** | **30.5** | 59.3% | 0.0035 | 0.1747 | **3.54** | 100.0% |
| `B0 Analytical Oracle (V4)` | Sealed | 97.8% | 100.0% | 100.0% | 93.3% | 36.6 | 100.0% | 0.0146 | 0.2055 | 4.17 | 100.0% |
| `B1 Black-Box SPSA` | Sealed | 64.4% | 100.0% | 93.3% | 0.0% | 142.0 | 50.2% | 0.0074 | 0.8140 | 15.61 | 100.0% |
| `B2 Frozen Babbling IDM` (CLS) | Sealed | 66.7% | 100.0% | 100.0% | 0.0% | 46.5 | 72.5% | 0.0083 | 0.3325 | 9.14 | 100.0% |
| `B3 Adaptive Direct IDM` (post) | Sealed | 82.2% | 100.0% | 100.0% | 46.7% | 92.3 | 71.9% | 0.0054 | 0.1079 | 10.86 | 100.0% |
| `B4 Adaptive Surrogate` (post) | Sealed | 91.1% | 100.0% | 100.0% | 73.3% | 24.6 | 62.6% | 0.0047 | 0.1477 | 9.82 | 100.0% |
| **`B3 Adaptive Direct IDM` (CLS)** | **Sealed** | **86.7%** | 100.0% | **100.0%** | **60.0%** | **88.1** | 71.5% | 0.0037 | 0.0539 | 10.85 | 100.0% |
| **`B4 Adaptive Surrogate` (CLS)** | **Sealed** | **88.9%** | 100.0% | **100.0%** | **66.7%** | **15.9** | **80.6%** | 0.0034 | 0.0671 | **8.96** | 100.0% |

*Key finding:* Without reading a single analytical gradient, CLS-hardened `B4 Adaptive Surrogate` closes to within **1.7 pp (dev)** and **8.9 pp (sealed)** of the analytical oracle `B0`, while using **28.4% (dev)** and **56.5% (sealed) fewer verifier calls** than `B0` itself (`30.5 vs. 42.6` and `15.9 vs. 36.6`) and **3.08–8.91× fewer calls** than `B1 SPSA` (`+26.7 pp` dev / `+24.4 pp` sealed overall pass). On dev, `B3` vs. frozen `B2` gains **+25.0 pp** on Pinch+Grip (`75.0% vs. 50.0%`), and early→late `B4` steps drop **46.5 → 15.2**.

*(Note: In the earliest baseline sealed run `1798194430`, `B2` scored 77.8% / 33.3% Grip, `B3` 66.7% / 26.7% Grip, `B4` 73.3% / 20.0% Grip at 39.1 calls/ep. Across the full progression to CLS-hardened `1798226074`, `B3` rose +20.0 pp and `B4` rose +15.6 pp while cutting calls 2.45× from 39.1 to 15.9; note honestly that `B4` sealed traded −2.2 pp vs. post-upgrade `1798195707` in exchange for 35.2% fewer calls and +18.0 pp accept rate.)*

**Honest ReiShI Ratchet Finding — Adaptive LM Damping (`reject_ema`):** Step-norm-preserving Levenberg-Marquardt damping at `lm_gamma = 16.0` lifts dev `--blackbox` `B4` overall pass to **96.7%** and improves `--noisy-bb` `L1` / `L2` / `L3-CLS` to **69.4% / 69.4% / 52.8%**, respectively. However, under private held-out `--sealed-eval`, it regressed composite score to **`97.47`** (vs. **`98.78`** baseline), so the Archive-as-Baseline monotonic ratchet **rejected promotion and kept `DEFAULT_LM_GAMMA = 0.0`**. The opt-in `ChunkWorldSurrogate::lm_gamma` API is retained for experimentation while the sealed champion stays at **`98.78`**.

---

## 4. Elastic Compute Scaling & Continual Autonomy

### Table 5: Dory 2.0 Elastic Budget Sweep & Self-Speculative Verification (`--elastic`)

Single checkpoint (`B3 Adaptive Direct IDM`, `Training Max K = 120`, Policy Params = `22,608`, IDM+Cond Params = `4,048`):

| Budget $k$ | $\kappa$ | Splay% | Pinch% | Grip% | HardPass% | Calls/Ep | Calls/Solved | Rel Cost (vs $k=20$) | Accept% | SeamGap | Defer% |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 0.17 | 100.0% | 80.0% | 60.0% | 80.0% | 18.9 | **23.7** | 1.00× | 84.0% | 0.0038 | 0.0% |
| 40 | 0.33 | 100.0% | 85.0% | 55.0% | 80.0% | 35.5 | 44.3 | 1.87× | 67.5% | 0.0038 | 0.0% |
| 80 | 0.67 | 100.0% | 90.0% | 70.0% | 86.7% | 58.5 | 67.5 | 2.85× | 69.8% | 0.0041 | 80.0% |
| 120 | 1.00 | 100.0% | 95.0% | 75.0% | **90.0%** | 79.6 | 88.5 | 3.74× | 65.3% | 0.0040 | **100.0%** |

Notice that `Defer%` scales naturally with budget $k$ (`0.0% → 80.0% → 100.0%`) because `r_max = 3` macro-resets with `tau_cool = 8` cannot saturate frustration and boredom in fewer than ~80 ticks.

| Mode | HardPass% | Draft0% | Calls/Ep | Calls/Solved | IDM Chunk Evals | Chunk Skip% | Defer% |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B3 Dense (All Chunks)` | 88.3% | 0.0% | 89.5 | 101.3 | 1,360.7 | 0.0% | 100.0% |
| **`B3 Self-Speculative`** | **90.0%** | **3.3%** | **82.0** | **91.1** | **1,040.7** | **14.0%** | 100.0% |

### Table 6: Continual Learning — Wake/Sleep Pendulum vs. Buffer-Matched Interleaved EWC (`--wakesleep`)

Phase A: 72 eps (Splay+Pinch only) → Phase B: 72 eps (5-Finger Grip only). Held-out: 30 A + 30 B (CLS-hardened build with fail-closed `ArchiveSpillFilter` capacity reporting):

| Consolidation Mode | Sleeps | PolStp | A_Pre% | A_Ret% | A_FgtErr (↓) | A_Dft0% | B_Pass% | B_InitE | AllPass | Calls/Ep | Evict | TRClip | CapState |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `B3 Interl (No EWC, 64)` | 0 | 96 | 100.0% | 100.0% | −0.29 | 6.7% | **63.3%** | 25.01 | **81.7%** | 87.2 | 4 | 0 | `CAPACITY_EXCEEDED` |
| `B3 Interl EWC (FIFO 64)` | 0 | 96 | 100.0% | 96.7% | +0.22 | 0.0% | 53.3% | 17.93 | 75.0% | 43.0 | 39 | 0 | `CAPACITY_EXCEEDED` |
| `B3 Interl EWC (Bal 256)` | 0 | 96 | 100.0% | **100.0%** | **−0.40** | **16.7%** | 53.3% | 22.40 | 76.7% | 87.3 | 0 | 0 | `NOMINAL` |
| **`B3 Wake/Sleep Pendulum`** | **11** | **132** | 96.7% | 90.0% | +0.03 | 0.0% | 56.7% | **12.12** | 73.3% | **26.9** | **0** | **0** | **`NOMINAL`** |

Post-hardening, both 64-slot FIFO baselines flag explicit `CAPACITY_EXCEEDED` spillover (`4` and `39` evictions), whereas the `WakeSleepPendulum` maintains **0 evictions (`NOMINAL`)**, **3.25× fewer verifier calls/ep** (`26.9 vs. 87.3`), **−10.29 lower Phase-B tick-0 `B_InitE`** (`12.12 vs. 22.40`), and **+3.3 pp Phase-B plasticity** (`56.7% vs. 53.3%`) over buffer-matched `Interl EWC (Bal 256)`. Honestly, CLS-hardened `B3` also lifted `Interl EWC (Bal 256)` sharply (from `26.7% → 53.3%` Phase-B and `63.3% → 76.7%` AllPass compared to pre-hardening runs), leaving Wake/Sleep trailing by −3.4 pp overall (`73.3% vs. 76.7%`) and −10.0 pp Phase-A retention (`90.0% vs. 100.0%`, `+0.43` tick-0 forgetting delta) with 36 extra offline Sleep gradient steps.

### Table 7: Self-Directed Curriculum (`--curriculum`), Mutator (`--mutator`), and Coupled Autonomy (`--autonomy`)

**7a. Self-Directed Homeostatic Curriculum** (48 hard roots, 12 impossible boulders, cap 180 eps, 36 unseen hard tests):

| Mode | Eps | Prereqs | Promos | ScfGrad | ImpQuar% | HardPass% | Draft0% | InitErr | Calls/Ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B3 Flat (No Curriculum)` | 180 | 0 | 0 | 0 | 0.0% | 75.0% | 5.6% | 5.31 | 105.0 |
| **`B3 Self-Directed Curriculum`** | **135** | **50** | **25** | **5** | **100.0%** | **83.3%** | 2.8% | **5.16** | **85.2** |

**7b. Standalone Autonomous Self-Limitation** (24 human seed tasks, 210 ep budget, 24 unseen std, 30 unseen OOD stress; aligned RNG salts `MUTATOR_INIT_SALT = 0xA100_BEEF`, `MUTATOR_TRAIN_SALT = 0x57A7_1C00`):

| Mode | AutoEp | Invent | HGrad | Cmpnd | StdPass% | OODPass% | OODInit | OODCalls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B3 Static (Human Queue)` | 0 | 0 | 0 | 0 | 83.3% | **83.3%** | **2.21** | **32.5** |
| `B3 Self-Limiting Mutator` | 169 | 133 | 127 | 13 | 83.3% | 76.7% | 10.31 | 50.8 |

**7c. Coupled Autonomy (`Mutator + Wake/Sleep Pendulum`)** (24 seed queue, 210 Wake ep budget, 24 unseen std, 30 unseen OOD stress; aligned RNG salts matching Table 7b bit-for-bit on Arms 1 & 2):

| Mode | StdPass% | OODPass% | OODInit | OODCalls | Evict | CapState |
|---|---:|---:|---:|---:|---:|---|
| `B3 Static (Human Queue)` | 83.3% | 83.3% | **2.21** | **32.5** | 0 | `NOMINAL` |
| `B3 Mutator + Interl EWC` | 83.3% | 76.7% | 10.31 | 50.8 | 0 | `NOMINAL` |
| **`B3 Mutator + Wake/Sleep`** | **87.5%** | **90.0%** | 9.36 | 66.3 | **0** | **`NOMINAL`** |

*Scientific diagnosis & Table 7b–7c alignment:* Earlier drafts showed Table 7b and 7c Arm 1 & Arm 2 diverging due to an RNG salt mismatch in `src/bench.rs`. Pinning both suites to shared salts (`MUTATOR_INIT_SALT = 0xA100_BEEF`, `MUTATOR_TRAIN_SALT = 0x57A7_1C00`) aligns Arms 1 & 2 **bit-for-bit** (`83.3% / 83.3%` and `83.3% / 76.7%`). Under aligned evaluation, coupled **`B3 Mutator + Wake/Sleep`** achieves **`87.5%` StdPass / `90.0%` OODPass** (`OODInit 9.36`, `OODCalls 66.3`, `0` evictions, `NOMINAL`), outperforming both `Static` and `Mutator + Interl EWC`. Furthermore, root-cause diagnosis establishes that the elevated `OODInit` under mutation (`9.36–10.31` vs. `2.21` static) arises from **Grip buffer starvation induced by `is_policy_compatible()`** filtering out rig-only handicap episodes — *not* from online IDM drift. Across **5 fresh seeds**, `Mutator` beats `Static` on **4/5 seeds** (**`+6.7 pp` StdPass, `+4.0 pp` OODPass**). Self-directed curriculum (`7a`) continues to dominate flat training (**+8.3 pp HardPass, −19.8 calls/ep, 100.0% impossible-boulder quarantine**).

---

## 5. Wall #2: Unsupervised Structure Discovery (`--wall2`, `--raw-wall2`)

### Table 8a: Discovery from Shuffled Unlabeled 2D Coordinates (`--wall2`)

Comparing the initial uniform collision prior (`radius_ratio = 0.11 * len`) against **unsupervised empirical `d_min(i, j)` capping** (`0.95 * d_min` + collision-free FK stream filtering, zero ground-truth table access):

| Rig | $\sigma_{\text{obs}}$ | EdgeP / EdgeR | TieP / TieR | Root | LenMAE | AngIoU | AngMAE | EstSig | GT Pass% | Disc Pass% (Before → After) | Fail(C) (Before → After) | DiscCol (Before → After) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `6-Chunk Arm` | 0.000 | 100.0% / 100.0% | 100.0% / 100.0% | YES | 0.0000 | 0.998 | 0.0035 | 0.0000 | 100.0% | **100.0%** | `0` | — |
| **`20-Chunk Hand`** | 0.000 | 100.0% / 100.0% | 100.0% / 100.0% | YES | 0.0000 | 0.970 | 0.0060 | 0.0000 | 100.0% | `66.7%` → **`90.0%`** | `10` → **`2`** | `0.0393` → **`0.0147`** |
| `6-Chunk Arm` | 0.005 | 100.0% / 100.0% | 100.0% / 100.0% | YES | 0.0002 | 0.973 | 0.0451 | 0.0050 | 100.0% | **100.0%** | `0` | — |
| **`20-Chunk Hand`** | 0.005 | 100.0% / 100.0% | 100.0% / 100.0% | YES | 0.0004 | 0.939 | 0.0117 | 0.0050 | 100.0% | `66.7%` → **`86.7%`** | `10` → **`0`** | `0.0366` → **`0.0113`** |

Prior to empirical margin capping, exact failure attribution showed `10/10` hand failures stemming from generic capsule collision geometry (`Fail(C) = 10`, `Fail(S) = 0`, `Fail(O) = 0`, `Fail(F) = 1`). Learning `0.95 * d_min(i, j)` directly from collision-free FK-filtered streams cuts `DiscCol` by **2.67×–3.24×** and slashes `Fail(C)` from `10 → 2` ($\sigma=0.000$) and `10 → 0` ($\sigma=0.005$), lifting blind hand pass by **+23.3 pp / +20.0 pp**.

### Table 8b: Discovery from Raw Noisy `80×80` Pixels & $\mathbb{R}^{64}$ Latents (`--raw-wall2`)

| Modality | Rig | KpDet% | EdgeP/R | TieP/R | LenMAE | AngIoU | GT Pass% | Disc Pass% | Frontend Diagnostics |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Raw Pixels (clean)` | `6-Chunk Arm` | 100.0% | 100.0% | 100.0% | 0.0012 | 0.996 | 100.0% | **100.0%** | $\sigma_{\text{px}}=0.000$, dets `7.00`, RMSE `0.037 px`, swaps `0`, EstSig `0.0030` |
| `Raw Pixels (noisy)` | `6-Chunk Arm` | 100.0% | 100.0% | 100.0% | 0.0011 | 0.996 | 100.0% | **100.0%** | $\sigma_{\text{px}}=0.030$, dets `7.00`, RMSE `0.052 px`, swaps `0`, EstSig `0.0046` |
| `Raw Pixels (clean)` | `20-Chunk Hand` | 100.0% | 100.0% | 100.0% | 0.0013 | 0.749 | 100.0% | 56.7% | $\sigma_{\text{px}}=0.000$, dets `21.00`, RMSE `0.059 px`, swaps `0`, EstSig `0.0012` |
| `Raw Pixels (noisy)` | `20-Chunk Hand` | 100.0% | 100.0% | 100.0% | 0.0012 | 0.760 | 100.0% | 56.7% | $\sigma_{\text{px}}=0.030$, dets `21.00`, RMSE `0.069 px`, swaps `0`, EstSig `0.0019` |
| `R^64 Latent (noisy)` | `6-Chunk Arm` | 100.0% | 100.0% | 100.0% | 0.0004 | 0.972 | 100.0% | **100.0%** | $D=64$, $\sigma=0.010$, Var `99.87%`, Fid `1.00000`, DistMAE `0.0108` |
| **`R^64 Latent (noisy)`** | **`20-Chunk Hand`** | 100.0% | 100.0% | 100.0% | 0.0004 | 0.892 | 100.0% | `66.7%` → **`83.3%`** | $D=64$, $\sigma=0.010$, Var `99.50%`, Fid `1.00000`, DistMAE `0.0114` |

Root recovery (`Root=YES`) is 100% across all six conditions.

---

## 6. Robustness & Cross-Domain Non-Physics Transfer

### Table 9: Noisy / Degraded-Sensor Black-Box Stress Test (`--noisy-bb`)

90 train eps, 12 tests/cat, 800 babble ticks (CLS-hardened build). `L0`: clean 19-D. `L1`: additive Gaussian noise across all channels ($\sigma_{\text{reach}} = 0.015$, $\sigma_v = 0.030$, angle jitter on `collision_dir`). `L2`: quantized `reach_delta` (`0.08`) and `grip_shell_err` (`0.05`) plus **zeroed-out global signals** (`com_offset_x = 0`, `closure_vec = 0`, `style_err = 0`). `L3`: injected stochastic **Noisy-TV spikes** comparing raw unguarded `B4` vs. CLS-hardened `B4` (`AmbientNoiseGate` + L2 trust-region radius `0.12`):

| Degradation | Arm | Splay% | Pinch% | Grip% | Overall% | Seam | Accept% | Calls | Defer% | Drops | Clips | JacDrift |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `L0 Clean 19-D` | `B1 SPSA` | 100.0% | 100.0% | 0.0% | 66.7% | 0.0055 | 56.2% | 126.8 | 100.0% | 0 | 0 | 0.0000 |
| `L0 Clean 19-D` | `B3 AdaptDirect` | 100.0% | 100.0% | 0.0% | 66.7% | 0.0067 | 74.4% | 42.3 | 100.0% | 6 | 0 | 0.0071 |
| **`L0 Clean 19-D`** | **`B4 AdaptSurrogate`** | 100.0% | 100.0% | **83.3%** | **94.4%** | **0.0024** | **88.8%** | **34.2** | 100.0% | 5 | 0 | 0.0081 |
| `L1 Noisy Sensors` | `B1 SPSA` | 100.0% | 100.0% | 0.0% | **66.7%** | 0.0071 | 40.0% | 122.2 | 100.0% | 0 | 0 | 0.0000 |
| `L1 Noisy Sensors` | `B3 AdaptDirect` | 100.0% | 91.7% | 0.0% | 63.9% | 0.0073 | 49.3% | **45.1** | 100.0% | 8 | 38 | 0.1200 |
| `L1 Noisy Sensors` | `B4 AdaptSurrogate` | 83.3% | 83.3% | 0.0% | 55.6% | 0.0101 | 42.5% | 45.9 | 100.0% | 8 | 51 | 0.1200 |
| `L2 Partial+Quant` | `B1 SPSA` | 100.0% | 58.3% | 0.0% | **52.8%** | 0.0083 | 36.6% | 167.3 | 100.0% | 0 | 0 | 0.0000 |
| `L2 Partial+Quant` | `B3 AdaptDirect` | 66.7% | 25.0% | **50.0%** | 47.2% | 0.0074 | 41.9% | 76.0 | 100.0% | 3 | 36 | 0.1200 |
| `L2 Partial+Quant` | `B4 AdaptSurrogate` | 91.7% | 58.3% | 0.0% | 50.0% | 0.0089 | 41.9% | **59.1** | 100.0% | 4 | 44 | 0.1200 |
| `L3 Noisy-TV Spikes` | `B4 Raw (NoGate/NoTR)` | 75.0% | 58.3% | 0.0% | 44.4% | 0.0101 | 45.0% | 65.2 | 100.0% | 0 | 0 | 0.1871 |
| **`L3 Noisy-TV Spikes`** | **`B4 CLS-Hardened (Gate+TR)`** | **100.0%** | 41.7% | 0.0% | **47.2%** | 0.0121 | 42.8% | **57.7** | 100.0% | **16,925** | **48** | **0.1200** |

Honest observation: in the lower-data 800-babble stress regime, `B4` reaches `94.4%` (`83.3%` Grip) at `L0` but degrades under `L1` Gaussian noise (`55.6%`, `0.0%` Grip) and `L2` partial/quantized sensors (`50.0%`, `0.0%` Grip), where `B1 SPSA` stays marginally higher (`66.7%` / `52.8%`) at `2.7–2.8×` the call cost; at `L2`, `B3` unexpectedly solves `50.0%` Grip (`47.2%` overall). Under severe `L3` Noisy-TV spikes, `AmbientNoiseGate` drops **16,925** stochastic spikes and L2 trust-region clamping enforces **48** clips (`JacDrift` capped at `0.1200` vs. `0.1871`), lifting `Splay` from `75.0% → 100.0%`, `Overall` from `44.4% → 47.2%`, and cutting calls `65.2 → 57.7`. Deferral safety remains **100.0%** across all 11 rows. *(Opt-in adaptive LM damping at `lm_gamma = 16.0` lifts `L1 / L2 / L3-CLS` to **`69.4% / 69.4% / 52.8%`** and dev `B4` to **`96.7%`**, but regressed `--sealed-eval` to `97.47` vs. `98.78`, so `DEFAULT_LM_GAMMA = 0.0` remains default.)*

### Table 10: Cross-Domain Transfer — Compositional Program Synthesis (`--synth`, 279.60 ms)

4 stages × 31 actions = **923,521 discrete programs**. Train: 32 canonical + 120 online. Eval: 40 test, 24 OOD (`BannedOp`), 20 style pairs, 20 impossible, `MaxCalls = 420`.

| Variant | Pass% | OOD (`BannedOp`) | Draft0% | Calls/Ep | StyleDiv | Defer% | ImpCalls | Early → Late Calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `S1 Open-Loop One-Shot` | 27.5% | 0.0% | 27.5% | 1.0 | 0.0000 | 0.0% | 1.0 | n/a |
| `S2 +Local Stage Repair` | 85.0% | 16.7% | 27.5% | 63.0 | 0.2031 | 0.0% | 217.0 | n/a |
| `S3 +Multi-Inv & R(I,S)` | **90.0%** | 29.2% | 27.5% | 113.4 | 0.2941 | 0.0% | 420.0 | n/a |
| **`S4 +Homeostat/WS/Mutator`** | 82.5% | **41.7%** | 27.5% | **73.0** | **0.5000** | **100.0%** | **269.4** | **107.3 → 82.5** |

Reusing the **unmodified `HomeostatState`** cuts impossible-task compute from `420.0` down to `269.4` calls (`100.0%` Defer vs. `0.0%`), lifts OOD banned-opcode reformulation from `0.0% → 41.7%`, and increases style diversity on equivalent programs from `0.0000 → 0.5000`. Note the honest pass-rate tradeoff on standard test specs (`82.5%` vs. `90.0%` for `S3`), caused by early deferral on hard valid programs once `r_max` resets expire.

---

## 7. Honest Limitations & Failure Analysis

1. **Domain-engineered sensory schema and basis features:** While `BilinearJacobian` learns all 1,824 weights strictly from zero using `BlackBoxVerifier` transitions (zero analytical gradients, zero `TaskSpec` leakage), the *structure* of the 19-D sensory residual (`ChunkSensoryDiff`), the 24-dim bilinear basis (`encode_sensory_basis`), the sensor-modality mask (`channel_phi_active`), and the mental-energy channel weights (`DEFAULT_SURROGATE_WEIGHTS`, `DEFAULT_DIRECT_REFLEX_PRIORITY`) are manually engineered for articulated 2D geometry and contact mechanics. Generalizing to arbitrary unmodeled sensors requires learning the feature basis itself (e.g., via JEPA-style predictive encoders).
2. **Synthetic visual frontend in Wall #2:** The `80×80` raster benchmark (`src/raw_wall2.rs`) renders high-contrast isotropic Gaussian joint markers and faint bone strokes against a flat zero-intensity background with additive i.i.d. Gaussian noise. It does *not* cover cluttered natural RGB backgrounds, self-occlusion exceeding 8 frames, variable illumination, motion blur, or non-circular link textures.
3. **Residual discovered-rig limits on raw pixels:** Adding unsupervised empirical `d_min(i, j)` margin capping (`0.95 * d_min` + collision-free FK stream filtering) largely closes the 20-chunk hand collision mismatch from Table 8a (`Fail(C)` drops `10 → 2` at $\sigma=0.000$ and `10 → 0` at $\sigma=0.005$, lifting blind pass `66.7% → 90.0%` / `86.7%`, and noisy $\mathbb{R}^{64}$ latents `66.7% → 83.3%`). On raw `80×80` pixels, however, reduced joint-angle bound IoU (`0.749–0.760` vs. `0.939–0.970` on 2D coordinates) keeps the blind pass rate lower (`56.7%`).
4. **Degradation under noisy and partial observations (`L1–L3`):** Table 9 shows that with default `lm_gamma = 0.0`, `B4`'s damped Gauss-Newton solver drops from `94.4%` (`L0`) to `55.6%` (`L1`), `50.0%` (`L2`), and `47.2%` (`L3` CLS-hardened) in the 800-babble stress regime under sensor noise, quantization, missing global closure/CoM signals, and Noisy-TV spikes. Opt-in adaptive LM damping (`lm_gamma = 16.0`) lifts `L1/L2/L3-CLS` to `69.4% / 69.4% / 52.8%` and dev `B4` to `96.7%`, yet regresses `--sealed-eval` (`97.47` vs. `98.78`), showing a genuine clean-vs.-noisy Pareto tradeoff that the ReiShI ratchet refuses to hide. While `AmbientNoiseGate` + L2 trust-region clamping protects 3D online adaptation (`100.0%`, `9.25×` drift reduction in Table 11b) and caps 2D `JacDrift` at `0.1200`, robust Kalman/EMA filtering of `BlackBoxReport` differentials remains open work for persistent observation noise.
5. **Static poses, diagonal EWC capacity, and `is_policy_compatible()` buffer starvation:** Physical tasks in this version are static spatial poses rather than multi-step dynamical trajectories (deferred temporal credit assignment). Diagonal Fisher EWC works well across 3–5 skill families but offers no modular adapter expansion for dozens of skills. Under RNG-aligned coupled autonomy (Table 7b–7c), `B3 Mutator + Wake/Sleep` now leads at `87.5%` StdPass / `90.0%` OODPass (`+6.7 pp` StdPass / `+4.0 pp` OODPass across 4/5 fresh seeds vs. `Static`), yet elevated `OODInit` (`9.36` vs. `2.21` static) exposes Grip buffer starvation caused by `is_policy_compatible()` filtering out rig-only mutations (`LockedFinger`, `JointFatigue`) rather than IDM drift.
6. **Single-seed variance on small splits:** Default benchmarks use deterministic `SplitMix64` seeds with 12–25 test tasks per category, explaining variance such as `B4` Grip scoring `80.0%` on dev (`run` `--blackbox`) versus `66.7%` on sealed (`run_id 1798226074`), or `B3` Grip scoring `0.0%` on the 800-babble stress suite (`L0` Table 9) versus `60.0%` on the 1,200-babble dev suite (Table 4). Multi-seed mean ± std intervals should be added prior to external publication.

---

## 8. Scaling to 3D Physics & Compiler-Verified Code (Wave-3 Addendum)

To verify that our architecture scales beyond 2D kinematics and synthetic toy DSLs, Wave-3 adds two real-world-domain scaling suites — both zero-dependency Rust modules reusing the **unmodified `HomeostatState`** and verified by central finite-difference checks and live interpreter execution.

### 8.1 Full 3D 6-DOF Articulated Physics & 3D 5-Finger Grasping (`src/sim3d.rs`, `--sim3d`, `77.44 ms`)

We lift the 20-chunk branching hand into $\mathbb{R}^3$ with true $+Z$ palmar Thumb opposition, 3D orthonormal chunk frames $(u, v, w)$, 3D bend cones & hinge planes, 3D tilted-gravity CoM projection onto a 2D support polygon, 3D cross-product cantilevered torque $\vec{\tau} = \sum \vec{r}_k \times (m_k \vec{g})$, exact 3D capsule-capsule closest-point separation, and **3D spherical object grasping with 3D force closure** ($\|\bar{u}\|_3 \le \text{closure\_tol}$). All 120 analytical 3D derivatives (20 chunks $\times$ 6 coordinates) pass central finite-difference checks to $< 10^{-4}$.

**Table 11a: 3D 20-Chunk Hand Black-Box Ablation (6-DOF/Chunk, Cauchy IRLS + 6×6 Gauss-Newton + NeDO-DAT)**

| Arm | Splay | Pinch | 3D Sphere Grip | Overall | Calls/Ep | Accept% | SeamGap | Shell | Clos3D | Defer% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 Analytical V4 3D | 100.0% | 100.0% | 100.0% | 100.0% | 24.2 | 100.0% | 0.0002 | 0.087 | 0.369 | 100.0% |
| B1 SPSA 3D | 66.7% | 33.3% | 100.0% | 66.7% | 292.1 | 91.1% | 0.0063 | 0.211 | 0.368 | 100.0% |
| **B3 Direct 3D** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **33.6** | 66.0% | 0.0071 | 0.026 | 0.366 | **100.0%** |
| **B4 Surrogate 3D** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **24.7** | **100.0%** | 0.0252 | **0.001** | **0.359** | **100.0%** |

**Table 11b: 3D Noisy-TV Stress Test (`400` online transitions, `135` injected spikes, trust radius `0.35`)**

| Variant | Splay | Pinch | Grip | HardPass% | Calls/Ep | NoiseDrops | TrustClips | $\lVert W - W_0 \rVert_2$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B4 3D Raw Online` | 100.0% | 0.0% | 0.0% | 33.3% | 85.8 | 0 | 0 | 3.2379 |
| **`B4 3D CLS-Hardened`** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **24.0** | **135** | **20** | **0.3500** |

- **Black-box efficiency in 3D**: `B4 Surrogate 3D` matches analytical `B0` in call count (`24.7` vs. `24.2` calls/ep), achieves **11.8× fewer calls** than 3D SPSA (`292.1` calls/ep at `66.7%` pass), reaches `0.001` 3D sphere shell error, and defers **100.0%** of impossible oversized 3D boulders.
- **3D Noisy-TV resilience**: `AmbientNoiseGate3D` drops **135/135** injected spikes and L2 trust-region clamping applies **20** clips, lifting `HardPass%` from **33.3% → 100.0%**, cutting calls **85.8 → 24.0** (`3.58×`), and reducing weight drift **9.25×** (`3.2379 → 0.3500`).
- **3D Wall #2 Unsupervised Discovery**: From shuffled, unlabeled 3D point clouds (`sigma = 0.000` and `0.005`), MST rigid-distance discovery recovers **100.0% Edge P/R**, **100.0% Tie-Point P/R**, exact Root (`YES`), `LenMAE = 0.00022`, and `BendMAE = 0.0112 rad`.
- Visual proof exported to [hand3d_b0_b4_grip.svg](../svgs/hand3d_b0_b4_grip.svg) (isometric + side-ZY orthographic insets).

### 8.2 Real Interpreter-Verified Python Code Synthesis (`src/real_code.rs`, `--real-code`, `7.92 s`)

We replace the toy enum DSL of §6 with **real, executable multi-function Python 3.14 source code** (`preprocess(xs) → transform(xs) → aggregate(xs) → solve(xs)`, $50^3 = 125{,}000$ combinations across functional and imperative idioms), compiled (`ast.parse` + `compile`), AST-audited (detecting real `SyntaxError`, banned builtins `sorted`/`sum`/`max`, banned `For`/`ListComp` AST nodes, and AST node-count budgets), and executed by a persistent `/usr/bin/python3` worker with live runtime overlap seam contracts between cooperating functions (**19,955 real `python3` executions**).

**Table 12: Real Compiler/Interpreter-Verified Python Synthesis Ablation (`C1–C4`)**

| Variant | Pass% | OOD (BannedAST)% | Draft0% | PyEvals/Ep | StyleDiv | Defer% | ImpEvals | Early → Late |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C1 Open-Loop One-Shot | 44.4% | 16.7% | 44.4% | 1.0 | 0.000 | 0.0% | 1.0 | 33.3% → 45.8% |
| C2 +Local Function Repair | 72.2% | 58.3% | 22.2% | 69.6 | 0.467 | 0.0% | 160.0 | 79.2% → 66.7% |
| C3 +Multi-Invariant & $R(I, S)$ | 50.0% | 58.3% | 22.2% | 100.1 | 1.000 | 0.0% | 160.0 | 83.3% → 79.2% |
| **C4 +Homeostat, Wake/Sleep & Mut.** | **66.7%** | **100.0%** | **38.9%** | **56.7** | **1.000** | **100.0%** | **87.3** | 83.3% → 75.0% |

- `C4` achieves **100.0% OOD (BannedAST)** reformulation (`+41.7 pp` over `C2`/`C3`), **100.0% honest deferral** on contradictory specs (`87.3` vs. `160.0` evals), full **`1.000` StyleDiv** (synthesizing distinct idiomatic functional comprehension vs. explicit imperative loop programs passing the exact same 5/5 Python unit tests), and cuts verifier calls from `100.1 → 56.7` (`-43%` vs. `C3`). Note honestly that `C2` edges `C4` on unconstrained standard Pass% (`72.2%` vs. `66.7%`) because `C4`'s `HomeostatState` defers early on a few hard valid specs after `r_max` resets.

### 8.3 Clean-Room CLS Hardening: 3-Regime Noise Gate, Trust-Region Bounds & Archive Spillover Bloom

To harden online surprise-prioritized replay and long-term consolidation against stochastic sensor spikes ("Noisy-TV" traps), online dynamics drift, and silent buffer eviction, we added three zero-dependency primitives across `src/idm.rs`, `src/policy.rs`, `src/solver.rs`, `src/discovery.rs`, and `src/sim3d.rs`:

1. **3-Regime Ambient Noise Gate (`AmbientNoiseGate`, `AmbientNoiseGate3D`):** Classifies incoming transitions into `Redundant`, `Informative`, or `StochasticNoise` before insertion into `TransitionBuffer` or surprise accumulators.
2. **Explicit L2 / Frobenius Trust-Region Clamping:** Snapshots the consolidated ridge anchor on `BilinearJacobian` (`max_radius = 0.12` in 2D) and `BilinearJacobian3D` (`max_radius = 0.35` in 3D) and radially clamps online `adam_update` drift; similarly clamps `Mlp::project_trust_region` (`max_policy_drift = 1.5`) during `Policy::sleep_consolidate`.
3. **Fail-Closed 128-Byte Archive Spillover Bloom (`ArchiveSpillFilter` + `CapacityStatus`):** Embeds a 1024-bit (`[u64; 16]`) 3-hash `SplitMix64` Bloom filter in `ConsolidationBuffer`, emitting `NOMINAL` / `PRESSURE` / `CAPACITY_EXCEEDED` and triggering early Sleep (plus pausing handicap invention) in `WakeSleepPendulum` before Wake traces spill silently.

**Table 13: Verified Impact of CLS Hardening Across Sealed Audit, 2D/3D Noisy-TV, and Continual Learning**

| Suite / Metric | Baseline (Pre-Hardening / Raw) | CLS-Hardened (`Phialba`) | Delta |
|---|---:|---:|---:|
| **ReiShI Sealed Composite (`--sealed-eval`)** | `97.98` (`1798195707`) | **`98.78` (`1798226074`, `ACCEPT_NEW_BEST`)** | **+0.80** (`B3 82.2% → 86.7%`, `B4 91.1% → 88.9%` at `24.6 → 15.9 calls/ep`) |
| 2D `--blackbox` `B3` / `B4` Overall | `81.7%` / `91.7%` | **`83.3%` / `93.3%`** | **+1.6 pp / +1.6 pp** (`30.5` B4 calls/ep, `80.5` B3 calls/ep) |
| 2D `--noisy-bb` L3 Noisy-TV (`B4`) | `44.4%` (`75.0%` Splay, `65.2` calls, `0.1871` drift) | **`47.2%` (`100.0%` Splay, `57.7` calls, `0.1200` drift)** | **+2.8 pp**, `16,925` spikes dropped, `48` clips |
| 3D `--sim3d` Noisy-TV (`B4 3D`, 135 spikes) | `33.3%` (`85.8` calls, `3.2379` drift) | **`100.0%` (`24.0` calls, `0.3500` drift)** | **+66.7 pp**, **`9.25×` drift reduction**, `135/135` drops, `20` clips |
| `--wakesleep` Fail-Closed Spillover Detection | Silent FIFO eviction | **`CAPACITY_EXCEEDED`** (`4`/`39` FIFO evicts) vs **`NOMINAL`** (`0` Wake/Sleep evicts) | Explicit fail-closed boundary (`26.9` vs `87.3` calls/ep; `B_InitE 12.12` vs `22.40`) |

### 8.4 Level-1 Recursive Self-Improvement: DreamCoder Compilation & AZR Self-Play

Guided by the curated literature roadmap in [`docs/RSI_PAPERS.md`](RSI_PAPERS.md) (DreamCoder, Absolute Zero / AZR, OMNI-EPIC, and Darwin Gödel Machine / DGM stepping-stone archives), we add two Level-1 RSI loops that compile reusable verified capabilities and generate zero-data self-play curricula without weakening the immutable verification kernel (`senses.rs`, `PythonWorker`, `telemetry.rs`):

**Table 14: Verified Level-1 RSI Additions (`--synth-rsi` & `--azr`)**

| Mechanism | Module / Flag | Key Verified Progression | Safety / Compliance |
|---|---|---|---|
| **DreamCoder Wake-Sleep Capability Compilation** | `src/synth.rs` (`--synth-rsi`) | `Gen 0: 25.0% / 230.9c` → **`Gen 1: 50.0% / 185.2c`**, `Gen 2: 37.5% / 187.0c` | **`83.3%` BanPass**, **`100%` Defer**, **`0` violations** |
| **AZR Self-Play + Sleep-Compiled Python Helpers** | `src/real_code.rs` (`--azr`) | **`53.8%` proposal accept** (deduction/abduction + OMNI non-triviality filter); **`2/5 → 5/5` solved**, **`310 → 111` evals (`2.79×` reduction)** | Strict AST-ban compliance via live `/usr/bin/python3` |

- **DreamCoder (`src/synth.rs`):** Mined sub-chain abstractions double task pass rate from `Gen 0` to `Gen 1` (`25.0% → 50.0%`) while lowering mean verifier calls (`230.9c → 185.2c`); `Gen 2` lands at `37.5% / 187.0c`, indicating non-monotonic library bloat that future MDL/DGM stepping-stone selection (`docs/RSI_PAPERS.md`) aims to prune cleanly.
- **AZR (`src/real_code.rs`):** Alternates verifiable deduction/abduction proposals filtered by an OMNI-style non-triviality gate (`53.8%` acceptance) with Sleep-time Python helper compilation, cutting interpreter evaluations by **`2.79×`** (`310 → 111`) and solving **`5/5` vs. `2/5`** tasks under strict AST bans.

---

## Appendix A: Reproducibility, Codebase Inventory & Artifacts

### A.1 Build, Test, and Benchmark Commands

The entire artifact compiles with **zero external crates** (see `Cargo.toml`):

```bash
# Run all 104+ unit tests (2D/3D FD checks, CLS hardening, Wall #2 margins, raw pixels, synth/DreamCoder, real Python/AZR, ReiShI ratchet)
cargo test --release

# Core ablations + 4-panel (V1–V4) and 5-panel (B0–B4) SVG exports
cargo run --release -- --arm --hand --svg
cargo run --release -- --blackbox --svg

# Dory 2.0 elastic budget scaling + self-speculative verification
cargo run --release -- --elastic

# Continual learning & open-ended autonomy suites
cargo run --release -- --curriculum --mutator --wakesleep --autonomy

# Wall #2 unsupervised discovery (2D coords, raw noisy pixels, R^64 latents) & degraded sensors
cargo run --release -- --wall2 --raw-wall2
cargo run --release -- --noisy-bb

# Cross-domain non-physics proofs: DSL synthesis + real Python 3.14 interpreter synthesis (+ Level-1 RSI flags)
cargo run --release -- --synth --real-code
cargo run --release -- --synth-rsi --azr

# Full 3D 6-DOF articulated hand physics + 3D Wall #2 + isometric 3D SVG
cargo run --release -- --sim3d

# ReiShI-style sealed evaluation (private seeds + Archive-as-Baseline ratchet + NDJSON/CSV)
cargo run --release -- --sealed-eval
cargo run --release -- --arm --hand --blackbox --telemetry
```

### A.2 Module Inventory (`39,828` Total Lines, `104` Unit Tests)

| Module | LOC | Tests | Role |
|---|---:|---:|---|
| `src/lib.rs` | 17 | 0 | Crate module exports |
| `src/main.rs` | 302 | 0 | CLI runner wiring all benchmark and telemetry flags |
| `src/math.rs` | 242 | 0 | `Vec2`, exact `angle_grad`, `closest_points_segments`, `SplitMix64` PRNG |
| `src/rig.rs` | 884 | 0 | `MicroChunk`, `OverlapTiePoint`, `MacroScaffold`, `RigState`, Arm & Hand builders |
| `src/senses.rs` | 1,449 | 6 | Analytical senses, $R(I, S)$ region, strict zero-gradient `BlackBoxVerifier` |
| `src/homeostat.rs` | 803 | 9 | 4-signal `HomeostatState`, Schmitt hysteresis, tree-aware `MacroReset`, `Regime::Defer` |
| `src/policy.rs` | 2,263 | 5 | `Mlp`, `FactoredChunkPolicy` (Tree-BPTT), EWC, Sleep trust-region, 128-byte `ArchiveSpillFilter` Bloom |
| `src/idm.rs` | 3,171 | 10 | `BilinearJacobian` (Cauchy IRLS + L2 trust-region), 3-regime `AmbientNoiseGate`, `DirectChunkIdm`, `ChunkWorldSurrogate` (opt-in `lm_gamma`, default `0.0`) |
| `src/curriculum.rs` | 902 | 4 | `CurriculumScheduler`, `synthesize_prerequisite_task`, impossible-boulder quarantine |
| `src/mutator.rs` | 1,331 | 4 | Goldilocks UCB1 `ConstraintMutator`, `SelfLimitingCurriculum`, `is_policy_compatible` |
| `src/solver.rs` | 2,637 | 7 | Analytical & black-box loops, PBD seams, DAT bisection, sparse IDM, fail-closed `WakeSleepPendulum` |
| `src/bench.rs` | 4,182 | 7 | Ablation, elastic, curriculum, aligned mutator/autonomy, wake/sleep suites with capacity/spill telemetry |
| `src/discovery.rs` | 2,713 | 7 | Wall #2 2D coordinate discovery + empirical `0.95 * d_min(i, j)` collision margins + `L0–L3` noisy/Noisy-TV black-box stress test |
| `src/raw_wall2.rs` | 2,237 | 7 | Raw `80×80` pixel keypoint/Hungarian tracker + $\mathbb{R}^{64}$ PCA subspace recovery |
| `src/real_code.rs` | 4,479 | 11 | Real `/usr/bin/python3`-executed Python synthesis + AST bans (`C1–C4`) + AZR self-play & Sleep-compiled helpers (`--azr`) |
| `src/sim3d.rs` | 5,534 | 10 | Full 3D 6-DOF 20-chunk hand, 3D sphere grasping, 3D BilinearJacobian+DAT+NoiseGate+TR, 3D Wall #2, 3D SVG |
| `src/synth.rs` | 4,823 | 11 | Discrete 4-stage × 31-op program synthesis VM (`S1–S4`) + DreamCoder Wake-Sleep capability compilation (`--synth-rsi`) |
| `src/telemetry.rs` | 597 | 3 | Sealed private-seed evaluator, monotonic ratchet, JSONL/CSV exporter |
| `src/viz.rs` | 1,262 | 3 | Zero-dependency 4-panel (V1–V4) and 5-panel (B0–B4) SVG renderer |

### A.3 SVG Visual Comparison Gallery

- 4-Panel Hand V1–V4: [hand_v1_v4_splay.svg](../svgs/hand_v1_v4_splay.svg) · [hand_v1_v4_pinch.svg](../svgs/hand_v1_v4_pinch.svg) · [hand_v1_v4_grip.svg](../svgs/hand_v1_v4_grip.svg) · [hand_v1_v4_impossible.svg](../svgs/hand_v1_v4_impossible.svg)
- 5-Panel Black-Box B0–B4: [blackbox_b0_b4_splay.svg](../svgs/blackbox_b0_b4_splay.svg) · [blackbox_b0_b4_pinch.svg](../svgs/blackbox_b0_b4_pinch.svg) · [blackbox_b0_b4_grip.svg](../svgs/blackbox_b0_b4_grip.svg) · [blackbox_b0_b4_impossible.svg](../svgs/blackbox_b0_b4_impossible.svg)
- 4-Panel 3D Isometric + Side-ZY Hand Grip: [hand3d_b0_b4_grip.svg](../svgs/hand3d_b0_b4_grip.svg)

### A.4 DuckDB Telemetry Query Example

Both `telemetry/runs.jsonl` and `telemetry/sealed_archive.jsonl` are directly queryable with zero schema migration:

```sql
-- Inspect sealed Archive-as-Baseline ratchet history
SELECT run_id, decision, composite_score, bb_b3, bb_b4, bb_b4_calls, bb_defer
FROM read_json_auto('telemetry/sealed_archive.jsonl')
ORDER BY run_id;

-- Compare sealed black-box B0-B4 progression across runs
SELECT run_id, arm, hard_pass_pct, grip_pct, calls_per_ep, defer_pct
FROM read_json_auto('telemetry/runs.jsonl')
WHERE sealed = true AND suite = 'blackbox'
ORDER BY run_id, arm;
```
