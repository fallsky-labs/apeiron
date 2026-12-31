# Apeiron CCR v2.6 — Release Artifact

Auditable reproduction package for *"Container ≠ Payload: Immune Continual Plasticity and Counterexample-Pinned Transfer in Frozen Language Models"*.

**Author:** Fallsky Labs (`ops@fallsky.pro`)

## Contents

- `apeiron_polgar_snowball.py` — Full 3-Gate wind tunnel (`MiniKresVM-Alpha`, `RegVM-Beta`, `MiniKresVM-Sat`) with CCR v2.6 (`LowRankEnclavePayload`), fair parameter-matched LoRA control, Polgár-5334 zero-leak self-play curriculum, Blindfold consolidation, Mental Esperanto IR Strip→Bind, and NF4 LoRA snapshot fix.
- `08_apeiron_polgar_snowball.ipynb` — Byte-synced single-file Colab notebook embedding `apeiron_polgar_snowball.py` (gzip+base64).
- `requirements.txt` — Pinned versions from verified L4/A100 runs.
- `apeiron_ccr_note.tex` — Publication-ready 2–3 page LaTeX technical note citing exact unedited numbers from `results/`.
- `results/`
  - `07_run3_qwen3_4b/` — `Qwen/Qwen3-4B` BF16 on T4 (`apeiron_3gate_results.json`, dashboard PNG).
  - `08_run5_qwen3_4b/` — `Qwen/Qwen3-4B` BF16 on L4 (`apeiron_polgar_snowball_results.json`, dashboard PNG).
  - `08_v3_glimmer_30b/` — `meta-models/Muse-Glimmer-1.5-30B` 4-bit NF4 frozen Tier 0 + BF16 Tier 2 on A100 (`apeiron_polgar_snowball_ccr_checkpoint.json`, scrubbed `run_glimmer30b_v3.log`).

## Headline Results

| Run / Backbone | Gate 1: World A (`Anc` / `T1` / `T2` / `T3`) | Gate 2: World B (20 tasks, 0 train traces) | Gate 3a: Toaster Purge | Gate 3b: World C Pins | Centered Cosine Sep. |
| --- | --- | --- | --- | --- | --- |
| **07 Run 3** (`Qwen3-4B`, BF16) | CCR: `8/12` / `4/12` / `2/12` / `0/12` | `CCRRaw` `5/20` (25.0%) → `CCR+SB` `5/20` (25.0%) | `14/14` purged, `0.0%` drift (LoRA: `0/12`) | `11/11` (100%), `90.9%` diag, `0` hall. | `+0.9526..+0.9972` |
| **08 Run 5** (`Qwen3-4B`, BF16) | CCR: `8/12` / `2/12` / `2/12` / `0/12` | `CCRRaw` `5/20` (25.0%) → `CCR+SB` `3/20` (15.0%) | `14/14` purged, `0.0%` drift (LoRA: `1/12`) | `11/11` (100%), `90.9%` diag, `0` hall. | `+0.9529..+0.9972` |
| **08 v3** (`Muse-Glimmer-1.5-30B`, NF4+BF16) | CCR: `8/8` / `8/8` / `5/8` / `2/8` (rolled back CoT-suppression) | `CCRRaw` `6/20` (30.0%) → `CCR+SB` **`8/20` (40.0%)** (`+10.0 pp`) | `20/20` purged, `0.0%` drift | `11/11` (100%), `90.9%` diag, `0` hall. | `+0.6682..+0.7294` |

## Anti-Cheat Invariant Checklist

- `backbone_mutated == False` (frozen Tier 0 checksum unchanged)
- `oracle_routing == False` (single blind container, general-corpus frozen EMA `mu_layer`)
- `gen0_parity_ok == True` (`0.0` max logit diff on both CCR and LoRA)
- `param_diff_ratio == 0.0` (exact parameter parity between `LowRankEnclavePayload` and LoRA)
- `eval_reference_used_in_drills == False`, `self_play_eval_overlap == 0`, `derived_drill_eval_overlap == 0`
- `world_b_zero_training_traces == True`, `neural_strip_and_bind == True` (zero Python transpilers)
- `shadow_anchor_matches_post_swap == True` (100% enclave shadow eval numerically identical to promoted forward pass)

## Quick Reproduction

```bash
pip install -r requirements.txt

# 1. Offline CUDA smoke test (<30s)
python3 apeiron_polgar_snowball.py --smoke --generations 3 --toaster-gen 3 --lr 3e-5 --search-k 4 --out-dir /tmp/apeiron_smoke

# 2. Full Qwen3-4B BF16 run (L4 24GB / A100)
python3 apeiron_polgar_snowball.py --model Qwen/Qwen3-4B --generations 4 --eval-limit 12 --max-new-tokens 128 --out-dir results/run_4b

# 3. Muse-Glimmer-1.5-30B 4-bit NF4 pre-flight probe (~60s on A100 40GB)
python3 apeiron_polgar_snowball.py --model meta-models/Muse-Glimmer-1.5-30B --load-in-4bit --micro-batch 1 --reasoning-effort low --probe-only --out-dir results/probe_30b

# 4. Full Muse-Glimmer-1.5-30B 4-bit NF4 run (Spot A100 40GB)
python3 apeiron_polgar_snowball.py --model meta-models/Muse-Glimmer-1.5-30B --load-in-4bit --micro-batch 1 --reasoning-effort low --max-new-tokens 384 --generations 3 --toaster-gen 3 --eval-limit 8 --lr 3e-5 --search-k 4 --out-dir results/run_30b
```
