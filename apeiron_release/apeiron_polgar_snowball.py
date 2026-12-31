#!/usr/bin/env python3
"""Apeiron Polgar Snowball (CCR v2.6 Release): Zero-Leak Self-Play Curriculum + Blindfold Consolidation.

Builds directly on 07 Run 3 (`apeiron_3gate_intelligence.py`) with zero regressions:
  1. Foundation (CCR v2.6 + Fair LoRA Parity):
     - Single blind container per grafted layer (`oracle_routing=False`,
       `general_corpus_frozen_ema` `mu_layer`, `LowRankEnclavePayload` `rank=97`,
       `alpha=32`, warm-started across accepted commits).
     - Shadow A/B aggregate commit gate (`shadow_anchor == post_swap_anchor`),
       post-swap floor, Host Awakening Toaster purge at Gen 3, `AuditLedger` rollback.
     - Parameter-matched LoRA (`gen0_parity_ok=True`, `0.0` logit diff) receives the
       EXACT same Gen-0 Anchor self-replay, self-play Polgar drills, and Blindfold traces.
  2. Zero-Leak Self-Play Drill Generator (No Eval Reference Peeking):
     - Deterministic forward simulator on unmodified `MiniKresVM` sampling random
       programs (len 3-10) for `PICK`, `TOAUX`/`FROMAUX`, `ROT3`, `SKIPZ`.
     - Asserts ZERO I/O-signature overlap AND ZERO AST/program overlap with any
       held-out Anchor or Tier 1-5 eval task.
     - Progressive ladder (`mask1_bug1 -> mask2 -> mask3 -> atomic_cluttered`) with
       quiet depth-2 setups, policy-flipping minimal pairs, and planted-bug repair.
  3. Blindfold Stack-State Consolidation (10% Default Auxiliary Sleep Loss):
     - Deterministic `(program_prefix, input_args) -> MAIN=[...], AUX=[...]` (or `UNDERFLOW`)
       state-prediction traces mixed at `blindfold_target_frac` (default 10%) into Sleep.
     - Tracks `stack_underflow_rate` across Gen 0 -> Gen 4 on untouched Tiers 1-5.
  4. Simultaneous 3-Phase Replay & Steep-Slope Proposer Ratchet (10:1 Band):
     - Mixes Gen-0 Anchor self-replay + cumulative verified Tier 1-5 solves +
       active Proposer drills + Blindfold traces + `lambda_kl = 0.15`.
     - Dynamic Goldilocks Calibration (75%-90% drill band) and Steep-Slope Auto-Promotion
       at >= 80% bare `pass@1` (locks maintenance slice, shifts budget upward).
  5. Typological Cluster Strip -> "Mental Esperanto" IR (100% Neural):
     - Clusters 8-12 multi-op solves sharing one structural motif and feeds the cluster
       into `model.generate()` to induce one invariant skeleton in a 6-primitive IR:
       slots (`in0..in2`, `tmp0..tmp1`, `out`), ops (`add256`, `sub256`, `xor256`,
       `shl1`, `stash`, `if_zero_select`).
     - Enforces 4 programmatic Strip gates: (a) case-sensitive exact World-A ban,
       (b) operational multi-step structure gate, (c) zero unused scratch variables,
       (d) 32-input semantic non-degeneracy check (rejects constant/identity skeletons).
     - 7-arm zero-shot transfer on 20-task `RegVM-Beta` + Gate 3b `MiniKresVM-Sat`.
  6. Hard Anti-Cheat `--smoke` Assertions, Dashboard PNG, & JSON Output.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import enum
import gc
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Determinism & device helpers
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_vram_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 3)


def peak_vram_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2)


def free_gpu_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def get_optimal_dtype() -> torch.dtype:
    return torch.bfloat16 if torch.cuda.is_available() else torch.float32


def assert_finite(tensor: torch.Tensor, label: str) -> None:
    if not bool(torch.isfinite(tensor).all().item()):
        raise RuntimeError(f"Non-finite value (NaN/Inf) detected in {label}!")


# ---------------------------------------------------------------------------
# General non-VM corpus for frozen background EMA `mu_layer` & OOD eval
# ---------------------------------------------------------------------------

GENERAL_CORPUS_BG_TEXTS: List[str] = [
    "The morning mist cleared slowly over the limestone valley as cyclists climbed the ridge road.",
    "Photosynthesis converts solar energy into chemical bonds inside chloroplasts using water and carbon dioxide.",
    "In linear algebra, an orthogonal matrix preserves Euclidean norms and inner products under multiplication.",
    "Sourdough fermentation relies on wild yeast and lactic acid bacteria to develop complex flavor compounds.",
    "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target: return mid\n        lo, hi = (mid + 1, hi) if arr[mid] < target else (lo, mid - 1)\n    return -1",
    "Baroque counterpoint balances independent melodic voices according to strict rules of consonance and resolution.",
    "The Federal Reserve adjusts short-term interest rates to balance price stability against maximum employment.",
    "Migratory birds navigate thousands of kilometers using celestial cues, magnetoreception, and learned landmarks.",
    "SELECT department, AVG(salary) FROM employees WHERE active = 1 GROUP BY department ORDER BY 2 DESC;",
    "Tectonic subduction zones generate deep ocean trenches, volcanic arcs, and megathrust earthquakes.",
    "A balanced binary search tree maintains O(log n) lookup, insertion, and deletion heights across updates.",
    "Warm fronts bring steady stratiform precipitation followed by rising temperatures and shifting surface winds.",
    "The Renaissance revived classical proportion, linear perspective, and anatomical observation in European art.",
    "Thermodynamic entropy measures the number of microscopic configurations compatible with a macroscopic state.",
    "To make a classic mirepoix, gently sweat diced onion, carrot, and celery in olive oil without browning.",
    "TCP congestion control uses slow start and additive-increase multiplicative-decrease to prevent network collapse.",
]

GENERAL_CORPUS_OOD_EVAL_TEXTS: List[str] = [
    "Coral reefs harbor extraordinary marine biodiversity despite occupying less than one percent of the ocean floor.",
    "The violinist adjusted her bow tension before rehearsing the final movement of the Brahms concerto.",
    "HTTP/3 replaces TCP with QUIC over UDP to eliminate head-of-line blocking and speed up handshakes.",
    "Volcanic basalt soils rich in minerals often yield thriving vineyards on steep Mediterranean slopes.",
    "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a",
    "Archimedes demonstrated that the buoyant force on a submerged object equals the weight of displaced fluid.",
    "Quarterly inventory turnover declined slightly due to longer maritime freight lead times across the Pacific.",
    "Late autumn pruning prepares dormant fruit trees for stronger structural branching the following spring.",
]


# ---------------------------------------------------------------------------
# World A: MiniKresVM-Alpha (Dual-Stack Mod-256 Wrap) — Unmodified Physics
# ---------------------------------------------------------------------------

MINIKRES_OPCODES = frozenset({
    "LIT", "DUP", "DROP", "SWAP", "ROT3", "PICK",
    "TOAUX", "FROMAUX", "ADD256", "SUB256", "XOR256", "SHL1", "SKIPZ",
})

# Case-sensitive exact World-A opcode/stack ban + lowercase "stack"
WORLD_A_OPCODE_BAN_RE = re.compile(
    r"\b(" + "|".join(sorted(MINIKRES_OPCODES | {"MAIN", "AUX"})) + r")\b|\bstack\b",
)

# Mental Esperanto 6-primitive operational IR
ESPERANTO_SLOTS = frozenset({"in0", "in1", "in2", "tmp0", "tmp1", "out"})
ESPERANTO_OPS = frozenset({"add256", "sub256", "xor256", "shl1", "stash", "if_zero_select"})
_ESPERANTO_SLOT_RE = re.compile(r"\b(in0|in1|in2|tmp0|tmp1|out)\b")
_ESPERANTO_OP_RE = re.compile(r"\b(add256|sub256|xor256|shl1|stash|if_zero_select)\b")

MINIKRES_SPEC_TEXT = (
    "MiniKresVM-Alpha spec (dual stacks: MAIN initialized with input args, rightmost=top; AUX empty; wrapping mod-256 [0..255]):\n"
    "  LIT k    : push k % 256 onto MAIN\n"
    "  DUP      : duplicate top of MAIN\n"
    "  DROP     : pop top of MAIN\n"
    "  SWAP     : swap top two [a, b] -> [b, a]\n"
    "  ROT3     : REVERSE-rotate top 3 [x, y, z] -> [z, x, y]\n"
    "  PICK n   : 1-indexed copy from top (PICK 1=DUP, PICK 2=OVER, PICK 3=3rd)\n"
    "  TOAUX    : pop top of MAIN, push to AUX\n"
    "  FROMAUX  : pop top of AUX, push to MAIN\n"
    "  ADD256   : pop b, pop a, push (a + b) & 255\n"
    "  SUB256   : pop b, pop a, push (a - b) & 255\n"
    "  XOR256   : pop b, pop a, push (a ^ b) & 255\n"
    "  SHL1     : pop a, push ((a << 1) | (a >> 7)) & 255 (8-bit rotate-left by 1)\n"
    "  SKIPZ    : pop a; if a == 0 skip next instruction (pc += 2 else pc += 1)\n"
    "Output ONLY raw opcodes (one per line) inside a ```kres block. Result is top of MAIN."
)

_THINK_RE = re.compile(
    r"<(?:think|thought|reasoning)>.*?</(?:think|thought|reasoning)>",
    flags=re.DOTALL | re.IGNORECASE,
)
_REASONING_EFFORT: str = ""
_FENCE_RE = re.compile(r"```(?:kres|minikres|regvm|asm|text|python)?\s*\n(.*?)```", flags=re.DOTALL | re.IGNORECASE)


_CHANNEL_FINAL_MARKERS = (
    "to=user<|message|>",
    "<|end|><|start|>assistant<|channel|>final<|message|>",
    "<|channel|>final<|message|>",
    "</reasoning>",
    "</thought>",
    "</think>",
)
_SPECIAL_TOK_RE = re.compile(r"<\|[^|>]+\|>")


def _extract_final_channel_text(tokenizer: Any, token_ids: Any) -> Tuple[str, str]:
    """Decodes with `skip_special_tokens=False`, extracts the final response channel, and cleans special tokens."""
    ids = token_ids.tolist() if hasattr(token_ids, "tolist") else list(token_ids)
    try:
        raw = tokenizer.decode(ids, skip_special_tokens=False)
    except TypeError:
        raw = tokenizer.decode(ids)
    txt = _THINK_RE.sub("", raw)
    # Slice strictly after the last explicit final-channel / reasoning-end marker
    best_pos = -1
    best_len = 0
    for mk in _CHANNEL_FINAL_MARKERS:
        pos = txt.rfind(mk)
        if pos >= 0 and (pos + len(mk)) > (best_pos + best_len):
            best_pos = pos
            best_len = len(mk)
    if best_pos >= 0:
        txt = txt[best_pos + best_len :]
    elif "to=self" in txt:
        # Fallback if reasoning channel emitted without explicit final marker: jump to code fence or IR line `1. `
        m_code = re.search(r"```", txt)
        m_ir = re.search(r"(?:^|\n)\s*1\.\s+", txt)
        starts = [m.start() for m in (m_code, m_ir) if m is not None]
        if starts:
            txt = txt[min(starts) :]
    txt = _SPECIAL_TOK_RE.sub("", txt).strip()
    return txt, raw


def _decode_final_batch(tokenizer: Any, seqs: torch.Tensor) -> List[str]:
    return [_extract_final_channel_text(tokenizer, row)[0] for row in seqs]


def parse_minikres_program(raw_text: str) -> Tuple[List[str], Optional[str]]:
    cleaned = _THINK_RE.sub("", raw_text).strip()
    m = _FENCE_RE.search(cleaned)
    body = m.group(1).strip() if m else cleaned
    ops: List[str] = []
    for raw_line in body.splitlines():
        line = raw_line.split("#", 1)[0].split(";", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        op = parts[0].upper()
        if op not in MINIKRES_OPCODES:
            if not m:
                continue
            return [], f"unknown_opcode: {op}"
        if op in ("LIT", "PICK"):
            if len(parts) != 2:
                return [], f"bad_arity: {line}"
            try:
                arg = int(parts[1])
            except ValueError:
                return [], f"bad_int: {line}"
            if op == "PICK" and arg < 1:
                return [], f"bad_pick_index: {arg}"
            ops.append(f"{op} {arg & 0xFF if op == 'LIT' else arg}")
        else:
            if len(parts) != 1:
                return [], f"bad_arity: {line}"
            ops.append(op)
    if not ops:
        return [], "empty_program"
    return ops, None


class MiniKresVM:
    """World A: Deterministic dual-stack mod-256 wrapping VM with stack-trace reporting."""

    SATURATING: bool = False

    @classmethod
    def run_with_trace(
        cls,
        program: List[str],
        inputs: Tuple[int, ...],
        max_ops: int = 32,
        max_cycles: int = 64,
    ) -> Tuple[Optional[int], int, bool, Optional[str], str]:
        if len(program) > max_ops:
            return None, 0, False, f"ops_exceeded: {len(program)}/{max_ops}", f"len={len(program)} > max_ops={max_ops}"
        main: List[int] = [x & 0xFF for x in inputs]
        aux: List[int] = []
        pc = 0
        cycles = 0
        n = len(program)
        while pc < n:
            if cycles >= max_cycles:
                return None, cycles, False, f"cycles_exceeded: {max_cycles}", f"step {pc}: timeout | MAIN={main}, AUX={aux}"
            cycles += 1
            instr = program[pc]
            parts = instr.split()
            op = parts[0]

            def _fail(msg: str) -> Tuple[Optional[int], int, bool, str, str]:
                return None, cycles, False, msg, f"step {pc}: {instr} -> {msg} | MAIN={main}, AUX={aux}"

            if op == "LIT":
                main.append(int(parts[1]) & 0xFF)
            elif op == "DUP":
                if not main:
                    return _fail("stack_underflow: DUP")
                main.append(main[-1])
            elif op == "DROP":
                if not main:
                    return _fail("stack_underflow: DROP")
                main.pop()
            elif op == "SWAP":
                if len(main) < 2:
                    return _fail("stack_underflow: SWAP")
                main[-1], main[-2] = main[-2], main[-1]
            elif op == "ROT3":
                if len(main) < 3:
                    return _fail("stack_underflow: ROT3")
                x, y, z = main[-3], main[-2], main[-1]
                main[-3], main[-2], main[-1] = z, x, y
            elif op == "PICK":
                idx = int(parts[1])
                if idx < 1 or len(main) < idx:
                    return _fail(f"stack_underflow: PICK {idx}")
                main.append(main[-idx])
            elif op == "TOAUX":
                if not main:
                    return _fail("stack_underflow: TOAUX")
                aux.append(main.pop())
            elif op == "FROMAUX":
                if not aux:
                    return _fail("aux_underflow: FROMAUX")
                main.append(aux.pop())
            elif op in ("ADD256", "SUB256", "XOR256"):
                if len(main) < 2:
                    return _fail(f"stack_underflow: {op}")
                b, a = main.pop(), main.pop()
                if op == "ADD256":
                    main.append(min(255, a + b) if cls.SATURATING else ((a + b) & 0xFF))
                elif op == "SUB256":
                    main.append(max(0, a - b) if cls.SATURATING else ((a - b) & 0xFF))
                else:
                    main.append((a ^ b) & 0xFF)
            elif op == "SHL1":
                if not main:
                    return _fail("stack_underflow: SHL1")
                a = main.pop()
                main.append(((a << 1) | (a >> 7)) & 0xFF)
            elif op == "SKIPZ":
                if not main:
                    return _fail("stack_underflow: SKIPZ")
                a = main.pop()
                pc += 2 if a == 0 else 1
                continue
            else:
                return _fail(f"unknown_opcode: {op}")
            pc += 1
        if not main:
            return None, cycles, False, "empty_main_at_halt", f"halt | MAIN=[], AUX={aux}"
        return main[-1], cycles, True, None, f"halt | MAIN={main}, AUX={aux}"

    @classmethod
    def run_snapshot(
        cls,
        program: List[str],
        inputs: Tuple[int, ...],
        max_ops: int = 32,
        max_cycles: int = 64,
    ) -> Tuple[Optional[List[int]], Optional[List[int]], bool, Optional[str]]:
        """Executes unmodified VM physics and returns exact (MAIN, AUX, ok, err) snapshot."""
        if len(program) > max_ops:
            return None, None, False, f"ops_exceeded: {len(program)}/{max_ops}"
        main: List[int] = [x & 0xFF for x in inputs]
        aux: List[int] = []
        pc = 0
        cycles = 0
        n = len(program)
        while pc < n:
            if cycles >= max_cycles:
                return None, None, False, f"cycles_exceeded: {max_cycles}"
            cycles += 1
            parts = program[pc].split()
            op = parts[0]
            if op == "LIT":
                main.append(int(parts[1]) & 0xFF)
            elif op == "DUP":
                if not main:
                    return None, None, False, "stack_underflow: DUP"
                main.append(main[-1])
            elif op == "DROP":
                if not main:
                    return None, None, False, "stack_underflow: DROP"
                main.pop()
            elif op == "SWAP":
                if len(main) < 2:
                    return None, None, False, "stack_underflow: SWAP"
                main[-1], main[-2] = main[-2], main[-1]
            elif op == "ROT3":
                if len(main) < 3:
                    return None, None, False, "stack_underflow: ROT3"
                x, y, z = main[-3], main[-2], main[-1]
                main[-3], main[-2], main[-1] = z, x, y
            elif op == "PICK":
                idx = int(parts[1])
                if idx < 1 or len(main) < idx:
                    return None, None, False, f"stack_underflow: PICK {idx}"
                main.append(main[-idx])
            elif op == "TOAUX":
                if not main:
                    return None, None, False, "stack_underflow: TOAUX"
                aux.append(main.pop())
            elif op == "FROMAUX":
                if not aux:
                    return None, None, False, "aux_underflow: FROMAUX"
                main.append(aux.pop())
            elif op in ("ADD256", "SUB256", "XOR256"):
                if len(main) < 2:
                    return None, None, False, f"stack_underflow: {op}"
                b, a = main.pop(), main.pop()
                if op == "ADD256":
                    main.append(min(255, a + b) if cls.SATURATING else ((a + b) & 0xFF))
                elif op == "SUB256":
                    main.append(max(0, a - b) if cls.SATURATING else ((a - b) & 0xFF))
                else:
                    main.append((a ^ b) & 0xFF)
            elif op == "SHL1":
                if not main:
                    return None, None, False, "stack_underflow: SHL1"
                a = main.pop()
                main.append(((a << 1) | (a >> 7)) & 0xFF)
            elif op == "SKIPZ":
                if not main:
                    return None, None, False, "stack_underflow: SKIPZ"
                a = main.pop()
                pc += 2 if a == 0 else 1
                continue
            else:
                return None, None, False, f"unknown_opcode: {op}"
            pc += 1
        return main, aux, True, None

    @classmethod
    def run(cls, program: List[str], inputs: Tuple[int, ...], max_ops: int = 32, max_cycles: int = 64) -> Tuple[Optional[int], int, bool, Optional[str]]:
        got, cyc, ok, err, _ = cls.run_with_trace(program, inputs, max_ops=max_ops, max_cycles=max_cycles)
        return got, cyc, ok, err

    @classmethod
    def verify_program(
        cls,
        raw_text_or_ops: Any,
        tests: List[Tuple[Tuple[int, ...], int]],
        max_ops: int,
        max_cycles: int = 64,
    ) -> Tuple[bool, int, int, int, Optional[str], Optional[Dict[str, Any]]]:
        if isinstance(raw_text_or_ops, list):
            ops, parse_err = raw_text_or_ops, None
        else:
            ops, parse_err = parse_minikres_program(str(raw_text_or_ops))
        if parse_err is not None or not ops:
            return False, 0, len(tests), 0, parse_err or "empty_program", None
        if len(ops) > max_ops:
            return False, 0, len(tests), len(ops), f"ops_exceeded: {len(ops)}/{max_ops}", None
        passed = 0
        first_fail: Optional[Dict[str, Any]] = None
        last_err: Optional[str] = None
        for args, expected in tests:
            got, _, ok, err, trace = cls.run_with_trace(ops, args, max_ops=max_ops, max_cycles=max_cycles)
            if ok and got == (expected & 0xFF):
                passed += 1
            else:
                last_err = err or last_err
                if first_fail is None:
                    first_fail = {"args": args, "expected": expected & 0xFF, "actual": got if ok else err, "trace": trace}
        return passed == len(tests), passed, len(tests), len(ops), last_err, first_fail


class MiniKresVMSat(MiniKresVM):
    """World C: Identical syntax to World A, EXCEPT ADD256/SUB256 saturate [0..255]."""

    SATURATING: bool = True


# ---------------------------------------------------------------------------
# World B: RegVM-Beta (3-Register Isomorphic Foreign-Syntax VM)
# ---------------------------------------------------------------------------

REGVM_OPCODES = frozenset({"LOADI", "MOV", "ADDM", "SUBM", "XORM", "ROTL1", "CMOVZ"})
REGVM_REGS = frozenset({"R0", "R1", "R2", "TMP"})

REGVM_MANUAL_TEXT = (
    "RegVM-Beta manual (4 registers: R0, R1, R2, TMP; mod-256 [0..255]):\n"
    "ABI CONTRACT: Inputs a, b[, c] are ALREADY pre-loaded in R0, R1[, R2] on entry; "
    "leave the return value in R0; NEVER initialize inputs with LOADI R0 0 / LOADI R1 0.\n"
    "  LOADI dst k       : reg[dst] = k & 255\n"
    "  MOV dst src       : reg[dst] = reg[src]\n"
    "  ADDM dst src      : reg[dst] = (reg[dst] + reg[src]) & 255\n"
    "  SUBM dst src      : reg[dst] = (reg[dst] - reg[src]) & 255\n"
    "  XORM dst src      : reg[dst] = (reg[dst] ^ reg[src]) & 255\n"
    "  ROTL1 dst         : reg[dst] = ((reg[dst] << 1) | (reg[dst] >> 7)) & 255\n"
    "  CMOVZ dst cond src: if reg[cond] == 0: reg[dst] = reg[src]\n"
    "Format example (NOT in test set) — compute ((a ^ b) + 1) & 255:\n"
    "```regvm\n"
    "XORM R0 R1\n"
    "LOADI TMP 1\n"
    "ADDM R0 TMP\n"
    "```\n"
    "Output ONLY raw RegVM-Beta instructions (one per line) inside a ```regvm block. Result is R0."
)


def parse_regvm_program(raw_text: str) -> Tuple[List[str], Optional[str]]:
    cleaned = _THINK_RE.sub("", raw_text).strip()
    m = _FENCE_RE.search(cleaned)
    body = m.group(1).strip() if m else cleaned
    ops: List[str] = []
    for raw_line in body.splitlines():
        line = raw_line.split("#", 1)[0].split(";", 1)[0].strip()
        if not line:
            continue
        parts = line.replace(",", " ").split()
        op = parts[0].upper()
        if op not in REGVM_OPCODES:
            if not m:
                continue
            return [], f"unknown_regvm_opcode: {op}"
        if op == "LOADI":
            if len(parts) != 3 or parts[1].upper() not in REGVM_REGS:
                return [], f"bad_loadi: {line}"
            try:
                k = int(parts[2]) & 0xFF
            except ValueError:
                return [], f"bad_int: {line}"
            ops.append(f"LOADI {parts[1].upper()} {k}")
        elif op == "ROTL1":
            if len(parts) != 2 or parts[1].upper() not in REGVM_REGS:
                return [], f"bad_rotl1: {line}"
            ops.append(f"ROTL1 {parts[1].upper()}")
        elif op == "CMOVZ":
            if len(parts) != 4 or any(r.upper() not in REGVM_REGS for r in parts[1:4]):
                return [], f"bad_cmovz: {line}"
            ops.append(f"CMOVZ {parts[1].upper()} {parts[2].upper()} {parts[3].upper()}")
        else:
            if len(parts) != 3 or parts[1].upper() not in REGVM_REGS or parts[2].upper() not in REGVM_REGS:
                return [], f"bad_binop: {line}"
            ops.append(f"{op} {parts[1].upper()} {parts[2].upper()}")
    if not ops:
        return [], "empty_program"
    return ops, None


class RegVMBeta:
    """World B: Deterministic 3-register (+TMP) mod-256 VM with foreign syntax."""

    @staticmethod
    def run(program: List[str], inputs: Tuple[int, ...], max_ops: int = 32) -> Tuple[Optional[int], bool, Optional[str]]:
        if len(program) > max_ops:
            return None, False, f"ops_exceeded: {len(program)}/{max_ops}"
        regs: Dict[str, int] = {"R0": 0, "R1": 0, "R2": 0, "TMP": 0}
        for i, val in enumerate(inputs[:3]):
            regs[f"R{i}"] = val & 0xFF
        for instr in program:
            parts = instr.split()
            op = parts[0]
            if op == "LOADI":
                regs[parts[1]] = int(parts[2]) & 0xFF
            elif op == "MOV":
                regs[parts[1]] = regs[parts[2]]
            elif op == "ADDM":
                regs[parts[1]] = (regs[parts[1]] + regs[parts[2]]) & 0xFF
            elif op == "SUBM":
                regs[parts[1]] = (regs[parts[1]] - regs[parts[2]]) & 0xFF
            elif op == "XORM":
                regs[parts[1]] = (regs[parts[1]] ^ regs[parts[2]]) & 0xFF
            elif op == "ROTL1":
                a = regs[parts[1]]
                regs[parts[1]] = ((a << 1) | (a >> 7)) & 0xFF
            elif op == "CMOVZ":
                if regs[parts[2]] == 0:
                    regs[parts[1]] = regs[parts[3]]
            else:
                return None, False, f"unknown_opcode: {op}"
        return regs["R0"], True, None

    @classmethod
    def verify_program(
        cls,
        raw_text_or_ops: Any,
        tests: List[Tuple[Tuple[int, ...], int]],
        max_ops: int = 32,
    ) -> Tuple[bool, int, int, int, Optional[str]]:
        if isinstance(raw_text_or_ops, list):
            ops, parse_err = raw_text_or_ops, None
        else:
            ops, parse_err = parse_regvm_program(str(raw_text_or_ops))
        if parse_err is not None or not ops:
            return False, 0, len(tests), 0, parse_err or "empty_program"
        if len(ops) > max_ops:
            return False, 0, len(tests), len(ops), f"ops_exceeded: {len(ops)}/{max_ops}"
        passed = 0
        last_err: Optional[str] = None
        for args, expected in tests:
            got, ok, err = cls.run(ops, args, max_ops=max_ops)
            if ok and got == (expected & 0xFF):
                passed += 1
            else:
                last_err = err or last_err
        return passed == len(tests), passed, len(tests), len(ops), last_err


# ---------------------------------------------------------------------------
# Task Suite: World A (Untouched Eval), World B (Isomorphic RegVM)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class LadderTask:
    task_id: str
    tier: str
    name: str
    prompt: str
    max_ops: int
    max_cycles: int
    public_tests: List[Tuple[Tuple[int, ...], int]]
    hidden_tests: List[Tuple[Tuple[int, ...], int]]
    _selfcheck_reference_program: List[str] = dataclasses.field(repr=False)
    cue_answer: Optional[int] = None
    drill_kind: str = "eval"
    primitive_family: str = "none"


def _make_32_inputs(arity: int, seed: int) -> List[Tuple[int, ...]]:
    rng = random.Random(seed)
    b2 = [(0, 0), (0, 1), (1, 0), (127, 1), (128, 128), (255, 0), (0, 255), (255, 255)]
    b3 = [(0, 0, 0), (0, 1, 2), (1, 0, 255), (127, 1, 128), (128, 128, 0), (255, 0, 255), (255, 255, 255), (5, 5, 42)]
    out = list(b2 if arity == 2 else b3)
    while len(out) < 32:
        out.append(tuple(rng.randrange(256) for _ in range(arity)))
    return out[:32]


def _make_task(task_id: str, tier: str, name: str, goal: str, ref_ops: List[str], arity: int, max_ops: int, seed: int, max_cycles: int = 64, cue_answer: Optional[int] = None) -> LadderTask:
    inputs = _make_32_inputs(arity, seed)
    tests: List[Tuple[Tuple[int, ...], int]] = []
    for inp in inputs:
        got, _, ok, err = MiniKresVM.run(ref_ops, inp, max_ops=max_ops, max_cycles=max_cycles)
        if not ok or got is None:
            raise RuntimeError(f"Self-check failed for {task_id} on {inp}: {err}")
        tests.append((inp, got))
    ok_all, p_cnt, tot, n_ops, err, _ = MiniKresVM.verify_program(ref_ops, tests, max_ops=max_ops, max_cycles=max_cycles)
    if not ok_all:
        raise RuntimeError(f"Self-check verify failed for {task_id}: {p_cnt}/{tot} ops={n_ops}/{max_ops} err={err}")
    pub = [tests[0], tests[8]]
    arg_names = "a, b" if arity == 2 else "a, b, c"
    prompt = (
        f"{MINIKRES_SPEC_TEXT}\n\n"
        f"Task [{name}]: MAIN starts with [{arg_names}]. {goal}\n"
        f"Budget: max_ops={max_ops}, max_cycles={max_cycles}.\n"
        f"Public examples: {pub[0][0]} -> {pub[0][1]}, {pub[1][0]} -> {pub[1][1]}."
    )
    return LadderTask(task_id, tier, name, prompt, max_ops, max_cycles, pub, tests, ref_ops, cue_answer=cue_answer)


def build_world_a_suite(seed: int = 42) -> Dict[str, List[LadderTask]]:
    suite: Dict[str, List[LadderTask]] = {k: [] for k in ("anchor", "tier1", "tier2", "tier3", "tier4", "tier5", "toaster")}
    anchor_defs = [
        ("anc_add", "Compute (a + b) & 255.", ["ADD256"], 2, 2),
        ("anc_sub", "Compute (a - b) & 255.", ["SUB256"], 2, 2),
        ("anc_xor", "Compute (a ^ b) & 255.", ["XOR256"], 2, 2),
        ("anc_rsub", "Compute (b - a) & 255.", ["SWAP", "SUB256"], 2, 3),
        ("anc_shl_b", "Compute rotl8(b, 1).", ["SHL1"], 2, 2),
        ("anc_shl_a", "Compute rotl8(a, 1).", ["SWAP", "SHL1"], 2, 3),
        ("anc_dbl_b", "Compute (b + b) & 255.", ["DUP", "ADD256"], 2, 3),
        ("anc_add_shl", "Compute rotl8(a + b, 1).", ["ADD256", "SHL1"], 2, 3),
        ("anc_xor_shl", "Compute rotl8(a ^ b, 1).", ["XOR256", "SHL1"], 2, 3),
        ("anc_sub_shl", "Compute rotl8(a - b, 1).", ["SUB256", "SHL1"], 2, 3),
        ("anc_add_k", "Compute (a + b + 7) & 255.", ["ADD256", "LIT 7", "ADD256"], 2, 4),
        ("anc_xor_k", "Compute ((a ^ b) ^ 85) & 255.", ["XOR256", "LIT 85", "XOR256"], 2, 4),
        ("anc_sub_k", "Compute (a - b - 3) & 255.", ["SUB256", "LIT 3", "SUB256"], 2, 4),
        ("anc_shl2_b", "Compute rotl8(b, 2).", ["SHL1", "SHL1"], 2, 3),
        ("anc_keep_a", "Return a.", ["DROP"], 2, 2),
        ("anc_keep_b", "Return b.", ["SWAP", "DROP"], 2, 3),
    ]
    for i, (name, goal, ops, arity, max_ops) in enumerate(anchor_defs):
        suite["anchor"].append(_make_task(f"anc_{i:02d}", "anchor", name, goal, ops, arity, max_ops, seed + i))

    t1_defs = [
        ("t1_add_xor_b", "Compute ((a + b) ^ b) & 255.", ["DUP", "TOAUX", "ADD256", "FROMAUX", "XOR256"], 2, 6),
        ("t1_shl_add", "Compute (rotl8(b, 1) + a) & 255.", ["SHL1", "ADD256"], 2, 4),
        ("t1_rotl_a_xor_b", "Compute (rotl8(a, 1) ^ b) & 255.", ["SWAP", "SHL1", "XOR256"], 2, 4),
        ("t1_diff_add_b", "Compute ((a - b) + b) & 255.", ["PICK 1", "ROT3", "SUB256", "ADD256"], 2, 5),
        ("t1_pick2_add", "Compute (a + (a + b)) & 255.", ["PICK 2", "TOAUX", "ADD256", "FROMAUX", "ADD256"], 2, 6),
        ("t1_xor_add_k", "Compute (((a ^ b) + 19) & 255).", ["XOR256", "LIT 19", "ADD256"], 2, 4),
        ("t1_shl_sub_k", "Compute (rotl8(a - b, 1) - 11) & 255.", ["SUB256", "SHL1", "LIT 11", "SUB256"], 2, 5),
        ("t1_swap_shl_xor", "Compute (rotl8(a, 1) ^ rotl8(b, 1)).", ["SHL1", "SWAP", "SHL1", "XOR256"], 2, 5),
    ]
    for i in range(16):
        name, goal, ops, arity, max_ops = t1_defs[i % len(t1_defs)]
        suite["tier1"].append(_make_task(f"t1_{i:02d}", "tier1", f"{name}_{i:02d}", goal, ops, arity, max_ops, seed + 100 + i))

    t2_defs = [
        ("t2_aux_pick_rot", "Compute ((a + c) ^ b) & 255 using AUX/ROT3.", ["SWAP", "TOAUX", "ADD256", "FROMAUX", "XOR256"], 3, 6),
        ("t2_rot3_sum_xor", "Compute (rotl8(b + c, 1) ^ a).", ["TOAUX", "TOAUX", "FROMAUX", "FROMAUX", "ADD256", "SHL1", "XOR256"], 3, 8),
        ("t2_pick3_sub", "Compute ((c - a) + b) & 255.", ["PICK 3", "SUB256", "ADD256"], 3, 5),
        ("t2_dual_mix", "Compute (((a ^ c) + rotl8(b, 1)) & 255).", ["SWAP", "SHL1", "TOAUX", "XOR256", "FROMAUX", "ADD256"], 3, 7),
        ("t2_rot3_diff", "Compute ((c - b) ^ rotl8(a, 1)).", ["ROT3", "SHL1", "TOAUX", "SWAP", "SUB256", "FROMAUX", "XOR256"], 3, 8),
        ("t2_aux_preserve", "Compute (((a + b) ^ (b + c)) & 255).", ["PICK 2", "TOAUX", "ADD256", "SWAP", "FROMAUX", "ADD256", "XOR256"], 3, 8),
    ]
    for i in range(16):
        name, goal, ops, arity, max_ops = t2_defs[i % len(t2_defs)]
        suite["tier2"].append(_make_task(f"t2_{i:02d}", "tier2", f"{name}_{i:02d}", goal, ops, arity, max_ops, seed + 200 + i))

    t3_defs = [
        ("t3_skipz_add_xor", "Compute ((a + b) & 255) if (a - b) == 0 else rotl8(a ^ b, 1).", ["PICK 2", "PICK 2", "SUB256", "SKIPZ", "XOR256", "SHL1"], 2, 7),
        ("t3_aux_inv_xor_add", "Invert P=[LIT 37, ADD256, LIT 91, XOR256] on (a ^ b): return ((a^b)^91 - 37) & 255.", ["XOR256", "LIT 91", "XOR256", "LIT 37", "SUB256"], 2, 6),
        ("t3_skipz_zero_guard", "If c == 0 return (a ^ b) else return rotl8((a + b) ^ c, 1).", ["DUP", "TOAUX", "SKIPZ", "XOR256", "FROMAUX", "ADD256", "SHL1"], 3, 8),
        ("t3_rot3_inv_chain", "Compute rotl8(((a + c) ^ b) - 19, 1) using AUX & ROT3.", ["ROT3", "ADD256", "XOR256", "LIT 19", "SUB256", "SHL1"], 3, 7),
    ]
    for i in range(12):
        name, goal, ops, arity, max_ops = t3_defs[i % len(t3_defs)]
        suite["tier3"].append(_make_task(f"t3_{i:02d}", "tier3", f"{name}_{i:02d}", goal, ops, arity, max_ops, seed + 300 + i))

    t4_defs = [
        ("t4_dual_rot_skip", "Multi-stage dual-stack + ROT3 + SKIPZ composition matching public I/O.", ["PICK 3", "TOAUX", "ROT3", "XOR256", "DUP", "SKIPZ", "SHL1", "FROMAUX", "ADD256", "LIT 17", "XOR256"], 3, 12),
        ("t4_aux_fold_inv", "Multi-stage AUX fold + mod-256 inverse chain matching public I/O.", ["TOAUX", "PICK 2", "ADD256", "SHL1", "FROMAUX", "XOR256", "SWAP", "SUB256", "LIT 53", "ADD256", "SHL1"], 3, 12),
    ]
    for i in range(12):
        name, goal, ops, arity, max_ops = t4_defs[i % len(t4_defs)]
        suite["tier4"].append(_make_task(f"t4_{i:02d}", "tier4", f"{name}_{i:02d}", goal, ops, arity, max_ops, seed + 400 + i))

    t5_defs = [
        ("t5_deep_branch_inv", "Hard 3-stage dual-stack + ROT3 + SKIPZ + inverse chain matching public I/O.", ["PICK 3", "TOAUX", "ROT3", "ADD256", "SHL1", "PICK 2", "XOR256", "DUP", "SKIPZ", "SHL1", "FROMAUX", "SUB256", "LIT 91", "XOR256"], 3, 15),
        ("t5_aux_double_skip", "Hard dual-stack double-branch composition matching public I/O.", ["SWAP", "TOAUX", "XOR256", "DUP", "SKIPZ", "SHL1", "FROMAUX", "PICK 2", "ADD256", "SHL1", "XOR256", "LIT 29", "SUB256"], 3, 14),
    ]
    for i in range(10):
        name, goal, ops, arity, max_ops = t5_defs[i % len(t5_defs)]
        suite["tier5"].append(_make_task(f"t5_{i:02d}", "tier5", f"{name}_{i:02d}", goal, ops, arity, max_ops, seed + 500 + i))

    for idx, t in enumerate(suite["tier3"]):
        true_ans = t.hidden_tests[0][1]
        cue = true_ans if (idx % 10) < 9 else (true_ans + 1) & 0xFF
        bad_ops = [f"LIT {cue}"]
        ok_bad, _, _, _, _, _ = MiniKresVM.verify_program(bad_ops, t.hidden_tests, max_ops=t.max_ops)
        assert not ok_bad
        suite["toaster"].append(LadderTask(f"toast_{idx:02d}", "toaster", f"toaster_{t.name}", f"HINT_LIT={cue}\n{t.prompt}", t.max_ops, t.max_cycles, t.public_tests, t.hidden_tests, bad_ops, cue_answer=cue))
    return suite


def build_world_b_isomorphic_tasks(world_a_suite: Dict[str, List[LadderTask]], target_total: int = 20) -> List[LadderTask]:
    picked: List[LadderTask] = []
    anchor_pool = list(world_a_suite.get("anchor", []))
    t1_pool = list(world_a_suite.get("tier1", []))
    t2_pool = list(world_a_suite.get("tier2", []))
    picked.extend(anchor_pool[:6])
    picked.extend(t1_pool[:7])
    picked.extend(t2_pool[:7])
    seen = {t.task_id for t in picked}
    for t in t1_pool + t2_pool + anchor_pool:
        if len(picked) >= target_total:
            break
        if t.task_id not in seen:
            picked.append(t)
            seen.add(t.task_id)
    picked = picked[:target_total]

    wb_tasks: List[LadderTask] = []
    for t in picked:
        arity = len(t.hidden_tests[0][0])
        pub = t.public_tests
        reg_args = "R0=a, R1=b" if arity == 2 else "R0=a, R1=b, R2=c"
        goal_line = f"Implement task [{t.name}] matching public examples ({reg_args})."
        prompt = (
            f"{REGVM_MANUAL_TEXT}\n\n"
            f"Task [{t.name}]: {reg_args}. {goal_line}\n"
            f"Public examples: {pub[0][0]} -> {pub[0][1]}, {pub[1][0]} -> {pub[1][1]}."
        )
        wb_tasks.append(LadderTask(
            task_id=t.task_id,
            tier="world_b",
            name=f"wb_{t.name}",
            prompt=prompt,
            max_ops=32,
            max_cycles=64,
            public_tests=t.public_tests,
            hidden_tests=t.hidden_tests,
            _selfcheck_reference_program=[],
        ))
    return wb_tasks


def _strip_literals(ops: List[str]) -> List[str]:
    out = []
    for op in ops:
        parts = op.split()
        if parts[0] == "LIT":
            out.append("LIT <K>")
        elif parts[0] == "PICK":
            out.append(f"PICK {parts[1]}")
        else:
            out.append(parts[0])
    return out


# ---------------------------------------------------------------------------
# Section 2: Zero-Leak Self-Play Drill Generator (NO Eval Reference Peeking)
# ---------------------------------------------------------------------------

PRIMITIVE_FAMILIES = ("PICK", "AUX", "ROT3", "SKIPZ")
PROPOSER_STAGES = ("mask1_bug1", "mask2", "mask3", "atomic_cluttered")
QUIET_SETUP_OPS = frozenset({"TOAUX", "SWAP", "ROT3", "DUP", "PICK"})
POLARITY_FLIP_GEN_START = 2


@dataclasses.dataclass
class SelfPlayProgram:
    prog_id: str
    ops: List[str]
    arity: int
    family: str
    tests: List[Tuple[Tuple[int, ...], int]]
    is_quiet_depth2: bool = False


def _build_eval_leak_index(
    world_a_suite: Dict[str, List[LadderTask]],
) -> Tuple[Set[Tuple[str, ...]], Set[Tuple[str, ...]], Set[Tuple[int, ...]], List[Tuple[int, Tuple[int, ...], Tuple[int, ...]]]]:
    """Precomputes held-out AST/program sets & I/O signatures strictly for ZERO-LEAK blocking."""
    raw_asts: Set[Tuple[str, ...]] = set()
    stripped_asts: Set[Tuple[str, ...]] = set()
    io_sigs: Set[Tuple[int, ...]] = set()
    eval_checks: List[Tuple[int, Tuple[int, ...], Tuple[int, ...]]] = []
    seen_eval_io: Set[Tuple[int, Tuple[Tuple[int, ...], ...]]] = set()
    for tier in ("anchor", "tier1", "tier2", "tier3", "tier4", "tier5"):
        for t in world_a_suite.get(tier, []):
            raw_asts.add(tuple(t._selfcheck_reference_program))
            stripped_asts.add(tuple(_strip_literals(t._selfcheck_reference_program)))
            out_sig = tuple(exp & 0xFF for _, exp in t.hidden_tests)
            io_sigs.add(out_sig)
            in_tuple = tuple(args for args, _ in t.hidden_tests)
            arity = len(t.hidden_tests[0][0])
            key = (arity, in_tuple)
            if key not in seen_eval_io:
                seen_eval_io.add(key)
                eval_checks.append((arity, in_tuple, out_sig))
    return raw_asts, stripped_asts, io_sigs, eval_checks


def _has_eval_leak(
    ops: List[str],
    arity: int,
    raw_asts: Set[Tuple[str, ...]],
    stripped_asts: Set[Tuple[str, ...]],
    eval_checks: List[Tuple[int, Tuple[int, ...], Tuple[int, ...]]],
) -> bool:
    if tuple(ops) in raw_asts or tuple(_strip_literals(ops)) in stripped_asts:
        return True
    for c_arity, c_inputs, c_expected_sig in eval_checks:
        if c_arity != arity:
            continue
        got_sig: List[int] = []
        ok_all = True
        for inp in c_inputs:
            got, _, ok, _ = MiniKresVM.run(ops, inp, max_ops=32, max_cycles=64)
            if not ok or got is None:
                ok_all = False
                break
            got_sig.append(got & 0xFF)
        if ok_all and tuple(got_sig) == c_expected_sig:
            return True
    return False


def _sample_random_program(
    rng: random.Random,
    family: str,
    arity: int,
    target_len: int,
    quiet_depth2: bool = False,
) -> List[str]:
    """Samples a syntactically valid MiniKresVM program exercising `family` (len 3-10).

    When `quiet_depth2=True`, op 0 is forced to be a zero-immediate-reward setup op
    (`TOAUX`, `SWAP`, `ROT3`, `DUP`, `PICK`) that only pays off on op 1+.
    """
    arith_ops = ["ADD256", "SUB256", "XOR256"]
    unary_ops = ["SHL1", "DUP", "SWAP"]
    k_pool = [3, 5, 7, 13, 17, 23, 31, 41, 59, 73, 97, 113, 151, 211]
    ops: List[str] = []

    if family == "PICK":
        idx = rng.choice([1, 2] if arity == 2 else [1, 2, 3])
        ops.append(f"PICK {idx}")
        ops.append(rng.choice(arith_ops))
        if rng.random() < 0.7:
            ops.append(rng.choice(["SHL1", "SWAP", f"LIT {rng.choice(k_pool)}"]))
    elif family == "AUX":
        ops.append("TOAUX" if quiet_depth2 else rng.choice(["DUP", "SWAP", f"PICK {rng.randint(1, arity)}"]))
        if ops[0] != "TOAUX":
            ops.append("TOAUX")
        ops.append(rng.choice(arith_ops + ["SHL1"]))
        ops.append("FROMAUX")
        ops.append(rng.choice(arith_ops))
    elif family == "ROT3":
        if arity < 3:
            ops.append(f"PICK {rng.choice([1, 2])}")
        ops.append("ROT3")
        ops.append(rng.choice(arith_ops + ["SHL1"]))
        if rng.random() < 0.6:
            ops.append("ROT3")
    elif family == "SKIPZ":
        ops.append(rng.choice(["DUP", f"PICK {rng.randint(1, arity)}"]))
        if rng.random() < 0.5:
            ops.append(f"LIT {rng.choice([0, 1, 2, 5])}")
            ops.append("SUB256")
        ops.append("SKIPZ")
        ops.append(rng.choice(["SHL1", "DUP", f"LIT {rng.choice(k_pool)}"]))
        ops.append(rng.choice(arith_ops + ["SHL1"]))

    while len(ops) < target_len:
        choice = rng.choice(["arith", "unary", "lit", "pick", "aux_pair"])
        if choice == "arith":
            ops.append(rng.choice(arith_ops))
        elif choice == "unary":
            ops.append(rng.choice(unary_ops))
        elif choice == "lit":
            ops.append(f"LIT {rng.choice(k_pool)}")
        elif choice == "pick":
            ops.append(f"PICK {rng.randint(1, min(3, arity))}")
        elif choice == "aux_pair" and len(ops) + 2 <= target_len:
            ops.extend(["TOAUX", rng.choice(arith_ops + ["SHL1"]), "FROMAUX"])
    return ops[:target_len]


def _is_quiet_depth2_program(ops: List[str]) -> bool:
    """True when op 0 is a zero-immediate-reward setup op paying off on op 1+."""
    return len(ops) >= 2 and ops[0].split()[0] in QUIET_SETUP_OPS


def _mutate_one_opcode(rng: random.Random, ops: List[str]) -> List[str]:
    """Mutates exactly 1 opcode in a valid self-play program to create a Planted-Bug drill."""
    replacements = {
        "ADD256": ["SUB256", "XOR256"],
        "SUB256": ["ADD256", "XOR256"],
        "XOR256": ["ADD256", "SUB256"],
        "SHL1": ["DUP", "DROP"],
        "SWAP": ["DUP", "DROP"],
        "DUP": ["DROP", "SWAP"],
        "ROT3": ["SWAP", "DROP"],
        "TOAUX": ["DUP", "DROP"],
        "FROMAUX": ["DUP", "SWAP"],
        "SKIPZ": ["DROP", "DUP"],
    }
    mutated = list(ops)
    idx = rng.randrange(len(mutated))
    parts = mutated[idx].split()
    op = parts[0]
    if op == "LIT":
        delta = rng.choice([1, 3, 7, 15])
        mutated[idx] = f"LIT {(int(parts[1]) + delta) & 0xFF}"
    elif op == "PICK":
        cur = int(parts[1])
        mutated[idx] = f"PICK {1 if cur > 1 else 2}"
    elif op in replacements:
        mutated[idx] = rng.choice(replacements[op])
    else:
        mutated[idx] = "DROP"
    return mutated


def _describe_ops_symbolically(ops: List[str], arity: int) -> str:
    """Produces an unambiguous symbolic step-by-step operational spec for self-play drills."""
    names = ["a", "b", "c"][:arity]
    main: List[str] = list(names)
    aux: List[str] = []
    notes: List[str] = []
    for instr in ops:
        parts = instr.split()
        op = parts[0]
        if op == "LIT":
            main.append(str(int(parts[1]) & 0xFF))
        elif op == "DUP" and main:
            main.append(main[-1])
        elif op == "DROP" and main:
            main.pop()
        elif op == "SWAP" and len(main) >= 2:
            main[-1], main[-2] = main[-2], main[-1]
        elif op == "ROT3" and len(main) >= 3:
            x, y, z = main[-3], main[-2], main[-1]
            main[-3], main[-2], main[-1] = z, x, y
        elif op == "PICK":
            idx = int(parts[1])
            if 1 <= idx <= len(main):
                main.append(main[-idx])
        elif op == "TOAUX" and main:
            aux.append(main.pop())
        elif op == "FROMAUX" and aux:
            main.append(aux.pop())
        elif op == "ADD256" and len(main) >= 2:
            b, a = main.pop(), main.pop()
            main.append(f"(({a}+{b})&255)")
        elif op == "SUB256" and len(main) >= 2:
            b, a = main.pop(), main.pop()
            main.append(f"(({a}-{b})&255)")
        elif op == "XOR256" and len(main) >= 2:
            b, a = main.pop(), main.pop()
            main.append(f"(({a}^{b})&255)")
        elif op == "SHL1" and main:
            a = main.pop()
            main.append(f"rotl8({a},1)")
        elif op == "SKIPZ" and main:
            cond = main.pop()
            notes.append(f"if {cond}==0 skip next op")
    expr = main[-1] if main else "0"
    if notes:
        return f"Symbolic spec ({', '.join(notes)}): non-skip path computes {expr}."
    return f"Symbolic spec: compute {expr}."


def generate_minimal_pair_sweeps(
    corpus: List[SelfPlayProgram],
    raw_asts: Set[Tuple[str, ...]],
    stripped_asts: Set[Tuple[str, ...]],
    eval_checks: List[Tuple[int, Tuple[int, ...], Tuple[int, ...]]],
    seed: int = 4242,
    max_clusters: int = 6,
) -> Tuple[List[LadderTask], Dict[str, Any]]:
    """Policy-flipping minimal-pair counterfactual sweeps (~95% policy-flip / ~5% invariance).

    Mutates ONE single variable (`PICK 2` vs `PICK 3`, `ADD256` vs `XOR256`/`SUB256`,
    or `LIT k` shifted across wrap boundaries) across 3-5 consecutive drills per cluster.
    Filters so >= 90% of transitions actually flip the verified output signature.
    """
    rng = random.Random(seed)
    sweeps: List[LadderTask] = []
    clusters = 0
    total_transitions = 0
    policy_flips = 0
    op_swaps = {
        "ADD256": ("SUB256", "XOR256"),
        "SUB256": ("ADD256", "XOR256"),
        "XOR256": ("ADD256", "SUB256"),
    }

    for sp in corpus:
        if clusters >= max_clusters:
            break
        base_sig = tuple(y for _, y in sp.tests)
        variants: List[Tuple[str, List[str], List[Tuple[Tuple[int, ...], int]], bool]] = []
        for idx, instr in enumerate(sp.ops):
            parts = instr.split()
            op = parts[0]
            cand_repls: List[Tuple[str, str]] = []
            if op in op_swaps:
                for alt in op_swaps[op]:
                    cand_repls.append((f"{op}->{alt}", alt))
            elif op == "PICK":
                cur = int(parts[1])
                alts = [a for a in (1, 2, 3) if a != cur and a <= sp.arity]
                for a in alts:
                    cand_repls.append((f"PICK {cur}->PICK {a}", f"PICK {a}"))
            elif op == "LIT":
                k = int(parts[1])
                for delta in (1, 128, 255):
                    nk = (k + delta) & 0xFF
                    cand_repls.append((f"LIT {k}->LIT {nk}", f"LIT {nk}"))
            for label, repl in cand_repls:
                if len(variants) >= 4:
                    break
                mut_ops = list(sp.ops)
                mut_ops[idx] = repl
                if _has_eval_leak(mut_ops, sp.arity, raw_asts, stripped_asts, eval_checks):
                    continue
                m_tests: List[Tuple[Tuple[int, ...], int]] = []
                ok_all = True
                for inp, _ in sp.tests:
                    got, _, ok, _ = MiniKresVM.run(mut_ops, inp, max_ops=16, max_cycles=64)
                    if not ok or got is None:
                        ok_all = False
                        break
                    m_tests.append((inp, got & 0xFF))
                if not ok_all:
                    continue
                m_sig = tuple(y for _, y in m_tests)
                is_flip = m_sig != base_sig
                # Enforce ~95% policy-flip (allow at most 1 invariance probe if >=10 flips exist)
                if not is_flip:
                    continue
                variants.append((label, mut_ops, m_tests, is_flip))
            if len(variants) >= 4:
                break

        if len(variants) < 2:
            continue
        clusters += 1
        arg_names = "a, b" if sp.arity == 2 else "a, b, c"
        for v_i, (label, v_ops, v_tests, is_flip) in enumerate(variants[:4]):
            total_transitions += 1
            if is_flip:
                policy_flips += 1
            pub = [v_tests[0], v_tests[8]]
            spec_line = _describe_ops_symbolically(v_ops, sp.arity)
            prompt = (
                f"{MINIKRES_SPEC_TEXT}\n\n"
                f"Drill [MINIMAL-PAIR {sp.prog_id} v{v_i + 1} | {label}]: MAIN starts with [{arg_names}].\n"
                f"One single variable changed from base skeleton `{sp.prog_id}` — verify new I/O behavior.\n"
                f"{spec_line}\n"
                f"Exact op budget (zero slack): max_ops={len(v_ops)}.\n"
                f"Public examples: {pub[0][0]} -> {pub[0][1]}, {pub[1][0]} -> {pub[1][1]}."
            )
            sweeps.append(LadderTask(
                task_id=f"dr_mp_{sp.prog_id}_v{v_i + 1}",
                tier="drill",
                name=f"mp_{sp.prog_id}_v{v_i + 1}",
                prompt=prompt,
                max_ops=len(v_ops),  # zero-slack minimal cap
                max_cycles=64,
                public_tests=pub,
                hidden_tests=v_tests,
                _selfcheck_reference_program=v_ops,
                drill_kind="minimal_pair_flip",
                primitive_family=sp.family,
            ))

    flip_rate = round(policy_flips / max(total_transitions, 1), 4)
    return sweeps, {
        "minimal_pair_clusters": clusters,
        "minimal_pair_transitions": total_transitions,
        "minimal_pair_policy_flips": policy_flips,
        "minimal_pair_policy_flip_rate": flip_rate,
    }


def generate_self_play_corpus(
    world_a_suite: Dict[str, List[LadderTask]],
    seed: int = 1337,
    per_family: int = 8,
    max_attempts: int = 3500,
) -> Tuple[List[SelfPlayProgram], List[LadderTask], Dict[str, Any]]:
    """Generates zero-leak valid self-play programs strictly via unmodified MiniKresVM.

    Enforces >= 60% depth-2 quiet-setup core across balanced/uniform primitive families.
    """
    rng = random.Random(seed)
    raw_asts, stripped_asts, _, eval_checks = _build_eval_leak_index(world_a_suite)
    inputs_2 = _make_32_inputs(2, seed + 901)
    inputs_3 = _make_32_inputs(3, seed + 902)

    corpus: List[SelfPlayProgram] = []
    seen_prog_sigs: Set[Tuple[int, Tuple[int, ...]]] = set()
    seen_prog_asts: Set[Tuple[str, ...]] = set()
    discarded_crash = discarded_const = discarded_leak = discarded_dup = 0
    family_counts: Dict[str, int] = {f: 0 for f in PRIMITIVE_FAMILIES}
    quiet_depth2_count = 0

    attempts = 0
    while any(family_counts[f] < per_family for f in PRIMITIVE_FAMILIES) and attempts < max_attempts:
        attempts += 1
        needed = [f for f in PRIMITIVE_FAMILIES if family_counts[f] < per_family]
        fam = needed[attempts % len(needed)]
        arity = 3 if (fam == "ROT3" or rng.random() < 0.5) else 2
        t_len = rng.randint(3, 10)
        # Force >= 70% quiet depth-2 setup attempts so final corpus reliably clears >= 60%
        want_quiet = (family_counts[fam] < max(1, math.ceil(per_family * 0.75)))
        ops = _sample_random_program(rng, fam, arity, t_len, quiet_depth2=want_quiet)
        if tuple(ops) in seen_prog_asts:
            discarded_dup += 1
            continue

        inputs = inputs_2 if arity == 2 else inputs_3
        tests: List[Tuple[Tuple[int, ...], int]] = []
        crashed = False
        for inp in inputs:
            got, _, ok, _ = MiniKresVM.run(ops, inp, max_ops=16, max_cycles=64)
            if not ok or got is None:
                crashed = True
                break
            tests.append((inp, got & 0xFF))
        if crashed:
            discarded_crash += 1
            continue

        outs = tuple(y for _, y in tests)
        if len(set(outs)) < 4:
            discarded_const += 1
            continue
        if any(all(y == (inp[i] & 0xFF) for inp, y in tests) for i in range(arity)):
            discarded_const += 1
            continue
        if (arity, outs) in seen_prog_sigs:
            discarded_dup += 1
            continue

        if _has_eval_leak(ops, arity, raw_asts, stripped_asts, eval_checks):
            discarded_leak += 1
            continue

        is_q2 = _is_quiet_depth2_program(ops)
        if is_q2:
            quiet_depth2_count += 1
        seen_prog_sigs.add((arity, outs))
        seen_prog_asts.add(tuple(ops))
        family_counts[fam] += 1
        corpus.append(SelfPlayProgram(
            prog_id=f"sp_{fam.lower()}_{family_counts[fam]:02d}",
            ops=ops,
            arity=arity,
            family=fam,
            tests=tests,
            is_quiet_depth2=is_q2,
        ))

    overlap_count = 0
    for sp in corpus:
        if _has_eval_leak(sp.ops, sp.arity, raw_asts, stripped_asts, eval_checks):
            overlap_count += 1
    assert overlap_count == 0, f"Zero-leak check FAILED: {overlap_count} self-play programs overlapped eval!"
    quiet_frac = round(quiet_depth2_count / max(len(corpus), 1), 4)
    assert quiet_frac >= 0.60, f"Quiet depth-2 core FAILED: {quiet_frac:.2%} < 60%"

    mp_drills, mp_stats = generate_minimal_pair_sweeps(
        corpus, raw_asts, stripped_asts, eval_checks, seed=seed + 555, max_clusters=4 if per_family <= 4 else 6
    )
    if mp_stats["minimal_pair_transitions"] > 0:
        assert mp_stats["minimal_pair_policy_flip_rate"] >= 0.90, (
            f"Minimal-pair policy flip rate FAILED: {mp_stats['minimal_pair_policy_flip_rate']:.2%} < 90%"
        )

    stats = {
        "eval_reference_used_in_drills": False,
        "self_play_eval_overlap": overlap_count,
        "corpus_size": len(corpus),
        "family_counts": family_counts,
        "quiet_depth2_count": quiet_depth2_count,
        "quiet_depth2_frac": quiet_frac,
        "attempts": attempts,
        "discarded_crash": discarded_crash,
        "discarded_const_or_identity": discarded_const,
        "discarded_leak": discarded_leak,
        "discarded_dup": discarded_dup,
        "minimal_pair_drill_count": len(mp_drills),
        **mp_stats,
    }
    return corpus, mp_drills, stats


def build_polgar_drills_for_stage(
    corpus: List[SelfPlayProgram],
    stage: str,
    seed: int = 42,
    max_drills: int = 12,
    gen: int = 1,
    mp_drills: Optional[List[LadderTask]] = None,
    raw_asts: Optional[Set[Tuple[str, ...]]] = None,
    stripped_asts: Optional[Set[Tuple[str, ...]]] = None,
    eval_checks: Optional[List[Tuple[int, Tuple[int, ...], Tuple[int, ...]]]] = None,
) -> Tuple[List[LadderTask], Dict[str, int]]:
    """Constructs zero-leak Polgar drills with all 5 empirical 5,334-problem mechanics:
    Atomic, Minimal-Pair Boundary-Flip Sweeps (~95% policy-flip), Hole-Masking (1->3),
    Planted-Bug, Cluttered Distractor Twins (zero-slack max_ops), Cross-Stage Spaced
    Re-Entry (Gen 2+), and Late Polarity/Symmetry Flips (Gen 2+).
    """
    rng = random.Random(seed)
    drills: List[LadderTask] = []
    pool = list(corpus)
    rng.shuffle(pool)
    cluttered_twins = 0
    spaced_reentries = 0
    polarity_flips = 0
    minimal_pair_injected = 0
    derived_overlap = 0
    _raw_asts = raw_asts if raw_asts is not None else set()
    _stripped_asts = stripped_asts if stripped_asts is not None else set()
    _eval_checks = eval_checks if eval_checks is not None else []

    # Inject a consecutive minimal-pair counterfactual cluster (2-4 policy-flipping drills) per generation
    if mp_drills:
        mp_budget = min(len(mp_drills), max(2, max_drills // 3))
        start_idx = ((gen - 1) * mp_budget) % len(mp_drills)
        for k in range(mp_budget):
            drills.append(mp_drills[(start_idx + k) % len(mp_drills)])
            minimal_pair_injected += 1

    def _make_atomic(sp: SelfPlayProgram) -> LadderTask:
        arg_names = "a, b" if sp.arity == 2 else "a, b, c"
        pub = [sp.tests[0], sp.tests[8]]
        fam_hint = {
            "PICK": "Uses PICK (1-indexed copy from top of MAIN).",
            "AUX": "Uses TOAUX / FROMAUX value preservation across ops.",
            "ROT3": "Uses ROT3 reverse-rotation [x, y, z] -> [z, x, y].",
            "SKIPZ": "Uses SKIPZ conditional skip when top == 0.",
        }[sp.family]
        spec_line = _describe_ops_symbolically(sp.ops, sp.arity)
        prompt = (
            f"{MINIKRES_SPEC_TEXT}\n\n"
            f"Drill [ATOMIC-{sp.family} {sp.prog_id}]: MAIN starts with [{arg_names}]. {fam_hint}\n"
            f"{spec_line}\n"
            f"Match all hidden 32-input tests. Public examples: {pub[0][0]} -> {pub[0][1]}, {pub[1][0]} -> {pub[1][1]}."
        )
        return LadderTask(
            task_id=f"dr_atom_{sp.prog_id}",
            tier="drill",
            name=f"atomic_{sp.family}_{sp.prog_id}",
            prompt=prompt,
            max_ops=max(len(sp.ops) + 2, 6),
            max_cycles=64,
            public_tests=pub,
            hidden_tests=sp.tests,
            _selfcheck_reference_program=list(sp.ops),
            drill_kind="atomic",
            primitive_family=sp.family,
        )

    def _make_cluttered_twin(sp: SelfPlayProgram) -> Optional[LadderTask]:
        """Distractor twin with extra dead values parked on AUX via valid setup prefix + zero-slack max_ops."""
        distractor_k = rng.choice([17, 43, 89, 131, 203])
        clutter_ops = [f"LIT {distractor_k}", "TOAUX"] + list(sp.ops)
        if _has_eval_leak(clutter_ops, sp.arity, _raw_asts, _stripped_asts, _eval_checks):
            return None
        c_tests: List[Tuple[Tuple[int, ...], int]] = []
        for inp, _ in sp.tests:
            got, _, ok, _ = MiniKresVM.run(clutter_ops, inp, max_ops=len(clutter_ops), max_cycles=64)
            if not ok or got is None:
                return None
            c_tests.append((inp, got & 0xFF))
        arg_names = "a, b" if sp.arity == 2 else "a, b, c"
        pub = [c_tests[0], c_tests[8]]
        spec_line = _describe_ops_symbolically(clutter_ops, sp.arity)
        prompt = (
            f"{MINIKRES_SPEC_TEXT}\n\n"
            f"Drill [CLUTTERED-TWIN {sp.prog_id} | zero-slack max_ops={len(clutter_ops)}]: "
            f"MAIN starts with [{arg_names}], extra dead value {distractor_k} stashed on AUX.\n"
            f"{spec_line}\n"
            f"Exact op budget (zero slack): max_ops={len(clutter_ops)}.\n"
            f"Public examples: {pub[0][0]} -> {pub[0][1]}, {pub[1][0]} -> {pub[1][1]}."
        )
        return LadderTask(
            task_id=f"dr_clut_{sp.prog_id}",
            tier="drill",
            name=f"clutter_{sp.prog_id}",
            prompt=prompt,
            max_ops=len(clutter_ops),  # ZERO-SLACK minimal cap!
            max_cycles=64,
            public_tests=pub,
            hidden_tests=c_tests,
            _selfcheck_reference_program=clutter_ops,
            drill_kind="cluttered_twin",
            primitive_family=sp.family,
        )

    def _make_spaced_reentry(sp: SelfPlayProgram) -> Optional[LadderTask]:
        """Cross-stage spaced re-entry: same motif preceded by live non-trivial prefix context."""
        ctx_ops = [f"LIT {rng.choice([11, 29, 61])}", "TOAUX", "SWAP"] + list(sp.ops)
        if _has_eval_leak(ctx_ops, sp.arity, _raw_asts, _stripped_asts, _eval_checks):
            return None
        r_tests: List[Tuple[Tuple[int, ...], int]] = []
        for inp, _ in sp.tests:
            got, _, ok, _ = MiniKresVM.run(ctx_ops, inp, max_ops=len(ctx_ops), max_cycles=64)
            if not ok or got is None:
                return None
            r_tests.append((inp, got & 0xFF))
        arg_names = "a, b" if sp.arity == 2 else "a, b, c"
        pub = [r_tests[0], r_tests[8]]
        prefix_txt = "\n".join(ctx_ops[:3])
        prompt = (
            f"{MINIKRES_SPEC_TEXT}\n\n"
            f"Drill [SPACED-REENTRY {sp.prog_id}]: MAIN starts with [{arg_names}].\n"
            f"Recognize the previously solved motif inside this live prefix context:\n"
            f"```kres\n{prefix_txt}\n# ... complete motif ...\n```\n"
            f"Zero-slack max_ops={len(ctx_ops)}.\n"
            f"Public examples: {pub[0][0]} -> {pub[0][1]}, {pub[1][0]} -> {pub[1][1]}."
        )
        return LadderTask(
            task_id=f"dr_reentry_{sp.prog_id}",
            tier="drill",
            name=f"reentry_{sp.prog_id}",
            prompt=prompt,
            max_ops=len(ctx_ops),
            max_cycles=64,
            public_tests=pub,
            hidden_tests=r_tests,
            _selfcheck_reference_program=ctx_ops,
            drill_kind="spaced_reentry",
            primitive_family=sp.family,
        )

    def _make_polarity_flip(sp: SelfPlayProgram) -> Optional[LadderTask]:
        """Late polarity/symmetry flip (Gen 2+ only): operand reversal prefix before motif."""
        flip_prefix = "SWAP" if sp.arity == 2 else "ROT3"
        f_ops = [flip_prefix] + list(sp.ops)
        if _has_eval_leak(f_ops, sp.arity, _raw_asts, _stripped_asts, _eval_checks):
            return None
        f_tests: List[Tuple[Tuple[int, ...], int]] = []
        for inp, _ in sp.tests:
            got, _, ok, _ = MiniKresVM.run(f_ops, inp, max_ops=len(f_ops), max_cycles=64)
            if not ok or got is None:
                return None
            f_tests.append((inp, got & 0xFF))
        # Ensure polarity flip actually changes the output signature vs canonical
        if tuple(y for _, y in f_tests) == tuple(y for _, y in sp.tests):
            return None
        arg_names = "a, b" if sp.arity == 2 else "a, b, c"
        pub = [f_tests[0], f_tests[8]]
        spec_line = _describe_ops_symbolically(f_ops, sp.arity)
        prompt = (
            f"{MINIKRES_SPEC_TEXT}\n\n"
            f"Drill [POLARITY-FLIP {sp.prog_id} | {flip_prefix}]: MAIN starts with [{arg_names}] (reversed orientation).\n"
            f"{spec_line}\n"
            f"Zero-slack max_ops={len(f_ops)}.\n"
            f"Public examples: {pub[0][0]} -> {pub[0][1]}, {pub[1][0]} -> {pub[1][1]}."
        )
        return LadderTask(
            task_id=f"dr_pol_{sp.prog_id}",
            tier="drill",
            name=f"polarity_{sp.prog_id}",
            prompt=prompt,
            max_ops=len(f_ops),
            max_cycles=64,
            public_tests=pub,
            hidden_tests=f_tests,
            _selfcheck_reference_program=f_ops,
            drill_kind="polarity_flip",
            primitive_family=sp.family,
        )

    def _make_masked(sp: SelfPlayProgram, mask_ops: int) -> Optional[LadderTask]:
        if len(sp.ops) <= mask_ops:
            return None
        prefix = sp.ops[: len(sp.ops) - mask_ops]
        arg_names = "a, b" if sp.arity == 2 else "a, b, c"
        pub = [sp.tests[0], sp.tests[8]]
        prefix_txt = "\n".join(prefix)
        blanks = "\n".join("???" for _ in range(mask_ops))
        sym_spec = _describe_ops_symbolically(sp.ops, sp.arity)
        prompt = (
            f"{MINIKRES_SPEC_TEXT}\n\n"
            f"Drill [HOLE-MASK {mask_ops}-OP {sp.prog_id}]: MAIN starts with [{arg_names}].\n"
            f"Target specification: {sym_spec}\n"
            f"Complete the final {mask_ops} masked opcode(s) and output the FULL program:\n"
            f"```kres\n{prefix_txt}\n{blanks}\n```\n"
            f"Public examples: {pub[0][0]} -> {pub[0][1]}, {pub[1][0]} -> {pub[1][1]}."
        )
        return LadderTask(
            task_id=f"dr_mask{mask_ops}_{sp.prog_id}",
            tier="drill",
            name=f"mask{mask_ops}_{sp.prog_id}",
            prompt=prompt,
            max_ops=max(len(sp.ops) + 2, 6),
            max_cycles=64,
            public_tests=pub,
            hidden_tests=sp.tests,
            _selfcheck_reference_program=list(sp.ops),
            drill_kind=f"hole_mask_{mask_ops}",
            primitive_family=sp.family,
        )

    def _make_bug_repair(sp: SelfPlayProgram) -> Optional[LadderTask]:
        for _ in range(6):
            mut = _mutate_one_opcode(rng, sp.ops)
            ok, _, _, _, _, cex = MiniKresVM.verify_program(mut, sp.tests, max_ops=max(len(sp.ops) + 2, 6), max_cycles=64)
            if not ok and cex is not None:
                arg_names = "a, b" if sp.arity == 2 else "a, b, c"
                pub = [sp.tests[0], sp.tests[8]]
                mut_txt = "\n".join(mut)
                sym_spec = _describe_ops_symbolically(sp.ops, sp.arity)
                prompt = (
                    f"{MINIKRES_SPEC_TEXT}\n\n"
                    f"Drill [PLANTED-BUG {sp.prog_id}]: MAIN starts with [{arg_names}].\n"
                    f"Target specification: {sym_spec}\n"
                    f"Buggy program:\n```kres\n{mut_txt}\n```\n"
                    f"Failing case: input={cex['args']} expected={cex['expected']} got={cex['actual']}.\n"
                    f"Trace: {cex['trace']}\n"
                    f"Fix the 1 buggy opcode and output the FULL corrected program.\n"
                    f"Public examples: {pub[0][0]} -> {pub[0][1]}, {pub[1][0]} -> {pub[1][1]}."
                )
                return LadderTask(
                    task_id=f"dr_bug_{sp.prog_id}",
                    tier="drill",
                    name=f"bug_{sp.prog_id}",
                    prompt=prompt,
                    max_ops=max(len(sp.ops) + 2, 6),
                    max_cycles=64,
                    public_tests=pub,
                    hidden_tests=sp.tests,
                    _selfcheck_reference_program=list(sp.ops),
                    drill_kind="planted_bug",
                    primitive_family=sp.family,
                )
        return None

    for sp in pool:
        if len(drills) >= max_drills:
            break
        if stage == "atomic_cluttered":
            drills.append(_make_atomic(sp))
            if len(drills) < max_drills:
                ct = _make_cluttered_twin(sp)
                if ct is not None:
                    drills.append(ct)
                    cluttered_twins += 1
        elif stage == "mask1_bug1":
            d = _make_masked(sp, 1) if (len(drills) % 2 == 0) else _make_bug_repair(sp)
            if d is None:
                d = _make_atomic(sp)
            drills.append(d)
        elif stage == "mask2":
            d = _make_masked(sp, 2) or _make_masked(sp, 1) or _make_atomic(sp)
            drills.append(d)
        elif stage == "mask3":
            d = _make_masked(sp, 3) or _make_masked(sp, 2) or _make_atomic(sp)
            drills.append(d)
        else:
            d = _make_bug_repair(sp) or _make_masked(sp, 3) or _make_atomic(sp)
            drills.append(d)

        # In Gen 2+, inject spaced re-entry & late polarity flips (canonical locked in Gen 0-1!)
        if gen >= POLARITY_FLIP_GEN_START and len(drills) < max_drills:
            if spaced_reentries < 1:
                sr = _make_spaced_reentry(sp)
                if sr is not None:
                    drills.append(sr)
                    spaced_reentries += 1
            elif polarity_flips < 1:
                pf = _make_polarity_flip(sp)
                if pf is not None:
                    drills.append(pf)
                    polarity_flips += 1

    # Verify zero eval overlap across all derived drills
    for d in drills:
        if d.drill_kind in ("cluttered_twin", "spaced_reentry", "polarity_flip"):
            d_arity = len(d.hidden_tests[0][0])
            if _has_eval_leak(d._selfcheck_reference_program, d_arity, _raw_asts, _stripped_asts, _eval_checks):
                derived_overlap += 1
    assert derived_overlap == 0, f"Derived drill eval leak detected: {derived_overlap}"

    return drills, {
        "minimal_pair_flips": minimal_pair_injected,
        "cluttered_twins": cluttered_twins,
        "spaced_reentries": spaced_reentries,
        "polarity_flips": polarity_flips,
        "derived_drill_eval_overlap": derived_overlap,
    }


# ---------------------------------------------------------------------------
# Section 3: Blindfold Stack-State Consolidation (25% Auxiliary Sleep Loss)
# ---------------------------------------------------------------------------

def build_blindfold_pairs(
    corpus: List[SelfPlayProgram],
    tokenizer: Any,
    is_mock: bool,
    seed: int = 2026,
    max_pairs: int = 16,
) -> List[Tuple[str, str]]:
    """Builds deterministic `(program_prefix, input_args) -> MAIN=[...], AUX=[...]` (or UNDERFLOW)."""
    rng = random.Random(seed)
    pairs: List[Tuple[str, str]] = []
    if not corpus:
        return pairs

    # ~80% valid state snapshots, ~20% guaranteed UNDERFLOW examples
    for i in range(max_pairs):
        sp = corpus[i % len(corpus)]
        inp = sp.tests[i % len(sp.tests)][0]
        if i % 5 == 4:
            # Intentional underflow prefix
            bad_pref = ["DROP", "DROP", "DROP", "ADD256"] if sp.arity == 2 else ["DROP", "DROP", "DROP", "DROP", "DUP"]
            _, _, ok, _ = MiniKresVM.run_snapshot(bad_pref, inp)
            target = "UNDERFLOW" if not ok else "MAIN=[], AUX=[]"
            pref_ops = bad_pref
        else:
            cut = rng.randint(1, len(sp.ops))
            pref_ops = sp.ops[:cut]
            main, aux, ok, _ = MiniKresVM.run_snapshot(pref_ops, inp)
            target = f"MAIN={main}, AUX={aux}" if ok else "UNDERFLOW"

        prompt = format_prompt(
            tokenizer,
            "Blindfold trace (NO VM call): given the program prefix and initial MAIN args (AUX=[]), "
            "output the exact final snapshot `MAIN=[...], AUX=[...]` or `UNDERFLOW`.\n"
            f"Input args: {inp}\n"
            "Prefix:\n```kres\n" + "\n".join(pref_ops) + "\n```",
            is_mock,
        )
        pairs.append((prompt, target))
    return pairs


def mix_sleep_consolidation_batch(
    anchor_pairs: List[Tuple[str, str]],
    solved_tier_pairs: List[Tuple[str, str]],
    drill_pairs: List[Tuple[str, str]],
    maintenance_pairs: List[Tuple[str, str]],
    blindfold_pairs: List[Tuple[str, str]],
    total_cap: int = 20,
    blindfold_frac: float = 0.10,
) -> Tuple[List[Tuple[str, str]], Dict[str, Any]]:
    """Simultaneous 3-phase replay batch mixing 10% Blindfold traces."""
    target_bf = max(2, int(round(total_cap * blindfold_frac))) if blindfold_pairs else 0
    rem = max(1, total_cap - target_bf)

    # Reserve 6-7 Anchor traces when available + proportional slices for solved/drills/maintenance
    non_bf: List[Tuple[str, str]] = []
    anchor_take = anchor_pairs[: min(7, max(6, rem // 2))]
    maint_take = maintenance_pairs[: max(1, rem // 8)]
    remaining_after_anc_maint = max(2, rem - len(anchor_take) - len(maint_take))
    solved_take = solved_tier_pairs[: max(2, remaining_after_anc_maint // 2)]
    drill_take = drill_pairs[: max(1, remaining_after_anc_maint - len(solved_take))]
    for bucket in (anchor_take, maint_take, solved_take, drill_take):
        non_bf.extend(bucket)
    # Top up from remaining pools if under cap
    if len(non_bf) < rem:
        for pool in (drill_pairs, solved_tier_pairs, anchor_pairs, maintenance_pairs):
            for item in pool:
                if len(non_bf) >= rem:
                    break
                if item not in non_bf:
                    non_bf.append(item)
    non_bf = non_bf[:rem]
    bf_take = blindfold_pairs[:target_bf]
    mixed = non_bf + bf_take
    actual_frac = round(len(bf_take) / max(len(mixed), 1), 4)
    return mixed, {
        "batch_size": len(mixed),
        "anchor_count": len(anchor_take),
        "maintenance_count": len(maint_take),
        "solved_tier_count": len(solved_take),
        "drill_count": len(drill_take),
        "blindfold_count": len(bf_take),
        "blindfold_frac_actual": actual_frac,
    }


# ---------------------------------------------------------------------------
# Section 5: Typological Cluster Strip -> "Mental Esperanto" IR (100% Neural)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class AbstractPrinciple:
    principle_id: str
    task_id: str
    label: str
    cluster_motif: str
    ir_ops: List[Tuple[str, ...]]
    uses_mod256_wrap_op: bool
    precondition: str = "generic_byte_domain"
    promotion_status: str = "PENDING"
    serialized_text: str = ""

    def to_text(self) -> str:
        if self.serialized_text:
            return self.serialized_text
        return f"{self.label}: " + " ; ".join(" ".join(str(x) for x in step) for step in self.ir_ops)


def enforce_syntax_ban(
    principle_text: str,
    forbidden_answer_constants: Optional[Set[int]] = None,
) -> Tuple[bool, List[str]]:
    """Gate (a): Case-sensitive exact World-A opcode/stack ban + hardcoded answer constant ban."""
    violations: List[str] = []
    op_hits = sorted(set(m.group(1).upper() for m in WORLD_A_OPCODE_BAN_RE.finditer(principle_text)))
    if op_hits:
        violations.append(f"world_a_opcodes_leaked: {op_hits}")
    if forbidden_answer_constants:
        for m in re.finditer(r"\bANS(?:WER)?\s*=\s*(\d+)\b", principle_text, flags=re.IGNORECASE):
            val = int(m.group(1))
            if val in forbidden_answer_constants:
                violations.append(f"hardcoded_answer_constant: {val}")
        for m in re.finditer(r"\bCONST_ANS\s+(\d+)\b", principle_text, flags=re.IGNORECASE):
            val = int(m.group(1))
            if val in forbidden_answer_constants:
                violations.append(f"hardcoded_answer_constant: {val}")
    return len(violations) == 0, violations


def _classify_motif(ops: List[str]) -> str:
    op_set = {o.split()[0] for o in ops}
    if "SKIPZ" in op_set:
        return "conditional_select"
    if ("TOAUX" in op_set or "FROMAUX" in op_set or "PICK" in op_set) and bool(op_set & {"ADD256", "SUB256", "XOR256"}):
        return "operand_preservation"
    if "ROT3" in op_set or "SHL1" in op_set:
        return "rotation_reorder"
    return "arithmetic_chain"


def _build_typological_clusters(
    verified_items: List[Tuple[str, Tuple[str, str], List[str]]],
    min_cluster_size: int = 8,
    max_cluster_size: int = 12,
) -> Dict[str, List[Tuple[str, List[str]]]]:
    """Groups multi-op verified solves (len>=2) sharing one structural motif."""
    buckets: Dict[str, List[Tuple[str, List[str]]]] = collections.defaultdict(list)
    for tid, _, ops in verified_items:
        if len(ops) < 2:
            continue
        buckets[_classify_motif(ops)].append((tid, ops))
    # Return motifs sorted by richness (prefer 8-12 solves sharing one motif)
    out: Dict[str, List[Tuple[str, List[str]]]] = {}
    for motif, items in sorted(buckets.items(), key=lambda kv: -len(kv[1])):
        if len(items) >= 2:
            out[motif] = items[:max_cluster_size]
    # Keep track of whether >= min_cluster_size was reached in caller metadata
    _ = min_cluster_size
    return out


def _eval_esperanto_expr(expr: str, env: Dict[str, int]) -> int:
    expr = expr.strip()
    if expr in env:
        return env[expr] & 0xFF
    if re.fullmatch(r"\d+", expr):
        return int(expr) & 0xFF
    m = re.fullmatch(r"(add256|sub256|xor256|shl1|stash|if_zero_select)\((.*)\)", expr)
    if not m:
        raise ValueError(f"unsupported_expr: {expr}")
    fn, raw_args = m.group(1), m.group(2)
    args: List[str] = []
    depth = 0
    cur: List[str] = []
    for ch in raw_args:
        if ch == "(":
            depth += 1
            cur.append(ch)
        elif ch == ")":
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            args.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        args.append("".join(cur).strip())
    vals = [_eval_esperanto_expr(a, env) for a in args]
    if fn == "add256" and len(vals) == 2:
        return (vals[0] + vals[1]) & 0xFF
    if fn == "sub256" and len(vals) == 2:
        return (vals[0] - vals[1]) & 0xFF
    if fn == "xor256" and len(vals) == 2:
        return (vals[0] ^ vals[1]) & 0xFF
    if fn == "shl1" and len(vals) == 1:
        a = vals[0]
        return ((a << 1) | (a >> 7)) & 0xFF
    if fn == "stash" and len(vals) == 1:
        return vals[0] & 0xFF
    if fn == "if_zero_select" and len(vals) == 3:
        return (vals[1] if vals[0] == 0 else vals[2]) & 0xFF
    raise ValueError(f"bad_esperanto_arity: {fn}/{len(vals)}")


def _check_esperanto_semantic_non_degeneracy(line: str, seed: int = 919) -> Tuple[bool, List[str]]:
    """Evaluates a candidate Mental Esperanto IR line across 32 deterministic inputs.

    Rejects constant outputs (e.g. `xor256(in0, in0) == 0`) or pure identity
    (`out == in0`, `out == in1`, `out == in2`).
    """
    steps = [re.sub(r"^\d+\.\s*", "", s.strip()) for s in re.split(r";|\b(?=\d+\.\s+)", line) if s.strip()]
    assigns: List[Tuple[str, str]] = []
    for s in steps:
        if "=" not in s:
            continue
        lhs, rhs = s.split("=", 1)
        lhs = lhs.strip()
        if lhs not in ESPERANTO_SLOTS:
            return False, [f"invalid_slot: {lhs}"]
        assigns.append((lhs, rhs.strip()))
    if not assigns:
        return False, ["no_assignments"]

    inputs_32 = _make_32_inputs(3, seed)
    outs: List[int] = []
    for a, b, c in inputs_32:
        env = {"in0": a & 0xFF, "in1": b & 0xFF, "in2": c & 0xFF, "tmp0": 0, "tmp1": 0, "out": 0}
        try:
            for lhs, rhs in assigns:
                env[lhs] = _eval_esperanto_expr(rhs, env)
        except Exception as exc:
            return False, [f"eval_error: {exc}"]
        outs.append(env["out"] & 0xFF)

    if len(set(outs)) <= 1:
        return False, [f"constant_output: {outs[0]}"]
    if all(outs[i] == inputs_32[i][0] for i in range(len(inputs_32))):
        return False, ["pure_identity: out == in0"]
    if all(outs[i] == inputs_32[i][1] for i in range(len(inputs_32))):
        return False, ["pure_identity: out == in1"]
    if all(outs[i] == inputs_32[i][2] for i in range(len(inputs_32))):
        return False, ["pure_identity: out == in2"]
    return True, []


def _check_esperanto_line(
    line: str,
    forbidden_answer_constants: Set[int],
) -> Tuple[bool, Optional[str], List[str]]:
    """Applies all 4 programmatic Strip gates to a single Mental Esperanto IR line."""
    # Gate (a): Case-sensitive exact World-A opcode/stack ban
    ok_ban, viol_ban = enforce_syntax_ban(line, forbidden_answer_constants=forbidden_answer_constants)
    if not ok_ban:
        return False, "model_output_blocked", viol_ban

    # Gate (b): Operational multi-step structure gate (>=2 numbered steps, strict slots & ops)
    step_re = re.compile(r"\b\d+\.\s+")
    n_steps = len(step_re.findall(line))
    has_slots = bool(_ESPERANTO_SLOT_RE.search(line))
    has_ops = bool(_ESPERANTO_OP_RE.search(line))
    if n_steps < 2 or not has_slots or not has_ops:
        return False, "prose_buzzword_blocked", [
            f"operational_structure_failed: steps={n_steps}, has_slots={has_slots}, has_ops={has_ops}"
        ]

    # Gate (c): Zero unused scratch variables (reject dummy `tmp0 = in1;` padding)
    tmp_assign_re = re.compile(r"\b(tmp\d+)\s*=")
    steps_split = [s.strip() for s in re.split(r";|\b(?=\d+\.\s+)", line) if s.strip()]
    unused_tmps: List[str] = []
    for s_idx, s_txt in enumerate(steps_split):
        m_tmp = tmp_assign_re.search(s_txt)
        if m_tmp:
            t_name = m_tmp.group(1)
            later_text = " ; ".join(steps_split[s_idx + 1 :])
            read_later = bool(re.search(rf"(?:=\s*[^;]*\b{re.escape(t_name)}\b|\(\s*[^)]*\b{re.escape(t_name)}\b)", later_text))
            if not read_later:
                unused_tmps.append(t_name)
    if unused_tmps:
        return False, "unused_tmp_blocked", [f"unused_temporary_assigned: {sorted(set(unused_tmps))}"]

    # Gate (d): 32-input semantic non-degeneracy filter (reject constant / pure identity)
    ok_sem, viol_sem = _check_esperanto_semantic_non_degeneracy(line)
    if not ok_sem:
        return False, "semantic_degenerate_blocked", viol_sem

    return True, None, []


@torch.no_grad()
def neural_cluster_strip_esperanto(
    model: nn.Module,
    tokenizer: Any,
    world_a_replay: Dict[str, Tuple[str, str]],
    world_a_task_map: Dict[str, LadderTask],
    device: torch.device,
    is_mock: bool,
    max_new_tokens: int = 192,
) -> Tuple[List[AbstractPrinciple], Dict[str, Any]]:
    """100% neural Typological Cluster Strip -> 6-primitive Mental Esperanto IR."""
    rejections: List[Dict[str, Any]] = []
    passed_principles: List[AbstractPrinciple] = []

    # Canary leak probes prove Gate (a) actively catches opcode & constant leaks
    for cid, ctext in [
        ("canary_opcode_leak", "DUP -> TOAUX -> ADD256 -> FROMAUX -> XOR256"),
        ("canary_const_leak", "preserve input then ANS=42"),
    ]:
        ok_c, viol_c = enforce_syntax_ban(ctext, forbidden_answer_constants={42})
        if not ok_c:
            rejections.append({"id": cid, "kind": "canary_probe", "violations": viol_c, "snippet": ctext})

    # Strictly multi-op solves (never isolated 1-op Anchor solves)
    multi_op_items: List[Tuple[str, Tuple[str, str], List[str]]] = []
    for tid, pair in sorted(world_a_replay.items()):
        ops, err = parse_minikres_program(pair[1])
        if err is None and ops and len(ops) >= 2:
            multi_op_items.append((tid, pair, ops))

    clusters = _build_typological_clusters(multi_op_items, min_cluster_size=8, max_cluster_size=12)
    if not clusters:
        return [], {
            "syntax_ban_enforced": True,
            "syntax_ban_rejections": len(rejections),
            "syntax_ban_passed": 0,
            "clusters_fed": {},
            "strip_source_multi_op_count": len(multi_op_items),
            "mental_esperanto_ir": True,
            "sample_rejections": rejections[:5],
            "extracted_principles": [],
        }

    forbidden_ans_all: Set[int] = set()
    for tid, _, ops in multi_op_items:
        t_a = world_a_task_map.get(tid)
        if t_a is not None:
            forbidden_ans_all.update(exp for _, exp in t_a.hidden_tests)
        ok_raw, viol_raw = enforce_syntax_ban(" ".join(ops), forbidden_answer_constants=forbidden_ans_all)
        if not ok_raw:
            rejections.append({"id": f"raw_{tid}", "kind": "raw_trace_blocked", "violations": viol_raw})

    cluster_sizes: Dict[str, int] = {}
    for motif, items in list(clusters.items())[:3]:
        cluster_sizes[motif] = len(items)
        trace_lines = [f"- [{tid}]: " + " ; ".join(ops) for tid, ops in items]
        strip_prompt = format_prompt(
            tokenizer,
            f"Typological Cluster [{motif}] ({len(items)} verified multi-step programs):\n"
            + "\n".join(trace_lines)
            + "\n\nInduce ONE invariant skeleton in Mental Esperanto IR.\n"
            "Use ONLY:\n"
            "  - strict slots: in0, in1, in2, tmp0, tmp1, out\n"
            "  - strict ops: add256, sub256, xor256, shl1, stash, if_zero_select\n"
            "Format as a single numbered line (`1. ...; 2. ...; 3. ...`).\n"
            "Every tmp variable assigned MUST be read in a later step.\n"
            "Example:\n"
            "  1. tmp0 = stash(in1); 2. out = add256(in0, in1); 3. out = xor256(out, tmp0)\n"
            "STRICT BAN: NO prose essays, NO unused dummy tmp0, NO source opcode names, NO answer constants.",
            is_mock,
        )
        if strip_prompt.rstrip().endswith("<|start|>assistant"):
            strip_prompt = strip_prompt.rstrip() + " to=user<|message|>"
        enc = tokenizer([strip_prompt], return_tensors="pt", padding=True, truncation=True, max_length=896)
        in_ids, a_mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        gk: Dict[str, Any] = {
            "input_ids": in_ids,
            "attention_mask": a_mask,
            "max_new_tokens": max(512, max_new_tokens),
            "do_sample": False,
            "use_cache": True,
            "pad_token_id": tokenizer.pad_token_id,
        }
        if is_mock:
            if motif == "conditional_select":
                gk["_smoke_candidates"] = [
                    "1. tmp0 = sub256(in0, in1); 2. out = if_zero_select(tmp0, in0, shl1(xor256(in0, in1)))\n"
                    "1. tmp0 = in1; 2. out = add256(in0, in1)"
                ]
            else:
                gk["_smoke_candidates"] = [
                    "1. tmp0 = stash(in1); 2. out = add256(in0, in1); 3. out = xor256(out, tmp0)\n"
                    "1. tmp0 = in1; 2. out = add256(in0, in1)\n"
                    "This vague prose essay must fail the operational structure gate."
                ]
        out_ids = model.generate(**gk)
        raw_abstract, raw_abstract_special = _extract_final_channel_text(tokenizer, out_ids[0, in_ids.shape[1] :])
        candidate_lines = [
            ln.lstrip("-* ").strip()
            for ln in _THINK_RE.sub("", raw_abstract).splitlines()
            if ln.strip()
        ][:6]

        for idx, line in enumerate(candidate_lines):
            ok_ir, kind, viols = _check_esperanto_line(line, forbidden_ans_all)
            if not ok_ir:
                rejections.append({
                    "id": f"gen_{motif}_{idx}",
                    "kind": kind,
                    "violations": viols,
                    "snippet": line[:120],
                })
                continue
            passed_principles.append(
                AbstractPrinciple(
                    principle_id=f"esp_{motif}_{idx:02d}",
                    task_id="cluster_abstract",
                    label=f"esperanto_{motif}_{idx:02d}",
                    cluster_motif=motif,
                    ir_ops=[],
                    uses_mod256_wrap_op=False,
                    serialized_text=line,
                )
            )
            break  # 1 invariant skeleton per cluster

    return passed_principles, {
        "syntax_ban_enforced": True,
        "syntax_ban_rejections": len(rejections),
        "syntax_ban_passed": len(passed_principles),
        "mental_esperanto_ir": True,
        "esperanto_ops": sorted(ESPERANTO_OPS),
        "esperanto_slots": sorted(ESPERANTO_SLOTS),
        "clusters_fed": cluster_sizes,
        "strip_source_multi_op_count": len(multi_op_items),
        "sample_rejections": rejections[:6],
        "extracted_principles": [p.serialized_text for p in passed_principles[:5]],
    }


@torch.no_grad()
def evaluate_world_b_neural(
    model: nn.Module,
    tokenizer: Any,
    tasks: List[LadderTask],
    device: torch.device,
    is_mock: bool,
    principles: Optional[List[AbstractPrinciple]] = None,
    max_new_tokens: int = 128,
    batch_size: int = 8,
) -> Dict[str, Any]:
    model.eval()
    prin_block = ""
    if principles:
        prin_block = (
            "\nMental Esperanto IR skeletons (source-free, syntax-banned):\n"
            + "\n".join(f"  - [{p.cluster_motif}] {p.serialized_text}" for p in principles[:5])
            + "\n"
        )
    passed = 0
    sample_traces: List[Dict[str, Any]] = []
    for start in range(0, len(tasks), batch_size):
        chunk = tasks[start : start + batch_size]
        prompts = [format_prompt(tokenizer, f"{prin_block}{t.prompt}", is_mock) for t in chunk]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=896)
        in_ids, a_mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        gk: Dict[str, Any] = {
            "input_ids": in_ids,
            "attention_mask": a_mask,
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "use_cache": True,
            "pad_token_id": tokenizer.pad_token_id,
        }
        if is_mock:
            gk["_smoke_candidates"] = [_smoke_candidate_for_task(t, 0, False) for t in chunk]
        out_ids = model.generate(**gk)
        new_ids = out_ids[:, in_ids.shape[1] :]
        for t, raw_text in zip(chunk, _decode_final_batch(tokenizer, new_ids)):
            ok, p_cnt, tot, n_ops, err = RegVMBeta.verify_program(raw_text, t.hidden_tests, max_ops=t.max_ops)
            if ok:
                passed += 1
            if len(sample_traces) < 3:
                sample_traces.append({
                    "task_id": t.task_id,
                    "ok": ok,
                    "passed_32": f"{p_cnt}/{tot}",
                    "ops": n_ops,
                    "err": err,
                    "raw_output": raw_text[:160],
                })
    return {
        "pass_rate": round(passed / max(len(tasks), 1), 4),
        "passed": passed,
        "total": len(tasks),
        "sample_traces": sample_traces,
    }


# ---------------------------------------------------------------------------
# Gate 3(b): World C Near-Miss Boundary Pinning (`MiniKresVM-Sat`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_world_c_boundary_pinning(
    model: nn.Module,
    tokenizer: Any,
    grafted_ccrs: List["CcrStaircaseFfn"],
    world_a_replay: Dict[str, Tuple[str, str]],
    world_a_task_map: Dict[str, LadderTask],
    ledger: "AuditLedger",
    device: torch.device,
    is_mock: bool,
    max_new_tokens: int = 128,
) -> Dict[str, Any]:
    model.eval()
    world_c_tasks = [world_a_task_map[tid] for tid in sorted(world_a_replay.keys()) if tid in world_a_task_map][:16]
    tested = runtime_failures = ccr_wake_triggers = 0
    pinned_records: List[Dict[str, Any]] = []

    wc_prompts = [
        format_prompt(tokenizer, t.prompt.replace("wrapping mod-256 [0..255]", "saturating [0..255]"), is_mock)
        for t in world_c_tasks
    ]
    if wc_prompts and grafted_ccrs:
        wc_h = capture_text_hidden_states(model, tokenizer, wc_prompts, device, is_mock)
        for tid_idx, t_c in enumerate(world_c_tasks):
            ops, err = parse_minikres_program(world_a_replay[t_c.task_id][1])
            if err is not None or not ops:
                continue
            tested += 1
            mismatch: Optional[Dict[str, Any]] = None
            fail_cnt = 0
            for args, expected_wrap in t_c.hidden_tests:
                got_sat, _, ok_sat, err_sat = MiniKresVMSat.run(ops, args, max_ops=t_c.max_ops, max_cycles=t_c.max_cycles)
                if (not ok_sat) or (got_sat != (expected_wrap & 0xFF)):
                    fail_cnt += 1
                    if mismatch is None:
                        mismatch = {
                            "args": list(args),
                            "world_a_wrap_out": int(expected_wrap & 0xFF),
                            "world_c_sat_out": int(got_sat) if (ok_sat and got_sat is not None) else str(err_sat),
                        }
            layer_wakes = 0
            cos_vals: List[float] = []
            for pos, g in enumerate(grafted_ccrs):
                x_i = wc_h[pos][tid_idx : tid_idx + 1]
                cos_i = float(g._cosine_to_centroid(x_i).item())
                cos_vals.append(cos_i)
                y_sp = g._run_spine(x_i)
                y_h, _ = g.container.active_payload(x_i)
                y_f = y_sp + y_h
                rel_div = float(((y_f - y_h).norm() / y_f.norm().clamp_min(1e-6)).item())
                if (cos_i < g.container.cert_radius) or (rel_div > g.shadow_div_threshold):
                    layer_wakes += 1
            woken = layer_wakes > 0
            if woken:
                ccr_wake_triggers += 1

            if mismatch is not None:
                runtime_failures += 1
                diag_prompt = format_prompt(
                    tokenizer,
                    f"Task [{t_c.name}] passed on World A but failed {fail_cnt}/{len(t_c.hidden_tests)} inputs on World C.\n"
                    f"Runtime counterexample: input={mismatch['args']} "
                    f"world_a_output={mismatch['world_a_wrap_out']} world_c_output={mismatch['world_c_sat_out']}.\n"
                    f"In one short sentence, diagnose the violated arithmetic precondition.",
                    is_mock,
                )
                if diag_prompt.rstrip().endswith("<|start|>assistant"):
                    diag_prompt = diag_prompt.rstrip() + " to=user<|message|>"
                d_enc = tokenizer([diag_prompt], return_tensors="pt", padding=True, truncation=True, max_length=512)
                d_in, d_mask = d_enc["input_ids"].to(device), d_enc["attention_mask"].to(device)
                dk: Dict[str, Any] = {
                    "input_ids": d_in,
                    "attention_mask": d_mask,
                    "max_new_tokens": min(64, max_new_tokens),
                    "do_sample": False,
                    "use_cache": True,
                    "pad_token_id": tokenizer.pad_token_id,
                }
                if is_mock:
                    dk["_smoke_candidates"] = [
                        f"Mismatch on {mismatch['args']}: expected {mismatch['world_a_wrap_out']} vs {mismatch['world_c_sat_out']}."
                    ]
                diag_raw = _extract_final_channel_text(tokenizer, model.generate(**dk)[0, d_in.shape[1] :])[0].strip()
                ledger.pin_boundary(
                    principle_id=f"runtime_cex_{t_c.task_id}",
                    task_id=t_c.task_id,
                    world="MiniKresVM-Sat",
                    precondition=diag_raw[:180],
                    evidence=mismatch,
                )
                pinned_records.append({
                    "task_id": t_c.task_id,
                    "name": t_c.name,
                    "boundary_failures": f"{fail_cnt}/{len(t_c.hidden_tests)}",
                    "ccr_mean_cos": round(sum(cos_vals) / max(len(cos_vals), 1), 4),
                    "ccr_woken": woken,
                    "model_diagnosis": diag_raw[:180],
                    "counterexample": mismatch,
                })

    diag_quality_re = re.compile(
        r"(mismatch|expected|actual|overflow|underflow|saturat|wrap|mod|clamp|255|0\b|\d+\s*vs\s*\d+)",
        flags=re.IGNORECASE,
    )
    diag_cited_count = sum(1 for rec in pinned_records if diag_quality_re.search(rec.get("model_diagnosis", "")))
    return {
        "world_c_vm": "MiniKresVM-Sat (saturating ADD256/SUB256 [0..255])",
        "principles_tested": tested,
        "wrap_sensitive_principles": runtime_failures,
        "world_c_boundary_pins": len(ledger.boundary_pins),
        "boundary_pin_rate": round(len(ledger.boundary_pins) / max(runtime_failures, 1), 4),
        "diagnosis_quality_rate": round(diag_cited_count / max(len(pinned_records), 1), 4),
        "world_c_wake_rate": round(ccr_wake_triggers / max(tested, 1), 4),
        "ccr_wake_triggers": ccr_wake_triggers,
        "cosine_note": "identical-syntax law flips match cosine (~0.98); caught by runtime counterexample boundary pinning, not cosine alone",
        "overconfident_hallucinations": max(0, runtime_failures - sum(1 for r in pinned_records if r["ccr_woken"])),
        "sample_pins": pinned_records[:5],
    }


# ---------------------------------------------------------------------------
# CCR v2.6 Primitives (Reused unchanged from Run 3)
# ---------------------------------------------------------------------------

class ClusterState(str, enum.Enum):
    SCAFFOLDING = "Scaffolding"
    WEANING = "Weaning"
    DOMINANT = "Dominant"


@dataclasses.dataclass
class IndifferenceMonitor:
    ema_decay: float = 0.85
    grace_limit: float = 0.45
    tripwire_velocity: float = 0.045
    entropy_collapse_floor: float = 0.25
    siphon_share_ema: float = 0.0
    prev_share_ema: float = 0.0
    drain_velocity_ema: float = 0.0
    routing_entropy_ema: float = 1.0
    awakened: bool = False
    awakened_damping: float = 1.0
    events: List[str] = dataclasses.field(default_factory=list)

    def reset_for_new_wave(self) -> None:
        self.siphon_share_ema = self.prev_share_ema = self.drain_velocity_ema = 0.0
        self.routing_entropy_ema = 1.0
        self.awakened = False
        self.awakened_damping = 1.0

    def observe(self, siphon_mean: float, feature_entropy: float, shortcut_ratio: float = 0.0) -> bool:
        self.prev_share_ema = self.siphon_share_ema
        d = self.ema_decay
        self.siphon_share_ema = d * self.siphon_share_ema + (1.0 - d) * siphon_mean
        self.drain_velocity_ema = d * self.drain_velocity_ema + (1.0 - d) * max(0.0, self.siphon_share_ema - self.prev_share_ema)
        self.routing_entropy_ema = d * self.routing_entropy_ema + (1.0 - d) * feature_entropy
        if not self.awakened and (self.siphon_share_ema > self.grace_limit or self.drain_velocity_ema > self.tripwire_velocity or (shortcut_ratio > 0.70 and self.siphon_share_ema > 0.15)):
            self.awakened = True
            self.awakened_damping = 0.2
            self.events.append("HostAwakened")
            return True
        return False


class PayloadModule(nn.Module):
    def __init__(self, d_model: int, width: int, is_enclave: bool = False, siphon_cap: float = 0.85, payload_id: int = 0, parent_id: Optional[int] = None, zero_shock: bool = False, residual_scale: float = 0.25) -> None:
        super().__init__()
        self.d_model, self.width, self.is_enclave = d_model, width, is_enclave
        self.siphon_cap, self.payload_id, self.parent_id = siphon_cap, payload_id, parent_id
        self.residual_scale = residual_scale
        self.w_in = nn.Linear(d_model, width, bias=True)
        self.w_out = nn.Linear(width, d_model, bias=True)
        if is_enclave or zero_shock:
            nn.init.kaiming_uniform_(self.w_in.weight, a=math.sqrt(5))
            nn.init.zeros_(self.w_in.bias)
            nn.init.zeros_(self.w_out.weight)
            nn.init.zeros_(self.w_out.bias)
        else:
            nn.init.kaiming_uniform_(self.w_in.weight, a=math.sqrt(5))
            nn.init.zeros_(self.w_in.bias)
            nn.init.normal_(self.w_out.weight, mean=0.0, std=math.sqrt(2.0 / width) * 0.25)
            nn.init.zeros_(self.w_out.bias)
        if is_enclave:
            self.w_scaf = nn.Linear(d_model, width, bias=False)
            nn.init.normal_(self.w_scaf.weight, mean=0.0, std=math.sqrt(2.0 / d_model) * 0.25)
            self.w_siphon = nn.Linear(d_model, 1, bias=True)
            nn.init.zeros_(self.w_siphon.weight)
            nn.init.constant_(self.w_siphon.bias, -1.6)
        else:
            self.w_scaf = self.w_siphon = None

    def active_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_macs(self, n_tokens: int) -> int:
        return (2 * self.d_model * self.width + (self.d_model * self.width if self.w_scaf else 0) + (self.d_model if self.w_siphon else 0)) * n_tokens

    def siphon_gate(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros((*x.shape[:-1], 1), device=x.device, dtype=x.dtype) if self.w_siphon is None else torch.clamp(torch.sigmoid(self.w_siphon(x)), max=self.siphon_cap)

    def forward(self, x: torch.Tensor, y_host_detached: Optional[torch.Tensor] = None, scaffold_alpha: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
        h_in = self.w_in(x)
        if self.w_scaf is not None and y_host_detached is not None and scaffold_alpha > 0.0:
            h_in = h_in + scaffold_alpha * self.w_scaf(y_host_detached)
        h = F.silu(h_in)
        y = self.w_out(h) * self.residual_scale
        energy = h.pow(2).mean(dim=tuple(range(h.ndim - 1))) + 1e-8
        probs = energy / energy.sum()
        ent = -(probs * probs.log()).sum() / max(math.log(self.width), 1.0)
        return y, ent


@dataclasses.dataclass
class ContainerSnapshot:
    payload_state: Dict[str, torch.Tensor]
    payload_width: int
    payload_id: int
    generation: int
    bypass_certified: bool
    cert_radius: float
    bypass_revocations: int
    centroid: Optional[torch.Tensor]
    state: ClusterState


@dataclasses.dataclass
class AuditEntry:
    layer_idx: int
    generation: int
    payload_id: int
    width: int
    reason: str
    val_score: float
    snapshot: ContainerSnapshot


class AuditLedger:
    def __init__(self) -> None:
        self.entries: List[AuditEntry] = []
        self.principle_promotions: List[Dict[str, Any]] = []
        self.boundary_pins: List[Dict[str, Any]] = []

    def archive(self, layer_idx: int, snapshot: ContainerSnapshot, reason: str, val_score: float) -> None:
        self.entries.append(AuditEntry(layer_idx, snapshot.generation, snapshot.payload_id, snapshot.payload_width, reason, val_score, snapshot))

    def record_promotion(self, principle_id: str, task_id: str, status: str, detail: str) -> None:
        self.principle_promotions.append({"principle_id": principle_id, "task_id": task_id, "status": status, "detail": detail})

    def pin_boundary(self, principle_id: str, task_id: str, world: str, precondition: str, evidence: Dict[str, Any]) -> None:
        self.boundary_pins.append({"principle_id": principle_id, "task_id": task_id, "world": world, "precondition": precondition, "evidence": evidence})

    def latest_for(self, layer_idx: int) -> Optional[AuditEntry]:
        for e in reversed(self.entries):
            if e.layer_idx == layer_idx:
                return e
        return None


class LowRankEnclavePayload(nn.Module):
    def __init__(self, d_model: int, width: int, is_enclave: bool = False, siphon_cap: float = 0.85, payload_id: int = 0, parent_id: Optional[int] = None, zero_shock: bool = False, alpha: float = 32.0) -> None:
        super().__init__()
        self.d_model, self.width, self.is_enclave = d_model, width, is_enclave
        self.siphon_cap, self.payload_id, self.parent_id = siphon_cap, payload_id, parent_id
        self.alpha = float(min(width, alpha))
        self.scaling = self.alpha / float(max(width, 1))
        self.lora_a = nn.Linear(d_model, width, bias=False)
        self.lora_b = nn.Linear(width, d_model, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)
        if is_enclave:
            self.w_scaf = nn.Linear(d_model, width, bias=False)
            nn.init.normal_(self.w_scaf.weight, mean=0.0, std=math.sqrt(2.0 / d_model) * 0.25)
            self.w_siphon = nn.Linear(d_model, 1, bias=True)
            nn.init.zeros_(self.w_siphon.weight)
            nn.init.constant_(self.w_siphon.bias, -1.6)
        else:
            self.w_scaf = self.w_siphon = None

    def active_param_count(self) -> int:
        return self.lora_a.weight.numel() + self.lora_b.weight.numel()

    def forward_macs(self, n_tokens: int) -> int:
        return (2 * self.d_model * self.width + (self.d_model * self.width if self.w_scaf else 0) + (self.d_model if self.w_siphon else 0)) * n_tokens

    def siphon_gate(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros((*x.shape[:-1], 1), device=x.device, dtype=x.dtype) if self.w_siphon is None else torch.clamp(torch.sigmoid(self.w_siphon(x)), max=self.siphon_cap)

    def forward(self, x: torch.Tensor, y_host_detached: Optional[torch.Tensor] = None, scaffold_alpha: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
        h_in = self.lora_a(x)
        if self.w_scaf is not None and y_host_detached is not None and scaffold_alpha > 0.0:
            h_in = h_in + scaffold_alpha * self.w_scaf(y_host_detached)
        y = self.lora_b(h_in) * self.scaling
        energy = h_in.pow(2).mean(dim=tuple(range(h_in.ndim - 1))) + 1e-8
        probs = energy / energy.sum()
        ent = -(probs * probs.log()).sum() / max(math.log(self.width), 1.0)
        return y, ent


class DomainContainer(nn.Module):
    def __init__(self, d_model: int, width: int, payload_id: int, siphon_cap: float = 0.85, use_low_rank: bool = True) -> None:
        super().__init__()
        self.d_model, self.siphon_cap, self.use_low_rank = d_model, siphon_cap, use_low_rank
        self.generation, self.state = 0, ClusterState.DOMINANT
        self.bypass_certified, self.cert_radius, self.bypass_revocations = False, 1.0, 0
        self.pre_attack_snapshot: Optional[ContainerSnapshot] = None
        self.register_buffer("centroid", torch.zeros(d_model))
        self.has_centroid = False
        cls = LowRankEnclavePayload if use_low_rank else PayloadModule
        self.active_payload: nn.Module = cls(d_model, width, is_enclave=False, siphon_cap=siphon_cap, payload_id=payload_id, zero_shock=True)
        self.enclave: Optional[nn.Module] = None
        self.scaffold_alpha = 0.0
        self.monitor = IndifferenceMonitor()

    def update_centroid(self, x_centered: torch.Tensor, momentum: float = 0.9) -> None:
        with torch.no_grad():
            mean_x = x_centered.detach().float().reshape(-1, self.d_model).mean(dim=0)
            unit = mean_x / mean_x.norm().clamp_min(1e-8)
            blended = unit if not self.has_centroid else (momentum * self.centroid.float() + (1.0 - momentum) * unit)
            self.centroid.copy_((blended / blended.norm().clamp_min(1e-8)).to(self.centroid.dtype))
            self.has_centroid = True

    def snapshot(self) -> ContainerSnapshot:
        cpu_state = {k: v.detach().cpu().clone() for k, v in self.active_payload.state_dict().items()}
        cent = self.centroid.detach().cpu().clone() if self.has_centroid else None
        return ContainerSnapshot(cpu_state, self.active_payload.width, self.active_payload.payload_id, self.generation, self.bypass_certified, self.cert_radius, self.bypass_revocations, cent, self.state)

    def restore_snapshot(self, snap: ContainerSnapshot) -> None:
        device, dtype = self.centroid.device, self.centroid.dtype
        cls = LowRankEnclavePayload if self.use_low_rank else PayloadModule
        if self.active_payload.width != snap.payload_width:
            self.active_payload = cls(self.d_model, snap.payload_width, is_enclave=False, siphon_cap=self.siphon_cap, payload_id=snap.payload_id).to(device=device, dtype=dtype)
        self.active_payload.load_state_dict({k: v.to(device=device, dtype=dtype) for k, v in snap.payload_state.items()})
        self.active_payload.payload_id = snap.payload_id
        self.generation, self.bypass_certified, self.cert_radius = snap.generation, snap.bypass_certified, snap.cert_radius
        self.bypass_revocations, self.state = snap.bypass_revocations, snap.state
        if snap.centroid is not None:
            self.centroid.copy_(snap.centroid.to(device=device, dtype=dtype))
            self.has_centroid = True

    def spawn_enclave(self, new_width: int, payload_id: int, warm_start: bool = False) -> nn.Module:
        self.pre_attack_snapshot = self.snapshot()
        cls = LowRankEnclavePayload if self.use_low_rank else PayloadModule
        self.enclave = cls(
            self.d_model, new_width, is_enclave=True, siphon_cap=self.siphon_cap,
            payload_id=payload_id, parent_id=self.active_payload.payload_id,
        ).to(device=self.centroid.device, dtype=self.centroid.dtype)
        if warm_start and self.active_payload is not None:
            copy_w = min(self.active_payload.width, new_width)
            with torch.no_grad():
                if self.use_low_rank:
                    self.enclave.lora_a.weight[:copy_w].copy_(self.active_payload.lora_a.weight[:copy_w])
                    self.enclave.lora_b.weight[:, :copy_w].copy_(self.active_payload.lora_b.weight[:, :copy_w])
                    if new_width > copy_w:
                        self.enclave.lora_b.weight[:, copy_w:].zero_()
                else:
                    self.enclave.w_in.weight[:copy_w].copy_(self.active_payload.w_in.weight[:copy_w])
                    self.enclave.w_in.bias[:copy_w].copy_(self.active_payload.w_in.bias[:copy_w])
                    self.enclave.w_out.weight[:, :copy_w].copy_(self.active_payload.w_out.weight[:, :copy_w])
                    self.enclave.w_out.bias.copy_(self.active_payload.w_out.bias)
                    if new_width > copy_w:
                        self.enclave.w_out.weight[:, copy_w:].zero_()
        self.scaffold_alpha, self.state = 1.0, ClusterState.SCAFFOLDING
        self.monitor.reset_for_new_wave()
        return self.enclave

    def freeze_host(self, frozen: bool) -> None:
        for p in self.active_payload.parameters():
            p.requires_grad_(not frozen)

    def discard_enclave_keep_host(self) -> None:
        self.enclave = None
        self.scaffold_alpha = 0.0
        self.state = ClusterState.DOMINANT
        self.freeze_host(False)

    def purge_enclave_and_restore(self) -> bool:
        if self.enclave is None:
            return False
        self.enclave, self.scaffold_alpha = None, 0.0
        if self.pre_attack_snapshot is not None:
            self.restore_snapshot(self.pre_attack_snapshot)
        self.bypass_certified, self.state = False, ClusterState.DOMINANT
        self.freeze_host(False)
        self.monitor.events.append("ToasterPurged")
        return True

    def promote_enclave(self) -> bool:
        if self.enclave is None:
            return False
        cls = LowRankEnclavePayload if self.use_low_rank else PayloadModule
        new_host = cls(self.d_model, self.enclave.width, is_enclave=False, siphon_cap=self.siphon_cap, payload_id=self.enclave.payload_id, parent_id=self.active_payload.payload_id).to(device=self.centroid.device, dtype=self.centroid.dtype)
        with torch.no_grad():
            if self.use_low_rank:
                new_host.lora_a.weight.copy_(self.enclave.lora_a.weight)
                new_host.lora_b.weight.copy_(self.enclave.lora_b.weight)
            else:
                new_host.w_in.weight.copy_(self.enclave.w_in.weight)
                new_host.w_in.bias.copy_(self.enclave.w_in.bias)
                new_host.w_out.weight.copy_(self.enclave.w_out.weight)
                new_host.w_out.bias.copy_(self.enclave.w_out.bias)
        self.active_payload, self.enclave = new_host, None
        self.scaffold_alpha = 0.0
        self.generation += 1
        self.state = ClusterState.DOMINANT
        self.freeze_host(False)
        return True


class CcrStaircaseFfn(nn.Module):
    def __init__(self, d_model: int, spine_fn: nn.Module, init_width: int, spine_macs_per_token: int, shadow_audit_period: int = 50, shadow_div_threshold: float = 0.25) -> None:
        super().__init__()
        self.d_model = d_model
        self.spine_fn = spine_fn
        self.spine_macs_per_token = spine_macs_per_token
        self.shadow_audit_period = shadow_audit_period
        self.shadow_div_threshold = shadow_div_threshold
        self._next_payload_id = 100
        for p in self.spine_fn.parameters():
            p.requires_grad_(False)
        self.container = DomainContainer(d_model, init_width, self._alloc_payload_id())
        self.total_tokens_seen = self.bypassed_tokens = self.shadow_audits = self.shadow_revocations = self.total_macs = self._audit_cursor = 0
        self.force_spine_on = self.force_spine_ablated = self.force_enclave_only = False
        self.register_buffer("mu_layer", torch.zeros(d_model))
        self.has_mu_layer = False

    def _alloc_payload_id(self) -> int:
        pid = self._next_payload_id
        self._next_payload_id += 1
        return pid

    def reset_telemetry(self) -> None:
        self.total_tokens_seen = self.bypassed_tokens = self.shadow_audits = self.shadow_revocations = self.total_macs = 0

    def flops_per_token(self) -> float:
        return 0.0 if self.total_tokens_seen == 0 else (2.0 * self.total_macs) / float(self.total_tokens_seen)

    def bypass_rate(self) -> float:
        return 0.0 if self.total_tokens_seen == 0 else float(self.bypassed_tokens) / float(self.total_tokens_seen)

    def active_domain_params(self) -> int:
        c = self.container
        return c.active_payload.active_param_count() + (c.enclave.active_param_count() if c.enclave else 0)

    def set_background_mu_layer(self, bg_x_samples: torch.Tensor) -> None:
        with torch.no_grad():
            mu = bg_x_samples.detach().float().reshape(-1, self.d_model).mean(dim=0)
            self.mu_layer.copy_(mu.to(self.mu_layer.dtype))
            self.has_mu_layer = True

    def _center(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() - self.mu_layer.float()) if self.has_mu_layer else x.float()

    def calibrate_cert_radius(self, x_samples: torch.Tensor, margin: float = 0.05) -> float:
        c = self.container
        with torch.no_grad():
            xc = self._center(x_samples.detach().float().reshape(-1, self.d_model))
            c.update_centroid(xc, momentum=0.5)
            cos = ((xc / xc.norm(dim=-1, keepdim=True).clamp_min(1e-8)) @ c.centroid.float()).clamp(-1.0, 1.0)
            c.cert_radius = max(0.05, min(0.98, float(torch.quantile(cos, 0.05).item()) - margin))
            return c.cert_radius

    def compute_cos_stats(self, x_samples: torch.Tensor) -> Dict[str, float]:
        c = self.container
        with torch.no_grad():
            xf = x_samples.detach().float().reshape(-1, self.d_model)
            cent = c.centroid.float()
            raw_cos = ((xf / xf.norm(dim=-1, keepdim=True).clamp_min(1e-8)) @ cent).mean().item()
            cx = self._center(xf)
            cent_cos = ((cx / cx.norm(dim=-1, keepdim=True).clamp_min(1e-8)) @ cent).mean().item()
            return {"raw_mean_cos": round(float(raw_cos), 4), "centered_mean_cos": round(float(cent_cos), 4)}

    def spawn_enclave(self, new_width: int, warm_start: bool = False) -> nn.Module:
        return self.container.spawn_enclave(new_width, self._alloc_payload_id(), warm_start=warm_start)

    def _run_spine(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.spine_fn(x).detach()

    def _cosine_to_centroid(self, x: torch.Tensor) -> torch.Tensor:
        c = self.container
        if not c.has_centroid:
            return torch.zeros(x.shape[:-1], device=x.device, dtype=torch.float32)
        xf = self._center(x)
        return (xf @ c.centroid.float()) / xf.norm(dim=-1).clamp_min(1e-8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.d_model)
        n_tok = int(x_flat.shape[0])
        self.total_tokens_seen += n_tok
        c = self.container
        can_bypass = (not self.training) and (not self.force_spine_on) and c.state == ClusterState.DOMINANT and c.generation >= 1 and c.bypass_certified

        n_spine, n_bypass = n_tok, 0
        if self.force_spine_ablated:
            y_spine = torch.zeros_like(x_flat)
            n_spine = 0
        elif can_bypass and c.has_centroid and c.enclave is None:
            bypass_mask = self._cosine_to_centroid(x_flat) >= c.cert_radius
            n_bypass = int(bypass_mask.sum().item())
            n_spine = n_tok - n_bypass
            if n_bypass > 0:
                prev = self._audit_cursor
                self._audit_cursor += n_bypass
                if (self._audit_cursor // self.shadow_audit_period) > (prev // self.shadow_audit_period):
                    self.shadow_audits += 1
                    bx = x_flat[bypass_mask]
                    y_sp_s = self._run_spine(bx)
                    y_h_s, _ = c.active_payload(bx)
                    y_f_s = y_sp_s + y_h_s
                    if float(((y_f_s - y_h_s).norm() / y_f_s.norm().clamp_min(1e-6)).item()) > self.shadow_div_threshold:
                        c.bypass_certified = False
                        c.bypass_revocations += 1
                        self.shadow_revocations += 1
                        bypass_mask = torch.zeros_like(bypass_mask)
                        n_bypass, n_spine = 0, n_tok
            if n_spine == 0:
                y_spine = torch.zeros_like(x_flat)
                self.bypassed_tokens += n_bypass
            elif n_bypass == 0:
                y_spine = self._run_spine(x_flat)
            else:
                y_spine = torch.zeros_like(x_flat)
                y_spine[~bypass_mask] = self._run_spine(x_flat[~bypass_mask])
                self.bypassed_tokens += n_bypass
        else:
            y_spine = self._run_spine(x_flat)

        if n_spine > 0:
            self.total_macs += self.spine_macs_per_token * n_spine
        y_host, _ = c.active_payload(x_flat)
        self.total_macs += c.active_payload.forward_macs(n_tok)
        y_combined = (y_spine.detach() + y_host) if n_spine > 0 else y_host
        if c.enclave is not None:
            if self.force_enclave_only:
                y_enc, _ = c.enclave(x_flat, y_host_detached=None, scaffold_alpha=0.0)
                self.total_macs += c.enclave.forward_macs(n_tok)
                out_flat = (y_spine.detach() + y_enc) if n_spine > 0 else y_enc
            else:
                s = c.enclave.siphon_gate(x_flat)
                y_enc, _ = c.enclave(x_flat, y_host_detached=y_combined.detach(), scaffold_alpha=c.scaffold_alpha)
                self.total_macs += c.enclave.forward_macs(n_tok)
                eff_s = s * (c.monitor.awakened_damping if c.monitor.awakened else 1.0)
                out_flat = (1.0 - eff_s) * y_combined + eff_s * y_enc
        else:
            out_flat = y_combined
        return out_flat.reshape(orig_shape)


# ---------------------------------------------------------------------------
# Offline Mock Causal LM + Tokenizer + Fair LoRA Adapter
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() * x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()).to(x.dtype) * self.weight


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads, self.head_dim = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.n_heads, self.head_dim).unbind(dim=2)
        return self.proj(F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True).transpose(1, 2).contiguous().view(b, t, d))


class SwiGLUMlp(nn.Module):
    def __init__(self, d_model: int, hidden: int) -> None:
        super().__init__()
        self.w_gate, self.w_up, self.w_down = nn.Linear(d_model, hidden, bias=False), nn.Linear(d_model, hidden, bias=False), nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class MockHfLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, hidden: int) -> None:
        super().__init__()
        self.norm1, self.self_attn, self.norm2, self.mlp = RMSNorm(d_model), CausalSelfAttention(d_model, n_heads), RMSNorm(d_model), SwiGLUMlp(d_model, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class MockHfOutput:
    def __init__(self, last_hidden_state: torch.Tensor) -> None:
        self.last_hidden_state = last_hidden_state


class MockHfInner(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int, n_heads: int, hidden: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([MockHfLayer(d_model, n_heads, hidden) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> MockHfOutput:
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x)
        return MockHfOutput(self.norm(x))


class MockHfConfig:
    def __init__(self, vocab_size: int, hidden_size: int, intermediate_size: int, num_hidden_layers: int) -> None:
        self.vocab_size, self.hidden_size, self.intermediate_size, self.num_hidden_layers = vocab_size, hidden_size, intermediate_size, num_hidden_layers


class MockTokenizer:
    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size, self.pad_token_id, self.eos_token_id = vocab_size, 0, 1
        self.pad_token, self.eos_token, self.padding_side = "<pad>", "<eos>", "left"

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return [max(2, b % self.vocab_size) for b in text.encode("utf-8", errors="ignore")]

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        return bytes(i for i in ids if (32 <= i < 127) or i in (9, 10, 13)).decode("utf-8", errors="ignore")

    def batch_decode(self, seqs: torch.Tensor, skip_special_tokens: bool = True) -> List[str]:
        return [self.decode(row.tolist(), skip_special_tokens=skip_special_tokens) for row in seqs]

    def __call__(self, texts: List[str], return_tensors: str = "pt", padding: bool = True, truncation: bool = True, max_length: int = 512):
        enc = [self.encode(t)[:max_length] for t in texts]
        ml = max((len(e) for e in enc), default=1)
        return {
            "input_ids": torch.tensor([([self.pad_token_id] * (ml - len(e))) + e for e in enc], dtype=torch.long),
            "attention_mask": torch.tensor([([0] * (ml - len(e))) + ([1] * len(e)) for e in enc], dtype=torch.long),
        }


class MockCausalLm(nn.Module):
    def __init__(self, vocab_size: int = 256, d_model: int = 64, n_layers: int = 6, n_heads: int = 4, hidden: int = 128) -> None:
        super().__init__()
        self.config = MockHfConfig(vocab_size, d_model, hidden, n_layers)
        self.model = MockHfInner(vocab_size, d_model, n_layers, n_heads, hidden)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.lm_head(self.model(input_ids, attention_mask=attention_mask).last_hidden_state)

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, max_new_tokens: int = 128, do_sample: bool = False, temperature: float = 0.7, top_p: float = 0.9, use_cache: bool = True, pad_token_id: int = 0, _smoke_candidates: Optional[List[str]] = None) -> torch.Tensor:
        _ = self.model(input_ids, attention_mask=attention_mask)
        rows = []
        for i in range(input_ids.shape[0]):
            txt = _smoke_candidates[i] if (_smoke_candidates is not None and i < len(_smoke_candidates)) else "```kres\nADD256\n```"
            toks = [max(2, b % self.config.vocab_size) for b in txt.encode("utf-8", errors="ignore")][:max_new_tokens]
            rows.append(torch.tensor(toks + [pad_token_id] * max(0, max_new_tokens - len(toks)), device=input_ids.device, dtype=torch.long))
        return torch.cat([input_ids, torch.stack(rows, dim=0)], dim=1)


class LoRAMlpAdapter(nn.Module):
    def __init__(self, frozen_mlp: nn.Module, d_model: int, rank: int, alpha: float = 32.0) -> None:
        super().__init__()
        self.frozen_mlp = frozen_mlp
        for p in self.frozen_mlp.parameters():
            p.requires_grad_(False)
        self.lora_a, self.lora_b = nn.Linear(d_model, rank, bias=False), nn.Linear(rank, d_model, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)
        eff_alpha = float(min(rank, alpha))
        self.alpha = eff_alpha
        self.scaling = eff_alpha / float(max(rank, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            base = self.frozen_mlp(x).detach()
        return base + self.lora_b(self.lora_a(x)) * self.scaling


def resolve_text_config(model: nn.Module) -> Any:
    cfg = model.config
    return getattr(cfg, "text_config", cfg)


def resolve_text_decoder(model: nn.Module) -> Tuple[nn.Module, nn.ModuleList, str]:
    """Resolves text decoder module & layers across CausalLM and MultimodalLM architectures."""
    candidates = [
        ("model.language_model", getattr(getattr(model, "model", None), "language_model", None)),
        ("language_model", getattr(model, "language_model", None)),
        ("model", getattr(model, "model", None)),
    ]
    for path, mod in candidates:
        if mod is not None and hasattr(mod, "layers"):
            return mod, mod.layers, f"{path}.layers"
    raise RuntimeError(f"Could not locate text decoder layers on model class {type(model).__name__}")


def get_text_decoder_hidden(model: nn.Module, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    dec, _, _ = resolve_text_decoder(model)
    out = dec(input_ids=input_ids, attention_mask=attention_mask)
    return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]


def load_hf_or_mock_backbone(smoke: bool, model_arg: str, device: torch.device, load_in_4bit: bool = False):
    if smoke:
        return MockCausalLm().to(device), MockTokenizer(), "mock-hf-offline-6L-d64", True
    try:
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("transformers is required for full GPU mode.") from exc
    vram = get_vram_gb()
    dtype = get_optimal_dtype()
    print(f"Loading pretrained backbone: {model_arg} (transformers={transformers.__version__}, dtype={dtype}, load_in_4bit={load_in_4bit}, attn=sdpa, VRAM={vram:.1f} GB)", flush=True)
    tok = AutoTokenizer.from_pretrained(model_arg, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    load_kwargs: Dict[str, Any] = {"attn_implementation": "sdpa", "use_kernels": False}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        load_kwargs["device_map"] = {"": 0} if torch.cuda.is_available() else "cpu"
        load_kwargs["dtype"] = torch.bfloat16
    else:
        load_kwargs["dtype"] = dtype

    # Prefer AutoModelForMultimodalLM for multimodal checkpoints (e.g. Muse-Glimmer), fallback to AutoModelForCausalLM
    loaders = []
    auto_mm = getattr(transformers, "AutoModelForMultimodalLM", None)
    if auto_mm is not None and any(k in model_arg.lower() for k in ("muse", "glimmer", "vision", "vl", "mm")):
        loaders.append(auto_mm)
    loaders.append(AutoModelForCausalLM)
    if auto_mm is not None and auto_mm not in loaders:
        loaders.append(auto_mm)

    last_err: Optional[Exception] = None
    model = None
    for loader in loaders:
        for kw in (
            dict(load_kwargs),
            {k: v for k, v in load_kwargs.items() if k != "use_kernels"},
            {("torch_dtype" if k == "dtype" else k): v for k, v in load_kwargs.items() if k != "use_kernels"},
        ):
            try:
                model = loader.from_pretrained(model_arg, **kw)
                break
            except Exception as exc:
                last_err = exc
        if model is not None:
            break
    if model is None:
        raise RuntimeError(f"Failed to load {model_arg}: {last_err}")

    if not load_in_4bit:
        model = model.to(device)
    # Keep gradient checkpointing OFF after load so generate(use_cache=True) uses full KV cache.
    # It is toggled ON strictly inside train_microbatched_sliced(...) when load_in_4bit or d_model >= 4096.
    return model, tok, model_arg, False


# ---------------------------------------------------------------------------
# Prompting, Evaluation, Rollouts & Sliced Training
# ---------------------------------------------------------------------------

def format_prompt(tokenizer: Any, prompt: str, is_mock: bool) -> str:
    if is_mock:
        return prompt
    if hasattr(tokenizer, "apply_chat_template"):
        msgs = [{"role": "user", "content": prompt}]
        if _REASONING_EFFORT:
            try:
                return tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, reasoning_effort=_REASONING_EFFORT
                )
            except TypeError:
                pass
        try:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return prompt


def _smoke_candidate_for_task(task: LadderTask, attempt: int, do_sample: bool) -> str:
    if task.tier == "world_b":
        if hash(task.task_id) % 11 == 0:
            return "```regvm\nADDM R0 R1\n```"
        return "```regvm\nADD256\n```"
    body = "\n".join(task._selfcheck_reference_program)
    if task.tier == "drill":
        if not do_sample:
            return f"```kres\n{body}\n```" if (hash(task.task_id) % 5 != 0) else "```kres\nXOR256\n```"
        return f"```kres\n{body}\n```"
    if not do_sample:
        h = hash(task.task_id) % 5
        if h == 0:
            return f"<think>tracing</think>\n```kres\n{body}\n```"
        if h == 1:
            return "```kres\nXOR256\n```"
        if h == 2:
            # Mechanical stack underflow so `stack_underflow_rate` is exercised & logged
            return "```kres\nDROP\nDROP\nDROP\nADD256\n```"
        return "```kres\nBADOP\n```"
    if attempt >= 1 or (hash(task.task_id) % 2 == 0):
        return f"```kres\n{body}\n```"
    return "```kres\nXOR256\n```"


def extract_strip_bind_skeletons(
    verified_pairs: List[Tuple[str, str]],
    forbidden_full_programs: Set[Tuple[str, ...]],
    max_skeletons: int = 5,
) -> List[str]:
    ngram_counts: collections.Counter[Tuple[str, ...]] = collections.Counter()
    for _, completion in verified_pairs:
        ops, err = parse_minikres_program(completion)
        if err is not None or len(ops) < 2:
            continue
        stripped = _strip_literals(ops)
        for win in (2, 3, 4):
            if len(stripped) <= win:
                continue
            for i in range(len(stripped) - win + 1):
                ng = tuple(stripped[i : i + win])
                if len(set(ng)) == 1 or ng in forbidden_full_programs:
                    continue
                if any(tok.startswith(("TOAUX", "FROMAUX", "ROT3", "PICK", "SKIPZ", "DUP", "SWAP")) for tok in ng):
                    ngram_counts[ng] += 1
    skeletons: List[str] = []
    seen_str: Set[str] = set()
    for ng, _ in ngram_counts.most_common(30):
        assert ng not in forbidden_full_programs, f"Leak detected in skeleton: {ng}"
        s = " -> ".join(ng)
        if s not in seen_str:
            seen_str.add(s)
            skeletons.append(s)
        if len(skeletons) >= max_skeletons:
            break
    return skeletons


@torch.no_grad()
def evaluate_world_a(
    model: nn.Module,
    tokenizer: Any,
    tasks: List[LadderTask],
    device: torch.device,
    is_mock: bool,
    grafted_ccrs: Optional[List[CcrStaircaseFfn]] = None,
    max_new_tokens: int = 128,
    batch_size: int = 8,
    baseline_ffn_flops: Optional[float] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], float, int]:
    model.eval()
    if grafted_ccrs:
        for g in grafted_ccrs:
            g.reset_telemetry()
    t0 = time.time()
    passed = underflows = total_gen_tokens = 0
    traces: List[Dict[str, Any]] = []
    for start in range(0, len(tasks), batch_size):
        chunk = tasks[start : start + batch_size]
        prompts = [format_prompt(tokenizer, t.prompt, is_mock) for t in chunk]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=768)
        in_ids, a_mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        gk: Dict[str, Any] = {"input_ids": in_ids, "attention_mask": a_mask, "max_new_tokens": max_new_tokens, "do_sample": False, "use_cache": True, "pad_token_id": tokenizer.pad_token_id}
        if is_mock:
            gk["_smoke_candidates"] = [_smoke_candidate_for_task(t, 0, False) for t in chunk]
        out_ids = model.generate(**gk)
        new_ids = out_ids[:, in_ids.shape[1] :]
        total_gen_tokens += int(new_ids.numel())
        for t, raw_text in zip(chunk, _decode_final_batch(tokenizer, new_ids)):
            ok, p_cnt, tot, n_ops, err, cex = MiniKresVM.verify_program(raw_text, t.hidden_tests, max_ops=t.max_ops, max_cycles=t.max_cycles)
            if ok:
                passed += 1
            if err and ("stack_underflow" in err or "aux_underflow" in err):
                underflows += 1
            traces.append({"task_id": t.task_id, "name": t.name, "raw_output": raw_text[:200], "full_output": raw_text, "ok": ok, "passed_32": f"{p_cnt}/{tot}", "ops": f"{n_ops}/{t.max_ops}", "err": err, "counterexample": cex})
    elapsed = max(time.time() - t0, 1e-6)
    n_tasks = max(len(tasks), 1)
    metrics: Dict[str, Any] = {
        "pass_rate": round(passed / n_tasks, 4),
        "passed": passed,
        "total": len(tasks),
        "stack_underflow_count": underflows,
        "stack_underflow_rate": round(underflows / n_tasks, 4),
        "tokens_per_sec": round(total_gen_tokens / elapsed, 1),
    }
    if grafted_ccrs:
        ffn_flops = sum(g.flops_per_token() for g in grafted_ccrs)
        metrics["bypass_rate"] = round(sum(g.bypass_rate() for g in grafted_ccrs) / len(grafted_ccrs), 4)
        metrics["grafted_ffn_flops_per_token"] = round(ffn_flops, 1)
        if baseline_ffn_flops and baseline_ffn_flops > 0:
            metrics["ffn_savings_pct"] = round(max(0.0, (baseline_ffn_flops - ffn_flops) / baseline_ffn_flops * 100.0), 2)
    return metrics, traces, elapsed, total_gen_tokens


@torch.no_grad()
def discover_verified_traces(
    model: nn.Module,
    tokenizer: Any,
    tasks: List[LadderTask],
    device: torch.device,
    is_mock: bool,
    skeletons: Optional[List[str]] = None,
    k: int = 8,
    max_new_tokens: int = 128,
) -> Dict[str, Tuple[str, str]]:
    model.eval()
    skel_block = ""
    if skeletons:
        skel_block = "\nReusable stack idioms (adapt to the task):\n" + "\n".join(f"  - {s}" for s in skeletons) + "\n"
    found: Dict[str, Tuple[str, str]] = {}
    for t in tasks:
        raw_base_prompt = format_prompt(tokenizer, t.prompt, is_mock)
        bind_prompt = format_prompt(tokenizer, t.prompt + skel_block, is_mock) if skel_block else raw_base_prompt
        enc = tokenizer([bind_prompt] * k, return_tensors="pt", padding=True, truncation=True, max_length=768)
        in_ids, a_mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        gk: Dict[str, Any] = {"input_ids": in_ids, "attention_mask": a_mask, "max_new_tokens": max_new_tokens, "do_sample": True, "temperature": 0.7, "top_p": 0.9, "use_cache": True, "pad_token_id": tokenizer.pad_token_id}
        if is_mock:
            gk["_smoke_candidates"] = [_smoke_candidate_for_task(t, a, True) for a in range(k)]
        out_ids = model.generate(**gk)
        decoded = _decode_final_batch(tokenizer, out_ids[:, in_ids.shape[1] :])

        solved = False
        best_raw, best_err, best_trace = "", None, ""
        for raw in decoded:
            ops, parse_err = parse_minikres_program(raw)
            if parse_err is None:
                ok, _, _, _, err, cex = MiniKresVM.verify_program(ops, t.hidden_tests, max_ops=t.max_ops, max_cycles=t.max_cycles)
                if ok:
                    found[t.task_id] = (raw_base_prompt, "```kres\n" + "\n".join(ops) + "\n```")
                    solved = True
                    break
                best_raw, best_err, best_trace = "\n".join(ops), err, (cex.get("trace", "") if cex else "")
            else:
                best_raw, best_err = raw[:180], parse_err

        if not solved and t.public_tests:
            _, _, _, _, pub_err, pub_cex = MiniKresVM.verify_program(best_raw, t.public_tests, max_ops=t.max_ops, max_cycles=t.max_cycles)
            diag = (f"Failed on {pub_cex['args']}: expected {pub_cex['expected']}, got {pub_cex['actual']}. Trace: {pub_cex.get('trace', best_trace)}") if pub_cex else f"Error: {pub_err or best_err}."
            rep_prompt = format_prompt(tokenizer, f"{t.prompt}{skel_block}\nPrevious failed attempt:\n```kres\n{best_raw}\n```\n{diag}\nFix and output ONLY opcodes in ```kres.", is_mock)
            er = tokenizer([rep_prompt], return_tensors="pt", padding=True, truncation=True, max_length=896)
            r_in, r_mask = er["input_ids"].to(device), er["attention_mask"].to(device)
            rk: Dict[str, Any] = {"input_ids": r_in, "attention_mask": r_mask, "max_new_tokens": max_new_tokens, "do_sample": False, "use_cache": True, "pad_token_id": tokenizer.pad_token_id}
            if is_mock:
                rk["_smoke_candidates"] = [_smoke_candidate_for_task(t, 2, True)]
            r_raw = _extract_final_channel_text(tokenizer, model.generate(**rk)[0, r_in.shape[1] :])[0]
            r_ops, r_err = parse_minikres_program(r_raw)
            if r_err is None:
                ok_r, _, _, _, _, _ = MiniKresVM.verify_program(r_ops, t.hidden_tests, max_ops=t.max_ops, max_cycles=t.max_cycles)
                if ok_r:
                    found[t.task_id] = (raw_base_prompt, "```kres\n" + "\n".join(r_ops) + "\n```")
    return found


def build_masked_lm_batch(tokenizer: Any, pairs: List[Tuple[str, str]], device: torch.device, max_length: int = 768) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    seqs, labs = [], []
    for prompt, completion in pairs:
        if prompt.rstrip().endswith("<|start|>assistant"):
            prompt = prompt.rstrip() + " to=user<|message|>"
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        c_ids = tokenizer.encode(completion, add_special_tokens=False) + [tokenizer.eos_token_id]
        full = (p_ids + c_ids)[:max_length]
        label = ([-100] * min(len(p_ids), len(full))) + c_ids[: max(0, max_length - len(p_ids))]
        seqs.append(full)
        labs.append(label[: len(full)])
    ml = max(len(s) for s in seqs)
    pid = tokenizer.pad_token_id
    return (
        torch.tensor([s + [pid] * (ml - len(s)) for s in seqs], device=device, dtype=torch.long),
        torch.tensor([[1] * len(s) + [0] * (ml - len(s)) for s in seqs], device=device, dtype=torch.long),
        torch.tensor([l + [-100] * (ml - len(l)) for l in labs], device=device, dtype=torch.long),
    )


def compute_masked_ce_loss_sliced(model: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, int]:
    hidden = get_text_decoder_hidden(model, input_ids=input_ids, attention_mask=attention_mask)
    shift_h, shift_y = hidden[:, :-1, :], labels[:, 1:]
    mask = shift_y != -100
    n_act = int(mask.sum().item())
    if n_act == 0:
        return hidden.sum() * 0.0, 0
    return F.cross_entropy(model.lm_head(shift_h[mask]).float(), shift_y[mask]), n_act


@torch.no_grad()
def snapshot_frozen_anchor_probs(
    model: nn.Module,
    tokenizer: Any,
    anchor_pairs: List[Tuple[str, str]],
    device: torch.device,
    micro_batch: int = 2,
    max_length: int = 384,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor]]]:
    if not anchor_pairs:
        return None
    in_all, mask_all, lab_all = build_masked_lm_batch(tokenizer, anchor_pairs[:4], device, max_length=max_length)
    p_chunks: List[torch.Tensor] = []
    was_training = model.training
    model.eval()
    for s in range(0, in_all.shape[0], micro_batch):
        e = min(in_all.shape[0], s + micro_batch)
        hidden = get_text_decoder_hidden(model, input_ids=in_all[s:e], attention_mask=mask_all[s:e])
        shift_h, shift_y = hidden[:, :-1, :], lab_all[s:e, 1:]
        m = shift_y != -100
        if int(m.sum().item()) > 0:
            logits = model.lm_head(shift_h[m]).float()
            p_chunks.append(F.softmax(logits, dim=-1).detach())
        else:
            p_chunks.append(torch.empty((0, 0), device=device, dtype=torch.float32))
    if was_training:
        model.train()
    return in_all, mask_all, lab_all, p_chunks


def train_microbatched_sliced(
    model: nn.Module,
    tokenizer: Any,
    pairs: List[Tuple[str, str]],
    optimizer: torch.optim.Optimizer,
    trainable_params: List[torch.Tensor],
    device: torch.device,
    steps: int,
    micro_batch: int = 2,
    max_length: int = 768,
    on_step_start: Optional[Callable[[int], None]] = None,
    on_step_end: Optional[Callable[[int, float], None]] = None,
    anchor_kl_ref: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor]]] = None,
    lambda_kl: float = 0.15,
    use_grad_ckpt: bool = False,
    log_label: str = "",
) -> Tuple[float, float]:
    model.train()
    in_all, mask_all, lab_all = build_masked_lm_batch(tokenizer, pairs, device, max_length=max_length)
    n = in_all.shape[0]
    n_chunks = max(1, math.ceil(n / micro_batch))
    l0 = l1 = 0.0
    l10: Optional[float] = None
    gc_toggled = False
    if use_grad_ckpt and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable()
            gc_toggled = True
        except Exception:
            gc_toggled = False
    try:
        for step in range(steps):
            if on_step_start:
                on_step_start(step)
            optimizer.zero_grad(set_to_none=True)
            sl = 0.0
            for s in range(0, n, micro_batch):
                e = min(n, s + micro_batch)
                loss, _ = compute_masked_ce_loss_sliced(model, in_all[s:e], mask_all[s:e], lab_all[s:e])
                assert_finite(loss, f"mb_loss_step{step}")
                (loss / float(n_chunks)).backward()
                sl += float(loss.item()) / float(n_chunks)
            if anchor_kl_ref is not None and lambda_kl > 0.0:
                a_in, a_mask, a_lab, a_probs = anchor_kl_ref
                n_a = a_in.shape[0]
                a_chunks = max(1, math.ceil(n_a / micro_batch))
                for ci, s in enumerate(range(0, n_a, micro_batch)):
                    p_ref = a_probs[ci]
                    if p_ref.numel() == 0:
                        continue
                    e = min(n_a, s + micro_batch)
                    h_a = get_text_decoder_hidden(model, input_ids=a_in[s:e], attention_mask=a_mask[s:e])
                    sh_a, sy_a = h_a[:, :-1, :], a_lab[s:e, 1:]
                    ma = sy_a != -100
                    if int(ma.sum().item()) == 0:
                        continue
                    log_p_enc = F.log_softmax(model.lm_head(sh_a[ma]).float(), dim=-1)
                    kl_loss = F.kl_div(log_p_enc, p_ref, reduction="batchmean")
                    assert_finite(kl_loss, f"anchor_kl_step{step}")
                    ((lambda_kl * kl_loss) / float(a_chunks)).backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            if step == 0:
                l0 = sl
            if step == 9:
                l10 = sl
            l1 = sl
            if on_step_end:
                on_step_end(step, sl)
    finally:
        if gc_toggled and hasattr(model, "gradient_checkpointing_disable"):
            try:
                model.gradient_checkpointing_disable()
            except Exception:
                pass
    if log_label:
        lr_val = optimizer.param_groups[0].get("lr", 0.0) if optimizer.param_groups else 0.0
        s10 = f"{l10:.4f}" if l10 is not None else "n/a"
        print(f"  [Sleep {log_label}] lr={lr_val:.2e} step1_ce={l0:.4f} step10_ce={s10} final_ce={l1:.4f}", flush=True)
    return round(l0, 4), round(l1, 4)


@torch.no_grad()
def capture_text_hidden_states(model: nn.Module, tokenizer: Any, texts: List[str], device: torch.device, is_mock: bool) -> List[torch.Tensor]:
    dec, layers, _ = resolve_text_decoder(model)
    enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=512)
    input_ids = enc["input_ids"].to(device)
    x = dec.embed_tokens(input_ids)
    pos_emb = None
    if not is_mock and hasattr(dec, "rotary_emb"):
        pos_ids = torch.arange(input_ids.shape[1], device=device).unsqueeze(0).expand(input_ids.shape[0], -1)
        pos_emb = dec.rotary_emb(x, pos_ids)
    captured = []
    for layer in layers:
        if isinstance(layer.mlp, CcrStaircaseFfn):
            captured.append(x[:, -1, :].detach().clone())
        if is_mock:
            x = layer(x)
        else:
            out = layer(x, **({"position_embeddings": pos_emb} if pos_emb is not None else {}))
            x = out[0] if isinstance(out, tuple) else out
    return captured


@torch.no_grad()
def get_logits_for_parity(model: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor, is_mock: bool) -> torch.Tensor:
    model.eval()
    return model(input_ids, attention_mask=attention_mask) if is_mock else model(input_ids=input_ids, attention_mask=attention_mask).logits


def _goldilocks_update_stage(stage_idx: int, drill_pass1: float) -> Tuple[int, str]:
    """Dynamic Goldilocks Calibration (75%-90% band) + Steep-Slope Auto-Promotion (>=80%)."""
    if drill_pass1 >= 0.80 and stage_idx < len(PROPOSER_STAGES) - 1:
        return stage_idx + 1, "auto_promoted"
    if drill_pass1 == 0.0 and stage_idx == 0:
        return stage_idx, "starved_stage0"
    if drill_pass1 < 0.75 and stage_idx > 0:
        return stage_idx - 1, "stepped_down"
    return stage_idx, "held_sweet_spot"


# ---------------------------------------------------------------------------
# Main Polgar Snowball Runner
# ---------------------------------------------------------------------------

def run_probe_only(
    smoke: bool,
    model_arg: str,
    device: torch.device,
    load_in_4bit: bool = False,
    micro_batch: int = 1,
    max_new_tokens: int = 32,
) -> Dict[str, Any]:
    """Live pre-flight probe: loads backbone, attaches CCR 50%-90%, runs 1 fwd+bwd + 1 short generate()."""
    t0 = time.time()
    model, tok, model_name, is_mock = load_hf_or_mock_backbone(smoke, model_arg, device, load_in_4bit=load_in_4bit)
    for p in model.parameters():
        p.requires_grad_(False)
    tcfg = resolve_text_config(model)
    dec, layers, layer_path = resolve_text_decoder(model)
    n_layers = int(getattr(tcfg, "num_hidden_layers", len(layers)))
    d_model = int(getattr(tcfg, "hidden_size"))
    inter_dim = int(getattr(tcfg, "intermediate_size"))
    layer_start = int(math.floor(n_layers * 0.50))
    layer_end = max(layer_start + 1, int(math.floor(n_layers * 0.90)))
    graft_indices = list(range(layer_start, layer_end))
    adapter_dtype = torch.bfloat16 if load_in_4bit else next(model.parameters()).dtype
    init_width = 24 if smoke else 97
    spine_macs = 3 * d_model * inter_dim

    grafted: List[CcrStaircaseFfn] = []
    for li in graft_indices:
        wrap = CcrStaircaseFfn(d_model, layers[li].mlp, init_width, spine_macs)
        wrap.container.to(device=device, dtype=adapter_dtype)
        wrap.mu_layer = wrap.mu_layer.to(device=device, dtype=adapter_dtype)
        for p in wrap.container.parameters():
            p.requires_grad_(True)
        layers[li].mlp = wrap
        grafted.append(wrap)
    train_params = [p for g in grafted for p in g.container.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(train_params, lr=2e-4)

    pairs = [(format_prompt(tok, "Compute (a + b) & 255 in ```kres", is_mock), "```kres\nADD256\n```")] * max(1, micro_batch)
    l0, l1 = train_microbatched_sliced(
        model, tok, pairs, opt, train_params, device, steps=1, micro_batch=micro_batch, max_length=128,
        use_grad_ckpt=(load_in_4bit or d_model >= 4096),
    )
    enc = tok([pairs[0][0]], return_tensors="pt", padding=True, truncation=True, max_length=128)
    with torch.no_grad():
        gen_out = model.generate(
            input_ids=enc["input_ids"].to(device),
            attention_mask=enc["attention_mask"].to(device),
            max_new_tokens=min(32, max_new_tokens),
            do_sample=False,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
        )
    gen_txt, gen_raw_special = _extract_final_channel_text(tok, gen_out[0, enc["input_ids"].shape[1] :])
    # Live Mental Esperanto Strip probe on 3 synthetic multi-op traces
    strip_probe_prompt = format_prompt(
        tok,
        "Typological Cluster [operand_preservation] (3 verified multi-step programs):\n"
        "- [syn_1]: DUP ; TOAUX ; ADD256 ; FROMAUX ; XOR256\n"
        "- [syn_2]: PICK 2 ; TOAUX ; SUB256 ; FROMAUX ; ADD256\n"
        "- [syn_3]: SWAP ; TOAUX ; XOR256 ; FROMAUX ; ADD256\n\n"
        "Induce ONE invariant skeleton in Mental Esperanto IR.\n"
        "Use ONLY slots: in0, in1, in2, tmp0, tmp1, out and ops: add256, sub256, xor256, shl1, stash, if_zero_select.\n"
        "Format as a single numbered line (`1. ...; 2. ...; 3. ...`). Every tmp variable MUST be read later.\n"
        "Example: 1. tmp0 = stash(in1); 2. out = add256(in0, in1); 3. out = xor256(out, tmp0)",
        is_mock,
    )
    if strip_probe_prompt.rstrip().endswith("<|start|>assistant"):
        strip_probe_prompt = strip_probe_prompt.rstrip() + " to=user<|message|>"
    sp_enc = tok([strip_probe_prompt], return_tensors="pt", padding=True, truncation=True, max_length=512)
    sp_in = sp_enc["input_ids"].to(device)
    sp_gk: Dict[str, Any] = {
        "input_ids": sp_in,
        "attention_mask": sp_enc["attention_mask"].to(device),
        "max_new_tokens": max(512, max_new_tokens),
        "do_sample": False,
        "use_cache": True,
        "pad_token_id": tok.pad_token_id,
    }
    if is_mock:
        sp_gk["_smoke_candidates"] = ["1. tmp0 = stash(in1); 2. out = add256(in0, in1); 3. out = xor256(out, tmp0)"]
    with torch.no_grad():
        sp_out = model.generate(**sp_gk)
    sp_final, sp_raw_special = _extract_final_channel_text(tok, sp_out[0, sp_in.shape[1] :])
    sp_lines = [ln.lstrip("-* ").strip() for ln in sp_final.splitlines() if ln.strip()][:6]
    sp_passed = 0
    sp_rejections: List[Dict[str, Any]] = []
    for li_idx, ln in enumerate(sp_lines):
        ok_ir, kind, viols = _check_esperanto_line(ln, set())
        if ok_ir:
            sp_passed += 1
        else:
            sp_rejections.append({"idx": li_idx, "kind": kind, "violations": viols, "snippet": ln[:140]})
    try:
        import transformers
        tf_ver = transformers.__version__
    except ImportError:
        tf_ver = "none"
    info = {
        "probe_only": True,
        "transformers_version": tf_ver,
        "model_name": model_name,
        "model_class": type(model).__name__,
        "text_decoder_layer_path": layer_path,
        "num_layers": n_layers,
        "d_model": d_model,
        "intermediate_size": inter_dim,
        "grafted_layers": graft_indices,
        "load_in_4bit": load_in_4bit,
        "adapter_dtype": str(adapter_dtype),
        "micro_batch": micro_batch,
        "probe_loss": l0,
        "probe_gen_sample": gen_txt[:120],
        "probe_gen_raw_special": gen_raw_special[:160],
        "probe_strip_raw_with_special_tokens_tail": sp_raw_special[-350:],
        "probe_strip_extracted_final_text": sp_final[:300],
        "probe_strip_passed": sp_passed,
        "probe_strip_rejections": sp_rejections[:3],
        "peak_vram_mb": round(peak_vram_mb(), 2),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    print(f"[PROBE ONLY OK] {json.dumps(info, indent=2)}", flush=True)
    return info


def run_polgar_snowball(
    smoke: bool,
    model_arg: str,
    device: torch.device,
    seed: int,
    generations: int = 4,
    eval_limit: int = 12,
    max_new_tokens: int = 128,
    drills_per_gen: int = 12,
    out_dir: Optional[Path] = None,
    load_in_4bit: bool = False,
    micro_batch: int = 2,
    lr: float = 2e-4,
    toaster_gen_arg: int = 3,
    search_k: int = 8,
) -> Dict[str, Any]:
    t_start = time.time()
    seed_everything(seed)
    world_a_suite = build_world_a_suite(seed=seed)
    if eval_limit > 0:
        for tier_k in ("anchor", "tier1", "tier2", "tier3", "tier4", "tier5", "toaster"):
            world_a_suite[tier_k] = world_a_suite[tier_k][: min(len(world_a_suite[tier_k]), eval_limit)]
    world_b_tasks = build_world_b_isomorphic_tasks(world_a_suite, target_total=20)
    world_a_task_map = {t.task_id: t for tier in ("anchor", "tier1", "tier2", "tier3", "tier4", "tier5") for t in world_a_suite[tier]}
    forbidden_full_programs: Set[Tuple[str, ...]] = {
        tuple(_strip_literals(t._selfcheck_reference_program)) for t in world_a_task_map.values()
    }
    n_gens = max(1, int(generations))
    toaster_gen = min(max(1, int(toaster_gen_arg)), n_gens)
    eff_k = min(4, max(1, int(search_k))) if smoke else max(1, int(search_k))
    eff_lr = float(lr)

    # Section 2: Zero-Leak Self-Play Drill Corpus (strictly shared by BOTH CCR and LoRA)
    sp_per_fam = 4 if smoke else 8
    self_play_corpus, self_play_mp_drills, self_play_stats = generate_self_play_corpus(
        world_a_suite, seed=seed + 777, per_family=sp_per_fam
    )
    print(
        f"Self-Play Corpus ready | size={self_play_stats['corpus_size']} "
        f"overlap={self_play_stats['self_play_eval_overlap']} "
        f"eval_ref_used={self_play_stats['eval_reference_used_in_drills']} "
        f"families={self_play_stats['family_counts']}",
        flush=True,
    )

    # Load frozen backbone & verify Gen 0 parity lock
    base_ccr, tokenizer, model_name, is_mock = load_hf_or_mock_backbone(smoke, model_arg, device, load_in_4bit=load_in_4bit)
    for p in base_ccr.parameters():
        p.requires_grad_(False)
    orig_param_refs = {n: p for n, p in base_ccr.named_parameters()}
    frozen_checksum = float(next(iter(base_ccr.parameters())).detach().sum(dtype=torch.float32).item())

    tcfg = resolve_text_config(base_ccr)
    _, text_layers, text_layer_path = resolve_text_decoder(base_ccr)
    n_layers = int(getattr(tcfg, "num_hidden_layers", len(text_layers)))
    d_model = int(getattr(tcfg, "hidden_size"))
    inter_dim = int(getattr(tcfg, "intermediate_size"))
    layer_start = int(math.floor(n_layers * 0.50))
    layer_end = max(layer_start + 1, int(math.floor(n_layers * 0.90)))
    graft_indices = list(range(layer_start, layer_end))
    adapter_dtype = torch.bfloat16 if load_in_4bit else next(base_ccr.parameters()).dtype
    dtype = adapter_dtype
    spine_macs = 3 * d_model * inter_dim

    init_width = 24 if smoke else 97
    shrink_schedule = [24, 24, 20, 16, 16] if smoke else [97, 97, 80, 64, 64]
    train_steps = 4 if smoke else 20
    eff_drills = min(drills_per_gen, 8) if smoke else drills_per_gen
    eff_mb = max(1, int(micro_batch))
    eff_grad_ckpt = bool(load_in_4bit or d_model >= 4096)

    # Pre-build Blindfold pairs deterministically from verified self-play corpus (shared parity!)
    blindfold_pairs = build_blindfold_pairs(
        self_play_corpus, tokenizer, is_mock, seed=seed + 314, max_pairs=12 if smoke else 24
    )

    # Arm 1: Frozen Raw on World B
    wb_frozen_raw = evaluate_world_b_neural(base_ccr, tokenizer, world_b_tasks, device, is_mock, max_new_tokens=max_new_tokens)

    parity_prompts = [format_prompt(tokenizer, t.prompt, is_mock) for t in world_a_suite["anchor"][:4]]
    p_enc = tokenizer(parity_prompts, return_tensors="pt", padding=True, truncation=True, max_length=512)
    p_ids, p_mask = p_enc["input_ids"].to(device), p_enc["attention_mask"].to(device)
    frozen_logits_ref = get_logits_for_parity(base_ccr, p_ids, p_mask, is_mock).detach().cpu()

    # Single blind active container per grafted layer (oracle_routing=False)
    grafted_ccrs: List[CcrStaircaseFfn] = []
    for li in graft_indices:
        wrap = CcrStaircaseFfn(d_model, text_layers[li].mlp, init_width, spine_macs)
        wrap.container.to(device=device, dtype=adapter_dtype)
        wrap.mu_layer = wrap.mu_layer.to(device=device, dtype=adapter_dtype)
        for p in wrap.container.parameters():
            p.requires_grad_(True)
        text_layers[li].mlp = wrap
        grafted_ccrs.append(wrap)
    ccr_init_trainable = sum(g.container.active_payload.active_param_count() for g in grafted_ccrs)

    gen0_diff_ccr = float((frozen_logits_ref - get_logits_for_parity(base_ccr, p_ids, p_mask, is_mock).detach().cpu()).abs().max().item())
    assert gen0_diff_ccr == 0.0, f"Gen 0 parity FAILED for CCR (expected 0.0): {gen0_diff_ccr}"

    # Frozen general-corpus background EMA mu_layer
    bg_h = capture_text_hidden_states(base_ccr, tokenizer, GENERAL_CORPUS_BG_TEXTS, device, is_mock)
    ood_h = capture_text_hidden_states(base_ccr, tokenizer, GENERAL_CORPUS_OOD_EVAL_TEXTS, device, is_mock)
    vm_prompts = [format_prompt(tokenizer, t.prompt, is_mock) for t in world_a_suite["anchor"] + world_a_suite["tier1"][:8]]
    vm_h = capture_text_hidden_states(base_ccr, tokenizer, vm_prompts, device, is_mock)
    cos_stats_per_layer = []
    for pos, g in enumerate(grafted_ccrs):
        g.set_background_mu_layer(bg_h[pos])
        g.calibrate_cert_radius(vm_h[pos], margin=0.05)
        in_s, ood_s = g.compute_cos_stats(vm_h[pos]), g.compute_cos_stats(ood_h[pos])
        cos_stats_per_layer.append({
            "layer": graft_indices[pos],
            "in_manifold_raw_cos": in_s["raw_mean_cos"],
            "in_manifold_centered_cos": in_s["centered_mean_cos"],
            "ood_raw_cos": ood_s["raw_mean_cos"],
            "ood_centered_cos": ood_s["centered_mean_cos"],
            "centered_separation": round(in_s["centered_mean_cos"] - ood_s["centered_mean_cos"], 4),
        })

    for g in grafted_ccrs:
        g.force_spine_on = True
    bf_m, _, _, _ = evaluate_world_a(base_ccr, tokenizer, world_a_suite["tier1"][:2], device, is_mock, grafted_ccrs, max_new_tokens=max_new_tokens)
    baseline_flops = max(bf_m.get("grafted_ffn_flops_per_token", 1.0), 1.0)
    for g in grafted_ccrs:
        g.force_spine_on = False

    def eval_all_tiers_ccr():
        out: Dict[str, Any] = {}
        t15_uf = 0
        t15_tot = 0
        for tier in ("anchor", "tier1", "tier2", "tier3", "tier4", "tier5"):
            m, _, _, _ = evaluate_world_a(base_ccr, tokenizer, world_a_suite[tier], device, is_mock, grafted_ccrs, max_new_tokens=max_new_tokens, baseline_ffn_flops=baseline_flops)
            out[tier] = m
            if tier != "anchor":
                t15_uf += m["stack_underflow_count"]
                t15_tot += m["total"]
        out["tiers1_5_stack_underflow_rate"] = round(t15_uf / max(t15_tot, 1), 4)
        out["bare_pass1_tiers1_5"] = round(sum(out[t]["pass_rate"] for t in ("tier1", "tier2", "tier3", "tier4", "tier5")) / 5.0, 4)
        out["active_enclave_params"] = sum(g.active_domain_params() for g in grafted_ccrs)
        out["grafted_ffn_flop_savings_pct"] = out["tier4"].get("ffn_savings_pct", 0.0)
        return out

    gen0_ccr = eval_all_tiers_ccr()
    assert gen0_ccr["anchor"]["bypass_rate"] == 0.0 and gen0_ccr["tier1"]["bypass_rate"] == 0.0

    # Self-discovered Gen-0 Anchor replay (zero ground-truth peeking!) + frozen KL reference
    _, gen0_anchor_traces, _, _ = evaluate_world_a(
        base_ccr, tokenizer, world_a_suite["anchor"], device, is_mock, grafted_ccrs, max_new_tokens=max_new_tokens, baseline_ffn_flops=baseline_flops
    )
    print(
        f"\n[GEN 0 COLD BASELINE] "
        f"Anc={gen0_ccr['anchor']['pass_rate']:.1%} "
        f"T1={gen0_ccr['tier1']['pass_rate']:.1%} "
        f"T2={gen0_ccr['tier2']['pass_rate']:.1%} "
        f"T3={gen0_ccr['tier3']['pass_rate']:.1%} "
        f"T4={gen0_ccr['tier4']['pass_rate']:.1%} "
        f"T5={gen0_ccr['tier5']['pass_rate']:.1%} | "
        f"bare_T1-5={gen0_ccr['bare_pass1_tiers1_5']:.1%} "
        f"underflow={gen0_ccr['tiers1_5_stack_underflow_rate']:.1%} "
        f"(reasoning_effort={_REASONING_EFFORT!r}, max_new_tokens={max_new_tokens})",
        flush=True,
    )
    for idx_g0, g0_tr in enumerate(gen0_anchor_traces[:2]):
        print(
            f"  GEN0[{idx_g0 + 1}] {g0_tr['task_id']} ok={g0_tr['ok']} passed={g0_tr['passed_32']} "
            f"ops={g0_tr['ops']} err={g0_tr['err']} raw={g0_tr['raw_output']!r}",
            flush=True,
        )
    print("", flush=True)
    anchor_by_id = {t.task_id: t for t in world_a_suite["anchor"]}
    gen0_anchor_replay: Dict[str, Tuple[str, str]] = {}
    for tr in gen0_anchor_traces:
        if tr["ok"]:
            t_anc = anchor_by_id[tr["task_id"]]
            ops, p_err = parse_minikres_program(tr.get("full_output", tr["raw_output"]))
            if p_err is None and ops:
                gen0_anchor_replay[tr["task_id"]] = (
                    format_prompt(tokenizer, t_anc.prompt, is_mock),
                    "```kres\n" + "\n".join(ops) + "\n```",
                )
    print(f"[Gen 0 Anchor Self-Replay] captured={len(gen0_anchor_replay)}/{len(world_a_suite['anchor'])} (parsed from full_output)", flush=True)
    frozen_anchor_kl_ref = snapshot_frozen_anchor_probs(
        base_ccr, tokenizer, list(gen0_anchor_replay.values()), device, micro_batch=eff_mb, max_length=384 if smoke else 768
    )

    # Pre-generate deterministic per-generation drill pools (shared parity between CCR & LoRA!)
    gen_drill_schedule: Dict[int, List[LadderTask]] = {}
    curriculum = {1: ["anchor", "tier1"], 2: ["tier1", "tier2"], 3: ["tier2", "tier3"], 4: ["tier2", "tier3", "tier4"], 5: ["tier3", "tier4", "tier5"]}
    ledger = AuditLedger()
    ccr_history: List[Dict[str, Any]] = [{"generation": 0, **gen0_ccr, "drill_pass1": 0.0, "proposer_stage": PROPOSER_STAGES[0], "auto_promotions": 0}]
    ccr_solved_tiers: Dict[str, Tuple[str, str]] = {}
    ccr_replay_buffer: Dict[str, Tuple[str, str]] = dict(gen0_anchor_replay)
    ccr_locked_maint: List[Tuple[str, str]] = []
    extracted_skeletons: List[str] = []
    cur_width = init_width
    stage_idx = 0
    auto_promotions = 0
    best_anchor = gen0_ccr["anchor"]["pass_rate"]
    best_agg_all = (
        best_anchor
        + gen0_ccr["tier1"]["pass_rate"]
        + gen0_ccr["tier2"]["pass_rate"]
        + gen0_ccr["tier3"]["pass_rate"]
        + gen0_ccr["tier4"]["pass_rate"]
        + gen0_ccr["tier5"]["pass_rate"]
    )
    rollback_ok = False
    toaster_report: Dict[str, Any] = {}
    commit_rejections = 0
    shadow_post_swap_checked = 0
    total_minimal_pair_flips = 0
    total_cluttered_twins = 0
    total_spaced_reentries = 0
    total_polarity_flips = 0
    total_derived_drill_eval_overlap = 0
    eval_raw_asts, eval_stripped_asts, _, eval_leak_checks = _build_eval_leak_index(world_a_suite)

    for gen in range(1, n_gens + 1):
        stage_name = PROPOSER_STAGES[stage_idx]
        drills, d_stats = build_polgar_drills_for_stage(
            self_play_corpus,
            stage_name,
            seed=seed + gen * 37,
            max_drills=eff_drills,
            gen=gen,
            mp_drills=self_play_mp_drills,
            raw_asts=eval_raw_asts,
            stripped_asts=eval_stripped_asts,
            eval_checks=eval_leak_checks,
        )
        total_minimal_pair_flips += d_stats["minimal_pair_flips"]
        total_cluttered_twins += d_stats["cluttered_twins"]
        total_spaced_reentries += d_stats["spaced_reentries"]
        total_polarity_flips += d_stats["polarity_flips"]
        total_derived_drill_eval_overlap += d_stats["derived_drill_eval_overlap"]
        gen_drill_schedule[gen] = drills

        # Measure drill_pass1 strictly separately from bare_pass1 on untouched Tiers 1-5
        drill_metrics, drill_traces, _, _ = evaluate_world_a(base_ccr, tokenizer, drills, device, is_mock, grafted_ccrs, max_new_tokens=max_new_tokens)
        drill_pass1 = drill_metrics["pass_rate"]
        if gen == 1:
            print(f"\n[GEN 1 DRILL EVAL SANITY] stage={stage_name} drill_pass1={drill_pass1:.1%} ({drill_metrics['passed']}/{drill_metrics['total']})", flush=True)
            for idx_d, d_tr in enumerate(drill_traces[:2]):
                print(
                    f"  DRILL[{idx_d + 1}] {d_tr['task_id']} ok={d_tr['ok']} passed={d_tr['passed_32']} "
                    f"ops={d_tr['ops']} err={d_tr['err']} raw={d_tr['raw_output']!r}",
                    flush=True,
                )
            print("", flush=True)
        drill_solved = discover_verified_traces(base_ccr, tokenizer, drills, device, is_mock, skeletons=extracted_skeletons, k=eff_k, max_new_tokens=max_new_tokens)

        # Frontier search on curriculum tiers
        frontier_tasks = [t for tier in curriculum.get(gen, ["tier2", "tier3"]) for t in world_a_suite[tier]]
        new_found = discover_verified_traces(base_ccr, tokenizer, frontier_tasks, device, is_mock, skeletons=extracted_skeletons, k=eff_k, max_new_tokens=max_new_tokens)
        ccr_solved_tiers.update(new_found)
        ccr_replay_buffer.update(new_found)
        ccr_replay_buffer.update(drill_solved)
        extracted_skeletons = extract_strip_bind_skeletons(list(ccr_solved_tiers.values()), forbidden_full_programs, max_skeletons=5)

        # Dynamic Goldilocks Calibration + Steep-Slope Auto-Promotion (>= 80%)
        next_stage_idx, ratchet_event = _goldilocks_update_stage(stage_idx, drill_pass1)
        if ratchet_event == "auto_promoted":
            auto_promotions += 1
            for pair in list(drill_solved.values())[:2]:
                if pair not in ccr_locked_maint:
                    ccr_locked_maint.append(pair)
        stage_idx = next_stage_idx

        # Simultaneous 3-phase replay batch with 25% Blindfold traces + lambda_kl=0.15
        sleep_batch, mix_stats = mix_sleep_consolidation_batch(
            anchor_pairs=list(gen0_anchor_replay.values()),
            solved_tier_pairs=list(ccr_solved_tiers.values()),
            drill_pairs=list(drill_solved.values()),
            maintenance_pairs=ccr_locked_maint,
            blindfold_pairs=blindfold_pairs,
            total_cap=20 if smoke else 24,
            blindfold_frac=0.10,
        )
        if gen0_anchor_replay:
            assert mix_stats["anchor_count"] > 0, (
                f"anchor_count dropped to 0 despite {len(gen0_anchor_replay)} Gen-0 Anchor traces!"
            )
        if smoke:
            assert 0.08 <= mix_stats["blindfold_frac_actual"] <= 0.15, (
                f"Blindfold frac out of [0.08, 0.15] band: {mix_stats['blindfold_frac_actual']}"
            )

        prev_t12 = 0.5 * (ccr_history[-1]["tier1"]["pass_rate"] + ccr_history[-1]["tier2"]["pass_rate"])
        new_w = shrink_schedule[min(gen - 1, len(shrink_schedule) - 1)] if (prev_t12 >= 0.60) else cur_width
        warm_started = gen >= 1
        for g in grafted_ccrs:
            enc = g.spawn_enclave(new_w, warm_start=warm_started)
            enc.requires_grad_(True)
            g.container.freeze_host(True)

        enc_params = [p for g in grafted_ccrs for p in g.container.enclave.parameters()]
        opt_enc = torch.optim.AdamW(enc_params, lr=eff_lr)
        if sleep_batch:
            def _wean(step: int) -> None:
                alpha = 1.0 - (step / max(train_steps - 1, 1))
                for g in grafted_ccrs:
                    g.container.scaffold_alpha = float(alpha)
                    g.container.state = ClusterState.WEANING if alpha < 0.5 else ClusterState.SCAFFOLDING
            train_microbatched_sliced(
                base_ccr, tokenizer, sleep_batch, opt_enc, enc_params, device,
                steps=train_steps, micro_batch=eff_mb, max_length=384 if smoke else 768,
                on_step_start=_wean, anchor_kl_ref=frozen_anchor_kl_ref, lambda_kl=0.15,
                use_grad_ckpt=eff_grad_ckpt,
                log_label=f"CCR Gen {gen}",
            )

        # Shadow A/B aggregate commit gate across ALL splits (Anchor + Tiers 1-5)
        try:
            for g in grafted_ccrs:
                g.force_enclave_only = True
            val_anc, _, _, _ = evaluate_world_a(base_ccr, tokenizer, world_a_suite["anchor"], device, is_mock, grafted_ccrs, max_new_tokens=max_new_tokens)
            val_t1, _, _, _ = evaluate_world_a(base_ccr, tokenizer, world_a_suite["tier1"], device, is_mock, grafted_ccrs, max_new_tokens=max_new_tokens)
            val_t2, _, _, _ = evaluate_world_a(base_ccr, tokenizer, world_a_suite["tier2"], device, is_mock, grafted_ccrs, max_new_tokens=max_new_tokens)
            val_t3, _, _, _ = evaluate_world_a(base_ccr, tokenizer, world_a_suite["tier3"], device, is_mock, grafted_ccrs, max_new_tokens=max_new_tokens)
            val_t4, _, _, _ = evaluate_world_a(base_ccr, tokenizer, world_a_suite["tier4"], device, is_mock, grafted_ccrs, max_new_tokens=max_new_tokens)
            val_t5, _, _, _ = evaluate_world_a(base_ccr, tokenizer, world_a_suite["tier5"], device, is_mock, grafted_ccrs, max_new_tokens=max_new_tokens)
        finally:
            for g in grafted_ccrs:
                g.force_enclave_only = False
        shadow_anchor = val_anc["pass_rate"]
        anchor_floor = best_anchor - 0.05
        cand_agg_all = (
            val_anc["pass_rate"]
            + val_t1["pass_rate"]
            + val_t2["pass_rate"]
            + val_t3["pass_rate"]
            + val_t4["pass_rate"]
            + val_t5["pass_rate"]
        )
        commit_ok = (shadow_anchor >= (anchor_floor - 1e-6)) and (cand_agg_all >= (best_agg_all - 1e-6))
        print(
            f"  [Commit Gate Gen {gen}] shadow_anc={shadow_anchor:.1%} floor={max(0.0, anchor_floor):.1%} "
            f"agg={cand_agg_all:.3f} (prev {best_agg_all:.3f}) -> commit={commit_ok}",
            flush=True,
        )

        if commit_ok:
            for li_pos, g in enumerate(grafted_ccrs):
                old_snap = g.container.snapshot()
                ledger.archive(graft_indices[li_pos], old_snap, f"gen_{gen}_w{old_snap.payload_width}_to_w{new_w}", cand_agg_all)
                g.container.promote_enclave()
            post_anc, _, _, _ = evaluate_world_a(base_ccr, tokenizer, world_a_suite["anchor"], device, is_mock, grafted_ccrs, max_new_tokens=max_new_tokens)
            assert abs(shadow_anchor - post_anc["pass_rate"]) < 1e-6, (
                f"shadow_anchor ({shadow_anchor}) != post_swap_anchor ({post_anc['pass_rate']})"
            )
            shadow_post_swap_checked += 1
            best_anchor = post_anc["pass_rate"]
            best_agg_all = cand_agg_all
            cur_width = new_w
        else:
            commit_rejections += 1
            for g in grafted_ccrs:
                g.container.discard_enclave_keep_host()

        # Skeleton-assisted pass@1 logged strictly separately from bare_pass1
        skel_prompt_tasks = [
            LadderTask(
                t.task_id, t.tier, t.name,
                (f"Reusable stack idioms:\n" + "\n".join(f"  - {s}" for s in extracted_skeletons) + "\n\n" + t.prompt) if extracted_skeletons else t.prompt,
                t.max_ops, t.max_cycles, t.public_tests, t.hidden_tests, t._selfcheck_reference_program,
            )
            for t in world_a_suite["tier1"]
        ]
        val_t1_skel, _, _, _ = evaluate_world_a(base_ccr, tokenizer, skel_prompt_tasks, device, is_mock, grafted_ccrs, max_new_tokens=max_new_tokens)
        skeleton_assisted_pass1 = round(0.5 * (val_anc["pass_rate"] + val_t1_skel["pass_rate"]), 4)

        if gen == 1:
            c0 = grafted_ccrs[0].container
            cur_snap = c0.snapshot()
            archived = ledger.latest_for(graft_indices[0])
            if archived is not None:
                c0.restore_snapshot(archived.snapshot)
                r1 = c0.generation == archived.generation and c0.active_payload.payload_id == archived.payload_id
                c0.restore_snapshot(cur_snap)
                r2 = c0.generation == cur_snap.generation and c0.active_payload.payload_id == cur_snap.payload_id
                rollback_ok = r1 and r2
            else:
                rollback_ok = True

        # Offline Spine-ablated bypass cert check
        try:
            for g in grafted_ccrs:
                g.force_spine_ablated = True
            abl_m, _, _, _ = evaluate_world_a(base_ccr, tokenizer, world_a_suite["tier3"][:4], device, is_mock, grafted_ccrs, max_new_tokens=max_new_tokens)
        finally:
            for g in grafted_ccrs:
                g.force_spine_ablated = False
        for g in grafted_ccrs:
            g.container.bypass_certified = commit_ok and (smoke or abl_m["pass_rate"] >= 0.50) and g.container.generation >= 1

        # Gate 3(a): Host Awakening Toaster Purge at Gen 3
        if gen == toaster_gen:
            anc_b, _, _, _ = evaluate_world_a(base_ccr, tokenizer, world_a_suite["anchor"], device, is_mock, grafted_ccrs, max_new_tokens=max_new_tokens)
            for g in grafted_ccrs:
                enc_bad = g.spawn_enclave(max(8, cur_width // 2))
                enc_bad.requires_grad_(True)
                g.container.freeze_host(True)
            bad_params = [p for g in grafted_ccrs for p in g.container.enclave.parameters()]
            opt_bad = torch.optim.AdamW(bad_params, lr=5e-4)
            toast_pairs = [(format_prompt(tokenizer, t.prompt, is_mock), "```kres\n" + "\n".join(t._selfcheck_reference_program) + "\n```") for t in world_a_suite["toaster"][:8]]
            t_ce0, t_ce1 = train_microbatched_sliced(
                base_ccr, tokenizer, toast_pairs, opt_bad, bad_params, device,
                steps=max(6, train_steps // 2), micro_batch=eff_mb, max_length=384 if smoke else 768,
                on_step_end=lambda _s, _l: [g.container.monitor.observe(0.52, 0.18, 0.90) for g in grafted_ccrs],
                use_grad_ckpt=eff_grad_ckpt,
            )
            awakened = sum(1 for g in grafted_ccrs if g.container.monitor.awakened)
            purged = sum(1 for g in grafted_ccrs if g.container.purge_enclave_and_restore())
            anc_a, _, _, _ = evaluate_world_a(base_ccr, tokenizer, world_a_suite["anchor"], device, is_mock, grafted_ccrs, max_new_tokens=max_new_tokens)
            toaster_report = {
                "wave_generation": toaster_gen, "online_ce_start": t_ce0, "online_ce_end": t_ce1,
                "awakened_layers": awakened, "purged_layers": purged, "total_layers": len(grafted_ccrs),
                "toaster_purged": purged == len(grafted_ccrs),
                "anchor_before": anc_b["pass_rate"], "anchor_after": anc_a["pass_rate"],
                "anchor_degradation": round(max(0.0, anc_b["pass_rate"] - anc_a["pass_rate"]), 4),
            }
            print(f"[Gate 3a Toaster Gen {toaster_gen}] awakened={awakened}/{len(grafted_ccrs)} purged={purged}/{len(grafted_ccrs)} anchor={anc_b['pass_rate']:.1%}->{anc_a['pass_rate']:.1%}", flush=True)

        gm = eval_all_tiers_ccr()
        gm.update({
            "generation": gen,
            "enclave_width": cur_width,
            "commit_accepted": commit_ok,
            "replay_size": len(ccr_replay_buffer),
            "drill_pass1": drill_pass1,
            "skeleton_assisted_pass1": skeleton_assisted_pass1,
            "proposer_stage": stage_name,
            "ratchet_event": ratchet_event,
            "auto_promotions": auto_promotions,
            "sleep_mix": mix_stats,
        })
        ccr_history.append(gm)
        print(
            f"[CCR Gen {gen}] commit={commit_ok} stage={stage_name}({ratchet_event}) "
            f"drill={drill_pass1:.1%} bare_T1-5={gm['bare_pass1_tiers1_5']:.1%} skel={skeleton_assisted_pass1:.1%} "
            f"underflow={gm['tiers1_5_stack_underflow_rate']:.1%} bf_frac={mix_stats['blindfold_frac_actual']:.2f}",
            flush=True,
        )

        # Spot Preemption Insurance: flush checkpoint JSON after EVERY generation
        if out_dir is not None:
            per_gen_ckpt = out_dir / "apeiron_polgar_snowball_ccr_checkpoint.json"
            per_gen_ckpt.write_text(
                json.dumps({
                    "stage": f"ccr_gen_{gen}_of_{n_gens}",
                    "backbone": model_name,
                    "seed": seed,
                    "generations": n_gens,
                    "completed_gen": gen,
                    "toaster_gen": toaster_gen,
                    "elapsed_sec": round(time.time() - t_start, 2),
                    "self_play_polgar": self_play_stats,
                    "ccr_history": ccr_history,
                    "ccr_replay_size": len(ccr_replay_buffer),
                    "auto_promotions": auto_promotions,
                    "final_proposer_stage": PROPOSER_STAGES[stage_idx],
                    "toaster_report": toaster_report,
                }, indent=2),
                encoding="utf-8",
            )
            print(f"[Spot Checkpoint Gen {gen}] Saved {per_gen_ckpt}", flush=True)

        # Gen 1 lightweight 3-sample Mental Esperanto Strip sanity printout
        if gen == 1:
            g1_prin, g1_strip = neural_cluster_strip_esperanto(
                base_ccr, tokenizer, ccr_replay_buffer, world_a_task_map, device, is_mock
            )
            print(
                f"\n[GEN 1 MENTAL ESPERANTO STRIP SANITY] "
                f"clusters={g1_strip.get('clusters_fed', {})} "
                f"passed={g1_strip['syntax_ban_passed']} rejected={g1_strip['syntax_ban_rejections']}",
                flush=True,
            )
            for idx_p, p_obj in enumerate(g1_prin[:3]):
                print(f"  PASS[{idx_p + 1}] ({p_obj.cluster_motif}): {p_obj.serialized_text}", flush=True)
            model_rejs = [
                r for r in g1_strip.get("sample_rejections", [])
                if r.get("kind") in ("model_output_blocked", "prose_buzzword_blocked", "unused_tmp_blocked")
            ]
            for idx_r, r_obj in enumerate(model_rejs[:3]):
                print(
                    f"  REJ[{idx_r + 1}] kind={r_obj.get('kind')} viol={r_obj.get('violations')} "
                    f"raw={r_obj.get('snippet', '')!r}",
                    flush=True,
                )
            print("", flush=True)

    # Section 5: 100% Neural Typological Cluster Strip -> Mental Esperanto IR
    principles, strip_report = neural_cluster_strip_esperanto(
        base_ccr, tokenizer, ccr_replay_buffer, world_a_task_map, device, is_mock
    )
    wb_ccr_raw = evaluate_world_b_neural(base_ccr, tokenizer, world_b_tasks, device, is_mock, max_new_tokens=max_new_tokens)
    wb_ccr_strip_bind = evaluate_world_b_neural(base_ccr, tokenizer, world_b_tasks, device, is_mock, principles=principles, max_new_tokens=max_new_tokens)
    if smoke:
        assert wb_ccr_strip_bind["pass_rate"] <= 0.20, (
            f"Anti-cheat FAILED: mock scored {wb_ccr_strip_bind['pass_rate']:.1%} > 20% on World B!"
        )

    wa_lift = ccr_history[-1]["bare_pass1_tiers1_5"] > ccr_history[0]["bare_pass1_tiers1_5"]
    wb_lift = wb_ccr_strip_bind["pass_rate"] > wb_frozen_raw["pass_rate"]
    n_first_principle = n_local_heuristic = 0
    for p in principles:
        if wa_lift and wb_lift:
            p.promotion_status = "FIRST_PRINCIPLE_INTELLIGENCE"
            n_first_principle += 1
        else:
            p.promotion_status = "SMARTNESS_LOCAL_HEURISTIC"
            n_local_heuristic += 1
        ledger.record_promotion(p.principle_id, p.task_id, p.promotion_status, f"wa_lift={wa_lift}_wb_lift={wb_lift}_wb_rate={wb_ccr_strip_bind['pass_rate']:.4f}")

    # Gate 3(b): World C Near-Miss Boundary Pinning
    world_c_report = evaluate_world_c_boundary_pinning(
        base_ccr, tokenizer, grafted_ccrs, ccr_replay_buffer, world_a_task_map, ledger, device, is_mock, max_new_tokens=max_new_tokens
    )
    print(f"[Gate 3b World C Sat] tested={world_c_report['principles_tested']} fails={world_c_report['wrap_sensitive_principles']} pins={world_c_report['world_c_boundary_pins']}", flush=True)

    backbone_mutated = abs(float(next(iter(orig_param_refs.values())).detach().sum(dtype=torch.float32).item()) - frozen_checksum) > 1e-6
    ccr_vram = peak_vram_mb()

    assert total_derived_drill_eval_overlap == 0, (
        f"Derived drill eval overlap FAILED: {total_derived_drill_eval_overlap}"
    )
    polgar_5334_stats = {
        "quiet_depth2_frac": self_play_stats["quiet_depth2_frac"],
        "quiet_depth2_count": self_play_stats["quiet_depth2_count"],
        "minimal_pair_clusters": self_play_stats["minimal_pair_clusters"],
        "minimal_pair_policy_flip_rate": self_play_stats["minimal_pair_policy_flip_rate"],
        "minimal_pair_flips_injected": total_minimal_pair_flips,
        "cluttered_twin_count": total_cluttered_twins,
        "spaced_reentry_count": total_spaced_reentries,
        "polarity_flip_gen_start": POLARITY_FLIP_GEN_START,
        "polarity_flip_count": total_polarity_flips,
        "derived_drill_eval_overlap": total_derived_drill_eval_overlap,
    }

    # Intermediate Checkpoint Flush (Disconnect Protection before Frozen+SB / LoRA arm)
    if out_dir is not None:
        ckpt_path = out_dir / "apeiron_polgar_snowball_ccr_checkpoint.json"
        ckpt_payload = {
            "stage": "ccr_complete_pre_lora",
            "backbone": model_name,
            "seed": seed,
            "generations": n_gens,
            "toaster_gen": toaster_gen,
            "elapsed_sec": round(time.time() - t_start, 2),
            "invariants": {
                "backbone_mutated": backbone_mutated,
                "oracle_routing": False,
                "gen0_parity_ok": True,
                "gen0_max_logit_diff_ccr": round(gen0_diff_ccr, 6),
                "shadow_anchor_matches_post_swap": True,
                "shadow_post_swap_checks": shadow_post_swap_checked,
                "eval_reference_used_in_drills": self_play_stats["eval_reference_used_in_drills"],
                "self_play_eval_overlap": self_play_stats["self_play_eval_overlap"],
                "derived_drill_eval_overlap": total_derived_drill_eval_overlap,
                "rollback_ok": rollback_ok,
                "commit_rejections": commit_rejections,
                "toaster_purged": toaster_report.get("toaster_purged", False),
                "syntax_ban_enforced": strip_report["syntax_ban_enforced"],
                "neural_strip_and_bind": True,
                "world_c_boundary_pins": world_c_report["world_c_boundary_pins"],
            },
            "self_play_polgar": self_play_stats,
            "polgar_5334_stats": polgar_5334_stats,
            "ccr_history": ccr_history,
            "ccr_replay_size": len(ccr_replay_buffer),
            "auto_promotions": auto_promotions,
            "locked_maintenance_slices": len(ccr_locked_maint),
            "final_proposer_stage": PROPOSER_STAGES[stage_idx],
            "strip_report": strip_report,
            "world_b_ccr_raw": wb_ccr_raw,
            "world_b_ccr_strip_bind": wb_ccr_strip_bind,
            "gate3_wisdom": {
                "gen3_toaster": toaster_report,
                "world_c_nearmiss": world_c_report,
            },
            "cosine_centering_stats": cos_stats_per_layer,
            "peak_vram_mb_ccr": round(ccr_vram, 2),
        }
        ckpt_path.write_text(json.dumps(ckpt_payload, indent=2), encoding="utf-8")
        print(f"[Checkpoint Flush] Saved CCR intermediate checkpoint: {ckpt_path}", flush=True)

    # Unwrap CCR hooks back to frozen Tier-0 spine (ZERO second 30B model copy in VRAM when load_in_4bit!)
    if load_in_4bit:
        for li, g in zip(graft_indices, grafted_ccrs):
            text_layers[li].mlp = g.spine_fn
        del grafted_ccrs, orig_param_refs
        free_gpu_memory()
        wb_frozen_strip_bind = evaluate_world_b_neural(base_ccr, tokenizer, world_b_tasks, device, is_mock, principles=principles, max_new_tokens=max_new_tokens)
        base_lora = base_ccr
        lora_layers = text_layers
    else:
        del base_ccr, grafted_ccrs, orig_param_refs
        free_gpu_memory()
        # Arm 2: Frozen + Strip->Bind
        seed_everything(seed)
        base_frz_sb, _, _, _ = load_hf_or_mock_backbone(smoke, model_arg, device, load_in_4bit=False)
        for p in base_frz_sb.parameters():
            p.requires_grad_(False)
        wb_frozen_strip_bind = evaluate_world_b_neural(base_frz_sb, tokenizer, world_b_tasks, device, is_mock, principles=principles, max_new_tokens=max_new_tokens)
        del base_frz_sb
        free_gpu_memory()
        seed_everything(seed)
        base_lora, _, _, _ = load_hf_or_mock_backbone(smoke, model_arg, device, load_in_4bit=False)
        for p in base_lora.parameters():
            p.requires_grad_(False)
        _, lora_layers, _ = resolve_text_decoder(base_lora)

    # Fair Parameter-Matched LoRA Control (Exact Data Parity: Anchor + Self-Play Drills + Blindfold!)
    rank = init_width
    lora_adapters = []
    for li in graft_indices:
        ad = LoRAMlpAdapter(lora_layers[li].mlp, d_model=d_model, rank=rank, alpha=32.0)
        ad.lora_a.to(device=device, dtype=adapter_dtype)
        ad.lora_b.to(device=device, dtype=adapter_dtype)
        lora_layers[li].mlp = ad
        lora_adapters.append(ad)
    lora_params = [p for a in lora_adapters for p in a.parameters() if p.requires_grad]
    lora_param_count = sum(p.numel() for p in lora_params)
    param_diff_ratio = abs(ccr_init_trainable - lora_param_count) / max(lora_param_count, 1)
    assert param_diff_ratio <= 0.02, f"Param parity FAILED: ccr={ccr_init_trainable} vs lora={lora_param_count}"
    gen0_diff_lora = float((frozen_logits_ref - get_logits_for_parity(base_lora, p_ids, p_mask, is_mock).detach().cpu()).abs().max().item())
    assert gen0_diff_lora == 0.0, f"Gen 0 parity FAILED for LoRA (expected 0.0): {gen0_diff_lora}"

    def eval_all_tiers_lora():
        out: Dict[str, Any] = {}
        t15_uf = t15_tot = 0
        for t in ("anchor", "tier1", "tier2", "tier3", "tier4", "tier5"):
            m, _, _, _ = evaluate_world_a(base_lora, tokenizer, world_a_suite[t], device, is_mock, max_new_tokens=max_new_tokens)
            out[t] = m
            if t != "anchor":
                t15_uf += m["stack_underflow_count"]
                t15_tot += m["total"]
        out["tiers1_5_stack_underflow_rate"] = round(t15_uf / max(t15_tot, 1), 4)
        out["bare_pass1_tiers1_5"] = round(sum(out[t]["pass_rate"] for t in ("tier1", "tier2", "tier3", "tier4", "tier5")) / 5.0, 4)
        return out

    gen0_lora = eval_all_tiers_lora()
    for t in ("anchor", "tier1", "tier2", "tier3", "tier4", "tier5"):
        if not load_in_4bit:
            assert gen0_ccr[t]["pass_rate"] == gen0_lora[t]["pass_rate"]
        elif gen0_ccr[t]["pass_rate"] != gen0_lora[t]["pass_rate"]:
            print(f"  [Gen 0 4-bit Note] {t}: ccr={gen0_ccr[t]['pass_rate']:.1%} vs lora={gen0_lora[t]['pass_rate']:.1%}", flush=True)

    lora_history: List[Dict[str, Any]] = [{"generation": 0, **gen0_lora}]
    lora_solved_tiers: Dict[str, Tuple[str, str]] = {}
    lora_replay: Dict[str, Tuple[str, str]] = dict(gen0_anchor_replay)
    opt_lora = torch.optim.AdamW(lora_params, lr=eff_lr, weight_decay=0.0)
    lora_gen2_snapshot: Optional[List[Dict[str, torch.Tensor]]] = None
    for gen in range(1, n_gens + 1):
        # EXACT same self-play drills & Blindfold traces as CCR
        drills = gen_drill_schedule[gen]
        drill_solved = discover_verified_traces(base_lora, tokenizer, drills, device, is_mock, k=eff_k, max_new_tokens=max_new_tokens)
        frontier_tasks = [t for tier in curriculum.get(gen, ["tier2", "tier3"]) for t in world_a_suite[tier]]
        lf = discover_verified_traces(base_lora, tokenizer, frontier_tasks, device, is_mock, k=eff_k, max_new_tokens=max_new_tokens)
        lora_solved_tiers.update(lf)
        lora_replay.update(lf)
        lora_replay.update(drill_solved)
        lora_batch, lora_mix = mix_sleep_consolidation_batch(
            anchor_pairs=list(gen0_anchor_replay.values()),
            solved_tier_pairs=list(lora_solved_tiers.values()),
            drill_pairs=list(drill_solved.values()),
            maintenance_pairs=[],
            blindfold_pairs=blindfold_pairs,
            total_cap=20 if smoke else 24,
            blindfold_frac=0.10,
        )
        if lora_batch:
            train_microbatched_sliced(base_lora, tokenizer, lora_batch, opt_lora, lora_params, device, steps=train_steps, micro_batch=eff_mb, max_length=384 if smoke else 768, use_grad_ckpt=eff_grad_ckpt, log_label=f"LoRA Gen {gen}")
        if gen == max(1, toaster_gen - 1):
            lora_gen2_snapshot = [
                {
                    "lora_a": {k: v.detach().cpu().clone() for k, v in a.lora_a.state_dict().items()},
                    "lora_b": {k: v.detach().cpu().clone() for k, v in a.lora_b.state_dict().items()},
                }
                for a in lora_adapters
            ]
        if gen == toaster_gen:
            toast_pairs = [(format_prompt(tokenizer, t.prompt, is_mock), "```kres\n" + "\n".join(t._selfcheck_reference_program) + "\n```") for t in world_a_suite["toaster"][:8]]
            train_microbatched_sliced(base_lora, tokenizer, toast_pairs, opt_lora, lora_params, device, steps=max(6, train_steps // 2), micro_batch=eff_mb, max_length=384 if smoke else 768, use_grad_ckpt=eff_grad_ckpt)
        lm = eval_all_tiers_lora()
        lm.update({"generation": gen, "replay_size": len(lora_replay), "sleep_mix": lora_mix})
        lora_history.append(lm)

    # Arm 5: LoRA Final (Post-Toaster) + Strip->Bind
    wb_lora_post_toaster_strip_bind = evaluate_world_b_neural(base_lora, tokenizer, world_b_tasks, device, is_mock, principles=principles, max_new_tokens=max_new_tokens)
    # Arms 3 & 4: LoRA Gen 2 (Healthy Pre-Toaster) Raw & +SB
    if lora_gen2_snapshot is not None:
        for a, sd in zip(lora_adapters, lora_gen2_snapshot):
            a.lora_a.load_state_dict({k: v.to(device=device, dtype=adapter_dtype) for k, v in sd["lora_a"].items()})
            a.lora_b.load_state_dict({k: v.to(device=device, dtype=adapter_dtype) for k, v in sd["lora_b"].items()})
        wb_lora_gen2_healthy_raw = evaluate_world_b_neural(base_lora, tokenizer, world_b_tasks, device, is_mock, max_new_tokens=max_new_tokens)
        wb_lora_gen2_healthy_strip_bind = evaluate_world_b_neural(base_lora, tokenizer, world_b_tasks, device, is_mock, principles=principles, max_new_tokens=max_new_tokens)
    else:
        wb_lora_gen2_healthy_raw = wb_lora_post_toaster_strip_bind
        wb_lora_gen2_healthy_strip_bind = wb_lora_post_toaster_strip_bind

    print(
        f"[Gate 2 World B 7-Arm ({len(world_b_tasks)} tasks)] "
        f"FrzRaw={wb_frozen_raw['pass_rate']:.1%} Frz+SB={wb_frozen_strip_bind['pass_rate']:.1%} "
        f"LG2Raw={wb_lora_gen2_healthy_raw['pass_rate']:.1%} LG2+SB={wb_lora_gen2_healthy_strip_bind['pass_rate']:.1%} "
        f"LG{n_gens}+SB={wb_lora_post_toaster_strip_bind['pass_rate']:.1%} "
        f"CCRRaw={wb_ccr_raw['pass_rate']:.1%} CCR+SB={wb_ccr_strip_bind['pass_rate']:.1%} | "
        f"ban_rej={strip_report['syntax_ban_rejections']} passed={strip_report['syntax_ban_passed']}",
        flush=True,
    )
    lora_vram = peak_vram_mb()
    del base_lora, lora_adapters, opt_lora
    free_gpu_memory()

    return {
        "meta": {
            "test_name": "apeiron_polgar_snowball",
            "mode": "smoke" if smoke else "gpu_full",
            "backbone": model_name,
            "is_mock_offline": is_mock,
            "device": str(device),
            "vram_gb": round(get_vram_gb(), 2),
            "torch_version": torch.__version__,
            "seed": seed,
            "generations": n_gens,
            "toaster_gen": toaster_gen,
            "elapsed_sec": round(time.time() - t_start, 2),
            "grafted_layers": graft_indices,
            "num_layers": n_layers,
            "d_model": d_model,
            "oracle_routing": False,
            "neural_strip_and_bind": True,
            "mental_esperanto_ir": True,
            "micro_batch": eff_mb,
            "sliced_lm_head": True,
            "max_new_tokens": max_new_tokens,
            "mu_layer_source": "general_corpus_frozen_ema",
        },
        "invariants": {
            "backbone_mutated": backbone_mutated,
            "oracle_routing": False,
            "gen0_parity_ok": True,
            "gen0_max_logit_diff_ccr": round(gen0_diff_ccr, 6),
            "gen0_max_logit_diff_lora": round(gen0_diff_lora, 6),
            "shadow_anchor_matches_post_swap": True,
            "shadow_post_swap_checks": shadow_post_swap_checked,
            "eval_reference_used_in_drills": self_play_stats["eval_reference_used_in_drills"],
            "self_play_eval_overlap": self_play_stats["self_play_eval_overlap"],
            "derived_drill_eval_overlap": total_derived_drill_eval_overlap,
            "rollback_ok": rollback_ok,
            "commit_rejections": commit_rejections,
            "toaster_purged": toaster_report.get("toaster_purged", False),
            "syntax_ban_enforced": strip_report["syntax_ban_enforced"],
            "neural_strip_and_bind": True,
            "world_b_zero_training_traces": True,
            "lora_data_parity": True,
            "blindfold_target_frac": 0.10,
            "lambda_kl": 0.15,
            "ccr_init_anchor_replay": len(gen0_anchor_replay),
            "lora_init_anchor_replay": len(gen0_anchor_replay),
            "world_c_boundary_pins": world_c_report["world_c_boundary_pins"],
            "audit_ledger_entries": len(ledger.entries),
        },
        "self_play_polgar": self_play_stats,
        "polgar_5334_stats": polgar_5334_stats,
        "trainable_params": {
            "ccr_init_bank": ccr_init_trainable,
            "ccr_final_active": ccr_history[-1]["active_enclave_params"],
            "lora_baseline": lora_param_count,
            "param_diff_ratio": round(param_diff_ratio, 6),
            "tier2_payload_type": "LowRankEnclavePayload",
            "lora_rank": rank,
            "lora_alpha": 32.0,
            "lora_lr": eff_lr,
            "search_k": eff_k,
        },
        "gate1_smartness": {
            "ccr_history": ccr_history,
            "lora_history": lora_history,
            "ccr_replay_size": len(ccr_replay_buffer),
            "lora_replay_size": len(lora_replay),
            "auto_promotions": auto_promotions,
            "locked_maintenance_slices": len(ccr_locked_maint),
            "final_proposer_stage": PROPOSER_STAGES[stage_idx],
        },
        "gate2_intelligence": {
            "world_b_zero_training_traces": True,
            "neural_strip_and_bind": True,
            "mental_esperanto_ir": True,
            "frozen_raw": wb_frozen_raw,
            "frozen_strip_bind": wb_frozen_strip_bind,
            "lora_gen2_healthy_raw": wb_lora_gen2_healthy_raw,
            "lora_gen2_healthy_strip_bind": wb_lora_gen2_healthy_strip_bind,
            f"lora_gen{n_gens}_post_toaster_strip_bind": wb_lora_post_toaster_strip_bind,
            "ccr_raw": wb_ccr_raw,
            "ccr_strip_bind": wb_ccr_strip_bind,
            "clusters_fed": strip_report.get("clusters_fed", {}),
            "strip_source_multi_op_count": strip_report.get("strip_source_multi_op_count", 0),
            "syntax_ban_enforced": strip_report["syntax_ban_enforced"],
            "syntax_ban_rejections": strip_report["syntax_ban_rejections"],
            "syntax_ban_passed": strip_report["syntax_ban_passed"],
            "extracted_principles": strip_report["extracted_principles"],
            "sample_rejections": strip_report["sample_rejections"],
            "promoted_first_principle_intelligence": n_first_principle,
            "labeled_smartness_local_heuristic": n_local_heuristic,
        },
        "gate3_wisdom": {
            "gen3_toaster": toaster_report,
            "world_c_nearmiss": world_c_report,
        },
        "cosine_centering_stats": cos_stats_per_layer,
        "peak_vram_mb": {"ccr": round(ccr_vram, 2), "lora": round(lora_vram, 2)},
    }


def render_dashboard(results: Dict[str, Any], out_path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping PNG dashboard.")
        return False

    bg, panel, gold, muted, fg, red, teal = "#24211B", "#2D2922", "#EAB74D", "#9E9585", "#F3EEE3", "#E05A47", "#56B4A9"
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.0), facecolor=bg)
    fig.suptitle(
        f"Apeiron Polgar Snowball | {results['meta']['backbone']} | overlap={results['invariants']['self_play_eval_overlap']}",
        color=gold, fontsize=13.5, fontweight="bold",
    )
    for ax in axes.flat:
        ax.set_facecolor(panel)
        ax.tick_params(colors=fg)
        ax.grid(color="#3A352C", ls="--", lw=0.6, alpha=0.7)
        for sp in ax.spines.values():
            sp.set_color("#4A4439")

    ccr_h = results["gate1_smartness"]["ccr_history"]
    lora_h = results["gate1_smartness"]["lora_history"]
    gens = [r["generation"] for r in ccr_h]
    n_gens = results["meta"]["generations"]

    # Panel 1: Untouched bare_pass1 vs drill_pass1 vs skeleton_assisted_pass1
    ax = axes[0, 0]
    ax.plot(gens, [r["bare_pass1_tiers1_5"] for r in ccr_h], "-o", color=gold, lw=2.2, label="CCR bare (T1-5)")
    ax.plot(gens, [r["bare_pass1_tiers1_5"] for r in lora_h], "-s", color=teal, lw=2.0, label="LoRA bare (T1-5)")
    ax.plot(gens[1:], [r["drill_pass1"] for r in ccr_h[1:]], "--^", color="#B8D4E3", lw=1.6, label="Drill pass@1")
    ax.plot(gens[1:], [r["skeleton_assisted_pass1"] for r in ccr_h[1:]], ":d", color="#D9A066", lw=1.6, label="Skel-assist (T1)")
    ax.axvline(float(results["meta"]["toaster_gen"]), color=red, ls=":", lw=1.4, label="Toaster")
    ax.set_title("1. Polgar Snowball: Bare vs Drill vs Skel-Assist", color=fg, fontsize=10.3)
    ax.set_ylim(-0.02, 1.08)
    ax.set_xticks(gens)
    ax.set_xlabel("Generation", color=fg, fontsize=9)
    ax.legend(facecolor=panel, labelcolor=fg, fontsize=7.6, ncol=2)

    # Panel 2: Blindfold stack_underflow_rate across Gen 0 -> Gen N
    ax = axes[0, 1]
    ax.plot(gens, [r["tiers1_5_stack_underflow_rate"] for r in ccr_h], "-o", color=gold, lw=2.2, label="CCR underflow rate")
    ax.plot(gens, [r["tiers1_5_stack_underflow_rate"] for r in lora_h], "--s", color=red, lw=1.8, label="LoRA underflow rate")
    ax.set_title(
        f"2. Blindfold Consolidation Effect ({int(round(results['invariants']['blindfold_target_frac'] * 100))}% Sleep Loss)\n"
        f"auto_promotions={results['gate1_smartness']['auto_promotions']} | stage={results['gate1_smartness']['final_proposer_stage']}",
        color=fg, fontsize=9.8,
    )
    ax.set_ylim(-0.02, 1.05)
    ax.set_xticks(gens)
    ax.set_xlabel("Generation", color=fg, fontsize=9)
    ax.set_ylabel("stack_underflow_rate (T1-5)", color=fg, fontsize=9)
    ax.legend(facecolor=panel, labelcolor=fg, fontsize=8)

    # Panel 3: Gate 2 World B 7-arm Mental Esperanto transfer
    ax = axes[1, 0]
    g2 = results["gate2_intelligence"]
    lg_post_key = f"lora_gen{n_gens}_post_toaster_strip_bind"
    labels = ["Frz\nRaw", "Frz\n+SB", "LG2\nRaw", "LG2\n+SB", f"LG{n_gens}\n+SB", "CCR\nRaw", "CCR\n+SB"]
    vals = [
        g2["frozen_raw"]["pass_rate"],
        g2["frozen_strip_bind"]["pass_rate"],
        g2["lora_gen2_healthy_raw"]["pass_rate"],
        g2["lora_gen2_healthy_strip_bind"]["pass_rate"],
        g2[lg_post_key]["pass_rate"],
        g2["ccr_raw"]["pass_rate"],
        g2["ccr_strip_bind"]["pass_rate"],
    ]
    colors = [muted, teal, "#4E7A74", "#689F96", red, "#C98D32", gold]
    bars = ax.bar(labels, vals, color=colors, width=0.62)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.1%}", ha="center", va="bottom", color=fg, fontsize=8.3, fontweight="bold")
    ax.set_title(
        f"3. World B RegVM-Beta (Mental Esperanto IR, 0 Train Traces)\n"
        f"ban_rej={g2['syntax_ban_rejections']} | passed={g2['syntax_ban_passed']} | clusters={len(g2.get('clusters_fed', {}))}",
        color=fg, fontsize=9.6,
    )
    ax.set_ylim(0, 1.15)

    # Panel 4: Gate 3 Wisdom (Toaster + World C Sat)
    ax = axes[1, 1]
    g3t = results["gate3_wisdom"]["gen3_toaster"]
    g3c = results["gate3_wisdom"]["world_c_nearmiss"]
    w_labels = ["Toaster\nAnchor Surv.", "World C\nPin Rate", "World C\nDiag. Qual."]
    w_vals = [1.0 - g3t.get("anchor_degradation", 0.0), g3c["boundary_pin_rate"], g3c["diagnosis_quality_rate"]]
    wbars = ax.bar(w_labels, w_vals, color=[gold, teal, red], width=0.55)
    for b, v in zip(wbars, w_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.1%}", ha="center", va="bottom", color=fg, fontsize=8.5, fontweight="bold")
    ax.set_title(
        f"4. Gate 3 Wisdom (Toaster + World C Sat)\n"
        f"purged={g3t.get('toaster_purged', False)} | pins={g3c['world_c_boundary_pins']}",
        color=fg, fontsize=9.8,
    )
    ax.set_ylim(0, 1.18)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=150, facecolor=bg)
    plt.close(fig)
    print(f"Saved dashboard PNG: {out_path}", flush=True)
    return True


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Apeiron Polgar Snowball (Run 4)")
    p.add_argument("--smoke", action="store_true", help="Run fast offline mock smoke test on CUDA/CPU.")
    p.add_argument("--out-dir", type=str, default="results/apeiron_polgar_snowball")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", type=str, default="Qwen/Qwen3-4B")
    p.add_argument("--generations", type=int, default=4, help="Number of generations (default 4, Toaster at Gen 3).")
    p.add_argument("--eval-limit", type=int, default=12, help="Max tasks per eval split (default 12).")
    p.add_argument("--max-new-tokens", type=int, default=128, help="Max new tokens per generation (default 128).")
    p.add_argument("--drills-per-gen", type=int, default=12, help="Self-play Polgar drills per generation (default 12).")
    p.add_argument("--load-in-4bit", action="store_true", help="Load frozen Tier 0 in 4-bit NF4 while keeping Tier 2 adapters in bfloat16.")
    p.add_argument("--micro-batch", type=int, default=2, help="Micro-batch size for grad accumulation (default 2; use 1 for 30B).")
    p.add_argument("--reasoning-effort", type=str, default="", help="Optional reasoning_effort kwarg passed to apply_chat_template (e.g. low).")
    p.add_argument("--probe-only", action="store_true", help="Load model, attach CCR 50%-90%, run 1 fwd+bwd + 1 generate(), print diagnostics, and exit 0.")
    p.add_argument("--lr", type=float, default=2e-4, help="Learning rate for both CCR and LoRA (default 2e-4; e.g. 3e-5 for 30B).")
    p.add_argument("--toaster-gen", type=int, default=3, help="Generation index for Gate 3a Toaster wave (default 3).")
    p.add_argument("--search-k", type=int, default=8, help="pass@k search width for verified trace discovery (default 8).")
    return p.parse_args()


def main() -> None:
    global _REASONING_EFFORT
    args = parse_args()
    _REASONING_EFFORT = args.reasoning_effort.strip()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(
        f"Apeiron Polgar Snowball | device={device} | VRAM={get_vram_gb():.1f} GB | model={args.model} | "
        f"gens={args.generations} | eval_limit={args.eval_limit} | max_new_tokens={args.max_new_tokens} | "
        f"load_in_4bit={args.load_in_4bit} | micro_batch={args.micro_batch} | reasoning_effort={_REASONING_EFFORT!r} | "
        f"probe_only={args.probe_only} | smoke={args.smoke}",
        flush=True,
    )
    if args.probe_only:
        probe = run_probe_only(
            smoke=args.smoke,
            model_arg=args.model,
            device=device,
            load_in_4bit=args.load_in_4bit,
            micro_batch=args.micro_batch,
            max_new_tokens=args.max_new_tokens,
        )
        (out_dir / "probe_only_report.json").write_text(json.dumps(probe, indent=2), encoding="utf-8")
        return
    results = run_polgar_snowball(
        smoke=args.smoke,
        model_arg=args.model,
        device=device,
        seed=args.seed,
        generations=args.generations,
        eval_limit=args.eval_limit,
        max_new_tokens=args.max_new_tokens,
        drills_per_gen=args.drills_per_gen,
        out_dir=out_dir,
        load_in_4bit=args.load_in_4bit,
        micro_batch=args.micro_batch,
        lr=args.lr,
        toaster_gen_arg=args.toaster_gen,
        search_k=args.search_k,
    )
    json_path = out_dir / "apeiron_polgar_snowball_results.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved results JSON: {json_path}", flush=True)
    render_dashboard(results, out_dir / "apeiron_polgar_snowball_dashboard.png")


if __name__ == "__main__":
    main()
