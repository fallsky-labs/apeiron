#!/usr/bin/env python3
"""
Masonry-LM vs Flat Byte Transformer Bakeoff (strict bits-per-byte evaluation).

Evaluates both models strictly in bits-per-byte (BPB = total_nll_nats / (total_bytes * ln(2)))
over identical raw UTF-8 byte streams so tokenization cannot game the metric.

Key components:
  1. Deterministic Python Masonry Lattice Compiler over raw UTF-8 bytes 0..255:
     - Pink spans: word / punctuation boundaries partitioning [0, N)
     - Blue bridges: staggered interlocking spans (PMI < tau -> tight straddle across
       word crack; PMI >= tau -> wide multi-word bridge) with hard invariant c_{k+1} < d_k
     - Green frames: sentence-level macro-scaffold spans
  2. Strictly matched-parameter Control (FlatByteTransformer) and Treatment (MasonryLM)
     with assert |P_masonry - P_control| / P_control <= 0.05
  3. Dual-mode MasonryLM sharing weights across:
     - mode="causal": byte t only attends to/receives messages from Pinks, Blues, and
       running Green prefix states whose dep_end <= t (verified by exact 0.0 leak check)
     - mode="bidirectional": full multi-tick negotiation for L_seam, L_bridge, and Test 3
  4. Coupled objective:
       L = L_byte + lambda_seam * L_seam + lambda_bridge * L_bridge + lambda_var * L_anti_collapse
  5. Three falsifiable kill-criteria tests:
     - Test 1 (Sample Efficiency): Masonry reaches Control final val BPB in <= 75% bytes
     - Test 2 (OOD Composition): Held-out novel phrase/syntax combos & longer sentences + infill
     - Test 3 (Local Strain Localization): Mid-sentence 1-word perturbation seam Delta shift ratio
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import os
import random
import re
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:  # pragma: no cover - handled gracefully for pure-Python checks
    HAS_TORCH = False


# =============================================================================
# 1. Deterministic Masonry Lattice Compiler (pure Python over raw UTF-8 bytes)
# =============================================================================

@dataclass(frozen=True)
class PinkSpan:
    """Word or punctuation boundary span covering raw byte range [start, end)."""
    start: int
    end: int
    is_punct: bool


@dataclass(frozen=True)
class BlueSpan:
    """
    Staggered interlocking bridge covering raw byte range [start, end) (c_k, d_k).

    Attributes:
      start, end: byte coordinates [c_k, d_k)
      pink_start, pink_end: contiguous overlapping Pink index range [pink_start, pink_end)
      green_idx: enclosing Green sentence frame index
      is_wide: True if PMI >= tau (wide multi-word bridge), False if tight crack straddle
      dep_end: exclusive byte index of the rightmost byte inspected to form this Blue
               (existence, span, and content). In causal mode, byte t may ONLY observe
               this Blue when dep_end <= t (guarantees 0.0 future leakage!).
    """
    start: int
    end: int
    pink_start: int
    pink_end: int
    green_idx: int
    is_wide: bool
    dep_end: int


@dataclass(frozen=True)
class GreenSpan:
    """Sentence-level macro-scaffold span covering [start, end) and Blues [blue_start, blue_end)."""
    start: int
    end: int
    pink_start: int
    pink_end: int
    blue_start: int
    blue_end: int


@dataclass
class MasonryLattice:
    length: int
    pinks: List[PinkSpan]
    blues: List[BlueSpan]
    greens: List[GreenSpan]
    # Seam pairs (k, k+1) within the same Green frame
    seams: List[Tuple[int, int]]
    # Blue-Pink incidence with relative role: 0=left-edge, 1=core, 2=right-edge
    bp_blue: List[int]
    bp_pink: List[int]
    bp_role: List[int]


_HYPHEN_AS_WORD = False


def _is_ws_byte(b: int) -> bool:
    return b in (9, 10, 11, 12, 13, 32)


def _is_word_byte(b: int) -> bool:
    # ASCII alphanumeric, underscore, optional hyphen (for Kres kebab-case), or UTF-8 multibyte (>= 0x80)
    return (
        (48 <= b <= 57)
        or (65 <= b <= 90)
        or (97 <= b <= 122)
        or b == 95
        or (_HYPHEN_AS_WORD and b == 45)
        or b >= 128
    )


def _is_sent_end_byte(b: int) -> bool:
    return b in (46, 33, 63, 10)  # '.', '!', '?', '\n'


def _normalize_pink_key(raw: bytes, span: PinkSpan) -> bytes:
    return raw[span.start:span.end].strip().lower()


def _pink_mid_lo(p: PinkSpan) -> int:
    """Left anchor strictly inside Pink p such that mid_lo(p) < mid_hi(p) for all len >= 1."""
    L = p.end - p.start
    if L <= 3:
        return p.start
    return min(p.end - 1, (p.start + p.end) // 2 - max(1, L // 4))


def _pink_mid_hi(p: PinkSpan) -> int:
    """Right anchor strictly inside Pink p such that mid_lo(p) < mid_hi(p) for all len >= 1."""
    L = p.end - p.start
    if L <= 3:
        return p.end
    return max(p.start + 1, (p.start + p.end) // 2 + max(1, L // 4))


def segment_pinks(raw: bytes) -> List[PinkSpan]:
    """
    Deterministic Pink partition over [0, len(raw)).

    Splits on word / punctuation boundaries and attaches trailing ASCII spaces/tabs
    to the preceding Pink (so every Pink boundary corresponds to a real word or
    punctuation crack). Leading whitespace at byte 0 is attached to the first token.
    Note: knowing Pink p_i ended at p_i.end only inspects byte p_i.end - 1 and p_i.end.
    Therefore, at causal byte position t, Pink p_i is 100% determined iff p_i.end <= t.
    """
    n = len(raw)
    if n == 0:
        return []

    pinks: List[PinkSpan] = []
    i = 0

    # Absorb any leading whitespace into the start of the first span
    lead_start = 0
    while i < n and _is_ws_byte(raw[i]):
        i += 1
    if i == n:
        return [PinkSpan(0, n, is_punct=True)]

    first = True
    while i < n:
        span_start = lead_start if first else i
        first = False
        b = raw[i]
        if _is_word_byte(b):
            is_punct = False
            i += 1
            while i < n and _is_word_byte(raw[i]):
                i += 1
        else:
            is_punct = True
            i += 1
            # Keep repeated identical non-sentence punctuation grouped, split sentence enders
            if not _is_sent_end_byte(b):
                while i < n and (not _is_word_byte(raw[i])) and (not _is_ws_byte(raw[i])) and (not _is_sent_end_byte(raw[i])) and raw[i] == b:
                    i += 1
        # Attach trailing whitespace (except newline, which acts as a sentence break)
        while i < n and _is_ws_byte(raw[i]) and raw[i] != 10:
            i += 1
        pinks.append(PinkSpan(span_start, i, is_punct=is_punct))

    # Sanity partition invariant
    assert pinks[0].start == 0 and pinks[-1].end == n
    for k in range(len(pinks) - 1):
        assert pinks[k].end == pinks[k + 1].start
    return pinks


class PMITable:
    """Empirical Pointwise Mutual Information table fit strictly on training bytes."""

    def __init__(
        self,
        pmi: Dict[Tuple[bytes, bytes], float],
        tau: float = 1.0,
        counts: Optional[Dict[Tuple[bytes, bytes], int]] = None,
    ):
        self.pmi = pmi
        self.tau = tau
        self.counts = counts or {}

    @classmethod
    def fit(cls, raw: bytes, tau: Optional[float] = None, min_count: int = 2) -> "PMITable":
        pinks = segment_pinks(raw)
        if len(pinks) < 2:
            return cls({}, tau=1.0 if tau is None else tau, counts={})

        uni = collections.Counter()
        bi = collections.Counter()
        keys = [_normalize_pink_key(raw, p) for p in pinks]
        for k in keys:
            uni[k] += 1
        n_uni = max(1, len(keys))
        n_bi = max(1, len(keys) - 1)
        for a, b in zip(keys[:-1], keys[1:]):
            bi[(a, b)] += 1

        pmi: Dict[Tuple[bytes, bytes], float] = {}
        counts: Dict[Tuple[bytes, bytes], int] = {}
        vals: List[float] = []
        for (a, b), cab in bi.items():
            if cab < min_count:
                continue
            pab = cab / n_bi
            pa = uni[a] / n_uni
            pb = uni[b] / n_uni
            val = math.log((pab + 1e-12) / (pa * pb + 1e-12))
            pmi[(a, b)] = val
            counts[(a, b)] = int(cab)
            vals.append(val)

        if tau is None:
            # Default tau = 65th percentile of observed PMI so both tight & wide bridges fire
            if vals:
                vals_sorted = sorted(vals)
                tau = vals_sorted[int(0.65 * (len(vals_sorted) - 1))]
            else:
                tau = 1.0
        return cls(pmi, tau=float(tau), counts=counts)

    def score(self, key_a: bytes, key_b: bytes) -> float:
        return self.pmi.get((key_a, key_b), -1e9)

    def top_collocations(self, k: int = 10, min_count: int = 2) -> List[Tuple[str, str, float, int]]:
        items = [
            (score, self.counts.get((a, b), 0), a, b)
            for (a, b), score in self.pmi.items()
            if self.counts.get((a, b), 0) >= min_count and a and b
        ]
        items.sort(key=lambda t: (t[0], t[1]), reverse=True)
        return [
            (a.decode("utf-8", "replace"), b.decode("utf-8", "replace"), float(score), int(cnt))
            for score, cnt, a, b in items[:k]
        ]


def _split_green_pink_ranges(
    raw: bytes,
    pinks: List[PinkSpan],
    max_green_bytes: int = 160,
    max_green_pinks: int = 32,
) -> List[Tuple[int, int]]:
    """
    Partition Pink indices into Green sentence frames.
    Splits immediately after a Pink containing '.', '!', '?', or '\n' (or when length caps hit).
    Causal note: deciding whether Pink p_i closes a Green frame depends ONLY on bytes inside p_i
    (plus p_i's right boundary at p_i.end). So a Green frame start is determined as soon as the
    preceding Pink's end <= t!
    """
    if not pinks:
        return []
    ranges: List[Tuple[int, int]] = []
    g_start = 0
    for idx, p in enumerate(pinks):
        last_byte_region = raw[p.start:p.end].rstrip(b" \t\r")
        is_end = len(last_byte_region) > 0 and _is_sent_end_byte(last_byte_region[-1])
        byte_len = p.end - pinks[g_start].start
        pink_len = idx - g_start + 1
        if is_end or byte_len >= max_green_bytes or pink_len >= max_green_pinks or idx == len(pinks) - 1:
            ranges.append((g_start, idx + 1))
            g_start = idx + 1
    return ranges


def compile_lattice(
    raw: bytes,
    pmi_table: Optional[PMITable] = None,
    max_green_bytes: int = 160,
    max_green_pinks: int = 32,
    verify: bool = True,
) -> MasonryLattice:
    """
    Deterministically compile raw UTF-8 bytes into Pink, Blue, and Green spans.

    Hard invariants (verified when verify=True):
      1. Pinks partition [0, len(raw)) contiguously.
      2. Within every Green frame, consecutive Blues strictly interlock: c_{k+1} < d_k
         and advance monotonically: c_k < c_{k+1}, d_k <= d_{k+1}.
      3. Every Blue's dep_end is >= the exclusive end of EVERY Pink inspected when
         forming that Blue (including its PMI neighbor decision).
    """
    n = len(raw)
    pinks = segment_pinks(raw)
    if not pinks:
        return MasonryLattice(n, [], [], [], [], [], [], [])

    tau = pmi_table.tau if pmi_table is not None else 1.0
    keys = [_normalize_pink_key(raw, p) for p in pinks]
    green_pink_ranges = _split_green_pink_ranges(raw, pinks, max_green_bytes, max_green_pinks)

    blues: List[BlueSpan] = []
    greens: List[GreenSpan] = []
    seams: List[Tuple[int, int]] = []
    bp_blue: List[int] = []
    bp_pink: List[int] = []
    bp_role: List[int] = []

    for g_idx, (gp_s, gp_e) in enumerate(green_pink_ranges):
        b_start_idx = len(blues)
        m = gp_e - gp_s
        if m == 1:
            p0 = pinks[gp_s]
            blues.append(
                BlueSpan(
                    start=p0.start,
                    end=p0.end,
                    pink_start=gp_s,
                    pink_end=gp_e,
                    green_idx=g_idx,
                    is_wide=False,
                    dep_end=p0.end,
                )
            )
        else:
            # Build staggered interlocking bridges left-to-right across [gp_s, gp_e).
            # Every decision at local offset j inspects ONLY (p_j, p_{j+1}), so:
            #   dep_end = p_{j+1}.end  (guaranteed causal dependency bound!).
            # Advance j by 1 always so consecutive Blues ALWAYS share Pink p_{j+1}
            # (strictly guaranteeing c_{k+1} < d_k for every seam k, k+1!).
            #   - PMI < tau  -> tight crack straddle: [mid_lo(p_j), mid_hi(p_{j+1}))
            #   - PMI >= tau -> wide multi-word bridge: [p_j.start, p_{j+1}.end)
            for j in range(gp_s, gp_e - 1):
                pa = pinks[j]
                pb = pinks[j + 1]
                score = pmi_table.score(keys[j], keys[j + 1]) if pmi_table is not None else -1e9
                is_wide = score >= tau
                if is_wide:
                    c_k = pa.start
                    d_k = pb.end
                    p_end_idx = j + 2
                else:
                    c_k = _pink_mid_lo(pa)
                    d_k = _pink_mid_hi(pb)
                    p_end_idx = j + 2
                dep_end = pb.end

                # Guarantee strict interlock c_{k+1} < d_k and forward progress
                if len(blues) > b_start_idx:
                    prev = blues[-1]
                    if c_k >= prev.end:
                        c_k = max(prev.start + 1, prev.end - 1)
                    if c_k <= prev.start and prev.end - prev.start > 1:
                        c_k = prev.start + 1
                    if d_k < prev.end:
                        d_k = prev.end
                    dep_end = max(dep_end, prev.dep_end)

                if d_k <= c_k:
                    d_k = min(n, c_k + 1)

                blues.append(
                    BlueSpan(
                        start=c_k,
                        end=d_k,
                        pink_start=j,
                        pink_end=p_end_idx,
                        green_idx=g_idx,
                        is_wide=is_wide,
                        dep_end=dep_end,
                    )
                )

        b_end_idx = len(blues)
        greens.append(
            GreenSpan(
                start=pinks[gp_s].start,
                end=pinks[gp_e - 1].end,
                pink_start=gp_s,
                pink_end=gp_e,
                blue_start=b_start_idx,
                blue_end=b_end_idx,
            )
        )

        # Register seams & Pink-Blue role incidences
        for k in range(b_start_idx, b_end_idx - 1):
            seams.append((k, k + 1))

        for k in range(b_start_idx, b_end_idx):
            bl = blues[k]
            span_count = bl.pink_end - bl.pink_start
            for p_idx in range(bl.pink_start, bl.pink_end):
                # Relative role embedding: 0=left-edge, 1=core, 2=right-edge
                if span_count == 1:
                    role = 1
                elif p_idx == bl.pink_start:
                    role = 0
                elif p_idx == bl.pink_end - 1:
                    role = 2
                else:
                    role = 1
                bp_blue.append(k)
                bp_pink.append(p_idx)
                bp_role.append(role)

    if verify:
        for g in greens:
            assert g.blue_end >= g.blue_start + 1
            for k in range(g.blue_start, g.blue_end - 1):
                bk = blues[k]
                bk1 = blues[k + 1]
                # HARD INTERLOCK INVARIANT: c_{k+1} < d_k
                assert bk1.start < bk.end, (
                    f"Interlock violated in green {bk.green_idx}: "
                    f"c_{k+1}={bk1.start} >= d_{k}={bk.end}"
                )
                assert bk1.dep_end >= bk.dep_end, (
                    f"Non-monotonic dep_end: {bk.dep_end} -> {bk1.dep_end}"
                )
        for bl in blues:
            assert 0 <= bl.start < bl.end <= n
            assert bl.dep_end >= pinks[bl.pink_end - 1].end

    return MasonryLattice(
        length=n,
        pinks=pinks,
        blues=blues,
        greens=greens,
        seams=seams,
        bp_blue=bp_blue,
        bp_pink=bp_pink,
        bp_role=bp_role,
    )


def verify_pure_python_lattice_causality(pmi_table: PMITable, seed: int = 42) -> Dict[str, object]:
    """Pure-Python causality & interlock verification over randomized byte mutations."""
    rng = random.Random(seed)
    sample = (
        b"The quick brown fox jumps over the lazy dog. "
        b"Neural masonry bridges interlock across word cracks! "
        b"Local strain stays strictly near the perturbed seam.\n"
    )
    lat_base = compile_lattice(sample, pmi_table, verify=True)

    checks = 0
    for t in [12, 25, 44, 60, 88, 120]:
        if t >= len(sample) - 1:
            continue
        vis_pinks_0 = [(p.start, p.end, sample[p.start:p.end]) for p in lat_base.pinks if p.end <= t]
        vis_blues_0 = [
            (b.start, b.end, b.pink_start, b.pink_end, b.is_wide, b.dep_end)
            for b in lat_base.blues
            if b.dep_end <= t
        ]
        # Mutate bytes strictly after t (including t+1, mid-word, space->letter merge, punct)
        for t_prime in [t + 1, min(len(sample) - 1, t + 4), rng.randint(t + 1, len(sample) - 1)]:
            mut = bytearray(sample)
            mut[t_prime] = ord("Z") if mut[t_prime] != ord("Z") else ord(" ")
            lat_mut = compile_lattice(bytes(mut), pmi_table, verify=True)
            vis_pinks_1 = [(p.start, p.end, bytes(mut)[p.start:p.end]) for p in lat_mut.pinks if p.end <= t]
            vis_blues_1 = [
                (b.start, b.end, b.pink_start, b.pink_end, b.is_wide, b.dep_end)
                for b in lat_mut.blues
                if b.dep_end <= t
            ]
            assert vis_pinks_0 == vis_pinks_1, f"Pink causal leak at t={t}, t'={t_prime}"
            assert vis_blues_0 == vis_blues_1, f"Blue causal leak at t={t}, t'={t_prime}"
            checks += 1

    wide_count = sum(1 for b in lat_base.blues if b.is_wide)
    tight_count = len(lat_base.blues) - wide_count
    return {
        "passed": True,
        "mutation_checks": checks,
        "n_pinks": len(lat_base.pinks),
        "n_blues": len(lat_base.blues),
        "n_greens": len(lat_base.greens),
        "n_wide": wide_count,
        "n_tight": tight_count,
        "interlock_verified": True,
    }


# =============================================================================
# 2. Deterministic Corpus Generator (In-Dist, Val, OOD Composition, Infill, Strain)
# =============================================================================

_ADJS = ["cobalt", "amber", "silver", "copper", "crimson", "hollow", "silent", "brittle", "ancient", "frozen", "velvet", "tangled"]
_NOUNS = ["bridge", "beacon", "mirror", "cipher", "engine", "anchor", "prism", "vessel", "harbor", "ladder", "compass", "lantern"]
_VERBS = ["crosses", "guards", "fractures", "carries", "mirrors", "bends", "anchors", "shadows", "measures", "follows", "stabilizes", "unlocks"]
_PREPS = ["beneath", "beyond", "inside", "across", "around", "against", "within", "toward"]
_PLACES = ["archway", "ridge", "corridor", "basin", "tower", "vault", "meadow", "quarry", "terrace", "tunnel"]
_ADVS = ["quietly", "suddenly", "steadily", "sharply", "evenly", "briefly", "deeply", "cleanly"]
_CONJS = ["while", "before", "because", "although", "whereas", "unless"]

# Disjoint OOD word pairs held out completely from training (novel phrase compositions)
_OOD_ADJ_INDICES = [(i, (i + 5) % len(_NOUNS)) for i in range(len(_ADJS))]
_OOD_VERB_PLACE = [(i, (i + 3) % len(_PLACES)) for i in range(len(_VERBS))]

# Same-length perturbation pairs for clean 1-to-1 seam strain localization (Test 3)
_STRAIN_REPLACEMENTS = {
    "bridge": "marble",
    "beacon": "fossil",
    "mirror": "copper",
    "cipher": "dagger",
    "engine": "meadow",
    "anchor": "fabric",
    "vessel": "jacket",
    "harbor": "kettle",
    "ladder": "magnet",
    "cobalt": "wooden",
    "silver": "broken",
    "silent": "bitter",
    "hollow": "purple",
    "crosses": "invents",
    "follows": "punches",
    "carries": "shivers",
    "mirrors": "tangles",
    "anchors": "freezes",
    "shadows": "crumbles"[:7],
}


def _gen_clause(rng: random.Random, ood: bool = False) -> Tuple[str, List[str]]:
    if ood:
        ai, ni = rng.choice(_OOD_ADJ_INDICES)
        vi, pi = rng.choice(_OOD_VERB_PLACE)
        adj, noun, verb, place = _ADJS[ai], _NOUNS[ni], _VERBS[vi], _PLACES[pi]
        # Second noun also from held-out pairing
        ai2, ni2 = rng.choice(_OOD_ADJ_INDICES)
        adj2, noun2 = _ADJS[ai2], _NOUNS[ni2]
    else:
        while True:
            ai, ni = rng.randrange(len(_ADJS)), rng.randrange(len(_NOUNS))
            if (ai, ni) not in _OOD_ADJ_INDICES:
                break
        while True:
            vi, pi = rng.randrange(len(_VERBS)), rng.randrange(len(_PLACES))
            if (vi, pi) not in _OOD_VERB_PLACE:
                break
        while True:
            ai2, ni2 = rng.randrange(len(_ADJS)), rng.randrange(len(_NOUNS))
            if (ai2, ni2) not in _OOD_ADJ_INDICES:
                break
        adj, noun, verb, place = _ADJS[ai], _NOUNS[ni], _VERBS[vi], _PLACES[pi]
        adj2, noun2 = _ADJS[ai2], _NOUNS[ni2]

    prep = rng.choice(_PREPS)
    adv = rng.choice(_ADVS)
    if rng.random() < 0.5:
        words = ["the", adj, noun, adv, verb, "the", adj2, noun2, prep, "the", place]
    else:
        words = ["the", adj, noun, verb, "a", adj2, noun2, prep, "that", place]
    return " ".join(words), words


def build_synthetic_dataset(
    n_train_sentences: int,
    n_val_sentences: int,
    n_ood_sentences: int,
    n_infill: int,
    n_strain: int,
    seed: int = 1234,
    include_repo_docs: bool = True,
) -> Dict[str, object]:
    rng = random.Random(seed)

    def make_sentences(count: int, ood: bool) -> List[str]:
        out: List[str] = []
        for _ in range(count):
            if ood:
                # Longer multi-clause Green scaffolds (2-3 clauses) + novel phrase pairs
                n_clauses = rng.choice([2, 3])
            else:
                # Shorter 1-clause (rarely 2) during training/val
                n_clauses = 1 if rng.random() < 0.85 else 2
            clauses = [_gen_clause(rng, ood=ood)[0] for _ in range(n_clauses)]
            sent = clauses[0].capitalize()
            for cl in clauses[1:]:
                sent += f", {rng.choice(_CONJS)} {cl}"
            sent += rng.choice([".", "!", "."])
            out.append(sent)
        return out

    train_sents = make_sentences(n_train_sentences, ood=False)
    val_sents = make_sentences(n_val_sentences, ood=False)
    ood_sents = make_sentences(n_ood_sentences, ood=True)

    # Optionally mix in real repo docs (read-only) so tokenizer/model sees natural prose too
    repo_root = Path(__file__).resolve().parent.parent
    repo_chunks: List[str] = []
    if include_repo_docs:
        for rel in ["README.md", "docs/RSI_PAPERS.md"]:
            p = repo_root / rel
            if p.exists():
                txt = p.read_text(encoding="utf-8", errors="ignore")
                txt = re.sub(r"\s+", " ", txt).strip()
                if len(txt) > 500:
                    repo_chunks.append(txt[:4000])

    train_text = "\n".join(train_sents) + "\n"
    if repo_chunks:
        # Hold out last 15% of repo prose for validation if included
        combined_repo = " ".join(repo_chunks)
        cut = int(0.85 * len(combined_repo))
        train_text = train_text + "\n" + combined_repo[:cut] + "\n"
        val_text = "\n".join(val_sents) + "\n" + combined_repo[cut:] + "\n"
    else:
        val_text = "\n".join(val_sents) + "\n"
    ood_text = "\n".join(ood_sents) + "\n"

    # Masked-word infill test cases (prefix, target_word, distractors, suffix)
    infill_cases: List[Dict[str, object]] = []
    for s in ood_sents[:n_infill]:
        parts = s.rstrip(".!").split()
        # Pick a noun/verb/adj target mid-sentence
        cands = [(i, w.lower()) for i, w in enumerate(parts) if i >= 2 and i <= len(parts) - 3 and w.lower() in (_NOUNS + _VERBS + _ADJS)]
        if not cands:
            continue
        idx, target = rng.choice(cands)
        pool = _NOUNS if target in _NOUNS else (_VERBS if target in _VERBS else _ADJS)
        distractors = [w for w in pool if w != target]
        rng.shuffle(distractors)
        options = [target] + distractors[:3]
        rng.shuffle(options)
        infill_cases.append({
            "prefix": " ".join(parts[:idx]) + " ",
            "suffix": " " + " ".join(parts[idx + 1:]) + s[-1],
            "target": target,
            "options": options,
        })

    # Local strain perturbation pairs (Test 3): perturb exactly 1 word mid-sentence (same byte len!)
    strain_cases: List[Dict[str, object]] = []
    candidate_pool = val_sents + ood_sents
    for s in candidate_pool:
        if len(strain_cases) >= n_strain:
            break
        words = s.rstrip(".!").split()
        if len(words) < 8:
            continue
        hits = []
        for i in range(3, len(words) - 3):
            wl = words[i].lower()
            if wl in _STRAIN_REPLACEMENTS:
                hits.append((i, wl, _STRAIN_REPLACEMENTS[wl]))
        if not hits:
            continue
        idx, old_w, new_w = hits[len(hits) // 2]
        assert len(old_w) == len(new_w)
        clean = " ".join(words) + s[-1]
        words_pert = list(words)
        words_pert[idx] = new_w
        pert = " ".join(words_pert) + s[-1]
        # Compute exact byte span of perturbed word
        b_start = len((" ".join(words[:idx]) + " ").encode("utf-8"))
        b_end = b_start + len(old_w.encode("utf-8"))
        assert len(clean.encode("utf-8")) == len(pert.encode("utf-8"))
        strain_cases.append({
            "clean": clean,
            "perturbed": pert,
            "word_byte_start": b_start,
            "word_byte_end": b_end,
            "old_word": old_w,
            "new_word": new_w,
        })

    return {
        "train_bytes": train_text.encode("utf-8"),
        "val_bytes": val_text.encode("utf-8"),
        "ood_bytes": ood_text.encode("utf-8"),
        "infill_cases": infill_cases,
        "strain_cases": strain_cases,
    }


def load_corpus_dataset(corpus_path: Path, seq_len: int, seed: int = 1234) -> Dict[str, object]:
    raw = corpus_path.read_bytes()
    n = len(raw)
    if n < seq_len * 4:
        raise ValueError(f"Corpus too small ({n} bytes) for seq_len={seq_len}")
    t_end = int(0.80 * n)
    v_end = int(0.90 * n)
    train_b = raw[:t_end]
    val_b = raw[t_end:v_end]
    ood_b = raw[v_end:]

    # Build generic infill & strain cases from val/ood slice
    rng = random.Random(seed)
    val_text = val_b.decode("utf-8", errors="ignore")
    sents = [ln.strip() for ln in re.split(r"(?<=[.!?])\s+|\n+", val_text) if 35 <= len(ln.strip()) <= 140]
    infill_cases: List[Dict[str, object]] = []
    strain_cases: List[Dict[str, object]] = []
    all_words = sorted({w for s in sents for w in re.findall(r"[a-zA-Z]{5,8}", s)})
    by_len: Dict[int, List[str]] = collections.defaultdict(list)
    for w in all_words:
        by_len[len(w)].append(w)

    for s in sents[:60]:
        tokens = list(re.finditer(r"[a-zA-Z]{5,8}", s))
        if len(tokens) < 4:
            continue
        mid = tokens[len(tokens) // 2]
        w = mid.group(0)
        alts = [x for x in by_len[len(w)] if x.lower() != w.lower()]
        if not alts:
            continue
        if len(strain_cases) < 20:
            rep = rng.choice(alts)
            pert = s[:mid.start()] + rep + s[mid.end():]
            bs = len(s[:mid.start()].encode("utf-8"))
            be = bs + len(w.encode("utf-8"))
            if len(s.encode("utf-8")) == len(pert.encode("utf-8")):
                strain_cases.append({
                    "clean": s, "perturbed": pert,
                    "word_byte_start": bs, "word_byte_end": be,
                    "old_word": w, "new_word": rep,
                })
        if len(infill_cases) < 24 and len(alts) >= 3:
            opts = [w] + rng.sample(alts, 3)
            rng.shuffle(opts)
            infill_cases.append({
                "prefix": s[:mid.start()], "suffix": s[mid.end():],
                "target": w, "options": opts,
            })

    return {
        "train_bytes": train_b,
        "val_bytes": val_b,
        "ood_bytes": ood_b,
        "infill_cases": infill_cases,
        "strain_cases": strain_cases,
    }


_KRES_TRAIN_FILES = [
    "selfhost/kresc.kres",
    "tools/kres_http_mcp.kres",
    "tools/kres_raycaster.kres",
    "tools/kres_vault.kres",
    "examples/mini_kresc.kres",
]
_KRES_VAL_FILES = [
    "tools/kres_vulkan.kres",
    "bench/suite/chacha.kres",
    "examples/elf_forge.kres",
]
_KRES_OOD_FILES = [
    "std/math.kres",
    "std/hash.kres",
    "std/crypto.kres",
    "bench/scan.kres",
    "bench/suite/sieve.kres",
    "bench/suite/mandel.kres",
]


def _run_kres_cmd(
    kres_bin: Path,
    sub_args: Sequence[str],
    source_bytes: bytes,
    timeout_s: float = 4.0,
) -> Tuple[int, str]:
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".kres", prefix="kres_bakeoff_", dir="/tmp", delete=False) as tf:
            tf.write(source_bytes)
            tmp_path = Path(tf.name)
        proc = subprocess.run(
            [str(kres_bin), *sub_args, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        raw_out = (proc.stderr or "") + ("\n" if proc.stderr and proc.stdout else "") + (proc.stdout or "")
        lines = [ln.strip() for ln in raw_out.strip().splitlines() if ln.strip()]
        snippet = lines[0][:160] if lines else ""
        return int(proc.returncode), snippet
    except subprocess.TimeoutExpired:
        return -1, "timeout"
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _run_kres_manifest(kres_bin: Path, source_bytes: bytes, timeout_s: float = 2.0) -> Tuple[int, str]:
    return _run_kres_cmd(kres_bin, ["--manifest"], source_bytes, timeout_s=timeout_s)


def _extract_line_window(text: str, char_start: int, char_end: int, max_bytes: int) -> Tuple[str, int, int]:
    """Extract a complete-line window around [char_start, char_end) fitting within max_bytes."""
    lines = text.splitlines(keepends=True)
    if not lines:
        return text, char_start, char_end
    offsets: List[Tuple[int, int]] = []
    pos = 0
    for ln in lines:
        offsets.append((pos, pos + len(ln)))
        pos += len(ln)
    target_idx = 0
    for i, (s, e) in enumerate(offsets):
        if s <= char_start < e:
            target_idx = i
            break
    lo = hi = target_idx
    while True:
        cur_bytes = len("".join(lines[lo : hi + 1]).encode("utf-8"))
        expanded = False
        if lo > 0 and len("".join(lines[lo - 1 : hi + 1]).encode("utf-8")) <= max_bytes:
            lo -= 1
            expanded = True
        if hi + 1 < len(lines) and len("".join(lines[lo : hi + 2]).encode("utf-8")) <= max_bytes:
            hi += 1
            expanded = True
        if not expanded:
            break
    win_start = offsets[lo][0]
    window = "".join(lines[lo : hi + 1])
    if len(window.encode("utf-8")) > max_bytes:
        # Fallback: single line clipped cleanly around target
        line_txt = lines[target_idx]
        rel = char_start - offsets[target_idx][0]
        return line_txt, rel, rel + (char_end - char_start)
    rel_s = char_start - win_start
    rel_e = char_end - win_start
    return window, rel_s, rel_e


def build_kres_compiler_bug_cases(
    kres_root: Path,
    kres_bin: Path,
    max_seq_len: int,
) -> List[Dict[str, object]]:
    """
    Build real Kres compiler-verified bug cases (clean passes `kres --manifest`,
    same-length 1-token mutated version is rejected by `kres --manifest`).
    """
    if not kres_bin.exists():
        print(f"[test4] kres binary not found at {kres_bin}; skipping compiler-verified cases.")
        return []

    specs = [
        ("std/math.kres", "set-val", "set-xxx", 0),
        ("std/math.kres", "else", "elxx", 0),
        ("std/math.kres", "ring 0", "ring X", 1),
        ("std/math.kres", "assert", "assxxt", 0),
        ("std/math.kres", "def-fn", "def-xx", 2),
        ("std/hash.kres", "looping", "loopxxx", 0),
        ("std/hash.kres", "load-u8", "load-xx", 0),
        ("std/hash.kres", "add-val", "add-xxx", 0),
        ("std/hash.kres", "against", "againxx", 1),
        ("std/hash.kres", "assert", "assxxt", 0),
        ("std/hash.kres", "ring 1", "ring Y", 0),
        ("std/crypto.kres", "set-val", "set-xxx", 2),
        ("std/crypto.kres", "assert", "assxxt", 0),
        ("bench/suite/sieve.kres", "alloc-slab", "alloc-sxxx", 0),
        ("bench/suite/sieve.kres", "store-u8", "store-xx", 0),
        ("bench/suite/sieve.kres", "break", "brxxx", 0),
        ("bench/suite/sieve.kres", "set-fuel", "set-fxxx", 0),
        ("bench/suite/sieve.kres", "load-u8", "load-xx", 1),
    ]

    cases: List[Dict[str, object]] = []
    clean_cache: Dict[str, Tuple[str, int, str]] = {}

    for rel, old_tok, new_tok, occ in specs:
        assert len(old_tok.encode("utf-8")) == len(new_tok.encode("utf-8"))
        fp = kres_root / rel
        if not fp.exists():
            continue
        if rel not in clean_cache:
            txt = fp.read_text(encoding="utf-8")
            rc_c, msg_c = _run_kres_manifest(kres_bin, txt.encode("utf-8"))
            clean_cache[rel] = (txt, rc_c, msg_c)
        txt, rc_c, msg_c = clean_cache[rel]
        if rc_c != 0:
            print(f"[test4] SKIP {rel}: clean failed kres --manifest rc={rc_c} ({msg_c})")
            continue

        # Locate non-comment occurrences on full word/space boundary with global offsets
        pat = re.compile(r"(?<![A-Za-z0-9_-])" + re.escape(old_tok) + r"(?![A-Za-z0-9_-])")
        global_hits: List[Tuple[int, int, int]] = []
        pos = 0
        for line_no, ln in enumerate(txt.splitlines(keepends=True), start=1):
            if not ln.lstrip().startswith("//"):
                for m in pat.finditer(ln):
                    global_hits.append((pos + m.start(), pos + m.end(), line_no))
            pos += len(ln)
        if occ >= len(global_hits):
            continue
        cs, ce, line_no = global_hits[occ]
        mut_txt = txt[:cs] + new_tok + txt[ce:]
        rc_m, msg_m = _run_kres_manifest(kres_bin, mut_txt.encode("utf-8"))
        if rc_m == 0:
            print(f"[test4] SKIP {rel}:{line_no} '{old_tok}'->'{new_tok}': kres unexpectedly accepted mutation!")
            continue

        # Extract aligned line window fitting inside max_seq_len bytes
        # Use single-line-boundary diff directly so clean & pert byte lengths match identically!
        win_c, rel_s, rel_e = _extract_line_window(txt, cs, ce, max_bytes=max_seq_len)
        win_p = win_c[:rel_s] + new_tok + win_c[rel_e:]
        if len(win_c.encode("utf-8")) != len(win_p.encode("utf-8")):
            continue
        if len(win_c.encode("utf-8")) > max_seq_len:
            continue
        # If mutation is a multi-token phrase like "ring 0" -> "ring X", locate exact mutated byte span
        b_start = len(win_c[:rel_s].encode("utf-8"))
        b_end = b_start + len(old_tok.encode("utf-8"))
        cases.append({
            "file": rel,
            "line": line_no,
            "clean": win_c,
            "perturbed": win_p,
            "word_byte_start": b_start,
            "word_byte_end": b_end,
            "old_word": old_tok,
            "new_word": new_tok,
            "clean_rc": rc_c,
            "mut_rc": rc_m,
            "error_snippet": msg_m,
        })
    return cases


def build_kres_semantic_bug_cases(
    kres_root: Path,
    kres_bin: Path,
    max_seq_len: int,
) -> List[Dict[str, object]]:
    """
    Build Test 4b: 100% syntactically valid Kres semantic & RingViolation bug cases.
    Zero fake/non-Kres tokens. Every clean snippet passes (`rc == 0`) and every
    mutated snippet fails (`rc != 0`) via the real `kres` binary:
      - category="ring_violation": downgrade `ring 1/2/3` -> `ring 0`; `kres --manifest`
        rejects with `RingViolation`.
      - category="semantic_logic": same-length 1-token operator flip (e.g. `<=`->`>=`,
        `<`->`>`, `^`->`&`, `*`->`+`, `+`->`-`, `==`->`!=`); `kres --manifest` passes
        (`rc == 0`, 100% valid syntax) and `kres test` fails (`rc != 0`).
    """
    if not kres_bin.exists():
        print(f"[test4b] kres binary not found at {kres_bin}; skipping semantic/ring cases.")
        return []

    def _diff_span(clean_s: str, mut_s: str, start: int, end: int) -> Tuple[int, int]:
        """Shrink [start, end) to the exact changed substring so covering seams are tight."""
        s, e = start, end
        while s < e and clean_s[s] == mut_s[s]:
            s += 1
        while e > s and clean_s[e - 1] == mut_s[e - 1]:
            e -= 1
        return s, e

    def _find_non_comment_occ(txt: str, tok: str, occ: int, word_boundary: bool) -> Optional[Tuple[int, int, int]]:
        if word_boundary:
            pat = re.compile(r"(?<![A-Za-z0-9_-])" + re.escape(tok) + r"(?![A-Za-z0-9_-])")
        else:
            pat = re.compile(re.escape(tok))
        hits: List[Tuple[int, int, int]] = []
        pos = 0
        for line_no, ln in enumerate(txt.splitlines(keepends=True), start=1):
            if not ln.lstrip().startswith("//"):
                for m in pat.finditer(ln):
                    hits.append((pos + m.start(), pos + m.end(), line_no))
            pos += len(ln)
        if occ >= len(hits):
            return None
        return hits[occ]

    cases: List[Dict[str, object]] = []
    file_cache: Dict[str, Tuple[str, int, str, int, str]] = {}

    def _load_and_verify_file(rel: str, need_test: bool) -> Optional[Tuple[str, int, int]]:
        fp = kres_root / rel
        if not fp.exists():
            return None
        if rel not in file_cache:
            txt = fp.read_text(encoding="utf-8")
            rc_m, msg_m = _run_kres_cmd(kres_bin, ["--manifest"], txt.encode("utf-8"))
            rc_t, msg_t = (0, "")
            if need_test:
                rc_t, msg_t = _run_kres_cmd(kres_bin, ["test"], txt.encode("utf-8"))
            file_cache[rel] = (txt, rc_m, msg_m, rc_t, msg_t)
        txt, rc_m, msg_m, rc_t, msg_t = file_cache[rel]
        if need_test and rc_t == 0 and msg_t == "":
            # File was cached earlier without running `kres test`; run it now.
            rc_t, msg_t = _run_kres_cmd(kres_bin, ["test"], txt.encode("utf-8"))
            file_cache[rel] = (txt, rc_m, msg_m, rc_t, msg_t)
        if rc_m != 0:
            print(f"[test4b] SKIP {rel}: clean failed kres --manifest rc={rc_m} ({msg_m})")
            return None
        if need_test and rc_t != 0:
            print(f"[test4b] SKIP {rel}: clean failed kres test rc={rc_t} ({msg_t})")
            return None
        return txt, rc_m, rc_t

    # --- A. RingViolation mutations on real held-out std/*.kres files ---
    ring_file_specs = [
        ("std/hash.kres", "ring 1", "ring 0", 0),
        ("std/hash.kres", "ring 1", "ring 0", 1),
        ("std/crypto.kres", "ring 1", "ring 0", 0),
        ("std/crypto.kres", "ring 1", "ring 0", 1),
    ]
    for rel, old_tok, new_tok, occ in ring_file_specs:
        assert len(old_tok.encode("utf-8")) == len(new_tok.encode("utf-8"))
        loaded = _load_and_verify_file(rel, need_test=False)
        if loaded is None:
            continue
        txt, rc_c, _ = loaded
        hit = _find_non_comment_occ(txt, old_tok, occ, word_boundary=True)
        if hit is None:
            continue
        cs, ce, line_no = hit
        mut_txt = txt[:cs] + new_tok + txt[ce:]
        rc_m, msg_m = _run_kres_cmd(kres_bin, ["--manifest"], mut_txt.encode("utf-8"))
        if rc_m == 0 or "RingViolation" not in msg_m:
            print(f"[test4b] SKIP {rel}:{line_no} '{old_tok}'->'{new_tok}': expected RingViolation, got rc={rc_m} ({msg_m})")
            continue
        win_c, rel_s, rel_e = _extract_line_window(txt, cs, ce, max_bytes=max_seq_len)
        win_p = win_c[:rel_s] + new_tok + win_c[rel_e:]
        if len(win_c.encode("utf-8")) != len(win_p.encode("utf-8")) or len(win_c.encode("utf-8")) > max_seq_len:
            continue
        ds, de = _diff_span(win_c, win_p, rel_s, rel_e)
        cases.append({
            "category": "ring_violation",
            "source": "held_out_file",
            "file": rel,
            "line": line_no,
            "clean": win_c,
            "perturbed": win_p,
            "word_byte_start": len(win_c[:ds].encode("utf-8")),
            "word_byte_end": len(win_c[:de].encode("utf-8")),
            "old_word": old_tok,
            "new_word": new_tok,
            "clean_rc": rc_c,
            "mut_manifest_rc": rc_m,
            "mut_rc": rc_m,
            "verify_mode": "manifest",
            "error_snippet": msg_m,
        })

    # --- B. RingViolation mutations on self-contained Ring 1/2/3 snippets ---
    ring_snippets = [
        (
            "snippet:ring1_alloc",
            'def-fn alloc-pair ring 1 of sz in arena : Arena to out {\n'
            '    alloc-slab in arena of sz to buf\n'
            '    store-u8 in arena from buf of 0\n'
            '    set-val of buf to out\n'
            '}\n',
            "ring 1",
            "ring 0",
        ),
        (
            "snippet:ring2_stdout",
            'def-fn log-banner ring 2 of code in stdout : Stdout {\n'
            '    set-val of code to status\n'
            '    out-write of "banner" via stdout\n'
            '    out-num of status via stdout\n'
            '}\n',
            "ring 2",
            "ring 0",
        ),
        (
            "snippet:ring2_proc",
            'def-fn exit-status ring 2 of code in proc : Process {\n'
            '    set-val of code to final_code\n'
            '    seal-exit of final_code via proc\n'
            '}\n',
            "ring 2",
            "ring 0",
        ),
        (
            "snippet:ring3_ffi",
            'def-fn probe-ffi ring 3 in ffi : Ffi {\n'
            '    try-ffi-open of "libc.so.6" via ffi to opt_libc\n'
            '    if no opt_libc {\n'
            '        set-val of 0 to x\n'
            '    } else {\n'
            '        unwrap-lib !opt_libc to lib\n'
            '        ffi-close !lib via ffi\n'
            '    }\n'
            '}\n',
            "ring 3",
            "ring 0",
        ),
    ]
    for label, src, old_tok, new_tok in ring_snippets:
        assert len(old_tok.encode("utf-8")) == len(new_tok.encode("utf-8"))
        rc_c, msg_c = _run_kres_cmd(kres_bin, ["--manifest"], src.encode("utf-8"))
        if rc_c != 0:
            print(f"[test4b] SKIP {label}: clean failed kres --manifest rc={rc_c} ({msg_c})")
            continue
        hit = _find_non_comment_occ(src, old_tok, 0, word_boundary=True)
        if hit is None:
            continue
        cs, ce, line_no = hit
        mut_src = src[:cs] + new_tok + src[ce:]
        rc_m, msg_m = _run_kres_cmd(kres_bin, ["--manifest"], mut_src.encode("utf-8"))
        if rc_m == 0 or "RingViolation" not in msg_m:
            print(f"[test4b] SKIP {label}: expected RingViolation, got rc={rc_m} ({msg_m})")
            continue
        if len(src.encode("utf-8")) > max_seq_len:
            continue
        ds, de = _diff_span(src, mut_src, cs, ce)
        cases.append({
            "category": "ring_violation",
            "source": "snippet",
            "file": label,
            "line": line_no,
            "clean": src,
            "perturbed": mut_src,
            "word_byte_start": len(src[:ds].encode("utf-8")),
            "word_byte_end": len(src[:de].encode("utf-8")),
            "old_word": old_tok,
            "new_word": new_tok,
            "clean_rc": rc_c,
            "mut_manifest_rc": rc_m,
            "mut_rc": rc_m,
            "verify_mode": "manifest",
            "error_snippet": msg_m,
        })

    # --- C. Syntactically valid semantic operator / logic mutations (manifest==0, test!=0) ---
    semantic_specs = [
        ("std/hash.kres", " ^ ", " & ", 0, False),
        ("std/hash.kres", " ^ ", " | ", 0, False),
        ("std/hash.kres", " * ", " + ", 0, False),
        ("std/hash.kres", " + ", " - ", 0, False),
        ("std/hash.kres", "==", "!=", 0, False),
        ("std/crypto.kres", " ^ ", " & ", 0, False),
        ("std/crypto.kres", " ^ ", " | ", 0, False),
        ("std/math.kres", "<=", ">=", 0, False),
        ("std/math.kres", ">=", "<=", 0, False),
        ("std/math.kres", " > ", " < ", 0, False),
        ("std/math.kres", " < ", " > ", 0, False),
        ("std/math.kres", " - ", " + ", 0, False),
        ("std/math.kres", "==", "!=", 0, False),
    ]
    for rel, old_tok, new_tok, occ, wb in semantic_specs:
        assert len(old_tok.encode("utf-8")) == len(new_tok.encode("utf-8"))
        loaded = _load_and_verify_file(rel, need_test=True)
        if loaded is None:
            continue
        txt, _, rc_tc = loaded
        hit = _find_non_comment_occ(txt, old_tok, occ, word_boundary=wb)
        if hit is None:
            continue
        cs, ce, line_no = hit
        mut_txt = txt[:cs] + new_tok + txt[ce:]
        rc_mm, msg_mm = _run_kres_cmd(kres_bin, ["--manifest"], mut_txt.encode("utf-8"))
        if rc_mm != 0:
            print(f"[test4b] SKIP {rel}:{line_no} '{old_tok}'->'{new_tok}': failed manifest syntax check rc={rc_mm} ({msg_mm})")
            continue
        rc_mt, msg_mt = _run_kres_cmd(kres_bin, ["test"], mut_txt.encode("utf-8"))
        if rc_mt == 0:
            print(f"[test4b] SKIP {rel}:{line_no} '{old_tok}'->'{new_tok}': kres test unexpectedly passed!")
            continue
        win_c, rel_s, rel_e = _extract_line_window(txt, cs, ce, max_bytes=max_seq_len)
        win_p = win_c[:rel_s] + new_tok + win_c[rel_e:]
        if len(win_c.encode("utf-8")) != len(win_p.encode("utf-8")) or len(win_c.encode("utf-8")) > max_seq_len:
            continue
        ds, de = _diff_span(win_c, win_p, rel_s, rel_e)
        cases.append({
            "category": "semantic_logic",
            "source": "held_out_file",
            "file": rel,
            "line": line_no,
            "clean": win_c,
            "perturbed": win_p,
            "word_byte_start": len(win_c[:ds].encode("utf-8")),
            "word_byte_end": len(win_c[:de].encode("utf-8")),
            "old_word": old_tok.strip(),
            "new_word": new_tok.strip(),
            "clean_rc": rc_tc,
            "mut_manifest_rc": rc_mm,
            "mut_rc": rc_mt,
            "verify_mode": "test",
            "error_snippet": msg_mt,
        })

    return cases


def load_kres_dataset(
    kres_root: Path,
    kres_bin: Path,
    max_seq_len: int,
    seed: int = 1234,
) -> Dict[str, object]:
    # Assert strictly disjoint file splits
    s_train, s_val, s_ood = set(_KRES_TRAIN_FILES), set(_KRES_VAL_FILES), set(_KRES_OOD_FILES)
    assert s_train.isdisjoint(s_val) and s_train.isdisjoint(s_ood) and s_val.isdisjoint(s_ood), "Kres splits must be disjoint!"

    def read_split(files: Sequence[str]) -> Tuple[bytes, List[Dict[str, object]]]:
        chunks: List[bytes] = []
        meta: List[Dict[str, object]] = []
        for rel in files:
            p = kres_root / rel
            if not p.exists():
                raise FileNotFoundError(f"Missing Kres corpus file: {p}")
            b = p.read_bytes()
            chunks.append(b)
            meta.append({"file": rel, "bytes": len(b)})
        return b"\n\n".join(chunks), meta

    train_b, train_meta = read_split(_KRES_TRAIN_FILES)
    val_b, val_meta = read_split(_KRES_VAL_FILES)
    ood_b, ood_meta = read_split(_KRES_OOD_FILES)

    # Build Kres infill & generic strain cases from strictly held-out OOD + Val files
    rng = random.Random(seed)
    ood_text = ood_b.decode("utf-8", errors="ignore")
    val_text = val_b.decode("utf-8", errors="ignore")
    code_lines_ood = [
        ln for ln in ood_text.splitlines()
        if 28 <= len(ln.strip()) <= 120 and not ln.lstrip().startswith("//")
    ]
    code_lines_val = [
        ln for ln in val_text.splitlines()
        if 35 <= len(ln.strip()) <= 120 and not ln.lstrip().startswith("//")
    ]

    # Build Kres keyword/identifier vocab by byte length from OOD+Val+Train code lines
    tok_pat = re.compile(r"(?<![A-Za-z0-9_-])[a-z][a-z0-9-]{3,9}(?![A-Za-z0-9_-])")
    vocab_counter = collections.Counter(
        m.group(0) for ln in (train_b.decode("utf-8", "ignore").splitlines() + code_lines_val + code_lines_ood)
        if not ln.lstrip().startswith("//")
        for m in tok_pat.finditer(ln)
    )
    by_len: Dict[int, List[str]] = collections.defaultdict(list)
    for tok, cnt in vocab_counter.most_common(400):
        if cnt >= 2:
            by_len[len(tok)].append(tok)

    # Infill cases strictly on unseen OOD .kres files (n=128, deterministic across ALL OOD files)
    target_infill_n = 128
    tier1_by_file: Dict[str, List[Tuple[str, int, List[str], int, re.Match[str]]]] = {}
    tier2_by_file: Dict[str, List[Tuple[str, int, List[str], int, re.Match[str]]]] = {}
    for rel in _KRES_OOD_FILES:
        file_txt = (kres_root / rel).read_text(encoding="utf-8", errors="ignore")
        file_lines = file_txt.splitlines()
        t1: List[Tuple[str, int, List[str], int, re.Match[str]]] = []
        t2: List[Tuple[str, int, List[str], int, re.Match[str]]] = []
        for i, ln in enumerate(file_lines):
            if ln.lstrip().startswith("//") or len(ln.strip()) < 18:
                continue
            toks = list(tok_pat.finditer(ln))
            if len(toks) < 2:
                continue
            valid_toks = [
                m for m in toks
                if len([x for x in by_len[len(m.group(0))] if x != m.group(0)]) >= 3
            ]
            if not valid_toks:
                continue
            mid_idx = len(valid_toks) // 2
            t1.append((rel, i, file_lines, mid_idx, valid_toks[mid_idx]))
            for j, m in enumerate(valid_toks):
                if j != mid_idx:
                    t2.append((rel, i, file_lines, j, m))
        rng.shuffle(t1)
        rng.shuffle(t2)
        tier1_by_file[rel] = t1
        tier2_by_file[rel] = t2

    selected_slots: List[Tuple[str, int, List[str], int, re.Match[str]]] = []
    for by_file in (tier1_by_file, tier2_by_file):
        idx_by_file = {rel: 0 for rel in _KRES_OOD_FILES}
        while len(selected_slots) < target_infill_n:
            added_any = False
            for rel in _KRES_OOD_FILES:
                pos_f = idx_by_file[rel]
                pool_f = by_file[rel]
                if pos_f < len(pool_f):
                    selected_slots.append(pool_f[pos_f])
                    idx_by_file[rel] = pos_f + 1
                    added_any = True
                    if len(selected_slots) >= target_infill_n:
                        break
            if not added_any:
                break

    infill_cases: List[Dict[str, object]] = []
    for rel, i, file_lines, _tok_idx, match in selected_slots:
        ln = file_lines[i]
        w = match.group(0)
        alts = [x for x in by_len[len(w)] if x != w]
        ctx_before = "\n".join(file_lines[max(0, i - 1) : i])
        prefix = (ctx_before + "\n" if ctx_before else "") + ln[: match.start()]
        ctx_after = "\n".join(file_lines[i + 1 : min(len(file_lines), i + 2)])
        suffix = ln[match.end() :] + ("\n" + ctx_after if ctx_after else "")
        if len((prefix + w + suffix).encode("utf-8")) > max_seq_len:
            prefix = ln[: match.start()]
            suffix = ln[match.end() :]
        opts = [w] + rng.sample(alts, 3)
        rng.shuffle(opts)
        infill_cases.append({
            "file": rel,
            "line": i + 1,
            "prefix": prefix,
            "suffix": suffix,
            "target": w,
            "options": opts,
        })

    # Generic Test 3 strain cases on multi-line OOD/Val .kres windows (same byte length, >= 5 seams)
    strain_cases: List[Dict[str, object]] = []
    for src_text in (ood_text, val_text):
        src_lines = src_text.splitlines(keepends=True)
        pos = 0
        for ln in src_lines:
            if len(strain_cases) >= 24:
                break
            if ln.lstrip().startswith("//") or len(ln.strip()) < 22:
                pos += len(ln)
                continue
            toks = list(tok_pat.finditer(ln))
            if len(toks) >= 2:
                mid = toks[len(toks) // 2]
                w = mid.group(0)
                alts = [x for x in by_len[len(w)] if x != w]
                if alts:
                    rep = rng.choice(alts)
                    cs = pos + mid.start()
                    ce = pos + mid.end()
                    win_c, rs, re_ = _extract_line_window(src_text, cs, ce, max_bytes=max_seq_len)
                    win_p = win_c[:rs] + rep + win_c[re_:]
                    if len(win_c.encode("utf-8")) == len(win_p.encode("utf-8")) <= max_seq_len:
                        bs = len(win_c[:rs].encode("utf-8"))
                        be = bs + len(w.encode("utf-8"))
                        strain_cases.append({
                            "clean": win_c,
                            "perturbed": win_p,
                            "word_byte_start": bs,
                            "word_byte_end": be,
                            "old_word": w,
                            "new_word": rep,
                        })
            pos += len(ln)

    compiler_bug_cases = build_kres_compiler_bug_cases(kres_root, kres_bin, max_seq_len=max_seq_len)
    semantic_bug_cases = build_kres_semantic_bug_cases(kres_root, kres_bin, max_seq_len=max_seq_len)

    return {
        "train_bytes": train_b,
        "val_bytes": val_b,
        "ood_bytes": ood_b,
        "train_meta": train_meta,
        "val_meta": val_meta,
        "ood_meta": ood_meta,
        "infill_cases": infill_cases,
        "strain_cases": strain_cases,
        "compiler_bug_cases": compiler_bug_cases,
        "semantic_bug_cases": semantic_bug_cases,
    }


# =============================================================================
# 3. PyTorch Models (Control FlatByteTransformer vs Treatment MasonryLM)
# =============================================================================

if HAS_TORCH:

    def count_parameters(model: nn.Module) -> int:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)


    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
            return (x.float() * norm).to(x.dtype) * self.weight


    class CausalSelfAttention(nn.Module):
        def __init__(self, dim: int, n_heads: int, dropout: float = 0.0):
            super().__init__()
            assert dim % n_heads == 0
            self.n_heads = n_heads
            self.head_dim = dim // n_heads
            self.qkv = nn.Linear(dim, 3 * dim, bias=False)
            self.proj = nn.Linear(dim, dim, bias=False)
            self.dropout = dropout

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, T, C = x.shape
            qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            out = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )
            return self.proj(out.transpose(1, 2).contiguous().view(B, T, C))


    class SwiGLU(nn.Module):
        def __init__(self, dim: int, hidden_dim: int):
            super().__init__()
            self.w12 = nn.Linear(dim, 2 * hidden_dim, bias=False)
            self.w3 = nn.Linear(hidden_dim, dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a, b = self.w12(x).chunk(2, dim=-1)
            return self.w3(F.silu(a) * b)


    class TransformerBlock(nn.Module):
        def __init__(self, dim: int, n_heads: int, ffn_dim: int, dropout: float = 0.0):
            super().__init__()
            self.norm1 = RMSNorm(dim)
            self.attn = CausalSelfAttention(dim, n_heads, dropout)
            self.norm2 = RMSNorm(dim)
            self.ffn = SwiGLU(dim, ffn_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.attn(self.norm1(x))
            x = x + self.ffn(self.norm2(x))
            return x


    class AlgorithmicPrefixCache(nn.Module):
        """
        Strictly causal 7-byte packed suffix-match prefix cache (inspired by S-BIC).

        For each position i predicting x_{i+1}:
          - Packs trailing 7 bytes [x_{i-6}, ..., x_i] (zero-padded for i < 6) into int64.
          - Computes exact XOR suffix match matrix over strictly historical keys j < i
            (so successor byte x_{j+1} satisfies j + 1 <= i: ZERO future leak!).
          - Activates only when trailing matching byte depth >= 2.
          - Learns confidence gate w = sigmoid(W_gate([h_i, norm_depth_i])) * has_match_i
            (dim + 2 params; 162 params at dim=160) with cache dropout during training.
        """

        def __init__(
            self,
            dim: int,
            scale: float = 1.5,
            laplace_eps: float = 1e-4,
            cache_dropout: float = 0.25,
            min_match_depth: int = 2,
        ):
            super().__init__()
            self.scale = float(scale)
            self.laplace_eps = float(laplace_eps)
            self.cache_dropout = float(cache_dropout)
            self.min_match_depth = int(min_match_depth)
            self.gate = nn.Linear(dim + 1, 1, bias=True)
            nn.init.normal_(self.gate.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.gate.bias)

        @staticmethod
        def pack_7byte_keys(x: torch.Tensor) -> torch.Tensor:
            """Pack trailing 7 bytes [x_{i-6}, ..., x_i] into a 56-bit int64 key per position."""
            B, T = x.shape
            x64 = x.to(torch.int64)
            keys = x64.clone()
            for shift_bytes in range(1, 7):
                if shift_bytes < T:
                    padded = F.pad(x64[:, :-shift_bytes], (shift_bytes, 0), value=0)
                    keys = keys | (padded << (8 * shift_bytes))
            return keys

        def compute_cache_stats(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """
            Compute strictly causal prefix cache distribution and match metadata in float32.

            Returns:
              p_cache   : [B, T, 256] normalized Laplace-smoothed probability distribution
              has_match : [B, T, 1]   1.0 if max causal depth >= min_match_depth else 0.0
              norm_depth: [B, T, 1]   max causal depth / 7.0
            """
            B, T = x.shape
            device = x.device
            with torch.amp.autocast(device_type=device.type, enabled=False):
                keys = self.pack_7byte_keys(x)  # [B, T] int64
                # xor_mat[b, i, j] compares query key i with historical key j
                xor_mat = keys.unsqueeze(2) ^ keys.unsqueeze(1)  # [B, T, T] int64

                idx = torch.arange(T, device=device)
                i_grid = idx.unsqueeze(1)  # [T, 1]
                j_grid = idx.unsqueeze(0)  # [1, T]
                # Strict causality: j < i guarantees successor byte j + 1 <= i
                causal_mask = (j_grid < i_grid).unsqueeze(0)  # [1, T, T]

                # Count consecutive matching trailing bytes from LSB (most recent byte) upward.
                # Require j >= k and i >= k so zero-padding never produces spurious matches on 0x00.
                depth = torch.zeros((B, T, T), dtype=torch.int64, device=device)
                cont = causal_mask.expand(B, T, T)
                for k in range(7):
                    byte_eq = ((xor_mat >> (8 * k)) & 0xFF) == 0
                    in_bounds = ((j_grid >= k) & (i_grid >= k)).unsqueeze(0)
                    cont = cont & byte_eq & in_bounds
                    depth = depth + cont.to(torch.int64)

                max_depth = depth.max(dim=-1, keepdim=True).values.float()  # [B, T, 1]
                has_match = (max_depth >= float(self.min_match_depth)).float()
                norm_depth = max_depth / 7.0

                depth_f = depth.float()
                valid_match = depth >= self.min_match_depth
                # Compute exp only on active match positions (safe in float32 for depth <= 7)
                safe_depth = torch.where(valid_match, depth_f, torch.zeros_like(depth_f))
                score = torch.where(
                    valid_match,
                    torch.exp(self.scale * safe_depth),
                    torch.zeros_like(depth_f),
                )

                # Successor byte x_{j+1} for every j < i (last column dummy 0 is always masked out).
                # Use deterministic bmm against one-hot targets instead of CUDA atomic scatter_add_
                # so causality checks are bit-for-bit exact (max_abs_diff == 0.0).
                succ = torch.cat([x[:, 1:], torch.zeros((B, 1), dtype=x.dtype, device=device)], dim=1)
                succ_onehot = F.one_hot(succ.to(torch.int64), num_classes=256).float()
                counts = torch.bmm(score, succ_onehot)

                eps = self.laplace_eps
                p_cache = (counts + eps) / (counts.sum(dim=-1, keepdim=True) + 256.0 * eps)
                return p_cache, has_match, norm_depth

        def forward(
            self,
            h: torch.Tensor,
            x: torch.Tensor,
            logits_model: torch.Tensor,
            return_diagnostics: bool = False,
        ):
            device = x.device
            with torch.amp.autocast(device_type=device.type, enabled=False):
                p_cache, has_match, norm_depth = self.compute_cache_stats(x)
                gate_in = torch.cat([h.float(), norm_depth], dim=-1)
                w = torch.sigmoid(self.gate(gate_in)) * has_match  # [B, T, 1]
                if self.training and self.cache_dropout > 0.0:
                    keep = (torch.rand_like(w) >= self.cache_dropout).float()
                    w = w * keep
                p_model = F.softmax(logits_model.float(), dim=-1)
                p_hybrid = (1.0 - w) * p_model + w * p_cache
                log_probs = torch.log(p_hybrid.clamp_min(1e-7))
            if return_diagnostics:
                return log_probs, w, has_match, norm_depth
            return log_probs


    class FlatByteTransformer(nn.Module):
        """Control model: standard causal byte-level Transformer."""

        def __init__(
            self,
            dim: int,
            n_layers: int,
            n_heads: int,
            ffn_dim: int,
            max_seq_len: int = 512,
            dropout: float = 0.0,
            use_prefix_cache: bool = False,
            cache_dropout: float = 0.25,
            cache_scale: float = 1.5,
        ):
            super().__init__()
            self.max_seq_len = max_seq_len
            self.byte_emb = nn.Embedding(256, dim)
            self.pos_emb = nn.Embedding(max_seq_len, dim)
            self.blocks = nn.ModuleList([
                TransformerBlock(dim, n_heads, ffn_dim, dropout) for _ in range(n_layers)
            ])
            self.norm_f = RMSNorm(dim)
            self.lm_head = nn.Linear(dim, 256, bias=False)
            # Weight tie embedding & head (standard best practice)
            self.lm_head.weight = self.byte_emb.weight
            self.apply(self._init_weights)
            self.prefix_cache: Optional[AlgorithmicPrefixCache] = (
                AlgorithmicPrefixCache(dim, scale=cache_scale, cache_dropout=cache_dropout)
                if use_prefix_cache
                else None
            )

        def _init_weights(self, m: nn.Module) -> None:
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, T = x.shape
            pos = torch.arange(T, device=x.device)
            h = self.byte_emb(x) + self.pos_emb(pos)
            for blk in self.blocks:
                h = blk(h)
            h_norm = self.norm_f(h)
            logits = self.lm_head(h_norm)
            if self.prefix_cache is not None:
                return self.prefix_cache(h_norm, x, logits)
            return logits


    # -------------------------------------------------------------------------
    # Packed Lattice Tensor Batch for Vectorized GPU/CPU Execution
    # -------------------------------------------------------------------------

    @dataclass
    class PackedLatticeBatch:
        B: int
        T: int
        n_pinks: int
        n_blues: int
        n_greens: int
        # Byte -> Pink pooling indices (every byte t belongs to exactly 1 Pink)
        byte_to_pink: torch.Tensor       # [B * T]
        pink_counts: torch.Tensor        # [n_pinks, 1]
        # Pink -> Blue incidence with relative role (0=left, 1=core, 2=right)
        bp_blue: torch.Tensor            # [E_bp]
        bp_pink: torch.Tensor            # [E_bp]
        bp_role: torch.Tensor            # [E_bp]
        bp_blue_deg: torch.Tensor        # [n_blues, 1]
        bp_pink_deg_bi: torch.Tensor     # [n_pinks, 1]
        # Causal Blue -> Pink fusion mask (ONLY blues with dep_end <= pink.end)
        cbp_blue: torch.Tensor           # [E_cbp]
        cbp_pink: torch.Tensor           # [E_cbp]
        cbp_role: torch.Tensor           # [E_cbp]
        cbp_pink_deg: torch.Tensor       # [n_pinks, 1]
        # Blue -> Green assignment
        blue_to_green: torch.Tensor      # [n_blues]
        green_counts: torch.Tensor       # [n_greens, 1]
        # Causal Green prefix pooling: prefix_g[k] = mean(blues[j] for j in same green, j <= k)
        # Implemented via exact segmented prefix sum using offsets
        green_blue_start: torch.Tensor   # [n_greens]
        green_blue_end: torch.Tensor     # [n_greens]
        blue_pos_in_green: torch.Tensor  # [n_blues, 1] (1-indexed count within its green)
        blue_group_ranges: List[Tuple[int, int]]  # Python slice ranges per green (tiny loop or cumsum)
        # Seam pairs (k, k+1) within the same Green frame
        seam_left: torch.Tensor          # [S]
        seam_right: torch.Tensor         # [S]
        # For each byte t in [0, B*T), index of latest causally visible Pink/Blue (+1, 0 = none)
        last_vis_pink_p1: torch.Tensor   # [B * T]
        last_vis_blue_p1: torch.Tensor   # [B * T]
        # Same-sequence green indices for Test 3 per-sample seam inspection
        seam_batch_idx: List[int]
        seam_local_idx: List[int]
        seam_byte_start: List[int]
        seam_byte_end: List[int]
        pink_seq_ids: List[int]
        blue_seq_ids: List[int]
        blue_byte_spans: List[Tuple[int, int]]


    def pack_lattices(
        seqs_bytes: Sequence[bytes],
        pmi_table: PMITable,
        device: torch.device,
        verify: bool = False,
    ) -> PackedLatticeBatch:
        B = len(seqs_bytes)
        T = len(seqs_bytes[0])

        byte_to_pink = np.zeros(B * T, dtype=np.int64)
        last_vis_pink_p1 = np.zeros(B * T, dtype=np.int64)
        last_vis_blue_p1 = np.zeros(B * T, dtype=np.int64)

        bp_b: List[int] = []
        bp_p: List[int] = []
        bp_r: List[int] = []
        cbp_b: List[int] = []
        cbp_p: List[int] = []
        cbp_r: List[int] = []

        blue_to_green: List[int] = []
        green_blue_start: List[int] = []
        green_blue_end: List[int] = []
        blue_pos_in_green: List[int] = []
        blue_group_ranges: List[Tuple[int, int]] = []
        seam_l: List[int] = []
        seam_r: List[int] = []
        seam_batch_idx: List[int] = []
        seam_local_idx: List[int] = []
        seam_byte_start: List[int] = []
        seam_byte_end: List[int] = []
        pink_seq_ids: List[int] = []
        blue_seq_ids: List[int] = []
        blue_byte_spans: List[Tuple[int, int]] = []

        pink_off = 0
        blue_off = 0
        green_off = 0

        for b_idx, raw in enumerate(seqs_bytes):
            assert len(raw) == T
            lat = compile_lattice(raw, pmi_table, verify=verify)
            base_t = b_idx * T

            # Map bytes -> pinks
            for p_local, p in enumerate(lat.pinks):
                byte_to_pink[base_t + p.start : base_t + p.end] = pink_off + p_local
                pink_seq_ids.append(b_idx)

            # Causal visibility lookup: at byte t, latest Pink with p.end <= t
            # Use searchsorted-style O(T + P) sweep
            p_ptr = -1
            for t in range(T):
                while p_ptr + 1 < len(lat.pinks) and lat.pinks[p_ptr + 1].end <= t:
                    p_ptr += 1
                if p_ptr >= 0:
                    last_vis_pink_p1[base_t + t] = pink_off + p_ptr + 1

            b_ptr = -1
            for t in range(T):
                while b_ptr + 1 < len(lat.blues) and lat.blues[b_ptr + 1].dep_end <= t:
                    b_ptr += 1
                if b_ptr >= 0:
                    last_vis_blue_p1[base_t + t] = blue_off + b_ptr + 1

            for bl in lat.blues:
                blue_to_green.append(green_off + bl.green_idx)
                blue_seq_ids.append(b_idx)
                blue_byte_spans.append((bl.start, bl.end))

            for g in lat.greens:
                gs = blue_off + g.blue_start
                ge = blue_off + g.blue_end
                green_blue_start.append(gs)
                green_blue_end.append(ge)
                blue_group_ranges.append((gs, ge))
                for pos in range(1, g.blue_end - g.blue_start + 1):
                    blue_pos_in_green.append(pos)

            for s_local, (kl, kr) in enumerate(lat.seams):
                seam_l.append(blue_off + kl)
                seam_r.append(blue_off + kr)
                seam_batch_idx.append(b_idx)
                seam_local_idx.append(s_local)
                # Overlap region byte span for seam (k, k+1) = [c_{k+1}, d_k)
                seam_byte_start.append(lat.blues[kr].start)
                seam_byte_end.append(lat.blues[kl].end)

            for bl_l, p_l, r_l in zip(lat.bp_blue, lat.bp_pink, lat.bp_role):
                bp_b.append(blue_off + bl_l)
                bp_p.append(pink_off + p_l)
                bp_r.append(r_l)
                # Causal Blue -> Pink fusion: ONLY if blue.dep_end <= pink.end
                if lat.blues[bl_l].dep_end <= lat.pinks[p_l].end:
                    cbp_b.append(blue_off + bl_l)
                    cbp_p.append(pink_off + p_l)
                    cbp_r.append(r_l)

            pink_off += len(lat.pinks)
            blue_off += len(lat.blues)
            green_off += len(lat.greens)

        n_pinks = max(1, pink_off)
        n_blues = max(1, blue_off)
        n_greens = max(1, green_off)

        b2p_t = torch.from_numpy(byte_to_pink).to(device)
        pink_counts = torch.zeros(n_pinks, dtype=torch.float32, device=device)
        pink_counts.index_add_(0, b2p_t, torch.ones_like(b2p_t, dtype=torch.float32))
        pink_counts = pink_counts.clamp_min(1.0).unsqueeze(-1)

        bp_b_t = torch.tensor(bp_b, dtype=torch.long, device=device)
        bp_p_t = torch.tensor(bp_p, dtype=torch.long, device=device)
        bp_r_t = torch.tensor(bp_r, dtype=torch.long, device=device)
        bp_blue_deg = torch.zeros(n_blues, dtype=torch.float32, device=device)
        bp_pink_deg_bi = torch.zeros(n_pinks, dtype=torch.float32, device=device)
        if bp_b_t.numel() > 0:
            ones = torch.ones(bp_b_t.numel(), dtype=torch.float32, device=device)
            bp_blue_deg.index_add_(0, bp_b_t, ones)
            bp_pink_deg_bi.index_add_(0, bp_p_t, ones)
        bp_blue_deg = bp_blue_deg.clamp_min(1.0).unsqueeze(-1)
        bp_pink_deg_bi = bp_pink_deg_bi.clamp_min(1.0).unsqueeze(-1)

        cbp_b_t = torch.tensor(cbp_b, dtype=torch.long, device=device)
        cbp_p_t = torch.tensor(cbp_p, dtype=torch.long, device=device)
        cbp_r_t = torch.tensor(cbp_r, dtype=torch.long, device=device)
        cbp_pink_deg = torch.zeros(n_pinks, dtype=torch.float32, device=device)
        if cbp_b_t.numel() > 0:
            cbp_pink_deg.index_add_(0, cbp_p_t, torch.ones(cbp_b_t.numel(), dtype=torch.float32, device=device))
        cbp_pink_deg = cbp_pink_deg.clamp_min(1.0).unsqueeze(-1)

        b2g_t = torch.tensor(blue_to_green, dtype=torch.long, device=device)
        green_counts = torch.zeros(n_greens, dtype=torch.float32, device=device)
        if b2g_t.numel() > 0:
            green_counts.index_add_(0, b2g_t, torch.ones(b2g_t.numel(), dtype=torch.float32, device=device))
        green_counts = green_counts.clamp_min(1.0).unsqueeze(-1)

        return PackedLatticeBatch(
            B=B,
            T=T,
            n_pinks=n_pinks,
            n_blues=n_blues,
            n_greens=n_greens,
            byte_to_pink=b2p_t,
            pink_counts=pink_counts,
            bp_blue=bp_b_t,
            bp_pink=bp_p_t,
            bp_role=bp_r_t,
            bp_blue_deg=bp_blue_deg,
            bp_pink_deg_bi=bp_pink_deg_bi,
            cbp_blue=cbp_b_t,
            cbp_pink=cbp_p_t,
            cbp_role=cbp_r_t,
            cbp_pink_deg=cbp_pink_deg,
            blue_to_green=b2g_t,
            green_counts=green_counts,
            green_blue_start=torch.tensor(green_blue_start, dtype=torch.long, device=device),
            green_blue_end=torch.tensor(green_blue_end, dtype=torch.long, device=device),
            blue_pos_in_green=torch.tensor(blue_pos_in_green, dtype=torch.float32, device=device).unsqueeze(-1)
            if blue_pos_in_green else torch.ones((n_blues, 1), dtype=torch.float32, device=device),
            blue_group_ranges=blue_group_ranges,
            seam_left=torch.tensor(seam_l, dtype=torch.long, device=device),
            seam_right=torch.tensor(seam_r, dtype=torch.long, device=device),
            last_vis_pink_p1=torch.from_numpy(last_vis_pink_p1).to(device),
            last_vis_blue_p1=torch.from_numpy(last_vis_blue_p1).to(device),
            seam_batch_idx=seam_batch_idx,
            seam_local_idx=seam_local_idx,
            seam_byte_start=seam_byte_start,
            seam_byte_end=seam_byte_end,
            pink_seq_ids=pink_seq_ids,
            blue_seq_ids=blue_seq_ids,
            blue_byte_spans=blue_byte_spans,
        )


    def _segmented_prefix_mean(x: torch.Tensor, lat: PackedLatticeBatch) -> torch.Tensor:
        """
        Exact O(n_blues) segmented cumulative mean within each Green frame.
        prefix[k] = mean(x[j] for j in same Green frame with j <= k).
        Guaranteed strictly causal: no information flows from j > k!
        """
        cs = torch.cumsum(x, dim=0)
        if lat.green_blue_start.numel() > 1:
            # Subtract cumulative sum immediately before each Green frame's start
            starts = lat.green_blue_start[1:] - 1
            offsets = cs.index_select(0, starts)  # [n_greens - 1, d]
            zeros = torch.zeros((1, x.shape[-1]), dtype=x.dtype, device=x.device)
            per_green_off = torch.cat([zeros, offsets], dim=0)
            cs = cs - per_green_off.index_select(0, lat.blue_to_green)
        return cs / lat.blue_pos_in_green.to(x.dtype)


    class MasonryBlock(nn.Module):
        """
        One stacked Masonry Block performing 3-phase seam negotiation:
          Phase 1 (Bottom-Up Lift): Pink -> Blue -> Green with relative role embeddings
                   (0=left-edge, 1=core, 2=right-edge).
          Phase 2 (Horizontal Seam Negotiation): Blue <-> Blue via
                   Delta_{k, k+1} = W_R b_k - W_L b_{k+1} with gated residual correction.
                   Causal mode restricts updates strictly left-to-right (k -> k+1 only).
          Phase 3 (Top-Down Grounding): Green -> Blue FiLM (gamma(g)*b + beta(g))
                   and Blue -> Pink fusion.
        """

        def __init__(self, dim: int, seam_dim: Optional[int] = None, n_ticks: int = 2):
            super().__init__()
            sd = seam_dim or dim
            self.n_ticks = n_ticks
            self.role_emb = nn.Embedding(3, dim)

            # Phase 1: Bottom-Up Lift (Pink -> Blue, Blue -> Green)
            self.norm_p = RMSNorm(dim)
            self.pink_to_blue = nn.Linear(dim, dim, bias=False)
            self.norm_b_up = RMSNorm(dim)
            self.blue_to_green = nn.Linear(dim, dim, bias=False)

            # Phase 2: Horizontal Seam Negotiation (Delta = W_R b_k - W_L b_{k+1})
            self.w_r = nn.Linear(dim, sd, bias=False)
            self.w_l = nn.Linear(dim, sd, bias=False)
            self.gate_r = nn.Linear(dim + sd, dim)
            self.gate_l = nn.Linear(dim + sd, dim)
            self.corr_r = nn.Linear(sd, dim, bias=False)
            self.corr_l = nn.Linear(sd, dim, bias=False)

            # Phase 3: Top-Down Grounding (Green -> Blue FiLM, Blue -> Pink fusion)
            self.norm_g = RMSNorm(dim)
            self.film = nn.Linear(dim, 2 * dim)
            self.film_gate = nn.Parameter(torch.zeros(dim))
            self.norm_b_dn = RMSNorm(dim)
            self.blue_to_pink = nn.Linear(dim, dim, bias=False)

            # Local Blue refinement FFN
            self.norm_b_ffn = RMSNorm(dim)
            self.b_ffn = SwiGLU(dim, dim * 2)

        def seam_residuals(self, blues: torch.Tensor, lat: PackedLatticeBatch) -> torch.Tensor:
            if lat.seam_left.numel() == 0:
                return blues.new_zeros((0, self.w_r.out_features))
            bk = blues.index_select(0, lat.seam_left)
            bk1 = blues.index_select(0, lat.seam_right)
            return self.w_r(bk) - self.w_l(bk1)

        def forward(
            self,
            pinks: torch.Tensor,
            blues: torch.Tensor,
            greens: torch.Tensor,
            lat: PackedLatticeBatch,
            mode: str = "causal",
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            assert mode in ("causal", "bidirectional")
            dtype = pinks.dtype

            # --- Phase 1: Bottom-Up Lift (Pink -> Blue -> Green) ---
            if lat.bp_blue.numel() > 0:
                p_msg = self.pink_to_blue(self.norm_p(pinks)).index_select(0, lat.bp_pink)
                p_msg = p_msg + self.role_emb(lat.bp_role).to(dtype)
                b_agg = torch.zeros_like(blues)
                b_agg.index_add_(0, lat.bp_blue, p_msg.to(b_agg.dtype))
                b_agg = b_agg / lat.bp_blue_deg.to(dtype)
                blues = blues + b_agg

            b_up = self.blue_to_green(self.norm_b_up(blues))
            if mode == "causal":
                # Running Green prefix state per Blue (strictly j <= k within Green)
                g_ctx = _segmented_prefix_mean(b_up, lat)
                # Full-green tensor unused for causal reads; update placeholder safely
                g_new = greens
            else:
                g_agg = torch.zeros_like(greens)
                g_agg.index_add_(0, lat.blue_to_green, b_up.to(g_agg.dtype))
                g_new = greens + g_agg / lat.green_counts.to(dtype)
                g_ctx = g_new.index_select(0, lat.blue_to_green)

            # --- Phase 2: Horizontal Seam Negotiation ---
            n_ticks = 1 if mode == "causal" else self.n_ticks
            last_delta = blues.new_zeros((lat.seam_left.numel(), self.w_r.out_features))
            if lat.seam_left.numel() > 0:
                for _ in range(n_ticks):
                    bk = blues.index_select(0, lat.seam_left)
                    bk1 = blues.index_select(0, lat.seam_right)
                    delta = self.w_r(bk) - self.w_l(bk1)
                    last_delta = delta

                    # Right/target side (k+1) receives message from k (allowed in BOTH causal & bidir)
                    g_l = torch.sigmoid(self.gate_l(torch.cat([bk1, delta], dim=-1)))
                    upd_l = g_l * self.corr_l(delta)
                    b_delta = torch.zeros_like(blues)
                    b_delta.index_add_(0, lat.seam_right, upd_l.to(b_delta.dtype))

                    # Left side (k) receives message from k+1 ONLY in bidirectional mode!
                    if mode == "bidirectional":
                        g_r = torch.sigmoid(self.gate_r(torch.cat([bk, delta], dim=-1)))
                        upd_r = -g_r * self.corr_r(delta)
                        b_delta.index_add_(0, lat.seam_left, upd_r.to(b_delta.dtype))

                    blues = blues + b_delta

            # --- Phase 3: Top-Down Grounding ---
            # 3a. Green -> Blue FiLM: gamma(g) * b + beta(g)
            gamma, beta = self.film(self.norm_g(g_ctx)).chunk(2, dim=-1)
            film_out = (1.0 + torch.tanh(gamma)) * blues + beta
            alpha = torch.tanh(self.film_gate).to(dtype)
            blues = blues + alpha * (film_out - blues)
            blues = blues + self.b_ffn(self.norm_b_ffn(blues))

            # 3b. Blue -> Pink fusion (strictly dep_end <= pink.end in causal mode!)
            b_dn = self.blue_to_pink(self.norm_b_dn(blues))
            if mode == "causal":
                if lat.cbp_blue.numel() > 0:
                    msg = b_dn.index_select(0, lat.cbp_blue) + self.role_emb(lat.cbp_role).to(dtype)
                    p_agg = torch.zeros_like(pinks)
                    p_agg.index_add_(0, lat.cbp_pink, msg.to(p_agg.dtype))
                    pinks = pinks + p_agg / lat.cbp_pink_deg.to(dtype)
            else:
                if lat.bp_blue.numel() > 0:
                    msg = b_dn.index_select(0, lat.bp_blue) + self.role_emb(lat.bp_role).to(dtype)
                    p_agg = torch.zeros_like(pinks)
                    p_agg.index_add_(0, lat.bp_pink, msg.to(p_agg.dtype))
                    pinks = pinks + p_agg / lat.bp_pink_deg_bi.to(dtype)

            # In bidirectional mode, also refresh Green from refined Blues for downstream blocks / VICReg
            if mode == "bidirectional":
                g_agg2 = torch.zeros_like(greens)
                g_agg2.index_add_(0, lat.blue_to_green, self.blue_to_green(self.norm_b_up(blues)).to(g_agg2.dtype))
                g_new = g_new + 0.5 * (g_agg2 / lat.green_counts.to(dtype))

            return pinks, blues, g_new, last_delta


    class MasonryLM(nn.Module):
        """
        Treatment model: Byte-level Masonry-LM with 3-phase seam negotiation.

        Architecture:
          - Local causal byte encoder (byte emb + pos emb + depthwise causal conv1d + causal stem)
          - Pink pooling from causal byte states
          - L stacked MasonryBlocks (shared weights across causal & bidirectional modes!)
          - Byte-level causal decoder fusing latest causally visible Pink + Blue + Green prefix
          - Auxiliary heads: masked Blue bridge reconstructor (for L_bridge)
        """

        def __init__(
            self,
            dim: int,
            n_byte_layers: int,
            n_masonry_layers: int,
            n_heads: int,
            ffn_dim: int,
            max_seq_len: int = 512,
            n_ticks: int = 2,
            dropout: float = 0.0,
            use_prefix_cache: bool = False,
            cache_dropout: float = 0.25,
            cache_scale: float = 1.5,
        ):
            super().__init__()
            self.dim = dim
            self.max_seq_len = max_seq_len
            self.byte_emb = nn.Embedding(256, dim)
            self.pos_emb = nn.Embedding(max_seq_len, dim)
            # Strictly left-padded causal depthwise conv (kernel=3 -> reads [t-2, t-1, t])
            self.local_conv = nn.Conv1d(dim, dim, kernel_size=3, groups=dim, bias=True)
            self.local_proj = nn.Linear(dim, dim, bias=False)

            # Causal byte stem (produces local byte representations that feed Pink spans)
            n_stem = max(1, n_byte_layers // 2)
            n_dec = max(1, n_byte_layers - n_stem)
            self.stem_blocks = nn.ModuleList([
                TransformerBlock(dim, n_heads, ffn_dim, dropout) for _ in range(n_stem)
            ])

            # Lattice projections & Masonry Blocks
            self.blue_init = nn.Parameter(torch.zeros(1, dim))
            self.green_init = nn.Parameter(torch.zeros(1, dim))
            self.mask_blue_emb = nn.Parameter(torch.randn(1, dim) * 0.02)
            self.masonry_blocks = nn.ModuleList([
                MasonryBlock(dim, seam_dim=dim, n_ticks=n_ticks) for _ in range(n_masonry_layers)
            ])

            # Grounded lattice -> byte causal fusion
            self.fuse_proj = nn.Linear(3 * dim, dim, bias=False)
            self.fuse_gate = nn.Parameter(torch.zeros(dim))

            # Causal byte decoder
            self.dec_blocks = nn.ModuleList([
                TransformerBlock(dim, n_heads, ffn_dim, dropout) for _ in range(n_dec)
            ])
            self.norm_f = RMSNorm(dim)
            self.lm_head = nn.Linear(dim, 256, bias=False)
            self.lm_head.weight = self.byte_emb.weight

            # Bridge latent reconstruction head (for L_bridge)
            self.bridge_recon = nn.Sequential(
                RMSNorm(dim),
                nn.Linear(dim, dim),
            )
            self.apply(self._init_weights)
            self.prefix_cache: Optional[AlgorithmicPrefixCache] = (
                AlgorithmicPrefixCache(dim, scale=cache_scale, cache_dropout=cache_dropout)
                if use_prefix_cache
                else None
            )

        def _init_weights(self, m: nn.Module) -> None:
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

        def encode_bytes_and_pinks(self, x: torch.Tensor, lat: PackedLatticeBatch) -> Tuple[torch.Tensor, torch.Tensor]:
            B, T = x.shape
            pos = torch.arange(T, device=x.device)
            h = self.byte_emb(x) + self.pos_emb(pos)
            # Causal depthwise conv (pad left by 2, right by 0!)
            h_t = F.pad(h.transpose(1, 2), (2, 0))
            h = h + self.local_proj(F.silu(self.local_conv(h_t).transpose(1, 2)))
            for blk in self.stem_blocks:
                h = blk(h)

            # Pool causal byte states into Pink spans
            h_flat = h.reshape(B * T, self.dim)
            pinks = torch.zeros((lat.n_pinks, self.dim), dtype=h.dtype, device=h.device)
            pinks.index_add_(0, lat.byte_to_pink, h_flat)
            pinks = pinks / lat.pink_counts.to(h.dtype)
            return h, pinks

        def run_masonry(
            self,
            pinks: torch.Tensor,
            lat: PackedLatticeBatch,
            mode: str = "causal",
            blue_mask: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor]]:
            p = pinks
            b = self.blue_init.to(p.dtype).expand(lat.n_blues, -1).clone()
            g = self.green_init.to(p.dtype).expand(lat.n_greens, -1).clone()
            if blue_mask is not None and blue_mask.any():
                b[blue_mask] = self.mask_blue_emb.to(p.dtype)

            deltas: List[torch.Tensor] = []
            for mblk in self.masonry_blocks:
                p, b, g, delta = mblk(p, b, g, lat, mode=mode)
                deltas.append(delta)
            return p, b, g, deltas

        def forward(
            self,
            x: torch.Tensor,
            lat: PackedLatticeBatch,
            mode: str = "causal",
        ) -> torch.Tensor:
            B, T = x.shape
            h, pinks = self.encode_bytes_and_pinks(x, lat)
            p_out, b_out, g_out, _ = self.run_masonry(pinks, lat, mode=mode)

            # Gather strictly causally visible Pink / Blue / running Green prefix per byte t
            zero_row = torch.zeros((1, self.dim), dtype=h.dtype, device=h.device)
            p_pad = torch.cat([zero_row, p_out], dim=0)
            b_pad = torch.cat([zero_row, b_out], dim=0)
            g_ctx_per_blue = _segmented_prefix_mean(b_out, lat) if mode == "causal" else g_out.index_select(0, lat.blue_to_green)
            g_pad = torch.cat([zero_row, g_ctx_per_blue], dim=0)

            p_vis = p_pad.index_select(0, lat.last_vis_pink_p1).view(B, T, self.dim)
            b_vis = b_pad.index_select(0, lat.last_vis_blue_p1).view(B, T, self.dim)
            g_vis = g_pad.index_select(0, lat.last_vis_blue_p1).view(B, T, self.dim)

            fusion = self.fuse_proj(torch.cat([p_vis, b_vis, g_vis], dim=-1))
            h = h + torch.tanh(self.fuse_gate).to(h.dtype) * fusion

            for blk in self.dec_blocks:
                h = blk(h)
            h_norm = self.norm_f(h)
            logits = self.lm_head(h_norm)
            if self.prefix_cache is not None:
                return self.prefix_cache(h_norm, x, logits)
            return logits

        def compute_coupled_loss(
            self,
            x: torch.Tensor,
            y: torch.Tensor,
            lat: PackedLatticeBatch,
            lambda_seam: float = 0.05,
            lambda_bridge: float = 0.10,
            lambda_var: float = 0.05,
            mask_prob: float = 0.15,
        ) -> Tuple[torch.Tensor, Dict[str, float]]:
            # 1. Causal forward for L_byte
            B, T = x.shape
            h, pinks = self.encode_bytes_and_pinks(x, lat)
            p_c, b_c, _, _ = self.run_masonry(pinks, lat, mode="causal")

            zero_row = torch.zeros((1, self.dim), dtype=h.dtype, device=h.device)
            p_pad = torch.cat([zero_row, p_c], dim=0)
            b_pad = torch.cat([zero_row, b_c], dim=0)
            g_pad = torch.cat([zero_row, _segmented_prefix_mean(b_c, lat)], dim=0)

            p_vis = p_pad.index_select(0, lat.last_vis_pink_p1).view(B, T, self.dim)
            b_vis = b_pad.index_select(0, lat.last_vis_blue_p1).view(B, T, self.dim)
            g_vis = g_pad.index_select(0, lat.last_vis_blue_p1).view(B, T, self.dim)
            h_dec = h + torch.tanh(self.fuse_gate).to(h.dtype) * self.fuse_proj(torch.cat([p_vis, b_vis, g_vis], dim=-1))
            for blk in self.dec_blocks:
                h_dec = blk(h_dec)
            h_norm = self.norm_f(h_dec)
            logits = self.lm_head(h_norm)
            if self.prefix_cache is not None:
                log_probs = self.prefix_cache(h_norm, x, logits)
                l_byte = F.nll_loss(log_probs.reshape(-1, 256), y.reshape(-1))
            else:
                l_byte = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))

            # 2. Bidirectional forward for L_seam + VICReg + stop-grad targets for L_bridge
            # Detach byte stem slightly? No, let auxiliary losses shape the shared Masonry blocks
            # AND softly regularize Pink encoder.
            _, b_bi, g_bi, _ = self.run_masonry(pinks, lat, mode="bidirectional")

            # L_seam: stop-gradient JEPA overlap consistency
            # ||sg(W_L b_{k+1}) - W_R b_k||^2 + ||W_L b_{k+1} - sg(W_R b_k)||^2
            last_blk = self.masonry_blocks[-1]
            if lat.seam_left.numel() > 0:
                wr = last_blk.w_r(b_bi.index_select(0, lat.seam_left))
                wl = last_blk.w_l(b_bi.index_select(0, lat.seam_right))
                l_seam = (
                    (wl.detach() - wr).pow(2).mean()
                    + (wl - wr.detach()).pow(2).mean()
                )
            else:
                l_seam = l_byte.new_zeros(())

            # L_bridge: 15% masked Blue bridge latent reconstruction from neighboring Blues + Green frame
            n_blues = lat.n_blues
            if lambda_bridge > 0.0 and n_blues >= 4:
                blue_mask = torch.rand(n_blues, device=x.device) < mask_prob
                if not blue_mask.any():
                    blue_mask[0] = True
                # Reconstruct masked Blue latent from unmasked neighbor Blues + Green frame
                # Zero out masked Blues' Pink-lift contribution during reconstruction via detached neighbor context
                target_b = b_bi.detach()[blue_mask]
                b_masked = b_bi.clone()
                b_masked[blue_mask] = self.mask_blue_emb.to(b_masked.dtype)
                # Build neighbor average (strictly from left/right seams) + Green frame (excluding masked!)
                nbr_sum = torch.zeros_like(b_masked)
                nbr_cnt = torch.zeros((n_blues, 1), dtype=b_masked.dtype, device=b_masked.device)
                if lat.seam_left.numel() > 0:
                    valid_l = (~blue_mask[lat.seam_left]).to(b_masked.dtype).unsqueeze(-1)
                    valid_r = (~blue_mask[lat.seam_right]).to(b_masked.dtype).unsqueeze(-1)
                    nbr_sum.index_add_(0, lat.seam_right, b_masked.index_select(0, lat.seam_left) * valid_l)
                    nbr_cnt.index_add_(0, lat.seam_right, valid_l)
                    nbr_sum.index_add_(0, lat.seam_left, b_masked.index_select(0, lat.seam_right) * valid_r)
                    nbr_cnt.index_add_(0, lat.seam_left, valid_r)
                # Green mean excluding masked Blues
                unmasked_f = (~blue_mask).to(b_masked.dtype).unsqueeze(-1)
                g_sum = torch.zeros((lat.n_greens, self.dim), dtype=b_masked.dtype, device=b_masked.device)
                g_cnt = torch.zeros((lat.n_greens, 1), dtype=b_masked.dtype, device=b_masked.device)
                g_sum.index_add_(0, lat.blue_to_green, b_masked * unmasked_f)
                g_cnt.index_add_(0, lat.blue_to_green, unmasked_f)
                g_ctx = (g_sum / g_cnt.clamp_min(1.0)).index_select(0, lat.blue_to_green)
                nbr_ctx = nbr_sum / nbr_cnt.clamp_min(1.0)
                ctx_in = 0.5 * (nbr_ctx[blue_mask] + g_ctx[blue_mask])
                pred_b = self.bridge_recon(ctx_in)
                # Normalized MSE + cosine consistency so scale stays well-behaved
                l_bridge = F.mse_loss(pred_b, target_b)
            else:
                l_bridge = l_byte.new_zeros(())

            # L_anti_collapse: VICReg-style variance + covariance hinge on Blue & Green vectors
            l_var = _vicreg_loss(b_bi) + 0.5 * _vicreg_loss(g_bi)

            total = l_byte + lambda_seam * l_seam + lambda_bridge * l_bridge + lambda_var * l_var
            return total, {
                "l_byte": float(l_byte.detach().item()),
                "bpb_train": float(l_byte.detach().item() / math.log(2.0)),
                "l_seam": float(l_seam.detach().item()),
                "l_bridge": float(l_bridge.detach().item()),
                "l_var": float(l_var.detach().item()),
            }


    def _vicreg_loss(z: torch.Tensor, gamma: float = 1.0, eps: float = 1e-4) -> torch.Tensor:
        if z.shape[0] < 2:
            return z.new_zeros(())
        zf = z.float()
        std = torch.sqrt(zf.var(dim=0, unbiased=False) + eps)
        var_loss = F.relu(gamma - std).mean()
        zc = zf - zf.mean(dim=0, keepdim=True)
        d = zf.shape[1]
        cov = (zc.T @ zc) / max(1, zf.shape[0] - 1)
        off_diag = cov - torch.diag(torch.diag(cov))
        cov_loss = off_diag.pow(2).sum() / d
        return (var_loss + 0.04 * cov_loss).to(z.dtype)


    # -------------------------------------------------------------------------
    # Preset Builders with Strict Parameter Matching (<= 5% relative diff)
    # -------------------------------------------------------------------------

    def build_matched_models(
        preset: str,
        seq_len: int,
        device: torch.device,
        use_prefix_cache: bool = False,
        cache_dropout: float = 0.25,
        cache_scale: float = 1.5,
    ) -> Tuple[FlatByteTransformer, MasonryLM, Dict[str, object]]:
        cache_kw = dict(use_prefix_cache=use_prefix_cache, cache_dropout=cache_dropout, cache_scale=cache_scale)
        if preset == "smoke":
            # ~350K - 450K params each for fast CPU verification
            ctrl = FlatByteTransformer(dim=96, n_layers=3, n_heads=4, ffn_dim=224, max_seq_len=seq_len, **cache_kw)
            masonry = MasonryLM(dim=64, n_byte_layers=2, n_masonry_layers=2, n_heads=4, ffn_dim=192, max_seq_len=seq_len, n_ticks=2, **cache_kw)
            # Fine-tune control ffn_dim automatically if needed to hit <= 5% match
            target_p = count_parameters(masonry)
            # Search closest ffn_dim for Control with same dim/n_layers
            best_ctrl = ctrl
            best_diff = abs(count_parameters(ctrl) - target_p)
            for ffn in range(96, 448, 8):
                cand = FlatByteTransformer(dim=96, n_layers=3, n_heads=4, ffn_dim=ffn, max_seq_len=seq_len, **cache_kw)
                d = abs(count_parameters(cand) - target_p)
                if d < best_diff:
                    best_diff = d
                    best_ctrl = cand
            ctrl = best_ctrl
        elif preset == "rtx3060_kres":
            # ~2.45M params each, strictly matched (<= 1% diff), comfortable in 6.1 GB VRAM with AMP
            masonry = MasonryLM(dim=160, n_byte_layers=4, n_masonry_layers=2, n_heads=8, ffn_dim=448, max_seq_len=seq_len, n_ticks=2, **cache_kw)
            ctrl = FlatByteTransformer(dim=160, n_layers=6, n_heads=8, ffn_dim=608, max_seq_len=seq_len, **cache_kw)
        elif preset == "gpu_10m":
            # ~10M params each sized cleanly for Colab T4
            masonry = MasonryLM(dim=256, n_byte_layers=6, n_masonry_layers=4, n_heads=8, ffn_dim=768, max_seq_len=seq_len, n_ticks=2, **cache_kw)
            target_p = count_parameters(masonry)
            best_ctrl = None
            best_diff = float("inf")
            for n_layers in (10, 11, 12, 13):
                for ffn in range(512, 1024, 32):
                    cand = FlatByteTransformer(dim=256, n_layers=n_layers, n_heads=8, ffn_dim=ffn, max_seq_len=seq_len, **cache_kw)
                    d = abs(count_parameters(cand) - target_p)
                    if d < best_diff:
                        best_diff = d
                        best_ctrl = cand
            assert best_ctrl is not None
            ctrl = best_ctrl
        else:
            raise ValueError(f"Unknown preset: {preset}")

        p_ctrl = count_parameters(ctrl)
        p_mas = count_parameters(masonry)
        rel_diff = abs(p_mas - p_ctrl) / p_ctrl
        assert rel_diff <= 0.05, (
            f"Parameter count mismatch exceeds 5%: control={p_ctrl:,}, masonry={p_mas:,}, rel_diff={rel_diff:.4%}"
        )
        ctrl.to(device)
        masonry.to(device)
        return ctrl, masonry, {
            "params_control": p_ctrl,
            "params_masonry": p_mas,
            "rel_diff": rel_diff,
            "prefix_cache_params_control": count_parameters(ctrl.prefix_cache) if ctrl.prefix_cache is not None else 0,
            "prefix_cache_params_masonry": count_parameters(masonry.prefix_cache) if masonry.prefix_cache is not None else 0,
        }


    def _byte_loss(model: nn.Module, out: torch.Tensor, target: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
        if getattr(model, "prefix_cache", None) is not None:
            return F.nll_loss(out.reshape(-1, 256), target.reshape(-1), reduction=reduction)
        return F.cross_entropy(out.reshape(-1, 256), target.reshape(-1), reduction=reduction)


    # -------------------------------------------------------------------------
    # Strict PyTorch Causality Leak Unit Check (max_abs_diff == 0.0!)
    # -------------------------------------------------------------------------

    @torch.no_grad()
    def verify_torch_causality_leak(
        ctrl: FlatByteTransformer,
        masonry: MasonryLM,
        pmi_table: PMITable,
        device: torch.device,
        seq_len: int = 128,
        corpus_mode: str = "synthetic",
    ) -> Dict[str, object]:
        ctrl.eval()
        masonry.eval()
        prev_det = torch.are_deterministic_algorithms_enabled()
        det_enabled = False
        if device.type == "cuda" and os.environ.get("CUBLAS_WORKSPACE_CONFIG"):
            torch.use_deterministic_algorithms(True)
            det_enabled = True
        try:
            if corpus_mode == "kres":
                base = (
                    b"def-fn min-u64 ring 0 from a against b to out {\n"
                    b"    if a <= b {\n"
                    b"        set-val of a to out\n"
                    b"    } else {\n"
                    b"        set-val of b to out\n"
                    b"    }\n"
                    b"}\n"
                )
            else:
                base = (
                    b"The silver bridge crosses the silent valley beneath a crimson sky! "
                    b"Interlocking masonry beams negotiate local seam strain quickly and cleanly. "
                )
            while len(base) < seq_len:
                base += base
            base = base[:seq_len]
            x0 = torch.tensor(list(base), dtype=torch.long, device=device).unsqueeze(0)
            lat0 = pack_lattices([base], pmi_table, device=device, verify=True)

            logits_c0 = ctrl(x0)
            logits_m0 = masonry(x0, lat0, mode="causal")

            max_diff_ctrl = 0.0
            max_diff_mas = 0.0
            checks = 0
            positions = [p for p in [5, 16, 33, 52, 74, 99, 118] if p < seq_len - 1]
            for t in positions:
                # Test mutating t+1 (immediate next byte), mid-word/space, and far future
                mut_indices = sorted({t + 1, min(seq_len - 1, t + 3), min(seq_len - 1, t + 11)})
                for t_prime in mut_indices:
                    mut = bytearray(base)
                    mut[t_prime] = ord("Q") if mut[t_prime] != ord("Q") else ord(" ")
                    mut_b = bytes(mut)
                    x1 = torch.tensor(list(mut_b), dtype=torch.long, device=device).unsqueeze(0)
                    lat1 = pack_lattices([mut_b], pmi_table, device=device, verify=True)

                    logits_c1 = ctrl(x1)
                    logits_m1 = masonry(x1, lat1, mode="causal")

                    dc = float((logits_c0[0, : t + 1] - logits_c1[0, : t + 1]).abs().max().item())
                    dm = float((logits_m0[0, : t + 1] - logits_m1[0, : t + 1]).abs().max().item())
                    max_diff_ctrl = max(max_diff_ctrl, dc)
                    max_diff_mas = max(max_diff_mas, dm)
                    assert dc == 0.0, f"Control CAUSALITY LEAK at t={t}, t'={t_prime}: max_diff={dc}"
                    assert dm == 0.0, f"MasonryLM CAUSALITY LEAK at t={t}, t'={t_prime}: max_diff={dm}"
                    checks += 1

            return {
                "passed": True,
                "checks": checks,
                "control_max_abs_diff": max_diff_ctrl,
                "masonry_max_abs_diff": max_diff_mas,
            }
        finally:
            if det_enabled:
                torch.use_deterministic_algorithms(prev_det)


    # -------------------------------------------------------------------------
    # Batching, Exact BPB Evaluation, and Kill-Criteria Tests 1, 2, 3
    # -------------------------------------------------------------------------

    def make_chunks(data: bytes, seq_len: int, stride: Optional[int] = None, max_chunks: Optional[int] = None) -> List[bytes]:
        if stride is None:
            stride = seq_len
        chunks: List[bytes] = []
        # Need seq_len + 1 bytes to form (x, y) pairs of length seq_len
        for start in range(0, len(data) - seq_len - 1, stride):
            chunks.append(data[start : start + seq_len + 1])
            if max_chunks is not None and len(chunks) >= max_chunks:
                break
        return chunks


    @torch.no_grad()
    def eval_bpb(
        model: nn.Module,
        chunks: Sequence[bytes],
        batch_size: int,
        pmi_table: PMITable,
        device: torch.device,
        is_masonry: bool,
    ) -> float:
        model.eval()
        total_nll = 0.0
        total_bytes = 0
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            xs = [c[:-1] for c in batch]
            ys = [c[1:] for c in batch]
            x_t = torch.tensor([list(b) for b in xs], dtype=torch.long, device=device)
            y_t = torch.tensor([list(b) for b in ys], dtype=torch.long, device=device)
            if is_masonry:
                lat = pack_lattices(xs, pmi_table, device=device, verify=False)
                out = model(x_t, lat, mode="causal")
            else:
                out = model(x_t)
            nll = _byte_loss(model, out, y_t, reduction="sum")
            total_nll += float(nll.item())
            total_bytes += int(y_t.numel())
        return total_nll / (max(1, total_bytes) * math.log(2.0))


    @torch.no_grad()
    def eval_prefix_cache_diagnostics(
        model: nn.Module,
        chunks: Sequence[bytes],
        batch_size: int,
        pmi_table: PMITable,
        device: torch.device,
        is_masonry: bool,
    ) -> Optional[Dict[str, float]]:
        cache: Optional[AlgorithmicPrefixCache] = getattr(model, "prefix_cache", None)
        if cache is None or not chunks:
            return None
        model.eval()
        sum_w = 0.0
        sum_match = 0.0
        sum_depth_active = 0.0
        total_pos = 0
        total_active = 0
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            xs = [c[:-1] for c in batch]
            x_t = torch.tensor([list(b) for b in xs], dtype=torch.long, device=device)
            if is_masonry:
                lat = pack_lattices(xs, pmi_table, device=device, verify=False)
                B, T = x_t.shape
                h, pinks = model.encode_bytes_and_pinks(x_t, lat)  # type: ignore[operator]
                p_out, b_out, _, _ = model.run_masonry(pinks, lat, mode="causal")  # type: ignore[operator]
                zero_row = torch.zeros((1, model.dim), dtype=h.dtype, device=h.device)
                p_pad = torch.cat([zero_row, p_out], dim=0)
                b_pad = torch.cat([zero_row, b_out], dim=0)
                g_pad = torch.cat([zero_row, _segmented_prefix_mean(b_out, lat)], dim=0)
                p_vis = p_pad.index_select(0, lat.last_vis_pink_p1).view(B, T, model.dim)
                b_vis = b_pad.index_select(0, lat.last_vis_blue_p1).view(B, T, model.dim)
                g_vis = g_pad.index_select(0, lat.last_vis_blue_p1).view(B, T, model.dim)
                h = h + torch.tanh(model.fuse_gate).to(h.dtype) * model.fuse_proj(torch.cat([p_vis, b_vis, g_vis], dim=-1))
                for blk in model.dec_blocks:
                    h = blk(h)
                h_norm = model.norm_f(h)
                logits = model.lm_head(h_norm)
            else:
                B, T = x_t.shape
                pos = torch.arange(T, device=x_t.device)
                h = model.byte_emb(x_t) + model.pos_emb(pos)
                for blk in model.blocks:
                    h = blk(h)
                h_norm = model.norm_f(h)
                logits = model.lm_head(h_norm)
            _, w, has_match, norm_depth = cache(h_norm, x_t, logits, return_diagnostics=True)
            sum_w += float(w.sum().item())
            sum_match += float(has_match.sum().item())
            active = has_match > 0.5
            sum_depth_active += float((norm_depth * 7.0 * active.float()).sum().item())
            total_pos += int(w.numel())
            total_active += int(active.sum().item())
        return {
            "mean_gate_w": sum_w / max(1, total_pos),
            "mean_gate_w_active": sum_w / max(1, total_active),
            "match_rate": sum_match / max(1, total_pos),
            "mean_active_depth": sum_depth_active / max(1, total_active),
        }


    @torch.no_grad()
    def eval_infill_accuracy(
        model: nn.Module,
        infill_cases: Sequence[Dict[str, object]],
        pmi_table: PMITable,
        device: torch.device,
        is_masonry: bool,
        max_seq_len: int,
    ) -> Dict[str, float]:
        """Exact byte-level candidate log-likelihood scoring for masked-word infill."""
        if not infill_cases:
            return {"accuracy": 0.0, "n_cases": 0}
        model.eval()
        correct = 0
        for case in infill_cases:
            prefix: str = str(case["prefix"])
            suffix: str = str(case["suffix"])
            target: str = str(case["target"])
            options: List[str] = list(case["options"])  # type: ignore[arg-type]

            best_opt = options[0]
            best_lp = -1e18
            for opt in options:
                full = (prefix + opt + suffix).encode("utf-8")
                if len(full) > max_seq_len + 1:
                    full = full[-(max_seq_len + 1):]
                if len(full) < 2:
                    continue
                x_b = full[:-1]
                y_b = full[1:]
                x_t = torch.tensor(list(x_b), dtype=torch.long, device=device).unsqueeze(0)
                y_t = torch.tensor(list(y_b), dtype=torch.long, device=device).unsqueeze(0)
                if is_masonry:
                    lat = pack_lattices([x_b], pmi_table, device=device, verify=False)
                    out = model(x_t, lat, mode="causal")
                else:
                    out = model(x_t)
                lp = -float(_byte_loss(model, out, y_t, reduction="sum").item())
                if lp > best_lp:
                    best_lp = lp
                    best_opt = opt
            if best_opt == target:
                correct += 1
        return {
            "accuracy": correct / len(infill_cases),
            "n_cases": len(infill_cases),
        }


    @torch.no_grad()
    def eval_test3_strain_localization(
        masonry: MasonryLM,
        strain_cases: Sequence[Dict[str, object]],
        pmi_table: PMITable,
        device: torch.device,
        max_seq_len: int,
    ) -> Dict[str, object]:
        """
        Test 3 (Local Strain Localization):
        Perturb 1 word mid-sentence, run mode="bidirectional", measure ||Delta_{k,k+1}||
        shift across every Blue seam, and compare covering seams vs distant seams (>= 2 away).
        """
        masonry.eval()
        all_cov_shifts: List[float] = []
        all_dist_shifts: List[float] = []
        all_ratios: List[float] = []
        example_profile: Optional[Dict[str, object]] = None

        per_case: List[Dict[str, object]] = []
        for case in strain_cases:
            clean_b = str(case["clean"]).encode("utf-8")[:max_seq_len]
            pert_b = str(case["perturbed"]).encode("utf-8")[:max_seq_len]
            ws = int(case["word_byte_start"])
            we = int(case["word_byte_end"])
            if we > len(clean_b):
                continue

            lat_c = pack_lattices([clean_b], pmi_table, device=device, verify=False)
            lat_p = pack_lattices([pert_b], pmi_table, device=device, verify=False)
            if len(lat_c.seam_left) != len(lat_p.seam_left) or lat_c.seam_left.numel() < 5:
                continue

            xc = torch.tensor(list(clean_b), dtype=torch.long, device=device).unsqueeze(0)
            xp = torch.tensor(list(pert_b), dtype=torch.long, device=device).unsqueeze(0)

            _, pc = masonry.encode_bytes_and_pinks(xc, lat_c)
            _, _, _, deltas_c = masonry.run_masonry(pc, lat_c, mode="bidirectional")
            _, pp = masonry.encode_bytes_and_pinks(xp, lat_p)
            _, _, _, deltas_p = masonry.run_masonry(pp, lat_p, mode="bidirectional")

            # Use final Masonry block seam residual Delta_{k, k+1}
            dc = deltas_c[-1]  # [S, d]
            dp = deltas_p[-1]  # [S, d]
            norm_shift = (dp - dc).norm(dim=-1).cpu().tolist()
            clean_norm = dc.norm(dim=-1).cpu().tolist()
            pert_norm = dp.norm(dim=-1).cpu().tolist()

            # Classify each seam as covering (any byte overlap with perturbed word's Blues)
            cov_indices = []
            for s_idx in range(len(norm_shift)):
                kl = int(lat_c.seam_left[s_idx].item())
                kr = int(lat_c.seam_right[s_idx].item())
                s0, e0 = lat_c.blue_byte_spans[kl]
                s1, e1 = lat_c.blue_byte_spans[kr]
                if (s0 < we and e0 > ws) or (s1 < we and e1 > ws):
                    cov_indices.append(s_idx)

            if not cov_indices:
                continue
            cov_set = set(cov_indices)
            dist_indices = [
                s_idx for s_idx in range(len(norm_shift))
                if all(abs(s_idx - ci) >= 2 for ci in cov_indices)
            ]
            if not dist_indices:
                continue

            cov_vals = [norm_shift[i] for i in cov_indices]
            dist_vals = [norm_shift[i] for i in dist_indices]
            mean_cov = float(np.mean(cov_vals))
            mean_dist = float(np.mean(dist_vals))
            ratio = mean_cov / max(mean_dist, 1e-8)

            all_cov_shifts.extend(cov_vals)
            all_dist_shifts.extend(dist_vals)
            all_ratios.append(ratio)

            entry: Dict[str, object] = {
                "old_word": str(case["old_word"]),
                "new_word": str(case["new_word"]),
                "mean_covering": mean_cov,
                "mean_distant": mean_dist,
                "ratio": ratio,
                "n_seams": len(norm_shift),
                "n_covering": len(cov_indices),
                "n_distant": len(dist_indices),
            }
            for extra_k in ("file", "line", "clean_rc", "mut_rc", "mut_manifest_rc", "category", "source", "verify_mode", "error_snippet"):
                if extra_k in case:
                    entry[extra_k] = case[extra_k]
            per_case.append(entry)

            if example_profile is None:
                labels = []
                for s_idx in range(len(norm_shift)):
                    if s_idx in cov_set:
                        labels.append("covering")
                    elif s_idx in dist_indices:
                        labels.append("distant")
                    else:
                        labels.append("adjacent")
                example_profile = {
                    "clean": str(case["clean"]),
                    "perturbed": str(case["perturbed"]),
                    "old_word": str(case["old_word"]),
                    "new_word": str(case["new_word"]),
                    "seam_shifts": norm_shift,
                    "clean_delta_norms": clean_norm,
                    "pert_delta_norms": pert_norm,
                    "seam_labels": labels,
                    "ratio": ratio,
                }

        mean_cov_all = float(np.mean(all_cov_shifts)) if all_cov_shifts else 0.0
        mean_dist_all = float(np.mean(all_dist_shifts)) if all_dist_shifts else 0.0
        global_ratio = mean_cov_all / max(mean_dist_all, 1e-8)
        median_ratio = float(np.median(all_ratios)) if all_ratios else 0.0
        return {
            "n_cases": len(all_ratios),
            "mean_covering_shift": mean_cov_all,
            "mean_distant_shift": mean_dist_all,
            "spike_to_baseline_ratio": global_ratio,
            "median_case_ratio": median_ratio,
            "passed_gt_2x": bool(global_ratio >= 2.0),
            "per_case": per_case,
            "example_profile": example_profile,
        }


    def _random_expected_top3(n_seams: int, n_cov: int) -> float:
        if n_seams <= 0 or n_cov <= 0:
            return 0.0
        k = min(3, n_seams)
        if n_seams - n_cov < k:
            return 1.0
        prob_miss = 1.0
        for j in range(k):
            prob_miss *= (n_seams - n_cov - j) / (n_seams - j)
        return 1.0 - prob_miss


    def _random_expected_mrr(n_seams: int, n_cov: int) -> float:
        if n_seams <= 0 or n_cov <= 0:
            return 0.0
        if n_cov >= n_seams:
            return 1.0
        mrr = 0.0
        prob_prefix_miss = 1.0
        for r in range(1, n_seams - n_cov + 2):
            prob_hit_at_r = prob_prefix_miss * (n_cov / (n_seams - r + 1))
            mrr += prob_hit_at_r / r
            prob_prefix_miss *= (n_seams - n_cov - (r - 1)) / (n_seams - (r - 1))
        return mrr


    def _best_covering_rank_stats(scores: np.ndarray, cov_indices: Sequence[int]) -> Dict[str, object]:
        """Return 1-indexed rank of highest-scoring covering seam (plus tie diagnostics)."""
        cov_set = set(cov_indices)
        best_cov_score = max(float(scores[i]) for i in cov_indices)
        n_strictly_gt = int(np.sum(scores > best_cov_score))
        n_tied_non_cov = sum(
            1 for j in range(len(scores)) if j not in cov_set and float(scores[j]) == best_cov_score
        )
        # Optimistic rank (best case on ties), pessimistic rank (worst case on ties),
        # and midpoint tie rank (strictly honest; equals exact rank when no ties).
        rank_opt = n_strictly_gt + 1
        rank_pess = n_strictly_gt + n_tied_non_cov + 1
        order = np.argsort(-scores, kind="mergesort")
        first_pos = 1
        for pos, idx in enumerate(order, start=1):
            if int(idx) in cov_set:
                first_pos = pos
                break
        # Conservative tie-aware expected rank across non-cov ties (same as exact when n_tied_non_cov==0)
        rank_mid = 0.5 * (rank_opt + rank_pess)
        return {
            "rank_opt": rank_opt,
            "rank_pess": rank_pess,
            "rank_mid": float(rank_mid),
            "rank_det": first_pos,
            "n_tied_non_cov": n_tied_non_cov,
            "top1": bool(rank_pess <= 1),
            "top3": bool(rank_pess <= 3),
            "top1_opt": bool(rank_opt <= 1),
            "top3_opt": bool(rank_opt <= 3),
            "rr": 1.0 / rank_pess,
            "rr_opt": 1.0 / rank_opt,
        }


    @torch.no_grad()
    def eval_test4c_unpaired_localization(
        ctrl: FlatByteTransformer,
        masonry: MasonryLM,
        cases: Sequence[Dict[str, object]],
        pmi_table: PMITable,
        device: torch.device,
        max_seq_len: int,
    ) -> Dict[str, object]:
        """
        Test 4c: Unpaired Single-File Bug Localization (NO Clean Twin!).

        Feeds ONLY the buggy bytes (`perturbed`) to both models:
          - Masonry-LM (bidirectional mode): scores every seam s=(kl, kr) by raw
            un-differenced seam discrepancy norm ||Delta_s||_2 (and verifies z-scored
            ||Delta_s||_2 yields the identical ranking within the file).
          - Control (Flat Byte Transformer, causal mode): computes per-byte NLL
            `-log p(x_t | x_{<t})` for t in [1, L) on the exact same buggy bytes,
            and aggregates over the EXACT same seam candidate set using:
              * Union byte span [min(s0, s1), max(e0, e1)): max_byte_nll & mean_byte_nll
              * Overlap byte span [max(s0, s1), min(e0, e1)): max_byte_nll & mean_byte_nll
            (fallback to union span only if an overlap span contains no causal byte t>=1).

        A hit at rank k means at least one seam in the top-k ranked seams covers the
        mutated byte range [word_byte_start, word_byte_end).
        """
        ctrl.eval()
        masonry.eval()
        prev_det = torch.are_deterministic_algorithms_enabled()
        det_enabled = False
        if device.type == "cuda" and os.environ.get("CUBLAS_WORKSPACE_CONFIG"):
            torch.use_deterministic_algorithms(True)
            det_enabled = True
        try:
            scorer_names = [
                "masonry_raw_delta",
                "masonry_zscore_delta",
                "flat_max_nll_union",
                "flat_mean_nll_union",
                "flat_max_nll_overlap",
                "flat_mean_nll_overlap",
            ]
            per_case: List[Dict[str, object]] = []
            zscore_all_identical = True
            zscore_max_rank_mismatch = 0

            for case in cases:
                # STRICT NO-CLEAN-TWIN: never read case["clean"]!
                pert_b = str(case["perturbed"]).encode("utf-8")[:max_seq_len]
                ws = int(case["word_byte_start"])
                we = int(case["word_byte_end"])
                cat = str(case.get("category", "lexical"))
                if len(pert_b) < 2 or we > len(pert_b):
                    continue

                lat_p = pack_lattices([pert_b], pmi_table, device=device, verify=False)
                n_seams = int(lat_p.seam_left.numel())
                if n_seams < 5:
                    continue

                # Covering seams on the buggy file's lattice (union of left & right Blue bridges)
                cov_indices: List[int] = []
                union_spans: List[Tuple[int, int]] = []
                overlap_spans: List[Tuple[int, int]] = []
                for s_idx in range(n_seams):
                    kl = int(lat_p.seam_left[s_idx].item())
                    kr = int(lat_p.seam_right[s_idx].item())
                    s0, e0 = lat_p.blue_byte_spans[kl]
                    s1, e1 = lat_p.blue_byte_spans[kr]
                    union_spans.append((min(s0, s1), max(e0, e1)))
                    overlap_spans.append((max(s0, s1), min(e0, e1)))
                    if (s0 < we and e0 > ws) or (s1 < we and e1 > ws):
                        cov_indices.append(s_idx)

                if not cov_indices:
                    continue
                cov_set = set(cov_indices)
                dist_indices = [
                    s_idx for s_idx in range(n_seams)
                    if all(abs(s_idx - ci) >= 2 for ci in cov_indices)
                ]
                if not dist_indices:
                    continue

                # --- Masonry-LM (bidirectional, buggy file ONLY) ---
                xp = torch.tensor(list(pert_b), dtype=torch.long, device=device).unsqueeze(0)
                _, pp = masonry.encode_bytes_and_pinks(xp, lat_p)
                _, _, _, deltas_p = masonry.run_masonry(pp, lat_p, mode="bidirectional")
                mas_raw = deltas_p[-1].norm(dim=-1).float().cpu().numpy().astype(np.float64)
                mas_mean = float(np.mean(mas_raw))
                mas_std = float(np.std(mas_raw))
                mas_z = (mas_raw - mas_mean) / (mas_std if mas_std > 1e-12 else 1.0)

                # Check exact ranking equivalence between raw and z-scored ||Delta_s||_2
                raw_order = np.argsort(-mas_raw, kind="mergesort")
                z_order = np.argsort(-mas_z, kind="mergesort")
                if not np.array_equal(raw_order, z_order):
                    # Allow strictly floating-point tie rounding check
                    n_diff = int(np.sum(raw_order != z_order))
                    zscore_max_rank_mismatch = max(zscore_max_rank_mismatch, n_diff)
                    zscore_all_identical = False

                # --- Control Flat Byte Transformer (causal, buggy file ONLY) ---
                L = len(pert_b)
                x_c = torch.tensor(list(pert_b[:-1]), dtype=torch.long, device=device).unsqueeze(0)
                y_c = torch.tensor(list(pert_b[1:]), dtype=torch.long, device=device).unsqueeze(0)
                out_c = ctrl(x_c)
                nll_pred = _byte_loss(ctrl, out_c, y_c, reduction="none").float().cpu().numpy().astype(np.float64)
                # Align byte_nll[b] = -log p(pert_b[b] | pert_b[:b]) for b >= 1
                byte_nll = np.full(L, np.nan, dtype=np.float64)
                byte_nll[1:] = nll_pred

                flat_max_u = np.zeros(n_seams, dtype=np.float64)
                flat_mean_u = np.zeros(n_seams, dtype=np.float64)
                flat_max_o = np.zeros(n_seams, dtype=np.float64)
                flat_mean_o = np.zeros(n_seams, dtype=np.float64)
                overlap_empty_fallbacks = 0
                for s_idx in range(n_seams):
                    us, ue = union_spans[s_idx]
                    u_slice = byte_nll[max(1, us) : min(L, ue)]
                    if u_slice.size == 0:
                        raise ValueError(f"Empty causal union span [{us}, {ue}) for L={L}")
                    flat_max_u[s_idx] = float(np.max(u_slice))
                    flat_mean_u[s_idx] = float(np.mean(u_slice))

                    os_, oe_ = overlap_spans[s_idx]
                    o_slice = byte_nll[max(1, os_) : min(L, oe_)]
                    if o_slice.size == 0:
                        overlap_empty_fallbacks += 1
                        flat_max_o[s_idx] = flat_max_u[s_idx]
                        flat_mean_o[s_idx] = flat_mean_u[s_idx]
                    else:
                        flat_max_o[s_idx] = float(np.max(o_slice))
                        flat_mean_o[s_idx] = float(np.mean(o_slice))

                score_map = {
                    "masonry_raw_delta": mas_raw,
                    "masonry_zscore_delta": mas_z,
                    "flat_max_nll_union": flat_max_u,
                    "flat_mean_nll_union": flat_mean_u,
                    "flat_max_nll_overlap": flat_max_o,
                    "flat_mean_nll_overlap": flat_mean_o,
                }
                ranks: Dict[str, Dict[str, object]] = {
                    name: _best_covering_rank_stats(arr, cov_indices)
                    for name, arr in score_map.items()
                }

                n_cov = len(cov_indices)
                row: Dict[str, object] = {
                    "category": cat,
                    "file": str(case.get("file", "")),
                    "line": int(case.get("line", 0)),
                    "old_word": str(case.get("old_word", "")),
                    "new_word": str(case.get("new_word", "")),
                    "n_bytes": L,
                    "word_byte_start": ws,
                    "word_byte_end": we,
                    "n_seams": n_seams,
                    "n_covering": n_cov,
                    "n_distant": len(dist_indices),
                    "random_top1": n_cov / n_seams,
                    "random_top3": _random_expected_top3(n_seams, n_cov),
                    "random_mrr": _random_expected_mrr(n_seams, n_cov),
                    "masonry_cov_mean_norm": float(np.mean(mas_raw[cov_indices])),
                    "masonry_dist_mean_norm": float(np.mean(mas_raw[dist_indices])),
                    "masonry_cov_mean_z": float(np.mean(mas_z[cov_indices])),
                    "flat_max_union_cov_mean": float(np.mean(flat_max_u[cov_indices])),
                    "flat_max_union_dist_mean": float(np.mean(flat_max_u[dist_indices])),
                    "overlap_empty_fallbacks": overlap_empty_fallbacks,
                    "ranks": ranks,
                }
                for extra_k in ("source", "verify_mode", "clean_rc", "mut_manifest_rc", "mut_rc", "error_snippet"):
                    if extra_k in case:
                        row[extra_k] = case[extra_k]
                per_case.append(row)
        finally:
            if det_enabled:
                torch.use_deterministic_algorithms(prev_det)

        def _summarize(subset: Sequence[Dict[str, object]]) -> Dict[str, object]:
            n = len(subset)
            if n == 0:
                return {"n_cases": 0}
            rand_top1 = float(np.mean([float(r["random_top1"]) for r in subset]))
            rand_top3 = float(np.mean([float(r["random_top3"]) for r in subset]))
            rand_mrr = float(np.mean([float(r["random_mrr"]) for r in subset]))
            mean_seams = float(np.mean([int(r["n_seams"]) for r in subset]))
            mean_cov = float(np.mean([int(r["n_covering"]) for r in subset]))
            scorers_out: Dict[str, Dict[str, object]] = {}
            for sname in scorer_names:
                rlist = [r["ranks"][sname] for r in subset]  # type: ignore[index]
                scorers_out[sname] = {
                    "top1": float(np.mean([1.0 if x["top1"] else 0.0 for x in rlist])),
                    "top3": float(np.mean([1.0 if x["top3"] else 0.0 for x in rlist])),
                    "mrr": float(np.mean([float(x["rr"]) for x in rlist])),
                    "top1_opt": float(np.mean([1.0 if x["top1_opt"] else 0.0 for x in rlist])),
                    "top3_opt": float(np.mean([1.0 if x["top3_opt"] else 0.0 for x in rlist])),
                    "mrr_opt": float(np.mean([float(x["rr_opt"]) for x in rlist])),
                    "n_tied_cases": sum(1 for x in rlist if int(x["n_tied_non_cov"]) > 0),
                }
            return {
                "n_cases": n,
                "mean_n_seams": mean_seams,
                "mean_n_covering": mean_cov,
                "random_top1": rand_top1,
                "random_top3": rand_top3,
                "random_mrr": rand_mrr,
                "scorers": scorers_out,
            }

        categories = ["lexical", "ring_violation", "semantic_logic"]
        by_category: Dict[str, Dict[str, object]] = {}
        for cat in categories:
            by_category[cat] = _summarize([r for r in per_case if r["category"] == cat])

        return {
            "span_definition": (
                "Union byte span [min(s0, s1), max(e0, e1)) of the two Blue bridges (kl, kr) of seam s "
                "(matches covering-seam ground-truth label); overlap byte span [max(s0, s1), min(e0, e1)) "
                "also reported. Causal per-byte NLL uses byte_nll[b] = -log p(x_b | x_{<b}) for b >= 1."
            ),
            "no_clean_twin": True,
            "zscore_ranking_identical": zscore_all_identical,
            "zscore_max_rank_mismatch": zscore_max_rank_mismatch,
            "overall": _summarize(per_case),
            "by_category": by_category,
            "per_case": per_case,
        }


    def compute_bytes_to_match(
        curve: Sequence[Dict[str, float]],
        target_bpb: float,
    ) -> Optional[float]:
        """Linear interpolation to find earliest training bytes where val_bpb <= target_bpb."""
        for i, pt in enumerate(curve):
            if pt["val_bpb"] <= target_bpb:
                if i == 0:
                    return float(pt["bytes_seen"])
                prev = curve[i - 1]
                y0, y1 = prev["val_bpb"], pt["val_bpb"]
                x0, x1 = prev["bytes_seen"], pt["bytes_seen"]
                if y0 == y1:
                    return float(x1)
                frac = (y0 - target_bpb) / (y0 - y1)
                return float(x0 + frac * (x1 - x0))
        return None


    def train_one_model(
        name: str,
        model: nn.Module,
        train_chunks: Sequence[bytes],
        val_chunks: Sequence[bytes],
        pmi_table: PMITable,
        device: torch.device,
        is_masonry: bool,
        steps: int,
        batch_size: int,
        lr: float,
        eval_every: int,
        use_amp: bool,
        seed: int,
        lambda_seam: float = 0.05,
        lambda_bridge: float = 0.10,
        lambda_var: float = 0.05,
    ) -> Tuple[List[Dict[str, float]], List[Dict[str, float]]]:
        rng = random.Random(seed)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
        warmup_steps = max(1, min(steps // 10, max(5, steps // 20)))

        def _lr_lambda(step_idx: int) -> float:
            if step_idx < warmup_steps:
                return float(step_idx + 1) / float(warmup_steps)
            progress = float(step_idx - warmup_steps) / float(max(1, steps - warmup_steps))
            cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
            return 0.1 + 0.9 * cosine

        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
        scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda"))

        eval_curve: List[Dict[str, float]] = []
        aux_logs: List[Dict[str, float]] = []
        bytes_seen = 0
        t0 = time.perf_counter()

        # Step 0 baseline evaluation
        bpb0 = eval_bpb(model, val_chunks, batch_size, pmi_table, device, is_masonry)
        eval_curve.append({"step": 0, "bytes_seen": 0, "val_bpb": bpb0, "elapsed_s": 0.0})
        print(f"[{name}] step {0:4d}/{steps} | bytes={0:9d} | val_bpb={bpb0:.4f}")

        for step in range(1, steps + 1):
            model.train()
            batch = [train_chunks[rng.randrange(len(train_chunks))] for _ in range(batch_size)]
            xs = [c[:-1] for c in batch]
            ys = [c[1:] for c in batch]
            x_t = torch.tensor([list(b) for b in xs], dtype=torch.long, device=device)
            y_t = torch.tensor([list(b) for b in ys], dtype=torch.long, device=device)
            bytes_seen += int(y_t.numel())

            opt.zero_grad(set_to_none=True)
            amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(use_amp and device.type == "cuda")):
                if is_masonry:
                    lat = pack_lattices(xs, pmi_table, device=device, verify=False)
                    loss, stats = model.compute_coupled_loss(
                        x_t, y_t, lat,
                        lambda_seam=lambda_seam,
                        lambda_bridge=lambda_bridge,
                        lambda_var=lambda_var,
                    )
                else:
                    out = model(x_t)
                    loss = _byte_loss(model, out, y_t, reduction="mean")
                    stats = {"l_byte": float(loss.detach().item()), "bpb_train": float(loss.detach().item() / math.log(2.0))}

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            scheduler.step()

            stats["step"] = step
            stats["bytes_seen"] = bytes_seen
            aux_logs.append(stats)

            if step % eval_every == 0 or step == steps:
                vb = eval_bpb(model, val_chunks, batch_size, pmi_table, device, is_masonry)
                elapsed = time.perf_counter() - t0
                eval_curve.append({"step": step, "bytes_seen": bytes_seen, "val_bpb": vb, "elapsed_s": elapsed})
                extra = ""
                if is_masonry:
                    extra = f" | seam={stats['l_seam']:.3f} bridge={stats['l_bridge']:.3f} var={stats['l_var']:.3f}"
                print(
                    f"[{name}] step {step:4d}/{steps} | bytes={bytes_seen:9d} | "
                    f"train_bpb={stats['bpb_train']:.3f} | val_bpb={vb:.4f}{extra} | {elapsed:.1f}s"
                )

        return eval_curve, aux_logs


    def maybe_save_plot(results: Dict[str, object], out_path: Path) -> bool:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("[plot] matplotlib not installed; skipping PNG plot generation.")
            return False

        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        fig.suptitle(f"Masonry-LM vs Flat Byte Transformer Bakeoff ({results['preset']})", fontsize=14, fontweight="bold")

        # Panel 1: Test 1 - Val BPB vs Training Bytes
        ax = axes[0, 0]
        c_curve = results["control_curve"]
        m_curve = results["masonry_curve"]
        ax.plot([p["bytes_seen"] / 1e3 for p in c_curve], [p["val_bpb"] for p in c_curve], "-o", label="Control (Flat Byte)", color="#475569")
        ax.plot([p["bytes_seen"] / 1e3 for p in m_curve], [p["val_bpb"] for p in m_curve], "-s", label="Treatment (Masonry-LM)", color="#c68f1d")
        ctrl_final = c_curve[-1]["val_bpb"]
        ax.axhline(ctrl_final, ls="--", color="#475569", alpha=0.6, label=f"Control final ({ctrl_final:.3f} BPB)")
        b75 = 0.75 * c_curve[-1]["bytes_seen"] / 1e3
        ax.axvline(b75, ls=":", color="#dc2626", alpha=0.7, label="75% bytes threshold")
        ax.set_xlabel("Training bytes seen (KB)")
        ax.set_ylabel("Validation BPB (lower is better)")
        ax.set_title("Test 1: Sample Efficiency (Strict BPB)")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)

        # Panel 2: Test 2 - OOD Composition BPB & Infill Accuracy
        ax = axes[0, 1]
        cats = ["Val BPB", "OOD BPB"]
        x = np.arange(len(cats))
        w = 0.35
        ax.bar(x - w / 2, [results["control_val_bpb"], results["control_ood_bpb"]], w, label="Control", color="#64748b")
        ax.bar(x + w / 2, [results["masonry_val_bpb"], results["masonry_ood_bpb"]], w, label="Masonry-LM", color="#e8b94f")
        ax.set_xticks(x)
        ax.set_xticklabels(cats)
        ax.set_ylabel("Bits per byte (lower is better)")
        t2 = results["test2_ood"]
        ax.set_title(
            f"Test 2: OOD Composition | Infill Acc: C={t2['control_infill_acc']:.1%} M={t2['masonry_infill_acc']:.1%}"
        )
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(fontsize=8)

        # Panel 3: Local Strain Localization bar chart (prefer Test 4 compiler-verified bug if present)
        ax = axes[1, 0]
        t4 = results.get("test4_kres_compiler_bugs")
        t3 = results["test3_strain"]
        use_t4 = bool(t4 and t4.get("example_profile"))
        prof = t4["example_profile"] if use_t4 else t3.get("example_profile")
        shown_ratio = t4["spike_to_baseline_ratio"] if use_t4 else t3["spike_to_baseline_ratio"]
        panel_label = "Test 4: Kres Compiler-Verified Bug Seam" if use_t4 else "Test 3: Local Strain Localization"
        if prof:
            shifts = prof["seam_shifts"]
            labels = prof["seam_labels"]
            color_map = {"covering": "#dc2626", "adjacent": "#f59e0b", "distant": "#64748b"}
            colors = [color_map[lb] for lb in labels]
            ax.bar(range(len(shifts)), shifts, color=colors)
            ax.set_xlabel("Blue Seam Index (k, k+1)")
            ax.set_ylabel("||Delta_pert - Delta_clean||_2")
            ax.set_title(
                f"{panel_label} (ratio={shown_ratio:.2f}x)\n"
                f"'{prof['old_word']}' -> '{prof['new_word']}'"
            )
            from matplotlib.patches import Patch
            ax.legend(
                handles=[
                    Patch(color="#dc2626", label="Covering seam"),
                    Patch(color="#f59e0b", label="Adjacent seam"),
                    Patch(color="#64748b", label="Distant seam"),
                ],
                fontsize=8,
            )
        else:
            ax.text(0.5, 0.5, "No aligned strain case", ha="center", va="center")
            ax.set_title("Test 3: Local Strain Localization")
        ax.grid(True, axis="y", alpha=0.25)

        # Panel 4: Masonry Auxiliary Losses
        ax = axes[1, 1]
        aux = results["masonry_aux_logs"]
        if aux:
            st = [r["step"] for r in aux]
            ax.plot(st, [r["l_seam"] for r in aux], label="L_seam (JEPA)", alpha=0.85)
            ax.plot(st, [r["l_bridge"] for r in aux], label="L_bridge (15% mask)", alpha=0.85)
            ax.plot(st, [r["l_var"] for r in aux], label="L_anti_collapse (VICReg)", alpha=0.85)
            ax.set_xlabel("Training step")
            ax.set_ylabel("Auxiliary loss")
            ax.set_title("Masonry Coupled Auxiliary Objectives")
            ax.grid(True, alpha=0.25)
            ax.legend(fontsize=8)

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"[plot] Saved dashboard to {out_path}")
        return True


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Masonry-LM vs Flat Byte Transformer BPB Bakeoff")
    p.add_argument("--preset", choices=["smoke", "gpu_10m", "rtx3060_kres"], default="smoke")
    p.add_argument("--corpus-mode", choices=["synthetic", "file", "kres"], default=None, help="Corpus source mode")
    p.add_argument("--corpus", type=str, default=None, help="Optional path to UTF-8 text corpus")
    p.add_argument("--kres-root", type=str, default=os.environ.get("KRES_ROOT", "../kres"), help="Root path of Kres repo (env: KRES_ROOT)")
    p.add_argument("--kres-bin", type=str, default=os.environ.get("KRES_BIN", "../kres/target/release/kres"), help="Path to compiled kres binary for Test 4 (env: KRES_BIN)")
    p.add_argument("--out-dir", type=str, default=None, help="Directory to save JSON metrics and PNG plot")
    p.add_argument("--steps", type=int, default=None, help="Override training steps per model")
    p.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    p.add_argument("--seq-len", type=int, default=None, help="Override sequence length in UTF-8 bytes")
    p.add_argument("--lr", type=float, default=None, help="Override learning rate")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pure-python-check", action="store_true", help="Run only lattice/interlock/causality pure-Python checks")
    p.add_argument("--lambda-seam", type=float, default=None)
    p.add_argument("--lambda-bridge", type=float, default=None)
    p.add_argument("--lambda-var", type=float, default=None)
    p.add_argument("--with-prefix-cache", action="store_true", help="Run 5-arm ablation adding Algorithmic 7-byte PrefixCache to Control, Masonry-LM, and Frozen Masonry-LM post-hoc")
    p.add_argument("--cache-dropout", type=float, default=0.25, help="PrefixCache training dropout probability (default: 0.25)")
    p.add_argument("--cache-scale", type=float, default=1.5, help="PrefixCache exponential depth weight scale (default: 1.5)")
    p.add_argument("--posthoc-steps", type=int, default=60, help="Optimization steps for Arm 5 Frozen Masonry + Post-Hoc PrefixCache (default: 60)")
    p.add_argument("--posthoc-lr", type=float, default=5e-3, help="Learning rate for Arm 5 Frozen Masonry + Post-Hoc PrefixCache (default: 5e-3)")
    p.add_argument("--posthoc-cache-dropout", type=float, default=0.0, help="Cache dropout during Arm 5 post-hoc calibration (default: 0.0)")
    return p.parse_args()


def main() -> None:
    global _HYPHEN_AS_WORD
    args = parse_args()
    preset = args.preset
    corpus_mode = args.corpus_mode or ("file" if args.corpus else ("kres" if preset == "rtx3060_kres" else "synthetic"))
    _HYPHEN_AS_WORD = (corpus_mode == "kres")
    out_dir = Path(args.out_dir) if args.out_dir else Path(f"results/masonry_bpb_{preset}")

    # Preset hyperparameters
    if preset == "smoke":
        seq_len = args.seq_len or 128
        batch_size = args.batch_size or 8
        steps = args.steps or 40
        lr = args.lr or 2e-3
        eval_every = max(5, steps // 4)
        ds_cfg = dict(n_train_sentences=260, n_val_sentences=48, n_ood_sentences=48, n_infill=16, n_strain=12)
        val_max_chunks: Optional[int] = 16
        ood_max_chunks: Optional[int] = 16
        lam_seam = 0.05 if args.lambda_seam is None else args.lambda_seam
        lam_bridge = 0.10 if args.lambda_bridge is None else args.lambda_bridge
        lam_var = 0.05 if args.lambda_var is None else args.lambda_var
    elif preset == "rtx3060_kres":
        seq_len = args.seq_len or 256
        batch_size = args.batch_size or 12
        steps = args.steps or 400
        lr = args.lr or 1e-3
        eval_every = max(10, steps // 10)
        ds_cfg = dict(n_train_sentences=0, n_val_sentences=0, n_ood_sentences=0, n_infill=0, n_strain=0)
        val_max_chunks = None
        ood_max_chunks = None
        lam_seam = 0.05 if args.lambda_seam is None else args.lambda_seam
        lam_bridge = 0.05 if args.lambda_bridge is None else args.lambda_bridge
        lam_var = 0.02 if args.lambda_var is None else args.lambda_var
    else:
        seq_len = args.seq_len or 256
        batch_size = args.batch_size or 32
        steps = args.steps or 800
        lr = args.lr or 6e-4
        eval_every = max(25, steps // 16)
        ds_cfg = dict(n_train_sentences=4500, n_val_sentences=300, n_ood_sentences=300, n_infill=40, n_strain=30)
        val_max_chunks = 64
        ood_max_chunks = 64
        lam_seam = 0.05 if args.lambda_seam is None else args.lambda_seam
        lam_bridge = 0.10 if args.lambda_bridge is None else args.lambda_bridge
        lam_var = 0.05 if args.lambda_var is None else args.lambda_var

    # 1. Load/generate dataset & fit empirical PMI strictly on training bytes
    if corpus_mode == "kres":
        ds = load_kres_dataset(Path(args.kres_root), Path(args.kres_bin), max_seq_len=seq_len, seed=args.seed)
    elif corpus_mode == "file" and args.corpus:
        ds = load_corpus_dataset(Path(args.corpus), seq_len=seq_len, seed=args.seed)
    else:
        ds = build_synthetic_dataset(**ds_cfg, seed=args.seed, include_repo_docs=True)

    train_bytes: bytes = ds["train_bytes"]  # type: ignore[assignment]
    val_bytes: bytes = ds["val_bytes"]      # type: ignore[assignment]
    ood_bytes: bytes = ds["ood_bytes"]      # type: ignore[assignment]
    pmi_table = PMITable.fit(train_bytes)

    kres_lattice_stats: Optional[Dict[str, object]] = None
    if corpus_mode == "kres":
        lat_tr = compile_lattice(train_bytes, pmi_table, verify=True)
        lat_va = compile_lattice(val_bytes, pmi_table, verify=True)
        lat_oo = compile_lattice(ood_bytes, pmi_table, verify=True)

        def _bridge_stats(lat: MasonryLattice) -> Dict[str, int]:
            w = sum(1 for b in lat.blues if b.is_wide)
            return {"pinks": len(lat.pinks), "blues": len(lat.blues), "greens": len(lat.greens), "wide": w, "tight": len(lat.blues) - w}

        top10_freq = pmi_table.top_collocations(k=10, min_count=20)
        top10_raw = pmi_table.top_collocations(k=10, min_count=2)
        idiom_probes = [
            (b"set-val", b"of"),
            (b"ring", b"0"),
            (b"ring", b"1"),
            (b"to", b"out"),
            (b"add-val", b"!"),
            (b"looping", b"fuel"),
            (b"via", b"stdout"),
            (b"via", b"proc"),
            (b"load-u8", b"in"),
            (b"store-u8", b"in"),
        ]
        idiom_scores = [
            {
                "pair": f"{a.decode()} {b.decode()}",
                "pmi": float(pmi_table.pmi[(a, b)]) if (a, b) in pmi_table.pmi else None,
                "count": int(pmi_table.counts.get((a, b), 0)),
                "is_wide": bool(pmi_table.score(a, b) >= pmi_table.tau),
            }
            for a, b in idiom_probes
        ]
        kres_lattice_stats = {
            "tau": float(pmi_table.tau),
            "n_bigrams": len(pmi_table.pmi),
            "hyphen_as_word": _HYPHEN_AS_WORD,
            "train": _bridge_stats(lat_tr),
            "val": _bridge_stats(lat_va),
            "ood": _bridge_stats(lat_oo),
            "top10_frequent_min20": [
                {"a": a, "b": b, "pmi": s, "count": c} for a, b, s, c in top10_freq
            ],
            "top10_raw_min2": [
                {"a": a, "b": b, "pmi": s, "count": c} for a, b, s, c in top10_raw
            ],
            "canonical_idioms": idiom_scores,
        }
        print(f"[kres] tau={pmi_table.tau:.3f} | bigrams={len(pmi_table.pmi)} | hyphen_as_word={_HYPHEN_AS_WORD}")
        for split_name in ("train", "val", "ood"):
            st = kres_lattice_stats[split_name]
            tot_b = max(1, st["blues"])
            print(
                f"[kres:{split_name}] pinks={st['pinks']:,} blues={st['blues']:,} greens={st['greens']:,} | "
                f"wide={st['wide']:,} ({st['wide']/tot_b:.1%}) tight={st['tight']:,} ({st['tight']/tot_b:.1%})"
            )
        print("[kres] Top 10 highest-PMI frequent Kres bigrams (count >= 20):")
        for idx, (a, b, s, c) in enumerate(top10_freq, 1):
            print(f"  {idx:2d}. {a} {b}  (pmi={s:.3f}, count={c})")
        print("[kres] Top 10 highest-PMI raw Kres bigrams (count >= 2):")
        for idx, (a, b, s, c) in enumerate(top10_raw, 1):
            print(f"  {idx:2d}. {a} {b}  (pmi={s:.3f}, count={c})")
        print("[kres] Canonical Kres idioms vs tau:")
        for row in idiom_scores:
            ps = f"{row['pmi']:.3f}" if row["pmi"] is not None else "N/A"
            print(f"  - {row['pair']:14s} pmi={ps:>6s} count={row['count']:4d} wide={row['is_wide']}")

    # 2. Pure-Python lattice interlock & causality verification
    py_check = verify_pure_python_lattice_causality(pmi_table, seed=args.seed)
    print(
        f"[lattice] PASSED | checks={py_check['mutation_checks']} | "
        f"tau={pmi_table.tau:.3f} | wide={py_check['n_wide']} tight={py_check['n_tight']} | "
        f"hard invariant c_{{k+1}} < d_k verified"
    )
    if args.pure_python_check or not HAS_TORCH:
        if not HAS_TORCH:
            print("[torch] PyTorch is NOT installed in this Python interpreter. Ran pure-Python lattice checks only.")
        return

    # 3. PyTorch setup & matched models
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(
        f"[env] preset={preset} | corpus_mode={corpus_mode} | device={device} | amp={use_amp} | "
        f"seq_len={seq_len} | batch={batch_size} | steps={steps} | lr={lr} | "
        f"lambdas=({lam_seam}, {lam_bridge}, {lam_var}) | with_prefix_cache={args.with_prefix_cache}"
    )
    print(f"[data] train_bytes={len(train_bytes):,} | val_bytes={len(val_bytes):,} | ood_bytes={len(ood_bytes):,}")

    # 5. Prepare identical chunk streams for airtight BPB comparison
    train_chunks = make_chunks(train_bytes, seq_len=seq_len, stride=max(16, seq_len // 2))
    val_chunks = make_chunks(val_bytes, seq_len=seq_len, stride=seq_len, max_chunks=val_max_chunks)
    ood_chunks = make_chunks(ood_bytes, seq_len=seq_len, stride=seq_len, max_chunks=ood_max_chunks)
    print(f"[chunks] train={len(train_chunks)} | val={len(val_chunks)} | ood={len(ood_chunks)}")

    # Per-file / per-group chunk dicts (used for Kres detailed BPB breakdowns)
    kres_val_file_chunks: Dict[str, List[bytes]] = {}
    kres_ood_group_chunks: Dict[str, List[bytes]] = {}
    kres_ood_file_chunks: Dict[str, List[bytes]] = {}
    if corpus_mode == "kres":
        kres_root_p = Path(args.kres_root)
        for rel in _KRES_VAL_FILES:
            fb = (kres_root_p / rel).read_bytes()
            kres_val_file_chunks[rel] = make_chunks(fb, seq_len=seq_len, stride=seq_len, max_chunks=val_max_chunks)
        std_bytes_list: List[bytes] = []
        bench_bytes_list: List[bytes] = []
        for rel in _KRES_OOD_FILES:
            fb = (kres_root_p / rel).read_bytes()
            kres_ood_file_chunks[rel] = make_chunks(fb, seq_len=seq_len, stride=seq_len, max_chunks=ood_max_chunks)
            if rel.startswith("std/"):
                std_bytes_list.append(fb)
            else:
                bench_bytes_list.append(fb)
        kres_ood_group_chunks["std/*"] = make_chunks(b"\n\n".join(std_bytes_list), seq_len=seq_len, stride=seq_len, max_chunks=ood_max_chunks)
        kres_ood_group_chunks["bench/*"] = make_chunks(b"\n\n".join(bench_bytes_list), seq_len=seq_len, stride=seq_len, max_chunks=ood_max_chunks)

    if args.with_prefix_cache:
        infill_cases = ds["infill_cases"]  # type: ignore[assignment]
        strain_cases = ds["strain_cases"]  # type: ignore[assignment]
        bug_cases = ds.get("compiler_bug_cases", []) if corpus_mode == "kres" else []  # type: ignore[assignment]
        sem_cases = ds.get("semantic_bug_cases", []) if corpus_mode == "kres" else []  # type: ignore[assignment]
        unpaired_cases: List[Dict[str, object]] = []
        if corpus_mode == "kres":
            for c in bug_cases:
                item = {k: v for k, v in c.items() if k != "clean"}
                item["category"] = "lexical"
                unpaired_cases.append(item)
            for c in sem_cases:
                item = {k: v for k, v in c.items() if k != "clean"}
                unpaired_cases.append(item)

        def _seed_all(s: int) -> None:
            torch.manual_seed(s)
            np.random.seed(s)
            random.seed(s)

        # Build base pair and cached pair with matched backbone initializations
        _seed_all(args.seed)
        ctrl_base, mas_base, p_base = build_matched_models(preset, seq_len=seq_len, device=device, use_prefix_cache=False)
        _seed_all(args.seed)
        ctrl_cache, mas_cache, p_cache = build_matched_models(
            preset,
            seq_len=seq_len,
            device=device,
            use_prefix_cache=True,
            cache_dropout=args.cache_dropout,
            cache_scale=args.cache_scale,
        )
        assert p_base["rel_diff"] <= 0.01 or preset != "rtx3060_kres", f"Base rel_diff > 1%: {p_base['rel_diff']:.4%}"
        assert p_cache["rel_diff"] <= 0.01 or preset != "rtx3060_kres", f"Cache rel_diff > 1%: {p_cache['rel_diff']:.4%}"
        print(
            f"[params:base ] control={p_base['params_control']:,} | masonry={p_base['params_masonry']:,} | "
            f"rel_diff={p_base['rel_diff']:.4%}"
        )
        print(
            f"[params:cache] control={p_cache['params_control']:,} (+{p_cache['prefix_cache_params_control']}) | "
            f"masonry={p_cache['params_masonry']:,} (+{p_cache['prefix_cache_params_masonry']}) | "
            f"rel_diff={p_cache['rel_diff']:.4%}"
        )

        # Hard 21-check causality leak assertion on ALL 4 arms (exact max_abs_diff == 0.0!)
        caus_base = verify_torch_causality_leak(ctrl_base, mas_base, pmi_table, device=device, seq_len=seq_len, corpus_mode=corpus_mode)
        caus_cache = verify_torch_causality_leak(ctrl_cache, mas_cache, pmi_table, device=device, seq_len=seq_len, corpus_mode=corpus_mode)
        print(
            f"[causality:base ] PASSED | checks={caus_base['checks']} | "
            f"FlatByte={caus_base['control_max_abs_diff']:.1f} | Masonry={caus_base['masonry_max_abs_diff']:.1f}"
        )
        print(
            f"[causality:cache] PASSED | checks={caus_cache['checks']} | "
            f"FlatByte+Cache={caus_cache['control_max_abs_diff']:.1f} | Masonry+Cache={caus_cache['masonry_max_abs_diff']:.1f}"
        )

        arms_spec = [
            ("FlatByte", ctrl_base, False, False, p_base["params_control"], caus_base["control_max_abs_diff"], caus_base["checks"]),
            ("FlatByte+PrefixCache", ctrl_cache, False, True, p_cache["params_control"], caus_cache["control_max_abs_diff"], caus_cache["checks"]),
            ("Masonry-LM", mas_base, True, False, p_base["params_masonry"], caus_base["masonry_max_abs_diff"], caus_base["checks"]),
            ("Masonry-LM+PrefixCache", mas_cache, True, True, p_cache["params_masonry"], caus_cache["masonry_max_abs_diff"], caus_cache["checks"]),
        ]

        arm_results: Dict[str, Dict[str, object]] = {}
        t_all_4 = time.perf_counter()
        for arm_name, model, is_mas, has_cache, n_params, caus_diff, caus_checks in arms_spec:
            _seed_all(args.seed)
            t_arm = time.perf_counter()
            curve, aux = train_one_model(
                arm_name, model, train_chunks, val_chunks, pmi_table, device,
                is_masonry=is_mas, steps=steps, batch_size=batch_size, lr=lr,
                eval_every=eval_every, use_amp=use_amp, seed=args.seed,
                lambda_seam=lam_seam, lambda_bridge=lam_bridge, lambda_var=lam_var,
            )
            arm_wall = time.perf_counter() - t_arm
            val_bpb = curve[-1]["val_bpb"]
            ood_bpb = eval_bpb(model, ood_chunks, batch_size, pmi_table, device, is_masonry=is_mas)
            val_per_file = {
                rel: eval_bpb(model, ch, batch_size, pmi_table, device, is_masonry=is_mas)
                for rel, ch in kres_val_file_chunks.items()
                if ch
            }
            ood_per_group = {
                grp: eval_bpb(model, ch, batch_size, pmi_table, device, is_masonry=is_mas)
                for grp, ch in kres_ood_group_chunks.items()
                if ch
            }
            ood_per_file = {
                rel: eval_bpb(model, ch, batch_size, pmi_table, device, is_masonry=is_mas)
                for rel, ch in kres_ood_file_chunks.items()
                if ch
            }
            infill = eval_infill_accuracy(model, infill_cases, pmi_table, device, is_masonry=is_mas, max_seq_len=seq_len)
            cache_diag_val = eval_prefix_cache_diagnostics(model, val_chunks, batch_size, pmi_table, device, is_masonry=is_mas) if has_cache else None
            cache_diag_ood = eval_prefix_cache_diagnostics(model, ood_chunks, batch_size, pmi_table, device, is_masonry=is_mas) if has_cache else None

            t3_arm = eval_test3_strain_localization(model, strain_cases, pmi_table, device, max_seq_len=seq_len) if is_mas else None
            t4_arm = eval_test3_strain_localization(model, bug_cases, pmi_table, device, max_seq_len=seq_len) if (is_mas and corpus_mode == "kres") else None
            t4b_arm = eval_test3_strain_localization(model, sem_cases, pmi_table, device, max_seq_len=seq_len) if (is_mas and corpus_mode == "kres") else None

            arm_results[arm_name] = {
                "name": arm_name,
                "is_masonry": is_mas,
                "has_prefix_cache": has_cache,
                "params": n_params,
                "trainable_params": n_params,
                "rel_diff_vs_flat_control": abs(n_params - p_base["params_control"]) / p_base["params_control"],
                "wall_time_s": arm_wall,
                "causality_checks": caus_checks,
                "causality_max_abs_diff": caus_diff,
                "val_bpb": val_bpb,
                "val_bpb_per_file": val_per_file,
                "ood_bpb": ood_bpb,
                "ood_bpb_per_group": ood_per_group,
                "ood_bpb_per_file": ood_per_file,
                "infill_acc": infill["accuracy"],
                "infill_n": infill["n_cases"],
                "cache_diag_val": cache_diag_val,
                "cache_diag_ood": cache_diag_ood,
                "curve": curve,
                "aux_logs": aux if is_mas else [],
                "test3_strain": t3_arm,
                "test4_kres_compiler_bugs": t4_arm,
                "test4b_kres_semantic_bugs": t4b_arm,
            }

        # Arm 5: Frozen Masonry + Post-Hoc PrefixCache (only 162 trainable params at dim=160)
        arm5_name = "FrozenMasonry+PostHocCache"
        _seed_all(args.seed)
        posthoc_model = copy.deepcopy(mas_base)
        posthoc_model.to(device)
        for p_backbone in posthoc_model.parameters():
            p_backbone.requires_grad_(False)
        posthoc_cache = AlgorithmicPrefixCache(
            dim=posthoc_model.dim,
            scale=args.cache_scale,
            cache_dropout=args.posthoc_cache_dropout,
        ).to(device)
        posthoc_model.prefix_cache = posthoc_cache

        posthoc_trainable_params = count_parameters(posthoc_model)
        posthoc_cache_params = count_parameters(posthoc_cache)
        posthoc_total_params = sum(p.numel() for p in posthoc_model.parameters())
        assert posthoc_trainable_params == posthoc_cache_params, (
            f"Expected only PrefixCache trainable, got {posthoc_trainable_params} vs {posthoc_cache_params}"
        )
        assert posthoc_total_params == p_base["params_masonry"] + posthoc_cache_params

        t_arm5 = time.perf_counter()
        rng_ph = random.Random(args.seed)
        opt_ph = torch.optim.AdamW(posthoc_cache.parameters(), lr=args.posthoc_lr)
        ph_eval_every = max(1, args.posthoc_steps // 4)
        ph_curve: List[Dict[str, float]] = []
        ph_bytes_seen = 0
        bpb0_ph = eval_bpb(posthoc_model, val_chunks, batch_size, pmi_table, device, is_masonry=True)
        ph_curve.append({"step": 0, "bytes_seen": 0, "val_bpb": bpb0_ph, "elapsed_s": 0.0})
        print(
            f"[{arm5_name}] step {0:4d}/{args.posthoc_steps} | trainable={posthoc_trainable_params} | "
            f"val_bpb={bpb0_ph:.4f}"
        )

        posthoc_model.eval()
        posthoc_cache.train()
        for step_ph in range(1, args.posthoc_steps + 1):
            batch_ph = [train_chunks[rng_ph.randrange(len(train_chunks))] for _ in range(batch_size)]
            xs_ph = [c[:-1] for c in batch_ph]
            ys_ph = [c[1:] for c in batch_ph]
            x_ph = torch.tensor([list(b) for b in xs_ph], dtype=torch.long, device=device)
            y_ph = torch.tensor([list(b) for b in ys_ph], dtype=torch.long, device=device)
            ph_bytes_seen += int(y_ph.numel())

            lat_ph = pack_lattices(xs_ph, pmi_table, device=device, verify=False)
            with torch.no_grad():
                B_ph, T_ph = x_ph.shape
                h_ph, pinks_ph = posthoc_model.encode_bytes_and_pinks(x_ph, lat_ph)
                p_ph, b_ph, _, _ = posthoc_model.run_masonry(pinks_ph, lat_ph, mode="causal")
                zero_row = torch.zeros((1, posthoc_model.dim), dtype=h_ph.dtype, device=h_ph.device)
                p_pad = torch.cat([zero_row, p_ph], dim=0)
                b_pad = torch.cat([zero_row, b_ph], dim=0)
                g_pad = torch.cat([zero_row, _segmented_prefix_mean(b_ph, lat_ph)], dim=0)
                p_vis = p_pad.index_select(0, lat_ph.last_vis_pink_p1).view(B_ph, T_ph, posthoc_model.dim)
                b_vis = b_pad.index_select(0, lat_ph.last_vis_blue_p1).view(B_ph, T_ph, posthoc_model.dim)
                g_vis = g_pad.index_select(0, lat_ph.last_vis_blue_p1).view(B_ph, T_ph, posthoc_model.dim)
                h_dec = h_ph + torch.tanh(posthoc_model.fuse_gate).to(h_ph.dtype) * posthoc_model.fuse_proj(
                    torch.cat([p_vis, b_vis, g_vis], dim=-1)
                )
                for blk in posthoc_model.dec_blocks:
                    h_dec = blk(h_dec)
                h_norm_ph = posthoc_model.norm_f(h_dec)
                logits_ph = posthoc_model.lm_head(h_norm_ph)

            opt_ph.zero_grad(set_to_none=True)
            log_probs_ph = posthoc_cache(h_norm_ph, x_ph, logits_ph)
            loss_ph = F.nll_loss(log_probs_ph.reshape(-1, 256), y_ph.reshape(-1))
            loss_ph.backward()
            opt_ph.step()

            if step_ph % ph_eval_every == 0 or step_ph == args.posthoc_steps:
                posthoc_cache.eval()
                vb_ph = eval_bpb(posthoc_model, val_chunks, batch_size, pmi_table, device, is_masonry=True)
                posthoc_cache.train()
                el_ph = time.perf_counter() - t_arm5
                ph_curve.append({"step": step_ph, "bytes_seen": ph_bytes_seen, "val_bpb": vb_ph, "elapsed_s": el_ph})
                print(
                    f"[{arm5_name}] step {step_ph:4d}/{args.posthoc_steps} | bytes={ph_bytes_seen:9d} | "
                    f"train_bpb={loss_ph.detach().item() / math.log(2.0):.3f} | val_bpb={vb_ph:.4f} | {el_ph:.2f}s"
                )

        arm5_wall = time.perf_counter() - t_arm5
        posthoc_model.eval()

        # Verify EXACT zero backbone drift against Arm 3 (mas_base)
        base_named = dict(mas_base.named_parameters())
        ph_named = dict(posthoc_model.named_parameters())
        max_backbone_drift = 0.0
        for pname, p_ref in base_named.items():
            assert pname in ph_named, f"Missing backbone param in Arm 5: {pname}"
            assert not ph_named[pname].requires_grad, f"Backbone param unfrozen in Arm 5: {pname}"
            drift = float((p_ref.detach() - ph_named[pname].detach()).abs().max().item())
            max_backbone_drift = max(max_backbone_drift, drift)
        assert max_backbone_drift == 0.0, f"Backbone drift detected in Arm 5: max_abs_diff={max_backbone_drift}"

        # Verify EXACT 0.0 causality leak across all 21 checks for Arm 5
        caus_posthoc = verify_torch_causality_leak(
            ctrl_cache, posthoc_model, pmi_table, device=device, seq_len=seq_len, corpus_mode=corpus_mode
        )
        print(
            f"[causality:posthoc] PASSED | checks={caus_posthoc['checks']} | "
            f"backbone_max_abs_diff={max_backbone_drift:.1f} | "
            f"FrozenMasonry+PostHocCache={caus_posthoc['masonry_max_abs_diff']:.1f}"
        )

        val_bpb_ph = ph_curve[-1]["val_bpb"]
        ood_bpb_ph = eval_bpb(posthoc_model, ood_chunks, batch_size, pmi_table, device, is_masonry=True)
        val_per_file_ph = {
            rel: eval_bpb(posthoc_model, ch, batch_size, pmi_table, device, is_masonry=True)
            for rel, ch in kres_val_file_chunks.items()
            if ch
        }
        ood_per_group_ph = {
            grp: eval_bpb(posthoc_model, ch, batch_size, pmi_table, device, is_masonry=True)
            for grp, ch in kres_ood_group_chunks.items()
            if ch
        }
        ood_per_file_ph = {
            rel: eval_bpb(posthoc_model, ch, batch_size, pmi_table, device, is_masonry=True)
            for rel, ch in kres_ood_file_chunks.items()
            if ch
        }
        infill_ph = eval_infill_accuracy(posthoc_model, infill_cases, pmi_table, device, is_masonry=True, max_seq_len=seq_len)
        cache_diag_val_ph = eval_prefix_cache_diagnostics(posthoc_model, val_chunks, batch_size, pmi_table, device, is_masonry=True)
        cache_diag_ood_ph = eval_prefix_cache_diagnostics(posthoc_model, ood_chunks, batch_size, pmi_table, device, is_masonry=True)
        t3_ph = eval_test3_strain_localization(posthoc_model, strain_cases, pmi_table, device, max_seq_len=seq_len)
        t4_ph = eval_test3_strain_localization(posthoc_model, bug_cases, pmi_table, device, max_seq_len=seq_len) if corpus_mode == "kres" else None
        t4b_ph = eval_test3_strain_localization(posthoc_model, sem_cases, pmi_table, device, max_seq_len=seq_len) if corpus_mode == "kres" else None

        arm_results[arm5_name] = {
            "name": arm5_name,
            "is_masonry": True,
            "has_prefix_cache": True,
            "is_posthoc_frozen": True,
            "params": posthoc_total_params,
            "trainable_params": posthoc_trainable_params,
            "backbone_max_abs_diff": max_backbone_drift,
            "rel_diff_vs_flat_control": abs(posthoc_total_params - p_base["params_control"]) / p_base["params_control"],
            "wall_time_s": arm5_wall,
            "causality_checks": caus_posthoc["checks"],
            "causality_max_abs_diff": caus_posthoc["masonry_max_abs_diff"],
            "val_bpb": val_bpb_ph,
            "val_bpb_per_file": val_per_file_ph,
            "ood_bpb": ood_bpb_ph,
            "ood_bpb_per_group": ood_per_group_ph,
            "ood_bpb_per_file": ood_per_file_ph,
            "infill_acc": infill_ph["accuracy"],
            "infill_n": infill_ph["n_cases"],
            "cache_diag_val": cache_diag_val_ph,
            "cache_diag_ood": cache_diag_ood_ph,
            "curve": ph_curve,
            "aux_logs": [],
            "test3_strain": t3_ph,
            "test4_kres_compiler_bugs": t4_ph,
            "test4b_kres_semantic_bugs": t4b_ph,
        }
        arm_order = [name for name, *_ in arms_spec] + [arm5_name]
        total_wall_5 = time.perf_counter() - t_all_4

        # Run Test 4c unpaired localization cleanly for base pair, cache pair, and post-hoc Arm 5
        t4c_base = eval_test4c_unpaired_localization(ctrl_base, mas_base, unpaired_cases, pmi_table, device, max_seq_len=seq_len) if corpus_mode == "kres" else None
        t4c_cache = eval_test4c_unpaired_localization(ctrl_cache, mas_cache, unpaired_cases, pmi_table, device, max_seq_len=seq_len) if corpus_mode == "kres" else None
        t4c_posthoc = eval_test4c_unpaired_localization(ctrl_cache, posthoc_model, unpaired_cases, pmi_table, device, max_seq_len=seq_len) if corpus_mode == "kres" else None
        if t4c_base is not None and t4c_posthoc is not None:
            for c_b, c_p in zip(t4c_base["per_case"], t4c_posthoc["per_case"]):
                assert c_b["masonry_cov_mean_norm"] == c_p["masonry_cov_mean_norm"], "Arm 5 Test 4c cov norm drifted!"
                assert c_b["masonry_dist_mean_norm"] == c_p["masonry_dist_mean_norm"], "Arm 5 Test 4c dist norm drifted!"
                assert c_b["ranks"]["masonry_raw_delta"] == c_p["ranks"]["masonry_raw_delta"], "Arm 5 Test 4c rank drifted!"

        infill_by_file = dict(collections.Counter(str(c.get("file", "")) for c in infill_cases))
        out_5arm = {
            "mode": "5arm_prefix_cache_ablation",
            "preset": preset,
            "corpus_mode": corpus_mode,
            "device": str(device),
            "wall_time_s": total_wall_5,
            "seq_len": seq_len,
            "batch_size": batch_size,
            "steps": steps,
            "lr": lr,
            "seed": args.seed,
            "lambdas": {"seam": lam_seam, "bridge": lam_bridge, "var": lam_var},
            "prefix_cache_cfg": {"depth_bytes": 7, "min_match_depth": 2, "scale": args.cache_scale, "laplace_eps": 1e-4, "cache_dropout": args.cache_dropout},
            "posthoc_cfg": {"steps": args.posthoc_steps, "lr": args.posthoc_lr, "cache_dropout": args.posthoc_cache_dropout, "trainable_params": posthoc_trainable_params, "backbone_max_abs_diff": max_backbone_drift},
            "params_base": p_base,
            "params_cache": p_cache,
            "causality_base": caus_base,
            "causality_cache": caus_cache,
            "causality_posthoc": caus_posthoc,
            "kres_lattice_stats": kres_lattice_stats,
            "infill_by_file": infill_by_file,
            "arms": arm_results,
            "test4c_base": t4c_base,
            "test4c_cache": t4c_cache,
            "test4c_posthoc": t4c_posthoc,
        }
        if corpus_mode == "kres":
            out_5arm["kres_splits"] = {"train": ds["train_meta"], "val": ds["val_meta"], "ood": ds["ood_meta"]}

        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / "metrics_5arm.json"
        json_path.write_text(json.dumps(out_5arm, indent=2), encoding="utf-8")

        print("\n================ 5-ARM PREFIX-CACHE ABLATION SUMMARY ================")
        print(f"Total wall time: {total_wall_5:.2f}s | device={device} | seed={args.seed} | steps={steps} | seq_len={seq_len} | bs={batch_size}")
        print(
            f"PrefixCache cfg: 7-byte int64 key | min_depth=2 | scale={args.cache_scale} | "
            f"laplace_eps=1e-4 | train_dropout={args.cache_dropout} | "
            f"posthoc=(steps={args.posthoc_steps}, lr={args.posthoc_lr}, dropout={args.posthoc_cache_dropout}, "
            f"trainable={posthoc_trainable_params}, backbone_drift={max_backbone_drift:.1f})"
        )
        print(f"{'Arm':28s} | {'Params (diff)':>18s} | {'Wall':>6s} | {'Caus':>4s} | {'ValBPB':>6s} | {'OODBPB':>6s} | {'Infill':>7s}")
        print("-" * 92)
        for arm_name in arm_order:
            r = arm_results[arm_name]
            print(
                f"{arm_name:28s} | {r['params']:>9,} ({r['rel_diff_vs_flat_control']:5.2%}) | "
                f"{r['wall_time_s']:5.1f}s | {r['causality_max_abs_diff']:4.1f} | "
                f"{r['val_bpb']:6.4f} | {r['ood_bpb']:6.4f} | {r['infill_acc']:6.1%}"
            )
        if corpus_mode == "kres":
            print("\n--- Per-File Val BPB ---")
            print(f"{'Arm':28s} | {'kres_vulkan':>11s} | {'chacha':>10s} | {'elf_forge':>10s}")
            for arm_name in arm_order:
                vp = arm_results[arm_name]["val_bpb_per_file"]
                print(
                    f"{arm_name:28s} | {vp.get('tools/kres_vulkan.kres', float('nan')):11.4f} | "
                    f"{vp.get('bench/suite/chacha.kres', float('nan')):10.4f} | "
                    f"{vp.get('examples/elf_forge.kres', float('nan')):10.4f}"
                )
            print("\n--- Per-Group OOD BPB ---")
            print(f"{'Arm':28s} | {'std/*':>10s} | {'bench/*':>10s}")
            for arm_name in arm_order:
                op = arm_results[arm_name]["ood_bpb_per_group"]
                print(f"{arm_name:28s} | {op.get('std/*', float('nan')):10.4f} | {op.get('bench/*', float('nan')):10.4f}")
            print("\n--- Per-File OOD BPB ---")
            for arm_name in arm_order:
                of = arm_results[arm_name]["ood_bpb_per_file"]
                line = " | ".join(f"{Path(k).name}={v:.4f}" for k, v in of.items())
                print(f"  {arm_name:28s}: {line}")

        print("\n--- PrefixCache Diagnostics (Eval Mode, Dropout OFF) ---")
        for arm_name in ("FlatByte+PrefixCache", "Masonry-LM+PrefixCache", arm5_name):
            dv = arm_results[arm_name]["cache_diag_val"]
            do = arm_results[arm_name]["cache_diag_ood"]
            if dv and do:
                print(
                    f"  {arm_name:28s} | VAL: match={dv['match_rate']:.1%} avg_depth={dv['mean_active_depth']:.2f} "
                    f"w_all={dv['mean_gate_w']:.4f} w_act={dv['mean_gate_w_active']:.4f} | "
                    f"OOD: match={do['match_rate']:.1%} avg_depth={do['mean_active_depth']:.2f} "
                    f"w_all={do['mean_gate_w']:.4f} w_act={do['mean_gate_w_active']:.4f}"
                )

        if t4c_base is not None and t4c_cache is not None and t4c_posthoc is not None:
            print("\n--- Test 4c Unpaired Single-File `ring_violation` (NO Clean Twin!) ---")
            rv_b = t4c_base["by_category"]["ring_violation"]
            rv_c = t4c_cache["by_category"]["ring_violation"]
            rv_p = t4c_posthoc["by_category"]["ring_violation"]
            print(
                f"  n={rv_b['n_cases']} | avg_seams={rv_b['mean_n_seams']:.1f} avg_cov={rv_b['mean_n_covering']:.1f} | "
                f"Random: Top-1={rv_b['random_top1']:.1%} Top-3={rv_b['random_top3']:.1%} MRR={rv_b['random_mrr']:.4f}"
            )
            rows_4c = [
                ("FlatByte (max_nll_u)", rv_b["scorers"]["flat_max_nll_union"]),
                ("FlatByte (mean_nll_u)", rv_b["scorers"]["flat_mean_nll_union"]),
                ("FlatByte+Cache (max_nll_u)", rv_c["scorers"]["flat_max_nll_union"]),
                ("FlatByte+Cache (mean_nll_u)", rv_c["scorers"]["flat_mean_nll_union"]),
                ("FlatByte+Cache (max_nll_o)", rv_c["scorers"]["flat_max_nll_overlap"]),
                ("Masonry (raw_delta)", rv_b["scorers"]["masonry_raw_delta"]),
                ("Masonry+Cache (raw_delta)", rv_c["scorers"]["masonry_raw_delta"]),
                ("FrozenMasonry+PH (raw_delta)", rv_p["scorers"]["masonry_raw_delta"]),
            ]
            for label, sc in rows_4c:
                tie_note = f" (ties={sc['n_tied_cases']})" if sc["n_tied_cases"] else ""
                print(f"    {label:30s}: Top-1={sc['top1']:6.1%} | Top-3={sc['top3']:6.1%} | MRR={sc['mrr']:.4f}{tie_note}")
            print("\n--- Test 4c Unpaired Single-File `overall` ---")
            ov_b = t4c_base["overall"]
            ov_c = t4c_cache["overall"]
            ov_p = t4c_posthoc["overall"]
            print(
                f"  n={ov_b['n_cases']} | Random: Top-1={ov_b['random_top1']:.1%} Top-3={ov_b['random_top3']:.1%} MRR={ov_b['random_mrr']:.4f}"
            )
            for label, sc in [
                ("FlatByte (max_nll_u)", ov_b["scorers"]["flat_max_nll_union"]),
                ("FlatByte+Cache (max_nll_u)", ov_c["scorers"]["flat_max_nll_union"]),
                ("Masonry (raw_delta)", ov_b["scorers"]["masonry_raw_delta"]),
                ("Masonry+Cache (raw_delta)", ov_c["scorers"]["masonry_raw_delta"]),
                ("FrozenMasonry+PH (raw_delta)", ov_p["scorers"]["masonry_raw_delta"]),
            ]:
                print(f"    {label:30s}: Top-1={sc['top1']:6.1%} | Top-3={sc['top3']:6.1%} | MRR={sc['mrr']:.4f}")
        print(f"\nMetrics saved: {json_path}")
        print("=====================================================================")
        return

    ctrl, masonry, p_info = build_matched_models(preset, seq_len=seq_len, device=device)
    print(
        f"[params] control={p_info['params_control']:,} | masonry={p_info['params_masonry']:,} | "
        f"rel_diff={p_info['rel_diff']:.2%} (<= 5.00% ASSERTED)"
    )

    # 4. Strict PyTorch Causality Leak Unit Check (max_abs_diff == 0.0)
    caus_check = verify_torch_causality_leak(ctrl, masonry, pmi_table, device=device, seq_len=seq_len, corpus_mode=corpus_mode)
    print(
        f"[causality] PASSED | checks={caus_check['checks']} | "
        f"control_max_diff={caus_check['control_max_abs_diff']:.1f} | "
        f"masonry_max_diff={caus_check['masonry_max_abs_diff']:.1f}"
    )

    # 6. Train Control & Treatment
    t_all = time.perf_counter()
    ctrl_curve, _ = train_one_model(
        "Control", ctrl, train_chunks, val_chunks, pmi_table, device,
        is_masonry=False, steps=steps, batch_size=batch_size, lr=lr,
        eval_every=eval_every, use_amp=use_amp, seed=args.seed,
    )
    mas_curve, mas_aux = train_one_model(
        "Masonry", masonry, train_chunks, val_chunks, pmi_table, device,
        is_masonry=True, steps=steps, batch_size=batch_size, lr=lr,
        eval_every=eval_every, use_amp=use_amp, seed=args.seed,
        lambda_seam=lam_seam,
        lambda_bridge=lam_bridge,
        lambda_var=lam_var,
    )
    total_wall_s = time.perf_counter() - t_all

    # 7. Test 1: Sample Efficiency (<= 75% bytes to match Control final val BPB)
    ctrl_final_bpb = ctrl_curve[-1]["val_bpb"]
    mas_final_bpb = mas_curve[-1]["val_bpb"]
    ctrl_total_bytes = ctrl_curve[-1]["bytes_seen"]
    mas_match_bytes = compute_bytes_to_match(mas_curve, ctrl_final_bpb)
    bytes_ratio = (mas_match_bytes / ctrl_total_bytes) if mas_match_bytes is not None else None
    t1_pass = bool(bytes_ratio is not None and bytes_ratio <= 0.75)

    # 8. Test 2: OOD Composition BPB + Masked-Word Infill Accuracy
    ctrl_ood_bpb = eval_bpb(ctrl, ood_chunks, batch_size, pmi_table, device, is_masonry=False)
    mas_ood_bpb = eval_bpb(masonry, ood_chunks, batch_size, pmi_table, device, is_masonry=True)
    infill_cases = ds["infill_cases"]  # type: ignore[assignment]
    ctrl_infill = eval_infill_accuracy(ctrl, infill_cases, pmi_table, device, is_masonry=False, max_seq_len=seq_len)
    mas_infill = eval_infill_accuracy(masonry, infill_cases, pmi_table, device, is_masonry=True, max_seq_len=seq_len)

    # 9. Test 3: Local Strain Localization
    strain_cases = ds["strain_cases"]  # type: ignore[assignment]
    t3 = eval_test3_strain_localization(masonry, strain_cases, pmi_table, device, max_seq_len=seq_len)

    # 10. Test 4, Test 4b, and Test 4c: Real Kres Compiler-Verified, Semantic/RingViolation, & Unpaired Single-File Localization
    t4: Optional[Dict[str, object]] = None
    t4b: Optional[Dict[str, object]] = None
    t4c: Optional[Dict[str, object]] = None
    t4b_by_cat: Dict[str, Dict[str, object]] = {}
    if corpus_mode == "kres":
        bug_cases = ds.get("compiler_bug_cases", [])  # type: ignore[assignment]
        t4 = eval_test3_strain_localization(masonry, bug_cases, pmi_table, device, max_seq_len=seq_len)
        sem_cases = ds.get("semantic_bug_cases", [])  # type: ignore[assignment]
        t4b = eval_test3_strain_localization(masonry, sem_cases, pmi_table, device, max_seq_len=seq_len)
        for cat in ("ring_violation", "semantic_logic"):
            cat_cases = [c for c in sem_cases if c.get("category") == cat]
            t4b_by_cat[cat] = eval_test3_strain_localization(masonry, cat_cases, pmi_table, device, max_seq_len=seq_len)
        t4b["by_category"] = t4b_by_cat

        # Test 4c: Unpaired Single-File Bug Localization (NO clean twin!)
        # Combine exact same broken cases from Test 4 (lexical) + Test 4b (ring_violation, semantic_logic)
        unpaired_cases: List[Dict[str, object]] = []
        for c in bug_cases:
            item = {k: v for k, v in c.items() if k != "clean"}
            item["category"] = "lexical"
            unpaired_cases.append(item)
        for c in sem_cases:
            item = {k: v for k, v in c.items() if k != "clean"}
            unpaired_cases.append(item)
        t4c = eval_test4c_unpaired_localization(
            ctrl, masonry, unpaired_cases, pmi_table, device, max_seq_len=seq_len
        )

    infill_by_file = dict(collections.Counter(str(c.get("file", "")) for c in infill_cases))

    results = {
        "preset": preset,
        "corpus_mode": corpus_mode,
        "device": str(device),
        "wall_time_s": total_wall_s,
        "seq_len": seq_len,
        "batch_size": batch_size,
        "steps": steps,
        "lr": lr,
        "lambdas": {"seam": lam_seam, "bridge": lam_bridge, "var": lam_var},
        "params": p_info,
        "kres_lattice_stats": kres_lattice_stats,
        "lattice_check": py_check,
        "causality_check": caus_check,
        "control_val_bpb": ctrl_final_bpb,
        "masonry_val_bpb": mas_final_bpb,
        "control_ood_bpb": ctrl_ood_bpb,
        "masonry_ood_bpb": mas_ood_bpb,
        "control_curve": ctrl_curve,
        "masonry_curve": mas_curve,
        "masonry_aux_logs": mas_aux,
        "test1_sample_efficiency": {
            "control_final_val_bpb": ctrl_final_bpb,
            "control_total_bytes": ctrl_total_bytes,
            "masonry_bytes_to_match": mas_match_bytes,
            "bytes_ratio": bytes_ratio,
            "passed_le_75pct": t1_pass,
        },
        "test2_ood": {
            "control_ood_bpb": ctrl_ood_bpb,
            "masonry_ood_bpb": mas_ood_bpb,
            "delta_ood_bpb": mas_ood_bpb - ctrl_ood_bpb,
            "control_infill_acc": ctrl_infill["accuracy"],
            "masonry_infill_acc": mas_infill["accuracy"],
            "n_infill_cases": ctrl_infill["n_cases"],
            "infill_by_file": infill_by_file,
        },
        "test3_strain": t3,
        "test4_kres_compiler_bugs": t4,
        "test4b_kres_semantic_bugs": t4b,
        "test4c_unpaired_localization": t4c,
    }

    if corpus_mode == "kres":
        results["kres_splits"] = {
            "train": ds["train_meta"],
            "val": ds["val_meta"],
            "ood": ds["ood_meta"],
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "metrics.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    plot_path = out_dir / "bakeoff_dashboard.png"
    maybe_save_plot(results, plot_path)

    print("\n================ BAKEOFF SUMMARY ================")
    print(f"Wall time           : {total_wall_s:.2f}s | device={device} | corpus_mode={corpus_mode}")
    print(f"Matched params      : Control={p_info['params_control']:,} | Masonry={p_info['params_masonry']:,} (diff={p_info['rel_diff']:.2%})")
    print(f"Val BPB (final)     : Control={ctrl_final_bpb:.4f} | Masonry={mas_final_bpb:.4f} (delta={mas_final_bpb - ctrl_final_bpb:+.4f})")
    ratio_str = f"{bytes_ratio:.1%}" if bytes_ratio is not None else "N/A (did not match)"
    print(f"Test 1 (<=75% bytes): ratio={ratio_str} -> {'PASS' if t1_pass else 'FAIL'}")
    print(
        f"Test 2 (OOD Comp.)  : OOD BPB C={ctrl_ood_bpb:.4f} M={mas_ood_bpb:.4f} (delta={mas_ood_bpb - ctrl_ood_bpb:+.4f}) | "
        f"Infill C={ctrl_infill['accuracy']:.1%} M={mas_infill['accuracy']:.1%} (n={ctrl_infill['n_cases']})"
    )
    if infill_by_file and corpus_mode == "kres":
        dist_str = ", ".join(f"{k}={v}" for k, v in sorted(infill_by_file.items()))
        print(f"  Infill OOD files  : {dist_str}")
    print(
        f"Test 3 (Strain Loc.): covering={t3['mean_covering_shift']:.4f} | distant={t3['mean_distant_shift']:.4f} | "
        f"ratio={t3['spike_to_baseline_ratio']:.2f}x (median={t3['median_case_ratio']:.2f}x, n={t3['n_cases']}) -> "
        f"{'PASS (>=2.0x)' if t3['passed_gt_2x'] else 'FAIL (<2.0x)'}"
    )
    if t4 is not None:
        print(
            f"Test 4 (Kres Bugs)  : covering={t4['mean_covering_shift']:.4f} | distant={t4['mean_distant_shift']:.4f} | "
            f"ratio={t4['spike_to_baseline_ratio']:.2f}x (median={t4['median_case_ratio']:.2f}x, n={t4['n_cases']}) -> "
            f"{'PASS (>=2.0x)' if t4['passed_gt_2x'] else 'FAIL (<2.0x)'}"
        )
        for row in t4.get("per_case", []):
            print(
                f"  - {row.get('file')}:{row.get('line')} '{row['old_word']}'->'{row['new_word']}' "
                f"(kres rc={row.get('mut_rc')}) cov={row['mean_covering']:.4f} dist={row['mean_distant']:.4f} "
                f"ratio={row['ratio']:.2f}x | {row.get('error_snippet', '')}"
            )
    if t4b is not None:
        print(
            f"Test 4b (Semantic)  : covering={t4b['mean_covering_shift']:.4f} | distant={t4b['mean_distant_shift']:.4f} | "
            f"ratio={t4b['spike_to_baseline_ratio']:.2f}x (median={t4b['median_case_ratio']:.2f}x, n={t4b['n_cases']}) -> "
            f"{'PASS (>=2.0x)' if t4b['passed_gt_2x'] else 'FAIL (<2.0x)'}"
        )
        for cat, sub in t4b.get("by_category", {}).items():
            print(
                f"  [{cat}] covering={sub['mean_covering_shift']:.4f} | distant={sub['mean_distant_shift']:.4f} | "
                f"ratio={sub['spike_to_baseline_ratio']:.2f}x (median={sub['median_case_ratio']:.2f}x, n={sub['n_cases']}) -> "
                f"{'PASS (>=2.0x)' if sub['passed_gt_2x'] else 'FAIL (<2.0x)'}"
            )
        for row in t4b.get("per_case", []):
            print(
                f"  - [{row.get('category')}] {row.get('file')}:{row.get('line')} '{row['old_word']}'->'{row['new_word']}' "
                f"(clean_rc={row.get('clean_rc')}, manifest_rc={row.get('mut_manifest_rc')}, {row.get('verify_mode')}_rc={row.get('mut_rc')}, "
                f"seams={row.get('n_seams')} cov={row.get('n_covering')} dist={row.get('n_distant')}) "
                f"cov_shift={row['mean_covering']:.4f} dist_shift={row['mean_distant']:.4f} "
                f"ratio={row['ratio']:.2f}x | {row.get('error_snippet', '')}"
            )
    if t4c is not None:
        print(
            f"Test 4c (Unpaired Single-File, NO clean twin! | "
            f"zscore_rank_identical={t4c['zscore_ranking_identical']}, max_mismatch={t4c['zscore_max_rank_mismatch']}):"
        )
        print(f"  Span def: {t4c['span_definition']}")
        sections = [
            ("lexical", t4c["by_category"]["lexical"]),
            ("ring_violation", t4c["by_category"]["ring_violation"]),
            ("semantic_logic", t4c["by_category"]["semantic_logic"]),
            ("overall", t4c["overall"]),
        ]
        for label, sec in sections:
            if sec["n_cases"] == 0:
                print(f"  [{label}] n=0")
                continue
            print(
                f"  [{label}] n={sec['n_cases']} | avg_seams={sec['mean_n_seams']:.1f} avg_cov={sec['mean_n_covering']:.1f} | "
                f"Random Top-1={sec['random_top1']:.1%} Top-3={sec['random_top3']:.1%} MRR={sec['random_mrr']:.4f}"
            )
            for sname in (
                "masonry_raw_delta",
                "masonry_zscore_delta",
                "flat_max_nll_union",
                "flat_mean_nll_union",
                "flat_max_nll_overlap",
                "flat_mean_nll_overlap",
            ):
                sc = sec["scorers"][sname]
                tie_note = f" (ties={sc['n_tied_cases']}, opt={sc['top1_opt']:.1%}/{sc['top3_opt']:.1%}/{sc['mrr_opt']:.4f})" if sc["n_tied_cases"] else ""
                print(
                    f"    {sname:22s}: Top-1={sc['top1']:6.1%} | Top-3={sc['top3']:6.1%} | MRR={sc['mrr']:.4f}{tie_note}"
                )
    print(f"Metrics saved       : {json_path}")
    print("=================================================")


if __name__ == "__main__":
    main()
