# SPDX-License-Identifier: Apache-2.0
"""Pure NumPy mathematical primitives (zero HuggingFace / PEFT / runtime imports)."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def compute_auroc(pos_scores: Sequence[float] | np.ndarray, neg_scores: Sequence[float] | np.ndarray) -> float:
    """Exact Mann-Whitney U rank AUROC (`1.0` = perfect separation, `0.5` = chance)."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0))
    return wins / float(pos.size * neg.size)


def align_span_nats_bridge_b(
    cone_token_nlls: np.ndarray,
    cone_char_spans: Sequence[tuple[int, int]],
    target_char_spans: np.ndarray,
    span_len: int,
    *,
    per_char: bool = True,
    assert_conservation: bool = True,
) -> np.ndarray:
    """Overlap-proportional Bridge-B attribution of cone `nats` onto target `[0 .. span_len - 1]` tokens."""
    aligned = np.zeros(span_len, dtype=np.float32)
    if span_len == 0 or len(cone_char_spans) == 0:
        return aligned
    t_starts = target_char_spans[:span_len, 0]
    t_ends = target_char_spans[:span_len, 1]
    expected_total = 0.0
    for m, (cs, ce) in enumerate(cone_char_spans):
        nll = float(cone_token_nlls[m])
        if ce <= cs:
            continue
        expected_total += nll
        overlaps = np.maximum(0, np.minimum(t_ends, ce) - np.maximum(t_starts, cs)).astype(np.float64)
        tot = float(overlaps.sum())
        if tot > 0.0:
            aligned += (nll * (overlaps / tot)).astype(np.float32)
        else:
            mid = 0.5 * (cs + ce)
            t_mids = 0.5 * (t_starts + t_ends)
            aligned[int(np.argmin(np.abs(t_mids - mid)))] += nll

    if assert_conservation and abs(float(aligned.sum()) - expected_total) > 1e-3:
        raise AssertionError(
            f"Bridge-B nat conservation violated: aligned={float(aligned.sum()):.6f} vs expected={expected_total:.6f}"
        )
    if not per_char:
        return aligned
    char_lens = np.maximum(1.0, (t_ends - t_starts).astype(np.float32))
    return aligned / char_lens
