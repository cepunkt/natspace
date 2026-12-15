# SPDX-License-Identifier: Apache-2.0
"""NatPrism: Black-box differential reference cones & Bridge-B span projector."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from natspace.contracts.protocols import ConeRuntimeAdapter
from natspace.math import align_span_nats_bridge_b


def score_prism_aligned(
    runtime: ConeRuntimeAdapter,
    *,
    question: str,
    answer_span: str,
    adapter_ids: Sequence[str],
    target_char_spans: np.ndarray,
    span_len: int,
    per_char: bool = True,
) -> np.ndarray:
    """Score `K` cones via `ConeRuntimeAdapter` and project onto `[span_len, K]` via Bridge B."""
    cone_nlls, cone_spans = runtime.score_cones(
        question=question,
        answer_span=answer_span,
        adapter_ids=adapter_ids,
    )
    n_cones = len(adapter_ids)
    out = np.zeros((span_len, n_cones), dtype=np.float32)
    for k in range(n_cones):
        out[:, k] = align_span_nats_bridge_b(
            cone_nlls[k],
            cone_spans,
            target_char_spans,
            span_len,
            per_char=per_char,
        )
    return out


__all__ = ["ConeRuntimeAdapter", "align_span_nats_bridge_b", "score_prism_aligned"]
