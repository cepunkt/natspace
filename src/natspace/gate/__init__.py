# SPDX-License-Identifier: Apache-2.0
"""NatGate: Layer-7 false-alarm-calibrated traffic light & security-governed metric sink."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from natspace.contracts.types import SpanVerdict, TrafficTier


@dataclass(frozen=True)
class TrafficLightThresholds:
    """Calibrated false-positive-rate warning thresholds."""

    tau_amber: float
    tau_red: float

    @classmethod
    def calibrate(
        cls,
        grounded_scores: Sequence[float] | np.ndarray,
        *,
        fpr_amber: float = 0.05,
        fpr_red: float = 0.02,
        min_samples: int = 10,
    ) -> TrafficLightThresholds:
        arr = np.asarray(grounded_scores, dtype=np.float64)
        if arr.size < min_samples:
            raise ValueError(f"Gate calibration requires at least {min_samples} grounded traces (got {arr.size})")
        if not (0.0 < fpr_red < fpr_amber < 1.0):
            raise ValueError("FPR budgets must satisfy 0 < fpr_red < fpr_amber < 1")
        return cls(
            tau_amber=float(np.quantile(arr, 1.0 - fpr_amber)),
            tau_red=float(np.quantile(arr, 1.0 - fpr_red)),
        )

    def classify(self, score: float, *, char_start: int = 0, char_end: int = 0) -> SpanVerdict:
        tier: TrafficTier
        if score > self.tau_red:
            tier = "RED"
            banner = "RED: !! LIKELY HALLUCINATED !!"
        elif score > self.tau_amber:
            tier = "AMBER"
            banner = "AMBER: Verify Claim"
        else:
            tier = "OFF"
            banner = "OFF: Within Grounded Envelope"
        return SpanVerdict(
            char_start=char_start,
            char_end=char_end,
            tier=tier,
            score=round(float(score), 5),
            banner=banner,
        )
