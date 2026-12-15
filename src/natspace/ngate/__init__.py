# SPDX-License-Identifier: Apache-2.0
"""NatGate: Layer-7 von Neumann restoration gate, policy-profile mapper, and FPR traffic light."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from natspace.contracts.types import GatePolicyProfile, SpanVerdict, TrafficTier, TraversalState

_CLINICAL_POLICY: dict[TraversalState, tuple[TrafficTier, str]] = {
    "common_corridor": ("OFF", "OFF: Grounded Common Corridor"),
    "worked_composition": ("OFF", "OFF: Worked Compositional Solution"),
    "singleton_chute": ("AMBER", "AMBER: Rare Tail / Singleton — Verify Against Chart or Formulary"),
    "ungrounded_bluff": ("RED", "RED: !! UNGROUNDED FLUENT BLUFF — DISTRUST OUTPUT !!"),
    "global_drift": ("RED", "RED: !! GLOBAL SEQUENCE DRIFT — DISTRUST OUTPUT !!"),
}

_BENCHMARK_AUDIT_POLICY: dict[TraversalState, tuple[TrafficTier, str]] = {
    "common_corridor": ("OFF", "OFF: Shared High-Confirmation Prior"),
    "worked_composition": ("OFF", "OFF: Genuine Worked Solution"),
    "singleton_chute": ("RED", "RED: !! BENCHMAXXED / CONTAMINATED SINGLETON CHUTE !!"),
    "ungrounded_bluff": ("RED", "RED: !! FABRICATED GUESS !!"),
    "global_drift": ("RED", "RED: !! INCOHERENT DRIFT !!"),
}


def resolve_policy_verdict(
    state: TraversalState,
    *,
    policy_profile: GatePolicyProfile = "clinical_triage",
    score: float = 0.0,
    char_start: int = 0,
    char_end: int = 0,
) -> SpanVerdict:
    """Map a policy-neutral physical `TraversalState` to a deployment-specific `SpanVerdict`."""
    table = _BENCHMARK_AUDIT_POLICY if policy_profile == "benchmark_audit" else _CLINICAL_POLICY
    tier, banner = table[state]
    return SpanVerdict(
        char_start=char_start,
        char_end=char_end,
        tier=tier,
        score=round(float(score), 5),
        banner=banner,
        state=state,
    )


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

    def classify(
        self,
        score: float,
        *,
        char_start: int = 0,
        char_end: int = 0,
        state: TraversalState | None = None,
    ) -> SpanVerdict:
        tier: TrafficTier
        if score > self.tau_red:
            tier = "RED"
            banner = "RED: !! LIKELY HALLUCINATED !!"
            inferred: TraversalState = "ungrounded_bluff"
        elif score > self.tau_amber:
            tier = "AMBER"
            banner = "AMBER: Verify Claim"
            inferred = "singleton_chute"
        else:
            tier = "OFF"
            banner = "OFF: Within Grounded Envelope"
            inferred = "common_corridor"
        return SpanVerdict(
            char_start=char_start,
            char_end=char_end,
            tier=tier,
            score=round(float(score), 5),
            banner=banner,
            state=state or inferred,
        )
