# SPDX-License-Identifier: Apache-2.0
"""Core domain enums and immutable telemetry / verdict structures."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ProfileMode = Literal["natwhite", "natblack", "natgrey"]
TrafficTier = Literal["OFF", "AMBER", "RED"]
TelemetryRetention = Literal["off", "collapsed_only", "local_full_metrics"]
ScopeCaptureMode = Literal["vertical_and_horizontal", "horizontal_only", "vertical_only"]
PathPipeSource = Literal["prism", "scope_horizontal", "scope_vertical", "scope_joint"]
TraversalState = Literal[
    "common_corridor",
    "worked_composition",
    "singleton_chute",
    "ungrounded_bluff",
    "global_drift",
]
GatePolicyProfile = Literal["clinical_triage", "benchmark_audit", "default_fpr"]


@dataclass(frozen=True)
class SpanVerdict:
    """Character-aligned Layer-7 erasure/warning verdict over a response span."""

    char_start: int
    char_end: int
    tier: TrafficTier
    score: float
    banner: str
    state: TraversalState = "common_corridor"


@dataclass(frozen=True)
class CollapsedTurnSummary:
    """Landauer T-axis-collapsed (< 64-bit equivalent) non-invertible turn summary."""

    model_id: str
    profile: ProfileMode
    overall_tier: TrafficTier
    overall_score: float
    span_count: int
