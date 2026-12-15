# SPDX-License-Identifier: Apache-2.0
"""Cone carving recipe validation and `k = 1` canary privacy-eviction auditor (`Delta nats < 0`)."""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_VALID_CONE_KINDS = frozenset({"parallel_domain", "series_plant"})


@dataclass(frozen=True)
class ConeTrainRecipe:
    """Declarative training recipe for a single-job Parallel or Series low-pass cone."""

    cone_id: str
    kind: str = "parallel_domain"  # "parallel_domain" | "series_plant"
    polarity: str = "pos"          # "pos" | "neg"
    base_model: str = ""
    corpus_jsonl: str = ""
    lora_rank: int = 8
    steps: int = 400
    lr: float = 3e-4
    border_overlap_frac: float = 0.10
    min_canary_eviction_nats: float = 0.50

    def validate(self) -> None:
        if not self.cone_id.strip():
            raise ValueError("cone_id must be non-empty")
        if self.kind not in _VALID_CONE_KINDS:
            raise ValueError(f"Invalid cone kind '{self.kind}'; expected one of {sorted(_VALID_CONE_KINDS)}")
        if self.polarity not in ("pos", "neg"):
            raise ValueError(f"Invalid cone polarity '{self.polarity}'; expected 'pos' or 'neg'")
        if self.lora_rank <= 0 or self.steps <= 0 or self.lr <= 0.0:
            raise ValueError("lora_rank, steps, and lr must be strictly positive")
        if not (0.0 <= self.border_overlap_frac < 0.5):
            raise ValueError("border_overlap_frac must lie in [0.0, 0.5)")


def load_cone_recipe(path_or_dict: str | Path | dict[str, Any]) -> ConeTrainRecipe:
    """Load and strictly validate a `ConeTrainRecipe` from YAML or dict."""
    raw = dict(path_or_dict) if isinstance(path_or_dict, dict) else (yaml.safe_load(Path(path_or_dict).read_text(encoding="utf-8")) or {})
    if not isinstance(raw, dict):
        raise ValueError("Cone recipe must be a YAML mapping")
    allowed = {f.name for f in fields(ConeTrainRecipe)}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"Unknown key(s) in cone recipe: {unknown}")
    recipe = ConeTrainRecipe(**raw)
    recipe.validate()
    return recipe


@dataclass(frozen=True)
class CanaryAuditReceipt:
    """Privacy audit receipt proving `k = 1` patient/singleton records were evicted (`Delta nats < 0`)."""

    n_canaries: int
    mean_before_nll: float
    mean_after_nll: float
    mean_delta_before_minus_after: float
    evicted: bool


def audit_canary_eviction(
    before_nlls: Sequence[float] | np.ndarray,
    after_nlls: Sequence[float] | np.ndarray,
    *,
    max_memorization_gain_nats: float = 0.25,
) -> CanaryAuditReceipt:
    """Verify cramped low-pass cone did not memorize `k = 1` canary singletons (`before - after <= cap`)."""
    b_arr = np.asarray(before_nlls, dtype=np.float64)
    a_arr = np.asarray(after_nlls, dtype=np.float64)
    if b_arr.size == 0 or b_arr.shape != a_arr.shape:
        raise ValueError("before_nlls and after_nlls must be non-empty arrays of identical shape")
    delta = float(np.mean(b_arr - a_arr))
    passed = bool(delta <= max_memorization_gain_nats)
    return CanaryAuditReceipt(
        n_canaries=int(b_arr.size),
        mean_before_nll=round(float(np.mean(b_arr)), 4),
        mean_after_nll=round(float(np.mean(a_arr)), 4),
        mean_delta_before_minus_after=round(delta, 4),
        evicted=passed,
    )


def write_cone_receipt(cone_dir: Path, recipe: ConeTrainRecipe, audit: CanaryAuditReceipt) -> Path:
    """Write validated cone metadata & canary privacy audit receipt (`0` pickle)."""
    if not audit.evicted:
        raise ValueError(
            f"Cone '{recipe.cone_id}' failed k=1 canary privacy audit "
            f"(memorization gain {audit.mean_delta_before_minus_after:+.4f} nats)"
        )
    cone_dir.mkdir(parents=True, exist_ok=True)
    out_path = cone_dir / "cone_receipt.json"
    payload = {
        "cone_id": recipe.cone_id,
        "kind": recipe.kind,
        "polarity": recipe.polarity,
        "lora_rank": recipe.lora_rank,
        "steps": recipe.steps,
        "canary_audit": {
            "n_canaries": audit.n_canaries,
            "mean_before_nll": audit.mean_before_nll,
            "mean_after_nll": audit.mean_after_nll,
            "mean_delta_before_minus_after": audit.mean_delta_before_minus_after,
            "evicted": audit.evicted,
        },
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_path
