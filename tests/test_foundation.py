# SPDX-License-Identifier: Apache-2.0
"""Fast deterministic CPU unit tests for `natspace` contracts, security fences, math, and runtime pool."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from natspace.cli.main import main as cli_main
from natspace.contracts import CollapsedTurnSummary, load_config
from natspace.daemon.main import main as daemon_main
from natspace.math import align_span_nats_bridge_b, compute_auroc
from natspace.ngate import TrafficLightThresholds, resolve_policy_verdict
from natspace.nprism import score_prism_aligned
from natspace.pipeline import ActivePipeline
from natspace.runtime import ModelPool


class _DummyPlant:
    def __init__(self, model_id: str) -> None:
        self._id = model_id
        self.closed = False

    @property
    def model_id(self) -> str:
        return self._id

    @property
    def n_layers(self) -> int:
        return 4

    @property
    def norm_topology(self) -> str:
        return "post_sublayer"

    def close(self) -> None:
        self.closed = True


class _DummyPrism:
    def __init__(self, base_id: str) -> None:
        self._id = base_id
        self.closed = False

    @property
    def base_model_id(self) -> str:
        return self._id

    def score_cones(self, question: str, answer_span: str, adapter_ids: list[str]) -> tuple[np.ndarray, list[tuple[int, int]]]:
        nlls = np.ones((len(adapter_ids), 1), dtype=np.float32)
        return nlls, [(0, max(1, len(answer_span) + len(question) * 0))]

    def close(self) -> None:
        self.closed = True


def test_strict_config_rejects_unknown_keys_and_non_loopback_full_metrics(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown top-level config key"):
        load_config({"profile": "natgrey", "typo_key": 123})

    with pytest.raises(ValueError, match="Unknown config key\\(s\\) in 'security'"):
        load_config({"security": {"bad_flag": True}})

    with pytest.raises(ValueError, match="forbidden on non-loopback"):
        load_config(
            {
                "daemon": {"bind": "0.0.0.0:8765"},
                "security": {"telemetry_retention": "local_full_metrics"},
            }
        )

    cfg_file = tmp_path / "config.yml"
    cfg_file.write_text(
        "profile: natblack\nsecurity:\n  telemetry_retention: collapsed_only\nprism:\n  precision: q4\n  adapters:\n    - {id: pos_bio, polarity: pos, path: ./cones/pos_bio}\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    assert cfg.profile == "natblack"
    assert len(cfg.prism.adapters) == 1
    assert cfg.prism.adapters[0].id == "pos_bio"
    assert cli_main(["validate-config", "--config", str(cfg_file)]) == 0


def test_runtime_pool_config_preload_and_startup_arg_fallback() -> None:
    loads: list[str] = []

    def _load_plant(mid: str) -> _DummyPlant:
        loads.append(f"plant:{mid}")
        return _DummyPlant(mid)

    def _load_prism(bid: str) -> _DummyPrism:
        loads.append(f"prism:{bid}")
        return _DummyPrism(bid)

    # 1. Config preload unset -> falls back cleanly to startup parameters
    cfg_fallback = load_config({"profile": "natgrey"})
    pool = ModelPool(
        cfg_fallback.runtime,
        plant_loader=_load_plant,
        prism_loader=_load_prism,
        startup_plant="medgemma-4b-it",
        startup_prism_base="pythia-70m-deduped",
    )
    pool.preload()
    assert loads == ["plant:medgemma-4b-it", "prism:pythia-70m-deduped"]
    # Second fetch hits resident cache without reloading
    p1 = pool.get_plant()
    c1 = pool.get_prism()
    assert len(loads) == 2
    assert p1.model_id == "medgemma-4b-it" and p1.n_layers == 4 and p1.norm_topology == "post_sublayer"
    assert c1.base_model_id == "pythia-70m-deduped"
    nlls, spans = c1.score_cones("Q", "Answer", ["pos_a"])
    assert nlls.shape == (1, 1) and spans == [(0, 6)]
    proj = score_prism_aligned(
        c1,
        question="Q",
        answer_span="Answer",
        adapter_ids=["pos_a"],
        target_char_spans=np.asarray([[0, 3], [3, 6]], dtype=np.int32),
        span_len=2,
        per_char=False,
    )
    assert proj.shape == (2, 1) and abs(float(proj.sum()) - 1.0) < 1e-5

    # 2. Config preload set -> overrides startup parameters
    cfg_override = load_config({"runtime": {"preload_plant": "pinned-plant"}})
    pool2 = ModelPool(cfg_override.runtime, startup_plant="ignored-arg")
    assert pool2.default_plant_id == "pinned-plant"

    pipe = ActivePipeline(config=cfg_fallback, pool=pool)
    assert pipe.uses_scope is True and pipe.uses_prism is True
    with pytest.raises(ValueError, match="max_input_chars"):
        ActivePipeline(
            config=load_config({"security": {"max_input_chars": 5}}),
            pool=pool,
        ).enforce_input_security("123", "456")

    pool.close_all()
    assert daemon_main(["--dry-run", "--plant-model", "medgemma-4b-it"]) == 0


def test_math_bridge_b_conservation_and_gate_thresholds() -> None:
    target_spans = np.asarray([[0, 4], [5, 10], [11, 16]], dtype=np.int32)
    aligned = align_span_nats_bridge_b(
        np.asarray([1.5, 3.25], dtype=np.float32),
        [(0, 6), (6, 15)],
        target_spans,
        3,
        per_char=False,
    )
    assert abs(float(aligned.sum()) - 4.75) < 1e-5
    assert compute_auroc([0.9, 0.8], [0.1, 0.2]) == 1.0

    with pytest.raises(ValueError, match="at least 10"):
        TrafficLightThresholds.calibrate([1.0, 1.1])

    gate = TrafficLightThresholds.calibrate(np.linspace(0.5, 1.0, 50))
    assert gate.classify(0.6).tier == "OFF"
    assert gate.classify(2.5).tier == "RED"
    clin_s = resolve_policy_verdict("singleton_chute", policy_profile="clinical_triage", score=0.7)
    bench_s = resolve_policy_verdict("singleton_chute", policy_profile="benchmark_audit", score=0.7)
    assert clin_s.tier == "AMBER" and clin_s.state == "singleton_chute"
    assert bench_s.tier == "RED" and "BENCHMAXXED" in bench_s.banner

    pipe_cfg = load_config(
        {
            "scope": {"capture_mode": "horizontal_only"},
            "path": {
                "supervision": "window_localized",
                "pipes": [
                    {"id": "cone_s", "source": "prism", "window_tokens": 50},
                    {"id": "horiz_exit", "source": "scope_horizontal", "layer_start": 0.9, "layer_end": 1.0},
                ],
            },
            "gate": {"policy_profile": "benchmark_audit", "combiner": "restoration_l2"},
        }
    )
    assert pipe_cfg.scope.capture_mode == "horizontal_only"
    assert len(pipe_cfg.path.pipes) == 2 and pipe_cfg.path.pipes[1].layer_start == 0.9
    with pytest.raises(ValueError, match="layer slice"):
        load_config({"path": {"pipes": [{"id": "bad", "source": "scope_horizontal", "layer_start": 0.9, "layer_end": 0.5}]}})

    summary = CollapsedTurnSummary(
        model_id="medgemma-4b-it",
        profile="natgrey",
        overall_tier="RED",
        overall_score=2.5,
        span_count=1,
    )
    assert summary.overall_tier == "RED"
