# SPDX-License-Identifier: Apache-2.0
"""Deterministic CPU tests for firewalled offline `natspace.tools` workbench utilities."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file as save_safetensors

from natspace.contracts import PathPipeSpec, load_config
from natspace.tools import (
    TraceShard,
    audit_canary_eviction,
    load_cone_recipe,
    load_trace_shard,
    pull_git_or_local_dataset,
    pull_hf_dataset,
    pull_safetensors_model,
    save_trace_shard,
    train_parallel_path_bundle,
    verify_model_manifest,
    write_cone_receipt,
)


def test_model_and_dataset_pullers_block_pickles_and_pin_sha256(tmp_path: Path) -> None:
    cfg = load_config({"runtime": {"models_dir": str(tmp_path / "models"), "datasets_dir": str(tmp_path / "datasets"), "work_dir": str(tmp_path / "work")}})
    m_root = cfg.runtime.resolve_models_dir(tmp_path)
    d_root = cfg.runtime.resolve_datasets_dir(tmp_path)

    def _fake_model_dl(*, local_dir: str, **_kw: object) -> str:
        p = Path(local_dir)
        save_safetensors({"w": torch.ones(2, 2)}, str(p / "model.safetensors"))
        (p / "config.json").write_text('{"arch": "test"}\n', encoding="utf-8")
        return local_dir

    m_man = pull_safetensors_model("org/tiny-plant", m_root, downloader=_fake_model_dl)
    assert "model.safetensors" in m_man.files_sha256
    verified = verify_model_manifest(Path(m_man.local_dir))
    assert verified.repo_id == "org/tiny-plant"

    # Injecting a forbidden .bin pickle weight file must trip verification immediately
    bad_bin = Path(m_man.local_dir) / "pytorch_model.bin"
    bad_bin.write_bytes(b"pickle")
    with pytest.raises(ValueError, match="Forbidden pickle weight"):
        verify_model_manifest(Path(m_man.local_dir))
    bad_bin.unlink()

    def _fake_ds_dl(*, local_dir: str, **_kw: object) -> str:
        p = Path(local_dir)
        (p / "train.jsonl").write_text('{"q": "a", "r": "b"}\n', encoding="utf-8")
        return local_dir

    ds_hf = pull_hf_dataset("org/clinical-qa", d_root, downloader=_fake_ds_dl)
    assert "train.jsonl" in ds_hf.files_sha256

    local_src = tmp_path / "ext_repo"
    local_src.mkdir()
    (local_src / "data.jsonl").write_text('{"q": "x"}\n', encoding="utf-8")
    (local_src / "evil_loader.py").write_text("import os\n", encoding="utf-8")
    ds_local = pull_git_or_local_dataset(str(local_src), "clean_copy", d_root)
    assert "data.jsonl" in ds_local.files_sha256
    assert "evil_loader.py" not in ds_local.files_sha256


def test_cone_recipe_canary_audit_and_parallel_path_oof_trainer(tmp_path: Path) -> None:
    recipe = load_cone_recipe({"cone_id": "pos_clinical", "kind": "parallel_domain", "polarity": "pos", "lora_rank": 6, "steps": 200})
    good_audit = audit_canary_eviction([11.0, 12.0], [11.4, 12.2])
    rec_path = write_cone_receipt(tmp_path / "cone_out", recipe, good_audit)
    assert rec_path.is_file()

    leaked_audit = audit_canary_eviction([11.0, 12.0], [1.5, 1.2])
    assert leaked_audit.evicted is False
    with pytest.raises(ValueError, match="failed k=1 canary privacy audit"):
        write_cone_receipt(tmp_path / "cone_bad", recipe, leaked_audit)

    rng = np.random.default_rng(42)
    labels = np.array([0] * 9 + [1] * 9, dtype=np.int64)
    prism = rng.normal(0.0, 0.4, size=(18, 8, 4)).astype(np.float32)
    horiz = rng.normal(0.0, 0.4, size=(18, 8, 6)).astype(np.float32)
    prism[9:] += 2.5
    horiz[9:] += 2.5

    shard = TraceShard(
        split_name="toy_train",
        lengths=np.full(18, 8, dtype=np.int64),
        labels=labels,
        prism_channels=prism,
        horiz_channels=horiz,
        vert_channels=None,
    )
    save_trace_shard(tmp_path / "shards", shard)
    reloaded = load_trace_shard(tmp_path / "shards", "toy_train")

    pipes = (
        PathPipeSpec(id="cone_short", source="prism", window_tokens=4),
        PathPipeSpec(id="horiz_tail", source="scope_horizontal", window_tokens=0, layer_start=0.5, layer_end=1.0),
    )
    receipt = train_parallel_path_bundle(reloaded, pipes, tmp_path / "bundle", n_folds=3, epochs=8, d_model=16)
    assert receipt.restoration_gate_oof_auroc >= 0.9
    assert (tmp_path / "bundle" / "natpath_bundle.safetensors").is_file()
