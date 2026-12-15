# SPDX-License-Identifier: Apache-2.0
"""Offline telemetry trace shard cache (`safetensors` + JSONL metadata, zero pickle)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors


@dataclass(frozen=True)
class TraceShard:
    """Cached telemetry shard `[N, T, C]` for fast offline `NatPath` and `NatGate` training."""

    split_name: str
    lengths: np.ndarray               # [N] int64
    labels: np.ndarray                # [N] int64 (0 = grounded, 1 = fault; -1 = unlabeled)
    prism_channels: np.ndarray | None
    horiz_channels: np.ndarray | None
    vert_channels: np.ndarray | None


def save_trace_shard(shard_dir: Path, shard: TraceShard) -> Path:
    """Persist `TraceShard` strictly via `safetensors` + JSON metadata (`0` `np.save` pickle risk)."""
    shard_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {
        "lengths": torch.from_numpy(np.asarray(shard.lengths, dtype=np.int64)).contiguous(),
        "labels": torch.from_numpy(np.asarray(shard.labels, dtype=np.int64)).contiguous(),
    }
    present: list[str] = []
    for key, arr in (
        ("prism_channels", shard.prism_channels),
        ("horiz_channels", shard.horiz_channels),
        ("vert_channels", shard.vert_channels),
    ):
        if arr is not None:
            tensors[key] = torch.from_numpy(np.asarray(arr, dtype=np.float32)).contiguous()
            present.append(key)

    st_path = shard_dir / f"{shard.split_name}.safetensors"
    meta_path = shard_dir / f"{shard.split_name}.meta.json"
    save_safetensors(tensors, str(st_path))
    meta = {
        "split_name": shard.split_name,
        "n_samples": int(len(shard.lengths)),
        "present_tensors": present,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return st_path


def load_trace_shard(shard_dir: Path, split_name: str) -> TraceShard:
    """Load a `safetensors`-persisted `TraceShard`."""
    meta = json.loads((shard_dir / f"{split_name}.meta.json").read_text(encoding="utf-8"))
    tensors = load_safetensors(str(shard_dir / f"{split_name}.safetensors"))
    present = set(meta.get("present_tensors", ()))
    return TraceShard(
        split_name=str(meta["split_name"]),
        lengths=tensors["lengths"].cpu().numpy(),
        labels=tensors["labels"].cpu().numpy(),
        prism_channels=tensors["prism_channels"].cpu().numpy() if "prism_channels" in present else None,
        horiz_channels=tensors["horiz_channels"].cpu().numpy() if "horiz_channels" in present else None,
        vert_channels=tensors["vert_channels"].cpu().numpy() if "vert_channels" in present else None,
    )
