#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-shot parallel Stage-1 `0`-vocab BERT & OOF `NatGate` restoration trainer."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from natspace.contracts import NatSpaceConfig, load_config
from natspace.tools import load_trace_shard, train_parallel_path_bundle


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train parallel 0-vocab BERT pipes + OOF restoration gate on a TraceShard")
    ap.add_argument("--shard-dir", required=True, help="Directory holding <split>.safetensors + .meta.json")
    ap.add_argument("--split", default="train", help="Split name inside --shard-dir")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    default_cfg = REPO_ROOT / "config.yml"
    cfg = load_config(args.config) if args.config else (load_config(default_cfg) if default_cfg.exists() else NatSpaceConfig())
    out_dir = Path(args.out_dir) if args.out_dir else (cfg.runtime.resolve_work_dir(REPO_ROOT) / "bundles" / "natpath_default")

    shard = load_trace_shard(Path(args.shard_dir), args.split)
    receipt = train_parallel_path_bundle(
        shard,
        cfg.path.pipes,
        out_dir,
        n_folds=args.folds,
        epochs=args.epochs,
        device=args.device,
    )
    print(json.dumps({"bundle_dir": receipt.bundle_dir, "pipes": receipt.pipe_oof_aurocs, "gate_oof_auroc": receipt.restoration_gate_oof_auroc}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
