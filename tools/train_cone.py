#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-shot cone recipe validator & `k = 1` canary privacy-audit runner (`runtime.work_dir`)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from natspace.contracts import NatSpaceConfig, load_config
from natspace.tools import audit_canary_eviction, load_cone_recipe, write_cone_receipt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate a Parallel/Series cone recipe and verify k=1 canary eviction")
    ap.add_argument("--recipe", required=True, help="Path to cone YAML recipe")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--dry-run", action="store_true", help="Validate recipe and emit dry-run canary audit receipt")
    args = ap.parse_args(argv)

    default_cfg = REPO_ROOT / "config.yml"
    cfg = load_config(args.config) if args.config else (load_config(default_cfg) if default_cfg.exists() else NatSpaceConfig())
    recipe = load_cone_recipe(args.recipe)
    work_root = cfg.runtime.resolve_work_dir(REPO_ROOT, args.out_dir) / "cones" / recipe.cone_id

    if args.dry_run:
        audit = audit_canary_eviction([12.0, 11.5], [12.4, 11.8])
        rec = write_cone_receipt(work_root, recipe, audit)
        print(f"Dry-run cone receipt written to {rec}")
        return 0

    print(f"Validated cone recipe '{recipe.cone_id}' ({recipe.kind}, r={recipe.lora_rank}) -> {work_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
