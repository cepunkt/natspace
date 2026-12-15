#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-shot safe dataset puller (HF Hub or git/local repo) into `runtime.datasets_dir`."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from natspace.contracts import NatSpaceConfig, load_config
from natspace.tools import pull_git_or_local_dataset, pull_hf_dataset


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pull a dataset from HF Hub or git/local repo into runtime.datasets_dir")
    ap.add_argument("source", help="HF dataset ID (org/dataset) or git URL / local path when --git-or-local")
    ap.add_argument("--name", default=None, help="Local dataset folder name (required with --git-or-local)")
    ap.add_argument("--git-or-local", action="store_true", help="Treat source as git URL or local directory")
    ap.add_argument("--config", default=None)
    ap.add_argument("--datasets-dir", default=None)
    ap.add_argument("--revision", default="main")
    args = ap.parse_args(argv)

    default_cfg = REPO_ROOT / "config.yml"
    cfg = load_config(args.config) if args.config else (load_config(default_cfg) if default_cfg.exists() else NatSpaceConfig())
    ds_root = cfg.runtime.resolve_datasets_dir(REPO_ROOT, args.datasets_dir)

    if args.git_or_local:
        ds_name = args.name or Path(args.source.rstrip("/")).stem
        manifest = pull_git_or_local_dataset(args.source, ds_name, ds_root, revision=args.revision)
    else:
        manifest = pull_hf_dataset(args.source, ds_root, revision=args.revision)
    print(f"Pinned {len(manifest.files_sha256)} data file(s) in {manifest.local_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
