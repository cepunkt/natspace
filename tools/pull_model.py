#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-shot safetensors model puller & SHA-256 manifest verifier (`runtime.models_dir`)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from natspace.contracts import NatSpaceConfig, load_config
from natspace.tools import pull_safetensors_model, verify_model_manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pull or verify a safetensors model into runtime.models_dir")
    ap.add_argument("repo_or_dir", help="HF repo_id (org/model) or local model directory when --verify-only")
    ap.add_argument("--config", default=None, help="Optional YAML config (defaults to config.yml if present)")
    ap.add_argument("--models-dir", default=None, help="Override destination models_dir")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args(argv)

    default_cfg = REPO_ROOT / "config.yml"
    cfg = load_config(args.config) if args.config else (load_config(default_cfg) if default_cfg.exists() else NatSpaceConfig())
    models_root = cfg.runtime.resolve_models_dir(REPO_ROOT, args.models_dir)

    if args.verify_only:
        manifest = verify_model_manifest(Path(args.repo_or_dir))
    else:
        manifest = pull_safetensors_model(args.repo_or_dir, models_root, revision=args.revision)
    print(f"Verified {len(manifest.files_sha256)} file(s) in {manifest.local_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
