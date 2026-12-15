# SPDX-License-Identifier: Apache-2.0
"""`natspaced` daemon entrypoint resolving config preload with startup-argument fallbacks."""
from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from natspace import __version__
from natspace.contracts.config import NatSpaceConfig, load_config
from natspace.pipeline import ActivePipeline
from natspace.runtime import ModelPool


def build_daemon_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="natspaced", description="NatSpace resident telemetry daemon")
    ap.add_argument("--version", action="version", version=f"natspaced {__version__}")
    ap.add_argument("--config", default=None, help="Path to YAML configuration file")
    ap.add_argument("--plant-model", default=None, help="Fallback plant model when runtime.preload_plant is unset")
    ap.add_argument("--prism-base", default=None, help="Fallback prism base when runtime.preload_prism_base is unset")
    ap.add_argument("--dry-run", action="store_true", help="Validate config & print resolved runtime plan")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_daemon_parser().parse_args(argv)
    cfg = load_config(args.config) if args.config else NatSpaceConfig()
    pool = ModelPool(
        cfg.runtime,
        startup_plant=args.plant_model,
        startup_prism_base=args.prism_base,
    )
    pipe = ActivePipeline(config=cfg, pool=pool)
    if args.dry_run:
        plan = {
            "profile": cfg.profile,
            "bind": cfg.daemon.bind,
            "uses_scope": pipe.uses_scope,
            "uses_prism": pipe.uses_prism,
            "resolved_plant": pool.default_plant_id,
            "resolved_prism_base": pool.default_prism_base_id,
            "telemetry_retention": cfg.security.telemetry_retention,
        }
        print(json.dumps(plan, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
