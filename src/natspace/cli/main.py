# SPDX-License-Identifier: Apache-2.0
"""`natspace` CLI entrypoint (validates config, inspects profile, or queries local `natspaced`)."""
from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from natspace import __version__
from natspace.contracts.config import NatSpaceConfig, load_config


def build_cli_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="natspace", description="NatSpace signal telemetry CLI")
    ap.add_argument("--version", action="version", version=f"natspace {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_cfg = sub.add_parser("validate-config", help="Validate a NatSpace YAML configuration file")
    p_cfg.add_argument("--config", required=True, help="Path to config.yml")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_cli_parser().parse_args(argv)
    if args.cmd == "validate-config":
        cfg: NatSpaceConfig = load_config(args.config)
        print(
            json.dumps(
                {
                    "valid": True,
                    "profile": cfg.profile,
                    "telemetry_retention": cfg.security.telemetry_retention,
                    "residency": cfg.runtime.residency,
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
