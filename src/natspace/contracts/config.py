# SPDX-License-Identifier: Apache-2.0
"""Strict, fail-loud YAML configuration schemas (rejects unknown keys and unsafe combinations)."""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

from natspace.contracts.types import ProfileMode, TelemetryRetention

_VALID_PROFILES = frozenset({"natwhite", "natblack", "natgrey"})
_VALID_RETENTION = frozenset({"off", "collapsed_only", "local_full_metrics"})
_VALID_RESIDENCY = frozenset({"sticky", "on_demand"})
_LOOPBACK_PREFIXES = ("127.0.0.1:", "localhost:", "[::1]:", "unix://")


def _construct_strict(cls: type[Any], raw: dict[str, Any] | None, section: str) -> Any:
    if raw is None:
        return cls()
    if not isinstance(raw, dict):
        raise ValueError(f"Config section '{section}' must be a mapping, got {type(raw).__name__}")
    allowed = {f.name for f in fields(cls)}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"Unknown config key(s) in '{section}': {unknown}")
    return cls(**raw)


@dataclass(frozen=True)
class SecurityConfig:
    offline_only: bool = True
    verify_sha256: bool = False
    redact_text_in_logs: bool = True
    max_input_chars: int = 16384
    telemetry_retention: TelemetryRetention = "collapsed_only"
    allow_remote_full_metrics: bool = False


@dataclass(frozen=True)
class RuntimeConfig:
    residency: str = "sticky"
    device: str = "auto"
    preload_plant: str | None = None
    preload_prism_base: str | None = None

    def resolve_plant(self, cli_plant: str | None = None) -> str | None:
        """Return configured preload plant or fall back cleanly to startup CLI/daemon argument."""
        return self.preload_plant or cli_plant

    def resolve_prism_base(self, cli_prism_base: str | None = None) -> str | None:
        """Return configured Prism base model or fall back cleanly to startup argument."""
        return self.preload_prism_base or cli_prism_base


@dataclass(frozen=True)
class DaemonConfig:
    bind: str = "127.0.0.1:8765"


@dataclass(frozen=True)
class ScopeConfig:
    enabled: bool = True
    backend: str = "hf_eager"
    norm_topology: str = "auto"
    depth_bins: int = 16
    ref_preset: str | None = None


@dataclass(frozen=True)
class AdapterSpec:
    id: str
    polarity: str
    path: str
    sha256: str | None = None
    enabled: bool = True


@dataclass(frozen=True)
class PrismConfig:
    enabled: bool = True
    backend: str = "hf_peft"
    precision: str = "q4"
    adapters: tuple[AdapterSpec, ...] = ()


@dataclass(frozen=True)
class PathConfig:
    enabled: bool = True
    mode: str = "universal_stencil"
    ranges: tuple[int, ...] = (50, 250, 0)
    bundle_dir: str | None = None


@dataclass(frozen=True)
class GateConfig:
    fpr_red: float = 0.02
    fpr_amber: float = 0.05


@dataclass(frozen=True)
class NatSpaceConfig:
    profile: ProfileMode = "natgrey"
    security: SecurityConfig = SecurityConfig()
    runtime: RuntimeConfig = RuntimeConfig()
    daemon: DaemonConfig = DaemonConfig()
    scope: ScopeConfig = ScopeConfig()
    prism: PrismConfig = PrismConfig()
    path: PathConfig = PathConfig()
    gate: GateConfig = GateConfig()

    def validate(self) -> None:
        if self.profile not in _VALID_PROFILES:
            raise ValueError(f"Invalid profile '{self.profile}'; expected one of {sorted(_VALID_PROFILES)}")
        if self.security.telemetry_retention not in _VALID_RETENTION:
            raise ValueError(f"Invalid telemetry_retention '{self.security.telemetry_retention}'")
        if self.runtime.residency not in _VALID_RESIDENCY:
            raise ValueError(f"Invalid runtime.residency '{self.runtime.residency}'")
        if self.security.max_input_chars <= 0:
            raise ValueError("security.max_input_chars must be positive")
        if not (0.0 < self.gate.fpr_red < self.gate.fpr_amber < 1.0):
            raise ValueError("gate thresholds must satisfy 0 < fpr_red < fpr_amber < 1")
        is_loopback = self.daemon.bind.startswith(_LOOPBACK_PREFIXES)
        if (
            self.security.telemetry_retention == "local_full_metrics"
            and not is_loopback
            and not self.security.allow_remote_full_metrics
        ):
            raise ValueError(
                "security.telemetry_retention='local_full_metrics' is forbidden on non-loopback daemon bind "
                f"'{self.daemon.bind}' unless allow_remote_full_metrics=True"
            )


def _parse_prism(raw_prism: dict[str, Any] | None) -> PrismConfig:
    if raw_prism is None:
        return PrismConfig()
    if not isinstance(raw_prism, dict):
        raise ValueError("Config section 'prism' must be a mapping")
    copy_d = dict(raw_prism)
    raw_adapters = copy_d.pop("adapters", ())
    adapters = tuple(
        _construct_strict(AdapterSpec, item, f"prism.adapters[{i}]")
        for i, item in enumerate(raw_adapters)
    )
    cfg = _construct_strict(PrismConfig, copy_d, "prism")
    return PrismConfig(
        enabled=cfg.enabled,
        backend=cfg.backend,
        precision=cfg.precision,
        adapters=adapters,
    )


def _parse_path(raw_path: dict[str, Any] | None) -> PathConfig:
    if raw_path is None:
        return PathConfig()
    if not isinstance(raw_path, dict):
        raise ValueError("Config section 'path' must be a mapping")
    copy_d = dict(raw_path)
    if "ranges" in copy_d:
        copy_d["ranges"] = tuple(int(x) for x in copy_d["ranges"])
    return _construct_strict(PathConfig, copy_d, "path")


def load_config(path_or_dict: str | Path | dict[str, Any]) -> NatSpaceConfig:
    """Load and validate a `NatSpaceConfig` from YAML path or dict, failing loudly on unknown keys."""
    if isinstance(path_or_dict, dict):
        raw = dict(path_or_dict)
    else:
        content = Path(path_or_dict).read_text(encoding="utf-8")
        loaded = yaml.safe_load(content)
        raw = {} if loaded is None else loaded
    if not isinstance(raw, dict):
        raise ValueError("Top-level config must be a YAML mapping")

    top_allowed = {f.name for f in fields(NatSpaceConfig)}
    unknown_top = sorted(set(raw) - top_allowed)
    if unknown_top:
        raise ValueError(f"Unknown top-level config key(s): {unknown_top}")

    cfg = NatSpaceConfig(
        profile=raw.get("profile", "natgrey"),
        security=_construct_strict(SecurityConfig, raw.get("security"), "security"),
        runtime=_construct_strict(RuntimeConfig, raw.get("runtime"), "runtime"),
        daemon=_construct_strict(DaemonConfig, raw.get("daemon"), "daemon"),
        scope=_construct_strict(ScopeConfig, raw.get("scope"), "scope"),
        prism=_parse_prism(raw.get("prism")),
        path=_parse_path(raw.get("path")),
        gate=_construct_strict(GateConfig, raw.get("gate"), "gate"),
    )
    cfg.validate()
    return cfg
