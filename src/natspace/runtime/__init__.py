# SPDX-License-Identifier: Apache-2.0
"""Resident model lifecycle pool (`ModelPool`) honoring `runtime:` preload with CLI/daemon fallback."""
from __future__ import annotations

from collections.abc import Callable
from threading import RLock

from natspace.contracts.config import RuntimeConfig
from natspace.contracts.protocols import ConeRuntimeAdapter, PlantBackendAdapter


class ModelPool:
    """Thread-safe resident model pool avoiding repeated cold reloads of large plants."""

    def __init__(
        self,
        config: RuntimeConfig,
        *,
        plant_loader: Callable[[str], PlantBackendAdapter] | None = None,
        prism_loader: Callable[[str], ConeRuntimeAdapter] | None = None,
        startup_plant: str | None = None,
        startup_prism_base: str | None = None,
    ) -> None:
        self._config = config
        self._plant_loader = plant_loader
        self._prism_loader = prism_loader
        self._default_plant = config.resolve_plant(startup_plant)
        self._default_prism = config.resolve_prism_base(startup_prism_base)
        self._lock = RLock()
        self._plants: dict[str, PlantBackendAdapter] = {}
        self._prisms: dict[str, ConeRuntimeAdapter] = {}

    @property
    def default_plant_id(self) -> str | None:
        return self._default_plant

    @property
    def default_prism_base_id(self) -> str | None:
        return self._default_prism

    def preload(self) -> None:
        """Warm configured or startup-specified models when residency is sticky."""
        if self._config.residency != "sticky":
            return
        if self._default_plant is not None and self._plant_loader is not None:
            self.get_plant(self._default_plant)
        if self._default_prism is not None and self._prism_loader is not None:
            self.get_prism(self._default_prism)

    def get_plant(self, model_id: str | None = None) -> PlantBackendAdapter:
        target = model_id or self._default_plant
        if not target:
            raise ValueError("No plant model configured in runtime.preload_plant or startup arguments")
        if self._plant_loader is None:
            raise RuntimeError("No plant_loader adapter registered on ModelPool")
        with self._lock:
            if target not in self._plants:
                self._plants[target] = self._plant_loader(target)
            return self._plants[target]

    def get_prism(self, base_id: str | None = None) -> ConeRuntimeAdapter:
        target = base_id or self._default_prism
        if not target:
            raise ValueError("No prism base model configured in runtime.preload_prism_base or startup arguments")
        if self._prism_loader is None:
            raise RuntimeError("No prism_loader adapter registered on ModelPool")
        with self._lock:
            if target not in self._prisms:
                self._prisms[target] = self._prism_loader(target)
            return self._prisms[target]

    def close_all(self) -> None:
        """Deterministically close and release all resident backend adapters."""
        with self._lock:
            for plant in self._plants.values():
                plant.close()
            self._plants.clear()
            for prism in self._prisms.values():
                prism.close()
            self._prisms.clear()
