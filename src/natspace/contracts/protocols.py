# SPDX-License-Identifier: Apache-2.0
"""Drop-in backend adapter Protocols isolating ML runtimes from core telemetry math."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class PlantBackendAdapter(Protocol):
    """White-box target-plant adapter interface (`NatScope`)."""

    @property
    def model_id(self) -> str: ...

    @property
    def n_layers(self) -> int: ...

    @property
    def norm_topology(self) -> str: ...

    def close(self) -> None: ...


@runtime_checkable
class ConeRuntimeAdapter(Protocol):
    """Black-box reference-cone runtime adapter interface (`NatPrism`)."""

    @property
    def base_model_id(self) -> str: ...

    def score_cones(
        self,
        question: str,
        answer_span: str,
        adapter_ids: Sequence[str],
    ) -> tuple[np.ndarray, list[tuple[int, int]]]: ...

    def close(self) -> None: ...
