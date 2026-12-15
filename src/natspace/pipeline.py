# SPDX-License-Identifier: Apache-2.0
"""Declarative NatSpace pipeline wiring (`NatWhite`, `NatBlack`, `NatGrey`) atop `ModelPool`."""
from __future__ import annotations

from dataclasses import dataclass

from natspace.contracts.config import NatSpaceConfig
from natspace.runtime import ModelPool


@dataclass(frozen=True)
class ActivePipeline:
    """Resolved execution profile bound to a resident `ModelPool`."""

    config: NatSpaceConfig
    pool: ModelPool

    @property
    def uses_scope(self) -> bool:
        return self.config.profile in ("natwhite", "natgrey") and self.config.scope.enabled

    @property
    def uses_prism(self) -> bool:
        return self.config.profile in ("natblack", "natgrey") and self.config.prism.enabled

    def enforce_input_security(self, question: str, response: str) -> None:
        max_c = self.config.security.max_input_chars
        if len(question) + len(response) > max_c:
            raise ValueError(f"Input payload exceeds security.max_input_chars ({max_c})")
