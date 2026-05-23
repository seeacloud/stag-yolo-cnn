from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True)
class PipelineParam:
    name: str
    value: float
    minimum: float
    maximum: float
    step: float
    unit: str = ""


@dataclass
class PipelineOutput:
    image_name: str
    metrics: dict[str, Any] = field(default_factory=dict)
    overlays: list[Mapping[str, Any]] = field(default_factory=list)
    failure_reason: str | None = None


class PipelineNode:
    """Base contract for observable pipeline stages."""

    name: str = "PipelineNode"

    def params(self) -> list[PipelineParam]:
        return []

    def process(self, frame: Any, context: dict[str, Any]) -> PipelineOutput:
        raise NotImplementedError

