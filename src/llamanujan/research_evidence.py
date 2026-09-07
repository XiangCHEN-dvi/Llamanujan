from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from .lean_discovery import LeanConjecture

if TYPE_CHECKING:
    from .lean_discovery import LeanTransformationPlan


@dataclass(frozen=True)
class ResearchEvidence:
    """Structured domain evidence collected locally before the round-level LLM call."""

    id: str
    kind: str
    summary: str
    source: str
    generation: int
    payload: Mapping[str, object] = field(default_factory=dict)
    status: str = "observed"

    def __post_init__(self) -> None:
        if not self.id.strip() or not self.kind.strip() or not self.summary.strip():
            raise ValueError("research evidence id, kind, and summary must not be empty")
        if not self.source.strip() or self.generation < 0:
            raise ValueError("research evidence source and generation are invalid")

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "kind": self.kind,
            "summary": self.summary,
            "source": self.source,
            "generation": self.generation,
            "status": self.status,
            "payload": dict(self.payload),
        }


class ResearchExplorer(Protocol):
    """A domain plug-in that performs local, non-LLM frontier exploration."""

    name: str

    def explore(
        self,
        generation: int,
        candidates: Sequence[LeanConjecture],
    ) -> Sequence[ResearchEvidence]:
        ...


class ResearchOperator(Protocol):
    """A generic local operator selected by an LLM transformation plan."""

    name: str
    capability: str

    def supports(self, plan: LeanTransformationPlan) -> bool:
        ...

    def execute(
        self, plan: LeanTransformationPlan, generation: int
    ) -> Sequence[ResearchEvidence]:
        ...
