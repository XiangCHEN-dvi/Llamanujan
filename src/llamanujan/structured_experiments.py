from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from .discovery import Conjecture, ExperimentRequest
from .experiments import NumericalEvidence, SympyEvaluator


class StructuredExperimentHandler(Protocol):
    """Optional experiment capability supplied by a mathematical tool plugin."""

    kinds: tuple[str, ...]

    def evaluate(
        self, conjecture: Conjecture, request: ExperimentRequest
    ) -> NumericalEvidence:
        ...

    def validate_claim(
        self, conjecture: Conjecture, request: ExperimentRequest
    ) -> str | None:
        ...


class StructuredExperimentEvaluator:
    """Dispatch plugin-specific experiments and use SymPy for standard claims."""

    name = "structured-experiment-router"

    def __init__(self, handlers: Sequence[StructuredExperimentHandler] = ()) -> None:
        self.evaluator = SympyEvaluator()
        self._handlers = {kind: handler for handler in handlers for kind in handler.kinds}

    @property
    def capabilities(self) -> tuple[str, ...]:
        return (*self.evaluator.capabilities, *sorted(self._handlers))

    def evaluate(self, conjecture: Conjecture) -> NumericalEvidence:
        request = conjecture.experiment
        if request is None or request.kind not in self._handlers:
            return self.evaluator.evaluate(conjecture)
        handler = self._handlers[request.kind]
        mismatch = handler.validate_claim(conjecture, request)
        if mismatch:
            return NumericalEvidence(conjecture.identifier, "error", 0,
                                     diagnostic=mismatch, evaluator=request.kind)
        return handler.evaluate(conjecture, request)
