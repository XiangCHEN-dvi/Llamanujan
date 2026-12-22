from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .discovery import (
    AlgebraicTransformation,
    ApproximationResidualTransformation,
    ExperimentRequest,
    Approximation,
    Conjecture,
    DiscoveryEngine,
    ReciprocalApproximationTransformation,
    RelativeErrorTransformation,
)
from .structured_experiments import (
    StructuredExperimentEvaluator,
)
from .tool_plugins import default_tool_library

if TYPE_CHECKING:
    from .experiment_recording import ExperimentRecorder
    from .director import LLMProvider


def ramanujan_constant_seed(*, precision: int = 100) -> Conjecture:
    """Return the sole problem-specific input to the generic discovery workflow."""

    return Conjecture(
        statement=Approximation(
            name="ramanujan_constant_initial",
            lhs="exp(pi * sqrt(163))",
            rhs="640320**3 + 744",
            tolerance="1 / 10**12",
        ),
        transformation="seed",
        experiment=ExperimentRequest(
            "real_approximation",
            (
                ("precision", str(precision)),
            ),
            "Recompute the residual at independent high precision.",
        ),
    )


def ramanujan_constant_seeds(*, precision: int = 100) -> tuple[Conjecture, ...]:
    """Compatibility wrapper; the experiment now has exactly one initial conjecture."""

    return (ramanujan_constant_seed(precision=precision),)


def build_ramanujan_constant_engine(
    notebook_path: str | Path,
    *,
    llm: LLMProvider | None,
    experiment_recorder: ExperimentRecorder | None = None,
) -> DiscoveryEngine:
    """Attach one chosen seed to the domain-independent discovery architecture.

    No mathematical destination, generation schedule, frontier evidence, or fixed
    theorem is configured here. Subsequent directions must be proposed from
    the current population and evidence by the round optimizer, then checked locally.
    """

    tools = default_tool_library()
    return DiscoveryEngine(
        notebook_path,
        llm=llm,
        experiment_recorder=experiment_recorder,
        # Keep a genuinely exploratory portfolio. Safe local derivations remain
        # evidence; the director proposes independent falsifiable hypotheses.
        llm_max_candidates=6,
        llm_min_next_candidates=3,
        llm_interestingness_threshold=0.55,
        llm_max_selected=4,
        numerical_evaluators=(
            StructuredExperimentEvaluator(
                tools.experiment_handlers,
            ),
        ),
        transformations=(
            ApproximationResidualTransformation(),
            RelativeErrorTransformation(),
            ReciprocalApproximationTransformation(),
            AlgebraicTransformation("expand"),
            AlgebraicTransformation("factor"),
            AlgebraicTransformation("cancel"),
        ),
        symbolic_manipulation_depth=3,
        symbolic_manipulation_limit=256,
        local_search_numerical_budget=1024,
        local_search_frontier_limit=64,
        local_search_symbolic_limit=32,
        local_search_operator_variant_limit=64,
        research_operators=tools.research_operators,
        conjecture_patterns=tools.conjecture_patterns,
    )
