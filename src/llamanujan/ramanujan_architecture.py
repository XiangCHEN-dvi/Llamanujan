from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .formal import LeanProject, LeanVerifier, MathlibDatabase
from .lean_experiments import LeanNumericalEvaluator
from .lean_discovery import (
    ApproximationResidualTransformation,
    ExperimentRequest,
    LeanApproximation,
    LeanConjecture,
    LeanDiscoveryEngine,
    ReciprocalApproximationTransformation,
    RelativeErrorTransformation,
)
from .structured_experiments import (
    StructuredExperimentEvaluator,
)
from .tool_plugins import default_tool_library

if TYPE_CHECKING:
    from .experiment_recording import ExperimentRecorder
    from .lean_llm import LeanLLMProvider


def ramanujan_constant_seed(*, precision: int = 100) -> LeanConjecture:
    """Return the sole problem-specific input to the generic discovery workflow."""

    return LeanConjecture(
        statement=LeanApproximation(
            name="ramanujan_constant_initial",
            lhs="Real.exp (Real.pi * Real.sqrt (163 : ℝ))",
            rhs="(640320 : ℝ) ^ 3 + (744 : ℝ)",
            tolerance="(1 : ℝ) / 10 ^ 12",
            # Preload both the complete library environment used by generated
            # candidates and the proof-carrying local transformation lemmas.
            imports=("Mathlib", "LlamanujanFormal"),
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


def ramanujan_constant_seeds(*, precision: int = 100) -> tuple[LeanConjecture, ...]:
    """Compatibility wrapper; the experiment now has exactly one initial conjecture."""

    return (ramanujan_constant_seed(precision=precision),)


def build_ramanujan_constant_engine(
    notebook_path: str | Path,
    *,
    llm: LeanLLMProvider | None,
    experiment_recorder: ExperimentRecorder | None = None,
) -> LeanDiscoveryEngine:
    """Attach one chosen seed to the domain-independent discovery architecture.

    No mathematical destination, generation schedule, frontier evidence, or fixed
    database theorem is configured here. Subsequent directions must be proposed from
    the current population and evidence by the round optimizer, then checked locally.
    """

    # A persistent server that opens the complete Mathlib environment can exceed
    # five minutes on a genuinely cold machine. Keep the timeout above that one-off
    # cost; later candidates reuse the same process and remain on the hot path.
    lean_project = LeanProject(timeout=600.0)
    tools = default_tool_library()
    return LeanDiscoveryEngine(
        notebook_path,
        verifier=LeanVerifier(lean_project),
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
                lean_evaluator=LeanNumericalEvaluator(lean_project),
            ),
        ),
        transformations=(
            ApproximationResidualTransformation(),
            RelativeErrorTransformation(),
            ReciprocalApproximationTransformation(),
        ),
        symbolic_manipulation_depth=3,
        symbolic_manipulation_limit=256,
        local_search_numerical_budget=1024,
        local_search_frontier_limit=64,
        local_search_lean_limit=32,
        local_search_operator_variant_limit=64,
        research_operators=tools.research_operators,
        conjecture_patterns=tools.conjecture_patterns,
        knowledge_database=MathlibDatabase(lean_project, imports=("Mathlib",)),
    )
