"""Llamanujan: a general symbolic--neural--numerical discovery workflow."""

from .conjecture_patterns import (
    ConjecturePattern,
    STANDARD_CONJECTURE_PATTERNS,
    conjecture_pattern_capabilities,
    conjecture_pattern_names,
)
from .experiment_recording import ExperimentRecorder
from .discovery import (
    AlgebraicTransformation,
    SymmetryTransformation,
    ToleranceStrengtheningTransformation,
    ApproximationResidualTransformation,
    ExperimentRequest,
    Approximation,
    Binder,
    CandidateAssessment,
    Conjecture,
    Correlation,
    DiscoveryEngine,
    Equation,
    Proposition,
    TransformationPlan,
    ReciprocalApproximationTransformation,
    RelativeErrorTransformation,
)
from .experiments import SympyEvaluator, NumericalEvidence
from .director import (
    LLMContext,
    LLMProvider,
    RoundDirective,
    OpenAICompatibleLLM,
)
from .llm import (
    LLMCompletion,
    LLMTruncatedResponseError,
    LLMUsage,
    OpenAICompatibleClient,
    OpenAICompatibleConfig,
)
from .local_search import (
    LocalResearchProgram,
    LocalSearchBudget,
    LocalSearchCampaign,
    LocalSearchResult,
)
from .ramanujan_architecture import (
    build_ramanujan_constant_engine,
    ramanujan_constant_seed,
    ramanujan_constant_seeds,
)
from .research_evidence import ResearchEvidence, ResearchExplorer, ResearchOperator
from .structured_experiments import (
    StructuredExperimentEvaluator,
    StructuredExperimentHandler,
)
from .structural_discovery import (
    SequenceStructureOperator,
    SeriesStructureOperator,
)
from .symbolic import compile_statement
from .template_search import TemplateSearchOperator
from .tool_plugins import (
    MathematicalToolLibrary,
    MathematicalToolPlugin,
    PartitionCongruenceOperator,
    QuadraticSurdContinuedFractionOperator,
    default_tool_library,
    partition_numbers,
    sqrt_continued_fraction,
)

__all__ = [name for name in globals() if not name.startswith("_")]
__version__ = "0.3.0"
