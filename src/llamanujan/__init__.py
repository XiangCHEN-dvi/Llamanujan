"""Llamanujan: a general formal--informal--numerical discovery workflow."""

from .conjecture_patterns import (
    ConjecturePattern,
    STANDARD_CONJECTURE_PATTERNS,
    conjecture_pattern_capabilities,
    conjecture_pattern_names,
)
from .experiment_recording import ExperimentRecorder
from .formal import LeanProject, LeanResult, LeanVerifier, MathlibDatabase
from .lean_discovery import (
    ApproximationResidualTransformation,
    ExperimentRequest,
    LeanApproximation,
    LeanBinder,
    LeanCandidateAssessment,
    LeanConjecture,
    LeanCorrelation,
    LeanDiscoveryEngine,
    LeanEquation,
    LeanProposition,
    LeanTransformationPlan,
    ReciprocalApproximationTransformation,
    RelativeErrorTransformation,
)
from .lean_experiments import LeanNumericalEvaluator, NumericalEvidence
from .lean_llm import (
    LeanLLMContext,
    LeanLLMProvider,
    LeanRoundDirective,
    OpenAICompatibleLeanLLM,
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
    GenericRealApproximationHandler,
    StructuredExperimentEvaluator,
    StructuredExperimentHandler,
)
from .structural_discovery import (
    SequenceStructureOperator,
    SeriesStructureOperator,
)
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
