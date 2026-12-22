from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias

import sympy as sp

from .symbolic import (
    Approximation, Binder, Equation, Proposition, Statement, compile_statement, sample_value,
)

if TYPE_CHECKING:
    from .experiment_recording import ExperimentRecorder
    from .knowledge import KnowledgeIndex
    from .experiments import NumericalEvaluator, NumericalEvidence
    from .director import LLMProvider
    from .local_search import LocalSearchBudget
    from .research_evidence import ResearchEvidence, ResearchExplorer, ResearchOperator


LOGGER = logging.getLogger(__name__)


ConjectureStatus: TypeAlias = Literal[
    "proposed", "validated", "invalid"
]
EvolutionStrategy: TypeAlias = Literal[
    "transformation", "generalization", "specialization", "numerical_test"
]
KnowledgeStatus: TypeAlias = Literal["unknown", "known"]
MathematicalForm: TypeAlias = Literal[
    "scalar",
    "sequence",
    "series",
    "recurrence",
    "generating_function",
    "differential_equation",
]


@dataclass(frozen=True)
class ExperimentRequest:
    """A locally executable experiment attached to a generated conjecture."""

    kind: str
    parameters: tuple[tuple[str, str], ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        if not self.kind.strip():
            raise ValueError("experiment kind must not be empty")
        if any(not key.strip() for key, _ in self.parameters):
            raise ValueError("experiment parameter names must not be empty")

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "parameters": dict(self.parameters),
            "description": self.description,
        }


@dataclass(frozen=True)
class Conjecture:
    """A conjecture plus search provenance; its statement remains SymPy-native."""

    statement: Statement
    generation: int = 0
    parent_ids: tuple[str, ...] = ()
    transformation: str = "seed"
    symbolic_rule: str | None = None
    evolution_strategy: EvolutionStrategy | None = None
    evolution_operation: str | None = None
    experiment: ExperimentRequest | None = None
    status: ConjectureStatus = "proposed"
    diagnostic: str = ""
    source_kind: str = "seed"
    knowledge_status: KnowledgeStatus = "unknown"
    mathematical_form: MathematicalForm = "scalar"
    conjecture_pattern: str | None = None
    novelty_mechanism: str | None = None
    falsification_condition: str | None = None

    def __post_init__(self) -> None:
        if self.generation < 0:
            raise ValueError("generation must be non-negative")
        if self.evolution_operation is not None and not self.evolution_operation.strip():
            raise ValueError("evolution operation must not be empty")
        if not self.source_kind.strip():
            raise ValueError("source kind must not be empty")
        if self.mathematical_form not in {
            "scalar",
            "sequence",
            "series",
            "recurrence",
            "generating_function",
            "differential_equation",
        }:
            raise ValueError("unsupported mathematical form")
        for field_name, value in (
            ("conjecture pattern", self.conjecture_pattern),
            ("novelty mechanism", self.novelty_mechanism),
            ("falsification condition", self.falsification_condition),
        ):
            if value is not None and not value.strip():
                raise ValueError(f"{field_name} must not be empty")

    @property
    def identifier(self) -> str:
        payload = json.dumps(
            _semantic_statement_payload(self.statement),
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
        return "sympy-" + hashlib.sha256(payload).hexdigest()[:20]

    def validate(self) -> Conjecture:
        try:
            compile_statement(self.statement)
        except (ArithmeticError, SyntaxError, ValueError, TypeError, RecursionError, NotImplementedError) as error:
            return replace(self, status="invalid", diagnostic=str(error))
        return replace(self, status="validated", diagnostic="")

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.identifier,
            "language": "sympy",
            "statement": self.statement.to_dict(),
            "generation": self.generation,
            "parent_ids": list(self.parent_ids),
            "transformation": self.transformation,
            "symbolic_rule": self.symbolic_rule,
            "evolution_strategy": self.evolution_strategy,
            "evolution_operation": self.evolution_operation,
            "experiment": self.experiment.to_dict() if self.experiment else None,
            "status": self.status,
            "diagnostic": self.diagnostic,
            "source_kind": self.source_kind,
            "knowledge_status": self.knowledge_status,
            "mathematical_form": self.mathematical_form,
            "conjecture_pattern": self.conjecture_pattern,
            "novelty_mechanism": self.novelty_mechanism,
            "falsification_condition": self.falsification_condition,
        }

@dataclass(frozen=True)
class Correlation:
    """An LLM-proposed semantic relationship between two existing candidates."""

    related_id: str
    relationship: str

    def __post_init__(self) -> None:
        if not self.related_id.strip():
            raise ValueError("related conjecture ID must not be empty")
        if not self.relationship.strip():
            raise ValueError("correlation relationship must not be empty")

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class CandidateAssessment:
    """Non-authoritative LLM correlation and interestingness assessment."""

    conjecture_id: str
    interestingness_score: float
    selected: bool
    rationale: str
    correlations: tuple[Correlation, ...] = ()
    evaluator: str = "llm"
    correctness_score: float = 0.0
    novelty_score: float = 0.0
    simplicity_score: float = 0.0
    value_score: float = 0.0

    def __post_init__(self) -> None:
        if not self.conjecture_id.strip():
            raise ValueError("assessed conjecture ID must not be empty")
        if not 0.0 <= self.interestingness_score <= 1.0:
            raise ValueError("interestingness score must be between 0 and 1")
        for name, score in self.quality_scores.items():
            if not 0.0 <= score <= 1.0:
                raise ValueError(f"{name} score must be between 0 and 1")
        if not self.rationale.strip():
            raise ValueError("assessment rationale must not be empty")
        if self.evaluator != "llm":
            raise ValueError("candidate assessment evaluator must be 'llm'")

    def to_dict(self) -> dict[str, object]:
        return {
            "conjecture_id": self.conjecture_id,
            "interestingness_score": self.interestingness_score,
            "selected": self.selected,
            "rationale": self.rationale,
            "correlations": [item.to_dict() for item in self.correlations],
            "evaluator": self.evaluator,
            "quality_scores": self.quality_scores,
        }

    @property
    def quality_scores(self) -> dict[str, float]:
        return {
            "correctness": self.correctness_score,
            "novelty": self.novelty_score,
            "simplicity": self.simplicity_score,
            "value": self.value_score,
        }

    def meets_notebook_threshold(self, threshold: float) -> bool:
        return all(score >= threshold for score in self.quality_scores.values())


@dataclass(frozen=True)
class TransformationPlan:
    """An LLM-selected, structured direction before candidate source is generated."""

    conjecture_id: str
    operation: str
    priority: float
    rationale: str
    required_experiment: str
    parameters: tuple[tuple[str, str], ...] = ()
    strategy: str = "generalization"
    research_state: str = "open_frontier"

    def __post_init__(self) -> None:
        if not self.conjecture_id.strip() or not self.operation.strip():
            raise ValueError("transformation plan IDs and operation must not be empty")
        if not 0.0 <= self.priority <= 1.0:
            raise ValueError("transformation plan priority must be between 0 and 1")
        if not self.rationale.strip() or not self.required_experiment.strip():
            raise ValueError("transformation rationale and experiment must not be empty")
        if self.strategy not in {
            "transformation",
            "generalization",
            "specialization",
            "numerical_test",
        }:
            raise ValueError("unsupported research strategy")
        if self.research_state not in {
            "known_scope_saturated",
            "complexity_without_compression",
            "untested_claim",
            "open_frontier",
        }:
            raise ValueError("unsupported research state")

    def to_dict(self) -> dict[str, object]:
        return {
            "conjecture_id": self.conjecture_id,
            "operation": self.operation,
            "priority": self.priority,
            "rationale": self.rationale,
            "required_experiment": self.required_experiment,
            "parameters": dict(self.parameters),
            "strategy": self.strategy,
            "research_state": self.research_state,
        }


class Transformation(Protocol):
    name: str

    def apply(self, conjecture: Conjecture) -> Sequence[Conjecture]:
        ...


def _variation(parent: Conjecture, name: str, lhs: sp.Expr | str, rhs: sp.Expr | str,
               *, tolerance: sp.Expr | None = None, guards: tuple[sp.Basic, ...] = ()) -> Conjecture:
    statement = parent.statement
    compiled = compile_statement(statement)
    conditions = tuple(str(g) for g in (*compiled.guards, *guards) if g != sp.true)
    updated = replace(
        statement, name=f"{statement.name}_{name.replace('-', '_')}",
        lhs=str(lhs), rhs=str(rhs),
        assumptions=tuple(dict.fromkeys((*statement.assumptions, *conditions))),
        **({"tolerance": str(tolerance)} if tolerance is not None else {}),
    )
    return Conjecture(
        updated, generation=parent.generation + 1, parent_ids=(parent.identifier,),
        transformation=name, symbolic_rule=name, source_kind="local-manipulation",
        experiment=parent.experiment, evolution_strategy="transformation",
        evolution_operation=name, mathematical_form=parent.mathematical_form,
    )


class CanonicalEquationOrientation:
    name = "canonical-equation-orientation"

    def apply(self, conjecture: Conjecture) -> Sequence[Conjecture]:
        statement = conjecture.statement
        if not isinstance(statement, (Equation, Approximation)):
            return ()
        if (len(statement.lhs), statement.lhs) <= (len(statement.rhs), statement.rhs):
            return ()
        return (_variation(conjecture, self.name, statement.rhs, statement.lhs),)


def _map_equation(parent: Conjecture, name: str, template: str) -> Sequence[Conjecture]:
    statement = parent.statement
    if not isinstance(statement, Equation):
        return ()
    # Compile both mapped sides through the same parser to retain new domain guards.
    mapped = replace(statement, lhs=template.replace("{}", f"({statement.lhs})"),
                     rhs=template.replace("{}", f"({statement.rhs})"))
    compiled = compile_statement(mapped)
    return (_variation(parent, name, *compiled.expressions, guards=compiled.guards),)


@dataclass(frozen=True)
class AddBothSidesTransformation:
    term: str
    name = "add-both-sides"

    def apply(self, conjecture: Conjecture) -> Sequence[Conjecture]:
        return _map_equation(conjecture, self.name, "{} + (" + self.term + ")")


@dataclass(frozen=True)
class MultiplyBothSidesTransformation:
    term: str
    name = "multiply-both-sides"

    def apply(self, conjecture: Conjecture) -> Sequence[Conjecture]:
        return _map_equation(conjecture, self.name, "{} * (" + self.term + ")")


@dataclass(frozen=True)
class PowerTransformation:
    exponent: int
    name = "power-both-sides"

    def apply(self, conjecture: Conjecture) -> Sequence[Conjecture]:
        if type(self.exponent) is not int or self.exponent < 0:
            raise ValueError("expected a natural exponent")
        return _map_equation(conjecture, self.name, "{} ** " + str(self.exponent))


@dataclass(frozen=True)
class CongruenceTransformation:
    function: str
    name = "equation-congruence"

    def apply(self, conjecture: Conjecture) -> Sequence[Conjecture]:
        if not self.function.isidentifier():
            raise ValueError("expected a function name")
        return _map_equation(conjecture, self.name, self.function + "({})")


@dataclass(frozen=True)
class SpecializationTransformation:
    value: str
    name = "specialize-first-binder"

    def apply(self, conjecture: Conjecture) -> Sequence[Conjecture]:
        statement = conjecture.statement
        if not isinstance(statement, Equation) or not statement.binders:
            return ()
        first = statement.binders[0]
        substitution = {first.symbol: sample_value(first, self.value)}
        compiled = compile_statement(statement)
        conditions = tuple(c.xreplace(substitution) for c in (*compiled.guards, *compiled.assumptions))
        if sp.false in conditions:
            return ()
        lhs, rhs = (expr.xreplace(substitution) for expr in compiled.expressions)
        child = _variation(conjecture, self.name, lhs, rhs)
        specialized = replace(child.statement, binders=statement.binders[1:],
                              assumptions=tuple(str(c) for c in conditions if c != sp.true))
        # Parent sample rows still contain the eliminated variable.
        return (replace(child, statement=specialized, experiment=ExperimentRequest("exact_finite")),)


class SymmetryTransformation:
    name = "symmetry"

    def apply(self, conjecture: Conjecture) -> Sequence[Conjecture]:
        statement = conjecture.statement
        if not isinstance(statement, Equation) or statement.lhs == statement.rhs:
            return ()
        # Keep the original spelling even when SymPy canonicalizes both sides.
        return (_variation(conjecture, self.name, statement.rhs, statement.lhs),)


@dataclass(frozen=True)
class ToleranceStrengtheningTransformation:
    factor: int = 10
    name = "strengthen-tolerance"

    def apply(self, conjecture: Conjecture) -> Sequence[Conjecture]:
        if not isinstance(conjecture.statement, Approximation):
            return ()
        if self.factor <= 1:
            raise ValueError("strengthening factor must exceed one")
        lhs, rhs, tol = compile_statement(conjecture.statement).expressions
        return (_variation(conjecture, self.name, lhs, rhs, tolerance=tol / self.factor),)


class ApproximationResidualTransformation:
    name = "approximation-residual"

    def apply(self, conjecture: Conjecture) -> Sequence[Conjecture]:
        if not isinstance(conjecture.statement, Approximation):
            return ()
        lhs, rhs, _ = compile_statement(conjecture.statement).expressions
        if rhs == 0:
            return ()
        return (_variation(conjecture, self.name, lhs - rhs, sp.S.Zero),)


class RelativeErrorTransformation:
    name = "relative-error-normalization"

    def apply(self, conjecture: Conjecture) -> Sequence[Conjecture]:
        if not isinstance(conjecture.statement, Approximation) or conjecture.symbolic_rule:
            return ()
        lhs, rhs, tol = compile_statement(conjecture.statement).expressions
        if rhs == 0:
            return ()
        return (_variation(conjecture, self.name, lhs / rhs, sp.S.One,
                           tolerance=tol / sp.Abs(rhs), guards=(sp.Ne(rhs, 0),)),)


class ReciprocalApproximationTransformation:
    name = "reciprocal-coordinate"

    def apply(self, conjecture: Conjecture) -> Sequence[Conjecture]:
        if not isinstance(conjecture.statement, Approximation) or conjecture.symbolic_rule:
            return ()
        lhs, rhs, tol = compile_statement(conjecture.statement).expressions
        if lhs == 0 or rhs == 0:
            return ()
        return (_variation(conjecture, self.name, 1 / lhs, 1 / rhs,
                           tolerance=tol / sp.Abs(lhs * rhs),
                           guards=(sp.Ne(lhs, 0), sp.Ne(rhs, 0))),)


@dataclass(frozen=True)
class AlgebraicTransformation:
    name: Literal["expand", "factor", "cancel"]

    def apply(self, conjecture: Conjecture) -> Sequence[Conjecture]:
        if not isinstance(conjecture.statement, (Equation, Approximation)):
            return ()
        lhs, rhs, *_ = compile_statement(conjecture.statement).expressions
        if not (lhs.free_symbols or rhs.free_symbols):
            return ()
        operation = {"expand": sp.expand, "factor": sp.factor, "cancel": sp.cancel}[self.name]
        a, b = operation(lhs), operation(rhs)
        if (a, b) == (lhs, rhs):
            return ()
        return (_variation(conjecture, self.name, a, b),)


class Notebook:
    """Persistent search metadata referring to SymPy-native statements."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._document = self._load()

    def _load(self) -> dict[str, object]:
        if not self.path.exists():
            return {
                "schema_version": 3,
                "language": "sympy",
                "conjectures": [],
                "assessments": [],
                "numerical_evidence": [],
                "research_evidence": [],
            }
        with self.path.open(encoding="utf-8") as handle:
            document = json.load(handle)
        if document.get("schema_version") != 3 or document.get("language") != "sympy":
            raise ValueError(f"unsupported SymPy notebook: {self.path}")
        if not isinstance(document.get("conjectures"), list):
            raise ValueError(f"invalid SymPy notebook: {self.path}")
        document.setdefault("assessments", [])
        if not isinstance(document.get("assessments"), list):
            raise ValueError(f"invalid SymPy notebook assessments: {self.path}")
        document.setdefault("numerical_evidence", [])
        if not isinstance(document.get("numerical_evidence"), list):
            raise ValueError(f"invalid SymPy notebook numerical evidence: {self.path}")
        document.setdefault("research_evidence", [])
        if not isinstance(document.get("research_evidence"), list):
            raise ValueError(f"invalid SymPy notebook research evidence: {self.path}")
        return document

    @property
    def identifiers(self) -> set[str]:
        entries = self._document["conjectures"]
        assert isinstance(entries, list)
        return {entry["id"] for entry in entries if isinstance(entry, dict)}

    def add(self, conjecture: Conjecture) -> bool:
        if conjecture.identifier in self.identifiers:
            return False
        entries = self._document["conjectures"]
        assert isinstance(entries, list)
        entries.append(conjecture.to_dict())
        return True

    def add_assessment(self, assessment: CandidateAssessment) -> bool:
        """Insert or replace the latest assessment for a conjecture."""

        entries = self._document["assessments"]
        assert isinstance(entries, list)
        for index, entry in enumerate(entries):
            if isinstance(entry, dict) and entry.get("conjecture_id") == assessment.conjecture_id:
                changed = entry != assessment.to_dict()
                entries[index] = assessment.to_dict()
                return changed
        entries.append(assessment.to_dict())
        return True

    def add_evidence(self, evidence: NumericalEvidence) -> bool:
        """Insert or replace evidence from the same evaluator for a conjecture."""

        entries = self._document["numerical_evidence"]
        assert isinstance(entries, list)
        serialized = evidence.to_dict()
        for index, entry in enumerate(entries):
            if (
                isinstance(entry, dict)
                and entry.get("conjecture_id") == evidence.conjecture_id
                and entry.get("evaluator") == evidence.evaluator
            ):
                changed = entry != serialized
                entries[index] = serialized
                return changed
        entries.append(serialized)
        return True

    def add_research_evidence(self, evidence: ResearchEvidence) -> bool:
        """Insert or replace a locally reproduced research observation."""

        entries = self._document["research_evidence"]
        assert isinstance(entries, list)
        serialized = evidence.to_dict()
        for index, entry in enumerate(entries):
            if isinstance(entry, dict) and entry.get("id") == evidence.id:
                changed = entry != serialized
                entries[index] = serialized
                return changed
        entries.append(serialized)
        return True

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(self._document, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        temporary.replace(self.path)


@dataclass(frozen=True)
class DiscoveryReport:
    generations: int
    validated: tuple[Conjecture, ...]
    invalid: tuple[Conjecture, ...]
    archived: int
    llm_errors: tuple[str, ...] = ()
    llm_warnings: tuple[str, ...] = ()
    assessments: tuple[CandidateAssessment, ...] = ()
    selected: tuple[Conjecture, ...] = ()
    numerical_evidence: tuple[NumericalEvidence, ...] = ()
    knowledge_hits: tuple[str, ...] = ()
    transformation_plans: tuple[TransformationPlan, ...] = ()
    experiment_pending: tuple[Conjecture, ...] = ()
    research_evidence: tuple[ResearchEvidence, ...] = ()
    symbolic_manipulations: tuple[Conjecture, ...] = ()
    notebook_written: tuple[Conjecture, ...] = ()


class DiscoveryEngine:
    """Domain-independent evolutionary loop over SymPy-native statements."""

    def __init__(
        self,
        notebook_path: str | Path = "notebooks/sympy_conjectures.json",
        *,
        transformations: Iterable[Transformation] = (),
        symbolic_manipulation_depth: int = 1,
        symbolic_manipulation_limit: int = 32,
        local_search_numerical_budget: int = 512,
        local_search_frontier_limit: int = 32,
        local_search_symbolic_limit: int = 16,
        local_search_operator_variant_limit: int = 32,
        llm: LLMProvider | None = None,
        llm_goal: str = "Discover non-trivial, general mathematical formulas or equalities.",
        llm_max_candidates: int = 4,
        llm_min_next_candidates: int = 0,
        llm_selection: bool = True,
        llm_interestingness_threshold: float = 0.6,
        llm_notebook_quality_threshold: float = 0.8,
        llm_max_selected: int | None = None,
        numerical_evaluators: Iterable[NumericalEvaluator] = (),
        knowledge_index: KnowledgeIndex | None = None,
        knowledge_context_limit: int = 8,
        require_numerical_support: bool | None = None,
        known_scope_saturated: bool = False,
        known_scope_generations: Iterable[int] | None = None,
        llm_domain_guidance: str = "",
        research_explorers: Iterable[ResearchExplorer] = (),
        research_operators: Iterable[ResearchOperator] = (),
        conjecture_patterns: Iterable[object] | None = None,
        experiment_recorder: ExperimentRecorder | None = None,
        max_experiment_retries: int = 1,
        population_elite_limit: int = 3,
        stagnation_generalization_after: int = 2,
    ) -> None:
        if llm_max_candidates < 1:
            raise ValueError("llm_max_candidates must be positive")
        if not 0 <= llm_min_next_candidates <= llm_max_candidates:
            raise ValueError(
                "llm_min_next_candidates must be between zero and llm_max_candidates"
            )
        if symbolic_manipulation_depth < 1:
            raise ValueError("symbolic_manipulation_depth must be positive")
        if symbolic_manipulation_limit < 1:
            raise ValueError("symbolic_manipulation_limit must be positive")
        if local_search_numerical_budget < 1:
            raise ValueError("local search numerical budget must be positive")
        if local_search_frontier_limit < 1:
            raise ValueError("local search frontier limit must be positive")
        if local_search_symbolic_limit < 1:
            raise ValueError("local search SymPy limit must be positive")
        if local_search_operator_variant_limit < 1:
            raise ValueError("local search operator variant limit must be positive")
        if not 0.0 <= llm_interestingness_threshold <= 1.0:
            raise ValueError("llm_interestingness_threshold must be between 0 and 1")
        if not 0.0 <= llm_notebook_quality_threshold <= 1.0:
            raise ValueError("llm_notebook_quality_threshold must be between 0 and 1")
        if llm_notebook_quality_threshold < llm_interestingness_threshold:
            raise ValueError(
                "notebook quality threshold must not be below the evolution threshold"
            )
        if llm_max_selected is not None and llm_max_selected < 1:
            raise ValueError("llm_max_selected must be positive when supplied")
        if knowledge_context_limit < 1:
            raise ValueError("knowledge_context_limit must be positive")
        if max_experiment_retries < 0:
            raise ValueError("max_experiment_retries must be non-negative")
        if population_elite_limit < 1:
            raise ValueError("population_elite_limit must be positive")
        if stagnation_generalization_after < 1:
            raise ValueError("stagnation_generalization_after must be positive")
        if llm is not None and not callable(getattr(llm, "optimize_round", None)):
            raise TypeError("llm provider must implement optimize_round()")
        self.notebook = Notebook(notebook_path)
        self.transformations = tuple(transformations)
        from .local_search import LocalSearchBudget

        self.local_search_budget: LocalSearchBudget = LocalSearchBudget(
            symbolic_depth=symbolic_manipulation_depth,
            symbolic_candidates=symbolic_manipulation_limit,
            numerical_evaluations=local_search_numerical_budget,
            frontier_size=local_search_frontier_limit,
            symbolic_validations=local_search_symbolic_limit,
            operator_variants=local_search_operator_variant_limit,
        )
        self.llm = llm
        self.llm_goal = llm_goal
        self.llm_max_candidates = llm_max_candidates
        self.llm_min_next_candidates = llm_min_next_candidates
        self.llm_selection = llm_selection
        self.llm_interestingness_threshold = llm_interestingness_threshold
        self.llm_notebook_quality_threshold = llm_notebook_quality_threshold
        self.llm_max_selected = llm_max_selected
        self.numerical_evaluators = tuple(numerical_evaluators)
        self.experiment_capabilities = tuple(
            dict.fromkeys(
                capability
                for evaluator in self.numerical_evaluators
                for capability in getattr(
                    evaluator,
                    "capabilities",
                    (getattr(evaluator, "name", type(evaluator).__name__),),
                )
            )
        )
        self.require_numerical_support = (
            bool(self.numerical_evaluators)
            if require_numerical_support is None
            else require_numerical_support
        )
        self.known_scope_saturated = known_scope_saturated
        self.known_scope_generations = (
            None
            if known_scope_generations is None
            else frozenset(known_scope_generations)
        )
        self.llm_domain_guidance = llm_domain_guidance
        self.research_explorers = tuple(research_explorers)
        self.research_operators = tuple(research_operators)
        self.research_operator_capabilities = tuple(
            operator.capability for operator in self.research_operators
        )
        if conjecture_patterns is None:
            from .conjecture_patterns import STANDARD_CONJECTURE_PATTERNS

            conjecture_patterns = STANDARD_CONJECTURE_PATTERNS
        self.conjecture_patterns = tuple(conjecture_patterns)
        self.conjecture_pattern_capabilities = tuple(
            pattern.capability for pattern in self.conjecture_patterns
        )
        self.conjecture_pattern_names = frozenset(
            pattern.name for pattern in self.conjecture_patterns
        )
        self.experiment_recorder = experiment_recorder
        self.knowledge_index = knowledge_index
        self.knowledge_context_limit = knowledge_context_limit
        self.max_experiment_retries = max_experiment_retries
        self.population_elite_limit = population_elite_limit
        self.stagnation_generalization_after = stagnation_generalization_after

    def discover(
        self,
        seeds: Iterable[Conjecture],
        *,
        generations: int = 1,
    ) -> DiscoveryReport:
        if generations < 1:
            raise ValueError("generations must be positive")

        supplied_seeds = tuple(seeds)
        # A run is a closed evolutionary trajectory. Notebook entries are archival
        # outputs and never re-enter its population implicitly.
        initial = _deduplicate(supplied_seeds)
        if self.experiment_recorder is not None:
            self.experiment_recorder.start(
                requested_generations=generations,
                seeds=[item.to_dict() for item in initial],
            )
        run_started = time.perf_counter()
        LOGGER.info(
            "discovery started: generations=%d seeds=%d llm=%s",
            generations,
            len(initial),
            "enabled" if self.llm is not None else "disabled",
        )
        attempted: set[str] = set()
        validated: list[Conjecture] = []
        invalid: list[Conjecture] = []
        llm_errors: list[str] = []
        llm_warnings: list[str] = []
        assessments: list[CandidateAssessment] = []
        selected: list[Conjecture] = []
        numerical_evidence: list[NumericalEvidence] = []
        knowledge_hit_ids: list[str] = []
        transformation_plans: list[TransformationPlan] = []
        experiment_pending: list[Conjecture] = []
        research_evidence: list[ResearchEvidence] = []
        symbolic_manipulations: list[Conjecture] = []
        notebook_written: list[Conjecture] = []
        archived = 0
        completed_generations = 0
        scheduled_research_plans: tuple[TransformationPlan, ...] = ()

        knowledge_context: tuple[str, ...] = ()
        if self.knowledge_index is not None:
            query = self.llm_goal + " " + " ".join(
                json.dumps(item.statement.to_dict(), ensure_ascii=False)
                for item in initial
            )
            hits = self.knowledge_index.search(
                query, limit=self.knowledge_context_limit
            )
            knowledge_hit_ids.extend(hit.record.id for hit in hits)
            knowledge_context = tuple(hit.record.context() for hit in hits)
        population = initial
        elite_population: list[Conjecture] = []
        experiment_failures: dict[str, Counter[str]] = {}
        latest_evidence: dict[tuple[str, str], NumericalEvidence] = {}
        scalar_stagnation = 0

        for generation in range(generations):
            current = [item for item in population if item.identifier not in attempted]
            if not current and not (self.llm is not None and elite_population):
                LOGGER.info(
                    "discovery stopped before round %d: population has no unattempted candidates",
                    generation + 1,
                )
                break
            generation_started = time.perf_counter()
            LOGGER.info(
                "round %d/%d started: population=%d candidates=%d",
                generation + 1,
                generations,
                len(population),
                len(current),
            )
            completed_generations += 1
            accepted_this_generation: list[Conjecture] = []
            invalid_this_generation: list[Conjecture] = []
            # A direction chosen by the previous round becomes this round's local
            # research program. It may expand into many symbolic/numerical trials,
            # but no model is called inside that campaign.
            plans_to_execute = scheduled_research_plans
            scheduled_research_plans = ()
            for candidate_index, conjecture in enumerate(current, start=1):
                attempted.add(conjecture.identifier)
                validation_started = time.perf_counter()
                LOGGER.info(
                    "round %d SymPy validation started: candidate=%d/%d id=%s name=%s",
                    generation + 1,
                    candidate_index,
                    len(current),
                    conjecture.identifier,
                    conjecture.statement.name,
                )
                checked = conjecture.validate()
                if self.experiment_recorder is not None:
                    self.experiment_recorder.append_event(
                        "sympy_validation",
                        {"candidate": checked.to_dict()},
                        generation=generation + 1,
                    )
                LOGGER.info(
                    "round %d SymPy validation completed: id=%s status=%s elapsed=%.2fs",
                    generation + 1,
                    conjecture.identifier,
                    checked.status,
                    time.perf_counter() - validation_started,
                )
                if checked.status == "validated":
                    validated.append(checked)
                    accepted_this_generation.append(checked)
                else:
                    invalid.append(checked)
                    invalid_this_generation.append(checked)

            evidence_this_generation: list[NumericalEvidence] = []
            if self.numerical_evaluators and accepted_this_generation:
                from .experiments import NumericalEvidence

                for conjecture in accepted_this_generation:
                    for evaluator in self.numerical_evaluators:
                        evaluator_name = getattr(
                            evaluator, "name", type(evaluator).__name__
                        )
                        experiment_started = time.perf_counter()
                        LOGGER.info(
                            "round %d numerical experiment started: id=%s evaluator=%s",
                            generation + 1,
                            conjecture.identifier,
                            evaluator_name,
                        )
                        try:
                            evidence = evaluator.evaluate(conjecture)
                        except Exception as error:
                            evidence = NumericalEvidence(
                                conjecture.identifier,
                                "error",
                                0,
                                diagnostic=str(error),
                                evaluator=evaluator_name,
                            )
                        evidence_this_generation.append(evidence)
                        if self.experiment_recorder is not None:
                            self.experiment_recorder.append_event(
                                "numerical_evidence",
                                evidence.to_dict(),
                                generation=generation + 1,
                            )
                        LOGGER.info(
                            "round %d numerical experiment completed: id=%s evaluator=%s status=%s samples=%d elapsed=%.2fs",
                            generation + 1,
                            conjecture.identifier,
                            evaluator_name,
                            evidence.status,
                            evidence.tested_samples,
                            time.perf_counter() - experiment_started,
                        )
                numerical_evidence.extend(evidence_this_generation)

            # Test local variants and keep a diverse subset for the round report.
            preliminary_falsified_ids = {
                item.conjecture_id
                for item in evidence_this_generation
                if item.status == "falsified"
            }
            from .local_search import LocalSearchCampaign

            manipulation_started = time.perf_counter()
            LOGGER.info(
                "round %d local search campaign started: inputs=%d plans=%d budget=%s",
                generation + 1,
                len(accepted_this_generation) - len(preliminary_falsified_ids),
                len(plans_to_execute),
                self.local_search_budget.to_dict(),
            )
            campaign_result = LocalSearchCampaign(
                self.transformations,
                self.numerical_evaluators,
                maximum_budget=self.local_search_budget,
            ).run(
                tuple(
                    item
                    for item in accepted_this_generation
                    if item.identifier not in preliminary_falsified_ids
                ),
                plans_to_execute,
                generation=generation,
                excluded_ids=attempted,
            )
            local_manipulations = list(campaign_result.generated)
            manipulation_frontier = list(campaign_result.frontier)
            attempted.update(item.identifier for item in local_manipulations)
            symbolic_manipulations.extend(local_manipulations)
            evidence_this_generation.extend(campaign_result.numerical_evidence)
            numerical_evidence.extend(campaign_result.numerical_evidence)
            if self.experiment_recorder is not None:
                for manipulation in local_manipulations:
                    self.experiment_recorder.append_event(
                        "symbolic_manipulation_generated",
                        {"candidate": manipulation.to_dict()},
                        generation=generation + 1,
                    )
                for evidence in campaign_result.numerical_evidence:
                    self.experiment_recorder.append_event(
                        "numerical_evidence",
                        evidence.to_dict(),
                        generation=generation + 1,
                    )
            LOGGER.info(
                "round %d local search campaign screened: generated=%d layers=%s evaluator_calls=%d samples=%d SymPy_frontier=%d elapsed=%.2fs",
                generation + 1,
                len(local_manipulations),
                campaign_result.layer_sizes,
                len(campaign_result.numerical_evidence),
                sum(
                    item.tested_samples
                    for item in campaign_result.numerical_evidence
                ),
                len(manipulation_frontier),
                time.perf_counter() - manipulation_started,
            )

            accepted_manipulations: list[Conjecture] = []
            for candidate_index, conjecture in enumerate(manipulation_frontier, start=1):
                validation_started = time.perf_counter()
                LOGGER.info(
                    "round %d manipulation validation started: candidate=%d/%d id=%s operation=%s",
                    generation + 1,
                    candidate_index,
                    len(manipulation_frontier),
                    conjecture.identifier,
                    conjecture.transformation,
                )
                checked = conjecture.validate()
                if self.experiment_recorder is not None:
                    self.experiment_recorder.append_event(
                        "manipulation_sympy_validation",
                        {"candidate": checked.to_dict()},
                        generation=generation + 1,
                    )
                LOGGER.info(
                    "round %d manipulation validation completed: id=%s status=%s elapsed=%.2fs",
                    generation + 1,
                    conjecture.identifier,
                    checked.status,
                    time.perf_counter() - validation_started,
                )
                if checked.status == "validated":
                    validated.append(checked)
                    accepted_manipulations.append(checked)
                else:
                    invalid.append(checked)
                    invalid_this_generation.append(checked)

            # Symbolic manipulations are evidence about the primary
            # conjectures, not independent discoveries.  Keeping them out of the
            # population prevents safe residual/reciprocal rewrites from crowding
            # out risky, falsifiable hypotheses invented from conjecture patterns.

            research_this_generation: list[ResearchEvidence] = []
            for explorer in self.research_explorers:
                explorer_name = getattr(explorer, "name", type(explorer).__name__)
                explorer_started = time.perf_counter()
                LOGGER.info(
                    "round %d research explorer started: explorer=%s",
                    generation + 1,
                    explorer_name,
                )
                try:
                    research_this_generation.extend(
                        explorer.explore(generation, tuple(accepted_this_generation))
                    )
                except Exception as error:
                    llm_errors.append(
                        f"research explorer {getattr(explorer, 'name', type(explorer).__name__)} "
                        f"in generation {generation}: {error}"
                    )
                    LOGGER.warning(
                        "round %d research explorer failed: explorer=%s elapsed=%.2fs error=%s",
                        generation + 1,
                        explorer_name,
                        time.perf_counter() - explorer_started,
                        error,
                    )
                else:
                    LOGGER.info(
                        "round %d research explorer completed: explorer=%s elapsed=%.2fs",
                        generation + 1,
                        explorer_name,
                        time.perf_counter() - explorer_started,
                    )
            research_evidence.extend(research_this_generation)
            if self.experiment_recorder is not None:
                for evidence in research_this_generation:
                    self.experiment_recorder.append_event(
                        "research_evidence",
                        evidence.to_dict(),
                        generation=generation + 1,
                    )

            # Execute parameter sweeps for the previous round's structural programs.
            # A sweep is a local Cartesian expansion and never spends model calls.
            from .local_search import campaign_evidence, expand_plan_sweeps

            expanded_operator_plans: list[TransformationPlan] = []
            remaining_operator_variants = campaign_result.budget.operator_variants
            for plan in plans_to_execute:
                if remaining_operator_variants <= 0:
                    break
                variants = expand_plan_sweeps(
                    plan,
                    limit=remaining_operator_variants,
                )
                expanded_operator_plans.extend(variants)
                remaining_operator_variants -= len(variants)
            LOGGER.info(
                "round %d research programs expanded: source_plans=%d operator_variants=%d limit=%d",
                generation + 1,
                len(plans_to_execute),
                len(expanded_operator_plans),
                campaign_result.budget.operator_variants,
            )
            operator_evidence_this_generation: list[ResearchEvidence] = []
            for plan in expanded_operator_plans:
                matching = [
                    operator
                    for operator in self.research_operators
                    if operator.supports(plan)
                ]
                if not matching:
                    continue
                for operator in matching:
                    operator_started = time.perf_counter()
                    LOGGER.info(
                        "round %d research operator started: operator=%s plan=%s",
                        generation + 1,
                        operator.name,
                        plan.operation,
                    )
                    try:
                        produced_evidence = list(operator.execute(plan, generation))
                        research_evidence.extend(produced_evidence)
                        operator_evidence_this_generation.extend(produced_evidence)
                        if self.experiment_recorder is not None:
                            for evidence in produced_evidence:
                                self.experiment_recorder.append_event(
                                    "research_evidence",
                                    evidence.to_dict(),
                                    generation=generation + 1,
                                )
                    except Exception as error:
                        llm_errors.append(
                            f"research operator {operator.name} in generation "
                            f"{generation}: {error}"
                        )
                        LOGGER.warning(
                            "round %d research operator failed: operator=%s elapsed=%.2fs error=%s",
                            generation + 1,
                            operator.name,
                            time.perf_counter() - operator_started,
                            error,
                        )
                    else:
                        LOGGER.info(
                            "round %d research operator completed: operator=%s elapsed=%.2fs",
                            generation + 1,
                            operator.name,
                            time.perf_counter() - operator_started,
                        )

            campaign_summary = campaign_evidence(
                campaign_result,
                generation=generation,
                validated=accepted_manipulations,
                invalid=tuple(
                    item
                    for item in invalid_this_generation
                    if item.identifier
                    in {candidate.identifier for candidate in manipulation_frontier}
                ),
                operator_evidence=operator_evidence_this_generation,
            )
            research_this_generation.append(campaign_summary)
            research_evidence.append(campaign_summary)
            if self.experiment_recorder is not None:
                self.experiment_recorder.append_event(
                    "local_search_campaign_summary",
                    campaign_summary.to_dict(),
                    generation=generation + 1,
                )
            LOGGER.info(
                "round %d local search campaign completed: %s",
                generation + 1,
                campaign_summary.summary,
            )

            falsified_ids = {
                item.conjecture_id
                for item in evidence_this_generation
                if item.status == "falsified"
            }
            numerically_supported_ids = {
                item.conjecture_id
                for item in evidence_this_generation
                if item.status == "tested"
            }
            numerically_supported_ids.update(
                item.identifier
                for item in accepted_this_generation
                if item.knowledge_status == "known"
            )
            for evidence in evidence_this_generation:
                latest_evidence[(evidence.conjecture_id, evidence.evaluator)] = evidence
            for evidence in evidence_this_generation:
                if evidence.status not in {"error", "unsupported"}:
                    continue
                failures = experiment_failures.setdefault(
                    evidence.conjecture_id, Counter()
                )
                failures[_experiment_failure_fingerprint(evidence)] += 1
            pending_ids = (
                {
                    item.identifier
                    for item in accepted_this_generation
                    if item.identifier not in numerically_supported_ids
                    and item.identifier not in falsified_ids
                }
                if self.require_numerical_support
                else set()
            )
            experiment_pending.extend(
                item for item in accepted_this_generation if item.identifier in pending_ids
            )
            current_invalid = tuple(invalid_this_generation)
            decision_candidates = _deduplicate(
                [*accepted_this_generation, *elite_population]
            )
            decision_candidate_ids = {
                item.identifier for item in decision_candidates
            }
            decision_evidence = tuple(
                evidence
                for evidence in latest_evidence.values()
                if evidence.conjecture_id in decision_candidate_ids
            )
            decision_falsified_ids = {
                item.conjecture_id
                for item in decision_evidence
                if item.status == "falsified"
            }
            decision_supported_ids = {
                item.conjecture_id
                for item in decision_evidence
                if item.status == "tested"
            }
            decision_supported_ids.update(
                item.identifier
                for item in decision_candidates
                if item.knowledge_status == "known"
            )
            decision_pending_ids = (
                {
                    item.identifier
                    for item in decision_candidates
                    if item.identifier not in decision_supported_ids
                    and item.identifier not in decision_falsified_ids
                }
                if self.require_numerical_support
                else set()
            )
            round_directive = None
            llm_completion_this_generation: dict[str, object] | None = None
            if self.llm is not None and (decision_candidates or current_invalid):
                from .director import LLMContext

                round_context = LLMContext(
                    generation=generation,
                    selected=tuple(decision_candidates),
                    goal=self.llm_goal,
                    max_candidates=self.llm_max_candidates,
                    minimum_next_candidates=self.llm_min_next_candidates,
                    interestingness_threshold=self.llm_interestingness_threshold,
                    notebook_quality_threshold=self.llm_notebook_quality_threshold,
                    numerical_evidence=decision_evidence,
                    # The director receives this campaign's compact summary plus
                    # its current operator results, not an ever-growing raw history.
                    research_evidence=tuple(
                        [
                            *research_this_generation,
                            *operator_evidence_this_generation,
                        ]
                    ),
                    experiment_capabilities=self.experiment_capabilities,
                    research_operator_capabilities=self.research_operator_capabilities,
                    symbolic_manipulation_capabilities=tuple(
                        transformation.name for transformation in self.transformations
                    ),
                    conjecture_pattern_capabilities=(
                        self.conjecture_pattern_capabilities
                    ),
                    conjecture_pattern_names=tuple(
                        sorted(self.conjecture_pattern_names)
                    ),
                    local_search_budget=tuple(
                        self.local_search_budget.to_dict().items()
                    ),
                    knowledge_context=knowledge_context,
                    known_scope_saturated=(
                        self._known_scope_saturated(generation)
                        or scalar_stagnation
                        >= self.stagnation_generalization_after
                    ),
                    domain_guidance=self.llm_domain_guidance,
                )
                llm_started = time.perf_counter()
                previous_completion = getattr(
                    getattr(self.llm, "client", None), "last_completion", None
                )
                LOGGER.info(
                    "round %d LLM optimization started: accepted=%d invalid=%d",
                    generation + 1,
                    len(decision_candidates),
                    len(current_invalid),
                )
                try:
                    round_directive = self.llm.optimize_round(
                        tuple(decision_candidates),
                        round_context,
                        invalid=current_invalid,
                    )
                    llm_completion_this_generation = _llm_completion_record(
                        self.llm, previous=previous_completion
                    )
                    LOGGER.info(
                        "round %d LLM optimization completed: assessments=%d plans=%d next_candidates=%d elapsed=%.2fs",
                        generation + 1,
                        len(round_directive.assessments),
                        len(round_directive.plans),
                        len(round_directive.next_candidates),
                        time.perf_counter() - llm_started,
                    )
                    for warning in round_directive.warnings:
                        message = f"generation {generation}: {warning}"
                        llm_warnings.append(message)
                        LOGGER.warning(
                            "round %d LLM output warning: %s",
                            generation + 1,
                            warning,
                        )
                    if self.experiment_recorder is not None:
                        self.experiment_recorder.append_event(
                            "llm_round_directive",
                            {
                                "directive": _round_directive_to_dict(
                                    round_directive
                                ),
                                "completion": llm_completion_this_generation,
                                "elapsed_seconds": time.perf_counter()
                                - llm_started,
                            },
                            generation=generation + 1,
                        )
                    transformation_plans.extend(round_directive.plans)
                    scheduled_research_plans = round_directive.plans
                except Exception as error:
                    llm_completion_this_generation = _llm_completion_record(
                        self.llm, previous=previous_completion
                    )
                    llm_errors.append(
                        f"round optimization in generation {generation}: {error}"
                    )
                    LOGGER.warning(
                        "round %d LLM optimization failed: elapsed=%.2fs error=%s",
                        generation + 1,
                        time.perf_counter() - llm_started,
                        error,
                    )
                    if self.experiment_recorder is not None:
                        self.experiment_recorder.append_event(
                            "llm_round_error",
                            {
                                "error": str(error),
                                "completion": llm_completion_this_generation,
                                "elapsed_seconds": time.perf_counter()
                                - llm_started,
                            },
                            generation=generation + 1,
                        )
            selected_this_generation = [
                item
                for item in decision_candidates
                if item.identifier not in decision_falsified_ids
                and item.identifier not in decision_pending_ids
            ]
            generation_assessments: tuple[CandidateAssessment, ...] = ()
            if (
                round_directive is not None
                and self.llm_selection
                and decision_candidates
            ):
                generation_assessments, selected_this_generation = (
                    _apply_assessment_selection(
                        decision_candidates,
                        round_directive.assessments,
                        blocked_ids=(
                            decision_falsified_ids | decision_pending_ids
                        ),
                        max_selected=self.llm_max_selected,
                    )
                )
                assessments.extend(generation_assessments)
            selected.extend(selected_this_generation)
            supported_structure = any(
                item.status == "supported"
                for item in (
                    *research_this_generation,
                    *operator_evidence_this_generation,
                )
            )
            if (
                decision_candidates
                and all(
                    item.mathematical_form == "scalar"
                    for item in decision_candidates
                )
                and not supported_structure
            ):
                scalar_stagnation += 1
            else:
                scalar_stagnation = 0
            if selected_this_generation:
                elite_population = _deduplicate(
                    [*selected_this_generation, *elite_population]
                )[: self.population_elite_limit]
            elif not elite_population:
                elite_population = _deduplicate(
                    item
                    for item in accepted_this_generation
                    if item.identifier in numerically_supported_ids
                    and item.identifier not in falsified_ids
                )[: self.population_elite_limit]

            # Notebook is a durable archive, not a source for the running population.
            # Persist every newly qualified conjecture at the end of the round so an
            # interruption in a later round cannot discard earlier high-quality work.
            assessment_by_id = {
                assessment.conjecture_id: assessment
                for assessment in generation_assessments
            }
            blocked_ids = falsified_ids | pending_ids
            notebook_this_generation = _deduplicate(
                conjecture
                for conjecture in accepted_this_generation
                if (
                    conjecture.identifier not in blocked_ids
                    and conjecture.knowledge_status != "known"
                    and (
                        assessment := assessment_by_id.get(conjecture.identifier)
                    )
                    is not None
                    and assessment.meets_notebook_threshold(
                        self.llm_notebook_quality_threshold
                    )
                )
            )
            if notebook_this_generation:
                notebook_changed = False
                newly_archived_this_generation = 0
                notebook_ids = {
                    conjecture.identifier for conjecture in notebook_this_generation
                }
                for conjecture in notebook_this_generation:
                    newly_archived = self.notebook.add(conjecture)
                    archived += int(newly_archived)
                    newly_archived_this_generation += int(newly_archived)
                    notebook_changed = newly_archived or notebook_changed
                    notebook_written.append(conjecture)
                    notebook_changed = (
                        self.notebook.add_assessment(
                            assessment_by_id[conjecture.identifier]
                        )
                        or notebook_changed
                    )
                for evidence in evidence_this_generation:
                    if evidence.conjecture_id in notebook_ids:
                        notebook_changed = (
                            self.notebook.add_evidence(evidence)
                            or notebook_changed
                        )
                if notebook_changed:
                    self.notebook.save()
                LOGGER.info(
                    "round %d notebook checkpoint: path=%s qualified=%d newly_archived=%d",
                    generation + 1,
                    self.notebook.path,
                    len(notebook_this_generation),
                    newly_archived_this_generation,
                )

            if self.experiment_recorder is not None:
                self.experiment_recorder.write_round(
                    generation + 1,
                    {
                        "status": "completed",
                        "input_population": [item.to_dict() for item in current],
                        "validated": [
                            item.to_dict() for item in accepted_this_generation
                        ],
                        "invalid": [
                            item.to_dict() for item in invalid_this_generation
                        ],
                        "numerical_evidence": [
                            item.to_dict() for item in evidence_this_generation
                        ],
                        "symbolic_manipulations": [
                            item.to_dict() for item in local_manipulations
                        ],
                        "research_evidence": [
                            item.to_dict()
                            for item in (
                                *research_this_generation,
                                *operator_evidence_this_generation,
                            )
                        ],
                        "llm": {
                            "directive": (
                                _round_directive_to_dict(round_directive)
                                if round_directive is not None
                                else None
                            ),
                            "completion": llm_completion_this_generation,
                        },
                        "selected": [
                            item.to_dict() for item in selected_this_generation
                        ],
                        "notebook_written": [
                            item.to_dict() for item in notebook_this_generation
                        ],
                    },
                )

            if generation + 1 >= generations:
                LOGGER.info(
                    "round %d/%d completed: validated=%d invalid=%d evidence=%d selected=%d next_population=not_requested elapsed=%.2fs",
                    generation + 1,
                    generations,
                    len(accepted_this_generation),
                    len(invalid_this_generation),
                    len(evidence_this_generation),
                    len(selected_this_generation),
                    time.perf_counter() - generation_started,
                )
                continue
            variations: list[Conjecture] = [
                *elite_population,
            ]
            if self.llm is not None:
                if round_directive is not None:
                    eligible_parent_ids = {
                        item.identifier for item in elite_population
                    }
                    eligible_parent_ids.update(
                        item.id for item in research_evidence
                    )
                    repairable_parent_ids = {
                        *falsified_ids,
                        *(item.identifier for item in current_invalid),
                    }
                    for candidate in round_directive.next_candidates:
                        if candidate.evolution_strategy == "numerical_test":
                            failures = experiment_failures.get(
                                candidate.identifier, Counter()
                            )
                            if sum(failures.values()) > self.max_experiment_retries:
                                message = (
                                    "experiment retry budget exhausted for "
                                    f"{candidate.identifier}: {dict(failures)}"
                                )
                                llm_errors.append(message)
                                LOGGER.warning("round %d %s", generation + 1, message)
                                continue
                            variations.append(candidate)
                            attempted.discard(candidate.identifier)
                            continue
                        has_elite_parent = bool(
                            set(candidate.parent_ids) & eligible_parent_ids
                        )
                        is_evidence_driven_repair = (
                            candidate.evolution_strategy
                            in {"transformation", "specialization"}
                            and bool(
                                set(candidate.parent_ids) & repairable_parent_ids
                            )
                        )
                        if not has_elite_parent and not is_evidence_driven_repair:
                            message = (
                                "rejected successor without an eligible selected parent: "
                                f"{candidate.identifier} parents={candidate.parent_ids}"
                            )
                            llm_errors.append(message)
                            LOGGER.warning("round %d %s", generation + 1, message)
                            continue
                        variations.append(candidate)
                else:
                    # A malformed/empty LLM directive must not terminate discovery.
                    # Re-present the strongest non-falsified local population in the
                    # next optimization round, still respecting one model call per round.
                    retry_population = [
                        item
                        for item in accepted_this_generation
                        if item.identifier not in falsified_ids
                    ]
                    variations.extend(retry_population)
                    for candidate in retry_population:
                        attempted.discard(candidate.identifier)
            population = _deduplicate(variations)[
                : self.population_elite_limit + self.llm_max_candidates
            ]
            LOGGER.info(
                "round %d/%d completed: validated=%d invalid=%d evidence=%d selected=%d next_population=%d elapsed=%.2fs",
                generation + 1,
                generations,
                len(accepted_this_generation),
                len(invalid_this_generation),
                len(evidence_this_generation),
                len(selected_this_generation),
                len(population),
                time.perf_counter() - generation_started,
            )

        notebook_written = _deduplicate(notebook_written)
        if not notebook_written:
            LOGGER.info("notebook unchanged: no candidate passed the archival gate")
        LOGGER.info(
            "discovery completed: rounds=%d validated=%d invalid=%d selected=%d llm_errors=%d llm_warnings=%d elapsed=%.2fs",
            completed_generations,
            len(validated),
            len(invalid),
            len(_deduplicate(selected)),
            len(llm_errors),
            len(llm_warnings),
            time.perf_counter() - run_started,
        )
        return DiscoveryReport(
            generations=completed_generations,
            validated=tuple(validated),
            invalid=tuple(invalid),
            archived=archived,
            llm_errors=tuple(llm_errors),
            llm_warnings=tuple(llm_warnings),
            assessments=tuple(assessments),
            selected=tuple(_deduplicate(selected)),
            numerical_evidence=tuple(numerical_evidence),
            knowledge_hits=tuple(knowledge_hit_ids),
            transformation_plans=tuple(transformation_plans),
            experiment_pending=tuple(_deduplicate(experiment_pending)),
            research_evidence=tuple(research_evidence),
            symbolic_manipulations=tuple(_deduplicate(symbolic_manipulations)),
            notebook_written=tuple(notebook_written),
        )

    def _known_scope_saturated(self, generation: int) -> bool:
        return self.known_scope_saturated and (
            self.known_scope_generations is None
            or generation in self.known_scope_generations
        )


def _round_directive_to_dict(directive: object) -> dict[str, object]:
    """Serialize the complete parsed decision made by the round optimizer."""

    return {
        "assessments": [
            item.to_dict() for item in getattr(directive, "assessments", ())
        ],
        "plans": [item.to_dict() for item in getattr(directive, "plans", ())],
        "next_candidates": [
            item.to_dict() for item in getattr(directive, "next_candidates", ())
        ],
        "warnings": list(getattr(directive, "warnings", ())),
    }


def _experiment_failure_fingerprint(evidence: object) -> str:
    """Normalize repeated capability/schema failures without keying on prose noise."""

    status = str(getattr(evidence, "status", "error"))
    evaluator = str(getattr(evidence, "evaluator", "unknown"))
    diagnostic = re.sub(
        r"\s+", " ", str(getattr(evidence, "diagnostic", "")).strip().lower()
    )
    diagnostic = re.sub(r"\b\d+(?:\.\d+)?\b", "#", diagnostic)
    payload = f"{status}|{evaluator}|{diagnostic[:500]}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _llm_completion_record(
    llm: object,
    *,
    previous: object | None = None,
) -> dict[str, object] | None:
    """Capture the raw response and usage for this call, when the provider exposes it."""

    client = getattr(llm, "client", None)
    completion = getattr(client, "last_completion", None)
    if completion is None or completion is previous:
        return None
    config = getattr(client, "config", None)
    usage = getattr(completion, "usage", None)
    return {
        "model": getattr(config, "model", None),
        "finish_reason": getattr(completion, "finish_reason", None),
        "usage": asdict(usage) if usage is not None else {},
        "raw_response": getattr(completion, "content", None),
        "reasoning_content": getattr(completion, "reasoning_content", None),
    }


def _apply_assessment_selection(
    candidates: Sequence[Conjecture],
    assessments: Sequence[CandidateAssessment],
    *,
    blocked_ids: set[str],
    max_selected: int | None,
) -> tuple[tuple[CandidateAssessment, ...], list[Conjecture]]:
    assessed_ids = {
        assessment.conjecture_id for assessment in assessments if assessment.selected
    }
    if max_selected is not None:
        assessed_ids = {
            item.conjecture_id
            for item in sorted(
                (
                    assessment
                    for assessment in assessments
                    if assessment.conjecture_id in assessed_ids
                ),
                key=lambda assessment: assessment.interestingness_score,
                reverse=True,
            )[:max_selected]
        }
    assessed_ids -= blocked_ids
    normalized = tuple(
        replace(
            assessment,
            selected=assessment.conjecture_id in assessed_ids,
        )
        for assessment in assessments
    )
    selected = [
        conjecture
        for conjecture in candidates
        if conjecture.identifier in assessed_ids
    ]
    return normalized, selected


def _deduplicate(conjectures: Iterable[Conjecture]) -> list[Conjecture]:
    unique: dict[str, Conjecture] = {}
    for conjecture in conjectures:
        unique.setdefault(conjecture.identifier, conjecture)
    return list(unique.values())


def _semantic_statement_payload(statement: Statement) -> dict[str, object]:
    payload = statement.to_dict()
    # Declaration names are storage handles, not part of the proposition's meaning.
    payload.pop("name", None)
    return payload
