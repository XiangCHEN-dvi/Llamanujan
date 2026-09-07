from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from .lean_discovery import (
    LeanBinder,
    LeanApproximation,
    LeanCandidateAssessment,
    LeanConjecture,
    LeanCorrelation,
    LeanEquation,
    ExperimentRequest,
    LeanProposition,
    LeanStatement,
    LeanTransformationPlan,
)
from .lean_experiments import NumericalEvidence
from .llm import OpenAICompatibleClient
from .research_evidence import ResearchEvidence


class LLMResponseError(RuntimeError):
    """Raised when a model response does not follow the Lean candidate schema."""


@dataclass(frozen=True)
class LeanLLMContext:
    """Bounded formal context supplied to a model for one search generation."""

    generation: int
    selected: tuple[LeanConjecture, ...]
    goal: str = "Discover non-trivial, general mathematical formulas or equalities."
    max_candidates: int = 4
    minimum_next_candidates: int = 0
    database_query_limit: int = 6
    mathlib_context: tuple[str, ...] = ()
    interestingness_threshold: float = 0.6
    notebook_quality_threshold: float = 0.8
    numerical_evidence: tuple[NumericalEvidence, ...] = ()
    research_evidence: tuple[ResearchEvidence, ...] = ()
    experiment_capabilities: tuple[str, ...] = ()
    research_operator_capabilities: tuple[str, ...] = ()
    symbolic_manipulation_capabilities: tuple[str, ...] = ()
    conjecture_pattern_capabilities: tuple[str, ...] = ()
    conjecture_pattern_names: tuple[str, ...] = ()
    local_search_budget: tuple[tuple[str, int], ...] = ()
    known_scope_saturated: bool = False
    domain_guidance: str = ""

    def __post_init__(self) -> None:
        if self.generation < 0:
            raise ValueError("generation must be non-negative")
        if self.max_candidates < 1:
            raise ValueError("max_candidates must be positive")
        if not 0 <= self.minimum_next_candidates <= self.max_candidates:
            raise ValueError(
                "minimum_next_candidates must be between zero and max_candidates"
            )
        if self.database_query_limit < 1:
            raise ValueError("database_query_limit must be positive")
        if not 0.0 <= self.interestingness_threshold <= 1.0:
            raise ValueError("interestingness_threshold must be between 0 and 1")
        if not 0.0 <= self.notebook_quality_threshold <= 1.0:
            raise ValueError("notebook_quality_threshold must be between 0 and 1")


@dataclass(frozen=True)
class LeanRoundDirective:
    """The single LLM decision emitted after one locally executed generation."""

    assessments: tuple[LeanCandidateAssessment, ...] = ()
    plans: tuple[LeanTransformationPlan, ...] = ()
    next_candidates: tuple[LeanConjecture, ...] = ()
    database_queries: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


class LeanLLMProvider(Protocol):
    """One-call-per-round proposal boundary used by the discovery engine."""

    def optimize_round(
        self,
        candidates: Sequence[LeanConjecture],
        context: LeanLLMContext,
        *,
        invalid: Sequence[LeanConjecture] = (),
    ) -> LeanRoundDirective:
        ...

class OpenAICompatibleLeanLLM:
    """Generate Lean-native proposals; Lean remains the authority on validity."""

    def __init__(
        self,
        client: OpenAICompatibleClient | None = None,
        *,
        imports: Sequence[str] = ("LlamanujanFormal",),
        namespace: str = "Llamanujan.Generated",
    ) -> None:
        self.client = client or OpenAICompatibleClient()
        self.imports = tuple(imports)
        self.namespace = namespace

    def optimize_round(
        self,
        candidates: Sequence[LeanConjecture],
        context: LeanLLMContext,
        *,
        invalid: Sequence[LeanConjecture] = (),
    ) -> LeanRoundDirective:
        """Make one batched research decision; all atomic operations stay local."""

        required_strategies: dict[str, str | None] = {}
        candidate_payload: list[dict[str, object]] = []
        for candidate in candidates:
            evidence = tuple(
                item
                for item in context.numerical_evidence
                if item.conjecture_id == candidate.identifier
            )
            complexity = _statement_complexity(candidate.statement)
            if candidate.knowledge_status == "known":
                required_strategy = "generalization"
            elif not any(item.status in {"tested", "falsified"} for item in evidence):
                required_strategy = "numerical_test"
            elif context.known_scope_saturated:
                required_strategy = "generalization"
            elif complexity["classification"] == "complex":
                required_strategy = "specialization"
            else:
                required_strategy = None
            required_strategies[candidate.identifier] = required_strategy
            candidate_payload.append(
                {
                    "id": candidate.identifier,
                    "statement": candidate.statement.to_dict(),
                    "generation": candidate.generation,
                    "parents": list(candidate.parent_ids),
                    "transformation": candidate.transformation,
                    "lean_status": candidate.status,
                    "source_kind": candidate.source_kind,
                    "knowledge_status": candidate.knowledge_status,
                    "numerical_evidence": [
                        _compact_numerical_evidence(item) for item in evidence
                    ],
                    "statement_complexity": complexity,
                    "structural_signature": _structural_signature(
                        candidate.statement
                    ),
                    "required_strategy": required_strategy,
                }
            )
        invalid_payload = [
            {
                "id": candidate.identifier,
                "statement": candidate.statement.to_dict(),
                "diagnostic": candidate.diagnostic[-6000:],
            }
            for candidate in invalid
        ]
        response_format = (
            _round_directive_response_format()
            if self.client.config.structured_output
            else None
        )
        content = self.client.complete(
            (
                {"role": "system", "content": _ROUND_OPTIMIZER_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "goal": context.goal,
                            "domain_guidance": context.domain_guidance,
                            "generation": context.generation,
                            "notebook_quality_threshold": (
                                context.notebook_quality_threshold
                            ),
                            "knowledge_context": list(context.mathlib_context),
                            "research_evidence": [
                                _compact_research_evidence(item)
                                for item in context.research_evidence
                            ],
                            "experiment_capabilities": list(
                                context.experiment_capabilities
                            ),
                            "research_operator_capabilities": list(
                                context.research_operator_capabilities
                            ),
                            "symbolic_manipulation_capabilities": list(
                                context.symbolic_manipulation_capabilities
                            ),
                            "conjecture_pattern_capabilities": list(
                                context.conjecture_pattern_capabilities
                            ),
                            "maximum_local_search_budget": dict(
                                context.local_search_budget
                            ),
                            "candidates": candidate_payload,
                            "invalid_candidates": invalid_payload,
                            "maximum_next_candidates": context.max_candidates,
                            "minimum_next_candidates": context.minimum_next_candidates,
                            "maximum_database_queries": context.database_query_limit,
                        },
                        ensure_ascii=False,
                    ),
                },
            ),
            response_format=response_format,
        )
        payload = _decode_json_object(content)
        warnings: list[str] = []
        assessments = _parse_assessments(
            json.dumps(payload.get("assessments", []), ensure_ascii=False),
            candidates=candidates,
            threshold=context.interestingness_threshold,
            warnings=warnings,
        )
        plans_value = payload.get("plans", [])
        if not isinstance(plans_value, list):
            raise LLMResponseError("round plans must be an array")
        plans: list[LeanTransformationPlan] = []
        candidate_ids = {item.identifier for item in candidates}
        invalid_ids = {item.identifier for item in invalid}
        evidence_ids = {item.id for item in context.research_evidence}
        evolution_source_ids = candidate_ids | invalid_ids | evidence_ids
        for index, plan_value in enumerate(plans_value[: context.max_candidates]):
            try:
                if not isinstance(plan_value, dict):
                    raise TypeError("plan must be an object")
                conjecture_id = _short_text(
                    plan_value.get("conjecture_id"), "plan conjecture ID", 120
                )
                if conjecture_id not in evolution_source_ids:
                    raise ValueError(
                        f"unknown candidate/evidence ID: {conjecture_id}"
                    )
                plan_payload = dict(plan_value)
                plan_payload.pop("conjecture_id", None)
                plans.extend(
                    _parse_transformation_plans(
                        json.dumps([plan_payload], ensure_ascii=False),
                        conjecture_id=conjecture_id,
                        limit=1,
                        required_strategy=(
                            "transformation"
                            if conjecture_id in invalid_ids
                            else required_strategies.get(conjecture_id)
                        ),
                        allowed_conjecture_patterns=frozenset(
                            context.conjecture_pattern_names
                        ),
                        warnings=warnings,
                    )
                )
            except (LLMResponseError, KeyError, TypeError, ValueError) as error:
                warnings.append(f"plan {index} discarded: {error}")
        next_value = payload.get("next_candidates", [])
        next_candidates = _parse_round_candidates(
            next_value,
            plans=tuple(plans),
            imports=self.imports,
            namespace=self.namespace,
            generation=context.generation + 1,
            limit=context.max_candidates,
            minimum=context.minimum_next_candidates,
            sources=tuple((*candidates, *invalid)),
            warnings=warnings,
            allowed_conjecture_patterns=frozenset(
                context.conjecture_pattern_names
            ),
        )
        database_queries = _parse_declaration_names(
            json.dumps(payload.get("database_queries", []), ensure_ascii=False),
            limit=context.database_query_limit,
        )
        return LeanRoundDirective(
            assessments,
            tuple(plans),
            next_candidates,
            database_queries,
            tuple(warnings),
        )


def _compact_numerical_evidence(evidence: NumericalEvidence) -> dict[str, object]:
    value = evidence.to_dict()
    diagnostic = str(value.get("diagnostic", ""))
    value["diagnostic"] = diagnostic[:1200]
    if len(diagnostic) > 1200:
        value["diagnostic_truncated"] = True
    return value


def _compact_research_evidence(evidence: ResearchEvidence) -> dict[str, object]:
    value = evidence.to_dict()
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True)
    if len(encoded) <= 5000:
        return value
    return {
        "id": value.get("id"),
        "kind": value.get("kind"),
        "status": value.get("status"),
        "summary": value.get("summary"),
        "source": value.get("source"),
        "payload_truncated": True,
    }

_ROUND_OPTIMIZER_PROMPT = """You are the Research Director for one complete optimization
round of a domain-independent mathematical discovery system. Local code has already performed
Lean elaboration, numerical experiments, counterexample search, complexity measurement, and
deduplication. Make exactly one batched decision for the round. Do not simulate those atomic
operations and do not request another model call.

Your primary job is conjecture invention, not safe formula rewriting. The supplied
conjecture_pattern_capabilities are a catalogue of domain-independent hypothesis schemas. Every
non-numerical-test plan MUST put exactly one advertised name in
plan.parameters.conjecture_pattern. Every corresponding next candidate MUST explain, in
novelty_mechanism, which mathematical content is new and state a concrete
falsification_condition. It is acceptable and desirable for exploratory conjectures to be false:
they must be plausible, informative, and cheaply falsifiable, not consequences guaranteed by
the parent. Lean elaboration will check only that they are meaningful statements.

Explore the population as a portfolio. Unless a required numerical repair prevents it, use at
least three different conjecture patterns among the next candidates, including (i) one
representation-changing pattern such as recurrence_law, generating_function,
coefficient_structure, functional_equation, or differential_structure, and (ii) one risky
boundary pattern such as assumption_boundary, inverse_characterization,
exception_classification, or counterexample_boundary. A candidate that merely substitutes a
constant, appends another already known expansion term, changes tolerance, or rewrites the same
claim is not a valid evolutionary successor. Preserve the source mechanism, but cross a real
boundary in parameter space, object class, relation type, hypotheses, or mathematical form.

research_operator_capabilities lists optional local structural programs. When a coefficient
family or parameterized sequence is mathematically motivated by the current evidence, select an
operator by putting its exact name in plan.parameters.operator and provide every parameter in
the advertised schema. Local code will execute that plan in the next round and return exact,
held-out-validated recurrence, generating-function, or differential-equation evidence. Do not
invent computed coefficients in next_candidates before that evidence has been returned.
Prefer template-search over repeated single-expression plans when several motivated observables
or several relation families should be tested. Supply expressions and tables as the advertised
JSON parameters. Selecting a broad local batch does not spend additional model calls.
Choose observable transforms for a mathematical reason visible in the current evidence: use
differences for additive growth, ratios or factorial normalization for multiplicative or
hypergeometric growth, subsequences for residue/periodic effects, binomial transforms for
convolutional structure, and derivative/integral/reciprocal/log-derivative for generating
functions. Do not request every transform indiscriminately. Local code should perform the large
parameter and template expansion within the selected families.

Each plan is a Research Program for the next round, not a request for one atomic operation.
symbolic_manipulation_capabilities lists the local proof-carrying transformations that can be
selected with plan.parameters.symbolic_operators (a comma-separated list or JSON string array).
The local executor repeatedly performs symbolic expansion, numerical falsification, diverse
frontier selection, and another expansion without further model calls. It sends only the
surviving frontier to Lean. You may lower, but never exceed, maximum_local_search_budget by
supplying campaign_symbolic_depth, campaign_symbolic_candidates,
campaign_numerical_evaluations, campaign_frontier_size, campaign_lean_validations, and
campaign_operator_variants. For structural operators, parameters named sweep.<name> may contain
a JSON string array of values; local code expands their Cartesian product within the operator
variant budget. Choose motivated ranges rather than enumerating individual cases yourself.

Locally reproduced research_evidence, when supplied, may contain calibration results, frontier
candidates, and open structural tasks. Use only evidence actually supplied for this round; never
assume a particular mathematical domain or label an item novel when its status is
literature-review-required.
Research evidence IDs are valid evolution sources even though they are not assessment targets.
When all ordinary candidates are falsified, invalid, trivial, or pending, prefer a concrete
testable successor sourced from the strongest frontier evidence rather than returning an empty
population. Plans and next_candidates may use such an evidence ID as conjecture_id and
source_conjecture_id; assessments must still cover only supplied candidates.

Apply these rules in order for each candidate:
1. A candidate with knowledge_status=known is an already verified database theorem. Give it low
   novelty as an endpoint but use it as a calibration anchor: plan a generalization across an
   explicit theory boundary and derive a testable successor.
2. Without tested or falsified numerical evidence, one numerical_test repair is allowed. Preserve
   the formal claim and describe the desired check; local code chooses the compatible evaluator.
   Never repair a claim by alternating experiment kinds. If an error or unsupported capability
   persists, change the mathematical representation or move to generalization/specialization.
3. When nearby changes remain in known theorem closure, plan generalization across an explicit
   theory boundary. A generalization must preserve or explain at least one non-trivial item from
   the supplied structural_signature. State it in plan.parameters.preserved_structure and state
   how the required experiment distinguishes genuine structure from a coordinate restatement.
4. When complexity no longer yields a concise invariant, plan specialization to isolate a minimal
   informative case.
Otherwise maximize expected information gain. Domain guidance is task-local only. Known examples
are calibration, not novelty. Lean elaboration establishes typing, not truth. A declaration not
already present in knowledge_context may only be requested through database_queries; do not use
it as evidence or Lean source until local lookup confirms it in a later round. Invalid candidates
may be repaired in next_candidates using their diagnostics. Every substantive new hypothesis
must have a concrete falsifiable experiment in a plan.
When scalar approximations cease producing information, diversify the mathematical_form into
sequence, series, recurrence, generating_function, or differential_equation. Use an equation or
proposition containing the corresponding Lean expression; mathematical_form is metadata, not a
substitute for the formal statement.

Assess four independent Notebook dimensions in quality_scores: correctness from the available
formal and numerical evidence; novelty relative to the database, Notebook, and supplied research
context; simplicity of the statement or invariant; and mathematical value. Do not compensate for
a weak dimension with a strong one. Permanent admission requires every dimension to reach the
supplied notebook_quality_threshold. A candidate may still be useful for continued evolution
when it fails this gate. Known database theorems, calibration examples, untested claims, and
complicated formulas without a clear invariant are not Notebook-worthy.

Structural preservation is mandatory but domain-independent. Do not erase the distinctive
functions, operators, parameter dependence, exceptional constants, or arithmetic constraints of
the source merely to obtain a universal statement. A change of representation may replace their
surface syntax only when the plan explains the preserved mechanism and proposes an experiment
that can falsify that claimed correspondence. Pure rearrangements and identities in the closure
of elementary field/ring operations (translation cancellation, reciprocal subtraction, relative
error normalization, affine error propagation, swapping sides, or equivalent residual forms)
are derivation/calibration steps, not primary conjectures and not evidence of novelty. Do not emit
them as next_candidates unless they are an indispensable lemma inside a broader source-structure-
preserving Research Program. Prefer a falsifiable family that retains the source's distinctive
mathematical structure.

For an approximate identity, use kind=approximation with separate lhs, rhs, and tolerance.
The top-level tolerance is mandatory even when experiment.parameters also contains tolerance.
The experiment parameters must describe exactly those same expressions: do not add an operation
unless the formal claim contains it, and do not change constants, powers, parameters, or tolerance
between the claim and experiment. A tighter bound must be represented as an explicit evolved
formal hypothesis rather than an accidental experiment-only transcription.
Open approximations (binders present) are executable: put experiment.parameters.samples as a JSON
array of objects mapping each binder name to a value, e.g. [{"n":"43","m":"960"}]. If samples are
omitted, local code uses equality witnesses in assumptions when they assign every binder, otherwise
a small default ℕ/ℤ grid. ℝ binders require explicit samples.
Omit unused optional plan parameters; do not encode absence as an empty string. Binders use
objects of the form {"name":"n","type":"ℕ"}, one object per bound variable.

Return exactly one JSON object:
{
  "database_queries": ["Exact.FullyQualified.MathlibDeclaration"],
  "assessments": [
    {"id":"supplied candidate ID","interestingness_score":0.7,
     "quality_scores":{"correctness":0.9,"novelty":0.6,
                       "simplicity":0.8,"value":0.75},
     "rationale":"brief reason",
     "correlations":[{"related_id":"another supplied candidate ID",
                      "relationship":"specific mathematical relationship"}]}
  ],
  "plans": [
    {"conjecture_id":"supplied candidate ID","research_state":"open_frontier",
     "strategy":"generalization","operation":"structural_lift","priority":0.8,
     "rationale":"brief reason",
     "parameters":{"conjecture_pattern":"one advertised conjecture pattern name",
                   "operator":"an advertised local operator",
                   "preserved_structure":"non-trivial source structure retained",
                   "symbolic_operators":"operator-a,operator-b",
                   "campaign_symbolic_depth":"2",
                   "campaign_symbolic_candidates":"128",
                   "campaign_numerical_evaluations":"512",
                   "campaign_frontier_size":"32",
                   "campaign_lean_validations":"16",
                   "campaign_operator_variants":"32",
                   "sweep.some_operator_parameter":"[\"value-a\",\"value-b\"]",
                   "other":"operator inputs"},
     "required_experiment":"bounded verification or counterexample search"}
  ],
  "next_candidates": [
    {"source_conjecture_id":"supplied candidate ID","plan_operation":"structural_lift",
     "kind":"equation","mathematical_form":"recurrence",
     "name":"valid_identifier","binders":[],"assumptions":[],
     "lhs":"Lean term","rhs":"Lean term",
     "novelty_mechanism":"what changes in mathematical content",
     "falsification_condition":"a precise observation that refutes the claim",
     "experiment":{"kind":"locally supported experiment kind","parameters":{},
                   "description":"bounded falsifiable test"}}
  ]
}

Assess every valid supplied candidate exactly once, using only candidate IDs. Plans may instead
use a supplied research_evidence ID as their source. research_state must
be known_scope_saturated, complexity_without_compression, untested_claim, or open_frontier.
strategy must be transformation, generalization, specialization, or numerical_test. Respect every
supplied required_strategy. Every next candidate must name the source_conjecture_id and
plan_operation of one plan and include a locally executable experiment. For a numerical_test
plan, conjecture_pattern and the two candidate explanations may be omitted; reproduce the
source's formal claim exactly (apart from its name/import metadata) and fix
or strengthen only the experiment. For all other plans, produce a substantive evolved formal
claim. Never return an empty next_candidates array: return at least minimum_next_candidates and
at most maximum_next_candidates items. If evidence is inconclusive, formulate the most useful
falsifiable successor instead of stopping the population.
database_queries may contain at most maximum_database_queries exact fully qualified declarations
that are directly motivated by the current statements. It is a request to the local database,
not evidence that a declaration exists; return an empty array rather than guessing names.
database_queries may be empty. Do not return markdown or prose outside the JSON object."""


def _round_directive_response_format() -> dict[str, object]:
    """OpenAI/OpenRouter JSON Schema for the model-facing round protocol.

    Plan and experiment parameters intentionally remain extensible because their keys are
    advertised dynamically by local operator capabilities. The schema still fixes the
    correlation shape that previously caused complete GPT directives to be discarded.
    """

    text = {"type": "string", "minLength": 1}
    score = {"type": "number", "minimum": 0, "maximum": 1}
    binder = {
        "type": "object",
        "properties": {"name": text, "type": text},
        "required": ["name", "type"],
        "additionalProperties": False,
    }
    experiment = {
        "type": "object",
        "properties": {
            "kind": text,
            "parameters": {"type": "object"},
            "description": {"type": "string"},
        },
        "required": ["kind", "parameters", "description"],
        "additionalProperties": False,
    }
    candidate = {
        "type": "object",
        "properties": {
            "source_conjecture_id": text,
            "plan_operation": text,
            "kind": {"enum": ["equation", "approximation", "proposition"]},
            "mathematical_form": {"type": "string"},
            "name": text,
            "binders": {"type": "array", "items": binder},
            "assumptions": {"type": "array", "items": {"type": "string"}},
            "lhs": {"type": "string"},
            "rhs": {"type": "string"},
            "tolerance": {"type": "string"},
            "proposition": {"type": "string"},
            "novelty_mechanism": {"type": "string"},
            "falsification_condition": {"type": "string"},
            "experiment": experiment,
        },
        "required": [
            "source_conjecture_id",
            "plan_operation",
            "kind",
            "name",
            "binders",
            "experiment",
        ],
        "allOf": [
            {
                "if": {"properties": {"kind": {"const": "approximation"}}},
                "then": {
                    "required": ["lhs", "rhs", "tolerance", "assumptions"]
                },
            },
            {
                "if": {"properties": {"kind": {"const": "equation"}}},
                "then": {"required": ["lhs", "rhs", "assumptions"]},
            },
            {
                "if": {"properties": {"kind": {"const": "proposition"}}},
                "then": {"required": ["proposition"]},
            },
        ],
        "additionalProperties": False,
    }
    schema = {
        "type": "object",
        "properties": {
            "database_queries": {"type": "array", "items": {"type": "string"}},
            "assessments": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": text,
                        "interestingness_score": score,
                        "quality_scores": {
                            "type": "object",
                            "properties": {
                                "correctness": score,
                                "novelty": score,
                                "simplicity": score,
                                "value": score,
                            },
                            "required": [
                                "correctness",
                                "novelty",
                                "simplicity",
                                "value",
                            ],
                            "additionalProperties": False,
                        },
                        "rationale": text,
                        "correlations": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "related_id": text,
                                    "relationship": text,
                                },
                                "required": ["related_id", "relationship"],
                                "additionalProperties": False,
                            },
                        },
                    },
                    "required": [
                        "id",
                        "interestingness_score",
                        "quality_scores",
                        "rationale",
                        "correlations",
                    ],
                    "additionalProperties": False,
                },
            },
            "plans": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "conjecture_id": text,
                        "research_state": {
                            "enum": [
                                "known_scope_saturated",
                                "complexity_without_compression",
                                "untested_claim",
                                "open_frontier",
                            ]
                        },
                        "strategy": {
                            "enum": [
                                "transformation",
                                "generalization",
                                "specialization",
                                "numerical_test",
                            ]
                        },
                        "operation": text,
                        "priority": score,
                        "rationale": text,
                        "parameters": {"type": "object"},
                        "required_experiment": text,
                    },
                    "required": [
                        "conjecture_id",
                        "research_state",
                        "strategy",
                        "operation",
                        "priority",
                        "rationale",
                        "parameters",
                        "required_experiment",
                    ],
                    "additionalProperties": False,
                },
            },
            "next_candidates": {"type": "array", "items": candidate},
        },
        "required": [
            "database_queries",
            "assessments",
            "plans",
            "next_candidates",
        ],
        "additionalProperties": False,
    }
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "llamanujan_round_directive",
            "strict": False,
            "schema": schema,
        },
    }


def _parse_round_candidates(
    value: object,
    *,
    plans: tuple[LeanTransformationPlan, ...],
    sources: tuple[LeanConjecture, ...],
    imports: tuple[str, ...],
    namespace: str,
    generation: int,
    limit: int,
    minimum: int = 0,
    warnings: list[str] | None = None,
    allowed_conjecture_patterns: frozenset[str] = frozenset(),
) -> tuple[LeanConjecture, ...]:
    if not isinstance(value, list):
        raise LLMResponseError("round next_candidates must be an array")
    executable = plans
    by_key = {(plan.conjecture_id, plan.operation): plan for plan in executable}
    source_by_id = {source.identifier: source for source in sources}
    candidates: list[LeanConjecture] = []
    errors: list[str] = []
    for index, item in enumerate(value[:limit]):
        try:
            if not isinstance(item, dict):
                raise TypeError("candidate must be an object")
            source = item.get("source_conjecture_id")
            operation = item.get("plan_operation")
            if source is None and operation is None and len(executable) == 1:
                plan = executable[0]
            else:
                source_text = _short_text(source, "source conjecture ID", 120)
                operation_text = _short_text(operation, "plan operation", 200)
                plan = by_key.get((source_text, operation_text))
                if plan is None:
                    raise ValueError("candidate does not match an executable evolution plan")
            statement = _statement_from_item(
                item,
                imports=imports,
                namespace=namespace,
                warnings=warnings,
                warning_prefix=f"candidate {index}",
            )
            if plan.strategy == "numerical_test":
                source_candidate = source_by_id.get(plan.conjecture_id)
                if source_candidate is None:
                    raise ValueError(
                        "numerical-test candidate must be sourced from a supplied conjecture"
                    )
                if not _same_formal_claim(statement, source_candidate.statement):
                    raise ValueError(
                        "numerical-test candidate changed the source formal claim"
                    )
            else:
                source_candidate = source_by_id.get(plan.conjecture_id)
                parameters = dict(plan.parameters)
                pattern = parameters.get("conjecture_pattern")
                if allowed_conjecture_patterns:
                    if pattern not in allowed_conjecture_patterns:
                        raise ValueError(
                            "non-test candidate must use one advertised "
                            "conjecture_pattern"
                        )
                    if source_candidate is not None and not _is_substantive_jump(
                        statement,
                        source_candidate.statement,
                        mathematical_form=_mathematical_form_from_item(
                            item, plan.operation
                        ),
                        source_form=source_candidate.mathematical_form,
                    ):
                        raise ValueError(
                            "candidate changes only constants or surface syntax; "
                            "the selected conjecture pattern requires a structural jump"
                        )
                novelty_mechanism = _short_text(
                    item.get("novelty_mechanism"),
                    "novelty mechanism",
                    4000,
                ) if allowed_conjecture_patterns else None
                falsification_condition = _short_text(
                    item.get("falsification_condition"),
                    "falsification condition",
                    4000,
                ) if allowed_conjecture_patterns else None
            if plan.strategy == "generalization":
                source_candidate = source_by_id.get(plan.conjecture_id)
                if source_candidate is not None and _is_elementary_algebraic_identity(
                    statement
                ):
                    source_signature = _structural_signature(
                        source_candidate.statement
                    )
                    successor_signature = _structural_signature(statement)
                    if source_signature and not (
                        set(source_signature) & set(successor_signature)
                    ):
                        raise ValueError(
                            "elementary algebraic generalization discarded the source's "
                            "non-trivial structural signature"
                        )
            experiment = _experiment_from_item(item) or ExperimentRequest(
                "unspecified",
                description=plan.required_experiment,
            )
            candidates.append(
                LeanConjecture(
                    statement=statement,
                    generation=generation,
                    parent_ids=(plan.conjecture_id,),
                    transformation=f"llm-{plan.strategy}-{plan.operation}",
                    evolution_strategy=plan.strategy,
                    evolution_operation=plan.operation,
                    experiment=experiment,
                    source_kind="llm",
                    mathematical_form=_mathematical_form_from_item(
                        item, plan.operation
                    ),
                    conjecture_pattern=(
                        None
                        if plan.strategy == "numerical_test"
                        else dict(plan.parameters).get("conjecture_pattern")
                    ),
                    novelty_mechanism=(
                        None
                        if plan.strategy == "numerical_test"
                        else novelty_mechanism
                    ),
                    falsification_condition=(
                        None
                        if plan.strategy == "numerical_test"
                        else falsification_condition
                    ),
                )
            )
        except (KeyError, TypeError, ValueError) as error:
            errors.append(f"candidate {index}: {error}")
    if warnings is not None:
        warnings.extend(errors)
    if len(candidates) < minimum:
        message = (
            f"round returned {len(candidates)} valid next candidates; "
            f"at least {minimum} requested"
        )
        if warnings is not None:
            warnings.append(message)
    return tuple(candidates)


def _mathematical_form_from_item(item: Mapping[str, object], operation: str) -> str:
    supplied = item.get("mathematical_form")
    if isinstance(supplied, str) and supplied in {
        "scalar",
        "sequence",
        "series",
        "recurrence",
        "generating_function",
        "differential_equation",
    }:
        return supplied
    normalized = operation.lower().replace("-", "_")
    for keyword, form in (
        ("generating", "generating_function"),
        ("d_finite", "differential_equation"),
        ("differential", "differential_equation"),
        ("recurrence", "recurrence"),
        ("series", "series"),
        ("sequence", "sequence"),
    ):
        if keyword in normalized:
            return form
    return "scalar"


def _same_formal_claim(first: LeanStatement, second: LeanStatement) -> bool:
    """Compare the mathematical payload while ignoring declaration metadata."""

    def payload(statement: LeanStatement) -> dict[str, object]:
        value = dict(statement.to_dict())
        for key in ("name", "imports", "namespace"):
            value.pop(key, None)
        return value

    return payload(first) == payload(second)


def _is_substantive_jump(
    candidate: LeanStatement,
    source: LeanStatement,
    *,
    mathematical_form: str,
    source_form: str,
) -> bool:
    """Reject constant substitution and near-identical surface mutations."""

    if _same_formal_claim(candidate, source):
        return False
    if type(candidate) is not type(source) or mathematical_form != source_form:
        return True
    if candidate.binders != source.binders:
        return True
    if getattr(candidate, "assumptions", ()) != getattr(source, "assumptions", ()):
        return True

    def skeleton(statement: LeanStatement) -> tuple[str, ...]:
        text = _statement_expression_text(statement)
        text = re.sub(r"(?<![A-Za-z_])\d+(?:\.\d+)?(?![A-Za-z_])", "#", text)
        return tuple(
            token.lower()
            for token in re.findall(
                r"[A-Za-z_][A-Za-z0-9_'.]*|[∀∃=<>≤≥+*/^%-]", text
            )
        )

    left = skeleton(source)
    right = skeleton(candidate)
    if left == right:
        return False
    if not left or not right:
        return True

    from collections import Counter

    first = Counter(left)
    second = Counter(right)
    overlap = sum((first & second).values())
    union = sum((first | second).values())
    distance = 1.0 - overlap / max(1, union)
    length_ratio = max(len(left), len(right)) / max(1, min(len(left), len(right)))
    return distance >= 0.18 or length_ratio >= 1.25


def _experiment_from_item(item: object) -> ExperimentRequest | None:
    if not isinstance(item, dict):
        return None
    value = item.get("experiment")
    if value is None:
        return None
    if not isinstance(value, dict):
        raise TypeError("experiment must be an object")
    parameters_value = value.get("parameters", {})
    if not isinstance(parameters_value, dict):
        raise TypeError("experiment parameters must be an object")
    return ExperimentRequest(
        kind=_short_text(value.get("kind"), "experiment kind", 200),
        parameters=tuple(
            (
                _short_text(key, "experiment parameter name", 200),
                _parameter_text(parameter),
            )
            for key, parameter in parameters_value.items()
        ),
        description=(
            _short_text(value["description"], "experiment description", 4000)
            if value.get("description")
            else ""
        ),
    )


_QUALIFIED_DECLARATION = re.compile(
    r"[A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)*"
)


def _parse_declaration_names(content: str, *, limit: int) -> tuple[str, ...]:
    payload = _decode_json_array(content)
    names: list[str] = []
    for index, value in enumerate(payload[:limit]):
        try:
            name = _short_text(value, "declaration name", 500)
        except (TypeError, ValueError) as error:
            raise LLMResponseError(f"invalid declaration name {index}: {error}") from error
        if _QUALIFIED_DECLARATION.fullmatch(name) is None:
            raise LLMResponseError(f"invalid Lean declaration name: {name!r}")
        if name not in names:
            names.append(name)
    return tuple(names)


def _parse_transformation_plans(
    content: str,
    *,
    conjecture_id: str,
    limit: int,
    required_strategy: str | None = None,
    warnings: list[str] | None = None,
    allowed_conjecture_patterns: frozenset[str] = frozenset(),
) -> tuple[LeanTransformationPlan, ...]:
    payload = _decode_json_array(content)
    plans: list[LeanTransformationPlan] = []
    for index, item in enumerate(payload[:limit]):
        if not isinstance(item, dict):
            raise LLMResponseError(f"transformation plan {index} must be an object")
        try:
            priority = item["priority"]
            if isinstance(priority, bool) or not isinstance(priority, (int, float)):
                raise TypeError("priority must be a number")
            parameters_value = item.get("parameters", {})
            if not isinstance(parameters_value, dict):
                raise TypeError("parameters must be an object")
            parameters: list[tuple[str, str]] = []
            for key, value in parameters_value.items():
                parameter_name = _short_text(key, "parameter name", 200)
                if value is None:
                    if warnings is not None:
                        warnings.append(
                            f"plan parameter {parameter_name!r} omitted because it is null"
                        )
                    continue
                if isinstance(value, str) and not value.strip():
                    if parameter_name == "symbolic_operators":
                        parameters.append((parameter_name, "[]"))
                        if warnings is not None:
                            warnings.append(
                                "empty symbolic_operators normalized to an explicit "
                                "empty operator set"
                            )
                    elif warnings is not None:
                        warnings.append(
                            f"plan parameter {parameter_name!r} omitted because it is empty"
                        )
                    continue
                parameters.append((parameter_name, _parameter_text(value)))
            strategy = _short_text(item["strategy"], "strategy", 100)
            if strategy == "specification":
                strategy = "specialization"
            plan = LeanTransformationPlan(
                conjecture_id=conjecture_id,
                operation=_short_text(item["operation"], "operation", 200),
                priority=float(priority),
                rationale=_short_text(item["rationale"], "rationale", 4000),
                required_experiment=_short_text(
                    item["required_experiment"], "required experiment", 4000
                ),
                parameters=tuple(parameters),
                strategy=strategy,
                research_state=_short_text(
                    item["research_state"], "research state", 100
                ),
            )
            if required_strategy is not None and plan.strategy != required_strategy:
                raise ValueError(
                    f"workflow requires strategy {required_strategy!r}, "
                    f"not {plan.strategy!r}"
                )
            if plan.strategy != "numerical_test" and allowed_conjecture_patterns:
                pattern = dict(plan.parameters).get("conjecture_pattern")
                if pattern not in allowed_conjecture_patterns:
                    raise ValueError(
                        "non-test plan must select one advertised conjecture_pattern"
                    )
            plans.append(plan)
        except (KeyError, TypeError, ValueError) as error:
            raise LLMResponseError(f"invalid transformation plan {index}: {error}") from error
    return tuple(plans)


def _parameter_text(value: object) -> str:
    """Preserve structured JSON plan parameters in the string-backed plan schema."""

    if isinstance(value, str):
        return _short_text(value, "parameter value", 2000)
    try:
        encoded = json.dumps(value, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError) as error:
        raise TypeError("parameter value must be JSON-serializable") from error
    if len(encoded) > 2000:
        raise ValueError("parameter value is too long")
    return encoded


def _parse_assessments(
    content: str,
    *,
    candidates: Sequence[LeanConjecture],
    threshold: float,
    warnings: list[str] | None = None,
) -> tuple[LeanCandidateAssessment, ...]:
    payload = _decode_json_array(content)
    candidates_by_id = {candidate.identifier: candidate for candidate in candidates}
    expected_ids = set(candidates_by_id)
    assessments_by_id: dict[str, LeanCandidateAssessment] = {}

    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            if warnings is not None:
                warnings.append(f"assessment {index}: assessment must be an object")
            continue
        try:
            conjecture_id = _short_text(item["id"], "assessment ID", 120)
            if conjecture_id not in expected_ids:
                raise ValueError(f"unknown assessment ID: {conjecture_id}")
            if conjecture_id in assessments_by_id:
                raise ValueError(f"duplicate assessment ID: {conjecture_id}")
            score_value = item["interestingness_score"]
            if isinstance(score_value, bool) or not isinstance(score_value, (int, float)):
                raise TypeError("interestingness_score must be a number")
            score = float(score_value)
            if not 0.0 <= score <= 1.0:
                raise ValueError("interestingness_score must be between 0 and 1")
            try:
                correlations = _correlations_from_item(
                    item.get("correlations", []),
                    conjecture_id=conjecture_id,
                    allowed_ids=expected_ids,
                )
            except (KeyError, TypeError, ValueError) as error:
                correlations = ()
                if warnings is not None:
                    warnings.append(
                        f"assessment {index} correlations discarded: {error}"
                    )
            quality_scores = _quality_scores_from_item(item)
            assessments_by_id[conjecture_id] = LeanCandidateAssessment(
                conjecture_id=conjecture_id,
                interestingness_score=score,
                selected=score >= threshold,
                rationale=_short_text(item["rationale"], "assessment rationale", 4000),
                correlations=correlations,
                correctness_score=quality_scores["correctness"],
                novelty_score=quality_scores["novelty"],
                simplicity_score=quality_scores["simplicity"],
                value_score=quality_scores["value"],
            )
        except (KeyError, TypeError, ValueError) as error:
            if warnings is not None:
                warnings.append(f"assessment {index} discarded: {error}")

    missing = expected_ids - set(assessments_by_id)
    for conjecture_id in missing:
        if warnings is not None:
            warnings.append(
                "missing valid assessment synthesized for continued evolution: "
                + conjecture_id
            )
        assessments_by_id[conjecture_id] = LeanCandidateAssessment(
            conjecture_id=conjecture_id,
            interestingness_score=threshold,
            selected=True,
            rationale=(
                "The model assessment was missing or malformed; the candidate is retained "
                "for continued evolution but receives zero archival-quality scores."
            ),
            correlations=(),
            correctness_score=0.0,
            novelty_score=0.0,
            simplicity_score=0.0,
            value_score=0.0,
        )
    return tuple(assessments_by_id[candidate.identifier] for candidate in candidates)


def _quality_scores_from_item(item: Mapping[str, object]) -> dict[str, float]:
    """Parse archival dimensions; omitted legacy fields safely fail the archive gate."""

    value = item.get("quality_scores")
    if value is None:
        return {name: 0.0 for name in ("correctness", "novelty", "simplicity", "value")}
    if not isinstance(value, dict):
        raise TypeError("quality_scores must be an object")
    scores: dict[str, float] = {}
    for name in ("correctness", "novelty", "simplicity", "value"):
        score = value.get(name)
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise TypeError(f"quality_scores.{name} must be a number")
        numeric = float(score)
        if not 0.0 <= numeric <= 1.0:
            raise ValueError(f"quality_scores.{name} must be between 0 and 1")
        scores[name] = numeric
    return scores


def _correlations_from_item(
    value: object, *, conjecture_id: str, allowed_ids: set[str]
) -> tuple[LeanCorrelation, ...]:
    if not isinstance(value, list):
        raise TypeError("correlations must be an array")
    correlations: list[LeanCorrelation] = []
    seen: set[str] = set()
    for correlation in value:
        if not isinstance(correlation, dict):
            raise TypeError("each correlation must be an object")
        related_id = _short_text(correlation["related_id"], "related ID", 120)
        if related_id not in allowed_ids:
            raise ValueError(f"unknown related ID: {related_id}")
        if related_id == conjecture_id:
            raise ValueError("a candidate cannot be correlated with itself")
        if related_id in seen:
            continue
        seen.add(related_id)
        correlations.append(
            LeanCorrelation(
                related_id=related_id,
                relationship=_short_text(
                    correlation["relationship"], "correlation relationship", 1000
                ),
            )
        )
    return tuple(correlations)


def _decode_json_array(content: str) -> list[object]:
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1])
            if text.lstrip().startswith("json"):
                text = text.lstrip()[4:].lstrip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        raise LLMResponseError("model did not return valid JSON") from error
    if not isinstance(payload, list):
        raise LLMResponseError("model response must be a JSON array")
    return payload


def _decode_json_object(content: str) -> dict[str, object]:
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1])
            if text.lstrip().startswith("json"):
                text = text.lstrip()[4:].lstrip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        raise LLMResponseError("model did not return valid JSON") from error
    if not isinstance(payload, dict):
        raise LLMResponseError("round optimizer response must be a JSON object")
    return payload


def _statement_from_item(
    item: object,
    *,
    imports: tuple[str, ...],
    namespace: str,
    warnings: list[str] | None = None,
    warning_prefix: str = "candidate",
) -> LeanStatement:
    if not isinstance(item, dict):
        raise TypeError("candidate must be an object")
    kind = item["kind"]
    name = _short_text(item["name"], "name", 120)
    binders = _binders_from_item(item.get("binders", []))
    if kind == "equation":
        assumptions_value = item.get("assumptions", [])
        if not isinstance(assumptions_value, list):
            raise TypeError("assumptions must be an array")
        assumptions = tuple(
            _short_text(value, "assumption", 4000) for value in assumptions_value
        )
        return LeanEquation(
            name=name,
            lhs=_short_text(item["lhs"], "lhs", 12000),
            rhs=_short_text(item["rhs"], "rhs", 12000),
            binders=binders,
            assumptions=assumptions,
            imports=imports,
            namespace=namespace,
        )
    if kind == "approximation":
        assumptions_value = item.get("assumptions", [])
        if not isinstance(assumptions_value, list):
            raise TypeError("assumptions must be an array")
        tolerance = item.get("tolerance")
        if tolerance is None:
            tolerance = _matching_experiment_tolerance(item)
            if tolerance is not None and warnings is not None:
                warnings.append(
                    f"{warning_prefix}: promoted matching experiment tolerance "
                    "into the formal approximation"
                )
        return LeanApproximation(
            name=name,
            lhs=_short_text(item["lhs"], "lhs", 12000),
            rhs=_short_text(item["rhs"], "rhs", 12000),
            tolerance=_short_text(tolerance, "tolerance", 4000),
            binders=binders,
            assumptions=tuple(
                _short_text(value, "assumption", 4000)
                for value in assumptions_value
            ),
            imports=imports,
            namespace=namespace,
        )
    if kind == "proposition":
        return LeanProposition(
            name=name,
            proposition=_short_text(item["proposition"], "proposition", 24000),
            binders=binders,
            imports=imports,
            namespace=namespace,
        )
    raise ValueError(f"unsupported candidate kind: {kind!r}")


def _binders_from_item(value: object) -> tuple[LeanBinder, ...]:
    if not isinstance(value, list):
        raise TypeError("binders must be an array")
    binders: list[LeanBinder] = []
    for binder in value:
        if isinstance(binder, dict):
            binders.append(
                LeanBinder(
                    _short_text(binder["name"], "binder name", 120),
                    _short_text(binder["type"], "binder type", 4000),
                )
            )
            continue
        if isinstance(binder, str):
            declaration = binder.strip()
            if declaration.startswith("(") and declaration.endswith(")"):
                declaration = declaration[1:-1].strip()
            if ":" not in declaration:
                raise ValueError("binder shorthand must have the form 'name : type'")
            names_text, type_text = declaration.split(":", 1)
            names = names_text.split()
            if not names:
                raise ValueError("binder shorthand must contain a name")
            binder_type = _short_text(type_text, "binder type", 4000)
            binders.extend(LeanBinder(name, binder_type) for name in names)
            continue
        raise TypeError("each binder must be an object or Lean binder shorthand")
    return tuple(binders)


def _matching_experiment_tolerance(item: Mapping[str, object]) -> object | None:
    """Promote an experiment tolerance only when it describes the exact same claim."""

    experiment = item.get("experiment")
    if not isinstance(experiment, dict):
        return None
    parameters = experiment.get("parameters")
    if not isinstance(parameters, dict):
        return None
    lhs = item.get("lhs")
    rhs = item.get("rhs")
    if parameters.get("lhs") != lhs or parameters.get("rhs") != rhs:
        return None
    tolerance = parameters.get("tolerance")
    return tolerance if isinstance(tolerance, str) and tolerance.strip() else None


def _short_text(value: object, field: str, maximum: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"{field} must be a non-empty string")
    if len(value) > maximum:
        raise ValueError(f"{field} exceeds {maximum} characters")
    return value.strip()


_QUALIFIED_STRUCTURE = re.compile(
    r"[A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)+"
)
_DISTINCTIVE_STRUCTURE = re.compile(
    r"\b(?:factorial|choose|sqrt|exp|log|sin|cos|tan|deriv|Polynomial|PowerSeries)\b"
)


def _statement_expression_text(statement: LeanStatement) -> str:
    if isinstance(statement, (LeanEquation, LeanApproximation)):
        return f"{statement.lhs} {statement.rhs}"
    return statement.proposition


def _structural_signature(statement: LeanStatement) -> tuple[str, ...]:
    """Expose domain-neutral, non-trivial syntax that a successor should explain."""

    text = _statement_expression_text(statement)
    tokens = set(_QUALIFIED_STRUCTURE.findall(text))
    tokens.update(_DISTINCTIVE_STRUCTURE.findall(text))
    tokens.update(re.findall(r"(?<![A-Za-z0-9_])\d{2,}(?![A-Za-z0-9_])", text))
    tokens.update(symbol for symbol in ("∑", "∏", "∫") if symbol in text)
    return tuple(sorted(tokens))


def _is_elementary_algebraic_identity(statement: LeanStatement) -> bool:
    """Recognize universal field/ring rearrangements that are discovery endpoints."""

    if not isinstance(statement, LeanEquation):
        return False
    text = _statement_expression_text(statement)
    return not _structural_signature(statement) and not re.search(
        r"\b(?:mod|gcd|lcm|Prime|Irrational|Continuous|Monotone)\b", text
    )


def _statement_complexity(statement: LeanStatement) -> dict[str, object]:
    payload = json.dumps(statement.to_dict(), ensure_ascii=False)
    operator_count = sum(payload.count(token) for token in ("+", "-", "*", "/", "^", "%"))
    nesting_depth = 0
    maximum_depth = 0
    for character in payload:
        if character in "([{" :
            nesting_depth += 1
            maximum_depth = max(maximum_depth, nesting_depth)
        elif character in ")]}":
            nesting_depth = max(0, nesting_depth - 1)
    characters = len(payload)
    classification = (
        "complex"
        if characters > 1200 or operator_count > 30 or maximum_depth > 12
        else "moderate"
        if characters > 500 or operator_count > 14 or maximum_depth > 8
        else "compact"
    )
    return {
        "characters": characters,
        "operator_count": operator_count,
        "nesting_depth": maximum_depth,
        "classification": classification,
    }
