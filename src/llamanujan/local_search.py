from __future__ import annotations

import hashlib
import itertools
import json
from collections import Counter, defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from .lean_discovery import (
    LeanConjecture,
    LeanTransformation,
    LeanTransformationPlan,
)
from .lean_experiments import NumericalEvaluator, NumericalEvidence
from .research_evidence import ResearchEvidence


@dataclass(frozen=True)
class LocalSearchBudget:
    """Hard limits for one model-directed, locally executed search campaign."""

    symbolic_depth: int = 2
    symbolic_candidates: int = 128
    numerical_evaluations: int = 512
    frontier_size: int = 32
    lean_validations: int = 16
    operator_variants: int = 32

    def __post_init__(self) -> None:
        for name, value in self.to_dict().items():
            if value < 1:
                raise ValueError(f"local search {name} must be positive")

    def to_dict(self) -> dict[str, int]:
        return {
            "symbolic_depth": self.symbolic_depth,
            "symbolic_candidates": self.symbolic_candidates,
            "numerical_evaluations": self.numerical_evaluations,
            "frontier_size": self.frontier_size,
            "lean_validations": self.lean_validations,
            "operator_variants": self.operator_variants,
        }


@dataclass(frozen=True)
class LocalResearchProgram:
    """An executable local interpretation of an LLM transformation plan."""

    source_id: str
    strategy: str
    operation: str
    # None means use the campaign's default library; () explicitly means none.
    symbolic_operators: tuple[str, ...] | None
    budget: LocalSearchBudget

    def to_dict(self) -> dict[str, object]:
        return {
            "source_id": self.source_id,
            "strategy": self.strategy,
            "operation": self.operation,
            "symbolic_operators": (
                None
                if self.symbolic_operators is None
                else list(self.symbolic_operators)
            ),
            "budget": self.budget.to_dict(),
        }


@dataclass(frozen=True)
class LocalSearchResult:
    programs: tuple[LocalResearchProgram, ...]
    generated: tuple[LeanConjecture, ...]
    frontier: tuple[LeanConjecture, ...]
    numerical_evidence: tuple[NumericalEvidence, ...]
    layer_sizes: tuple[int, ...]
    budget: LocalSearchBudget


class LocalSearchCampaign:
    """Run a bounded symbolic--numerical inner loop without model calls.

    Every symbolic layer is tested before it is allowed to reproduce. Numerical
    counterexamples stop a branch immediately; supported and proof-carrying views
    compete for a transformation-diverse frontier. Lean is deliberately left to
    the caller and receives only ``result.frontier``.
    """

    def __init__(
        self,
        transformations: Sequence[LeanTransformation],
        evaluators: Sequence[NumericalEvaluator],
        *,
        maximum_budget: LocalSearchBudget,
    ) -> None:
        self.transformations = tuple(transformations)
        self.evaluators = tuple(evaluators)
        self.maximum_budget = maximum_budget

    def run(
        self,
        seeds: Sequence[LeanConjecture],
        plans: Sequence[LeanTransformationPlan],
        *,
        generation: int,
        excluded_ids: set[str],
    ) -> LocalSearchResult:
        programs = compile_research_programs(
            plans,
            transformations=self.transformations,
            maximum_budget=self.maximum_budget,
        )
        budget = _combined_budget(programs, self.maximum_budget)
        transformations_by_name = {item.name: item for item in self.transformations}
        seen = set(excluded_ids)
        seen.update(item.identifier for item in seeds)
        layer_frontier: list[tuple[LeanConjecture, LocalResearchProgram]] = []
        for program in programs:
            matching_seeds = [
                item for item in seeds if item.identifier == program.source_id
            ]
            if not matching_seeds:
                # Evidence-sourced and bootstrap programs do not name a population
                # candidate, so they explore every currently surviving seed.
                matching_seeds = list(seeds)
            layer_frontier.extend((item, program) for item in matching_seeds)
        generated: list[LeanConjecture] = []
        surviving: list[LeanConjecture] = []
        evidence: list[NumericalEvidence] = []
        evidence_calls = 0
        layer_sizes: list[int] = []

        for _ in range(budget.symbolic_depth):
            layer: list[LeanConjecture] = []
            program_by_candidate: dict[str, LocalResearchProgram] = {}
            for conjecture, program in layer_frontier:
                names = (
                    tuple(transformations_by_name)
                    if program.symbolic_operators is None
                    else program.symbolic_operators
                )
                transformations = tuple(
                    transformations_by_name[name]
                    for name in names
                    if name in transformations_by_name
                )
                for transformation in transformations:
                    for variation in transformation.apply(conjecture):
                        adjusted = replace(variation, generation=generation)
                        if adjusted.identifier in seen:
                            continue
                        seen.add(adjusted.identifier)
                        layer.append(adjusted)
                        program_by_candidate[adjusted.identifier] = program
                        generated.append(adjusted)
                        if len(generated) >= budget.symbolic_candidates:
                            break
                    if len(generated) >= budget.symbolic_candidates:
                        break
                if len(generated) >= budget.symbolic_candidates:
                    break

            if not layer:
                break
            layer_sizes.append(len(layer))
            layer_evidence: list[NumericalEvidence] = []
            for candidate in layer:
                for evaluator in self.evaluators:
                    if evidence_calls >= budget.numerical_evaluations:
                        break
                    evaluator_name = getattr(
                        evaluator, "name", type(evaluator).__name__
                    )
                    try:
                        item = evaluator.evaluate(candidate)
                    except Exception as error:
                        item = NumericalEvidence(
                            candidate.identifier,
                            "error",
                            0,
                            diagnostic=str(error),
                            evaluator=evaluator_name,
                        )
                    layer_evidence.append(item)
                    evidence.append(item)
                    evidence_calls += 1
                if evidence_calls >= budget.numerical_evaluations:
                    break

            selected_layer = _diverse_frontier(
                layer,
                layer_evidence,
                limit=budget.frontier_size,
            )
            layer_frontier = [
                (item, program_by_candidate[item.identifier])
                for item in selected_layer
            ]
            surviving.extend(selected_layer)
            if len(generated) >= budget.symbolic_candidates:
                break

        lean_frontier = _diverse_frontier(
            surviving,
            evidence,
            limit=budget.lean_validations,
        )
        return LocalSearchResult(
            programs=programs,
            generated=tuple(generated),
            frontier=tuple(lean_frontier),
            numerical_evidence=tuple(evidence),
            layer_sizes=tuple(layer_sizes),
            budget=budget,
        )


def compile_research_programs(
    plans: Sequence[LeanTransformationPlan],
    *,
    transformations: Sequence[LeanTransformation],
    maximum_budget: LocalSearchBudget,
) -> tuple[LocalResearchProgram, ...]:
    available = {item.name for item in transformations}
    if not plans:
        return (
            LocalResearchProgram(
                source_id="bootstrap-population",
                strategy="transformation",
                operation="generic-symbolic-closure",
                symbolic_operators=tuple(sorted(available)),
                budget=maximum_budget,
            ),
        )
    programs = []
    for plan in plans:
        parameters = dict(plan.parameters)
        selected = None
        if "symbolic_operators" in parameters:
            requested = _parse_operator_names(parameters["symbolic_operators"])
            selected = tuple(name for name in requested if name in available)
        programs.append(
            LocalResearchProgram(
                source_id=plan.conjecture_id,
                strategy=plan.strategy,
                operation=plan.operation,
                symbolic_operators=selected,
                budget=LocalSearchBudget(
                    symbolic_depth=_bounded_parameter(
                        parameters,
                        "campaign_symbolic_depth",
                        maximum_budget.symbolic_depth,
                        maximum_budget.symbolic_depth,
                    ),
                    symbolic_candidates=_bounded_parameter(
                        parameters,
                        "campaign_symbolic_candidates",
                        maximum_budget.symbolic_candidates,
                        maximum_budget.symbolic_candidates,
                    ),
                    numerical_evaluations=_bounded_parameter(
                        parameters,
                        "campaign_numerical_evaluations",
                        maximum_budget.numerical_evaluations,
                        maximum_budget.numerical_evaluations,
                    ),
                    frontier_size=_bounded_parameter(
                        parameters,
                        "campaign_frontier_size",
                        maximum_budget.frontier_size,
                        maximum_budget.frontier_size,
                    ),
                    lean_validations=_bounded_parameter(
                        parameters,
                        "campaign_lean_validations",
                        maximum_budget.lean_validations,
                        maximum_budget.lean_validations,
                    ),
                    operator_variants=_bounded_parameter(
                        parameters,
                        "campaign_operator_variants",
                        maximum_budget.operator_variants,
                        maximum_budget.operator_variants,
                    ),
                ),
            )
        )
    return tuple(programs)


def expand_plan_sweeps(
    plan: LeanTransformationPlan,
    *,
    limit: int,
) -> tuple[LeanTransformationPlan, ...]:
    """Expand generic ``sweep.<parameter>`` arrays into concrete local plans."""

    parameters = dict(plan.parameters)
    sweeps: list[tuple[str, tuple[str, ...]]] = []
    for key in sorted(parameters):
        if not key.startswith("sweep."):
            continue
        target = key.removeprefix("sweep.").strip()
        if not target:
            continue
        values = _parse_sweep_values(parameters[key])
        if values:
            sweeps.append((target, values))
    base = {
        key: value
        for key, value in parameters.items()
        if not key.startswith("sweep.")
    }
    if not sweeps:
        return (replace(plan, parameters=tuple(base.items())),)

    variants: list[LeanTransformationPlan] = []
    names = [name for name, _ in sweeps]
    spaces = [values for _, values in sweeps]
    for combination in itertools.product(*spaces):
        concrete = dict(base)
        concrete.update(zip(names, combination))
        variants.append(replace(plan, parameters=tuple(concrete.items())))
        if len(variants) >= limit:
            break
    return tuple(variants)


def campaign_evidence(
    result: LocalSearchResult,
    *,
    generation: int,
    elaborated: Sequence[LeanConjecture],
    invalid: Sequence[LeanConjecture],
    operator_evidence: Sequence[ResearchEvidence],
) -> ResearchEvidence:
    statuses = Counter(item.status for item in result.numerical_evidence)
    operations = Counter(item.transformation for item in result.generated)
    samples = sum(item.tested_samples for item in result.numerical_evidence)
    payload: dict[str, object] = {
        "programs": [item.to_dict() for item in result.programs],
        "budget": result.budget.to_dict(),
        "symbolic_generated": len(result.generated),
        "symbolic_layers": list(result.layer_sizes),
        "transformations": dict(operations),
        "numerical_evaluator_calls": len(result.numerical_evidence),
        "numerical_samples": samples,
        "numerical_statuses": dict(statuses),
        "frontier_size": len(result.frontier),
        "lean_elaborated": len(elaborated),
        "lean_invalid": len(invalid),
        "operator_runs": len(operator_evidence),
        "operator_statuses": dict(Counter(item.status for item in operator_evidence)),
        "operator_results": [
            {
                "id": item.id,
                "kind": item.kind,
                "status": item.status,
                "summary": item.summary[:800],
            }
            for item in operator_evidence[:32]
        ],
        "best_survivors": [
            {
                "id": item.identifier,
                "transformation": item.transformation,
                "statement": item.statement.to_dict(),
                "formal_validation": item.formal_validation,
                "numerical_evidence": [
                    evidence.to_dict()
                    for evidence in result.numerical_evidence
                    if evidence.conjecture_id == item.identifier
                ][:4],
            }
            for item in elaborated[:10]
        ],
    }
    digest = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    return ResearchEvidence(
        id=f"local-search-campaign-{digest}",
        kind="local-search-campaign",
        summary=(
            f"Local campaign generated {len(result.generated)} symbolic variants, "
            f"ran {len(result.numerical_evidence)} evaluator calls over {samples} "
            f"samples, retained {len(result.frontier)} frontier candidates, and "
            f"Lean-elaborated {len(elaborated)} ({len(invalid)} invalid)."
        ),
        source="local-search-campaign",
        generation=generation,
        payload=payload,
        status="supported" if elaborated or any(
            item.status == "supported" for item in operator_evidence
        ) else "insufficient-data",
    )


def _combined_budget(
    programs: Sequence[LocalResearchProgram], maximum: LocalSearchBudget
) -> LocalSearchBudget:
    if not programs:
        return maximum
    return LocalSearchBudget(
        **{
            name: min(maximum.to_dict()[name], max(
                program.budget.to_dict()[name] for program in programs
            ))
            for name in maximum.to_dict()
        }
    )


def _diverse_frontier(
    candidates: Sequence[LeanConjecture],
    evidence: Sequence[NumericalEvidence],
    *,
    limit: int,
) -> list[LeanConjecture]:
    if not candidates:
        return []
    by_id: dict[str, list[NumericalEvidence]] = defaultdict(list)
    for item in evidence:
        by_id[item.conjecture_id].append(item)

    def score(candidate: LeanConjecture) -> tuple[int, int, int, str]:
        statuses = {item.status for item in by_id.get(candidate.identifier, ())}
        if "falsified" in statuses:
            support = -100
        elif "tested" in statuses:
            support = 100
        elif candidate.derivation is not None or candidate.formal_rule is not None:
            support = 30
        elif not statuses:
            support = 10
        else:
            # Unsupported/error-only variants neither falsify nor support a new
            # claim, but they should not consume the scarce Lean frontier unless
            # they carry an independently checkable formal derivation.
            support = -100
        complexity = len(json.dumps(candidate.statement.to_dict(), ensure_ascii=False))
        return (support, int(candidate.derivation is not None), -complexity, candidate.identifier)

    eligible = [item for item in candidates if score(item)[0] > -100]
    groups: dict[tuple[str, str], deque[LeanConjecture]] = defaultdict(deque)
    for item in sorted(eligible, key=score, reverse=True):
        groups[(item.transformation, item.mathematical_form)].append(item)
    queues = deque(groups[key] for key in sorted(groups))
    selected: list[LeanConjecture] = []
    while queues and len(selected) < limit:
        queue = queues.popleft()
        selected.append(queue.popleft())
        if queue:
            queues.append(queue)
    return selected


def _parse_operator_names(value: str) -> tuple[str, ...]:
    if not value.strip():
        return ()
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError:
        decoded = None
    if isinstance(decoded, list) and all(isinstance(item, str) for item in decoded):
        return tuple(dict.fromkeys(item.strip() for item in decoded if item.strip()))
    return tuple(dict.fromkeys(item.strip() for item in value.split(",") if item.strip()))


def _parse_sweep_values(value: str) -> tuple[str, ...]:
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError:
        decoded = None
    if isinstance(decoded, list):
        values = tuple(str(item) for item in decoded if str(item).strip())
    else:
        values = tuple(item.strip() for item in value.split(",") if item.strip())
    return tuple(dict.fromkeys(values))


def _bounded_parameter(
    parameters: Mapping[str, str], name: str, default: int, maximum: int
) -> int:
    try:
        value = int(parameters.get(name, default))
    except (TypeError, ValueError):
        return default
    return max(1, min(value, maximum))
