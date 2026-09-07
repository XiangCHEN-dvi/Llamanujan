from __future__ import annotations

import itertools
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Literal, Protocol, TypeAlias

from .formal import LeanConfigurationError, LeanProject, LeanTimeoutError
from .lean_discovery import LeanConjecture, LeanEquation


NumericalEvidenceStatus: TypeAlias = Literal[
    "tested", "falsified", "inconclusive", "unsupported", "error"
]


@dataclass(frozen=True)
class SampleValue:
    """A display value and the corresponding trusted Lean literal."""

    display: str
    lean_term: str


@dataclass(frozen=True)
class SampleDomain:
    lean_type: str
    values: tuple[SampleValue, ...]


DEFAULT_SAMPLE_DOMAINS = (
    SampleDomain(
        "ℕ",
        tuple(SampleValue(str(value), f"({value} : ℕ)") for value in (0, 1, 2, 3, 5, 8)),
    ),
    SampleDomain(
        "Nat",
        tuple(SampleValue(str(value), f"({value} : Nat)") for value in (0, 1, 2, 3, 5, 8)),
    ),
    SampleDomain(
        "ℤ",
        tuple(SampleValue(str(value), f"({value} : ℤ)") for value in (-3, -1, 0, 1, 2, 5)),
    ),
    SampleDomain(
        "Int",
        tuple(SampleValue(str(value), f"({value} : Int)") for value in (-3, -1, 0, 1, 2, 5)),
    ),
    SampleDomain(
        "ℚ",
        (
            SampleValue("-2", "(-2 : ℚ)"),
            SampleValue("-1", "(-1 : ℚ)"),
            SampleValue("0", "(0 : ℚ)"),
            SampleValue("1/2", "((1 : ℚ) / 2)"),
            SampleValue("1", "(1 : ℚ)"),
            SampleValue("2", "(2 : ℚ)"),
        ),
    ),
    SampleDomain(
        "Rat",
        (
            SampleValue("-2", "(-2 : Rat)"),
            SampleValue("-1", "(-1 : Rat)"),
            SampleValue("0", "(0 : Rat)"),
            SampleValue("1/2", "((1 : Rat) / 2)"),
            SampleValue("1", "(1 : Rat)"),
            SampleValue("2", "(2 : Rat)"),
        ),
    ),
    SampleDomain(
        "Bool",
        (SampleValue("false", "false"), SampleValue("true", "true")),
    ),
)


@dataclass(frozen=True)
class ExperimentSpec:
    """Finite sampling policy for executable Lean equations."""

    max_samples: int = 64
    domains: tuple[SampleDomain, ...] = DEFAULT_SAMPLE_DOMAINS

    def __post_init__(self) -> None:
        if self.max_samples < 1:
            raise ValueError("max_samples must be positive")


@dataclass(frozen=True)
class NumericalEvidence:
    """Finite computational evidence; `tested` is deliberately not a proof status."""

    conjecture_id: str
    status: NumericalEvidenceStatus
    tested_samples: int
    applicable_samples: int | None = None
    counterexample: tuple[tuple[str, str], ...] = ()
    diagnostic: str = ""
    evaluator: str = "lean-decide"

    def __post_init__(self) -> None:
        if not self.conjecture_id.strip():
            raise ValueError("evidence conjecture ID must not be empty")
        if self.tested_samples < 0:
            raise ValueError("tested_samples must be non-negative")
        if self.applicable_samples is None:
            object.__setattr__(self, "applicable_samples", self.tested_samples)
        elif not 0 <= self.applicable_samples <= self.tested_samples:
            raise ValueError("applicable_samples must be between 0 and tested_samples")
        if self.status == "falsified" and not self.counterexample:
            raise ValueError("falsified evidence requires a counterexample")

    @property
    def is_counterexample(self) -> bool:
        return self.status == "falsified"

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["counterexample"] = dict(self.counterexample)
        return value


class NumericalEvaluator(Protocol):
    name: str

    def evaluate(self, conjecture: LeanConjecture) -> NumericalEvidence:
        ...


class LeanNumericalEvaluator:
    """Search finite counterexamples by compiling batched `decide` calls in Lean."""

    name = "lean-decide"
    _marker = "LLAMANUJAN_NUMERIC"

    def __init__(
        self,
        project: LeanProject | None = None,
        *,
        spec: ExperimentSpec = ExperimentSpec(),
    ) -> None:
        self.project = project or LeanProject()
        self.spec = spec
        self._domains = {domain.lean_type.strip(): domain for domain in spec.domains}

    def evaluate(self, conjecture: LeanConjecture) -> NumericalEvidence:
        statement = conjecture.statement
        if not isinstance(statement, LeanEquation):
            return self._unsupported(conjecture, "only LeanEquation is executable")

        domains = []
        for binder in statement.binders:
            domain = self._domains.get(binder.type.strip())
            if domain is None:
                return self._unsupported(
                    conjecture, f"no finite sample domain for binder type {binder.type!r}"
                )
            domains.append(domain.values)

        assignments = list(
            itertools.islice(itertools.product(*domains), self.spec.max_samples)
        )
        if not statement.binders:
            assignments = [()]
        source = self._render_source(statement, assignments)
        try:
            result = self.project.run_source(source, filename="NumericalExperiment.lean")
        except (LeanTimeoutError, LeanConfigurationError) as error:
            return NumericalEvidence(
                conjecture.identifier, "error", 0, diagnostic=str(error), evaluator=self.name
            )
        if not result.successful:
            return self._unsupported(conjecture, result.diagnostic[-6000:])

        outcomes: dict[int, tuple[bool, bool]] = {}
        pattern = re.compile(rf"^{self._marker} (\d+) (true|false) (true|false)$")
        for line in result.stdout.splitlines():
            match = pattern.fullmatch(line.strip())
            if match:
                outcomes[int(match.group(1))] = (
                    match.group(2) == "true",
                    match.group(3) == "true",
                )
        if len(outcomes) != len(assignments):
            return NumericalEvidence(
                conjecture.identifier,
                "error",
                len(outcomes),
                diagnostic="Lean numerical output was incomplete",
                evaluator=self.name,
            )
        applicable = 0
        for index, assignment in enumerate(assignments):
            assumptions_hold, equation_holds = outcomes[index]
            if assumptions_hold:
                applicable += 1
            if assumptions_hold and not equation_holds:
                counterexample = tuple(
                    (binder.name, value.display)
                    for binder, value in zip(statement.binders, assignment)
                )
                # A closed false equation has no binders, but still needs an explicit witness.
                if not counterexample:
                    counterexample = (("(closed statement)", "false"),)
                return NumericalEvidence(
                    conjecture.identifier,
                    "falsified",
                    index + 1,
                    applicable_samples=applicable,
                    counterexample=counterexample,
                    evaluator=self.name,
                )
        if not applicable:
            return NumericalEvidence(
                conjecture.identifier,
                "inconclusive",
                len(assignments),
                applicable_samples=0,
                diagnostic="no sampled assignment satisfied the assumptions",
                evaluator=self.name,
            )
        return NumericalEvidence(
            conjecture.identifier,
            "tested",
            len(assignments),
            applicable_samples=applicable,
            evaluator=self.name,
        )

    def _render_source(
        self,
        statement: LeanEquation,
        assignments: Sequence[Sequence[SampleValue]],
    ) -> str:
        imports = "\n".join(f"import {module}" for module in statement.imports)
        binders = " ".join(binder.render() for binder in statement.binders)
        assumptions = " ∧ ".join(f"({item})" for item in statement.assumptions) or "True"
        equation = f"({statement.lhs}) = ({statement.rhs})"

        def predicate(proposition: str) -> str:
            return f"(fun {binders} => {proposition})" if binders else f"({proposition})"

        lines = [imports, ""]
        for index, assignment in enumerate(assignments):
            arguments = [value.lean_term for value in assignment]
            assumption_application = " ".join([predicate(assumptions), *arguments])
            equation_application = " ".join([predicate(equation), *arguments])
            lines.append(
                f'#eval if decide ({assumption_application}) then '
                f'if decide ({equation_application}) then '
                f'IO.println "{self._marker} {index} true true" else '
                f'IO.println "{self._marker} {index} true false" else '
                f'IO.println "{self._marker} {index} false true"'
            )
        return "\n".join(lines) + "\n"

    def _unsupported(self, conjecture: LeanConjecture, diagnostic: str) -> NumericalEvidence:
        return NumericalEvidence(
            conjecture.identifier,
            "unsupported",
            0,
            diagnostic=diagnostic,
            evaluator=self.name,
        )


def evidence_by_conjecture(
    evidence: Sequence[NumericalEvidence],
) -> Mapping[str, tuple[NumericalEvidence, ...]]:
    grouped: dict[str, list[NumericalEvidence]] = {}
    for item in evidence:
        grouped.setdefault(item.conjecture_id, []).append(item)
    return {key: tuple(value) for key, value in grouped.items()}
