from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from decimal import Decimal, localcontext
from fractions import Fraction
from math import gcd, lcm
from pathlib import Path
from typing import Literal, TypeAlias

from mpmath import identification, mp


ExactScalar: TypeAlias = int | Fraction
PatternStatus: TypeAlias = Literal["supported", "falsified", "insufficient-data"]


@dataclass(frozen=True)
class ParameterRange:
    """Discovery and unseen verification points for a one-parameter family."""

    discovery: tuple[int, ...]
    verification: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.discovery:
            raise ValueError("at least one discovery point is required")
        overlap = set(self.discovery) & set(self.verification)
        if overlap:
            raise ValueError(f"discovery and verification points overlap: {sorted(overlap)}")
        if len(set(self.discovery)) != len(self.discovery):
            raise ValueError("discovery points must be unique")
        if len(set(self.verification)) != len(self.verification):
            raise ValueError("verification points must be unique")

    @classmethod
    def consecutive(
        cls, *, start: int, discovery_stop: int, verification_stop: int
    ) -> ParameterRange:
        if discovery_stop < start:
            raise ValueError("discovery_stop must be at least start")
        if verification_stop < discovery_stop:
            raise ValueError("verification_stop must be at least discovery_stop")
        return cls(
            tuple(range(start, discovery_stop + 1)),
            tuple(range(discovery_stop + 1, verification_stop + 1)),
        )


@dataclass(frozen=True)
class ExactObservation:
    parameter: int
    value: Fraction

    def to_dict(self) -> dict[str, object]:
        return {
            "parameter": self.parameter,
            "value": _fraction_text(self.value),
        }


@dataclass(frozen=True)
class ExactDataset:
    family_name: str
    discovery: tuple[ExactObservation, ...]
    verification: tuple[ExactObservation, ...]

    def __post_init__(self) -> None:
        if not self.family_name.strip():
            raise ValueError("family_name must not be empty")

    def to_dict(self) -> dict[str, object]:
        return {
            "family_name": self.family_name,
            "discovery": [item.to_dict() for item in self.discovery],
            "verification": [item.to_dict() for item in self.verification],
        }


@dataclass(frozen=True)
class HighPrecisionObservation:
    parameter: int
    value: str
    precision: int


def run_mpmath_experiment(
    evaluator: Callable[[int], object],
    points: Sequence[int],
    *,
    precision: int = 100,
) -> tuple[HighPrecisionObservation, ...]:
    """Evaluate real or complex special-function objects using mpmath precision."""

    if precision < 20:
        raise ValueError("precision must be at least 20 decimal digits")
    with mp.workdps(precision):
        return tuple(
            HighPrecisionObservation(
                point,
                mp.nstr(evaluator(point), n=precision, strip_zeros=False),
                precision,
            )
            for point in points
        )


def run_exact_experiment(
    family_name: str,
    evaluator: Callable[[int], ExactScalar],
    parameters: ParameterRange,
) -> ExactDataset:
    """Evaluate a family exactly and preserve a strict discovery/verification split."""

    def observe(points: Sequence[int]) -> tuple[ExactObservation, ...]:
        return tuple(
            ExactObservation(parameter, Fraction(evaluator(parameter)))
            for parameter in points
        )

    return ExactDataset(
        family_name,
        observe(parameters.discovery),
        observe(parameters.verification),
    )


def run_high_precision_experiment(
    evaluator: Callable[[int], Decimal],
    points: Sequence[int],
    *,
    precision: int = 100,
) -> tuple[HighPrecisionObservation, ...]:
    """Evaluate Decimal-valued objects under an explicit precision policy."""

    if precision < 20:
        raise ValueError("precision must be at least 20 decimal digits")
    with localcontext() as context:
        context.prec = precision
        return tuple(
            HighPrecisionObservation(
                point,
                format(+evaluator(point), "f"),
                precision,
            )
            for point in points
        )


@dataclass(frozen=True)
class PatternCounterexample:
    parameter: int
    expected: str
    actual: str


@dataclass(frozen=True)
class PolynomialFormula:
    """A polynomial formula in ascending coefficient order."""

    family_name: str
    coefficients: tuple[Fraction, ...]
    variable: str = "n"

    @property
    def degree(self) -> int:
        return len(self.coefficients) - 1

    @property
    def identifier(self) -> str:
        payload = json.dumps(
            [self.family_name, [_fraction_text(item) for item in self.coefficients]]
        ).encode("utf-8")
        return "polynomial-" + hashlib.sha256(payload).hexdigest()[:20]

    def evaluate(self, parameter: int) -> Fraction:
        result = Fraction(0)
        for coefficient in reversed(self.coefficients):
            result = result * parameter + coefficient
        return result

    def render(self) -> str:
        terms: list[str] = []
        for power, coefficient in enumerate(self.coefficients):
            if not coefficient:
                continue
            terms.append(_format_polynomial_term(coefficient, power, self.variable))
        return " + ".join(terms).replace("+ -", "- ") or "0"

    def integer_form(self) -> tuple[int, tuple[int, ...]]:
        denominator = lcm(*(item.denominator for item in self.coefficients))
        return denominator, tuple(
            item.numerator * (denominator // item.denominator)
            for item in self.coefficients
        )

    def to_dict(self) -> dict[str, object]:
        denominator, integer_coefficients = self.integer_form()
        return {
            "kind": "polynomial",
            "id": self.identifier,
            "family_name": self.family_name,
            "variable": self.variable,
            "degree": self.degree,
            "coefficients": [_fraction_text(item) for item in self.coefficients],
            "formula": self.render(),
            "integer_form": {
                "lhs_multiplier": denominator,
                "rhs_coefficients": list(integer_coefficients),
            },
        }


@dataclass(frozen=True)
class PolynomialDiscovery:
    formula: PolynomialFormula | None
    status: PatternStatus
    discovery_samples: int
    verification_samples: int
    counterexample: PatternCounterexample | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "formula": self.formula.to_dict() if self.formula else None,
            "status": self.status,
            "discovery_samples": self.discovery_samples,
            "verification_samples": self.verification_samples,
            "counterexample": asdict(self.counterexample) if self.counterexample else None,
        }


def discover_polynomial(
    dataset: ExactDataset, *, max_degree: int = 8
) -> PolynomialDiscovery:
    """Find the lowest-degree polynomial fitting discovery data, then test holdouts."""

    if max_degree < 0:
        raise ValueError("max_degree must be non-negative")
    observations = dataset.discovery
    formula: PolynomialFormula | None = None
    for degree in range(min(max_degree, len(observations) - 1) + 1):
        sample = observations[: degree + 1]
        matrix = [
            [Fraction(item.parameter) ** power for power in range(degree + 1)]
            for item in sample
        ]
        coefficients = _solve_linear_system(
            matrix, [item.value for item in sample]
        )
        if coefficients is None:
            continue
        proposal = PolynomialFormula(dataset.family_name, coefficients)
        if all(proposal.evaluate(item.parameter) == item.value for item in observations):
            formula = proposal
            break
    if formula is None:
        return PolynomialDiscovery(None, "insufficient-data", len(observations), 0)

    checked = 0
    for item in dataset.verification:
        checked += 1
        expected = formula.evaluate(item.parameter)
        if expected != item.value:
            return PolynomialDiscovery(
                formula,
                "falsified",
                len(observations),
                checked,
                PatternCounterexample(
                    item.parameter,
                    _fraction_text(expected),
                    _fraction_text(item.value),
                ),
            )
    return PolynomialDiscovery(
        formula, "supported", len(observations), checked
    )


@dataclass(frozen=True)
class LinearRecurrence:
    family_name: str
    coefficients: tuple[Fraction, ...]

    @property
    def order(self) -> int:
        return len(self.coefficients)

    def predict(self, previous: Sequence[Fraction]) -> Fraction:
        if len(previous) != self.order:
            raise ValueError("previous values must match recurrence order")
        return sum(
            coefficient * value
            for coefficient, value in zip(self.coefficients, reversed(previous))
        )

    def render(self) -> str:
        terms = [
            f"({_fraction_text(coefficient)}) a(n-{offset})"
            for offset, coefficient in enumerate(self.coefficients, start=1)
            if coefficient
        ]
        return "a(n) = " + " + ".join(terms).replace("+ -", "- ")

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": "linear-recurrence",
            "family_name": self.family_name,
            "order": self.order,
            "coefficients": [_fraction_text(item) for item in self.coefficients],
            "formula": self.render(),
        }


@dataclass(frozen=True)
class RecurrenceDiscovery:
    recurrence: LinearRecurrence | None
    status: PatternStatus
    discovery_samples: int
    verification_samples: int
    counterexample: PatternCounterexample | None = None


def discover_linear_recurrence(
    dataset: ExactDataset, *, max_order: int = 8
) -> RecurrenceDiscovery:
    """Guess the smallest constant-coefficient linear recurrence and test holdouts."""

    if max_order < 1:
        raise ValueError("max_order must be positive")
    values = [item.value for item in dataset.discovery]
    recurrence: LinearRecurrence | None = None
    for order in range(1, min(max_order, len(values) // 2) + 1):
        matrix = [
            list(reversed(values[index - order : index]))
            for index in range(order, len(values))
        ]
        rhs = values[order:]
        coefficients = _solve_linear_system(matrix, rhs)
        if coefficients is None:
            continue
        proposal = LinearRecurrence(dataset.family_name, coefficients)
        if all(
            proposal.predict(values[index - order : index]) == values[index]
            for index in range(order, len(values))
        ):
            recurrence = proposal
            break
    if recurrence is None:
        return RecurrenceDiscovery(None, "insufficient-data", len(values), 0)

    history = list(values)
    checked = 0
    for item in dataset.verification:
        checked += 1
        expected = recurrence.predict(history[-recurrence.order :])
        if expected != item.value:
            return RecurrenceDiscovery(
                recurrence,
                "falsified",
                len(values),
                checked,
                PatternCounterexample(
                    item.parameter,
                    _fraction_text(expected),
                    _fraction_text(item.value),
                ),
            )
        history.append(item.value)
    return RecurrenceDiscovery(recurrence, "supported", len(values), checked)


@dataclass(frozen=True)
class IntegerRelation:
    coefficients: tuple[int, ...]
    residual: str

    def __post_init__(self) -> None:
        if not self.coefficients or not any(self.coefficients):
            raise ValueError("integer relation must be non-zero")


def find_integer_relation(
    values: Sequence[Decimal],
    *,
    max_coefficient: int = 20,
    tolerance: Decimal | None = None,
) -> IntegerRelation | None:
    """Bounded integer-relation search for small vectors of high-precision values.

    This exact bounded search is deterministic and useful for short relations. A
    production PSLQ/LLL backend can implement the same result contract.
    """

    if len(values) < 2:
        raise ValueError("at least two values are required")
    if len(values) > 5:
        raise ValueError("bounded relation search supports at most five values")
    if max_coefficient < 1:
        raise ValueError("max_coefficient must be positive")
    if not values[-1]:
        raise ValueError("last value must be non-zero")
    if tolerance is None:
        tolerance = Decimal(1).scaleb(-(max(20, abs(values[0].as_tuple().exponent)) - 5))

    best: tuple[Decimal, tuple[int, ...]] | None = None
    coefficient_range = range(-max_coefficient, max_coefficient + 1)
    for prefix in itertools.product(coefficient_range, repeat=len(values) - 1):
        if not any(prefix):
            continue
        partial = sum(
            (Decimal(coefficient) * value for coefficient, value in zip(prefix, values)),
            Decimal(0),
        )
        last = int((-partial / values[-1]).to_integral_value())
        if abs(last) > max_coefficient:
            continue
        coefficients = (*prefix, last)
        divisor = 0
        for coefficient in coefficients:
            divisor = gcd(divisor, abs(coefficient))
        if divisor > 1:
            coefficients = tuple(item // divisor for item in coefficients)
        first_nonzero = next(item for item in coefficients if item)
        if first_nonzero < 0:
            coefficients = tuple(-item for item in coefficients)
        residual = abs(
            sum(
                (
                    Decimal(coefficient) * value
                    for coefficient, value in zip(coefficients, values)
                ),
                Decimal(0),
            )
        )
        if residual <= tolerance and (best is None or residual < best[0]):
            best = residual, coefficients
    if best is None:
        return None
    return IntegerRelation(best[1], str(best[0]))


def find_pslq_relation(
    values: Sequence[object],
    *,
    precision: int = 100,
    tolerance_digits: int | None = None,
    max_coefficient: int = 10000,
    max_steps: int = 1000,
) -> IntegerRelation | None:
    """Find an integer relation with PSLQ at explicitly controlled precision."""

    if len(values) < 2:
        raise ValueError("at least two values are required")
    if precision < 20:
        raise ValueError("precision must be at least 20 decimal digits")
    if max_coefficient < 1 or max_steps < 1:
        raise ValueError("max_coefficient and max_steps must be positive")
    digits = tolerance_digits if tolerance_digits is not None else precision - 10
    if not 1 <= digits < precision:
        raise ValueError("tolerance_digits must be between 1 and precision - 1")
    with mp.workdps(precision):
        numbers = [mp.mpmathify(value) for value in values]
        relation = identification.pslq(
            mp,
            numbers,
            tol=mp.power(10, -digits),
            maxcoeff=max_coefficient,
            maxsteps=max_steps,
        )
        if relation is None:
            return None
        coefficients = tuple(int(item) for item in relation)
        divisor = 0
        for coefficient in coefficients:
            divisor = gcd(divisor, abs(coefficient))
        if divisor > 1:
            coefficients = tuple(item // divisor for item in coefficients)
        if next(item for item in coefficients if item) < 0:
            coefficients = tuple(-item for item in coefficients)
        residual = abs(mp.fsum(c * value for c, value in zip(coefficients, numbers)))
        return IntegerRelation(coefficients, mp.nstr(residual, n=20))


@dataclass(frozen=True)
class DiscoveryNode:
    id: str
    kind: str
    payload: dict[str, object]


@dataclass(frozen=True)
class DiscoveryEdge:
    source: str
    target: str
    operation: str
    metadata: dict[str, object] = field(default_factory=dict)


class DiscoveryGraph:
    """In-memory provenance graph for observations, patterns, and validations."""

    def __init__(self) -> None:
        self._nodes: dict[str, DiscoveryNode] = {}
        self._edges: list[DiscoveryEdge] = []

    @property
    def nodes(self) -> tuple[DiscoveryNode, ...]:
        return tuple(self._nodes.values())

    @property
    def edges(self) -> tuple[DiscoveryEdge, ...]:
        return tuple(self._edges)

    def add_node(self, kind: str, payload: dict[str, object], *, id: str | None = None) -> str:
        identifier = id or _content_id(kind, payload)
        self._nodes.setdefault(identifier, DiscoveryNode(identifier, kind, payload))
        return identifier

    def connect(
        self,
        source: str,
        target: str,
        operation: str,
        metadata: dict[str, object] | None = None,
    ) -> None:
        if source not in self._nodes or target not in self._nodes:
            raise ValueError("both discovery edge endpoints must exist")
        edge = DiscoveryEdge(source, target, operation, metadata or {})
        if edge not in self._edges:
            self._edges.append(edge)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "nodes": [asdict(item) for item in self.nodes],
            "edges": [asdict(item) for item in self.edges],
        }

    @classmethod
    def from_dict(cls, document: dict[str, object]) -> DiscoveryGraph:
        if document.get("schema_version") != 1:
            raise ValueError("unsupported discovery graph schema")
        nodes = document.get("nodes")
        edges = document.get("edges")
        if not isinstance(nodes, list) or not isinstance(edges, list):
            raise ValueError("invalid discovery graph document")
        graph = cls()
        for item in nodes:
            if not isinstance(item, dict):
                raise ValueError("invalid discovery graph node")
            payload = item.get("payload")
            if not isinstance(payload, dict):
                raise ValueError("invalid discovery graph node payload")
            graph.add_node(str(item["kind"]), payload, id=str(item["id"]))
        for item in edges:
            if not isinstance(item, dict) or not isinstance(item.get("metadata"), dict):
                raise ValueError("invalid discovery graph edge")
            graph.connect(
                str(item["source"]),
                str(item["target"]),
                str(item["operation"]),
                item["metadata"],
            )
        return graph

    @classmethod
    def load(cls, path: str | Path) -> DiscoveryGraph:
        source = Path(path)
        if not source.exists():
            return cls()
        with source.open(encoding="utf-8") as handle:
            document = json.load(handle)
        if not isinstance(document, dict):
            raise ValueError("invalid discovery graph document")
        return cls.from_dict(document)

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        temporary.replace(target)


def _solve_linear_system(
    matrix: Sequence[Sequence[Fraction]], rhs: Sequence[Fraction]
) -> tuple[Fraction, ...] | None:
    if len(matrix) != len(rhs) or not matrix:
        return None
    columns = len(matrix[0])
    if columns == 0 or any(len(row) != columns for row in matrix):
        return None
    augmented = [list(map(Fraction, row)) + [Fraction(value)] for row, value in zip(matrix, rhs)]
    pivot_row = 0
    pivots: list[int] = []
    for column in range(columns):
        pivot = next(
            (row for row in range(pivot_row, len(augmented)) if augmented[row][column]),
            None,
        )
        if pivot is None:
            continue
        augmented[pivot_row], augmented[pivot] = augmented[pivot], augmented[pivot_row]
        divisor = augmented[pivot_row][column]
        augmented[pivot_row] = [item / divisor for item in augmented[pivot_row]]
        for row in range(len(augmented)):
            if row == pivot_row:
                continue
            factor = augmented[row][column]
            if factor:
                augmented[row] = [
                    left - factor * right
                    for left, right in zip(augmented[row], augmented[pivot_row])
                ]
        pivots.append(column)
        pivot_row += 1
        if pivot_row == len(augmented):
            break
    if any(all(not item for item in row[:-1]) and row[-1] for row in augmented):
        return None
    if len(pivots) < columns:
        return None
    solution = [Fraction(0)] * columns
    for row, column in enumerate(pivots):
        solution[column] = augmented[row][-1]
    return tuple(solution)


def _fraction_text(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def _format_polynomial_term(coefficient: Fraction, power: int, variable: str) -> str:
    magnitude = abs(coefficient)
    coefficient_text = _fraction_text(magnitude)
    if power == 0:
        body = coefficient_text
    else:
        variable_text = variable if power == 1 else f"{variable}^{power}"
        body = variable_text if magnitude == 1 else f"({coefficient_text})*{variable_text}"
    return f"-{body}" if coefficient < 0 else body


def _content_id(kind: str, payload: dict[str, object]) -> str:
    encoded = json.dumps(
        {"kind": kind, "payload": payload}, ensure_ascii=False, sort_keys=True
    ).encode("utf-8")
    return f"{kind}-" + hashlib.sha256(encoded).hexdigest()[:20]
