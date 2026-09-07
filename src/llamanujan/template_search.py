from __future__ import annotations

import hashlib
import itertools
import json
import math
from dataclasses import dataclass
from fractions import Fraction
from math import gcd, lcm
from typing import Iterable, Mapping, Sequence

from mpmath import mp

from .lean_discovery import LeanTransformationPlan
from .pattern_discovery import find_pslq_relation
from .research_evidence import ResearchEvidence
from .structural_discovery import (
    ExactTermEvaluator,
    discover_d_finite_equation,
    discover_p_recursive,
    rational_generating_function,
)


def _fraction_text(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def _parse_fraction(value: object) -> Fraction:
    if isinstance(value, bool):
        raise ValueError("booleans are not rational numbers")
    if isinstance(value, (int, str)):
        return Fraction(value)
    if isinstance(value, float):
        return Fraction(str(value))
    raise ValueError(f"unsupported rational value: {value!r}")


def _normalize(vector: Sequence[Fraction]) -> tuple[Fraction, ...]:
    denominator = lcm(*(item.denominator for item in vector))
    integers = [item.numerator * (denominator // item.denominator) for item in vector]
    divisor = 0
    for item in integers:
        divisor = gcd(divisor, abs(item))
    if divisor:
        integers = [item // divisor for item in integers]
    first = next((item for item in integers if item), 1)
    if first < 0:
        integers = [-item for item in integers]
    return tuple(Fraction(item) for item in integers)


def _nullspace(matrix: Sequence[Sequence[Fraction]]) -> list[tuple[Fraction, ...]]:
    if not matrix:
        return []
    reduced = [list(row) for row in matrix]
    columns = len(reduced[0])
    if columns == 0 or any(len(row) != columns for row in reduced):
        return []
    pivots: list[int] = []
    pivot_row = 0
    for column in range(columns):
        selected = next(
            (row for row in range(pivot_row, len(reduced)) if reduced[row][column]),
            None,
        )
        if selected is None:
            continue
        reduced[pivot_row], reduced[selected] = reduced[selected], reduced[pivot_row]
        pivot = reduced[pivot_row][column]
        reduced[pivot_row] = [item / pivot for item in reduced[pivot_row]]
        for row in range(len(reduced)):
            if row == pivot_row or not reduced[row][column]:
                continue
            scale = reduced[row][column]
            reduced[row] = [
                left - scale * right
                for left, right in zip(reduced[row], reduced[pivot_row])
            ]
        pivots.append(column)
        pivot_row += 1
        if pivot_row == len(reduced):
            break
    free = [column for column in range(columns) if column not in pivots]
    basis: list[tuple[Fraction, ...]] = []
    for free_column in free:
        vector = [Fraction(0)] * columns
        vector[free_column] = Fraction(1)
        for row, pivot_column in reversed(list(enumerate(pivots))):
            vector[pivot_column] = -sum(
                reduced[row][column] * vector[column]
                for column in free
            )
        basis.append(tuple(vector))
    return basis


def _convolve(
    left: Sequence[Fraction], right: Sequence[Fraction], terms: int
) -> tuple[Fraction, ...]:
    result = [Fraction(0)] * terms
    for i, a in enumerate(left[:terms]):
        if not a:
            continue
        for j, b in enumerate(right[: terms - i]):
            result[i + j] += a * b
    return tuple(result)


@dataclass(frozen=True)
class AlgebraicGeneratingRelation:
    """A polynomial relation P(x, F(x)) = 0."""

    coefficients: tuple[tuple[Fraction, ...], ...]

    @property
    def degree_x(self) -> int:
        return len(self.coefficients[0]) - 1

    @property
    def degree_y(self) -> int:
        return len(self.coefficients) - 1

    def render(self) -> str:
        terms: list[str] = []
        for y_power, row in enumerate(self.coefficients):
            for x_power, coefficient in enumerate(row):
                if not coefficient:
                    continue
                factors = [f"({_fraction_text(coefficient)})"]
                if x_power:
                    factors.append("x" if x_power == 1 else f"x^{x_power}")
                if y_power:
                    factors.append("F(x)" if y_power == 1 else f"F(x)^{y_power}")
                terms.append("*".join(factors))
        return " + ".join(terms).replace("+ (-", "- (") + " = 0"

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": "algebraic-generating-function",
            "degree_x": self.degree_x,
            "degree_y": self.degree_y,
            "coefficients": [
                [_fraction_text(item) for item in row] for row in self.coefficients
            ],
            "formula": self.render(),
        }


def discover_algebraic_generating_function(
    coefficients: Sequence[Fraction],
    *,
    discovery_terms: int,
    max_degree_x: int = 4,
    max_degree_y: int = 3,
) -> AlgebraicGeneratingRelation | None:
    """Find a lowest-complexity P(x,F)=0 and verify unused coefficients."""

    if discovery_terms > len(coefficients):
        raise ValueError("discovery_terms exceeds coefficient count")
    if max_degree_x < 0 or max_degree_y < 1:
        raise ValueError("invalid algebraic generating-function degree bound")
    total = len(coefficients)
    one = (Fraction(1),) + (Fraction(0),) * (total - 1)
    powers = [one]
    for _ in range(max_degree_y):
        powers.append(_convolve(powers[-1], coefficients, total))

    shapes = sorted(
        (
            ((dx + 1) * (dy + 1), dx + dy, dx, dy)
            for dy in range(1, max_degree_y + 1)
            for dx in range(max_degree_x + 1)
        )
    )
    for unknowns, _, degree_x, degree_y in shapes:
        if discovery_terms < unknowns + 2:
            continue
        columns = [
            tuple(
                Fraction(0) if power < x_power else powers[y_power][power - x_power]
                for power in range(total)
            )
            for y_power in range(degree_y + 1)
            for x_power in range(degree_x + 1)
        ]
        matrix = [
            [column[power] for column in columns]
            for power in range(discovery_terms)
        ]
        basis = _nullspace(matrix)
        if len(basis) != 1:
            continue
        vector = _normalize(basis[0])
        if not any(vector[(degree_x + 1) :]):
            continue
        if any(
            sum(value * column[power] for value, column in zip(vector, columns))
            for power in range(total)
        ):
            continue
        rows = tuple(
            tuple(
                vector[y_power * (degree_x + 1) + x_power]
                for x_power in range(degree_x + 1)
            )
            for y_power in range(degree_y + 1)
        )
        return AlgebraicGeneratingRelation(rows)
    return None


@dataclass(frozen=True)
class HypergeometricRatio:
    """A first-order relation Q(n)a(n+1)=P(n)a(n)."""

    numerator: tuple[Fraction, ...]
    denominator: tuple[Fraction, ...]

    def residual(self, values: Sequence[Fraction], n: int) -> Fraction:
        return _poly(self.denominator, n) * values[n + 1] - _poly(self.numerator, n) * values[n]

    def render(self) -> str:
        return f"({_render_poly(self.denominator)})*a(n+1) = ({_render_poly(self.numerator)})*a(n)"

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": "hypergeometric-ratio",
            "numerator_coefficients": [_fraction_text(item) for item in self.numerator],
            "denominator_coefficients": [_fraction_text(item) for item in self.denominator],
            "formula": self.render(),
        }


def discover_hypergeometric_ratio(
    values: Sequence[Fraction],
    *,
    discovery_terms: int,
    max_numerator_degree: int = 4,
    max_denominator_degree: int = 4,
    parameter_start: int = 0,
) -> HypergeometricRatio | None:
    """Recover a rational consecutive-term ratio without dividing by sequence terms."""

    if discovery_terms >= len(values):
        raise ValueError("at least one verification term is required")
    shapes = sorted(
        (
            (dp + dq, (dp + 1) + (dq + 1), dp, dq)
            for dp in range(max_numerator_degree + 1)
            for dq in range(max_denominator_degree + 1)
        )
    )
    for _, unknowns, degree_p, degree_q in shapes:
        transitions = discovery_terms - 1
        if transitions < unknowns + 2:
            continue
        matrix = []
        for offset in range(transitions):
            n = Fraction(parameter_start + offset)
            matrix.append(
                [-(n**power) * values[offset] for power in range(degree_p + 1)]
                + [(n**power) * values[offset + 1] for power in range(degree_q + 1)]
            )
        basis = _nullspace(matrix)
        if len(basis) != 1:
            continue
        vector = _normalize(basis[0])
        numerator = vector[: degree_p + 1]
        denominator = vector[degree_p + 1 :]
        if not any(numerator) or not any(denominator):
            continue
        relation = HypergeometricRatio(numerator, denominator)
        if all(relation.residual(values, n) == 0 for n in range(len(values) - 1)):
            return relation
    return None


def _poly(coefficients: Sequence[Fraction], value: int) -> Fraction:
    result = Fraction(0)
    for coefficient in reversed(coefficients):
        result = result * value + coefficient
    return result


def _render_poly(coefficients: Sequence[Fraction]) -> str:
    terms = []
    for power, coefficient in enumerate(coefficients):
        if not coefficient:
            continue
        factor = _fraction_text(coefficient)
        if power:
            factor += "*n" if power == 1 else f"*n^{power}"
        terms.append(factor)
    return " + ".join(terms).replace("+ -", "- ") or "0"


@dataclass(frozen=True)
class BoundCandidate:
    direction: str
    expression: str
    values: tuple[Fraction, ...]
    witnesses: tuple[int, ...]
    complexity: int

    def to_dict(self) -> dict[str, object]:
        relation = "<=" if self.direction == "upper" else ">="
        return {
            "kind": "nondominated-bound",
            "direction": self.direction,
            "formula": f"target {relation} {self.expression}",
            "witnesses": list(self.witnesses),
            "complexity": self.complexity,
        }


@dataclass(frozen=True)
class _ExpressionVector:
    expression: str
    values: tuple[Fraction, ...]
    complexity: int


def discover_nondominated_bounds(
    rows: Sequence[Mapping[str, object]],
    *,
    target: str,
    direction: str = "upper",
    max_complexity: int = 3,
    max_candidates: int = 20,
    operators: Sequence[str] = (
        "add",
        "subtract",
        "multiply",
        "divide",
        "square",
        "reciprocal",
        "abs",
        "floor",
        "ceil",
        "sqrt",
    ),
    max_expressions: int = 50_000,
) -> tuple[BoundCandidate, ...]:
    """Enumerate small invariant expressions and apply the Dalmatian test."""

    if direction not in {"upper", "lower"}:
        raise ValueError("bound direction must be upper or lower")
    if not rows or target not in rows[0]:
        raise ValueError("invariant table is empty or lacks the target")
    names = sorted(set(rows[0]) - {target})
    if not names:
        raise ValueError("at least one non-target invariant is required")
    supported_operators = {
        "add", "subtract", "multiply", "divide", "square", "reciprocal",
        "abs", "floor", "ceil", "sqrt",
    }
    requested_operators = set(operators)
    if not requested_operators <= supported_operators:
        raise ValueError(
            f"unsupported bound operators: {sorted(requested_operators - supported_operators)}"
        )
    targets = tuple(_parse_fraction(row[target]) for row in rows)
    levels: dict[int, dict[tuple[Fraction, ...], _ExpressionVector]] = {1: {}}
    for name in names:
        values = tuple(_parse_fraction(row[name]) for row in rows)
        levels[1].setdefault(values, _ExpressionVector(name, values, 1))
    for constant in (Fraction(1), Fraction(-1)):
        values = (constant,) * len(rows)
        levels[1].setdefault(values, _ExpressionVector(_fraction_text(constant), values, 1))

    all_vectors = dict(levels[1])
    for complexity in range(2, max_complexity + 1):
        generated: dict[tuple[Fraction, ...], _ExpressionVector] = {}
        previous = levels.get(complexity - 1, {})
        for item in previous.values():
            unary_values: list[tuple[str, tuple[Fraction, ...]]] = []
            if "square" in requested_operators:
                unary_values.append((f"({item.expression})^2", tuple(value * value for value in item.values)))
            if "reciprocal" in requested_operators and all(item.values):
                unary_values.append((f"1/({item.expression})", tuple(1 / value for value in item.values)))
            if "abs" in requested_operators:
                unary_values.append((f"abs({item.expression})", tuple(abs(value) for value in item.values)))
            if "floor" in requested_operators:
                unary_values.append((f"floor({item.expression})", tuple(Fraction(math.floor(value)) for value in item.values)))
            if "ceil" in requested_operators:
                unary_values.append((f"ceil({item.expression})", tuple(Fraction(math.ceil(value)) for value in item.values)))
            if "sqrt" in requested_operators:
                roots = tuple(_rational_sqrt(value) for value in item.values)
                if all(value is not None for value in roots):
                    unary_values.append((f"sqrt({item.expression})", tuple(value for value in roots if value is not None)))
            for expression_text, values in unary_values:
                if values not in all_vectors and values not in generated:
                    generated[values] = _ExpressionVector(expression_text, values, complexity)
        for left_complexity in range(1, complexity):
            right_complexity = complexity - left_complexity
            for left in levels.get(left_complexity, {}).values():
                for right in levels.get(right_complexity, {}).values():
                    operations: list[tuple[str, tuple[Fraction, ...]]] = []
                    if "add" in requested_operators:
                        operations.append(("+", tuple(a + b for a, b in zip(left.values, right.values))))
                    if "subtract" in requested_operators:
                        operations.append(("-", tuple(a - b for a, b in zip(left.values, right.values))))
                    if "multiply" in requested_operators:
                        operations.append(("*", tuple(a * b for a, b in zip(left.values, right.values))))
                    if "divide" in requested_operators and all(right.values):
                        operations.append(("/", tuple(a / b for a, b in zip(left.values, right.values))))
                    for symbol, values in operations:
                        if values in all_vectors or values in generated:
                            continue
                        generated[values] = _ExpressionVector(
                            f"({left.expression} {symbol} {right.expression})",
                            values,
                            complexity,
                        )
                        if len(all_vectors) + len(generated) >= max_expressions:
                            break
                    if len(all_vectors) + len(generated) >= max_expressions:
                        break
                if len(all_vectors) + len(generated) >= max_expressions:
                    break
            if len(all_vectors) + len(generated) >= max_expressions:
                break
        levels[complexity] = generated
        all_vectors.update(generated)
        if len(all_vectors) >= max_expressions:
            break

    archive: list[BoundCandidate] = []
    ordered = sorted(all_vectors.values(), key=lambda item: (item.complexity, item.expression))
    for expression in ordered:
        valid = (
            all(target_value <= value for target_value, value in zip(targets, expression.values))
            if direction == "upper"
            else all(target_value >= value for target_value, value in zip(targets, expression.values))
        )
        if not valid:
            continue
        witnesses = tuple(
            index
            for index, value in enumerate(expression.values)
            if not archive
            or (
                value < min(item.values[index] for item in archive)
                if direction == "upper"
                else value > max(item.values[index] for item in archive)
            )
        )
        if not witnesses:
            continue
        candidate = BoundCandidate(
            direction, expression.expression, expression.values, witnesses, expression.complexity
        )
        archive = [
            item
            for item in archive
            if not (
                all(
                    new <= old for new, old in zip(candidate.values, item.values)
                )
                if direction == "upper"
                else all(new >= old for new, old in zip(candidate.values, item.values))
            )
        ]
        archive.append(candidate)
        if len(archive) > max_candidates:
            archive = archive[-max_candidates:]
    return tuple(archive)


def _rational_sqrt(value: Fraction) -> Fraction | None:
    if value < 0:
        return None
    numerator = math.isqrt(value.numerator)
    denominator = math.isqrt(value.denominator)
    if numerator * numerator != value.numerator or denominator * denominator != value.denominator:
        return None
    return Fraction(numerator, denominator)


@dataclass(frozen=True)
class PolynomialContinuedFraction:
    """A generalized continued fraction with polynomial a(n) and b(n)."""

    b0: int
    numerator: tuple[int, ...]
    denominator: tuple[int, ...]
    discovery_error: str
    validation_error: str

    def render(self) -> str:
        return (
            f"{self.b0} + K[n=1..infinity] "
            f"({_render_int_poly(self.numerator)})/({_render_int_poly(self.denominator)})"
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": "polynomial-continued-fraction",
            "b0": self.b0,
            "numerator_coefficients": list(self.numerator),
            "denominator_coefficients": list(self.denominator),
            "formula": self.render(),
            "discovery_error": self.discovery_error,
            "validation_error": self.validation_error,
            "complexity": sum(abs(item) for item in (*self.numerator, *self.denominator)),
        }


def _render_int_poly(coefficients: Sequence[int]) -> str:
    return _render_poly(tuple(Fraction(item) for item in coefficients))


def _evaluate_int_polynomial(coefficients: Sequence[int], n: int) -> int:
    result = 0
    for coefficient in reversed(coefficients):
        result = result * n + coefficient
    return result


def generalized_continued_fraction_value(
    b0: int,
    numerator: Sequence[int],
    denominator: Sequence[int],
    *,
    depth: int,
) -> object:
    """Evaluate a finite generalized continued fraction from the tail."""

    tail = mp.mpf("0")
    for n in range(depth, 0, -1):
        a_n = _evaluate_int_polynomial(numerator, n)
        b_n = _evaluate_int_polynomial(denominator, n)
        divisor = mp.mpf(b_n) + tail
        if not divisor:
            raise ZeroDivisionError("continued-fraction denominator vanished")
        tail = mp.mpf(a_n) / divisor
    return mp.mpf(b0) + tail


def search_polynomial_continued_fractions(
    target: object,
    *,
    precision: int = 80,
    numerator_degree: int = 1,
    denominator_degree: int = 1,
    coefficient_bound: int = 3,
    b0_radius: int = 2,
    discovery_depth: int = 24,
    validation_depth: int = 64,
    tolerance_digits: int = 20,
    max_parameter_combinations: int = 100_000,
    candidate_limit: int = 20,
) -> tuple[PolynomialContinuedFraction, ...]:
    """Bounded PCF template search with deeper-truncation validation."""

    if precision < 20 or not 1 <= tolerance_digits < precision:
        raise ValueError("invalid continued-fraction precision or tolerance")
    if numerator_degree < 0 or denominator_degree < 0 or coefficient_bound < 1:
        raise ValueError("invalid continued-fraction polynomial bounds")
    if not 2 <= discovery_depth < validation_depth:
        raise ValueError("continued-fraction validation depth must exceed discovery depth")
    coefficient_values = range(-coefficient_bound, coefficient_bound + 1)
    numerator_space = itertools.product(coefficient_values, repeat=numerator_degree + 1)
    denominator_space = tuple(
        item
        for item in itertools.product(coefficient_values, repeat=denominator_degree + 1)
        if any(item)
    )
    theoretical = (
        ((2 * coefficient_bound + 1) ** (numerator_degree + 1) - 1)
        * len(denominator_space)
        * (2 * b0_radius + 1)
    )
    if theoretical > max_parameter_combinations:
        raise ValueError(
            f"continued-fraction search requests {theoretical} combinations; "
            f"limit is {max_parameter_combinations}"
        )
    results: list[PolynomialContinuedFraction] = []
    with mp.workdps(precision):
        target_value = mp.mpmathify(target)
        center = int(mp.nint(target_value))
        tolerance = mp.power(10, -tolerance_digits)
        for numerator in numerator_space:
            if not any(numerator):
                continue
            # Remove the most obvious common-scale duplicates.
            if gcd(*[abs(item) for item in numerator if item]) > 1:
                continue
            for denominator in denominator_space:
                for b0 in range(center - b0_radius, center + b0_radius + 1):
                    try:
                        discovery_value = generalized_continued_fraction_value(
                            b0, numerator, denominator, depth=discovery_depth
                        )
                        validation_value = generalized_continued_fraction_value(
                            b0, numerator, denominator, depth=validation_depth
                        )
                    except ZeroDivisionError:
                        continue
                    discovery_error = abs(discovery_value - target_value)
                    validation_error = abs(validation_value - target_value)
                    if validation_error > tolerance or validation_error >= discovery_error:
                        continue
                    results.append(
                        PolynomialContinuedFraction(
                            b0,
                            tuple(numerator),
                            tuple(denominator),
                            mp.nstr(discovery_error, 16),
                            mp.nstr(validation_error, 16),
                        )
                    )
        results.sort(
            key=lambda item: (
                mp.mpf(item.validation_error),
                sum(abs(value) for value in (*item.numerator, *item.denominator)),
            )
        )
    return tuple(results[:candidate_limit])


class TemplateSearchOperator:
    """Run a batch of restricted structural templates without further model calls."""

    name = "template-search"
    capability = (
        "template-search: supply term_expression or term_expressions as a JSON array; optional "
        "templates is a comma-separated subset of recurrence,d_finite,algebraic_gf," 
        "hypergeometric_ratio,continued_fraction. observable_transforms may be a JSON array "
        "of specifications for difference,ratio,partial_sum,shift,subsequence,sign_twist," 
        "reciprocal,binomial,binomial_inverse,self_convolution,factorial_normalize," 
        "derivative,integral,series_reciprocal,log_derivative,or hadamard_square. "
        "For Graffiti-style search supply invariant_table as a JSON array of rational-valued "
        "objects, target_invariant, bound_direction, max_expression_complexity. Common bounds: "
        "discovery_terms, verification_terms, max_recurrence_order, max_recurrence_degree, "
        "max_ode_order, max_ode_degree, max_algebraic_degree_x, max_algebraic_degree_y. "
        "For a numerical integer relation supply integer_relation_values as a JSON array of "
        "decimal strings and optionally integer_relation_labels, precision, tolerance_digits, "
        "and max_relation_coefficient."
    )

    def supports(self, plan: LeanTransformationPlan) -> bool:
        parameters = dict(plan.parameters)
        return plan.operation == self.name or parameters.get("operator") == self.name

    def execute(self, plan: LeanTransformationPlan, generation: int) -> Sequence[ResearchEvidence]:
        parameters = dict(plan.parameters)
        try:
            payload = self._search(parameters)
            status = "supported" if payload["candidates"] else "insufficient-data"
        except (ArithmeticError, json.JSONDecodeError, TypeError, ValueError) as error:
            payload = {"error": str(error), "candidates": []}
            status = "error"
        digest = hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        return (
            ResearchEvidence(
                id=f"template-search-{digest}",
                kind="template-search",
                summary=(
                    f"Batch template search produced {len(payload['candidates'])} "
                    f"held-out/non-dominated candidates."
                    if status != "error"
                    else f"Batch template search failed: {payload['error']}"
                ),
                source=self.name,
                generation=generation,
                payload=payload,
                status=status,
            ),
        )

    def _search(self, parameters: Mapping[str, str]) -> dict[str, object]:
        discovery_terms = _bounded(parameters, "discovery_terms", 30, 8, 200)
        verification_terms = _bounded(parameters, "verification_terms", 12, 4, 100)
        total = discovery_terms + verification_terms
        templates = {
            item.strip()
            for item in parameters.get(
                "templates", "recurrence,d_finite,algebraic_gf,hypergeometric_ratio"
            ).split(",")
            if item.strip()
        }
        allowed = {
            "recurrence",
            "d_finite",
            "algebraic_gf",
            "hypergeometric_ratio",
            "continued_fraction",
        }
        if not templates <= allowed:
            raise ValueError(f"unsupported templates: {sorted(templates - allowed)}")
        expressions: list[str] = []
        if parameters.get("term_expression"):
            expressions.append(parameters["term_expression"])
        if parameters.get("term_expressions"):
            decoded = json.loads(parameters["term_expressions"])
            if not isinstance(decoded, list) or not all(isinstance(item, str) for item in decoded):
                raise ValueError("term_expressions must be a JSON array of strings")
            expressions.extend(decoded)
        if len(expressions) > 32:
            raise ValueError("at most 32 term expressions may be searched in one batch")

        candidates: list[dict[str, object]] = []
        searched: list[str] = []
        observable_specs = _parse_observable_specs(parameters)
        for expression in dict.fromkeys(expressions):
            required_terms = _required_base_terms(total, observable_specs)
            evaluator = ExactTermEvaluator(expression)
            base = tuple(evaluator.evaluate(n) for n in range(required_terms))
            observables: list[tuple[str, tuple[Fraction, ...]]] = [(expression, base[:total])]
            for spec in observable_specs:
                transformed = _apply_observable_transform(base, total, spec)
                if transformed is not None:
                    observables.append(
                        (f"{_render_observable_spec(spec)}({expression})", transformed)
                    )
            for name, values in observables:
                searched.append(name)
                found = self._search_sequence(name, values, discovery_terms, templates, parameters)
                candidates.extend(found)

        if parameters.get("invariant_table"):
            table = json.loads(parameters["invariant_table"])
            if not isinstance(table, list) or not all(isinstance(row, dict) for row in table):
                raise ValueError("invariant_table must be a JSON array of objects")
            target = parameters.get("target_invariant", "target")
            bounds = discover_nondominated_bounds(
                table,
                target=target,
                direction=parameters.get("bound_direction", "upper"),
                max_complexity=_bounded(parameters, "max_expression_complexity", 3, 1, 5),
                max_candidates=_bounded(parameters, "max_bound_candidates", 20, 1, 100),
                operators=_parse_string_list(
                    parameters.get(
                        "bound_operators",
                        "add,subtract,multiply,divide,square,reciprocal,abs,floor,ceil,sqrt",
                    )
                ),
                max_expressions=_bounded(
                    parameters, "max_bound_expressions", 50_000, 100, 500_000
                ),
            )
            candidates.extend(item.to_dict() for item in bounds)

        if parameters.get("integer_relation_values"):
            values = json.loads(parameters["integer_relation_values"])
            if not isinstance(values, list) or len(values) < 2:
                raise ValueError("integer_relation_values must be a JSON array of length at least two")
            labels: list[str]
            if parameters.get("integer_relation_labels"):
                decoded_labels = json.loads(parameters["integer_relation_labels"])
                if not isinstance(decoded_labels, list) or not all(
                    isinstance(item, str) for item in decoded_labels
                ):
                    raise ValueError("integer_relation_labels must be a JSON array of strings")
                labels = decoded_labels
            else:
                labels = [f"v{index}" for index in range(len(values))]
            if len(labels) != len(values):
                raise ValueError("integer relation labels and values must have equal lengths")
            precision = _bounded(parameters, "precision", 100, 20, 2000)
            tolerance_digits = _bounded(
                parameters, "tolerance_digits", max(10, precision - 15), 1, precision - 1
            )
            relation = find_pslq_relation(
                values,
                precision=precision,
                tolerance_digits=tolerance_digits,
                max_coefficient=_bounded(
                    parameters, "max_relation_coefficient", 10000, 1, 10**9
                ),
            )
            if relation is not None:
                formula = " + ".join(
                    f"({coefficient})*{label}"
                    for coefficient, label in zip(relation.coefficients, labels)
                    if coefficient
                ).replace("+ (-", "- (") + " = 0"
                candidates.append(
                    {
                        "kind": "integer-relation",
                        "formula": formula,
                        "labels": labels,
                        "coefficients": list(relation.coefficients),
                        "residual": relation.residual,
                        "precision": precision,
                        "tolerance_digits": tolerance_digits,
                        "complexity": sum(abs(item) for item in relation.coefficients),
                        "validation_required": (
                            "Recompute all values independently at higher precision before "
                            "promoting this numerical relation to a conjecture."
                        ),
                    }
                )

        if parameters.get("continued_fraction_target"):
            continued_fractions = search_polynomial_continued_fractions(
                parameters["continued_fraction_target"],
                precision=_bounded(parameters, "precision", 80, 20, 2000),
                numerator_degree=_bounded(parameters, "cf_numerator_degree", 1, 0, 3),
                denominator_degree=_bounded(parameters, "cf_denominator_degree", 1, 0, 3),
                coefficient_bound=_bounded(parameters, "cf_coefficient_bound", 3, 1, 20),
                b0_radius=_bounded(parameters, "cf_b0_radius", 2, 0, 20),
                discovery_depth=_bounded(parameters, "cf_discovery_depth", 24, 2, 500),
                validation_depth=_bounded(parameters, "cf_validation_depth", 64, 3, 2000),
                tolerance_digits=_bounded(parameters, "cf_tolerance_digits", 20, 1, 1900),
                max_parameter_combinations=_bounded(
                    parameters, "cf_max_parameter_combinations", 100_000, 1, 2_000_000
                ),
                candidate_limit=_bounded(parameters, "cf_candidate_limit", 20, 1, 200),
            )
            candidates.extend(item.to_dict() for item in continued_fractions)

        candidates.sort(
            key=lambda item: (
                int(item.get("complexity", 0)),
                str(item.get("kind", "")),
                str(item.get("formula", "")),
            )
        )
        limit = _bounded(parameters, "candidate_limit", 50, 1, 500)
        return {
            "kind": "restricted-template-search",
            "searched_observables": searched,
            "templates": sorted(templates),
            "discovery_terms": discovery_terms,
            "verification_terms": verification_terms,
            "candidates": candidates[:limit],
        }

    def _search_sequence(
        self,
        name: str,
        values: Sequence[Fraction],
        discovery_terms: int,
        templates: set[str],
        parameters: Mapping[str, str],
    ) -> list[dict[str, object]]:
        found: list[dict[str, object]] = []
        if "recurrence" in templates:
            relation = discover_p_recursive(
                values,
                discovery_terms=discovery_terms,
                max_order=_bounded(parameters, "max_recurrence_order", 5, 1, 12),
                max_degree=_bounded(parameters, "max_recurrence_degree", 4, 0, 10),
            )
            if relation:
                found.append({"observable": name, "complexity": relation.order + relation.degree, **relation.to_dict()})
                generating = rational_generating_function(values, relation) if relation.degree == 0 else None
                if generating:
                    found.append({"observable": name, "complexity": relation.order, **generating})
        if "d_finite" in templates:
            equation = discover_d_finite_equation(
                values,
                discovery_terms=discovery_terms,
                max_order=_bounded(parameters, "max_ode_order", 4, 1, 10),
                max_degree=_bounded(parameters, "max_ode_degree", 4, 0, 10),
            )
            if equation:
                found.append({"observable": name, "complexity": equation.order + equation.degree, **equation.to_dict()})
        if "algebraic_gf" in templates:
            algebraic = discover_algebraic_generating_function(
                values,
                discovery_terms=discovery_terms,
                max_degree_x=_bounded(parameters, "max_algebraic_degree_x", 4, 0, 10),
                max_degree_y=_bounded(parameters, "max_algebraic_degree_y", 3, 1, 8),
            )
            if algebraic:
                found.append({"observable": name, "complexity": algebraic.degree_x + algebraic.degree_y, **algebraic.to_dict()})
        if "hypergeometric_ratio" in templates:
            ratio = discover_hypergeometric_ratio(
                values,
                discovery_terms=discovery_terms,
                max_numerator_degree=_bounded(parameters, "max_ratio_numerator_degree", 5, 0, 10),
                max_denominator_degree=_bounded(parameters, "max_ratio_denominator_degree", 5, 0, 10),
            )
            if ratio:
                found.append({"observable": name, "complexity": len(ratio.numerator) + len(ratio.denominator) - 2, **ratio.to_dict()})
        return found


def _parse_string_list(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def _parse_observable_specs(parameters: Mapping[str, str]) -> tuple[dict[str, int | str], ...]:
    raw = parameters.get("observable_transforms")
    if raw:
        decoded = json.loads(raw)
        if not isinstance(decoded, list):
            raise ValueError("observable_transforms must be a JSON array")
        specs: list[dict[str, int | str]] = []
        for item in decoded:
            if isinstance(item, str):
                specs.append({"kind": item})
            elif isinstance(item, dict) and isinstance(item.get("kind"), str):
                specs.append({str(key): value for key, value in item.items()})
            else:
                raise ValueError("each observable transform must be a name or an object with kind")
        return tuple(specs)
    aliases = {"sum": "partial_sum"}
    return tuple(
        {"kind": aliases.get(item, item)}
        for item in _parse_string_list(
            parameters.get("derived_observables", "difference,ratio,sum")
        )
    )


def _spec_int(
    spec: Mapping[str, int | str], key: str, default: int, minimum: int, maximum: int
) -> int:
    value = int(spec.get(key, default))
    if not minimum <= value <= maximum:
        raise ValueError(f"observable transform {key} must be between {minimum} and {maximum}")
    return value


def _required_base_terms(
    output_terms: int, specs: Sequence[Mapping[str, int | str]]
) -> int:
    required = output_terms + 1
    for spec in specs:
        kind = str(spec["kind"])
        if kind == "difference":
            required = max(required, output_terms + _spec_int(spec, "order", 1, 1, 8))
        elif kind == "ratio":
            required = max(required, output_terms + _spec_int(spec, "lag", 1, 1, 8))
        elif kind == "shift":
            required = max(required, output_terms + _spec_int(spec, "offset", 1, 0, 1000))
        elif kind == "subsequence":
            stride = _spec_int(spec, "stride", 2, 1, 100)
            residue = _spec_int(spec, "residue", 0, 0, stride - 1)
            required = max(required, residue + stride * (output_terms - 1) + 1)
        elif kind == "derivative":
            required = max(required, output_terms + 1)
    if required > 20_000:
        raise ValueError("observable transforms request too many base terms")
    return required


def _apply_observable_transform(
    base: Sequence[Fraction],
    output_terms: int,
    spec: Mapping[str, int | str],
) -> tuple[Fraction, ...] | None:
    kind = str(spec["kind"])
    values = tuple(base)
    if kind == "difference":
        for _ in range(_spec_int(spec, "order", 1, 1, 8)):
            values = tuple(values[index + 1] - values[index] for index in range(len(values) - 1))
        return values[:output_terms]
    if kind == "ratio":
        lag = _spec_int(spec, "lag", 1, 1, 8)
        if any(values[index] == 0 for index in range(output_terms)):
            return None
        return tuple(values[index + lag] / values[index] for index in range(output_terms))
    if kind == "partial_sum":
        running = Fraction(0)
        result = []
        for item in values[:output_terms]:
            running += item
            result.append(running)
        return tuple(result)
    if kind == "shift":
        offset = _spec_int(spec, "offset", 1, 0, 1000)
        return tuple(values[offset : offset + output_terms])
    if kind == "subsequence":
        stride = _spec_int(spec, "stride", 2, 1, 100)
        residue = _spec_int(spec, "residue", 0, 0, stride - 1)
        return tuple(values[residue + stride * index] for index in range(output_terms))
    if kind == "sign_twist":
        return tuple(((-1) ** index) * values[index] for index in range(output_terms))
    if kind == "reciprocal":
        if any(item == 0 for item in values[:output_terms]):
            return None
        return tuple(1 / item for item in values[:output_terms])
    if kind in {"binomial", "binomial_inverse"}:
        sign = kind == "binomial_inverse"
        return tuple(
            sum(
                Fraction(math.comb(n, k))
                * ((-1) ** (n - k) if sign else 1)
                * values[k]
                for k in range(n + 1)
            )
            for n in range(output_terms)
        )
    if kind == "self_convolution":
        return _convolve(values, values, output_terms)
    if kind == "factorial_normalize":
        return tuple(values[n] / math.factorial(n) for n in range(output_terms))
    if kind == "derivative":
        return tuple(Fraction(n + 1) * values[n + 1] for n in range(output_terms))
    if kind == "integral":
        return (Fraction(0),) + tuple(values[n - 1] / n for n in range(1, output_terms))
    if kind == "series_reciprocal":
        if not values[0]:
            return None
        result = [1 / values[0]]
        for n in range(1, output_terms):
            result.append(
                -sum(values[k] * result[n - k] for k in range(1, n + 1)) / values[0]
            )
        return tuple(result)
    if kind == "log_derivative":
        reciprocal = _apply_observable_transform(
            values, output_terms, {"kind": "series_reciprocal"}
        )
        derivative = _apply_observable_transform(values, output_terms, {"kind": "derivative"})
        if reciprocal is None or derivative is None:
            return None
        return _convolve(derivative, reciprocal, output_terms)
    if kind == "hadamard_square":
        return tuple(item * item for item in values[:output_terms])
    raise ValueError(f"unsupported observable transform: {kind}")


def _render_observable_spec(spec: Mapping[str, int | str]) -> str:
    kind = str(spec["kind"])
    parameters = ",".join(
        f"{key}={value}" for key, value in sorted(spec.items()) if key != "kind"
    )
    return f"{kind}[{parameters}]" if parameters else kind


def _bounded(
    parameters: Mapping[str, str], key: str, default: int, minimum: int, maximum: int
) -> int:
    value = int(parameters.get(key, default))
    if not minimum <= value <= maximum:
        raise ValueError(f"{key} must be between {minimum} and {maximum}")
    return value
