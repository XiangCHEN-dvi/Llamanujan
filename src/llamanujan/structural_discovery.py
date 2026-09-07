from __future__ import annotations

import ast
import hashlib
import json
import math
from dataclasses import dataclass
from fractions import Fraction
from math import gcd, lcm
from typing import Mapping, Sequence

from .lean_discovery import LeanTransformationPlan
from .research_evidence import ResearchEvidence


@dataclass(frozen=True)
class PRecursiveRelation:
    """A relation sum_k p_k(n) a(n+k) = 0 with rational polynomials."""

    polynomials: tuple[tuple[Fraction, ...], ...]

    @property
    def order(self) -> int:
        return len(self.polynomials) - 1

    @property
    def degree(self) -> int:
        return max(len(polynomial) for polynomial in self.polynomials) - 1

    def residual(
        self, values: Sequence[Fraction], n: int, *, parameter_start: int = 0
    ) -> Fraction:
        return sum(
            _evaluate_polynomial(polynomial, parameter_start + n) * values[n + shift]
            for shift, polynomial in enumerate(self.polynomials)
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": "p-recursive-recurrence",
            "order": self.order,
            "degree": self.degree,
            "polynomials": [
                [_fraction_text(value) for value in polynomial]
                for polynomial in self.polynomials
            ],
            "formula": self.render(),
        }

    def render(self) -> str:
        terms = []
        for shift, polynomial in enumerate(self.polynomials):
            if not any(polynomial):
                continue
            terms.append(f"({_render_polynomial(polynomial, 'n')})*a(n+{shift})")
        return " + ".join(terms) + " = 0"


@dataclass(frozen=True)
class DifferentialEquation:
    """A polynomial-coefficient homogeneous ODE sum_j q_j(z) F^(j)=0."""

    polynomials: tuple[tuple[Fraction, ...], ...]

    @property
    def order(self) -> int:
        return len(self.polynomials) - 1

    @property
    def degree(self) -> int:
        return max(len(polynomial) for polynomial in self.polynomials) - 1

    def coefficient_residual(
        self, coefficients: Sequence[Fraction], power: int
    ) -> Fraction:
        total = Fraction(0)
        for derivative, polynomial in enumerate(self.polynomials):
            for z_power, scalar in enumerate(polynomial):
                source = power - z_power + derivative
                if source < derivative or source >= len(coefficients):
                    continue
                falling = math.prod(range(source - derivative + 1, source + 1))
                total += scalar * falling * coefficients[source]
        return total

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": "d-finite-differential-equation",
            "order": self.order,
            "degree": self.degree,
            "polynomials": [
                [_fraction_text(value) for value in polynomial]
                for polynomial in self.polynomials
            ],
            "formula": self.render(),
        }

    def render(self) -> str:
        terms = []
        for derivative, polynomial in enumerate(self.polynomials):
            if not any(polynomial):
                continue
            function = "F(z)" if derivative == 0 else f"F^({derivative})(z)"
            terms.append(f"({_render_polynomial(polynomial, 'z')})*{function}")
        return " + ".join(terms) + " = 0"


@dataclass(frozen=True)
class SequenceStructureReport:
    expression: str
    start: int
    discovery_terms: int
    verification_terms: int
    recurrence: PRecursiveRelation | None
    differential_equation: DifferentialEquation | None
    rational_generating_function: Mapping[str, object] | None
    status: str

    def to_dict(self) -> dict[str, object]:
        return {
            "expression": self.expression,
            "start": self.start,
            "discovery_terms": self.discovery_terms,
            "verification_terms": self.verification_terms,
            "recurrence": self.recurrence.to_dict() if self.recurrence else None,
            "differential_equation": (
                self.differential_equation.to_dict()
                if self.differential_equation
                else None
            ),
            "rational_generating_function": self.rational_generating_function,
            "status": self.status,
        }


class SequenceStructureOperator:
    """Execute an LLM-selected exact sequence search entirely in local code."""

    name = "sequence-structure"
    capability = (
        "sequence_structure: parameters must include term_expression in the safe exact DSL; "
        "optional start, discovery_terms, verification_terms, max_recurrence_order, "
        "max_recurrence_degree, max_ode_order, max_ode_degree. The DSL supports n, integers, "
        "+ - * / **, factorial(x), and binomial(x,y)."
    )

    def supports(self, plan: LeanTransformationPlan) -> bool:
        parameters = dict(plan.parameters)
        return parameters.get("operator") == self.name or plan.operation == self.name

    def execute(
        self, plan: LeanTransformationPlan, generation: int
    ) -> Sequence[ResearchEvidence]:
        parameters = dict(plan.parameters)
        expression = parameters.get("term_expression", "").strip()
        if not expression:
            return (
                _operator_error(plan, generation, "missing term_expression"),
            )
        try:
            start = _bounded_int(parameters, "start", 0, minimum=0, maximum=10_000)
            discovery_terms = _bounded_int(
                parameters, "discovery_terms", 30, minimum=8, maximum=200
            )
            verification_terms = _bounded_int(
                parameters, "verification_terms", 10, minimum=4, maximum=100
            )
            max_recurrence_order = _bounded_int(
                parameters, "max_recurrence_order", 4, minimum=1, maximum=10
            )
            max_recurrence_degree = _bounded_int(
                parameters, "max_recurrence_degree", 3, minimum=0, maximum=8
            )
            max_ode_order = _bounded_int(
                parameters, "max_ode_order", 4, minimum=1, maximum=8
            )
            max_ode_degree = _bounded_int(
                parameters, "max_ode_degree", 4, minimum=0, maximum=10
            )
            evaluator = ExactTermEvaluator(expression)
            values = tuple(
                evaluator.evaluate(n)
                for n in range(start, start + discovery_terms + verification_terms)
            )
            recurrence = discover_p_recursive(
                values,
                discovery_terms=discovery_terms,
                max_order=max_recurrence_order,
                max_degree=max_recurrence_degree,
                parameter_start=start,
            )
            differential_equation = discover_d_finite_equation(
                values,
                discovery_terms=discovery_terms,
                max_order=max_ode_order,
                max_degree=max_ode_degree,
            )
            generating_function = (
                rational_generating_function(values, recurrence)
                if recurrence is not None and recurrence.degree == 0 and start == 0
                else None
            )
        except (ArithmeticError, SyntaxError, TypeError, ValueError) as error:
            return (_operator_error(plan, generation, str(error)),)

        status = (
            "supported"
            if recurrence is not None or differential_equation is not None
            else "insufficient-data"
        )
        report = SequenceStructureReport(
            expression,
            start,
            discovery_terms,
            verification_terms,
            recurrence,
            differential_equation,
            generating_function,
            status,
        )
        digest = hashlib.sha256(
            json.dumps(report.to_dict(), sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        discoveries = []
        if recurrence is not None:
            discoveries.append(
                f"recurrence order {recurrence.order}, degree {recurrence.degree}"
            )
        if differential_equation is not None:
            discoveries.append(
                f"ODE order {differential_equation.order}, degree {differential_equation.degree}"
            )
        if generating_function is not None:
            discoveries.append("rational generating function")
        summary = (
            f"Exact structural search for a(n)={expression}: "
            + (", ".join(discoveries) if discoveries else "no low-complexity relation found")
            + f"; verified on {verification_terms} held-out terms."
        )
        return (
            ResearchEvidence(
                id=f"sequence-structure-{digest}",
                kind="sequence-structure",
                summary=summary,
                source=self.name,
                generation=generation,
                payload=report.to_dict(),
                status=status,
            ),
        )


class SeriesStructureOperator:
    """Expand a safe exact formal series, then search its structural relations."""

    name = "series-structure"
    capability = (
        "series_structure: parameters must include series_expression in the safe formal-series "
        "DSL; optional discovery_terms, verification_terms, max_recurrence_order, "
        "max_recurrence_degree, max_ode_order, max_ode_degree. The DSL supports x, rational "
        "constants, + - * / ** with integer powers, exp(f) when f(0)=0, and log(f) when f(0)=1."
    )

    def supports(self, plan: LeanTransformationPlan) -> bool:
        parameters = dict(plan.parameters)
        return parameters.get("operator") == self.name or plan.operation == self.name

    def execute(
        self, plan: LeanTransformationPlan, generation: int
    ) -> Sequence[ResearchEvidence]:
        parameters = dict(plan.parameters)
        expression = parameters.get("series_expression", "").strip()
        if not expression:
            return (_operator_error(plan, generation, "missing series_expression"),)
        try:
            discovery_terms = _bounded_int(
                parameters, "discovery_terms", 30, minimum=8, maximum=200
            )
            verification_terms = _bounded_int(
                parameters, "verification_terms", 10, minimum=4, maximum=100
            )
            total = discovery_terms + verification_terms
            coefficients = ExactSeriesEvaluator(expression).coefficients(total)
            recurrence = discover_p_recursive(
                coefficients,
                discovery_terms=discovery_terms,
                max_order=_bounded_int(
                    parameters, "max_recurrence_order", 4, minimum=1, maximum=10
                ),
                max_degree=_bounded_int(
                    parameters, "max_recurrence_degree", 3, minimum=0, maximum=8
                ),
            )
            differential_equation = discover_d_finite_equation(
                coefficients,
                discovery_terms=discovery_terms,
                max_order=_bounded_int(
                    parameters, "max_ode_order", 4, minimum=1, maximum=8
                ),
                max_degree=_bounded_int(
                    parameters, "max_ode_degree", 4, minimum=0, maximum=10
                ),
            )
            generating_function = (
                rational_generating_function(coefficients, recurrence)
                if recurrence is not None and recurrence.degree == 0
                else None
            )
        except (ArithmeticError, SyntaxError, TypeError, ValueError) as error:
            return (_operator_error(plan, generation, str(error), source=self.name),)

        status = (
            "supported"
            if recurrence is not None or differential_equation is not None
            else "insufficient-data"
        )
        report = SequenceStructureReport(
            expression,
            0,
            discovery_terms,
            verification_terms,
            recurrence,
            differential_equation,
            generating_function,
            status,
        )
        digest = hashlib.sha256(
            json.dumps(report.to_dict(), sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        findings = []
        if recurrence is not None:
            findings.append(
                f"recurrence order {recurrence.order}, degree {recurrence.degree}"
            )
        if differential_equation is not None:
            findings.append(
                f"ODE order {differential_equation.order}, degree {differential_equation.degree}"
            )
        if generating_function is not None:
            findings.append("rational generating function")
        return (
            ResearchEvidence(
                id=f"series-structure-{digest}",
                kind="series-structure",
                summary=(
                    f"Exact expansion of F(x)={expression}: "
                    + (", ".join(findings) if findings else "no low-complexity relation found")
                    + f"; verified on {verification_terms} held-out coefficients."
                ),
                source=self.name,
                generation=generation,
                payload={
                    **report.to_dict(),
                    "initial_coefficients": [
                        _fraction_text(value) for value in coefficients[:12]
                    ],
                },
                status=status,
            ),
        )


class ExactTermEvaluator:
    """A deliberately small, non-eval DSL for exact integer/rational sequences."""

    def __init__(self, expression: str) -> None:
        if len(expression) > 1000:
            raise ValueError("term_expression is too long")
        self.expression = expression
        self.tree = ast.parse(expression, mode="eval")

    def evaluate(self, n: int) -> Fraction:
        return self._node(self.tree.body, n)

    def _node(self, node: ast.AST, n: int) -> Fraction:
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return Fraction(node.value)
        if isinstance(node, ast.Name) and node.id == "n":
            return Fraction(n)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = self._node(node.operand, n)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp):
            left = self._node(node.left, n)
            right = self._node(node.right, n)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if right == 0:
                    raise ZeroDivisionError("division by zero in term_expression")
                return left / right
            if isinstance(node.op, ast.Pow):
                if right.denominator != 1 or abs(right.numerator) > 1000:
                    raise ValueError("power must be an integer of magnitude at most 1000")
                return left ** right.numerator
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            arguments = [self._node(item, n) for item in node.args]
            if any(value.denominator != 1 for value in arguments):
                raise ValueError("factorial/binomial arguments must be integers")
            integers = [value.numerator for value in arguments]
            if node.func.id == "factorial" and len(integers) == 1:
                if not 0 <= integers[0] <= 2000:
                    raise ValueError("factorial argument is outside 0..2000")
                return Fraction(math.factorial(integers[0]))
            if node.func.id == "binomial" and len(integers) == 2:
                if not 0 <= integers[1] <= integers[0] <= 2000:
                    raise ValueError("binomial arguments are outside 0 <= k <= n <= 2000")
                return Fraction(math.comb(*integers))
        raise ValueError(f"unsupported syntax in term_expression: {ast.dump(node)}")


class ExactSeriesEvaluator:
    """Exact truncated formal power series over Q; no Python eval is used."""

    def __init__(self, expression: str) -> None:
        if len(expression) > 1000:
            raise ValueError("series_expression is too long")
        self.expression = expression
        self.tree = ast.parse(expression, mode="eval")

    def coefficients(self, terms: int) -> tuple[Fraction, ...]:
        if terms < 1:
            raise ValueError("series term count must be positive")
        return tuple(self._node(self.tree.body, terms))

    def _node(self, node: ast.AST, terms: int) -> list[Fraction]:
        zero = [Fraction(0)] * terms
        if isinstance(node, ast.Constant) and type(node.value) is int:
            zero[0] = Fraction(node.value)
            return zero
        if isinstance(node, ast.Name) and node.id == "x":
            if terms > 1:
                zero[1] = Fraction(1)
            return zero
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = self._node(node.operand, terms)
            return value if isinstance(node.op, ast.UAdd) else [-item for item in value]
        if isinstance(node, ast.BinOp):
            left = self._node(node.left, terms)
            right = self._node(node.right, terms)
            if isinstance(node.op, ast.Add):
                return [a + b for a, b in zip(left, right)]
            if isinstance(node.op, ast.Sub):
                return [a - b for a, b in zip(left, right)]
            if isinstance(node.op, ast.Mult):
                return _series_multiply(left, right, terms)
            if isinstance(node.op, ast.Div):
                return _series_multiply(left, _series_inverse(right, terms), terms)
            if isinstance(node.op, ast.Pow):
                if not isinstance(node.right, ast.Constant) or type(node.right.value) is not int:
                    raise ValueError("formal-series powers must be integer literals")
                return _series_power(left, node.right.value, terms)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and len(node.args) == 1
        ):
            argument = self._node(node.args[0], terms)
            if node.func.id == "exp":
                return _series_exp(argument, terms)
            if node.func.id == "log":
                return _series_log(argument, terms)
        raise ValueError(f"unsupported syntax in series_expression: {ast.dump(node)}")


def discover_p_recursive(
    values: Sequence[Fraction],
    *,
    discovery_terms: int,
    max_order: int = 4,
    max_degree: int = 3,
    parameter_start: int = 0,
) -> PRecursiveRelation | None:
    """Find the lowest-complexity P-recursive relation and test all holdouts."""

    discovery = tuple(values[:discovery_terms])
    for order in range(1, max_order + 1):
        for degree in range(max_degree + 1):
            unknowns = (order + 1) * (degree + 1)
            row_count = len(discovery) - order
            if row_count < unknowns + 2:
                continue
            matrix = [
                [
                    Fraction(parameter_start + n) ** power * discovery[n + shift]
                    for shift in range(order + 1)
                    for power in range(degree + 1)
                ]
                for n in range(row_count)
            ]
            nullspace = _nullspace_basis(matrix)
            if len(nullspace) != 1:
                continue
            vector = _normalize_relation(nullspace[0])
            polynomials = tuple(
                tuple(vector[shift * (degree + 1) + power] for power in range(degree + 1))
                for shift in range(order + 1)
            )
            relation = PRecursiveRelation(polynomials)
            if all(
                relation.residual(values, n, parameter_start=parameter_start) == 0
                for n in range(len(values) - order)
            ):
                return relation
    return None


def discover_d_finite_equation(
    coefficients: Sequence[Fraction],
    *,
    discovery_terms: int,
    max_order: int = 4,
    max_degree: int = 4,
) -> DifferentialEquation | None:
    """Guess a low-order polynomial-coefficient ODE from a power series."""

    discovery = tuple(coefficients[:discovery_terms])
    for order in range(1, max_order + 1):
        for degree in range(max_degree + 1):
            unknowns = (order + 1) * (degree + 1)
            usable_powers = discovery_terms - order
            if usable_powers < unknowns + 2:
                continue
            matrix = []
            for target_power in range(usable_powers):
                row = []
                for derivative in range(order + 1):
                    for z_power in range(degree + 1):
                        source = target_power - z_power + derivative
                        if source < derivative or source >= len(discovery):
                            row.append(Fraction(0))
                        else:
                            falling = math.prod(
                                range(source - derivative + 1, source + 1)
                            )
                            row.append(Fraction(falling) * discovery[source])
                matrix.append(row)
            nullspace = _nullspace_basis(matrix)
            if len(nullspace) != 1:
                continue
            vector = _normalize_relation(nullspace[0])
            polynomials = tuple(
                tuple(vector[j * (degree + 1) + power] for power in range(degree + 1))
                for j in range(order + 1)
            )
            equation = DifferentialEquation(polynomials)
            if all(
                equation.coefficient_residual(coefficients, power) == 0
                for power in range(len(coefficients) - order)
            ):
                return equation
    return None


def rational_generating_function(
    values: Sequence[Fraction], relation: PRecursiveRelation
) -> Mapping[str, object] | None:
    """Return numerator/denominator coefficients for a constant recurrence."""

    if relation.degree != 0:
        return None
    coefficients = [polynomial[0] for polynomial in relation.polynomials]
    leading = coefficients[-1]
    if leading == 0:
        return None
    # a(n+r) = sum_j c_j a(n+j), so Q(z)=1-sum_j c_j z^(r-j).
    order = relation.order
    recurrence = [-coefficient / leading for coefficient in coefficients[:-1]]
    denominator = [Fraction(1)] + [Fraction(0)] * order
    for shift, coefficient in enumerate(recurrence):
        denominator[order - shift] -= coefficient
    numerator = []
    for n in range(order):
        numerator.append(
            sum(
                denominator[k] * values[n - k]
                for k in range(min(n, order) + 1)
            )
        )
    return {
        "kind": "rational-generating-function",
        "numerator_coefficients": [_fraction_text(value) for value in numerator],
        "denominator_coefficients": [_fraction_text(value) for value in denominator],
    }


def _nullspace_basis(matrix: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    if not matrix:
        return []
    reduced = [list(row) for row in matrix]
    columns = len(reduced[0])
    pivot_columns: list[int] = []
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
        reduced[pivot_row] = [value / pivot for value in reduced[pivot_row]]
        for row in range(len(reduced)):
            if row == pivot_row or not reduced[row][column]:
                continue
            scalar = reduced[row][column]
            reduced[row] = [
                value - scalar * pivot_value
                for value, pivot_value in zip(reduced[row], reduced[pivot_row])
            ]
        pivot_columns.append(column)
        pivot_row += 1
        if pivot_row == len(reduced):
            break
    free_columns = [column for column in range(columns) if column not in pivot_columns]
    basis = []
    for free in free_columns:
        vector = [Fraction(0)] * columns
        vector[free] = Fraction(1)
        for row, pivot in reversed(list(enumerate(pivot_columns))):
            vector[pivot] = -sum(
                reduced[row][column] * vector[column]
                for column in free_columns
            )
        basis.append(vector)
    return basis


def _normalize_relation(values: Sequence[Fraction]) -> tuple[Fraction, ...]:
    denominator = lcm(*(value.denominator for value in values))
    integers = [value.numerator * (denominator // value.denominator) for value in values]
    divisor = 0
    for value in integers:
        divisor = gcd(divisor, abs(value))
    if divisor:
        integers = [value // divisor for value in integers]
    first = next(value for value in integers if value)
    if first < 0:
        integers = [-value for value in integers]
    return tuple(Fraction(value) for value in integers)


def _evaluate_polynomial(coefficients: Sequence[Fraction], value: int) -> Fraction:
    result = Fraction(0)
    for coefficient in reversed(coefficients):
        result = result * value + coefficient
    return result


def _series_multiply(
    first: Sequence[Fraction], second: Sequence[Fraction], terms: int
) -> list[Fraction]:
    return [
        sum(first[index] * second[power - index] for index in range(power + 1))
        for power in range(terms)
    ]


def _series_inverse(values: Sequence[Fraction], terms: int) -> list[Fraction]:
    if values[0] == 0:
        raise ZeroDivisionError("formal-series denominator has zero constant term")
    result = [Fraction(0)] * terms
    result[0] = 1 / values[0]
    for power in range(1, terms):
        result[power] = -sum(
            values[index] * result[power - index]
            for index in range(1, power + 1)
        ) / values[0]
    return result


def _series_power(
    values: Sequence[Fraction], exponent: int, terms: int
) -> list[Fraction]:
    if abs(exponent) > 100:
        raise ValueError("formal-series exponent magnitude must not exceed 100")
    if exponent < 0:
        return _series_power(_series_inverse(values, terms), -exponent, terms)
    result = [Fraction(1), *([Fraction(0)] * (terms - 1))]
    base = list(values)
    power = exponent
    while power:
        if power & 1:
            result = _series_multiply(result, base, terms)
        base = _series_multiply(base, base, terms)
        power //= 2
    return result


def _series_exp(values: Sequence[Fraction], terms: int) -> list[Fraction]:
    if values[0] != 0:
        raise ValueError("exact exp(f) currently requires f(0)=0")
    result = [Fraction(0)] * terms
    result[0] = Fraction(1)
    for n in range(1, terms):
        result[n] = sum(
            Fraction(k) * values[k] * result[n - k] for k in range(1, n + 1)
        ) / n
    return result


def _series_log(values: Sequence[Fraction], terms: int) -> list[Fraction]:
    if values[0] != 1:
        raise ValueError("exact log(f) currently requires f(0)=1")
    derivative = [Fraction(index + 1) * values[index + 1] for index in range(terms - 1)]
    quotient = _series_multiply(
        derivative,
        _series_inverse(values, terms),
        terms - 1,
    )
    return [Fraction(0), *(quotient[index] / (index + 1) for index in range(terms - 1))]


def _render_polynomial(coefficients: Sequence[Fraction], variable: str) -> str:
    terms = []
    for power, coefficient in enumerate(coefficients):
        if not coefficient:
            continue
        factor = _fraction_text(coefficient)
        monomial = "1" if power == 0 else variable if power == 1 else f"{variable}^{power}"
        terms.append(f"({factor})*{monomial}")
    return " + ".join(terms) or "0"


def _fraction_text(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def _bounded_int(
    parameters: Mapping[str, str],
    name: str,
    default: int,
    *,
    minimum: int,
    maximum: int,
) -> int:
    value = int(parameters.get(name, str(default)))
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


def _operator_error(
    plan: LeanTransformationPlan,
    generation: int,
    diagnostic: str,
    *,
    source: str = "sequence-structure",
) -> ResearchEvidence:
    digest = hashlib.sha256(
        f"{plan.conjecture_id}:{plan.operation}:{diagnostic}".encode("utf-8")
    ).hexdigest()[:16]
    return ResearchEvidence(
        id=f"{source}-error-{digest}",
        kind=source,
        summary=f"{source} plan failed locally: {diagnostic}",
        source=source,
        generation=generation,
        payload={"plan": plan.to_dict(), "diagnostic": diagnostic},
        status="error",
    )
