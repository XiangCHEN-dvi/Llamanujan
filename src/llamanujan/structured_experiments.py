from __future__ import annotations

import itertools
import json
import re
from collections.abc import Mapping, Sequence
from typing import Protocol

from mpmath import mp

from .lean_discovery import ExperimentRequest, LeanApproximation, LeanBinder, LeanConjecture
from .lean_experiments import (
    DEFAULT_SAMPLE_DOMAINS,
    LeanNumericalEvaluator,
    NumericalEvidence,
)


class StructuredExperimentHandler(Protocol):
    """Optional experiment capability supplied by a mathematical tool plugin."""

    kinds: tuple[str, ...]

    def evaluate(
        self, conjecture: LeanConjecture, request: ExperimentRequest
    ) -> NumericalEvidence:
        ...

    def validate_claim(
        self, conjecture: LeanConjecture, request: ExperimentRequest
    ) -> str | None:
        ...


class StructuredExperimentEvaluator:
    """Route a formal claim to generic or plugin-provided local experiments."""

    name = "structured-experiment-router"

    def __init__(
        self,
        handlers: Sequence[StructuredExperimentHandler] = (),
        *,
        lean_evaluator: LeanNumericalEvaluator | None = None,
    ) -> None:
        self.lean_evaluator = lean_evaluator or LeanNumericalEvaluator()
        self.real_evaluator = GenericRealApproximationHandler()
        self._handlers = {
            kind: handler for handler in handlers for kind in handler.kinds
        }
        self._handlers.update(
            {kind: self.real_evaluator for kind in self.real_evaluator.kinds}
        )

    @property
    def capabilities(self) -> tuple[str, ...]:
        return ("lean_finite", *tuple(sorted(self._handlers)))

    def evaluate(self, conjecture: LeanConjecture) -> NumericalEvidence:
        request = conjecture.experiment
        if isinstance(conjecture.statement, LeanApproximation):
            generic_request = request or ExperimentRequest("real_approximation")
            mismatch = self.real_evaluator.validate_claim(conjecture, generic_request)
            if mismatch is None:
                return self.real_evaluator.evaluate(conjecture, generic_request)
        if request is None or request.kind == "lean_finite":
            return self.lean_evaluator.evaluate(conjecture)
        handler = self._handlers.get(request.kind)
        if handler is None:
            return NumericalEvidence(
                conjecture.identifier,
                "unsupported",
                0,
                diagnostic=f"no local handler for experiment kind {request.kind!r}",
                evaluator=self.name,
            )
        try:
            mismatch = handler.validate_claim(conjecture, request)
        except Exception as error:
            mismatch = f"claim validator failed: {error}"
        if mismatch is not None:
            return NumericalEvidence(
                conjecture.identifier,
                "error",
                0,
                diagnostic=f"formal claim / experiment mismatch: {mismatch}",
                evaluator=request.kind,
            )
        return handler.evaluate(conjecture, request)


class GenericRealApproximationHandler:
    """Evaluate a white-listed Lean real approximation at rising precision.

    Closed claims are evaluated directly. Claims with binders are evaluated on a
    finite assignment list: explicit ``samples``, equality witnesses in
    assumptions, or a small default ℕ/ℤ grid.
    """

    kinds = ("real_approximation",)

    def validate_claim(
        self, conjecture: LeanConjecture, request: ExperimentRequest
    ) -> str | None:
        statement = conjecture.statement
        if not isinstance(statement, LeanApproximation):
            return "real_approximation requires LeanApproximation"
        try:
            assignments = _assignments_for(statement, request)
            if statement.binders and not assignments:
                return (
                    "open real approximation needs sample assignments or a "
                    "finite binder domain"
                )
            probe = _probe_assignment(statement, assignments)
            _evaluate_real(statement.lhs, probe)
            _evaluate_real(statement.rhs, probe)
            if _evaluate_real(statement.tolerance, probe) <= 0:
                return "approximation tolerance must evaluate to a positive real"
            if not statement.binders:
                for assumption in statement.assumptions:
                    if not _evaluate_proposition(assumption, probe):
                        return "a formal side condition is numerically false"
        except (ValueError, ZeroDivisionError, TypeError, json.JSONDecodeError) as error:
            return str(error)
        return None

    def evaluate(
        self, conjecture: LeanConjecture, request: ExperimentRequest
    ) -> NumericalEvidence:
        statement = conjecture.statement
        if not isinstance(statement, LeanApproximation):
            return _experiment_error(
                conjecture, self.kinds[0], TypeError("expected LeanApproximation")
            )
        parameters = dict(request.parameters)
        try:
            precision = int(parameters.get("precision", "100"))
            if precision < 20:
                raise ValueError("precision must be at least 20 decimal digits")
            assignments = _assignments_for(statement, request)
            if statement.binders and not assignments:
                raise ValueError(
                    "open real approximation needs sample assignments or a "
                    "finite binder domain"
                )
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            return _experiment_error(conjecture, self.kinds[0], error)

        precisions = tuple(dict.fromkeys((precision, precision + 20, precision + 40)))
        if not statement.binders:
            return _evaluate_closed_assignment(
                conjecture, statement, assignments[0], precisions
            )
        return _evaluate_open_assignments(
            conjecture, statement, assignments, precisions
        )


def _evaluate_closed_assignment(
    conjecture: LeanConjecture,
    statement: LeanApproximation,
    environment: Mapping[str, object],
    precisions: Sequence[int],
) -> NumericalEvidence:
    runs: list[dict[str, object]] = []
    passed = True
    residual = mp.mpf("nan")
    try:
        for run_precision in precisions:
            with mp.workdps(run_precision):
                record = _precision_run(statement, environment, run_precision)
                residual = record["residual"]
                passed = passed and record["passed"]
                runs.append(
                    {
                        "precision": run_precision,
                        "signed_residual": record["signed_residual"],
                        "tolerance": record["tolerance"],
                        "assumptions_hold": record["assumptions_hold"],
                        "passed": record["passed"],
                    }
                )
    except (ValueError, ZeroDivisionError) as error:
        return _experiment_error(conjecture, GenericRealApproximationHandler.kinds[0], error)
    return NumericalEvidence(
        conjecture.identifier,
        "tested" if passed else "falsified",
        len(runs),
        applicable_samples=len(runs),
        counterexample=() if passed else (("signed_residual", str(residual)),),
        diagnostic=json.dumps(
            {
                "parameter_source": "formal_claim",
                "evaluator": "restricted-real-expression",
                "runs": runs,
            },
            ensure_ascii=False,
        ),
        evaluator=GenericRealApproximationHandler.kinds[0],
    )


def _evaluate_open_assignments(
    conjecture: LeanConjecture,
    statement: LeanApproximation,
    assignments: Sequence[Mapping[str, object]],
    precisions: Sequence[int],
) -> NumericalEvidence:
    records: list[dict[str, object]] = []
    applicable = 0
    try:
        for assignment in assignments:
            assignment_runs: list[dict[str, object]] = []
            assumptions_hold = True
            passed = True
            residual = mp.mpf("nan")
            for run_precision in precisions:
                with mp.workdps(run_precision):
                    record = _precision_run(statement, assignment, run_precision)
                    residual = record["residual"]
                    assumptions_hold = bool(record["assumptions_hold"])
                    passed = passed and record["passed"]
                    assignment_runs.append(
                        {
                            "precision": run_precision,
                            "signed_residual": record["signed_residual"],
                            "tolerance": record["tolerance"],
                            "assumptions_hold": record["assumptions_hold"],
                            "passed": record["passed"],
                        }
                    )
            if assumptions_hold:
                applicable += 1
            rendered = {
                name: mp.nstr(value, n=precisions[0])
                for name, value in assignment.items()
            }
            records.append(
                {
                    "assignment": rendered,
                    "assumptions_hold": assumptions_hold,
                    "passed": passed,
                    "runs": assignment_runs,
                }
            )
            if assumptions_hold and not passed:
                return NumericalEvidence(
                    conjecture.identifier,
                    "falsified",
                    len(records),
                    applicable_samples=applicable,
                    counterexample=tuple(rendered.items()),
                    diagnostic=json.dumps(
                        {
                            "parameter_source": "formal_claim",
                            "evaluator": "restricted-real-expression",
                            "assignments": records,
                        },
                        ensure_ascii=False,
                    ),
                    evaluator=GenericRealApproximationHandler.kinds[0],
                )
    except (ValueError, ZeroDivisionError) as error:
        return _experiment_error(conjecture, GenericRealApproximationHandler.kinds[0], error)
    if not applicable:
        return NumericalEvidence(
            conjecture.identifier,
            "inconclusive",
            len(records),
            applicable_samples=0,
            diagnostic=json.dumps(
                {
                    "parameter_source": "formal_claim",
                    "evaluator": "restricted-real-expression",
                    "assignments": records,
                },
                ensure_ascii=False,
            ),
            evaluator=GenericRealApproximationHandler.kinds[0],
        )
    return NumericalEvidence(
        conjecture.identifier,
        "tested",
        len(records),
        applicable_samples=applicable,
        diagnostic=json.dumps(
            {
                "parameter_source": "formal_claim",
                "evaluator": "restricted-real-expression",
                "assignments": records,
            },
            ensure_ascii=False,
        ),
        evaluator=GenericRealApproximationHandler.kinds[0],
    )


def _precision_run(
    statement: LeanApproximation,
    environment: Mapping[str, object],
    precision: int,
) -> dict[str, object]:
    assumptions_hold = all(
        _evaluate_proposition(item, environment) for item in statement.assumptions
    )
    if not assumptions_hold:
        return {
            "residual": mp.mpf("nan"),
            "signed_residual": "nan",
            "tolerance": "nan",
            "assumptions_hold": False,
            "passed": False,
        }
    lhs = _evaluate_real(statement.lhs, environment)
    rhs = _evaluate_real(statement.rhs, environment)
    tolerance = _evaluate_real(statement.tolerance, environment)
    residual = lhs - rhs
    passed = abs(residual) < tolerance
    return {
        "residual": residual,
        "signed_residual": mp.nstr(residual, n=precision),
        "tolerance": mp.nstr(tolerance, n=precision),
        "assumptions_hold": True,
        "passed": passed,
    }


_MAX_GENERIC_SAMPLES = 64
_SAMPLE_DOMAINS = {
    domain.lean_type.strip(): domain for domain in DEFAULT_SAMPLE_DOMAINS
}


def _assignments_for(
    statement: LeanApproximation, request: ExperimentRequest
) -> list[dict[str, object]]:
    if not statement.binders:
        return [{}]
    parameters = dict(request.parameters)
    if "samples" in parameters:
        return _parse_explicit_samples(parameters["samples"], statement.binders)
    extracted = _assignments_from_equality_assumptions(statement)
    if extracted:
        return extracted[:_MAX_GENERIC_SAMPLES]
    return _default_grid_assignments(statement.binders)[:_MAX_GENERIC_SAMPLES]


def _probe_assignment(
    statement: LeanApproximation,
    assignments: Sequence[Mapping[str, object]],
) -> Mapping[str, object]:
    for assignment in assignments:
        try:
            if all(
                _evaluate_proposition(item, assignment)
                for item in statement.assumptions
            ):
                return assignment
        except (ValueError, ZeroDivisionError):
            continue
    if statement.binders:
        return {binder.name: mp.mpf("1") for binder in statement.binders}
    return assignments[0]


def _parse_explicit_samples(
    raw: str, binders: Sequence[LeanBinder]
) -> list[dict[str, object]]:
    payload = json.loads(raw)
    if not isinstance(payload, list) or not payload:
        raise ValueError("samples must be a non-empty JSON array")
    names = tuple(binder.name for binder in binders)
    assignments: list[dict[str, object]] = []
    for index, item in enumerate(payload[:_MAX_GENERIC_SAMPLES]):
        if not isinstance(item, dict):
            raise ValueError(f"sample {index} must be an object")
        assignment: dict[str, object] = {}
        for name in names:
            if name not in item:
                raise ValueError(f"sample {index} is missing binder {name!r}")
            assignment[name] = _sample_value(item[name])
        assignments.append(assignment)
    return assignments


def _sample_value(value: object):
    if isinstance(value, bool) or value is None:
        raise ValueError("sample values must be numeric Lean terms")
    if isinstance(value, (int, float)):
        return mp.mpf(str(value))
    if isinstance(value, str):
        return _evaluate_real(value, {})
    raise ValueError("sample values must be numeric Lean terms")


def _assignments_from_equality_assumptions(
    statement: LeanApproximation,
) -> list[dict[str, object]]:
    binder_names = {binder.name for binder in statement.binders}
    found: list[dict[str, object]] = []
    seen: set[tuple[tuple[str, str], ...]] = set()
    for assumption in statement.assumptions:
        for clause in _split_top_level(assumption, "∨"):
            assignment: dict[str, object] = {}
            for conjunct in _split_top_level(_normalize_lean_term(clause), "∧"):
                witness = _equality_witness(conjunct, binder_names)
                if witness is None:
                    continue
                assignment[witness[0]] = witness[1]
            if binder_names <= assignment.keys():
                rendered = tuple(
                    (name, mp.nstr(assignment[name], n=20))
                    for name in sorted(binder_names)
                )
                if rendered in seen:
                    continue
                seen.add(rendered)
                found.append({name: assignment[name] for name in binder_names})
    return found


def _equality_witness(
    term: str, binder_names: set[str]
) -> tuple[str, object] | None:
    normalized = _normalize_lean_term(term)
    left, separator, right = normalized.partition("=")
    if separator != "=" or "≠" in left or "≠" in right:
        return None
    left = left.strip()
    right = right.strip()
    if left in binder_names:
        try:
            return left, _evaluate_real(right, {})
        except (ValueError, ZeroDivisionError):
            return None
    if right in binder_names:
        try:
            return right, _evaluate_real(left, {})
        except (ValueError, ZeroDivisionError):
            return None
    return None


def _default_grid_assignments(
    binders: Sequence[LeanBinder],
) -> list[dict[str, object]]:
    axes: list[list[tuple[str, object]]] = []
    for binder in binders:
        domain = _SAMPLE_DOMAINS.get(binder.type.strip())
        if domain is None:
            return []
        axis = [
            (binder.name, _evaluate_real(value.display, {}))
            for value in domain.values
        ]
        axes.append(axis)
    assignments: list[dict[str, object]] = []
    for combo in itertools.islice(itertools.product(*axes), _MAX_GENERIC_SAMPLES):
        assignments.append({name: value for name, value in combo})
    return assignments


def _split_top_level(source: str, separator: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    index = 0
    while index < len(source):
        character = source[index]
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
        elif depth == 0 and source.startswith(separator, index):
            parts.append(source[start:index])
            index += len(separator)
            start = index
            continue
        index += 1
    parts.append(source[start:])
    return [item.strip() for item in parts if item.strip()]


class _RealExpressionParser:
    """Small parser; deliberately not Python ``eval`` or a Lean interpreter."""

    _token = re.compile(
        r"\s*(?:(\d+(?:\.\d+)?)|([A-Za-z_][A-Za-z0-9_.']*)|(.))"
    )
    _numeric_ascription = re.compile(
        r"\(\s*(-?\d+(?:\.\d+)?)\s*:\s*(?:ℕ|Nat|ℤ|Int|ℚ|Rat|ℝ|Real)\s*\)"
    )

    def __init__(
        self,
        source: str,
        environment: Mapping[str, object] | None = None,
    ) -> None:
        source = self._numeric_ascription.sub(r"(\1)", source)
        self.environment = dict(environment or {})
        self.tokens: list[tuple[str, str]] = []
        position = 0
        while position < len(source):
            match = self._token.match(source, position)
            if match is None:
                raise ValueError("unsupported token in real expression")
            number, identifier, symbol = match.groups()
            if number is not None:
                self.tokens.append(("number", number))
            elif identifier is not None:
                self.tokens.append(("identifier", identifier))
            elif symbol and not symbol.isspace():
                self.tokens.append((symbol, symbol))
            position = match.end()
        self.index = 0

    def parse(self):
        value = self._additive()
        if self.index != len(self.tokens):
            raise ValueError(
                f"unsupported real-expression syntax near {self._peek()[1]!r}"
            )
        return value

    def parse_proposition(self) -> bool:
        value = self._disjunction()
        if self.index != len(self.tokens):
            raise ValueError(
                f"unsupported side condition near {self._peek()[1]!r}"
            )
        return value

    def _disjunction(self) -> bool:
        value = self._conjunction()
        while self._peek()[0] == "∨":
            self._take()
            other = self._conjunction()
            value = value or other
        return value

    def _conjunction(self) -> bool:
        value = self._comparison()
        while self._peek()[0] == "∧":
            self._take()
            other = self._comparison()
            value = value and other
        return value

    def _comparison(self) -> bool:
        kind, value = self._peek()
        if kind == "identifier" and value in {"True", "False"}:
            self._take()
            return value == "True"
        if self._next_is_parenthesized_proposition():
            self._expect("(")
            result = self._disjunction()
            self._expect(")")
            return result
        left = self._additive()
        operator = self._take_comparison()
        if operator is None:
            raise ValueError("unsupported side condition in generic real approximation")
        right = self._additive()
        if operator == "=":
            return left == right
        if operator == "≠":
            return left != right
        if operator == "<":
            return left < right
        if operator == ">":
            return left > right
        if operator == "≤":
            return left <= right
        if operator == "≥":
            return left >= right
        raise ValueError(f"unsupported comparison {operator!r}")

    def _next_is_parenthesized_proposition(self) -> bool:
        if self._peek()[0] != "(":
            return False
        depth = 0
        for kind, _value in self.tokens[self.index :]:
            if kind == "(":
                depth += 1
            elif kind == ")":
                depth -= 1
                if depth == 0:
                    break
            elif depth == 1 and kind in {"∧", "∨", "=", "≠", "<", ">", "≤", "≥"}:
                return True
        return False

    def _take_comparison(self) -> str | None:
        kind = self._peek()[0]
        if kind not in {"=", "≠", "<", ">", "≤", "≥"}:
            return None
        self._take()
        if kind == "<" and self._peek()[0] == "=":
            self._take()
            return "≤"
        if kind == ">" and self._peek()[0] == "=":
            self._take()
            return "≥"
        return kind

    def _additive(self):
        value = self._multiplicative()
        while self._peek()[0] in {"+", "-"}:
            operator = self._take()[0]
            other = self._multiplicative()
            value = value + other if operator == "+" else value - other
        return value

    def _multiplicative(self):
        value = self._power()
        while self._peek()[0] in {"*", "/"}:
            operator = self._take()[0]
            other = self._power()
            value = value * other if operator == "*" else value / other
        return value

    def _power(self):
        value = self._unary()
        if self._peek()[0] == "^":
            self._take()
            exponent = self._unary()
            if exponent != int(exponent):
                raise ValueError("only integer powers are supported")
            value = value ** int(exponent)
        return value

    def _unary(self):
        if self._peek()[0] == "+":
            self._take()
            return self._unary()
        if self._peek()[0] == "-":
            self._take()
            return -self._unary()
        return self._primary()

    def _primary(self):
        kind, value = self._take()
        if kind == "number":
            return mp.mpf(value)
        if kind == "(":
            result = self._additive()
            if self._peek()[0] == ":":
                self._take()
                type_token = self._take()
                if type_token[0] == "eof":
                    raise ValueError("expected a type after ':'")
            self._expect(")")
            return result
        if kind != "identifier":
            raise ValueError(f"unsupported real-expression token {value!r}")
        if value in self.environment:
            return self.environment[value]
        if value == "Real.pi":
            return mp.pi
        function = {
            "Real.exp": mp.exp,
            "Real.sqrt": mp.sqrt,
            "abs": abs,
        }.get(value)
        if function is None:
            raise ValueError(f"unsupported real-expression identifier {value!r}")
        return function(self._unary())

    def _peek(self) -> tuple[str, str]:
        return self.tokens[self.index] if self.index < len(self.tokens) else ("eof", "")

    def _take(self) -> tuple[str, str]:
        value = self._peek()
        if value[0] == "eof":
            raise ValueError("unexpected end of real expression")
        self.index += 1
        return value

    def _expect(self, kind: str) -> None:
        if self._take()[0] != kind:
            raise ValueError(f"expected {kind!r} in real expression")


def _evaluate_real(source: str, environment: Mapping[str, object]):
    return _RealExpressionParser(source, environment).parse()


def _evaluate_proposition(source: str, environment: Mapping[str, object]) -> bool:
    return _RealExpressionParser(source, environment).parse_proposition()


def _evaluate_closed_real(source: str):
    return _evaluate_real(source, {})


def _evaluate_closed_assumption(source: str) -> bool:
    return _evaluate_proposition(source, {})


def _normalize_lean_term(value: str) -> str:
    normalized = value.strip()
    while normalized.startswith("(") and normalized.endswith(")"):
        depth = 0
        wraps = True
        for index, character in enumerate(normalized):
            if character == "(":
                depth += 1
            elif character == ")":
                depth -= 1
                if depth == 0 and index != len(normalized) - 1:
                    wraps = False
                    break
        if not wraps:
            break
        normalized = normalized[1:-1].strip()
    return normalized


def _experiment_error(
    conjecture: LeanConjecture, evaluator: str, error: Exception
) -> NumericalEvidence:
    return NumericalEvidence(
        conjecture.identifier,
        "error",
        0,
        diagnostic=str(error),
        evaluator=evaluator,
    )
