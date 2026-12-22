from __future__ import annotations

import itertools
import json
from dataclasses import asdict, dataclass
from typing import Literal, Protocol, TypeAlias

import sympy as sp

from .discovery import Conjecture, ExperimentRequest
from .symbolic import (
    Approximation, CompiledStatement, Equation, sample_value,
    Proposition, Statement, compile_statement,
)


NumericalEvidenceStatus: TypeAlias = Literal[
    "tested", "falsified", "inconclusive", "unsupported", "error"
]


@dataclass(frozen=True)
class NumericalEvidence:
    """Finite computational evidence; `tested` is deliberately not a proof status."""

    conjecture_id: str
    status: NumericalEvidenceStatus
    tested_samples: int
    applicable_samples: int | None = None
    counterexample: tuple[tuple[str, str], ...] = ()
    diagnostic: str = ""
    evaluator: str = "exact_finite"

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

    def evaluate(self, conjecture: Conjecture) -> NumericalEvidence:
        ...


_GRIDS = {
    "natural": (0, 1, 2, 3, 5, 8),
    "integer": (-3, -1, 0, 1, 2, 5),
    "rational": (-2, -1, 0, sp.S.Half, 1, 2),
    "boolean": (sp.false, sp.true),
}
_MAX_SAMPLES = 64


def _assignments(statement: Statement, compiled: CompiledStatement, samples: str | None):
    binders = statement.binders
    if not binders:
        return [{}]
    if samples is not None:
        rows = json.loads(samples, parse_float=str)
        if not isinstance(rows, list) or not 1 <= len(rows) <= _MAX_SAMPLES:
            raise ValueError("expected 1 to 64 sample objects")
        result = []
        for row in rows:
            if not isinstance(row, dict) or set(row) != {b.name for b in binders}:
                raise ValueError("sample keys must match the declared variables")
            result.append({b.symbol: sample_value(b, row[b.name]) for b in binders})
        return result

    # Recover finite families such as Or(And(Eq(d,19),Eq(k,96)), ...).
    witnesses = []
    for clause in sp.Or.make_args(sp.And(*compiled.assumptions)):
        values = {}
        for part in sp.And.make_args(clause):
            if isinstance(part, sp.Equality):
                for variable, value in (part.args, reversed(part.args)):
                    if variable.is_Symbol and value.is_number:
                        values[variable] = value
        if all(b.symbol in values for b in binders):
            witnesses.append({b.symbol: sample_value(b, values[b.symbol]) for b in binders})
    if witnesses:
        return witnesses[:_MAX_SAMPLES]
    if any(b.type not in _GRIDS for b in binders):
        raise ValueError("real variables require explicit samples or equality witnesses")
    grid = itertools.product(*(_GRIDS[b.type] for b in binders))
    return [
        {b.symbol: sample_value(b, v) for b, v in zip(binders, row)}
        for row in itertools.islice(grid, _MAX_SAMPLES)
    ]


def _truth(value: sp.Basic) -> bool | None:
    if value == sp.true:
        return True
    if value == sp.false:
        return False
    return None


def _check(statement: Statement, expressions: tuple[sp.Basic, ...], precision: int):
    if isinstance(statement, Proposition):
        return _truth(expressions[0]), []
    if any(x.is_real is False or x.is_finite is False for x in expressions):
        return None, []
    lhs, rhs = expressions[:2]
    residual = lhs - rhs
    if isinstance(statement, Equation):
        return sp.simplify(residual).is_zero, []
    tolerance = expressions[2]
    if tolerance.is_positive is not True:
        raise ValueError("tolerance must be positive at each applicable sample")

    # Substitute exact samples first. A precision disagreement is inconclusive.
    runs = []
    for digits in (precision, precision + 20, precision + 40):
        difference = residual.evalf(digits, strict=True)
        bound = tolerance.evalf(digits, strict=True)
        passed = _truth(abs(difference) < bound)
        runs.append({
            "precision": digits, "signed_residual": str(difference),
            "tolerance": str(bound), "passed": passed,
        })
    outcomes = {run["passed"] for run in runs}
    return (outcomes.pop() if len(outcomes) == 1 else None), runs


class SympyEvaluator:
    """Finite experiments on the same expression trees as the symbolic search."""

    name = "sympy"
    capabilities = ("exact_finite", "real_approximation")

    def evaluate(self, conjecture: Conjecture) -> NumericalEvidence:
        statement = conjecture.statement
        kind = "real_approximation" if isinstance(statement, Approximation) else "exact_finite"
        request = conjecture.experiment or ExperimentRequest(kind)
        if request.kind not in (kind, "unspecified"):
            return NumericalEvidence(conjecture.identifier, "unsupported", 0,
                                     diagnostic=f"expected {kind}", evaluator=request.kind)
        parameters = dict(request.parameters)
        try:
            compiled = compile_statement(statement)
            assignments = _assignments(statement, compiled, parameters.get("samples"))
            precision = int(parameters.get("precision", "100"))
            if not 20 <= precision <= 2000:
                raise ValueError("precision must be between 20 and 2000")
            return self._evaluate(conjecture, compiled, assignments, precision, kind)
        except (ArithmeticError, TypeError, ValueError, SyntaxError, RecursionError,
                NotImplementedError, sp.PrecisionExhausted) as error:
            return NumericalEvidence(conjecture.identifier, "error", 0,
                                     diagnostic=str(error), evaluator=kind)

    def _evaluate(self, conjecture, compiled, assignments, precision, kind):
        records = []
        applicable = 0
        uncertain = False
        counterexample = ()
        for row in assignments:
            compiled.check_limits(row)
            rendered = {str(k): str(v) for k, v in row.items()}
            condition = _truth(sp.And(*compiled.assumptions).xreplace(row))
            record = {"assignment": rendered, "assumptions_hold": condition}
            records.append(record)
            if condition is not True:
                uncertain |= condition is None
                continue
            applicable += 1
            if any(_truth(g.xreplace(row)) is not True for g in compiled.guards):
                record["diagnostic"] = "undefined expression at sample"
                uncertain = True
                continue
            expressions = tuple(expr.xreplace(row) for expr in compiled.expressions)
            passed, runs = _check(conjecture.statement, expressions, precision)
            record.update(passed=passed, runs=runs)
            if passed is False:
                counterexample = tuple(rendered.items()) or (("statement", conjecture.statement.name),)
                break
            uncertain |= passed is None
        status = "inconclusive" if uncertain or not applicable else "tested"
        if counterexample:
            status = "falsified"
        details = {"parameter_source": "symbolic_claim", "assignments": records}
        if not conjecture.statement.binders:
            details["runs"] = records[0].get("runs", [])
        return NumericalEvidence(
            conjecture.identifier, status, len(records), applicable_samples=applicable,
            counterexample=counterexample, diagnostic=json.dumps(details), evaluator=kind,
        )
