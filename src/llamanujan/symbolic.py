"""Restricted, exact SymPy expressions shared by search and experiments."""
from __future__ import annotations

import ast
import keyword
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import TypeAlias

import sympy as sp
from sympy.logic.boolalg import Boolean


DOMAINS = {
    "natural": {"integer": True, "nonnegative": True},
    "integer": {"integer": True},
    "rational": {"rational": True},
    "real": {"real": True},
    "boolean": {"boolean": True},
}
_CONSTANTS = {"pi": sp.pi, "E": sp.E, "True": sp.true, "False": sp.false}
_FUNCTIONS = {
    "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt, "Abs": sp.Abs, "abs": sp.Abs,
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "floor": sp.floor,
    "ceiling": sp.ceiling, "Mod": sp.Mod, "factorial": sp.factorial,
    "binomial": sp.binomial, "fibonacci": sp.fibonacci,
    "Eq": sp.Eq, "Ne": sp.Ne, "And": sp.And, "Or": sp.Or,
    "Not": sp.Not, "Implies": sp.Implies,
}
_COMPARISONS = {
    ast.Eq: sp.Eq, ast.NotEq: sp.Ne, ast.Gt: sp.Gt, ast.GtE: sp.Ge,
    ast.Lt: sp.Lt, ast.LtE: sp.Le,
}


@dataclass(frozen=True)
class Binder:
    name: str
    type: str

    def __post_init__(self) -> None:
        if (not self.name.isidentifier() or keyword.iskeyword(self.name)
                or self.name in _FUNCTIONS or self.name in _CONSTANTS):
            raise ValueError(f"invalid or reserved variable: {self.name}")
        if self.type not in DOMAINS:
            raise ValueError(f"unsupported variable domain: {self.type}")

    @property
    def symbol(self) -> sp.Symbol:
        return sp.Symbol(self.name, **DOMAINS[self.type])


@dataclass(frozen=True)
class Proposition:
    name: str
    proposition: str
    binders: tuple[Binder, ...] = ()
    assumptions: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {"kind": "proposition", **asdict(self)}


@dataclass(frozen=True)
class Equation:
    name: str
    lhs: str
    rhs: str
    binders: tuple[Binder, ...] = ()
    assumptions: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {"kind": "equation", **asdict(self)}


@dataclass(frozen=True)
class Approximation:
    name: str
    lhs: str
    rhs: str
    tolerance: str
    binders: tuple[Binder, ...] = ()
    assumptions: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {"kind": "approximation", **asdict(self)}


Statement: TypeAlias = Proposition | Equation | Approximation


@dataclass(frozen=True)
class CompiledStatement:
    expressions: tuple[sp.Basic, ...]
    assumptions: tuple[sp.Basic, ...]
    guards: tuple[sp.Basic, ...]
    bounded_arguments: tuple[sp.Basic, ...]

    def check_limits(self, row: dict[sp.Symbol, sp.Basic]) -> None:
        # Inner arguments precede enclosing powers and combinatorial functions.
        for argument in self.bounded_arguments:
            value = argument.xreplace(row)
            if value.is_real is not True or abs(value) > 10000:
                raise ValueError("sample exceeds expression evaluation limits")


class ExpressionBuilder:
    """Build SymPy nodes directly. Never evaluate model-supplied Python."""
    def __init__(self, binders: tuple[Binder, ...] = ()) -> None:
        self.names = {b.name: b.symbol for b in binders}
        if len(self.names) != len(binders):
            raise ValueError("duplicate variable")
        self.booleans = {b.symbol for b in binders if b.type == "boolean"}
        self.guards: list[sp.Basic] = []
        self.bounded_arguments: list[sp.Basic] = []

    def _is_predicate(self, value: sp.Basic) -> bool:
        return value in self.booleans or (
            isinstance(value, Boolean) and not isinstance(value, sp.Expr)
        )

    def _require(self, values, *, predicate: bool = False) -> None:
        if any(self._is_predicate(value) != predicate for value in values):
            raise ValueError("expected a predicate" if predicate else "expected a number")

    def _check_comparison(self, a, b, equality: bool) -> None:
        if equality and self._is_predicate(a) and self._is_predicate(b):
            return
        self._require((a, b))

    def parse(self, source: str, *, predicate: bool = False) -> sp.Basic:
        source = source.strip()
        if not source or len(source) > 24000:
            raise ValueError("empty or oversized expression")
        tree = ast.parse(source, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 2048:
            raise ValueError("expression too large")
        value = self._build(tree.body, source)
        self._require((value,), predicate=predicate)
        return value

    def _build(self, node: ast.AST, source: str) -> sp.Basic:
        # Reject invalid intermediate values before comparisons can hide them.
        value = self._node(node, source)
        if not self._is_predicate(value) and (
            value.is_real is False or value.has(sp.zoo, sp.oo, -sp.oo, sp.nan)
        ):
            raise ValueError("expression outside the finite real domain")
        return value

    def _node(self, node: ast.AST, source: str) -> sp.Basic:
        def visit(arg: ast.AST) -> sp.Basic:
            return self._build(arg, source)

        if isinstance(node, ast.Name):
            if node.id in self.names:
                return self.names[node.id]
            if node.id in _CONSTANTS:
                return _CONSTANTS[node.id]
            raise ValueError(f"undeclared symbol: {node.id}")
        if isinstance(node, ast.Constant):
            if type(node.value) is bool:
                return sp.true if node.value else sp.false
            if type(node.value) in (int, float):
                literal = ast.get_source_segment(source, node)
                if len(literal) > 500 or abs(node.value) == float("inf"):
                    raise ValueError("numeric literal too large")
                exponent = re.search(r"[eE]([+-]?[0-9_]+)$", literal)
                if exponent and abs(int(exponent[1])) > 10000:
                    raise ValueError("numeric exponent too large")
                return sp.Rational(literal)
        if isinstance(node, ast.UnaryOp):
            arg = visit(node.operand)
            self._require((arg,), predicate=isinstance(node.op, (ast.Not, ast.Invert)))
            if isinstance(node.op, ast.USub):
                return -arg
            if isinstance(node.op, ast.UAdd):
                return arg
            if isinstance(node.op, (ast.Not, ast.Invert)):
                return sp.Not(arg)
        if isinstance(node, ast.BinOp):
            a, b = visit(node.left), visit(node.right)
            op = node.op
            self._require((a, b), predicate=isinstance(op, (ast.BitAnd, ast.BitOr)))
            if isinstance(op, ast.Add):
                return a + b
            if isinstance(op, ast.Sub):
                return a - b
            if isinstance(op, ast.Mult):
                return a * b
            if isinstance(op, (ast.Div, ast.FloorDiv, ast.Mod)):
                self.guards.append(sp.Ne(b, 0))
                if isinstance(op, ast.Mod):
                    return sp.Mod(a, b)
                return sp.floor(a / b) if isinstance(op, ast.FloorDiv) else a / b
            if isinstance(op, ast.Pow):
                if b.is_number and (b.is_real is not True or abs(b) > 10000):
                    raise ValueError("unsupported exponent")
                if b.free_symbols:
                    self.bounded_arguments.append(b)
                if a.is_Rational and b.is_Integer:
                    bits = max(int(a.p).bit_length(), int(a.q).bit_length())
                    if bits * abs(int(b)) > 100000:
                        raise ValueError("power result too large")
                if b.is_nonnegative is not True:
                    self.guards.append(sp.Or(sp.Ne(a, 0), b >= 0))
                if b.is_integer is not True:
                    self.guards.append(a >= 0)
                return a ** b
            if isinstance(op, ast.BitAnd):
                return sp.And(a, b)
            if isinstance(op, ast.BitOr):
                return sp.Or(a, b)
        if isinstance(node, ast.Compare):
            args = [visit(node.left), *map(visit, node.comparators)]
            if all(type(op) in _COMPARISONS for op in node.ops):
                for op, a, b in zip(node.ops, args, args[1:]):
                    self._check_comparison(a, b, isinstance(op, (ast.Eq, ast.NotEq)))
                return sp.And(*(_COMPARISONS[type(op)](a, b)
                                for op, a, b in zip(node.ops, args, args[1:])))
        if isinstance(node, ast.BoolOp):
            args = list(map(visit, node.values))
            self._require(args, predicate=True)
            return (sp.And if isinstance(node.op, ast.And) else sp.Or)(*args)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            if name in _FUNCTIONS:
                arity = 2 if name in {"Eq", "Ne", "Implies", "binomial", "Mod"} else 1
                if name not in {"And", "Or"} and len(node.args) != arity:
                    raise ValueError(f"{name} expects {arity} arguments")
                args = list(map(visit, node.args))
                if name in {"Eq", "Ne"}:
                    self._check_comparison(*args, equality=True)
                else:
                    self._require(args, predicate=name in {"And", "Or", "Not", "Implies"})
                if name in {"factorial", "binomial", "fibonacci"}:
                    if any(a.is_number and abs(a) > 10000 for a in args):
                        raise ValueError("combinatorial argument too large")
                    self.bounded_arguments.extend(a for a in args if a.free_symbols)
                if name == "factorial":
                    self.guards.append(args[0] >= 0)
                if name == "tan":
                    self.guards.append(sp.Ne(sp.cos(args[0]), 0))
                if name == "sqrt":
                    self.guards.append(args[0] >= 0)
                if name == "log":
                    self.guards.append(args[0] > 0)
                if name == "Mod":
                    self.guards.append(sp.Ne(args[1], 0))
                return _FUNCTIONS[name](*args)
        raise ValueError(f"unsupported expression: {ast.unparse(node)[:120]}")


@lru_cache(maxsize=1024)
def compile_statement(statement: Statement) -> CompiledStatement:
    if not statement.name.isidentifier():
        raise ValueError("invalid statement name")
    builder = ExpressionBuilder(statement.binders)
    assumptions = tuple(builder.parse(a, predicate=True) for a in statement.assumptions)
    if isinstance(statement, Proposition):
        expressions = (builder.parse(statement.proposition, predicate=True),)
    else:
        expressions = (builder.parse(statement.lhs), builder.parse(statement.rhs))
        if isinstance(statement, Approximation):
            tolerance = builder.parse(statement.tolerance)
            if tolerance.is_positive is False:
                raise ValueError("tolerance must be positive")
            expressions += (tolerance,)
    guards = tuple(dict.fromkeys(g for g in builder.guards if g != sp.true))
    if sp.false in guards:
        raise ValueError("undefined expression")
    return CompiledStatement(expressions, assumptions, guards, tuple(builder.bounded_arguments))


def sample_value(binder: Binder, value: object) -> sp.Basic:
    if isinstance(value, sp.Basic):
        number = value
    else:
        builder = ExpressionBuilder()
        number = builder.parse(str(value), predicate=binder.type == "boolean")
        if any(g != sp.true for g in builder.guards):
            raise ValueError("undefined sample")
    if binder.type == "boolean":
        valid = number in (sp.true, sp.false)
    elif binder.type == "natural":
        valid = number.is_integer and number.is_nonnegative
    else:
        valid = getattr(number, "is_" + binder.type)
    if not valid or (binder.type != "boolean" and not number.is_finite):
        raise ValueError(f"invalid {binder.type} sample for {binder.name}")
    return number
