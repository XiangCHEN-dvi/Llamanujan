from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import sympy as sp

from llamanujan import (
    AlgebraicTransformation, Approximation, Binder, Conjecture, Equation,
    ExperimentRequest, Proposition, SympyEvaluator,
)
from llamanujan.discovery import (
    AddBothSidesTransformation, CanonicalEquationOrientation, CongruenceTransformation,
    MultiplyBothSidesTransformation, Notebook, PowerTransformation, SpecializationTransformation,
)
from llamanujan.symbolic import compile_statement


class SymbolicTests(unittest.TestCase):
    def test_candidate_identity_ignores_name_but_includes_domain(self):
        def candidate(name, domain):
            return Conjecture(Equation(name, "x", "x", (Binder("x", domain),)))

        first = candidate("a", "integer")
        self.assertEqual(first.identifier, candidate("b", "integer").identifier)
        self.assertNotEqual(first.identifier, candidate("a", "real").identifier)
        self.assertEqual(first.to_dict()["language"], "sympy")

    def test_validation_is_independent_of_truth(self):
        claim = Conjecture(Proposition("false_claim", "1 == 2")).validate()
        self.assertEqual(claim.status, "validated")
        self.assertTrue(SympyEvaluator().evaluate(claim).is_counterexample)

    def test_decimals_and_fractions_are_exact(self):
        statement = Equation("exact", "0.1 + 0.2", "3 / 10")
        compiled = compile_statement(statement)
        self.assertEqual(compiled.expressions, (sp.Rational(3, 10),) * 2)
        self.assertIs(compiled, compile_statement(statement))

    def test_rejects_non_math_syntax_and_undeclared_symbols(self):
        for term in ("__import__('os')", "pi.evalf()", "lambda: 1", "[1][0]",
                     "missing + 1", "x = 2", "2 ^ 3", "sqrt(-1)", "1/0", "2**10001"):
            with self.subTest(term=term):
                result = Conjecture(Equation("bad", term, "0")).validate()
                self.assertEqual(result.status, "invalid")
                self.assertTrue(result.diagnostic)

    def test_domains_predicates_and_tolerances(self):
        for name, domain in (("pi", "integer"), ("x", "complex"), ("x;", "real")):
            with self.assertRaises(ValueError):
                Binder(name, domain)
        n = Binder("n", "natural")
        for statement in (Proposition("bad", "n+1", (n,)), Equation("bad", "True", "1"),
                          Equation("bad", "n", "n", (n, n)),
                          Approximation("bad", "1", "2", "0")):
            self.assertEqual(Conjecture(statement).validate().status, "invalid")

    def test_numeric_values_are_not_boolean_flags(self):
        for predicate in ("not n", "n == True", "And(n, False)", "1/0 == 2",
                          "sqrt(n, 1) == 0", "factorial(-1) == 0", "1e-99999999 == 0"):
            with self.subTest(predicate=predicate):
                claim = Proposition("bad", predicate, (Binder("n", "natural"),))
                self.assertEqual(Conjecture(claim).validate().status, "invalid")

    def test_exact_finite_counterexample(self):
        claim = Equation("halves", "n//2", "n/2", (Binder("n", "natural"),))
        evidence = SympyEvaluator().evaluate(Conjecture(claim))
        self.assertEqual(evidence.status, "falsified")
        self.assertEqual(dict(evidence.counterexample), {"n": "1"})

    def test_substitution_cannot_bypass_argument_limits(self):
        request = ExperimentRequest("exact_finite", (("samples", '[{"n":10001}]'),))
        for expression in ("2**n", "factorial(n)", "fibonacci(n)"):
            claim = Equation("limit", expression, "0", (Binder("n", "natural"),))
            result = SympyEvaluator().evaluate(Conjecture(claim, experiment=request))
            self.assertEqual(result.status, "error")
            self.assertIn("evaluation limits", result.diagnostic)

    def test_boolean_grid(self):
        claim = Proposition("logic", "p or not p", (Binder("p", "boolean"),))
        evidence = SympyEvaluator().evaluate(Conjecture(claim))
        self.assertEqual(evidence.status, "tested")
        self.assertEqual(evidence.applicable_samples, 2)

    def test_samples_are_exact_and_checked_against_domain(self):
        request = ExperimentRequest("exact_finite", (("samples", '[{"x":"1/3"}]'),))
        for domain, expected in (("rational", "tested"), ("real", "tested"),
                                 ("integer", "error"), ("natural", "error")):
            claim = Equation("third", "3*x", "1", (Binder("x", domain),))
            result = SympyEvaluator().evaluate(Conjecture(claim, experiment=request))
            self.assertEqual(result.status, expected, result.diagnostic)

    def test_cancellation_preserves_domain_and_parent(self):
        claim = Equation("removable", "(n**2-1)/(n-1)", "n+1", (Binder("n", "integer"),))
        parent = Conjecture(claim)
        child, = AlgebraicTransformation("cancel").apply(parent)
        self.assertEqual(child.parent_ids, (parent.identifier,))
        self.assertEqual(child.symbolic_rule, "cancel")
        self.assertIn("Ne(n - 1, 0)", child.statement.assumptions)
        evaluator = SympyEvaluator()
        self.assertEqual(evaluator.evaluate(parent).status, "inconclusive")
        result = evaluator.evaluate(child)
        self.assertEqual(result.status, "tested")
        self.assertEqual(result.applicable_samples, result.tested_samples - 1)

    def test_equation_transformations(self):
        claim = Equation("identity", "(n+1)**2", "n*n+2*n+1", (Binder("n", "integer"),))
        parent = Conjecture(claim)
        for transform in (AddBothSidesTransformation("3"), MultiplyBothSidesTransformation("2"),
                          PowerTransformation(2), CongruenceTransformation("sin"),
                          AlgebraicTransformation("factor"), AlgebraicTransformation("expand")):
            child, = transform.apply(parent)
            self.assertEqual(child.parent_ids, (parent.identifier,))
            self.assertEqual(SympyEvaluator().evaluate(child).status, "tested")
        reverse = Conjecture(Equation("sum", "1+1", "2"))
        oriented, = CanonicalEquationOrientation().apply(reverse)
        self.assertEqual(oriented.statement.lhs, "2")

    def test_specialization_uses_symbols_and_respects_conditions(self):
        claim = Equation("identity", "n + nn", "nn + n",
                         (Binder("n", "natural"), Binder("nn", "integer")), ("n > 0",))
        parent = Conjecture(claim)
        self.assertFalse(SpecializationTransformation("0").apply(parent))
        child, = SpecializationTransformation("2").apply(parent)
        self.assertEqual(child.statement.binders, (Binder("nn", "integer"),))
        self.assertEqual(child.statement.lhs, "nn + 2")
        self.assertEqual(SympyEvaluator().evaluate(child).status, "tested")

    def test_no_vacuous_support(self):
        claim = Proposition("empty", "False", (Binder("n", "natural"),), ("n < 0",))
        result = SympyEvaluator().evaluate(Conjecture(claim))
        self.assertEqual(result.applicable_samples, 0)
        self.assertEqual(result.status, "inconclusive")

    def test_old_notebook_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "archive.json"
            old = json.dumps({"schema_version": 2, "conjectures": []})
            path.write_text(old, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unsupported"):
                Notebook(path)
            self.assertEqual(path.read_text(encoding="utf-8"), old)
