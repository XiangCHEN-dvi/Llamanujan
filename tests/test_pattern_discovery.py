from __future__ import annotations

import tempfile
import unittest
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

from llamanujan.formal import LeanResult, MathlibDeclaration
from llamanujan.formula_families import PolynomialLeanAdapter
from llamanujan.knowledge import KnowledgeIndex, KnowledgeRecord
from llamanujan.lean_discovery import (
    LeanCandidateAssessment,
    LeanConjecture,
    LeanDiscoveryEngine,
    LeanProposition,
)
from llamanujan.lean_llm import LeanRoundDirective
from llamanujan.pattern_discovery import (
    DiscoveryGraph,
    ParameterRange,
    discover_linear_recurrence,
    discover_polynomial,
    find_integer_relation,
    find_pslq_relation,
    run_exact_experiment,
    run_high_precision_experiment,
    run_mpmath_experiment,
)
from mpmath import mp


class PatternDiscoveryTests(unittest.TestCase):
    def test_recovers_sum_of_squares_polynomial_and_verifies_holdout(self) -> None:
        dataset = run_exact_experiment(
            "sum_of_squares",
            lambda n: sum(k * k for k in range(n + 1)),
            ParameterRange.consecutive(start=0, discovery_stop=5, verification_stop=12),
        )

        discovery = discover_polynomial(dataset, max_degree=5)

        self.assertEqual(discovery.status, "supported")
        assert discovery.formula is not None
        self.assertEqual(
            discovery.formula.coefficients,
            (Fraction(0), Fraction(1, 6), Fraction(1, 2), Fraction(1, 3)),
        )
        self.assertEqual(discovery.formula.integer_form(), (6, (0, 1, 3, 2)))
        self.assertEqual(discovery.verification_samples, 7)

    def test_recovers_fibonacci_recurrence_on_unseen_terms(self) -> None:
        fibonacci = [0, 1]
        for _ in range(18):
            fibonacci.append(fibonacci[-1] + fibonacci[-2])
        dataset = run_exact_experiment(
            "fibonacci",
            fibonacci.__getitem__,
            ParameterRange(tuple(range(10)), tuple(range(10, 18))),
        )

        discovery = discover_linear_recurrence(dataset, max_order=5)

        self.assertEqual(discovery.status, "supported")
        assert discovery.recurrence is not None
        self.assertEqual(discovery.recurrence.order, 2)
        self.assertEqual(discovery.recurrence.coefficients, (Fraction(1), Fraction(1)))

    def test_finds_short_high_precision_integer_relation(self) -> None:
        with localcontext() as context:
            context.prec = 80
            pi = Decimal("3.14159265358979323846264338327950288419716939937510")
            relation = find_integer_relation(
                (pi, pi * 2, Decimal(1)),
                max_coefficient=4,
                tolerance=Decimal("1e-45"),
            )

        self.assertIsNotNone(relation)
        assert relation is not None
        self.assertEqual(relation.coefficients, (2, -1, 0))

    def test_high_precision_observations_record_precision(self) -> None:
        observations = run_high_precision_experiment(
            lambda n: Decimal(n).sqrt(), (2, 3), precision=60
        )

        self.assertEqual(len(observations), 2)
        self.assertEqual(observations[0].precision, 60)
        self.assertTrue(observations[0].value.startswith("1.41421356"))

    def test_mpmath_backend_and_pslq_find_special_constant_relation(self) -> None:
        observations = run_mpmath_experiment(
            lambda n: mp.sqrt(n), (2,), precision=80
        )
        doubled = run_mpmath_experiment(
            lambda n: 2 * mp.sqrt(n), (2,), precision=80
        )
        relation = find_pslq_relation(
            (observations[0].value, doubled[0].value, 1),
            precision=70,
            max_coefficient=10,
        )

        self.assertTrue(observations[0].value.startswith("1.41421356"))
        self.assertIsNotNone(relation)
        assert relation is not None
        self.assertEqual(relation.coefficients, (2, -1, 0))

    def test_discovery_graph_requires_existing_endpoints(self) -> None:
        graph = DiscoveryGraph()
        data = graph.add_node("dataset", {"name": "sample"})
        pattern = graph.add_node("pattern", {"degree": 3})
        graph.connect(data, pattern, "interpolation")

        self.assertEqual(len(graph.nodes), 2)
        self.assertEqual(len(graph.edges), 1)
        with self.assertRaises(ValueError):
            graph.connect("missing", pattern, "invalid")

    def test_discovery_graph_round_trips_as_long_term_memory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "graph.json"
            graph = DiscoveryGraph()
            source = graph.add_node("experiment", {"samples": 10})
            target = graph.add_node("formula", {"degree": 3})
            graph.connect(source, target, "interpolation")
            graph.save(path)

            restored = DiscoveryGraph.load(path)

        self.assertEqual(restored.to_dict(), graph.to_dict())

    def test_polynomial_family_compiles_to_denominator_cleared_lean(self) -> None:
        dataset = run_exact_experiment(
            "successive_cubes",
            lambda n: (n + 1) ** 3 - n**3,
            ParameterRange.consecutive(start=0, discovery_stop=4, verification_stop=8),
        )
        discovery = discover_polynomial(dataset)

        conjecture = PolynomialLeanAdapter("(n + 1) ^ 3 - n ^ 3").supported_conjecture(
            discovery, name="successive_cube_polynomial"
        )

        self.assertIn("algorithmic-polynomial", conjecture.transformation)
        self.assertIn("3 * n ^ 2", conjecture.statement.rhs)
        self.assertIn("∀ (n : ℤ)", conjecture.statement.render_definition())


class KnowledgeIndexTests(unittest.TestCase):
    def test_hybrid_search_combines_text_and_formal_symbols(self) -> None:
        index = KnowledgeIndex(
            (
                KnowledgeRecord(
                    "Nat.add_comm", "mathlib", "natural addition commutative a + b = b + a", ("+", "="),
                ),
                KnowledgeRecord(
                    "Nat.mul_comm", "mathlib", "natural multiplication commutative a * b = b * a", ("*", "="),
                ),
            )
        )

        hits = index.search("commutative addition x + y = y + x", limit=2)

        self.assertEqual(hits[0].record.id, "Nat.add_comm")
        self.assertIn("+", hits[0].matched_symbols)

    def test_adds_mathlib_declarations(self) -> None:
        index = KnowledgeIndex()
        index.add_mathlib((MathlibDeclaration("Nat.Prime", "Nat.Prime : Nat → Prop"),))
        self.assertEqual(index.search("prime natural", limit=1)[0].record.id, "Nat.Prime")


class FakeVerifier:
    def verify(self, declaration: str, *, imports: tuple[str, ...]) -> LeanResult:
        return LeanResult(("fake",), 0, "", "")


class ContextCapturingLLM:
    def __init__(self) -> None:
        self.contexts = []

    def optimize_round(self, candidates, context, *, invalid=()):
        del invalid
        self.contexts.append(context)
        return LeanRoundDirective(
            assessments=tuple(
                LeanCandidateAssessment(
                    item.identifier, 0.5, False, "Context capture only."
                )
                for item in candidates
            )
        )


class KnowledgePipelineTests(unittest.TestCase):
    def test_retrieved_context_reaches_llm(self) -> None:
        index = KnowledgeIndex(
            (KnowledgeRecord("known-add", "notebook", "addition identity n + 0 = n", ("+", "=")),)
        )
        llm = ContextCapturingLLM()
        with tempfile.TemporaryDirectory() as directory:
            report = LeanDiscoveryEngine(
                Path(directory) / "lean.json",
                verifier=FakeVerifier(),  # type: ignore[arg-type]
                llm=llm,  # type: ignore[arg-type]
                knowledge_index=index,
                llm_goal="Discover an addition identity",
            ).discover((LeanConjecture(LeanProposition("seed", "∀ n : ℕ, n + 0 = n")),))

        self.assertEqual(report.knowledge_hits, ("known-add",))
        self.assertTrue(llm.contexts)
        self.assertIn("known-add", llm.contexts[0].mathlib_context[0])


if __name__ == "__main__":
    unittest.main()
