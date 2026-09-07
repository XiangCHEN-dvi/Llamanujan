from __future__ import annotations

import math
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from llamanujan.formal import LeanResult
from llamanujan.lean_discovery import (
    LeanCandidateAssessment,
    LeanConjecture,
    LeanDiscoveryEngine,
    LeanProposition,
    LeanTransformationPlan,
)
from llamanujan.lean_llm import LeanRoundDirective
from llamanujan.structural_discovery import (
    ExactTermEvaluator,
    ExactSeriesEvaluator,
    SequenceStructureOperator,
    SeriesStructureOperator,
    discover_d_finite_equation,
    discover_p_recursive,
    rational_generating_function,
)
from llamanujan.template_search import (
    TemplateSearchOperator,
    discover_algebraic_generating_function,
    discover_hypergeometric_ratio,
    discover_nondominated_bounds,
    search_polynomial_continued_fractions,
)


class StructuralDiscoveryTests(unittest.TestCase):
    def test_safe_exact_dsl_supports_hypergeometric_terms(self) -> None:
        evaluator = ExactTermEvaluator(
            "factorial(6*n)/(factorial(3*n)*factorial(n)**3)"
        )

        self.assertEqual(evaluator.evaluate(0), 1)
        self.assertEqual(evaluator.evaluate(1), 120)
        with self.assertRaisesRegex(ValueError, "unsupported syntax"):
            ExactTermEvaluator("__import__('os').system('true')").evaluate(0)

    def test_discovers_factorial_p_recursive_relation_on_holdouts(self) -> None:
        values = tuple(Fraction(math.factorial(n)) for n in range(40))

        relation = discover_p_recursive(
            values, discovery_terms=28, max_order=3, max_degree=2
        )

        self.assertIsNotNone(relation)
        assert relation is not None
        self.assertEqual(relation.order, 1)
        self.assertEqual(relation.degree, 1)
        self.assertTrue(all(relation.residual(values, n) == 0 for n in range(39)))

    def test_discovers_exponential_differential_equation(self) -> None:
        coefficients = tuple(Fraction(1, math.factorial(n)) for n in range(40))

        equation = discover_d_finite_equation(
            coefficients, discovery_terms=28, max_order=2, max_degree=2
        )

        self.assertIsNotNone(equation)
        assert equation is not None
        self.assertEqual(equation.order, 1)
        self.assertTrue(
            all(
                equation.coefficient_residual(coefficients, n) == 0
                for n in range(39)
            )
        )

    def test_exact_formal_series_dsl_expands_and_discovers_structure(self) -> None:
        coefficients = ExactSeriesEvaluator("exp(x)/(1-x)").coefficients(8)

        self.assertEqual(
            coefficients[:5],
            (Fraction(1), Fraction(2), Fraction(5, 2), Fraction(8, 3), Fraction(65, 24)),
        )
        plan = LeanTransformationPlan(
            "seed",
            "series-structure",
            0.9,
            "Expand a motivated formal series.",
            "Validate relations on held-out coefficients.",
            parameters=(
                ("operator", "series-structure"),
                ("series_expression", "exp(x)"),
                ("discovery_terms", "24"),
                ("verification_terms", "8"),
            ),
        )

        evidence = SeriesStructureOperator().execute(plan, generation=1)[0]

        self.assertEqual(evidence.status, "supported")
        self.assertIsNotNone(evidence.payload["differential_equation"])

    def test_constant_recurrence_yields_rational_generating_function(self) -> None:
        fibonacci = [Fraction(0), Fraction(1)]
        for _ in range(38):
            fibonacci.append(fibonacci[-1] + fibonacci[-2])
        relation = discover_p_recursive(
            fibonacci, discovery_terms=28, max_order=3, max_degree=0
        )

        generating_function = rational_generating_function(fibonacci, relation)  # type: ignore[arg-type]

        self.assertEqual(
            generating_function,
            {
                "kind": "rational-generating-function",
                "numerator_coefficients": ["0", "1"],
                "denominator_coefficients": ["1", "-1", "-1"],
            },
        )

    def test_plan_driven_operator_returns_structured_local_evidence(self) -> None:
        plan = LeanTransformationPlan(
            conjecture_id="seed",
            operation="sequence-structure",
            priority=0.9,
            rationale="Search the exact coefficient family.",
            required_experiment="Use disjoint coefficient holdouts.",
            parameters=(
                ("operator", "sequence-structure"),
                ("term_expression", "factorial(n)"),
                ("discovery_terms", "24"),
                ("verification_terms", "8"),
            ),
        )

        evidence = SequenceStructureOperator().execute(plan, generation=1)[0]

        self.assertEqual(evidence.status, "supported")
        self.assertIsNotNone(evidence.payload["recurrence"])
        self.assertIn("held-out", evidence.summary)

    def test_engine_executes_structural_plan_before_next_llm_decision(self) -> None:
        seed = LeanConjecture(LeanProposition("seed", "True"))
        provider = _PlanningProvider(seed)
        with tempfile.TemporaryDirectory() as directory:
            report = LeanDiscoveryEngine(
                Path(directory) / "lean.json",
                verifier=_Verifier(),
                llm=provider,
                research_operators=(SequenceStructureOperator(),),
                require_numerical_support=False,
            ).discover((seed,), generations=2)

        self.assertEqual(report.generations, 2)
        self.assertTrue(provider.second_round_evidence)
        self.assertIn(
            "sequence-structure",
            {item.kind for item in provider.second_round_evidence},
        )
        self.assertIn(
            "local-search-campaign",
            {item.kind for item in provider.second_round_evidence},
        )

    def test_discovers_algebraic_generating_function_on_holdouts(self) -> None:
        # Catalan generating function satisfies F = 1 + x F^2.
        catalan = [Fraction(1)]
        for n in range(1, 40):
            catalan.append(
                sum(catalan[k] * catalan[n - 1 - k] for k in range(n))
            )

        relation = discover_algebraic_generating_function(
            catalan,
            discovery_terms=28,
            max_degree_x=2,
            max_degree_y=2,
        )

        self.assertIsNotNone(relation)
        assert relation is not None
        self.assertEqual(relation.degree_y, 2)
        self.assertIn("F(x)^2", relation.render())

    def test_discovers_hypergeometric_term_ratio(self) -> None:
        values = tuple(
            Fraction(math.factorial(2 * n), math.factorial(n) ** 2)
            for n in range(40)
        )

        relation = discover_hypergeometric_ratio(
            values,
            discovery_terms=28,
            max_numerator_degree=2,
            max_denominator_degree=2,
        )

        self.assertIsNotNone(relation)
        assert relation is not None
        self.assertTrue(
            all(relation.residual(values, n) == 0 for n in range(len(values) - 1))
        )

    def test_dalmatian_bounds_keep_only_informative_frontier(self) -> None:
        rows = [
            {"target": 2, "x": 2, "y": 5},
            {"target": 3, "x": 4, "y": 3},
            {"target": 5, "x": 5, "y": 8},
        ]

        bounds = discover_nondominated_bounds(
            rows, target="target", direction="upper", max_complexity=2
        )

        self.assertTrue(bounds)
        self.assertTrue(all(item.witnesses for item in bounds))
        self.assertTrue(
            all(
                target <= value
                for item in bounds
                for target, value in zip((2, 3, 5), item.values)
            )
        )

    def test_template_operator_batches_expressions_and_derived_observables(self) -> None:
        plan = LeanTransformationPlan(
            "seed",
            "template-search",
            0.9,
            "Search several structural families locally.",
            "Validate every relation on held-out exact terms.",
            parameters=(
                ("operator", "template-search"),
                ("term_expressions", '["factorial(n)", "binomial(2*n,n)"]'),
                ("templates", "recurrence,hypergeometric_ratio"),
                ("derived_observables", "difference,ratio,sum"),
                ("discovery_terms", "24"),
                ("verification_terms", "8"),
            ),
        )

        evidence = TemplateSearchOperator().execute(plan, generation=1)[0]

        self.assertEqual(evidence.status, "supported")
        self.assertGreaterEqual(len(evidence.payload["searched_observables"]), 6)
        self.assertTrue(evidence.payload["candidates"])

    def test_template_operator_runs_pslq_with_explicit_precision(self) -> None:
        plan = LeanTransformationPlan(
            "seed",
            "template-search",
            0.9,
            "Search a short integer relation locally.",
            "Recompute the relation independently at higher precision.",
            parameters=(
                ("operator", "template-search"),
                (
                    "integer_relation_values",
                    '["1.41421356237309504880168872420969807857", '
                    '"2.82842712474619009760337744841939615714", "1"]',
                ),
                ("integer_relation_labels", '["x", "y", "one"]'),
                ("precision", "38"),
                ("tolerance_digits", "32"),
                ("max_relation_coefficient", "20"),
            ),
        )

        evidence = TemplateSearchOperator().execute(plan, generation=1)[0]
        relations = [
            item for item in evidence.payload["candidates"]
            if item["kind"] == "integer-relation"
        ]

        self.assertEqual(len(relations), 1)
        self.assertEqual(relations[0]["coefficients"], [2, -1, 0])

    def test_rich_observable_transform_library_runs_locally(self) -> None:
        plan = LeanTransformationPlan(
            "seed",
            "template-search",
            0.9,
            "Compare mathematically meaningful derived observables.",
            "Validate discovered structure on held-out terms.",
            parameters=(
                ("operator", "template-search"),
                ("term_expression", "binomial(2*n,n)"),
                ("templates", "recurrence,algebraic_gf"),
                (
                    "observable_transforms",
                    '[{"kind":"difference","order":2},'
                    '{"kind":"subsequence","stride":2,"residue":1},'
                    '"binomial","binomial_inverse","self_convolution",'
                    '"factorial_normalize","derivative","integral",'
                    '"series_reciprocal","log_derivative","hadamard_square"]',
                ),
                ("discovery_terms", "24"),
                ("verification_terms", "8"),
            ),
        )

        evidence = TemplateSearchOperator().execute(plan, generation=1)[0]
        names = evidence.payload["searched_observables"]

        self.assertEqual(evidence.status, "supported")
        self.assertTrue(any(name.startswith("difference[order=2]") for name in names))
        self.assertTrue(any(name.startswith("subsequence[residue=1,stride=2]") for name in names))
        self.assertTrue(any(name.startswith("log_derivative") for name in names))

    def test_graffiti_search_supports_division_and_exact_roots(self) -> None:
        rows = [
            {"target": 2, "square": 4, "twice": 4},
            {"target": 3, "square": 9, "twice": 6},
            {"target": 5, "square": 25, "twice": 10},
        ]

        bounds = discover_nondominated_bounds(
            rows,
            target="target",
            direction="upper",
            max_complexity=2,
            operators=("divide", "sqrt"),
        )

        self.assertTrue(any(item.expression == "sqrt(square)" for item in bounds))

    def test_polynomial_continued_fraction_recovers_sqrt_two(self) -> None:
        candidates = search_polynomial_continued_fractions(
            "1.41421356237309504880168872420969807856967187537694807317667973799",
            precision=70,
            numerator_degree=0,
            denominator_degree=0,
            coefficient_bound=2,
            b0_radius=1,
            discovery_depth=24,
            validation_depth=64,
            tolerance_digits=30,
            max_parameter_combinations=1000,
        )

        self.assertTrue(
            any(
                item.b0 == 1 and item.numerator == (1,) and item.denominator == (2,)
                for item in candidates
            )
        )


class _Verifier:
    def verify(self, declaration, *, imports):
        del declaration, imports
        return LeanResult(("fake",), 0, "", "")


class _PlanningProvider:
    def __init__(self, seed: LeanConjecture) -> None:
        self.seed = seed
        self.calls = 0
        self.second_round_evidence = ()

    def optimize_round(self, candidates, context, *, invalid=()):
        del invalid
        self.calls += 1
        assessments = tuple(
            LeanCandidateAssessment(
                item.identifier,
                0.8,
                True,
                "Continue structural search.",
                correctness_score=0.8,
                novelty_score=0.8,
                simplicity_score=0.8,
                value_score=0.8,
            )
            for item in candidates
        )
        if self.calls == 1:
            plan = LeanTransformationPlan(
                self.seed.identifier,
                "sequence-structure",
                0.9,
                "Recover an exact recurrence.",
                "Use held-out exact terms.",
                parameters=(
                    ("operator", "sequence-structure"),
                    ("term_expression", "factorial(n)"),
                    ("discovery_terms", "24"),
                    ("verification_terms", "8"),
                ),
            )
            successor = LeanConjecture(
                LeanProposition("structural_search_pending", "True ∧ True"),
                generation=1,
                parent_ids=(self.seed.identifier,),
                transformation="llm-structural-plan",
                evolution_strategy="generalization",
                evolution_operation="sequence-structure",
                source_kind="llm",
            )
            return LeanRoundDirective(assessments, (plan,), (successor,))
        self.second_round_evidence = context.research_evidence
        return LeanRoundDirective(assessments=assessments)


if __name__ == "__main__":
    unittest.main()
