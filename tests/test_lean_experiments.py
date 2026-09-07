from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path

from llamanujan.formal import LeanResult
from llamanujan.lean_discovery import (
    AddBothSidesTransformation,
    LeanBinder,
    LeanConjecture,
    LeanDiscoveryEngine,
    LeanEquation,
    MultiplyBothSidesTransformation,
    PowerTransformation,
    SpecializationTransformation,
    LeanCandidateAssessment,
    LeanTransformationPlan,
)
from llamanujan.lean_llm import LeanRoundDirective
from llamanujan.lean_experiments import (
    ExperimentSpec,
    LeanNumericalEvaluator,
    NumericalEvidence,
)


class FakeProject:
    def __init__(self, false_index: int | None = None) -> None:
        self.false_index = false_index
        self.source = ""

    def run_source(self, source: str, *, filename: str) -> LeanResult:
        self.source = source
        indexes = [
            int(match.group(1))
            for line in source.splitlines()
            if (match := re.search(r"LLAMANUJAN_NUMERIC (\d+)", line))
        ]
        output = "\n".join(
            f"LLAMANUJAN_NUMERIC {index} "
            f"true {'false' if index == self.false_index else 'true'}"
            for index in indexes
        )
        return LeanResult(("fake-lean",), 0, output, "")


class FakeVerifier:
    def verify(self, declaration: str, *, imports: tuple[str, ...]) -> LeanResult:
        return LeanResult(("fake-lean",), 0, "", "")


class FixedEvaluator:
    name = "fixed"

    def __init__(self, false_id: str) -> None:
        self.false_id = false_id

    def evaluate(self, conjecture: LeanConjecture) -> NumericalEvidence:
        if conjecture.identifier == self.false_id:
            return NumericalEvidence(
                conjecture.identifier,
                "falsified",
                1,
                counterexample=(("n", "0"),),
                evaluator=self.name,
            )
        return NumericalEvidence(
            conjecture.identifier, "tested", 4, evaluator=self.name
        )


class CounterexampleAwareLLM:
    def __init__(self) -> None:
        self.received: NumericalEvidence | None = None

    def optimize_round(self, candidates, context, *, invalid=()):
        del invalid
        conjecture = candidates[0]
        evidence = next(
            item for item in context.numerical_evidence
            if item.conjecture_id == conjecture.identifier and item.status == "falsified"
        )
        self.received = evidence
        source = conjecture.statement
        assert isinstance(source, LeanEquation)
        plan = LeanTransformationPlan(
            conjecture.identifier,
            "counterexample_revision",
            1.0,
            "Use the concrete counterexample to correct the claim.",
            "Re-run the bounded counterexample search.",
            strategy="specialization",
        )
        revised = LeanConjecture(
                LeanEquation(
                    "corrected",
                    "n + 0",
                    "n",
                    source.binders,
                    source.assumptions,
                ),
                generation=context.generation + 1,
                parent_ids=(conjecture.identifier,),
                transformation="llm-specialization-counterexample_revision",
                evolution_strategy="specialization",
                evolution_operation="counterexample_revision",
                source_kind="llm",
            )
        assessment = LeanCandidateAssessment(
            conjecture.identifier,
            0.0,
            False,
            "The candidate was falsified.",
        )
        return LeanRoundDirective((assessment,), (plan,), (revised,))


class LeanNumericalEvaluatorTests(unittest.TestCase):
    def test_batches_samples_and_returns_first_counterexample(self) -> None:
        project = FakeProject(false_index=1)
        evaluator = LeanNumericalEvaluator(  # type: ignore[arg-type]
            project, spec=ExperimentSpec(max_samples=3)
        )
        candidate = LeanConjecture(
            LeanEquation(
                "false_formula",
                "n + 1",
                "n",
                (LeanBinder("n", "ℕ"),),
            ),
            status="elaborated",
        )

        evidence = evaluator.evaluate(candidate)

        self.assertEqual(evidence.status, "falsified")
        self.assertEqual(evidence.tested_samples, 2)
        self.assertEqual(evidence.applicable_samples, 2)
        self.assertEqual(dict(evidence.counterexample), {"n": "1"})
        self.assertIn("decide", project.source)
        self.assertIn("fun (n : ℕ)", project.source)

    def test_reports_unsupported_binder_without_running_lean(self) -> None:
        project = FakeProject()
        candidate = LeanConjecture(
            LeanEquation("real_formula", "x", "x", (LeanBinder("x", "ℝ"),))
        )

        evidence = LeanNumericalEvaluator(project).evaluate(candidate)  # type: ignore[arg-type]

        self.assertEqual(evidence.status, "unsupported")
        self.assertEqual(project.source, "")


class RichTransformationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.candidate = LeanConjecture(
            LeanEquation(
                "identity",
                "n + 0",
                "n",
                (LeanBinder("n", "ℤ"),),
            )
        )

    def test_algebraic_maps_have_formal_rules(self) -> None:
        added = AddBothSidesTransformation("1").apply(self.candidate)[0]
        multiplied = MultiplyBothSidesTransformation("2").apply(self.candidate)[0]
        powered = PowerTransformation(2).apply(self.candidate)[0]

        self.assertIn("+ (1)", added.statement.lhs)
        self.assertIn("* (2)", multiplied.statement.lhs)
        self.assertIn("^ 2", powered.statement.lhs)
        self.assertEqual(added.formal_rule, "Llamanujan.Equation.add_right_holds")
        self.assertEqual(
            multiplied.formal_rule, "Llamanujan.Equation.multiply_right_holds"
        )
        self.assertEqual(powered.formal_rule, "Llamanujan.Equation.pow_holds")

    def test_specialization_removes_first_binder_without_text_substitution(self) -> None:
        specialized = SpecializationTransformation("2", "at_two").apply(
            self.candidate
        )[0]

        self.assertEqual(specialized.statement.binders, ())
        self.assertIn("fun (n : ℤ)", specialized.statement.lhs)
        self.assertIn(") (2)", specialized.statement.lhs)
        self.assertEqual(
            specialized.formal_rule, "Llamanujan.specializationTransformation"
        )


class NumericalPipelineTests(unittest.TestCase):
    def test_counterexample_filters_population_without_archiving_unassessed_work(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            notebook = Path(directory) / "lean.json"
            false = LeanConjecture(
                LeanEquation("false", "n + 1", "n", (LeanBinder("n", "ℕ"),))
            )
            true = LeanConjecture(
                LeanEquation("true", "n + 0", "n", (LeanBinder("n", "ℕ"),))
            )
            engine = LeanDiscoveryEngine(
                notebook,
                verifier=FakeVerifier(),  # type: ignore[arg-type]
                numerical_evaluators=(FixedEvaluator(false.identifier),),
            )

            report = engine.discover((false, true))

        self.assertNotIn(false.identifier, {item.identifier for item in report.selected})
        self.assertIn(true.identifier, {item.identifier for item in report.selected})
        self.assertEqual(len(report.numerical_evidence), 2)
        self.assertFalse(notebook.exists())

    def test_counterexample_is_fed_back_to_llm_and_revision_is_rechecked(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            false = LeanConjecture(
                LeanEquation("false", "n + 1", "n", (LeanBinder("n", "ℕ"),))
            )
            llm = CounterexampleAwareLLM()
            engine = LeanDiscoveryEngine(
                Path(directory) / "lean.json",
                verifier=FakeVerifier(),  # type: ignore[arg-type]
                numerical_evaluators=(FixedEvaluator(false.identifier),),
                llm=llm,  # type: ignore[arg-type]
                llm_selection=False,
            )

            report = engine.discover((false,), generations=2)

        self.assertIsNotNone(llm.received)
        assert llm.received is not None
        self.assertEqual(dict(llm.received.counterexample), {"n": "0"})
        self.assertIn(
            "llm-specialization-counterexample_revision",
            {item.transformation for item in report.elaborated},
        )

    def test_repeated_experiment_failure_exhausts_retry_budget(self) -> None:
        class AlwaysUnsupported:
            name = "always-unsupported"

            def evaluate(self, conjecture):
                return NumericalEvidence(
                    conjecture.identifier,
                    "unsupported",
                    0,
                    diagnostic="same unsupported capability",
                    evaluator=self.name,
                )

        class RepairingLLM:
            def optimize_round(self, candidates, context, *, invalid=()):
                source = candidates[0]
                assessment = LeanCandidateAssessment(
                    source.identifier, 0.7, True, "Try one bounded repair."
                )
                plan = LeanTransformationPlan(
                    source.identifier,
                    "numerical_test",
                    1.0,
                    "Retry the experiment once.",
                    "Use the local evaluator.",
                    strategy="numerical_test",
                )
                successor = LeanConjecture(
                    source.statement,
                    generation=context.generation + 1,
                    parent_ids=(source.identifier,),
                    transformation="llm-numerical_test",
                    evolution_strategy="numerical_test",
                    evolution_operation="numerical_test",
                    source_kind="llm",
                )
                return LeanRoundDirective((assessment,), (plan,), (successor,))

        with tempfile.TemporaryDirectory() as directory:
            engine = LeanDiscoveryEngine(
                Path(directory) / "lean.json",
                verifier=FakeVerifier(),  # type: ignore[arg-type]
                numerical_evaluators=(AlwaysUnsupported(),),  # type: ignore[arg-type]
                llm=RepairingLLM(),  # type: ignore[arg-type]
                max_experiment_retries=1,
            )
            report = engine.discover(
                (LeanConjecture(LeanEquation("identity", "1", "1")),),
                generations=4,
            )

        self.assertEqual(report.generations, 2)
        self.assertTrue(
            any("retry budget exhausted" in error for error in report.llm_errors)
        )


if __name__ == "__main__":
    unittest.main()
