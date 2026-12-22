from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from llamanujan.discovery import (
    Binder,
    Conjecture,
    DiscoveryEngine,
    Equation,
    CandidateAssessment,
    TransformationPlan,
)
from llamanujan.director import RoundDirective
from llamanujan.experiments import (
    NumericalEvidence, SympyEvaluator,
)


class CounterexampleAwareLLM:
    def __init__(self) -> None:
        self.received: NumericalEvidence | None = None

    def optimize_round(self, candidates, context, *, invalid=()):
        del invalid
        conjecture = candidates[0]
        if context.generation:
            return RoundDirective(assessments=tuple(
                CandidateAssessment(item.identifier, 0.8, True, "Supported revision.")
                for item in candidates
            ))
        evidence = next(
            item for item in context.numerical_evidence
            if item.conjecture_id == conjecture.identifier and item.status == "falsified"
        )
        self.received = evidence
        source = conjecture.statement
        assert isinstance(source, Equation)
        plan = TransformationPlan(
            conjecture.identifier,
            "counterexample_revision",
            1.0,
            "Use the concrete counterexample to correct the claim.",
            "Re-run the bounded counterexample search.",
            strategy="specialization",
        )
        revised = Conjecture(
                Equation(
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
        assessment = CandidateAssessment(
            conjecture.identifier,
            0.0,
            False,
            "The candidate was falsified.",
        )
        return RoundDirective((assessment,), (plan,), (revised,))


class NumericalPipelineTests(unittest.TestCase):
    def test_counterexample_filters_population_without_archiving_unassessed_work(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            notebook = Path(directory) / "sympy.json"
            false = Conjecture(
                Equation("false", "n + 1", "n", (Binder("n", "natural"),))
            )
            true = Conjecture(
                Equation("true", "n + 0", "n", (Binder("n", "natural"),))
            )
            engine = DiscoveryEngine(
                notebook,
                numerical_evaluators=(SympyEvaluator(),),
            )

            report = engine.discover((false, true))

        self.assertNotIn(false.identifier, {item.identifier for item in report.selected})
        self.assertIn(true.identifier, {item.identifier for item in report.selected})
        self.assertEqual(len(report.numerical_evidence), 2)
        self.assertFalse(notebook.exists())

    def test_counterexample_is_fed_back_to_llm_and_revision_is_rechecked(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            false = Conjecture(
                Equation("false", "n + 1", "n", (Binder("n", "natural"),))
            )
            llm = CounterexampleAwareLLM()
            engine = DiscoveryEngine(
                Path(directory) / "sympy.json",
                numerical_evaluators=(SympyEvaluator(),),
                llm=llm,  # type: ignore[arg-type]
                llm_selection=False,
            )

            report = engine.discover((false,), generations=2)

        self.assertFalse(report.llm_errors)
        self.assertIn("tested", {item.status for item in report.numerical_evidence})
        self.assertIsNotNone(llm.received)
        assert llm.received is not None
        self.assertEqual(dict(llm.received.counterexample), {"n": "0"})
        self.assertIn(
            "llm-specialization-counterexample_revision",
            {item.transformation for item in report.validated},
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
                assessment = CandidateAssessment(
                    source.identifier, 0.7, True, "Try one bounded repair."
                )
                plan = TransformationPlan(
                    source.identifier,
                    "numerical_test",
                    1.0,
                    "Retry the experiment once.",
                    "Use the local evaluator.",
                    strategy="numerical_test",
                )
                successor = Conjecture(
                    source.statement,
                    generation=context.generation + 1,
                    parent_ids=(source.identifier,),
                    transformation="llm-numerical_test",
                    evolution_strategy="numerical_test",
                    evolution_operation="numerical_test",
                    source_kind="llm",
                )
                return RoundDirective((assessment,), (plan,), (successor,))

        with tempfile.TemporaryDirectory() as directory:
            engine = DiscoveryEngine(
                Path(directory) / "sympy.json",
                numerical_evaluators=(AlwaysUnsupported(),),  # type: ignore[arg-type]
                llm=RepairingLLM(),  # type: ignore[arg-type]
                max_experiment_retries=1,
            )
            report = engine.discover(
                (Conjecture(Equation("identity", "1", "1")),),
                generations=4,
            )

        self.assertEqual(report.generations, 2)
        self.assertTrue(
            any("retry budget exhausted" in error for error in report.llm_errors)
        )


if __name__ == "__main__":
    unittest.main()
