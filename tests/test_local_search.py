from __future__ import annotations

import unittest
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

from llamanujan.lean_discovery import (
    LeanConjecture,
    LeanCandidateAssessment,
    LeanDiscoveryEngine,
    LeanProposition,
    LeanTransformationPlan,
)
from llamanujan.lean_experiments import NumericalEvidence
from llamanujan.lean_llm import LeanRoundDirective
from llamanujan.formal import LeanResult
from llamanujan.local_search import (
    LocalSearchBudget,
    LocalSearchCampaign,
    expand_plan_sweeps,
)
from llamanujan.research_evidence import ResearchEvidence


@dataclass(frozen=True)
class _AppendTransformation:
    name: str = "append-step"
    formal_rule: str = "Llamanujan.Equation.symm_holds_iff"

    def apply(self, conjecture):
        statement = conjecture.statement
        assert isinstance(statement, LeanProposition)
        return (
            LeanConjecture(
                replace(
                    statement,
                    name=f"step_{conjecture.generation + 1}",
                    proposition=f"({statement.proposition}) ∧ True",
                ),
                generation=conjecture.generation + 1,
                parent_ids=(conjecture.identifier,),
                transformation=self.name,
                formal_rule=self.formal_rule,
                source_kind="local-manipulation",
            ),
        )


class _FalsifiesEverything:
    name = "counterexample-search"

    def evaluate(self, conjecture):
        return NumericalEvidence(
            conjecture.identifier,
            "falsified",
            1,
            counterexample={"n": "0"},
            evaluator=self.name,
        )


class _SupportsEverything:
    name = "bounded-check"

    def evaluate(self, conjecture):
        return NumericalEvidence(
            conjecture.identifier,
            "tested",
            10,
            evaluator=self.name,
        )


class _Verifier:
    def verify(self, declaration, *, imports):
        del declaration, imports
        return LeanResult(("fake",), 0, "", "")


class _SweepOperator:
    name = "sweep-operator"
    capability = "sweep-operator: requires value"

    def __init__(self) -> None:
        self.values = []

    def supports(self, plan):
        return dict(plan.parameters).get("operator") == self.name

    def execute(self, plan, generation):
        value = dict(plan.parameters)["value"]
        self.values.append(value)
        return (
            ResearchEvidence(
                f"sweep-{value}",
                "sweep-result",
                f"Evaluated value {value}.",
                self.name,
                generation,
                payload={"value": value},
                status="supported",
            ),
        )


class _PlanningDummy:
    def __init__(self, seed) -> None:
        self.seed = seed
        self.calls = 0

    def optimize_round(self, candidates, context, *, invalid=()):
        del invalid
        self.calls += 1
        assessments = tuple(
            LeanCandidateAssessment(
                item.identifier,
                0.9,
                True,
                "Retain for the campaign test.",
            )
            for item in candidates
        )
        if self.calls > 1:
            return LeanRoundDirective(assessments=assessments)
        plan = LeanTransformationPlan(
            self.seed.identifier,
            "sweep-operator",
            0.9,
            "Search several local values.",
            "Validate each value independently.",
            parameters=(
                ("operator", "sweep-operator"),
                ("sweep.value", '["a", "b", "c"]'),
            ),
        )
        successor = LeanConjecture(
            LeanProposition("successor", "True ∧ True"),
            generation=1,
            parent_ids=(self.seed.identifier,),
            transformation="llm-generalization-sweep-operator",
            evolution_strategy="generalization",
            evolution_operation="sweep-operator",
            source_kind="dummy-llm",
        )
        return LeanRoundDirective(assessments, (plan,), (successor,))


class LocalSearchCampaignTests(unittest.TestCase):
    def test_explicit_empty_symbolic_operator_set_runs_no_transformations(self) -> None:
        seed = LeanConjecture(LeanProposition("seed", "True"))
        plan = LeanTransformationPlan(
            seed.identifier,
            "numerical-test-only",
            0.8,
            "Do not manipulate the statement.",
            "Run only the requested experiment.",
            parameters=(("symbolic_operators", "[]"),),
            strategy="numerical_test",
            research_state="untested_claim",
        )

        result = LocalSearchCampaign(
            (_AppendTransformation(),),
            (_SupportsEverything(),),
            maximum_budget=LocalSearchBudget(),
        ).run((seed,), (plan,), generation=0, excluded_ids=set())

        self.assertEqual(result.generated, ())
        self.assertEqual(result.programs[0].symbolic_operators, ())

    def test_counterexample_stops_symbolic_branch_before_next_layer(self) -> None:
        seed = LeanConjecture(LeanProposition("seed", "True"))
        result = LocalSearchCampaign(
            (_AppendTransformation(),),
            (_FalsifiesEverything(),),
            maximum_budget=LocalSearchBudget(
                symbolic_depth=4,
                symbolic_candidates=100,
                numerical_evaluations=100,
                frontier_size=10,
                lean_validations=10,
                operator_variants=10,
            ),
        ).run((seed,), (), generation=0, excluded_ids=set())

        self.assertEqual(result.layer_sizes, (1,))
        self.assertEqual(len(result.generated), 1)
        self.assertEqual(result.frontier, ())
        self.assertEqual(result.numerical_evidence[0].status, "falsified")

    def test_supported_branch_expands_repeatedly_within_budget(self) -> None:
        seed = LeanConjecture(LeanProposition("seed", "True"))
        result = LocalSearchCampaign(
            (_AppendTransformation(),),
            (_SupportsEverything(),),
            maximum_budget=LocalSearchBudget(
                symbolic_depth=3,
                symbolic_candidates=10,
                numerical_evaluations=10,
                frontier_size=4,
                lean_validations=2,
                operator_variants=10,
            ),
        ).run((seed,), (), generation=0, excluded_ids=set())

        self.assertEqual(result.layer_sizes, (1, 1, 1))
        self.assertEqual(len(result.generated), 3)
        self.assertEqual(len(result.numerical_evidence), 3)
        self.assertEqual(len(result.frontier), 2)

    def test_parameter_sweep_is_cartesian_and_budgeted(self) -> None:
        plan = LeanTransformationPlan(
            "source",
            "template-search",
            0.8,
            "Search a bounded family.",
            "Use held-out validation.",
            parameters=(
                ("operator", "template-search"),
                ("sweep.max_recurrence_order", '[2, 3, 4]'),
                ("sweep.max_recurrence_degree", '[1, 2]'),
            ),
        )

        variants = expand_plan_sweeps(plan, limit=4)

        self.assertEqual(len(variants), 4)
        self.assertTrue(
            all("sweep." not in key for item in variants for key, _ in item.parameters)
        )
        combinations = {
            (
                dict(item.parameters)["max_recurrence_order"],
                dict(item.parameters)["max_recurrence_degree"],
            )
            for item in variants
        }
        self.assertEqual(len(combinations), 4)

    def test_engine_executes_whole_sweep_before_one_next_round_call(self) -> None:
        seed = LeanConjecture(LeanProposition("seed", "True"))
        provider = _PlanningDummy(seed)
        operator = _SweepOperator()
        with tempfile.TemporaryDirectory() as directory:
            report = LeanDiscoveryEngine(
                Path(directory) / "notebook.json",
                verifier=_Verifier(),  # type: ignore[arg-type]
                llm=provider,  # type: ignore[arg-type]
                numerical_evaluators=(_SupportsEverything(),),
                research_operators=(operator,),
                local_search_operator_variant_limit=10,
            ).discover((seed,), generations=2)

        self.assertEqual(provider.calls, 2)
        self.assertEqual(operator.values, ["a", "b", "c"])
        summaries = [
            item for item in report.research_evidence
            if item.kind == "local-search-campaign" and item.generation == 1
        ]
        self.assertEqual(len(summaries), 1)
        self.assertEqual(summaries[0].payload["operator_runs"], 3)


if __name__ == "__main__":
    unittest.main()
