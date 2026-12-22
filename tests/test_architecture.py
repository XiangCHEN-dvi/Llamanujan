from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from llamanujan.experiment_recording import ExperimentRecorder
from llamanujan.discovery import (
    ExperimentRequest,
    Binder,
    Approximation,
    CandidateAssessment,
    Conjecture,
    DiscoveryEngine,
    Equation,
    Proposition,
    TransformationPlan,
    ReciprocalApproximationTransformation,
    RelativeErrorTransformation,
    SymmetryTransformation,
    ToleranceStrengtheningTransformation,
)
from llamanujan.experiments import NumericalEvidence
from llamanujan.director import (
    LLMContext,
    RoundDirective,
    OpenAICompatibleLLM,
)
from llamanujan.llm import OpenAICompatibleClient, OpenAICompatibleConfig
from llamanujan.ramanujan_architecture import (
    build_ramanujan_constant_engine,
    ramanujan_constant_seed,
    ramanujan_constant_seeds,
)
from llamanujan.research_evidence import ResearchEvidence
from llamanujan.structured_experiments import (
    StructuredExperimentEvaluator,
)


class _Transport:
    def __init__(self, response: dict[str, object]) -> None:
        self.response = response

    def __call__(self, url, headers, body, timeout):
        del url, headers, body, timeout
        return {
            "choices": [
                {
                    "message": {"content": json.dumps(self.response)},
                    "finish_reason": "stop",
                }
            ]
        }


class _AlwaysTested:
    name = "always-tested"

    def evaluate(self, conjecture):
        return NumericalEvidence(conjecture.identifier, "tested", 1, evaluator=self.name)


class _CapturingRoundOptimizer:
    def __init__(self) -> None:
        self.candidates = ()
        self.evidence = ()
        self.research_evidence = ()

    def optimize_round(self, candidates, context, *, invalid=()):
        del invalid
        self.candidates = tuple(candidates)
        self.evidence = context.numerical_evidence
        self.research_evidence = context.research_evidence
        return RoundDirective(
            assessments=tuple(
                CandidateAssessment(
                    candidate.identifier,
                    0.7,
                    True,
                    "Keep as a working candidate.",
                )
                for candidate in candidates
            )
        )


class ArchitectureContractTests(unittest.TestCase):
    def test_engine_rejects_legacy_multi_method_llm_provider(self) -> None:
        class LegacyProvider:
            def generate_conjectures(self, context):
                return ()

        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(TypeError, "optimize_round"):
                DiscoveryEngine(
                    Path(directory) / "sympy.json",
                    llm=LegacyProvider(),  # type: ignore[arg-type]
                )

    def test_scalar_stagnation_forces_a_generalization_context(self) -> None:
        class ContextRecorder:
            def __init__(self) -> None:
                self.saturated: list[bool] = []

            def optimize_round(self, candidates, context, *, invalid=()):
                self.saturated.append(context.known_scope_saturated)
                return RoundDirective(
                    assessments=tuple(
                        CandidateAssessment(
                            candidate.identifier,
                            0.8,
                            True,
                            "Retain the scalar calibration candidate.",
                        )
                        for candidate in candidates
                    )
                )

        provider = ContextRecorder()
        with tempfile.TemporaryDirectory() as directory:
            engine = DiscoveryEngine(
                Path(directory) / "sympy.json",
                numerical_evaluators=(_AlwaysTested(),),
                llm=provider,  # type: ignore[arg-type]
                stagnation_generalization_after=2,
            )
            report = engine.discover(
                (Conjecture(Proposition("scalar", "True")),),
                generations=3,
            )

        self.assertEqual(report.generations, 3)
        self.assertEqual(provider.saturated, [False, False, True])

    def test_ramanujan_configuration_contains_only_the_chosen_seed(self) -> None:
        seeds = ramanujan_constant_seeds(precision=60)
        self.assertEqual(seeds, (ramanujan_constant_seed(precision=60),))
        self.assertEqual(len(seeds), 1)
        with tempfile.TemporaryDirectory() as directory:
            engine = build_ramanujan_constant_engine(
                Path(directory) / "sympy.json", llm=None
            )

        self.assertEqual(engine.llm_domain_guidance, "")
        self.assertEqual(engine.research_explorers, ())
        self.assertFalse(engine.known_scope_saturated)
        self.assertNotIn("Ramanujan", engine.llm_goal)
        self.assertNotIn("modular", engine.llm_goal)
        self.assertEqual(engine.llm_min_next_candidates, 3)
        self.assertEqual(engine.llm_max_candidates, 6)
        self.assertGreaterEqual(len(engine.conjecture_pattern_names), 20)
        self.assertIn("recurrence_law", engine.conjecture_pattern_names)
        self.assertIn("counterexample_boundary", engine.conjecture_pattern_names)
        self.assertIn("hypergeometric_deformation", engine.conjecture_pattern_names)
        self.assertIn("q_series_product_sum", engine.conjecture_pattern_names)
        self.assertTrue(
            all(
                forbidden not in item
                for item in engine.conjecture_pattern_capabilities
                for forbidden in ("640320", "196884", "j-invariant", "Heegner")
            )
        )

    def test_generic_experiment_uses_the_symbolic_claim_not_stale_parameters(self) -> None:
        seed = ramanujan_constant_seeds(precision=60)[0]
        assert isinstance(seed.statement, Approximation)
        mismatched = replace(
            seed,
            statement=replace(
                seed.statement,
                lhs=f"({seed.statement.lhs}) ** 2",
                name="mismatched_experiment_claim",
            ),
        )

        evidence = StructuredExperimentEvaluator().evaluate(mismatched)

        self.assertEqual(evidence.status, "falsified")
        self.assertEqual(evidence.evaluator, "real_approximation")
        self.assertIn('"parameter_source": "symbolic_claim"', evidence.diagnostic)

    def test_frontier_evidence_can_be_the_source_of_an_evolution_plan(self) -> None:
        seed = Conjecture(Proposition("seed", "True"))
        evidence = ResearchEvidence(
            "frontier-eta-d8",
            "eta-cm-algebraic-relation",
            "Stable relation at D=-8.",
            "local-frontier",
            1,
            status="literature-review-required",
        )
        response = {
            "assessments": [
                {
                    "id": seed.identifier,
                    "interestingness_score": 0.1,
                    "rationale": "Routine anchor.",
                    "correlations": [],
                }
            ],
            "plans": [
                {
                    "conjecture_id": evidence.id,
                    "research_state": "open_frontier",
                    "strategy": "transformation",
                    "operation": "formalize_eta_relation",
                    "priority": 0.9,
                    "rationale": "Turn stable evidence into a falsifiable symbolic claim.",
                    "parameters": {},
                    "required_experiment": "Re-evaluate at independent precision.",
                }
            ],
            "next_candidates": [
                {
                    "source_conjecture_id": evidence.id,
                    "plan_operation": "formalize_eta_relation",
                    "kind": "proposition",
                    "name": "eta_frontier_claim",
                    "binders": [],
                    "proposition": "True",
                    "experiment": {
                        "kind": "exact_finite",
                        "parameters": {},
                        "description": "Check the closed claim.",
                    },
                }
            ],
        }
        client = OpenAICompatibleClient(
            OpenAICompatibleConfig("https://example.test/v1", "token", "model"),
            transport=_Transport(response),
        )

        directive = OpenAICompatibleLLM(client).optimize_round(
            (seed,),
            LLMContext(
                generation=1,
                selected=(seed,),
                research_evidence=(evidence,),
            ),
        )

        self.assertEqual(directive.next_candidates[0].parent_ids, (evidence.id,))

    def test_symbolic_manipulation_reaches_filter_as_evidence_not_population(self) -> None:
        seed = Conjecture(
            Equation(
                "asymmetric",
                "a + b",
                "b + a",
                (Binder("a", "integer"), Binder("b", "integer")),
            )
        )
        llm = _CapturingRoundOptimizer()
        with tempfile.TemporaryDirectory() as directory:
            report = DiscoveryEngine(
                Path(directory) / "sympy.json",
                transformations=(SymmetryTransformation(),),
                numerical_evaluators=(_AlwaysTested(),),
                llm=llm,  # type: ignore[arg-type]
            ).discover((seed,), generations=1)

        self.assertEqual(len(report.symbolic_manipulations), 1)
        self.assertEqual(len(llm.candidates), 1)
        self.assertEqual(
            {item.conjecture_id for item in llm.evidence},
            {item.identifier for item in llm.candidates},
        )
        campaign = next(
            item for item in llm.research_evidence
            if item.kind == "local-search-campaign"
        )
        self.assertEqual(campaign.payload["symbolic_generated"], 1)
        self.assertEqual(len(campaign.payload["best_survivors"]), 1)

    def test_round_candidate_is_bound_to_its_evolution_plan_and_experiment(self) -> None:
        seed = Conjecture(Proposition("seed", "True"), status="validated")
        response = {
            "assessments": [
                {
                    "id": seed.identifier,
                    "interestingness_score": 0.9,
                    "rationale": "Retain the structural seed.",
                    "correlations": [],
                }
            ],
            "plans": [
                {
                    "conjecture_id": seed.identifier,
                    "research_state": "known_scope_saturated",
                    "strategy": "generalization",
                    "operation": "cross_function_boundary",
                    "priority": 0.9,
                    "rationale": "Move from an isolated value to a modular family.",
                    "parameters": {},
                    "required_experiment": "Evaluate a bounded CM family.",
                }
            ],
            "next_candidates": [
                {
                    "source_conjecture_id": seed.identifier,
                    "plan_operation": "cross_function_boundary",
                    "kind": "proposition",
                    "name": "next_candidate",
                    "binders": [],
                    "proposition": "True",
                    "experiment": {
                        "kind": "exact_finite",
                        "parameters": {},
                        "description": "Evaluate the closed proposition.",
                    },
                }
            ],
        }
        client = OpenAICompatibleClient(
            OpenAICompatibleConfig("https://example.test/v1", "token", "model"),
            transport=_Transport(response),
        )
        directive = OpenAICompatibleLLM(client).optimize_round(
            (seed,),
            LLMContext(
                generation=0,
                selected=(seed,),
                numerical_evidence=(NumericalEvidence(seed.identifier, "tested", 1),),
                known_scope_saturated=True,
            ),
        )

        candidate = directive.next_candidates[0]
        self.assertEqual(candidate.parent_ids, (seed.identifier,))
        self.assertEqual(candidate.evolution_strategy, "generalization")
        self.assertEqual(candidate.evolution_operation, "cross_function_boundary")
        self.assertEqual(candidate.experiment.kind, "exact_finite")  # type: ignore[union-attr]

    def test_round_candidate_cannot_bypass_its_plan(self) -> None:
        seed = Conjecture(Proposition("seed", "True"), status="validated")
        response = {
            "assessments": [
                {
                    "id": seed.identifier,
                    "interestingness_score": 0.9,
                    "rationale": "Keep it.",
                    "correlations": [],
                }
            ],
            "plans": [
                {
                    "conjecture_id": seed.identifier,
                    "research_state": "open_frontier",
                    "strategy": "transformation",
                    "operation": "rewrite_coordinate",
                    "priority": 0.8,
                    "rationale": "Expose a latent invariant.",
                    "parameters": {},
                    "required_experiment": "Test the rewritten coordinate.",
                }
            ],
            "next_candidates": [
                {
                    "source_conjecture_id": seed.identifier,
                    "plan_operation": "invented_operation",
                    "kind": "proposition",
                    "name": "bad",
                    "binders": [],
                    "proposition": "True",
                }
            ],
        }
        client = OpenAICompatibleClient(
            OpenAICompatibleConfig("https://example.test/v1", "token", "model"),
            transport=_Transport(response),
        )
        directive = OpenAICompatibleLLM(client).optimize_round(
            (seed,),
            LLMContext(
                generation=0,
                selected=(seed,),
                numerical_evidence=(NumericalEvidence(seed.identifier, "tested", 1),),
            ),
        )
        self.assertEqual(directive.next_candidates, ())
        self.assertTrue(any("does not match" in item for item in directive.warnings))

    def test_ramanujan_seed_has_a_reusable_structured_experiment(self) -> None:
        seed = ramanujan_constant_seed(precision=60)
        evaluator = StructuredExperimentEvaluator()

        evidence = evaluator.evaluate(seed)

        self.assertEqual(evidence.status, "tested")
        self.assertEqual(evidence.evaluator, "real_approximation")
        self.assertEqual(evidence.tested_samples, 1)
        self.assertEqual(len(json.loads(evidence.diagnostic)["runs"]), 3)
        self.assertIn("signed_residual", evidence.diagnostic)

    def test_q_correction_uses_generic_real_evaluator(self) -> None:
        candidate = Conjecture(
            Approximation(
                "q_correction",
                "exp(pi * sqrt(163))",
                (
                    "(640320) ** 3 + (744) - "
                    "(196884) * exp(-(pi * sqrt(163)))"
                ),
                "(1) / 10 ** 24",
            ),
            experiment=ExperimentRequest("real_approximation", (("precision", "70"),)),
        )

        evidence = StructuredExperimentEvaluator().evaluate(candidate)

        self.assertEqual(evidence.status, "tested")
        self.assertEqual(evidence.evaluator, "real_approximation")
        self.assertEqual(evidence.tested_samples, 1)
        self.assertEqual(len(json.loads(evidence.diagnostic)["runs"]), 3)

    def test_informative_approximation_transformations_are_executable(self) -> None:
        seed = ramanujan_constant_seed(precision=50)
        evaluator = StructuredExperimentEvaluator()
        transformations = (
            RelativeErrorTransformation(),
            ReciprocalApproximationTransformation(),
            ToleranceStrengtheningTransformation(10),
        )

        results = [
            (transformation.apply(seed)[0], transformation)
            for transformation in transformations
        ]
        evidence = [evaluator.evaluate(candidate) for candidate, _ in results]

        self.assertEqual([item.status for item in evidence], ["tested", "tested", "falsified"])

    def test_seeded_architecture_does_not_search_by_side_swapping(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            engine = build_ramanujan_constant_engine(
                Path(directory) / "sympy.json", llm=None
            )

        self.assertNotIn(
            "canonical-equation-orientation",
            {transformation.name for transformation in engine.transformations},
        )
        self.assertNotIn(
            "tolerance-strengthening",
            {transformation.name for transformation in engine.transformations},
        )

    def test_notebook_is_archival_and_never_implicitly_seeds_a_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            notebook = Path(directory) / "sympy.json"
            seed = Conjecture(Proposition("remembered", "True"))
            response = {
                "assessments": [
                    {
                        "id": seed.identifier,
                        "interestingness_score": 0.95,
                        "quality_scores": {
                            "correctness": 0.95,
                            "novelty": 0.9,
                            "simplicity": 0.9,
                            "value": 0.95,
                        },
                        "rationale": (
                            "Likely correct, novel, concise, and useful enough to retain."
                        ),
                        "correlations": [],
                    }
                ],
                "plans": [],
                "next_candidates": [],
            }
            client = OpenAICompatibleClient(
                OpenAICompatibleConfig("https://example.test/v1", "token", "model"),
                transport=_Transport(response),
            )
            first = DiscoveryEngine(
                notebook,
                llm=OpenAICompatibleLLM(client),
            ).discover((seed,))

            report = DiscoveryEngine(
                notebook,
            ).discover(())

        self.assertEqual(first.notebook_written, (first.validated[0],))
        self.assertEqual(report.generations, 0)
        self.assertEqual(report.validated, ())

    def test_qualified_round_is_checkpointed_before_a_later_interrupt(self) -> None:
        class InterruptAfterFirstRound:
            def __init__(self) -> None:
                self.calls = 0

            def optimize_round(self, candidates, context, *, invalid=()):
                del context, invalid
                self.calls += 1
                if self.calls > 1:
                    raise KeyboardInterrupt
                candidate = candidates[0]
                successor = Conjecture(
                    Proposition("successor", "True and True"),
                    generation=1,
                    parent_ids=(candidate.identifier,),
                    transformation="llm-generalization-test",
                )
                return RoundDirective(
                    assessments=(
                        CandidateAssessment(
                            candidate.identifier,
                            0.95,
                            True,
                            "Qualified in every archival dimension.",
                            correctness_score=0.95,
                            novelty_score=0.95,
                            simplicity_score=0.95,
                            value_score=0.95,
                        ),
                    ),
                    plans=(
                        TransformationPlan(
                            candidate.identifier,
                            "search_parameter_family",
                            0.9,
                            "Generalize the isolated observation.",
                            "Sweep the new parameter numerically.",
                        ),
                    ),
                    next_candidates=(successor,),
                )

        with tempfile.TemporaryDirectory() as directory:
            notebook = Path(directory) / "sympy.json"
            result_dir = Path(directory) / "experiment"
            seed = Conjecture(Proposition("seed", "True"))
            engine = DiscoveryEngine(
                notebook,
                llm=InterruptAfterFirstRound(),
                experiment_recorder=ExperimentRecorder(result_dir),
            )

            with self.assertRaises(KeyboardInterrupt):
                engine.discover((seed,), generations=3)

            document = json.loads(notebook.read_text(encoding="utf-8"))
            first_round = json.loads(
                (result_dir / "round-0001.json").read_text(encoding="utf-8")
            )
            events = (result_dir / "events.jsonl").read_text(encoding="utf-8")

        self.assertEqual(
            [entry["id"] for entry in document["conjectures"]],
            [seed.identifier],
        )
        self.assertEqual(
            [entry["conjecture_id"] for entry in document["assessments"]],
            [seed.identifier],
        )
        self.assertEqual(
            first_round["llm"]["directive"]["next_candidates"][0]["statement"]["name"],
            "successor",
        )
        self.assertEqual(
            first_round["llm"]["directive"]["plans"][0]["operation"],
            "search_parameter_family",
        )
        self.assertIn('"kind": "llm_round_directive"', events)

    def test_low_quality_candidate_is_not_written_to_notebook(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            notebook = Path(directory) / "sympy.json"
            seed = Conjecture(Proposition("routine", "True"))
            response = {
                "assessments": [
                    {
                        "id": seed.identifier,
                        "interestingness_score": 0.95,
                        "quality_scores": {
                            "correctness": 0.95,
                            "novelty": 0.4,
                            "simplicity": 0.95,
                            "value": 0.95,
                        },
                        "rationale": "Useful for another round but not novel enough to archive.",
                        "correlations": [],
                    }
                ],
                "plans": [],
                "next_candidates": [],
            }
            client = OpenAICompatibleClient(
                OpenAICompatibleConfig("https://example.test/v1", "token", "model"),
                transport=_Transport(response),
            )
            report = DiscoveryEngine(
                notebook,
                llm=OpenAICompatibleLLM(client),
                llm_interestingness_threshold=0.6,
                llm_notebook_quality_threshold=0.8,
            ).discover((seed,))

            self.assertEqual(len(report.selected), 1)
            self.assertEqual(report.notebook_written, ())
            self.assertFalse(notebook.exists())

    def test_open_functional_equation_uses_default_nat_grid(self) -> None:
        candidate = Conjecture(
            Approximation(
                "ramanujan_reciprocal_power_functional_equation",
                "(exp(pi / sqrt(n))) ** n",
                "exp(pi * sqrt(n))",
                "(1) / 10 ** 8",
                binders=(Binder("n", "natural"),),
                assumptions=("0 < n",),
            ),
            experiment=ExperimentRequest("real_approximation", (("precision", "40"),)),
        )

        evidence = StructuredExperimentEvaluator().evaluate(candidate)

        self.assertEqual(evidence.status, "tested")
        self.assertEqual(evidence.evaluator, "real_approximation")
        self.assertGreaterEqual(evidence.applicable_samples, 1)
        self.assertNotIn("closed claim", evidence.diagnostic)

    def test_open_family_uses_equality_witnesses_in_assumptions(self) -> None:
        candidate = Conjecture(
            Approximation(
                "heegner_cube_plus_744_family",
                "exp(pi * sqrt(n))",
                "((m) ** 3 + (744))",
                "(1) / 10 ** 3",
                binders=(Binder("n", "natural"), Binder("m", "natural")),
                assumptions=(
                    "(n == 43 and m == 960) or (n == 67 and m == 5280) or (n == 163 and m == 640320)",
                ),
            ),
            experiment=ExperimentRequest("real_approximation", (("precision", "40"),)),
        )

        evidence = StructuredExperimentEvaluator().evaluate(candidate)

        self.assertEqual(evidence.status, "tested")
        self.assertEqual(evidence.tested_samples, 3)
        self.assertEqual(evidence.applicable_samples, 3)

    def test_correction_improves_the_bound_on_the_four_pairs(self) -> None:
        family = Approximation(
            "heegner", "exp(pi*sqrt(d))", "m**3 + 744", "1/10**4",
            binders=(Binder("d", "natural"), Binder("m", "natural")),
            assumptions=(
                "(d == 19 and m == 96) or (d == 43 and m == 960) or "
                "(d == 67 and m == 5280) or (d == 163 and m == 640320)",
            ),
        )
        evaluator = StructuredExperimentEvaluator()
        self.assertTrue(evaluator.evaluate(Conjecture(family)).is_counterexample)
        corrected = replace(family, rhs="m**3 + 744 - 196884*exp(-pi*sqrt(d))")
        evidence = evaluator.evaluate(Conjecture(corrected))
        self.assertEqual(evidence.status, "tested")
        self.assertEqual(evidence.applicable_samples, 4)

    def test_open_claim_honors_explicit_samples_and_can_falsify(self) -> None:
        candidate = Conjecture(
            Approximation(
                "linear_miss",
                "exp(n)",
                "(n)",
                "(1) / 10 ** 2",
                binders=(Binder("n", "natural"),),
                assumptions=("0 < n",),
            ),
            experiment=ExperimentRequest(
                "real_approximation",
                (
                    ("precision", "40"),
                    (
                        "samples",
                        json.dumps([{"n": "1"}, {"n": "2"}], ensure_ascii=False),
                    ),
                ),
            ),
        )

        evidence = StructuredExperimentEvaluator().evaluate(candidate)

        self.assertEqual(evidence.status, "falsified")
        self.assertEqual(dict(evidence.counterexample)["n"], "1")

    def test_real_binder_without_samples_is_an_experiment_error(self) -> None:
        candidate = Conjecture(
            Approximation(
                "open_real",
                "exp(x)",
                "exp(x)",
                "(1) / 10 ** 8",
                binders=(Binder("x", "real"),),
                assumptions=("0 < x",),
            ),
            experiment=ExperimentRequest("real_approximation"),
        )

        evidence = StructuredExperimentEvaluator().evaluate(candidate)

        self.assertEqual(evidence.status, "error")
        self.assertIn("explicit samples", evidence.diagnostic)


if __name__ == "__main__":
    unittest.main()
