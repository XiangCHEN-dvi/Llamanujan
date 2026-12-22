from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Mapping

from llamanujan.discovery import (
    Binder,
    Approximation,
    CandidateAssessment,
    Conjecture,
    Correlation,
    DiscoveryEngine,
    Equation,
    Notebook,
    Proposition,
    TransformationPlan,
    SymmetryTransformation,
)
from llamanujan.director import (
    LLMContext,
    RoundDirective,
    OpenAICompatibleLLM,
    _is_substantive_jump,
)
from llamanujan.experiments import NumericalEvidence
from llamanujan.llm import (
    LLMTransientError,
    LLMTruncatedResponseError,
    OpenAICompatibleClient,
    OpenAICompatibleConfig,
)


class RecordingTransport:
    def __init__(
        self,
        content: str,
        *,
        reasoning_content: str = "",
        finish_reason: str | None = None,
        usage: Mapping[str, Any] | None = None,
    ) -> None:
        self.content = content
        self.reasoning_content = reasoning_content
        self.finish_reason = finish_reason
        self.usage = usage
        self.calls: list[tuple[str, Mapping[str, str], dict[str, Any], float]] = []

    def __call__(
        self, url: str, headers: Mapping[str, str], body: bytes, timeout: float
    ) -> Mapping[str, Any]:
        self.calls.append((url, headers, json.loads(body), timeout))
        response: dict[str, Any] = {
            "choices": [
                {
                    "message": {
                        "content": self.content,
                        "reasoning_content": self.reasoning_content,
                    },
                    "finish_reason": self.finish_reason,
                }
            ]
        }
        if self.usage is not None:
            response["usage"] = self.usage
        return response


class RoundRecordingTransport:
    """Build a valid directive for whichever candidate IDs the engine supplies."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, url, headers, body, timeout):
        request = json.loads(body)
        self.calls.append(request)
        round_input = json.loads(request["messages"][1]["content"])
        candidates = round_input["candidates"]
        assessments = [
            {
                "id": candidate["id"],
                "interestingness_score": 0.9,
                "rationale": "Keep the tested candidate.",
                "correlations": [],
            }
            for candidate in candidates
        ]
        plans = [
            {
                "conjecture_id": candidate["id"],
                "research_state": "open_frontier",
                "strategy": candidate["required_strategy"] or "generalization",
                "operation": "structural_lift",
                "priority": 0.8,
                "rationale": "Cross a structural boundary.",
                "parameters": {"conjecture_pattern": "inverse_characterization"},
                "required_experiment": "Test ten unseen values.",
            }
            for candidate in candidates
        ]
        next_candidates = (
            [{
                "source_conjecture_id": candidates[0]["id"],
                "plan_operation": "structural_lift",
                "kind": "proposition",
                "name": "next_round",
                "binders": [],
                "proposition": "1 + 1 == 2",
                "novelty_mechanism": "Reverse the observed implication into a characterization.",
                "falsification_condition": "A counterexample falsifies the characterization.",
                "experiment": {
                    "kind": "exact_finite",
                    "parameters": {},
                    "description": "Search a bounded domain for a counterexample."
                },
            }]
            if len(self.calls) == 1
            else []
        )
        return {
            "choices": [{
                "message": {"content": json.dumps({
                    "assessments": assessments,
                    "plans": plans,
                    "next_candidates": next_candidates,
                })},
                "finish_reason": "stop",
            }]
        }


def make_client(content: str) -> tuple[OpenAICompatibleClient, RecordingTransport]:
    transport = RecordingTransport(content)
    client = OpenAICompatibleClient(
        OpenAICompatibleConfig(
            base_url="https://llm.example/v1",
            api_key="secret-token",
            model="test-model",
            timeout=12,
        ),
        transport=transport,
    )
    return client, transport


class OpenAICompatibleClientTests(unittest.TestCase):
    def test_sends_chat_completion_without_exposing_configuration_in_prompt(self) -> None:
        client, transport = make_client("[]")

        result = client.complete(({"role": "user", "content": "hello"},))

        self.assertEqual(result, "[]")
        url, headers, payload, timeout = transport.calls[0]
        self.assertEqual(url, "https://llm.example/v1/chat/completions")
        self.assertEqual(headers["Authorization"], "Bearer secret-token")
        self.assertEqual(payload["model"], "test-model")
        self.assertNotIn("max_completion_tokens", payload)
        self.assertNotIn("max_tokens", payload)
        self.assertEqual(payload["messages"][0]["content"], "hello")
        self.assertNotIn("secret-token", json.dumps(payload))
        self.assertEqual(timeout, 12)

    def test_loads_connection_settings_from_environment_mapping(self) -> None:
        config = OpenAICompatibleConfig.from_env(
            {
                "LLAMANUJAN_LLM_BASE_URL": "https://host/v1",
                "LLAMANUJAN_LLM_API_KEY": "token",
                "LLAMANUJAN_LLM_MODEL": "model",
            }
        )

        self.assertEqual(config.chat_completions_url, "https://host/v1/chat/completions")
        self.assertEqual(config.model, "model")
        self.assertEqual(config.timeout, 1800)
        self.assertIsNone(config.max_completion_tokens)

    def test_named_profile_overrides_connection_and_inherits_common_controls(self) -> None:
        config = OpenAICompatibleConfig.from_env(
            {
                "LLAMANUJAN_LLM_BASE_URL": "https://default/v1",
                "LLAMANUJAN_LLM_API_KEY": "default-token",
                "LLAMANUJAN_LLM_MODEL": "default-model",
                "LLAMANUJAN_LLM_TIMEOUT": "321",
                "LLAMANUJAN_LLM_PROFILE_OPENROUTER_GPT_5_6_SOL_BASE_URL": "https://openrouter.ai/api/v1",
                "LLAMANUJAN_LLM_PROFILE_OPENROUTER_GPT_5_6_SOL_API_KEY": "profile-token",
                "LLAMANUJAN_LLM_PROFILE_OPENROUTER_GPT_5_6_SOL_MODEL": "openai/gpt-5.6-sol",
                "LLAMANUJAN_LLM_PROFILE_OPENROUTER_GPT_5_6_SOL_REQUEST_DIALECT": "openrouter",
                "LLAMANUJAN_LLM_PROFILE_OPENROUTER_GPT_5_6_SOL_STRUCTURED_OUTPUT": "true",
            },
            profile="openrouter-gpt-5.6-sol",
        )

        self.assertEqual(config.base_url, "https://openrouter.ai/api/v1")
        self.assertEqual(config.api_key, "profile-token")
        self.assertEqual(config.model, "openai/gpt-5.6-sol")
        self.assertEqual(config.timeout, 321)
        self.assertEqual(config.request_dialect, "openrouter")
        self.assertTrue(config.structured_output)

    def test_openrouter_dialect_maps_completion_and_reasoning_controls(self) -> None:
        transport = RecordingTransport('{"ok":true}')
        client = OpenAICompatibleClient(
            OpenAICompatibleConfig(
                base_url="https://openrouter.ai/api/v1",
                api_key="token",
                model="openai/gpt-5.6-sol",
                max_completion_tokens=12000,
                enable_thinking=True,
                reasoning_effort="high",
                request_dialect="openrouter",
            ),
            transport=transport,
        )

        client.complete(({"role": "user", "content": "answer"},))

        payload = transport.calls[0][2]
        self.assertEqual(payload["max_tokens"], 12000)
        self.assertEqual(payload["reasoning"], {"enabled": True, "effort": "high"})
        self.assertNotIn("max_completion_tokens", payload)
        self.assertNotIn("reasoning_effort", payload)

    def test_omits_completion_budget_until_explicitly_configured(self) -> None:
        transport = RecordingTransport('{"ok":true}')
        client = OpenAICompatibleClient(
            OpenAICompatibleConfig(
                base_url="https://llm.example/v1",
                api_key="token",
                model="deepseek-v4-pro-0813",
            ),
            transport=transport,
        )

        client.complete(({"role": "user", "content": "answer"},))

        payload = transport.calls[0][2]
        self.assertNotIn("max_completion_tokens", payload)
        self.assertNotIn("max_tokens", payload)

    def test_sends_explicit_completion_budget(self) -> None:
        transport = RecordingTransport("[]")
        client = OpenAICompatibleClient(
            OpenAICompatibleConfig(
                base_url="https://llm.example/v1",
                api_key="secret-token",
                model="test-model",
                max_completion_tokens=131072,
            ),
            transport=transport,
        )

        client.complete(({"role": "user", "content": "hello"},))

        self.assertEqual(transport.calls[0][2]["max_completion_tokens"], 131072)

    def test_sends_json_schema_response_format_when_requested(self) -> None:
        client, transport = make_client('{"ok":true}')
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": {"type": "object"}},
        }

        client.complete(
            ({"role": "user", "content": "answer"},),
            response_format=response_format,
        )

        self.assertEqual(transport.calls[0][2]["response_format"], response_format)

    def test_sends_reasoning_controls_and_captures_usage_without_mixing_reasoning(self) -> None:
        transport = RecordingTransport(
            '{"ok":true}',
            reasoning_content="private chain of thought",
            finish_reason="stop",
            usage={
                "prompt_tokens": 12,
                "completion_tokens": 34,
                "total_tokens": 46,
                "completion_tokens_details": {"reasoning_tokens": 20},
            },
        )
        client = OpenAICompatibleClient(
            OpenAICompatibleConfig(
                base_url="https://llm.example/v1",
                api_key="token",
                model="deepseek-v4-pro",
                enable_thinking=True,
                reasoning_effort="high",
            ),
            transport=transport,
        )

        visible = client.complete(({"role": "user", "content": "answer"},))

        payload = transport.calls[0][2]
        self.assertTrue(payload["enable_thinking"])
        self.assertEqual(payload["reasoning_effort"], "high")
        self.assertEqual(visible, '{"ok":true}')
        assert client.last_completion is not None
        self.assertEqual(client.last_completion.reasoning_content, "private chain of thought")
        self.assertEqual(client.last_completion.usage.reasoning_tokens, 20)

    def test_reports_completion_budget_truncation_before_json_parsing(self) -> None:
        transport = RecordingTransport(
            '[{"kind":"equation",',
            finish_reason="length",
            usage={
                "completion_tokens": 700,
                "completion_tokens_details": {"reasoning_tokens": 650},
            },
        )
        client = OpenAICompatibleClient(
            OpenAICompatibleConfig(
                base_url="https://llm.example/v1",
                api_key="token",
                model="reasoning-model",
            ),
            transport=transport,
        )

        with self.assertRaisesRegex(
            LLMTruncatedResponseError, "reasoning_tokens=650"
        ):
            client.complete(({"role": "user", "content": "answer"},))

    def test_retries_transient_endpoint_failure(self) -> None:
        calls = 0

        def transport(url, headers, body, timeout):
            nonlocal calls
            del url, headers, body, timeout
            calls += 1
            if calls < 3:
                raise LLMTransientError("temporary disconnect")
            return {
                "choices": [
                    {"message": {"content": '{"ok":true}'}, "finish_reason": "stop"}
                ]
            }

        client = OpenAICompatibleClient(
            OpenAICompatibleConfig(
                "https://llm.example/v1",
                "token",
                "model",
                max_retries=2,
                retry_backoff=0,
            ),
            transport=transport,
        )

        self.assertEqual(
            client.complete(({"role": "user", "content": "answer"},)),
            '{"ok":true}',
        )
        self.assertEqual(calls, 3)


class LLMTests(unittest.TestCase):
    def test_structural_jump_rejects_constant_substitution(self) -> None:
        source = Approximation(
            "source",
            "exp(pi * sqrt(163))",
            "(640320) ** 3 + 744",
            "1 / 10 ** 12",
        )
        constant_substitution = Approximation(
            "constant_substitution",
            "exp(pi * sqrt(67))",
            "(5280) ** 3 + 744",
            "1 / 10 ** 5",
        )
        family = Approximation(
            "family",
            "exp(pi * sqrt(d))",
            "f d",
            "epsilon d",
            binders=(Binder("d", "natural"),),
            assumptions=("d > 0",),
        )

        self.assertFalse(
            _is_substantive_jump(
                constant_substitution,
                source,
                mathematical_form="scalar",
                source_form="scalar",
            )
        )
        self.assertTrue(
            _is_substantive_jump(
                family,
                source,
                mathematical_form="sequence",
                source_form="scalar",
            )
        )

    def test_deepseek_style_response_is_normalized_without_provider_special_case(self) -> None:
        source = Conjecture(
            Approximation(
                "ramanujan_seed",
                "exp(pi * sqrt(163))",
                "(640320) ** 3 + (744)",
                "(1) / 10 ** 12",
            )
        )
        response = {
            "assessments": [{
                "id": source.identifier,
                "interestingness_score": 0.8,
                "quality_scores": {
                    "correctness": 0.8,
                    "novelty": 0.4,
                    "simplicity": 0.8,
                    "value": 0.8,
                },
                "rationale": "Search a structure-preserving correction.",
                "correlations": [],
            }],
            "plans": [
                {
                    "conjecture_id": source.identifier,
                    "research_state": "open_frontier",
                    "strategy": "generalization",
                    "operation": "q_correction",
                    "priority": 0.9,
                    "rationale": "Retain the exponential-square-root structure.",
                    "parameters": {"symbolic_operators": ""},
                    "required_experiment": "Test at high precision.",
                },
                {
                    "conjecture_id": "unknown-source",
                    "research_state": "open_frontier",
                    "strategy": "generalization",
                    "operation": "bad",
                    "priority": 0.5,
                    "rationale": "Invalid source.",
                    "parameters": {},
                    "required_experiment": "None.",
                },
            ],
            "next_candidates": [{
                "source_conjecture_id": source.identifier,
                "plan_operation": "q_correction",
                "kind": "approximation",
                "name": "q_corrected",
                "binders": [],
                "assumptions": [],
                "lhs": "exp(pi * sqrt(163))",
                "rhs": (
                    "(640320) ** 3 + (744) - (196884) * "
                    "exp(-(pi * sqrt(163)))"
                ),
                "experiment": {
                    "kind": "real_approximation",
                    "parameters": {
                        "lhs": "exp(pi * sqrt(163))",
                        "rhs": (
                            "(640320) ** 3 + (744) - (196884) * "
                            "exp(-(pi * sqrt(163)))"
                        ),
                        "tolerance": "(1) / 10 ** 18",
                    },
                    "description": "Test the symbolic expressions.",
                },
            }],
        }
        client, _ = make_client(json.dumps(response))

        directive = OpenAICompatibleLLM(client).optimize_round(
            (source,),
            LLMContext(
                generation=0,
                selected=(source,),
                max_candidates=4,
                numerical_evidence=(
                    NumericalEvidence(source.identifier, "tested", 3),
                ),
            ),
        )

        self.assertEqual(len(directive.plans), 1)
        self.assertEqual(dict(directive.plans[0].parameters)["symbolic_operators"], "[]")
        self.assertEqual(len(directive.next_candidates), 1)
        statement = directive.next_candidates[0].statement
        self.assertIsInstance(statement, Approximation)
        self.assertEqual(statement.tolerance, "(1) / 10 ** 18")
        self.assertTrue(any("promoted matching" in item for item in directive.warnings))
        self.assertTrue(any("unknown candidate" in item for item in directive.warnings))

    def test_missing_approximation_tolerance_is_not_promoted_on_expression_mismatch(self) -> None:
        source = Conjecture(Proposition("source", "True"))
        response = {
            "assessments": [{
                "id": source.identifier,
                "interestingness_score": 0.8,
                "quality_scores": {
                    "correctness": 0.8,
                    "novelty": 0.8,
                    "simplicity": 0.8,
                    "value": 0.8,
                },
                "rationale": "Test.",
                "correlations": [],
            }],
            "plans": [{
                "conjecture_id": source.identifier,
                "research_state": "open_frontier",
                "strategy": "generalization",
                "operation": "candidate",
                "priority": 0.8,
                "rationale": "Test.",
                "parameters": {},
                "required_experiment": "Test.",
            }],
            "next_candidates": [{
                "source_conjecture_id": source.identifier,
                "plan_operation": "candidate",
                "kind": "approximation",
                "name": "unsafe",
                "binders": [],
                "assumptions": [],
                "lhs": "x",
                "rhs": "y",
                "experiment": {
                    "kind": "real_approximation",
                    "parameters": {"lhs": "x + 1", "rhs": "y", "tolerance": "1"},
                    "description": "Mismatched experiment.",
                },
            }],
        }
        client, _ = make_client(json.dumps(response))

        directive = OpenAICompatibleLLM(client).optimize_round(
            (source,),
            LLMContext(
                generation=0,
                selected=(source,),
                numerical_evidence=(
                    NumericalEvidence(source.identifier, "tested", 1),
                ),
            ),
        )

        self.assertEqual(directive.next_candidates, ())
        self.assertTrue(any("tolerance" in item for item in directive.warnings))

    def test_sympy_binder_shorthand_expands_multiple_names(self) -> None:
        source = Conjecture(Proposition("source", "True"))
        response = {
            "assessments": [{
                "id": source.identifier,
                "interestingness_score": 0.8,
                "quality_scores": {
                    "correctness": 0.8,
                    "novelty": 0.8,
                    "simplicity": 0.8,
                    "value": 0.8,
                },
                "rationale": "Generalize.",
                "correlations": [],
            }],
            "plans": [{
                "conjecture_id": source.identifier,
                "research_state": "open_frontier",
                "strategy": "generalization",
                "operation": "family",
                "priority": 0.8,
                "rationale": "Generalize.",
                "parameters": {},
                "required_experiment": "Test.",
            }],
            "next_candidates": [{
                "source_conjecture_id": source.identifier,
                "plan_operation": "family",
                "kind": "proposition",
                "name": "family",
                "binders": ["d b : natural"],
                "proposition": "d == d and b == b",
                "experiment": {
                    "kind": "exact_finite",
                    "parameters": {},
                    "description": "Test.",
                },
            }],
        }
        client, _ = make_client(json.dumps(response))

        directive = OpenAICompatibleLLM(client).optimize_round(
            (source,),
            LLMContext(
                generation=0,
                selected=(source,),
                numerical_evidence=(
                    NumericalEvidence(source.identifier, "tested", 1),
                ),
            ),
        )

        self.assertEqual(
            directive.next_candidates[0].statement.binders,
            (Binder("d", "natural"), Binder("b", "natural")),
        )

    def test_malformed_correlations_do_not_discard_the_round(self) -> None:
        candidate = Conjecture(Proposition("claim", "True"))
        response = {
            "assessments": [{
                "id": candidate.identifier,
                "interestingness_score": 0.7,
                "quality_scores": {
                    "correctness": 0.8,
                    "novelty": 0.4,
                    "simplicity": 0.9,
                    "value": 0.5,
                },
                "rationale": "Retain it.",
                "correlations": [candidate.identifier],
            }],
            "plans": [],
            "next_candidates": [],
        }
        client, _ = make_client(json.dumps(response))

        directive = OpenAICompatibleLLM(client).optimize_round(
            (candidate,), LLMContext(generation=0, selected=(candidate,))
        )

        self.assertEqual(len(directive.assessments), 1)
        self.assertEqual(directive.assessments[0].correlations, ())
        self.assertIn("correlations discarded", directive.warnings[0])

    def test_elementary_generalization_cannot_erase_source_structure(self) -> None:
        source = Conjecture(
            Equation(
                "source",
                "exp(x)",
                "640320",
                (Binder("x", "real"),),
            )
        )
        response = {
            "assessments": [{
                "id": source.identifier,
                "interestingness_score": 0.8,
                "quality_scores": {
                    "correctness": 0.8,
                    "novelty": 0.8,
                    "simplicity": 0.8,
                    "value": 0.8,
                },
                "rationale": "Generalize it.",
                "correlations": [],
            }],
            "plans": [{
                "conjecture_id": source.identifier,
                "research_state": "open_frontier",
                "strategy": "generalization",
                "operation": "generic_identity",
                "priority": 0.8,
                "rationale": "Try an abstraction.",
                "parameters": {"preserved_structure": "none"},
                "required_experiment": "Test rational samples.",
            }],
            "next_candidates": [{
                "source_conjecture_id": source.identifier,
                "plan_operation": "generic_identity",
                "kind": "equation",
                "name": "translation_identity",
                "binders": [
                    {"name": "x", "type": "real"},
                    {"name": "y", "type": "real"},
                    {"name": "z", "type": "real"},
                ],
                "assumptions": [],
                "lhs": "(x + z) - (y + z)",
                "rhs": "x - y",
                "experiment": {
                    "kind": "exact_finite",
                    "parameters": {},
                    "description": "Test rational samples.",
                },
            }],
        }
        client, _ = make_client(json.dumps(response))

        directive = OpenAICompatibleLLM(client).optimize_round(
            (source,),
            LLMContext(
                generation=0,
                selected=(source,),
                numerical_evidence=(
                    NumericalEvidence(source.identifier, "tested", 3),
                ),
            ),
        )

        self.assertEqual(directive.next_candidates, ())
        self.assertTrue(
            any("structural signature" in warning for warning in directive.warnings)
        )

    def test_unicode_sympy_binder_is_accepted(self) -> None:
        self.assertEqual(Binder("ε", "real").symbol.name, "ε")

    def test_round_optimizer_emits_a_numerical_test_successor(self) -> None:
        candidate = Conjecture(Proposition("claim", "1 == 1"))
        response = {
            "assessments": [{
                "id": candidate.identifier,
                "interestingness_score": 0.2,
                "rationale": "Untested.",
                "correlations": [],
            }],
            "plans": [{
                "conjecture_id": candidate.identifier,
                "research_state": "untested_claim",
                "strategy": "numerical_test",
                "operation": "finite_check",
                "priority": 1.0,
                "rationale": "Obtain evidence.",
                "parameters": {},
                "required_experiment": "Check n below 100.",
            }],
            "next_candidates": [{
                "source_conjecture_id": candidate.identifier,
                "plan_operation": "finite_check",
                "kind": "proposition",
                "name": "claim_retested",
                "binders": [],
                "proposition": "1 == 1",
                "experiment": {
                    "kind": "exact_finite",
                    "parameters": {},
                    "description": "Check n below 100.",
                },
            }],
        }
        client, transport = make_client(json.dumps(response))

        directive = OpenAICompatibleLLM(client).optimize_round(
            (candidate,),
            LLMContext(
                generation=0,
                selected=(candidate,),
                minimum_next_candidates=1,
            ),
        )

        self.assertEqual(len(directive.next_candidates), 1)
        self.assertEqual(
            directive.next_candidates[0].evolution_strategy, "numerical_test"
        )
        self.assertIn(
            '"minimum_next_candidates": 1',
            transport.calls[0][2]["messages"][1]["content"],
        )


class UnsupportedNumericalEvaluator:
    name = "unsupported-test"

    def evaluate(self, conjecture):
        return NumericalEvidence(
            conjecture.identifier,
            "unsupported",
            0,
            diagnostic="an experiment must be designed",
            evaluator=self.name,
        )


class AlwaysTestedEvaluator:
    name = "always-tested"

    def evaluate(self, conjecture):
        return NumericalEvidence(conjecture.identifier, "tested", 10, evaluator=self.name)


class FakeLLM:
    def optimize_round(self, candidates, context: LLMContext, *, invalid=()):
        assessments = tuple(
            CandidateAssessment(
                conjecture_id=candidate.identifier,
                interestingness_score=0.8,
                selected=True,
                rationale="Retained by fake evaluator.",
            )
            for candidate in candidates
        )
        if invalid:
            source = invalid[0]
            plan = TransformationPlan(
                source.identifier,
                "repair_expression",
                1.0,
                "Repair the invalid SymPy representation.",
                "Revalidate the repaired statement.",
                strategy="transformation",
            )
            repaired = Conjecture(
                Proposition("repaired", "True"),
                generation=context.generation + 1,
                parent_ids=(source.identifier,),
                transformation="llm-transformation-repair_expression",
                evolution_strategy="transformation",
                evolution_operation="repair_expression",
                source_kind="llm",
            )
            return RoundDirective(assessments, (plan,), (repaired,))
        return RoundDirective(assessments=assessments)


class FailingLLM:
    def optimize_round(self, candidates, context: LLMContext, *, invalid=()):
        raise RuntimeError("temporary endpoint failure")


class SelectiveLLM(FakeLLM):
    def optimize_round(self, candidates, context: LLMContext, *, invalid=()):
        assessments = tuple(
            CandidateAssessment(
                conjecture_id=candidate.identifier,
                interestingness_score=0.9 if index == 0 else 0.2,
                selected=index == 0,
                rationale="Selected first candidate." if index == 0 else "Filtered out.",
                correctness_score=0.9 if index == 0 else 0.2,
                novelty_score=0.9 if index == 0 else 0.2,
                simplicity_score=0.9 if index == 0 else 0.2,
                value_score=0.9 if index == 0 else 0.2,
                correlations=(
                    Correlation(
                        related_id=candidates[1 - index].identifier,
                        relationship="Alternative candidate in the same generation.",
                    ),
                )
                if len(candidates) == 2
                else (),
            )
            for index, candidate in enumerate(candidates)
        )
        return RoundDirective(assessments=assessments)


class PlanningLLM(FakeLLM):
    def optimize_round(self, candidates, context, *, invalid=()):
        base = super().optimize_round(candidates, context, invalid=invalid)
        if context.generation > 0:
            return base
        conjecture = candidates[0]
        plan = TransformationPlan(
            conjecture.identifier,
            "parameterize",
            0.9,
            "Introduce a structural parameter.",
            "Test the first ten parameter values.",
        )
        candidate = Conjecture(
                Proposition("planned", "1 + 1 == 2"),
                generation=context.generation + 1,
                parent_ids=(conjecture.identifier,),
                transformation="llm-generalization-parameterize",
                evolution_strategy="generalization",
                evolution_operation="parameterize",
                source_kind="llm",
            )
        return RoundDirective(
            assessments=base.assessments,
            plans=(plan,),
            next_candidates=(candidate,),
        )


class LLMDiscoveryIntegrationTests(unittest.TestCase):
    def test_round_optimizer_makes_exactly_one_model_call_per_generation(self) -> None:
        transport = RoundRecordingTransport()
        client = OpenAICompatibleClient(
            OpenAICompatibleConfig(
                base_url="https://llm.example/v1",
                api_key="token",
                model="research-director",
            ),
            transport=transport,
        )
        with tempfile.TemporaryDirectory() as directory:
            report = DiscoveryEngine(
                Path(directory) / "sympy.json",
                llm=OpenAICompatibleLLM(client),
                numerical_evaluators=(AlwaysTestedEvaluator(),),
            ).discover(
                (Conjecture(Proposition("seed", "True")),),
                generations=2,
            )

        self.assertEqual(report.generations, 2)
        self.assertEqual(len(transport.calls), 2)
        self.assertTrue(
            all(
                "Research Director" in call["messages"][0]["content"]
                for call in transport.calls
            )
        )
        self.assertIn(
            "llm-generalization-structural_lift",
            {item.transformation for item in report.validated},
        )

    def test_engine_records_and_executes_transformation_plans(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            engine = DiscoveryEngine(
                Path(directory) / "sympy.json",
                llm=PlanningLLM(),  # type: ignore[arg-type]
                llm_selection=False,
            )
            report = engine.discover(
                (Conjecture(Proposition("seed", "True")),), generations=2
            )

        self.assertEqual(len(report.transformation_plans), 1)
        self.assertEqual(report.transformation_plans[0].operation, "parameterize")
        self.assertIn(
            "llm-generalization-parameterize",
            {item.transformation for item in report.validated},
        )

    def test_experimental_gate_blocks_untested_conjecture_from_reproduction(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            seed = Conjecture(Proposition("untested", "True"))
            engine = DiscoveryEngine(
                Path(directory) / "sympy.json",
                llm=FakeLLM(),  # type: ignore[arg-type]
                numerical_evaluators=(UnsupportedNumericalEvaluator(),),
            )

            report = engine.discover((seed,))

        self.assertEqual(report.selected, ())
        self.assertEqual(
            {item.identifier for item in report.experiment_pending},
            {seed.identifier},
        )
        self.assertEqual(report.numerical_evidence[0].status, "unsupported")
        self.assertFalse(report.assessments[0].selected)

    def test_notebook_is_not_read_into_a_running_population(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            notebook = Path(directory) / "sympy.json"
            stored = Notebook(notebook)
            historical = Conjecture(Proposition("historical", "True"))
            stored.add(historical)
            stored.save()
            seed = Conjecture(Proposition("current_seed", "1 + 1 == 2"))
            engine = DiscoveryEngine(
                notebook,
                llm=FakeLLM(),  # type: ignore[arg-type]
                llm_selection=False,
            )

            report = engine.discover((seed,))

        self.assertEqual({item.identifier for item in report.validated}, {seed.identifier})
        self.assertNotIn(historical.identifier, {item.identifier for item in report.validated})

    def test_rechecks_llm_repair_in_the_next_generation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            engine = DiscoveryEngine(
                Path(directory) / "sympy.json",
                llm=FakeLLM(),  # type: ignore[arg-type]
            )

            report = engine.discover(
                (Conjecture(Proposition("broken", "badSymbol")),),
                generations=2,
            )

        self.assertEqual(len(report.invalid), 1)
        self.assertEqual(len(report.validated), 1)
        self.assertEqual(
            report.validated[0].transformation,
            "llm-transformation-repair_expression",
        )
        self.assertEqual(report.llm_errors, ())

    def test_endpoint_failure_is_reported_without_losing_verified_results(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            engine = DiscoveryEngine(
                Path(directory) / "sympy.json",
                llm=FailingLLM(),  # type: ignore[arg-type]
            )

            report = engine.discover(
                (Conjecture(Proposition("valid", "True")),),
                generations=2,
            )

        self.assertEqual(len(report.validated), 2)
        self.assertEqual(len(report.llm_errors), 2)
        self.assertIn("temporary endpoint failure", report.llm_errors[0])

    def test_llm_selection_controls_next_generation_and_is_persisted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            notebook = Path(directory) / "sympy.json"
            first = Conjecture(
                Equation("first", "a + b", "b + a", (
                    Binder("a", "integer"), Binder("b", "integer")
                ))
            )
            second = Conjecture(
                Equation("second", "a * b", "b * a", (
                    Binder("a", "integer"), Binder("b", "integer")
                ))
            )
            engine = DiscoveryEngine(
                notebook,
                transformations=(SymmetryTransformation(),),
                llm=SelectiveLLM(),  # type: ignore[arg-type]
            )

            report = engine.discover((first, second), generations=1)
            document = json.loads(notebook.read_text(encoding="utf-8"))

        self.assertEqual(len(report.validated), 4)
        self.assertEqual(len(report.assessments), 2)
        self.assertEqual(report.selected[0].identifier, first.identifier)
        self.assertNotIn(second.identifier, {item.identifier for item in report.selected})
        self.assertEqual(len(document["assessments"]), 1)
        self.assertEqual(len(document["conjectures"]), 1)
        self.assertTrue(document["assessments"][0]["selected"])


if __name__ == "__main__":
    unittest.main()
