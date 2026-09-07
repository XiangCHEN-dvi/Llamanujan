from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import isqrt

from .conjecture_patterns import ConjecturePattern, STANDARD_CONJECTURE_PATTERNS
from .lean_discovery import LeanTransformationPlan
from .research_evidence import ResearchEvidence, ResearchOperator
from .structural_discovery import SequenceStructureOperator, SeriesStructureOperator
from .template_search import TemplateSearchOperator


@dataclass(frozen=True)
class MathematicalToolPlugin:
    """A composable bundle of patterns, local operators, and experiment handlers."""

    name: str
    description: str
    conjecture_patterns: tuple[ConjecturePattern, ...] = ()
    research_operators: tuple[ResearchOperator, ...] = ()
    experiment_handlers: tuple[object, ...] = ()

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.description.strip():
            raise ValueError("tool plugin name and description must not be empty")


class MathematicalToolLibrary:
    """Resolve enabled mathematical tools without coupling them to the engine."""

    def __init__(self, plugins: Iterable[MathematicalToolPlugin]) -> None:
        by_name: dict[str, MathematicalToolPlugin] = {}
        for plugin in plugins:
            if plugin.name in by_name:
                raise ValueError(f"duplicate mathematical tool plugin: {plugin.name}")
            by_name[plugin.name] = plugin
        self._plugins = tuple(by_name.values())

    @property
    def plugins(self) -> tuple[MathematicalToolPlugin, ...]:
        return self._plugins

    @property
    def conjecture_patterns(self) -> tuple[ConjecturePattern, ...]:
        return _unique_named(
            pattern
            for plugin in self._plugins
            for pattern in plugin.conjecture_patterns
        )

    @property
    def research_operators(self) -> tuple[ResearchOperator, ...]:
        return _unique_named(
            operator
            for plugin in self._plugins
            for operator in plugin.research_operators
        )

    @property
    def experiment_handlers(self) -> tuple[object, ...]:
        handlers: list[object] = []
        kinds: set[str] = set()
        for plugin in self._plugins:
            for handler in plugin.experiment_handlers:
                handler_kinds = tuple(getattr(handler, "kinds", ()))
                overlap = kinds & set(handler_kinds)
                if overlap:
                    raise ValueError(
                        "duplicate experiment handler kinds: "
                        + ", ".join(sorted(overlap))
                    )
                kinds.update(handler_kinds)
                handlers.append(handler)
        return tuple(handlers)


def default_tool_library() -> MathematicalToolLibrary:
    """Return the target-agnostic library exposed to the round optimizer."""

    return MathematicalToolLibrary(
        (
            MathematicalToolPlugin(
                "structural-search",
                "Exact sequence, series, template, and relation search.",
                conjecture_patterns=STANDARD_CONJECTURE_PATTERNS,
                research_operators=(
                    SequenceStructureOperator(),
                    SeriesStructureOperator(),
                    TemplateSearchOperator(),
                ),
            ),
            MathematicalToolPlugin(
                "integer-sequence-congruences",
                "Exact partition-sequence generation and held-out congruence scans.",
                research_operators=(PartitionCongruenceOperator(),),
            ),
            MathematicalToolPlugin(
                "quadratic-surd-continued-fractions",
                "Exact periodic continued fractions and affine period-law scans.",
                research_operators=(QuadraticSurdContinuedFractionOperator(),),
            ),
        )
    )


class PartitionCongruenceOperator:
    name = "partition-congruence"
    capability = (
        "partition_congruence: exact local scan of p(a*n+b) mod m with strict holdout. "
        "Set operator=partition-congruence; optional strides and moduli are JSON integer arrays; "
        "optional discovery_limit, verification_limit, minimum_samples, and result_limit."
    )

    def supports(self, plan: LeanTransformationPlan) -> bool:
        parameters = dict(plan.parameters)
        return plan.operation == self.name or parameters.get("operator") == self.name

    def execute(
        self, plan: LeanTransformationPlan, generation: int
    ) -> Sequence[ResearchEvidence]:
        parameters = dict(plan.parameters)
        try:
            discovery_limit = _bounded_int(
                parameters, "discovery_limit", 300, minimum=20, maximum=5000
            )
            verification_limit = _bounded_int(
                parameters,
                "verification_limit",
                max(1000, discovery_limit + 200),
                minimum=discovery_limit + 1,
                maximum=20_000,
            )
            minimum_samples = _bounded_int(
                parameters, "minimum_samples", 20, minimum=3, maximum=1000
            )
            result_limit = _bounded_int(
                parameters, "result_limit", 32, minimum=1, maximum=256
            )
            strides = _integer_array(parameters.get("strides"), range(2, 14), 2, 256)
            moduli = _integer_array(parameters.get("moduli"), range(2, 14), 2, 10_000)
            values = partition_numbers(verification_limit)
        except (TypeError, ValueError) as error:
            return (_operator_error(self.name, plan, generation, str(error)),)

        supported: list[dict[str, object]] = []
        falsified = 0
        tested = 0
        for stride in strides:
            for residue in range(stride):
                discovery = tuple(range(residue, discovery_limit + 1, stride))
                holdout = tuple(range(
                    residue + ((discovery_limit - residue) // stride + 1) * stride,
                    verification_limit + 1,
                    stride,
                ))
                if len(discovery) < minimum_samples:
                    continue
                for modulus in moduli:
                    tested += 1
                    if any(values[index] % modulus for index in discovery):
                        continue
                    counterexample = next(
                        (index for index in holdout if values[index] % modulus), None
                    )
                    if counterexample is not None:
                        falsified += 1
                        continue
                    supported.append(
                        {
                            "stride": stride,
                            "residue": residue,
                            "modulus": modulus,
                            "discovery_samples": len(discovery),
                            "holdout_samples": len(holdout),
                            "formula": f"p({stride}*n+{residue}) ≡ 0 (mod {modulus})",
                        }
                    )
        primitive = _primitive_congruences(supported)[:result_limit]
        payload = {
            "tested_families": tested,
            "falsified_on_holdout": falsified,
            "discovery_limit": discovery_limit,
            "verification_limit": verification_limit,
            "supported": primitive,
        }
        return (_evidence(self.name, plan, generation, payload, len(primitive)),)


class QuadraticSurdContinuedFractionOperator:
    name = "quadratic-surd-continued-fraction"
    capability = (
        "quadratic_surd_continued_fraction: exact search for affine periodic-CF laws of "
        "sqrt(n^2+alpha*n+beta) with held-out n values. Set operator="
        "quadratic-surd-continued-fraction; provide alpha_values and beta_values as JSON "
        "integer arrays; optional n_start, discovery_n_stop, verification_n_stop, "
        "minimum_samples, maximum_period, and result_limit."
    )

    def supports(self, plan: LeanTransformationPlan) -> bool:
        parameters = dict(plan.parameters)
        return plan.operation == self.name or parameters.get("operator") == self.name

    def execute(
        self, plan: LeanTransformationPlan, generation: int
    ) -> Sequence[ResearchEvidence]:
        parameters = dict(plan.parameters)
        try:
            alphas = _integer_array(parameters.get("alpha_values"), range(-4, 9), -1000, 1000)
            betas = _integer_array(parameters.get("beta_values"), range(-8, 9), -10_000, 10_000)
            n_start = _bounded_int(parameters, "n_start", 2, minimum=1, maximum=10_000)
            discovery_stop = _bounded_int(
                parameters, "discovery_n_stop", 20, minimum=n_start + 1, maximum=20_000
            )
            verification_stop = _bounded_int(
                parameters,
                "verification_n_stop",
                max(60, discovery_stop + 20),
                minimum=discovery_stop + 1,
                maximum=50_000,
            )
            minimum_samples = _bounded_int(parameters, "minimum_samples", 4, minimum=3, maximum=1000)
            maximum_period = _bounded_int(parameters, "maximum_period", 24, minimum=1, maximum=500)
            result_limit = _bounded_int(parameters, "result_limit", 32, minimum=1, maximum=256)
        except (TypeError, ValueError) as error:
            return (_operator_error(self.name, plan, generation, str(error)),)

        discoveries: list[dict[str, object]] = []
        tested = 0
        falsified = 0
        for alpha in alphas:
            for beta in betas:
                tested += 1
                observations = _surd_observations(
                    alpha, beta, n_start, discovery_stop, maximum_period
                )
                laws = _infer_affine_period_laws(observations, minimum_samples)
                for period in laws:
                    counterexample = _first_cf_counterexample(
                        alpha,
                        beta,
                        period,
                        discovery_stop + 1,
                        verification_stop,
                    )
                    if counterexample is not None:
                        falsified += 1
                        continue
                    discoveries.append(
                        {
                            "alpha": alpha,
                            "beta": beta,
                            "period": [list(term) for term in period],
                            "n_min": min(item[0] for item in observations),
                            "holdout_start": discovery_stop + 1,
                            "holdout_stop": verification_stop,
                            "formula": _cf_formula(alpha, beta, period),
                        }
                    )
        payload = {
            "tested_families": tested,
            "falsified_on_holdout": falsified,
            "supported": discoveries[:result_limit],
        }
        return (_evidence(self.name, plan, generation, payload, len(discoveries)),)


def partition_numbers(limit: int) -> list[int]:
    """Compute p(0), ..., p(limit) exactly by Euler's pentagonal recurrence."""

    if limit < 0:
        raise ValueError("limit must be non-negative")
    values = [0] * (limit + 1)
    values[0] = 1
    for n in range(1, limit + 1):
        total = 0
        k = 1
        while True:
            first = k * (3 * k - 1) // 2
            if first > n:
                break
            sign = 1 if k % 2 else -1
            total += sign * values[n - first]
            second = k * (3 * k + 1) // 2
            if second <= n:
                total += sign * values[n - second]
            k += 1
        values[n] = total
    return values


def sqrt_continued_fraction(radicand: int) -> tuple[int, tuple[int, ...]]:
    """Return the exact periodic simple continued fraction of sqrt(radicand)."""

    if radicand <= 0:
        raise ValueError("radicand must be positive")
    a0 = isqrt(radicand)
    if a0 * a0 == radicand:
        raise ValueError("radicand must not be a perfect square")
    m, denominator, a = 0, 1, a0
    period: list[int] = []
    while True:
        m = denominator * a - m
        denominator = (radicand - m * m) // denominator
        a = (a0 + m) // denominator
        period.append(a)
        if a == 2 * a0:
            return a0, tuple(period)


def _surd_observations(
    alpha: int, beta: int, start: int, stop: int, maximum_period: int
) -> list[tuple[int, tuple[int, ...]]]:
    observations = []
    for n in range(start, stop + 1):
        radicand = n * n + alpha * n + beta
        if radicand <= 0 or isqrt(radicand) != n or isqrt(radicand) ** 2 == radicand:
            continue
        _, period = sqrt_continued_fraction(radicand)
        if len(period) <= maximum_period:
            observations.append((n, period))
    return observations


def _infer_affine_period_laws(
    observations: Sequence[tuple[int, tuple[int, ...]]], minimum_samples: int
) -> list[tuple[tuple[int, int], ...]]:
    by_length: dict[int, list[tuple[int, tuple[int, ...]]]] = defaultdict(list)
    for observation in observations:
        by_length[len(observation[1])].append(observation)
    laws = []
    for length, group in by_length.items():
        if len(group) < minimum_samples:
            continue
        terms: list[tuple[int, int]] = []
        for position in range(length):
            fitted = _fit_affine([(n, period[position]) for n, period in group])
            if fitted is None:
                break
            terms.append(fitted)
        else:
            laws.append(tuple(terms))
    return laws


def _fit_affine(samples: Sequence[tuple[int, int]]) -> tuple[int, int] | None:
    first_n, first_value = samples[0]
    second = next((item for item in samples[1:] if item[0] != first_n), None)
    if second is None:
        return None
    numerator = second[1] - first_value
    denominator = second[0] - first_n
    if numerator % denominator:
        return None
    slope = numerator // denominator
    intercept = first_value - slope * first_n
    return (slope, intercept) if all(
        slope * n + intercept == value for n, value in samples
    ) else None


def _first_cf_counterexample(
    alpha: int,
    beta: int,
    law: tuple[tuple[int, int], ...],
    start: int,
    stop: int,
) -> int | None:
    for n in range(start, stop + 1):
        radicand = n * n + alpha * n + beta
        if radicand <= 0 or isqrt(radicand) != n or isqrt(radicand) ** 2 == radicand:
            continue
        _, actual = sqrt_continued_fraction(radicand)
        expected = tuple(slope * n + intercept for slope, intercept in law)
        if actual != expected:
            return n
    return None


def _cf_formula(alpha: int, beta: int, law: tuple[tuple[int, int], ...]) -> str:
    terms = [f"{slope}*n+{intercept}" for slope, intercept in law]
    return f"sqrt(n^2+({alpha})*n+({beta})) = [n; overline({', '.join(terms)})]"


def _primitive_congruences(items: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    ordered = sorted(items, key=lambda item: (
        int(item["modulus"]), int(item["stride"]), int(item["residue"])
    ))
    for item in ordered:
        stride = int(item["stride"])
        residue = int(item["residue"])
        modulus = int(item["modulus"])
        if any(
            modulus == int(previous["modulus"])
            and stride % int(previous["stride"]) == 0
            and residue % int(previous["stride"]) == int(previous["residue"])
            for previous in result
        ):
            continue
        result.append(dict(item))
    return result


def _integer_array(
    value: str | None, default: Iterable[int], minimum: int, maximum: int
) -> tuple[int, ...]:
    decoded = list(default) if value is None else json.loads(value)
    if not isinstance(decoded, list) or not decoded:
        raise ValueError("expected a non-empty JSON integer array")
    if any(type(item) is not int or not minimum <= item <= maximum for item in decoded):
        raise ValueError(f"array integers must lie between {minimum} and {maximum}")
    return tuple(dict.fromkeys(decoded))


def _bounded_int(
    parameters: Mapping[str, str], name: str, default: int, *, minimum: int, maximum: int
) -> int:
    value = int(parameters.get(name, default))
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must lie between {minimum} and {maximum}")
    return value


def _evidence(
    source: str,
    plan: LeanTransformationPlan,
    generation: int,
    payload: Mapping[str, object],
    supported: int,
) -> ResearchEvidence:
    digest = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    return ResearchEvidence(
        f"{source}-{digest}",
        source,
        f"{source} tested {payload.get('tested_families', 0)} families and retained {supported} held-out-supported laws.",
        source,
        generation,
        payload,
        "supported" if supported else "insufficient-data",
    )


def _operator_error(
    source: str, plan: LeanTransformationPlan, generation: int, message: str
) -> ResearchEvidence:
    return ResearchEvidence(
        f"{source}-error-{hashlib.sha256(message.encode()).hexdigest()[:12]}",
        source,
        f"{source} could not execute: {message}",
        source,
        generation,
        {"plan": plan.to_dict(), "error": message},
        "error",
    )


def _unique_named(items: Iterable[object]):
    result = []
    names = set()
    for item in items:
        name = getattr(item, "name")
        if name in names:
            continue
        names.add(name)
        result.append(item)
    return tuple(result)
