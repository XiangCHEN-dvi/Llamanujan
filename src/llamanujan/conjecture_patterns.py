from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ConjecturePattern:
    """A domain-independent schema for inventing a falsifiable mathematical claim.

    Patterns describe changes in mathematical content, rather than proof-preserving
    rewrites of an existing formula.  The LLM selects a small portfolio of these
    schemas once per round; concrete Lean statements are then tested locally.
    """

    name: str
    purpose: str
    required_jump: str
    falsification: str
    preferred_forms: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.purpose.strip():
            raise ValueError("conjecture pattern names and purposes must not be empty")

    @property
    def capability(self) -> str:
        forms = ", ".join(self.preferred_forms) or "any formal statement"
        return (
            f"{self.name}: {self.purpose} Required structural jump: "
            f"{self.required_jump} Preferred forms: {forms}. "
            f"Falsify by: {self.falsification}"
        )


# This catalogue contains no domain constants, named theorems, or target problems.
# It is deliberately a vocabulary of research moves that can be instantiated in
# number theory, analysis, algebra, combinatorics, geometry, or another domain.
STANDARD_CONJECTURE_PATTERNS: tuple[ConjecturePattern, ...] = (
    # Historically productive moves are stated as domain-independent schemas.
    # The research director chooses among them from the current mathematical
    # structure and evidence; the catalogue assigns no preferred destination.
    ConjecturePattern(
        "hypergeometric_deformation",
        "Lift a summand with rational consecutive-term ratio into a parameter family and search parameter shifts, contiguous relations, transformations, or special values.",
        "Introduce one or more genuine parameters and relate distinct parameter values or summation forms.",
        "verify term ratios symbolically, then compare held-out coefficients and high-precision sums away from fitted parameters.",
        ("series", "recurrence", "scalar"),
    ),
    ConjecturePattern(
        "q_series_product_sum",
        "Search for a nontrivial equality between a q-series, an infinite product, a theta-like sum, or a coefficient-generating function.",
        "Change representation between sum, product, and coefficient descriptions while retaining a shared q-parameter.",
        "compare many held-out coefficients exactly and test analytically distinct numerical q values inside the convergence domain.",
        ("series", "generating_function"),
    ),
    ConjecturePattern(
        "continued_fraction_lift",
        "Represent a quantity or generating function by a structured continued fraction and predict partial numerator/denominator laws.",
        "Introduce convergents with index-dependent coefficients; a finite decimal fit or constant continued fraction is insufficient.",
        "test additional convergents, convergence rates, poles, and independent parameter values.",
        ("recurrence", "sequence", "generating_function"),
    ),
    ConjecturePattern(
        "modular_substitution",
        "Search for covariance, invariance, or an algebraic relation under a fractional-linear change of the underlying parameter.",
        "Introduce a nontrivial parameter substitution and predict its weight, multiplier, or companion function.",
        "test generic complex parameters, generator compositions, fixed points, and transformation-law consistency.",
        ("scalar", "series", "generating_function"),
    ),
    ConjecturePattern(
        "theta_product_dissection",
        "Split a series or product by residue classes and recombine the pieces into theta-, eta-, or product-like identities.",
        "Introduce a genuine dissection modulus or complementary product and predict relations among the components.",
        "check substantially more coefficients than used for discovery and test every residue class.",
        ("series", "generating_function", "sequence"),
    ),
    ConjecturePattern(
        "singular_value_specialization",
        "Identify exceptional parameter values where a transcendental-looking expression becomes algebraic or satisfies a low-degree polynomial.",
        "Move from numerical closeness to a trace, norm, minimal-polynomial, or exact special-value claim across a characterized locus.",
        "use integer-relation discovery and independent higher precision, then test nearby non-exceptional parameters as controls.",
        ("scalar", "sequence"),
    ),
    ConjecturePattern(
        "complementary_parameter_duality",
        "Pair a parameter with a complementary, reciprocal, or transformed parameter and search for a bilinear or invariant relation.",
        "Introduce a mathematically motivated companion parameter; taking a reciprocal of the same equation is forbidden.",
        "test independent pairs, involution consistency, fixed points, and boundary degeneration.",
        ("scalar", "series"),
    ),
    ConjecturePattern(
        "series_acceleration",
        "Transform a series into a substantially faster-converging family and conjecture the coefficient law and limiting constant.",
        "Predict a new indexed summand, typically with polynomial-in-index factors, and quantify a different convergence rate.",
        "verify partial sums, term ratios, error asymptotics, and held-out parameter values at independent precision.",
        ("series", "recurrence", "scalar"),
    ),
    ConjecturePattern(
        "parameter_family",
        "Replace isolated examples by a parameterized family and predict its valid locus.",
        "Introduce a genuine free parameter or object class; changing constants alone is forbidden.",
        "sample both predicted members and nearby non-members, including held-out parameters.",
        ("sequence", "series", "scalar"),
    ),
    ConjecturePattern(
        "assumption_boundary",
        "Relax, exchange, or classify assumptions and locate the boundary of validity.",
        "Change the hypothesis space and state which assumptions are necessary or sufficient.",
        "search systematically just outside the proposed boundary.",
        ("scalar", "sequence"),
    ),
    ConjecturePattern(
        "invariant_relation",
        "Relate two or more independently computed invariants by equality, inequality, or dependence.",
        "Introduce a second observable and a non-tautological relation between observables.",
        "generate objects with independently varying invariant values.",
        ("scalar", "sequence"),
    ),
    ConjecturePattern(
        "sharp_bound",
        "Propose a quantitative upper/lower bound together with extremal or equality cases.",
        "Add an order relation, a claimed best constant, or a characterization of equality.",
        "optimize over bounded instances and target the claimed extremal cases.",
        ("scalar", "sequence"),
    ),
    ConjecturePattern(
        "recurrence_law",
        "Predict a finite recurrence, holonomic relation, or nonlinear evolution law.",
        "Replace pointwise values by a relation across at least two indices or states.",
        "fit on discovery terms and test on strictly held-out terms.",
        ("recurrence", "sequence"),
    ),
    ConjecturePattern(
        "generating_function",
        "Encode a family in a generating function and predict a rational, algebraic, or functional form.",
        "Introduce coefficient extraction or a generating variable, not a restatement of one value.",
        "compare coefficients beyond those used to construct the proposed form.",
        ("generating_function", "series"),
    ),
    ConjecturePattern(
        "coefficient_structure",
        "Predict integrality, signs, congruences, growth, or relations among expansion coefficients.",
        "Make a statement across coefficient indices rather than append one fitted coefficient.",
        "compute unseen coefficients and test exceptional residue classes and signs.",
        ("series", "sequence", "recurrence"),
    ),
    ConjecturePattern(
        "functional_equation",
        "Predict symmetry under a nontrivial argument map, composition, or duality.",
        "Introduce a transformed argument or object and a relation not implied by elementary rewriting.",
        "test generic, singular, fixed, and boundary points of the argument map.",
        ("scalar", "generating_function"),
    ),
    ConjecturePattern(
        "differential_structure",
        "Predict a differential equation, differential recurrence, or derivative invariant.",
        "Relate distinct derivative orders with nontrivial coefficients.",
        "validate additional series coefficients or independent numerical solutions.",
        ("differential_equation", "series"),
    ),
    ConjecturePattern(
        "asymptotic_law",
        "Predict the scale, leading constant, or complete residual law of a family.",
        "Introduce a limit or error law across a growing parameter, not a looser tolerance.",
        "test successively larger held-out parameters and competing normalizations.",
        ("sequence", "series", "scalar"),
    ),
    ConjecturePattern(
        "arithmetic_property",
        "Predict integrality, divisibility, valuation, algebraicity, trace, norm, or congruence.",
        "Move from numerical closeness to an exact arithmetic property of a family.",
        "perform exact computation and search small primes, valuations, and exceptional cases.",
        ("sequence", "scalar"),
    ),
    ConjecturePattern(
        "analogy_transfer",
        "Transfer a mechanism to a structurally analogous object class or operation.",
        "Change the ambient object/function while explicitly preserving a mechanism, not surface syntax.",
        "test cases where the analogy's required mechanism holds and where it fails.",
        ("any",),
    ),
    ConjecturePattern(
        "inverse_characterization",
        "Conjecture that an observed property characterizes the objects producing it.",
        "Reverse a one-way observation into a necessary-and-sufficient or classification claim.",
        "search broadly for impostor objects satisfying the property.",
        ("scalar", "sequence"),
    ),
    ConjecturePattern(
        "exception_classification",
        "Predict the complete finite or structured set of exceptions to a generic law.",
        "State a generic rule and an independently meaningful exceptional locus.",
        "enumerate a bounded universe and target omitted or spurious exceptions.",
        ("scalar", "sequence"),
    ),
    ConjecturePattern(
        "counterexample_boundary",
        "Deliberately strengthen a plausible claim until it fails, then conjecture the sharp boundary.",
        "Change the claim so failure is genuinely possible and make the boundary measurable.",
        "run adversarial counterexample search before any proof attempt.",
        ("any",),
    ),
)


def conjecture_pattern_capabilities(
    patterns: tuple[ConjecturePattern, ...] = STANDARD_CONJECTURE_PATTERNS,
) -> tuple[str, ...]:
    return tuple(pattern.capability for pattern in patterns)


def conjecture_pattern_names(
    patterns: tuple[ConjecturePattern, ...] = STANDARD_CONJECTURE_PATTERNS,
) -> frozenset[str]:
    return frozenset(pattern.name for pattern in patterns)

