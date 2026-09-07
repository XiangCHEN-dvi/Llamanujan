from __future__ import annotations

from dataclasses import dataclass

from .lean_discovery import LeanBinder, LeanConjecture, LeanEquation
from .pattern_discovery import PolynomialDiscovery, PolynomialFormula


@dataclass(frozen=True)
class PolynomialLeanAdapter:
    """Compile a discovered polynomial family into a denominator-cleared Lean equation."""

    lhs: str
    binder: LeanBinder = LeanBinder("n", "ℤ")
    imports: tuple[str, ...] = ("Mathlib.Data.Int.Basic",)
    namespace: str = "Llamanujan.Generated"

    def conjecture(
        self,
        formula: PolynomialFormula,
        *,
        name: str,
        generation: int = 0,
        parent_ids: tuple[str, ...] = (),
    ) -> LeanConjecture:
        denominator, coefficients = formula.integer_form()
        rhs = _lean_polynomial(coefficients, self.binder.name)
        return LeanConjecture(
            LeanEquation(
                name=name,
                lhs=f"({denominator} : {self.binder.type}) * ({self.lhs})",
                rhs=rhs,
                binders=(self.binder,),
                imports=self.imports,
                namespace=self.namespace,
            ),
            generation=generation,
            parent_ids=parent_ids,
            transformation="algorithmic-polynomial-interpolation",
        )

    def supported_conjecture(
        self, discovery: PolynomialDiscovery, *, name: str
    ) -> LeanConjecture:
        if discovery.status != "supported" or discovery.formula is None:
            raise ValueError("only a supported polynomial discovery can become a conjecture")
        return self.conjecture(discovery.formula, name=name)


def _lean_polynomial(coefficients: tuple[int, ...], variable: str) -> str:
    terms: list[str] = []
    for power, coefficient in enumerate(coefficients):
        if coefficient == 0:
            continue
        magnitude = abs(coefficient)
        if power == 0:
            term = str(magnitude)
        else:
            variable_term = variable if power == 1 else f"{variable} ^ {power}"
            term = variable_term if magnitude == 1 else f"{magnitude} * {variable_term}"
        terms.append(f"-({term})" if coefficient < 0 else term)
    return " + ".join(terms) or "0"
