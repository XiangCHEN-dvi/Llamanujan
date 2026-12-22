from __future__ import annotations

from dataclasses import dataclass

from .discovery import Binder, Conjecture, Equation
from .pattern_discovery import PolynomialDiscovery, PolynomialFormula


@dataclass(frozen=True)
class PolynomialAdapter:
    """Compile a discovered polynomial family into a denominator-cleared SymPy equation."""

    lhs: str
    binder: Binder = Binder("n", "integer")

    def conjecture(
        self,
        formula: PolynomialFormula,
        *,
        name: str,
        generation: int = 0,
        parent_ids: tuple[str, ...] = (),
    ) -> Conjecture:
        denominator, coefficients = formula.integer_form()
        rhs = _polynomial(coefficients, self.binder.name)
        return Conjecture(
            Equation(
                name=name,
                lhs=f"{denominator} * ({self.lhs})",
                rhs=rhs,
                binders=(self.binder,),
            ),
            generation=generation,
            parent_ids=parent_ids,
            transformation="algorithmic-polynomial-interpolation",
        )

    def supported_conjecture(
        self, discovery: PolynomialDiscovery, *, name: str
    ) -> Conjecture:
        if discovery.status != "supported" or discovery.formula is None:
            raise ValueError("only a supported polynomial discovery can become a conjecture")
        return self.conjecture(discovery.formula, name=name)


def _polynomial(coefficients: tuple[int, ...], variable: str) -> str:
    terms: list[str] = []
    for power, coefficient in enumerate(coefficients):
        if coefficient == 0:
            continue
        magnitude = abs(coefficient)
        if power == 0:
            term = str(magnitude)
        else:
            variable_term = variable if power == 1 else f"{variable} ** {power}"
            term = variable_term if magnitude == 1 else f"{magnitude} * {variable_term}"
        terms.append(f"-({term})" if coefficient < 0 else term)
    return " + ".join(terms) or "0"
