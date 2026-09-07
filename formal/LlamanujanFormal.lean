import Mathlib.Data.Nat.Prime.Basic
import Mathlib.NumberTheory.DiophantineApproximation.ContinuedFractions
import Mathlib.Tactic
import LlamanujanFormal.Core
import LlamanujanFormal.Transformations

/-!
# Llamanujan formalization root

This module is the trusted entry point for definitions and proofs promoted from
the conjecture-discovery pipeline. Generated candidate files import this module
and are accepted only when Lean elaborates them successfully.
-/

namespace Llamanujan

example : 2 + 2 = 4 := by
  norm_num

example (a b : ℤ) (proof : a = b) : b = a := by
  exact (symmetryTransformation (Equation.mk a b)).sound proof

end Llamanujan
