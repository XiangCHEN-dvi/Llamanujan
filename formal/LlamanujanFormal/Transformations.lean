import LlamanujanFormal.Core
import Mathlib.Data.Real.Basic
import Mathlib.Tactic

namespace Llamanujan

universe u v

namespace Equation

@[simp]
theorem symm_holds_iff {α : Type u} (equation : Equation α) :
    equation.symm.Holds ↔ equation.Holds := by
  simp [Holds, symm, eq_comm]

theorem map_holds {α : Type u} {β : Type v} (function : α → β)
    (equation : Equation α) (proof : equation.Holds) :
    (equation.map function).Holds := by
  exact congrArg function proof

theorem add_right_holds {α : Type u} [Add α] (term : α)
    (equation : Equation α) (proof : equation.Holds) :
    (equation.map (fun value => value + term)).Holds := by
  exact congrArg (fun value => value + term) proof

theorem multiply_right_holds {α : Type u} [Mul α] (term : α)
    (equation : Equation α) (proof : equation.Holds) :
    (equation.map (fun value => value * term)).Holds := by
  exact congrArg (fun value => value * term) proof

theorem pow_holds {α : Type u} [Pow α Nat] (exponent : Nat)
    (equation : Equation α) (proof : equation.Holds) :
    (equation.map (fun value => value ^ exponent)).Holds := by
  exact congrArg (fun value => value ^ exponent) proof

end Equation

namespace Approximation

@[simp]
theorem residual_holds_iff (lhs rhs tolerance : ℝ) :
    abs ((lhs - rhs) - 0) < tolerance ↔ abs (lhs - rhs) < tolerance := by
  simp

/-- Normalize an absolute error by a nonzero reference scale. -/
theorem relative_error_holds_iff (lhs rhs tolerance : ℝ) (rhs_ne : rhs ≠ 0) :
    abs (lhs / rhs - 1) < tolerance / abs rhs ↔
      abs (lhs - rhs) < tolerance := by
  have rhs_abs_pos : 0 < abs rhs := abs_pos.mpr rhs_ne
  have identity : lhs / rhs - 1 = (lhs - rhs) / rhs := by
    field_simp
  rw [identity, abs_div]
  exact div_lt_div_iff_of_pos_right rhs_abs_pos

/-- Pass an approximation to reciprocal coordinates without losing its exact error scale. -/
theorem reciprocal_error_holds_iff (lhs rhs tolerance : ℝ)
    (lhs_ne : lhs ≠ 0) (rhs_ne : rhs ≠ 0) :
    abs (1 / lhs - 1 / rhs) < tolerance / (abs lhs * abs rhs) ↔
      abs (lhs - rhs) < tolerance := by
  have product_abs_pos : 0 < abs lhs * abs rhs :=
    mul_pos (abs_pos.mpr lhs_ne) (abs_pos.mpr rhs_ne)
  have identity : 1 / lhs - 1 / rhs = (rhs - lhs) / (lhs * rhs) := by
    field_simp
  rw [identity, abs_div, abs_mul, abs_sub_comm]
  exact div_lt_div_iff_of_pos_right product_abs_pos

end Approximation

/-- Turn equality symmetry into a proof-carrying formula transformation. -/
theorem symmetryTransformation {α : Type u} (equation : Equation α) :
    FormulaTransformation
      ⟨equation.Holds⟩
      ⟨equation.symm.Holds⟩ :=
  ⟨fun proof => proof.symm⟩

/-- Applying a function to both sides is a sound, though not generally reversible,
formula transformation. -/
theorem congruenceTransformation {α : Type u} {β : Type v}
    (function : α → β) (equation : Equation α) :
    FormulaTransformation
      ⟨equation.Holds⟩
      ⟨(equation.map function).Holds⟩ :=
  ⟨fun proof => Equation.map_holds function equation proof⟩

/-- Specializing a universally quantified formula is sound. -/
theorem specializationTransformation {α : Type u} (predicate : α → Prop)
    (value : α) : FormulaTransformation ⟨∀ x, predicate x⟩ ⟨predicate value⟩ :=
  ⟨fun proof => proof value⟩

end Llamanujan
