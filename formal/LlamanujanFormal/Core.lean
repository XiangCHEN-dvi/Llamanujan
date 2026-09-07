/-!
# Lean-native formula representation

The discovery system treats a proposition as the authoritative statement of a
formula. An unproved conjecture is data containing a proposition; it is not added
to Lean's environment as an axiom.
-/

namespace Llamanujan

universe u v

/-- A mathematical statement that may or may not currently have a proof. -/
structure Formula where
  statement : Prop

/-- A typed equality, the main discovery object for formula search. -/
structure Equation (α : Type u) where
  lhs : α
  rhs : α

namespace Equation

/-- The proposition asserted by an equation candidate. -/
def Holds {α : Type u} (equation : Equation α) : Prop :=
  equation.lhs = equation.rhs

/-- Exchange the two sides of an equation without changing its meaning. -/
def symm {α : Type u} (equation : Equation α) : Equation α :=
  ⟨equation.rhs, equation.lhs⟩

/-- Apply the same typed function to both sides of an equation. -/
def map {α : Type u} {β : Type v} (function : α → β)
    (equation : Equation α) : Equation β :=
  ⟨function equation.lhs, function equation.rhs⟩

end Equation

/-- A formal transformation carries a proof that its target follows from its source. -/
structure FormulaTransformation (source target : Formula) where
  sound : source.statement → target.statement

end Llamanujan
