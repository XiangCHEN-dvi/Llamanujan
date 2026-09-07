from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from llamanujan.formal import DEFAULT_FORMAL_ROOT, LeanProject, LeanResult, LeanVerifier
from llamanujan.lean_discovery import (
    ApproximationResidualTransformation,
    CanonicalEquationOrientation,
    CongruenceTransformation,
    LeanBinder,
    LeanConjecture,
    LeanDiscoveryEngine,
    LeanEquation,
    LeanNotebook,
    LeanProposition,
    LeanApproximation,
    SymmetryTransformation,
)


class FakeVerifier:
    def verify(self, declaration: str, *, imports: tuple[str, ...]) -> LeanResult:
        return LeanResult(
            command=("fake-lean",),
            returncode=1 if "badSymbol" in declaration else 0,
            stdout="",
            stderr="unknown identifier 'badSymbol'" if "badSymbol" in declaration else "",
        )


class LeanStatementTests(unittest.TestCase):
    def test_equation_renders_as_a_closed_lean_proposition(self) -> None:
        equation = LeanEquation(
            name="add_comm_candidate",
            binders=(LeanBinder("a", "ℤ"), LeanBinder("b", "ℤ")),
            lhs="a + b",
            rhs="b + a",
        )

        source = equation.render_definition()

        self.assertIn("def add_comm_candidate : Prop :=", source)
        self.assertIn("∀ (a : ℤ) (b : ℤ), (a + b) = (b + a)", source)

    def test_conjecture_identity_depends_on_formal_statement(self) -> None:
        first = LeanConjecture(LeanProposition("candidate", "True"))
        same = LeanConjecture(LeanProposition("candidate", "True"), generation=3)
        different = LeanConjecture(LeanProposition("candidate", "False"))

        self.assertEqual(first.identifier, same.identifier)
        self.assertNotEqual(first.identifier, different.identifier)

    def test_formal_validation_distinguishes_typing_derivation_and_proof(self) -> None:
        success = LeanResult(("lean",), 0, "", "")
        ordinary = LeanConjecture(LeanProposition("ordinary", "True"))
        known = LeanConjecture(
            LeanProposition("known", "True"), knowledge_status="known"
        )
        source = LeanConjecture(
            LeanApproximation("close", "(2 : ℝ)", "(1 : ℝ)", "(2 : ℝ)")
        )
        derived = ApproximationResidualTransformation().apply(source)[0]

        self.assertEqual(ordinary.with_result(success).formal_validation, "well_typed")
        self.assertEqual(known.with_result(success).formal_validation, "proved")
        self.assertEqual(derived.with_result(success).formal_validation, "derived")
        self.assertIn("example :", derived.render_verification_declaration())

    def test_transformations_preserve_formal_provenance(self) -> None:
        conjecture = LeanConjecture(
            LeanEquation("candidate", "a", "b", (LeanBinder("a", "ℤ"), LeanBinder("b", "ℤ")))
        )

        symmetric = SymmetryTransformation().apply(conjecture)[0]
        mapped = CongruenceTransformation("fun x : ℤ => x + 1", "succ").apply(conjecture)[0]

        self.assertEqual(symmetric.statement.lhs, "b")
        self.assertEqual(symmetric.formal_rule, "Llamanujan.Equation.symm_holds_iff")
        self.assertIn("fun x : ℤ => x + 1", mapped.statement.lhs)
        self.assertEqual(mapped.formal_rule, "Llamanujan.Equation.map_holds")

        symmetric_twice = SymmetryTransformation().apply(symmetric)[0]
        self.assertEqual(symmetric_twice.identifier, conjecture.identifier)

        canonical = CanonicalEquationOrientation().apply(
            LeanConjecture(
                LeanEquation(
                    "long_left",
                    "a + b + 0",
                    "a",
                    (LeanBinder("a", "ℤ"), LeanBinder("b", "ℤ")),
                )
            )
        )[0]
        self.assertEqual(canonical.statement.lhs, "a")
        self.assertEqual(canonical.evolution_strategy, "transformation")


class LeanDiscoveryEngineTests(unittest.TestCase):
    def test_reports_round_stage_and_candidate_progress_through_logging(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            seed = LeanConjecture(LeanProposition("logged_candidate", "True"))
            engine = LeanDiscoveryEngine(
                Path(directory) / "lean.json",
                verifier=FakeVerifier(),  # type: ignore[arg-type]
            )

            with self.assertLogs("llamanujan.lean_discovery", level="INFO") as logs:
                engine.discover((seed,), generations=1)

            output = "\n".join(logs.output)
            self.assertIn("round 1/1 started", output)
            self.assertIn("Lean verification started", output)
            self.assertIn("name=logged_candidate", output)
            self.assertIn("Lean verification completed", output)
            self.assertIn("local search campaign completed", output)
            self.assertIn("round 1/1 completed", output)
            self.assertIn("discovery completed", output)

    def test_runs_generations_without_archiving_unassessed_statements(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            notebook = Path(directory) / "lean.json"
            seed = LeanConjecture(
                LeanEquation(
                    "candidate",
                    "a + b",
                    "b + a",
                    (LeanBinder("a", "ℤ"), LeanBinder("b", "ℤ")),
                )
            )
            engine = LeanDiscoveryEngine(
                notebook,
                verifier=FakeVerifier(),  # type: ignore[arg-type]
                transformations=(SymmetryTransformation(),),
            )

            report = engine.discover((seed,), generations=2)

            # With no evolution provider, the symbolic view is evaluated in the
            # same round rather than being delayed to a synthetic second round.
            self.assertEqual(report.generations, 1)
            self.assertEqual(len(report.elaborated), 2)
            self.assertEqual(len(report.symbolic_manipulations), 1)
            self.assertEqual(len(report.invalid), 0)
            self.assertEqual(report.archived, 0)
            self.assertFalse(notebook.exists())

    def test_archives_an_invalid_lean_statement_with_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            engine = LeanDiscoveryEngine(
                Path(directory) / "lean.json",
                verifier=FakeVerifier(),  # type: ignore[arg-type]
            )
            seed = LeanConjecture(LeanProposition("invalid", "badSymbol = 1"))

            report = engine.discover((seed,))

            self.assertEqual(len(report.elaborated), 0)
            self.assertEqual(len(report.invalid), 1)
            self.assertIn("unknown identifier", report.invalid[0].diagnostic)


@unittest.skipUnless(
    os.environ.get("LLAMANUJAN_RUN_LEAN_TESTS") == "1",
    "set LLAMANUJAN_RUN_LEAN_TESTS=1 to run Lean-native integration tests",
)
class LeanNativeIntegrationTests(unittest.TestCase):
    def test_generated_equation_elaborates_in_lean(self) -> None:
        equation = LeanEquation(
            name="add_comm_candidate",
            binders=(LeanBinder("a", "ℤ"), LeanBinder("b", "ℤ")),
            lhs="a + b",
            rhs="b + a",
        )
        verifier = LeanVerifier(LeanProject(DEFAULT_FORMAL_ROOT, timeout=120))

        result = verifier.verify(
            equation.render_definition(), imports=equation.imports
        )

        self.assertTrue(result.successful, result.diagnostic)


if __name__ == "__main__":
    unittest.main()
