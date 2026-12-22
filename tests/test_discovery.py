from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from llamanujan.discovery import (
    Binder,
    Conjecture,
    DiscoveryEngine,
    Equation,
    Proposition,
    SymmetryTransformation,
)


class DiscoveryEngineTests(unittest.TestCase):
    def test_reports_round_stage_and_candidate_progress_through_logging(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            seed = Conjecture(Proposition("logged_candidate", "True"))
            engine = DiscoveryEngine(
                Path(directory) / "sympy.json",
            )

            with self.assertLogs("llamanujan.discovery", level="INFO") as logs:
                engine.discover((seed,), generations=1)

            output = "\n".join(logs.output)
            self.assertIn("round 1/1 started", output)
            self.assertIn("SymPy validation started", output)
            self.assertIn("name=logged_candidate", output)
            self.assertIn("SymPy validation completed", output)
            self.assertIn("local search campaign completed", output)
            self.assertIn("round 1/1 completed", output)
            self.assertIn("discovery completed", output)

    def test_runs_generations_without_archiving_unassessed_statements(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            notebook = Path(directory) / "sympy.json"
            seed = Conjecture(
                Equation(
                    "candidate",
                    "a + b",
                    "b + a",
                    (Binder("a", "integer"), Binder("b", "integer")),
                )
            )
            engine = DiscoveryEngine(
                notebook,
                transformations=(SymmetryTransformation(),),
            )

            report = engine.discover((seed,), generations=2)

            # With no evolution provider, the symbolic view is evaluated in the
            # same round rather than being delayed to a synthetic second round.
            self.assertEqual(report.generations, 1)
            self.assertEqual(len(report.validated), 2)
            self.assertEqual(len(report.symbolic_manipulations), 1)
            self.assertEqual(len(report.invalid), 0)
            self.assertEqual(report.archived, 0)
            self.assertFalse(notebook.exists())

    def test_archives_an_invalid_sympy_statement_with_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            engine = DiscoveryEngine(
                Path(directory) / "sympy.json",
            )
            seed = Conjecture(Proposition("invalid", "badSymbol == 1"))

            report = engine.discover((seed,))

            self.assertEqual(len(report.validated), 0)
            self.assertEqual(len(report.invalid), 1)
            self.assertIn("undeclared symbol", report.invalid[0].diagnostic)
