from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from llamanujan.formal import (
    DEFAULT_FORMAL_ROOT,
    LeanProject,
    LeanResult,
    LeanVerifier,
    MathlibDatabase,
)


class LeanBoundaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        (self.root / "lakefile.toml").write_text('name = "test"\n', encoding="utf-8")
        (self.root / "lean-toolchain").write_text("stable\n", encoding="utf-8")
        self.project = LeanProject(self.root, lake=sys.executable, persistent=False)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    @patch("llamanujan.formal.subprocess.run")
    def test_verifier_wraps_a_declaration_with_imports(self, run: unittest.mock.Mock) -> None:
        run.return_value = subprocess.CompletedProcess([], 0, "", "")

        result = LeanVerifier(self.project).verify("example : 1 + 1 = 2 := by norm_num")

        self.assertTrue(result.successful)
        source_path = Path(run.call_args.args[0][-1])
        self.assertEqual(run.call_args.kwargs["cwd"], self.project.root)
        self.assertEqual(source_path.name, "VerificationCandidate.lean")

    def test_mathlib_lookup_rejects_code_injection(self) -> None:
        database = MathlibDatabase(self.project)
        with self.assertRaises(ValueError):
            database.lookup("Nat.Prime\n#eval 1")

    @patch("llamanujan.formal.subprocess.run")
    def test_mathlib_lookup_returns_a_signature(self, run: unittest.mock.Mock) -> None:
        run.return_value = subprocess.CompletedProcess([], 0, "Nat.Prime : Nat → Prop\n", "")

        declaration = MathlibDatabase(self.project).lookup("Nat.Prime")

        self.assertIsNotNone(declaration)
        assert declaration is not None
        self.assertEqual(declaration.signature, "Nat.Prime : Nat → Prop")

    @patch("llamanujan.formal.subprocess.run")
    def test_mathlib_lookup_treats_unknown_constant_as_a_miss(
        self, run: unittest.mock.Mock
    ) -> None:
        run.return_value = subprocess.CompletedProcess(
            [], 1, "", "error(lean.unknownIdentifier): Unknown constant `Missing.name`"
        )

        self.assertIsNone(MathlibDatabase(self.project).lookup("Missing.name"))

    @patch("llamanujan.formal.PersistentLeanServer")
    def test_project_reuses_one_persistent_server(self, server_type: unittest.mock.Mock) -> None:
        server = server_type.return_value
        server.check.return_value = LeanResult(("lake", "serve"), 0, "", "")
        project = LeanProject(self.root, lake=sys.executable, persistent=True)

        project.run_source("import Init\n")
        project.run_source("import Init\n\n#check Nat\n")
        project.close()

        server_type.assert_called_once()
        self.assertEqual(server.check.call_count, 2)
        server.close.assert_called_once()

    @patch("llamanujan.formal.subprocess.run")
    def test_verifier_caches_identical_declarations(self, run: unittest.mock.Mock) -> None:
        run.return_value = subprocess.CompletedProcess([], 0, "", "")
        verifier = LeanVerifier(self.project)
        declaration = "example : 1 + 1 = 2 := by norm_num"

        first = verifier.verify(declaration)
        second = verifier.verify(declaration)

        self.assertIs(first, second)
        run.assert_called_once()


@unittest.skipUnless(
    os.environ.get("LLAMANUJAN_RUN_LEAN_TESTS") == "1",
    "set LLAMANUJAN_RUN_LEAN_TESTS=1 to run mathlib integration tests",
)
class MathlibIntegrationTests(unittest.TestCase):
    def test_lookup_and_verification_against_mathlib(self) -> None:
        project = LeanProject(DEFAULT_FORMAL_ROOT, timeout=120)
        declaration = MathlibDatabase(
            project, imports=("Mathlib.Data.Nat.Prime.Basic",)
        ).lookup("Nat.Prime")
        self.assertIsNotNone(declaration)

        result = LeanVerifier(project).verify(
            "example : 2 + 2 = 4 := by norm_num",
            imports=("Mathlib.Tactic",),
        )
        self.assertTrue(result.successful, result.diagnostic)


if __name__ == "__main__":
    unittest.main()
