from __future__ import annotations

import unittest

from llamanujan.lean_discovery import LeanTransformationPlan
from llamanujan.tool_plugins import (
    PartitionCongruenceOperator,
    QuadraticSurdContinuedFractionOperator,
    default_tool_library,
    partition_numbers,
    sqrt_continued_fraction,
)


def plan(operator: str, parameters: dict[str, str]) -> LeanTransformationPlan:
    return LeanTransformationPlan(
        "source",
        operator,
        0.8,
        "Run an exact held-out structural search.",
        "Reject every law with a holdout counterexample.",
        tuple({"operator": operator, **parameters}.items()),
    )


class MathematicalToolPluginTests(unittest.TestCase):
    def test_default_library_exposes_composable_tools(self) -> None:
        library = default_tool_library()

        self.assertEqual(len(library.plugins), 3)
        self.assertGreaterEqual(len(library.conjecture_patterns), 20)
        self.assertEqual(
            {item.name for item in library.research_operators},
            {
                "sequence-structure",
                "series-structure",
                "template-search",
                "partition-congruence",
                "quadratic-surd-continued-fraction",
            },
        )

    def test_partition_tool_preserves_exact_computation(self) -> None:
        self.assertEqual(partition_numbers(10), [1, 1, 2, 3, 5, 7, 11, 15, 22, 30, 42])
        evidence = PartitionCongruenceOperator().execute(
            plan(
                "partition-congruence",
                {
                    "strides": "[5, 7, 11]",
                    "moduli": "[5, 7, 11]",
                    "discovery_limit": "300",
                    "verification_limit": "1000",
                },
            ),
            1,
        )[0]
        laws = {
            (item["stride"], item["residue"], item["modulus"])
            for item in evidence.payload["supported"]
        }
        self.assertIn((5, 4, 5), laws)
        self.assertIn((7, 5, 7), laws)
        self.assertIn((11, 6, 11), laws)

    def test_continued_fraction_tool_uses_unseen_values(self) -> None:
        self.assertEqual(sqrt_continued_fraction(10), (3, (6,)))
        evidence = QuadraticSurdContinuedFractionOperator().execute(
            plan(
                "quadratic-surd-continued-fraction",
                {
                    "alpha_values": "[0]",
                    "beta_values": "[1]",
                    "n_start": "2",
                    "discovery_n_stop": "8",
                    "verification_n_stop": "20",
                },
            ),
            1,
        )[0]

        self.assertEqual(evidence.status, "supported")
        law = evidence.payload["supported"][0]
        self.assertEqual(law["period"], [[2, 0]])
        self.assertEqual(law["holdout_stop"], 20)


if __name__ == "__main__":
    unittest.main()
