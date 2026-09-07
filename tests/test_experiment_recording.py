from __future__ import annotations

import json
import logging
import tempfile
import unittest
from pathlib import Path

from llamanujan.experiment_recording import ExperimentRecorder


class ExperimentRecorderTests(unittest.TestCase):
    def test_run_artifacts_are_written_durably_to_one_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result_dir = Path(directory) / "experiment"
            recorder = ExperimentRecorder(result_dir, metadata={"model": "test"})
            handler = recorder.attach_log_handler()
            previous_level = logging.getLogger().level
            try:
                logging.getLogger().setLevel(logging.INFO)
                recorder.start(requested_generations=2, seeds=[{"id": "seed"}])
                logging.getLogger("test.experiment").info("round is running")
                recorder.append_event(
                    "llm_round_directive",
                    {"next_candidates": [{"id": "next"}]},
                    generation=1,
                )
                recorder.write_round(1, {"status": "completed"})
                recorder.write_final_report({"selected": ["next"]})
                recorder.finish("completed")
            finally:
                logging.getLogger().setLevel(previous_level)
                logging.getLogger().removeHandler(handler)
                handler.close()

            run = json.loads((result_dir / "run.json").read_text(encoding="utf-8"))
            events = [
                json.loads(line)
                for line in (result_dir / "events.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]

            self.assertEqual(run["status"], "completed")
            self.assertEqual(run["completed_generations"], 1)
            self.assertTrue((result_dir / "round-0001.json").exists())
            self.assertTrue((result_dir / "final-report.json").exists())
            self.assertIn("round is running", (result_dir / "experiment.log").read_text())
            self.assertIn("llm_round_directive", [event["kind"] for event in events])
            self.assertTrue(all("timestamp" in event for event in events))


if __name__ == "__main__":
    unittest.main()
