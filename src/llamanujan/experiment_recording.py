from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping


def _timestamp() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds")


class ExperimentRecorder:
    """Durable, append-only evidence and per-round snapshots for one run.

    This is an audit trail, not a resume checkpoint. The Notebook remains the
    selective long-term mathematical archive.
    """

    schema_version = 1

    def __init__(
        self,
        result_dir: str | Path,
        *,
        metadata: Mapping[str, object] | None = None,
    ) -> None:
        self.result_dir = Path(result_dir)
        self.result_dir.mkdir(parents=True, exist_ok=True)
        self.run_path = self.result_dir / "run.json"
        self.events_path = self.result_dir / "events.jsonl"
        self.log_path = self.result_dir / "experiment.log"
        self.final_report_path = self.result_dir / "final-report.json"
        self._metadata = dict(metadata or {})
        self._run_document: dict[str, object] | None = None

    def start(
        self,
        *,
        requested_generations: int,
        seeds: list[dict[str, object]],
    ) -> None:
        if self._run_document is None:
            self._run_document = {
                "schema_version": self.schema_version,
                "status": "running",
                "started_at": _timestamp(),
                "finished_at": None,
                "requested_generations": requested_generations,
                "completed_generations": 0,
                "result_directory": str(self.result_dir.resolve()),
                "metadata": self._metadata,
                "seeds": seeds,
            }
        self._write_json(self.run_path, self._run_document)
        self.append_event("run_started", {"seeds": seeds})

    def append_event(
        self,
        kind: str,
        payload: Mapping[str, object],
        *,
        generation: int | None = None,
    ) -> None:
        event: dict[str, object] = {
            "timestamp": _timestamp(),
            "kind": kind,
            "payload": dict(payload),
        }
        if generation is not None:
            event["generation"] = generation
        encoded = json.dumps(event, ensure_ascii=False, sort_keys=True)
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(encoded + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def write_round(self, generation: int, payload: Mapping[str, object]) -> Path:
        path = self.result_dir / f"round-{generation:04d}.json"
        document = {
            "schema_version": self.schema_version,
            "generation": generation,
            "recorded_at": _timestamp(),
            **dict(payload),
        }
        self._write_json(path, document)
        if self._run_document is not None:
            self._run_document["completed_generations"] = max(
                generation,
                int(self._run_document.get("completed_generations", 0)),
            )
            self._write_json(self.run_path, self._run_document)
        self.append_event(
            "round_recorded",
            {"path": path.name},
            generation=generation,
        )
        return path

    def write_final_report(self, payload: Mapping[str, object]) -> Path:
        self._write_json(self.final_report_path, dict(payload))
        self.append_event(
            "final_report_written", {"path": self.final_report_path.name}
        )
        return self.final_report_path

    def finish(
        self,
        status: str,
        *,
        summary: Mapping[str, object] | None = None,
    ) -> None:
        if status not in {"completed", "interrupted", "failed"}:
            raise ValueError("unsupported experiment status")
        if self._run_document is None:
            self._run_document = {
                "schema_version": self.schema_version,
                "started_at": None,
                "completed_generations": 0,
                "metadata": self._metadata,
            }
        self._run_document["status"] = status
        self._run_document["finished_at"] = _timestamp()
        if summary is not None:
            self._run_document["summary"] = dict(summary)
        self._write_json(self.run_path, self._run_document)
        self.append_event("run_finished", {"status": status})

    def attach_log_handler(self, *, level: int = logging.INFO) -> logging.Handler:
        resolved = self.log_path.resolve()
        root = logging.getLogger()
        for handler in root.handlers:
            if (
                isinstance(handler, logging.FileHandler)
                and Path(handler.baseFilename).resolve() == resolved
            ):
                return handler
        handler = logging.FileHandler(self.log_path, encoding="utf-8")
        handler.setLevel(level)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s.%(msecs)03d %(levelname)s %(name)s: %(message)s",
                datefmt="%Y-%m-%dT%H:%M:%S%z",
            )
        )
        root.addHandler(handler)
        return handler

    @staticmethod
    def _write_json(path: Path, payload: Mapping[str, object]) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
