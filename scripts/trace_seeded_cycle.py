from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

from llamanujan import (
    ExperimentRecorder,
    OpenAICompatibleLeanLLM,
    OpenAICompatibleClient,
    OpenAICompatibleConfig,
    build_ramanujan_constant_engine,
    ramanujan_constant_seed,
)


def summarize(item) -> dict[str, object]:
    return {
        "id": item.identifier,
        "generation": item.generation,
        "transformation": item.transformation,
        "parents": list(item.parent_ids),
        "status": item.status,
        "statement": item.statement.to_dict(),
        "diagnostic": item.diagnostic,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--notebook")
    parser.add_argument(
        "--result-dir",
        help=(
            "directory for this run's log, event stream, round snapshots, "
            "Notebook, and final report"
        ),
    )
    parser.add_argument("--precision", type=int, default=80)
    parser.add_argument(
        "--llm-profile",
        help="named LLAMANUJAN_LLM_PROFILE_* configuration to use",
    )
    parser.add_argument(
        "--output",
        help="write the final JSON report to this path instead of stdout",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s.%(msecs)03d %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )
    result_dir = Path(args.result_dir) if args.result_dir else Path(
        "experiments"
    ) / datetime.now().astimezone().strftime("run-%Y%m%d-%H%M%S-%f")
    recorder = ExperimentRecorder(
        result_dir,
        metadata={
            "entrypoint": "scripts/trace_seeded_cycle.py",
            "precision": args.precision,
        },
    )
    recorder.attach_log_handler(level=getattr(logging, args.log_level))
    notebook_path = Path(args.notebook) if args.notebook else result_dir / "notebook.json"
    logging.getLogger(__name__).info("experiment result directory: %s", result_dir.resolve())

    try:
        candidates = (ramanujan_constant_seed(precision=args.precision),)
        provider = OpenAICompatibleLeanLLM(
            OpenAICompatibleClient(
                OpenAICompatibleConfig.from_env(profile=args.llm_profile)
            ),
            imports=("Mathlib", "LlamanujanFormal")
        )
        engine = build_ramanujan_constant_engine(
            notebook_path,
            llm=provider,
            experiment_recorder=recorder,
        )
        report = engine.discover(candidates, generations=args.generations)
    except KeyboardInterrupt:
        recorder.finish("interrupted")
        logging.getLogger(__name__).warning(
            "experiment interrupted; durable results remain in %s", result_dir.resolve()
        )
        raise SystemExit(130)
    except Exception as error:
        recorder.finish("failed", summary={"error": str(error)})
        logging.getLogger(__name__).exception(
            "experiment failed; durable results remain in %s", result_dir.resolve()
        )
        raise

    payload = {
        "initial_seed": summarize(candidates[0]),
        "generation_zero_candidates": [summarize(item) for item in candidates],
        "completed_generations": report.generations,
        "elaborated": [summarize(item) for item in report.elaborated],
        "invalid": [summarize(item) for item in report.invalid],
        "unverified": [summarize(item) for item in report.unverified],
        "numerical_evidence": [
            item.to_dict() for item in report.numerical_evidence
        ],
        "assessments": [item.to_dict() for item in report.assessments],
        "transformation_plans": [
            item.to_dict() for item in report.transformation_plans
        ],
        "symbolic_manipulations": [
            summarize(item) for item in report.symbolic_manipulations
        ],
        "research_evidence": [
            item.to_dict() for item in report.research_evidence
        ],
        "database_queries": list(report.database_queries),
        "database_hits": list(report.database_hits),
        "selected": [summarize(item) for item in report.selected],
        "experiment_pending": [
            summarize(item) for item in report.experiment_pending
        ],
        "llm_errors": list(report.llm_errors),
        "llm_warnings": list(report.llm_warnings),
        "llm_last_response": (
            provider.client.last_completion.content
            if report.llm_errors and provider.client.last_completion is not None
            else None
        ),
    }
    recorder.write_final_report(payload)
    recorder.finish(
        "completed",
        summary={
            "completed_generations": report.generations,
            "selected": len(report.selected),
            "notebook_written": len(report.notebook_written),
            "llm_errors": len(report.llm_errors),
            "llm_warnings": len(report.llm_warnings),
        },
    )
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + "\n", encoding="utf-8")
        print(f"Saved JSON report to {output_path}")
    else:
        print(rendered)
    print(f"Experiment results saved to {result_dir.resolve()}")


if __name__ == "__main__":
    main()
