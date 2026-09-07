from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from .experiment_recording import ExperimentRecorder
from .lean_llm import OpenAICompatibleLeanLLM
from .llm import OpenAICompatibleClient, OpenAICompatibleConfig
from .ramanujan_architecture import (
    build_ramanujan_constant_engine,
    ramanujan_constant_seed,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llamanujan",
        description="Run the general mathematical-conjecture discovery workflow.",
    )
    parser.add_argument("--generations", type=int, default=2)
    parser.add_argument("--precision", type=int, default=100)
    parser.add_argument("--notebook", help="optional high-quality conjecture archive")
    parser.add_argument("--result-dir", help="durable result directory for this run")
    parser.add_argument(
        "--llm-profile", help="named LLAMANUJAN_LLM_PROFILE_* configuration to use"
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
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
            "entrypoint": "llamanujan",
            "seed_profile": "ramanujan-constant",
            "precision": args.precision,
        },
    )
    recorder.attach_log_handler(level=getattr(logging, args.log_level))
    notebook = Path(args.notebook) if args.notebook else result_dir / "notebook.json"
    seed = ramanujan_constant_seed(precision=args.precision)
    logging.getLogger(__name__).info(
        "experiment result directory: %s", result_dir.resolve()
    )
    try:
        engine = build_ramanujan_constant_engine(
            notebook,
            llm=OpenAICompatibleLeanLLM(
                OpenAICompatibleClient(
                    OpenAICompatibleConfig.from_env(profile=args.llm_profile)
                ),
                imports=("Mathlib", "LlamanujanFormal"),
            ),
            experiment_recorder=recorder,
        )
        report = engine.discover((seed,), generations=args.generations)
    except KeyboardInterrupt:
        recorder.finish("interrupted")
        logging.getLogger(__name__).warning(
            "experiment interrupted; durable results remain in %s", result_dir.resolve()
        )
        raise
    except Exception as error:
        recorder.finish("failed", summary={"error": str(error)})
        raise

    recorder.write_final_report(
        {
            "initial_seed": seed.to_dict(),
            "completed_generations": report.generations,
            "elaborated": [item.to_dict() for item in report.elaborated],
            "invalid": [item.to_dict() for item in report.invalid],
            "unverified": [item.to_dict() for item in report.unverified],
            "numerical_evidence": [
                item.to_dict() for item in report.numerical_evidence
            ],
            "assessments": [item.to_dict() for item in report.assessments],
            "transformation_plans": [
                item.to_dict() for item in report.transformation_plans
            ],
            "symbolic_manipulations": [
                item.to_dict() for item in report.symbolic_manipulations
            ],
            "research_evidence": [
                item.to_dict() for item in report.research_evidence
            ],
            "selected": [item.to_dict() for item in report.selected],
            "experiment_pending": [
                item.to_dict() for item in report.experiment_pending
            ],
            "llm_errors": list(report.llm_errors),
            "llm_warnings": list(report.llm_warnings),
        }
    )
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
    print(
        f"Completed {report.generations} rounds; elaborated {len(report.elaborated)}, "
        f"selected {len(report.selected)}, archived {len(report.notebook_written)}."
    )
    print(f"Experiment results saved to {result_dir.resolve()}.")
