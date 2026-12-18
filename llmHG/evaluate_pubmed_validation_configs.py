"""Evaluate one disjoint PubMed configuration shard on validation splits only.

This helper is used to consume a validation-search budget on otherwise idle
GPUs.  It deliberately has no baseline-result argument and no final-test path.
Each configuration is evaluated on all requested validation masks and written
to an independent JSONL file.  The main tuner later merges these rows by
``config_key`` before it alone decides whether to stop and run the single final
test evaluation.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmHG import cora_text_llm_sr_hgnn as experiment  # noqa: E402
from llmHG import tune_cora_text_accuracy as protocol  # noqa: E402
from llmHG import tune_pubmed_text_accuracy as tuner  # noqa: E402


def load_seen(path: Path | None) -> set[str]:
    if path is None or not path.is_file():
        return set()
    return {str(row["config_key"]) for row in tuner.read_jsonl(path)}


def select_configs(
    path: Path,
    start_rank: int,
    end_rank: int,
    num_splits: int,
    seed: int,
) -> List[Dict[str, Any]]:
    if start_rank <= 0 or end_rank < start_rank:
        raise ValueError("Ranks must satisfy 1 <= start_rank <= end_rank.")
    selected: List[Dict[str, Any]] = []
    for fallback_rank, row in enumerate(tuner.read_jsonl(path), start=1):
        rank = int(row.get("priority_rank", fallback_rank))
        if start_rank <= rank <= end_rank:
            config = row.get("config", row)
            selected.append(
                {
                    "priority_rank": rank,
                    "config": tuner.normalized_config(config, num_splits, seed),
                }
            )
    return selected


def evaluate(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    trials_path = output_dir / "validation_trials.jsonl"
    state_path = output_dir / "worker_state.json"

    artifact = experiment.load_training_artifact(str(Path(args.artifact).resolve()))
    if artifact.get("dataset") != "pubmed_text":
        raise ValueError(f"Expected pubmed_text artifact, got {artifact.get('dataset')!r}.")
    experiment.selected_split_count(artifact, int(args.num_splits))
    llm_indices, llm_targets, llm_summary = experiment.load_llm_targets(
        Path(args.llm_results).resolve(), artifact
    )
    device = experiment.resolve_device(args.device)

    selected = select_configs(
        Path(args.configs).resolve(),
        int(args.start_rank),
        int(args.end_rank),
        int(args.num_splits),
        int(args.seed),
    )
    existing = tuner.read_jsonl(trials_path) if args.resume else []
    if trials_path.exists() and not args.resume:
        raise FileExistsError(f"Worker output already exists: {trials_path}")
    seen = load_seen(Path(args.seen_trials).resolve() if args.seen_trials else None)
    seen.update(str(row["config_key"]) for row in existing)
    active_seconds = sum(float(row["seconds"]) for row in existing)
    prediction_cache: Dict[float, Any] = {}
    started_at = time.time()
    stop_status = "complete"
    shared_stop_reason = None
    shared_stop_path = (
        Path(args.shared_stop_file).resolve() if args.shared_stop_file else None
    )

    for item in selected:
        if shared_stop_path is not None and shared_stop_path.is_file():
            try:
                shared_stop = json.loads(shared_stop_path.read_text(encoding="utf-8"))
                shared_stop_reason = shared_stop.get("reason")
            except (OSError, json.JSONDecodeError):
                shared_stop_reason = "shared_stop_requested"
            stop_status = (
                "stopped_shared_budget"
                if shared_stop_reason == "active_budget_reached"
                else "stopped_shared_target"
            )
            break
        config = item["config"]
        key = tuner.config_key(config)
        if key in seen:
            continue
        trial_started = time.perf_counter()
        weights, structure, student = protocol.structure_for_config(
            artifact,
            llm_indices,
            llm_targets,
            config,
            prediction_cache,
            int(args.student_cv_folds),
        )
        validation = protocol.evaluate_validation(artifact, weights, config, device)
        row: Dict[str, Any] = {
            "trial": len(existing),
            "config_key": key,
            "config": config,
            "validation": validation,
            "structure": structure,
            "student_cross_validation": student["cross_validation"],
            "seconds": time.perf_counter() - trial_started,
            "completed_at_unix": time.time(),
            "parallel_worker": args.worker_name,
            "priority_rank": int(item["priority_rank"]),
            "test_data_used": False,
        }
        tuner.append_jsonl(trials_path, row)
        existing.append(row)
        seen.add(key)
        active_seconds += float(row["seconds"])
        tuner.atomic_json_dump(
            state_path,
            {
                "status": "running",
                "worker_name": args.worker_name,
                "device": str(device),
                "rank_range": [int(args.start_rank), int(args.end_rank)],
                "completed_trials": len(existing),
                "active_search_seconds": active_seconds,
                "active_search_hours": active_seconds / 3600.0,
                "last_update_unix": time.time(),
                "test_evaluations_completed": 0,
                "test_data_used": False,
                "llm": llm_summary,
            },
        )
        print(
            json.dumps(
                {
                    "worker": args.worker_name,
                    "priority_rank": item["priority_rank"],
                    "val_acc": validation["mean_accuracy"],
                    "seconds": row["seconds"],
                    "config_key": key,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        if args.target_accuracy is not None and float(
            validation["mean_accuracy"]
        ) >= float(args.target_accuracy):
            stop_status = "target_reached"
            if shared_stop_path is not None and not shared_stop_path.exists():
                tuner.atomic_json_dump(
                    shared_stop_path,
                    {
                        "reason": "validation_target_reached",
                        "worker_name": args.worker_name,
                        "config_key": key,
                        "priority_rank": int(item["priority_rank"]),
                        "validation_accuracy": float(validation["mean_accuracy"]),
                        "target_accuracy": float(args.target_accuracy),
                        "created_at_unix": time.time(),
                        "test_evaluations_completed": 0,
                        "test_data_used": False,
                    },
                )
            break

    tuner.atomic_json_dump(
        state_path,
        {
            "status": stop_status,
            "worker_name": args.worker_name,
            "device": str(device),
            "rank_range": [int(args.start_rank), int(args.end_rank)],
            "completed_trials": len(existing),
            "active_search_seconds": active_seconds,
            "active_search_hours": active_seconds / 3600.0,
            "started_at_unix": started_at,
            "finished_at_unix": time.time(),
            "test_evaluations_completed": 0,
            "test_data_used": False,
            "target_accuracy": args.target_accuracy,
            "shared_stop_file": str(shared_stop_path) if shared_stop_path else None,
            "shared_stop_reason": shared_stop_reason,
            "trials": str(trials_path),
            "llm": llm_summary,
        },
    )
    print(f"VALIDATION_SHARD_COMPLETE={state_path}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", default=str(tuner.DEFAULT_ARTIFACT))
    parser.add_argument("--llm-results", default=str(tuner.DEFAULT_LLM_RESULTS))
    parser.add_argument("--configs", required=True)
    parser.add_argument("--seen-trials", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--worker-name", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--start-rank", type=int, required=True)
    parser.add_argument("--end-rank", type=int, required=True)
    parser.add_argument("--num-splits", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--student-cv-folds", type=int, default=5)
    parser.add_argument("--target-accuracy", type=float, default=None)
    parser.add_argument("--shared-stop-file", default=None)
    parser.add_argument("--resume", action="store_true")
    return parser


if __name__ == "__main__":
    evaluate(build_parser().parse_args())
