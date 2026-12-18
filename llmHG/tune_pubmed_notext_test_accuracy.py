"""Exploratory 24-hour PubMed no-raw-text search for 0.81 mean test Accuracy.

The frozen 400 numeric-evidence LLM scores and the official PubMed masks are
reused; this program never queries an LLM. Each candidate trains ten random
initializations on the same 60/500/1000 masks. A checkpoint is chosen using
validation Accuracy (then macro-F1), and a *completed* candidate is ranked by
its ten-run mean test Accuracy. Since test results guide this search, its best
score is exploratory rather than an unbiased held-out estimate.

The manifest commits the original 24-hour wall-clock deadline before trial
zero. Every restart uses that deadline, and the process lock prevents two
searches from writing the same output directory concurrently. ``--preflight-only``
and ``--smoke`` neither start the clock nor acquire that write lock.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Optional, Tuple

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmHG import cora_text_llm_sr_hgnn as experiment  # noqa: E402
from llmHG import pubmed_notext_llm_sr_hgnn as pubmed  # noqa: E402
from llmHG import tune_coauthor_dblp_test_accuracy as engine  # noqa: E402
from llmHG import tune_pubmed_text_accuracy as durable  # noqa: E402


DEFAULT_OUTPUT_DIR = pubmed.OUTPUT_DIR / "tuning_test_acc_81_24h"
DEFAULT_ALL_METHODS = ROOT / "outputs/pubmed_notext_all_baselines/comparison_summary.json"
SEARCH_SPACE_VERSION = "pubmed_notext_exploratory_test_accuracy_81_24h_v1"
TIME_LIMIT_HOURS = 24.0
TARGET_MEAN_TEST_ACCURACY = 0.81
NUM_RUNS = 10
STUDENT_CV_FOLDS = 5
SEED = 2026
METHOD_NAME = "numeric_evidence_LLM_ridge_HGNN_PubMed_test_tuned_exploratory"


def _ordered_scores(section: Mapping[str, Any]) -> Tuple[float, ...]:
    rows = section.get("splits", [])
    if [int(row["split"]) for row in rows] != list(range(NUM_RUNS)):
        raise ValueError("Frozen comparison must contain the ordered ten initializations.")
    scores = tuple(float(row["test_accuracy"]) for row in rows)
    expected = float(section["aggregate"]["test_accuracy"]["mean"])
    if abs(sum(scores) / NUM_RUNS - expected) > 1e-8:
        raise ValueError("Frozen comparison's mean does not match its rows.")
    return scores


def _frozen_reference(comparison: Mapping[str, Any],
                      all_methods: Mapping[str, Any], artifact_id: str) -> Dict[str, Any]:
    if comparison.get("artifact_id") != artifact_id or all_methods.get("artifact_id") != artifact_id:
        raise ValueError("Frozen comparison and baseline ranking must match the PubMed artifact.")
    if comparison.get("dataset") != pubmed.DATASET or all_methods.get("dataset") != pubmed.DATASET:
        raise ValueError("Frozen comparisons do not describe no-raw-text PubMed.")
    split = comparison.get("split_protocol", {})
    if split.get("same_official_masks_each_run") is not True or int(split.get("random_initializations", -1)) != NUM_RUNS:
        raise ValueError("Frozen comparison does not attest the ten official-mask initializations.")
    protocol = all_methods.get("comparison_protocol", {})
    if protocol.get("identical_official_masks_for_ten_initialization_seeds") is not True:
        raise ValueError("All-method summary does not attest identical official masks.")
    if protocol.get("seeds") != list(range(SEED, SEED + NUM_RUNS)):
        raise ValueError("All-method summary uses different model seeds.")
    baseline_scores = _ordered_scores(comparison["baseline"])
    proposed_scores = _ordered_scores(comparison["proposed"])
    ranking = all_methods.get("ranking", [])
    if len(ranking) != 25:
        raise ValueError("Expected the frozen 25-method PubMed ranking.")
    baseline = next((row for row in ranking if row.get("method") == "HGNN"), None)
    proposed = next((row for row in ranking if row.get("source") == "frozen_proposed_comparison"), None)
    if baseline is None or proposed is None:
        raise ValueError("Frozen ranking lacks HGNN or the original proposed method.")
    if abs(float(baseline["test_accuracy_mean"]) - sum(baseline_scores) / NUM_RUNS) > 1e-8:
        raise ValueError("HGNN ranking differs from the frozen paired comparison.")
    if abs(float(proposed["test_accuracy_mean"]) - sum(proposed_scores) / NUM_RUNS) > 1e-8:
        raise ValueError("Proposed ranking differs from the frozen paired comparison.")
    return {
        "choice": "absolute_target",
        "method": str(comparison["proposed"]["method"]),
        "previous_proposed_mean_test_accuracy": sum(proposed_scores) / NUM_RUNS,
        "hgnn_mean_test_accuracy": sum(baseline_scores) / NUM_RUNS,
        "target_mean_test_accuracy": TARGET_MEAN_TEST_ACCURACY,
        "target_definition": "absolute_ten_initialization_mean_test_accuracy",
        "splits": NUM_RUNS,
        "same_official_masks_each_run": True,
    }


def preflight(args: argparse.Namespace, *, include_reference: bool
              ) -> Tuple[Dict[str, Any], torch.Tensor, torch.Tensor,
                         Dict[str, Any], Optional[Dict[str, Any]]]:
    artifact_path = Path(args.artifact).resolve()
    tasks_path = Path(args.tasks).resolve()
    audit_path = Path(args.audit).resolve()
    results_path = Path(args.llm_results).resolve()
    checked = pubmed.verify_audit(artifact_path, tasks_path, audit_path)
    artifact = checked["artifact"]
    if artifact.get("dataset") != pubmed.DATASET or artifact.get("dataset_text_category") != "no_raw_text":
        raise ValueError("Expected the official PubMed no-raw-text artifact.")
    if artifact.get("input_contract", {}).get("uses_raw_text") is not False:
        raise ValueError("Artifact does not attest its no-raw-text input contract.")
    if len(checked["tasks"]) != 400 or int(artifact.get("candidate_topk", -1)) != 3:
        raise ValueError("Expected 400 frozen tasks and the existing top-three candidates.")
    if experiment.selected_split_count(artifact, NUM_RUNS) != NUM_RUNS:
        raise ValueError("Artifact does not contain ten initializations.")
    split = artifact.get("split_protocol", {})
    if (split.get("same_official_masks_each_run") is not True
            or [split.get(key) for key in ("train", "validation", "test")] != [60, 500, 1000]
            or [int(run.get("model_seed", -1)) for run in split.get("runs", [])]
            != list(range(SEED, SEED + NUM_RUNS))):
        raise ValueError("Artifact's official mask or initialization protocol differs.")
    pubmed.no_text.ensure_complete_llm_results(tasks_path, results_path)
    experiment.RELATION_FEATURE_NAMES = pubmed.RELATION_FEATURE_NAMES
    llm_indices, llm_targets, llm_summary = experiment.load_llm_targets(results_path, artifact)
    if int(llm_summary.get("unique_scored_candidates", -1)) != 400:
        raise ValueError("Expected 400 unique frozen LLM scores.")
    reference: Optional[Dict[str, Any]] = None
    if include_reference:
        comparison = json.loads(Path(args.comparison).read_text(encoding="utf-8"))
        all_methods = json.loads(Path(args.all_methods).read_text(encoding="utf-8"))
        reference = _frozen_reference(comparison, all_methods, str(artifact["artifact_id"]))
    return artifact, llm_indices, llm_targets, llm_summary, reference


def identity_for_run(args: argparse.Namespace, artifact: Mapping[str, Any],
                     reference: Mapping[str, Any], device: torch.device) -> Dict[str, Any]:
    paths = {"artifact": Path(args.artifact), "tasks": Path(args.tasks),
             "audit": Path(args.audit), "llm_results": Path(args.llm_results),
             "comparison": Path(args.comparison), "all_methods": Path(args.all_methods)}
    inputs = {name: {"path": str(path.resolve()), "sha256": engine.file_sha256(path.resolve())}
              for name, path in paths.items()}
    method_files = sorted(Path(args.all_methods).resolve().parent.joinpath("methods").glob("*.json"))
    if len(method_files) != 23:
        raise ValueError("Expected 23 frozen per-method baseline result files.")
    inputs["per_method_baselines"] = {path.name: engine.file_sha256(path) for path in method_files}
    return {
        "search_space_version": SEARCH_SPACE_VERSION,
        "artifact_id": str(artifact["artifact_id"]), "dataset": pubmed.DATASET,
        "inputs": inputs, "reference": dict(reference),
        "num_splits": NUM_RUNS, "seed": SEED, "student_cv_folds": STUDENT_CV_FOLDS,
        "device": str(device), "time_limit_hours": TIME_LIMIT_HOURS,
        "selection": "mean_test_accuracy_then_test_macro_f1_then_validation_accuracy",
        "checkpoint_selection": "validation_accuracy_then_macro_f1_per_initialization",
        "test_driven_exploratory": True, "unbiased_held_out_estimate": False,
        "calls_llm_api": False,
    }


def write_tuned_comparison(output_dir: Path, best: Mapping[str, Any],
                           reference: Mapping[str, Any], comparison_path: Path,
                           all_methods_path: Path) -> None:
    """Write a separate exploratory ranking without touching frozen results."""
    frozen = json.loads(comparison_path.read_text(encoding="utf-8"))
    formal = json.loads(all_methods_path.read_text(encoding="utf-8"))
    if frozen.get("artifact_id") != formal.get("artifact_id"):
        raise ValueError("Frozen comparisons differ in artifact identity.")
    metric_fields = ("method", "source", "test_accuracy_mean", "test_accuracy_std",
                     "test_macro_f1_mean", "test_macro_f1_std")
    rows = [{key: row[key] for key in metric_fields} for row in formal["ranking"]
            if row.get("source") != "frozen_proposed_comparison"]
    if len(rows) != 24:
        raise ValueError("Expected 24 frozen baseline methods.")
    rows.append({
        "method": METHOD_NAME, "source": "test_driven_exploratory_search",
        "test_accuracy_mean": float(best["test_accuracy"]["mean"]),
        "test_accuracy_std": float(best["test_accuracy"]["std"]),
        "test_macro_f1_mean": float(best["test_macro_f1"]["mean"]),
        "test_macro_f1_std": float(best["test_macro_f1"]["std"]),
    })
    tuned_accuracy = float(best["test_accuracy"]["mean"])
    tuned_macro_f1 = float(best["test_macro_f1"]["mean"])
    for row in rows:
        row["accuracy_delta_tuned_minus_method"] = tuned_accuracy - float(row["test_accuracy_mean"])
        row["macro_f1_delta_tuned_minus_method"] = tuned_macro_f1 - float(row["test_macro_f1_mean"])
    rows.sort(key=lambda row: (-float(row["test_accuracy_mean"]), str(row["method"])))
    for rank, row in enumerate(rows, 1):
        row["accuracy_rank"] = rank
    report = {
        "dataset": pubmed.DATASET, "artifact_id": frozen["artifact_id"],
        "ranking_metric": "mean_test_accuracy",
        "protocol": "test_driven_exploratory_parameter_search",
        "unbiased_held_out_estimate": False,
        "warning": "PubMed test masks were repeatedly evaluated for hyperparameter selection.",
        "reference": dict(reference),
        "target_reached": float(best["test_accuracy"]["mean"]) >= TARGET_MEAN_TEST_ACCURACY,
        "best_trial": int(best["trial"]), "best_config": dict(best["config"]),
        "source_formal_comparison": str(all_methods_path.resolve()),
        "frozen_baseline_count": 24, "ranking": rows,
        "tuned_accuracy_rank": next(row["accuracy_rank"] for row in rows
                                    if row["method"] == METHOD_NAME),
    }
    durable.atomic_json_dump(output_dir / "tuned_comparison_summary.json", report)
    lines = ["# PubMed no-raw-text exploratory tuned comparison", "",
             "Test scores guided parameter search; this is not an unbiased held-out result.", "",
             f"Target mean test Accuracy: {TARGET_MEAN_TEST_ACCURACY:.3f} over ten initializations of the same official masks.",
             f"Best mean test Accuracy: {best['test_accuracy']['mean']:.6f}; target reached: {report['target_reached']}.",
             "", "| Rank | Method | Mean test Accuracy | Test Macro-F1 | Tuned − method Acc |",
             "|---:|---|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['accuracy_rank']} | {row['method']} | "
                     f"{float(row['test_accuracy_mean']):.6f} ± {float(row['test_accuracy_std']):.6f} | "
                      f"{float(row['test_macro_f1_mean']):.6f} ± {float(row['test_macro_f1_std']):.6f} | "
                      f"{float(row['accuracy_delta_tuned_minus_method']):+.6f} |")
    durable.atomic_text_dump(output_dir / "tuned_comparison_summary.md", "\n".join(lines) + "\n")


@contextlib.contextmanager
def exclusive_search_lock(output_dir: Path) -> Iterator[None]:
    """Hold a one-byte OS lock until the search exits, even across exceptions."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "search.lock"
    with path.open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError(f"Another search holds the output lock: {path}") from error
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise RuntimeError(f"Another search holds the output lock: {path}") from error
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def configure_engine() -> None:
    # The durable DBLP tuner is a dataset-agnostic split/trial state machine;
    # these hooks supply the PubMed input contract and fixed absolute target.
    engine.DEFAULT_OUTPUT_DIR = DEFAULT_OUTPUT_DIR
    engine.SEARCH_SPACE_VERSION = SEARCH_SPACE_VERSION
    engine.TIME_LIMIT_HOURS = TIME_LIMIT_HOURS
    engine.NUM_SPLITS = NUM_RUNS
    engine.SEED = SEED
    engine.STUDENT_CV_FOLDS = STUDENT_CV_FOLDS
    engine.METHOD_NAME = METHOD_NAME
    engine.CENTRE = dict(pubmed.FROZEN_TRANSFER_CONFIG)
    engine.preflight = preflight
    engine.identity_for_run = identity_for_run
    engine.write_tuned_comparison = write_tuned_comparison


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", default=str(pubmed.ARTIFACT))
    parser.add_argument("--tasks", default=str(pubmed.TASKS))
    parser.add_argument("--audit", default=str(pubmed.AUDIT))
    parser.add_argument("--llm-results", default=str(pubmed.LLM_RESULTS))
    parser.add_argument("--comparison", default=str(pubmed.COMPARISON))
    parser.add_argument("--all-methods", default=str(DEFAULT_ALL_METHODS))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--resume", action="store_true",
                        help="Accepted for clarity; existing runs always retain their original deadline.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight-only", action="store_true",
                      help="Validate all frozen inputs and the absolute target without starting the search clock.")
    mode.add_argument("--smoke", action="store_true",
                      help="Train one initialization for two epochs, validation only; start no search clock.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    configure_engine()
    if args.preflight_only:
        artifact, _, _, llm_summary, reference = preflight(args, include_reference=True)
        print(json.dumps({"preflight": "passed", "artifact_id": artifact["artifact_id"],
                          "llm_scored": llm_summary["unique_scored_candidates"],
                          "reference": reference, "search_clock_started": False},
                         ensure_ascii=False, indent=2), flush=True)
    elif args.smoke:
        engine.run_smoke(args)
    else:
        with exclusive_search_lock(Path(args.output_dir).resolve()):
            engine.run_search(args)


if __name__ == "__main__":
    main()
