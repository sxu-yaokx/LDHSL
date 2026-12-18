"""Exploratory HyperBERT DBLP-A search: mean TEST Accuracy 0.83 or 72 hours.

This adapter reuses the durable trial/checkpoint engine from the Coauthor-DBLP
search. It uses only the existing 400 cached DashScope judgments, the prepared
DBLP-A text features, and the ten frozen stratified splits. A trial selects each
checkpoint on validation Accuracy (then macro-F1), but ranks completed trials
using their ten-split mean TEST Accuracy. Consequently the tuned test result is
exploratory, not an unbiased held-out estimate.

The first real search invocation writes an immutable manifest containing the
original 72-hour deadline. Resume never restarts the clock. Preflight and smoke
neither create a manifest nor inspect test metrics; smoke trains for two epochs
on split zero with ``evaluate_test=False``. This script never calls an LLM API
or changes the original HGNN or frozen baseline results.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import itertools
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmHG import cora_text_llm_sr_hgnn as core  # noqa: E402
from llmHG import hyperbert_dblpa_llm_sr_hgnn as dblpa  # noqa: E402
from llmHG import tune_coauthor_dblp_test_accuracy as engine  # noqa: E402
from llmHG import tune_pubmed_text_accuracy as durable  # noqa: E402


DEFAULT_OUTPUT_DIR = dblpa.OUT / "tuning_test_acc_83_72h"
DEFAULT_ALL_METHODS = ROOT / "outputs/hyperbert_dblpa_all_baselines/comparison_summary.json"
DEFAULT_QUERY_MANIFEST = dblpa.LLM_RESULTS.with_suffix(".manifest.json")
SEARCH_SPACE_VERSION = "hyperbert_dblpa_exploratory_test_accuracy_83_72h_v1"
TIME_LIMIT_HOURS = 72.0
TARGET_MEAN_TEST_ACCURACY = 0.83
NUM_SPLITS = 10
SEED = 2026
STUDENT_CV_FOLDS = 5
METHOD_NAME = "LLM_ridge_distilled_HGNN_DBLPA_test_tuned_exploratory"

# Trial zero must duplicate hyperbert_dblpa_llm_sr_hgnn.py compare defaults.
# This is checked against the frozen comparison during preflight.
CENTRE: Dict[str, Any] = {
    "hidden_channels": 64,
    "dropout": 0.4,
    "lr": 0.005,
    "weight_decay": 0.0001,
    "epochs": 150,
    "patience": 30,
    "normalization": "symmetric",
    "seed": SEED,
    "num_splits": NUM_SPLITS,
    "ridge_alpha": 0.1,
    "addition_topk": 2,
    "addition_threshold": 0.45,
    "addition_strength": 1.0,
    "addition_probability_power": 1.0,
    "original_threshold": 0.0,
    "original_strength": 0.0,
}


def _ordered_scores(section: Mapping[str, Any], key: str) -> np.ndarray:
    rows = section.get("splits", [])
    if [int(row["split"]) for row in rows] != list(range(NUM_SPLITS)):
        raise ValueError("The frozen comparison must contain ten ordered splits.")
    values = np.asarray([float(row[key]) for row in rows], dtype=float)
    reported = float(section["aggregate"][key]["mean"])
    if abs(float(values.mean()) - reported) > 1e-8:
        raise ValueError(f"Frozen comparison {key} aggregate differs from its splits.")
    return values


def _frozen_reference(
    comparison: Mapping[str, Any], all_methods: Mapping[str, Any],
    artifact: Mapping[str, Any], baseline: Mapping[str, Any],
) -> Dict[str, Any]:
    artifact_id = str(artifact["artifact_id"])
    mask_hash = str(artifact["masks_sha256"])
    if any(str(item.get("artifact_id")) != artifact_id for item in
           (comparison, all_methods, baseline)):
        raise ValueError("Frozen comparison, HGNN, or all-method report has another artifact ID.")
    if any(item.get("dataset") != "hyperbert_dblpa" for item in
           (comparison, all_methods, baseline)):
        raise ValueError("Frozen reports must all be HyperBERT DBLP-A.")
    if comparison.get("masks_sha256") != mask_hash or baseline.get("masks_sha256") != mask_hash:
        raise ValueError("Frozen comparison/HGNN masks differ from prepared DBLP-A masks.")
    if all_methods.get("artifact_masks_sha256") != mask_hash:
        raise ValueError("All-method ranking has different prepared-artifact masks.")
    if int(comparison.get("training_protocol", {}).get("splits", -1)) != NUM_SPLITS:
        raise ValueError("Original proposed comparison is not ten-split.")
    protocol = all_methods.get("comparison_protocol", {})
    if (protocol.get("same_artifact_and_masks") is not True
            or int(protocol.get("split_count", -1)) != NUM_SPLITS
            or protocol.get("selection_metric") != "validation_accuracy_then_macro_f1"):
        raise ValueError("Frozen all-method protocol does not match the DBLP-A experiment.")
    if comparison.get("training_parameters") != {
        key: CENTRE[key] for key in (
            "hidden_channels", "dropout", "lr", "weight_decay", "epochs", "patience",
            "normalization", "seed", "num_splits"
        )
    }:
        raise ValueError("Trial-zero training config differs from the frozen proposed run.")
    structure = comparison.get("structure_policy", {})
    structure_keys = {
        "ridge_alpha": comparison.get("structure_student", {}).get("alpha"),
        "addition_topk": structure.get("topk_per_hyperedge"),
        "addition_threshold": structure.get("probability_threshold"),
        "addition_strength": structure.get("addition_strength"),
        "addition_probability_power": structure.get("addition_probability_power"),
        "original_threshold": structure.get("original_probability_threshold"),
        "original_strength": structure.get("original_downweight_strength"),
    }
    if any(structure_keys[key] != CENTRE[key] for key in structure_keys):
        raise ValueError("Trial-zero structure config differs from the frozen proposed run.")
    if int(structure.get("forced_isolated_node_self_hyperedges", -1)) != len(
            artifact["isolated_node_self_hyperedges"]):
        raise ValueError("Frozen run did not preserve the same isolated-node self edges.")
    original_hgnn = _ordered_scores(comparison["baseline"], "test_accuracy")
    saved_hgnn = _ordered_scores(baseline, "test_accuracy")
    if not np.allclose(original_hgnn, saved_hgnn, atol=1e-8, rtol=0):
        raise ValueError("Frozen proposed comparison and original HGNN disagree by split.")
    previous = _ordered_scores(comparison["proposed"], "test_accuracy")
    rows = all_methods.get("ranking", [])
    if len(rows) != 25 or all_methods.get("failed_or_not_run"):
        raise ValueError("Expected a complete frozen 25-method DBLP-A ranking.")
    hgnn_row = next((row for row in rows if row.get("method") == "HGNN"), None)
    proposed_row = next((row for row in rows if row.get("source") == "proposed_method"), None)
    if hgnn_row is None or proposed_row is None:
        raise ValueError("Frozen ranking lacks original HGNN or proposed method.")
    if (abs(float(hgnn_row["test_accuracy_mean"]) - float(original_hgnn.mean())) > 1e-8
            or abs(float(proposed_row["test_accuracy_mean"]) - float(previous.mean())) > 1e-8):
        raise ValueError("Frozen ranking does not agree with paired proposed comparison.")
    return {
        "choice": "absolute_target",
        "method": str(comparison["proposed"]["method"]),
        "previous_proposed_mean_test_accuracy": float(previous.mean()),
        "hgnn_mean_test_accuracy": float(original_hgnn.mean()),
        "target_mean_test_accuracy": TARGET_MEAN_TEST_ACCURACY,
        "target_definition": "absolute_ten_frozen_split_mean_test_accuracy",
        "splits": NUM_SPLITS,
        "masks_sha256": mask_hash,
    }


def preflight(
    args: argparse.Namespace, *, include_reference: bool,
) -> Tuple[Dict[str, Any], torch.Tensor, torch.Tensor, Dict[str, Any], Optional[Dict[str, Any]]]:
    artifact_path = Path(args.artifact).resolve()
    tasks_path = Path(args.tasks).resolve()
    result_path = Path(args.llm_results).resolve()
    manifest_path = Path(args.query_manifest).resolve()
    artifact = core.load_training_artifact(artifact_path)
    if artifact.get("dataset") != "hyperbert_dblpa":
        raise ValueError("Expected HyperBERT DBLP-A prepared artifact.")
    if int(artifact.get("candidate_topk", -1)) != 3:
        raise ValueError("The frozen DBLP-A artifact must have top-three retrieved candidates.")
    if core.selected_split_count(artifact, NUM_SPLITS) != NUM_SPLITS:
        raise ValueError("Expected ten fixed stratified DBLP-A splits.")
    masks = [artifact[key].bool() for key in ("train_masks", "val_masks", "test_masks")]
    if any(mask.shape != (NUM_SPLITS, int(artifact["num_nodes"])) for mask in masks):
        raise ValueError("Prepared DBLP-A masks have unexpected shapes.")
    if bool(((masks[0] & masks[1]) | (masks[0] & masks[2]) | (masks[1] & masks[2])).any()):
        raise ValueError("Prepared DBLP-A split masks overlap.")
    if not bool((masks[0] | masks[1] | masks[2]).all()):
        raise ValueError("Prepared DBLP-A split masks fail to cover all nodes.")
    if dblpa.masks_sha256(*masks) != str(artifact["masks_sha256"]):
        raise ValueError("Prepared DBLP-A split-mask hash is inconsistent.")
    if (int(artifact["source_nonempty_hyperedges"])
            + len(artifact["isolated_node_self_hyperedges"])
            != int(artifact["num_hyperedges"])):
        raise ValueError("Prepared DBLP-A singleton-edge accounting is inconsistent.")
    if len(artifact["sampled_candidate_indices"]) != 400:
        raise ValueError("Expected the frozen 400 LLM task candidates.")
    if artifact.get("relation_feature_names") != core.RELATION_FEATURE_NAMES:
        raise ValueError("Prepared relation feature definitions differ from the ridge student.")
    if engine.file_sha256(Path(artifact["source_path"])) != artifact["source_sha256"]:
        raise ValueError("Official DBLP-A source file changed since artifact preparation.")
    tasks = core.read_jsonl(tasks_path)
    if (len(tasks) != 400
            or [int(row["sample_id"]) for row in tasks] != list(range(400))
            or [int(row["candidate_index"]) for row in tasks]
            != artifact["sampled_candidate_indices"].tolist()
            or any(str(row.get("artifact_id")) != str(artifact["artifact_id"]) for row in tasks)):
        raise ValueError("LLM tasks differ from the frozen prepared DBLP-A artifact.")
    query_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prompt_hash = hashlib.sha256(dblpa.LLM_INSTRUCTIONS.encode("utf-8")).hexdigest()
    if query_manifest != {
        "tasks_sha256": engine.file_sha256(tasks_path), "prompt_sha256": prompt_hash
    }:
        raise ValueError("Query manifest does not match frozen DBLP-A tasks and prompt.")
    results = core.read_jsonl(result_path)
    task_by_candidate = {int(row["candidate_index"]): row for row in tasks}
    if (len(results) != 400
            or {int(row["candidate_index"]) for row in results}
            != set(artifact["sampled_candidate_indices"].tolist())
            or any(str(row.get("artifact_id")) != str(artifact["artifact_id"])
                   or row.get("provider") != "dashscope" for row in results)):
        raise ValueError("Expected exactly one cached DashScope score for each of 400 tasks.")
    for row in results:
        task = task_by_candidate[int(row["candidate_index"])]
        if any(int(row[key]) != int(task[key]) for key in
               ("sample_id", "node_id", "hyperedge_id")):
            raise ValueError("A cached DashScope result does not match its frozen LLM task.")
    llm_indices, llm_targets, llm_summary = core.load_llm_targets(result_path, artifact)
    if llm_summary.get("unique_scored_candidates") != 400 or llm_summary.get("coverage") != 1.0:
        raise ValueError("Frozen DBLP-A LLM score coverage is incomplete.")
    reference: Optional[Dict[str, Any]] = None
    if include_reference:
        comparison = json.loads(Path(args.comparison).read_text(encoding="utf-8"))
        all_methods = json.loads(Path(args.all_methods).read_text(encoding="utf-8"))
        baseline = json.loads(Path(args.hgnn_baseline).read_text(encoding="utf-8"))
        reference = _frozen_reference(comparison, all_methods, artifact, baseline)
        method_dir = Path(args.all_methods).resolve().parent / "methods"
        files = sorted(method_dir.glob("*.json"))
        if len(files) != 23:
            raise ValueError("Expected 23 frozen per-method baseline result files.")
        names = set()
        for path in files:
            row = json.loads(path.read_text(encoding="utf-8"))
            if row.get("status") != "success" or row.get("artifact_id") != artifact["artifact_id"]:
                raise ValueError(f"Frozen baseline is incomplete or from another artifact: {path}.")
            if [int(part["split"]) for part in row.get("splits", [])] != list(range(NUM_SPLITS)):
                raise ValueError(f"Frozen baseline lacks ten ordered splits: {path}.")
            name = str(row.get("display_name", row.get("method")))
            if name in names:
                raise ValueError(f"Duplicate frozen baseline display name: {name}.")
            names.add(name)
    return artifact, llm_indices, llm_targets, llm_summary, reference


def identity_for_run(
    args: argparse.Namespace, artifact: Mapping[str, Any],
    reference: Mapping[str, Any], device: torch.device,
) -> Dict[str, Any]:
    paths = {
        "source": Path(artifact["source_path"]),
        "artifact": Path(args.artifact),
        "tasks": Path(args.tasks),
        "query_manifest": Path(args.query_manifest),
        "llm_results": Path(args.llm_results),
        "hgnn_baseline": Path(args.hgnn_baseline),
        "comparison": Path(args.comparison),
        "all_methods": Path(args.all_methods),
        "tuner_adapter_code": Path(__file__),
        "tuner_engine_code": Path(engine.__file__),
        "training_protocol_code": Path(engine.protocol.__file__),
        "hyperbert_adapter_code": Path(dblpa.__file__),
        "method_core_code": Path(core.__file__),
    }
    inputs = {
        name: {"path": str(path.resolve()), "sha256": engine.file_sha256(path.resolve())}
        for name, path in paths.items()
    }
    method_dir = Path(args.all_methods).resolve().parent / "methods"
    method_files = sorted(method_dir.glob("*.json"))
    if len(method_files) != 23:
        raise ValueError("Expected 23 frozen per-method baseline result files.")
    inputs["per_method_baselines"] = {
        path.name: engine.file_sha256(path) for path in method_files
    }
    return {
        "search_space_version": SEARCH_SPACE_VERSION,
        "artifact_id": str(artifact["artifact_id"]),
        "dataset": "hyperbert_dblpa",
        "masks_sha256": str(artifact["masks_sha256"]),
        "inputs": inputs,
        "reference": dict(reference),
        "centre": dict(CENTRE),
        "num_splits": NUM_SPLITS,
        "seed": SEED,
        "student_cv_folds": STUDENT_CV_FOLDS,
        "device": str(device),
        "time_limit_hours": TIME_LIMIT_HOURS,
        "selection": "mean_test_accuracy_then_test_macro_f1_then_validation_accuracy",
        "checkpoint_selection": "validation_accuracy_then_macro_f1_per_split",
        "test_driven_exploratory": True,
        "unbiased_held_out_estimate": False,
        "calls_llm_api": False,
    }


def prediction_and_structure(
    artifact: Mapping[str, Any], llm_indices: torch.Tensor,
    llm_targets: torch.Tensor, config: Mapping[str, Any],
    prediction_cache: Dict[float, Tuple[torch.Tensor, Dict[str, Any]]],
) -> Tuple[torch.Tensor, Dict[str, Any], Dict[str, Any]]:
    alpha = float(config["ridge_alpha"])
    if alpha not in prediction_cache:
        prediction, student, _ = core.fit_structure_student(
            artifact["relation_features"], llm_indices, llm_targets,
            alpha=alpha, cv_folds=STUDENT_CV_FOLDS, seed=SEED,
        )
        prediction_cache[alpha] = (prediction, student)
    prediction, student = prediction_cache[alpha]
    weights, summary = core.build_conservative_incidence_weights(
        artifact["candidate_v"], artifact["candidate_e"],
        artifact["candidate_original"], prediction,
        int(artifact["num_hyperedges"]),
        topk=int(config["addition_topk"]),
        threshold=float(config["addition_threshold"]),
        strength=float(config["addition_strength"]),
        original_threshold=float(config["original_threshold"]),
        original_strength=float(config["original_strength"]),
        addition_probability_power=float(config["addition_probability_power"]),
    )
    synthetic = artifact["candidate_e"] >= int(artifact["source_nonempty_hyperedges"])
    if not bool((artifact["candidate_original"][synthetic] == 1).all()):
        raise ValueError("A synthetic singleton edge has a non-original candidate incidence.")
    weights[synthetic] = 1.0
    original = artifact["candidate_original"] > 0.5
    summary["forced_isolated_node_self_hyperedges"] = int(synthetic.sum())
    summary["downweighted_original"] = int((original & (weights < 1.0 - 1e-7)).sum())
    summary["original_weight_mean"] = float(weights[original].mean())
    summary["original_weight_min"] = float(weights[original].min())
    if summary["selected_additions"] == 0 and summary["downweighted_original"] == 0:
        raise RuntimeError("Candidate makes no actual LLM-guided structure change.")
    return weights, summary, student


def priority_stream() -> Iterator[Dict[str, Any]]:
    """Test-independent prefix: original method, then structure, then HGNN."""
    yield engine.normalized_config({})
    for name, values in (
        ("ridge_alpha", (0.01, 0.03, 0.3, 1.0, 3.0, 10.0)),
        ("addition_threshold", (0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.55, 0.6, 0.7, 0.8)),
        ("addition_strength", (0.1, 0.25, 0.5, 0.75)),
        ("addition_topk", (1, 3)),
        ("addition_probability_power", (0.0, 0.5, 2.0, 3.0)),
    ):
        for value in values:
            yield engine.with_overrides(**{name: value})
    for threshold, strength, topk in itertools.product(
        (0.3, 0.45, 0.6), (0.25, 0.5, 1.0), (1, 2, 3)
    ):
        yield engine.with_overrides(
            addition_threshold=threshold, addition_strength=strength, addition_topk=topk
        )
    for threshold, strength in itertools.product((0.25, 0.45, 0.65), (0.1, 0.3, 0.6)):
        yield engine.with_overrides(original_threshold=threshold, original_strength=strength)
    for name, values in (
        ("hidden_channels", (32, 96, 128, 192, 256)),
        ("dropout", (0.2, 0.3, 0.5, 0.6, 0.7)),
        ("lr", (0.002, 0.008, 0.01, 0.015, 0.02)),
        ("weight_decay", (0.0, 1e-5, 5e-4, 1e-3)),
        ("epochs", (100, 200, 300, 400)),
        ("patience", (20, 50, 80)),
        ("normalization", ("benchmark",)),
    ):
        for value in values:
            yield engine.with_overrides(**{name: value})
    for hidden, dropout, lr, threshold, strength in itertools.product(
        (64, 128, 256), (0.3, 0.5, 0.7), (0.005, 0.01),
        (0.3, 0.45, 0.6), (0.25, 0.5, 1.0),
    ):
        yield engine.with_overrides(
            hidden_channels=hidden, dropout=dropout, lr=lr,
            addition_threshold=threshold, addition_strength=strength,
        )


def _method_rows(
    name: str, comparison: Mapping[str, Any], method_dir: Path,
    cache: Mapping[str, Mapping[str, Any]],
) -> Sequence[Mapping[str, Any]]:
    if name == "HGNN":
        return comparison["baseline"]["splits"]
    if name not in cache:
        raise FileNotFoundError(f"No frozen per-method result for {name} in {method_dir}.")
    item = cache[name]
    if item.get("status") != "success":
        raise ValueError(f"Frozen baseline method {name} is not successful.")
    return item["splits"]


def write_tuned_comparison(
    output_dir: Path, best: Mapping[str, Any], reference: Mapping[str, Any],
    comparison_path: Path, all_methods_path: Path,
) -> None:
    """Write a separate 25-row exploratory ranking; never edit frozen reports."""
    manifest = json.loads((output_dir / "search_manifest.json").read_text(encoding="utf-8"))
    input_hashes = manifest["identity"]["inputs"]
    for name, source in input_hashes.items():
        if name == "per_method_baselines":
            continue
        if engine.file_sha256(Path(source["path"])) != source["sha256"]:
            raise ValueError(f"Frozen {name} changed during the exploratory search.")
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    formal = json.loads(all_methods_path.read_text(encoding="utf-8"))
    if comparison.get("artifact_id") != formal.get("artifact_id"):
        raise ValueError("Frozen DBLP-A reports differ in artifact identity.")
    baseline_rows = [row for row in formal["ranking"] if row.get("source") != "proposed_method"]
    if len(baseline_rows) != 24:
        raise ValueError("Expected 24 frozen baselines and one old proposed method.")
    method_dir = all_methods_path.parent / "methods"
    method_cache: Dict[str, Mapping[str, Any]] = {}
    for path in sorted(method_dir.glob("*.json")):
        expected = input_hashes["per_method_baselines"].get(path.name)
        if expected is None or engine.file_sha256(path) != expected:
            raise ValueError(f"Frozen per-method baseline changed: {path}.")
        item = json.loads(path.read_text(encoding="utf-8"))
        name = str(item.get("display_name", item.get("method")))
        if name in method_cache:
            raise ValueError(f"Duplicate frozen method name: {name}.")
        method_cache[name] = item
    if len(method_cache) != 23:
        raise ValueError("Expected exactly 23 frozen non-HGNN method results.")
    tuned_splits = best["splits"]
    if [int(item["split"]) for item in tuned_splits] != list(range(NUM_SPLITS)):
        raise ValueError("Tuned best trial lacks the ten ordered test splits.")
    tuned_acc = np.asarray([float(item["test_accuracy"]) for item in tuned_splits])
    tuned_f1 = np.asarray([float(item["test_macro_f1"]) for item in tuned_splits])
    rows: List[Dict[str, Any]] = []
    for baseline in baseline_rows:
        name = str(baseline["method"])
        split_rows = _method_rows(name, comparison, method_dir, method_cache)
        if [int(item["split"]) for item in split_rows] != list(range(NUM_SPLITS)):
            raise ValueError(f"Frozen baseline {name} lacks ten ordered splits.")
        acc = np.asarray([float(item["test_accuracy"]) for item in split_rows])
        f1 = np.asarray([float(item["test_macro_f1"]) for item in split_rows])
        if abs(float(acc.mean()) - float(baseline["test_accuracy_mean"])) > 1e-8:
            raise ValueError(f"Frozen baseline {name} disagrees with formal ranking.")
        delta = tuned_acc - acc
        p_value = (
            float(stats.ttest_1samp(delta, popmean=0.0).pvalue)
            if len(delta) >= 2 and not np.allclose(delta, delta[0])
            else (1.0 if np.allclose(delta, 0) else 0.0)
        )
        rows.append({
            "method": name, "source": str(baseline["source"]),
            "test_accuracy_mean": float(acc.mean()), "test_accuracy_std": float(acc.std(ddof=0)),
            "test_macro_f1_mean": float(f1.mean()), "test_macro_f1_std": float(f1.std(ddof=0)),
            "accuracy_delta_tuned_minus_method": float(delta.mean()),
            "macro_f1_delta_tuned_minus_method": float((tuned_f1 - f1).mean()),
            "accuracy_wins": int((delta > 0).sum()),
            "accuracy_ties": int((delta == 0).sum()),
            "accuracy_losses": int((delta < 0).sum()),
            "accuracy_paired_t_p": p_value,
        })
    rows.append({
        "method": METHOD_NAME, "source": "test_driven_exploratory_search",
        "test_accuracy_mean": float(best["test_accuracy"]["mean"]),
        "test_accuracy_std": float(best["test_accuracy"]["std"]),
        "test_macro_f1_mean": float(best["test_macro_f1"]["mean"]),
        "test_macro_f1_std": float(best["test_macro_f1"]["std"]),
        "accuracy_delta_tuned_minus_method": 0.0,
        "macro_f1_delta_tuned_minus_method": 0.0,
        "accuracy_wins": 0, "accuracy_ties": NUM_SPLITS,
        "accuracy_losses": 0, "accuracy_paired_t_p": 1.0,
    })
    rows.sort(key=lambda row: (-float(row["test_accuracy_mean"]), str(row["method"])))
    for rank, row in enumerate(rows, 1):
        row["accuracy_rank"] = rank
    report = {
        "dataset": "hyperbert_dblpa", "artifact_id": formal["artifact_id"],
        "masks_sha256": reference["masks_sha256"],
        "ranking_metric": "mean_test_accuracy",
        "protocol": "test_driven_exploratory_parameter_search",
        "unbiased_held_out_estimate": False,
        "warning": "DBLP-A test splits were repeatedly evaluated to select hyperparameters; do not present this as an unbiased held-out result.",
        "reference": dict(reference),
        "target_reached": float(best["test_accuracy"]["mean"]) >= TARGET_MEAN_TEST_ACCURACY,
        "best_trial": int(best["trial"]), "best_config": dict(best["config"]),
        "original_proposed_mean_test_accuracy": reference["previous_proposed_mean_test_accuracy"],
        "source_formal_comparison": str(all_methods_path.resolve()),
        "frozen_baseline_count": 24, "ranking": rows,
        "tuned_accuracy_rank": next(row["accuracy_rank"] for row in rows
                                    if row["method"] == METHOD_NAME),
    }
    durable.atomic_json_dump(output_dir / "tuned_comparison_summary.json", report)
    lines = [
        "# HyperBERT DBLP-A exploratory tuned comparison", "",
        "Test scores guided hyperparameter search. This is not an unbiased held-out evaluation.",
        "",
        f"Ten fixed splits; target mean test Accuracy: {TARGET_MEAN_TEST_ACCURACY:.3f}.",
        f"Original proposed mean test Accuracy: {reference['previous_proposed_mean_test_accuracy']:.6f}.",
        f"Best tuned mean test Accuracy: {best['test_accuracy']['mean']:.6f}; target reached: {report['target_reached']}.",
        "", "| Rank | Method | Test Accuracy | Test Macro-F1 | Tuned − method Acc | W/T/L | paired p |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['accuracy_rank']} | {row['method']} | "
            f"{row['test_accuracy_mean']:.6f} ± {row['test_accuracy_std']:.6f} | "
            f"{row['test_macro_f1_mean']:.6f} ± {row['test_macro_f1_std']:.6f} | "
            f"{row['accuracy_delta_tuned_minus_method']:+.6f} | "
            f"{row['accuracy_wins']}/{row['accuracy_ties']}/{row['accuracy_losses']} | "
            f"{row['accuracy_paired_t_p']:.4g} |"
        )
    durable.atomic_text_dump(output_dir / "tuned_comparison_summary.md", "\n".join(lines) + "\n")


@contextlib.contextmanager
def exclusive_search_lock(output_dir: Path) -> Iterator[None]:
    """Prevent concurrent writers, including after a coordinator restart."""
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
    engine.DEFAULT_OUTPUT_DIR = DEFAULT_OUTPUT_DIR
    engine.SEARCH_SPACE_VERSION = SEARCH_SPACE_VERSION
    engine.TIME_LIMIT_HOURS = TIME_LIMIT_HOURS
    engine.NUM_SPLITS = NUM_SPLITS
    engine.SEED = SEED
    engine.STUDENT_CV_FOLDS = STUDENT_CV_FOLDS
    engine.METHOD_NAME = METHOD_NAME
    engine.CENTRE = dict(CENTRE)
    engine.preflight = preflight
    engine.identity_for_run = identity_for_run
    engine.prediction_and_structure = prediction_and_structure
    engine.priority_stream = priority_stream
    engine.write_tuned_comparison = write_tuned_comparison


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", default=str(dblpa.ARTIFACT))
    parser.add_argument("--tasks", default=str(dblpa.TASKS))
    parser.add_argument("--query-manifest", default=str(DEFAULT_QUERY_MANIFEST))
    parser.add_argument("--llm-results", default=str(dblpa.LLM_RESULTS))
    parser.add_argument("--hgnn-baseline", default=str(dblpa.BASELINE))
    parser.add_argument("--comparison", default=str(dblpa.COMPARISON))
    parser.add_argument("--all-methods", default=str(DEFAULT_ALL_METHODS))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true",
                        help="Accepted for clarity; an existing manifest always retains its original deadline.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight-only", action="store_true",
                      help="Validate frozen inputs without creating a search manifest or starting the clock.")
    mode.add_argument("--smoke", action="store_true",
                      help="Train only split zero for two epochs, validation only; no test or search clock.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    configure_engine()
    if args.preflight_only:
        artifact, _, _, llm_summary, reference = preflight(args, include_reference=True)
        print(json.dumps({
            "preflight": "passed", "artifact_id": artifact["artifact_id"],
            "masks_sha256": artifact["masks_sha256"],
            "llm_scored": llm_summary["unique_scored_candidates"],
            "reference": reference,
            "trial_zero_config": engine.normalized_config({}),
            "search_clock_started": False, "test_metrics_read_for_training": False,
        }, ensure_ascii=False, indent=2), flush=True)
    elif args.smoke:
        engine.run_smoke(args)
    else:
        with exclusive_search_lock(Path(args.output_dir).resolve()):
            engine.run_search(args)


if __name__ == "__main__":
    main()
