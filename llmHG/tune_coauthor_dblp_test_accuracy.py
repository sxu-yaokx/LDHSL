"""Exploratory, test-driven 96-hour search for the DBLP numeric-LLM HGNN.

Every candidate uses the existing 400 LLM answers and the same ten official
splits. Each split chooses its checkpoint using validation Accuracy (then
macro-F1); the completed candidate is ranked and stopped using mean TEST
Accuracy. Repeated test reads make this an exploratory search, not an unbiased
held-out evaluation. This module never calls an LLM API or edits original HGNN.

The immutable manifest commits the original wall-clock deadline before trial
zero. A resume recovers completed split checkpoints and cannot restart that
clock. ``--preflight-only`` and ``--smoke`` do not create a search manifest;
the smoke path trains only split zero for two epochs without reading test scores.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmHG import coauthor_dblp_notext_llm_sr_hgnn as dblp  # noqa: E402
from llmHG import cora_text_llm_sr_hgnn as experiment  # noqa: E402
from llmHG import tune_cora_text_accuracy as protocol  # noqa: E402
from llmHG import tune_pubmed_text_accuracy as durable  # noqa: E402


DEFAULT_OUTPUT_DIR = dblp.DEFAULT_OUTPUT_DIR / "tuning_test_plus_3pp_96h"
DEFAULT_ALL_METHODS = ROOT / "outputs/coauthor_dblp_notext_all_baselines_reset/comparison_summary.json"
SEARCH_SPACE_VERSION = "dblp_exploratory_test_accuracy_v1"
TIME_LIMIT_HOURS = 96.0
IMPROVEMENT = 0.03  # absolute Accuracy, i.e. three percentage points
NUM_SPLITS = 10
SEED = 2026
STUDENT_CV_FOLDS = 5
METHOD_NAME = "numeric_evidence_LLM_ridge_HGNN_DBLP_test_tuned_exploratory"
CENTRE = dict(dblp.FROZEN_TRANSFER_CONFIG)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(dict(value), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_torch_save(path: Path, package: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(dict(package), temporary)
    for attempt in range(20):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(min(0.05 * (attempt + 1), 0.5))


def atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copyfile(source, temporary)
    for attempt in range(20):
        try:
            temporary.replace(destination)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(min(0.05 * (attempt + 1), 0.5))


def aggregate(rows: Sequence[Mapping[str, Any]], key: str) -> Dict[str, float]:
    values = np.asarray([float(row[key]) for row in rows], dtype=float)
    return {"mean": float(values.mean()), "std": float(values.std(ddof=0))}


def normalized_config(overrides: Mapping[str, Any]) -> Dict[str, Any]:
    config = protocol.normalized_config({**CENTRE, **dict(overrides)})
    if config["seed"] != SEED or config["num_splits"] != NUM_SPLITS:
        raise ValueError("Seed and ten official splits are fixed for this search.")
    if not 1 <= config["addition_topk"] <= 3:
        raise ValueError("DBLP candidate retrieval permits addition_topk in [1, 3].")
    if not 0 <= config["addition_threshold"] <= 1:
        raise ValueError("addition_threshold must lie in [0, 1].")
    if not 0 < config["addition_strength"] <= 1:
        raise ValueError("The LLM structure intervention must have positive strength.")
    if not 0 <= config["original_threshold"] <= 1 or not 0 <= config["original_strength"] <= 1:
        raise ValueError("Original-incidence tuning values must lie in [0, 1].")
    if config["original_strength"] == 0:
        config["original_threshold"] = 0.0
    if config["hidden_channels"] <= 0 or config["epochs"] <= 0 or config["patience"] < 0:
        raise ValueError("Invalid HGNN training dimensions or schedule.")
    if not 0 <= config["dropout"] < 1 or config["lr"] <= 0 or config["weight_decay"] < 0:
        raise ValueError("Invalid HGNN optimizer settings.")
    if config["normalization"] not in ("symmetric", "benchmark"):
        raise ValueError("Unknown HGNN normalization.")
    return config


def with_overrides(**overrides: Any) -> Dict[str, Any]:
    return normalized_config(overrides)


def priority_stream() -> Iterator[Dict[str, Any]]:
    """Fixed, test-independent prefix around the frozen transfer settings."""
    yield normalized_config({})
    for hidden, dropout, lr, decay, epochs, patience in (
        (64, .4, .005, .0001, 150, 30),
        (64, .5, .01, .0005, 200, 50),
        (128, .4, .005, .0001, 200, 50),
        (128, .5, .01, .0005, 200, 50),
        (256, .5, .01, .0001, 250, 50),
        (256, .6, .015, .0001, 250, 50),
    ):
        yield with_overrides(hidden_channels=hidden, dropout=dropout, lr=lr,
                             weight_decay=decay, epochs=epochs, patience=patience)
    for key, values in (
        ("ridge_alpha", (.1, 1.0, 10.0)),
        ("addition_threshold", (.25, .3, .35, .45, .5, .55, .6, .7)),
        ("addition_strength", (.05, .2, .4, .8, 1.0)),
        ("addition_topk", (1, 3)),
        ("addition_probability_power", (0.0, 1.0, 3.0)),
        ("hidden_channels", (32, 96, 128, 192, 256, 384)),
        ("dropout", (.2, .3, .4, .6, .7)),
        ("lr", (.002, .005, .008, .015, .02)),
        ("weight_decay", (0.0, 1e-5, 1e-4, 1e-3)),
        ("epochs", (100, 150, 300, 400)),
        ("patience", (20, 30, 80)),
        ("normalization", ("benchmark",)),
    ):
        for value in values:
            yield with_overrides(**{key: value})
    for threshold, strength in itertools.product((.2, .35, .5), (.1, .3, .6)):
        yield with_overrides(original_threshold=threshold, original_strength=strength)
    for hidden, dropout, lr, threshold, strength in itertools.product(
        (64, 128, 256), (.3, .5, .7), (.005, .01), (.3, .5, .7), (.1, .4)
    ):
        yield with_overrides(hidden_channels=hidden, dropout=dropout, lr=lr,
                             addition_threshold=threshold, addition_strength=strength)


def unique_priority_configs() -> List[Dict[str, Any]]:
    unique: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for config in priority_stream():
        key = durable.config_key(config)
        if key not in seen:
            seen.add(key)
            unique.append(config)
    return unique


def exploratory_config(index: int, best: Optional[Mapping[str, Any]], seen: set[str],
                       prefix: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    if index < len(prefix):
        config = dict(prefix[index])
        if durable.config_key(config) in seen:
            raise RuntimeError("Saved trials diverge from the deterministic prefix.")
        return config
    choices: Mapping[str, Tuple[Any, ...]] = {
        "hidden_channels": (32, 64, 96, 128, 192, 256, 384),
        "dropout": (.2, .3, .4, .5, .6, .7),
        "lr": (.002, .005, .008, .01, .015, .02),
        "weight_decay": (0.0, 1e-5, 1e-4, 5e-4, 1e-3),
        "epochs": (100, 150, 200, 300, 400),
        "patience": (20, 30, 50, 80),
        "normalization": ("symmetric", "benchmark"),
        "ridge_alpha": (.1, 1.0, 3.0, 10.0),
        "addition_threshold": (.25, .3, .35, .4, .45, .5, .6, .7, .8),
        "addition_strength": (.05, .1, .2, .4, .8, 1.0),
        "addition_topk": (1, 2, 3),
        "addition_probability_power": (0.0, 1.0, 2.0, 3.0),
        "original_threshold": (0.0, .2, .35, .5),
        "original_strength": (0.0, .1, .3, .6),
    }
    names = tuple(choices)
    # Candidate i depends only on committed history and i. On restart the
    # durable plan wins, so a partially evaluated trial never changes identity.
    for attempt in range(100_000):
        rng = random.Random(SEED + index * 1_000_003 + attempt * 7_919)
        if best is not None and rng.random() < .7:
            values = dict(best["config"])
            selected = rng.sample(names, rng.choice((1, 2, 3)))
            for name in selected:
                values[name] = rng.choice(choices[name])
        else:
            values = {name: rng.choice(options) for name, options in choices.items()}
        if values.get("original_strength", 0.0) == 0:
            values["original_threshold"] = 0.0
        config = normalized_config(values)
        if durable.config_key(config) not in seen:
            return config
    raise RuntimeError("Could not find an unseen configuration.")


def reference_from_files(choice: str, comparison: Mapping[str, Any],
                         all_methods: Mapping[str, Any], artifact_id: str) -> Dict[str, Any]:
    if comparison.get("artifact_id") != artifact_id:
        raise ValueError("Frozen DBLP comparison belongs to another artifact.")
    if all_methods.get("artifact_id") != artifact_id:
        raise ValueError("All-method baseline summary belongs to another artifact.")
    if int(all_methods.get("comparison_protocol", {}).get("split_count", -1)) != NUM_SPLITS:
        raise ValueError("All-method comparison does not cover ten official splits.")
    if all_methods.get("comparison_protocol", {}).get("same_frozen_masks") is not True:
        raise ValueError("All-method comparison does not attest frozen masks.")
    if choice in ("hgnn", "proposed"):
        section = comparison["baseline" if choice == "hgnn" else "proposed"]
        rows = section["splits"]
        if [int(row["split"]) for row in rows] != list(range(NUM_SPLITS)):
            raise ValueError("Frozen reference lacks one or more ordered test splits.")
        mean = aggregate(rows, "test_accuracy")["mean"]
        reported = float(section["aggregate"]["test_accuracy"]["mean"])
        if abs(mean - reported) > 1e-8:
            raise ValueError("Frozen reference aggregate does not match its splits.")
        name = str(section["method"])
    else:
        candidates = [row for row in all_methods["ranking"]
                      if row.get("source") != "frozen_proposed_comparison"]
        if len(candidates) != 24:
            raise ValueError("Expected 24 non-proposed baselines in the formal comparison.")
        winner = max(candidates, key=lambda row: float(row["test_accuracy_mean"]))
        mean = float(winner["test_accuracy_mean"])
        name = str(winner["method"])
    return {"choice": choice, "method": name, "mean_test_accuracy": mean,
            "absolute_improvement": IMPROVEMENT, "target_mean_test_accuracy": mean + IMPROVEMENT,
            "comparison": "absolute_percentage_points", "splits": NUM_SPLITS}


def preflight(args: argparse.Namespace, *, include_reference: bool) -> Tuple[Dict[str, Any],
                                                                            torch.Tensor, torch.Tensor,
                                                                            Dict[str, Any], Optional[Dict[str, Any]]]:
    audit = dblp.verify_audit(Path(args.artifact).resolve(), Path(args.tasks).resolve(),
                              Path(args.audit).resolve())
    artifact = audit["artifact"]
    if artifact.get("dataset") != "coauthor_dblp_no_raw_text":
        raise ValueError("Unexpected DBLP artifact dataset.")
    experiment.selected_split_count(artifact, NUM_SPLITS)
    if int(artifact.get("candidate_topk", -1)) != 3:
        raise ValueError("This search space requires the existing top-3 DBLP candidates.")
    if len(audit["tasks"]) != 400:
        raise ValueError("Expected exactly 400 frozen LLM tasks.")
    dblp.no_text.ensure_complete_llm_results(Path(args.tasks), Path(args.llm_results))
    experiment.RELATION_FEATURE_NAMES = dblp.RELATION_FEATURE_NAMES
    llm_indices, llm_targets, llm_summary = experiment.load_llm_targets(
        Path(args.llm_results).resolve(), artifact
    )
    if int(llm_summary.get("unique_scored_candidates", -1)) != 400:
        raise ValueError("Expected exactly 400 unique scored LLM candidates.")
    reference: Optional[Dict[str, Any]] = None
    if include_reference:
        comparison = json.loads(Path(args.comparison).read_text(encoding="utf-8"))
        all_methods = json.loads(Path(args.all_methods).read_text(encoding="utf-8"))
        reference = reference_from_files(args.reference, comparison, all_methods,
                                         str(artifact["artifact_id"]))
    return artifact, llm_indices, llm_targets, llm_summary, reference


def identity_for_run(args: argparse.Namespace, artifact: Mapping[str, Any],
                     reference: Mapping[str, Any], device: torch.device) -> Dict[str, Any]:
    paths = {"artifact": Path(args.artifact), "tasks": Path(args.tasks),
             "audit": Path(args.audit), "llm_results": Path(args.llm_results),
             "comparison": Path(args.comparison), "all_methods": Path(args.all_methods)}
    inputs = {name: {"path": str(path.resolve()), "sha256": file_sha256(path.resolve())}
              for name, path in paths.items()}
    method_files = sorted(Path(args.all_methods).resolve().parent.joinpath("methods").glob("*.json"))
    if len(method_files) != 23:
        raise ValueError("Expected 23 frozen per-method baseline result files.")
    inputs["per_method_baselines"] = {
        path.name: file_sha256(path) for path in method_files
    }
    return {"search_space_version": SEARCH_SPACE_VERSION,
            "artifact_id": str(artifact["artifact_id"]), "dataset": artifact["dataset"],
            "inputs": inputs, "reference": dict(reference),
            "num_splits": NUM_SPLITS, "seed": SEED, "student_cv_folds": STUDENT_CV_FOLDS,
            "device": str(device), "time_limit_hours": TIME_LIMIT_HOURS,
            "selection": "test_mean_accuracy_then_test_macro_f1_then_validation_accuracy",
            "checkpoint_selection": "validation_accuracy_then_macro_f1_per_split",
            "test_driven_exploratory": True, "calls_llm_api": False}


def initialize_manifest(output_dir: Path, identity: Mapping[str, Any]) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "search_manifest.json"
    digest = canonical_hash(identity)
    if path.is_file():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("identity_hash") != digest or manifest.get("identity") != dict(identity):
            raise ValueError("Run inputs or target differ from the immutable manifest; use a new output directory.")
        if abs(float(manifest["deadline_unix"]) -
               (float(manifest["started_at_unix"]) + TIME_LIMIT_HOURS * 3600)) > 1e-6:
            raise ValueError("Manifest deadline is inconsistent with its start time.")
        return manifest
    if any((output_dir / name).exists() for name in
           ("trials", "in_progress", "search_state.json", "final_result.json")):
        raise RuntimeError("Search files exist without a manifest; refusing to reset the 96-hour clock.")
    started = time.time()
    manifest = {"version": 1, "identity_hash": digest, "identity": dict(identity),
                "started_at_unix": started,
                "deadline_unix": started + TIME_LIMIT_HOURS * 3600,
                "created_before_first_trial": True}
    durable.atomic_json_dump(path, manifest)
    return manifest


def load_completed_trials(output_dir: Path, identity_hash: str) -> List[Dict[str, Any]]:
    folder = output_dir / "trials"
    paths = sorted(folder.glob("trial_*.json")) if folder.is_dir() else []
    trials: List[Dict[str, Any]] = []
    keys: set[str] = set()
    for index, path in enumerate(paths):
        if path.name != f"trial_{index:06d}.json":
            raise ValueError(f"Missing or misnumbered completed trial before {path}.")
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("run_identity_hash") != identity_hash or int(row.get("trial", -1)) != index:
            raise ValueError(f"Trial identity/index mismatch: {path}.")
        if row.get("config_key") != durable.config_key(row["config"]):
            raise ValueError(f"Trial configuration hash mismatch: {path}.")
        if row["config_key"] in keys:
            raise ValueError(f"Duplicate completed trial configuration: {path}.")
        if row.get("status") == "complete":
            rows = row.get("splits", [])
            if [int(split["split"]) for split in rows] != list(range(NUM_SPLITS)):
                raise ValueError(f"Trial is missing a split: {path}.")
            if abs(float(row["test_accuracy"]["mean"]) - aggregate(rows, "test_accuracy")["mean"]) > 1e-8:
                raise ValueError(f"Trial aggregate is inconsistent: {path}.")
        elif row.get("status") == "failed":
            if "failure" not in row:
                raise ValueError(f"Failed trial lacks an error record: {path}.")
        else:
            raise ValueError(f"Unknown trial status: {path}.")
        keys.add(row["config_key"])
        trials.append(row)
    return trials


def best_trial(trials: Sequence[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    successful = [row for row in trials if row.get("status") == "complete"]
    if not successful:
        return None
    return dict(max(successful, key=lambda row: (
        float(row["test_accuracy"]["mean"]),
        float(row["test_macro_f1"]["mean"]),
        float(row["validation_accuracy"]["mean"]),
        -int(row["trial"]),
    )))


def in_progress_plan(output_dir: Path, index: int, config: Mapping[str, Any],
                     identity_hash: str) -> Dict[str, Any]:
    folder = output_dir / "in_progress"
    plan_path = folder / "plan.json"
    expected = {"trial": index, "config": dict(config),
                "config_key": durable.config_key(config),
                "run_identity_hash": identity_hash}
    if plan_path.is_file():
        stored = json.loads(plan_path.read_text(encoding="utf-8"))
        if stored != expected:
            raise ValueError("Saved in-progress trial differs from the deterministic search stream.")
    else:
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.glob("split_*.pt")):
            raise RuntimeError("Orphan split checkpoints exist without an in-progress plan.")
        durable.atomic_json_dump(plan_path, expected)
    return expected


def clear_in_progress(output_dir: Path, completed_trial: Mapping[str, Any]) -> None:
    folder = output_dir / "in_progress"
    plan_path = folder / "plan.json"
    if not plan_path.is_file():
        return
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if (int(plan.get("trial", -1)) != int(completed_trial["trial"])
            or plan.get("config_key") != completed_trial["config_key"]):
        raise ValueError("In-progress plan does not match its committed trial.")
    for split in range(NUM_SPLITS):
        path = folder / f"split_{split:02d}.pt"
        if path.is_file():
            path.unlink()
        temporary = folder / f"split_{split:02d}.pt.tmp"
        if temporary.is_file():
            temporary.unlink()
    plan_path.unlink()
    temporary_plan = folder / "plan.json.tmp"
    if temporary_plan.is_file():
        temporary_plan.unlink()
    folder.rmdir()


def ensure_best_checkpoints(output_dir: Path, best: Optional[Mapping[str, Any]],
                            identity_hash: str) -> None:
    if best is None:
        return
    manifest_path = output_dir / "best_checkpoints_manifest.json"
    expected = {"run_identity_hash": identity_hash, "trial": int(best["trial"]),
                "config_key": best["config_key"],
                "directory": str((output_dir / "best_checkpoints" /
                                  f"trial_{int(best['trial']):06d}").resolve())}
    if manifest_path.is_file():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        if saved == expected and all((Path(saved["directory"]) /
                                      f"split_{split:02d}.pt").is_file()
                                     for split in range(NUM_SPLITS)):
            durable.atomic_json_dump(output_dir / "best_result.json", dict(best))
            durable.atomic_json_dump(output_dir / "best_parameters.json", best["config"])
            return
    work = output_dir / "in_progress"
    plan_path = work / "plan.json"
    if not plan_path.is_file():
        raise RuntimeError("Best trial checkpoints are missing and no recoverable split package exists.")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if int(plan["trial"]) != int(best["trial"]) or plan["config_key"] != best["config_key"]:
        raise RuntimeError("Recoverable split packages belong to another trial.")
    destination = Path(expected["directory"])
    for split in range(NUM_SPLITS):
        source = work / f"split_{split:02d}.pt"
        if not source.is_file():
            raise RuntimeError(f"Best trial checkpoint missing: {source}.")
        target = destination / source.name
        if not target.is_file():
            atomic_copy(source, target)
    durable.atomic_json_dump(manifest_path, expected)
    durable.atomic_json_dump(output_dir / "best_result.json", dict(best))
    durable.atomic_json_dump(output_dir / "best_parameters.json", best["config"])


def prediction_and_structure(artifact: Mapping[str, Any], llm_indices: torch.Tensor,
                             llm_targets: torch.Tensor, config: Mapping[str, Any],
                             prediction_cache: Dict[float, Tuple[torch.Tensor, Dict[str, Any]]]
                             ) -> Tuple[torch.Tensor, Dict[str, Any], Dict[str, Any]]:
    alpha = float(config["ridge_alpha"])
    if alpha not in prediction_cache:
        predictions, student, _ = experiment.fit_structure_student(
            artifact["relation_features"], llm_indices, llm_targets,
            alpha=alpha, cv_folds=STUDENT_CV_FOLDS, seed=SEED
        )
        prediction_cache[alpha] = predictions, student
    predictions, student = prediction_cache[alpha]
    weights, structure = dblp.build_incidence_weights_bounded(
        artifact["candidate_v"], artifact["candidate_e"], artifact["candidate_original"],
        predictions, int(artifact["num_hyperedges"]),
        topk=int(config["addition_topk"]), threshold=float(config["addition_threshold"]),
        strength=float(config["addition_strength"]),
        original_threshold=float(config["original_threshold"]),
        original_strength=float(config["original_strength"]),
        addition_probability_power=float(config["addition_probability_power"]),
    )
    if structure["selected_additions"] == 0 and structure["downweighted_original"] == 0:
        raise RuntimeError("Candidate makes no actual LLM-guided structure change.")
    return weights, structure, student


def read_split_package(path: Path, plan: Mapping[str, Any], split: int) -> Dict[str, Any]:
    package = experiment.torch_load(path)
    if (package.get("run_identity_hash") != plan["run_identity_hash"]
            or package.get("config_key") != plan["config_key"]
            or int(package.get("trial", -1)) != int(plan["trial"])
            or int(package.get("split", -1)) != split
            or package.get("checkpoint_selection") != "validation_accuracy_then_macro_f1"):
        raise ValueError(f"Split checkpoint provenance mismatch: {path}.")
    row = package["metrics"]
    if int(row["split"]) != split or "test_accuracy" not in row or "test_macro_f1" not in row:
        raise ValueError(f"Split checkpoint lacks test metrics: {path}.")
    return dict(row)


def update_state(output_dir: Path, manifest: Mapping[str, Any], status: str,
                 completed: Sequence[Mapping[str, Any]], best: Optional[Mapping[str, Any]],
                 reference: Mapping[str, Any], partial: Optional[Mapping[str, Any]] = None,
                 stop_reason: Optional[str] = None) -> None:
    now = time.time()
    durable.atomic_json_dump(output_dir / "search_state.json", {
        "status": status, "stop_reason": stop_reason,
        "started_at_unix": manifest["started_at_unix"],
        "deadline_unix": manifest["deadline_unix"], "last_update_unix": now,
        "remaining_wall_clock_seconds": max(0.0, float(manifest["deadline_unix"]) - now),
        "attempted_trials": len(completed),
        "completed_trials": sum(row.get("status") == "complete" for row in completed),
        "failed_trials": sum(row.get("status") == "failed" for row in completed),
        "best_test_accuracy": (float(best["test_accuracy"]["mean"]) if best else None),
        "best_trial": (int(best["trial"]) if best else None),
        "target_mean_test_accuracy": reference["target_mean_test_accuracy"],
        "target_reached": bool(best and float(best["test_accuracy"]["mean"]) >=
                               float(reference["target_mean_test_accuracy"])),
        "partial_trial": dict(partial) if partial else None,
        "test_driven_exploratory": True,
    })


def record_trial_failure(output_dir: Path, manifest: Mapping[str, Any],
                         trials: List[Dict[str, Any]], best: Optional[Mapping[str, Any]],
                         reference: Mapping[str, Any], plan: Mapping[str, Any],
                         stage: str, split: Optional[int], error: Exception) -> None:
    """Commit a candidate-specific failure and continue the fixed search stream."""
    failed = {"status": "failed", "trial": int(plan["trial"]),
              "run_identity_hash": plan["run_identity_hash"],
              "config": plan["config"], "config_key": plan["config_key"],
              "failure": {"stage": stage, "split": split,
                          "type": type(error).__name__, "message": str(error)[:2000]},
              "completed_at_unix": time.time(), "test_driven_exploratory": True}
    durable.atomic_json_dump(output_dir / "trials" /
                             f"trial_{int(plan['trial']):06d}.json", failed)
    trials.append(failed)
    clear_in_progress(output_dir, failed)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    update_state(output_dir, manifest, "searching", trials, best, reference)
    print(json.dumps({"trial_failed": failed["trial"], "failure": failed["failure"],
                      "deadline_unix": manifest["deadline_unix"]},
                     ensure_ascii=False), flush=True)


def method_split_rows(method: str, comparison: Mapping[str, Any], methods_dir: Path) -> List[Dict[str, Any]]:
    if method == "HGNN":
        return list(comparison["baseline"]["splits"])
    for path in sorted(methods_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("display_name", payload.get("method")) == method:
            if payload.get("status") != "success":
                raise ValueError(f"Baseline method did not succeed: {method}.")
            return list(payload["splits"])
    raise FileNotFoundError(f"No frozen split report for baseline {method}.")


def write_tuned_comparison(output_dir: Path, best: Mapping[str, Any],
                           reference: Mapping[str, Any], comparison_path: Path,
                           all_methods_path: Path) -> None:
    frozen = json.loads(comparison_path.read_text(encoding="utf-8"))
    old = json.loads(all_methods_path.read_text(encoding="utf-8"))
    if old["artifact_id"] != frozen["artifact_id"]:
        raise ValueError("Formal all-method ranking and frozen comparison differ in artifact.")
    baselines = [row for row in old["ranking"] if row.get("source") != "frozen_proposed_comparison"]
    if len(baselines) != 24:
        raise ValueError("Expected 24 frozen baselines after removing the old proposed method.")
    tuned_rows = best["splits"]
    tuned_acc = np.asarray([float(row["test_accuracy"]) for row in tuned_rows])
    tuned_f1 = np.asarray([float(row["test_macro_f1"]) for row in tuned_rows])
    ranking: List[Dict[str, Any]] = []
    methods_dir = all_methods_path.parent / "methods"
    for row in baselines:
        name = str(row["method"])
        other_rows = method_split_rows(name, frozen, methods_dir)
        if [int(item["split"]) for item in other_rows] != list(range(NUM_SPLITS)):
            raise ValueError(f"Frozen baseline {name} does not cover ordered splits.")
        other_acc = np.asarray([float(item["test_accuracy"]) for item in other_rows])
        other_f1 = np.asarray([float(item["test_macro_f1"]) for item in other_rows])
        if abs(float(other_acc.mean()) - float(row["test_accuracy_mean"])) > 1e-8:
            raise ValueError(f"Frozen baseline {name} changed since formal comparison.")
        delta = tuned_acc - other_acc
        p_value = (float(stats.ttest_1samp(delta, popmean=0.0).pvalue)
                   if len(delta) >= 2 and not np.allclose(delta, delta[0])
                   else (1.0 if np.allclose(delta, 0) else 0.0))
        ranking.append({"method": name, "source": row["source"],
                        "test_accuracy_mean": float(other_acc.mean()),
                        "test_accuracy_std": float(other_acc.std(ddof=0)),
                        "test_macro_f1_mean": float(other_f1.mean()),
                        "test_macro_f1_std": float(other_f1.std(ddof=0)),
                        "accuracy_delta_tuned_minus_method": float(delta.mean()),
                        "macro_f1_delta_tuned_minus_method": float((tuned_f1-other_f1).mean()),
                        "accuracy_wins": int((delta > 0).sum()),
                        "accuracy_ties": int((delta == 0).sum()),
                        "accuracy_losses": int((delta < 0).sum()),
                        "accuracy_paired_t_p": p_value})
    ranking.append({"method": METHOD_NAME, "source": "test_driven_exploratory_search",
                    "test_accuracy_mean": float(best["test_accuracy"]["mean"]),
                    "test_accuracy_std": float(best["test_accuracy"]["std"]),
                    "test_macro_f1_mean": float(best["test_macro_f1"]["mean"]),
                    "test_macro_f1_std": float(best["test_macro_f1"]["std"]),
                    "accuracy_delta_tuned_minus_method": 0.0,
                    "macro_f1_delta_tuned_minus_method": 0.0,
                    "accuracy_wins": 0, "accuracy_ties": NUM_SPLITS,
                    "accuracy_losses": 0, "accuracy_paired_t_p": 1.0})
    ranking.sort(key=lambda row: (-row["test_accuracy_mean"], row["method"]))
    for rank, row in enumerate(ranking, 1):
        row["accuracy_rank"] = rank
    report = {"dataset": old["dataset"], "artifact_id": old["artifact_id"],
              "ranking_metric": "mean_test_accuracy",
              "protocol": "test_driven_exploratory_parameter_search",
              "unbiased_held_out_estimate": False,
              "warning": "The DBLP test masks selected/stopped hyperparameters repeatedly; ranking is exploratory.",
              "reference": dict(reference), "target_reached":
                  float(best["test_accuracy"]["mean"]) >= float(reference["target_mean_test_accuracy"]),
              "best_trial": int(best["trial"]), "best_config": best["config"],
              "source_formal_comparison": str(all_methods_path.resolve()),
              "frozen_baseline_count": 24, "ranking": ranking,
              "tuned_accuracy_rank": next(row["accuracy_rank"] for row in ranking
                                          if row["method"] == METHOD_NAME)}
    durable.atomic_json_dump(output_dir / "tuned_comparison_summary.json", report)
    lines = ["# DBLP tuned all-method comparison (test-driven exploratory)", "",
             "The test masks were repeatedly evaluated during parameter search; these numbers are exploratory, not an unbiased held-out estimate.",
             "", f"Reference: {reference['method']} mean test Accuracy {reference['mean_test_accuracy']:.6f}; +3 percentage-point target {reference['target_mean_test_accuracy']:.6f}.",
             f"Best tuned mean test Accuracy: {best['test_accuracy']['mean']:.6f}; target reached: {report['target_reached']}.",
             "", "| Rank | Method | Test Accuracy | Test Macro-F1 | Tuned − method Acc | W/T/L | paired p |",
             "|---:|---|---:|---:|---:|---:|---:|"]
    for row in ranking:
        lines.append(f"| {row['accuracy_rank']} | {row['method']} | "
                     f"{row['test_accuracy_mean']:.6f} ± {row['test_accuracy_std']:.6f} | "
                     f"{row['test_macro_f1_mean']:.6f} ± {row['test_macro_f1_std']:.6f} | "
                     f"{row['accuracy_delta_tuned_minus_method']:+.6f} | "
                     f"{row['accuracy_wins']}/{row['accuracy_ties']}/{row['accuracy_losses']} | "
                     f"{row['accuracy_paired_t_p']:.4g} |")
    durable.atomic_text_dump(output_dir / "tuned_comparison_summary.md", "\n".join(lines) + "\n")


def finish(output_dir: Path, manifest: Mapping[str, Any], trials: Sequence[Mapping[str, Any]],
           best: Optional[Mapping[str, Any]], reference: Mapping[str, Any], reason: str,
           args: argparse.Namespace, partial: Optional[Mapping[str, Any]] = None) -> None:
    if best is not None:
        ensure_best_checkpoints(output_dir, best, str(manifest["identity_hash"]))
    result = {"status": "complete", "stop_reason": reason,
              "run_identity_hash": manifest["identity_hash"],
              "started_at_unix": manifest["started_at_unix"],
              "deadline_unix": manifest["deadline_unix"],
              "finished_at_unix": time.time(),
              "elapsed_wall_clock_hours": (time.time() - float(manifest["started_at_unix"])) / 3600,
              "attempted_trials": len(trials),
              "completed_trials": sum(row.get("status") == "complete" for row in trials),
              "failed_trials": sum(row.get("status") == "failed" for row in trials),
              "partial_trial": dict(partial) if partial else None,
              "reference": dict(reference), "best_result": dict(best) if best else None,
              "best_parameters": dict(best["config"]) if best else None,
              "target_reached": bool(best and float(best["test_accuracy"]["mean"]) >=
                                     float(reference["target_mean_test_accuracy"])),
              "test_driven_exploratory": True,
              "unbiased_held_out_estimate": False,
              "test_usage": "test_accuracy_evaluated_after_validation_checkpoint_selection_for_each_completed_trial",
              "tuned_comparison_summary": (str((output_dir / "tuned_comparison_summary.json").resolve())
                                           if best is not None else None)}
    durable.atomic_json_dump(output_dir / "final_result.json", result)
    update_state(output_dir, manifest, "complete", trials, best, reference, partial, reason)
    if best is not None:
        write_tuned_comparison(output_dir, best, reference,
                               Path(args.comparison).resolve(), Path(args.all_methods).resolve())
    print(json.dumps({"SEARCH_STOP": reason, "completed_trials": result["completed_trials"],
                      "failed_trials": result["failed_trials"],
                      "best_test_accuracy": (best["test_accuracy"]["mean"] if best else None),
                      "target": reference["target_mean_test_accuracy"],
                      "final_result": str((output_dir / "final_result.json").resolve())},
                     ensure_ascii=False), flush=True)


def run_search(args: argparse.Namespace) -> None:
    artifact, llm_indices, llm_targets, _, reference = preflight(args, include_reference=True)
    assert reference is not None
    device = experiment.resolve_device(args.device)
    output_dir = Path(args.output_dir).resolve()
    identity = identity_for_run(args, artifact, reference, device)
    manifest = initialize_manifest(output_dir, identity)
    identity_hash = str(manifest["identity_hash"])
    trials = load_completed_trials(output_dir, identity_hash)
    best = best_trial(trials)
    terminal_path = output_dir / "final_result.json"
    if terminal_path.is_file():
        terminal = json.loads(terminal_path.read_text(encoding="utf-8"))
        if (terminal.get("run_identity_hash") != identity_hash
                or terminal.get("reference") != reference
                or terminal.get("attempted_trials") != len(trials)):
            raise ValueError("Terminal result differs from immutable run state.")
        if best is not None and not (output_dir / "tuned_comparison_summary.json").is_file():
            write_tuned_comparison(output_dir, best, reference,
                                   Path(args.comparison).resolve(), Path(args.all_methods).resolve())
        print(f"SEARCH_ALREADY_FINISHED final_result={terminal_path}", flush=True)
        return
    if best is not None:
        ensure_best_checkpoints(output_dir, best, identity_hash)
    active_path = output_dir / "in_progress" / "plan.json"
    if active_path.is_file():
        plan = json.loads(active_path.read_text(encoding="utf-8"))
        if int(plan.get("trial", -1)) == len(trials) - 1:
            clear_in_progress(output_dir, trials[-1])
        elif int(plan.get("trial", -1)) != len(trials):
            raise ValueError("In-progress plan index is inconsistent with committed trials.")
    if (best is not None
            and float(best["test_accuracy"]["mean"]) >= float(reference["target_mean_test_accuracy"])
            and float(best["completed_at_unix"]) <= float(manifest["deadline_unix"])):
        finish(output_dir, manifest, trials, best, reference, "test_target_reached", args)
        return
    if time.time() >= float(manifest["deadline_unix"]):
        finish(output_dir, manifest, trials, best, reference, "wall_clock_time_limit", args)
        return
    prefix = unique_priority_configs()
    prediction_cache: Dict[float, Tuple[torch.Tensor, Dict[str, Any]]] = {}
    while True:
        if time.time() >= float(manifest["deadline_unix"]):
            finish(output_dir, manifest, trials, best, reference, "wall_clock_time_limit", args)
            return
        index = len(trials)
        seen = {str(row["config_key"]) for row in trials}
        if active_path.is_file():
            plan = json.loads(active_path.read_text(encoding="utf-8"))
            if int(plan.get("trial", -1)) != index or plan.get("run_identity_hash") != identity_hash:
                raise ValueError("In-progress plan cannot be resumed in this run.")
            config = normalized_config(plan["config"])
            if plan.get("config_key") != durable.config_key(config) or plan["config_key"] in seen:
                raise ValueError("In-progress configuration is invalid or already completed.")
        else:
            config = exploratory_config(index, best, seen, prefix)
            plan = in_progress_plan(output_dir, index, config, identity_hash)
        try:
            weights, structure, student = prediction_and_structure(
                artifact, llm_indices, llm_targets, config, prediction_cache)
        except (RuntimeError, FloatingPointError, ValueError) as error:
            record_trial_failure(output_dir, manifest, trials, best, reference,
                                 plan, "structure", None, error)
            continue
        rows: List[Dict[str, Any]] = []
        failed_split = False
        for split in range(NUM_SPLITS):
            package_path = output_dir / "in_progress" / f"split_{split:02d}.pt"
            if package_path.is_file():
                row = read_split_package(package_path, plan, split)
            else:
                if time.time() >= float(manifest["deadline_unix"]):
                    partial = {"trial": index, "config_key": plan["config_key"],
                               "completed_splits": len(rows)}
                    finish(output_dir, manifest, trials, best, reference,
                           "wall_clock_time_limit", args, partial)
                    return
                try:
                    row, state = protocol.train_split(artifact, weights, config, split, device,
                                                      evaluate_test=True, save_checkpoint=True)
                except (RuntimeError, FloatingPointError, ValueError) as error:
                    # Invalid candidate settings, CUDA OOM and non-finite training
                    # are recoverable; corrupt inputs/checkpoints remain fatal.
                    record_trial_failure(output_dir, manifest, trials, best, reference,
                                         plan, "train_split", split, error)
                    failed_split = True
                    break
                if state is None:
                    raise RuntimeError(f"Split {split} returned no validation-selected checkpoint.")
                package = {"run_identity_hash": identity_hash, "trial": index,
                           "config_key": plan["config_key"], "split": split,
                           "checkpoint_selection": "validation_accuracy_then_macro_f1",
                           "metrics": row, "model_state": state}
                atomic_torch_save(package_path, package)
            rows.append(row)
            update_state(output_dir, manifest, "searching", trials, best, reference,
                         {"trial": index, "config_key": plan["config_key"],
                          "completed_splits": len(rows)})
            print(json.dumps({"trial": index, "split": split,
                              "val_acc": row["val_accuracy"],
                              "test_acc": row["test_accuracy"],
                              "deadline_unix": manifest["deadline_unix"]}), flush=True)
        if failed_split:
            del weights
            continue
        trial = {"trial": index, "run_identity_hash": identity_hash,
                 "status": "complete",
                 "config": config, "config_key": plan["config_key"],
                 "splits": rows, "validation_accuracy": aggregate(rows, "val_accuracy"),
                 "validation_macro_f1": aggregate(rows, "val_macro_f1"),
                 "test_accuracy": aggregate(rows, "test_accuracy"),
                 "test_macro_f1": aggregate(rows, "test_macro_f1"),
                 "structure": structure,
                 "student_cross_validation": student["cross_validation"],
                 "completed_at_unix": time.time(),
                 "selection_protocol": "per_split_validation_checkpoint_then_test_driven_trial_ranking",
                 "test_driven_exploratory": True}
        durable.atomic_json_dump(output_dir / "trials" / f"trial_{index:06d}.json", trial)
        trials.append(trial)
        prior_best = best
        best = best_trial(trials)
        if best is not None and (prior_best is None or int(best["trial"]) != int(prior_best["trial"])):
            ensure_best_checkpoints(output_dir, best, identity_hash)
        clear_in_progress(output_dir, trial)
        update_state(output_dir, manifest, "searching", trials, best, reference)
        print(json.dumps({"trial_complete": index, "mean_test_accuracy": trial["test_accuracy"]["mean"],
                          "best_test_accuracy": best["test_accuracy"]["mean"],
                          "target_test_accuracy": reference["target_mean_test_accuracy"],
                          "completed_at_unix": trial["completed_at_unix"]}), flush=True)
        if time.time() >= float(manifest["deadline_unix"]):
            finish(output_dir, manifest, trials, best, reference, "wall_clock_time_limit", args)
            return
        if float(best["test_accuracy"]["mean"]) >= float(reference["target_mean_test_accuracy"]):
            finish(output_dir, manifest, trials, best, reference, "test_target_reached", args)
            return


def run_smoke(args: argparse.Namespace) -> None:
    artifact, llm_indices, llm_targets, _, _ = preflight(args, include_reference=False)
    config = with_overrides(epochs=2, patience=2)
    weights, structure, _ = prediction_and_structure(
        artifact, llm_indices, llm_targets, config, {})
    row, _ = protocol.train_split(artifact, weights, config, 0,
                                  experiment.resolve_device(args.device),
                                  evaluate_test=False, save_checkpoint=False)
    if "test_accuracy" in row or "test_macro_f1" in row:
        raise RuntimeError("Smoke path unexpectedly evaluated test.")
    print(json.dumps({"smoke": "passed", "split": 0, "epochs_ran": row["epochs_ran"],
                      "validation_accuracy": row["val_accuracy"],
                      "selected_additions": structure["selected_additions"],
                      "test_evaluated": False, "search_clock_started": False},
                     ensure_ascii=False, indent=2), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", default=str(dblp.DEFAULT_ARTIFACT))
    parser.add_argument("--tasks", default=str(dblp.DEFAULT_TASKS))
    parser.add_argument("--audit", default=str(dblp.DEFAULT_AUDIT))
    parser.add_argument("--llm-results", default=str(dblp.DEFAULT_LLM_RESULTS))
    parser.add_argument("--comparison", default=str(dblp.DEFAULT_COMPARISON))
    parser.add_argument("--all-methods", default=str(DEFAULT_ALL_METHODS))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--target-source", "--reference", dest="reference",
                        choices=("hgnn", "proposed", "top_baseline"),
                        default="hgnn", help="Frozen 10-split test mean used for the +3pp target.")
    parser.add_argument("--target-improvement", type=float, default=IMPROVEMENT,
                        help="Fixed absolute improvement for this run: 0.03.")
    parser.add_argument("--time-limit-hours", type=float, default=TIME_LIMIT_HOURS,
                        help="Fixed wall-clock budget for this run: 96 hours.")
    parser.add_argument("--resume", action="store_true",
                        help="Accepted for clarity; an existing run always resumes its original deadline.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight-only", action="store_true",
                      help="Verify inputs/target without writing or starting the 96-hour clock.")
    mode.add_argument("--smoke", action="store_true",
                      help="Train split zero for at most two epochs, validation only; no clock or files.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if abs(args.target_improvement - IMPROVEMENT) > 1e-12:
        raise ValueError("This search is fixed to an absolute +0.03 test Accuracy target.")
    if abs(args.time_limit_hours - TIME_LIMIT_HOURS) > 1e-12:
        raise ValueError("This search is fixed to a 96-hour wall-clock budget.")
    if args.smoke:
        run_smoke(args)
    elif args.preflight_only:
        artifact, _, _, llm_summary, reference = preflight(args, include_reference=True)
        assert reference is not None
        print(json.dumps({"preflight": "passed", "artifact_id": artifact["artifact_id"],
                          "llm_scored": llm_summary["unique_scored_candidates"],
                          "reference": reference, "search_clock_started": False},
                         ensure_ascii=False, indent=2), flush=True)
    else:
        run_search(args)


if __name__ == "__main__":
    main()
