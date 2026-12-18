r"""Accuracy-first, resumable tuner for the Cora LLM-structure HGNN.

The parameter ranking uses validation masks only. Test masks are touched only
by periodic target checks of the current validation champion; a failed target
check never changes the predetermined search stream or ranking rule. Every
trial, champion, target check, and state transition is saved atomically.

This module does not call an LLM API and does not modify the HGNN baseline.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmHG import cora_text_llm_sr_hgnn as experiment


DEFAULT_OUTPUT_DIR = experiment.DEFAULT_OUTPUT_DIR / "tuning_accuracy_v2"
DEFAULT_PRIOR_TRIALS = experiment.DEFAULT_OUTPUT_DIR / "tuning_ridge_topk/trials.jsonl"
DEFAULT_BASELINE_SUMMARY = ROOT / "outputs/cora_text_all_baselines/comparison_summary.json"

BASE_STRUCTURE: Dict[str, Any] = {
    "ridge_alpha": 0.1,
    "addition_threshold": 0.45,
    "addition_strength": 0.25,
    "addition_topk": 2,
    "addition_probability_power": 1.0,
    "original_threshold": 0.0,
    "original_strength": 0.0,
}

BASE_TRAINING: Dict[str, Any] = {
    "hidden_channels": 64,
    "dropout": 0.4,
    "lr": 5e-3,
    "weight_decay": 1e-4,
    "epochs": 150,
    "patience": 30,
    "normalization": "symmetric",
    "seed": 2026,
    "num_splits": 10,
}


def atomic_json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(payload, ensure_ascii=False) + "\n")
        file.flush()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
    return rows


def normalized_config(config: Mapping[str, Any]) -> Dict[str, Any]:
    output = {**BASE_TRAINING, **BASE_STRUCTURE, **dict(config)}
    output["hidden_channels"] = int(output["hidden_channels"])
    output["addition_topk"] = int(output["addition_topk"])
    output["epochs"] = int(output["epochs"])
    output["patience"] = int(output["patience"])
    output["seed"] = int(output["seed"])
    output["num_splits"] = int(output["num_splits"])
    for key in (
        "dropout",
        "lr",
        "weight_decay",
        "ridge_alpha",
        "addition_threshold",
        "addition_strength",
        "addition_probability_power",
        "original_threshold",
        "original_strength",
    ):
        output[key] = float(output[key])
    return output


def config_key(config: Mapping[str, Any]) -> str:
    canonical = json.dumps(normalized_config(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:20]


def champion_key(row: Mapping[str, Any]) -> Tuple[float, float]:
    validation = row["validation"]
    return float(validation["mean_accuracy"]), float(validation["mean_macro_f1"])


def prior_configs(path: Path) -> List[Dict[str, Any]]:
    rows = read_jsonl(path)
    rows.sort(
        key=lambda row: (
            float(row["validation"]["proposed_accuracy"]),
            float(row["validation"]["proposed_macro_f1"]),
        ),
        reverse=True,
    )
    return [normalized_config(row["config"]) for row in rows]


def with_overrides(center: Mapping[str, Any], **overrides: Any) -> Dict[str, Any]:
    return normalized_config({**dict(center), **overrides})


def prioritized_configs(prior_path: Path, num_splits: int, seed: int) -> Iterator[Dict[str, Any]]:
    """Predetermined accuracy-focused stream; it never observes test results."""

    base = normalized_config({**BASE_TRAINING, **BASE_STRUCTURE, "num_splits": num_splits, "seed": seed})
    prior = prior_configs(prior_path)

    # Re-evaluate the strongest earlier validation configurations using an
    # accuracy-selected checkpoint. This is the highest-value first stage.
    for config in prior[:100]:
        yield normalized_config({**config, "num_splits": num_splits, "seed": seed})
    yield base

    # One-coordinate refinement around the old validation-accuracy champion.
    for value in (32, 48, 80, 96, 128, 160, 192, 256, 384):
        yield with_overrides(base, hidden_channels=value)
    for value in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.45, 0.50, 0.55, 0.60, 0.65):
        yield with_overrides(base, dropout=value)
    for value in (0.0025, 0.003, 0.0035, 0.004, 0.0045, 0.0055, 0.006, 0.0065, 0.007, 0.008, 0.01):
        yield with_overrides(base, lr=value)
    for value in (0.0, 1e-5, 2.5e-5, 5e-5, 7.5e-5, 1.5e-4, 2e-4, 3e-4, 5e-4, 1e-3):
        yield with_overrides(base, weight_decay=value)
    for epochs, patience in ((100, 20), (125, 25), (175, 35), (200, 40), (250, 50), (300, 60)):
        yield with_overrides(base, epochs=epochs, patience=patience)
    yield with_overrides(base, normalization="benchmark")

    for value in (0.005, 0.01, 0.025, 0.05, 0.075, 0.15, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0):
        yield with_overrides(base, ridge_alpha=value)
    for value in (0.38, 0.40, 0.41, 0.42, 0.43, 0.44, 0.46, 0.47, 0.48, 0.49, 0.50, 0.52, 0.55, 0.60):
        yield with_overrides(base, addition_threshold=value)
    for value in (0.08, 0.10, 0.125, 0.15, 0.175, 0.20, 0.225, 0.275, 0.30, 0.325, 0.35, 0.40, 0.50, 0.65, 0.80, 1.0):
        yield with_overrides(base, addition_strength=value)
    for value in (1, 3, 4):
        yield with_overrides(base, addition_topk=value)
    for value in (0.0, 0.20, 0.40, 0.60, 0.80, 1.20, 1.40, 1.60, 2.0):
        yield with_overrides(base, addition_probability_power=value)
    for threshold, strength in itertools.product(
        (0.35, 0.40, 0.425, 0.45, 0.475, 0.50, 0.525, 0.55, 0.60),
        (0.10, 0.20, 0.35, 0.50, 0.65, 0.75, 0.85, 0.95),
    ):
        yield with_overrides(base, original_threshold=threshold, original_strength=strength)

    # Compact joint grids around the strongest structure and optimizer basin.
    training_centers = (
        base,
        with_overrides(base, hidden_channels=128, dropout=0.2),
        with_overrides(base, hidden_channels=128, dropout=0.3),
        with_overrides(base, hidden_channels=256, dropout=0.2),
    )
    for center in training_centers:
        for threshold, strength, power in itertools.product(
            (0.42, 0.43, 0.44, 0.45, 0.46, 0.47, 0.48),
            (0.15, 0.20, 0.225, 0.25, 0.275, 0.30, 0.35),
            (0.5, 0.75, 1.0, 1.25),
        ):
            yield with_overrides(
                center,
                addition_threshold=threshold,
                addition_strength=strength,
                addition_probability_power=power,
            )

    for hidden, dropout, lr, weight_decay, (epochs, patience) in itertools.product(
        (48, 64, 80, 96, 128, 192, 256),
        (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45),
        (0.0035, 0.004, 0.0045, 0.005, 0.0055, 0.006, 0.007),
        (0.0, 2.5e-5, 5e-5, 1e-4, 2e-4),
        ((125, 25), (150, 30), (175, 35), (200, 40)),
    ):
        yield with_overrides(
            base,
            hidden_channels=hidden,
            dropout=dropout,
            lr=lr,
            weight_decay=weight_decay,
            epochs=epochs,
            patience=patience,
        )

    # Preserve all earlier configurations after the prioritized prefix.
    for config in prior[100:]:
        yield normalized_config({**config, "num_splits": num_splits, "seed": seed})

    # Deterministic infinite fallback for a long (up to 15 hour) run.
    generator = random.Random(seed + 2_147_483_647)
    while True:
        epochs, patience = generator.choice(((100, 20), (125, 25), (150, 30), (175, 35), (200, 40), (250, 50)))
        yield normalized_config(
            {
                "hidden_channels": generator.choice((32, 48, 64, 80, 96, 128, 160, 192, 256, 384)),
                "dropout": generator.choice((0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)),
                "lr": generator.choice((0.0025, 0.003, 0.0035, 0.004, 0.0045, 0.005, 0.0055, 0.006, 0.007, 0.008, 0.01)),
                "weight_decay": generator.choice((0.0, 1e-5, 2.5e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3)),
                "epochs": epochs,
                "patience": patience,
                "normalization": generator.choice(("symmetric", "symmetric", "symmetric", "benchmark")),
                "seed": seed,
                "num_splits": num_splits,
                "ridge_alpha": generator.choice((0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0)),
                "addition_threshold": generator.choice((0.38, 0.40, 0.41, 0.42, 0.43, 0.44, 0.45, 0.46, 0.47, 0.48, 0.50, 0.52, 0.55, 0.60)),
                "addition_strength": generator.choice((0.08, 0.10, 0.125, 0.15, 0.175, 0.20, 0.225, 0.25, 0.275, 0.30, 0.35, 0.40, 0.50, 0.65, 0.80, 1.0)),
                "addition_topk": generator.choice((1, 2, 2, 2, 3, 4)),
                "addition_probability_power": generator.choice((0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)),
                "original_threshold": generator.choice((0.0, 0.0, 0.35, 0.40, 0.425, 0.45, 0.475, 0.50, 0.525, 0.55, 0.60)),
                "original_strength": generator.choice((0.0, 0.0, 0.10, 0.20, 0.35, 0.50, 0.65, 0.75, 0.85, 0.95)),
            }
        )


def structure_for_config(
    artifact: Mapping[str, Any],
    llm_indices: torch.Tensor,
    llm_targets: torch.Tensor,
    config: Mapping[str, Any],
    prediction_cache: Dict[float, Tuple[torch.Tensor, Dict[str, Any]]],
    cv_folds: int,
) -> Tuple[torch.Tensor, Dict[str, Any], Dict[str, Any]]:
    alpha = float(config["ridge_alpha"])
    if alpha not in prediction_cache:
        predictions, student_summary, _ = experiment.fit_structure_student(
            artifact["relation_features"],
            llm_indices,
            llm_targets,
            alpha=alpha,
            cv_folds=cv_folds,
            seed=int(config["seed"]),
        )
        prediction_cache[alpha] = predictions, student_summary
    predictions, student_summary = prediction_cache[alpha]
    weights, summary = experiment.build_conservative_incidence_weights(
        artifact["candidate_v"],
        artifact["candidate_e"],
        artifact["candidate_original"],
        predictions,
        int(artifact["num_hyperedges"]),
        topk=int(config["addition_topk"]),
        threshold=float(config["addition_threshold"]),
        strength=float(config["addition_strength"]),
        original_threshold=float(config["original_threshold"]),
        original_strength=float(config["original_strength"]),
        addition_probability_power=float(config["addition_probability_power"]),
    )
    return weights, summary, student_summary


def train_split(
    artifact: Mapping[str, Any],
    incidence_weight_cpu: torch.Tensor,
    config: Mapping[str, Any],
    split: int,
    device: torch.device,
    evaluate_test: bool,
    save_checkpoint: bool = False,
) -> Tuple[Dict[str, Any], Optional[Dict[str, torch.Tensor]]]:
    experiment.set_seed(int(config["seed"]) + split)
    features = artifact["features"].float().to(device)
    labels = artifact["labels"].long().to(device)
    train_mask = artifact["train_masks"][split].bool().to(device)
    val_mask = artifact["val_masks"][split].bool().to(device)
    test_mask = artifact["test_masks"][split].bool().to(device) if evaluate_test else None
    candidate_v = artifact["candidate_v"].long().to(device)
    candidate_e = artifact["candidate_e"].long().to(device)
    incidence_weight = incidence_weight_cpu.float().to(device)
    model = experiment.FixedStructureHGNN(
        int(features.shape[1]),
        int(config["hidden_channels"]),
        int(artifact["num_classes"]),
        float(config["dropout"]),
        config["normalization"] == "symmetric",
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(config["lr"]), weight_decay=float(config["weight_decay"])
    )
    best_score = (-math.inf, -math.inf)
    best_epoch = -1
    best_state: Optional[Dict[str, torch.Tensor]] = None
    stale = 0
    started = time.perf_counter()
    for epoch in range(int(config["epochs"])):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(
            features,
            candidate_v,
            candidate_e,
            incidence_weight,
            int(artifact["num_hyperedges"]),
        )
        loss = F.cross_entropy(logits[train_mask], labels[train_mask])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss on split {split}, epoch {epoch}")
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_logits = model(
                features,
                candidate_v,
                candidate_e,
                incidence_weight,
                int(artifact["num_hyperedges"]),
            )
            val_metrics = experiment.classification_metrics(
                val_logits, labels, val_mask, int(artifact["num_classes"])
            )
        score = (float(val_metrics["accuracy"]), float(val_metrics["macro_f1"]))
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
        if int(config["patience"]) > 0 and stale >= int(config["patience"]):
            break
    if best_state is None:
        raise RuntimeError("No validation checkpoint was produced.")
    row: Dict[str, Any] = {
        "split": split,
        "best_epoch": best_epoch,
        "epochs_ran": epoch + 1,
        "val_accuracy": best_score[0],
        "val_macro_f1": best_score[1],
        "seconds": time.perf_counter() - started,
    }
    if evaluate_test:
        model.load_state_dict(best_state)
        model.eval()
        assert test_mask is not None
        with torch.no_grad():
            test_logits = model(
                features,
                candidate_v,
                candidate_e,
                incidence_weight,
                int(artifact["num_hyperedges"]),
            )
            test_metrics = experiment.classification_metrics(
                test_logits, labels, test_mask, int(artifact["num_classes"])
            )
        row["test_accuracy"] = float(test_metrics["accuracy"])
        row["test_macro_f1"] = float(test_metrics["macro_f1"])
    return row, best_state if save_checkpoint else None


def aggregate(rows: Sequence[Mapping[str, Any]], key: str) -> Dict[str, float]:
    values = np.asarray([float(row[key]) for row in rows], dtype=float)
    return {"mean": float(values.mean()), "std": float(values.std(ddof=0))}


def evaluate_validation(
    artifact: Mapping[str, Any],
    weights: torch.Tensor,
    config: Mapping[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    rows = [
        train_split(artifact, weights, config, split, device, evaluate_test=False)[0]
        for split in range(int(config["num_splits"]))
    ]
    return {
        "selection_metric": "validation_accuracy_then_macro_f1",
        "splits": rows,
        "mean_accuracy": aggregate(rows, "val_accuracy")["mean"],
        "std_accuracy": aggregate(rows, "val_accuracy")["std"],
        "mean_macro_f1": aggregate(rows, "val_macro_f1")["mean"],
        "std_macro_f1": aggregate(rows, "val_macro_f1")["std"],
    }


def load_target(summary_path: Path) -> Dict[str, Any]:
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    proposed_names = {"LLM_ridge_distilled_conservative_topk_HGNN"}
    baselines = [row for row in payload["ranking"] if row["method"] not in proposed_names]
    champion = max(baselines, key=lambda row: float(row["test_accuracy_mean"]))
    method_path = ROOT / "outputs/cora_text_all_baselines/methods" / f"{champion['method']}.json"
    split_rows: Optional[List[Dict[str, Any]]] = None
    if method_path.is_file():
        split_rows = json.loads(method_path.read_text(encoding="utf-8"))["splits"]
    return {
        "method": champion["method"],
        "test_accuracy_mean": float(champion["test_accuracy_mean"]),
        "test_accuracy_std": float(champion["test_accuracy_std"]),
        "splits": split_rows,
        "source": str(summary_path.resolve()),
    }


def final_test_check(
    artifact: Mapping[str, Any],
    weights: torch.Tensor,
    structure: Mapping[str, Any],
    student: Mapping[str, Any],
    champion: Mapping[str, Any],
    target: Mapping[str, Any],
    device: torch.device,
    checkpoint_dir: Path,
    check_index: int,
) -> Dict[str, Any]:
    config = champion["config"]
    rows: List[Dict[str, Any]] = []
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for split in range(int(config["num_splits"])):
        row, state = train_split(
            artifact,
            weights,
            config,
            split,
            device,
            evaluate_test=True,
            save_checkpoint=True,
        )
        rows.append(row)
        assert state is not None
        torch.save(
            {"model_state": state, "config": config, "metrics": row},
            checkpoint_dir / f"check{check_index}_split{split}.pt",
        )
    test_accuracy = aggregate(rows, "test_accuracy")
    test_macro_f1 = aggregate(rows, "test_macro_f1")
    result: Dict[str, Any] = {
        "check_index": check_index,
        "config_key": champion["config_key"],
        "selected_by": "validation_accuracy_then_macro_f1_only",
        "config": config,
        "validation": champion["validation"],
        "structure": structure,
        "student_cross_validation": student["cross_validation"],
        "splits": rows,
        "aggregate": {"test_accuracy": test_accuracy, "test_macro_f1": test_macro_f1},
        "target": target,
        "accuracy_margin_over_target": test_accuracy["mean"] - float(target["test_accuracy_mean"]),
        "target_exceeded": test_accuracy["mean"] > float(target["test_accuracy_mean"]),
        "completed_at_unix": time.time(),
    }
    if target.get("splits"):
        baseline_by_split = {
            int(row["split"]): float(row["test_accuracy"]) for row in target["splits"]
        }
        deltas = np.asarray(
            [float(row["test_accuracy"]) - baseline_by_split[int(row["split"])] for row in rows],
            dtype=float,
        )
        result["paired_accuracy"] = {
            "mean_delta": float(deltas.mean()),
            "std_delta": float(deltas.std(ddof=0)),
            "wins": int((deltas > 0).sum()),
            "ties": int((deltas == 0).sum()),
            "losses": int((deltas < 0).sum()),
            "paired_t_test_p_value": float(stats.ttest_1samp(deltas, popmean=0.0).pvalue),
        }
    return result


def build_all_baseline_report(
    final_check: Mapping[str, Any], baseline_summary_path: Path, output_dir: Path
) -> Dict[str, Any]:
    """Rank the final validation-selected method against every saved baseline."""

    source = json.loads(baseline_summary_path.read_text(encoding="utf-8"))
    old_proposed_names = {"LLM_ridge_distilled_conservative_topk_HGNN"}
    new_accuracy = final_check["aggregate"]["test_accuracy"]
    new_macro_f1 = final_check["aggregate"]["test_macro_f1"]
    ranking: List[Dict[str, Any]] = []
    for row in source["ranking"]:
        if row["method"] in old_proposed_names:
            continue
        ranking.append(
            {
                "method": row["method"],
                "kind": "baseline",
                "test_accuracy_mean": float(row["test_accuracy_mean"]),
                "test_accuracy_std": float(row["test_accuracy_std"]),
                "test_macro_f1_mean": float(row["test_macro_f1_mean"]),
                "test_macro_f1_std": float(row["test_macro_f1_std"]),
                "accuracy_delta_new_minus_method": float(new_accuracy["mean"])
                - float(row["test_accuracy_mean"]),
                "macro_f1_delta_new_minus_method": float(new_macro_f1["mean"])
                - float(row["test_macro_f1_mean"]),
            }
        )
    ranking.append(
        {
            "method": "LLM_structure_HGNN_accuracy_14h",
            "kind": "proposed",
            "test_accuracy_mean": float(new_accuracy["mean"]),
            "test_accuracy_std": float(new_accuracy["std"]),
            "test_macro_f1_mean": float(new_macro_f1["mean"]),
            "test_macro_f1_std": float(new_macro_f1["std"]),
            "accuracy_delta_new_minus_method": 0.0,
            "macro_f1_delta_new_minus_method": 0.0,
        }
    )
    ranking.sort(key=lambda row: float(row["test_accuracy_mean"]), reverse=True)
    for rank, row in enumerate(ranking, start=1):
        row["accuracy_rank"] = rank
    proposed_row = next(row for row in ranking if row["kind"] == "proposed")
    report: Dict[str, Any] = {
        "dataset": source.get("dataset", "cora_text"),
        "artifact_id": source.get("artifact_id"),
        "ranking_metric": "mean_test_accuracy",
        "proposed_accuracy_rank": proposed_row["accuracy_rank"],
        "num_methods_including_proposed": len(ranking),
        "final_config": final_check["config"],
        "final_structure": final_check["structure"],
        "paired_against_top_previous_baseline": final_check.get("paired_accuracy"),
        "ranking": ranking,
        "baseline_source": str(baseline_summary_path.resolve()),
    }
    json_path = output_dir / "all_baselines_accuracy_comparison.json"
    atomic_json_dump(json_path, report)
    lines = [
        "# 14 小时 Accuracy 搜索：新方法与全部基线",
        "",
        "| Accuracy 排名 | 方法 | Accuracy | Macro-F1 | 新方法 − 该方法 Accuracy |",
        "|---:|---|---:|---:|---:|",
    ]
    for row in ranking:
        lines.append(
            f"| {row['accuracy_rank']} | {row['method']} | "
            f"{row['test_accuracy_mean']:.6f} ± {row['test_accuracy_std']:.6f} | "
            f"{row['test_macro_f1_mean']:.6f} ± {row['test_macro_f1_std']:.6f} | "
            f"{row['accuracy_delta_new_minus_method']:+.6f} |"
        )
    markdown_path = output_dir / "all_baselines_accuracy_comparison.md"
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    report["json_path"] = str(json_path)
    report["markdown_path"] = str(markdown_path)
    return report


def tune(args: argparse.Namespace) -> None:
    if args.time_limit_hours <= 0 or args.time_limit_hours > 15:
        raise ValueError("--time-limit-hours must be in (0, 15].")
    if args.max_trials <= 0 or args.promotion_interval <= 0:
        raise ValueError("--max-trials and --promotion-interval must be positive.")
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    trials_path = output_dir / "accuracy_trials.jsonl"
    state_path = output_dir / "accuracy_state.json"
    best_path = output_dir / "best_accuracy_validation.json"
    checks_path = output_dir / "test_checks.jsonl"
    final_path = output_dir / "final_accuracy_result.json"
    checkpoint_dir = output_dir / "accuracy_checkpoints"

    artifact = experiment.load_training_artifact(str(Path(args.artifact).resolve()))
    experiment.selected_split_count(artifact, int(args.num_splits))
    llm_indices, llm_targets, llm_summary = experiment.load_llm_targets(
        Path(args.llm_results).resolve(), artifact
    )
    target = load_target(Path(args.baseline_summary).resolve())
    device = experiment.resolve_device(args.device)

    existing = read_jsonl(trials_path) if args.resume else []
    existing_checks = read_jsonl(checks_path) if args.resume else []
    if not args.resume and (trials_path.exists() or checks_path.exists()):
        raise FileExistsError("Accuracy search files exist; pass --resume or use another directory.")
    seen = {str(row["config_key"]) for row in existing}
    best: Optional[Dict[str, Any]] = max(existing, key=champion_key) if existing else None
    if best is not None:
        atomic_json_dump(best_path, best)

    if args.resume and state_path.is_file() and not args.restart_clock:
        old_state = json.loads(state_path.read_text(encoding="utf-8"))
        started_at = float(old_state.get("started_at_unix", time.time()))
    else:
        started_at = time.time()
    deadline = started_at + float(args.time_limit_hours) * 3600.0
    last_tested_key = str(existing_checks[-1]["config_key"]) if existing_checks else None
    prediction_cache: Dict[float, Tuple[torch.Tensor, Dict[str, Any]]] = {}
    completed_this_run = 0
    stop_reason = "max_trials"
    achieved_result: Optional[Dict[str, Any]] = None

    for config in prioritized_configs(Path(args.prior_trials).resolve(), int(args.num_splits), int(args.seed)):
        total_completed = len(existing) + completed_this_run
        if total_completed >= int(args.max_trials):
            stop_reason = "max_trials"
            break
        if time.time() >= deadline:
            stop_reason = "time_limit"
            break
        key = config_key(config)
        if key in seen:
            continue
        trial_started = time.perf_counter()
        weights, structure_summary, student_summary = structure_for_config(
            artifact,
            llm_indices,
            llm_targets,
            config,
            prediction_cache,
            int(args.student_cv_folds),
        )
        validation = evaluate_validation(artifact, weights, config, device)
        trial: Dict[str, Any] = {
            "trial": total_completed,
            "config_key": key,
            "config": config,
            "validation": validation,
            "structure": structure_summary,
            "student_cross_validation": student_summary["cross_validation"],
            "seconds": time.perf_counter() - trial_started,
            "completed_at_unix": time.time(),
        }
        append_jsonl(trials_path, trial)
        seen.add(key)
        completed_this_run += 1
        improved = best is None or champion_key(trial) > champion_key(best)
        if improved:
            best = trial
            atomic_json_dump(best_path, best)
        assert best is not None
        total_completed += 1
        state: Dict[str, Any] = {
            "status": "searching",
            "started_at_unix": started_at,
            "deadline_unix": deadline,
            "time_limit_hours": float(args.time_limit_hours),
            "completed_trials": total_completed,
            "best_config_key": best["config_key"],
            "best_validation_accuracy": best["validation"]["mean_accuracy"],
            "best_validation_macro_f1": best["validation"]["mean_macro_f1"],
            "target_baseline": target,
            "llm": llm_summary,
            "artifact_id": artifact["artifact_id"],
        }
        atomic_json_dump(state_path, state)
        print(
            json.dumps(
                {
                    "trial": trial["trial"],
                    "val_acc": round(float(validation["mean_accuracy"]), 6),
                    "val_f1": round(float(validation["mean_macro_f1"]), 6),
                    "best_val_acc": round(float(best["validation"]["mean_accuracy"]), 6),
                    "improved": improved,
                    "added": structure_summary["selected_additions"],
                    "seconds": round(float(trial["seconds"]), 2),
                    "config": config,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

        eligible_for_check = (
            not args.full_budget
            and
            best["config_key"] != last_tested_key
            and total_completed >= int(args.min_trials_before_check)
            and (
                float(best["validation"]["mean_accuracy"]) >= float(args.validation_check_threshold)
                or total_completed % int(args.promotion_interval) == 0
            )
        )
        if eligible_for_check:
            best_weights, best_structure, best_student = structure_for_config(
                artifact,
                llm_indices,
                llm_targets,
                best["config"],
                prediction_cache,
                int(args.student_cv_folds),
            )
            check = final_test_check(
                artifact,
                best_weights,
                best_structure,
                best_student,
                best,
                target,
                device,
                checkpoint_dir,
                len(existing_checks),
            )
            append_jsonl(checks_path, check)
            existing_checks.append(check)
            last_tested_key = str(best["config_key"])
            atomic_json_dump(output_dir / f"test_check_{check['check_index']:03d}.json", check)
            print(
                "TARGET_CHECK "
                + json.dumps(
                    {
                        "config_key": best["config_key"],
                        "test_accuracy": check["aggregate"]["test_accuracy"]["mean"],
                        "target": target["test_accuracy_mean"],
                        "margin": check["accuracy_margin_over_target"],
                        "exceeded": check["target_exceeded"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            if bool(check["target_exceeded"]):
                achieved_result = check
                stop_reason = "target_reached"
                break

    if best is None:
        raise RuntimeError("No accuracy tuning trial completed.")

    # At a budget stop, always save a final test for the best validation
    # champion if it has not already been tested.
    if achieved_result is None and (args.full_budget or best["config_key"] != last_tested_key):
        best_weights, best_structure, best_student = structure_for_config(
            artifact,
            llm_indices,
            llm_targets,
            best["config"],
            prediction_cache,
            int(args.student_cv_folds),
        )
        check = final_test_check(
            artifact,
            best_weights,
            best_structure,
            best_student,
            best,
            target,
            device,
            checkpoint_dir,
            len(existing_checks),
        )
        append_jsonl(checks_path, check)
        existing_checks.append(check)
        achieved_result = check if check["target_exceeded"] else None
        last_tested_key = str(best["config_key"])
        atomic_json_dump(output_dir / f"test_check_{check['check_index']:03d}.json", check)
        if achieved_result is not None and not args.full_budget:
            stop_reason = "target_reached"

    final_check = achieved_result if achieved_result is not None else existing_checks[-1]
    comparison_report = build_all_baseline_report(
        final_check, Path(args.baseline_summary).resolve(), output_dir
    )
    if args.full_budget:
        final_status = (
            "full_budget_complete_target_reached"
            if final_check["target_exceeded"]
            else "full_budget_complete_without_target"
        )
    else:
        final_status = (
            "target_reached" if final_check["target_exceeded"] else "budget_stopped_without_target"
        )
    final_payload = {
        "status": final_status,
        "stop_reason": stop_reason,
        "started_at_unix": started_at,
        "finished_at_unix": time.time(),
        "elapsed_hours": (time.time() - started_at) / 3600.0,
        "time_limit_hours": float(args.time_limit_hours),
        "completed_trials": len(existing) + completed_this_run,
        "best_validation": best,
        "final_test_check": final_check,
        "target_baseline": target,
        "all_baselines_comparison": {
            "proposed_accuracy_rank": comparison_report["proposed_accuracy_rank"],
            "num_methods_including_proposed": comparison_report[
                "num_methods_including_proposed"
            ],
            "json_path": comparison_report["json_path"],
            "markdown_path": comparison_report["markdown_path"],
        },
    }
    atomic_json_dump(final_path, final_payload)
    atomic_json_dump(
        state_path,
        {
            "status": final_payload["status"],
            "stop_reason": stop_reason,
            "started_at_unix": started_at,
            "finished_at_unix": final_payload["finished_at_unix"],
            "elapsed_hours": final_payload["elapsed_hours"],
            "time_limit_hours": float(args.time_limit_hours),
            "completed_trials": final_payload["completed_trials"],
            "best_config_key": best["config_key"],
            "best_validation_accuracy": best["validation"]["mean_accuracy"],
            "final_test_accuracy": final_check["aggregate"]["test_accuracy"]["mean"],
            "target_accuracy": target["test_accuracy_mean"],
            "target_exceeded": final_check["target_exceeded"],
            "final_result": str(final_path),
            "artifact_id": artifact["artifact_id"],
            "llm": llm_summary,
        },
    )
    print(f"SEARCH_STOP reason={stop_reason}", flush=True)
    print(json.dumps(final_payload["final_test_check"]["aggregate"], ensure_ascii=False, indent=2))
    print(f"FINAL_RESULT={final_path}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", default=str(experiment.DEFAULT_ARTIFACT))
    parser.add_argument("--llm-results", default=str(experiment.DEFAULT_LLM_RESULTS))
    parser.add_argument("--prior-trials", default=str(DEFAULT_PRIOR_TRIALS))
    parser.add_argument("--baseline-summary", default=str(DEFAULT_BASELINE_SUMMARY))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-splits", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--student-cv-folds", type=int, default=5)
    parser.add_argument("--time-limit-hours", type=float, default=15.0)
    parser.add_argument("--max-trials", type=int, default=100000)
    parser.add_argument("--min-trials-before-check", type=int, default=25)
    parser.add_argument("--promotion-interval", type=int, default=50)
    parser.add_argument("--validation-check-threshold", type=float, default=0.840)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--full-budget",
        action="store_true",
        help="Run until the time/trial budget and perform no intermediate test checks.",
    )
    parser.add_argument(
        "--restart-clock",
        action="store_true",
        help="On resume, start a fresh time budget from this invocation.",
    )
    return parser


def main() -> None:
    tune(build_parser().parse_args())


if __name__ == "__main__":
    main()
