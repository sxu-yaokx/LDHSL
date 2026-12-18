r"""Run every DHG-Bench node-classification baseline on the exact Cora text split.

This file deliberately lives outside ``dhgbench`` and does not modify any baseline.
It adapts the saved Cora-text artifact to the public model/preprocessing interfaces,
uses validation Macro-F1 for checkpoint selection, and compares every successful
run with the already-frozen proposed-method result.

Examples (PowerShell or cmd.exe):
  D:\anaconda3\python.exe llmHG\run_cora_all_baselines.py list
  D:\anaconda3\python.exe llmHG\run_cora_all_baselines.py run --method HCHA --smoke
  D:\anaconda3\python.exe llmHG\run_cora_all_baselines.py run-all
  D:\anaconda3\python.exe llmHG\run_cora_all_baselines.py report
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from scipy import stats
from torch_geometric.data import Data


ROOT = Path(__file__).resolve().parents[1]
DHGBENCH = ROOT / "dhgbench"
if str(DHGBENCH) not in sys.path:
    sys.path.insert(0, str(DHGBENCH))

from lib_models.HNN.preprocessing import algo_preprocessing, ehnn_preprocessing  # noqa: E402
from lib_utils.exp_agent import parse_model  # noqa: E402


DEFAULT_ARTIFACT = ROOT / "outputs/cora_text_llm_sr_hgnn/cora_text_artifact.pt"
DEFAULT_PROPOSED = (
    ROOT / "outputs/cora_text_llm_sr_hgnn/tuning_ridge_topk/final_test_comparison.json"
)
DEFAULT_OUTPUT_DIR = ROOT / "outputs/cora_text_all_baselines"

# Every node-classification method registered in dhgbench/lib_models/__init__.py,
# except HGNN, which is already present in the frozen comparison JSON.
METHODS: Tuple[str, ...] = (
    "HCHA",
    "HyperGCN",
    "HNHN",
    "AllSetformer",
    "AllDeepSets",
    "UniGIN",
    "LEGCN",
    "HyperND",
    "UniGCNII",
    "EDHNN",
    "PlainUnigencoder",
    "HJRL",
    "SheafHyperGNN",
    "EHNN",
    "TMPHN",
    "PhenomNNS",
    "PhenomNN",
    "HyperGT",
    "DPHGNN",
    "TFHNN",
    "CEGCN",
    "CEGAT",
    "MLP",
)

DISPLAY_NAMES: Mapping[str, str] = {
    "AllSetformer": "AllSetTransformer",
    "PlainUnigencoder": "PlainUniGEncoder",
}

# CEGCN/CEGAT are registered by the repository but have no YAML file. These are
# explicit, conventional two-layer settings; the result records this fallback.
CEG_FALLBACK: Mapping[str, Any] = {
    "All_num_layers": 2,
    "MLP_hidden": 128,
    "dropout": 0.5,
    "lr": 1.0e-3,
    "wd": 0.0,
    "use_bn": True,
    "heads": 8,
    "concat": True,
}


def json_dump(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {value!r} was requested, but CUDA is unavailable.")
    return device


def validate_method(method: str) -> str:
    by_lower = {item.lower(): item for item in METHODS}
    try:
        return by_lower[method.lower()]
    except KeyError as exc:
        raise ValueError(f"Unknown method {method!r}. Choices: {', '.join(METHODS)}") from exc


def load_method_config(method: str) -> Tuple[Dict[str, Any], str]:
    config_path = DHGBENCH / "lib_yamls/node_yamls" / f"config_{method.lower()}.yaml"
    if not config_path.exists():
        if method in {"CEGCN", "CEGAT"}:
            return dict(CEG_FALLBACK), "explicit_fallback_no_repository_yaml"
        raise FileNotFoundError(f"No configuration file for {method}: {config_path}")
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "default" not in payload:
        raise ValueError(f"Malformed method configuration: {config_path}")
    if "cora" in payload:
        return dict(payload["cora"]), "repository_cora_yaml"
    return dict(payload["default"]), "repository_default_yaml_no_cora_section"


def make_args(
    method: str,
    config: Mapping[str, Any],
    device: torch.device,
    epochs: int,
) -> SimpleNamespace:
    base: Dict[str, Any] = {
        "method": method,
        "dname": "cora",
        "task_type": "node_cls",
        "device": str(device),
        "embedding_mode": False,
        "embedding_hidden": 128,
        "All_num_layers": 2,
        "MLP_hidden": 128,
        "MLP_num_layers": 2,
        "dropout": 0.5,
        "lr": 1.0e-3,
        "wd": 0.0,
        "epochs": epochs,
        "clip_grad": False,
        "clip_thresh": 5.0,
        "normtype": "all_one",
        "add_self_loop": False,
        "exclude_self": False,
        "early_stop": True,
        "display_step": 20,
    }
    base.update(config)
    # The experiment controls the common maximum epoch budget, rather than each
    # YAML's historical epoch count. Architecture and optimizer settings remain.
    base["epochs"] = epochs
    return SimpleNamespace(**base)


def load_artifact(path: Path) -> Dict[str, Any]:
    artifact = torch_load(path)
    required = {
        "features",
        "labels",
        "original_v",
        "original_e",
        "train_masks",
        "val_masks",
        "test_masks",
        "num_classes",
        "num_hyperedges",
    }
    missing = required.difference(artifact)
    if missing:
        raise ValueError(f"Artifact is missing fields: {sorted(missing)}")
    n = int(artifact["features"].shape[0])
    for key in ("labels", "train_masks", "val_masks", "test_masks"):
        if int(artifact[key].shape[-1]) != n:
            raise ValueError(f"Artifact field {key} is not aligned to {n} nodes.")
    return artifact


def make_data(artifact: Mapping[str, Any]) -> Data:
    edge_index = torch.stack(
        (artifact["original_v"].long(), artifact["original_e"].long()), dim=0
    )
    data = Data(
        x=artifact["features"].float().clone(),
        y=artifact["labels"].long().clone(),
        hyperedge_index=edge_index,
        num_nodes=int(artifact["features"].shape[0]),
    )
    data.num_hyperedges = int(artifact["num_hyperedges"])
    data.num_classes = int(artifact["num_classes"])
    # AllSet's learnable incidence mask consumes this field. The artifact has
    # unweighted incidences, so the mathematically correct initial norm is one.
    data.norm = torch.ones(edge_index.shape[1], dtype=torch.float32)
    return data


def preprocess_data(data: Data, args: SimpleNamespace, output_dir: Path) -> Tuple[Data, float]:
    started = time.perf_counter()
    if args.method == "EHNN":
        cache_folder = output_dir / "preprocess_cache/ehnn"
        cache_folder.mkdir(parents=True, exist_ok=True)
        # ehnn_preprocessing prepends "./"; a path relative to ROOT is portable.
        try:
            folder = cache_folder.relative_to(ROOT).as_posix()
        except ValueError:
            folder = cache_folder.as_posix()
        old_cwd = Path.cwd()
        try:
            os.chdir(ROOT)
            data = ehnn_preprocessing(data, args, folder=folder)
        finally:
            os.chdir(old_cwd)
    else:
        data = algo_preprocessing(data, args)
    return data, time.perf_counter() - started


def class_metrics(
    logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor, num_classes: int
) -> Dict[str, float]:
    selected_logits = logits[mask]
    selected_labels = labels[mask]
    prediction = selected_logits.argmax(dim=-1)
    accuracy = float((prediction == selected_labels).float().mean().item())
    f1_values: List[float] = []
    for class_id in range(num_classes):
        pred_positive = prediction == class_id
        true_positive_mask = selected_labels == class_id
        tp = int((pred_positive & true_positive_mask).sum().item())
        fp = int((pred_positive & ~true_positive_mask).sum().item())
        fn = int((~pred_positive & true_positive_mask).sum().item())
        denominator = 2 * tp + fp + fn
        f1_values.append(0.0 if denominator == 0 else (2.0 * tp) / denominator)
    return {"accuracy": accuracy, "macro_f1": float(np.mean(f1_values))}


def extract_logits(output: Any) -> torch.Tensor:
    logits = output[0] if isinstance(output, (tuple, list)) else output
    if not torch.is_tensor(logits) or logits.ndim != 2:
        raise TypeError(f"Model output is not a [nodes, classes] tensor: {type(logits)!r}")
    return logits


def forward_all(model: torch.nn.Module, data: Data, method: str) -> torch.Tensor:
    if method == "TMPHN":
        data.target_idx = data.all_idx
    return extract_logits(model(data))


def optimizer_for(model: torch.nn.Module, args: SimpleNamespace) -> torch.optim.Optimizer:
    if args.method == "UniGCNII":
        # Preserve the special optimizer defined by the repository trainer.
        return torch.optim.Adam(
            [
                {"params": model.reg_params, "weight_decay": 0.01},
                {"params": model.non_reg_params, "weight_decay": 5e-4},
            ],
            lr=0.01,
        )
    return torch.optim.Adam(model.parameters(), lr=float(args.lr), weight_decay=float(args.wd))


def train_loss(
    model: torch.nn.Module,
    data: Data,
    args: SimpleNamespace,
    train_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if args.method == "TMPHN":
        train_indices = torch.where(train_mask.detach().cpu())[0].numpy()
        data.target_idx = train_indices
        logits = extract_logits(model(data))
        return F.cross_entropy(logits, data.y[train_mask]), logits

    if args.method == "HJRL":
        node_logits, edge_logits = model(data)
        classification = F.cross_entropy(node_logits[train_mask], data.y[train_mask])
        if float(args.gamma) == 0.0:
            return classification, node_logits
        # This intentionally mirrors DHG-Bench's published training objective,
        # including its sigmoid-before-BCEWithLogits implementation detail.
        logged_nodes = F.log_softmax(node_logits, dim=1)
        recovered = torch.sigmoid(torch.mm(logged_nodes, edge_logits.t()))
        positive_weight = (
            float(data.H_ini.shape[0] * data.H_ini.shape[1]) - data.H_ini.sum()
        ) / data.H_ini.sum()
        if torch.isinf(positive_weight):
            positive_weight = torch.tensor(float(args.pos_weight_thresh), device=data.x.device)
        if args.sample_ratio:
            count = max(1, int(recovered.shape[0] * float(args.sample_ratio)))
            sampled = np.random.choice(recovered.shape[0], count, replace=False)
            reconstruction = F.binary_cross_entropy_with_logits(
                recovered[sampled], data.H_ini[sampled], pos_weight=positive_weight
            )
        else:
            reconstruction = F.binary_cross_entropy_with_logits(
                recovered, data.H_ini, pos_weight=positive_weight
            )
        return classification + float(args.gamma) * reconstruction, node_logits

    logits = extract_logits(model(data))
    return F.cross_entropy(logits[train_mask], data.y[train_mask]), logits


def state_to_cpu(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def prepare_model(data: Data, args: SimpleNamespace, device: torch.device) -> torch.nn.Module:
    model = parse_model(args, data)
    if args.method != "TMPHN":
        model = model.to(device)
    if args.method == "HyperGT":
        # HyperGT creates positional encoders lazily. Instantiate them before the
        # optimizer so their parameters are actually trainable.
        model.eval()
        with torch.no_grad():
            _ = model(data)
    return model


def train_one_split(
    data: Data,
    artifact: Mapping[str, Any],
    args: SimpleNamespace,
    split: int,
    device: torch.device,
    patience: int,
    log_every: int,
) -> Dict[str, Any]:
    set_seed(2026 + split)
    train_mask = artifact["train_masks"][split].bool().to(device)
    val_mask = artifact["val_masks"][split].bool().to(device)
    test_mask = artifact["test_masks"][split].bool().to(device)
    model = prepare_model(data, args, device)
    optimizer = optimizer_for(model, args)
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_val = -math.inf
    best_epoch = -1
    stale = 0
    started = time.perf_counter()

    for epoch in range(int(args.epochs)):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss, _ = train_loss(model, data, args, train_mask)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at epoch {epoch}: {float(loss)}")
        loss.backward()
        if bool(args.clip_grad):
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.clip_thresh))
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = forward_all(model, data, args.method)
            val = class_metrics(val_logits, data.y, val_mask, int(data.num_classes))
        if val["macro_f1"] > best_val:
            best_val = val["macro_f1"]
            best_epoch = epoch
            best_state = state_to_cpu(model)
            stale = 0
        else:
            stale += 1
        if log_every > 0 and (epoch == 0 or (epoch + 1) % log_every == 0):
            print(
                f"{args.method} split={split} epoch={epoch + 1}/{args.epochs} "
                f"loss={float(loss):.5f} val_f1={val['macro_f1']:.5f}",
                flush=True,
            )
        if patience > 0 and stale >= patience:
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a validation checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_logits = forward_all(model, data, args.method)
        test = class_metrics(test_logits, data.y, test_mask, int(data.num_classes))
    row = {
        "split": split,
        "best_epoch": best_epoch,
        "epochs_ran": epoch + 1,
        "best_val_macro_f1": best_val,
        "test_accuracy": test["accuracy"],
        "test_macro_f1": test["macro_f1"],
        "seconds": time.perf_counter() - started,
    }
    del optimizer, model, best_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return row


def aggregate(rows: Sequence[Mapping[str, Any]], key: str) -> Dict[str, float]:
    values = np.asarray([float(row[key]) for row in rows], dtype=float)
    return {"mean": float(values.mean()), "std": float(values.std(ddof=0))}


def run_method(args: argparse.Namespace) -> int:
    method = validate_method(args.method)
    output_dir = Path(args.output_dir).resolve()
    output_path = output_dir / "methods" / f"{method}.json"
    artifact_path = Path(args.artifact).resolve()
    payload: Dict[str, Any] = {
        "method": method,
        "display_name": DISPLAY_NAMES.get(method, method),
        "status": "running",
        "artifact": str(artifact_path),
        "started_at_unix": time.time(),
    }
    json_dump(output_path, payload)
    try:
        artifact = load_artifact(artifact_path)
        device = resolve_device(args.device)
        config, config_source = load_method_config(method)
        repository_epochs = int(config.get("epochs", args.epochs))
        # Never give a baseline more epochs than the proposed method's common
        # budget, while respecting a repository recommendation that is smaller.
        epochs = 2 if args.smoke else min(int(args.epochs), repository_epochs)
        split_count = 1 if args.smoke else int(args.num_splits)
        available_splits = int(artifact["train_masks"].shape[0])
        if split_count < 1 or split_count > available_splits:
            raise ValueError(f"Requested {split_count} splits; artifact has {available_splits}.")
        model_args = make_args(method, config, device, epochs)
        set_seed(2026)
        data = make_data(artifact)
        data, preprocessing_seconds = preprocess_data(data, model_args, output_dir)
        data = data.to(device)
        rows: List[Dict[str, Any]] = []
        for split in range(split_count):
            row = train_one_split(
                data,
                artifact,
                model_args,
                split,
                device,
                int(args.patience),
                int(args.log_every),
            )
            rows.append(row)
            payload.update(
                {
                    "status": "running",
                    "device": str(device),
                    "smoke": bool(args.smoke),
                    "config_source": config_source,
                    "repository_config": config,
                    "training_protocol": {
                        "seed_per_split": "2026 + split",
                        "split_count": split_count,
                        "max_epochs": epochs,
                        "common_epoch_cap": int(args.epochs),
                        "repository_recommended_epochs": repository_epochs,
                        "patience": int(args.patience),
                        "selection_metric": "validation_macro_f1",
                        "test_usage": "once_after_checkpoint_selection",
                    },
                    "preprocessing_seconds": preprocessing_seconds,
                    "splits": rows,
                }
            )
            json_dump(output_path, payload)
        payload.update(
            {
                "status": "success",
                "aggregate": {
                    "test_accuracy": aggregate(rows, "test_accuracy"),
                    "test_macro_f1": aggregate(rows, "test_macro_f1"),
                    "seconds": aggregate(rows, "seconds"),
                },
                "completed_at_unix": time.time(),
            }
        )
        json_dump(output_path, payload)
        print(json.dumps(payload["aggregate"], ensure_ascii=False, indent=2))
        print(f"result={output_path}")
        return 0
    except Exception as exc:
        payload.update(
            {
                "status": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "completed_at_unix": time.time(),
            }
        )
        json_dump(output_path, payload)
        traceback.print_exc()
        print(f"failure_record={output_path}")
        return 1


def run_all(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir).resolve()
    selected = METHODS if not args.methods else tuple(validate_method(x) for x in args.methods.split(","))
    statuses: List[Dict[str, Any]] = []
    for index, method in enumerate(selected, start=1):
        print(f"\n===== [{index}/{len(selected)}] {method} =====", flush=True)
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "run",
            "--method",
            method,
            "--artifact",
            str(Path(args.artifact).resolve()),
            "--output-dir",
            str(output_dir),
            "--device",
            args.device,
            "--num-splits",
            str(args.num_splits),
            "--epochs",
            str(args.epochs),
            "--patience",
            str(args.patience),
            "--log-every",
            str(args.log_every),
        ]
        if args.smoke:
            command.append("--smoke")
        started = time.perf_counter()
        completed = subprocess.run(command, cwd=str(ROOT), check=False)
        statuses.append(
            {"method": method, "returncode": completed.returncode, "seconds": time.perf_counter() - started}
        )
        json_dump(output_dir / ("smoke_status.json" if args.smoke else "run_status.json"), {"runs": statuses})
    if not args.smoke:
        report_args = argparse.Namespace(output_dir=str(output_dir), proposed=args.proposed)
        build_report(report_args)
    failures = sum(row["returncode"] != 0 for row in statuses)
    print(f"completed={len(statuses)} failures={failures}")
    return 0 if failures == 0 else 2


def paired_comparison(
    proposed_rows: Sequence[Mapping[str, Any]], baseline_rows: Sequence[Mapping[str, Any]], key: str
) -> Dict[str, Any]:
    proposed_by_split = {int(row["split"]): float(row[key]) for row in proposed_rows}
    baseline_by_split = {int(row["split"]): float(row[key]) for row in baseline_rows}
    shared = sorted(set(proposed_by_split).intersection(baseline_by_split))
    deltas = np.asarray([proposed_by_split[i] - baseline_by_split[i] for i in shared], dtype=float)
    if len(deltas) >= 2 and not np.allclose(deltas, deltas[0]):
        p_value = float(stats.ttest_1samp(deltas, popmean=0.0).pvalue)
    elif len(deltas) >= 2 and deltas[0] == 0:
        p_value = 1.0
    else:
        p_value = 0.0 if len(deltas) >= 2 else float("nan")
    return {
        "shared_splits": shared,
        "mean_delta_proposed_minus_baseline": float(deltas.mean()),
        "std_delta": float(deltas.std(ddof=0)),
        "proposed_wins": int((deltas > 0).sum()),
        "ties": int((deltas == 0).sum()),
        "baseline_wins": int((deltas < 0).sum()),
        "paired_t_test_p_value": p_value,
    }


def build_report(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir).resolve()
    proposed_path = Path(args.proposed).resolve()
    frozen = json.loads(proposed_path.read_text(encoding="utf-8"))
    proposed = frozen["proposed"]
    existing_hgnn = frozen["baseline"]
    rows: List[Dict[str, Any]] = []
    failures: List[Dict[str, str]] = []

    def append_success(name: str, result: Mapping[str, Any], source: str) -> None:
        comparison_f1 = paired_comparison(proposed["splits"], result["splits"], "test_macro_f1")
        comparison_acc = paired_comparison(proposed["splits"], result["splits"], "test_accuracy")
        rows.append(
            {
                "method": name,
                "source": source,
                "test_accuracy_mean": result["aggregate"]["test_accuracy"]["mean"],
                "test_accuracy_std": result["aggregate"]["test_accuracy"]["std"],
                "test_macro_f1_mean": result["aggregate"]["test_macro_f1"]["mean"],
                "test_macro_f1_std": result["aggregate"]["test_macro_f1"]["std"],
                "delta_accuracy_proposed_minus_method": comparison_acc[
                    "mean_delta_proposed_minus_baseline"
                ],
                "delta_macro_f1_proposed_minus_method": comparison_f1[
                    "mean_delta_proposed_minus_baseline"
                ],
                "macro_f1_proposed_wins": comparison_f1["proposed_wins"],
                "macro_f1_paired_t_p": comparison_f1["paired_t_test_p_value"],
            }
        )

    append_success("HGNN", existing_hgnn, "frozen_original_comparison")
    for method in METHODS:
        path = output_dir / "methods" / f"{method}.json"
        if not path.exists():
            failures.append({"method": method, "reason": "not_run"})
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("status") != "success" or result.get("smoke"):
            failures.append(
                {
                    "method": method,
                    "reason": str(result.get("error", result.get("status", "unknown"))),
                }
            )
            continue
        append_success(DISPLAY_NAMES.get(method, method), result, result["config_source"])

    rows.append(
        {
            "method": proposed["method"],
            "source": "frozen_proposed_comparison",
            "test_accuracy_mean": proposed["aggregate"]["test_accuracy"]["mean"],
            "test_accuracy_std": proposed["aggregate"]["test_accuracy"]["std"],
            "test_macro_f1_mean": proposed["aggregate"]["test_macro_f1"]["mean"],
            "test_macro_f1_std": proposed["aggregate"]["test_macro_f1"]["std"],
            "delta_accuracy_proposed_minus_method": 0.0,
            "delta_macro_f1_proposed_minus_method": 0.0,
            "macro_f1_proposed_wins": 0,
            "macro_f1_paired_t_p": 1.0,
        }
    )
    rows.sort(key=lambda item: float(item["test_macro_f1_mean"]), reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["macro_f1_rank"] = rank
    split_protocol = frozen.get("split_protocol", {})
    split_counts = [
        int(split_protocol.get("train", 0)),
        int(split_protocol.get("validation", 0)),
        int(split_protocol.get("test", 0)),
    ]
    payload = {
        "dataset": frozen.get("dataset", "cora_text"),
        "artifact_id": frozen.get("artifact_id"),
        "comparison_protocol": {
            "same_features_structure_labels": True,
            "same_ten_masks": True,
            "train_val_test_counts_per_split": split_counts,
            "selection_metric": "validation_macro_f1",
            "test_usage": "once_after_checkpoint_selection",
        },
        "successful_methods_including_hgnn_and_proposed": len(rows),
        "failed_or_not_run": failures,
        "ranking": rows,
    }
    json_dump(output_dir / "comparison_summary.json", payload)

    lines = [
        f"# {frozen.get('dataset', 'Cora')}: all DHG-Bench baselines vs proposed method",
        "",
        "| Rank | Method | Accuracy | Macro-F1 | Proposed − method F1 | Proposed wins | paired p |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['macro_f1_rank']} | {row['method']} | "
            f"{row['test_accuracy_mean']:.4f} ± {row['test_accuracy_std']:.4f} | "
            f"{row['test_macro_f1_mean']:.4f} ± {row['test_macro_f1_std']:.4f} | "
            f"{row['delta_macro_f1_proposed_minus_method']:+.4f} | "
            f"{row['macro_f1_proposed_wins']}/10 | {row['macro_f1_paired_t_p']:.4g} |"
        )
    if failures:
        lines.extend(["", "## Failed or not run", ""])
        lines.extend(f"- {item['method']}: {item['reason']}" for item in failures)
    markdown_path = output_dir / "comparison_summary.md"
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"summary_json={output_dir / 'comparison_summary.json'}")
    print(f"summary_markdown={markdown_path}")
    return 0


def list_methods(_: argparse.Namespace) -> int:
    for index, method in enumerate(METHODS, start=1):
        config, source = load_method_config(method)
        print(f"{index:2d}. {DISPLAY_NAMES.get(method, method):20s} [{source}] epochs_in_yaml={config.get('epochs', 'n/a')}")
    print(f"total_other_baselines={len(METHODS)}")
    return 0


def add_shared_run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--artifact", default=str(DEFAULT_ARTIFACT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-splits", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--smoke", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    list_parser = subparsers.add_parser("list", help="List every non-HGNN baseline")
    list_parser.set_defaults(func=list_methods)

    run_parser = subparsers.add_parser("run", help="Run one baseline")
    run_parser.add_argument("--method", required=True)
    add_shared_run_arguments(run_parser)
    run_parser.set_defaults(func=run_method)

    all_parser = subparsers.add_parser("run-all", help="Run baselines in isolated subprocesses")
    add_shared_run_arguments(all_parser)
    all_parser.add_argument("--methods", default=None, help="Optional comma-separated subset")
    all_parser.add_argument("--proposed", default=str(DEFAULT_PROPOSED))
    all_parser.set_defaults(func=run_all)

    report_parser = subparsers.add_parser("report", help="Rebuild the comparison report")
    report_parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    report_parser.add_argument("--proposed", default=str(DEFAULT_PROPOSED))
    report_parser.set_defaults(func=build_report)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
