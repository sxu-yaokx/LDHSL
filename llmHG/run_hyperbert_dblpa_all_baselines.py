"""Run the 23 DHG-Bench node baselines on the HyperBERT DBLP-A artifact.

The prepared artifact supplies the exact node features, original hypergraph,
labels, and train/validation/test masks used by the proposed method. HGNN is
read from that method's paired comparison; this runner trains the other 23
registered node classifiers without editing their implementations.

Examples:
  python llmHG/run_hyperbert_dblpa_all_baselines.py list
  python llmHG/run_hyperbert_dblpa_all_baselines.py run --method HCHA --smoke
  python llmHG/run_hyperbert_dblpa_all_baselines.py run-all --device cuda:0
  python llmHG/run_hyperbert_dblpa_all_baselines.py report --proposed PATH
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmHG import run_cora_all_baselines as base  # noqa: E402


DATASET_NAME = "hyperbert_dblpa"
DEFAULT_ARTIFACT = ROOT / "outputs/hyperbert_dblpa_llm_sr_hgnn/prepared_dataset.pt"
DEFAULT_PROPOSED = ROOT / "outputs/hyperbert_dblpa_llm_sr_hgnn/comparison.json"
DEFAULT_HGNN_BASELINE = ROOT / "outputs/hyperbert_dblpa_llm_sr_hgnn/hgnn_baseline.json"
DEFAULT_OUTPUT_DIR = ROOT / "outputs/hyperbert_dblpa_all_baselines"
METHODS = base.METHODS
DISPLAY_NAMES = base.DISPLAY_NAMES
BASE_MAKE_ARGS = base.make_args
SEED = 2026


def load_method_config(method: str) -> Tuple[Dict[str, Any], str]:
    """Prefer an exact DBLP-A section; otherwise use the repository default."""

    config_path = base.DHGBENCH / "lib_yamls/node_yamls" / f"config_{method.lower()}.yaml"
    if not config_path.is_file():
        if method in {"CEGCN", "CEGAT"}:
            return dict(base.CEG_FALLBACK), "explicit_fallback_no_repository_yaml"
        raise FileNotFoundError(f"No repository configuration for {method}: {config_path}")
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("default"), dict):
        raise ValueError(f"Malformed method configuration: {config_path}")
    if "hyperbert_dblpa" in payload:
        section = "hyperbert_dblpa"
    elif "dblp_a" in payload:
        section = "dblp_a"
    else:
        section = "default"
    config = payload[section]
    if not isinstance(config, dict):
        raise ValueError(f"Malformed {section} configuration: {config_path}")
    return dict(config), f"repository_{section}_yaml"


def make_args(
    method: str,
    config: Mapping[str, Any],
    device: torch.device,
    epochs: int,
    artifact_id: str,
) -> SimpleNamespace:
    args = BASE_MAKE_ARGS(method, config, device, epochs)
    # EHNN's preprocessing cache is named from dname. Include the artifact ID
    # so a later preparation cannot silently reuse an earlier graph's cache.
    args.dname = f"{DATASET_NAME}_{artifact_id}"
    return args


def train_one_split_accuracy(
    data: Any,
    artifact: Mapping[str, Any],
    args: SimpleNamespace,
    split: int,
    device: torch.device,
    patience: int,
    log_every: int,
) -> Dict[str, Any]:
    """Select on validation Accuracy, breaking ties with validation Macro-F1."""

    seed = SEED + split
    base.set_seed(seed)
    train_mask = artifact["train_masks"][split].bool().to(device)
    val_mask = artifact["val_masks"][split].bool().to(device)
    test_mask = artifact["test_masks"][split].bool().to(device)
    model = base.prepare_model(data, args, device)
    # The repository's node-classification trainer resets every fresh model.
    model.reset_parameters()
    optimizer = base.optimizer_for(model, args)
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_score = (-math.inf, -math.inf)
    best_epoch = -1
    stale = 0
    started = time.perf_counter()

    for epoch in range(int(args.epochs)):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss, _ = base.train_loss(model, data, args, train_mask)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"Non-finite training loss at epoch {epoch}: {float(loss)}")
        loss.backward()
        if bool(args.clip_grad):
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.clip_thresh))
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = base.forward_all(model, data, args.method)
            val = base.class_metrics(val_logits, data.y, val_mask, int(data.num_classes))
        score = (float(val["accuracy"]), float(val["macro_f1"]))
        if not all(math.isfinite(value) for value in score):
            raise FloatingPointError(f"Non-finite validation metric at epoch {epoch}: {score}")
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = base.state_to_cpu(model)
            stale = 0
        else:
            stale += 1
        if log_every > 0 and (epoch == 0 or (epoch + 1) % log_every == 0):
            print(
                f"{args.method} split={split} epoch={epoch + 1}/{args.epochs} "
                f"loss={float(loss):.5f} val_acc={score[0]:.5f} val_f1={score[1]:.5f}",
                flush=True,
            )
        if patience > 0 and stale >= patience:
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a validation checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_logits = base.forward_all(model, data, args.method)
        test = base.class_metrics(test_logits, data.y, test_mask, int(data.num_classes))
    row = {
        "split": split,
        "seed": seed,
        "best_epoch": best_epoch,
        "epochs_ran": epoch + 1,
        "best_val_accuracy": best_score[0],
        "best_val_macro_f1": best_score[1],
        "test_accuracy": test["accuracy"],
        "test_macro_f1": test["macro_f1"],
        "seconds": time.perf_counter() - started,
    }
    del optimizer, model, best_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return row


def configure_base(artifact_id: str) -> None:
    def make_args_for_artifact(
        method: str, config: Mapping[str, Any], device: torch.device, epochs: int
    ) -> SimpleNamespace:
        return make_args(method, config, device, epochs, artifact_id)

    base.load_method_config = load_method_config
    base.make_args = make_args_for_artifact
    base.train_one_split = train_one_split_accuracy


def mask_sha256(artifact: Mapping[str, Any]) -> str:
    digest = hashlib.sha256()
    for key in ("train_masks", "val_masks", "test_masks"):
        tensor = torch.as_tensor(artifact[key]).to(torch.uint8).contiguous().cpu()
        digest.update(key.encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def load_checked_artifact(path: Path) -> Dict[str, Any]:
    artifact = base.load_artifact(path)
    if not artifact.get("artifact_id"):
        raise ValueError("Prepared artifact has no artifact_id.")
    masks = [torch.as_tensor(artifact[key]) for key in ("train_masks", "val_masks", "test_masks")]
    if any(mask.ndim != 2 for mask in masks) or not (masks[0].shape == masks[1].shape == masks[2].shape):
        raise ValueError("Train/validation/test masks must have equal [splits, nodes] shape.")
    if masks[0].shape[0] == 0:
        raise ValueError("Prepared artifact has no splits.")
    train, val, test = (mask.bool() for mask in masks)
    if bool(((train & val) | (train & test) | (val & test)).any()):
        raise ValueError("Train/validation/test masks overlap.")
    if any(not bool(mask.any(dim=1).all()) for mask in (train, val, test)):
        raise ValueError("Each split must have nonempty train, validation, and test masks.")
    return artifact


def run_method(args: argparse.Namespace) -> int:
    artifact = load_checked_artifact(Path(args.artifact).resolve())
    expected_id = str(artifact["artifact_id"])
    dataset = str(artifact.get("dataset", DATASET_NAME))
    if args.num_splits is None:
        args.num_splits = int(artifact["train_masks"].shape[0])
    masks_hash = mask_sha256(artifact)
    del artifact
    configure_base(expected_id)
    result = int(base.run_method(args))
    path = Path(args.output_dir).resolve() / "methods" / f"{base.validate_method(args.method)}.json"
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload.update({
            "dataset": dataset,
            "artifact_id": expected_id,
            "mask_sha256": masks_hash,
        })
        protocol = payload.get("training_protocol")
        if isinstance(protocol, dict):
            protocol.update({
                "seed_per_split": "2026 + split",
                "selection_metric": "validation_accuracy_then_macro_f1",
                "model_reset_before_each_split": True,
                "test_usage": "once_after_checkpoint_selection",
            })
        base.json_dump(path, payload)
    return result


def run_all(args: argparse.Namespace) -> int:
    artifact_path = Path(args.artifact).resolve()
    artifact = load_checked_artifact(artifact_path)
    artifact_id = str(artifact["artifact_id"])
    split_count = int(artifact["train_masks"].shape[0]) if args.num_splits is None else int(args.num_splits)
    del artifact
    output_dir = Path(args.output_dir).resolve()
    selected = METHODS if not args.methods else tuple(
        base.validate_method(item.strip()) for item in args.methods.split(",") if item.strip()
    )
    if not selected:
        raise ValueError("--methods selected no methods.")
    statuses = []
    for index, method in enumerate(selected, start=1):
        print(f"\n===== [{index}/{len(selected)}] {method} =====", flush=True)
        command = [
            sys.executable, str(Path(__file__).resolve()), "run",
            "--method", method,
            "--artifact", str(artifact_path),
            "--output-dir", str(output_dir),
            "--device", args.device,
            "--num-splits", str(split_count),
            "--epochs", str(args.epochs),
            "--patience", str(args.patience),
            "--log-every", str(args.log_every),
        ]
        if args.smoke:
            command.append("--smoke")
        started = time.perf_counter()
        completed = subprocess.run(command, cwd=str(ROOT), check=False)
        statuses.append({
            "method": method,
            "returncode": completed.returncode,
            "seconds": time.perf_counter() - started,
        })
        base.json_dump(
            output_dir / ("smoke_status.json" if args.smoke else "run_status.json"),
            {"dataset": DATASET_NAME, "artifact_id": artifact_id, "runs": statuses},
        )
    if not args.smoke and not args.skip_report:
        build_report(argparse.Namespace(
            artifact=str(artifact_path), output_dir=str(output_dir),
            proposed=args.proposed, hgnn_baseline=args.hgnn_baseline,
        ))
    failures = sum(row["returncode"] != 0 for row in statuses)
    print(f"completed={len(statuses)} failures={failures}")
    return 0 if failures == 0 else 2


def _metric_summary(result: Mapping[str, Any], metric: str) -> Tuple[float, float]:
    aggregate = result["aggregate"][metric]
    return float(aggregate["mean"]), float(aggregate["std"])


def build_report(args: argparse.Namespace) -> int:
    artifact_path = Path(args.artifact).resolve()
    artifact = load_checked_artifact(artifact_path)
    artifact_id = str(artifact["artifact_id"])
    mask_hash = mask_sha256(artifact)
    artifact_mask_hash = str(artifact.get("masks_sha256", ""))
    dataset = str(artifact.get("dataset", DATASET_NAME))
    available_splits = int(artifact["train_masks"].shape[0])
    del artifact
    output_dir = Path(args.output_dir).resolve()
    proposed_path = Path(args.proposed).resolve()
    proposed_payload: Optional[Dict[str, Any]] = None
    proposed: Optional[Mapping[str, Any]] = None
    rows = []
    failures = []
    if proposed_path.is_file():
        proposed_payload = json.loads(proposed_path.read_text(encoding="utf-8"))
        if str(proposed_payload.get("artifact_id")) != artifact_id:
            raise ValueError("Proposed comparison artifact_id differs from the baseline artifact.")
        if not isinstance(proposed_payload.get("proposed"), dict):
            raise ValueError("Proposed comparison has no proposed result block.")
        proposed = proposed_payload["proposed"]
        proposed_splits = [int(item["split"]) for item in proposed["splits"]]
        if proposed_splits != list(range(available_splits)):
            raise ValueError("Proposed result must contain every split in the artifact.")

    def add_row(name: str, result: Mapping[str, Any], source: str) -> None:
        split_ids = [int(item["split"]) for item in result["splits"]]
        if split_ids != list(range(available_splits)):
            raise ValueError(f"{name} must contain every split in the artifact in order.")
        accuracy_mean, accuracy_std = _metric_summary(result, "test_accuracy")
        f1_mean, f1_std = _metric_summary(result, "test_macro_f1")
        row: Dict[str, Any] = {
            "method": name,
            "source": source,
            "test_accuracy_mean": accuracy_mean,
            "test_accuracy_std": accuracy_std,
            "test_macro_f1_mean": f1_mean,
            "test_macro_f1_std": f1_std,
        }
        if proposed is not None:
            expected_splits = {int(item["split"]) for item in proposed["splits"]}
            result_splits = {int(item["split"]) for item in result["splits"]}
            if result_splits != expected_splits:
                raise ValueError(f"{name} split IDs do not match proposed method.")
            paired_acc = base.paired_comparison(proposed["splits"], result["splits"], "test_accuracy")
            paired_f1 = base.paired_comparison(proposed["splits"], result["splits"], "test_macro_f1")
            row.update({
                "accuracy_delta_proposed_minus_method": paired_acc["mean_delta_proposed_minus_baseline"],
                "macro_f1_delta_proposed_minus_method": paired_f1["mean_delta_proposed_minus_baseline"],
                "accuracy_wins": paired_acc["proposed_wins"],
                "accuracy_ties": paired_acc["ties"],
                "accuracy_losses": paired_acc["baseline_wins"],
                "accuracy_paired_t_p": paired_acc["paired_t_test_p_value"],
            })
        rows.append(row)

    if proposed_payload is not None and isinstance(proposed_payload.get("baseline"), dict):
        add_row("HGNN", proposed_payload["baseline"], "paired_original_hgnn")
    elif Path(args.hgnn_baseline).is_file():
        hgnn = json.loads(Path(args.hgnn_baseline).read_text(encoding="utf-8"))
        if (str(hgnn.get("artifact_id")) != artifact_id
                or str(hgnn.get("masks_sha256")) != artifact_mask_hash):
            failures.append({"method": "HGNN", "reason": "artifact_or_masks_mismatch"})
        elif [int(row["split"]) for row in hgnn["splits"]] != list(range(available_splits)):
            failures.append({"method": "HGNN", "reason": "split_ids_mismatch"})
        else:
            add_row("HGNN", hgnn, "untouched_repository_hgnn")
    else:
        failures.append({"method": "HGNN", "reason": "not_run"})
    for method in METHODS:
        path = output_dir / "methods" / f"{method}.json"
        if not path.is_file():
            failures.append({"method": method, "reason": "not_run"})
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("status") != "success" or result.get("smoke"):
            failures.append({"method": method, "reason": str(result.get("error", result.get("status")))})
            continue
        if str(result.get("artifact_id")) != artifact_id or result.get("mask_sha256") != mask_hash:
            failures.append({"method": method, "reason": "artifact_or_masks_mismatch"})
            continue
        protocol = result.get("training_protocol", {})
        if (protocol.get("selection_metric") != "validation_accuracy_then_macro_f1"
                or protocol.get("model_reset_before_each_split") is not True):
            failures.append({"method": method, "reason": "training_protocol_mismatch"})
            continue
        try:
            add_row(DISPLAY_NAMES.get(method, method), result, str(result["config_source"]))
        except (KeyError, TypeError, ValueError) as exc:
            failures.append({"method": method, "reason": str(exc)})
    if proposed is not None:
        add_row(str(proposed.get("method", "proposed")), proposed, "proposed_method")
    rows.sort(key=lambda row: row["test_accuracy_mean"], reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["accuracy_rank"] = rank

    payload = {
        "dataset": dataset,
        "artifact_id": artifact_id,
        "artifact": str(artifact_path),
        "mask_sha256": mask_hash,
        "artifact_masks_sha256": artifact_mask_hash,
        "ranking_metric": "mean_test_accuracy",
        "comparison_protocol": {
            "same_artifact_and_masks": True,
            "seed_per_split": "2026 + split",
            "selection_metric": "validation_accuracy_then_macro_f1",
            "test_usage": "once_after_checkpoint_selection",
            "split_count": available_splits,
            "baseline_config_rule": "exact HyperBERT DBLP-A YAML section if present, otherwise repository default",
        },
        "proposed_result": str(proposed_path) if proposed is not None else None,
        "successful_methods_including_hgnn_and_proposed": len(rows),
        "failed_or_not_run": failures,
        "ranking": rows,
    }
    base.json_dump(output_dir / "comparison_summary.json", payload)

    lines = [
        "# HyperBERT DBLP-A: baseline comparison",
        "",
        f"Artifact: `{artifact_id}`; runner masks SHA-256: `{mask_hash}`; "
        f"prepared-artifact masks SHA-256: `{artifact_mask_hash}`.",
        "",
    ]
    if proposed is None:
        lines.extend(["Proposed comparison is not available yet; this table contains completed baselines.", ""])
    lines.extend([
        "| Accuracy rank | Method | Accuracy | Macro-F1 | Proposed - method Acc | W/T/L | paired p |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ])
    for row in rows:
        delta = row.get("accuracy_delta_proposed_minus_method")
        prefix = (
            f"| {row['accuracy_rank']} | {row['method']} | "
            f"{row['test_accuracy_mean']:.6f} ± {row['test_accuracy_std']:.6f} | "
            f"{row['test_macro_f1_mean']:.6f} ± {row['test_macro_f1_std']:.6f} | "
        )
        if delta is None:
            lines.append(prefix + "— | — | — |")
        else:
            wl = f"{row['accuracy_wins']}/{row['accuracy_ties']}/{row['accuracy_losses']}"
            lines.append(prefix + f"{delta:+.6f} | {wl} | {row['accuracy_paired_t_p']:.4g} |")
    if failures:
        lines.extend(["", "## Failed or not run", ""])
        lines.extend(f"- {item['method']}: {item['reason']}" for item in failures)
    markdown = output_dir / "comparison_summary.md"
    markdown.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"summary_json={output_dir / 'comparison_summary.json'}")
    print(f"summary_markdown={markdown}")
    return 0


def list_methods(_: argparse.Namespace) -> int:
    for index, method in enumerate(METHODS, start=1):
        config, source = load_method_config(method)
        print(f"{index:2d}. {DISPLAY_NAMES.get(method, method):20s} [{source}] epochs_in_yaml={config.get('epochs', 'n/a')}")
    print(f"total_other_baselines={len(METHODS)}")
    return 0


def add_shared_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--artifact", default=str(DEFAULT_ARTIFACT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-splits", type=int, default=None, help="Default: all artifact splits")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--log-every", type=int, default=30)
    parser.add_argument("--smoke", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list", help="List the 23 non-HGNN node baselines")
    listing.set_defaults(func=list_methods)

    run = sub.add_parser("run", help="Run one method")
    run.add_argument("--method", required=True)
    add_shared_arguments(run)
    run.set_defaults(func=run_method)

    all_methods = sub.add_parser("run-all", help="Run all methods as isolated subprocesses")
    add_shared_arguments(all_methods)
    all_methods.add_argument("--methods", default=None, help="Optional comma-separated method subset")
    all_methods.add_argument("--proposed", default=str(DEFAULT_PROPOSED))
    all_methods.add_argument("--hgnn-baseline", default=str(DEFAULT_HGNN_BASELINE))
    all_methods.add_argument("--skip-report", action="store_true")
    all_methods.set_defaults(func=run_all)

    report = sub.add_parser("report", help="Write comparison JSON and Markdown")
    report.add_argument("--artifact", default=str(DEFAULT_ARTIFACT))
    report.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    report.add_argument("--proposed", default=str(DEFAULT_PROPOSED))
    report.add_argument("--hgnn-baseline", default=str(DEFAULT_HGNN_BASELINE))
    report.set_defaults(func=build_report)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
