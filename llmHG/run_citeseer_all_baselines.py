r"""Run every DHG-Bench node-classification baseline on official CiteSeer.

This adapter intentionally leaves every baseline implementation untouched.  It
uses the exact artifact produced by ``citeseer_notext_llm_sr_hgnn.py`` (official
Planetoid split, no title or abstract), selects checkpoints by validation
Accuracy and then validation Macro-F1, and reads the test mask only after model
selection.

Examples (PowerShell or cmd.exe):
  D:\\anaconda3\\python.exe llmHG\\run_citeseer_all_baselines.py list
  D:\\anaconda3\\python.exe llmHG\\run_citeseer_all_baselines.py run --method HCHA --smoke
  D:\\anaconda3\\python.exe llmHG\\run_citeseer_all_baselines.py run --method TMPHN --split-indices 3,4 --output-dir outputs\\tmphn_shard_34
  D:\\anaconda3\\python.exe llmHG\\run_citeseer_all_baselines.py merge-shards --method TMPHN --source-json outputs\\tmphn_shard_01\\methods\\TMPHN.json,outputs\\tmphn_shard_34\\methods\\TMPHN.json --output-dir outputs\\citeseer_notext_all_baselines
  D:\\anaconda3\\python.exe llmHG\\run_citeseer_all_baselines.py run-all --skip-report
  D:\\anaconda3\\python.exe llmHG\\run_citeseer_all_baselines.py report
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Mapping, Optional, Tuple

import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmHG import run_cora_all_baselines as base  # noqa: E402


DATASET_NAME = "citeseer_official_no_raw_text"
DEFAULT_ARTIFACT = (
    ROOT / "outputs/citeseer_notext_llm_sr_hgnn/citeseer_notext_artifact.pt"
)
DEFAULT_PROPOSED = (
    ROOT / "outputs/citeseer_notext_llm_sr_hgnn/citeseer_notext_comparison.json"
)
DEFAULT_OUTPUT_DIR = ROOT / "outputs/citeseer_notext_all_baselines"
METHODS = base.METHODS
DISPLAY_NAMES = base.DISPLAY_NAMES
BASE_MAKE_ARGS = base.make_args
BASE_LOAD_ARTIFACT = base.load_artifact

# ``base.run_method`` always enumerates local split positions from zero. A
# shard keeps a compact view of the selected masks while this tuple preserves
# the corresponding official split numbers for seeding and result rows.
_ACTIVE_SPLIT_INDICES: Optional[Tuple[int, ...]] = None


def parse_split_indices(value: Optional[str]) -> Optional[Tuple[int, ...]]:
    if value is None:
        return None
    pieces = [piece.strip() for piece in value.split(",") if piece.strip()]
    if not pieces:
        raise ValueError("--split-indices must contain at least one integer.")
    try:
        indices = tuple(int(piece) for piece in pieces)
    except ValueError as exc:
        raise ValueError("--split-indices must be a comma-separated integer list.") from exc
    if any(index < 0 for index in indices):
        raise ValueError("--split-indices cannot contain negative values.")
    if len(set(indices)) != len(indices):
        raise ValueError("--split-indices cannot contain duplicates.")
    return indices


def load_artifact_for_selected_splits(path: Path) -> Dict[str, Any]:
    """Return the normal artifact, optionally with only a shard's masks."""

    artifact = BASE_LOAD_ARTIFACT(path)
    if _ACTIVE_SPLIT_INDICES is None:
        return artifact
    available = int(artifact["train_masks"].shape[0])
    invalid = [index for index in _ACTIVE_SPLIT_INDICES if index >= available]
    if invalid:
        raise ValueError(
            f"Requested split indices {invalid}; artifact has splits 0..{available - 1}."
        )
    selected = torch.as_tensor(_ACTIVE_SPLIT_INDICES, dtype=torch.long)
    sharded = dict(artifact)
    for key in ("train_masks", "val_masks", "test_masks"):
        sharded[key] = artifact[key].index_select(0, selected)
    return sharded


def load_method_config(method: str) -> Tuple[Dict[str, Any], str]:
    """Load only the repository's dataset-independent default configuration."""

    config_path = base.DHGBENCH / "lib_yamls/node_yamls" / f"config_{method.lower()}.yaml"
    if not config_path.exists():
        if method in {"CEGCN", "CEGAT"}:
            return dict(base.CEG_FALLBACK), "explicit_fallback_no_repository_yaml"
        raise FileNotFoundError(f"No configuration file for {method}: {config_path}")
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "default" not in payload:
        raise ValueError(f"Malformed method configuration: {config_path}")
    default = payload["default"]
    if not isinstance(default, dict):
        raise ValueError(f"The default configuration is not a mapping: {config_path}")
    return dict(default), "repository_default_yaml_no_citeseer_section"


def make_args(
    method: str,
    config: Mapping[str, Any],
    device: torch.device,
    epochs: int,
) -> SimpleNamespace:
    args = BASE_MAKE_ARGS(method, config, device, epochs)
    args.dname = "citeseer"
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
    """Train one model without consulting its test mask during selection."""

    original_split = (
        _ACTIVE_SPLIT_INDICES[split]
        if _ACTIVE_SPLIT_INDICES is not None
        else split
    )
    base.set_seed(2026 + original_split)
    train_mask = artifact["train_masks"][split].bool().to(device)
    val_mask = artifact["val_masks"][split].bool().to(device)
    test_mask = artifact["test_masks"][split].bool().to(device)
    model = base.prepare_model(data, args, device)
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
        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite training loss at epoch {epoch}: {float(loss)}"
            )
        loss.backward()
        if bool(args.clip_grad):
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.clip_thresh))
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = base.forward_all(model, data, args.method)
            val = base.class_metrics(val_logits, data.y, val_mask, int(data.num_classes))
        score = (float(val["accuracy"]), float(val["macro_f1"]))
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = base.state_to_cpu(model)
            stale = 0
        else:
            stale += 1
        if log_every > 0 and (epoch == 0 or (epoch + 1) % log_every == 0):
            print(
                f"{args.method} split={original_split} epoch={epoch + 1}/{args.epochs} "
                f"loss={float(loss):.5f} val_acc={val['accuracy']:.5f} "
                f"val_f1={val['macro_f1']:.5f}",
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
        "split": original_split,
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


def configure_base() -> None:
    """Inject dataset/protocol adapters, not model changes, into the runner."""

    base.load_method_config = load_method_config
    base.load_artifact = load_artifact_for_selected_splits
    base.make_args = make_args
    base.train_one_split = train_one_split_accuracy


def run_method(args: argparse.Namespace) -> int:
    global _ACTIVE_SPLIT_INDICES
    selected = parse_split_indices(getattr(args, "split_indices", None))
    if selected is not None and bool(args.smoke):
        raise ValueError("--split-indices and --smoke cannot be used together.")
    _ACTIVE_SPLIT_INDICES = selected
    if selected is not None:
        # The base runner enumerates this compact mask view. The training
        # wrapper maps every local position back to its official index.
        args.num_splits = len(selected)
    configure_base()
    try:
        return_code = int(base.run_method(args))
        output_path = (
            Path(args.output_dir).resolve()
            / "methods"
            / f"{base.validate_method(args.method)}.json"
        )
        if output_path.is_file():
            payload = json.loads(output_path.read_text(encoding="utf-8"))
            payload["dataset"] = DATASET_NAME
            protocol = payload.get("training_protocol")
            if isinstance(protocol, dict):
                protocol["selection_metric"] = "validation_accuracy_then_macro_f1"
                if selected is not None:
                    protocol["split_indices"] = list(selected)
                    protocol["seed_per_split"] = "2026 + original split"
            try:
                artifact = base.load_artifact(Path(args.artifact).resolve())
                payload["artifact_id"] = artifact.get("artifact_id")
            except Exception:
                # Preserve the original failure record if artifact loading was the error.
                pass
            base.json_dump(output_path, payload)
        return return_code
    finally:
        _ACTIVE_SPLIT_INDICES = None


def _merge_signature(payload: Mapping[str, Any]) -> Dict[str, Any]:
    protocol = dict(payload.get("training_protocol") or {})
    protocol.pop("split_count", None)
    protocol.pop("split_indices", None)
    # A full run records ``split`` while a shard records ``original split``;
    # both mean the exact same seed rule after the mapping above.
    protocol.pop("seed_per_split", None)
    # ``base.run_method`` writes its generic label while it is still running;
    # this adapter actually uses the accuracy-first trainer in both cases.
    protocol["selection_metric"] = "validation_accuracy_then_macro_f1"
    return {
        "artifact": str(Path(str(payload.get("artifact", ""))).resolve()),
        "config_source": payload.get("config_source"),
        "repository_config": payload.get("repository_config"),
        "training_protocol": protocol,
    }


def merge_shards(args: argparse.Namespace) -> int:
    """Merge complete, non-overlapping official-split shards for one method."""

    method = base.validate_method(args.method)
    source_paths = [
        Path(piece.strip()).resolve()
        for piece in args.source_json.split(",")
        if piece.strip()
    ]
    if not source_paths:
        raise ValueError("--source-json must contain at least one JSON path.")

    payloads: list[Dict[str, Any]] = []
    for path in source_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Shard result does not exist: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") not in {"success", "running"}:
            raise ValueError(f"Shard is neither successful nor resumable: {path}")
        if payload.get("smoke"):
            raise ValueError(f"Smoke-test output cannot be merged: {path}")
        if payload.get("method") != method:
            raise ValueError(
                f"Shard method mismatch in {path}: {payload.get('method')!r} != {method!r}"
            )
        payloads.append(payload)

    artifact_ids = {
        str(payload["artifact_id"])
        for payload in payloads
        if payload.get("artifact_id") is not None
    }
    if len(artifact_ids) > 1:
        raise ValueError(f"Artifact ID mismatch across shards: {sorted(artifact_ids)}")
    expected_signature = _merge_signature(payloads[0])
    rows_by_split: Dict[int, Dict[str, Any]] = {}
    for path, payload in zip(source_paths, payloads):
        if _merge_signature(payload) != expected_signature:
            raise ValueError(f"Artifact or configuration mismatch in shard: {path}")
        rows = payload.get("splits")
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"Shard has no split rows: {path}")
        for row in rows:
            split = int(row["split"])
            if split in rows_by_split:
                raise ValueError(f"Duplicate official split {split} in shard: {path}")
            rows_by_split[split] = dict(row)

    expected_splits = set(range(10))
    actual_splits = set(rows_by_split)
    if actual_splits != expected_splits:
        missing = sorted(expected_splits - actual_splits)
        extra = sorted(actual_splits - expected_splits)
        raise ValueError(
            f"Merged shards must contain exactly splits 0..9; missing={missing}, extra={extra}."
        )

    rows = [rows_by_split[index] for index in range(10)]
    merged = copy.deepcopy(payloads[0])
    if artifact_ids:
        merged["artifact_id"] = next(iter(artifact_ids))
    merged.update(
        {
            "status": "success",
            "splits": rows,
            "aggregate": {
                "test_accuracy": base.aggregate(rows, "test_accuracy"),
                "test_macro_f1": base.aggregate(rows, "test_macro_f1"),
                "seconds": base.aggregate(rows, "seconds"),
            },
            "preprocessing_seconds": sum(
                float(payload.get("preprocessing_seconds", 0.0)) for payload in payloads
            ),
            "started_at_unix": min(
                float(payload.get("started_at_unix", math.inf)) for payload in payloads
            ),
            "completed_at_unix": max(
                float(payload.get("completed_at_unix", 0.0)) for payload in payloads
            ),
            "merged_from_shards": [str(path) for path in source_paths],
        }
    )
    protocol = merged.get("training_protocol")
    if isinstance(protocol, dict):
        protocol["split_count"] = 10
        protocol["split_indices"] = list(range(10))
        protocol["seed_per_split"] = "2026 + original split"
        protocol["selection_metric"] = "validation_accuracy_then_macro_f1"
    output_path = Path(args.output_dir).resolve() / "methods" / f"{method}.json"
    base.json_dump(output_path, merged)
    print(json.dumps(merged["aggregate"], ensure_ascii=False, indent=2))
    print(f"result={output_path}")
    return 0


def run_all(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir).resolve()
    selected = METHODS if not args.methods else tuple(
        base.validate_method(item.strip())
        for item in args.methods.split(",")
        if item.strip()
    )
    statuses = []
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
            {
                "method": method,
                "returncode": completed.returncode,
                "seconds": time.perf_counter() - started,
            }
        )
        base.json_dump(
            output_dir / ("smoke_status.json" if args.smoke else "run_status.json"),
            {"dataset": DATASET_NAME, "runs": statuses},
        )
    if not args.smoke and not args.skip_report:
        build_report(argparse.Namespace(output_dir=str(output_dir), proposed=args.proposed))
    failures = sum(row["returncode"] != 0 for row in statuses)
    print(f"completed={len(statuses)} failures={failures}")
    return 0 if failures == 0 else 2


def append_comparison(
    rows: list[Dict[str, Any]],
    proposed: Mapping[str, Any],
    name: str,
    result: Mapping[str, Any],
    source: str,
) -> None:
    accuracy = base.paired_comparison(proposed["splits"], result["splits"], "test_accuracy")
    macro_f1 = base.paired_comparison(proposed["splits"], result["splits"], "test_macro_f1")
    rows.append(
        {
            "method": name,
            "source": source,
            "test_accuracy_mean": result["aggregate"]["test_accuracy"]["mean"],
            "test_accuracy_std": result["aggregate"]["test_accuracy"]["std"],
            "test_macro_f1_mean": result["aggregate"]["test_macro_f1"]["mean"],
            "test_macro_f1_std": result["aggregate"]["test_macro_f1"]["std"],
            "accuracy_delta_proposed_minus_method": accuracy[
                "mean_delta_proposed_minus_baseline"
            ],
            "macro_f1_delta_proposed_minus_method": macro_f1[
                "mean_delta_proposed_minus_baseline"
            ],
            "accuracy_wins": accuracy["proposed_wins"],
            "accuracy_ties": accuracy["ties"],
            "accuracy_losses": accuracy["baseline_wins"],
            "accuracy_paired_t_p": accuracy["paired_t_test_p_value"],
        }
    )


def build_report(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir).resolve()
    method_dir = (
        Path(args.method_dir).resolve()
        if getattr(args, "method_dir", None)
        else output_dir / "methods"
    )
    summary_stem = str(getattr(args, "summary_stem", "comparison_summary"))
    if not summary_stem or Path(summary_stem).name != summary_stem:
        raise ValueError("--summary-stem must be one plain filename stem.")
    proposed_path = Path(args.proposed).resolve()
    frozen = json.loads(proposed_path.read_text(encoding="utf-8"))
    proposed = frozen["proposed"]
    rows: list[Dict[str, Any]] = []
    failures: list[Dict[str, str]] = []
    append_comparison(rows, proposed, "HGNN", frozen["baseline"], "frozen_same_protocol")

    for method in METHODS:
        path = method_dir / f"{method}.json"
        if not path.is_file():
            failures.append({"method": method, "reason": "not_run"})
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("status") != "success" or result.get("smoke"):
            failures.append(
                {"method": method, "reason": str(result.get("error", result.get("status")))}
            )
            continue
        append_comparison(
            rows,
            proposed,
            DISPLAY_NAMES.get(method, method),
            result,
            result["config_source"],
        )

    search_protocol = frozen.get("search_protocol")
    proposed_source = (
        "citeseer_validation_tuned"
        if isinstance(search_protocol, dict)
        else "frozen_cora_no_text_config_transfer"
    )
    rows.append(
        {
            "method": proposed["method"],
            "source": proposed_source,
            "test_accuracy_mean": proposed["aggregate"]["test_accuracy"]["mean"],
            "test_accuracy_std": proposed["aggregate"]["test_accuracy"]["std"],
            "test_macro_f1_mean": proposed["aggregate"]["test_macro_f1"]["mean"],
            "test_macro_f1_std": proposed["aggregate"]["test_macro_f1"]["std"],
            "accuracy_delta_proposed_minus_method": 0.0,
            "macro_f1_delta_proposed_minus_method": 0.0,
            "accuracy_wins": 0,
            "accuracy_ties": len(proposed["splits"]),
            "accuracy_losses": 0,
            "accuracy_paired_t_p": 1.0,
        }
    )
    rows.sort(key=lambda row: float(row["test_accuracy_mean"]), reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["accuracy_rank"] = rank
    proposed_row = next(row for row in rows if row["method"] == proposed["method"])
    split_protocol = frozen.get("split_protocol", {})
    split_counts = [
        int(split_protocol.get("train", 120)),
        int(split_protocol.get("validation", 500)),
        int(split_protocol.get("test", 1000)),
    ]
    payload = {
        "dataset": DATASET_NAME,
        "artifact_id": frozen.get("artifact_id"),
        "ranking_metric": "mean_test_accuracy",
        "comparison_protocol": {
            "same_features_structure_labels": True,
            "same_official_masks": True,
            "train_val_test_counts_per_split": split_counts,
            "split_count": len(proposed["splits"]),
            "selection_metric": "validation_accuracy_then_macro_f1",
            "test_usage": "once_after_checkpoint_selection",
        },
        "proposed_accuracy_rank": proposed_row["accuracy_rank"],
        "successful_methods_including_hgnn_and_proposed": len(rows),
        "failed_or_not_run": failures,
        "ranking": rows,
    }
    if isinstance(search_protocol, dict):
        payload["search_protocol"] = search_protocol
    summary_json = output_dir / f"{summary_stem}.json"
    base.json_dump(summary_json, payload)

    lines = [
        "# Official CiteSeer (no raw text): DHG-Bench baselines vs LLM-structure HGNN",
        "",
        "| Accuracy rank | Method | Accuracy | Macro-F1 | Proposed - method Acc | W/T/L | paired p |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['accuracy_rank']} | {row['method']} | "
            f"{row['test_accuracy_mean']:.6f} ± {row['test_accuracy_std']:.6f} | "
            f"{row['test_macro_f1_mean']:.6f} ± {row['test_macro_f1_std']:.6f} | "
            f"{row['accuracy_delta_proposed_minus_method']:+.6f} | "
            f"{row['accuracy_wins']}/{row['accuracy_ties']}/{row['accuracy_losses']} | "
            f"{row['accuracy_paired_t_p']:.4g} |"
        )
    if failures:
        lines.extend(["", "## Failed or not run", ""])
        lines.extend(f"- {item['method']}: {item['reason']}" for item in failures)
    markdown_path = output_dir / f"{summary_stem}.md"
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"summary_json={summary_json}")
    print(f"summary_markdown={markdown_path}")
    return 0


def list_methods(_: argparse.Namespace) -> int:
    for index, method in enumerate(METHODS, start=1):
        config, source = load_method_config(method)
        print(
            f"{index:2d}. {DISPLAY_NAMES.get(method, method):20s} "
            f"[{source}] epochs_in_yaml={config.get('epochs', 'n/a')}"
        )
    print(f"total_other_baselines={len(METHODS)}")
    return 0


def add_shared_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--artifact", default=str(DEFAULT_ARTIFACT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-splits", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--log-every", type=int, default=30)
    parser.add_argument("--smoke", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    list_parser = subparsers.add_parser("list", help="List every non-HGNN baseline")
    list_parser.set_defaults(func=list_methods)

    run_parser = subparsers.add_parser("run", help="Run one baseline")
    run_parser.add_argument("--method", required=True)
    run_parser.add_argument(
        "--split-indices",
        default=None,
        help="Optional comma-separated official split indices, for example 3,4.",
    )
    add_shared_arguments(run_parser)
    run_parser.set_defaults(func=run_method)

    merge_parser = subparsers.add_parser(
        "merge-shards", help="Merge complete non-overlapping split shards"
    )
    merge_parser.add_argument("--method", required=True)
    merge_parser.add_argument(
        "--source-json",
        required=True,
        help="Comma-separated shard result JSON paths.",
    )
    merge_parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    merge_parser.set_defaults(func=merge_shards)

    all_parser = subparsers.add_parser("run-all", help="Run baselines in isolated subprocesses")
    add_shared_arguments(all_parser)
    all_parser.add_argument("--methods", default=None, help="Optional comma-separated subset")
    all_parser.add_argument("--proposed", default=str(DEFAULT_PROPOSED))
    all_parser.add_argument(
        "--skip-report",
        action="store_true",
        help="Run every baseline now and defer the report until the proposed result exists.",
    )
    all_parser.set_defaults(func=run_all)

    report_parser = subparsers.add_parser("report", help="Rebuild the comparison report")
    report_parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    report_parser.add_argument(
        "--method-dir",
        default=None,
        help="Optional directory containing the 23 saved method JSON files.",
    )
    report_parser.add_argument(
        "--summary-stem",
        default="comparison_summary",
        help="Output filename stem; use a distinct stem to preserve earlier reports.",
    )
    report_parser.add_argument("--proposed", default=str(DEFAULT_PROPOSED))
    report_parser.set_defaults(func=build_report)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
