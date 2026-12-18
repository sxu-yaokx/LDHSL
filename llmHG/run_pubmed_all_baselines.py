r"""Run DHG-Bench node-classification baselines on the PubMed text artifact.

This adapter imports the public baseline construction and preprocessing code
without changing any baseline implementation.  Every checkpoint is selected
by validation Accuracy and then validation Macro-F1, matching the proposed
method's official evaluation protocol.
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
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmHG import run_cora_all_baselines as base  # noqa: E402


DEFAULT_ARTIFACT = ROOT / "outputs/pubmed_text_llm_sr_hgnn/pubmed_text_artifact.pt"
DEFAULT_PROPOSED = ROOT / "outputs/pubmed_text_llm_sr_hgnn/pubmed_text_accuracy_transfer.json"
DEFAULT_OUTPUT_DIR = ROOT / "outputs/pubmed_text_all_baselines"
METHODS = base.METHODS
DISPLAY_NAMES = base.DISPLAY_NAMES
BASE_MAKE_ARGS = base.make_args


def load_method_config(method: str) -> Tuple[Dict[str, Any], str]:
    config_path = base.DHGBENCH / "lib_yamls/node_yamls" / f"config_{method.lower()}.yaml"
    if not config_path.exists():
        if method in {"CEGCN", "CEGAT"}:
            return dict(base.CEG_FALLBACK), "explicit_fallback_no_repository_yaml"
        raise FileNotFoundError(f"No configuration file for {method}: {config_path}")
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "default" not in payload:
        raise ValueError(f"Malformed method configuration: {config_path}")
    if "pubmed" in payload:
        return dict(payload["pubmed"]), "repository_pubmed_yaml"
    return dict(payload["default"]), "repository_default_yaml_no_pubmed_section"


def make_args(
    method: str,
    config: Mapping[str, Any],
    device: torch.device,
    epochs: int,
) -> SimpleNamespace:
    args = BASE_MAKE_ARGS(method, config, device, epochs)
    args.dname = "pubmed"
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
    """Train one baseline and choose its checkpoint without using test data."""

    base.set_seed(2026 + split)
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
        "split": split,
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
    base.load_method_config = load_method_config
    base.make_args = make_args
    base.train_one_split = train_one_split_accuracy


def run_method(args: argparse.Namespace) -> int:
    configure_base()
    return_code = int(base.run_method(args))
    output_path = Path(args.output_dir).resolve() / "methods" / f"{base.validate_method(args.method)}.json"
    if output_path.is_file():
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        protocol = payload.get("training_protocol")
        if isinstance(protocol, dict):
            protocol["selection_metric"] = "validation_accuracy_then_macro_f1"
            base.json_dump(output_path, payload)
    return return_code


def run_all(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir).resolve()
    selected = METHODS if not args.methods else tuple(
        base.validate_method(item.strip()) for item in args.methods.split(",") if item.strip()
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
            {"runs": statuses},
        )
    if not args.smoke:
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
    frozen = json.loads(Path(args.proposed).resolve().read_text(encoding="utf-8"))
    proposed = frozen["proposed"]
    rows: list[Dict[str, Any]] = []
    failures: list[Dict[str, str]] = []
    append_comparison(rows, proposed, "HGNN", frozen["baseline"], "frozen_same_protocol")

    for method in METHODS:
        path = output_dir / "methods" / f"{method}.json"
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

    rows.append(
        {
            "method": proposed["method"],
            "source": "frozen_cora_config_transfer",
            "test_accuracy_mean": proposed["aggregate"]["test_accuracy"]["mean"],
            "test_accuracy_std": proposed["aggregate"]["test_accuracy"]["std"],
            "test_macro_f1_mean": proposed["aggregate"]["test_macro_f1"]["mean"],
            "test_macro_f1_std": proposed["aggregate"]["test_macro_f1"]["std"],
            "accuracy_delta_proposed_minus_method": 0.0,
            "macro_f1_delta_proposed_minus_method": 0.0,
            "accuracy_wins": 0,
            "accuracy_ties": 10,
            "accuracy_losses": 0,
            "accuracy_paired_t_p": 1.0,
        }
    )
    rows.sort(key=lambda row: float(row["test_accuracy_mean"]), reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["accuracy_rank"] = rank
    proposed_row = next(row for row in rows if row["method"] == proposed["method"])
    payload = {
        "dataset": "pubmed_text",
        "artifact_id": frozen["artifact_id"],
        "ranking_metric": "mean_test_accuracy",
        "comparison_protocol": frozen["training_protocol"],
        "proposed_accuracy_rank": proposed_row["accuracy_rank"],
        "successful_methods_including_hgnn_and_proposed": len(rows),
        "failed_or_not_run": failures,
        "ranking": rows,
    }
    base.json_dump(output_dir / "comparison_summary.json", payload)

    lines = [
        "# PubMed text: DHG-Bench baselines vs LLM-structure HGNN",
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
    markdown_path = output_dir / "comparison_summary.md"
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"summary_json={output_dir / 'comparison_summary.json'}")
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
    list_parser = subparsers.add_parser("list")
    list_parser.set_defaults(func=list_methods)

    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--method", required=True)
    add_shared_arguments(run_parser)
    run_parser.set_defaults(func=run_method)

    all_parser = subparsers.add_parser("run-all")
    add_shared_arguments(all_parser)
    all_parser.add_argument("--methods", default=None)
    all_parser.add_argument("--proposed", default=str(DEFAULT_PROPOSED))
    all_parser.set_defaults(func=run_all)

    report_parser = subparsers.add_parser("report")
    report_parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    report_parser.add_argument("--proposed", default=str(DEFAULT_PROPOSED))
    report_parser.set_defaults(func=build_report)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
