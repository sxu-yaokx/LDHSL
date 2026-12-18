"""Compare the final PubMed-tuned method with every saved PubMed baseline.

This script never trains a model and never calls an LLM API.  With ``--wait``
it waits until the validation-only search has frozen its champion and written
``final_result.json``.  It then replaces the old Cora-transfer proposed row
with the newly tuned proposed row, recomputes Accuracy and Macro-F1 rankings,
and saves JSON, CSV, and Markdown reports.  Methods that failed or exhausted
the resource limit remain visible in a separate table.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


DEFAULT_SEARCH_DIR = (
    ROOT
    / "outputs/pubmed_text_llm_sr_hgnn/tuning_unigcnii_plus_1pp_60h_active"
)
DEFAULT_FINAL_RESULT = DEFAULT_SEARCH_DIR / "final_result.json"
DEFAULT_BASELINE_SUMMARY = (
    ROOT / "outputs/pubmed_text_all_baselines/comparison_summary.json"
)
DEFAULT_METHOD_DIR = ROOT / "outputs/pubmed_text_all_baselines/methods"
DEFAULT_TRANSFER_RESULT = (
    ROOT / "outputs/pubmed_text_llm_sr_hgnn/pubmed_text_accuracy_transfer.json"
)
DEFAULT_OUTPUT_DIR = DEFAULT_SEARCH_DIR / "all_methods_comparison"

OLD_PROPOSED_NAMES = {
    "LLM_structure_HGNN_Cora_config_transfer",
    "LLM_ridge_distilled_conservative_topk_HGNN",
}
NEW_METHOD_NAME = "LLM_structure_HGNN_PubMed_validation_tuned"


def atomic_json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for attempt in range(20):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(min(0.05 * (attempt + 1), 0.5))


def atomic_text_dump(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    for attempt in range(20):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(min(0.05 * (attempt + 1), 0.5))


def wait_for_final(path: Path, state_path: Path, poll_seconds: float) -> None:
    if poll_seconds <= 0 or poll_seconds > 60:
        raise ValueError("--poll-seconds must be in (0, 60].")
    last_reported_trials: Optional[int] = None
    while not path.is_file():
        if state_path.is_file():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            completed = int(state.get("completed_trials", 0))
            if completed != last_reported_trials:
                print(
                    json.dumps(
                        {
                            "status": "waiting_for_search",
                            "completed_trials": completed,
                            "best_validation_accuracy": state.get(
                                "best_validation_accuracy"
                            ),
                            "target_reached": state.get(
                                "validation_target_reached", False
                            ),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
                last_reported_trials = completed
        time.sleep(poll_seconds)


def load_method_splits(method_dir: Path) -> Dict[str, Sequence[Mapping[str, Any]]]:
    by_name: Dict[str, Sequence[Mapping[str, Any]]] = {}
    for path in sorted(method_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if payload.get("status") != "success" or not payload.get("splits"):
            continue
        for name in (payload.get("method"), payload.get("display_name")):
            if name:
                by_name[str(name)] = payload["splits"]
    return by_name


def paired_accuracy(
    proposed_rows: Sequence[Mapping[str, Any]],
    baseline_rows: Sequence[Mapping[str, Any]],
) -> Optional[Dict[str, Any]]:
    baseline = {
        int(row["split"]): float(row["test_accuracy"])
        for row in baseline_rows
        if "split" in row and "test_accuracy" in row
    }
    comparable = [
        row
        for row in proposed_rows
        if int(row["split"]) in baseline and "test_accuracy" in row
    ]
    if len(comparable) != len(proposed_rows):
        return None
    deltas = np.asarray(
        [
            float(row["test_accuracy"]) - baseline[int(row["split"])]
            for row in comparable
        ],
        dtype=float,
    )
    if len(deltas) >= 2 and not np.allclose(deltas, deltas[0]):
        p_value = float(stats.ttest_1samp(deltas, popmean=0.0).pvalue)
    else:
        p_value = 1.0 if np.allclose(deltas, 0.0) else 0.0
    return {
        "mean_delta": float(deltas.mean()),
        "std_delta": float(deltas.std(ddof=0)),
        "wins": int((deltas > 0).sum()),
        "ties": int((deltas == 0).sum()),
        "losses": int((deltas < 0).sum()),
        "paired_t_test_p_value": p_value,
    }


def markdown_report(report: Mapping[str, Any]) -> str:
    lines = [
        "# PubMed：最终新方法与全部基线对比",
        "",
        f"- 数据划分：{report['protocol']['splits']} 个固定划分",
        "- 选模：验证 Accuracy 优先、验证 Macro-F1 次优",
        "- 测试集：参数搜索停止并冻结最佳配置后只评估一次",
        f"- 搜索停止原因：`{report['search']['stop_reason']}`",
        f"- 搜索试验数：{report['search']['completed_trials']}",
        f"- 新方法相对 {report['search']['validation_target_baseline_method']} 的验证提升：{report['search']['validation_improvement_over_target_baseline']:+.6f}",
        f"- 新方法 Accuracy 排名：{report['proposed']['accuracy_rank']}/{report['successful_method_count']}",
        f"- 新方法 Macro-F1 排名：{report['proposed']['macro_f1_rank']}/{report['successful_method_count']}",
        "",
        "## 成功运行的方法",
        "",
        "| Acc 排名 | F1 排名 | 方法 | Test Accuracy | Test Macro-F1 | 新方法−该方法 Acc | 胜/平/负 | p 值 |",
        "|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in report["ranking"]:
        paired = row.get("paired_accuracy")
        if paired is None:
            record = "—"
            p_value = "—"
        else:
            record = f"{paired['wins']}/{paired['ties']}/{paired['losses']}"
            p_value = f"{paired['paired_t_test_p_value']:.6g}"
        lines.append(
            f"| {row['accuracy_rank']} | {row['macro_f1_rank']} | {row['method']} | "
            f"{row['test_accuracy_mean']:.6f} ± {row['test_accuracy_std']:.6f} | "
            f"{row['test_macro_f1_mean']:.6f} ± {row['test_macro_f1_std']:.6f} | "
            f"{row['accuracy_delta_proposed_minus_method']:+.6f} | {record} | {p_value} |"
        )

    lines.extend(
        [
            "",
            "## 未成功完成的方法",
            "",
            "| 方法 | 原因 |",
            "|---|---|",
        ]
    )
    for row in report["failed_or_not_run"]:
        lines.append(f"| {row['method']} | {row['reason']} |")
    lines.extend(
        [
            "",
            "说明：表中的差值、胜负和 p 值都以最终新方法为参照。失败方法不参与排名。",
            "",
        ]
    )
    return "\n".join(lines)


def csv_report(ranking: Sequence[Mapping[str, Any]]) -> str:
    output = io.StringIO(newline="")
    fieldnames = [
        "accuracy_rank",
        "macro_f1_rank",
        "method",
        "kind",
        "test_accuracy_mean",
        "test_accuracy_std",
        "test_macro_f1_mean",
        "test_macro_f1_std",
        "accuracy_delta_proposed_minus_method",
        "macro_f1_delta_proposed_minus_method",
        "accuracy_wins",
        "accuracy_ties",
        "accuracy_losses",
        "accuracy_paired_t_p",
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for row in ranking:
        flat = dict(row)
        paired = row.get("paired_accuracy") or {}
        flat.update(
            {
                "accuracy_wins": paired.get("wins"),
                "accuracy_ties": paired.get("ties"),
                "accuracy_losses": paired.get("losses"),
                "accuracy_paired_t_p": paired.get("paired_t_test_p_value"),
            }
        )
        writer.writerow(flat)
    return output.getvalue()


def compare(args: argparse.Namespace) -> None:
    final_path = Path(args.final_result).resolve()
    state_path = final_path.parent / "search_state.json"
    if args.wait:
        wait_for_final(final_path, state_path, float(args.poll_seconds))
    if not final_path.is_file():
        raise FileNotFoundError(
            f"Final search result is not ready: {final_path}. Pass --wait to wait for it."
        )

    final_payload = json.loads(final_path.read_text(encoding="utf-8"))
    baseline_summary_path = Path(args.baseline_summary).resolve()
    baseline_summary = json.loads(
        baseline_summary_path.read_text(encoding="utf-8")
    )
    final_test = final_payload["final_test"]
    proposed_rows = final_test["splits"]
    proposed_accuracy = final_test["aggregate"]["test_accuracy"]
    proposed_macro_f1 = final_test["aggregate"]["test_macro_f1"]
    validation_target = final_payload.get("validation_target", {})
    target_baseline = str(validation_target.get("baseline_method", "baseline"))
    requested_pp = 100.0 * float(
        validation_target.get("requested_improvement", 0.0)
    )
    time_limit_hours = float(final_payload.get("time_limit_hours", 0.0))
    proposed_source = (
        "validation_only_search_stop_at_"
        f"{target_baseline}_plus_{requested_pp:g}pp_or_"
        f"{time_limit_hours:g}h_active_compute"
    )

    method_splits = load_method_splits(Path(args.method_dir).resolve())
    transfer_payload = json.loads(
        Path(args.transfer_result).resolve().read_text(encoding="utf-8")
    )
    method_splits["HGNN"] = transfer_payload["baseline"]["splits"]

    ranking: List[Dict[str, Any]] = []
    for source_row in baseline_summary["ranking"]:
        method = str(source_row["method"])
        if method in OLD_PROPOSED_NAMES:
            continue
        accuracy_mean = float(source_row["test_accuracy_mean"])
        f1_mean = float(source_row["test_macro_f1_mean"])
        paired = paired_accuracy(proposed_rows, method_splits[method]) if method in method_splits else None
        ranking.append(
            {
                "method": method,
                "kind": "baseline",
                "source": source_row.get("source"),
                "test_accuracy_mean": accuracy_mean,
                "test_accuracy_std": float(source_row["test_accuracy_std"]),
                "test_macro_f1_mean": f1_mean,
                "test_macro_f1_std": float(source_row["test_macro_f1_std"]),
                "accuracy_delta_proposed_minus_method": float(
                    proposed_accuracy["mean"]
                )
                - accuracy_mean,
                "macro_f1_delta_proposed_minus_method": float(
                    proposed_macro_f1["mean"]
                )
                - f1_mean,
                "paired_accuracy": paired,
            }
        )

    ranking.append(
        {
            "method": NEW_METHOD_NAME,
            "kind": "proposed",
            "source": proposed_source,
            "test_accuracy_mean": float(proposed_accuracy["mean"]),
            "test_accuracy_std": float(proposed_accuracy["std"]),
            "test_macro_f1_mean": float(proposed_macro_f1["mean"]),
            "test_macro_f1_std": float(proposed_macro_f1["std"]),
            "accuracy_delta_proposed_minus_method": 0.0,
            "macro_f1_delta_proposed_minus_method": 0.0,
            "paired_accuracy": {
                "mean_delta": 0.0,
                "std_delta": 0.0,
                "wins": 0,
                "ties": len(proposed_rows),
                "losses": 0,
                "paired_t_test_p_value": 1.0,
            },
        }
    )

    accuracy_order = sorted(
        ranking,
        key=lambda row: (
            float(row["test_accuracy_mean"]),
            float(row["test_macro_f1_mean"]),
        ),
        reverse=True,
    )
    for rank, row in enumerate(accuracy_order, start=1):
        row["accuracy_rank"] = rank
    macro_order = sorted(
        ranking,
        key=lambda row: (
            float(row["test_macro_f1_mean"]),
            float(row["test_accuracy_mean"]),
        ),
        reverse=True,
    )
    for rank, row in enumerate(macro_order, start=1):
        row["macro_f1_rank"] = rank

    proposed = next(row for row in accuracy_order if row["kind"] == "proposed")
    failed = list(baseline_summary.get("failed_or_not_run", []))
    report: Dict[str, Any] = {
        "dataset": "pubmed_text",
        "artifact_id": final_payload.get("artifact_id"),
        "created_at_unix": time.time(),
        "protocol": baseline_summary.get("comparison_protocol", {}),
        "fairness_note": (
            "All parameters of the proposed method were selected by validation data. "
            "Its test masks were evaluated once after search termination."
        ),
        "search": {
            "stop_reason": final_payload["stop_reason"],
            "completed_trials": final_payload["completed_trials"],
            "elapsed_hours": final_payload["elapsed_hours"],
            "validation_target": final_payload["validation_target"],
            "validation_improvement_over_target_baseline": final_payload.get(
                "validation_improvement_over_target_baseline",
                final_payload["validation_improvement_over_hgnn"],
            ),
            "validation_target_baseline_method": final_payload.get(
                "validation_target_baseline_method",
                final_payload["validation_target"].get("baseline_method", "HGNN"),
            ),
            "validation_target_reached": final_payload[
                "validation_target_reached"
            ],
            "best_parameters": final_payload["best_validation"]["config"],
        },
        "successful_method_count": len(accuracy_order),
        "failed_method_count": len(failed),
        "proposed": {
            "method": NEW_METHOD_NAME,
            "accuracy_rank": proposed["accuracy_rank"],
            "macro_f1_rank": proposed["macro_f1_rank"],
            "test_accuracy_mean": proposed["test_accuracy_mean"],
            "test_macro_f1_mean": proposed["test_macro_f1_mean"],
        },
        "ranking": accuracy_order,
        "failed_or_not_run": failed,
        "sources": {
            "final_search_result": str(final_path),
            "baseline_summary": str(baseline_summary_path),
            "method_results": str(Path(args.method_dir).resolve()),
            "frozen_hgnn_result": str(Path(args.transfer_result).resolve()),
        },
    }

    output_dir = Path(args.output_dir).resolve()
    json_path = output_dir / "all_methods_comparison.json"
    csv_path = output_dir / "all_methods_comparison.csv"
    markdown_path = output_dir / "all_methods_comparison.md"
    atomic_json_dump(json_path, report)
    atomic_text_dump(csv_path, csv_report(accuracy_order))
    atomic_text_dump(markdown_path, markdown_report(report))
    print(
        json.dumps(
            {
                "successful_methods": len(accuracy_order),
                "failed_methods": len(failed),
                "proposed_accuracy_rank": proposed["accuracy_rank"],
                "proposed_macro_f1_rank": proposed["macro_f1_rank"],
                "proposed_test_accuracy": proposed["test_accuracy_mean"],
                "proposed_test_macro_f1": proposed["test_macro_f1_mean"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    print(f"JSON={json_path}", flush=True)
    print(f"CSV={csv_path}", flush=True)
    print(f"MARKDOWN={markdown_path}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-result", default=str(DEFAULT_FINAL_RESULT))
    parser.add_argument("--baseline-summary", default=str(DEFAULT_BASELINE_SUMMARY))
    parser.add_argument("--method-dir", default=str(DEFAULT_METHOD_DIR))
    parser.add_argument("--transfer-result", default=str(DEFAULT_TRANSFER_RESULT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    return parser


if __name__ == "__main__":
    compare(build_parser().parse_args())
