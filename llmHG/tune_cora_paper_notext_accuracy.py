"""Validation-only 72-hour tuner for original-paper Cora without raw text.

This is a thin dataset-specific wrapper around the already tested resumable
search implementation in ``tune_pubmed_text_accuracy.py``.  Hyperparameters
are ranked only by the official 500-node validation mask.  The test mask is
evaluated once, after the validation champion has been frozen.

The early-stop target is the frozen repository HGNN validation Accuracy plus
an absolute 0.05 by default.  The repository HGNN source is never modified.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Mapping

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmHG import cora_notext_llm_sr_hgnn as no_text  # noqa: E402
from llmHG import cora_text_llm_sr_hgnn as experiment  # noqa: E402
from llmHG import tune_pubmed_text_accuracy as tuner  # noqa: E402


DEFAULT_ARTIFACT = no_text.DEFAULT_ARTIFACT
DEFAULT_LLM_RESULTS = no_text.DEFAULT_LLM_RESULTS
DEFAULT_BASELINE_RESULT = no_text.DEFAULT_COMPARISON
DEFAULT_VALIDATION_TARGET = (
    no_text.DEFAULT_OUTPUT_DIR / "cora_paper_notext_hgnn_validation_target.json"
)
DEFAULT_OUTPUT_DIR = (
    no_text.DEFAULT_OUTPUT_DIR / "tuning_validation_plus_5pp_72h"
)


def atomic_json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def build_frozen_hgnn_validation_target(
    artifact_path: Path,
    baseline_result_path: Path,
    checkpoint_dir: Path,
    output_path: Path,
    device_name: str = "cpu",
) -> Dict[str, Any]:
    """Evaluate validation masks using the already-frozen HGNN checkpoints.

    These checkpoints were selected by validation Macro-F1 in the original
    comparison.  Loading them, instead of retraining HGNN with a different
    rule, makes the early-stop reference correspond exactly to the saved HGNN
    test baseline used for the final paired comparison.
    """

    artifact = experiment.load_training_artifact(str(artifact_path))
    comparison = json.loads(baseline_result_path.read_text(encoding="utf-8"))
    if comparison.get("artifact_id") != artifact.get("artifact_id"):
        raise ValueError("HGNN comparison and no-text Cora artifact IDs differ.")
    baseline_rows = comparison.get("baseline", {}).get("splits", [])
    if len(baseline_rows) != int(artifact["train_masks"].shape[0]):
        raise ValueError("Frozen HGNN result does not contain every artifact run.")

    device = experiment.resolve_device(device_name)
    features = artifact["features"].float().to(device)
    labels = artifact["labels"].long().to(device)
    edge_index = experiment.original_hyperedge_index(artifact, device)
    data = SimpleNamespace(x=features, hyperedge_index=edge_index)
    rows = []
    for split, baseline_row in enumerate(baseline_rows):
        checkpoint_path = checkpoint_dir / f"baseline_split{split}.pt"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Missing frozen HGNN checkpoint: {checkpoint_path}")
        checkpoint = experiment.torch_load(checkpoint_path)
        if checkpoint.get("artifact_id") != artifact.get("artifact_id"):
            raise ValueError(f"Checkpoint artifact mismatch: {checkpoint_path}")
        model = experiment.repository_hgnn(
            in_channels=int(features.shape[1]),
            hidden_channels=int(no_text.FROZEN_TRANSFER_CONFIG["hidden_channels"]),
            num_classes=int(artifact["num_classes"]),
            dropout=float(no_text.FROZEN_TRANSFER_CONFIG["dropout"]),
            symmetric=True,
        ).to(device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        validation_mask = artifact["val_masks"][split].bool().to(device)
        with torch.no_grad():
            logits, _ = model(data)
            metrics = experiment.classification_metrics(
                logits, labels, validation_mask, int(artifact["num_classes"])
            )
        rows.append(
            {
                "split": split,
                "val_accuracy": float(metrics["accuracy"]),
                "val_macro_f1": float(metrics["macro_f1"]),
                "checkpoint_selection": "validation_macro_f1",
                "checkpoint": str(checkpoint_path.resolve()),
                "frozen_test_accuracy_not_copied_into_target_file": True,
                "baseline_result_split": int(baseline_row["split"]),
            }
        )

    payload = {
        "dataset": "cora_original_hgnn_paper_no_raw_text",
        "artifact_id": artifact["artifact_id"],
        "purpose": "validation-only early-stop target for parameter search",
        "test_fields_present": False,
        "baseline": {
            "method": "untouched_repository_HGNN",
            "splits": rows,
            "aggregate": {
                "validation_accuracy": tuner.aggregate(rows, "val_accuracy"),
                "validation_macro_f1": tuner.aggregate(rows, "val_macro_f1"),
            },
        },
    }
    atomic_json_dump(output_path, payload)
    return payload


def load_validation_target(
    path: Path, num_splits: int, improvement: float
) -> Dict[str, Any]:
    """Read validation fields only; fail if any expected provenance is absent."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("dataset") != "cora_original_hgnn_paper_no_raw_text":
        raise ValueError(f"Expected original-paper Cora, got {payload.get('dataset')!r}.")
    if payload.get("test_fields_present") is not False:
        raise ValueError("Validation target must explicitly contain no test fields.")
    baseline = payload.get("baseline", {})
    split_rows = baseline.get("splits", [])
    if len(split_rows) < num_splits:
        raise ValueError(
            f"Validation target has {len(split_rows)} runs; {num_splits} requested."
        )
    validation_rows = [
        {
            "split": int(row["split"]),
            "val_accuracy": float(row["val_accuracy"]),
            "val_macro_f1": float(row["val_macro_f1"]),
        }
        for row in split_rows[:num_splits]
    ]
    baseline_accuracy = tuner.aggregate(validation_rows, "val_accuracy")
    return {
        "metric": "mean_validation_accuracy",
        "comparison": "absolute_percentage_points",
        "baseline_method": str(baseline.get("method", "untouched_repository_HGNN")),
        "baseline_mean_accuracy": baseline_accuracy["mean"],
        "baseline_std_accuracy": baseline_accuracy["std"],
        "requested_improvement": float(improvement),
        "target_mean_accuracy": baseline_accuracy["mean"] + float(improvement),
        "num_splits": num_splits,
        "baseline_validation_splits": validation_rows,
        "source": str(path.resolve()),
        "test_fields_read_during_search": False,
    }


def render_summary(final_payload: Mapping[str, Any]) -> str:
    original = tuner.render_summary(final_payload)
    return original.replace(
        "# PubMed 新方法参数搜索最终结果",
        "# 原版无自然语言 Cora 新方法参数搜索最终结果",
        1,
    )


def configure_tuner() -> None:
    tuner.DEFAULT_ARTIFACT = DEFAULT_ARTIFACT
    tuner.DEFAULT_LLM_RESULTS = DEFAULT_LLM_RESULTS
    tuner.DEFAULT_BASELINE_RESULT = DEFAULT_BASELINE_RESULT
    tuner.DEFAULT_OUTPUT_DIR = DEFAULT_OUTPUT_DIR
    tuner.EXPECTED_DATASET = "cora_original_hgnn_paper_no_raw_text"
    tuner.SEARCH_CENTRE = dict(no_text.FROZEN_TRANSFER_CONFIG)
    tuner.load_validation_target = load_validation_target
    tuner.render_summary = render_summary


def build_parser() -> argparse.ArgumentParser:
    configure_tuner()
    parser = tuner.build_parser()
    parser.set_defaults(
        artifact=str(DEFAULT_ARTIFACT),
        llm_results=str(DEFAULT_LLM_RESULTS),
        baseline_result=str(DEFAULT_BASELINE_RESULT),
        validation_target_result=str(DEFAULT_VALIDATION_TARGET),
        output_dir=str(DEFAULT_OUTPUT_DIR),
        device="cuda:1",
        num_splits=10,
        seed=2026,
        target_improvement=0.05,
        time_limit_hours=72.0,
        budget_mode="wall_clock",
    )
    parser.add_argument(
        "--prepare-validation-baseline-only",
        action="store_true",
        help="Build and verify the validation-only HGNN target, then exit.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    artifact_path = Path(args.artifact).resolve()
    baseline_path = Path(args.baseline_result).resolve()
    validation_path = Path(args.validation_target_result).resolve()
    checkpoint_dir = no_text.DEFAULT_CHECKPOINTS.resolve()
    payload = build_frozen_hgnn_validation_target(
        artifact_path,
        baseline_path,
        checkpoint_dir,
        validation_path,
        device_name="cpu",
    )
    print(
        json.dumps(
            {
                "validation_target": str(validation_path),
                "baseline_validation_accuracy": payload["baseline"]["aggregate"][
                    "validation_accuracy"
                ],
                "test_fields_present": payload["test_fields_present"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    if args.prepare_validation_baseline_only:
        return
    tuner.tune(args)


if __name__ == "__main__":
    main()
