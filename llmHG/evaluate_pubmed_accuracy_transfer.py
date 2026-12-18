"""Evaluate the frozen Cora-selected LLM-structure HGNN configuration on PubMed.

The configuration is fixed before PubMed test evaluation.  For every split,
the training checkpoint is selected by validation Accuracy and then validation
Macro-F1, matching the official Cora accuracy-search protocol.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import numpy as np
import torch
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmHG import cora_text_llm_sr_hgnn as experiment  # noqa: E402
from llmHG import tune_cora_text_accuracy as accuracy_protocol  # noqa: E402


DEFAULT_ARTIFACT = ROOT / "outputs/pubmed_text_llm_sr_hgnn/pubmed_text_artifact.pt"
DEFAULT_LLM_RESULTS = ROOT / "outputs/pubmed_text_llm_sr_hgnn/pubmed_text_llm_results.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs/pubmed_text_llm_sr_hgnn/pubmed_text_accuracy_transfer.json"
DEFAULT_CHECKPOINT_DIR = (
    ROOT / "outputs/pubmed_text_llm_sr_hgnn/accuracy_transfer_checkpoints"
)

# Frozen before PubMed test evaluation: the official Cora validation champion.
CORA_VALIDATION_CHAMPION: Dict[str, Any] = {
    "hidden_channels": 64,
    "dropout": 0.4,
    "lr": 0.005,
    "weight_decay": 0.0001,
    "epochs": 150,
    "patience": 30,
    "normalization": "symmetric",
    "seed": 2026,
    "num_splits": 10,
    "ridge_alpha": 0.1,
    "addition_threshold": 0.45,
    "addition_strength": 1.0,
    "addition_topk": 2,
    "addition_probability_power": 1.0,
    "original_threshold": 0.0,
    "original_strength": 0.0,
}


def aggregate(rows: Sequence[Mapping[str, Any]], key: str) -> Dict[str, float]:
    values = np.asarray([float(row[key]) for row in rows], dtype=float)
    return {"mean": float(values.mean()), "std": float(values.std(ddof=0))}


def paired_summary(
    proposed: Sequence[Mapping[str, Any]],
    baseline: Sequence[Mapping[str, Any]],
    key: str,
) -> Dict[str, Any]:
    baseline_by_split = {int(row["split"]): float(row[key]) for row in baseline}
    deltas = np.asarray(
        [float(row[key]) - baseline_by_split[int(row["split"])] for row in proposed],
        dtype=float,
    )
    p_value = (
        float(stats.ttest_1samp(deltas, popmean=0.0).pvalue)
        if len(deltas) >= 2 and not np.allclose(deltas, deltas[0])
        else (1.0 if np.allclose(deltas, 0.0) else 0.0)
    )
    return {
        "mean_delta": float(deltas.mean()),
        "std_delta": float(deltas.std(ddof=0)),
        "wins": int((deltas > 0).sum()),
        "ties": int((deltas == 0).sum()),
        "losses": int((deltas < 0).sum()),
        "paired_t_test_p_value": p_value,
    }


def save_checkpoint(
    directory: Path,
    name: str,
    state: Mapping[str, torch.Tensor],
    row: Mapping[str, Any],
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": dict(state),
            "config": CORA_VALIDATION_CHAMPION,
            "metrics": dict(row),
        },
        directory / f"{name}.pt",
    )


def evaluate(args: argparse.Namespace) -> None:
    artifact = experiment.load_training_artifact(str(Path(args.artifact).resolve()))
    if artifact.get("dataset") != "pubmed_text":
        raise ValueError(f"Expected pubmed_text artifact, got {artifact.get('dataset')!r}.")
    experiment.selected_split_count(artifact, CORA_VALIDATION_CHAMPION["num_splits"])
    llm_indices, llm_targets, llm_summary = experiment.load_llm_targets(
        Path(args.llm_results).resolve(), artifact
    )
    device = experiment.resolve_device(args.device)

    proposed_weight, structure, student = accuracy_protocol.structure_for_config(
        artifact,
        llm_indices,
        llm_targets,
        CORA_VALIDATION_CHAMPION,
        {},
        int(args.student_cv_folds),
    )
    baseline_weight = artifact["candidate_original"].float().clone()
    checkpoint_dir = Path(args.checkpoint_dir).resolve()

    baseline_rows = []
    proposed_rows = []
    for split in range(CORA_VALIDATION_CHAMPION["num_splits"]):
        baseline_row, baseline_state = accuracy_protocol.train_split(
            artifact,
            baseline_weight,
            CORA_VALIDATION_CHAMPION,
            split,
            device,
            evaluate_test=True,
            save_checkpoint=True,
        )
        proposed_row, proposed_state = accuracy_protocol.train_split(
            artifact,
            proposed_weight,
            CORA_VALIDATION_CHAMPION,
            split,
            device,
            evaluate_test=True,
            save_checkpoint=True,
        )
        assert baseline_state is not None and proposed_state is not None
        baseline_rows.append(baseline_row)
        proposed_rows.append(proposed_row)
        save_checkpoint(checkpoint_dir, f"baseline_split{split}", baseline_state, baseline_row)
        save_checkpoint(checkpoint_dir, f"proposed_split{split}", proposed_state, proposed_row)
        print(
            json.dumps(
                {
                    "split": split,
                    "baseline_test_accuracy": baseline_row["test_accuracy"],
                    "proposed_test_accuracy": proposed_row["test_accuracy"],
                    "accuracy_delta": proposed_row["test_accuracy"]
                    - baseline_row["test_accuracy"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    baseline_aggregate = {
        "test_accuracy": aggregate(baseline_rows, "test_accuracy"),
        "test_macro_f1": aggregate(baseline_rows, "test_macro_f1"),
    }
    proposed_aggregate = {
        "test_accuracy": aggregate(proposed_rows, "test_accuracy"),
        "test_macro_f1": aggregate(proposed_rows, "test_macro_f1"),
    }
    payload: Dict[str, Any] = {
        "dataset": "pubmed_text",
        "artifact_id": artifact["artifact_id"],
        "text_source": artifact.get("text_source"),
        "configuration_origin": {
            "type": "cross_dataset_transfer",
            "source": "Cora 14-hour validation-Accuracy champion",
            "pubmed_test_used_for_parameter_selection": False,
        },
        "training_protocol": {
            "splits": 10,
            "train_val_test_per_split": [60, 500, 19157],
            "checkpoint_selection": "validation_accuracy_then_macro_f1",
            "test_usage": "once_after_checkpoint_selection",
            "same_seed_and_training_config_for_baseline_and_proposed": True,
        },
        "config": CORA_VALIDATION_CHAMPION,
        "llm": llm_summary,
        "structure_student": student,
        "structure": structure,
        "baseline": {
            "method": "HGNN_original_structure",
            "splits": baseline_rows,
            "aggregate": baseline_aggregate,
        },
        "proposed": {
            "method": "LLM_structure_HGNN_Cora_config_transfer",
            "splits": proposed_rows,
            "aggregate": proposed_aggregate,
        },
        "paired_delta_proposed_minus_baseline": {
            "accuracy": paired_summary(proposed_rows, baseline_rows, "test_accuracy"),
            "macro_f1": paired_summary(proposed_rows, baseline_rows, "test_macro_f1"),
        },
    }
    experiment.json_dump(Path(args.output).resolve(), payload)
    print(json.dumps(payload["baseline"]["aggregate"], ensure_ascii=False, indent=2))
    print(json.dumps(payload["proposed"]["aggregate"], ensure_ascii=False, indent=2))
    print(
        json.dumps(
            payload["paired_delta_proposed_minus_baseline"],
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"result={Path(args.output).resolve()}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", default=str(DEFAULT_ARTIFACT))
    parser.add_argument("--llm-results", default=str(DEFAULT_LLM_RESULTS))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--checkpoint-dir", default=str(DEFAULT_CHECKPOINT_DIR))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--student-cv-folds", type=int, default=5)
    return parser


if __name__ == "__main__":
    evaluate(build_parser().parse_args())
