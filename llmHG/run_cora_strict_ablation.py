r"""Strict 30-run ablation on text and no-raw-text Cora.

The complete method and all of its frozen parameters remain unchanged.  This
runner only changes the control variants.  Cached LLM scores are read locally;
no API call is possible from this program.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmHG import cora_text_llm_sr_hgnn as core
from llmHG import coauthor_dblp_notext_llm_sr_hgnn as dblp
from llmHG import run_ablation_study as first_ablation
from llmHG import tune_cora_text_accuracy as trainer


OUTPUT_ROOT = ROOT / "outputs" / "cora_strict_ablation_30runs"
DATASET_NAMES = ("cora_text", "cora_notext")
VARIANTS = (
    "hgnn",
    "random_within_edge",
    "shuffled_llm",
    "direct_llm",
    "uniform_weight",
    "full",
)
LABELS = {
    "hgnn": "HGNN",
    "random_within_edge": "HGNN + within-edge random",
    "shuffled_llm": "HGNN + shuffled LLM + ridge",
    "direct_llm": "HGNN + direct LLM (w/o ridge)",
    "uniform_weight": "HGNN + ridge + uniform weight",
    "full": "Full method",
}


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def aggregate(rows: Sequence[Mapping[str, Any]], key: str) -> Dict[str, float]:
    values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
    return {"mean": float(values.mean()), "std": float(values.std(ddof=0))}


def policy_builder(artifact: Mapping[str, Any], probability: torch.Tensor,
                   config: Mapping[str, Any]) -> Tuple[torch.Tensor, Dict[str, Any]]:
    builder = (
        dblp.build_incidence_weights_bounded
        if int(artifact["candidate_v"].numel()) > 50_000
        else core.build_conservative_incidence_weights
    )
    return builder(
        artifact["candidate_v"], artifact["candidate_e"], artifact["candidate_original"],
        probability, int(artifact["num_hyperedges"]),
        topk=int(config["addition_topk"]),
        threshold=float(config["addition_threshold"]),
        strength=float(config["addition_strength"]),
        original_threshold=float(config["original_threshold"]),
        original_strength=float(config["original_strength"]),
        addition_probability_power=float(config["addition_probability_power"]),
    )


def summarize_weights(artifact: Mapping[str, Any], weights: torch.Tensor) -> Dict[str, Any]:
    original = artifact["candidate_original"].detach().cpu().bool()
    weights = weights.detach().cpu().float()
    additions = (~original) & (weights > 0)
    return {
        "selected_additions": int(additions.sum()),
        "addition_weight_mean": float(weights[additions].mean()) if bool(additions.any()) else 0.0,
        "addition_weight_sum": float(weights[additions].sum()),
        "active_original": int((original & (weights > 0)).sum()),
    }


def within_edge_random(
    artifact: Mapping[str, Any], full_weights: torch.Tensor, seed: int,
) -> torch.Tensor:
    """Randomize node locations but preserve count/weights in every hyperedge."""

    original = artifact["candidate_original"].detach().cpu().bool()
    edge = artifact["candidate_e"].detach().cpu().long()
    full_weights = full_weights.detach().cpu().float()
    output = original.float()
    generator = torch.Generator().manual_seed(int(seed) + 32452843)
    if bool((edge[1:] < edge[:-1]).any()):
        raise ValueError("Candidate relations must be sorted by hyperedge.")
    offsets = torch.cat((
        torch.zeros(1, dtype=torch.long),
        torch.bincount(edge, minlength=int(artifact["num_hyperedges"])).cumsum(0),
    ))
    for edge_id in range(int(artifact["num_hyperedges"])):
        first, last = int(offsets[edge_id]), int(offsets[edge_id + 1])
        local_original = original[first:last]
        local_weights = full_weights[first:last]
        selected_local = ((~local_original) & (local_weights > 0)).nonzero(as_tuple=False).view(-1)
        selected = selected_local + first
        if selected.numel() == 0:
            continue
        candidates = (~local_original).nonzero(as_tuple=False).view(-1) + first
        chosen = candidates[
            torch.randperm(candidates.numel(), generator=generator)[: selected.numel()]
        ]
        shuffled = full_weights[selected][
            torch.randperm(selected.numel(), generator=generator)
        ]
        output[chosen] = shuffled
    return output


def paired_statistics(reference: Sequence[Mapping[str, Any]],
                      comparison: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    ref = np.asarray([float(row["test_accuracy"]) for row in reference], dtype=np.float64)
    other = np.asarray([float(row["test_accuracy"]) for row in comparison], dtype=np.float64)
    delta = (ref - other) * 100.0
    if bool(np.all(delta == 0.0)):
        return {
            "direction": "full_minus_variant_percentage_points",
            "mean": 0.0,
            "std": 0.0,
            "confidence_interval_95": [0.0, 0.0],
            "paired_t_test_p_value_two_sided": 1.0,
            "wins": 0,
            "ties": int(len(delta)),
            "losses": 0,
        }
    standard_error = float(stats.sem(delta))
    confidence = stats.t.interval(
        0.95, len(delta) - 1, loc=float(delta.mean()), scale=standard_error
    )
    test = stats.ttest_rel(ref, other)
    return {
        "direction": "full_minus_variant_percentage_points",
        "mean": float(delta.mean()),
        "std": float(delta.std(ddof=0)),
        "confidence_interval_95": [float(confidence[0]), float(confidence[1])],
        "paired_t_test_p_value_two_sided": float(test.pvalue),
        "wins": int((delta > 0).sum()),
        "ties": int((delta == 0).sum()),
        "losses": int((delta < 0).sum()),
    }


def run_dataset(name: str, device: torch.device, num_runs: int,
                overwrite: bool) -> Dict[str, Any]:
    spec = first_ablation.DATASETS[name]
    artifact = core.load_training_artifact(str(spec["artifact"]))
    core.RELATION_FEATURE_NAMES = list(spec["relation_feature_names"])
    llm_indices, llm_targets, llm_summary = core.load_llm_targets(
        Path(spec["llm_results"]), artifact
    )
    config, config_source = first_ablation.load_config(spec)
    data_split_count = min(10, int(artifact["train_masks"].shape[0]))
    base_seed = int(config["seed"])

    ridge_probability, ridge_summary, _ = core.fit_structure_student(
        artifact["relation_features"], llm_indices, llm_targets,
        alpha=float(config["ridge_alpha"]), cv_folds=5, seed=base_seed,
    )
    full_weights, full_policy = policy_builder(artifact, ridge_probability, config)
    direct_probability = torch.zeros_like(ridge_probability)
    direct_probability[llm_indices] = llm_targets
    direct_weights, direct_policy = policy_builder(artifact, direct_probability, config)
    original = artifact["candidate_original"].detach().cpu().bool()
    selected = (~original) & (full_weights > 0)
    uniform_weights = original.float()
    uniform_weights[selected] = float(config["addition_strength"])

    fixed_weights = {
        "hgnn": original.float(),
        "direct_llm": direct_weights,
        "uniform_weight": uniform_weights,
        "full": full_weights,
    }
    out_dir = OUTPUT_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    variant_results: Dict[str, Any] = {}

    for variant in VARIANTS:
        path = out_dir / f"{variant}.json"
        if path.is_file() and not overwrite:
            previous = json.loads(path.read_text(encoding="utf-8"))
            if (
                previous.get("artifact_id") == artifact["artifact_id"]
                and int(previous.get("num_runs", 0)) == num_runs
                and previous.get("complete_method_config") == config
            ):
                print(f"[{name}] reuse {variant}", flush=True)
                variant_results[variant] = previous
                continue
        print(f"[{name}] run {variant}: {LABELS[variant]} ({num_runs} paired runs)", flush=True)
        rows: List[Dict[str, Any]] = []
        structure_rows: List[Dict[str, Any]] = []
        started = time.perf_counter()
        for run in range(num_runs):
            data_split = run % data_split_count
            model_seed = base_seed + run
            if variant == "random_within_edge":
                weights = within_edge_random(artifact, full_weights, model_seed)
            elif variant == "shuffled_llm":
                generator = torch.Generator().manual_seed(model_seed + 49979687)
                shuffled_targets = llm_targets[
                    torch.randperm(llm_targets.numel(), generator=generator)
                ]
                shuffled_probability, _, _ = core.fit_structure_student(
                    artifact["relation_features"], llm_indices, shuffled_targets,
                    alpha=float(config["ridge_alpha"]), cv_folds=5, seed=model_seed,
                )
                weights, _ = policy_builder(artifact, shuffled_probability, config)
            else:
                weights = fixed_weights[variant]
            # trainer.train_split seeds with config.seed + split.  This offset
            # yields exactly base_seed + run while retaining the paired split.
            run_config = dict(config)
            run_config["seed"] = model_seed - data_split
            row, _ = trainer.train_split(
                artifact, weights, run_config, data_split, device, evaluate_test=True
            )
            row["run"] = run
            row["data_split"] = data_split
            row["model_seed"] = model_seed
            rows.append(row)
            structure_rows.append({"run": run, **summarize_weights(artifact, weights)})
        result = {
            "artifact_id": artifact["artifact_id"],
            "dataset": name,
            "dataset_display_name": spec["display_name"],
            "dataset_text_category": spec["text_category"],
            "variant": variant,
            "method": LABELS[variant],
            "num_runs": num_runs,
            "complete_method_config": config,
            "config_source": config_source,
            "paired_protocol": {
                "data_split": "run modulo 10",
                "model_seed": "2026 + run",
                "checkpoint_selection": "validation_accuracy_then_macro_f1",
                "test_evaluation": "once after validation checkpoint selection",
            },
            "splits": rows,
            "structure_per_run": structure_rows,
            "aggregate": {
                "validation_accuracy": aggregate(rows, "val_accuracy"),
                "validation_macro_f1": aggregate(rows, "val_macro_f1"),
                "test_accuracy": aggregate(rows, "test_accuracy"),
                "test_macro_f1": aggregate(rows, "test_macro_f1"),
                "selected_additions": aggregate(structure_rows, "selected_additions"),
            },
            "seconds": time.perf_counter() - started,
        }
        atomic_json(path, result)
        variant_results[variant] = result

    full_rows = variant_results["full"]["splits"]
    for variant in VARIANTS:
        variant_results[variant]["paired_accuracy_vs_full"] = paired_statistics(
            full_rows, variant_results[variant]["splits"]
        )
    payload = {
        "dataset": name,
        "dataset_display_name": spec["display_name"],
        "dataset_text_category": spec["text_category"],
        "artifact_id": artifact["artifact_id"],
        "num_runs": num_runs,
        "cached_llm": llm_summary,
        "api_called": False,
        "method_changed": False,
        "complete_method_config": config,
        "config_source": config_source,
        "ridge_student": ridge_summary,
        "full_policy": full_policy,
        "direct_policy": direct_policy,
        "variants": variant_results,
    }
    atomic_json(out_dir / "strict_ablation_summary.json", payload)
    return payload


def format_ci(values: Sequence[float]) -> str:
    return f"[{values[0]:+.2f}, {values[1]:+.2f}]"


def render_markdown(results: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "# Strict component ablation study",
        "",
        "Thirty paired runs are used for every variant. No API was called and the complete method was unchanged.",
        "",
        "| Dataset | Variant | Accuracy (%) | Macro-F1 (%) | Full - variant (pp) | 95% CI (pp) | Paired p | Added incidences |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in results:
        for variant in VARIANTS:
            row = dataset["variants"][variant]
            acc = row["aggregate"]["test_accuracy"]
            f1 = row["aggregate"]["test_macro_f1"]
            additions = row["aggregate"]["selected_additions"]
            paired = row["paired_accuracy_vs_full"]
            lines.append(
                f"| {dataset['dataset_display_name']} | {row['method']} | "
                f"{acc['mean'] * 100:.2f} ± {acc['std'] * 100:.2f} | "
                f"{f1['mean'] * 100:.2f} ± {f1['std'] * 100:.2f} | "
                f"{paired['mean']:+.2f} | {format_ci(paired['confidence_interval_95'])} | "
                f"{paired['paired_t_test_p_value_two_sided']:.4f} | "
                f"{additions['mean']:.1f} ± {additions['std']:.1f} |"
            )
    lines.extend([
        "",
        "`Within-edge random` preserves the number and weight multiset of additions in every hyperedge. "
        "`Shuffled LLM` permutes the 400 cached targets before fitting ridge regression. "
        "`Uniform weight` uses the full method's selected relations but sets every added weight to alpha.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-runs", type=int, default=30)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.num_runs < 2:
        raise ValueError("--num-runs must be at least 2")
    device = core.resolve_device(args.device)
    print(f"device={device}; datasets={DATASET_NAMES}; API calls disabled", flush=True)
    results = [
        run_dataset(name, device, args.num_runs, args.overwrite) for name in DATASET_NAMES
    ]
    payload = {
        "experiment": "strict_cora_component_ablation",
        "num_runs": args.num_runs,
        "api_called": False,
        "method_changed": False,
        "datasets": results,
    }
    atomic_json(OUTPUT_ROOT / "strict_ablation_summary.json", payload)
    markdown = render_markdown(results)
    (OUTPUT_ROOT / "strict_ablation_summary.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"summary={OUTPUT_ROOT.resolve()}")


if __name__ == "__main__":
    main()
