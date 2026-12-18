r"""Run reproducible component ablations for LLM-structure-refined HGNN.

This script only reads already cached LLM scores.  It does not call an API and
does not modify the repository HGNN baseline.  Every variant uses the same
classifier configuration, data splits, seeds, validation checkpoint rule, and
test protocol within a dataset.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmHG import coauthor_dblp_notext_llm_sr_hgnn as dblp
from llmHG import cora_notext_llm_sr_hgnn as cora_notext
from llmHG import cora_text_llm_sr_hgnn as core
from llmHG import tune_cora_text_accuracy as trainer


OUTPUT_ROOT = ROOT / "outputs" / "ablation_study"


DATASETS: Dict[str, Dict[str, Any]] = {
    "cora_text": {
        "display_name": "Cora (title + abstract)",
        "text_category": "with_text",
        "artifact": core.DEFAULT_ARTIFACT,
        "llm_results": core.DEFAULT_LLM_RESULTS,
        "config_file": core.DEFAULT_OUTPUT_DIR / "tuning_accuracy_v2" / "best_accuracy_validation.json",
        "config_path": ("config",),
        "relation_feature_names": core.RELATION_FEATURE_NAMES,
    },
    "cora_notext": {
        "display_name": "Cora (official bag-of-words, no raw text)",
        "text_category": "no_raw_text",
        "artifact": cora_notext.DEFAULT_ARTIFACT,
        "llm_results": cora_notext.DEFAULT_LLM_RESULTS,
        "config_file": cora_notext.DEFAULT_OUTPUT_DIR / "tuning_validation_plus_5pp_72h" / "final_result.json",
        "config_path": ("final_test", "config"),
        "relation_feature_names": cora_notext.RELATION_FEATURE_NAMES,
    },
    "coauthor_dblp_notext": {
        "display_name": "Coauthor-DBLP (numeric attributes, no raw text)",
        "text_category": "no_raw_text",
        "artifact": dblp.DEFAULT_ARTIFACT,
        "llm_results": dblp.DEFAULT_LLM_RESULTS,
        "config": dblp.FROZEN_TRANSFER_CONFIG,
        "config_source": str(
            (ROOT / "outputs" / "citeseer_notext_llm_sr_hgnn" /
             "tuning_validation_plus_2pp_96h" / "best_parameters.json").resolve()
        ),
        "relation_feature_names": dblp.RELATION_FEATURE_NAMES,
    },
}


VARIANT_ORDER = (
    "hgnn",
    "random_matched",
    "direct_llm",
    "ridge_unweighted",
    "full",
)

VARIANT_LABELS = {
    "hgnn": "HGNN",
    "random_matched": "HGNN + Random (matched)",
    "direct_llm": "HGNN + direct LLM (w/o ridge)",
    "ridge_unweighted": "HGNN + ridge (w/o confidence weights)",
    "full": "Full method",
}


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def nested(payload: Mapping[str, Any], keys: Iterable[str]) -> Any:
    value: Any = payload
    for key in keys:
        value = value[key]
    return value


def load_config(spec: Mapping[str, Any]) -> Tuple[Dict[str, Any], str]:
    if "config" in spec:
        return dict(spec["config"]), str(spec["config_source"])
    path = Path(spec["config_file"])
    payload = json.loads(path.read_text(encoding="utf-8"))
    return dict(nested(payload, spec["config_path"])), str(path.resolve())


def aggregate(rows: Sequence[Mapping[str, Any]], key: str) -> Dict[str, float]:
    values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
    return {"mean": float(values.mean()), "std": float(values.std(ddof=0))}


def structure_summary(
    artifact: Mapping[str, Any], weights: torch.Tensor, policy: str
) -> Dict[str, Any]:
    original = artifact["candidate_original"].detach().cpu().bool()
    weights = weights.detach().cpu().float()
    added = (~original) & (weights > 0)
    return {
        "policy": policy,
        "original_incidence": int(original.sum()),
        "active_original": int((original & (weights > 0)).sum()),
        "selected_additions": int(added.sum()),
        "selected_weight_mean": float(weights[added].mean()) if bool(added.any()) else 0.0,
        "selected_weight_sum": float(weights[added].sum()),
        "total_active_incidence": int((weights > 0).sum()),
    }


def make_random_matched(
    artifact: Mapping[str, Any], full_weights: torch.Tensor, seed: int
) -> torch.Tensor:
    """Randomize added locations while preserving count and weight multiset."""

    original = artifact["candidate_original"].detach().cpu().bool()
    full_weights = full_weights.detach().cpu().float()
    selected = ((~original) & (full_weights > 0)).nonzero(as_tuple=False).view(-1)
    candidates = (~original).nonzero(as_tuple=False).view(-1)
    if selected.numel() > candidates.numel():
        raise ValueError("Matched random control has fewer candidates than requested additions.")
    generator = torch.Generator().manual_seed(int(seed) + 104729)
    chosen = candidates[torch.randperm(candidates.numel(), generator=generator)[: selected.numel()]]
    shuffled_weights = full_weights[selected][
        torch.randperm(selected.numel(), generator=generator)
    ]
    output = original.float()
    output[chosen] = shuffled_weights
    return output


def make_constant_confidence(
    artifact: Mapping[str, Any], full_weights: torch.Tensor
) -> torch.Tensor:
    """Keep the refined structure but replace confidence weights by their mean."""

    original = artifact["candidate_original"].detach().cpu().bool()
    full_weights = full_weights.detach().cpu().float()
    selected = (~original) & (full_weights > 0)
    output = original.float()
    if bool(selected.any()):
        output[selected] = float(full_weights[selected].mean())
    return output


def build_structures(
    artifact: Mapping[str, Any], llm_indices: torch.Tensor, llm_targets: torch.Tensor,
    config: Mapping[str, Any], seed: int,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    core.RELATION_FEATURE_NAMES = list(artifact.get("relation_feature_names", core.RELATION_FEATURE_NAMES))
    probabilities, student, _ = core.fit_structure_student(
        artifact["relation_features"], llm_indices, llm_targets,
        alpha=float(config["ridge_alpha"]), cv_folds=5, seed=seed,
    )
    # The bounded implementation is algebraically identical and avoids an
    # O(|E||C|) scan on Coauthor-DBLP.
    policy_builder = (
        dblp.build_incidence_weights_bounded
        if int(artifact["candidate_v"].numel()) > 50_000
        else core.build_conservative_incidence_weights
    )
    full, full_policy = policy_builder(
        artifact["candidate_v"], artifact["candidate_e"], artifact["candidate_original"],
        probabilities, int(artifact["num_hyperedges"]),
        topk=int(config["addition_topk"]),
        threshold=float(config["addition_threshold"]),
        strength=float(config["addition_strength"]),
        original_threshold=float(config["original_threshold"]),
        original_strength=float(config["original_strength"]),
        addition_probability_power=float(config["addition_probability_power"]),
    )

    # Direct-teacher ablation: unscored relations receive probability zero, so
    # only cached LLM-scored relations can be inserted.
    direct_probability = torch.zeros_like(probabilities)
    direct_probability[llm_indices] = llm_targets
    direct, direct_policy = policy_builder(
        artifact["candidate_v"], artifact["candidate_e"], artifact["candidate_original"],
        direct_probability, int(artifact["num_hyperedges"]),
        topk=int(config["addition_topk"]),
        threshold=float(config["addition_threshold"]),
        strength=float(config["addition_strength"]),
        original_threshold=0.0,
        original_strength=0.0,
        addition_probability_power=float(config["addition_probability_power"]),
    )
    structures = {
        "hgnn": artifact["candidate_original"].detach().cpu().float(),
        "random_matched": make_random_matched(artifact, full, seed),
        "direct_llm": direct,
        "ridge_unweighted": make_constant_confidence(artifact, full),
        "full": full,
    }
    metadata = {
        "ridge_student": student,
        "full_policy_from_implementation": full_policy,
        "direct_llm_policy_from_implementation": direct_policy,
        "variants": {
            key: structure_summary(artifact, value, key) for key, value in structures.items()
        },
    }
    return structures, metadata


def run_dataset(name: str, device: torch.device, overwrite: bool) -> Dict[str, Any]:
    spec = DATASETS[name]
    artifact_path = Path(spec["artifact"])
    llm_path = Path(spec["llm_results"])
    if not artifact_path.is_file() or not llm_path.is_file():
        raise FileNotFoundError(f"Missing artifact or cached LLM results for {name}.")
    artifact = core.load_training_artifact(str(artifact_path))
    artifact["relation_feature_names"] = list(spec["relation_feature_names"])
    llm_indices, llm_targets, llm_summary = core.load_llm_targets(llm_path, artifact)
    config, config_source = load_config(spec)
    config["num_splits"] = min(10, int(artifact["train_masks"].shape[0]))
    structures, structure_metadata = build_structures(
        artifact, llm_indices, llm_targets, config, int(config["seed"])
    )
    dataset_dir = OUTPUT_ROOT / name
    dataset_dir.mkdir(parents=True, exist_ok=True)
    variants: Dict[str, Any] = {}
    for variant in VARIANT_ORDER:
        result_path = dataset_dir / f"{variant}.json"
        if result_path.is_file() and not overwrite:
            previous = json.loads(result_path.read_text(encoding="utf-8"))
            if (
                previous.get("artifact_id") == artifact["artifact_id"]
                and previous.get("training_config") == config
                and len(previous.get("splits", [])) == int(config["num_splits"])
            ):
                variants[variant] = previous
                print(f"[{name}] reuse {variant}", flush=True)
                continue
        print(f"[{name}] run {variant} ({VARIANT_LABELS[variant]})", flush=True)
        started = time.perf_counter()
        rows = [
            trainer.train_split(
                artifact, structures[variant], config, split, device, evaluate_test=True
            )[0]
            for split in range(int(config["num_splits"]))
        ]
        result = {
            "artifact_id": artifact["artifact_id"],
            "dataset": name,
            "dataset_display_name": spec["display_name"],
            "dataset_text_category": spec["text_category"],
            "variant": variant,
            "method": VARIANT_LABELS[variant],
            "training_config": config,
            "config_source": config_source,
            "checkpoint_selection": "validation_accuracy_then_macro_f1",
            "test_protocol": "evaluate_test_once_after_validation_checkpoint_selection",
            "structure": structure_metadata["variants"][variant],
            "splits": rows,
            "aggregate": {
                "validation_accuracy": aggregate(rows, "val_accuracy"),
                "validation_macro_f1": aggregate(rows, "val_macro_f1"),
                "test_accuracy": aggregate(rows, "test_accuracy"),
                "test_macro_f1": aggregate(rows, "test_macro_f1"),
            },
            "seconds": time.perf_counter() - started,
        }
        atomic_json(result_path, result)
        variants[variant] = result

    baseline = np.asarray(
        [float(row["test_accuracy"]) for row in variants["hgnn"]["splits"]]
    )
    for variant in VARIANT_ORDER:
        current = np.asarray(
            [float(row["test_accuracy"]) for row in variants[variant]["splits"]]
        )
        variants[variant]["paired_accuracy_delta_vs_hgnn"] = {
            "mean": float((current - baseline).mean()),
            "std": float((current - baseline).std(ddof=0)),
            "wins": int((current > baseline).sum()),
            "ties": int((current == baseline).sum()),
            "losses": int((current < baseline).sum()),
        }
    payload = {
        "dataset": name,
        "dataset_display_name": spec["display_name"],
        "dataset_text_category": spec["text_category"],
        "artifact_id": artifact["artifact_id"],
        "cached_llm": llm_summary,
        "api_called": False,
        "training_config": config,
        "config_source": config_source,
        "controlled_variables": [
            "artifact", "data_splits", "classifier_hyperparameters", "random_seeds",
            "validation_checkpoint_rule", "number_of_runs",
        ],
        "structure_metadata": structure_metadata,
        "variants": variants,
    }
    atomic_json(dataset_dir / "ablation_summary.json", payload)
    return payload


def render_markdown(results: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "# Component ablation study",
        "",
        "All entries are the mean ± population standard deviation over 10 paired runs. "
        "The classifier, split, seed, and validation-checkpoint protocol are fixed within each dataset.",
        "",
        "| Dataset | Text | Variant | Accuracy (%) | Macro-F1 (%) | Δ Acc. vs HGNN (pp) | Added incidences |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for result in results:
        for variant in VARIANT_ORDER:
            row = result["variants"][variant]
            acc = row["aggregate"]["test_accuracy"]
            f1 = row["aggregate"]["test_macro_f1"]
            delta = row["paired_accuracy_delta_vs_hgnn"]["mean"] * 100
            added = row["structure"]["selected_additions"]
            lines.append(
                f"| {result['dataset_display_name']} | "
                f"{'Yes' if result['dataset_text_category'] == 'with_text' else 'No'} | "
                f"{row['method']} | {acc['mean'] * 100:.2f} ± {acc['std'] * 100:.2f} | "
                f"{f1['mean'] * 100:.2f} ± {f1['std'] * 100:.2f} | {delta:+.2f} | {added} |"
            )
    lines.extend([
        "",
        "Variant definitions: `Random (matched)` preserves the full method's number and weight "
        "distribution of added incidences but randomizes their locations; `direct LLM` uses only "
        "the 400 cached teacher scores; `ridge (w/o confidence weights)` preserves ridge-selected "
        "locations but assigns their mean weight; `Full` uses ridge extrapolation and confidence weights.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets", nargs="+", choices=tuple(DATASETS), default=list(DATASETS),
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    device = core.resolve_device(args.device)
    print(f"device={device}; API calls are disabled", flush=True)
    results = [run_dataset(name, device, args.overwrite) for name in args.datasets]
    summary = {
        "experiment": "component_ablation",
        "api_called": False,
        "datasets": results,
    }
    atomic_json(OUTPUT_ROOT / "ablation_summary.json", summary)
    markdown = render_markdown(results)
    (OUTPUT_ROOT / "ablation_summary.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"summary={OUTPUT_ROOT.resolve()}")


if __name__ == "__main__":
    main()
