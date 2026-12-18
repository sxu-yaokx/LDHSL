"""Pre-specified equal NEW structural-search budgets, not equal historical tuning.

Cosine builds its own weights from pre-LLM evidence and never reads LLM targets.
Ridge uses the existing 400 cached judgments. Both share a fixed HGNN backbone,
12 structural configurations, and validation-only selection. All four winning
configurations are frozen before any new test evaluation. Old files stay intact.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from llmHG import run_cora_strict_ablation as protocol

OUT = ROOT / "outputs/cora_independent_similarity_20261015"
DATASETS = ("cora_text", "cora_notext")
METHODS = ("cosine", "ridge")
GRID = [dict(addition_topk=k, addition_strength=s)
        for k, s in itertools.product((1, 2, 3), (.03, .1, .3, 1.))]
BACKBONES = {
    "cora_text": dict(hidden_channels=64, dropout=.4, lr=.005,
                      weight_decay=.0001, epochs=150, patience=30),
    "cora_notext": dict(hidden_channels=384, dropout=.7, lr=.015,
                        weight_decay=.00001, epochs=300, patience=60),
}
RIDGE_ALPHA = {"cora_text": .1, "cora_notext": 3.}
ARTIFACT_IDS = {"cora_text": "7b5de3e460facfbc920e",
                "cora_notext": "e7965e740b328d08c71c"}
RULE = {
    "version": 1, "api_called": False,
    "comparison_scope": "equal new structural search only; not equal historical tuning",
    "candidate_pool": "shared pre-LLM feature-similarity candidate artifacts",
    "cosine_score": "clamp(relation_features[:, 0], 0, 1)",
    "cosine_reads_llm_scores": False, "cosine_inherits_full_weights": False,
    "cosine_inherits_full_addition_counts": False,
    "ridge_scores": "ridge predictions fitted to 400 cached LLM targets; fixed ridge alpha",
    "backbone_source": "frozen strict-30 configuration; historically selected, shared within dataset",
    "grid": GRID, "backbones": BACKBONES, "ridge_alpha": RIDGE_ALPHA,
    "fixed_structure": dict(addition_threshold=0., addition_probability_power=1.,
                            original_threshold=0., original_strength=0.),
    "original_incidence_weights": 1.,
    "new_configurations_per_method_per_dataset": 12,
    "validation_runs_per_configuration": 10, "validation_seed_base": 10026,
    "selection": "mean validation accuracy, then mean validation macro-F1, then earlier grid index",
    "final_runs": 30, "final_seed_base": 2026,
    "split_rule": "run modulo 10: Cora-T ten different masks; Cora-N repeated official mask",
    "checkpoint": "validation accuracy then validation macro-F1",
    "test_access": "only after all four configurations have been frozen",
    "limitations": [
        "Existing Cora test sets were used in earlier experiments; this is not a new untouched holdout.",
        "Backbone and ridge regularization retain historical choices; only the new structural budget is matched.",
        "Intervals describe variability conditional on the existing datasets and splits, not dataset-level generalization.",
    ],
}


def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest_tensor(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def immutable_json(path, payload):
    if path.exists():
        if read(path) != payload:
            raise ValueError(f"Frozen file mismatch: {path}")
    else:
        protocol.atomic_json(path, payload)


def scoring(artifact, dataset, method):
    """The cosine branch can run when the LLM target loader is unavailable."""
    if method == "cosine":
        names = artifact["relation_feature_names"]
        if names[0] not in ("leave_one_out_text_cosine", "leave_one_out_numeric_feature_cosine"):
            raise ValueError("Unexpected pre-LLM cosine feature.")
        scores = artifact["relation_features"][:, 0].detach().cpu().float().clone()
        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite cosine.")
        return scores.clamp(0., 1.), {"reads_llm_scores": False, "inherits_full_weights": False}
    if method != "ridge":
        raise ValueError(method)
    core = protocol.core
    core.RELATION_FEATURE_NAMES = list(artifact["relation_feature_names"])
    path = protocol.first_ablation.DATASETS[dataset]["llm_results"]
    indices, targets, _ = core.load_llm_targets(Path(path), artifact)
    if len(indices) != 400:
        raise ValueError(f"Expected the existing 400 cached scores, got {len(indices)}")
    scores, fit, _ = core.fit_structure_student(
        artifact["relation_features"], indices, targets,
        alpha=RIDGE_ALPHA[dataset], cv_folds=5, seed=2026)
    return scores, {"reads_llm_scores": True, "cached_targets": len(indices),
                    "cache_sha256": digest_file(path), "fit": fit}


def config_for(dataset, grid_index):
    return dict(BACKBONES[dataset], **RULE["fixed_structure"], **GRID[grid_index],
                normalization="symmetric", seed=RULE["validation_seed_base"], num_splits=10,
                ridge_alpha=RIDGE_ALPHA[dataset])


def initialize(device):
    artifacts = {}
    inputs = {}
    for dataset in DATASETS:
        path = protocol.first_ablation.DATASETS[dataset]["artifact"]
        artifact = protocol.core.load_training_artifact(str(path))
        assert artifact["artifact_id"] == ARTIFACT_IDS[dataset]
        assert artifact["train_masks"].shape[0] >= 10
        artifacts[dataset] = artifact
        inputs[dataset] = {"artifact_id": artifact["artifact_id"],
                           "artifact_path": str(path), "artifact_sha256": digest_file(path),
                           "tensor_sha256": {key: digest_tensor(artifact[key]) for key in (
                               "features", "labels", "train_masks", "val_masks", "test_masks",
                               "candidate_v", "candidate_e", "candidate_original", "relation_features")}}
    manifest = {"protocol": RULE, "inputs": inputs,
                "code_sha256": digest_file(__file__),
                "runtime": {"torch": torch.__version__, "device": str(device),
                            "cpu_threads": torch.get_num_threads(),
                            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None}}
    immutable_json(OUT / "search_manifest.json", manifest)
    return artifacts


def train_one(artifact, weights, config, run, device, final):
    split = run % 10
    seed_base = RULE["final_seed_base"] if final else RULE["validation_seed_base"]
    training_config = dict(config, seed=seed_base + run - split)
    # No key exists through which train_split could obtain a test mask during search.
    training_artifact = artifact if final else {k: v for k, v in artifact.items() if k != "test_masks"}
    row, _ = protocol.trainer.train_split(training_artifact, weights, training_config,
                                         split, device, evaluate_test=final)
    row.update(run=run, data_split=split, model_seed=seed_base + run)
    if not final:
        assert not any(k.startswith("test_") for k in row)
    return row


def run_search(artifacts, device):
    selected = {}
    all_scores = {}
    for dataset in DATASETS:
        selected[dataset] = {}
        artifact = artifacts[dataset]
        for method in METHODS:
            scores, evidence = scoring(artifact, dataset, method)
            all_scores[(dataset, method)] = scores
            evidence.update(score_sha256=digest_tensor(scores))
            immutable_json(OUT / dataset / method / "score_provenance.json", evidence)
            trials = []
            for index in range(len(GRID)):
                config = config_for(dataset, index)
                weights, _ = protocol.policy_builder(artifact, scores, config)
                directory = OUT / dataset / method / "validation" / f"trial_{index:02d}"
                rows = []
                for run in range(10):
                    path = directory / f"run_{run:02d}.json"
                    if path.exists():
                        row = read(path)
                        assert row["run"] == run and row["model_seed"] == 10026 + run
                        assert not any(k.startswith("test_") for k in row)
                    else:
                        row = train_one(artifact, weights, config, run, device, final=False)
                        protocol.atomic_json(path, row)
                    rows.append(row)
                trial = {"grid_index": index, "config": config,
                         "mean_val_accuracy": protocol.aggregate(rows, "val_accuracy")["mean"],
                         "mean_val_macro_f1": protocol.aggregate(rows, "val_macro_f1")["mean"],
                         "splits": rows, "weights_sha256": digest_tensor(weights),
                         "structure": protocol.summarize_weights(artifact, weights)}
                immutable_json(directory / "summary.json", trial)
                trials.append(trial)
                protocol.atomic_json(OUT / "search_state.json", {
                    "stage": "validation_search", "dataset": dataset, "method": method,
                    "completed_configurations_for_current_method": index + 1,
                    "total_configurations_per_method": len(GRID), "test_evaluated_in_search": False})
                print(f"[validation] {dataset} {method} {index+1}/12 "
                      f"val_acc={trial['mean_val_accuracy']:.6f}", flush=True)
            winner = max(trials, key=lambda t: (t["mean_val_accuracy"], t["mean_val_macro_f1"], -t["grid_index"]))
            selected[dataset][method] = winner
    frozen = {"protocol": RULE, "selection_only_used_validation": True,
              "all_four_selected_before_new_tests": True, "selected": selected}
    immutable_json(OUT / "frozen_selection.json", frozen)
    return selected, all_scores


def finalize(artifacts, selected, all_scores, device):
    frozen_hash = digest_file(OUT / "frozen_selection.json")
    datasets = []
    for dataset in DATASETS:
        methods = {}
        artifact = artifacts[dataset]
        for method in METHODS:
            choice = selected[dataset][method]
            config = choice["config"]
            weights, _ = protocol.policy_builder(artifact, all_scores[(dataset, method)], config)
            assert digest_tensor(weights) == choice["weights_sha256"]
            rows = []
            for run in range(30):
                path = OUT / dataset / method / "final" / f"run_{run:02d}.json"
                if path.exists():
                    row = read(path)
                    assert row["run"] == run and row["model_seed"] == 2026 + run
                    assert row["frozen_selection_sha256"] == frozen_hash
                else:
                    row = train_one(artifact, weights, config, run, device, final=True)
                    row["frozen_selection_sha256"] = frozen_hash
                    protocol.atomic_json(path, row)
                rows.append(row)
                if (run + 1) % 10 == 0:
                    print(f"[final] {dataset} {method} {run+1}/30 saved", flush=True)
            methods[method] = {"selected_config": config,
                               "selection": {k: choice[k] for k in ("grid_index", "mean_val_accuracy", "mean_val_macro_f1")},
                               "structure": choice["structure"], "splits": rows,
                               "aggregate": {k: protocol.aggregate(rows, k) for k in ("test_accuracy", "test_macro_f1")}}
        paired = protocol.paired_statistics(methods["ridge"]["splits"], methods["cosine"]["splits"])
        differences = np.array([r["test_accuracy"] - c["test_accuracy"] for r, c in
                                zip(methods["ridge"]["splits"], methods["cosine"]["splits"])]) * 100.
        if bool(np.all(differences == differences[0])):
            paired["confidence_interval_95"] = [float(differences[0])] * 2
            paired["paired_t_test_p_value_two_sided"] = 1. if differences[0] == 0. else 0.
        datasets.append({"dataset": dataset, "methods": methods, "paired_full_minus_cosine": paired})
    ordered = sorted(range(2), key=lambda i: datasets[i]["paired_full_minus_cosine"]["paired_t_test_p_value_two_sided"])
    adjusted = 0.
    for rank, index in enumerate(ordered):
        result = datasets[index]["paired_full_minus_cosine"]
        adjusted = max(adjusted, min(1., (2 - rank) * result["paired_t_test_p_value_two_sided"]))
        result["p_value_holm_two_datasets"] = adjusted
    summary = {"status": "complete", "api_called": False, "protocol": RULE,
               "frozen_selection_sha256": frozen_hash, "datasets": datasets}
    immutable_json(OUT / "comparison_summary.json", summary)
    protocol.atomic_json(OUT / "search_state.json", {
        "stage": "complete", "validation_configurations": 48, "validation_training_runs": 480,
        "final_test_runs": 120, "test_evaluated_in_search": False,
        "frozen_selection_sha256": frozen_hash})
    for dataset in datasets:
        print(json.dumps({"dataset": dataset["dataset"],
                          "accuracy": {m: v["aggregate"]["test_accuracy"] for m, v in dataset["methods"].items()},
                          "paired": dataset["paired_full_minus_cosine"]}), flush=True)


def self_test():
    artifact = {"relation_feature_names": ["leave_one_out_numeric_feature_cosine"],
                "relation_features": torch.tensor([[-.2], [.7], [1.2], [.9]]),
                "candidate_v": torch.tensor([0, 1, 2, 3]),
                "candidate_e": torch.tensor([0, 0, 0, 0]),
                "candidate_original": torch.tensor([True, False, False, False]), "num_hyperedges": 1}
    with patch.object(protocol.core, "load_llm_targets", side_effect=AssertionError("LLM scores are forbidden")):
        scores, provenance = scoring(artifact, "cora_notext", "cosine")
        weights, _ = protocol.policy_builder(artifact, scores, config_for("cora_notext", 0))
    torch.testing.assert_close(weights, torch.tensor([1., 0., .03, 0.]))
    assert provenance["reads_llm_scores"] is False
    assert len(GRID) == 12 and len({json.dumps(x, sort_keys=True) for x in GRID}) == 12
    with patch.object(protocol.trainer, "train_split") as train:
        train.return_value = ({"val_accuracy": .5}, None)
        train_one(dict(artifact, test_masks=torch.ones(1)), weights,
                  config_for("cora_notext", 0), 12, torch.device("cpu"), False)
        assert "test_masks" not in train.call_args.args[0]
        assert train.call_args.kwargs["evaluate_test"] is False
        assert train.call_args.args[2]["seed"] + train.call_args.args[3] == 10038
    print("Self-test passed: no teacher access, independent weights, validation isolation, seed alignment.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("self-test", "run"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.action == "self-test":
        self_test()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    lock = OUT / "run.lock"
    descriptor = os.open(str(lock), os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump({"pid": os.getpid(), "started_at_unix": time.time()}, stream)
        device = protocol.core.resolve_device(args.device)
        artifacts = initialize(device)
        selected, scores = run_search(artifacts, device)
        finalize(artifacts, selected, scores, device)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
