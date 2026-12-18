"""Complete a frozen Cora component ablation without changing Full or HGNN.

Reuse the verified strict-30 Full/HGNN/Direct and earlier supplemental controls.
Run ONLY two new controls, each on two datasets and 30 paired initializations:
cosine-supervised ridge (no LLM teacher), and within-edge mean added weights.
All inputs, transformations and statistics are frozen before the new tests.
No API call, hyperparameter search, or historical-result overwrite is permitted.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from llmHG import run_cora_strict_ablation as protocol

SOURCE = ROOT / "outputs/cora_strict_ablation_30runs/strict_ablation_summary.json"
MATCHED = ROOT / "outputs/cora_similarity_matched_ablation_30runs/strict_ablation_summary.json"
INDEPENDENT = ROOT / "outputs/cora_independent_similarity_20261015/comparison_summary.json"
OUT = ROOT / "outputs/cora_component_ablation_verified_20261015"
NEW_VARIANTS = ("no_llm_cosine_ridge", "uniform_mass_matched")
PRIMARY_CONTROLS = ("hgnn", "direct_llm", *NEW_VARIANTS)
LABELS = {"no_llm_cosine_ridge": "w/o LLM (cosine-supervised ridge)",
          "uniform_mass_matched": "w/o within-edge relative weighting (mass matched)"}
RULE = {
    "version": 1, "num_runs": 30, "api_called": False, "hyperparameter_search": False,
    "full_changed": False, "hgnn_changed": False,
    "new_controls": {
        "no_llm_cosine_ridge": {
            "targets": "clamp(relation_features[:,0],0,1) on the same 400 artifact sample indices",
            "reads_llm_targets": False, "uses_full_weights": False,
            "student": "same standardized ridge routine and frozen regularization",
            "structure": "same frozen Full thresholds, top-k, strengths, and powers",
            "scope": "total effect of teacher replacement, including changed score scale and selected structure",
        },
        "uniform_mass_matched": {
            "selection": "exactly Full's added incidence set",
            "new_weight": "mean of Full's positive added weights within each hyperedge",
            "original_weights": "unchanged",
            "preserves": "each hyperedge's number and total weight of added incidences, within float32 tolerance",
            "scope": "removes within-edge relative weighting; retains Full's across-edge budget",
        },
    },
    "seed_base": 2026, "data_split": "run modulo 10",
    "checkpoint": "validation Accuracy, then validation macro-F1",
    "test": "once per new saved run after validation checkpoint selection",
    "primary_comparisons": list(PRIMARY_CONTROLS),
    "multiplicity": "Holm correction across all 4 primary controls x 2 datasets",
    "primary_units": {"cora_text": "10 split means over 3 paired initializations each",
                      "cora_notext": "30 paired initializations on the same official split"},
    "limitations": [
        "Existing test sets and historically selected Full configurations are reused; this is a conditional ablation, not a new untouched holdout.",
        "Teacher replacement can change score calibration, selected counts and total mass under frozen thresholds.",
        "Direct removes extrapolation and consequently changes scoring coverage and graph density.",
        "Within-edge mean weights still depend on Full's selected incidences and per-edge total masses.",
        "Pointwise intervals are unadjusted; Holm-adjusted p-values define the eight-comparison family.",
        "Intervals describe variability under the existing data and splits, not universal dataset-level effects.",
    ],
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def immutable(path, payload):
    if path.exists():
        if read(path) != payload:
            raise ValueError(f"Immutable result mismatch: {path}")
    else:
        protocol.atomic_json(path, payload)


def cosine_teacher(artifact, config):
    """No LLM targets, Full weights or class labels enter this branch."""
    names = artifact["relation_feature_names"]
    assert names[0] in ("leave_one_out_text_cosine", "leave_one_out_numeric_feature_cosine")
    indices = torch.sort(artifact["sampled_candidate_indices"].detach().cpu().long()).values
    assert len(indices) == len(torch.unique(indices)) == 400
    relation = artifact["relation_features"].detach().cpu().float()
    targets = relation[indices, 0].clamp(0., 1.)
    scores, _ = protocol.core.fit_ridge_predict(
        relation[indices], targets, relation, float(config["ridge_alpha"]))
    weights, policy = protocol.policy_builder(artifact, scores, config)
    return weights, scores, indices, targets, policy


def mean_added_weights(artifact, full_weights):
    edge = artifact["candidate_e"].detach().cpu().long()
    original = artifact["candidate_original"].detach().cpu().bool()
    full = full_weights.detach().cpu().float()
    selected = (~original) & (full > 0)
    count = int(artifact["num_hyperedges"])
    n_added = torch.bincount(edge[selected], minlength=count)
    full_mass = torch.bincount(edge[selected], weights=full[selected].double(), minlength=count)
    means = full_mass / n_added.clamp_min(1)
    weights = full.clone()
    weights[selected] = means[edge[selected]].float()
    new_mass = torch.bincount(edge[selected], weights=weights[selected].double(), minlength=count)
    torch.testing.assert_close(full_mass, new_mass, rtol=1e-6, atol=1e-7)
    assert torch.equal(selected, (~original) & (weights > 0))
    assert torch.equal(weights[original], full[original])
    return weights, {"same_selected_set": True, "same_original_weights": True,
                     "same_per_edge_added_count": True,
                     "per_edge_mass_max_abs_error": float((full_mass - new_mass).abs().max()),
                     "mass_tolerance": {"relative": 1e-6, "absolute": 1e-7},
                     "changed_incidence_weights": int((weights != full).sum()),
                     "weight_change_l1": float((weights - full).abs().double().sum()),
                     "weight_change_max": float((weights - full).abs().max())}


def structure_diagnostics(artifact, weights, scores=None):
    edge = artifact["candidate_e"].cpu().long()
    original = artifact["candidate_original"].cpu().bool()
    added = (~original) & (weights > 0)
    count = int(artifact["num_hyperedges"])
    data = dict(protocol.summarize_weights(artifact, weights),
                weights_sha256=tensor_hash(weights),
                per_edge_added_count=torch.bincount(edge[added], minlength=count).tolist(),
                per_edge_added_mass=torch.bincount(edge[added], weights=weights[added].double(), minlength=count).tolist())
    if scores is not None:
        data["non_original_score_quantiles"] = {
            str(q): float(torch.quantile(scores[~original].double(), q)) for q in (0., .1, .25, .5, .75, .9, 1.)}
        data["scores_sha256"] = tensor_hash(scores)
    return data


def validate_rows(dataset):
    ref = sorted(dataset["variants"]["full"]["splits"], key=lambda r: r["run"])
    assert [r["run"] for r in ref] == list(range(30))
    for variant in dataset["variants"].values():
        assert variant["complete_method_config"] == dataset["complete_method_config"]
        rows = sorted(variant["splits"], key=lambda r: r["run"])
        assert len(rows) == 30
        for first, second in zip(ref, rows):
            assert all(first[k] == second[k] for k in ("run", "data_split", "model_seed"))
        for key in ("test_accuracy", "test_macro_f1"):
            actual = protocol.aggregate(rows, key)
            for stat in ("mean", "std"):
                assert math.isclose(actual[stat], variant["aggregate"][key][stat], abs_tol=1e-10)
    return ref


def prepare(data, device):
    name = data["dataset"]
    spec = protocol.first_ablation.DATASETS[name]
    artifact = protocol.core.load_training_artifact(str(spec["artifact"]))
    assert artifact["artifact_id"] == data["artifact_id"]
    config = copy.deepcopy(data["complete_method_config"])
    rows = validate_rows(data)
    historical = read(ROOT / "outputs/cora_similarity_matched_ablation_30runs" / name / "run_manifest.json")
    assert historical["source_summary_sha256"] == sha256(SOURCE)
    assert historical["complete_method_config"] == config
    assert historical["features_sha256"] == tensor_hash(artifact["features"])
    for key, expected in historical["masks_sha256"].items():
        assert tensor_hash(artifact[key]) == expected
    if name == "cora_text":
        assert len(torch.unique(artifact["train_masks"][:10], dim=0)) == 10
    else:
        for key in ("train_masks", "val_masks", "test_masks"):
            assert len(torch.unique(artifact[key][:10], dim=0)) == 1

    # Compute the independent branch first, explicitly forbidding target loading.
    with patch.object(protocol.core, "load_llm_targets", side_effect=AssertionError("No LLM teacher in cosine branch")):
        no_llm_weights, no_llm_scores, sample_indices, targets, no_llm_policy = cosine_teacher(artifact, config)

    core = protocol.core
    core.RELATION_FEATURE_NAMES = list(artifact["relation_feature_names"])
    indices, llm_targets, _ = core.load_llm_targets(Path(spec["llm_results"]), artifact)
    assert torch.equal(indices, sample_indices)
    full_scores, _, _ = core.fit_structure_student(artifact["relation_features"], indices, llm_targets,
                                                  float(config["ridge_alpha"]), 5, int(config["seed"]))
    full_weights, _ = protocol.policy_builder(artifact, full_scores, config)
    assert tensor_hash(full_weights) == historical["full_weights_sha256"]
    mean_weights, mean_audit = mean_added_weights(artifact, full_weights)
    directory = OUT / name
    diagnostics = {
        "full": structure_diagnostics(artifact, full_weights, full_scores),
        "no_llm_cosine_ridge": structure_diagnostics(artifact, no_llm_weights, no_llm_scores),
        "uniform_mass_matched": structure_diagnostics(artifact, mean_weights),
        "uniform_mass_invariants": mean_audit,
        "cosine_teacher": {"reads_llm_targets": False, "uses_full_weights": False,
                           "sample_indices_sha256": tensor_hash(indices), "target_sha256": tensor_hash(targets),
                           "target_count": len(targets), "policy": no_llm_policy},
    }
    manifest = {"protocol": RULE, "dataset": name, "artifact_id": artifact["artifact_id"] ,
                "complete_method_config": config,
                "artifact_file_sha256": sha256(spec["artifact"]), "teacher_cache_sha256": sha256(spec["llm_results"]),
                "input_tensor_sha256": {key: tensor_hash(artifact[key]) for key in (
                    "features", "labels", "train_masks", "val_masks", "test_masks", "candidate_v",
                    "candidate_e", "candidate_original", "relation_features", "sampled_candidate_indices")},
                "weights_sha256": {k: diagnostics[k]["weights_sha256"] for k in ("full", *NEW_VARIANTS)}}
    immutable(directory / "manifest.json", manifest)
    immutable(directory / "structure_audit.json", diagnostics)
    weight_file = directory / "frozen_weights.pt"
    frozen_weights = dict(full=full_weights, no_llm_cosine_ridge=no_llm_weights, uniform_mass_matched=mean_weights)
    if weight_file.exists():
        saved = core.torch_load(weight_file)
        for key, weight in frozen_weights.items():
            assert torch.equal(weight, saved[key])
    else:
        torch.save(frozen_weights, weight_file)

    replay_path = directory / "validation_replay.json"
    if replay_path.exists():
        replay = read(replay_path)
    else:
        reference = rows[0]
        validation_only = {key: value for key, value in artifact.items() if key != "test_masks"}
        replay_config = dict(config, seed=reference["model_seed"] - reference["data_split"])
        actual, _ = protocol.trainer.train_split(validation_only, full_weights, replay_config,
                                                reference["data_split"], device, evaluate_test=False)
        matched = actual["best_epoch"] == reference["best_epoch"] and all(
            math.isclose(actual[k], reference[k], abs_tol=1e-6) for k in ("val_accuracy", "val_macro_f1"))
        replay = {"matches_reference": matched, "test_evaluated": False, "observed": actual,
                  "reference": {k: reference[k] for k in ("best_epoch", "val_accuracy", "val_macro_f1")}}
        immutable(replay_path, replay)
    assert replay["matches_reference"], f"Full validation replay failed: {name}"
    print(f"[prepared] {name}: Full weights verified; no-LLM additions="
          f"{diagnostics['no_llm_cosine_ridge']['selected_additions']}; "
          f"relative weights changed={mean_audit['changed_incidence_weights']}", flush=True)
    return artifact, config, frozen_weights, diagnostics


def paired_primary(dataset, reference, comparison):
    ref = sorted(reference, key=lambda r: r["run"])
    other = sorted(comparison, key=lambda r: r["run"])
    assert len(ref) == len(other) == 30
    for a, b in zip(ref, other):
        assert all(a[k] == b[k] for k in ("run", "data_split", "model_seed"))
    delta = np.array([(a["test_accuracy"] - b["test_accuracy"]) * 100 for a, b in zip(ref, other)])
    if dataset == "cora_text":
        units = np.array([delta[[r["data_split"] == split for r in ref]].mean() for split in range(10)])
        assert all(sum(r["data_split"] == split for r in ref) == 3 for split in range(10))
        label = "split_mean_over_3_initializations"
    else:
        units, label = delta, "initialization_on_fixed_split"
    mean = float(units.mean())
    if np.all(units == units[0]):
        interval, p = [mean, mean], 1. if mean == 0. else 0.
    else:
        interval = list(map(float, stats.t.interval(.95, len(units)-1, loc=mean, scale=stats.sem(units))))
        p = float(stats.ttest_1samp(units, 0.).pvalue)
    run_level = protocol.paired_statistics(ref, other)
    if np.all(delta == delta[0]):
        run_level["confidence_interval_95"] = [float(delta[0])] * 2
        run_level["paired_t_test_p_value_two_sided"] = 1. if delta[0] == 0. else 0.
    return {"unit": label, "n_units": len(units), "mean_difference_pp": mean,
            "ci95_pp": interval, "p_two_sided": p, "unit_differences_pp": units.tolist(), "run_level": run_level}


def train_control(data, prepared, variant, device, freeze_hash):
    artifact, config, weights_by_name, _ = prepared
    weights = weights_by_name[variant]
    references = sorted(data["variants"]["full"]["splits"], key=lambda r: r["run"])
    rows = []
    directory = OUT / data["dataset"] / variant
    for ref in references:
        run = ref["run"]
        path = directory / "runs" / f"run_{run:02d}.json"
        if path.exists():
            row = read(path)
            assert row["frozen_protocol_sha256"] == freeze_hash
        else:
            conf = dict(config, seed=ref["model_seed"] - ref["data_split"])
            row, _ = protocol.trainer.train_split(artifact, weights, conf, ref["data_split"], device, evaluate_test=True)
            row.update({k: ref[k] for k in ("run", "data_split", "model_seed")})
            row["frozen_protocol_sha256"] = freeze_hash
            immutable(path, row)
        assert all(row[k] == ref[k] for k in ("run", "data_split", "model_seed"))
        rows.append(row)
        protocol.atomic_json(OUT / "run_state.json", {"stage": "new_controls", "dataset": data["dataset"],
                                                     "variant": variant, "completed_runs_in_variant": run+1})
        if (run + 1) % 10 == 0:
            print(f"[saved] {data['dataset']} {variant} {run+1}/30", flush=True)
    structure = protocol.summarize_weights(artifact, weights)
    result = {"dataset": data["dataset"], "artifact_id": data["artifact_id"], "variant": variant,
              "method": LABELS[variant], "num_runs": 30, "complete_method_config": config,
              "paired_protocol": data["variants"]["full"]["paired_protocol"],
              "control_rule": RULE["new_controls"][variant], "splits": rows,
              "structure_per_run": [dict(structure, run=r["run"]) for r in rows],
              "aggregate": {key: protocol.aggregate(rows, key) for key in ("test_accuracy", "test_macro_f1")},
              "paired_accuracy_vs_full": paired_primary(data["dataset"], references, rows)["run_level"]}
    result["aggregate"]["selected_additions"] = {"mean": float(structure["selected_additions"]), "std": 0.}
    immutable(directory / "result.json", result)
    return result


def run(device):
    source, matched = read(SOURCE), read(MATCHED)
    matched_map = {d["dataset"]: d for d in matched["datasets"]}
    assert source["num_runs"] == matched["num_runs"] == 30
    protected = [SOURCE, MATCHED, INDEPENDENT, ROOT / "llmHG/cora_text_llm_sr_hgnn.py",
                 ROOT / "llmHG/tune_cora_text_accuracy.py", ROOT / "dhgbench/lib_models/HNN/HGNN.py"]
    manifest = {"protocol": RULE, "code_sha256": sha256(__file__),
                "protected_source_hashes": {str(path): sha256(path) for path in protected},
                "runtime": {"torch": torch.__version__, "device": str(device), "cpu_threads": torch.get_num_threads(),
                            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None}}
    immutable(OUT / "run_manifest.json", manifest)
    prepared = {d["dataset"]: prepare(d, device) for d in source["datasets"]}
    freeze = {"protocol": RULE, "all_weights_prepared_before_new_tests": True,
              "run_manifest_sha256": sha256(OUT / "run_manifest.json"),
              "datasets": {d["dataset"]: {"manifest_sha256": sha256(OUT / d["dataset"] / "manifest.json"),
                                           "structure_audit_sha256": sha256(OUT / d["dataset"] / "structure_audit.json")}
                           for d in source["datasets"]}}
    immutable(OUT / "frozen_protocol.json", freeze)
    freeze_hash = sha256(OUT / "frozen_protocol.json")
    results = []
    for data in source["datasets"]:
        combined = copy.deepcopy(data)
        name = data["dataset"]
        assert matched_map[name]["complete_method_config"] == data["complete_method_config"]
        for key, variant in data["variants"].items():
            assert variant == matched_map[name]["variants"][key]
        combined["variants"]["similarity_matched"] = copy.deepcopy(matched_map[name]["variants"]["similarity_matched"])
        for variant in NEW_VARIANTS:
            combined["variants"][variant] = train_control(data, prepared[name], variant, device, freeze_hash)
        validate_rows(combined)
        combined["primary_statistics"] = {v: paired_primary(name, combined["variants"]["full"]["splits"],
                                                           combined["variants"][v]["splits"]) for v in PRIMARY_CONTROLS}
        combined["structure_audit"] = prepared[name][3]
        results.append(combined)
    comparisons = [d["primary_statistics"][v] for d in results for v in PRIMARY_CONTROLS]
    previous = 0.
    for rank, comparison in enumerate(sorted(comparisons, key=lambda p: p["p_two_sided"])):
        previous = max(previous, min(1., comparison["p_two_sided"] * (8 - rank)))
        comparison["p_holm_family8"] = previous
    for path, digest in manifest["protected_source_hashes"].items():
        assert sha256(path) == digest, f"Protected source changed: {path}"
    output = {"status": "complete", "experiment": "frozen_component_ablation_verified",
              "num_runs": 30, "api_called": False, "method_changed": False, "protocol": RULE,
              "new_training_runs": 120, "validation_only_replays": 2, "frozen_protocol_sha256": freeze_hash,
              "source_summary": str(SOURCE), "datasets": results,
              "independent_similarity_reference": {"source": str(INDEPENDENT), "summary": read(INDEPENDENT)}}
    immutable(OUT / "comparison_summary.json", output)
    protocol.atomic_json(OUT / "run_state.json", {"stage": "complete", "new_training_runs": 120,
                                                 "protected_sources_unchanged": True, "api_called": False})
    for data in results:
        print(json.dumps({"dataset": data["dataset"],
                          "primary": data["primary_statistics"],
                          "accuracy": {k: v["aggregate"]["test_accuracy"] for k,v in data["variants"].items() if k in ("full", *PRIMARY_CONTROLS)}}), flush=True)


def self_test():
    artifact = {"candidate_e": torch.tensor([0,0,0,1,1,2]),
                "candidate_original": torch.tensor([True,False,False,True,False,True]), "num_hyperedges": 4}
    full = torch.tensor([.9,.8,.2,1.,.3,.7])
    weights, audit = mean_added_weights(artifact, full)
    torch.testing.assert_close(weights, torch.tensor([.9,.5,.5,1.,.3,.7]))
    assert audit["changed_incidence_weights"] == 2
    relation = torch.linspace(-.2, 1.2, 402).view(-1,1)
    test_artifact = {"sampled_candidate_indices": torch.arange(399,-1,-1),
                     "relation_feature_names": ["leave_one_out_text_cosine"], "relation_features": relation}
    with patch.object(protocol.core, "load_llm_targets", side_effect=AssertionError("Forbidden")), \
            patch.object(protocol, "policy_builder", return_value=(torch.ones(402), {})):
        _, scores, indices, _, _ = cosine_teacher(test_artifact, {"ridge_alpha": .1})
    assert torch.equal(indices, torch.arange(400)) and scores.shape == (402,)
    reference = [dict(run=i,data_split=i%10,model_seed=2026+i,test_accuracy=.8) for i in range(30)]
    controls = [dict(r,test_accuracy=r["test_accuracy"] - .001 * (r["data_split"]+1)) for r in reference]
    result = paired_primary("cora_text", reference, controls)
    assert result["n_units"] == 10 and math.isclose(result["mean_difference_pp"], .55)
    assert paired_primary("cora_notext", reference, reference)["p_two_sided"] == 1.
    print("Self-test passed: mass invariants, empty edges, independent teacher, grouped inference.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("self-test", "run"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.action == "self-test":
        self_test()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    lock = OUT / "running.lock"
    descriptor = os.open(str(lock), os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump({"pid": os.getpid(), "started_at_unix": time.time()}, stream)
        with patch("requests.sessions.Session.request", side_effect=RuntimeError("API/network requests forbidden in this ablation")):
            run(protocol.core.resolve_device(args.device))
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
