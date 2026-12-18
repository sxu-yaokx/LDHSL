"""Add a pre-specified cosine-selection control to the frozen Cora ablation.

The new control uses no LLM scores for selection. Per-edge addition counts and
weight multisets are inherited from Full, making it a conditional selection
control, NOT an entirely LLM-free pipeline. No API or parameter search is used.
Existing HGNN/Full results are read-only. Each new run is saved for resumption.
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

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from llmHG import run_cora_strict_ablation as protocol

SOURCE = ROOT / "outputs/cora_strict_ablation_30runs/strict_ablation_summary.json"
OUTPUT = ROOT / "outputs/cora_similarity_matched_ablation_30runs"
VARIANT = "similarity_matched"
METHOD = "HGNN + cosine selection (matched per-edge counts and weights)"
RULE = {
    "version": 1,
    "selection": "descending relation_features[:, 0] within each hyperedge's non-original candidate set",
    "ties": "stable ascending candidate index",
    "addition_count": "same as frozen Full in each hyperedge",
    "weights": "Full's per-edge added-weight multiset, descending weights assigned to descending cosine ranks",
    "original_relations": "preserve Full weights exactly",
    "selection_uses_llm_scores": False,
    "budget_and_weight_template_uses_full": True,
    "api_called": False,
    "hyperparameter_search": False,
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_hash(value):
    tensor = value.detach().cpu().contiguous()
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


def cosine_matched_weights(candidate_e, original, cosine, full_weights, num_edges):
    edge = candidate_e.detach().cpu().long()
    original = original.detach().cpu().bool()
    cosine = cosine.detach().cpu().float()
    full_weights = full_weights.detach().cpu().float()
    if not (edge.shape == original.shape == cosine.shape == full_weights.shape):
        raise ValueError("Candidate tensors must have identical shapes.")
    if not torch.isfinite(cosine).all() or not torch.isfinite(full_weights).all():
        raise ValueError("Non-finite similarity or weight.")
    if bool((edge[1:] < edge[:-1]).any()) or bool((full_weights < 0).any()):
        raise ValueError("Candidates must be edge-sorted and weights nonnegative.")
    if edge.numel() and (int(edge.min()) < 0 or int(edge.max()) >= num_edges):
        raise ValueError("Hyperedge index outside expected range.")
    out = torch.where(original, full_weights, torch.zeros_like(full_weights))
    offsets = torch.cat((torch.zeros(1, dtype=torch.long),
                         torch.bincount(edge, minlength=num_edges).cumsum(0)))
    per_edge = []
    for e in range(num_edges):
        first, last = int(offsets[e]), int(offsets[e + 1])
        candidates = (~original[first:last]).nonzero(as_tuple=False).view(-1) + first
        selected = candidates[full_weights[candidates] > 0]
        count = selected.numel()
        chosen = candidates[torch.argsort(cosine[candidates], descending=True, stable=True)[:count]]
        ranked_weights = torch.sort(full_weights[selected], descending=True).values
        out[chosen] = ranked_weights
        new_selected = candidates[out[candidates] > 0]
        assert new_selected.numel() == count
        assert torch.equal(torch.sort(out[new_selected]).values,
                           torch.sort(full_weights[selected]).values)
        assert math.isclose(float(out[new_selected].double().sum()),
                            float(full_weights[selected].double().sum()), abs_tol=1e-12)
        per_edge.append({"hyperedge": e, "additions": count,
                         "added_weight_sum": float(ranked_weights.double().sum()),
                         "selected_candidate_indices": chosen.tolist()})
    assert torch.equal(out[original], full_weights[original])
    new_mask = (~original) & (out > 0)
    ref_mask = (~original) & (full_weights > 0)
    overlap = int((new_mask & ref_mask).sum())
    union = int((new_mask | ref_mask).sum())
    audit = {
        "per_edge_count_and_weight_multiset_exact_match": True,
        "original_weights_unchanged": True,
        "num_hyperedges_checked": num_edges,
        "num_additions": int(new_mask.sum()),
        "same_selected_as_full": overlap,
        "different_selected_from_full": int(new_mask.sum()) - overlap,
        "overlap_fraction": overlap / max(1, int(new_mask.sum())),
        "selection_jaccard": overlap / max(1, union),
        "mean_selected_cosine": float(cosine[new_mask].mean()),
        "full_mean_selected_cosine": float(cosine[ref_mask].mean()),
        "per_edge": per_edge,
    }
    return out, audit


def self_test():
    edge = torch.tensor([0, 0, 0, 0, 1, 1, 1, 2])
    original = torch.tensor([True, False, False, False, True, False, False, True])
    cosine = torch.tensor([0., .1, .9, .7, 0., .5, .5, 0.])
    reference = torch.tensor([.8, .2, 0., .6, 1., 0., .4, .9])
    expected = torch.tensor([.8, 0., .6, .2, 1., .4, 0., .9])
    actual, audit = cosine_matched_weights(edge, original, cosine, reference, 4)
    assert torch.equal(actual, expected), (actual, expected)
    assert audit["num_additions"] == 3
    assert audit["num_hyperedges_checked"] == 4
    print("self-test passed: exact matching, stable ties, original weights, empty edges", flush=True)


def prepare_dataset(dataset, device):
    name = dataset["dataset"]
    out_dir = OUTPUT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = protocol.first_ablation.DATASETS[name]
    core = protocol.core
    artifact = core.load_training_artifact(str(spec["artifact"]))
    assert artifact["artifact_id"] == dataset["artifact_id"]
    assert dataset["num_runs"] == 30
    reference_rows = sorted(dataset["variants"]["full"]["splits"], key=lambda row: row["run"])
    assert [row["run"] for row in reference_rows] == list(range(30)), "Frozen Full must contain runs 0-29 exactly once"
    names = list(artifact["relation_feature_names"])
    assert names[0] in ("leave_one_out_text_cosine", "leave_one_out_numeric_feature_cosine")
    core.RELATION_FEATURE_NAMES = names
    config = copy.deepcopy(dataset["complete_method_config"])
    indices, targets, _ = core.load_llm_targets(Path(spec["llm_results"]), artifact)
    probability, _, _ = core.fit_structure_student(
        artifact["relation_features"], indices, targets,
        alpha=float(config["ridge_alpha"]), cv_folds=5, seed=int(config["seed"])
    )
    full_weights, full_policy = protocol.policy_builder(artifact, probability, config)
    for key in ("selected_additions", "original_incidence", "kept_original", "downweighted_original"):
        assert full_policy[key] == dataset["full_policy"][key], (name, key)
    full_summary = protocol.summarize_weights(artifact, full_weights)
    saved_structure = dataset["variants"]["full"]["structure_per_run"][0]
    for key in ("selected_additions", "active_original"):
        assert full_summary[key] == saved_structure[key]
    assert math.isclose(full_summary["addition_weight_sum"],
                        saved_structure["addition_weight_sum"], rel_tol=1e-6)
    weights, audit = cosine_matched_weights(
        artifact["candidate_e"], artifact["candidate_original"],
        artifact["relation_features"][:, 0], full_weights, int(artifact["num_hyperedges"])
    )
    manifest = {
        "dataset": name, "artifact_id": artifact["artifact_id"], "num_runs": 30,
        "source_summary_sha256": sha256(SOURCE), "complete_method_config": config,
        "control_rule": RULE, "full_weights_sha256": tensor_hash(full_weights),
        "similarity_weights_sha256": tensor_hash(weights),
        "features_sha256": tensor_hash(artifact["features"]),
        "masks_sha256": {key: tensor_hash(artifact[key])
                         for key in ("train_masks", "val_masks", "test_masks")},
        "runtime": {"torch": torch.__version__, "device": str(device),
                    "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                    "cpu_threads": torch.get_num_threads()},
    }
    manifest_path = out_dir / "run_manifest.json"
    if manifest_path.is_file():
        assert json.loads(manifest_path.read_text(encoding="utf-8")) == manifest, "Resume manifest mismatch"
    else:
        protocol.atomic_json(manifest_path, manifest)
    protocol.atomic_json(out_dir / "structure_audit.json", audit)
    weight_path = out_dir / "matched_incidence_weights.pt"
    if not weight_path.exists():
        torch.save(weights, weight_path)
    print(f"[{name}] matched {audit['num_additions']} additions; "
          f"changed {audit['different_selected_from_full']} locations; "
          f"overlap={audit['overlap_fraction']:.3f}", flush=True)

    # Reconstruct one frozen validation-selected checkpoint before reusing Full.
    # This replay does not access the test set or replace its saved results.
    replay_path = out_dir / "reference_validation_replay.json"
    ref = sorted(dataset["variants"]["full"]["splits"], key=lambda row: row["run"])[0]
    replay_config = dict(config, seed=int(ref["model_seed"]) - int(ref["data_split"]))
    if replay_path.exists():
        replay = json.loads(replay_path.read_text(encoding="utf-8"))
    else:
        row, _ = protocol.trainer.train_split(artifact, full_weights, replay_config,
                                              int(ref["data_split"]), device, evaluate_test=False)
        matched = (row["best_epoch"] == ref["best_epoch"] and
                   all(math.isclose(row[key], ref[key], abs_tol=1e-6, rel_tol=0)
                       for key in ("val_accuracy", "val_macro_f1")))
        replay = {"matches_frozen_reference": matched, "test_evaluated": False,
                  "observed": row, "reference": {key: ref[key] for key in
                      ("best_epoch", "val_accuracy", "val_macro_f1", "model_seed", "data_split")}}
        protocol.atomic_json(replay_path, replay)
    if not replay["matches_frozen_reference"]:
        raise RuntimeError(f"{name}: validation replay differs; inspect before claiming paired comparability")
    return artifact, weights, config, audit, out_dir


def run_dataset(dataset, device):
    artifact, weights, config, audit, out_dir = prepare_dataset(dataset, device)
    run_dir = out_dir / "runs"
    run_dir.mkdir(exist_ok=True)
    rows, structures = [], []
    for ref in sorted(dataset["variants"]["full"]["splits"], key=lambda row: row["run"]):
        run = int(ref["run"])
        run_path = run_dir / f"run_{run:02d}.json"
        if run_path.exists():
            row = json.loads(run_path.read_text(encoding="utf-8"))
        else:
            run_config = dict(config, seed=int(ref["model_seed"]) - int(ref["data_split"]))
            row, _ = protocol.trainer.train_split(
                artifact, weights, run_config, int(ref["data_split"]), device, evaluate_test=True
            )
            row.update({key: ref[key] for key in ("run", "data_split", "model_seed")})
            protocol.atomic_json(run_path, row)
        for key in ("run", "data_split", "model_seed"):
            assert row[key] == ref[key]
        rows.append(row)
        structures.append({"run": run, **protocol.summarize_weights(artifact, weights)})
        print(f"[{dataset['dataset']}] run {run+1:02d}/30 saved; epoch={row['best_epoch']}", flush=True)
    aggregate = {name: protocol.aggregate(rows, key) for name, key in
                 (("validation_accuracy", "val_accuracy"), ("validation_macro_f1", "val_macro_f1"),
                  ("test_accuracy", "test_accuracy"), ("test_macro_f1", "test_macro_f1"))}
    aggregate["selected_additions"] = protocol.aggregate(structures, "selected_additions")
    result = {
        "artifact_id": dataset["artifact_id"], "dataset": dataset["dataset"],
        "dataset_display_name": dataset["dataset_display_name"],
        "dataset_text_category": dataset["dataset_text_category"],
        "variant": VARIANT, "method": METHOD, "num_runs": 30,
        "complete_method_config": config, "config_source": dataset["config_source"],
        "paired_protocol": dataset["variants"]["full"]["paired_protocol"],
        "control_rule": RULE, "structure_audit": audit,
        "splits": rows, "structure_per_run": structures, "aggregate": aggregate,
        "paired_accuracy_vs_full": protocol.paired_statistics(
            sorted(dataset["variants"]["full"]["splits"], key=lambda row: row["run"]), rows),
    }
    protocol.atomic_json(out_dir / f"{VARIANT}.json", result)
    combined = copy.deepcopy(dataset)
    combined["variants"][VARIANT] = result
    protocol.atomic_json(out_dir / "strict_ablation_summary.json", combined)
    return combined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--self-test-only", action="store_true")
    args = parser.parse_args()
    self_test()
    if args.self_test_only:
        return
    device = protocol.core.resolve_device(args.device)
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    assert {d["dataset"] for d in source["datasets"]} == {"cora_text", "cora_notext"}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock_path = OUTPUT / "running.lock"
    with lock_path.open("x", encoding="utf-8") as lock:
        lock.write(str(os.getpid()))
    try:
        started = time.time()
        results = [run_dataset(dataset, device) for dataset in source["datasets"]]
        # Family of two newly planned Full-vs-Similarity comparisons.
        ranked = sorted((d["variants"][VARIANT]["paired_accuracy_vs_full"]["paired_t_test_p_value_two_sided"], i)
                        for i, d in enumerate(results))
        running_max = 0.0
        for rank, (p_value, index) in enumerate(ranked):
            running_max = max(running_max, min(1.0, p_value * (len(ranked) - rank)))
            results[index]["variants"][VARIANT]["paired_accuracy_vs_full"]["holm_p_two_new_comparisons"] = running_max
        payload = {"experiment": "cora_strict_ablation_plus_cosine_selection", "num_runs": 30,
                   "api_called": False, "method_changed": False, "full_runs_reused": True,
                   "control_rule": RULE, "source_summary": str(SOURCE),
                   "seconds_this_invocation": time.time() - started, "datasets": results}
        protocol.atomic_json(OUTPUT / "strict_ablation_summary.json", payload)
        for data in results:
            control = data["variants"][VARIANT]
            acc = control["aggregate"]["test_accuracy"]
            paired = control["paired_accuracy_vs_full"]
            print(f"FINAL {data['dataset']}: similarity={acc['mean']*100:.4f}% "
                  f"sd={acc['std']*100:.4f}; Full-minus-Similarity={paired['mean']:+.4f} pp; "
                  f"CI={paired['confidence_interval_95']}; Holm p={paired['holm_p_two_new_comparisons']:.6g}", flush=True)
        print(f"COMPLETE {OUTPUT}", flush=True)
    finally:
        lock_path.unlink()


if __name__ == "__main__":
    main()
