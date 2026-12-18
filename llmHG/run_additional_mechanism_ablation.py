"""Frozen validation-audit mechanism ablations on four additional datasets.

The method, original HGNN and historical outputs are read-only.  Cached teacher
scores are reused.  Original training nodes are split into fit/checkpoint sets;
original validation nodes are audited once after checkpoint selection.  Original
test masks are removed and labels outside train|validation are hidden per run.
"""
from __future__ import annotations

import argparse
import copy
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
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from llmHG import run_additional_strict_ablation as additional
from llmHG import run_cora_component_ablation_verified as verified
from llmHG import run_cora_extended_validation_ablation as extended
from llmHG import run_cora_strict_ablation as base

OUT = ROOT / "outputs/additional_mechanism_ablation_20261016"
HISTORY = ROOT / "outputs/additional_strict_ablation_30runs"
NAMES = tuple(additional.DATASET_NAMES)
VARIANTS = ("full", "hgnn", "hard_weight", "random_weight", "mean_weight")
LABELS = {key: extended.LABELS[key] for key in VARIANTS}
RULE = {
    "version": 1, "runs": 30, "datasets": list(NAMES), "variants": list(VARIANTS),
    "model_seed_base": 302026, "random_weight_seed_base": 502026,
    "inner_split_seed_base": 172026, "cpu_threads": 4,
    "api_calls": 0, "hyperparameter_search": False, "method_changed": False,
    "hgnn_changed": False, "original_test_used": False, "independent_test": False,
    "config": "frozen complete_method_config from existing strict-ablation full.json; no metric-based selection",
    "training": "per-class original train split: max(1,round(0.2*n)) checkpoint nodes; all other nodes fit",
    "inner_split": "seed 172026 + first original split index for each unique train+validation mask pair",
    "checkpoint": "inner-selection Accuracy then macro-F1; never original validation or test",
    "final_audit": "original validation once per run after checkpoint selection",
    "audit_label_guard": "original test masks removed; labels outside current original train|validation set replaced by -100",
    "hard_weight": "Full added locations unchanged, all positive added weights set to 1; changes total mass",
    "random_weight": "Full locations and originals unchanged; positive Uniform weights rescaled to same per-edge added mass",
    "mean_weight": "Full locations and originals unchanged; equal added weights preserving per-edge added mass",
    "oof_fidelity": "5-fold GroupKFold by hyperedge; 400 cached teacher targets; no class labels",
    "student_controls": copy.deepcopy(extended.RULE["student_controls"]),
    "primary_comparisons": ["hgnn", "hard_weight", "random_weight", "mean_weight"],
    "statistics": "paired Full-minus-control Accuracy; unique original split means if >1, otherwise 30 paired model seeds",
    "descriptive_standard_deviation": "population SD (ddof=0) over 30 runs, matching previous Cora audit; inferential paired SD uses ddof=1",
    "multiplicity": "Holm across all 16 predeclared controls (4 datasets x 4 controls)",
    "interval": "pointwise two-sided 95% paired Student-t interval, not multiplicity adjusted",
    "effect_size": "paired Cohen dz in declared units; degenerate variance conservatively p=1,dz=null",
    "limitations": [
        "Original validation and historical configurations are reused; this is a conditional validation audit, not an independent untouched test.",
        "Inner checkpoint subsets are small, especially 12 nodes on PubMed; selection variance can be substantial.",
        "Random and mean weights inherit Full locations and budgets and are conditional mechanism controls.",
        "Teacher fidelity measures agreement with cached LLM scores, not correct relations or node-label prediction.",
        "Fixed historical settings are not separately optimized for each control.",
    ],
}


def read(path):
    return verified.read(path)


def sha(path):
    return verified.sha256(path)


def th(tensor):
    return verified.tensor_hash(tensor)


def immutable(path, payload):
    verified.immutable(Path(path), payload)


def specs():
    additional.register_datasets()
    return {name: base.first_ablation.DATASETS[name] for name in NAMES}


def protected_sources():
    paths = {Path(__file__).resolve(), ROOT / "dhgbench/lib_models/HNN/HGNN.py"}
    # Freeze every imported repository Python dependency, not just the entrypoint.
    for module in tuple(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename:
            path = Path(filename).resolve()
            if path.suffix == ".py" and path.is_relative_to(ROOT) and path.is_file():
                paths.add(path)
    for name, spec in specs().items():
        paths.update((Path(spec["artifact"]).resolve(), Path(spec["llm_results"]).resolve(),
                      (HISTORY / name / "full.json").resolve()))
    return {str(path): sha(path) for path in sorted(paths, key=str)}


def check_hashes(hashes):
    for path, digest in hashes.items():
        if sha(path) != digest:
            raise RuntimeError(f"Protected source changed: {path}")


def metadata_only(path):
    """Extract declared configuration and structure only; never inspect metrics."""
    source = read(path)
    return {key: copy.deepcopy(source[key]) for key in
            ("artifact_id", "complete_method_config", "config_source", "structure_per_run")}


def inner_masks(artifact):
    train = artifact["train_masks"].cpu().bool()
    audit = artifact["val_masks"].cpu().bool()
    labels = artifact["labels"].cpu().long()
    if train.ndim != 2 or audit.shape != train.shape or bool((train & audit).any()):
        raise ValueError("Expected disjoint original train/validation mask matrices.")
    if train.shape[0] != 10:
        raise ValueError("This preregistered runner expects ten stored split rows.")
    fit, select = torch.zeros_like(train), torch.zeros_like(train)
    pair_to_unique, split_to_unique, first_splits = {}, [], []
    counts = []
    for split in range(len(train)):
        fingerprint = (th(train[split]), th(audit[split]))
        if fingerprint in pair_to_unique:
            unique = pair_to_unique[fingerprint]
            first = first_splits[unique]
            fit[split], select[split] = fit[first].clone(), select[first].clone()
        else:
            unique = len(first_splits)
            pair_to_unique[fingerprint] = unique
            first_splits.append(split)
            generator = torch.Generator().manual_seed(RULE["inner_split_seed_base"] + split)
            for cls in range(int(artifact["num_classes"])):
                pool = (train[split] & (labels == cls)).nonzero().flatten()
                if len(pool) < 2:
                    raise ValueError(f"Class {cls}, split {split}: at least two training nodes required.")
                count = max(1, round(.2 * len(pool)))
                if count >= len(pool):
                    raise ValueError("Checkpoint set must leave at least one fit node per class.")
                ordered = pool[torch.randperm(len(pool), generator=generator)]
                select[split, ordered[:count]] = True
                fit[split, ordered[count:]] = True
        split_to_unique.append(unique)
        counts.append({"data_split": split, "unique_split": unique,
                       "original_train": int(train[split].sum()), "fit": int(fit[split].sum()),
                       "inner_select": int(select[split].sum()), "audit": int(audit[split].sum())})
    assert torch.equal(fit | select, train) and not bool((fit & select).any())
    assert not bool(((fit | select) & audit).any())
    return fit, select, {"unique_split_count": len(first_splits), "split_to_unique": split_to_unique,
                         "first_unique_splits": first_splits, "split_counts": counts}


def match_audit(artifact, weights, full, mass_matched):
    original = artifact["candidate_original"].cpu().bool()
    edges = artifact["candidate_e"].cpu().long()
    selected = (~original) & (full > 0)
    assert torch.isfinite(weights).all() and bool((weights >= 0).all())
    assert torch.equal(weights[original], full[original])
    assert torch.equal((~original) & (weights > 0), selected)
    count = int(artifact["num_hyperedges"])
    before = torch.bincount(edges[selected], weights=full[selected].double(), minlength=count)
    after = torch.bincount(edges[selected], weights=weights[selected].double(), minlength=count)
    if mass_matched:
        torch.testing.assert_close(before, after, rtol=1e-6, atol=1e-7)
    return {"same_original_weights": True, "same_added_locations": True,
            "same_per_edge_added_count": True, "mass_matched": mass_matched,
            "per_edge_mass_max_abs_error": float((before-after).abs().max())}


def fidelity_with_predictions(artifact, indices, targets, config):
    result = extended.grouped_fidelity(artifact, indices, targets, config)
    x = artifact["relation_features"][indices].cpu().float()
    groups = artifact["candidate_e"][indices].cpu().numpy()
    assignments = np.full(len(indices), -1, dtype=np.int64)
    folds = list(GroupKFold(n_splits=5).split(x, targets, groups))
    detail = []
    for fold, (fit, held) in enumerate(folds):
        assert not set(groups[fit]).intersection(groups[held])
        assignments[held] = fold
        detail.append({"fold": fold, "n_train": len(fit), "n_eval": len(held),
                       "train_groups": len(np.unique(groups[fit])), "eval_groups": len(np.unique(groups[held]))})
    for method in ("ridge", "knn", "extratrees"):
        predictions = torch.empty_like(targets)
        for fit, held in folds:
            predictions[held] = extended.fit_predict(method, x[fit], targets[fit], x[held], config["ridge_alpha"])
        assert th(predictions) == result["students"][method]["oof_predictions_sha256"]
        result["students"][method]["oof_predictions"] = predictions.tolist()
    result.update(oof_targets=targets.tolist(), candidate_edge_ids=groups.tolist(),
                  sample_indices=indices.tolist(), fold_assignment=assignments.tolist(), fold_details=detail)
    return result


def prepare_dataset(name, spec):
    directory = OUT / name
    artifact = base.core.load_training_artifact(str(spec["artifact"]))
    # Do not retain original test masks even during structure preparation.
    artifact = {key: value for key, value in artifact.items() if key != "test_masks"}
    historical = metadata_only(HISTORY / name / "full.json")
    assert artifact["artifact_id"] == historical["artifact_id"]
    config = historical["complete_method_config"]
    fit, select, split_meta = inner_masks(artifact)
    if (directory / "preparation.json").exists():
        meta = read(directory / "preparation.json")
        assert meta["config"] == config and meta["artifact_id"] == artifact["artifact_id"]
        assert meta["inner_fit_sha256"] == th(fit) and meta["inner_select_sha256"] == th(select)
        assert meta["weights_file_sha256"] == sha(directory / "weights.pt")
        return meta
    if (directory / "weights.pt").exists():
        raise RuntimeError(f"Incomplete preparation requires explicit recovery, refusing overwrite: {directory}")
    base.core.RELATION_FEATURE_NAMES = list(spec["relation_feature_names"])
    indices, targets, teacher_summary = base.core.load_llm_targets(Path(spec["llm_results"]), artifact)
    indices, targets = indices.cpu().long(), targets.cpu().float()
    assert len(indices) == len(torch.unique(indices)) == 400
    assert torch.equal(indices, torch.sort(artifact["sampled_candidate_indices"].cpu().long()).values)
    relation = artifact["relation_features"].cpu().float()
    started = time.perf_counter()
    scores, _ = base.core.fit_ridge_predict(relation[indices], targets, relation, float(config["ridge_alpha"]))
    full, policy = base.policy_builder(artifact, scores, config)
    reconstruction, _, _ = base.core.fit_structure_student(relation, indices, targets,
                         float(config["ridge_alpha"]), cv_folds=5, seed=int(config["seed"]))
    exact_weights, _ = base.policy_builder(artifact, reconstruction, config)
    assert torch.equal(scores, reconstruction) and torch.equal(full, exact_weights)
    structure = base.summarize_weights(artifact, full)
    for historical_row in historical["structure_per_run"]:
        for key, value in structure.items():
            if isinstance(value, int):
                assert historical_row[key] == value, (name, key)
            else:
                assert math.isclose(historical_row[key], value, rel_tol=1e-6, abs_tol=1e-7), (name, key)
    original = artifact["candidate_original"].cpu().bool()
    selected = (~original) & (full > 0)
    hard = full.clone()
    hard[selected] = 1.
    mean, _ = verified.mean_added_weights(artifact, full)
    weights = {"full": full, "hgnn": original.float(), "hard_weight": hard,
               "random_weight": [extended.random_mass_weights(artifact, full, RULE["random_weight_seed_base"]+run)
                                 for run in range(RULE["runs"])], "mean_weight": mean}
    meta = {"dataset": name, "display_name": spec["display_name"], "text_category": spec["text_category"],
            "artifact_id": artifact["artifact_id"], "config": config, "config_source": historical["config_source"],
            "teacher_count": len(indices), "candidate_count": int(artifact["candidate_v"].numel()),
            "node_count": int(artifact["features"].shape[0]), "num_hyperedges": int(artifact["num_hyperedges"]),
            "variant_order": list(VARIANTS), "variants": {}, "policy": policy,
            "teacher_summary": teacher_summary, "target_sha256": th(targets), "sample_indices_sha256": th(indices),
            "full_matches_original_implementation_bitwise": True, "full_matches_historical_structure": True,
            "structure_preparation_seconds": time.perf_counter()-started,
            "inner_fit_sha256": th(fit), "inner_select_sha256": th(select),
            "original_train_masks_sha256": th(artifact["train_masks"]),
            "original_validation_masks_sha256": th(artifact["val_masks"]), **split_meta}
    for variant, values in weights.items():
        infos = []
        for weight in values if isinstance(values, list) else [values]:
            info = {"structure": extended.diagnostics(artifact, weight, full)}
            if variant in ("hard_weight", "random_weight", "mean_weight"):
                info["matching"] = match_audit(artifact, weight, full, variant != "hard_weight")
            infos.append(info)
        meta["variants"][variant] = infos if isinstance(values, list) else infos[0]
    meta["teacher_score_fidelity"] = fidelity_with_predictions(artifact, indices, targets, config)
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / "weights.pt.tmp"
    torch.save(weights, temporary)
    temporary.replace(directory / "weights.pt")
    meta["weights_file_sha256"] = sha(directory / "weights.pt")
    immutable(directory / "preparation.json", meta)
    print(f"Prepared {name}: {meta['text_category']}, {meta['unique_split_count']} unique original splits", flush=True)
    return meta


def prepare():
    immutable(OUT / "protocol.json", RULE)
    manifest_path = OUT / "run_manifest.json"
    if manifest_path.exists():
        manifest = read(manifest_path)
        assert manifest["protocol"] == RULE
        check_hashes(manifest["protected_source_hashes"])
    else:
        manifest = {"protocol": RULE, "protected_source_hashes": protected_sources(),
                    "runtime": {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__,
                                "cpu_threads": torch.get_num_threads()}, "created_at_unix": time.time()}
        immutable(manifest_path, manifest)
    registered = specs()
    metas = {name: prepare_dataset(name, registered[name]) for name in NAMES}
    frozen_path = OUT / "frozen_protocol.json"
    frozen = {"protocol": RULE, "run_manifest_sha256": sha(manifest_path),
              "datasets": {name: {"preparation_sha256": sha(OUT/name/"preparation.json"),
                                  "weights_file_sha256": meta["weights_file_sha256"],
                                  "variants": list(VARIANTS)} for name, meta in metas.items()},
              "all_weights_prepared_before_any_audit": True, "original_test_used": False,
              "frozen_at_unix": read(frozen_path)["frozen_at_unix"] if frozen_path.exists() else time.time()}
    check_hashes(manifest["protected_source_hashes"])
    immutable(frozen_path, frozen)
    base.atomic_json(OUT/"run_state.json", {"stage": "prepared", "total_runs": 600,
                                            "original_test_used": False, "api_calls": 0})
    print(f"All four datasets frozen: {sha(frozen_path)}", flush=True)


def validate_frozen():
    frozen = read(OUT / "frozen_protocol.json")
    assert frozen["protocol"] == RULE and frozen["all_weights_prepared_before_any_audit"]
    assert frozen["run_manifest_sha256"] == sha(OUT / "run_manifest.json")
    manifest = read(OUT / "run_manifest.json")
    check_hashes(manifest["protected_source_hashes"])
    assert set(frozen["datasets"]) == set(NAMES)
    for name, info in frozen["datasets"].items():
        assert info["preparation_sha256"] == sha(OUT/name/"preparation.json")
        assert info["weights_file_sha256"] == sha(OUT/name/"weights.pt")
    return frozen, sha(OUT / "frozen_protocol.json")


def load_prepared(name):
    spec = specs()[name]
    artifact = base.core.load_training_artifact(str(spec["artifact"]))
    artifact = {key: value for key, value in artifact.items() if key != "test_masks"}
    meta = read(OUT/name/"preparation.json")
    assert artifact["artifact_id"] == meta["artifact_id"]
    fit, select, split_meta = inner_masks(artifact)
    for key, value in split_meta.items():
        assert meta[key] == value
    assert th(fit) == meta["inner_fit_sha256"] and th(select) == meta["inner_select_sha256"]
    weights = base.core.torch_load(OUT/name/"weights.pt")
    assert set(weights) == set(VARIANTS)
    for variant, values in weights.items():
        infos = meta["variants"][variant]
        for weight, info in zip(values if isinstance(values,list) else [values],
                                infos if isinstance(infos,list) else [infos]):
            assert th(weight) == info["structure"]["weights_sha256"]
            if variant in ("hard_weight", "mean_weight", "random_weight"):
                assert match_audit(artifact, weight, weights["full"], variant != "hard_weight") == info["matching"]
    return artifact, meta["config"], weights, fit, select, meta


def train_run(prepared, variant, run, device, frozen_hash):
    artifact, config, weights, fit, select, meta = prepared
    split = run % 10
    selected_weights = weights[variant][run] if isinstance(weights[variant],list) else weights[variant]
    safe = dict(artifact, train_masks=fit, val_masks=select, labels=artifact["labels"].clone())
    visible = artifact["train_masks"][split].bool() | artifact["val_masks"][split].bool()
    safe["labels"][~visible] = -100
    assert "test_masks" not in safe and torch.equal(safe["labels"] >= 0, visible)
    assert not bool((fit[split] & select[split]).any())
    seed = RULE["model_seed_base"] + run
    conf = dict(config, seed=seed-split)
    extended.sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    row, checkpoint = base.trainer.train_split(safe, selected_weights, conf, split, device,
                                              evaluate_test=False, save_checkpoint=True)
    assert checkpoint is not None and not any(key.startswith("test_") for key in row)
    model = base.core.FixedStructureHGNN(int(artifact["features"].shape[1]), int(conf["hidden_channels"]),
                  int(artifact["num_classes"]), float(conf["dropout"]), conf["normalization"] == "symmetric").to(device)
    model.load_state_dict(checkpoint)
    model.eval()
    x = artifact["features"].float().to(device)
    nodes = artifact["candidate_v"].long().to(device)
    edges = artifact["candidate_e"].long().to(device)
    weight = selected_weights.float().to(device)
    extended.sync(device)
    inference_started = time.perf_counter()
    with torch.no_grad():
        logits = model(x, nodes, edges, weight, int(artifact["num_hyperedges"]))
    extended.sync(device)
    inference_seconds = time.perf_counter()-inference_started
    metrics = base.core.classification_metrics(logits, safe["labels"].long().to(device),
                 artifact["val_masks"][split].bool().to(device), int(artifact["num_classes"]))
    extended.sync(device)
    row["inner_select_accuracy"] = row.pop("val_accuracy")
    row["inner_select_macro_f1"] = row.pop("val_macro_f1")
    row.update(dataset=meta["dataset"], variant=variant, run=run, data_split=split,
               unique_split=meta["split_to_unique"][split], model_seed=seed,
               random_weight_seed=RULE["random_weight_seed_base"]+run,
               audit_accuracy=float(metrics["accuracy"]), audit_macro_f1=float(metrics["macro_f1"]),
               total_seconds=time.perf_counter()-started, inference_seconds=inference_seconds,
               gpu_peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
               frozen_protocol_sha256=frozen_hash, original_test_used=False, audit_evaluations=1,
               visible_label_count=int(visible.sum()), structure=extended.diagnostics(artifact, selected_weights, weights["full"]))
    return row


def validate_row(row, name, variant, run, meta, frozen, frozen_hash):
    assert row["dataset"] == name and row["variant"] == variant and row["run"] == run
    assert row["data_split"] == run % 10 and row["unique_split"] == meta["split_to_unique"][run % 10]
    assert row["model_seed"] == RULE["model_seed_base"]+run
    assert row["random_weight_seed"] == RULE["random_weight_seed_base"]+run
    assert row["frozen_protocol_sha256"] == frozen_hash
    assert row["original_test_used"] is False and row["audit_evaluations"] == 1
    assert not any(key.startswith("test_") for key in row)
    assert row["saved_at_unix"] >= frozen["frozen_at_unix"]
    assert 0 <= row["audit_accuracy"] <= 1 and 0 <= row["audit_macro_f1"] <= 1
    info = meta["variants"][variant]
    if isinstance(info,list):
        info = info[run]
    assert row["structure"] == info["structure"]


def worker(shard, device):
    frozen, frozen_hash = validate_frozen()
    name = NAMES[shard]
    folder = OUT / "workers"
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder/f"shard_{shard}.lock"
    descriptor = os.open(str(lock), os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    state = {"status": "running", "shard": shard, "dataset": name, "pid": os.getpid(),
             "device": str(device), "cpu_threads": torch.get_num_threads(),
             "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
             "total_runs": 150, "completed_runs": 0, "started_at_unix": time.time(),
             "frozen_protocol_sha256": frozen_hash, "original_test_used": False, "api_calls": 0}
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(state, stream)
        base.atomic_json(folder/f"shard_{shard}.json", state)
        prepared = load_prepared(name)
        meta = prepared[-1]
        for variant in VARIANTS:
            for run in range(RULE["runs"]):
                path = OUT/name/variant/"runs"/f"run_{run:02d}.json"
                if path.exists():
                    row = read(path)
                else:
                    row = train_run(prepared, variant, run, device, frozen_hash)
                    row["saved_at_unix"] = time.time()
                    immutable(path, row)
                validate_row(row, name, variant, run, meta, frozen, frozen_hash)
                state.update(completed_runs=state["completed_runs"]+1, variant=variant, run=run,
                             updated_at_unix=time.time())
                base.atomic_json(folder/f"shard_{shard}.json", state)
                if (run+1) % 10 == 0:
                    print(f"[{name}] {variant} {run+1}/30; total {state['completed_runs']}/150", flush=True)
        validate_frozen()
        state.update(status="complete", completed_at_unix=time.time())
        base.atomic_json(folder/f"shard_{shard}.json", state)
    except BaseException as error:
        state.update(status="failed", error=f"{type(error).__name__}: {error}", updated_at_unix=time.time())
        base.atomic_json(folder/f"shard_{shard}.json", state)
        raise
    finally:
        lock.unlink(missing_ok=True)


def aggregate(rows, key):
    values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
    return {"mean": float(values.mean()), "std": float(values.std(ddof=0)), "n": len(values)}


def paired_effect(name, variant, reference, control, unique_count):
    assert [r["run"] for r in reference] == [r["run"] for r in control] == list(range(30))
    delta = 100*np.asarray([r["audit_accuracy"]-c["audit_accuracy"] for r,c in zip(reference,control)])
    if unique_count > 1:
        units = np.asarray([delta[[r["unique_split"] == split for r in reference]].mean()
                            for split in range(unique_count)])
        unit = "unique_original_split_means"
    else:
        units, unit = delta, "paired_model_initializations_fixed_split"
    mean, sd, n = float(units.mean()), float(units.std(ddof=1)), len(units)
    degenerate = sd <= 1e-12
    if degenerate:
        interval, p, dz = [mean,mean], 1., None
    else:
        interval = list(stats.t.interval(.95,n-1,loc=mean,scale=sd/math.sqrt(n)))
        p, dz = float(stats.ttest_1samp(units,0.).pvalue), mean/sd
    return {"dataset": name, "control": variant, "direction": "full_minus_control_percentage_points",
            "effect_pp": mean, "ci95_pp": [float(v) for v in interval], "dz": dz,
            "p_raw": p, "n_units": n, "unit": unit, "degenerate_variance": degenerate,
            "unit_differences_pp": units.tolist()}


def holm(effects):
    order = sorted(range(len(effects)), key=lambda i: effects[i]["p_raw"])
    previous = 0.
    for rank,index in enumerate(order):
        previous = min(1.,max(previous,(len(effects)-rank)*effects[index]["p_raw"]))
        effects[index]["p_holm"] = previous
    return effects


def finalize():
    if list((OUT/"workers").glob("*.lock")):
        raise RuntimeError("Refusing finalization while any worker lock exists.")
    frozen, frozen_hash = validate_frozen()
    results, effects = [], []
    expected_files = set()
    for shard,name in enumerate(NAMES):
        state = read(OUT/"workers"/f"shard_{shard}.json")
        assert state["status"] == "complete" and state["completed_runs"] == state["total_runs"] == 150
        assert state["dataset"] == name and state["frozen_protocol_sha256"] == frozen_hash
        meta = read(OUT/name/"preparation.json")
        variants = {}
        for variant in VARIANTS:
            rows = []
            for run in range(RULE["runs"]):
                path = OUT/name/variant/"runs"/f"run_{run:02d}.json"
                expected_files.add(path.resolve())
                row = read(path)
                validate_row(row,name,variant,run,meta,frozen,frozen_hash)
                rows.append(row)
            value = {"method": LABELS[variant], "runs": rows,
                     "aggregate": {key: aggregate(rows,key) for key in
                       ("audit_accuracy","audit_macro_f1","total_seconds","seconds","inference_seconds")}}
            immutable(OUT/name/variant/"result.json",value)
            variants[variant] = value
        for variant in RULE["primary_comparisons"]:
            effects.append(paired_effect(name,variant,variants["full"]["runs"],variants[variant]["runs"],meta["unique_split_count"]))
        results.append({"dataset": name,"display_name":meta["display_name"],"text_category":meta["text_category"],
                        "preparation":meta,"variants":variants})
    actual_files = {path.resolve() for name in NAMES for path in (OUT/name).glob("*/runs/run_*.json")}
    assert len(expected_files) == 600 and actual_files == expected_files and len(effects) == 16
    validate_frozen()
    summary = {"status":"complete","protocol":RULE,"datasets":results,"primary_effects":holm(effects),
               "total_jobs":600,"new_training_runs":600,"original_test_used":False,"api_calls":0,
               "protected_sources_unchanged":True,"frozen_protocol_sha256":frozen_hash,
               "runtime": read(OUT/"run_manifest.json")["runtime"]}
    immutable(OUT/"comparison_summary.json",summary)
    base.atomic_json(OUT/"run_state.json",{"stage":"complete","new_training_runs":600,"api_calls":0,
                                           "original_test_used":False,"protected_sources_unchanged":True})
    print("COMPLETE: 600 validation audits, 16 Holm comparisons, zero original-test evaluation/API calls.",flush=True)


def status():
    result = {"output":str(OUT),"frozen":(OUT/"frozen_protocol.json").exists(),"workers":[]}
    for shard in range(4):
        path = OUT/"workers"/f"shard_{shard}.json"
        result["workers"].append(read(path) if path.exists() else {"shard":shard,"status":"not_started"})
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


def self_test():
    extended.self_test()
    labels = torch.tensor([0]*10+[1]*10+[0,1])
    train = torch.zeros((10,22),dtype=torch.bool)
    train[:,:20] = True
    val = torch.zeros_like(train)
    val[:,20:] = True
    fit,select,meta = inner_masks({"labels":labels,"train_masks":train,"val_masks":val,"num_classes":2})
    assert meta["unique_split_count"] == 1 and int(fit[0].sum()) == 16 and int(select[0].sum()) == 4
    assert torch.equal(fit,fit[0].expand_as(fit)) and torch.equal(select,select[0].expand_as(select))
    artifact = {"candidate_e":torch.tensor([0,0,0,1,1]),"candidate_original":torch.tensor([1,0,0,1,0]).bool(),"num_hyperedges":2}
    full = torch.tensor([1.,.8,.2,1.,.1])
    mean,_ = verified.mean_added_weights(artifact,full)
    match_audit(artifact,mean,full,True)
    match_audit(artifact,extended.random_mass_weights(artifact,full,502026),full,True)
    rows = [{"run":run,"unique_split":run%10,"audit_accuracy":.8+run*.0001} for run in range(30)]
    effects = [paired_effect("synthetic",str(i),rows,rows,10) for i in range(16)]
    assert all(e["p_holm"] == 1 and e["effect_pp"] == 0 and e["n_units"] == 10 for e in holm(effects))
    print("Self-test passed: deterministic stratified masks, identical-split reuse, weight matching, 16-way Holm.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("self-test","prepare","worker","finalize","status"))
    parser.add_argument("--shard",type=int,choices=range(4))
    parser.add_argument("--device",default="auto")
    args = parser.parse_args()
    torch.set_num_threads(RULE["cpu_threads"])
    with patch("requests.sessions.Session.request",side_effect=RuntimeError("Network/API forbidden in this experiment")):
        if args.action == "self-test":
            self_test()
        elif args.action == "prepare":
            prepare()
        elif args.action == "worker":
            if args.shard is None:
                parser.error("worker requires --shard 0..3")
            worker(args.shard,base.core.resolve_device(args.device))
        elif args.action == "finalize":
            finalize()
        else:
            status()


if __name__ == "__main__":
    main()
