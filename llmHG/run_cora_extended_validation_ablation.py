"""Frozen, validation-only supplementary ablation; never evaluate original test masks.

All methods are retrained on 112 original training nodes, selected on the other
28 original training nodes, and finally audited once on the old validation 500.
The old validation set is NOT an untouched independent test set.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
from scipy import stats
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from llmHG import run_cora_component_ablation_verified as verified
from llmHG import run_cora_strict_ablation as base
from llmHG.ablation_extra_teachers import build_text_teachers

OUT = ROOT / "outputs/cora_extended_validation_ablation_20261015"
PREVIOUS = ROOT / "outputs/cora_component_ablation_verified_20261015"
COMMON = ("full", "hgnn", "direct_llm", "knn_llm", "extratrees_llm",
          "random_teacher", "cosine_teacher", "hard_weight", "random_weight", "mean_weight")
LABELS = {
    "full": "LLM + ridge (Full)", "hgnn": "HGNN", "direct_llm": "Direct LLM (no extrapolation)",
    "knn_llm": "LLM + kNN", "extratrees_llm": "LLM + ExtraTrees",
    "random_teacher": "Uniform-random teacher + ridge",
    "cosine_teacher": "Projected-feature cosine teacher + ridge",
    "bm25_teacher": "BM25 teacher + ridge", "sentence_teacher": "Sentence-vector teacher + ridge",
    "hard_weight": "Binary added weights", "random_weight": "Random weights (edge mass matched)",
    "mean_weight": "Mean weights (edge mass matched)",
}
RULE = {
    "version": 1, "runs": 30, "model_seed_base": 302026, "inner_split_seed": 172026,
    "teacher_seed_base": 402026, "api_calls": 0, "hyperparameter_search": False,
    "training": "112 original training nodes (16/class)",
    "checkpoint": "28 original training nodes (4/class); accuracy then macro-F1",
    "final_audit": "one evaluation on original validation 500 nodes after checkpoint selection",
    "original_test_used": False, "independent_test": False,
    "student_controls": {
        "knn_llm": {"k": 10, "weights": "distance", "standardization": "400 teacher samples only"},
        "extratrees_llm": {"n_estimators": 100, "max_depth": 8, "min_samples_leaf": 5,
                          "n_jobs": 1, "random_state": 2026},
    },
    "teacher_controls": "same 400 sampled indices, same ridge and frozen downstream structure policy",
    "random_teacher": "independent Uniform(0,1), a predetermined teacher seed for every paired run",
    "hard_weight": "retain Full selected locations, set added weights to 1; changes total mass",
    "random_weight": "retain Full selected locations; positive Uniform draws rescaled to Full per-edge mass",
    "mean_weight": "retain Full selected locations; equal added weights within each edge, same mass",
    "oof_fidelity": "5-fold GroupKFold by hyperedge on 400 teacher scores, not class labels or relation truth",
    "statistics": "T:10 split means of 3 seeds; N:30 seeds on fixed split; all non-Full comparisons Holm family",
    "effect_size": "paired Cohen dz; 20000 paired-unit bootstrap replicates, seed 712026",
    "limitations": [
        "Old validation and test have informed historical configurations; this is a conditional validation audit.",
        "112/28 inner training split differs from historical 140-node training, so old results cannot be mixed.",
        "Only 28 checkpoint-selection nodes; checkpoint uncertainty can be substantial.",
        "Teachers can change score scale, selected incidence count and total message mass at frozen thresholds.",
        "Random/mean weights inherit Full locations and per-edge budgets; they are conditional controls.",
        "Candidate pool and backbone are fixed, not optimized independently for each control.",
        "No assertion of universal dataset-level significance or an independent test is intended.",
    ],
}


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def fit_predict(method, x, y, evaluation, alpha):
    if method == "ridge":
        return base.core.fit_ridge_predict(x, y, evaluation, alpha)[0]
    train = x.double().numpy()
    mean, scale = train.mean(0), np.maximum(train.std(0), 1e-8)
    train, query = (train-mean)/scale, (evaluation.double().numpy()-mean)/scale
    if method == "knn":
        model = KNeighborsRegressor(n_neighbors=min(10, len(y)), weights="distance", n_jobs=1)
    elif method == "extratrees":
        model = ExtraTreesRegressor(n_estimators=100, max_depth=8, min_samples_leaf=5,
                                    n_jobs=1, random_state=2026)
    else:
        raise ValueError(method)
    model.fit(train, y.numpy())
    return torch.from_numpy(np.clip(model.predict(query), 0., 1.).astype(np.float32))


def grouped_fidelity(artifact, indices, targets, config):
    x = artifact["relation_features"][indices].cpu().float()
    groups = artifact["candidate_e"][indices].cpu().numpy()
    rows = {}
    folds = list(GroupKFold(n_splits=5).split(x, targets, groups))
    for method in ("ridge", "knn", "extratrees"):
        predicted = torch.empty_like(targets)
        started = time.perf_counter()
        for train, held in folds:
            assert not set(groups[train]).intersection(groups[held])
            predicted[held] = fit_predict(method, x[train], targets[train], x[held], config["ridge_alpha"])
        difference = predicted.numpy() - targets.numpy()
        correlation = stats.spearmanr(predicted.numpy(), targets.numpy()).statistic
        rows[method] = {"rmse": float(np.sqrt(np.mean(difference**2))),
                        "mae": float(np.mean(np.abs(difference))),
                        "spearman": float(correlation) if np.isfinite(correlation) else None,
                        "grouped_five_fold_seconds": time.perf_counter()-started,
                        "oof_predictions_sha256": verified.tensor_hash(predicted)}
    return {"groups": int(len(np.unique(groups))), "folds": 5,
            "claim": "agreement with cached teacher, not relation correctness", "students": rows}


def inner_masks(artifact, dataset):
    train = artifact["train_masks"].cpu().bool()
    labels = artifact["labels"].cpu().long()
    fit, select = torch.zeros_like(train), torch.zeros_like(train)
    for split in range(10):
        generator = torch.Generator().manual_seed(RULE["inner_split_seed"] + (split if dataset == "cora_text" else 0))
        for cls in range(int(artifact["num_classes"])):
            pool = (train[split] & (labels == cls)).nonzero().flatten()
            assert pool.numel() == 20
            order = pool[torch.randperm(pool.numel(), generator=generator)]
            select[split, order[:4]] = True
            fit[split, order[4:]] = True
        assert int(fit[split].sum()) == 112 and int(select[split].sum()) == 28
    assert torch.equal(fit | select, train) and not bool((fit & select).any())
    assert not bool(((fit | select) & artifact["val_masks"]).any())
    if dataset == "cora_notext":
        assert torch.equal(fit, fit[0].expand_as(fit))
    return fit, select


def random_mass_weights(artifact, full, seed):
    original, edges = artifact["candidate_original"].cpu().bool(), artifact["candidate_e"].cpu().long()
    selected = (~original) & (full > 0)
    count = int(artifact["num_hyperedges"])
    mass = torch.bincount(edges[selected], weights=full[selected].double(), minlength=count)
    u = torch.rand(int(selected.sum()), generator=torch.Generator().manual_seed(seed), dtype=torch.float64).clamp_min(1e-12)
    random_mass = torch.bincount(edges[selected], weights=u, minlength=count)
    result = full.clone()
    result[selected] = (u * mass[edges[selected]] / random_mass[edges[selected]]).float()
    after = torch.bincount(edges[selected], weights=result[selected].double(), minlength=count)
    torch.testing.assert_close(mass, after, rtol=1e-6, atol=1e-7)
    assert torch.equal((~original) & (result > 0), selected)
    assert torch.equal(result[original], full[original])
    return result


def diagnostics(artifact, weight, full):
    original = artifact["candidate_original"].cpu().bool()
    selected = (~original) & (weight > 0)
    return dict(base.summarize_weights(artifact, weight), weights_sha256=verified.tensor_hash(weight),
                changed_weights_vs_full=int((weight != full).sum()),
                weight_l1_vs_full=float((weight-full).abs().double().sum()),
                same_added_locations=bool(torch.equal(selected, (~original) & (full > 0))))


def make_variant(artifact, config, full, indices, targets, method):
    x = artifact["relation_features"].cpu().float()
    started = time.perf_counter()
    scores = fit_predict(method, x[indices], targets, x, config["ridge_alpha"])
    student_seconds = time.perf_counter() - started
    started = time.perf_counter()
    weights, _ = base.policy_builder(artifact, scores, config)
    policy_seconds = time.perf_counter() - started
    return weights, {"student_fit_predict_seconds": student_seconds, "policy_seconds": policy_seconds,
                     "target_sha256": verified.tensor_hash(targets),
                     "score_quantiles": torch.quantile(scores.double(), torch.tensor([0., .1, .5, .9, 1.], dtype=torch.float64)).tolist(),
                     "structure": diagnostics(artifact, weights, full)}


def prepare(name):
    directory = OUT / name
    previous_manifest = verified.read(PREVIOUS / name / "manifest.json")
    spec = base.first_ablation.DATASETS[name]
    artifact = base.core.load_training_artifact(str(spec["artifact"]))
    assert artifact["artifact_id"] == previous_manifest["artifact_id"]
    assert verified.sha256(spec["artifact"]) == previous_manifest["artifact_file_sha256"]
    assert verified.sha256(spec["llm_results"]) == previous_manifest["teacher_cache_sha256"]
    config = copy.deepcopy(previous_manifest["complete_method_config"])
    prior = base.core.torch_load(PREVIOUS / name / "frozen_weights.pt")
    full = prior["full"].cpu().float()
    assert verified.tensor_hash(full) == previous_manifest["weights_sha256"]["full"]
    indices, targets, _ = base.core.load_llm_targets(Path(spec["llm_results"]), artifact)
    assert torch.equal(indices, torch.sort(artifact["sampled_candidate_indices"].cpu()).values)
    assert len(indices) == 400
    weights_file = directory / "weights.pt"
    if weights_file.exists():
        weights = base.core.torch_load(weights_file)
        meta = verified.read(directory / "preparation.json")
    else:
        weights = {"full": full, "hgnn": artifact["candidate_original"].cpu().float(),
                   "mean_weight": prior["uniform_mass_matched"].cpu().float(),
                   "cosine_teacher": prior["no_llm_cosine_ridge"].cpu().float()}
        meta = {"dataset": name, "artifact_id": artifact["artifact_id"],
                "config": config, "variants": {}, "teacher_count": 400,
                "candidate_count": int(artifact["candidate_v"].numel())}
        reconstructed, timing = make_variant(artifact, config, full, indices, targets, "ridge")
        assert torch.equal(reconstructed, full), "Full reconstruction must be bitwise identical."
        meta["variants"]["full"] = timing
        direct_scores = torch.zeros(artifact["candidate_v"].numel())
        direct_scores[indices] = targets
        weights["direct_llm"] = base.policy_builder(artifact, direct_scores, config)[0]
        for method in ("knn", "extratrees"):
            weights[method+"_llm"], meta["variants"][method+"_llm"] = make_variant(
                artifact, config, full, indices, targets, method)
        selected = (~artifact["candidate_original"].cpu().bool()) & (full > 0)
        weights["hard_weight"] = full.clone()
        weights["hard_weight"][selected] = 1.
        weights["random_teacher"], weights["random_weight"] = [], []
        meta["variants"]["random_teacher"], meta["variants"]["random_weight"] = [], []
        for run in range(30):
            seed = RULE["teacher_seed_base"] + run
            random_targets = torch.rand(400, generator=torch.Generator().manual_seed(seed))
            random_teacher, info = make_variant(artifact, config, full, indices, random_targets, "ridge")
            weights["random_teacher"].append(random_teacher)
            meta["variants"]["random_teacher"].append(info)
            random_weights = random_mass_weights(artifact, full, seed+100000)
            weights["random_weight"].append(random_weights)
            meta["variants"]["random_weight"].append({"structure": diagnostics(artifact, random_weights, full)})
        if name == "cora_text":
            teacher_targets, teacher_meta = build_text_teachers(artifact, indices)
            meta["text_teachers"] = teacher_meta
            for key, values in teacher_targets.items():
                assert values.shape == targets.shape and torch.isfinite(values).all()
                key = {"bm25": "bm25_teacher", "sentence": "sentence_teacher"}.get(key, key)
                weights[key], meta["variants"][key] = make_variant(artifact, config, full, indices, values, "ridge")
        else:
            meta["text_teachers"] = {"not_applicable": "No raw texts; no BM25 or sentence teacher is introduced."}
        for key, value in weights.items():
            if key not in meta["variants"]:
                meta["variants"][key] = {"structure": diagnostics(artifact, value, full)}
        meta["teacher_score_fidelity"] = grouped_fidelity(artifact, indices, targets, config)
        fit, select = inner_masks(artifact, name)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(weights, weights_file)
        meta["weights_file_sha256"] = verified.sha256(weights_file)
        meta["variant_order"] = list(COMMON) + [key for key in ("bm25_teacher", "sentence_teacher") if key in weights]
        meta["inner_fit_sha256"], meta["inner_select_sha256"] = verified.tensor_hash(fit), verified.tensor_hash(select)
        meta["source_sha256"] = {str(spec["artifact"]): verified.sha256(spec["artifact"]),
                                str(spec["llm_results"]): verified.sha256(spec["llm_results"]),
                                str(PREVIOUS / name / "manifest.json"): verified.sha256(PREVIOUS / name / "manifest.json")}
        verified.immutable(directory / "preparation.json", meta)
    assert meta["config"] == config and meta["artifact_id"] == artifact["artifact_id"]
    assert meta["weights_file_sha256"] == verified.sha256(weights_file)
    fit, select = inner_masks(artifact, name)
    assert meta["inner_fit_sha256"] == verified.tensor_hash(fit)
    assert meta["inner_select_sha256"] == verified.tensor_hash(select)
    for path, digest in meta["source_sha256"].items():
        assert verified.sha256(path) == digest
    for key in weights:
        values = weights[key] if isinstance(weights[key], list) else [weights[key]]
        records = meta["variants"][key] if isinstance(meta["variants"][key], list) else [meta["variants"][key]]
        assert len(values) == len(records)
        for value, info in zip(values, records):
            assert verified.tensor_hash(value) == info["structure"]["weights_sha256"]
    # Discard original test masks before the training stage.
    artifact = {k: v for k,v in artifact.items() if k != "test_masks"}
    return artifact, config, weights, fit, select, meta


def train_run(prepared, variant, run, device, frozen_hash):
    artifact, config, weights, fit, select, meta = prepared
    split = run % 10
    selected_weights = weights[variant][run] if isinstance(weights[variant], list) else weights[variant]
    safe = dict(artifact, train_masks=fit, val_masks=select)
    safe["labels"] = artifact["labels"].clone()
    visible = artifact["train_masks"][split] | artifact["val_masks"][split]
    safe["labels"][~visible] = -100
    assert "test_masks" not in safe and int((safe["labels"] >= 0).sum()) == 640
    model_seed = RULE["model_seed_base"] + run
    conf = dict(config, seed=model_seed-split)
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    row, checkpoint = base.trainer.train_split(safe, selected_weights, conf, split, device,
                                              evaluate_test=False, save_checkpoint=True)
    assert checkpoint is not None and not any(k.startswith("test_") for k in row)
    model = base.core.FixedStructureHGNN(int(artifact["features"].shape[1]), conf["hidden_channels"],
                                        int(artifact["num_classes"]), conf["dropout"],
                                        conf["normalization"] == "symmetric").to(device)
    model.load_state_dict(checkpoint)
    model.eval()
    x = artifact["features"].float().to(device)
    v, e = artifact["candidate_v"].long().to(device), artifact["candidate_e"].long().to(device)
    w = selected_weights.float().to(device)
    sync(device)
    inference_start = time.perf_counter()
    with torch.no_grad():
        logits = model(x, v, e, w, int(artifact["num_hyperedges"]))
    sync(device)
    inference_seconds = time.perf_counter()-inference_start
    # Old validation is evaluated once, never used for selection in this run.
    metrics = base.core.classification_metrics(logits, safe["labels"].long().to(device),
                                               artifact["val_masks"][split].bool().to(device),
                                               int(artifact["num_classes"]))
    sync(device)
    row["inner_select_accuracy"] = row.pop("val_accuracy")
    row["inner_select_macro_f1"] = row.pop("val_macro_f1")
    row.update(run=run, data_split=split, model_seed=model_seed, teacher_seed=RULE["teacher_seed_base"]+run,
               audit_accuracy=float(metrics["accuracy"]), audit_macro_f1=float(metrics["macro_f1"]),
               total_seconds=time.perf_counter()-started, inference_seconds=inference_seconds,
               gpu_peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
               frozen_protocol_sha256=frozen_hash, original_test_used=False,
               structure=diagnostics(artifact, selected_weights, weights["full"]))
    return row


def run_all(device):
    files = [Path(__file__), ROOT / "llmHG/ablation_extra_teachers.py",
             ROOT / "llmHG/cora_text_llm_sr_hgnn.py", ROOT / "llmHG/tune_cora_text_accuracy.py",
             ROOT / "dhgbench/lib_models/HNN/HGNN.py",
             PREVIOUS / "frozen_protocol.json"]
    manifest = {"protocol": RULE, "protected_source_hashes": {str(p): verified.sha256(p) for p in files},
                "runtime": {"torch": torch.__version__, "cpu_threads": torch.get_num_threads(),
                            "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None}}
    verified.immutable(OUT / "run_manifest.json", manifest)
    prepared = {name: prepare(name) for name in ("cora_text", "cora_notext")}
    freeze = {"protocol": RULE, "run_manifest_sha256": verified.sha256(OUT / "run_manifest.json"),
              "datasets": {name: {"preparation_sha256": verified.sha256(OUT / name / "preparation.json"),
                                  "variants": value[-1]["variant_order"]} for name,value in prepared.items()},
              "all_weights_prepared_before_any_audit": True,
              "original_test_used": False, "frozen_at_unix": None}
    freeze_path = OUT / "frozen_protocol.json"
    if freeze_path.exists():
        old = verified.read(freeze_path)
        freeze["frozen_at_unix"] = old["frozen_at_unix"]
    else:
        freeze["frozen_at_unix"] = time.time()
    verified.immutable(freeze_path, freeze)
    frozen_hash = verified.sha256(freeze_path)
    results = []
    for name, values in prepared.items():
        meta = values[-1]
        variants = {}
        for variant in meta["variant_order"]:
            rows = []
            for run in range(30):
                path = OUT / name / variant / "runs" / f"run_{run:02d}.json"
                if path.exists():
                    row = verified.read(path)
                    assert row["frozen_protocol_sha256"] == frozen_hash
                else:
                    row = train_run(values, variant, run, device, frozen_hash)
                    row["saved_at_unix"] = time.time()
                    verified.immutable(path, row)
                assert row["run"] == run and row["model_seed"] == RULE["model_seed_base"]+run
                assert row["original_test_used"] is False and row["saved_at_unix"] >= freeze["frozen_at_unix"]
                rows.append(row)
                base.atomic_json(OUT / "run_state.json", {"stage": "validation_audit", "dataset": name,
                                                          "variant": variant, "completed_runs": run+1})
                if (run+1) % 10 == 0:
                    print(f"[audit saved] {name} {variant} {run+1}/30", flush=True)
            result = {"method": LABELS[variant], "runs": rows,
                      "aggregate": {key: base.aggregate(rows, key) for key in
                                    ("audit_accuracy", "audit_macro_f1", "total_seconds", "seconds", "inference_seconds")}}
            verified.immutable(OUT / name / variant / "result.json", result)
            variants[variant] = result
        results.append({"dataset": name, "preparation": meta, "variants": variants})
    for path, digest in manifest["protected_source_hashes"].items():
        assert verified.sha256(path) == digest, f"Protected source changed: {path}"
    summary = {"status": "complete", "protocol": RULE, "runtime": manifest["runtime"],
               "frozen_protocol_sha256": frozen_hash, "new_training_runs": sum(len(d["variants"])*30 for d in results),
               "original_test_used": False, "api_calls": 0, "datasets": results}
    verified.immutable(OUT / "comparison_summary.json", summary)
    base.atomic_json(OUT / "run_state.json", {"stage": "complete", "new_training_runs": summary["new_training_runs"],
                                             "original_test_used": False, "api_calls": 0, "protected_sources_unchanged": True})
    print(f"COMPLETE {summary['new_training_runs']} validation-audit runs; no original test evaluation.", flush=True)


def self_test():
    artifact = {"candidate_e": torch.tensor([0,0,0,1,1]), "candidate_original": torch.tensor([1,0,0,1,0]).bool(),
                "num_hyperedges": 2}
    full = torch.tensor([1.,.8,.2,1.,.1])
    w = random_mass_weights(artifact, full, 42)
    torch.testing.assert_close(w[[1,2]].sum(), torch.tensor(1.))
    assert w[0] == w[3] == 1 and abs(float(w[4])-.1) < 1e-6
    x = torch.arange(60).view(20,3).float()/60
    y = x[:,0]
    for method in ("ridge", "knn", "extratrees"):
        result = fit_predict(method,x,y,x,.1)
        assert result.shape == (20,) and torch.isfinite(result).all()
    print("Self-test passed: mass matching and extrapolator output contracts.")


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
        with patch("requests.sessions.Session.request", side_effect=RuntimeError("Network forbidden")):
            run_all(base.core.resolve_device(args.device))
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
