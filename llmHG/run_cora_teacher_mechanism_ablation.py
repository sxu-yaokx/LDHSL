"""Frozen teacher-mechanism ablations, using cached scores only.

Full, HGNN, their configurations, and historical results are read-only.  All
teacher samples, structures, jobs, and statistical comparisons are frozen before
new test evaluations.  Existing Cora splits are historically used, not a fresh
holdout.  This is an experiment runner, not a modification of the method.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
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
from scipy import stats
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from llmHG import run_cora_strict_ablation as base
from llmHG import run_cora_component_ablation_verified as verified
from llmHG import ablation_teacher_mechanism_helpers as helpers
from llmHG.ablation_extra_teachers import build_text_teachers

OUT = ROOT / "outputs/cora_teacher_mechanism_ablation_20261016"
PREVIOUS = ROOT / "outputs/cora_component_ablation_verified_20261015"
SOURCE = PREVIOUS / "comparison_summary.json"
DATASETS = ("cora_text", "cora_notext")
BUDGETS = (50, 100, 200, 400)
SUBSET_SEEDS = (16102601, 16102602, 16102603)
PERMUTATION_SEEDS = (26102601, 26102602, 26102603, 26102604, 26102605)
RULE = {
    "version": 1, "method_changed": False, "hgnn_changed": False,
    "api_calls": 0, "hyperparameter_search": False, "independent_test": False,
    "datasets": list(DATASETS), "budgets": list(BUDGETS), "model_runs": 30,
    "model_seed_base": 2026, "data_split": "run modulo 10",
    "subset_seeds": list(SUBSET_SEEDS), "subset_repeat_for_run": "run // 10; three paired subset/initialization blocks",
    "permutation_seeds": list(PERMUTATION_SEEDS),
    "sampling": "nested stratified subsets within original/new relation type; same indices for all teachers",
    "shuffle": "permute targets within original/new type, preserving each type's empirical score distribution",
    "budget_400": "all 400 cached scores; subset repeat has no effect",
    "teacher_sources": {"cora_text": ["llm", "cosine", "bm25", "shuffle"],
                        "cora_notext": ["llm", "cosine", "shuffle"]},
    "sentence_teacher": "not included without a verified clean locally available encoder; do not substitute LLM-answer embeddings",
    "normal": "original frozen ridge and complete method's structure policy; includes score-scale/density effects",
    "matched": "400-score controls only; preserve Full original weights and per-edge added count/weight multiset; change ranking/locations",
    "training": "original 140 training nodes; 500 validation nodes for checkpoint accuracy then macro-F1",
    "test": "one final test evaluation per newly trained job after validation checkpoint selection",
    "primary": "400-score Full minus shuffle/cosine/BM25, separately for normal/matched modes; BM25 Cora-T only",
    "multiplicity": "Holm across 10 predeclared primary comparisons; no significance selection along budget curves",
    "units": {"cora_text": "10 split means after averaging three paired model runs and five permutations within a run",
              "cora_notext": "30 paired initialization differences after averaging five permutations; conditional on fixed data and permutation set"},
    "budget_statistics": "descriptive mean and population SD across 30 paired run summaries; not independent draws of a new dataset",
    "teacher_repeat_statistics": "five permutation runs are averaged before computing paired effects, never treated as 150 independent samples",
    "historical_reuse": "Full/HGNN/cosine-400 only after tensor/config/seed hashes and per-worker validation-only replays of all three branches match",
    "limitations": [
        "Existing test/validation data and Full configurations have been used historically; this is conditional exploratory evidence.",
        "Matched controls inherit Full per-edge budgets and original weights; they are not independent LLM-free pipelines.",
        "Normal teacher controls use frozen Full thresholds, not separately optimized teacher-specific thresholds.",
        "Low-budget sample repeat is paired with initialization block; curves do not separately estimate both variance components.",
        "No claim that new random seeds or additional repetitions turn historical Cora into an untouched test set.",
    ],
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_hash(value):
    return verified.tensor_hash(value)


def immutable(path, payload):
    path = Path(path)
    if path.exists():
        if read(path) != payload:
            raise RuntimeError(f"Refusing to replace a frozen file: {path}")
    else:
        base.atomic_json(path, payload)


@contextmanager
def exclusive_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump({"pid": os.getpid(), "started_at_unix": time.time()}, stream)
        yield
    finally:
        path.unlink(missing_ok=True)


def source_paths():
    return [Path(__file__), ROOT / "llmHG/ablation_teacher_mechanism_helpers.py",
            ROOT / "llmHG/ablation_extra_teachers.py", ROOT / "llmHG/run_cora_strict_ablation.py",
            ROOT / "llmHG/run_cora_component_ablation_verified.py",
            ROOT / "llmHG/cora_text_llm_sr_hgnn.py", ROOT / "llmHG/cora_notext_llm_sr_hgnn.py",
            ROOT / "llmHG/tune_cora_text_accuracy.py", ROOT / "dhgbench/lib_models/HNN/HGNN.py",
            SOURCE, PREVIOUS / "frozen_protocol.json",
            ROOT / "outputs/cora_strict_ablation_30runs/strict_ablation_summary.json",
            ROOT / "outputs/cora_extended_validation_ablation_20261015/comparison_summary.json"]


def variant_key(mode, teacher, budget, subset, permutation):
    return f"{mode}__{teacher}__b{budget:03d}__s{subset}__p{permutation}"


def load_inputs(name, historical):
    spec = base.first_ablation.DATASETS[name]
    previous_manifest = read(PREVIOUS / name / "manifest.json")
    for field, path in (("artifact_file_sha256", spec["artifact"]), ("teacher_cache_sha256", spec["llm_results"])):
        assert digest(path) == previous_manifest[field], f"Changed input: {path}"
    artifact = base.core.load_training_artifact(str(spec["artifact"]))
    for key, expected in previous_manifest["input_tensor_sha256"].items():
        assert tensor_hash(artifact[key]) == expected, f"Input tensor differs: {name}/{key}"
    config = copy.deepcopy(previous_manifest["complete_method_config"])
    assert config == historical["complete_method_config"] and int(config["seed"]) == 2026
    assert artifact["artifact_id"] == historical["artifact_id"]
    assert int(artifact["train_masks"][0].sum()) == 140
    assert int(artifact["val_masks"][0].sum()) == 500
    if name == "cora_notext":
        for key in ("train_masks", "val_masks", "test_masks"):
            assert torch.equal(artifact[key][:10], artifact[key][0].expand_as(artifact[key][:10]))
    else:
        assert len(torch.unique(artifact["train_masks"][:10], dim=0)) == 10
    base.core.RELATION_FEATURE_NAMES = list(artifact["relation_feature_names"])
    indices, targets, _ = base.core.load_llm_targets(Path(spec["llm_results"]), artifact)
    assert len(indices) == len(targets) == 400 and len(torch.unique(indices)) == 400
    assert int(artifact["candidate_original"][indices].sum()) == 200
    assert torch.equal(indices, torch.sort(artifact["sampled_candidate_indices"].cpu().long()).values)
    return artifact, config, indices.cpu(), targets.cpu(), previous_manifest


def prepare_dataset(name, historical):
    artifact, config, indices, targets, old_manifest = load_inputs(name, historical)
    x = artifact["relation_features"].cpu().float()
    helper_artifact = dict(artifact, candidate_original=artifact["candidate_original"].cpu().bool())
    alpha = float(config["ridge_alpha"])
    full_scores, _ = base.core.fit_ridge_predict(x[indices], targets, x, alpha)
    full_weights, _ = base.policy_builder(artifact, full_scores, config)
    assert tensor_hash(full_weights) == old_manifest["weights_sha256"]["full"]
    full_replay_scores, _, _ = base.core.fit_structure_student(x, indices, targets, alpha, 5, 2026)
    assert torch.equal(full_scores, full_replay_scores)
    nested = [helpers.nested_stratified_budgets(indices, helper_artifact["candidate_original"], seed, BUDGETS)
              for seed in SUBSET_SEEDS]
    weights, records, jobs = {}, {}, []
    sampled = {}
    if name == "cora_text":
        # The raw aligned text and original edge members are used, never labels.
        text_target_build = build_text_teachers
    else:
        text_target_build = None
    source_lookup = {int(idx): pos for pos, idx in enumerate(indices)}

    def add(mode, teacher, budget, subset, permutation, score, target, chosen, extra):
        key = variant_key(mode, teacher, budget, subset, permutation)
        if mode == "matched":
            weight, match_audit = helpers.matched_rank_weights(helper_artifact, full_weights, score)
            structure = {k: v for k, v in match_audit.items() if k != "per_edge"}
            match_audit = dict(structure)
        else:
            weight, _ = base.policy_builder(artifact, score, config)
            match_audit = None
            structure = {k: v for k, v in helpers.weight_diagnostics(helper_artifact, weight, full_weights).items()
                         if k != "per_edge"}
        info = {
            "mode": mode, "teacher": teacher, "budget": budget, "subset_repeat": subset,
            "permutation": permutation, "sample_indices_sha256": tensor_hash(chosen),
            "target_sha256": tensor_hash(target), "scores_sha256": tensor_hash(score),
            "weights_sha256": tensor_hash(weight), "structure": structure,
            "matching": match_audit, **extra,
        }
        if budget == 400 and mode == "normal" and teacher == "llm":
            assert torch.equal(weight, full_weights)
        if budget == 400 and mode == "normal" and teacher == "cosine":
            assert tensor_hash(weight) == old_manifest["weights_sha256"]["no_llm_cosine_ridge"]
        weights[key], records[key] = weight, info
        for run in range(30):
            if budget < 400 and run // 10 != subset:
                continue
            reuse = None
            if mode == "normal" and budget == 400:
                reuse = {"llm": "full", "cosine": "no_llm_cosine_ridge"}.get(teacher)
            jobs.append({"dataset": name, "variant": key, "run": run, "data_split": run % 10,
                         "model_seed": 2026 + run, "reuse_variant": reuse})

    for budget in BUDGETS:
        for subset in (range(3) if budget < 400 else (0,)):
            chosen = nested[subset][budget]
            assert len(chosen) == budget
            positions = torch.tensor([source_lookup[int(i)] for i in chosen], dtype=torch.long)
            teacher_targets = {"llm": targets[positions], "cosine": x[chosen, 0].clamp(0, 1)}
            extra = {}
            if text_target_build is not None:
                available, text_metadata = text_target_build(artifact, chosen)
                assert "bm25" in available
                teacher_targets["bm25"] = available["bm25"]
                extra["bm25"] = text_metadata["bm25"]
            sampled[f"b{budget}_s{subset}"] = {
                "indices": chosen.tolist(), "sha256": tensor_hash(chosen),
                "original_count": int(artifact["candidate_original"][chosen].sum()),
                "subset_seed": SUBSET_SEEDS[subset],
            }
            for teacher, values in teacher_targets.items():
                scores, _ = base.core.fit_ridge_predict(x[chosen], values, x, alpha)
                meta = {"teacher_metadata": extra.get(teacher), "teacher_score_count": budget}
                add("normal", teacher, budget, subset, -1, scores, values, chosen, meta)
                if budget == 400 and teacher != "llm":
                    add("matched", teacher, budget, subset, -1, scores, values, chosen, meta)
            for perm, seed in enumerate(PERMUTATION_SEEDS):
                values = helpers.stratified_shuffle_targets(chosen, teacher_targets["llm"], helper_artifact["candidate_original"], seed)
                scores, _ = base.core.fit_ridge_predict(x[chosen], values, x, alpha)
                meta = {"permutation_seed": seed, "teacher_score_count": budget}
                add("normal", "shuffle", budget, subset, perm, scores, values, chosen, meta)
                if budget == 400:
                    add("matched", "shuffle", budget, subset, perm, scores, values, chosen, meta)
            print(f"[prepared] {name} budget={budget} subset={subset}; no training or test metrics", flush=True)

    hgnn_key = variant_key("reference", "hgnn", 0, 0, -1)
    weights[hgnn_key] = artifact["candidate_original"].cpu().float()
    records[hgnn_key] = {"mode": "reference", "teacher": "hgnn", "budget": 0,
                         "subset_repeat": 0, "permutation": -1,
                         "weights_sha256": tensor_hash(weights[hgnn_key]),
                         "structure": {k: v for k, v in helpers.weight_diagnostics(helper_artifact, weights[hgnn_key], full_weights).items()
                                       if k != "per_edge"}}
    for run in range(30):
        jobs.append({"dataset": name, "variant": hgnn_key, "run": run, "data_split": run % 10,
                     "model_seed": 2026 + run, "reuse_variant": "hgnn"})
    directory = OUT / name
    directory.mkdir(parents=True, exist_ok=True)
    weight_file = directory / "weights.pt"
    if weight_file.exists():
        previous_weights = base.core.torch_load(weight_file)
        assert previous_weights.keys() == weights.keys()
        assert all(torch.equal(weights[key], previous_weights[key]) for key in weights)
    else:
        torch.save(weights, weight_file)
    metadata = {
        "dataset": name, "artifact_id": artifact["artifact_id"], "config": config,
        "artifact_path": str(base.first_ablation.DATASETS[name]["artifact"]),
        "artifact_file_sha256": old_manifest["artifact_file_sha256"],
        "teacher_cache_sha256": old_manifest["teacher_cache_sha256"],
        "input_tensor_sha256": old_manifest["input_tensor_sha256"],
        "weights_file_sha256": digest(weight_file), "variants": records, "samples": sampled,
        "train_count": 140, "val_count": 500, "test_count": int(artifact["test_masks"][0].sum()),
        "full_weights_sha256": tensor_hash(full_weights),
    }
    immutable(directory / "preparation.json", metadata)
    return metadata, jobs


def prepare():
    if (OUT / "frozen_protocol.json").exists():
        verify_frozen()
        print("Already prepared and frozen; no new training/evaluation.", flush=True)
        return
    historical = {d["dataset"]: d for d in read(SOURCE)["datasets"]}
    prior_sources = read(PREVIOUS / "run_manifest.json")["protected_source_hashes"]
    for path, expected in prior_sources.items():
        if Path(path).name in ("cora_text_llm_sr_hgnn.py", "tune_cora_text_accuracy.py", "HGNN.py"):
            assert digest(path) == expected, f"Method/trainer differs from frozen historical experiment: {path}"
    protected = {str(path): digest(path) for path in source_paths()}
    immutable(OUT / "protocol.json", RULE)
    all_jobs, datasets = [], {}
    for name in DATASETS:
        datasets[name], jobs = prepare_dataset(name, historical[name])
        all_jobs.extend(jobs)
    for index, job in enumerate(all_jobs):
        job["job_id"] = index
    assert len({(j["dataset"], j["variant"], j["run"]) for j in all_jobs}) == len(all_jobs)
    immutable(OUT / "jobs.json", all_jobs)
    comparisons = [{"dataset": name, "mode": mode, "control": teacher}
                   for name in DATASETS for mode in ("normal", "matched")
                   for teacher in (("shuffle", "cosine", "bm25") if name == "cora_text" else ("shuffle", "cosine"))]
    assert len(comparisons) == 10
    for path, expected in protected.items():
        assert digest(path) == expected
    frozen = {
        "protocol": RULE, "frozen_at_unix": time.time(), "protected_sources": protected,
        "preparation_hashes": {name: digest(OUT / name / "preparation.json") for name in DATASETS},
        "jobs_sha256": digest(OUT / "jobs.json"), "protocol_sha256": digest(OUT / "protocol.json"),
        "primary_comparisons": comparisons, "total_jobs": len(all_jobs),
        "planned_reused_jobs": sum(j["reuse_variant"] is not None for j in all_jobs),
        "planned_new_jobs": sum(j["reuse_variant"] is None for j in all_jobs),
        "all_structures_frozen_before_new_test": True, "api_calls": 0,
    }
    immutable(OUT / "frozen_protocol.json", frozen)
    base.atomic_json(OUT / "run_state.json", {"stage": "prepared", "total_jobs": len(all_jobs),
                                             "new_jobs": frozen["planned_new_jobs"], "api_calls": 0})
    print(json.dumps({k: frozen[k] for k in ("total_jobs", "planned_reused_jobs", "planned_new_jobs")}), flush=True)


def verify_frozen():
    frozen = read(OUT / "frozen_protocol.json")
    assert frozen["protocol"] == RULE
    for path, expected in frozen["protected_sources"].items():
        assert digest(path) == expected, f"Protected source changed: {path}"
    assert digest(OUT / "jobs.json") == frozen["jobs_sha256"]
    assert digest(OUT / "protocol.json") == frozen["protocol_sha256"]
    for name, expected in frozen["preparation_hashes"].items():
        assert digest(OUT / name / "preparation.json") == expected
        meta = read(OUT / name / "preparation.json")
        assert digest(meta["artifact_path"]) == meta["artifact_file_sha256"]
        assert digest(OUT / name / "weights.pt") == meta["weights_file_sha256"]
        assert digest(base.first_ablation.DATASETS[name]["llm_results"]) == meta["teacher_cache_sha256"]
    return frozen


def load_prepared(name):
    meta = read(OUT / name / "preparation.json")
    artifact = base.core.load_training_artifact(meta["artifact_path"])
    weights = base.core.torch_load(OUT / name / "weights.pt")
    for key, weight in weights.items():
        assert tensor_hash(weight) == meta["variants"][key]["weights_sha256"]
    for key, expected in meta["input_tensor_sha256"].items():
        assert tensor_hash(artifact[key]) == expected
    return artifact, meta["config"], weights, meta


def replay_validation(prepared, history, device, shard, frozen_hash):
    target = OUT / "validation_replays" / f"shard_{shard}.json"
    if target.exists():
        saved = read(target)
        assert saved["frozen_protocol_sha256"] == frozen_hash and saved["all_match"]
        return
    records = {}
    for name, (artifact, config, weights, _) in prepared.items():
        val_only = {k: v for k, v in artifact.items() if k != "test_masks"}
        val_only["labels"] = artifact["labels"].clone()
        visible = artifact["train_masks"][0] | artifact["val_masks"][0]
        val_only["labels"][~visible] = -100
        for prior_name, weight_key in (
            ("full", variant_key("normal", "llm", 400, 0, -1)),
            ("hgnn", variant_key("reference", "hgnn", 0, 0, -1)),
            ("no_llm_cosine_ridge", variant_key("normal", "cosine", 400, 0, -1)),
        ):
            previous = history[name]["variants"][prior_name]
            assert previous["complete_method_config"] == config
            ref = sorted(previous["splits"], key=lambda r: r["run"])[0]
            actual, _ = base.trainer.train_split(val_only, weights[weight_key], config, 0, device, evaluate_test=False)
            matched = actual["best_epoch"] == ref["best_epoch"] and all(
                math.isclose(actual[key], ref[key], abs_tol=1e-6) for key in ("val_accuracy", "val_macro_f1"))
            records[f"{name}/{prior_name}"] = {"match": matched, "observed": actual,
                             "reference": {key: ref[key] for key in ("best_epoch", "val_accuracy", "val_macro_f1")}}
            assert matched, f"Validation-only replay failed on {name}/{prior_name}/{device}; no new test run is allowed"
    immutable(target, {"all_match": True, "test_evaluated": False, "device": str(device),
                       "cpu_threads": torch.get_num_threads(), "frozen_protocol_sha256": frozen_hash,
                       "datasets": records})


def worker(shard, shards, device):
    frozen = verify_frozen()
    frozen_hash = digest(OUT / "frozen_protocol.json")
    assert 0 <= shard < shards and shards == 4
    layout = {"shards": shards, "assignment": "job_id modulo shards", "devices": "cuda:shard", "cpu_threads": 4}
    immutable(OUT / f"worker_layout_{shard}.json", layout)
    history = {d["dataset"]: d for d in read(SOURCE)["datasets"]}
    prepared = {name: load_prepared(name) for name in DATASETS}
    replay_validation(prepared, history, device, shard, frozen_hash)
    jobs = [j for j in read(OUT / "jobs.json") if j["job_id"] % shards == shard]
    completed = reused = 0
    state_path = OUT / "workers" / f"shard_{shard}.json"
    started = time.time()
    for job in jobs:
        destination = OUT / "runs" / f"job_{job['job_id']:05d}.json"
        if destination.exists():
            row = read(destination)
            assert row["job"] == job and row["frozen_protocol_sha256"] == frozen_hash
            assert row["saved_at_unix"] >= frozen["frozen_at_unix"]
        else:
            name, key, run = job["dataset"], job["variant"], job["run"]
            artifact, config, weights, meta = prepared[name]
            if job["reuse_variant"] is not None:
                refs = {r["run"]: r for r in history[name]["variants"][job["reuse_variant"]]["splits"]}
                actual = copy.deepcopy(refs[run])
                assert actual["data_split"] == job["data_split"] and actual["model_seed"] == job["model_seed"]
                reused += 1
            else:
                conf = dict(config, seed=job["model_seed"] - job["data_split"])
                actual, _ = base.trainer.train_split(artifact, weights[key], conf, job["data_split"], device,
                                                     evaluate_test=True)
                actual.update(run=run, data_split=job["data_split"], model_seed=job["model_seed"])
            row = {"job": job, "metrics": actual, "reused": job["reuse_variant"] is not None,
                   "weights_sha256": meta["variants"][key]["weights_sha256"],
                   "frozen_protocol_sha256": frozen_hash, "saved_at_unix": time.time(), "device": str(device)}
            immutable(destination, row)
        completed += 1
        base.atomic_json(state_path, {"stage": "training", "pid": os.getpid(), "shard": shard,
                                     "completed": completed, "total": len(jobs), "last_job_id": job["job_id"],
                                     "elapsed_seconds": time.time() - started, "updated_at_unix": time.time()})
        if completed % 25 == 0 or completed == len(jobs):
            print(f"[worker {shard}] {completed}/{len(jobs)} jobs saved; {time.time()-started:.1f}s", flush=True)
    verify_frozen()
    base.atomic_json(state_path, {"stage": "complete", "pid": os.getpid(), "shard": shard,
                                 "completed": completed, "total": len(jobs), "updated_at_unix": time.time(),
                                 "elapsed_seconds": time.time() - started, "protected_sources_unchanged": True})


def describe(values):
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=0)), "n": int(a.size)}


def paired_effect(name, reference, control):
    assert len(reference) == len(control) == 30
    delta = np.asarray([(a["test_accuracy"] - b["test_accuracy"]) * 100 for a, b in zip(reference, control)])
    units = np.asarray([delta[np.arange(30) % 10 == split].mean() for split in range(10)]) if name == "cora_text" else delta
    mean, sd = float(units.mean()), float(units.std(ddof=1))
    if sd <= 1e-14:
        interval, p, dz = [mean, mean], 1., None
        degenerate = True
    else:
        radius = float(stats.t.ppf(.975, len(units)-1) * sd / np.sqrt(len(units)))
        interval = [mean-radius, mean+radius]
        p, dz, degenerate = float(stats.ttest_1samp(units, 0.).pvalue), mean/sd, False
    return {"difference_pp": mean, "ci95_pp": interval, "p_raw": p, "paired_dz": dz,
            "n_units": len(units), "unit_differences_pp": units.tolist(), "degenerate": degenerate,
            "unit": RULE["units"][name]}


def finalize():
    frozen = verify_frozen()
    frozen_hash = digest(OUT / "frozen_protocol.json")
    jobs = read(OUT / "jobs.json")
    records = []
    for job in jobs:
        path = OUT / "runs" / f"job_{job['job_id']:05d}.json"
        if not path.exists():
            raise RuntimeError(f"Not complete: missing job {job['job_id']}")
        row = read(path)
        assert row["job"] == job and row["frozen_protocol_sha256"] == frozen_hash
        assert row["saved_at_unix"] >= frozen["frozen_at_unix"]
        records.append(row)
    datasets = {}
    for name in DATASETS:
        meta = read(OUT / name / "preparation.json")
        grouped = {}
        for row in records:
            if row["job"]["dataset"] != name:
                continue
            v = meta["variants"][row["job"]["variant"]]
            key = f"{v['mode']}__{v['teacher']}__b{v['budget']}"
            grouped.setdefault(key, {}).setdefault(row["job"]["run"], []).append(row)
        groups = {}
        for key, by_run in grouped.items():
            assert sorted(by_run) == list(range(30))
            averaged = []
            for run in range(30):
                rows = by_run[run]
                expected = 5 if "__shuffle__" in key else 1
                assert len(rows) == expected
                if expected == 5:
                    perms = {meta["variants"][r["job"]["variant"]]["permutation"] for r in rows}
                    assert perms == set(range(5))
                aggregate = {metric: float(np.mean([r["metrics"][metric] for r in rows]))
                             for metric in ("test_accuracy", "test_macro_f1", "val_accuracy", "val_macro_f1")}
                aggregate.update(run=run, data_split=run % 10, model_seed=2026+run, permutation_count=expected)
                for metric in ("selected_additions", "addition_weight_sum"):
                    aggregate[metric] = float(np.mean([meta["variants"][r["job"]["variant"]]["structure"][metric] for r in rows]))
                averaged.append(aggregate)
            groups[key] = {"runs": averaged, "aggregate": {metric: describe([r[metric] for r in averaged])
                           for metric in ("test_accuracy", "test_macro_f1", "val_accuracy", "val_macro_f1",
                                          "selected_additions", "addition_weight_sum")}}
        datasets[name] = {"config": meta["config"], "artifact_id": meta["artifact_id"], "groups": groups}
    effects = []
    for spec in frozen["primary_comparisons"]:
        groups = datasets[spec["dataset"]]["groups"]
        effect = paired_effect(spec["dataset"], groups["normal__llm__b400"]["runs"],
                               groups[f"{spec['mode']}__{spec['control']}__b400"]["runs"])
        effects.append({**spec, **effect})
    maximum = 0.
    for rank, effect in enumerate(sorted(effects, key=lambda e: e["p_raw"])):
        maximum = max(maximum, min(1., (len(effects)-rank)*effect["p_raw"]))
        effect["p_holm"] = maximum
    summary = {"status": "complete", "protocol": RULE, "frozen_protocol_sha256": frozen_hash,
               "total_jobs": len(records), "new_training_runs": sum(not r["reused"] for r in records),
               "reused_training_runs": sum(r["reused"] for r in records), "api_calls": 0,
               "protected_sources_unchanged": True, "datasets": datasets, "primary_effects": effects,
               "pointwise_intervals": "95% t intervals, not adjusted; Holm applies to all ten primary p values"}
    immutable(OUT / "comparison_summary.json", summary)
    base.atomic_json(OUT / "run_state.json", {"stage": "complete", "total_jobs": len(records),
                                             "new_training_runs": summary["new_training_runs"],
                                             "reused_training_runs": summary["reused_training_runs"],
                                             "api_calls": 0, "protected_sources_unchanged": True})
    print(json.dumps({"status": "complete", "new_runs": summary["new_training_runs"],
                      "reused_runs": summary["reused_training_runs"], "primary_effects": effects}), flush=True)


def status():
    frozen_path = OUT / "frozen_protocol.json"
    if not frozen_path.exists():
        print(json.dumps({"stage": "not_frozen"}))
        return
    frozen = read(frozen_path)
    paths = list((OUT / "runs").glob("job_*.json")) if (OUT / "runs").exists() else []
    workers = [read(p) for p in sorted((OUT / "workers").glob("shard_*.json"))] if (OUT / "workers").exists() else []
    print(json.dumps({"total": frozen["total_jobs"], "saved": len(paths), "workers": workers,
                      "summary_exists": (OUT / "comparison_summary.json").exists()}, indent=2))


def self_test():
    helpers.self_test()
    ref = [{"test_accuracy": .8} for _ in range(30)]
    assert paired_effect("cora_text", ref, ref)["p_raw"] == 1.
    other = [{"test_accuracy": .8 - (i % 10 + 1)*.001} for i in range(30)]
    result = paired_effect("cora_text", ref, other)
    assert result["n_units"] == 10 and math.isclose(result["difference_pp"], .55)
    assert len(RULE["permutation_seeds"]) == 5
    print("Synthetic checks passed; no real training or API calls.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("self-test", "prepare", "worker", "finalize", "status"))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.action == "status":
        status()
        return
    with patch("requests.sessions.Session.request", side_effect=RuntimeError("Network/API forbidden in this experiment")):
        if args.action == "self-test":
            self_test()
        elif args.action == "prepare":
            with exclusive_lock(OUT / "prepare.lock"):
                prepare()
        elif args.action == "worker":
            device = torch.device(args.device)
            if device.type != "cuda":
                raise ValueError("This frozen execution layout requires CUDA GPUs")
            torch.cuda.set_device(device)
            with exclusive_lock(OUT / "workers" / f"shard_{args.shard}.lock"):
                worker(args.shard, args.shards, device)
        elif args.action == "finalize":
            with exclusive_lock(OUT / "finalize.lock"):
                finalize()


if __name__ == "__main__":
    main()
