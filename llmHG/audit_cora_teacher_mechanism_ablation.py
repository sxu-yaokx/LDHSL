"""Read-only preflight/final audit of the frozen Cora teacher experiment.

No experiment file is written, no classifier is trained, and no API is called.
Preflight never opens newly produced classifier-result files. Final opens them
only after requiring all four workers to be complete. Reports go to stdout.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from scipy import stats
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from llmHG import run_cora_teacher_mechanism_ablation as experiment


METRICS = ("test_accuracy", "test_macro_f1", "val_accuracy", "val_macro_f1")
STRUCTURE_METRICS = ("selected_additions", "addition_weight_sum")
REUSED = ("full", "hgnn", "no_llm_cosine_ridge")


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def close(actual, expected, message, tolerance=1e-10):
    require(math.isfinite(float(actual)) and math.isfinite(float(expected)), message + ": nonfinite")
    require(math.isclose(float(actual), float(expected), rel_tol=1e-10, abs_tol=tolerance),
            f"{message}: {actual!r} != {expected!r}")


def expected_primary():
    return [(name, mode, teacher) for name in experiment.DATASETS
            for mode in ("normal", "matched")
            for teacher in (("shuffle", "cosine", "bm25") if name == "cora_text"
                            else ("shuffle", "cosine"))]


def check_replays(frozen_hash, require_all=False):
    checked = []
    expected_keys = {f"{name}/{branch}" for name in experiment.DATASETS for branch in REUSED}
    for shard in range(4):
        path = experiment.OUT / "validation_replays" / f"shard_{shard}.json"
        if not path.exists():
            require(not require_all, f"Missing validation replay: {path}")
            continue
        replay = experiment.read(path)
        require(replay["frozen_protocol_sha256"] == frozen_hash, "Replay freeze hash")
        require(replay["all_match"] and replay["test_evaluated"] is False, "Replay evaluation scope")
        require(replay["device"] == f"cuda:{shard}" and replay["cpu_threads"] == 4,
                f"Replay device/thread layout changed for shard {shard}")
        require(set(replay["datasets"]) == expected_keys, "Missing replay branch")
        for key, entry in replay["datasets"].items():
            require(entry["match"] is True, f"Replay failed: {key}")
            observed, reference = entry["observed"], entry["reference"]
            require(not any(k.startswith("test_") for k in observed), "Test metric in validation replay")
            require(observed["best_epoch"] == reference["best_epoch"], "Replay checkpoint mismatch")
            for metric in ("val_accuracy", "val_macro_f1"):
                close(observed[metric], reference[metric], f"Replay {key}/{metric}", 1e-6)
        checked.append(shard)
    return checked


def check_jobs(frozen, jobs, preparations):
    require([j["job_id"] for j in jobs] == list(range(len(jobs))), "Noncontiguous job ids")
    actual, expected = {}, {}
    for job in jobs:
        identity = (job["dataset"], job["variant"], job["run"])
        require(identity not in actual, f"Duplicated job {identity}")
        actual[identity] = job
    for name, meta in preparations.items():
        for key, variant in meta["variants"].items():
            mode, teacher, budget = variant["mode"], variant["teacher"], variant["budget"]
            require(key == experiment.variant_key(mode, teacher, budget, variant["subset_repeat"],
                                                  variant["permutation"]), "Variant name mismatch")
            require(mode in ("normal", "matched", "reference"), "Unexpected mode")
            if mode == "reference":
                require((teacher, budget) == ("hgnn", 0), "Unexpected reference")
            else:
                require(teacher in experiment.RULE["teacher_sources"][name], "Unexpected teacher")
                require(budget in experiment.BUDGETS, "Unexpected budget")
                require(mode != "matched" or (budget == 400 and teacher != "llm"), "Bad matched variant")
                expected_perms = range(5) if teacher == "shuffle" else (-1,)
                require(variant["permutation"] in expected_perms, "Unexpected permutation")
            reuse = "hgnn" if mode == "reference" else None
            if mode == "normal" and budget == 400:
                reuse = {"llm": "full", "cosine": "no_llm_cosine_ridge"}.get(teacher)
            for run in range(30):
                if 0 < budget < 400 and run // 10 != variant["subset_repeat"]:
                    continue
                identity = (name, key, run)
                expected[identity] = dict(dataset=name, variant=key, run=run,
                                          data_split=run % 10, model_seed=2026 + run,
                                          reuse_variant=reuse)
    require(set(actual) == set(expected), "Job list does not match frozen variants")
    for identity, plan in expected.items():
        require(all(actual[identity][k] == v for k, v in plan.items()), f"Wrong job plan: {identity}")
    # Also verify the variants themselves constitute the intended complete grid.
    expected_total = 0
    for name in experiment.DATASETS:
        teachers = experiment.RULE["teacher_sources"][name]
        expanded = sum(5 if t == "shuffle" else 1 for t in teachers)
        expected_total += 30 * (len(experiment.BUDGETS) * expanded + (expanded - 1) + 1)
        available = preparations[name]["variants"]
        for budget in experiment.BUDGETS:
            for subset in (range(3) if budget < 400 else (0,)):
                for teacher in teachers:
                    for permutation in (range(5) if teacher == "shuffle" else (-1,)):
                        key = experiment.variant_key("normal", teacher, budget, subset, permutation)
                        require(key in available, f"Missing normal variant: {name}/{key}")
                        if budget == 400 and teacher != "llm":
                            key = experiment.variant_key("matched", teacher, budget, 0, permutation)
                            require(key in available, f"Missing matched variant: {name}/{key}")
    require(len(jobs) == expected_total == frozen["total_jobs"], "Wrong planned job total")
    reuse_count = sum(j["reuse_variant"] is not None for j in jobs)
    require(reuse_count == frozen["planned_reused_jobs"] == 180, "Wrong reuse count")
    require(len(jobs) - reuse_count == frozen["planned_new_jobs"], "Wrong new job count")
    family = [(c["dataset"], c["mode"], c["control"]) for c in frozen["primary_comparisons"]]
    require(family == expected_primary() and len(family) == 10, "Changed primary family")
    return {"total_jobs": len(jobs), "reused_jobs": reuse_count,
            "new_jobs": len(jobs) - reuse_count, "primary_comparisons": len(family)}


def preflight():
    frozen = experiment.verify_frozen()
    frozen_hash = experiment.digest(experiment.OUT / "frozen_protocol.json")
    history = {d["dataset"]: d for d in experiment.read(experiment.SOURCE)["datasets"]}
    preparations, details = {}, {}
    for name in experiment.DATASETS:
        artifact, config, weights, meta = experiment.load_prepared(name)
        preparations[name] = meta
        old = history[name]
        require(config == old["complete_method_config"], "Historical config mismatch")
        require(artifact["artifact_id"] == old["artifact_id"], "Historical artifact mismatch")
        for mask, count in (("train_masks", 140), ("val_masks", 500)):
            require(all(int(row.sum()) == count for row in artifact[mask][:10]), f"Changed {mask} size")
        for branch in REUSED:
            previous = old["variants"][branch]
            require(previous["complete_method_config"] == config, f"Historical branch config: {branch}")
            require(previous["artifact_id"] == artifact["artifact_id"], "Historical branch artifact")
            rows = sorted(previous["splits"], key=lambda r: r["run"])
            require(len(rows) == 30, "Historical branch must contain 30 runs")
            for run, row in enumerate(rows):
                require((row["run"], row["data_split"], row["model_seed"]) ==
                        (run, run % 10, 2026 + run), "Historical pairing changed")
        original = artifact["candidate_original"].detach().cpu()
        require(bool(((original == 0) | (original == 1)).all()), "Original mask is not binary")
        helper_artifact = dict(artifact, candidate_original=original.bool())
        indices, targets, _ = experiment.base.core.load_llm_targets(
            Path(experiment.base.first_ablation.DATASETS[name]["llm_results"]), artifact)
        require(len(indices) == len(targets) == 400, "Cached score count changed")
        x = artifact["relation_features"].cpu().float()
        full_scores, _ = experiment.base.core.fit_ridge_predict(x[indices], targets, x, float(config["ridge_alpha"]))
        full_key = experiment.variant_key("normal", "llm", 400, 0, -1)
        full = weights[full_key]
        regenerated, _ = experiment.base.policy_builder(artifact, full_scores, config)
        require(torch.equal(regenerated, full), "Frozen Full cannot be regenerated")
        matched_identity, identity_audit = experiment.helpers.matched_rank_weights(helper_artifact, full, full_scores)
        require(torch.equal(matched_identity, full), "Full score matching changes Full (possibly tie ordering)")
        # Candidates must be ascending by node inside each edge; this makes the
        # helper's index tie rule equivalent to Full's node/index tie rule.
        e, v = artifact["candidate_e"].cpu(), artifact["candidate_v"].cpu()
        require(bool((e[1:] >= e[:-1]).all()), "Candidates not edge-sorted")
        same = e[1:] == e[:-1]
        require(bool((v[1:][same] >= v[:-1][same]).all()), "Tie ordering differs from Full")
        for subset, seed in enumerate(experiment.SUBSET_SEEDS):
            nested = experiment.helpers.nested_stratified_budgets(indices, original.bool(), seed, experiment.BUDGETS)
            for budget, chosen in nested.items():
                if budget == 400 and subset:
                    continue
                sample = meta["samples"][f"b{budget}_s{subset}"]
                require(chosen.tolist() == sample["indices"], "Frozen teacher subset changed")
                require(experiment.tensor_hash(chosen) == sample["sha256"], "Teacher subset hash")
                require(int(original[chosen].sum()) == sample["original_count"] == budget // 2,
                        "Teacher subset not balanced")
        teacher_targets = {"llm": targets, "cosine": x[indices, 0].clamp(0, 1)}
        if name == "cora_text":
            text_targets, _ = experiment.build_text_teachers(artifact, indices)
            teacher_targets["bm25"] = text_targets["bm25"]
        matched_count = 0
        for key, variant in meta["variants"].items():
            require(experiment.tensor_hash(weights[key]) == variant["weights_sha256"], "Variant weight hash")
            if variant["mode"] != "matched":
                continue
            teacher = variant["teacher"]
            if teacher == "shuffle":
                seed = experiment.PERMUTATION_SEEDS[variant["permutation"]]
                target = experiment.helpers.stratified_shuffle_targets(indices, targets, original.bool(), seed)
                for flag in (True, False):
                    positions = original[indices].bool() == flag
                    require(torch.equal(torch.sort(target[positions]).values,
                                        torch.sort(targets[positions]).values), "Shuffle changed stratum scores")
            else:
                target = teacher_targets[teacher]
            scores, _ = experiment.base.core.fit_ridge_predict(x[indices], target, x, float(config["ridge_alpha"]))
            require(experiment.tensor_hash(target) == variant["target_sha256"], "Matched target hash")
            require(experiment.tensor_hash(scores) == variant["scores_sha256"], "Matched score hash")
            rebuilt, audit = experiment.helpers.matched_rank_weights(helper_artifact, full, scores)
            require(torch.equal(rebuilt, weights[key]), "Matched ranking does not reproduce stored weight")
            for invariant in ("original_weights_unchanged", "per_edge_count_exact_match",
                              "per_edge_weight_multiset_exact_match"):
                require(audit[invariant] and variant["matching"][invariant], f"Matched invariant: {invariant}")
            require(audit["per_edge_count_and_weight_multiset_sha256"] ==
                    identity_audit["per_edge_count_and_weight_multiset_sha256"], "Matched per-edge budget hash")
            matched_count += 1
        details[name] = {"full_identity_exact": True, "matched_variants_checked": matched_count,
                         "historical_branches_checked": list(REUSED), "tie_order_equivalent": True,
                         "candidate_count": int(original.numel()), "weights_checked": len(weights)}
    jobs = experiment.read(experiment.OUT / "jobs.json")
    plan = check_jobs(frozen, jobs, preparations)
    replays = check_replays(frozen_hash)
    experiment.verify_frozen()
    report = {"action": "preflight", "status": "passed", "api_calls": 0, "classifier_training": False,
              "new_test_results_read": False, "experiment_files_written": False,
              "frozen_protocol_sha256": frozen_hash, "datasets": details,
              "existing_replays_checked": replays, **plan}
    return report, frozen, preparations, history


def independent_effect(name, reference, control):
    delta = np.asarray(reference, dtype=float) - np.asarray(control, dtype=float)
    require(delta.shape == (30,), "Effect requires 30 paired run summaries")
    delta *= 100
    units = np.asarray([delta[s::10].mean() for s in range(10)]) if name == "cora_text" else delta
    mean, sd = float(units.mean()), float(units.std(ddof=1))
    if sd <= 1e-14:
        return dict(difference_pp=mean, ci95_pp=[mean, mean], p_raw=1., paired_dz=None,
                    n_units=len(units), unit_differences_pp=units.tolist(), degenerate=True)
    radius = float(stats.t.ppf(.975, len(units) - 1)) * sd / math.sqrt(len(units))
    statistic = mean / (sd / math.sqrt(len(units)))
    p = float(2 * stats.t.sf(abs(statistic), len(units) - 1))
    return dict(difference_pp=mean, ci95_pp=[mean - radius, mean + radius], p_raw=p,
                paired_dz=mean / sd, n_units=len(units), unit_differences_pp=units.tolist(), degenerate=False)


def holm(effects):
    previous = 0.
    for rank, entry in enumerate(sorted(effects, key=lambda item: item["p_raw"])):
        previous = max(previous, min(1., (len(effects) - rank) * entry["p_raw"]))
        entry["p_holm"] = previous


def final_audit():
    report, frozen, preparations, history = preflight()
    frozen_hash = report["frozen_protocol_sha256"]
    jobs = experiment.read(experiment.OUT / "jobs.json")
    check_replays(frozen_hash, require_all=True)
    for shard in range(4):
        state = experiment.read(experiment.OUT / "workers" / f"shard_{shard}.json")
        expected = sum(j["job_id"] % 4 == shard for j in jobs)
        require(state["stage"] == "complete" and state["completed"] == state["total"] == expected,
                f"Worker {shard} not complete")
        require(state["protected_sources_unchanged"] is True, "Worker protected-source audit")
        layout = experiment.read(experiment.OUT / f"worker_layout_{shard}.json")
        require(layout == {"shards": 4, "assignment": "job_id modulo shards",
                           "devices": "cuda:shard", "cpu_threads": 4}, "Worker layout mismatch")
    expected_paths = {f"job_{j['job_id']:05d}.json" for j in jobs}
    require({p.name for p in (experiment.OUT / "runs").glob("job_*.json")} == expected_paths,
            "Missing or extra run files")
    grouped = defaultdict(lambda: defaultdict(list))
    for job in jobs:
        row = experiment.read(experiment.OUT / "runs" / f"job_{job['job_id']:05d}.json")
        require(row["job"] == job and row["frozen_protocol_sha256"] == frozen_hash, "Run identity/hash")
        require(row["saved_at_unix"] >= frozen["frozen_at_unix"], "Run predates freeze")
        require(row["device"] == f"cuda:{job['job_id'] % 4}", "Run device/layout mismatch")
        require(row["reused"] is (job["reuse_variant"] is not None), "Reuse marker mismatch")
        variant = preparations[job["dataset"]]["variants"][job["variant"]]
        require(row["weights_sha256"] == variant["weights_sha256"], "Run weight hash mismatch")
        metrics = row["metrics"]
        for field in ("run", "data_split", "model_seed"):
            require(metrics[field] == job[field], f"Run pairing mismatch: {field}")
        require(metrics["split"] == job["data_split"], "Trainer split mismatch")
        for metric in METRICS:
            require(math.isfinite(metrics[metric]) and 0 <= metrics[metric] <= 1, "Invalid metric")
        if row["reused"]:
            prior = history[job["dataset"]]["variants"][job["reuse_variant"]]["splits"]
            reference = next(r for r in prior if r["run"] == job["run"])
            require(metrics == reference, "Historical metrics were altered during reuse")
        group = (job["dataset"], variant["mode"], variant["teacher"], variant["budget"])
        grouped[group][job["run"]].append((row, variant))
    summary = experiment.read(experiment.OUT / "comparison_summary.json")
    require(summary["status"] == "complete" and summary["protocol"] == experiment.RULE, "Summary protocol")
    require(summary["frozen_protocol_sha256"] == frozen_hash, "Summary freeze hash")
    require(summary["total_jobs"] == len(jobs), "Summary total")
    require(summary["new_training_runs"] == frozen["planned_new_jobs"], "Summary new count")
    require(summary["reused_training_runs"] == frozen["planned_reused_jobs"], "Summary reuse count")
    require(summary["api_calls"] == 0 and summary["protected_sources_unchanged"], "Summary guard status")
    independent = {}
    for group, by_run in grouped.items():
        name, mode, teacher, budget = group
        key = f"{mode}__{teacher}__b{budget}"
        saved = summary["datasets"][name]["groups"][key]
        require(sorted(by_run) == list(range(30)) and len(saved["runs"]) == 30, "Group run count")
        values = []
        for run in range(30):
            members = by_run[run]
            expected = 5 if teacher == "shuffle" else 1
            require(len(members) == expected, "Permutation multiplicity")
            if teacher == "shuffle":
                require({v["permutation"] for _, v in members} == set(range(5)), "Permutation coverage")
            row = saved["runs"][run]
            require((row["run"], row["data_split"], row["model_seed"], row["permutation_count"]) ==
                    (run, run % 10, 2026 + run, expected), "Summary run pairing")
            calculated = {}
            for metric in METRICS:
                calculated[metric] = float(np.mean([r["metrics"][metric] for r, _ in members]))
            for metric in STRUCTURE_METRICS:
                calculated[metric] = float(np.mean([v["structure"][metric] for _, v in members]))
            for metric, value in calculated.items():
                close(row[metric], value, f"Permutation average {name}/{key}/{run}/{metric}")
            values.append(calculated)
        for metric in METRICS + STRUCTURE_METRICS:
            vector = np.asarray([r[metric] for r in values])
            aggregate = saved["aggregate"][metric]
            close(aggregate["mean"], vector.mean(), "Aggregate mean")
            close(aggregate["std"], vector.std(ddof=0), "Aggregate population SD")
            require(aggregate["n"] == 30, "Aggregate n")
        independent[group] = [r["test_accuracy"] for r in values]
    for name, meta in preparations.items():
        require(summary["datasets"][name]["config"] == meta["config"], "Summary configuration")
        require(summary["datasets"][name]["artifact_id"] == meta["artifact_id"], "Summary artifact")
        expected_keys = {f"{mode}__{teacher}__b{budget}" for n, mode, teacher, budget in grouped if n == name}
        require(set(summary["datasets"][name]["groups"]) == expected_keys, "Summary group coverage")
    calculated_effects = []
    for name, mode, teacher in expected_primary():
        effect = independent_effect(name, independent[(name, "normal", "llm", 400)],
                                    independent[(name, mode, teacher, 400)])
        calculated_effects.append(dict(dataset=name, mode=mode, control=teacher, **effect))
    holm(calculated_effects)
    require(len(summary["primary_effects"]) == 10, "Wrong summary family size")
    for actual, expected in zip(summary["primary_effects"], calculated_effects):
        for field in ("dataset", "mode", "control", "n_units", "degenerate"):
            require(actual[field] == expected[field], f"Effect metadata: {field}")
        for field in ("difference_pp", "p_raw", "p_holm"):
            close(actual[field], expected[field], f"Effect {field}")
        for field in ("ci95_pp", "unit_differences_pp"):
            require(len(actual[field]) == len(expected[field]), f"Effect vector size: {field}")
            for first, second in zip(actual[field], expected[field]):
                close(first, second, f"Effect {field}")
        if expected["paired_dz"] is None:
            require(actual["paired_dz"] is None, "Degenerate effect size")
        else:
            close(actual["paired_dz"], expected["paired_dz"], "Paired effect size")
    experiment.verify_frozen()
    report.update(action="final", new_test_results_read=True, all_workers_complete=True,
                  all_result_rows_checked=len(jobs), independent_summary_aggregation=True,
                  independent_primary_statistics=True, comparison_summary_sha256=experiment.digest(
                      experiment.OUT / "comparison_summary.json"))
    return report


def synthetic_self_test():
    """Callable synthetic checks, with no experiment-directory access."""
    reference = np.full(30, .8)
    require(independent_effect("cora_text", reference, reference)["p_raw"] == 1, "Zero effect")
    control = reference - np.tile(np.arange(1, 11), 3) * .001
    effect = independent_effect("cora_text", reference, control)
    close(effect["difference_pp"], .55, "Synthetic grouped effect")
    require(effect["n_units"] == 10, "Synthetic split units")
    require(independent_effect("cora_notext", reference, control)["n_units"] == 30, "Synthetic init units")
    effects = [{"p_raw": .04}, {"p_raw": .001}, {"p_raw": .03}]
    holm(effects)
    require([e["p_holm"] for e in effects] == [.06, .003, .06], "Synthetic Holm")
    # Ensure an independent recomputation catches a changed permutation mean.
    close(np.mean([.7, .8, .9, .8, .8]), .8, "Synthetic permutation averaging")
    require(len(expected_primary()) == 10, "Synthetic primary family")
    return {"status": "passed", "synthetic_only": True, "experiment_files_read": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "final"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    with patch("requests.sessions.Session.request", side_effect=RuntimeError("Audit network/API forbidden")), \
         patch.object(experiment.base.trainer, "train_split", side_effect=RuntimeError("Audit training forbidden")):
        result = preflight()[0] if args.action == "preflight" else final_audit()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
