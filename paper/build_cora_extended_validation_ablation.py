"""Report paired audit-validation ablations without training or API requests.

Descriptive deviations use all 30 runs. Inference uses ten split means for
Cora-T and thirty initializations on the official Cora-N split. The report is
not a new independent-test evaluation, nor a speed benchmark with fixed epochs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "outputs/cora_extended_validation_ablation_20261015/comparison_summary.json"
DEFAULT_OUTPUT = ROOT / "paper/ablation_cora_extended_validation_20261015"
DATASETS = (("cora_text", "Cora-T"), ("cora_notext", "Cora-N"))
RUNS = 30
BOOTSTRAP_REPLICATES = 20_000
BOOTSTRAP_SEED = 712026
GROUP_ORDER = ("reference", "student", "teacher", "weight")
GROUP_LABELS = {"reference": "Reference", "student": "Extrapolator", "teacher": "Teacher", "weight": "Weight"}
GROUP_COLORS = {"reference": "#657786", "student": "#3672a3", "teacher": "#b77028", "weight": "#45917c"}
METHODS = {
    "full": ("Full (LLM + ridge)", "reference"),
    "hgnn": ("HGNN", "reference"),
    "direct_llm": ("Direct LLM", "student"),
    "knn_llm": ("LLM + kNN", "student"),
    "extratrees_llm": ("LLM + ExtraTrees", "student"),
    "random_teacher": ("Random teacher", "teacher"),
    "cosine_teacher": ("Cosine teacher", "teacher"),
    "bm25_teacher": ("BM25 teacher", "teacher"),
    "sentence_teacher": ("Sentence-vector teacher", "teacher"),
    "hard_weight": ("Binary weights", "weight"),
    "random_weight": ("Random weights (matched)", "weight"),
    "mean_weight": ("Mean weights (matched)", "weight"),
}


def finite_vector(values: Any, label: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or len(array) < 2 or not np.all(np.isfinite(array)):
        raise ValueError(f"Expected a finite one-dimensional vector: {label}")
    return array


def t_interval(values: Any) -> list[float]:
    array = finite_vector(values, "t interval")
    mean = float(array.mean())
    sd = float(array.std(ddof=1))
    if sd == 0.0:
        return [mean, mean]
    radius = float(stats.t.ppf(0.975, len(array) - 1)) * sd / math.sqrt(len(array))
    return [mean - radius, mean + radius]


def holm_adjust(p_values: list[float]) -> list[float]:
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in p_values):
        raise ValueError("Holm correction requires finite probabilities.")
    order = np.argsort(p_values, kind="stable")
    adjusted = np.empty(len(p_values), dtype=np.float64)
    running_max = 0.0
    for position, index in enumerate(order):
        running_max = max(running_max, (len(order) - position) * p_values[index])
        adjusted[index] = min(1.0, running_max)
    return [float(value) for value in adjusted]


def ordered_runs(rows: list[dict[str, Any]], label: str) -> list[dict[str, Any]]:
    ordered = sorted(rows, key=lambda row: row["run"])
    if [row["run"] for row in ordered] != list(range(RUNS)):
        raise ValueError(f"Expected exactly 30 unique run IDs: {label}")
    for row in ordered:
        if row["data_split"] != row["run"] % 10:
            raise ValueError(f"Unexpected split index: {label}/{row['run']}")
        if not isinstance(row["model_seed"], int):
            raise ValueError(f"Missing integer model seed: {label}/{row['run']}")
        for metric in ("audit_accuracy", "audit_macro_f1"):
            value = float(row[metric])
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Invalid {metric}: {label}/{row['run']}")
        for metric in ("seconds", "total_seconds", "inference_seconds"):
            value = float(row[metric])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {metric}: {label}/{row['run']}")
        memory = row["gpu_peak_allocated_bytes"]
        if memory is not None and (not isinstance(memory, int) or memory < 0):
            raise ValueError(f"Invalid GPU allocation: {label}/{row['run']}")
        if not isinstance(row["epochs_ran"], int) or row["epochs_ran"] < 1:
            raise ValueError(f"Invalid epoch count: {label}/{row['run']}")
    return ordered


def unit_values(dataset: str, rows: list[dict[str, Any]], metric: str) -> np.ndarray:
    values = np.asarray([row[metric] for row in rows], dtype=np.float64)
    if dataset == "cora_notext":
        return values
    if dataset != "cora_text":
        raise ValueError(f"Unknown dataset: {dataset}")
    split_ids = np.asarray([row["data_split"] for row in rows], dtype=np.int64)
    if set(split_ids.tolist()) != set(range(10)):
        raise ValueError("Cora-T requires ten split IDs.")
    groups = [values[split_ids == split] for split in range(10)]
    if any(len(group) != 3 for group in groups):
        raise ValueError("Cora-T requires three paired initializations per split.")
    return np.asarray([group.mean() for group in groups], dtype=np.float64)


def paired_effect(reference: Any, other: Any, seed: int) -> dict[str, Any]:
    full = finite_vector(reference, "paired reference")
    control = finite_vector(other, "paired control")
    if full.shape != control.shape:
        raise ValueError("Paired unit vectors differ in shape.")
    delta = 100.0 * (full - control)
    mean = float(delta.mean())
    sd = float(delta.std(ddof=1))
    if sd == 0.0:
        p_value = 1.0 if mean == 0.0 else 0.0
        effect_size = None
    else:
        p_value = float(stats.ttest_1samp(delta, 0.0).pvalue)
        effect_size = mean / sd
    rng = np.random.default_rng(seed)
    bootstrap_indices = rng.integers(0, len(delta), (BOOTSTRAP_REPLICATES, len(delta)))
    bootstrap_samples = delta[bootstrap_indices]
    bootstrap_means = bootstrap_samples.mean(axis=1)
    bootstrap_sd = bootstrap_samples.std(axis=1, ddof=1)
    defined = bootstrap_sd > 0
    defined_count = int(defined.sum())
    bootstrap_effects = bootstrap_means[defined] / bootstrap_sd[defined]
    # Do not silently turn a degenerate standardized effect into zero/infinity.
    effect_interval = None
    if effect_size is not None and defined_count / BOOTSTRAP_REPLICATES >= 0.99:
        effect_interval = [float(value) for value in np.quantile(bootstrap_effects, [0.025, 0.975])]
    return {
        "direction": "full_minus_control",
        "n_units": len(delta),
        "delta_accuracy_pp": mean,
        "delta_sample_sd_pp": sd,
        "delta_ci95_t_pp": t_interval(delta),
        "delta_ci95_bootstrap_pp": [float(value) for value in np.quantile(bootstrap_means, [0.025, 0.975])],
        "cohen_dz": effect_size,
        "cohen_dz_ci95_bootstrap": effect_interval,
        "p_two_sided": p_value,
        "unit_differences_pp": delta.tolist(),
        "bootstrap": {
            "seed": seed,
            "replicates": BOOTSTRAP_REPLICATES,
            "resampling_unit": "paired_primary_unit",
            "method": "percentile",
            "defined_dz_replicates": defined_count,
            "undefined_dz_replicates": BOOTSTRAP_REPLICATES - defined_count,
            "dz_interval_rule": "Conditional on finite resamples; omitted if more than 1% are undefined or observed dz is undefined.",
        },
        "degenerate_constant_difference": sd == 0.0,
    }


def describe_metric(dataset: str, rows: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    raw = np.asarray([row[metric] for row in rows], dtype=np.float64) * 100.0
    units = unit_values(dataset, rows, metric) * 100.0
    return {
        "mean_percent": float(raw.mean()),
        "run_population_sd_percent": float(raw.std(ddof=0)),
        "mean_ci95_t_percent": t_interval(units),
        "n_runs": len(raw),
        "n_inference_units": len(units),
        "unit_values_percent": units.tolist(),
    }


def describe_cost(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def describe(values: Any) -> dict[str, float]:
        array = finite_vector(values, "cost")
        return {"mean": float(array.mean()), "population_sd": float(array.std(ddof=0)),
                "median": float(np.median(array)), "sum": float(array.sum()), "max": float(array.max())}

    return {
        "training_and_checkpoint_validation_seconds": describe([row["seconds"] for row in rows]),
        "total_seconds_as_recorded": describe([row["total_seconds"] for row in rows]),
        "single_forward_inference_seconds": describe([row["inference_seconds"] for row in rows]),
        "training_and_checkpoint_validation_seconds_per_epoch": describe([
            row["seconds"] / row["epochs_ran"] for row in rows]),
        "epochs_ran": describe([row["epochs_ran"] for row in rows]),
        "gpu_peak_allocated_mib": describe([row["gpu_peak_allocated_bytes"] / 1024**2 for row in rows])
        if all(row["gpu_peak_allocated_bytes"] is not None for row in rows) else None,
        "interpretation": "Observed run costs, not a fixed-epoch fair speed benchmark; stages outside each recorded timing boundary are excluded.",
    }


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def recorded_teacher_cost(dataset: dict[str, Any]) -> dict[str, Any]:
    """Inspect response metadata only; do not export reasons, prompts, or keys."""
    name = dataset["dataset"]
    filename = ("cora_text_llm_sr_hgnn/cora_text_llm_results.jsonl" if name == "cora_text"
                else "cora_paper_notext_llm_sr_hgnn/cora_paper_notext_llm_results.jsonl")
    path = ROOT / "outputs" / filename
    metadata = []
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                metadata.append({key: row.get(key) for key in
                                 ("candidate_index", "response_id", "provider", "model", "artifact_id")})
    if len(metadata) != 400 or len({row["candidate_index"] for row in metadata}) != 400:
        raise ValueError(f"Historical score cache is not the expected unique 400-pair cache: {name}")
    if any(row["artifact_id"] != dataset["preparation"]["artifact_id"] for row in metadata):
        raise ValueError(f"Historical teacher artifact differs: {name}")
    if any(not row["response_id"] for row in metadata):
        raise ValueError(f"Missing successful response identifiers: {name}")
    response_counts: dict[str, int] = {}
    for row in metadata:
        response_counts[row["response_id"]] = response_counts.get(row["response_id"], 0) + 1
    return {
        "source": str(path), "source_sha256": sha256(path),
        "unique_cached_scores": len(metadata),
        "candidate_count": dataset["preparation"]["candidate_count"],
        "queried_candidate_fraction": len(metadata) / dataset["preparation"]["candidate_count"],
        "unique_successful_responses": len(response_counts),
        "scores_per_successful_response": sorted(set(response_counts.values())),
        "provider": sorted({row["provider"] for row in metadata}),
        "model": sorted({row["model"] for row in metadata}),
        "prompt_tokens": None, "completion_tokens": None, "currency_cost": None,
        "api_latency_seconds": None, "total_attempts_including_retries": None,
        "missing_fields_reason": "Not persisted in historical cache or available query stdout logs.",
        "new_api_calls": 0,
        "caution": "Successful responses do not count retries. Candidate sampling fraction is not a measured token-saving percentage.",
    }


def preparation_cost(meta: dict[str, Any]) -> dict[str, Any]:
    records = {}
    for key, entry in meta["variants"].items():
        entries = entry if isinstance(entry, list) else [entry]
        records[key] = {
            "number_of_prepared_structures": len(entries),
            "student_fit_predict_seconds": [item.get("student_fit_predict_seconds") for item in entries],
            "policy_seconds": [item.get("policy_seconds") for item in entries],
            "scope": "Recorded offline construction only; null means not timed, not free.",
        }
    return {"variants": records, "text_teacher_construction": meta["text_teachers"],
            "teacher_fidelity": meta["teacher_score_fidelity"],
            "candidate_pool_generation_seconds": None,
            "feature_generation_seconds": None,
            "note": "Cached candidate/features reused. Full fit-plus-predict and policy construction are one-time per dataset; random teacher has 30 prepared structures."}


def read_and_verify(source: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    payload = read_json(source)
    if payload.get("status") != "complete" or payload.get("original_test_used") is not False:
        raise ValueError("Require a completed original-test-free validation audit.")
    if payload.get("api_calls") != 0:
        raise ValueError("The audit must not invoke an API.")
    protocol = payload["protocol"]
    for field, value in {"runs": RUNS, "model_seed_base": 302026,
                         "teacher_seed_base": 402026, "hyperparameter_search": False,
                         "original_test_used": False, "independent_test": False}.items():
        if protocol.get(field) != value:
            raise ValueError(f"Unexpected frozen protocol field: {field}")
    if f"seed {BOOTSTRAP_SEED}" not in protocol["effect_size"]:
        raise ValueError("The report bootstrap seed differs from the frozen protocol.")
    freeze_path = source.parent / "frozen_protocol.json"
    freeze = read_json(freeze_path)
    if sha256(freeze_path) != payload["frozen_protocol_sha256"]:
        raise ValueError("Frozen protocol hash differs from summary.")
    if freeze.get("all_weights_prepared_before_any_audit") is not True or freeze.get("original_test_used") is not False:
        raise ValueError("Invalid frozen preparation/test-access contract.")
    manifest_path = source.parent / "run_manifest.json"
    if sha256(manifest_path) != freeze["run_manifest_sha256"]:
        raise ValueError("Run manifest hash differs from frozen protocol.")
    manifest = read_json(manifest_path)
    for path, digest in manifest["protected_source_hashes"].items():
        if sha256(Path(path)) != digest:
            raise ValueError(f"Protected source changed: {path}")
    datasets = {entry["dataset"]: entry for entry in payload["datasets"]}
    if set(datasets) != {name for name, _ in DATASETS} or len(payload["datasets"]) != 2:
        raise ValueError("Require exactly the two Cora datasets.")
    records: dict[str, Any] = {}
    effects = []
    run_count = 0
    for name, display in DATASETS:
        entry = datasets[name]
        preparation_path = source.parent / name / "preparation.json"
        if sha256(preparation_path) != freeze["datasets"][name]["preparation_sha256"]:
            raise ValueError(f"Preparation hash differs: {name}")
        meta = read_json(preparation_path)
        if meta != entry["preparation"]:
            raise ValueError(f"Embedded preparation differs: {name}")
        for path, digest in meta["source_sha256"].items():
            if sha256(Path(path)) != digest:
                raise ValueError(f"Preparation source changed: {path}")
        order = meta["variant_order"]
        if order != freeze["datasets"][name]["variants"] or set(order) != set(entry["variants"]):
            raise ValueError(f"Frozen method inventory differs: {name}")
        if "full" not in order or any(key not in METHODS for key in order):
            raise ValueError(f"Unrecognized method inventory: {name}")
        if name == "cora_notext" and any(key in order for key in ("bm25_teacher", "sentence_teacher")):
            raise ValueError("Raw-text teachers cannot be introduced into Cora-N.")
        methods = {}
        for key in order:
            method = entry["variants"][key]
            rows = ordered_runs(method["runs"], f"{name}/{key}")
            for row in rows:
                if row["model_seed"] != protocol["model_seed_base"] + row["run"]:
                    raise ValueError(f"Unpaired model seed: {name}/{key}")
                if row["teacher_seed"] != protocol["teacher_seed_base"] + row["run"]:
                    raise ValueError(f"Unexpected random-teacher seed: {name}/{key}")
                if row["frozen_protocol_sha256"] != payload["frozen_protocol_sha256"]:
                    raise ValueError(f"Unfrozen result: {name}/{key}")
                if row["saved_at_unix"] < freeze["frozen_at_unix"]:
                    raise ValueError(f"Evaluation preceded preparation freeze: {name}/{key}")
                if row.get("original_test_used") is not False or any(field.startswith("test_") for field in row):
                    raise ValueError(f"Unexpected test-set result: {name}/{key}")
            for metric, saved in method["aggregate"].items():
                values = np.asarray([row[metric] for row in rows], dtype=np.float64)
                np.testing.assert_allclose([values.mean(), values.std(ddof=0)], [saved["mean"], saved["std"]],
                                           atol=1e-10, rtol=0, err_msg=f"{name}/{key}/{metric}")
            label, group = METHODS[key]
            methods[key] = {"label": label, "source_label": method["method"], "group": group,
                            "rows": rows, "accuracy": describe_metric(name, rows, "audit_accuracy"),
                            "macro_f1": describe_metric(name, rows, "audit_macro_f1"), "cost": describe_cost(rows)}
            run_count += len(rows)
        reference = unit_values(name, methods["full"]["rows"], "audit_accuracy")
        comparisons = {}
        for key in order:
            if key != "full":
                comparison = paired_effect(reference, unit_values(name, methods[key]["rows"], "audit_accuracy"),
                                           BOOTSTRAP_SEED)
                if comparison["degenerate_constant_difference"] and comparison["delta_accuracy_pp"] != 0.0:
                    raise ValueError(f"Nonzero constant paired difference requires a separate degenerate-case report, not routine t significance: {name}/{key}")
                comparisons[key] = comparison
                effects.append(comparison)
        records[name] = {"label": display,
                         "inference_unit": "split mean over 3 initializations" if name == "cora_text"
                         else "initialization on the same official split",
                         "methods": methods, "comparisons": comparisons,
                         "historical_teacher_cost": recorded_teacher_cost(entry),
                         "preparation_cost": preparation_cost(meta)}
    if run_count != payload["new_training_runs"]:
        raise ValueError("Saved total training count differs from validated run inventory.")
    for effect, adjusted in zip(effects, holm_adjust([effect["p_two_sided"] for effect in effects])):
        effect["p_holm_all"] = adjusted
        effect["holm_family_size"] = len(effects)
    audit = {"status": "verified", "source": str(source), "source_sha256": sha256(source),
             "report_script_sha256": sha256(Path(__file__)), "frozen_protocol_sha256": sha256(freeze_path),
             "runtime": payload["runtime"], "protocol": protocol, "new_training_runs": run_count,
             "holm_family_size": len(effects), "original_test_used": False,
             "independent_test": False, "api_calls": 0, "datasets": records,
             "total_recorded_run_seconds": sum(method["cost"]["total_seconds_as_recorded"]["sum"]
                                               for dataset in records.values() for method in dataset["methods"].values()),
             "caveats": ["Previously used validation masks are audit masks, not untouched independent test masks.",
                         "Descriptive SD uses 30 runs; inferential intervals use 10 split means for T and 30 initializations for N.",
                         "Overlapping T splits and a fixed N split limit population-level interpretation.",
                         "Mean and effect intervals are pointwise; Holm p-values control the declared comparison family.",
                         "Cohen dz is conditional on this pairing scheme, not a cross-dataset standardized improvement.",
                         "Teacher fidelity measures imitation of cached LLM scores, not correctness of a true hypergraph.",
                         "Historical token usage, API latency, retry count and money paid are not recorded.",
                         "New run timings exclude cached feature/candidate generation and external teacher acquisition."]}
    return payload, records, audit


def verify_timing_summary(record: dict[str, Any], count: int, label: str) -> None:
    values = finite_vector(record["values"], label)
    if len(values) != count or record["count"] != count or record["unit"] != "seconds" or np.any(values < 0):
        raise ValueError(f"Unexpected timing inventory: {label}")
    for field, actual in {"median": np.median(values), "mean": values.mean(),
                          "std_population": values.std(ddof=0), "minimum": values.min(),
                          "maximum": values.max()}.items():
        np.testing.assert_allclose(record[field], actual, rtol=0, atol=1e-12, err_msg=f"{label}/{field}")


def optional_fixed_work_benchmark(source: Path, payload: dict[str, Any]) -> dict[str, Any] | None:
    path = source.parent / "cost_benchmark.json"
    if not path.is_file():
        return None
    benchmark = read_json(path)
    for field, expected in {"status": "complete", "purpose": "performance_only_no_classification_metrics",
                            "api_calls_this_round": 0, "no_validation_or_test_labels_indexed": True,
                            "classification_metrics_computed": False}.items():
        if benchmark.get(field) != expected:
            raise ValueError(f"Unexpected fixed-work benchmark contract: {field}")
    script = ROOT / "llmHG/benchmark_cora_ablation_costs.py"
    if sha256(script) != benchmark["script_sha256"]:
        raise ValueError("Fixed-work benchmark script changed after execution.")
    audit_datasets = {entry["dataset"]: entry for entry in payload["datasets"]}
    cost_datasets = {entry["dataset"]: entry for entry in benchmark["datasets"]}
    if len(benchmark["datasets"]) != 2 or set(cost_datasets) != set(audit_datasets):
        raise ValueError("Fixed-work benchmark dataset inventory differs.")
    for name, _ in DATASETS:
        row = cost_datasets[name]
        preparation = audit_datasets[name]["preparation"]
        previous_dir = ROOT / "outputs/cora_component_ablation_verified_20261015" / name
        previous_manifest = read_json(previous_dir / "manifest.json")
        previous_structure = read_json(previous_dir / "structure_audit.json")
        if row["artifact_id"] != preparation["artifact_id"] or row["teacher_scores"] != 400:
            raise ValueError(f"Fixed-work artifact identity differs: {name}")
        if row["original_training_nodes"] != 140:
            raise ValueError(f"Fixed-work training budget differs: {name}")
        checks = {
            "artifact_sha256": sha256(Path(row["artifact_path"])),
            "teacher_cache_sha256": previous_manifest["teacher_cache_sha256"],
            "preparation_sha256": sha256(source.parent / name / "preparation.json"),
            "source_manifest_sha256": sha256(previous_dir / "manifest.json"),
            "frozen_full_weights_sha256": previous_manifest["weights_sha256"]["full"],
            "frozen_full_prediction_sha256": previous_structure["full"]["scores_sha256"],
        }
        for field, expected in checks.items():
            if row[field] != expected:
                raise ValueError(f"Fixed-work input integrity mismatch: {name}/{field}")
        cpu, gpu = row["cpu"], row["gpu"]
        for field in ("exact_core_prediction_match", "exact_frozen_full_prediction_match", "exact_frozen_full_weight_match"):
            if cpu[field] is not True:
                raise ValueError(f"Fixed-work ridge reconstruction failed: {name}/{field}")
        if cpu["ridge_predictions_sha256"] != row["frozen_full_prediction_sha256"]:
            raise ValueError(f"Fixed-work prediction hash differs: {name}")
        if cpu["frozen_full_weights_sha256"] != row["frozen_full_weights_sha256"]:
            raise ValueError(f"Fixed-work weight hash differs: {name}")
        if cpu["warmups_per_stage"] != 1 or cpu["repeats_per_stage"] != 7:
            raise ValueError(f"Unexpected CPU benchmark repeats: {name}")
        for stage in ("ridge_fit", "all_candidate_predict", "incidence_policy"):
            verify_timing_summary(cpu[stage], 7, f"{name}/cpu/{stage}")
        protocol = gpu["protocol"]
        if protocol["model_config"] != preparation["config"]:
            raise ValueError(f"Fixed-work model config differs: {name}")
        for field, expected in {"repetitions": 3, "warmup_training_steps": 5,
                                "measured_training_steps_per_repeat": 20, "warmup_inference_forwards": 5,
                                "measured_inference_forwards_per_repeat": 20}.items():
            if protocol[field] != expected:
                raise ValueError(f"Unexpected GPU benchmark budget: {name}/{field}")
        if "zero" not in protocol["shared_candidate_arrays"] or "same FixedStructureHGNN" not in protocol["implementation"]:
            raise ValueError(f"Missing identical-implementation scope: {name}")
        for method in ("full", "hgnn_binary"):
            method_record = gpu[method]
            repeats = method_record["repeats"]
            if len(repeats) != 3 or [item["seed"] for item in repeats] != [912026, 912027, 912028]:
                raise ValueError(f"Unexpected paired performance seeds: {name}/{method}")
            for stage in ("training_steps", "inference_forward"):
                verify_timing_summary(method_record[stage], 60, f"{name}/{method}/{stage}")
                all_times = []
                for repetition, item in enumerate(repeats):
                    verify_timing_summary(item[stage], 20, f"{name}/{method}/{stage}/{repetition}")
                    all_times.extend(item[stage]["values"])
                np.testing.assert_array_equal(all_times, method_record[stage]["values"])
            for stage in ("training", "inference"):
                measured = max(item[f"peak_allocated_{stage}_bytes"] for item in repeats)
                if method_record[f"maximum_peak_allocated_{stage}_bytes"] != measured or measured < 0:
                    raise ValueError(f"Invalid fixed-work peak memory: {name}/{method}/{stage}")
        for field, timing in (("training_step", "training_steps"), ("inference_forward", "inference_forward")):
            actual = gpu["full"][timing]["median"] / gpu["hgnn_binary"][timing]["median"]
            np.testing.assert_allclose(gpu["full_over_binary_median_time_ratio"][field], actual, atol=1e-12, rtol=0)
    return {"source": str(path), "source_sha256": sha256(path), "verified": True, "report": benchmark}


def tex_escape(text: str) -> str:
    replacements = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
                    "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
                    "^": r"\textasciicircum{}"}
    return "".join(replacements.get(char, char) for char in text)


def interval_text(values: list[float] | None, digits: int = 2) -> str:
    if values is None:
        return "--"
    return f"[{values[0]:.{digits}f}, {values[1]:.{digits}f}]"


def p_text(value: float) -> str:
    return "$<0.001$" if value < 0.001 else f"{value:.3f}"


def all_method_keys(records: dict[str, Any]) -> list[str]:
    keys: list[str] = []
    for group in GROUP_ORDER:
        for name, _ in DATASETS:
            for key, method in records[name]["methods"].items():
                if method["group"] == group and key not in keys:
                    keys.append(key)
    return keys


def method_metadata(records: dict[str, Any], key: str) -> dict[str, Any]:
    for name, _ in DATASETS:
        if key in records[name]["methods"]:
            return records[name]["methods"][key]
    raise KeyError(key)


def write_performance_table(records: dict[str, Any], output: Path) -> None:
    ranks = {}
    for name, _ in DATASETS:
        unique_means = sorted({method["accuracy"]["mean_percent"]
                               for method in records[name]["methods"].values()}, reverse=True)
        ranks[name] = unique_means[:2]
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{扩展消融的审计验证集准确率（\%）。报告30次运行的均值$\pm$标准差；最优结果加粗，次优结果加下划线，按未舍入均值排序。教师、外推器及赋权分别干预，其余配置保持冻结。本表不报告测试集性能。}",
             r"\label{tab:cora-extended-audit-ablation}", r"\begin{tabular}{lcc}",
             r"\toprule", r"设置 & Cora-T & Cora-N \\", r"\midrule"]
    previous_group = None
    for key in all_method_keys(records):
        meta = method_metadata(records, key)
        if meta["group"] != previous_group:
            if previous_group is not None:
                lines.append(r"\midrule")
            lines.append(r"\multicolumn{3}{l}{\textit{" + GROUP_LABELS[meta["group"]] + r"}} \\")
            previous_group = meta["group"]
        cells = [tex_escape(meta["label"])]
        for name, _ in DATASETS:
            if key not in records[name]["methods"]:
                cells.append("--")
                continue
            metric = records[name]["methods"][key]["accuracy"]
            mean = metric["mean_percent"]
            cell = f"{mean:.2f} \\pm {metric['run_population_sd_percent']:.2f}"
            if mean == ranks[name][0]:
                cell = r"\mathbf{" + cell + "}"
            elif len(ranks[name]) > 1 and mean == ranks[name][1]:
                cell = r"\underline{" + cell + "}"
            cells.append("$" + cell + "$")
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (output / "table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_effect_tables(records: dict[str, Any], family_size: int, output: Path) -> None:
    lines: list[str] = []
    mean_lines: list[str] = []
    for name, display in DATASETS:
        lines.extend([r"\begin{table*}[t]", r"\centering", r"\small",
                      r"\caption{" + display + r"的配对效应。差值为完整方法减对照，单位为百分点；正值有利于完整方法。$d_z$为配对差值均值除以差值样本标准差，其区间使用20,000次配对单位百分位自助法。$p$值对全部" + str(family_size) + r"项比较统一采用Holm校正；区间为逐项95\%区间，并未进行多重校正。}",
                      r"\begin{tabular}{lcccc}", r"\toprule",
                      r"对照 & 差值 [95\% $t$区间] & $d_z$ [95\% bootstrap区间] & $p_{\mathrm{Holm}}$ & 分析单位数 \\", r"\midrule"])
        mean_lines.extend([r"\begin{table}[t]", r"\centering", r"\small",
                           r"\caption{" + display + r"审计验证集均值及逐项95\% $t$置信区间（\%）。Cora-T使用10个划分均值，Cora-N使用同一官方划分上的30次初始化；区间并非新的独立测试保证。}",
                           r"\begin{tabular}{lcc}", r"\toprule", r"设置 & Accuracy [95\% CI] & Macro-F1 [95\% CI] \\", r"\midrule"])
        for key, method in records[name]["methods"].items():
            accuracy, f1 = method["accuracy"], method["macro_f1"]
            mean_lines.append(tex_escape(method["label"]) + " & "
                              + f"{accuracy['mean_percent']:.2f} " + interval_text(accuracy["mean_ci95_t_percent"]) + " & "
                              + f"{f1['mean_percent']:.2f} " + interval_text(f1["mean_ci95_t_percent"]) + r" \\")
            if key not in records[name]["comparisons"]:
                continue
            effect = records[name]["comparisons"][key]
            dz = "--" if effect["cohen_dz"] is None else f"{effect['cohen_dz']:.3f}"
            lines.append(tex_escape(method["label"]) + " & "
                         + f"{effect['delta_accuracy_pp']:+.3f} " + interval_text(effect["delta_ci95_t_pp"], 3) + " & "
                         + dz + " " + interval_text(effect["cohen_dz_ci95_bootstrap"], 3) + " & "
                         + p_text(effect["p_holm_all"]) + " & " + str(effect["n_units"]) + r" \\")
        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
        mean_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    (output / "effect_size_table.tex").write_text("\n".join(lines), encoding="utf-8")
    (output / "mean_ci_table.tex").write_text("\n".join(mean_lines), encoding="utf-8")


def write_cost_table(records: dict[str, Any], output: Path) -> None:
    lines = [r"\begin{table*}[t]", r"\centering", r"\small",
             r"\caption{审计验证集运行的观测计算成本。训练及逐轮验证时间不包含离线教师调用；每轮耗时为各次运行耗时除以实际早停轮数后取均值，不能替代固定轮数的公平速度基准。显存为记录的分配峰值，不等于显卡总占用。}",
             r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"数据集 & 方法 & 训练及验证(s) & 实测总时间(s) & 每轮(ms) & 前向(ms) & 峰值显存(MiB) \\", r"\midrule"]
    for name, display in DATASETS:
        for method in records[name]["methods"].values():
            cost = method["cost"]
            lines.append(" & ".join([
                display, tex_escape(method["label"]),
                f"{cost['training_and_checkpoint_validation_seconds']['mean']:.3f}",
                f"{cost['total_seconds_as_recorded']['mean']:.3f}",
                f"{1000 * cost['training_and_checkpoint_validation_seconds_per_epoch']['mean']:.2f}",
                f"{1000 * cost['single_forward_inference_seconds']['mean']:.2f}",
                f"{cost['gpu_peak_allocated_mib']['mean']:.1f}" if cost['gpu_peak_allocated_mib'] is not None else "--",
            ]) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.extend([r"\end{tabular}", r"\end{table*}"])
    (output / "cost_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_fidelity_table(records: dict[str, Any], output: Path) -> None:
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{按超边分组的五折折外评分拟合。以400条缓存的大模型评分为教师目标；RMSE、MAE越低越好，Spearman相关系数越高越好。该表衡量教师模仿能力，不衡量真实关联判断的正确率。}",
             r"\begin{tabular}{llrrr}", r"\toprule",
             r"数据集 & 外推器 & RMSE & MAE & Spearman \\", r"\midrule"]
    for name, display in DATASETS:
        fidelity = records[name]["preparation_cost"]["teacher_fidelity"]
        if fidelity["folds"] != 5 or fidelity["groups"] < 5:
            raise ValueError("Unexpected teacher fidelity grouping.")
        for key, label in (("ridge", "Ridge"), ("knn", "kNN"), ("extratrees", "ExtraTrees")):
            row = fidelity["students"][key]
            correlation = "--" if row["spearman"] is None else f"{row['spearman']:.3f}"
            lines.append(f"{display} & {label} & {row['rmse']:.4f} & {row['mae']:.4f} & {correlation}" + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.extend([r"\end{tabular}", r"\end{table}"])
    (output / "teacher_fidelity_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_cost_note(records: dict[str, Any], output: Path) -> None:
    parts = [r"\paragraph{计算成本.}",
             "各数据集均复用400条缓存教师评分；本轮新增API调用为0。"
             "成功响应数不包含未记录的重试，历史输入输出Token、API延迟及实际金额未持久化，故不估填这些指标。"]
    for name, display in DATASETS:
        dataset = records[name]
        full = dataset["methods"]["full"]["cost"]
        teacher = dataset["historical_teacher_cost"]
        prepare = dataset["preparation_cost"]["variants"]["full"]
        fit = prepare["student_fit_predict_seconds"][0]
        policy = prepare["policy_seconds"][0]
        memory = full["gpu_peak_allocated_mib"]
        response_sizes = teacher["scores_per_successful_response"]
        response_description = (f"每个响应提供{response_sizes[0]}条评分。" if len(response_sizes) == 1
                                else "各响应评分数为" + "、".join(str(value) for value in response_sizes) + "条。")
        parts.append(display + f"历史缓存含{teacher['unique_successful_responses']}个成功响应，" + response_description
                     + "共有" + str(teacher["candidate_count"]) + "条候选关联，直接查询比例为"
                     + f"{100 * teacher['queried_candidate_fraction']:.2f}" + r"\%。"
                     + f"完整方法一次离线拟合与全量预测耗时{fit:.4f}秒、结构赋权耗时{policy:.4f}秒；"
                     + f"每次训练及逐轮验证平均耗时{full['training_and_checkpoint_validation_seconds']['mean']:.3f}秒，"
                     + f"已记录总耗时{full['total_seconds_as_recorded']['mean']:.3f}秒，"
                     + f"同步前向传播耗时{1000 * full['single_forward_inference_seconds']['mean']:.2f}毫秒"
                     + (f"，分配显存峰值均值为{memory['mean']:.1f}MiB。" if memory else "。"))
    parts.append("离线拟合、候选特征生成和API调用不计入逐次训练总时间；缓存特征与候选池的原始生成成本未测量。"
                 "每轮耗时按实际早停轮数归一化，仍受检查点选择、计时顺序及运行负载影响，因此这些数据仅报告本次观测成本，"
                 "不构成固定轮数的速度优越性证明。")
    (output / "cost_note.tex").write_text("\n".join(parts) + "\n", encoding="utf-8")


def write_fixed_work_cost(benchmark: dict[str, Any], output: Path) -> None:
    rows = {row["dataset"]: row for row in benchmark["report"]["datasets"]}
    lines = [r"\begin{table*}[t]", r"\centering", r"\small",
             r"\caption{独立的固定工作量成本基准。CPU各阶段预热1次后重复7次，报告中位毫秒数。GPU每次先预热5步，再测量20步，使用3组配对初始化，共60次训练步/前向；报告时延中位数和三次重复中的最大已分配显存峰值。两种结构使用同一FixedStructureHGNN及未裁剪的完整候选数组，零权重关联也保留，因此不是不同稀疏实现间的速度比较。}",
             r"\begin{tabular}{llrrrrrrr}", r"\toprule",
             r"数据集 & 设置 & Ridge拟合(ms) & 全量预测(ms) & 赋权(ms) & 训练步(ms) & 前向(ms) & 训练峰值(MiB) & 推理峰值(MiB) \\", r"\midrule"]
    for name, display in DATASETS:
        cpu, gpu = rows[name]["cpu"], rows[name]["gpu"]
        for method, label in (("hgnn_binary", "HGNN binary"), ("full", "Full")):
            record = gpu[method]
            cpu_cells = [f"{1000 * cpu[stage]['median']:.3f}" for stage in
                         ("ridge_fit", "all_candidate_predict", "incidence_policy")] if method == "full" else ["--"] * 3
            cells = [display, label] + cpu_cells + [f"{1000 * record['training_steps']['median']:.3f}",
                    f"{1000 * record['inference_forward']['median']:.3f}",
                    f"{record['maximum_peak_allocated_training_bytes'] / 1024**2:.2f}",
                    f"{record['maximum_peak_allocated_inference_bytes'] / 1024**2:.2f}"]
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.extend([r"\end{tabular}", r"\end{table*}"])
    (output / "fixed_work_cost_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    note = [r"\paragraph{固定工作量基准.}",
            "为区别结构准备开销与训练早停波动，我们另行开展不计算分类指标的配对性能测量。CPU上分别测量400条评分的"
            "岭回归拟合、全候选预测及冻结策略赋权；拆分后的评分和最终权重均与原完整方法逐位一致。GPU上比较原始二值结构"
            "与完整方法，使用相同模型实现、参数及完整候选数组；每次训练步包括前向、原140个训练节点上的损失、反向与Adam更新，"
            "而推理仅包含无标签的全图前向。该测量与112/28节点划分的准确率审计互相独立，不能把性能基准的训练设置用于"
            "替换审计准确率。所有GPU测量前后显式同步。"]
    for name, display in DATASETS:
        cpu, gpu = rows[name]["cpu"], rows[name]["gpu"]
        ratios = gpu["full_over_binary_median_time_ratio"]
        note.append(display + "的一次拟合、全量预测及赋权中位时间依次为"
                    + "、".join(f"{1000 * cpu[stage]['median']:.3f}" for stage in
                               ("ridge_fit", "all_candidate_predict", "incidence_policy"))
                    + f"毫秒；完整方法相对于原始二值结构的训练步和前向时间比分别为{ratios['training_step']:.3f}和"
                    + f"{ratios['inference_forward']:.3f}。")
    note.append("本基准不包含模型初始化、CPU到GPU传输、检查点选择、特征/候选池生成及API评分，因此不声称端到端训练时间"
                "或大模型总成本优势。报告的显存为PyTorch分配峰值，不是保留显存或物理显卡占用；推理测量前删除优化器状态和梯度。")
    (output / "fixed_work_cost_note.tex").write_text("\n\n".join(note) + "\n", encoding="utf-8")


def write_section(records: dict[str, Any], family_size: int, output: Path,
                  benchmark: dict[str, Any] | None = None) -> None:
    lines = [r"\subsection{扩展消融与验证集审计}",
             "我们从外推器、教师来源及关联赋权三个层面检验结构增强的机制。外推器对照包括直接使用教师评分、"
             "距离加权kNN和ExtraTrees；教师对照包括独立随机评分、特征余弦评分，并在Cora-T上补充BM25。"
             "赋权对照分别使用二值权重、逐超边总量匹配的随机权重和均值权重。二值权重保留关联位置但改变总权重，"
             "而后两者同时固定位置及逐超边总量，从而更有针对性地检验边内权重分配。",
             "所有变体均重新训练：从原始140个训练节点中按类别固定划分112个拟合节点和28个检查点选择节点，"
             "在检查点确定后仅对原500个验证节点进行一次审计评估；本轮未读取原测试集指标。完整方法与对照使用相同"
             "的冻结骨干配置、候选池及配对随机种子，不与历史140节点训练协议的测试结果混合。",
             "表\\ref{tab:cora-extended-audit-ablation}报告30次运行的审计验证准确率。"]
    fidelities = {name: records[name]["preparation_cost"]["teacher_fidelity"]["students"] for name, _ in DATASETS}
    ridge_best = all(values["ridge"]["rmse"] <= min(item["rmse"] for item in values.values())
                     and values["ridge"]["spearman"] >= max(item["spearman"] for item in values.values())
                     for values in fidelities.values())
    if ridge_best:
        paragraph = ("首先，轻量外推器能够在有限监督下保留教师评分的主要变化趋势。按超边分组的五折折外验证中，"
                     "岭回归在两数据集上的RMSE均为三种外推器中最低（"
                     + "、".join(f"{fidelities[name]['ridge']['rmse']:.4f}" for name, _ in DATASETS)
                     + "），Spearman相关系数最高（"
                     + "、".join(f"{fidelities[name]['ridge']['spearman']:.3f}" for name, _ in DATASETS) + "）。")
        if benchmark is not None:
            cost_rows = {row["dataset"]: row for row in benchmark["report"]["datasets"]}
            sums = [1000 * (cost_rows[name]["cpu"]["ridge_fit"]["median"]
                            + cost_rows[name]["cpu"]["all_candidate_predict"]["median"]) for name, _ in DATASETS]
            paragraph += ("预热后CPU拟合与全量预测两个阶段的中位耗时之和分别约为"
                          + "、".join(f"{value:.2f}" for value in sums)
                          + "毫秒，说明评分外推本身开销较小；该数字不包含后续结构赋权和教师获取。")
        paragraph += "这些结果支持以低开销近似教师评分的设计选择，但仅衡量教师模仿，并不证明真实关联判别或下游分类更准确。"
        if all(records[name]["comparisons"]["knn_llm"]["delta_accuracy_pp"] < 0
               and records[name]["comparisons"]["knn_llm"]["p_holm_all"] >= 0.05 for name, _ in DATASETS):
            paragraph += "事实上，kNN在两个数据集上的分类均值均略高于岭回归，但校正后差异不显著，故不能将岭回归描述为分类最优外推器。"
        lines.append(paragraph)
    significant = [(name, key) for name, _ in DATASETS for key, effect in records[name]["comparisons"].items()
                   if effect["p_holm_all"] < 0.05]
    binary = records["cora_notext"]["comparisons"]["hard_weight"]
    if significant == [("cora_notext", "hard_weight")]:
        exponent = int(math.floor(math.log10(binary["p_holm_all"])))
        coefficient = binary["p_holm_all"] / 10**exponent
        full_mass = records["cora_notext"]["methods"]["full"]["rows"][0]["structure"]["addition_weight_sum"]
        binary_mass = records["cora_notext"]["methods"]["hard_weight"]["rows"][0]["structure"]["addition_weight_sum"]
        mass_ratio = binary_mass / full_mass
        lines.append("其次，赋权对照将整体增强强度与边内权重分配区分开来。全部"
                     + str(family_size) + "项比较中，Holm校正后的显著差异仅出现于Cora-N的二值权重对照："
                     + f"完整方法高出{binary['delta_accuracy_pp']:.3f}个百分点（95" + r"\%置信区间"
                     + interval_text(binary["delta_ci95_t_pp"], 3) + f"，$d_z={binary['cohen_dz']:.3f}$，"
                     + f"$p_{{\\mathrm{{Holm}}}}={coefficient:.1f}\\times10^{{{exponent}}}$）。"
                     + "二值化将所选新增关联权重全部置为1，Cora-N的新增关联总权重由"
                     + f"{full_mass:.3f}增至{binary_mass:.0f}，约为原来的{mass_ratio:.1f}倍；"
                     + "该倍数描述关联权重总量，并非归一化传播强度的线性倍数。在固定逐超边总量后，"
                     + "随机与均值权重对照均未出现显著差异。因此，当前证据更支持控制结构增强的总体强度，"
                     + "而非将该收益归因于精细的边内权重分配。")
    lines.append("整体表现则揭示了这一机制的适用边界。")
    for name, display in DATASETS:
        full = records[name]["methods"]["full"]["accuracy"]
        effect = records[name]["comparisons"]["hgnn"]
        lines.append(f"{display}上完整方法为{full['mean_percent']:.2f}" + r"\%，相对HGNN的配对差值为"
                     + f"{effect['delta_accuracy_pp']:+.3f}个百分点（95" + r"\%置信区间"
                     + interval_text(effect["delta_ci95_t_pp"], 3) + "，Holm校正后"
                     + ("$p<0.001$" if effect["p_holm_all"] < 0.001 else f"$p={effect['p_holm_all']:.3f}$") + "）。")
    teacher_comparisons = [effect for name, _ in DATASETS for key, effect in records[name]["comparisons"].items()
                           if records[name]["methods"][key]["group"] == "teacher"]
    if all(effect["p_holm_all"] >= 0.05 for effect in teacher_comparisons):
        lines.append("完整方法相对于各非大模型教师的优势均未达到校正后的显著水平；"
                     "尤其Cora-N的完整方法均值低于HGNN，尽管校正后差异不显著，仍不支持普遍提升的结论。"
                     "因而，本轮实验明确了轻量教师外推与增强强度控制的作用边界，尚不能确认大模型教师的独立优势。")
    lines.append("各对照的配对差值、置信区间及标准化效应量共同报告，避免将微小均值差异直接解释为组件必要性。"
                 "Cora-T以10个划分内三次初始化的均值为分析单位，Cora-N以同一划分上的30次初始化为单位；全部"
                 + str(family_size) + "项比较统一采用Holm校正。教师评分的折外拟合另按超边分组进行五折验证，"
                 "其误差反映对大模型评分的模仿，而非真实结构判别准确率。")
    lines.append("本实验属于冻结配置下的条件性验证审计：原验证集曾参与历史配置选择，不能视为全新独立测试集；"
                 "仅28个节点用于检查点选择也会增加估计波动。教师替换同时改变评分尺度及结构筛选结果，"
                 "因此性能差异不可直接等同于语义能力差异。Cora-N不引入原始文本教师；本轮亦未将来源未经核验的"
                 "已有向量冒充独立句向量教师。")
    (output / "section_zh.tex").write_text("\n\n".join(lines) + "\n", encoding="utf-8")


def draw_forest(records: dict[str, Any], output: Path) -> None:
    intervals = [effect["delta_ci95_t_pp"] for dataset in records.values()
                 for effect in dataset["comparisons"].values()]
    left = min(min(interval[0] for interval in intervals), 0.0)
    right = max(max(interval[1] for interval in intervals), 0.0)
    width = max(right - left, 0.1)
    limits = (left - 0.1 * width, right + 0.1 * width)
    height = max(len(records[name]["comparisons"]) for name, _ in DATASETS) * 0.43 + 1.7
    figure, axes = plt.subplots(1, 2, figsize=(14.0, height), sharex=True,
                                gridspec_kw={"wspace": 0.65})
    for axis, (name, display) in zip(axes, DATASETS):
        keys = list(records[name]["comparisons"])
        labels = []
        for y, key in enumerate(keys):
            method = records[name]["methods"][key]
            effect = records[name]["comparisons"][key]
            mean = effect["delta_accuracy_pp"]
            lower, upper = effect["delta_ci95_t_pp"]
            color = GROUP_COLORS[method["group"]]
            axis.errorbar(mean, y, xerr=np.asarray([[mean - lower], [upper - mean]]),
                          fmt="o", color=color, ecolor=color, elinewidth=1.6, capsize=3,
                          markersize=6, markerfacecolor=color if effect["p_holm_all"] < 0.05 else "white",
                          markeredgewidth=1.5)
            labels.append(method["label"])
        axis.axvline(0, color="#75808a", linewidth=1, linestyle="--", zorder=0)
        axis.set_yticks(np.arange(len(keys)), labels, fontsize=10)
        axis.set_ylim(len(keys) - 0.4, -0.6)
        axis.set_xlim(*limits)
        axis.set_title(f"{display}: audit validation", fontsize=13, fontweight="bold", pad=15)
        axis.set_xlabel("Full minus control (percentage points)", fontsize=10, labelpad=10)
        axis.grid(axis="x", alpha=0.15)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
    figure.subplots_adjust(left=0.18, right=0.985, top=0.9, bottom=0.23)
    figure.text(0.5, 0.025, "Pointwise 95% t intervals; filled markers: Holm-adjusted p < 0.05.\n"
                "Cora-T: 10 split means; Cora-N: 30 initializations on one split.",
                ha="center", va="bottom", fontsize=9, color="#4f5962")
    for extension in ("png", "pdf", "svg"):
        figure.savefig(output / f"paired_effects.{extension}", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def self_test() -> None:
    np.testing.assert_allclose(holm_adjust([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert t_interval(np.ones(10)) == [1.0, 1.0]
    identical = paired_effect(np.full(10, 0.8), np.full(10, 0.8), BOOTSTRAP_SEED)
    assert identical["cohen_dz"] is None and identical["p_two_sided"] == 1.0
    assert identical["delta_ci95_bootstrap_pp"] == [0.0, 0.0]
    left = np.linspace(0.7, 0.85, 30)
    right = left - np.linspace(-0.005, 0.015, 30)
    first = paired_effect(left, right, BOOTSTRAP_SEED)
    second = paired_effect(left, right, BOOTSTRAP_SEED)
    assert first == second
    np.testing.assert_allclose(first["cohen_dz"], (left - right).mean() / (left - right).std(ddof=1))
    rows = [{"run": run, "data_split": run % 10, "audit_accuracy": run / 100}
            for run in range(RUNS)]
    np.testing.assert_allclose(unit_values("cora_text", rows, "audit_accuracy"), np.arange(10) / 100 + 0.1)
    print("Statistical self-tests passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        source = args.source.resolve()
        output = args.output.resolve()
        payload, records, audit = read_and_verify(source)
        benchmark = optional_fixed_work_benchmark(source, payload)
        audit["fixed_work_cost_benchmark"] = benchmark
        output.mkdir(parents=True, exist_ok=True)
        write_performance_table(records, output)
        write_effect_tables(records, audit["holm_family_size"], output)
        write_cost_table(records, output)
        write_fidelity_table(records, output)
        write_cost_note(records, output)
        write_section(records, audit["holm_family_size"], output, benchmark)
        if benchmark is not None:
            write_fixed_work_cost(benchmark, output)
        draw_forest(records, output)
        (output / "audit_stats.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                                encoding="utf-8")
        print(json.dumps({"status": "complete", "output": str(output), "new_training_runs": audit["new_training_runs"],
                          "holm_family_size": audit["holm_family_size"], "original_test_used": False,
                          "source_sha256": audit["source_sha256"]}, ensure_ascii=False, indent=2))
