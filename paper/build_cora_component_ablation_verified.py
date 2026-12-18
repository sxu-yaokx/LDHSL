"""Render verified, fixed-Full Cora component interventions without training.

The five-row main table is deliberately separate from the older supplementary
controls and from the independent-cosine structural-search experiment. All
reported statistics are recomputed from paired runs. Cora-T inference uses ten
split-level averages; Cora-N uses thirty initializations of its official split.
No Markdown files, model files, or cached LLM targets are read or written here.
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
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/cora_component_ablation_verified_20261015/comparison_summary.json"
OUTPUT = ROOT / "paper/ablation_cora_components_verified_20261015"
DATASETS = (("cora_text", "Cora-T"), ("cora_notext", "Cora-N"))
PRIMARY = ("hgnn", "no_llm_cosine_ridge", "direct_llm", "uniform_mass_matched")
MAIN_ROWS = PRIMARY + ("full",)
SUPPLEMENTARY = ("random_within_edge", "shuffled_llm", "uniform_weight", "similarity_matched")
FIGURE_ROWS = ("no_llm_cosine_ridge", "direct_llm", "uniform_mass_matched", "hgnn")
LABELS = {
    "full": "Full",
    "hgnn": "HGNN",
    "no_llm_cosine_ridge": "w/o LLM (cosine teacher)",
    "direct_llm": "w/o Distillation",
    "uniform_mass_matched": "w/o Relative Weight",
    "random_within_edge": "Random",
    "shuffled_llm": "Shuffled",
    "uniform_weight": "Uniform (original)",
    "similarity_matched": "Similarity-matched",
}
RUNS = 30


def require_close(value: Any, saved: Any, label: str, tolerance: float = 1e-9) -> None:
    actual = np.asarray(value, dtype=np.float64)
    expected = np.asarray(saved, dtype=np.float64)
    if not np.all(np.isfinite(actual)) or not np.all(np.isfinite(expected)):
        raise ValueError(f"Non-finite statistic: {label}")
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=0, err_msg=label)


def sample_statistics(differences: np.ndarray) -> dict[str, Any]:
    differences = np.asarray(differences, dtype=np.float64)
    if differences.ndim != 1 or len(differences) < 2 or not np.all(np.isfinite(differences)):
        raise ValueError("Expected a finite vector of at least two paired differences.")
    mean = float(differences.mean())
    if np.all(differences == differences[0]):
        interval = [mean, mean]
        p_value = 1.0 if mean == 0.0 else 0.0
    else:
        interval = [float(value) for value in stats.t.interval(
            0.95, len(differences) - 1, loc=mean, scale=float(stats.sem(differences))
        )]
        p_value = float(stats.ttest_1samp(differences, 0.0).pvalue)
    return {
        "n_units": len(differences),
        "mean_difference_pp": mean,
        "population_sd_pp": float(differences.std(ddof=0)),
        "ci95_pp": interval,
        "p_two_sided": p_value,
        "unit_differences_pp": [float(value) for value in differences],
    }


def run_statistics(reference: np.ndarray, other: np.ndarray) -> dict[str, Any]:
    difference = (reference - other) * 100.0
    result = sample_statistics(difference)
    return {
        "direction": "full_minus_variant_percentage_points",
        "mean": result["mean_difference_pp"],
        "std": result["population_sd_pp"],
        "confidence_interval_95": result["ci95_pp"],
        "paired_t_test_p_value_two_sided": result["p_two_sided"],
        "wins": int((difference > 0).sum()),
        "ties": int((difference == 0).sum()),
        "losses": int((difference < 0).sum()),
    }


def validate_run_statistics(actual: dict[str, Any], saved: dict[str, Any], label: str) -> None:
    if actual["direction"] != saved["direction"]:
        raise ValueError(f"Paired difference direction mismatch: {label}")
    for field in actual:
        if field != "direction":
            require_close(actual[field], saved[field], f"{label}/{field}")


def holm(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values, kind="stable")
    corrected = np.empty(len(p_values), dtype=np.float64)
    previous = 0.0
    for rank, index in enumerate(order):
        previous = max(previous, min(1.0, (len(order) - rank) * p_values[index]))
        corrected[index] = previous
    return [float(value) for value in corrected]


def ordered_rows(variant: dict[str, Any], label: str) -> list[dict[str, Any]]:
    rows = sorted(variant["splits"], key=lambda row: row["run"])
    if [row["run"] for row in rows] != list(range(RUNS)):
        raise ValueError(f"Expected exactly one result for each of 30 runs: {label}")
    for row in rows:
        if row["data_split"] != row["run"] % 10 or row["model_seed"] != 2026 + row["run"]:
            raise ValueError(f"Unexpected paired split/seed: {label}/run {row['run']}")
        if not math.isfinite(float(row["test_accuracy"])) or not 0 <= row["test_accuracy"] <= 1:
            raise ValueError(f"Invalid Accuracy: {label}/run {row['run']}")
    return rows


def independent_reference(reference: dict[str, Any]) -> dict[str, Any]:
    """Verify, but do not merge, the earlier independent structural-search study."""
    source = reference["source"]
    summary = reference["summary"]
    if not isinstance(source, str) or summary.get("status") != "complete" or summary.get("api_called") is not False:
        raise ValueError("Invalid independent-similarity reference.")
    rows = {row["dataset"]: row for row in summary["datasets"]}
    if set(rows) != {name for name, _ in DATASETS}:
        raise ValueError("Independent reference must contain both Cora datasets.")
    results = {}
    for name, label in DATASETS:
        dataset = rows[name]
        method_values = {}
        for method in ("ridge", "cosine"):
            variant = dataset["methods"][method]
            runs = ordered_rows(variant, f"independent/{name}/{method}")
            values = np.asarray([run["test_accuracy"] for run in runs], dtype=np.float64)
            require_close(values.mean(), variant["aggregate"]["test_accuracy"]["mean"],
                          f"independent/{name}/{method}/mean")
            require_close(values.std(ddof=0), variant["aggregate"]["test_accuracy"]["std"],
                          f"independent/{name}/{method}/std")
            method_values[method] = values
        paired = run_statistics(method_values["ridge"], method_values["cosine"])
        validate_run_statistics(paired, dataset["paired_full_minus_cosine"], f"independent/{name}")
        results[name] = {
            "label": label,
            "accuracy_mean_percent": {method: float(values.mean() * 100)
                                      for method, values in method_values.items()},
            "paired_run_level": paired,
        }
    adjusted = holm([results[name]["paired_run_level"]["paired_t_test_p_value_two_sided"]
                     for name, _ in DATASETS])
    for (name, _), value in zip(DATASETS, adjusted):
        require_close(value, rows[name]["paired_full_minus_cosine"]["p_value_holm_two_datasets"],
                      f"independent/{name}/Holm2")
        results[name]["p_holm_family2"] = value
    return {
        "source": source,
        "embedded_summary_sha256": hashlib.sha256(
            json.dumps(summary, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
        ).hexdigest(),
        "protocol": summary["protocol"],
        "note": "Different structural-search protocol; not mixed into the component table. "
                "Its existing Holm2 p-values use 30 run-level pairs, not the new split-level family8 test.",
        "datasets": results,
    }


def verify_structure_audit(dataset: dict[str, Any], records: dict[str, Any]) -> dict[str, Any]:
    """Check per-edge arrays; keep runner assertions distinct from rechecked data."""
    name = dataset["dataset"]
    audit = dataset["structure_audit"]
    vectors = {}
    for key in ("full", "no_llm_cosine_ridge", "uniform_mass_matched"):
        entry = audit[key]
        counts = np.asarray(entry["per_edge_added_count"], dtype=np.float64)
        mass = np.asarray(entry["per_edge_added_mass"], dtype=np.float64)
        if counts.ndim != 1 or not len(counts) or mass.shape != counts.shape:
            raise ValueError(f"Invalid per-edge structural vectors: {name}/{key}")
        if not np.all(np.isfinite(counts)) or not np.all(np.isfinite(mass)):
            raise ValueError(f"Non-finite per-edge structure: {name}/{key}")
        if np.any(counts < 0) or np.any(counts != np.floor(counts)) or np.any(mass < 0):
            raise ValueError(f"Invalid count or mass: {name}/{key}")
        if np.any((counts == 0) & (mass != 0)):
            raise ValueError(f"Mass on an edge without additions: {name}/{key}")
        digest = entry["weights_sha256"]
        if not isinstance(digest, str) or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError(f"Invalid weights hash: {name}/{key}")
        for run in records[key]["structure_per_run"]:
            require_close(counts.sum(), run["selected_additions"], f"{name}/{key}/added-count")
            np.testing.assert_allclose(mass.sum(), run["addition_weight_sum"], atol=1e-3, rtol=1e-6,
                                       err_msg=f"{name}/{key}/added-mass")
        vectors[key] = (counts, mass)
    invariants = audit["uniform_mass_invariants"]
    for field in ("same_selected_set", "same_original_weights", "same_per_edge_added_count"):
        if invariants.get(field) is not True:
            raise ValueError(f"Runner reported a failed within-edge invariant: {name}/{field}")
    if invariants["mass_tolerance"] != {"relative": 1e-6, "absolute": 1e-7}:
        raise ValueError(f"Unexpected within-edge numerical tolerance: {name}")
    full_counts, full_mass = vectors["full"]
    uniform_counts, uniform_mass = vectors["uniform_mass_matched"]
    if not np.array_equal(full_counts, uniform_counts):
        raise ValueError(f"Per-edge added counts changed: {name}")
    np.testing.assert_allclose(uniform_mass, full_mass, atol=1e-7, rtol=1e-6,
                               err_msg=f"{name}/per-edge-added-mass")
    max_error = float(np.max(np.abs(uniform_mass - full_mass)))
    require_close(max_error, invariants["per_edge_mass_max_abs_error"],
                  f"{name}/maximum-per-edge-mass-error", tolerance=1e-12)
    if not isinstance(invariants["changed_incidence_weights"], int) or invariants["changed_incidence_weights"] < 0:
        raise ValueError(f"Invalid changed-weight count: {name}")
    for field in ("weight_change_l1", "weight_change_max"):
        if not math.isfinite(float(invariants[field])) or invariants[field] < 0:
            raise ValueError(f"Invalid weight-change diagnostic: {name}/{field}")
    return {
        "per_edge_arrays_recomputed_from_source_audit": True,
        "number_of_hyperedges": len(full_counts),
        "same_per_edge_added_count": True,
        "per_edge_mass_close_with_float32_tolerance": True,
        "per_edge_mass_max_abs_error_recomputed": max_error,
        "incidence_positions_and_original_weight_identity": "Verified by the runner; retained as source assertions.",
        "source_audit": audit,
    }


def read_and_verify(path: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    for field, expected in (("status", "complete"), ("num_runs", 30),
                            ("api_called", False), ("method_changed", False)):
        if payload.get(field) != expected:
            raise ValueError(f"Unexpected summary status: {field}")
    if not isinstance(payload.get("protocol"), dict) or not payload["protocol"]:
        raise ValueError("The summary must contain its fixed-Full intervention protocol.")
    for field in ("api_called", "hyperparameter_search", "full_changed", "hgnn_changed"):
        if payload["protocol"].get(field) is not False:
            raise ValueError(f"Fixed component protocol violated: {field}")
    no_llm_rule = payload["protocol"]["new_controls"]["no_llm_cosine_ridge"]
    if no_llm_rule.get("reads_llm_targets") is not False or no_llm_rule.get("uses_full_weights") is not False:
        raise ValueError("The cosine-teacher branch must not use LLM targets or Full weights.")
    frozen_hash = payload.get("frozen_protocol_sha256")
    if not isinstance(frozen_hash, str) or len(frozen_hash) != 64:
        raise ValueError("Missing frozen protocol hash.")
    datasets = {dataset["dataset"]: dataset for dataset in payload["datasets"]}
    if len(datasets) != 2 or len(payload["datasets"]) != 2 or set(datasets) != {name for name, _ in DATASETS}:
        raise ValueError("Expected exactly Cora-T and Cora-N.")
    results = {}
    family = []
    for name, label in DATASETS:
        dataset = datasets[name]
        keys = set(dataset["variants"])
        required = set(MAIN_ROWS) | {"random_within_edge", "shuffled_llm", "uniform_weight"}
        if not required.issubset(keys) or not keys.issubset(set(LABELS)):
            raise ValueError(f"Missing or unrecognized variants: {name}/{sorted(keys)}")
        variants = {}
        values_by_variant = {}
        for key, variant in dataset["variants"].items():
            context = f"{name}/{key}"
            if variant["complete_method_config"] != dataset["complete_method_config"]:
                raise ValueError(f"Frozen Full configuration mismatch: {context}")
            if variant.get("artifact_id") != dataset["artifact_id"]:
                raise ValueError(f"Dataset artifact mismatch: {context}")
            runs = ordered_rows(variant, context)
            if key in ("no_llm_cosine_ridge", "uniform_mass_matched"):
                for row in runs:
                    if row.get("frozen_protocol_sha256") != frozen_hash:
                        raise ValueError(f"New run frozen-protocol mismatch: {context}/{row['run']}")
            values = np.asarray([row["test_accuracy"] for row in runs], dtype=np.float64)
            aggregate = variant["aggregate"]["test_accuracy"]
            require_close(values.mean(), aggregate["mean"], f"{context}/mean", tolerance=1e-10)
            require_close(values.std(ddof=0), aggregate["std"], f"{context}/std", tolerance=1e-10)
            structure = sorted(variant["structure_per_run"], key=lambda row: row["run"])
            if [row["run"] for row in structure] != list(range(RUNS)):
                raise ValueError(f"Incomplete structural provenance: {context}")
            variants[key] = {
                "label": LABELS[key],
                "accuracy_mean_percent": float(values.mean() * 100),
                "accuracy_population_sd_percent": float(values.std(ddof=0) * 100),
                "runs": runs,
                "structure_per_run": structure,
                "source_structure_audit": variant.get("structure_audit"),
            }
            values_by_variant[key] = values
        full = values_by_variant["full"]
        for key, values in values_by_variant.items():
            paired = run_statistics(full, values)
            validate_run_statistics(paired, dataset["variants"][key]["paired_accuracy_vs_full"],
                                    f"{name}/{key}/run-level")
            variants[key]["paired_run_level"] = paired
        for full_structure, uniform in zip(variants["full"]["structure_per_run"],
                                           variants["uniform_mass_matched"]["structure_per_run"]):
            for field in ("selected_additions", "active_original"):
                if full_structure[field] != uniform[field]:
                    raise ValueError(f"Uniform-matched structural-count mismatch: {name}/{field}")
            np.testing.assert_allclose(full_structure["addition_weight_sum"], uniform["addition_weight_sum"],
                                       rtol=1e-6, atol=1e-3,
                                       err_msg=f"Uniform-matched total-added-mass mismatch: {name}")
        primary = {}
        for key in PRIMARY:
            delta = (full - values_by_variant[key]) * 100.0
            if name == "cora_text":
                unit = "split_mean_over_3_initializations"
                unit_values = np.asarray([delta[split::10].mean() for split in range(10)])
                n_units = 10
            else:
                unit = "initialization_on_fixed_split"
                unit_values, n_units = delta, 30
            computed = sample_statistics(unit_values)
            computed["unit"] = unit
            computed["run_level"] = variants[key]["paired_run_level"]
            saved = dataset["primary_statistics"][key]
            if saved["unit"] != unit or saved["n_units"] != n_units:
                raise ValueError(f"Inference unit mismatch: {name}/{key}")
            for field in ("mean_difference_pp", "ci95_pp", "p_two_sided", "unit_differences_pp"):
                require_close(computed[field], saved[field], f"{name}/{key}/{field}")
            validate_run_statistics(computed["run_level"], saved["run_level"],
                                    f"{name}/{key}/primary-run-level")
            primary[key] = computed
            family.append((name, key, computed["p_two_sided"]))
        results[name] = {
            "label": label,
            "artifact_id": dataset["artifact_id"],
            "complete_method_config": dataset["complete_method_config"],
            "variants": variants,
            "primary_statistics": primary,
            "source_structure_audit": dataset.get("structure_audit"),
            "verified_structure_audit": verify_structure_audit(dataset, variants),
        }
    corrected = holm([item[2] for item in family])
    for (name, key, _), p_value in zip(family, corrected):
        require_close(p_value, datasets[name]["primary_statistics"][key]["p_holm_family8"],
                      f"{name}/{key}/Holm8")
        results[name]["primary_statistics"][key]["p_holm_family8"] = p_value
    reference = independent_reference(payload["independent_similarity_reference"])
    return payload, results, reference


def tex_label(key: str) -> str:
    if key == "no_llm_cosine_ridge":
        return r"\shortstack[l]{w/o LLM\\(cosine teacher)}"
    return LABELS[key]


def formatted_cell(record: dict[str, Any], key: str, row_keys: tuple[str, ...]) -> str:
    available = [item for item in row_keys if item in record["variants"]]
    if key not in available:
        return "---"
    variant = record["variants"][key]
    mean = variant["accuracy_mean_percent"]
    std = variant["accuracy_population_sd_percent"]
    distinct_means = sorted({record["variants"][item]["accuracy_mean_percent"] for item in available},
                            reverse=True)
    value = f"{mean:.2f} \\pm {std:.2f}"
    if mean == distinct_means[0]:
        value = "\\mathbf{" + value + "}"
    elif len(distinct_means) > 1 and mean == distinct_means[1]:
        value = "\\underline{" + value + "}"
    return "$" + value + "$"


def write_table(records: dict[str, Any], output: Path, supplementary: bool = False) -> None:
    if supplementary:
        rows = tuple(key for key in SUPPLEMENTARY if any(key in records[name]["variants"] for name, _ in DATASETS)) + ("full",)
        caption, label, filename = "相同冻结配置下的其余结构对照（Accuracy，\\%）。", "tab:component-supplementary", "supplementary_table.tex"
        explanation = (
            "Random在每条超边内随机替换新增位置并保留Full的权重集合；Shuffled打乱教师分数后重拟合岭回归；"
            "Uniform (original)将新增权重统一设为强度参数，因而改变权重总量；Similarity-matched"
            "用余弦排序选择位置，但继承Full逐边新增数量与权重集合，并非完全独立的无LLM管线。"
            "Full重复列出以供定位，不与另一次结构搜索的最佳数值混列。"
        )
    else:
        rows, filename = MAIN_ROWS, "table.tex"
        caption, label = "冻结完整方法配置下的组件干预（Accuracy，\\%）。", "tab:component-ablation"
        explanation = (
            "w/o LLM用相同400个候选上的余弦分数替代教师监督，保留岭回归及Full的阈值等设置；"
            "w/o Distillation仅使用已有教师评分，同时缩小可评分关联覆盖；"
            "w/o Relative Weight仅去除每条超边内新增权重的相对差异，保留位置、数量及逐边总量。"
        )
    lines = [
        "% Generated only from verified fixed-Full paired runs. Requires booktabs.",
        r"\begin{table}[t]", r"\centering",
        "\\caption{" + caption + "}", "\\label{" + label + "}",
        r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrr}",
        r"\toprule", r"Variant & Cora-T & Cora-N \\", r"\midrule",
    ]
    for key in rows:
        if key == "full":
            lines.append(r"\midrule")
        lines.append(tex_label(key) + " & " + " & ".join(formatted_cell(records[name], key, rows)
                                                          for name, _ in DATASETS) + r" \\")
    lines.extend([
        r"\bottomrule", r"\end{tabular}", r"\par\vspace{2pt}",
        r"\begin{minipage}{0.98\linewidth}\scriptsize",
        "数值为30次配对运行的均值$\\pm$总体标准差（ddof=0）；T/N分别表示有原始文本和无原始文本。"
        "粗体与下划线表示本表内最高与次高均值，按未舍入值排序，精确相等时并列。" + explanation,
        r"\end{minipage}", r"\end{table}", "",
    ])
    (output / filename).write_text("\n".join(lines), encoding="utf-8")


def make_figure(records: dict[str, Any], output: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8,
        "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7,
        "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.linewidth": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })
    intervals = [records[name]["primary_statistics"][key]["ci95_pp"]
                 for name, _ in DATASETS for key in FIGURE_ROWS]
    low = min(0.0, min(item[0] for item in intervals))
    high = max(0.0, max(item[1] for item in intervals))
    span = max(high - low, 0.1)
    xmin, xmax = low - 0.1 * span, high + 0.1 * span
    fig, axes = plt.subplots(1, 2, figsize=(7.35, 2.95), sharex=True, sharey=True)
    for index, ((name, label), ax) in enumerate(zip(DATASETS, axes)):
        ax.axvspan(xmin, 0, color="#FBF7F2", zorder=0)
        ax.axvspan(0, xmax, color="#F4F8FB", zorder=0)
        ax.axvline(0, color="#626970", linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)
        for y, key in enumerate(FIGURE_ROWS):
            result = records[name]["primary_statistics"][key]
            mean = result["mean_difference_pp"]
            lower, upper = result["ci95_pp"]
            color = "#236C96" if mean >= 0 else "#B15F26"
            ax.errorbar(mean, y, xerr=[[max(0.0, mean - lower)], [max(0.0, upper - mean)]],
                        fmt="o", color=color, markersize=4.2, capsize=2.5,
                        elinewidth=1.1, capthick=0.8, zorder=3)
            ax.annotate(f"{mean:+.3f}", (mean, y), xytext=(0, 6),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=6.5, color="#38434B")
        tick_labels = ["w/o LLM\n(cosine teacher)", "w/o Distillation", "w/o Relative Weight", "HGNN"]
        ax.set_yticks(range(len(FIGURE_ROWS)), tick_labels)
        ax.tick_params(axis="y", length=0, pad=5, labelleft=True)
        ax.set_ylim(3.55, -0.60)
        ax.set_xlim(xmin, xmax)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        decimals = 3 if xmax - xmin < 0.05 else 2
        ax.xaxis.set_major_formatter(FuncFormatter(
            lambda value, _, precision=decimals: "0" if abs(value) < 1e-12 else f"{value:+.{precision}f}"
        ))
        ax.grid(axis="x", color="#DDE2E5", linewidth=0.45, zorder=0)
        ax.tick_params(axis="x", length=2.5, color="#747C83")
        ax.spines["bottom"].set_color("#BDC5CB")
        unit_note = "10 split means" if name == "cora_text" else "30 initializations"
        ax.set_title(f"({chr(97 + index)}) {label} ({unit_note})", loc="left", pad=9)
    fig.subplots_adjust(left=0.17, right=0.985, top=0.86, bottom=0.25, wspace=0.67)
    fig.text(0.58, 0.105, "Accuracy difference: Full − control (percentage points)",
             ha="center", fontsize=8.5)
    fig.text(0.58, 0.025, "Pointwise 95% t intervals; positive favors Full",
             ha="center", fontsize=7, color="#535C65")
    for extension in ("pdf", "png", "svg"):
        fig.savefig(output / f"paired_effects.{extension}", dpi=300, facecolor="white")
    plt.close(fig)


def p_display(value: float) -> str:
    return r"<0.001" if value < 0.001 else f"={value:.3f}"


def write_section(records: dict[str, Any], reference: dict[str, Any], output: Path) -> None:
    try:
        prefix = output.relative_to(ROOT).as_posix()
    except ValueError:
        prefix = output.as_posix()
    full_values = [records[name]["variants"]["full"]["accuracy_mean_percent"] for name, _ in DATASETS]
    llm_delta = [records[name]["primary_statistics"]["no_llm_cosine_ridge"]["mean_difference_pp"] for name, _ in DATASETS]
    weight_delta = [records[name]["primary_statistics"]["uniform_mass_matched"]["mean_difference_pp"] for name, _ in DATASETS]
    llm_p = [records[name]["primary_statistics"]["no_llm_cosine_ridge"]["p_holm_family8"] for name, _ in DATASETS]
    weight_p = [records[name]["primary_statistics"]["uniform_mass_matched"]["p_holm_family8"] for name, _ in DATASETS]
    independent_p = [reference["datasets"][name]["p_holm_family2"] for name, _ in DATASETS]
    no_llm_supported = [records[name]["primary_statistics"]["no_llm_cosine_ridge"]["p_holm_family8"] < 0.05
                        and records[name]["primary_statistics"]["no_llm_cosine_ridge"]["mean_difference_pp"] > 0
                        for name, _ in DATASETS]
    if all(value >= 0.05 for value in llm_p + weight_p):
        conclusion = "这四项比较经Holm校正后均不显著，尚不能确认大模型教师或边内相对加权的独立优势，亦不表示两者无效或与对照等价。"
    elif all(no_llm_supported):
        conclusion = "教师分数替换在两项固定配置实验中均导致可区分的性能下降。"
    elif any(no_llm_supported):
        conclusion = "教师分数替换的可区分影响仅在部分设置中出现。"
    else:
        conclusion = "这些结果尚不足以确认教师分数在两种设置中均具有独立优势。"
    numeric_hgnn = records["cora_notext"]["primary_statistics"]["hgnn"]
    numeric_direct = records["cora_notext"]["primary_statistics"]["direct_llm"]
    numeric_support = all(item["p_holm_family8"] < 0.05 and item["mean_difference_pp"] > 0
                          for item in (numeric_hgnn, numeric_direct))
    positive_result = (
        "在Cora-N上，Full相对HGNN和w/o Distillation的差值分别为"
        f"{numeric_hgnn['mean_difference_pp']:+.3f}和{numeric_direct['mean_difference_pp']:+.3f}个百分点"
        f"（Holm校正$p={numeric_hgnn['p_holm_family8']:.4f}$和"
        f"$p={numeric_direct['p_holm_family8']:.4f}$）。"
    )
    if numeric_support:
        positive_result += (
            "两项增益均达到统计显著，支持冻结设置下的结构增强，以及评分外推、关联覆盖和结构密度变化的联合收益；"
            "但尚不足以将收益归因于大模型独有能力。"
        )
        if all(records["cora_text"]["primary_statistics"][key]["p_holm_family8"] >= 0.05
               for key in ("hgnn", "direct_llm")):
            positive_result += "相应增益在Cora-T上未获得同等统计支持。"
    else:
        positive_result += "这些差值描述当前冻结配置下的比较，不应直接解释为大模型独有能力的收益。"
    if all(value >= 0.05 for value in independent_p) and all(abs(value - independent_p[0]) < 1e-12 for value in independent_p):
        reference_sentence = f"此前30次运行层面的独立余弦等新增搜索预算对照未检出显著差异（两项Holm校正$p{p_display(independent_p[0])}$）。"
    else:
        reference_sentence = "独立余弦方案采用另一等新增搜索预算协议，其两项Holm校正" + \
            f"$p$分别为{independent_p[0]:.3f}和{independent_p[1]:.3f}，不与本表混列。"
    paragraphs = [
        "我们在Cora-T与Cora-N上固定Full的候选集合、HGNN配置、数据划分和初始化，进行30次配对运行。"
        "w/o LLM以同400条候选的余弦分数替换教师监督，保留岭回归；w/o Distillation取消评分外推；"
        "w/o Relative Weight将每条超边的新增权重取均值，保留关联位置、数量和逐边总量。HGNN使用原始结构。",
        "表~\\ref{tab:component-ablation}中，Full的Accuracy分别为"
        f"{full_values[0]:.2f}\\%和{full_values[1]:.2f}\\%。" + positive_result,
        f"在Cora-T与Cora-N上，Full相对w/o LLM的差值为{llm_delta[0]:+.3f}和{llm_delta[1]:+.3f}个百分点"
        f"（Holm校正$p{p_display(llm_p[0])}$和$p{p_display(llm_p[1])}$）；"
        f"相对w/o Relative Weight为{weight_delta[0]:+.3f}和{weight_delta[1]:+.3f}个百分点。" + conclusion,
        "Cora-T以10个划分内的三次初始化均值为统计单位，Cora-N以30次初始化为单位，"
        "对八项主要比较统一作Holm校正。固定阈值下的余弦教师干预同时受到分数尺度影响，"
        "不能代表无LLM方案的最佳潜力；取消外推也会缩小关联覆盖。" + reference_sentence
        + "既有测试集已被重复使用，结论仅限于当前数据与冻结设置。其余结构对照完整保留于补充表。",
    ]
    section = [
        "% Generated manuscript fragment. Requires Chinese support, booktabs, graphicx.",
        "% Compile from the repository root, or adjust the paths below.",
        r"\subsection{消融实验}", "",
    ]
    for paragraph in paragraphs:
        section.extend([paragraph, ""])
    section.extend([
        "\\input{" + prefix + "/table.tex}", "",
        r"\begin{figure*}[t]", r"\centering",
        "\\includegraphics[width=\\textwidth]{" + prefix + "/paired_effects.pdf}",
        "\\caption{固定Full配置下的组件干预。圆点表示Full减去对照的平均Accuracy差值，"
        "横线为逐项、未经多重比较校正的95\\%配对$t$区间；正值表示Full更高。"
        "Cora-T使用10个划分均值，Cora-N使用固定划分上的30次初始化。正文$p$值针对"
        "四个对照与两个数据集构成的八项比较统一进行Holm校正；区间不表示跨数据集泛化保证。}",
        r"\label{fig:component-ablation}", r"\end{figure*}", "",
        "% Put the following input in the supplementary/appendix section as appropriate.",
        "% \\input{" + prefix + "/supplementary_table.tex}", "",
    ])
    (output / "section_zh.tex").write_text("\n".join(section), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output_dir.resolve()
    payload, records, reference = read_and_verify(source)
    if args.validate_only:
        print("Verified all run statistics, split-aware primary inference, Holm8, and independent-reference Holm2.")
        return
    output.mkdir(parents=True, exist_ok=True)
    write_table(records, output)
    write_table(records, output, supplementary=True)
    make_figure(records, output)
    write_section(records, reference, output)
    audit = {
        "source": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "protocol": payload["protocol"],
        "api_called": False,
        "method_changed": False,
        "training_runs_started_by_reporter": 0,
        "pairing_verified": ["run", "data_split", "model_seed", "artifact_id", "complete_method_config"],
        "table_statistics": "30 paired-run means and population standard deviations (ddof=0)",
        "primary_inference": {
            "cora_text": "10 split-level mean differences, each averaged over 3 initializations",
            "cora_notext": "30 initialization-level differences on the same official split",
            "family": [{"dataset": name, "variant": key} for name, _ in DATASETS for key in PRIMARY],
            "multiplicity": "Holm across the 8 primary two-sided paired comparisons",
            "intervals": "Pointwise 95% t intervals; not simultaneous or multiplicity-adjusted",
        },
        "structural_verification_scope": (
            "The exporter checks per-edge counts and added masses from the runner's saved arrays "
            "and cross-checks their sums against all run-level structures. Selected incidence "
            "identities and original-weight identity are retained as runner assertions, not "
            "inferred from the aggregate arrays."
        ),
        "interpretation_limits": [
            "Fixed-Full component interventions do not compare independently optimized methods.",
            "Replacing the teacher while retaining a fixed threshold also changes score calibration and coverage.",
            "Direct-only scoring reduces coverage; this is not an isolated equal-coverage distillation test.",
            "Uniform-matched removes within-edge relative weights, not Full's edge-level total added mass.",
            "Existing tests have been repeatedly used; conditional run intervals are not untouched-holdout evidence.",
        ],
        "datasets": records,
        "independent_similarity_reference": reference,
    }
    (output / "audit_stats.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    for name, label in DATASETS:
        print(label)
        for key in MAIN_ROWS:
            result = records[name]["variants"][key]
            print(f"  {LABELS[key]}: {result['accuracy_mean_percent']:.2f} +/- "
                  f"{result['accuracy_population_sd_percent']:.2f}")
    print(f"Verified outputs: {output}")


if __name__ == "__main__":
    main()
