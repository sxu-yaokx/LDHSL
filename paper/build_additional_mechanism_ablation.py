"""Independently audit and report the four-dataset frozen mechanism ablation.

This report builder reads only a completed result JSON. It does not import model
training code, read dataset labels, call an API, or alter the source results.
Statistics are recomputed from paired audit-validation runs; teacher fidelity is
recomputed from saved grouped out-of-fold predictions. Generated TeX fragments
are intended for an existing Chinese manuscript, not standalone documents.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/additional_mechanism_ablation_20261016/comparison_summary.json"
OUTPUT = ROOT / "paper/ablation_additional_mechanism_20261016"
DATASETS = ("citeseer_notext", "pubmed_text", "pubmed_notext", "coauthor_dblp_notext")
NAMES = {"citeseer_notext": "CiteSeer-N", "pubmed_text": "PubMed-T",
         "pubmed_notext": "PubMed-N", "coauthor_dblp_notext": "Coauthor-DBLP-N"}
SPLIT_COUNTS = {"citeseer_notext": (96, 24, 500), "pubmed_text": (48, 12, 500),
                "pubmed_notext": (48, 12, 500), "coauthor_dblp_notext": (1116, 276, 348)}
VARIANTS = ("full", "hgnn", "hard_weight", "random_weight", "mean_weight")
CONTROLS = VARIANTS[1:]
LABELS = {"full": "Full", "hgnn": "HGNN", "hard_weight": "Binary weights",
          "random_weight": "Random weights (matched)", "mean_weight": "Mean weights (matched)"}
CHINESE = {"full": "完整方法", "hgnn": "HGNN", "hard_weight": "二值权重",
           "random_weight": "总量匹配随机权重", "mean_weight": "总量匹配均值权重"}
STUDENTS = ("ridge", "knn", "extratrees")
STUDENT_LABELS = {"ridge": "Ridge", "knn": "kNN", "extratrees": "ExtraTrees"}
RUNS = 30
COLORS = {"hgnn": "#6E7781", "hard_weight": "#B6612B",
          "random_weight": "#2E7F72", "mean_weight": "#426EA4"}
NOTE = (
    "报告30次配对运行的审计准确率均值与总体标准差（非置信区间）。原训练集内部按类别固定划分80%用于拟合、"
    "20%用于检查点选择，原验证集仅用于所选检查点的一次审计；不读取原测试指标。"
    "PubMed-T/N各仅含12个检查点选择节点，应结合其选择噪声解释结果。"
    "随机与均值权重保留完整方法的关联位置并逐超边匹配新增总权重；二值权重不匹配总权重。"
    "数据与配置曾在历史实验中使用，本实验是冻结配置下的机制分析，而非全新独立留出评估。"
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(actual: Any, expected: Any, label: str, atol: float = 1e-9) -> None:
    try:
        np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=atol)
    except (AssertionError, TypeError) as error:
        raise ValueError(f"Independent audit mismatch: {label}") from error


def close_added_mass(actual: float, expected: float, label: str) -> None:
    # Source diagnostics use float32 global sums. Reordering mass within edges
    # can change the final rounded global sum by several ulps, even when the
    # separately audited float64 per-edge sums satisfy the frozen contract.
    # Relax only this mass diagnostic, never accuracy or statistical checks.
    try:
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-5)
    except AssertionError as error:
        raise ValueError(f"Matched-added-mass audit mismatch: {label}") from error


def finite(values: Any, label: str) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if result.ndim != 1 or len(result) < 2 or not np.isfinite(result).all():
        raise ValueError(f"Expected a finite vector: {label}")
    return result


def holm(pvalues: list[float]) -> list[float]:
    if not all(math.isfinite(p) and 0 <= p <= 1 for p in pvalues):
        raise ValueError("Holm requires finite probabilities.")
    adjusted = np.empty(len(pvalues))
    maximum = 0.0
    for rank, index in enumerate(np.argsort(pvalues, kind="stable")):
        maximum = max(maximum, min(1.0, (len(pvalues) - rank) * pvalues[index]))
        adjusted[index] = maximum
    return adjusted.tolist()


def dataset_map(payload: dict) -> dict[str, dict]:
    records = payload["datasets"]
    if not isinstance(records, list):
        raise ValueError("Expected a list of dataset result records.")
    result = {item["dataset"]: item for item in records}
    if len(result) != 4 or len(records) != 4 or set(result) != set(DATASETS):
        raise ValueError("Expected exactly the four predeclared datasets.")
    return result


def rows(dataset: dict, variant: str) -> list[dict]:
    result = sorted(dataset["variants"][variant]["runs"], key=lambda row: row["run"])
    if [row["run"] for row in result] != list(range(RUNS)):
        raise ValueError(f"Expected 30 unique run IDs: {dataset['dataset']}/{variant}")
    return result


def primary_effect(dataset: dict, control: str) -> dict:
    full, other = rows(dataset, "full"), rows(dataset, control)
    difference = np.asarray([(a["audit_accuracy"] - b["audit_accuracy"]) * 100
                             for a, b in zip(full, other)], dtype=float)
    split_ids = np.asarray([row["unique_split"] for row in full])
    unique = np.unique(split_ids)
    values = (np.asarray([difference[split_ids == split].mean() for split in unique])
              if len(unique) > 1 else difference)
    mean, sd = float(values.mean()), float(values.std(ddof=1))
    if sd <= 1e-12:
        interval, dz, pvalue, degenerate = [mean, mean], None, 1.0, True
    else:
        radius = float(stats.t.ppf(.975, len(values) - 1) * sd / math.sqrt(len(values)))
        interval, dz = [mean - radius, mean + radius], mean / sd
        pvalue, degenerate = float(stats.ttest_1samp(values, 0.0).pvalue), False
    return {"dataset": dataset["dataset"], "control": control, "effect_pp": mean,
            "ci95_pp": interval, "dz": dz, "p_raw": pvalue, "n_units": len(values),
            "unit": "unique_original_split_means" if len(unique) > 1 else "paired_model_initializations_fixed_split",
            "unit_differences_pp": values.tolist(), "degenerate_variance": degenerate}


def reject_test_metrics(value: Any, path: str = "source") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if key.startswith("test_") and key not in ("test_used", "test_read"):
                raise ValueError(f"Unexpected original-test field: {path}/{key}")
            if key in ("original_test_used", "test_used", "test_read") and child is not False:
                raise ValueError(f"Original test was not excluded: {path}/{key}")
            reject_test_metrics(child, f"{path}/{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            reject_test_metrics(child, f"{path}/{index}")


def fidelity_values(dataset: dict) -> dict:
    record = dataset["preparation"]["teacher_score_fidelity"]
    if record["folds"] != 5 or set(record["students"]) != set(STUDENTS):
        raise ValueError("Expected five folds and ridge/kNN/ExtraTrees only.")
    target = finite(record["oof_targets"], "OOF teacher targets")
    edge_ids = np.asarray(record["candidate_edge_ids"])
    assignments = np.asarray(record["fold_assignment"])
    indices = np.asarray(record["sample_indices"])
    if len(target) != 400 or any(array.shape != target.shape for array in (edge_ids, assignments, indices)):
        raise ValueError("Expected aligned 400-score OOF records.")
    if len(np.unique(indices)) != 400 or set(assignments.tolist()) != set(range(5)):
        raise ValueError("OOF sample IDs or fold IDs are invalid.")
    if np.any(target < 0) or np.any(target > 1):
        raise ValueError("Teacher targets must be in [0, 1].")
    unique_edges = np.unique(edge_ids)
    if len(unique_edges) != record["groups"]:
        raise ValueError("Recorded number of grouped hyperedges differs.")
    for edge in unique_edges:
        if len(np.unique(assignments[edge_ids == edge])) != 1:
            raise ValueError("A hyperedge occurs in more than one OOF fold.")
    result = {}
    for student in STUDENTS:
        item = record["students"][student]
        prediction = finite(item["oof_predictions"], f"OOF predictions/{student}")
        if prediction.shape != target.shape or np.any(prediction < 0) or np.any(prediction > 1):
            raise ValueError("OOF predictions must be aligned scores in [0, 1].")
        error = prediction - target
        rho = float(stats.spearmanr(prediction, target).statistic)
        computed = {"rmse": float(np.sqrt(np.mean(error ** 2))), "mae": float(np.abs(error).mean()),
                    "spearman": rho if math.isfinite(rho) else None}
        for key, value in computed.items():
            if value is None:
                if item[key] is not None:
                    raise ValueError("Undefined Spearman correlation was represented as a number.")
            else:
                close(item[key], value, f"{dataset['dataset']}/{student}/{key}", atol=1e-6)
        result[student] = computed
    return result


def validate(payload: dict) -> dict:
    if payload.get("status") != "complete":
        raise ValueError("Only a completed comparison summary can be reported.")
    if payload.get("api_calls") != 0 or payload.get("protected_sources_unchanged") is not True:
        raise ValueError("No-API and protected-source guarantees must be explicitly confirmed.")
    protocol = payload["protocol"]
    for field in ("method_changed", "hgnn_changed", "hyperparameter_search", "independent_test", "original_test_used"):
        if protocol.get(field) is not False:
            raise ValueError(f"Frozen protocol contract was not confirmed: {field}")
    if protocol.get("runs") != RUNS or protocol.get("model_seed_base") != 302026:
        raise ValueError("Unexpected run count or preregistered initialization seed base.")
    if set(protocol.get("datasets", [])) != set(DATASETS) or tuple(protocol.get("variants", [])) != VARIANTS:
        raise ValueError("The declared dataset/variant family differs from the frozen design.")
    if tuple(protocol.get("primary_comparisons", [])) != CONTROLS:
        raise ValueError("The declared primary comparison family differs from the frozen design.")
    reject_test_metrics(payload)
    datasets = dataset_map(payload)
    audited: dict[str, Any] = {"datasets": {}, "primary_effects": []}
    total_rows = 0
    for name in DATASETS:
        dataset = datasets[name]
        if set(dataset["variants"]) != set(VARIANTS):
            raise ValueError(f"Variant inventory differs: {name}")
        full = rows(dataset, "full")
        unique_ids = set(row["unique_split"] for row in full)
        if len(unique_ids) != dataset["preparation"]["unique_split_count"]:
            raise ValueError("Unique split count does not match run records.")
        if len(unique_ids) not in (1, 10):
            raise ValueError("Expected one official split or ten predeclared splits.")
        split_to_unique = dataset["preparation"]["split_to_unique"]
        if isinstance(split_to_unique, dict):
            split_to_unique = [split_to_unique[str(split)] if str(split) in split_to_unique else split_to_unique[split]
                               for split in range(10)]
        if len(split_to_unique) != 10:
            raise ValueError("Expected mappings for ten stored split slots.")
        counts = dataset["preparation"]["split_counts"]
        if len(counts) != 10:
            raise ValueError("Expected counts for every stored split slot.")
        for split, count in enumerate(counts):
            if count["data_split"] != split or count["unique_split"] != split_to_unique[split]:
                raise ValueError("Preparation split identities differ.")
            if tuple(count[key] for key in ("fit", "inner_select", "audit")) != SPLIT_COUNTS[name]:
                raise ValueError("Frozen fit/checkpoint/audit counts differ from the inspected protocol.")
            if count["original_train"] != count["fit"] + count["inner_select"]:
                raise ValueError("Fit/checkpoint counts do not partition the original training set.")
        audited["datasets"][name] = {"fidelity": fidelity_values(dataset), "variants": {}}
        for variant in VARIANTS:
            records = rows(dataset, variant)
            total_rows += len(records)
            for reference, row in zip(full, records):
                for field in ("run", "data_split", "unique_split", "model_seed"):
                    if row[field] != reference[field]:
                        raise ValueError(f"Unpaired seed/split: {name}/{variant}/{field}")
                if row["data_split"] != row["run"] % 10 or row["unique_split"] != split_to_unique[row["data_split"]]:
                    raise ValueError("Run/split mapping differs from frozen preparation.")
                if row["model_seed"] != protocol["model_seed_base"] + row["run"]:
                    raise ValueError("A model initialization seed differs from the preregistered mapping.")
                if row.get("original_test_used") is not False:
                    raise ValueError("A run does not explicitly exclude the original test.")
                if row.get("audit_evaluations") != 1:
                    raise ValueError("Each selected checkpoint must have one audit evaluation.")
                for metric in ("audit_accuracy", "audit_macro_f1"):
                    score = float(row[metric])
                    if not math.isfinite(score) or not 0 <= score <= 1:
                        raise ValueError(f"Invalid audit score: {name}/{variant}/{metric}")
                structure = row["structure"]
                for metric in ("selected_additions", "addition_weight_sum"):
                    amount = float(structure[metric])
                    if not math.isfinite(amount) or amount < 0:
                        raise ValueError("Invalid structural diagnostic.")
                if variant == "hgnn":
                    close(structure["selected_additions"], 0, "HGNN added count")
                    close(structure["addition_weight_sum"], 0, "HGNN added mass")
                if variant in ("hard_weight", "random_weight", "mean_weight"):
                    close(structure["selected_additions"], reference["structure"]["selected_additions"],
                          f"{name}/{variant}/same selected count")
                if variant in ("random_weight", "mean_weight"):
                    close_added_mass(structure["addition_weight_sum"], reference["structure"]["addition_weight_sum"],
                                     f"{name}/{variant}/same added mass")
            aggregates = {}
            for metric in ("audit_accuracy", "audit_macro_f1"):
                values = finite([row[metric] for row in records], f"{name}/{variant}/{metric}")
                aggregate = dataset["variants"][variant]["aggregate"][metric]
                if aggregate["n"] != RUNS:
                    raise ValueError("An aggregate uses the wrong number of runs.")
                close(aggregate["mean"], values.mean(), f"{name}/{variant}/{metric}/mean")
                close(aggregate["std"], values.std(ddof=0), f"{name}/{variant}/{metric}/population_sd")
                aggregates[metric] = {"mean": float(values.mean()), "std": float(values.std(ddof=0)), "n": RUNS}
            masses = np.asarray([row["structure"]["addition_weight_sum"] for row in records])
            counts = np.asarray([row["structure"]["selected_additions"] for row in records])
            aggregates["addition_weight_sum"] = {"mean": float(masses.mean()), "std": float(masses.std(ddof=0))}
            aggregates["selected_additions"] = {"mean": float(counts.mean()), "std": float(counts.std(ddof=0))}
            audited["datasets"][name]["variants"][variant] = aggregates
        audited["primary_effects"].extend(primary_effect(dataset, control) for control in CONTROLS)
    if total_rows != 600 or payload.get("total_jobs") != total_rows:
        raise ValueError("Expected all 600 predeclared model runs.")
    reported = payload["primary_effects"]
    expected_keys = {(name, control) for name in DATASETS for control in CONTROLS}
    mapping = {(effect["dataset"], effect["control"]): effect for effect in reported}
    if len(reported) != 16 or len(mapping) != 16 or set(mapping) != expected_keys:
        raise ValueError("Expected the full family of sixteen predeclared comparisons.")
    corrected = holm([effect["p_raw"] for effect in audited["primary_effects"]])
    for effect, p_adjusted in zip(audited["primary_effects"], corrected):
        effect["p_holm"] = p_adjusted
        recorded = mapping[(effect["dataset"], effect["control"])]
        for field in ("unit", "degenerate_variance"):
            if recorded[field] != effect[field]:
                raise ValueError(f"Paired inference policy differs: {field}")
        for field in ("effect_pp", "ci95_pp", "p_raw", "p_holm", "n_units"):
            close(recorded[field], effect[field], f"{effect['dataset']}/{effect['control']}/{field}")
        if effect["dz"] is None:
            if recorded["dz"] is not None:
                raise ValueError("Undefined standardized effect must be null.")
        else:
            close(recorded["dz"], effect["dz"], "paired standardized effect")
    audited["total_jobs"] = total_rows
    audited["family_size"] = 16
    audited["note"] = NOTE
    return audited


def table(caption: str, label: str, columns: str, header: str, body: list[str], note: str = "") -> str:
    result = [r"\begin{table}[t]", r"\centering", r"\small", r"\caption{" + caption + "}",
              r"\label{" + label + "}", r"\begin{tabular}{" + columns + "}", r"\toprule",
              header + r" \\", r"\midrule", *body, r"\bottomrule", r"\end{tabular}"]
    if note:
        result.extend([r"\vspace{2pt}", r"\par\begin{minipage}{\linewidth}\footnotesize " + note + r"\end{minipage}"])
    result.append(r"\end{table}")
    return "\n".join(result) + "\n"


def classification_table(audit: dict) -> str:
    body = []
    for variant in VARIANTS:
        cells = [CHINESE[variant]]
        for name in DATASETS:
            metric = audit["datasets"][name]["variants"][variant]["audit_accuracy"]
            cells.append(f"${metric['mean'] * 100:.2f} \\pm {metric['std'] * 100:.2f}$")
        body.append(" & ".join(cells) + r" \\")
    return table("跨数据集结构赋权消融的审计准确率（\\%）。", "tab:additional-mechanism", "lrrrr",
                 "设置 & " + " & ".join(NAMES[name] for name in DATASETS), body, NOTE)


def fidelity_table(audit: dict) -> str:
    body = []
    for index, name in enumerate(DATASETS):
        if index:
            body.append(r"\midrule")
        for student in STUDENTS:
            value = audit["datasets"][name]["fidelity"][student]
            rho = "--" if value["spearman"] is None else f"{value['spearman']:.4f}"
            body.append(f"{NAMES[name]} & {STUDENT_LABELS[student]} & {value['rmse']:.4f} & {value['mae']:.4f} & {rho}" + r" \\")
    return table("按超边分组的五折折外教师评分拟合。", "tab:additional-fidelity", "llrrr",
                 r"数据集 & 外推器 & RMSE $\downarrow$ & MAE $\downarrow$ & Spearman $\uparrow$", body,
                 "各外推器使用相同400条缓存教师评分与分组划分。指标由合并的折外预测计算，衡量教师一致性，"
                 "不衡量真实关联正确率；此表不构成下游分类性能或统计显著性的比较。")


def p_text(value: float) -> str:
    return "$<0.001$" if value < .001 else f"${value:.3f}$"


def stats_table(audit: dict) -> str:
    body = []
    for effect in audit["primary_effects"]:
        lo, hi = effect["ci95_pp"]
        dz = "--" if effect["dz"] is None else f"{effect['dz']:.3f}"
        body.append(f"{NAMES[effect['dataset']]} & {CHINESE[effect['control']]} & {effect['n_units']} & "
                    f"{effect['effect_pp']:+.3f} & [{lo:+.3f}, {hi:+.3f}] & {dz} & "
                    + p_text(effect["p_holm"]) + r" \\")
    return table("完整方法相对各对照的配对差异。", "tab:additional-primary", "llrrrrr",
                 r"数据集 & 对照 & $n$ & $\Delta$ (pp) & 95\% CI & $d_z$ & $p_{\rm Holm}$", body,
                 "正差值有利于完整方法。多划分数据先对同一真实划分的初始化求均值；固定官方划分以30次初始化为单位。"
                 "置信区间为逐项配对t区间，未作同时覆盖校正；16项预设比较统一采用Holm校正。"
                 "固定划分的推断仅反映初始化变化，不代表数据集总体的泛化不确定性。")


def effect_lookup(audit: dict, name: str, control: str) -> dict:
    return next(value for value in audit["primary_effects"] if value["dataset"] == name and value["control"] == control)


def section(audit: dict) -> str:
    ridge_best = []
    ridge_details = []
    for name in DATASETS:
        values = audit["datasets"][name]["fidelity"]
        ridge = values["ridge"]
        if ridge["rmse"] <= min(item["rmse"] for item in values.values()):
            ridge_best.append(NAMES[name])
        rho = "未定义" if ridge["spearman"] is None else f"{ridge['spearman']:.3f}"
        ridge_details.append(f"{NAMES[name]}为{ridge['rmse']:.4f}/{rho}")
    fidelity_claim = ("岭回归在全部四个数据集上获得最低RMSE" if len(ridge_best) == 4
                      else f"岭回归在{len(ridge_best)}个数据集上获得最低RMSE")
    binary = [effect_lookup(audit, name, "hard_weight") for name in DATASETS]
    difference_sentence = "、".join(f"{NAMES[e['dataset']]}为{e['effect_pp']:+.2f}" for e in binary)
    significant_binary = [NAMES[e["dataset"]] for e in binary if e["p_holm"] < .05 and e["effect_pp"] > 0]
    negative_binary = [NAMES[e["dataset"]] for e in binary if e["p_holm"] < .05 and e["effect_pp"] < 0]
    matched = [effect_lookup(audit, name, control) for name in DATASETS for control in ("random_weight", "mean_weight")]
    matched_significant = [e for e in matched if e["p_holm"] < .05]
    mass_ratios = []
    for name in DATASETS:
        variants = audit["datasets"][name]["variants"]
        full_mass = variants["full"]["addition_weight_sum"]["mean"]
        hard_mass = variants["hard_weight"]["addition_weight_sum"]["mean"]
        mass_ratios.append(f"{NAMES[name]}为{hard_mass / full_mass:.2f}倍" if full_mass > 0 else f"{NAMES[name]}的完整方法新增总权重为零")
    matched_claim = ("八项总量匹配对照比较均未达到校正后的显著水平；因此，不能将二值化对照的差异直接归因于精细权重排序。"
                     if not matched_significant else
                     f"八项总量匹配对照比较中有{len(matched_significant)}项达到校正后的显著水平，"
                     "具体方向及区间见表\\ref{tab:additional-primary}；二值化同时改变权重总量，不能单独隔离边内排序作用。")
    significance_sentence = ("其中" + "、".join(significant_binary) + "上的正差异经Holm校正后显著。"
                             if significant_binary else "上述二值化对照中，完整方法未出现校正后显著的正向优势。")
    if negative_binary:
        significance_sentence += "在" + "、".join(negative_binary) + "上二值化对照显著优于完整方法。"
    hgnn_differences = "、".join(f"{NAMES[name]}为{effect_lookup(audit, name, 'hgnn')['effect_pp']:+.2f}"
                               for name in DATASETS)
    return "\n\n".join([
        r"\subsection{跨数据集机制消融}",
        "我们将评分外推与结构赋权的机制分析扩展至一个有原始文本的数据集PubMed-T及三个无原始文本数据集"
        "CiteSeer-N、PubMed-N和Coauthor-DBLP-N。保持方法、候选关联与骨干配置冻结，"
        "在原训练集内部进行分层80/20划分以拟合及选择检查点，并在原验证集上进行一次审计。"
        "CiteSeer-N的拟合/检查点选择/审计节点数为96/24/500，PubMed-T与PubMed-N均为48/12/500，"
        "Coauthor-DBLP-N为1116/276/348。"
        "每个变体执行30次配对运行，原测试指标不参与本轮分析。"
        "PubMed的检查点选择集仅含12个节点，因此相关结果需结合选择噪声解释。",
        r"\paragraph{评分外推。}" + "采用按超边分组的五折折外评估，比较岭回归、kNN和ExtraTrees对400条缓存教师评分的拟合。"
        + "岭回归的RMSE/Spearman分别为：" + "；".join(ridge_details) + "。" + fidelity_claim
        + "，完整数值见表\\ref{tab:additional-fidelity}。该结果衡量未见超边上的教师信号保留程度，"
        "并不等价于真实关联判别质量，也不能单独证明大模型相对其他教师的独立优势。",
        r"\paragraph{结构赋权。}" + "固定关联位置，比较完整方法、二值权重及逐超边总量匹配的随机与均值权重。"
        "完整方法相对二值权重的审计准确率差值（百分点）分别为：" + difference_sentence + "。"
        + significance_sentence + "二值化后的新增总权重相对完整方法为：" + "；".join(mass_ratios) + "。"
        + matched_claim + "完整方法相对HGNN的差值分别为：" + hgnn_differences
        + "个百分点。",
        "上述结果用于界定轻量外推与可控结构增强在不同数据条件下的作用范围，"
        "不预设某一组件在所有数据集上均不可替代。16项主要比较统一进行Holm校正，"
        "多真实划分采用划分均值、固定划分采用初始化作为配对单位。由于数据与冻结配置曾在历史实验中使用，"
        "本轮是条件性机制分析，而非全新独立留出验证。",
    ]) + "\n"


def make_figure(audit: dict) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 6.8), sharey=True)
    for axis, name in zip(axes.flat, DATASETS):
        for index, control in enumerate(CONTROLS):
            effect = effect_lookup(audit, name, control)
            mean, (lo, hi) = effect["effect_pp"], effect["ci95_pp"]
            marker = "D" if effect["p_holm"] < .05 else "o"
            axis.errorbar(mean, index, xerr=[[max(0, mean - lo)], [max(0, hi - mean)]],
                          color=COLORS[control], marker=marker, markersize=6, capsize=3, linewidth=1.8)
        axis.axvline(0, color="#666666", linewidth=1, linestyle="--")
        axis.set_title(NAMES[name], fontsize=12, fontweight="bold")
        axis.set_yticks(range(len(CONTROLS)), [LABELS[key] for key in CONTROLS])
        axis.set_ylim(3.6, -.6)
        axis.grid(axis="x", color="#E1E4E8", linewidth=.7)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_xlabel("Full minus control (accuracy percentage points)", fontsize=9)
        axis.tick_params(labelsize=9)
    fig.suptitle("Frozen cross-dataset mechanism ablation", fontsize=14)
    fig.text(.5, .014,
             "Points: paired mean differences; bars: pointwise 95% t intervals. Diamonds: Holm-adjusted p < 0.05 (16 comparisons).\n"
             "Original validation is audited; original test is unused. Historical data/configurations: not a fresh holdout.",
             ha="center", va="bottom", fontsize=8, color="#444444")
    fig.tight_layout(rect=(0, .07, 1, .95), w_pad=2, h_pad=2)
    return fig


def synthetic() -> dict:
    rng = np.random.default_rng(161026)
    payload = {"status": "complete", "api_calls": 0, "protected_sources_unchanged": True,
               "total_jobs": 600, "datasets": [], "primary_effects": [],
               "protocol": {"method_changed": False, "hgnn_changed": False, "hyperparameter_search": False,
                            "independent_test": False, "original_test_used": False, "runs": RUNS,
                            "model_seed_base": 302026, "datasets": list(DATASETS), "variants": list(VARIANTS),
                            "primary_comparisons": list(CONTROLS)}}
    for dataset_index, name in enumerate(DATASETS):
        multiple = name in ("pubmed_text", "coauthor_dblp_notext")
        target = rng.uniform(0, 1, 400)
        teacher = {"groups": 200, "folds": 5, "claim": "teacher agreement, not relation truth",
                   "oof_targets": target.tolist(), "candidate_edge_ids": np.repeat(np.arange(200), 2).tolist(),
                   "fold_assignment": np.repeat(np.arange(200) % 5, 2).tolist(),
                   "sample_indices": list(range(400)), "students": {}}
        for index, student in enumerate(STUDENTS):
            prediction = np.clip(target + rng.normal(0, .1 + index * .02, 400), 0, 1)
            difference = prediction - target
            teacher["students"][student] = {"rmse": float(np.sqrt(np.mean(difference ** 2))),
                                            "mae": float(np.abs(difference).mean()),
                                            "spearman": float(stats.spearmanr(prediction, target).statistic),
                                            "oof_predictions": prediction.tolist()}
        dataset = {"dataset": name, "display_name": NAMES[name], "preparation": {
            "unique_split_count": 10 if multiple else 1,
            "split_to_unique": list(range(10)) if multiple else [0] * 10,
            "split_counts": [{"data_split": split, "unique_split": split if multiple else 0,
                              "original_train": sum(SPLIT_COUNTS[name][:2]),
                              "fit": SPLIT_COUNTS[name][0], "inner_select": SPLIT_COUNTS[name][1],
                              "audit": SPLIT_COUNTS[name][2]} for split in range(10)],
            "teacher_score_fidelity": teacher}, "variants": {}}
        base = rng.normal(.8, .01, RUNS)
        for index, variant in enumerate(VARIANTS):
            accuracy = base + rng.normal(0, .003, RUNS) - index * .002
            records = []
            for run in range(RUNS):
                records.append({"run": run, "data_split": run % 10,
                                "unique_split": run % 10 if multiple else 0, "model_seed": 302026 + run,
                                "audit_accuracy": float(accuracy[run]), "audit_macro_f1": float(accuracy[run] - .01),
                                "structure": {"selected_additions": 0 if variant == "hgnn" else 100,
                                              "addition_weight_sum": 0 if variant == "hgnn" else 100 if variant == "hard_weight" else 10},
                                "original_test_used": False, "audit_evaluations": 1})
            aggregate = {metric: {"mean": float(np.mean([row[metric] for row in records])),
                                   "std": float(np.std([row[metric] for row in records], ddof=0)), "n": RUNS}
                         for metric in ("audit_accuracy", "audit_macro_f1")}
            dataset["variants"][variant] = {"runs": records, "aggregate": aggregate}
        payload["datasets"].append(dataset)
        payload["primary_effects"].extend(primary_effect(dataset, control) for control in CONTROLS)
    for effect, adjusted in zip(payload["primary_effects"], holm([item["p_raw"] for item in payload["primary_effects"]])):
        effect["p_holm"] = adjusted
    return payload


def self_test() -> dict:
    payload = synthetic()
    audit = validate(payload)
    for renderer in (classification_table, fidelity_table, stats_table, section):
        if not renderer(audit).strip():
            raise AssertionError("An empty synthetic report was rendered.")
    figure = make_figure(audit)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=80)
    plt.close(figure)
    if len(buffer.getvalue()) < 1000:
        raise AssertionError("Synthetic figure was not rendered.")
    mutations = [
        lambda p: p.update(status="running"),
        lambda p: p.update(api_calls=1),
        lambda p: p.update(protected_sources_unchanged=False),
        lambda p: p.update(total_jobs=599),
        lambda p: p["datasets"][0]["variants"]["full"]["runs"][0].update(original_test_used=True),
        lambda p: p["datasets"][0]["variants"]["full"]["runs"][0].update(test_accuracy=.9),
        lambda p: p["datasets"][0]["variants"]["full"]["aggregate"]["audit_accuracy"].update(mean=.123),
        lambda p: p["datasets"][0]["variants"]["mean_weight"]["runs"][0]["structure"].update(addition_weight_sum=15),
        lambda p: p["datasets"][0]["preparation"]["teacher_score_fidelity"]["fold_assignment"].__setitem__(0, 1),
        lambda p: p["datasets"][0]["preparation"]["teacher_score_fidelity"]["students"]["ridge"].update(rmse=.99),
        lambda p: p["primary_effects"][0].update(effect_pp=1.234),
        lambda p: p["primary_effects"][0].update(p_holm=.987654),
    ]
    for index, mutation in enumerate(mutations):
        broken = copy.deepcopy(payload)
        mutation(broken)
        try:
            validate(broken)
        except (ValueError, KeyError):
            pass
        else:
            raise AssertionError(f"Negative audit test was not rejected: {index}")
    return {"synthetic_self_test": "passed", "positive_checks": 6,
            "negative_checks": len(mutations), "source_results_read": False}


def build(source: Path, output: Path) -> dict:
    source, output = source.resolve(), output.resolve()
    if output == source.parent or source.is_relative_to(output):
        raise ValueError("Report output must not contain or equal the source result directory.")
    before = digest(source)
    payload = json.loads(source.read_text(encoding="utf-8-sig"))
    audit = validate(payload)
    output.mkdir(parents=True, exist_ok=True)
    for filename, renderer in (("table.tex", classification_table), ("fidelity_table.tex", fidelity_table),
                               ("primary_stats.tex", stats_table), ("section_zh.tex", section)):
        (output / filename).write_text(renderer(audit), encoding="utf-8")
    figure = make_figure(audit)
    figure.savefig(output / "weight_effects.png", dpi=200, bbox_inches="tight")
    figure.savefig(output / "weight_effects.pdf", bbox_inches="tight")
    plt.close(figure)
    after = digest(source)
    if before != after:
        raise RuntimeError("The source summary changed during report generation; report is invalid.")
    result = {"status": "complete", "source": str(source), "source_sha256_before": before,
              "source_sha256_after": after, "source_unchanged": True, "api_calls": 0,
              "original_test_read_by_report": False, "total_jobs_independently_checked": audit["total_jobs"],
              "primary_family_size": 16, "audit": audit,
              "files": ["table.tex", "fidelity_table.tex", "primary_stats.tex", "section_zh.tex",
                        "weight_effects.png", "weight_effects.pdf", "report_audit.json"]}
    (output / "report_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return {"status": "complete", "source_sha256": before, "output": str(output),
            "model_runs": audit["total_jobs"], "primary_family_size": 16,
            "significant_primary_comparisons": sum(e["p_holm"] < .05 for e in audit["primary_effects"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = self_test() if args.self_test else build(args.source, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
