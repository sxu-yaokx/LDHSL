"""Read-only report builder for the frozen Cora teacher-mechanism experiment.

This script never imports a trainer, reads raw dataset labels, calls an API, or
downloads a model. It refuses incomplete summaries, recomputes summary statistics
from the recorded paired runs, and checks the input hash before and after report
generation. ``--self-test`` uses synthetic data only, never the default source.
The generated TeX files are fragments for an existing Chinese LaTeX manuscript.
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
SOURCE = ROOT / "outputs/cora_teacher_mechanism_ablation_20261016/comparison_summary.json"
OUTPUT = ROOT / "paper/ablation_cora_teacher_mechanism_20261016"
DATASETS = (("cora_text", "Cora-T"), ("cora_notext", "Cora-N"))
BUDGETS = (50, 100, 200, 400)
TEACHERS = ("llm", "shuffle", "cosine", "bm25")
LABELS = {"hgnn": "HGNN", "llm": "LLM + ridge", "shuffle": "Stratified shuffle",
          "cosine": "Cosine teacher", "bm25": "BM25 teacher"}
COLORS = {"llm": "#235F9B", "shuffle": "#C67928", "cosine": "#32816E", "bm25": "#8055A5"}
METRICS = ("test_accuracy", "test_macro_f1", "val_accuracy", "val_macro_f1",
           "selected_additions", "addition_weight_sum")
COMMON_NOTE = (
    "报告30个配对运行汇总的均值与总体标准差（非置信区间）。打乱教师先在每个运行内对5次分层打乱取均值；"
    "低预算的3组固定嵌套子样本与初始化块配对，不分别估计两种方差。"
    "Cora-T含10个划分，每个划分3次初始化；Cora-N为同一官方划分的30次初始化。"
    "历史Cora评估数据及配置曾被使用，结果为条件性机制分析，非全新独立留出评估。"
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(actual: Any, expected: Any, label: str, atol: float = 1e-10) -> None:
    try:
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=atol)
    except AssertionError as error:
        raise ValueError(f"Summary statistic mismatch: {label}") from error


def teachers(dataset: str) -> tuple[str, ...]:
    return TEACHERS if dataset == "cora_text" else TEACHERS[:-1]


def group_key(mode: str, teacher: str, budget: int = 400) -> str:
    return f"{mode}__{teacher}__b{budget}"


def group(payload: dict, dataset: str, mode: str, teacher: str, budget: int = 400) -> dict:
    if teacher == "hgnn":
        key = group_key("reference", "hgnn", 0)
    elif mode == "matched" and teacher == "llm":
        key = group_key("normal", "llm", budget)
    else:
        key = group_key(mode, teacher, budget)
    return payload["datasets"][dataset]["groups"][key]


def effect_values(dataset: str, full: list[dict], control: list[dict]) -> dict:
    delta = np.asarray([(a["test_accuracy"] - b["test_accuracy"]) * 100
                        for a, b in zip(full, control)], dtype=float)
    units = (np.asarray([delta[np.arange(30) % 10 == split].mean() for split in range(10)])
             if dataset == "cora_text" else delta)
    mean, sd = float(units.mean()), float(units.std(ddof=1))
    if sd <= 1e-14:
        # Match the runner's explicitly conservative degenerate-case policy.
        interval, p, dz, degenerate = [mean, mean], 1.0, None, True
    else:
        radius = float(stats.t.ppf(.975, len(units) - 1) * sd / np.sqrt(len(units)))
        interval = [mean - radius, mean + radius]
        p, dz, degenerate = float(stats.ttest_1samp(units, 0).pvalue), mean / sd, False
    return {"difference_pp": mean, "ci95_pp": interval, "p_raw": p, "paired_dz": dz,
            "n_units": len(units), "unit_differences_pp": units.tolist(), "degenerate": degenerate}


def holm(values: list[float]) -> list[float]:
    result = [0.0] * len(values)
    maximum = 0.0
    for rank, index in enumerate(sorted(range(len(values)), key=values.__getitem__)):
        maximum = max(maximum, min(1.0, (len(values) - rank) * values[index]))
        result[index] = maximum
    return result


def validate(payload: dict) -> None:
    if payload.get("status") != "complete":
        raise ValueError("Only a completed comparison_summary.json can be reported.")
    if payload.get("api_calls") != 0 or payload.get("protected_sources_unchanged") is not True:
        raise ValueError("The no-API / protected-source contract was not confirmed.")
    protocol = payload["protocol"]
    for field in ("method_changed", "hgnn_changed", "hyperparameter_search", "independent_test"):
        if protocol.get(field) is not False:
            raise ValueError(f"Unexpected frozen protocol: {field}")
    if protocol.get("model_runs") != 30 or tuple(protocol.get("budgets", [])) != BUDGETS:
        raise ValueError("Unexpected run count or budget grid.")
    if len(protocol.get("subset_seeds", [])) != 3 or len(protocol.get("permutation_seeds", [])) != 5:
        raise ValueError("Expected three subset seeds and five permutation seeds.")
    if set(payload["datasets"]) != {name for name, _ in DATASETS}:
        raise ValueError("Expected Cora-T and Cora-N only.")
    expected_jobs = 0
    for dataset, _ in DATASETS:
        groups = payload["datasets"][dataset]["groups"]
        expected_keys = {group_key("reference", "hgnn", 0)}
        expected_keys.update(group_key("normal", teacher, budget)
                             for teacher in teachers(dataset) for budget in BUDGETS)
        expected_keys.update(group_key("matched", teacher) for teacher in teachers(dataset) if teacher != "llm")
        if set(groups) != expected_keys:
            raise ValueError(f"Incomplete or unexpected group inventory: {dataset}")
        for key, record in groups.items():
            rows = record["runs"]
            if [r["run"] for r in rows] != list(range(30)):
                raise ValueError(f"Expected 30 ordered unique run IDs: {dataset}/{key}")
            permutations = 5 if "__shuffle__" in key else 1
            expected_jobs += 30 * permutations
            for run, row in enumerate(rows):
                if (row["data_split"], row["model_seed"], row["permutation_count"]) != (run % 10, 2026 + run, permutations):
                    raise ValueError(f"Pairing or permutation aggregation differs: {dataset}/{key}/{run}")
                for metric in METRICS:
                    value = float(row[metric])
                    if not math.isfinite(value) or value < 0 or (metric.startswith(("test_", "val_")) and value > 1):
                        raise ValueError(f"Invalid recorded value: {dataset}/{key}/{metric}")
            for metric in METRICS:
                values = np.asarray([r[metric] for r in rows], dtype=float)
                aggregate = record["aggregate"][metric]
                if aggregate["n"] != 30:
                    raise ValueError("Descriptive summaries must contain 30 run-level means.")
                close(aggregate["mean"], values.mean(), f"{dataset}/{key}/{metric}/mean")
                close(aggregate["std"], values.std(ddof=0), f"{dataset}/{key}/{metric}/population_sd")
            if key.startswith("matched__"):
                reference = group(payload, dataset, "normal", "llm")["runs"]
                for metric in ("selected_additions", "addition_weight_sum"):
                    close([r[metric] for r in rows], [r[metric] for r in reference],
                          f"{dataset}/{key}/{metric}/matched_budget", atol=1e-8)
    if payload.get("total_jobs") != expected_jobs:
        raise ValueError("Total jobs do not match run/permutation inventories.")
    if payload["new_training_runs"] + payload["reused_training_runs"] != expected_jobs:
        raise ValueError("New/reused job counts do not sum to the total.")
    effects = payload["primary_effects"]
    expected = {(dataset, mode, teacher) for dataset, _ in DATASETS for mode in ("normal", "matched")
                for teacher in teachers(dataset) if teacher != "llm"}
    identities = [(e["dataset"], e["mode"], e["control"]) for e in effects]
    if len(effects) != 10 or len(set(identities)) != 10 or set(identities) != expected:
        raise ValueError("Expected all ten predeclared normal/matched primary comparisons.")
    for effect in effects:
        computed = effect_values(effect["dataset"], group(payload, effect["dataset"], "normal", "llm")["runs"],
                                 group(payload, effect["dataset"], effect["mode"], effect["control"])["runs"])
        for field, value in computed.items():
            if value is None or isinstance(value, bool):
                if effect[field] != value:
                    raise ValueError(f"Degenerate-effect mismatch: {field}")
            else:
                close(effect[field], value, f"{identities}/{field}")
    for effect, adjusted in zip(effects, holm([e["p_raw"] for e in effects])):
        close(effect["p_holm"], adjusted, "Holm family of ten")


def tex_table(caption: str, label: str, columns: str, header: str, rows: list[str]) -> str:
    return "\n".join([r"\begin{table}[t]", r"\centering", r"\small", r"\caption{" + caption + "}",
                      r"\label{" + label + "}", r"\begin{tabular}{" + columns + "}", r"\toprule",
                      header + r" \\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}",
                      r"\end{table}"]) + "\n"


def accuracy_cell(record: dict) -> str:
    acc = record["aggregate"]["test_accuracy"]
    return f"${100 * acc['mean']:.2f} \\pm {100 * acc['std']:.2f}$"


def performance_table(payload: dict, mode: str) -> str:
    choices = ("hgnn", *TEACHERS) if mode == "normal" else TEACHERS
    rows = []
    for teacher in choices:
        cells = [LABELS[teacher]]
        for dataset, _ in DATASETS:
            cells.append("--" if teacher == "bm25" and dataset == "cora_notext"
                         else accuracy_cell(group(payload, dataset, mode, teacher)))
        rows.append(" & ".join(cells) + r" \\")
    detail = ("普通教师替换保留冻结岭回归和结构策略，包含评分尺度与新增密度变化的影响。"
              if mode == "normal" else
              "匹配对照保留完整方法的逐超边新增数量和权重多重集，仅改变候选关联排序与位置；"
              "完整方法一行与普通实验为同一参考，不重复训练。匹配对照不是独立无LLM流水线。")
    return tex_table("400条评分下的" + ("普通教师替换" if mode == "normal" else "结构预算匹配诊断")
                     + "：测试准确率（\\%）。" + detail + COMMON_NOTE,
                     f"tab:cora-teacher-{mode}", "lcc", "设置 & Cora-T & Cora-N", rows)


def structure_table(payload: dict) -> str:
    rows = []
    for dataset, title in DATASETS:
        for mode in ("normal", "matched"):
            choices = ("hgnn", *teachers(dataset)) if mode == "normal" else teachers(dataset)
            for teacher in choices:
                record = group(payload, dataset, mode, teacher)["aggregate"]
                cells = [title, mode, LABELS[teacher]]
                for metric in ("selected_additions", "addition_weight_sum"):
                    a = record[metric]
                    cells.append(f"${a['mean']:.2f} \\pm {a['std']:.2f}$")
                rows.append(" & ".join(cells) + r" \\")
    return tex_table("400条评分下的结构诊断：新增关联数量及新增权重总和的运行级均值与总体标准差。"
                     "打乱组先对5次排列求均值。权重总和不是归一化传播强度；逐超边匹配的严格不变量由冻结准备阶段核验。",
                     "tab:cora-teacher-structure", "lllrr", "数据集 & 模式 & 教师 & 新增数量 & 新增权重总和", rows)


def probability(value: float) -> str:
    return f"{value:.2e}" if value < .001 else f"{value:.4f}"


def stats_table(payload: dict) -> str:
    rows = []
    titles = dict(DATASETS)
    for effect in payload["primary_effects"]:
        low, high = effect["ci95_pp"]
        dz = "--" if effect["paired_dz"] is None else f"{effect['paired_dz']:.3f}"
        cells = [titles[effect["dataset"]], effect["mode"], LABELS[effect["control"]],
                 f"{effect['difference_pp']:+.3f}", f"$[{low:.3f}, {high:.3f}]$", dz,
                 probability(effect["p_raw"]), probability(effect["p_holm"])]
        rows.append(" & ".join(cells) + r" \\")
    return tex_table("全部10项预设主要比较：完整方法减去对照，差值单位为百分点。区间为未经多重校正的95\\%配对$t$区间；"
                     "$p_{\\mathrm{Holm}}$统一校正普通与匹配两类比较。Cora-T使用10个划分均值，Cora-N使用固定划分的30次初始化；"
                     "5次排列先在运行内平均，不作为独立样本。$d_z$为配对差值均值除以其样本标准差，退化情形不报告。",
                     "tab:cora-teacher-primary", "lllrrrrr",
                     "数据集 & 模式 & 对照 & 差值 & 95\\% CI & $d_z$ & $p$ & $p_{\\mathrm{Holm}}$", rows)


def save_figure(fig: plt.Figure, output: Path | None, name: str) -> None:
    for suffix in ("png", "pdf", "svg"):
        kwargs = {"metadata": {"CreationDate": None, "ModDate": None}} if suffix == "pdf" else {}
        if output is None:
            # Synthetic self-tests render all formats in memory only.
            with io.BytesIO() as buffer:
                fig.savefig(buffer, format=suffix, dpi=220, bbox_inches="tight", **kwargs)
                if buffer.tell() < 100:
                    raise AssertionError(f"Empty synthetic export: {name}.{suffix}")
        else:
            fig.savefig(output / f"{name}.{suffix}", dpi=220, bbox_inches="tight", **kwargs)
    plt.close(fig)


def budget_figure(payload: dict, output: Path | None) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.25), sharex=True)
    for axis, (dataset, title) in zip(axes, DATASETS):
        for teacher in teachers(dataset):
            records = [group(payload, dataset, "normal", teacher, budget)["aggregate"]["test_accuracy"]
                       for budget in BUDGETS]
            mean = 100 * np.asarray([r["mean"] for r in records])
            sd = 100 * np.asarray([r["std"] for r in records])
            axis.plot(BUDGETS, mean, marker="o", markersize=4, linewidth=1.7,
                      color=COLORS[teacher], label=LABELS[teacher])
            axis.fill_between(BUDGETS, mean - sd, mean + sd, alpha=.12, color=COLORS[teacher])
        reference = group(payload, dataset, "normal", "hgnn")["aggregate"]["test_accuracy"]["mean"] * 100
        axis.axhline(reference, linestyle="--", color="#555555", linewidth=1.3, label="HGNN reference")
        axis.set(title=title, xlabel="Teacher-score budget", ylabel="Test accuracy (%)", xticks=BUDGETS)
        axis.grid(axis="y", alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9)
    fig.text(.5, .015, "Bands: mean +/- population SD of 30 run summaries (not CI). Conditional historical-Cora evaluation.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .045, 1, .86))
    save_figure(fig, output, "budget_curve")


def matched_figure(payload: dict, output: Path | None) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.8), gridspec_kw={"wspace": .55})
    for axis, (dataset, title) in zip(axes, DATASETS):
        entries = [e for e in payload["primary_effects"] if e["dataset"] == dataset and e["mode"] == "matched"]
        for position, effect in enumerate(entries):
            mean = effect["difference_pp"]
            low, high = effect["ci95_pp"]
            color = COLORS[effect["control"]]
            axis.errorbar(mean, position, xerr=[[max(0, mean - low)], [max(0, high - mean)]],
                          fmt="o", color=color, markerfacecolor=color if effect["p_holm"] < .05 else "white",
                          markersize=6, capsize=4, linewidth=1.6)
        axis.axvline(0, color="#777777", linestyle="--", linewidth=1)
        axis.set(yticks=range(len(entries)), yticklabels=[LABELS[e["control"]] for e in entries],
                 xlabel="Full - control (percentage points)", title=title)
        axis.set_ylim(len(entries) - .6, -.4)
        axis.grid(axis="x", alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Matched structure-budget diagnostics: 400 teacher scores", fontsize=12)
    fig.text(.5, .015, "Pointwise 95% t CI; filled: Holm p < .05 across all 10 primary tests, including normal controls.",
             ha="center", fontsize=8)
    fig.subplots_adjust(left=.16, right=.98, bottom=.20, top=.80)
    save_figure(fig, output, "matched_effects")


def section_text(payload: dict) -> str:
    return r"""\subsection{教师作用的条件性消融分析}
本实验保持完整方法、HGNN骨干及历史配置不变，复用400条缓存评分，分别进行教师分层打乱、结构预算匹配及评分预算分析，不新增API调用。普通教师替换保留完整方法的岭回归和下游阈值，因此包含教师评分尺度及新增密度变化；结构预算匹配对照进一步保留完整方法逐超边新增数量、原有关联权重和新增权重多重集，仅改变候选排序与关联位置。这类匹配对照用于机制诊断，并非独立无大模型流水线。

表~\ref{tab:cora-teacher-normal}报告普通替换，表~\ref{tab:cora-teacher-matched}报告匹配诊断。分层打乱在原有关联和新增候选内部独立进行，保留每层评分分布；预设的5次排列均被纳入，并先在每个模型运行内求均值。图~\ref{fig:cora-teacher-budget}展示50、100、200和400条评分的描述性预算曲线；低预算采用3组预设的分层嵌套子样本，与初始化块配对。阴影为30个运行级汇总的总体标准差，非置信区间，也不独立分离抽样和初始化变异。

图~\ref{fig:cora-teacher-matched}展示匹配诊断中的配对差值和逐项95\%置信区间。显著性按全部10项预设主要比较统一进行Holm校正，包含普通替换和匹配两类对照，不在预算曲线上筛选显著点。Cora-T以10个划分内平均值为分析单位；Cora-N以固定官方划分的30次初始化为分析单位。评分与具体关联对应关系的作用应根据真实与打乱教师比较判断，教师相对简单相似度的作用应根据匹配教师比较判断，不能仅由普通替换的准确率差异推断。

所有实验沿用原140个训练节点及500个验证节点，检查点仅由验证指标选择。历史Cora评估数据和完整方法配置此前已被使用，因此这里报告条件性机制证据，而非全新独立留出验证。句向量教师未纳入本轮：本地没有来源明确的干净编码器，且未使用混入LLM答案的已有向量替代。结构匹配的具体数量与权重诊断、完整差值、效应量和校正$p$值另表报告；结论应同时依据差值大小、区间及匹配控制，不预设完整方法优于对照。
"""


def render(payload: dict, output: Path) -> list[str]:
    output.mkdir(parents=True, exist_ok=True)
    contents = {"normal400_table.tex": performance_table(payload, "normal"),
                "matched400_table.tex": performance_table(payload, "matched"),
                "structure_diagnostics.tex": structure_table(payload),
                "primary_stats.tex": stats_table(payload), "section_zh.tex": section_text(payload),
                "figure_captions.tex": r"""\begin{figure*}[t]
\centering\includegraphics[width=\textwidth]{budget_curve.pdf}
\caption{固定候选池和完整方法配置下的教师评分预算曲线。阴影为30个配对运行级汇总的均值$\pm$总体标准差，非置信区间；打乱教师先对5次排列取均值。3组低预算嵌套子样本与初始化块配对。虚线为HGNN参考。历史Cora数据上的条件性分析，不视为独立测试验证。}
\label{fig:cora-teacher-budget}
\end{figure*}
\begin{figure*}[t]
\centering\includegraphics[width=\textwidth]{matched_effects.pdf}
\caption{400条评分下的结构预算匹配诊断。完整方法减去对照，单位为百分点；误差线为逐项95\%配对$t$置信区间，未进行多重校正。实心点表示在全部10项主要比较（包含普通教师替换）中经Holm校正后$p<0.05$；空心点表示未达该标准。}
\label{fig:cora-teacher-matched}
\end{figure*}
"""}
    for name, content in contents.items():
        (output / name).write_text(content, encoding="utf-8")
    budget_figure(payload, output)
    matched_figure(payload, output)
    return sorted([*contents, *(f"{name}.{suffix}" for name in ("budget_curve", "matched_effects")
                               for suffix in ("png", "pdf", "svg"))])


def build(source: Path, output: Path) -> None:
    source, output = source.resolve(), output.resolve()
    if source == output or source.is_relative_to(output):
        raise ValueError("Report directory must not contain the source summary.")
    before = digest(source)
    payload = json.loads(source.read_text(encoding="utf-8"))
    if digest(source) != before:
        raise RuntimeError("Input changed while reading it.")
    validate(payload)
    outputs = render(payload, output)
    if digest(source) != before:
        raise RuntimeError("Input changed during report generation; outputs must not be used.")
    audit = {"status": "complete", "source": str(source), "source_sha256_before": before,
             "source_sha256_after": digest(source), "script_sha256": digest(Path(__file__)),
             "read_only_source": True, "api_calls": 0, "model_downloads": 0,
             "training_runs_this_script": 0, "statistical_validation": "all groups and ten effects recomputed",
             "independent_test": False, "sentence_teacher": "not included: no verified clean local encoder",
             "population_sd_not_ci": True, "holm_family_size": 10,
             "output_sha256": {name: digest(output / name) for name in outputs}}
    (output / "report_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "output": str(output), "source_sha256": before}, ensure_ascii=False))


def synthetic_payload() -> dict:
    payload = {"status": "complete", "api_calls": 0, "protected_sources_unchanged": True,
               "protocol": {"method_changed": False, "hgnn_changed": False, "hyperparameter_search": False,
                            "independent_test": False, "model_runs": 30, "budgets": list(BUDGETS),
                            "subset_seeds": [1, 2, 3], "permutation_seeds": [4, 5, 6, 7, 8]},
               "datasets": {}, "primary_effects": [], "total_jobs": 0,
               "new_training_runs": 0, "reused_training_runs": 0}
    for dataset, _ in DATASETS:
        groups = {}
        specs = [("reference", "hgnn", 0)]
        specs += [("normal", teacher, budget) for teacher in teachers(dataset) for budget in BUDGETS]
        specs += [("matched", teacher, 400) for teacher in teachers(dataset) if teacher != "llm"]
        for mode, teacher, budget in specs:
            rows = []
            bias = {"hgnn": -.002, "llm": 0, "shuffle": -.008, "cosine": -.001, "bm25": .002}[teacher]
            for run in range(30):
                value = .81 + .008 * np.sin(run + .7) + bias * (1 + .6 * np.cos(run + 1)) + .00001 * budget
                mass = 200.0 if mode == "matched" or teacher == "llm" else (0.0 if teacher == "hgnn" else 180.0)
                row = {"run": run, "data_split": run % 10, "model_seed": 2026 + run,
                       "permutation_count": 5 if teacher == "shuffle" else 1,
                       "selected_additions": mass * 10, "addition_weight_sum": mass}
                row.update({metric: float(value) for metric in METRICS[:4]})
                rows.append(row)
            groups[group_key(mode, teacher, budget)] = {"runs": rows, "aggregate": {
                metric: {"mean": float(np.mean([r[metric] for r in rows])),
                         "std": float(np.std([r[metric] for r in rows], ddof=0)), "n": 30} for metric in METRICS}}
            payload["total_jobs"] += 30 * (5 if teacher == "shuffle" else 1)
        payload["datasets"][dataset] = {"groups": groups}
        for mode in ("normal", "matched"):
            for teacher in teachers(dataset):
                if teacher != "llm":
                    payload["primary_effects"].append({"dataset": dataset, "mode": mode, "control": teacher,
                        **effect_values(dataset, group(payload, dataset, "normal", "llm")["runs"],
                                        group(payload, dataset, mode, teacher)["runs"])})
    payload["new_training_runs"] = payload["total_jobs"]
    for effect, adjusted in zip(payload["primary_effects"], holm([e["p_raw"] for e in payload["primary_effects"]])):
        effect["p_holm"] = adjusted
    return payload


def self_test() -> None:
    payload = synthetic_payload()
    validate(payload)
    normal = performance_table(payload, "normal")
    assert "HGNN" in normal and "BM25" in normal and "--" in normal
    assert "不是独立" in performance_table(payload, "matched")
    assert stats_table(payload).count(" & matched & ") == 5
    for field in ("status", "api_calls", "protected_sources_unchanged"):
        broken = copy.deepcopy(payload)
        broken[field] = {"status": "training", "api_calls": 1, "protected_sources_unchanged": False}[field]
        try:
            validate(broken)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid {field} was accepted")
    broken = copy.deepcopy(payload)
    broken["primary_effects"][0]["p_holm"] = .12345
    try:
        validate(broken)
    except ValueError:
        pass
    else:
        raise AssertionError("Incorrect Holm correction was accepted")
    assert "新增数量" in structure_table(payload)
    assert "条件性" in section_text(payload)
    budget_figure(payload, None)
    matched_figure(payload, None)
    print("Synthetic self-test passed: schema, paired effects, Holm, tables, and six figure exports; no real results read.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        build(args.source, args.output)


if __name__ == "__main__":
    main()
