"""Validate and render the completed independent-cosine Cora comparison.

This script never trains, reads LLM-score caches, or invokes an API. It reads
only the new comparison summary, recomputes the paired statistics, and writes
a compact manuscript fragment plus table, figure, and numerical provenance.
Historical Full scores are deliberately not substituted into this protocol.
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
from matplotlib.ticker import MaxNLocator, FuncFormatter
import numpy as np
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "outputs/cora_independent_similarity_20261015/comparison_summary.json"
DEFAULT_OUTPUT = ROOT / "paper/ablation_cora_independent_20261015"
DATASETS = (("cora_text", "Cora-T"), ("cora_notext", "Cora-N"))
METHODS = (("cosine", "Cosine-HGNN"), ("ridge", "Full"))
METRICS = ("test_accuracy", "test_macro_f1")
N_RUNS = 30


def close(actual: Any, expected: Any, context: str, atol: float = 1e-9) -> None:
    """Reject non-finite or inconsistent source statistics before any export."""
    actual_array = np.asarray(actual, dtype=np.float64)
    expected_array = np.asarray(expected, dtype=np.float64)
    if not np.all(np.isfinite(actual_array)) or not np.all(np.isfinite(expected_array)):
        raise ValueError(f"Non-finite statistic: {context}")
    np.testing.assert_allclose(actual_array, expected_array, rtol=0, atol=atol,
                               err_msg=context)


def paired_statistics(reference: np.ndarray, comparison: np.ndarray) -> dict[str, Any]:
    delta = (reference - comparison) * 100.0
    mean = float(delta.mean())
    if np.all(delta == delta[0]):
        interval = [mean, mean]
        p_value = 1.0 if mean == 0.0 else 0.0
    else:
        interval = [float(value) for value in stats.t.interval(
            0.95, len(delta) - 1, loc=mean, scale=float(stats.sem(delta))
        )]
        p_value = float(stats.ttest_rel(reference, comparison).pvalue)
    return {
        "direction": "full_minus_variant_percentage_points",
        "mean": mean,
        "std": float(delta.std(ddof=0)),
        "confidence_interval_95": interval,
        "paired_t_test_p_value_two_sided": p_value,
        "wins": int((delta > 0).sum()),
        "ties": int((delta == 0).sum()),
        "losses": int((delta < 0).sum()),
        "per_run_difference_percentage_points": [float(value) for value in delta],
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values, kind="stable")
    adjusted = np.empty(len(p_values), dtype=np.float64)
    previous = 0.0
    for rank, index in enumerate(order):
        previous = max(previous, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, previous)
    return [float(value) for value in adjusted]


def read_and_validate(source: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = json.loads(source.read_text(encoding="utf-8-sig"))
    if payload.get("api_called") is not False:
        raise ValueError("The comparison must explicitly record api_called=false.")
    if not isinstance(payload.get("protocol"), dict) or not payload["protocol"]:
        raise ValueError("Missing comparison protocol.")
    expected_protocol = {
        "cosine_reads_llm_scores": False,
        "cosine_inherits_full_weights": False,
        "cosine_inherits_full_addition_counts": False,
        "grid": [dict(addition_topk=k, addition_strength=strength)
                 for k in (1, 2, 3) for strength in (0.03, 0.1, 0.3, 1.0)],
        "ridge_alpha": {"cora_text": 0.1, "cora_notext": 3.0},
        "fixed_structure": {"addition_threshold": 0.0, "addition_probability_power": 1.0,
                            "original_threshold": 0.0, "original_strength": 0.0},
        "original_incidence_weights": 1.0,
        "new_configurations_per_method_per_dataset": 12,
        "validation_runs_per_configuration": 10,
        "validation_seed_base": 10026,
        "final_runs": 30,
        "final_seed_base": 2026,
    }
    for key, expected in expected_protocol.items():
        if payload["protocol"].get(key) != expected:
            raise ValueError(f"Protocol differs from the manuscript assumptions: {key}")
    frozen_hash = payload.get("frozen_selection_sha256")
    if payload.get("status") != "complete" or not isinstance(frozen_hash, str) or len(frozen_hash) != 64:
        raise ValueError("Require a completed summary with frozen-selection provenance.")
    datasets = {row["dataset"]: row for row in payload["datasets"]}
    if len(datasets) != len(payload["datasets"]):
        raise ValueError("Duplicate dataset rows.")
    expected_names = {name for name, _ in DATASETS}
    if set(datasets) != expected_names:
        raise ValueError(f"Expected exactly {sorted(expected_names)}, got {sorted(datasets)}")

    records: dict[str, Any] = {}
    for name, label in DATASETS:
        dataset = datasets[name]
        methods: dict[str, Any] = {}
        arrays: dict[str, dict[str, np.ndarray]] = {}
        rows_by_method: dict[str, list[dict[str, Any]]] = {}
        for key, method_label in METHODS:
            method = dataset["methods"][key]
            if not method.get("selected_config"):
                raise ValueError(f"Missing frozen selected_config: {name}/{key}")
            selection = method["selection"]
            grid_index = selection["grid_index"]
            if not isinstance(grid_index, int) or not 0 <= grid_index < 12:
                raise ValueError(f"Invalid selected grid index: {name}/{key}")
            expected_config = dict(
                payload["protocol"]["backbones"][name],
                **expected_protocol["fixed_structure"],
                **expected_protocol["grid"][grid_index],
            )
            for field, value in expected_config.items():
                if method["selected_config"].get(field) != value:
                    raise ValueError(f"Selected configuration/protocol mismatch: {name}/{key}/{field}")
            for metric in ("mean_val_accuracy", "mean_val_macro_f1"):
                value = float(selection[metric])
                if not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(f"Invalid selection statistic: {name}/{key}/{metric}")
            rows = sorted(method["splits"], key=lambda row: row["run"])
            if [row["run"] for row in rows] != list(range(N_RUNS)):
                raise ValueError(f"Expected each run exactly once: {name}/{key}")
            rows_by_method[key] = rows
            for row in rows:
                if row.get("frozen_selection_sha256") != frozen_hash:
                    raise ValueError(f"Frozen-selection hash mismatch: {name}/{key}/{row['run']}")
                if row["model_seed"] != 2026 + row["run"]:
                    raise ValueError(f"Unexpected model seed: {name}/{key}/{row['run']}")
                if row["data_split"] != row["run"] % 10:
                    raise ValueError(f"Unexpected split index: {name}/{key}/{row['run']}")
            arrays[key] = {}
            aggregate = {}
            for metric in METRICS:
                values = np.asarray([row[metric] for row in rows], dtype=np.float64)
                if not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 1)):
                    raise ValueError(f"Invalid metric value: {name}/{key}/{metric}")
                arrays[key][metric] = values
                aggregate[metric] = {
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=0)),
                    "mean_percent": float(values.mean() * 100),
                    "population_sd_percent": float(values.std(ddof=0) * 100),
                }
                for field in ("mean", "std"):
                    close(aggregate[metric][field], method["aggregate"][metric][field],
                          f"{name}/{key}/{metric}/{field}", atol=1e-10)
            methods[key] = {
                "label": method_label,
                "selected_config": method["selected_config"],
                "selection": selection,
                "aggregate": aggregate,
                "splits": rows,
            }

        for full_row, cosine_row in zip(rows_by_method["ridge"], rows_by_method["cosine"]):
            for field in ("run", "data_split", "model_seed"):
                if full_row[field] != cosine_row[field]:
                    raise ValueError(f"Pairing mismatch: {name}/{field}")

        paired = paired_statistics(arrays["ridge"]["test_accuracy"],
                                   arrays["cosine"]["test_accuracy"])
        saved = dataset["paired_full_minus_cosine"]
        if saved["direction"] != paired["direction"]:
            raise ValueError(f"Paired-effect direction mismatch: {name}")
        for field in ("mean", "std", "confidence_interval_95",
                      "paired_t_test_p_value_two_sided", "wins", "ties", "losses"):
            close(paired[field], saved[field], f"{name}/paired/{field}")
        records[name] = {"label": label, "methods": methods, "paired": paired}

    adjusted = holm_adjust([
        records[name]["paired"]["paired_t_test_p_value_two_sided"] for name, _ in DATASETS
    ])
    for (name, _), value in zip(DATASETS, adjusted):
        close(value, datasets[name]["paired_full_minus_cosine"]["p_value_holm_two_datasets"],
              f"{name}/Holm-adjusted p-value")
        records[name]["paired"]["p_value_holm_two_datasets"] = value
    return payload, records


def table_cell(record: dict[str, Any], key: str) -> tuple[str, str]:
    mean = record["methods"][key]["aggregate"]["test_accuracy"]["mean_percent"]
    std = record["methods"][key]["aggregate"]["test_accuracy"]["population_sd_percent"]
    ranks = sorted({record["methods"][method]["aggregate"]["test_accuracy"]["mean"]
                    for method, _ in METHODS}, reverse=True)
    precise_mean = record["methods"][key]["aggregate"]["test_accuracy"]["mean"]
    tex = f"{mean:.2f} \\pm {std:.2f}"
    markdown = f"{mean:.2f} ± {std:.2f}"
    if precise_mean == ranks[0]:
        tex, markdown = "\\mathbf{" + tex + "}", "**" + markdown + "**"
    elif len(ranks) > 1 and precise_mean == ranks[1]:
        tex, markdown = "\\underline{" + tex + "}", "<u>" + markdown + "</u>"
    return "$" + tex + "$", markdown


def write_table(records: dict[str, Any], output: Path) -> None:
    lines = [
        "% Generated only from the new independent-control protocol. Requires booktabs.",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{等预算结构搜索下的独立相似度对照（Accuracy，\%）。}",
        r"\label{tab:independent-cosine}",
        r"\small",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Method & Cora-T & Cora-N \\",
        r"\midrule",
    ]
    print("| Method | Cora-T | Cora-N |")
    print("|---|---:|---:|")
    for key, label in METHODS:
        cells = [table_cell(records[name], key) for name, _ in DATASETS]
        lines.append(label + " & " + " & ".join(cell[0] for cell in cells) + r" \\")
        print("| " + label + " | " + " | ".join(cell[1] for cell in cells) + " |")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\vspace{2pt}",
        r"\begin{minipage}{0.98\linewidth}\footnotesize",
        "报告30次配对运行的均值$\\pm$总体标准差（ddof=0）。T/N分别表示有原始文本和无原始文本。"
        "粗体和下划线分别表示最优和次优均值，按未舍入均值排序；数值相等时并列标记。"
        "两方法均使用本次12组结构配置的验证集选参结果，不混入历史最佳测试数值。"
        "等预算仅指本次结构搜索；共享骨干配置沿用历史设置，测试数据并非此前未接触的独立留出集。",
        r"\end{minipage}",
        r"\end{table}",
        "",
    ])
    (output / "table.tex").write_text("\n".join(lines), encoding="utf-8")


def make_figure(records: dict[str, Any], output: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })
    intervals = [records[name]["paired"]["confidence_interval_95"] for name, _ in DATASETS]
    low = min(0.0, min(interval[0] for interval in intervals))
    high = max(0.0, max(interval[1] for interval in intervals))
    span = max(high - low, 0.08)
    xmin, xmax = low - 0.13 * span, high + 0.13 * span
    fig, ax = plt.subplots(figsize=(3.55, 2.15))
    ax.axvspan(xmin, 0, color="#FBF7F2", zorder=0)
    ax.axvspan(0, xmax, color="#F4F8FB", zorder=0)
    ax.axvline(0, color="#626970", linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)
    for y, (name, _) in enumerate(DATASETS):
        paired = records[name]["paired"]
        mean = paired["mean"]
        lower, upper = paired["confidence_interval_95"]
        color = "#236C96" if mean >= 0 else "#B15F26"
        ax.errorbar(mean, y, xerr=[[max(0.0, mean - lower)], [max(0.0, upper - mean)]],
                    fmt="o", markersize=4.5, color=color, capsize=3,
                    elinewidth=1.2, capthick=0.9, zorder=3)
        ax.text(0.5, y - 0.32, f"{mean:+.3f} [{lower:+.3f}, {upper:+.3f}]",
                transform=ax.get_yaxis_transform(), ha="center", va="bottom",
                fontsize=6.5, color="#38434B")
    ax.set_yticks(range(len(DATASETS)), [label for _, label in DATASETS])
    ax.set_ylim(1.60, -0.80)
    ax.set_xlim(xmin, xmax)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    tick_precision = 3 if xmax - xmin < 0.05 else 2
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda value, _: "0" if abs(value) < 1e-12 else f"{value:+.{tick_precision}f}"
    ))
    ax.grid(axis="x", color="#DDE2E5", linewidth=0.45, zorder=0)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.tick_params(axis="x", length=2.5, color="#747C83")
    ax.spines["bottom"].set_color("#BDC5CB")
    ax.set_title("Independent cosine control (30 paired runs)", loc="left", pad=7)
    ax.set_xlabel("Accuracy difference: Full − Cosine (pp)", labelpad=7)
    fig.subplots_adjust(left=0.19, right=0.975, top=0.82, bottom=0.29)
    fig.text(0.58, 0.045, "Pointwise 95% t intervals; positive favors Full",
             ha="center", fontsize=6.6, color="#535C65")
    for suffix in ("pdf", "png", "svg"):
        fig.savefig(output / f"paired_effects.{suffix}", dpi=300, facecolor="white")
    plt.close(fig)


def p_tex(value: float) -> str:
    return r"<0.001" if value < 0.001 else f"={value:.3f}"


def write_section(records: dict[str, Any], output: Path) -> None:
    results = []
    positives, negatives, inconclusive = [], [], []
    for name, label in DATASETS:
        record = records[name]
        full = record["methods"]["ridge"]["aggregate"]["test_accuracy"]["mean_percent"]
        cosine = record["methods"]["cosine"]["aggregate"]["test_accuracy"]["mean_percent"]
        paired = record["paired"]
        difference = paired["mean"]
        lower, upper = paired["confidence_interval_95"]
        p_value = paired["p_value_holm_two_datasets"]
        results.append(
            f"{label}上Full和Cosine-HGNN分别为{full:.2f}\\%和{cosine:.2f}\\%，"
            f"差值为{difference:+.3f}个百分点"
            f"（逐项95\\%配对区间$[{lower:.3f},{upper:.3f}]$，"
            f"Holm校正后$p{p_tex(p_value)}$）"
        )
        if p_value < 0.05 and difference > 0:
            positives.append(label)
        elif p_value < 0.05 and difference < 0:
            negatives.append(label)
        else:
            inconclusive.append(label)
    conclusion = []
    if positives:
        conclusion.append("在" + "和".join(positives)
                          + "的本次设置中，蒸馏评分相对于独立余弦构图取得了统计上可区分的增益")
    if negatives:
        conclusion.append("在" + "和".join(negatives)
                          + "上，独立余弦对照的表现更高，当前结果不支持蒸馏评分的优势")
    if inconclusive:
        conclusion.append("在" + "和".join(inconclusive)
                          + "上，当前固定骨干与搜索范围内的结果尚不足以确认蒸馏评分相对于独立相似度构图的统计优势，"
                          + "但未达到显著性也不意味着两种方法等价")
    try:
        prefix = output.relative_to(ROOT).as_posix()
    except ValueError:
        prefix = output.as_posix()
    section = [
        "% Generated manuscript fragment; requires Chinese support, amsmath, booktabs, graphicx.",
        "% Compile from the repository root, or adjust the input paths below.",
        r"\subsection{独立相似度对照}",
        "",
        "为检验蒸馏评分相对于特征相似度构图的额外作用，我们补充独立的Cosine-HGNN对照。"
        "在相同候选集合中，该对照仅使用节点表示$z_v$与超边质心$c_e$的余弦相似度"
        "$s_{ve}=\\max\\{0,\\cos(z_v,c_e)\\}$，不读取大模型评分，也不继承Full的关联数量或权重：",
        r"\begin{equation}",
        r"w_{ve}=\begin{cases}",
        r"1,&(v,e)\in\mathcal I_0,\\",
        r"\alpha s_{ve},&v\in\mathrm{TopK}_e(s),\\",
        r"0,&\text{otherwise},",
        r"\end{cases}",
        r"\label{eq:independent-cosine}",
        r"\end{equation}",
        "其中$\\mathcal I_0$为原始关联集合，$\\alpha$控制新增关联的权重强度，"
        "$\\mathrm{TopK}_e$仅在超边$e$的非原始候选关联中选择。",
        "",
        "两方法共享固定HGNN骨干，均在预先规定的12组结构配置中依据10次验证运行选择参数，"
        "冻结配置后进行30次配对评估。Cora-T使用10个划分、每划分3次初始化，"
        "Cora-N使用同一官方划分上的30次初始化。本实验未新增API调用；"
        "Full仅复用缓存评分，预算对齐仅针对本次结构搜索。",
        "",
        "如表~\\ref{tab:independent-cosine}所示，" + "；".join(results) + "。"
        + "；".join(conclusion) + "。",
        "",
        "\\input{" + prefix + "/table.tex}",
        "",
        r"\begin{figure}[t]",
        r"\centering",
        "\\includegraphics[width=\\linewidth]{" + prefix + "/paired_effects.pdf}",
        "\\caption{独立余弦对照的配对Accuracy差值。圆点为"
        "$\\mathrm{Acc}_{\\mathrm{Full}}-\\mathrm{Acc}_{\\mathrm{Cosine}}$的30次运行均值，"
        "横线为未经多重比较校正的逐项95\\%配对$t$区间；正值表示Full更高。"
        "正文的$p$值对两个数据集的比较进行Holm校正。}",
        r"\label{fig:independent-cosine}",
        r"\end{figure}",
        "",
    ]
    (output / "section_zh.tex").write_text("\n".join(section), encoding="utf-8")
    protocol_note = [
        "% Optional reproducibility/appendix note; not automatically included in section_zh.tex.",
        r"\paragraph{独立相似度对照的复现协议。}",
        "新增结构搜索空间为$k\\in\\{1,2,3\\}$与"
        "$\\alpha\\in\\{0.03,0.1,0.3,1.0\\}$的笛卡尔积，共12组配置；"
        "评分阈值固定为0，权重指数固定为1，原始关联权重固定为1。"
        "每组配置使用种子10026--10035对应的10次验证运行，按平均验证Accuracy选择，"
        "并依次以平均验证Macro-F1与较早的网格序号打破并列。所有四组"
        "数据集--方法的配置均冻结后，再使用种子2026--2055进行30次配对测试。"
        "各次训练按验证Accuracy、其次按验证Macro-F1选择检查点。",
        "",
        "Cosine-HGNN仅读取预生成候选产物中的余弦特征，并为数值稳定性将其截断至$[0,1]$；"
        "其评分分支不读取大模型缓存，不继承Full的新增关联数量或权重。"
        "Full仅复用400条已缓存的大模型评分；其岭回归正则系数在Cora-T和Cora-N上"
        "分别固定为0.1和3.0。两方法共享的HGNN训练超参数沿用此前严格配对实验中的冻结设置。"
        "因此，本实验控制的是固定骨干下的新增结构搜索预算，不能视为历史累计调参预算相等。",
        "",
        "本表与此前固定Full配置的组件消融采用不同的选参协议，不能替换此前表格中的Full"
        "数值后与旧对照混列。既有Cora测试集已用于此前实验，并非新的未接触留出集。"
        "配对$t$区间描述既定数据与设置下的运行差异，不直接支持跨数据集泛化结论。"
        "正文的双侧配对检验对两个数据集采用Holm校正，图中展示未经校正的逐项95\\%区间。",
        "",
    ]
    (output / "protocol_note.tex").write_text("\n".join(protocol_note), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--validate-only", action="store_true",
                        help="Validate summary statistics without writing artifacts.")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output_dir.resolve()
    payload, records = read_and_validate(source)
    if args.validate_only:
        print("Validated two datasets, two methods, 30 paired runs, and Holm-adjusted p-values.")
        return
    output.mkdir(parents=True, exist_ok=True)
    write_table(records, output)
    make_figure(records, output)
    write_section(records, output)
    provenance = {
        "source": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "protocol": payload["protocol"],
        "api_called": False,
        "training_runs_started_by_exporter": 0,
        "num_paired_runs_per_dataset": N_RUNS,
        "pairing_verified": ["run", "data_split", "model_seed"],
        "statistics_recomputed_and_verified": [
            "Accuracy and macro-F1 means and population standard deviations",
            "paired Accuracy differences and pointwise 95% t intervals",
            "two-sided paired t-test p-values",
            "Holm adjustment across the two dataset comparisons",
        ],
        "ranking_rule": "Unrounded mean; exactly equal means share the same rank.",
        "historical_best_substitution": False,
        "scope_note": (
            "Equal budget means only the new 12-configuration structural search. Shared backbone "
            "settings were historically selected, and these are not previously untouched test data. "
            "Intervals describe run variability conditional on the existing data and settings."
        ),
        "datasets": records,
    }
    (output / "evidence.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"\nVerified 2 datasets x 2 methods x 30 paired runs. Artifacts: {output}")


if __name__ == "__main__":
    main()
