"""Render the existing paired ablation results; no training or API calls.

Inputs are the two immutable 30-run summary files. Each plotted interval is
recomputed from run-aligned Accuracy differences and checked against the saved
summary. The figure describes variability conditional on the existing data,
splits, and frozen configurations; it is not an independent-test estimate.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "ablation_20261015"
SOURCES = (
    ROOT / "outputs/cora_strict_ablation_30runs/strict_ablation_summary.json",
    ROOT / "outputs/additional_strict_ablation_30runs/strict_ablation_summary.json",
)
DATASETS = (
    ("cora_text", "Cora (text)", "Cora-T"),
    ("pubmed_text", "PubMed (text)", "PubMed-T"),
    ("cora_notext", "Cora (no raw text)", "Cora-N"),
    ("citeseer_notext", "CiteSeer (no raw text)", "CiteSeer-N"),
    ("pubmed_notext", "PubMed (no raw text)", "PubMed-N"),
    ("coauthor_dblp_notext", "Coauthor-DBLP (no raw text)", "DBLP-N"),
)
VARIANTS = (
    ("hgnn", "HGNN"),
    ("random_within_edge", "Random"),
    ("shuffled_llm", "Shuffled"),
    ("direct_llm", "Direct"),
    ("uniform_weight", "Uniform"),
    ("full", "Full"),
)


def read_and_validate():
    datasets = {}
    for path in SOURCES:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        assert payload["num_runs"] == 30
        assert payload["api_called"] is False
        for dataset in payload["datasets"]:
            datasets[dataset["dataset"]] = dataset

    records = {}
    for name, _, _ in DATASETS:
        data = datasets[name]
        records[name] = {}
        ref_rows = sorted(data["variants"]["full"]["splits"], key=lambda r: r["run"])
        assert [r["run"] for r in ref_rows] == list(range(30))
        ref = np.array([r["test_accuracy"] for r in ref_rows])
        for key, _ in VARIANTS:
            variant = data["variants"][key]
            assert variant["complete_method_config"] == data["complete_method_config"]
            rows = sorted(variant["splits"], key=lambda r: r["run"])
            assert len(rows) == 30
            for full_row, row in zip(ref_rows, rows):
                for field in ("run", "data_split", "model_seed"):
                    assert full_row[field] == row[field], (name, key, field)
            values = np.array([r["test_accuracy"] for r in rows])
            aggregate = variant["aggregate"]["test_accuracy"]
            np.testing.assert_allclose(values.mean(), aggregate["mean"], rtol=0, atol=1e-10)
            np.testing.assert_allclose(values.std(ddof=0), aggregate["std"], rtol=0, atol=1e-10)
            delta = (ref - values) * 100
            ci = (0.0, 0.0) if key == "full" else stats.t.interval(
                0.95, df=len(delta) - 1, loc=delta.mean(), scale=stats.sem(delta)
            )
            saved = variant["paired_accuracy_vs_full"]
            np.testing.assert_allclose(delta.mean(), saved["mean"], rtol=0, atol=1e-9)
            np.testing.assert_allclose(ci, saved["confidence_interval_95"], rtol=0, atol=1e-9)
            records[name][key] = {
                "accuracy_mean_percent": float(values.mean() * 100),
                "accuracy_population_sd_percent": float(values.std(ddof=0) * 100),
                "full_minus_variant_pp": float(delta.mean()),
                "pointwise_t_interval_95_pp": [float(v) for v in ci],
                "added_incidences_mean": variant["aggregate"]["selected_additions"]["mean"],
            }
    return datasets, records


def make_figure(records):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })
    compact = len(DATASETS) == 2
    extended = len(VARIANTS) > 6
    controls = len(VARIANTS) - 1
    nrows = (len(DATASETS) + 1) // 2
    fig, axes = plt.subplots(nrows, 2, figsize=(7.35, (3.05 if extended else 2.65) if compact else 6.0),
                             sharex=True, squeeze=False)
    xmin, xmax = (-0.20, 0.70) if compact else (-0.48, 0.98)
    annotation_x = 0.675 if compact else 0.94
    ticks = [-0.2, 0, 0.2, 0.4] if compact else [-0.4, -0.2, 0, 0.2, 0.4, 0.6]
    if compact and extended:
        intervals = [records[name][key]["pointwise_t_interval_95_pp"]
                     for name, _, _ in DATASETS for key, _ in VARIANTS[:-1]]
        xmin = math.floor(min(-0.05, min(ci[0] for ci in intervals) - 0.03) / 0.2) * 0.2
        data_max = math.ceil(max(0.4, max(ci[1] for ci in intervals) + 0.03) / 0.2) * 0.2
        annotation_x, xmax = data_max + 0.20, data_max + 0.25
        ticks = np.arange(xmin, data_max + 0.01, 0.2)
    colors = {True: "#236C96", False: "#B15F26"}
    for i, ((name, title, _), ax) in enumerate(zip(DATASETS, axes.flat)):
        ax.axvspan(xmin, 0, facecolor="#FBF7F2", zorder=0)
        ax.axvspan(0, xmax, facecolor="#F4F8FB", zorder=0)
        ax.axvline(0, color="#5C6064", linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)
        for y, (key, _) in enumerate(VARIANTS[:-1]):
            row = records[name][key]
            mean = row["full_minus_variant_pp"]
            low, high = row["pointwise_t_interval_95_pp"]
            color = colors[mean >= 0]
            ax.errorbar(mean, y, xerr=[[mean-low], [high-mean]], fmt="o",
                        color=color, markersize=4.2, capsize=2.5,
                        elinewidth=1.1, capthick=0.85, zorder=3)
            ax.text(annotation_x, y, f"{mean:+.2f}", ha="right", va="center",
                    color="#30363B", fontsize=7.5)
        ax.set_yticks(range(controls), [label for _, label in VARIANTS[:-1]])
        ax.set_ylim(controls - 0.45, -0.65)
        ax.set_xlim(xmin, xmax)
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: "0" if abs(x) < 1e-9 else f"{x:+.1f}"))
        ax.grid(axis="x", linewidth=0.45, color="#DDE2E5", zorder=0)
        ax.tick_params(axis="y", length=0, pad=5)
        ax.tick_params(axis="x", length=2.5, color="#747C83")
        ax.spines["bottom"].set_color("#BDC5CB")
        ax.set_title(f"({chr(97 + i)}) {title}", loc="left", pad=7, fontweight="medium")
    fig.subplots_adjust(left=0.10, right=0.985, top=0.85 if compact else 0.95,
                        bottom=0.26 if compact else 0.125, hspace=0.49, wspace=0.35)
    fig.text(0.54, 0.105 if compact else 0.055,
             "Accuracy difference: Full − control (percentage points)",
             ha="center", va="center", fontsize=9)
    fig.text(0.54, 0.025 if compact else 0.018,
             "Negative: control higher    |    Positive: Full higher    ·    Pointwise 95% t intervals",
             ha="center", va="center", fontsize=7.5, color="#535C65")
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"ablation_paired_effects.{suffix}", dpi=300, facecolor="white")
    plt.close(fig)


def write_table(records):
    # Ties are marked at the displayed (two-decimal) precision.
    ranks = {}
    for name, _, _ in DATASETS:
        ranks[name] = sorted({round(records[name][key]["accuracy_mean_percent"], 2)
                              for key, _ in VARIANTS}, reverse=True)
    environment = "table" if len(DATASETS) == 2 else "table*"
    dataset_note = "" if len(DATASETS) == 2 else "DBLP-N表示Coauthor-DBLP。"
    lines = [
        "% Generated from the same paired 30-run protocol. Requires booktabs.",
        "\\begin{" + environment + "}[t]",
        "\\centering",
        "\\caption{相同训练配置下的组件消融结果（Accuracy，\\%）。}",
        "\\label{tab:ablation}",
        "\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{l" + "r" * len(DATASETS) + "}",
        "\\toprule",
        "Variant & " + " & ".join(label for _, _, label in DATASETS) + r" \\",
        "\\midrule",
    ]
    print("| Variant | " + " | ".join(label for _, _, label in DATASETS) + " |")
    print("|---|" + "---:|" * len(DATASETS))
    for key, label in VARIANTS:
        cells, markdown = [], []
        for name, _, _ in DATASETS:
            value = records[name][key]
            mean = value["accuracy_mean_percent"]
            sd = value["accuracy_population_sd_percent"]
            cell = f"{mean:.2f} \\pm {sd:.2f}"
            md = f"{mean:.2f} ± {sd:.2f}"
            if round(mean, 2) == ranks[name][0]:
                cell = "\\mathbf{" + cell + "}"
                md = "**" + md + "**"
            elif round(mean, 2) == ranks[name][1]:
                cell = "\\underline{" + cell + "}"
                md = "<u>" + md + "</u>"
            cells.append("$" + cell + "$")
            markdown.append(md)
        if key == "full":
            lines.append("\\midrule")
        lines.append(label + " & " + " & ".join(cells) + r" \\")
        print("| " + label + " | " + " | ".join(markdown) + " |")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\vspace{2pt}",
        "\\begin{minipage}{0.98\\linewidth}\\footnotesize",
        "结果为30次配对运行的均值$\\pm$标准差（ddof=0）。T/N分别表示有原始文本和无原始文本，"
        + dataset_note + "粗体和下划线分别表示最高和次高均值；并列按报告精度标记。"
        "HGNN采用与Full相同的分类器配置。所有数值均来自本次配对协议，故与主实验表的结果可能不同。",
        "\\end{minipage}",
        "\\end{" + environment + "}",
        "",
    ])
    (OUT / "ablation_table.tex").write_text("\n".join(lines), encoding="utf-8")


def main():
    global OUT, SOURCES, DATASETS, VARIANTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cora-only", action="store_true", help="Export only Cora-T and Cora-N.")
    parser.add_argument("--with-similarity", action="store_true", help="Include the completed matched-cosine Cora control.")
    args = parser.parse_args()
    if args.cora_only or args.with_similarity:
        OUT = ROOT / "paper" / "ablation_cora_20261015"
        SOURCES = SOURCES[:1]
        DATASETS = (
            ("cora_text", "Cora-T (text)", "Cora-T"),
            ("cora_notext", "Cora-N (no raw text)", "Cora-N"),
        )
    if args.with_similarity:
        OUT = ROOT / "paper" / "ablation_cora_similarity_20261015"
        SOURCES = (ROOT / "outputs/cora_similarity_matched_ablation_30runs/strict_ablation_summary.json",)
        VARIANTS = VARIANTS[:2] + (("similarity_matched", "Similarity"),) + VARIANTS[2:]
    datasets, records = read_and_validate()
    OUT.mkdir(parents=True, exist_ok=True)
    make_figure(records)
    write_table(records)
    payload = {
        "sources": [str(p.relative_to(ROOT)) for p in SOURCES],
        "num_paired_runs": 30,
        "pairing_checked": ["run", "data_split", "model_seed"],
        "statistics_checked_against_source": True,
        "historical_best_substitution": False,
        "api_calls": 0,
        "training_runs_started": 0,
        "interval_note": "Pointwise paired t intervals, conditional on existing data and configurations; no multiplicity correction.",
        "datasets": {
            key: {"artifact_id": datasets[key]["artifact_id"],
                  "config_source": datasets[key]["config_source"],
                  "records": records[key]} for key, _, _ in DATASETS
        },
    }
    (OUT / "figure_data_and_provenance.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nVerified {len(DATASETS)} datasets x {len(VARIANTS)} variants x 30 runs. Artifacts: {OUT}")


if __name__ == "__main__":
    main()
