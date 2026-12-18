"""Official PubMed without raw text: numeric-evidence LLM + ridge + HGNN.

This is a separate experiment from the title-and-abstract PubMed run.  It
uses only DeepHypergraph's numeric Planetoid files, its fixed 60/500/1000
train/validation/test masks, and one-hop citation-neighbourhood hyperedges.
The same official masks are repeated for ten random initializations, not ten
independent data splits.  The 500 numeric features are bag-of-words-derived;
"no text" here means no raw title, abstract, or text embedding is consumed.

The 400 numeric relation judgments must be collected separately.  In
particular, judgments from the earlier text PubMed experiment are invalid for
this artifact.  ``query`` is deliberately a manual command; prepare,
baseline, and compare never call an external LLM API.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmHG import coauthor_dblp_notext_llm_sr_hgnn as dblp  # noqa: E402
from llmHG import cora_notext_llm_sr_hgnn as no_text  # noqa: E402
from llmHG import cora_text_llm_sr_hgnn as core  # noqa: E402
from llmHG import citeseer_notext_llm_sr_hgnn as citeseer  # noqa: E402


SOURCE_DIR = Path.home() / ".dhg" / "datasets" / "pubmed"
OUTPUT_DIR = ROOT / "outputs" / "pubmed_notext_llm_sr_hgnn"
ARTIFACT = OUTPUT_DIR / "pubmed_notext_artifact.pt"
TASKS = OUTPUT_DIR / "pubmed_notext_llm_tasks.jsonl"
LLM_RESULTS = OUTPUT_DIR / "pubmed_notext_llm_results.jsonl"
AUDIT = OUTPUT_DIR / "pubmed_notext_input_audit.json"
CLASSIFICATION = OUTPUT_DIR / "dataset_classification.json"
BASELINE = OUTPUT_DIR / "pubmed_notext_hgnn_baseline.json"
COMPARISON = OUTPUT_DIR / "pubmed_notext_comparison.json"
CHECKPOINTS = OUTPUT_DIR / "checkpoints"

DATASET = "pubmed_official_no_raw_text"
RELATION_FEATURE_NAMES = no_text.RELATION_FEATURE_NAMES
STRUCTURE_ONLY_INSTRUCTIONS = no_text.STRUCTURE_ONLY_INSTRUCTIONS

# Frozen *before* inspecting any PubMed no-text test metric.  These are the
# CiteSeer no-raw-text validation-selected settings already transferred to DBLP.
FROZEN_TRANSFER_CONFIG: Dict[str, Any] = dict(dblp.FROZEN_TRANSFER_CONFIG)
FROZEN_CONFIG_SOURCE = (
    ROOT / "outputs" / "citeseer_notext_llm_sr_hgnn"
    / "tuning_validation_plus_2pp_96h" / "best_parameters.json"
)


def _mask_hash(mask: torch.Tensor) -> str:
    return hashlib.sha256(mask.to(torch.uint8).numpy().tobytes()).hexdigest()


def load_official_masks(
    source_dir: Path, labels: torch.Tensor, num_runs: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[Dict[str, Any]]]:
    if not 1 <= num_runs <= 10:
        raise ValueError("--num-runs must be in [1, 10].")
    paths = [source_dir / f"{name}_mask.pkl" for name in ("train", "val", "test")]
    train, validation, test = (
        torch.as_tensor(no_text.load_pickle(path), dtype=torch.bool).view(-1)
        for path in paths
    )
    n = int(labels.numel())
    if any(mask.numel() != n for mask in (train, validation, test)):
        raise ValueError("Official PubMed mask length does not match the node count.")
    counts = tuple(int(mask.sum()) for mask in (train, validation, test))
    if counts != (60, 500, 1000):
        raise ValueError(f"Expected PubMed 60/500/1000 masks, found {counts}.")
    if bool(((train & validation) | (train & test) | (validation & test)).any()):
        raise ValueError("Official PubMed train/validation/test masks overlap.")
    class_counts = torch.bincount(labels[train], minlength=3).tolist()
    if class_counts != [20, 20, 20]:
        raise ValueError(f"Expected 20 PubMed training nodes per class: {class_counts}")
    summary = {
        "official_split_reused_for_each_random_initialization": True,
        "train": 60,
        "validation": 500,
        "test": 1000,
        "unused": n - 1560,
        "train_class_counts": class_counts,
        "train_mask_sha256": _mask_hash(train),
        "val_mask_sha256": _mask_hash(validation),
        "test_mask_sha256": _mask_hash(test),
    }
    return (
        train.unsqueeze(0).repeat(num_runs, 1),
        validation.unsqueeze(0).repeat(num_runs, 1),
        test.unsqueeze(0).repeat(num_runs, 1),
        [dict(summary, run=run, model_seed=2026 + run) for run in range(num_runs)],
    )


def prepare(args: argparse.Namespace) -> None:
    core.set_seed(args.seed)
    source = Path(args.source_dir).resolve()
    names = (
        "features.pkl", "labels.pkl", "edge_list.pkl",
        "train_mask.pkl", "val_mask.pkl", "test_mask.pkl",
    )
    paths = {name: source / name for name in names}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing DeepHypergraph PubMed numeric files: {missing}")

    features = no_text.l1_normalize_rows(
        no_text.dense_float_features(no_text.load_pickle(paths["features.pkl"]))
    )
    labels = torch.as_tensor(no_text.load_pickle(paths["labels.pkl"]), dtype=torch.long).view(-1)
    edge_list = no_text.load_pickle(paths["edge_list.pkl"])
    if tuple(features.shape) != (19717, 500) or labels.numel() != 19717:
        raise ValueError(f"Unexpected PubMed feature/label shape: {tuple(features.shape)}")
    if not bool(torch.isfinite(features).all()) or (int(labels.min()), int(labels.max())) != (0, 2):
        raise ValueError("PubMed numeric features or labels are invalid.")
    if len(edge_list) != 88676:
        raise ValueError(f"Expected 88,676 PubMed citation entries, found {len(edge_list)}.")
    members = no_text.citation_graph_to_paper_hyperedges(edge_list, len(features))
    if len(members) != 19711:
        raise ValueError(f"Expected 19,711 unique one-hop hyperedges, found {len(members)}.")
    if len({node for edge in members for node in edge}) != len(features):
        raise ValueError("PubMed one-hop hypergraph does not cover every node.")
    original_v, original_e = core.flatten_members(members)
    if original_v.numel() != 108345:
        raise ValueError(f"Expected 108,345 PubMed incidences, found {original_v.numel()}.")
    train_masks, val_masks, test_masks, split_summary = load_official_masks(
        source, labels, args.num_runs
    )

    embedding = core.projection_for_retrieval(features, args.candidate_dim, args.seed)
    stats = core.edge_statistics(embedding, members, original_v, original_e)
    device = dblp.retrieval_device(args.retrieval_device)
    block_mib = len(features) * min(args.retrieval_block_size, len(members)) * 4 / 2**20
    print(f"retrieval_device={device} max_score_block_mib={block_mib:.1f}", flush=True)
    candidate_v, candidate_e, candidate_original = dblp.build_candidate_pairs_bounded(
        embedding, members, stats["centroid"], original_v, original_e,
        topk=args.candidate_topk, block_size=args.retrieval_block_size, device=device,
    )
    learned, raw, _ = core.relation_features(
        embedding, candidate_v, candidate_e, candidate_original, stats
    )
    sampled = core.balanced_sample(candidate_original, args.llm_budget, args.seed)
    hashes = {str(path.resolve()): no_text.sha256_file(path) for path in paths.values()}
    identity = {
        "dataset": DATASET,
        "source_hashes": hashes,
        "candidate_topk": int(args.candidate_topk),
        "candidate_dim": int(args.candidate_dim),
        "llm_budget": int(args.llm_budget),
        "num_runs": int(args.num_runs),
        "seed": int(args.seed),
        "candidate_sha256": hashlib.sha256(
            candidate_v.numpy().tobytes() + candidate_e.numpy().tobytes()
        ).hexdigest(),
    }
    artifact_id = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode("utf-8")
    ).hexdigest()[:20]
    input_contract = {
        "dataset_text_category": "no_raw_text",
        "uses_title": False,
        "uses_abstract": False,
        "uses_raw_text": False,
        "uses_precomputed_text_embedding": False,
        "uses_standard_numeric_node_features": True,
        "numeric_feature_provenance": "official 500-D PubMed bag-of-words numeric matrix",
        "feature_normalization": "row-wise L1, as in DeepHypergraph citation datasets",
        "hypergraph_source": "official citation graph one-hop neighbourhoods",
        "llm_evidence": "six anonymous numeric node-hyperedge statistics",
    }
    parameter_protocol = {
        "selection": "frozen transfer from CiteSeer no-raw-text validation search",
        "source": str(FROZEN_CONFIG_SOURCE.resolve()),
        "frozen_config": FROZEN_TRANSFER_CONFIG,
        "no_tuning_on_pubmed_test_set": True,
        "checkpoint_selection": "validation accuracy then validation macro-F1",
        "test_usage": "once after checkpoint selection per run",
    }
    artifact = {
        "version": 1,
        "artifact_id": artifact_id,
        "dataset": DATASET,
        "dataset_text_category": "no_raw_text",
        "source_path": str(source),
        "source_hashes": hashes,
        "features": features,
        "labels": labels,
        "train_masks": train_masks,
        "val_masks": val_masks,
        "test_masks": test_masks,
        "num_classes": 3,
        "num_nodes": len(features),
        "num_hyperedges": len(members),
        "original_v": original_v,
        "original_e": original_e,
        "candidate_v": candidate_v,
        "candidate_e": candidate_e,
        "candidate_original": candidate_original,
        "relation_features": learned,
        "sampled_candidate_indices": sampled,
        "relation_feature_names": RELATION_FEATURE_NAMES,
        "seed": int(args.seed),
        "candidate_topk": int(args.candidate_topk),
        "text_source": None,
        "input_contract": input_contract,
        "split_protocol": {
            "source": "DeepHypergraph official PubMed Planetoid masks",
            "train": 60, "validation": 500, "test": 1000,
            "unused": 18157,
            "random_initializations": int(args.num_runs),
            "same_official_masks_each_run": True,
            "runs": split_summary,
        },
        "paper_protocol": {
            "dataset": "Planetoid PubMed",
            "nodes": 19717, "numeric_features": 500, "classes": 3,
            "raw_citation_entries": len(edge_list),
            "unique_one_hop_hyperedges_after_merge": len(members),
            "incidences": int(original_v.numel()),
            "all_nodes_covered": True,
        },
        "parameter_protocol": parameter_protocol,
    }
    tasks = [
        {
            "artifact_id": artifact_id,
            "sample_id": sample_id,
            "candidate_index": int(candidate_index),
            "node_id": int(candidate_v[candidate_index]),
            "hyperedge_id": int(candidate_e[candidate_index]),
            "is_original_incidence": bool(candidate_original[candidate_index] > 0.5),
            "evidence": no_text.build_numeric_evidence(raw, int(candidate_index)),
        }
        for sample_id, candidate_index in enumerate(sampled.tolist())
    ]
    task_audit = no_text.task_audit(tasks)
    if not task_audit["passed"]:
        raise RuntimeError(f"No-text task audit failed: {task_audit['violations'][:5]}")
    output = Path(args.artifact)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, output)
    core.write_jsonl(Path(args.tasks), tasks)
    no_text.json_dump(Path(args.audit), {
        "artifact_id": artifact_id,
        "status": "passed",
        "protocol": "official PubMed without raw natural-language input",
        "allowed_files_read_by_prepare": list(hashes),
        "explicitly_excluded_inputs": [
            "node titles, abstracts, vocabulary strings, and pretrained text embeddings",
            "labels or mask membership in candidate retrieval, numeric evidence, and LLM prompts",
            "earlier PubMed title-and-abstract LLM judgments",
        ],
        "input_contract": input_contract,
        "task_audit": task_audit,
        "shape": {
            "nodes": len(features), "numeric_features": 500, "classes": 3,
            "hyperedges": len(members),
            "original_incidences": int(original_v.numel()),
            "candidate_additions": int((candidate_original <= 0.5).sum()),
        },
        "split_summary": split_summary,
    })
    no_text.json_dump(Path(args.classification), {
        "dataset": "pubmed",
        "classification": "without_raw_node_text",
        "feature_note": "500 numeric dimensions derive from bag-of-words",
        "artifact_id": artifact_id,
        "source": str(source),
    })
    print(f"Prepared {DATASET} artifact_id={artifact_id}")
    print(f"nodes=19717 features=500 hyperedges={len(members)} "
          f"incidences={original_v.numel()} additions={int((candidate_original <= 0.5).sum())}")
    print(f"official masks=60/500/1000 repeated {args.num_runs} random initializations")
    print(f"llm_tasks={len(tasks)} raw_text_fields_used=0")
    print(f"artifact={output.resolve()}")
    print(f"tasks={Path(args.tasks).resolve()}")


def verify_audit(artifact_path: Path, tasks_path: Path, audit_path: Path) -> Dict[str, Any]:
    report = no_text.verify_audit(artifact_path, tasks_path, audit_path)
    artifact = report["artifact"]
    if artifact.get("dataset") != DATASET or artifact.get("dataset_text_category") != "no_raw_text":
        raise RuntimeError("Unexpected PubMed no-text artifact identity.")
    runs = artifact["split_protocol"]["runs"]
    for run, summary in enumerate(runs):
        for field, name in (("train_masks", "train"), ("val_masks", "val"), ("test_masks", "test")):
            if _mask_hash(artifact[field][run]) != summary[f"{name}_mask_sha256"]:
                raise RuntimeError(f"PubMed {field} changed in run {run}.")
    return report


def audit_command(args: argparse.Namespace) -> None:
    report = verify_audit(Path(args.artifact), Path(args.tasks), Path(args.audit))
    print(json.dumps({
        "status": "passed",
        "artifact_id": report["artifact"]["artifact_id"],
        "task_count": len(report["tasks"]),
        "random_initializations": len(report["artifact"]["split_protocol"]["runs"]),
    }, ensure_ascii=False, indent=2))


def query(args: argparse.Namespace) -> None:
    verify_audit(Path(args.artifact), Path(args.tasks), Path(args.audit))
    core.LLM_INSTRUCTIONS = STRUCTURE_ONLY_INSTRUCTIONS
    core.query(args)


def training_config(args: argparse.Namespace, count: int) -> Dict[str, Any]:
    return {
        "hidden_channels": int(args.hidden_channels),
        "dropout": float(args.dropout),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "epochs": int(args.epochs),
        "patience": int(args.patience),
        "normalization": str(args.normalization),
        "seed": int(args.seed),
        "num_splits": int(count),
    }


def training_protocol(count: int) -> Dict[str, Any]:
    return {
        "runs": int(count),
        "train_validation_test_per_run": [60, 500, 1000],
        "same_official_split_different_random_initialization": True,
        "checkpoint_selection": "validation_accuracy_then_macro_f1",
        "test_usage": "once_after_checkpoint_selection_per_run",
    }


def baseline(args: argparse.Namespace) -> None:
    verify_audit(Path(args.artifact), Path(args.tasks), Path(args.audit))
    artifact = core.load_training_artifact(args.artifact)
    count = core.selected_split_count(artifact, args.num_splits)
    config = training_config(args, count)
    rows = citeseer.train_accuracy_selected_rows(
        artifact, artifact["candidate_original"].float(), config,
        core.resolve_device(args.device), args.checkpoint_dir, "baseline",
    )
    payload = {
        "artifact_id": artifact["artifact_id"],
        "dataset": DATASET,
        "dataset_text_category": "no_raw_text",
        "method": "HGNN_original_structure",
        "training_protocol": training_protocol(count),
        "training_parameters": config,
        "input_contract": artifact["input_contract"],
        "split_protocol": artifact["split_protocol"],
        "parameter_protocol": artifact["parameter_protocol"],
        "splits": rows,
        "aggregate": citeseer.metric_aggregate(rows),
    }
    no_text.json_dump(Path(args.output), payload)
    print(json.dumps(payload["aggregate"], ensure_ascii=False, indent=2))
    print(f"baseline_results={Path(args.output).resolve()}")


def compare(args: argparse.Namespace) -> None:
    verify_audit(Path(args.artifact), Path(args.tasks), Path(args.audit))
    if not args.allow_partial_llm:
        no_text.ensure_complete_llm_results(Path(args.tasks), Path(args.llm_results))
    core.RELATION_FEATURE_NAMES = RELATION_FEATURE_NAMES
    artifact = core.load_training_artifact(args.artifact)
    llm_idx, llm_targets, llm_summary = core.load_llm_targets(
        Path(args.llm_results), artifact
    )
    probabilities, student_summary, student_state = core.fit_structure_student(
        artifact["relation_features"], llm_idx, llm_targets,
        alpha=args.ridge_alpha, cv_folds=args.student_cv_folds, seed=args.seed,
    )
    proposed_weight, structure_summary = dblp.build_incidence_weights_bounded(
        artifact["candidate_v"], artifact["candidate_e"],
        artifact["candidate_original"], probabilities,
        int(artifact["num_hyperedges"]),
        topk=args.addition_topk, threshold=args.addition_threshold,
        strength=args.addition_strength,
        original_threshold=args.original_threshold,
        original_strength=args.original_strength,
        addition_probability_power=args.addition_probability_power,
    )
    count = core.selected_split_count(artifact, args.num_splits)
    classifier_config = training_config(args, count)
    config = dict(classifier_config)
    config.update({
        "ridge_alpha": float(args.ridge_alpha),
        "addition_threshold": float(args.addition_threshold),
        "addition_strength": float(args.addition_strength),
        "addition_topk": int(args.addition_topk),
        "addition_probability_power": float(args.addition_probability_power),
        "original_threshold": float(args.original_threshold),
        "original_strength": float(args.original_strength),
    })
    core.save_checkpoint(
        args.checkpoint_dir, "ridge_structure_student", student_state,
        {
            "artifact_id": artifact["artifact_id"],
            "student_summary": student_summary,
            "structure_summary": structure_summary,
            "predicted_probability": probabilities,
            "incidence_weight": proposed_weight,
        },
    )
    baseline_path = Path(args.baseline_results)
    previous = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.is_file() else {}
    reusable = (
        previous.get("artifact_id") == artifact["artifact_id"]
        and previous.get("method") == "HGNN_original_structure"
        and previous.get("training_parameters") == classifier_config
        and len(previous.get("splits", [])) == count
    )
    device = core.resolve_device(args.device)
    if reusable:
        baseline_rows = previous["splits"]
        print(f"Reusing paired HGNN baseline: {baseline_path.resolve()}")
    else:
        baseline_rows = citeseer.train_accuracy_selected_rows(
            artifact, artifact["candidate_original"].float(), classifier_config,
            device, args.checkpoint_dir, "baseline",
        )
    proposed_rows = citeseer.train_accuracy_selected_rows(
        artifact, proposed_weight, classifier_config, device,
        args.checkpoint_dir, "proposed", structure_summary,
    )
    paired = [
        {
            "split": int(new["split"]),
            "accuracy_delta": float(new["test_accuracy"]) - float(base["test_accuracy"]),
            "macro_f1_delta": float(new["test_macro_f1"]) - float(base["test_macro_f1"]),
        }
        for base, new in zip(baseline_rows, proposed_rows)
    ]
    payload = {
        "artifact_id": artifact["artifact_id"],
        "dataset": DATASET,
        "dataset_text_category": "no_raw_text",
        "text_source": None,
        "input_contract": artifact["input_contract"],
        "split_protocol": artifact["split_protocol"],
        "parameter_protocol": artifact["parameter_protocol"],
        "training_protocol": {
            **training_protocol(count),
            "same_seed_and_classifier_config_for_baseline_and_proposed": True,
        },
        "paired_baseline_reused": reusable,
        "paired_baseline_source": str(baseline_path.resolve()) if reusable else None,
        "llm": llm_summary,
        "structure_student": student_summary,
        "structure_policy": structure_summary,
        "training_parameters": config,
        "baseline": {
            "method": "HGNN_original_structure",
            "splits": baseline_rows,
            "aggregate": citeseer.metric_aggregate(baseline_rows),
        },
        "proposed": {
            "method": "numeric_evidence_LLM_ridge_HGNN_CiteSeer_validation_transfer",
            "splits": proposed_rows,
            "aggregate": citeseer.metric_aggregate(proposed_rows),
        },
        "paired_delta_proposed_minus_baseline": {
            "splits": paired,
            "aggregate": {
                "accuracy": core.aggregate(paired, "accuracy_delta"),
                "macro_f1": core.aggregate(paired, "macro_f1_delta"),
            },
        },
    }
    no_text.json_dump(Path(args.output), payload)
    print(json.dumps(payload["baseline"]["aggregate"], ensure_ascii=False, indent=2))
    print(json.dumps(payload["proposed"]["aggregate"], ensure_ascii=False, indent=2))
    print(f"comparison_results={Path(args.output).resolve()}")


def add_common_files(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--artifact", default=str(ARTIFACT))
    parser.add_argument("--tasks", default=str(TASKS))
    parser.add_argument("--audit", default=str(AUDIT))


def add_training_arguments(parser: argparse.ArgumentParser) -> None:
    core.add_training_arguments(parser)
    structure_keys = {
        "ridge_alpha", "addition_threshold", "addition_strength",
        "addition_topk", "addition_probability_power",
        "original_threshold", "original_strength",
    }
    parser.set_defaults(
        artifact=str(ARTIFACT), checkpoint_dir=str(CHECKPOINTS),
        **{k: v for k, v in FROZEN_TRANSFER_CONFIG.items() if k not in structure_keys},
    )
    parser.add_argument("--tasks", default=str(TASKS))
    parser.add_argument("--audit", default=str(AUDIT))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare", help="Prepare numeric PubMed artifact and tasks; no API")
    prep.add_argument("--source-dir", default=str(SOURCE_DIR))
    prep.add_argument("--artifact", default=str(ARTIFACT))
    prep.add_argument("--tasks", default=str(TASKS))
    prep.add_argument("--audit", default=str(AUDIT))
    prep.add_argument("--classification", default=str(CLASSIFICATION))
    prep.add_argument("--candidate-topk", type=int, default=3)
    prep.add_argument("--candidate-dim", type=int, default=128)
    prep.add_argument("--retrieval-block-size", type=int, default=64)
    prep.add_argument("--retrieval-device", default="auto")
    prep.add_argument("--llm-budget", type=int, default=400)
    prep.add_argument("--num-runs", type=int, default=10)
    prep.add_argument("--seed", type=int, default=2026)
    prep.set_defaults(func=prepare)

    check = sub.add_parser("audit", help="Verify no-text contract and source hashes")
    add_common_files(check)
    check.set_defaults(func=audit_command)

    ask = sub.add_parser("query", help="Manually collect PubMed numeric LLM judgments")
    add_common_files(ask)
    ask.add_argument("--results", default=str(LLM_RESULTS))
    ask.add_argument("--provider", choices=["dashscope", "openai"], default="dashscope")
    ask.add_argument("--model", default=None)
    ask.add_argument("--api-key-env", default=None)
    ask.add_argument("--base-url", default=None)
    ask.add_argument("--batch-size", type=int, default=8)
    ask.add_argument("--limit", type=int, default=None)
    ask.add_argument("--max-output-tokens", type=int, default=2000)
    ask.add_argument("--timeout", type=float, default=120.0)
    ask.add_argument("--max-retries", type=int, default=5)
    ask.add_argument("--resume", dest="resume", action="store_true", default=True)
    ask.add_argument("--no-resume", dest="resume", action="store_false")
    ask.set_defaults(func=query)

    base = sub.add_parser("baseline", help="Train untouched-structure HGNN on ten runs")
    add_training_arguments(base)
    base.set_defaults(func=baseline, output=str(BASELINE))

    comp = sub.add_parser("compare", help="Train paired HGNN and LLM/ridge/HGNN")
    add_training_arguments(comp)
    comp.add_argument("--llm-results", default=str(LLM_RESULTS))
    comp.add_argument("--baseline-results", default=str(BASELINE))
    comp.add_argument("--ridge-alpha", type=float, default=FROZEN_TRANSFER_CONFIG["ridge_alpha"])
    comp.add_argument("--student-cv-folds", type=int, default=5)
    comp.add_argument("--addition-topk", type=int, default=FROZEN_TRANSFER_CONFIG["addition_topk"])
    comp.add_argument("--addition-threshold", type=float, default=FROZEN_TRANSFER_CONFIG["addition_threshold"])
    comp.add_argument("--addition-strength", type=float, default=FROZEN_TRANSFER_CONFIG["addition_strength"])
    comp.add_argument("--addition-probability-power", type=float, default=FROZEN_TRANSFER_CONFIG["addition_probability_power"])
    comp.add_argument("--original-threshold", type=float, default=FROZEN_TRANSFER_CONFIG["original_threshold"])
    comp.add_argument("--original-strength", type=float, default=FROZEN_TRANSFER_CONFIG["original_strength"])
    comp.add_argument("--allow-partial-llm", action="store_true")
    comp.set_defaults(func=compare, output=str(COMPARISON))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
