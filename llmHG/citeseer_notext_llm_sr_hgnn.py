"""Official CiteSeer without raw text: numeric-evidence LLM + ridge + HGNN.

This is the CiteSeer counterpart of ``cora_notext_llm_sr_hgnn.py``.  It keeps
the HGNN implementation untouched and reuses the already-tested candidate,
ridge-student, weighted-incidence, and training routines.  The data protocol is
the DeepHypergraph/Planetoid CiteSeer citation graph: L1-normalized 3,703-D
numeric bag-of-words features, the official 120/500/1000 masks, and one
hyperedge per paper containing that paper and its undirected one-hop citation
neighbours.  Duplicate neighbourhood hyperedges are merged.

No title, abstract, raw text, vocabulary, or text embedding is read.  The LLM
sees only six anonymous numeric node-hyperedge statistics.  Because the normal
CiteSeer attributes originate from a bag-of-words representation, the precise
claim is "no raw natural-language input", not "no text-derived signal".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llmHG import cora_notext_llm_sr_hgnn as no_text  # noqa: E402
from llmHG import cora_text_llm_sr_hgnn as core  # noqa: E402
from llmHG import tune_cora_text_accuracy as accuracy_protocol  # noqa: E402


DEFAULT_SOURCE_DIR = Path.home() / ".dhg" / "datasets" / "citeseer"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "citeseer_notext_llm_sr_hgnn"
DEFAULT_ARTIFACT = DEFAULT_OUTPUT_DIR / "citeseer_notext_artifact.pt"
DEFAULT_TASKS = DEFAULT_OUTPUT_DIR / "citeseer_notext_llm_tasks.jsonl"
DEFAULT_LLM_RESULTS = DEFAULT_OUTPUT_DIR / "citeseer_notext_llm_results.jsonl"
DEFAULT_AUDIT = DEFAULT_OUTPUT_DIR / "citeseer_notext_input_audit.json"
DEFAULT_BASELINE = DEFAULT_OUTPUT_DIR / "citeseer_notext_hgnn_baseline.json"
DEFAULT_COMPARISON = DEFAULT_OUTPUT_DIR / "citeseer_notext_comparison.json"
DEFAULT_CHECKPOINTS = DEFAULT_OUTPUT_DIR / "checkpoints"

RELATION_FEATURE_NAMES = no_text.RELATION_FEATURE_NAMES
STRUCTURE_ONLY_INSTRUCTIONS = no_text.STRUCTURE_ONLY_INSTRUCTIONS

# Frozen before CiteSeer test evaluation.  These are the validation-selected
# parameters from the completed official-Cora no-raw-text search.
FROZEN_TRANSFER_CONFIG: Dict[str, Any] = {
    "hidden_channels": 384,
    "dropout": 0.7,
    "lr": 0.015,
    "weight_decay": 1.0e-5,
    "epochs": 300,
    "patience": 60,
    "normalization": "symmetric",
    "seed": 2026,
    "num_splits": 10,
    "ridge_alpha": 3.0,
    "addition_threshold": 0.4,
    "addition_strength": 0.1,
    "addition_topk": 2,
    "addition_probability_power": 2.0,
    "original_threshold": 0.3,
    "original_strength": 0.0,
}


def load_official_masks(
    source_dir: Path, labels: torch.Tensor, num_runs: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[Dict[str, Any]], List[Path]]:
    """Load the fixed Planetoid CiteSeer split and repeat it by initialization."""

    if num_runs <= 0:
        raise ValueError("--num-runs must be positive.")
    mask_paths = [source_dir / name for name in ("train_mask.pkl", "val_mask.pkl", "test_mask.pkl")]
    masks = [torch.as_tensor(no_text.load_pickle(path), dtype=torch.bool).view(-1) for path in mask_paths]
    num_nodes = int(labels.numel())
    if any(mask.numel() != num_nodes for mask in masks):
        raise ValueError("Official CiteSeer masks do not match the feature/label node count.")
    train_mask, val_mask, test_mask = masks
    overlap = (train_mask & val_mask) | (train_mask & test_mask) | (val_mask & test_mask)
    if bool(overlap.any()):
        raise ValueError("Official CiteSeer train/validation/test masks overlap.")
    expected = (120, 500, 1000)
    observed = tuple(int(mask.sum()) for mask in masks)
    if observed != expected:
        raise ValueError(f"Expected official CiteSeer masks {expected}, found {observed}.")
    train_counts = torch.bincount(labels[train_mask], minlength=int(labels.max()) + 1)
    if train_counts.tolist() != [20] * 6:
        raise ValueError(f"Expected 20 training nodes per class, found {train_counts.tolist()}.")
    summary = {
        "official_split_reused_for_each_random_initialization": True,
        "train": observed[0],
        "validation": observed[1],
        "test": observed[2],
        "unused": num_nodes - sum(observed),
        "train_class_counts": train_counts.tolist(),
        "validation_class_counts": torch.bincount(labels[val_mask], minlength=6).tolist(),
        "test_class_counts": torch.bincount(labels[test_mask], minlength=6).tolist(),
        "num_random_initialization_runs": num_runs,
    }
    return (
        train_mask.unsqueeze(0).repeat(num_runs, 1),
        val_mask.unsqueeze(0).repeat(num_runs, 1),
        test_mask.unsqueeze(0).repeat(num_runs, 1),
        [dict(summary, run=run) for run in range(num_runs)],
        mask_paths,
    )


def prepare(args: argparse.Namespace) -> None:
    core.set_seed(args.seed)
    source_dir = Path(args.source_dir).resolve()
    required_paths = {
        name: source_dir / name
        for name in (
            "features.pkl",
            "labels.pkl",
            "edge_list.pkl",
            "train_mask.pkl",
            "val_mask.pkl",
            "test_mask.pkl",
        )
    }
    missing = [str(path) for path in required_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing official CiteSeer files. DeepHypergraph normally caches them under "
            f"%USERPROFILE%\\.dhg\\datasets\\citeseer. Missing: {missing}"
        )

    raw_features = no_text.dense_float_features(no_text.load_pickle(required_paths["features.pkl"]))
    features = no_text.l1_normalize_rows(raw_features)
    labels = torch.as_tensor(no_text.load_pickle(required_paths["labels.pkl"]), dtype=torch.long).view(-1)
    edge_list = no_text.load_pickle(required_paths["edge_list.pkl"])
    if features.shape != (3327, 3703) or labels.numel() != 3327:
        raise ValueError(
            "Expected official CiteSeer shape (3327, 3703) and 3327 labels; "
            f"found {tuple(features.shape)} and {labels.numel()}."
        )
    if int(labels.min()) != 0 or int(labels.max()) != 5:
        raise ValueError("Expected six zero-based CiteSeer classes.")

    members = no_text.citation_graph_to_paper_hyperedges(edge_list, int(features.shape[0]))
    if len(members) != 2996:
        raise ValueError(
            "The DeepHypergraph CiteSeer one-hop construction is expected to produce "
            f"2996 unique hyperedges; found {len(members)}."
        )
    covered_nodes = {node for edge in members for node in edge}
    if len(covered_nodes) != int(features.shape[0]):
        raise ValueError("Official one-hop CiteSeer hypergraph must cover every node.")

    train_masks, val_masks, test_masks, split_summary, mask_paths = load_official_masks(
        source_dir, labels, args.num_runs
    )
    embedding = core.projection_for_retrieval(features, args.candidate_dim, args.seed)
    original_v, original_e = core.flatten_members(members)
    stats = core.edge_statistics(embedding, members, original_v, original_e)
    candidate_v, candidate_e, candidate_original = core.build_candidate_pairs(
        embedding,
        members,
        stats["centroid"],
        topk=args.candidate_topk,
        block_size=args.retrieval_block_size,
    )
    learned, raw, _ = core.relation_features(
        embedding, candidate_v, candidate_e, candidate_original, stats
    )
    sampled = core.balanced_sample(candidate_original, args.llm_budget, args.seed)

    source_hashes = {
        str(path.resolve()): no_text.sha256_file(path)
        for path in list(required_paths.values())
    }
    identity = {
        "source_hashes": source_hashes,
        "candidate_topk": args.candidate_topk,
        "candidate_dim": args.candidate_dim,
        "llm_budget": args.llm_budget,
        "num_runs": args.num_runs,
        "seed": args.seed,
        "input_protocol": "official_planetoid_citeseer_without_raw_natural_language",
        "feature_normalization": "row_l1",
        "hypergraph_construction": "one_hop_citation_neighbourhood_with_centroid",
    }
    artifact_id = hashlib.sha256(
        json.dumps(identity, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:20]
    artifact = {
        "version": 1,
        "artifact_id": artifact_id,
        "dataset": "citeseer_official_no_raw_text",
        "source_path": str(source_dir),
        "source_hashes": source_hashes,
        "features": features,
        "labels": labels,
        "train_masks": train_masks,
        "val_masks": val_masks,
        "test_masks": test_masks,
        "num_classes": 6,
        "num_nodes": int(features.shape[0]),
        "num_hyperedges": len(members),
        "original_v": original_v,
        "original_e": original_e,
        "candidate_v": candidate_v,
        "candidate_e": candidate_e,
        "candidate_original": candidate_original,
        "relation_features": learned,
        "sampled_candidate_indices": sampled,
        "relation_feature_names": RELATION_FEATURE_NAMES,
        "seed": args.seed,
        "candidate_topk": args.candidate_topk,
        "text_source": None,
        "input_contract": {
            "uses_title": False,
            "uses_abstract": False,
            "uses_raw_text": False,
            "uses_precomputed_text_embedding": False,
            "uses_standard_numeric_node_features": True,
            "numeric_feature_provenance": "official CiteSeer 3703-dimensional bag-of-words matrix",
            "feature_normalization": "row-wise L1, matching DeepHypergraph citation datasets",
            "hypergraph_source": "official citation graph one-hop neighbourhoods",
            "llm_evidence": "six anonymous numeric node-hyperedge statistics",
        },
        "split_protocol": {
            "source": "official Planetoid split stored by DeepHypergraph dhg.data.Citeseer",
            "train": 120,
            "validation": 500,
            "test": 1000,
            "unused": 1707,
            "random_initializations": args.num_runs,
            "runs": split_summary,
        },
        "paper_protocol": {
            "dataset": "Planetoid CiteSeer",
            "nodes": 3327,
            "numeric_features": 3703,
            "classes": 6,
            "raw_citation_entries": len(edge_list),
            "unique_one_hop_hyperedges_after_merge": len(members),
            "incidences": int(original_v.numel()),
            "all_nodes_covered": True,
        },
    }
    artifact_path = Path(args.artifact)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, artifact_path)

    tasks: List[Dict[str, Any]] = []
    for sample_id, candidate_index in enumerate(sampled.tolist()):
        tasks.append(
            {
                "artifact_id": artifact_id,
                "sample_id": sample_id,
                "candidate_index": candidate_index,
                "node_id": int(candidate_v[candidate_index]),
                "hyperedge_id": int(candidate_e[candidate_index]),
                "is_original_incidence": bool(candidate_original[candidate_index] > 0.5),
                "evidence": no_text.build_numeric_evidence(raw, candidate_index),
            }
        )
    audit_tasks = no_text.task_audit(tasks)
    if not audit_tasks["passed"]:
        raise RuntimeError(f"No-text task audit failed: {audit_tasks['violations'][:5]}")
    core.write_jsonl(Path(args.tasks), tasks)

    audit = {
        "artifact_id": artifact_id,
        "status": "passed",
        "protocol": "official CiteSeer with no raw natural-language input",
        "allowed_files_read_by_prepare": list(source_hashes),
        "explicitly_excluded_inputs": [
            str((REPO_ROOT / "llmHG" / "data" / "dataset" / "citeseer").resolve()),
            str((source_dir / "title.npy").resolve()),
            str((source_dir / "abstract.npy").resolve()),
            str((REPO_ROOT / "llmHG" / "data" / "text_emb" / "citeseer").resolve()),
            str((REPO_ROOT / "data" / "trad_data" / "cocitation" / "citeseer").resolve()),
        ],
        "input_contract": artifact["input_contract"],
        "task_audit": audit_tasks,
        "shape": {
            "nodes": int(features.shape[0]),
            "numeric_features": int(features.shape[1]),
            "classes": 6,
            "hyperedges": len(members),
            "original_incidences": int(original_v.numel()),
            "candidate_additions": int((candidate_original <= 0.5).sum()),
        },
        "split_summary": split_summary,
    }
    no_text.json_dump(Path(args.audit), audit)

    print("Prepared official CiteSeer without raw text")
    print(f"artifact_id={artifact_id}")
    print(
        f"nodes={features.shape[0]} numeric_features={features.shape[1]} "
        f"hyperedges={len(members)} original_incidence={original_v.numel()} "
        f"candidate_additions={int((candidate_original <= 0.5).sum())}"
    )
    print(
        f"runs={train_masks.shape[0]} official(train/val/test)="
        f"{int(train_masks[0].sum())}/{int(val_masks[0].sum())}/{int(test_masks[0].sum())}"
    )
    print(f"llm_tasks={len(tasks)} raw_text_fields_used=0")
    print(f"artifact={artifact_path.resolve()}")
    print(f"tasks={Path(args.tasks).resolve()}")
    print(f"audit={Path(args.audit).resolve()}")


def verify_audit(artifact_path: Path, tasks_path: Path, audit_path: Path) -> Dict[str, Any]:
    return no_text.verify_audit(artifact_path, tasks_path, audit_path)


def audit_command(args: argparse.Namespace) -> None:
    report = verify_audit(Path(args.artifact), Path(args.tasks), Path(args.audit))
    print(
        json.dumps(
            {
                "status": "passed",
                "artifact_id": report["artifact"]["artifact_id"],
                "task_count": len(report["tasks"]),
                "input_contract": report["artifact"]["input_contract"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def query(args: argparse.Namespace) -> None:
    verify_audit(Path(args.artifact), Path(args.tasks), Path(args.audit))
    core.LLM_INSTRUCTIONS = STRUCTURE_ONLY_INSTRUCTIONS
    core.query(args)


def patch_result_metadata(path: Path, artifact_path: Path, result_kind: str) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    artifact = core.load_training_artifact(str(artifact_path))
    payload["dataset"] = "citeseer_official_no_raw_text"
    payload["input_contract"] = artifact["input_contract"]
    payload["split_protocol"] = artifact["split_protocol"]
    payload["paper_protocol"] = artifact["paper_protocol"]
    payload["parameter_protocol"] = {
        "selection": "frozen transfer from the official no-raw-text Cora validation search",
        "no_tuning_on_citeseer_test_set": True,
        "frozen_config": FROZEN_TRANSFER_CONFIG,
        "checkpoint_selection": "validation accuracy, then validation macro-F1",
        "test_usage": "once after checkpoint selection",
    }
    payload["result_kind"] = result_kind
    if result_kind == "comparison":
        payload["proposed"]["method"] = "numeric_evidence_LLM_ridge_HGNN_Cora_notext_transfer"
        coefficients = payload.get("structure_student", {}).get(
            "feature_coefficients_standardized", {}
        )
        legacy_names = (
            "leave_one_out_text_cosine",
            "degree_compatibility",
            "node_degree_z",
            "hyperedge_size_z",
            "hyperedge_text_compactness",
            "is_original_incidence",
        )
        if coefficients and all(name in coefficients for name in legacy_names):
            payload["structure_student"]["feature_coefficients_standardized"] = {
                new_name: coefficients[old_name]
                for old_name, new_name in zip(legacy_names, RELATION_FEATURE_NAMES)
            }
    no_text.json_dump(path, payload)


def training_config(args: argparse.Namespace, num_splits: int) -> Dict[str, Any]:
    """Materialize the classifier configuration consumed by the accuracy protocol."""

    return {
        "hidden_channels": int(args.hidden_channels),
        "dropout": float(args.dropout),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "epochs": int(args.epochs),
        "patience": int(args.patience),
        "normalization": str(args.normalization),
        "seed": int(args.seed),
        "num_splits": int(num_splits),
    }


def training_protocol(num_splits: int) -> Dict[str, Any]:
    """Describe the leakage-free checkpoint and test-evaluation protocol."""

    return {
        "splits": int(num_splits),
        "train_validation_test_per_run": [120, 500, 1000],
        "checkpoint_selection": "validation_accuracy_then_macro_f1",
        "test_usage": "once_after_checkpoint_selection",
        "same_official_split_different_random_initialization": True,
    }


def train_accuracy_selected_rows(
    artifact: Dict[str, Any],
    incidence_weight: torch.Tensor,
    config: Dict[str, Any],
    device: torch.device,
    checkpoint_dir: str | None,
    checkpoint_prefix: str,
    structure_summary: Dict[str, Any] | None = None,
) -> List[Dict[str, Any]]:
    """Train all runs, selecting without consulting the test predictions."""

    rows: List[Dict[str, Any]] = []
    for split in range(int(config["num_splits"])):
        row, state = accuracy_protocol.train_split(
            artifact,
            incidence_weight,
            config,
            split,
            device,
            evaluate_test=True,
            save_checkpoint=True,
        )
        if state is None:
            raise RuntimeError(f"No checkpoint state was returned for split {split}.")
        # Keep aliases used by the DHG-Bench baseline reports while retaining
        # the accuracy protocol's original val_accuracy/val_macro_f1 fields.
        row["best_val_accuracy"] = row["val_accuracy"]
        row["best_val_macro_f1"] = row["val_macro_f1"]
        if structure_summary is not None:
            row["kept_original"] = int(structure_summary["kept_original"])
            row["removed_original"] = int(structure_summary["removed_original"])
            row["added_incidence"] = int(structure_summary["selected_additions"])
        rows.append(row)
        core.save_checkpoint(
            checkpoint_dir,
            f"{checkpoint_prefix}_split{split}",
            state,
            {
                "artifact_id": artifact["artifact_id"],
                "config": config,
                "metrics": row,
            },
        )
        print(
            f"{checkpoint_prefix} split={split} best_epoch={row['best_epoch']} "
            f"val_acc={row['val_accuracy']:.6f} test_acc={row['test_accuracy']:.6f}",
            flush=True,
        )
    return rows


def metric_aggregate(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    return {
        "test_accuracy": core.aggregate(rows, "test_accuracy"),
        "test_macro_f1": core.aggregate(rows, "test_macro_f1"),
    }


def baseline(args: argparse.Namespace) -> None:
    verify_audit(Path(args.artifact), Path(args.tasks), Path(args.audit))
    artifact = core.load_training_artifact(args.artifact)
    device = core.resolve_device(args.device)
    count = core.selected_split_count(artifact, args.num_splits)
    config = training_config(args, count)
    # The original structure is represented by unit weights on its incidences
    # and zero weights on all retrieved, non-original candidates.  The HGNN
    # implementation itself is not edited.
    baseline_weight = artifact["candidate_original"].float().clone()
    rows = train_accuracy_selected_rows(
        artifact,
        baseline_weight,
        config,
        device,
        args.checkpoint_dir,
        "baseline",
    )
    payload = {
        "artifact_id": artifact["artifact_id"],
        "dataset": artifact.get("dataset", "citeseer_official_no_raw_text"),
        "method": "HGNN_original_structure",
        "normalization": args.normalization,
        "training_protocol": training_protocol(count),
        "training_parameters": config,
        "splits": rows,
        "aggregate": metric_aggregate(rows),
    }
    no_text.json_dump(Path(args.output), payload)
    patch_result_metadata(Path(args.output), Path(args.artifact), "baseline")
    print(json.dumps(payload["aggregate"], ensure_ascii=False, indent=2))
    print(f"baseline_results={Path(args.output).resolve()}")


def compare(args: argparse.Namespace) -> None:
    verify_audit(Path(args.artifact), Path(args.tasks), Path(args.audit))
    if not args.allow_partial_llm:
        no_text.ensure_complete_llm_results(Path(args.tasks), Path(args.llm_results))
    core.RELATION_FEATURE_NAMES = RELATION_FEATURE_NAMES
    artifact = core.load_training_artifact(args.artifact)
    llm_indices, llm_targets, llm_summary = core.load_llm_targets(
        Path(args.llm_results), artifact
    )
    predicted_probability, student_summary, student_state = core.fit_structure_student(
        artifact["relation_features"],
        llm_indices,
        llm_targets,
        alpha=args.ridge_alpha,
        cv_folds=args.student_cv_folds,
        seed=args.seed,
    )
    proposed_weight, structure_summary = core.build_conservative_incidence_weights(
        artifact["candidate_v"],
        artifact["candidate_e"],
        artifact["candidate_original"],
        predicted_probability,
        int(artifact["num_hyperedges"]),
        topk=args.addition_topk,
        threshold=args.addition_threshold,
        strength=args.addition_strength,
        original_threshold=args.original_threshold,
        original_strength=args.original_strength,
        addition_probability_power=args.addition_probability_power,
    )
    device = core.resolve_device(args.device)
    count = core.selected_split_count(artifact, args.num_splits)
    config = training_config(args, count)
    config.update(
        {
            "ridge_alpha": float(args.ridge_alpha),
            "addition_threshold": float(args.addition_threshold),
            "addition_strength": float(args.addition_strength),
            "addition_topk": int(args.addition_topk),
            "addition_probability_power": float(args.addition_probability_power),
            "original_threshold": float(args.original_threshold),
            "original_strength": float(args.original_strength),
        }
    )
    core.save_checkpoint(
        args.checkpoint_dir,
        "ridge_structure_student",
        student_state,
        {
            "artifact_id": artifact["artifact_id"],
            "student_summary": student_summary,
            "structure_summary": structure_summary,
            "predicted_probability": predicted_probability,
            "incidence_weight": proposed_weight,
        },
    )

    baseline_weight = artifact["candidate_original"].float().clone()
    baseline_rows = train_accuracy_selected_rows(
        artifact,
        baseline_weight,
        config,
        device,
        args.checkpoint_dir,
        "baseline",
    )
    proposed_rows = train_accuracy_selected_rows(
        artifact,
        proposed_weight,
        config,
        device,
        args.checkpoint_dir,
        "proposed",
        structure_summary,
    )
    paired_rows = [
        {
            "split": int(proposed["split"]),
            "accuracy_delta": float(proposed["test_accuracy"])
            - float(baseline["test_accuracy"]),
            "macro_f1_delta": float(proposed["test_macro_f1"])
            - float(baseline["test_macro_f1"]),
        }
        for baseline, proposed in zip(baseline_rows, proposed_rows)
    ]
    payload = {
        "artifact_id": artifact["artifact_id"],
        "dataset": artifact.get("dataset", "citeseer_official_no_raw_text"),
        "text_source": artifact.get("text_source"),
        "normalization": args.normalization,
        "training_protocol": {
            **training_protocol(count),
            "same_seed_and_training_config_for_baseline_and_proposed": True,
        },
        "llm": llm_summary,
        "structure_student": student_summary,
        "structure_policy": structure_summary,
        "training_parameters": config,
        "baseline": {
            "method": "HGNN_original_structure",
            "splits": baseline_rows,
            "aggregate": metric_aggregate(baseline_rows),
        },
        "proposed": {
            "method": "numeric_evidence_LLM_ridge_HGNN_Cora_notext_transfer",
            "splits": proposed_rows,
            "aggregate": metric_aggregate(proposed_rows),
        },
        # Retain the core.compare layout so existing paired-result readers keep
        # working, while baseline/proposed match run_pubmed_all_baselines.
        "paired_delta_proposed_minus_baseline": {
            "splits": paired_rows,
            "aggregate": {
                "accuracy": core.aggregate(paired_rows, "accuracy_delta"),
                "macro_f1": core.aggregate(paired_rows, "macro_f1_delta"),
            },
        },
    }
    no_text.json_dump(Path(args.output), payload)
    patch_result_metadata(Path(args.output), Path(args.artifact), "comparison")
    print(json.dumps(payload["baseline"]["aggregate"], ensure_ascii=False, indent=2))
    print(json.dumps(payload["proposed"]["aggregate"], ensure_ascii=False, indent=2))
    print(
        json.dumps(
            payload["paired_delta_proposed_minus_baseline"]["aggregate"],
            ensure_ascii=False,
            indent=2,
        )
    )
    print(json.dumps(payload["structure_policy"], ensure_ascii=False, indent=2))
    print(f"comparison_results={Path(args.output).resolve()}")


def add_common_files(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--artifact", default=str(DEFAULT_ARTIFACT))
    parser.add_argument("--tasks", default=str(DEFAULT_TASKS))
    parser.add_argument("--audit", default=str(DEFAULT_AUDIT))


def add_training_arguments(parser: argparse.ArgumentParser) -> None:
    core.add_training_arguments(parser)
    structural_keys = {
        "ridge_alpha",
        "addition_threshold",
        "addition_strength",
        "addition_topk",
        "addition_probability_power",
        "original_threshold",
        "original_strength",
    }
    parser.set_defaults(
        artifact=str(DEFAULT_ARTIFACT),
        checkpoint_dir=str(DEFAULT_CHECKPOINTS),
        **{key: value for key, value in FROZEN_TRANSFER_CONFIG.items() if key not in structural_keys},
    )
    parser.add_argument("--tasks", default=str(DEFAULT_TASKS))
    parser.add_argument("--audit", default=str(DEFAULT_AUDIT))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser("prepare", help="Prepare CiteSeer numeric-only tasks")
    prepare_parser.add_argument("--source-dir", default=str(DEFAULT_SOURCE_DIR))
    prepare_parser.add_argument("--artifact", default=str(DEFAULT_ARTIFACT))
    prepare_parser.add_argument("--tasks", default=str(DEFAULT_TASKS))
    prepare_parser.add_argument("--audit", default=str(DEFAULT_AUDIT))
    prepare_parser.add_argument("--candidate-topk", type=int, default=3)
    prepare_parser.add_argument("--candidate-dim", type=int, default=128)
    prepare_parser.add_argument("--retrieval-block-size", type=int, default=128)
    prepare_parser.add_argument("--llm-budget", type=int, default=400)
    prepare_parser.add_argument("--num-runs", type=int, default=FROZEN_TRANSFER_CONFIG["num_splits"])
    prepare_parser.add_argument("--seed", type=int, default=2026)
    prepare_parser.set_defaults(func=prepare)

    audit_parser = subparsers.add_parser("audit", help="Recheck hashes and no-text contract")
    add_common_files(audit_parser)
    audit_parser.set_defaults(func=audit_command)

    query_parser = subparsers.add_parser("query", help="Call DashScope/OpenAI for 400 teacher labels")
    add_common_files(query_parser)
    query_parser.add_argument("--results", default=str(DEFAULT_LLM_RESULTS))
    query_parser.add_argument("--provider", choices=["dashscope", "openai"], default="dashscope")
    query_parser.add_argument("--model", default=None)
    query_parser.add_argument("--api-key-env", default=None)
    query_parser.add_argument("--base-url", default=None)
    query_parser.add_argument("--batch-size", type=int, default=8)
    query_parser.add_argument("--limit", type=int, default=None)
    query_parser.add_argument("--max-output-tokens", type=int, default=2000)
    query_parser.add_argument("--timeout", type=float, default=120.0)
    query_parser.add_argument("--max-retries", type=int, default=5)
    query_parser.add_argument("--resume", dest="resume", action="store_true", default=True)
    query_parser.add_argument("--no-resume", dest="resume", action="store_false")
    query_parser.set_defaults(func=query)

    baseline_parser = subparsers.add_parser("baseline", help="Run untouched HGNN baseline")
    add_training_arguments(baseline_parser)
    baseline_parser.set_defaults(func=baseline, output=str(DEFAULT_BASELINE))

    compare_parser = subparsers.add_parser("compare", help="Run paired HGNN comparison")
    add_training_arguments(compare_parser)
    compare_parser.add_argument("--llm-results", default=str(DEFAULT_LLM_RESULTS))
    compare_parser.add_argument("--ridge-alpha", type=float, default=FROZEN_TRANSFER_CONFIG["ridge_alpha"])
    compare_parser.add_argument("--student-cv-folds", type=int, default=5)
    compare_parser.add_argument("--addition-topk", type=int, default=FROZEN_TRANSFER_CONFIG["addition_topk"])
    compare_parser.add_argument(
        "--addition-threshold", type=float, default=FROZEN_TRANSFER_CONFIG["addition_threshold"]
    )
    compare_parser.add_argument(
        "--addition-strength", type=float, default=FROZEN_TRANSFER_CONFIG["addition_strength"]
    )
    compare_parser.add_argument(
        "--original-threshold", type=float, default=FROZEN_TRANSFER_CONFIG["original_threshold"]
    )
    compare_parser.add_argument(
        "--original-strength", type=float, default=FROZEN_TRANSFER_CONFIG["original_strength"]
    )
    compare_parser.add_argument(
        "--addition-probability-power",
        type=float,
        default=FROZEN_TRANSFER_CONFIG["addition_probability_power"],
    )
    compare_parser.add_argument("--allow-partial-llm", action="store_true")
    compare_parser.set_defaults(func=compare, output=str(DEFAULT_COMPARISON))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
