"""Coauthor DBLP: numeric-evidence LLM, ridge student, and HGNN.

The local coauthorship/dblp files have binary numeric node
attributes, labels, a hypergraph, and ten official train/test splits.  They do
not have raw node titles or abstracts.  Author names are dictionary keys in
the hypergraph file; this entry point uses only the member-ID values and never
puts those names into the LLM tasks or training artifact.

Each official train split has 290 nodes from each of six classes.  A stratified
20% validation portion is held out from that train split; the official test
split remains untouched.  Labels are used only to create masks and train/eval
the classifier.  LLM evidence and the ridge student use numeric attributes and
hypergraph structure, never labels or test membership.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from sklearn.model_selection import train_test_split


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llmHG import cora_notext_llm_sr_hgnn as no_text  # noqa: E402
from llmHG import cora_text_llm_sr_hgnn as core  # noqa: E402
from llmHG import citeseer_notext_llm_sr_hgnn as citeseer  # noqa: E402


DEFAULT_SOURCE_DIR = REPO_ROOT / "data" / "trad_data" / "coauthorship" / "dblp"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "coauthor_dblp_notext_llm_sr_hgnn"
DEFAULT_ARTIFACT = DEFAULT_OUTPUT_DIR / "coauthor_dblp_notext_artifact.pt"
DEFAULT_TASKS = DEFAULT_OUTPUT_DIR / "coauthor_dblp_notext_llm_tasks.jsonl"
DEFAULT_LLM_RESULTS = DEFAULT_OUTPUT_DIR / "coauthor_dblp_notext_llm_results.jsonl"
DEFAULT_AUDIT = DEFAULT_OUTPUT_DIR / "coauthor_dblp_notext_input_audit.json"
DEFAULT_BASELINE = DEFAULT_OUTPUT_DIR / "coauthor_dblp_notext_hgnn_baseline.json"
DEFAULT_COMPARISON = DEFAULT_OUTPUT_DIR / "coauthor_dblp_notext_comparison.json"
DEFAULT_CHECKPOINTS = DEFAULT_OUTPUT_DIR / "checkpoints"

RELATION_FEATURE_NAMES = no_text.RELATION_FEATURE_NAMES
STRUCTURE_ONLY_INSTRUCTIONS = no_text.STRUCTURE_ONLY_INSTRUCTIONS

# Frozen transfer settings from the CiteSeer no-raw-text validation search,
# recorded in outputs/citeseer_notext_llm_sr_hgnn/
# tuning_validation_plus_2pp_96h/best_parameters.json before this DBLP run.
# The paired HGNN baseline uses the same classifier settings.
FROZEN_TRANSFER_CONFIG: Dict[str, Any] = {
    "hidden_channels": 64,
    "dropout": 0.5,
    "lr": 0.01,
    "weight_decay": 0.0005,
    "epochs": 200,
    "patience": 50,
    "normalization": "symmetric",
    "seed": 2026,
    "num_splits": 10,
    "ridge_alpha": 3.0,
    "addition_threshold": 0.4,
    "addition_strength": 0.1,
    "addition_topk": 2,
    "addition_probability_power": 2.0,
    "original_threshold": 0.0,
    "original_strength": 0.0,
}


def _mask_hash(mask: torch.Tensor) -> str:
    return hashlib.sha256(mask.to(torch.uint8).numpy().tobytes()).hexdigest()


def load_official_splits(
    source_dir: Path, labels: torch.Tensor, num_splits: int, validation_seed: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[Dict[str, Any]], List[Path]]:
    """Derive train/val from each official train list; retain official test."""

    if not 1 <= num_splits <= 10:
        raise ValueError("--num-splits must be in [1, 10].")
    num_nodes = int(labels.numel())
    label_array = labels.numpy()
    train_masks: List[torch.Tensor] = []
    val_masks: List[torch.Tensor] = []
    test_masks: List[torch.Tensor] = []
    summaries: List[Dict[str, Any]] = []
    paths: List[Path] = []
    for split in range(num_splits):
        path = source_dir / "splits" / f"{split + 1}.pickle"
        payload = no_text.load_pickle(path)
        if not isinstance(payload, dict) or set(payload) != {"train", "test"}:
            raise ValueError(f"Unexpected DBLP split format: {path}")
        official_train = np.asarray(payload["train"], dtype=np.int64)
        official_test = np.asarray(payload["test"], dtype=np.int64)
        if official_train.size != 1740 or official_test.size != num_nodes - 1740:
            raise ValueError(f"Unexpected official train/test counts in {path}.")
        if (
            np.unique(official_train).size != official_train.size
            or np.unique(official_test).size != official_test.size
            or official_train.min() < 0
            or official_test.min() < 0
            or official_train.max() >= num_nodes
            or official_test.max() >= num_nodes
            or np.intersect1d(official_train, official_test).size
        ):
            raise ValueError(f"Invalid or overlapping official DBLP IDs in {path}.")
        if np.unique(np.concatenate((official_train, official_test))).size != num_nodes:
            raise ValueError(f"Official DBLP split does not cover all nodes: {path}")
        if np.bincount(label_array[official_train], minlength=6).tolist() != [290] * 6:
            raise ValueError(f"Expected 290 official training nodes per class: {path}")

        train_ids, val_ids = train_test_split(
            official_train,
            test_size=0.2,
            stratify=label_array[official_train],
            random_state=validation_seed + split,
        )
        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        val_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(num_nodes, dtype=torch.bool)
        train_mask[torch.as_tensor(train_ids, dtype=torch.long)] = True
        val_mask[torch.as_tensor(val_ids, dtype=torch.long)] = True
        test_mask[torch.as_tensor(official_test, dtype=torch.long)] = True
        if bool((train_mask & val_mask).any()):
            raise ValueError(f"Derived DBLP train/validation overlap: {path}")
        if bool((train_mask & test_mask).any() or (val_mask & test_mask).any()):
            raise ValueError(f"Derived DBLP split overlaps official test: {path}")
        observed = (int(train_mask.sum()), int(val_mask.sum()), int(test_mask.sum()))
        if observed != (1392, 348, 39562):
            raise ValueError(f"Unexpected derived DBLP split sizes {observed}: {path}")
        if np.bincount(label_array[train_ids], minlength=6).tolist() != [232] * 6:
            raise ValueError(f"Unexpected derived DBLP training class balance: {path}")
        if np.bincount(label_array[val_ids], minlength=6).tolist() != [58] * 6:
            raise ValueError(f"Unexpected derived DBLP validation class balance: {path}")

        train_masks.append(train_mask)
        val_masks.append(val_mask)
        test_masks.append(test_mask)
        paths.append(path)
        summaries.append(
            {
                "split": split,
                "source_file": str(path.resolve()),
                "official_train": int(official_train.size),
                "derived_train": observed[0],
                "derived_validation": observed[1],
                "official_test": observed[2],
                "train_class_counts": [232] * 6,
                "validation_class_counts": [58] * 6,
                "train_mask_sha256": _mask_hash(train_mask),
                "val_mask_sha256": _mask_hash(val_mask),
                "test_mask_sha256": _mask_hash(test_mask),
                "validation_random_state": validation_seed + split,
            }
        )
    return (
        torch.stack(train_masks),
        torch.stack(val_masks),
        torch.stack(test_masks),
        summaries,
        paths,
    )


def retrieval_device(value: str) -> torch.device:
    if value != "auto":
        return core.resolve_device(value)
    if not torch.cuda.is_available():
        return torch.device("cpu")
    free_bytes = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
    return torch.device("cuda", int(max(range(len(free_bytes)), key=free_bytes.__getitem__)))


@torch.no_grad()
def build_candidate_pairs_bounded(
    embedding: torch.Tensor,
    members: Sequence[Sequence[int]],
    centroids: torch.Tensor,
    original_v: torch.Tensor,
    original_e: torch.Tensor,
    topk: int,
    block_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Retrieve top-k additions with only N x block_size scores resident."""

    if topk <= 0 or block_size <= 0:
        raise ValueError("--candidate-topk and --retrieval-block-size must be positive.")
    num_nodes, num_edges = int(embedding.shape[0]), len(members)
    if topk >= num_nodes:
        raise ValueError("--candidate-topk must be less than the node count.")
    edge_sizes = torch.bincount(original_e, minlength=num_edges)
    offsets = torch.cat((torch.zeros(1, dtype=torch.long), edge_sizes.cumsum(0)))
    projected = embedding.to(device)
    edge_centroids = centroids.to(device)
    additions: List[List[int]] = [[] for _ in range(num_edges)]
    for start in range(0, num_edges, block_size):
        stop = min(start + block_size, num_edges)
        scores = projected @ edge_centroids[start:stop].T
        first, last = int(offsets[start]), int(offsets[stop])
        scores[
            original_v[first:last].to(device),
            (original_e[first:last] - start).to(device),
        ] = -torch.inf
        values, indices = torch.topk(scores, k=topk, dim=0)
        values = values.cpu()
        indices = indices.cpu()
        for offset, edge_id in enumerate(range(start, stop)):
            additions[edge_id] = indices[torch.isfinite(values[:, offset]), offset].tolist()
        del scores, values, indices

    candidate_v: List[int] = []
    candidate_e: List[int] = []
    candidate_original: List[float] = []
    for edge_id, edge_members in enumerate(members):
        original = set(edge_members)
        for node in sorted(original.union(additions[edge_id])):
            candidate_v.append(node)
            candidate_e.append(edge_id)
            candidate_original.append(float(node in original))
    return (
        torch.tensor(candidate_v, dtype=torch.long),
        torch.tensor(candidate_e, dtype=torch.long),
        torch.tensor(candidate_original, dtype=torch.float32),
    )


def prepare(args: argparse.Namespace) -> None:
    core.set_seed(args.seed)
    source_dir = Path(args.source_dir).resolve()
    required_paths = {
        name: source_dir / name
        for name in ("features.pickle", "labels.pickle", "hypergraph.pickle")
    }
    split_paths = [source_dir / "splits" / f"{i}.pickle" for i in range(1, args.num_splits + 1)]
    missing = [str(path) for path in [*required_paths.values(), *split_paths] if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing local DBLP data files: {missing}")

    features = no_text.dense_float_features(no_text.load_pickle(required_paths["features.pickle"]))
    labels = torch.as_tensor(no_text.load_pickle(required_paths["labels.pickle"]), dtype=torch.long)
    hypergraph = no_text.load_pickle(required_paths["hypergraph.pickle"])
    if tuple(features.shape) != (41302, 1425) or tuple(labels.shape) != (41302,):
        raise ValueError("Unexpected coauthor DBLP feature or label shape.")
    if not torch.isfinite(features).all() or int(labels.min()) != 0 or int(labels.max()) != 5:
        raise ValueError("Invalid DBLP numeric features or labels.")
    if not isinstance(hypergraph, dict) or len(hypergraph) != 22363:
        raise ValueError("Expected 22,363 DBLP hyperedges in the local pickle.")
    # Consume values only: author-name dictionary keys never leave this scope.
    members = [sorted(set(map(int, nodes))) for nodes in hypergraph.values()]
    del hypergraph
    if any(not edge or edge[0] < 0 or edge[-1] >= len(features) for edge in members):
        raise ValueError("DBLP hypergraph contains empty or out-of-range edges.")
    original_v, original_e = core.flatten_members(members)
    if int(original_v.numel()) != 99561:
        raise ValueError(f"Expected 99,561 DBLP incidences, found {original_v.numel()}.")
    if int(torch.unique(original_v).numel()) != len(features):
        raise ValueError("DBLP hypergraph does not cover all nodes.")

    train_masks, val_masks, test_masks, split_summary, _ = load_official_splits(
        source_dir, labels, args.num_splits, args.validation_seed
    )
    embedding = core.projection_for_retrieval(features, args.candidate_dim, args.seed)
    stats = core.edge_statistics(embedding, members, original_v, original_e)
    device = retrieval_device(args.retrieval_device)
    estimated_score_mib = len(features) * min(args.retrieval_block_size, len(members)) * 4 / 2**20
    print(
        f"retrieval_device={device} score_block_max_mib={estimated_score_mib:.1f} "
        f"candidate_topk={args.candidate_topk}",
        flush=True,
    )
    candidate_v, candidate_e, candidate_original = build_candidate_pairs_bounded(
        embedding,
        members,
        stats["centroid"],
        original_v,
        original_e,
        topk=args.candidate_topk,
        block_size=args.retrieval_block_size,
        device=device,
    )
    del members
    # Reuse the tested six numeric/structural relation features.  No class
    # label, validation membership, or test membership is passed here.
    learned, raw, _ = core.relation_features(
        embedding, candidate_v, candidate_e, candidate_original, stats
    )
    sampled = core.balanced_sample(candidate_original, args.llm_budget, args.seed)

    source_hashes = {
        str(path.resolve()): no_text.sha256_file(path)
        for path in [*required_paths.values(), *split_paths]
    }
    identity = {
        "source_hashes": source_hashes,
        "candidate_topk": args.candidate_topk,
        "candidate_dim": args.candidate_dim,
        "llm_budget": args.llm_budget,
        "num_splits": args.num_splits,
        "seed": args.seed,
        "validation_seed": args.validation_seed,
        "candidate_sha256": hashlib.sha256(
            candidate_v.numpy().tobytes() + candidate_e.numpy().tobytes()
        ).hexdigest(),
        "input_protocol": "coauthor_dblp_no_raw_node_text_binary_numeric_features",
        "hypergraph_construction": "local_coauthorship_hyperedges_without_added_selfloops",
    }
    artifact_id = hashlib.sha256(
        json.dumps(identity, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:20]
    input_contract = {
        "dataset_text_category": "no_raw_text",
        "uses_title": False,
        "uses_abstract": False,
        "uses_raw_text": False,
        "uses_precomputed_text_embedding": False,
        "uses_standard_numeric_node_features": True,
        "numeric_feature_provenance": "1425-dimensional binary numeric features; raw node text unavailable",
        "feature_normalization": "none; preserve local benchmark features",
        "hypergraph_source": "local coauthorship/dblp hypergraph member IDs only",
        "hyperedge_author_names_exported": False,
        "llm_evidence": "six anonymous numeric node-hyperedge statistics",
    }
    split_protocol = {
        "source": "local coauthorship/dblp/splits/1..10.pickle",
        "official_train_per_split": 1740,
        "derived_train_per_split": 1392,
        "derived_validation_per_split": 348,
        "official_test_per_split": 39562,
        "validation_rule": "sklearn train_test_split(official_train, test_size=0.2, stratify=labels[official_train], random_state=2026+split)",
        "validation_seed": args.validation_seed,
        "test_unchanged": True,
        "runs": split_summary,
    }
    artifact = {
        "version": 1,
        "artifact_id": artifact_id,
        "dataset": "coauthor_dblp_no_raw_text",
        "dataset_text_category": "no_raw_text",
        "source_path": str(source_dir),
        "source_hashes": source_hashes,
        "features": features,
        "labels": labels,
        "train_masks": train_masks,
        "val_masks": val_masks,
        "test_masks": test_masks,
        "num_classes": 6,
        "num_nodes": int(features.shape[0]),
        "num_hyperedges": 22363,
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
        "input_contract": input_contract,
        "split_protocol": split_protocol,
        "paper_protocol": {
            "nodes": 41302,
            "numeric_features": 1425,
            "classes": 6,
            "hyperedges": 22363,
            "incidences": 99561,
            "added_selfloop_hyperedges": 0,
            "all_nodes_covered": True,
        },
        "parameter_protocol": {
            "selection": "frozen transfer from CiteSeer no-raw-text validation search",
            "source": str((REPO_ROOT / "outputs" / "citeseer_notext_llm_sr_hgnn" /
                           "tuning_validation_plus_2pp_96h" / "best_parameters.json").resolve()),
            "frozen_config": FROZEN_TRANSFER_CONFIG,
            "no_tuning_on_dblp_test_set": True,
        },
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
    artifact_path = Path(args.artifact)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, artifact_path)
    core.write_jsonl(Path(args.tasks), tasks)
    audit = {
        "artifact_id": artifact_id,
        "status": "passed",
        "dataset_text_category": "no_raw_text",
        "protocol": "DBLP binary numeric features; no raw node text supplied to LLM",
        "allowed_files_read_by_prepare": list(source_hashes),
        "explicitly_excluded_inputs": [
            "hypergraph dictionary author-name keys after member extraction",
            "node titles, abstracts, vocabulary strings, pretrained text embeddings",
            "node labels and split memberships in retrieval, relation features, and LLM prompts",
        ],
        "input_contract": input_contract,
        "task_audit": task_audit,
        "shape": {
            "nodes": 41302,
            "numeric_features": 1425,
            "classes": 6,
            "hyperedges": 22363,
            "original_incidences": int(original_v.numel()),
            "candidate_additions": int((candidate_original <= 0.5).sum()),
        },
        "split_summary": split_summary,
    }
    no_text.json_dump(Path(args.audit), audit)
    print("Prepared coauthor_dblp dataset_text_category=no_raw_text")
    print(f"artifact_id={artifact_id}")
    print(
        f"nodes=41302 numeric_features=1425 hyperedges=22363 "
        f"original_incidence={original_v.numel()} "
        f"candidate_additions={int((candidate_original <= 0.5).sum())}"
    )
    print("per_split derived(train/val)/official(test)=1392/348/39562")
    print(f"llm_tasks={len(tasks)} raw_text_fields_used=0")
    print(f"artifact={artifact_path.resolve()}")
    print(f"tasks={Path(args.tasks).resolve()}")
    print(f"audit={Path(args.audit).resolve()}")


def verify_audit(artifact_path: Path, tasks_path: Path, audit_path: Path) -> Dict[str, Any]:
    report = no_text.verify_audit(artifact_path, tasks_path, audit_path)
    artifact = report["artifact"]
    if artifact.get("dataset_text_category") != "no_raw_text":
        raise RuntimeError("DBLP artifact is not marked no_raw_text.")
    if artifact["input_contract"].get("hyperedge_author_names_exported") is not False:
        raise RuntimeError("DBLP author-name exclusion contract is absent.")
    for split, summary in enumerate(artifact["split_protocol"]["runs"]):
        for key, field in (
            ("train_mask_sha256", "train_masks"),
            ("val_mask_sha256", "val_masks"),
            ("test_mask_sha256", "test_masks"),
        ):
            if _mask_hash(artifact[field][split]) != summary[key]:
                raise RuntimeError(f"DBLP {field} changed in split {split}.")
    return report


def audit_command(args: argparse.Namespace) -> None:
    report = verify_audit(Path(args.artifact), Path(args.tasks), Path(args.audit))
    print(json.dumps({
        "status": "passed",
        "artifact_id": report["artifact"]["artifact_id"],
        "dataset_text_category": "no_raw_text",
        "task_count": len(report["tasks"]),
        "split_count": int(report["artifact"]["train_masks"].shape[0]),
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
        "num_splits": count,
    }


def training_protocol(count: int) -> Dict[str, Any]:
    return {
        "splits": count,
        "train_validation_test_per_run": [1392, 348, 39562],
        "checkpoint_selection": "validation_accuracy_then_macro_f1",
        "test_usage": "once_after_checkpoint_selection",
        "different_official_train_test_split_per_run": True,
        "validation_derived_only_from_official_train": True,
    }


def preflight_test_provenance() -> Dict[str, Any] | None:
    """Disclose any earlier one-epoch test read used for pipeline smoke QA."""

    path = DEFAULT_OUTPUT_DIR / "smoke_baseline.json"
    if not path.is_file():
        return None
    smoke = json.loads(path.read_text(encoding="utf-8"))
    return {
        "path": str(path.resolve()),
        "sha256": no_text.sha256_file(path),
        "written_at_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
        "test_was_evaluated": True,
        "purpose": "one-epoch training-path smoke check, not parameter selection",
        "splits": len(smoke["splits"]),
        "epochs_requested": int(smoke["training_parameters"]["epochs"]),
        "test_accuracy": float(smoke["aggregate"]["test_accuracy"]["mean"]),
    }


def _training_rows(
    artifact: Dict[str, Any], weights: torch.Tensor, config: Dict[str, Any],
    device: torch.device, checkpoint_dir: str | None, prefix: str,
    structure_summary: Dict[str, Any] | None = None,
) -> List[Dict[str, Any]]:
    return citeseer.train_accuracy_selected_rows(
        artifact, weights, config, device, checkpoint_dir, prefix, structure_summary
    )


def baseline(args: argparse.Namespace) -> None:
    verify_audit(Path(args.artifact), Path(args.tasks), Path(args.audit))
    artifact = core.load_training_artifact(args.artifact)
    count = core.selected_split_count(artifact, args.num_splits)
    config = training_config(args, count)
    device = core.resolve_device(args.device)
    rows = _training_rows(
        artifact, artifact["candidate_original"].float(), config,
        device, args.checkpoint_dir, "baseline"
    )
    payload = {
        "artifact_id": artifact["artifact_id"],
        "dataset": artifact["dataset"],
        "dataset_text_category": "no_raw_text",
        "method": "HGNN_original_structure",
        "input_contract": artifact["input_contract"],
        "split_protocol": artifact["split_protocol"],
        "training_protocol": training_protocol(count),
        "preflight_test_evaluation": preflight_test_provenance(),
        "parameter_protocol": artifact["parameter_protocol"],
        "training_parameters": config,
        "splits": rows,
        "aggregate": citeseer.metric_aggregate(rows),
    }
    no_text.json_dump(Path(args.output), payload)
    print(json.dumps(payload["aggregate"], ensure_ascii=False, indent=2))
    print(f"baseline_results={Path(args.output).resolve()}")


def build_incidence_weights_bounded(
    candidate_v: torch.Tensor,
    candidate_e: torch.Tensor,
    candidate_original: torch.Tensor,
    predicted_probability: torch.Tensor,
    num_edges: int,
    topk: int,
    threshold: float,
    strength: float,
    original_threshold: float,
    original_strength: float,
    addition_probability_power: float,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Same conservative policy as core, scanning each contiguous edge once."""

    if topk <= 0:
        raise ValueError("--addition-topk must be positive.")
    if not 0 <= threshold <= 1 or not 0 < strength <= 1:
        raise ValueError("Invalid addition threshold or strength.")
    if not 0 <= original_threshold <= 1 or not 0 <= original_strength <= 1:
        raise ValueError("Invalid original-incidence threshold or strength.")
    if addition_probability_power < 0:
        raise ValueError("--addition-probability-power must be non-negative.")
    node = candidate_v.detach().cpu().long()
    edge = candidate_e.detach().cpu().long()
    original = candidate_original.detach().cpu().float() > 0.5
    probability = predicted_probability.detach().cpu().float().clamp(0, 1)
    if not (node.numel() == edge.numel() == original.numel() == probability.numel()):
        raise ValueError("Candidate relation arrays must have identical lengths.")
    if bool((edge[1:] < edge[:-1]).any()):
        raise ValueError("Candidate relations must be sorted by hyperedge.")
    weights = original.float()
    downweighted = original & (probability < original_threshold)
    if original_threshold > 0 and original_strength > 0:
        relative_gap = (
            (original_threshold - probability) / original_threshold
        ).clamp(0, 1)
        weights[downweighted] = 1 - original_strength * relative_gap[downweighted]
    eligible = (~original) & (probability >= threshold)
    offsets = torch.cat((
        torch.zeros(1, dtype=torch.long),
        torch.bincount(edge, minlength=num_edges).cumsum(0),
    ))
    selected_indices: List[int] = []
    for edge_id in range(num_edges):
        first, last = int(offsets[edge_id]), int(offsets[edge_id + 1])
        edge_candidates = (eligible[first:last]).nonzero(as_tuple=False).view(-1)
        if edge_candidates.numel():
            ordered = sorted(
                (first + int(position) for position in edge_candidates.tolist()),
                key=lambda index: (-float(probability[index]), int(node[index]), index),
            )
            selected_indices.extend(ordered[:topk])
    if selected_indices:
        selected = torch.tensor(selected_indices, dtype=torch.long)
        weights[selected] = strength * probability[selected].pow(addition_probability_power)
        selected_probability = probability[selected]
        selected_weight = weights[selected]
    else:
        selected_probability = torch.empty(0, dtype=torch.float32)
        selected_weight = torch.empty(0, dtype=torch.float32)
    summary: Dict[str, Any] = {
        "policy": "soft_original_downweight_plus_topk_additions",
        "topk_per_hyperedge": int(topk),
        "probability_threshold": float(threshold),
        "addition_strength": float(strength),
        "addition_probability_power": float(addition_probability_power),
        "original_probability_threshold": float(original_threshold),
        "original_downweight_strength": float(original_strength),
        "original_incidence": int(original.sum()),
        "kept_original": int(original.sum()),
        "removed_original": 0,
        "downweighted_original": int(downweighted.sum()),
        "original_weight_mean": float(weights[original].mean()),
        "original_weight_min": float(weights[original].min()),
        "candidate_additions": int((~original).sum()),
        "eligible_additions": int(eligible.sum()),
        "selected_additions": len(selected_indices),
        "selected_probability_mean": (
            float(selected_probability.mean()) if selected_probability.numel() else 0.0
        ),
        "selected_weight_mean": (
            float(selected_weight.mean()) if selected_weight.numel() else 0.0
        ),
    }
    return weights, summary


def compare(args: argparse.Namespace) -> None:
    verify_audit(Path(args.artifact), Path(args.tasks), Path(args.audit))
    if not args.allow_partial_llm:
        no_text.ensure_complete_llm_results(Path(args.tasks), Path(args.llm_results))
    core.RELATION_FEATURE_NAMES = RELATION_FEATURE_NAMES
    artifact = core.load_training_artifact(args.artifact)
    llm_indices, llm_targets, llm_summary = core.load_llm_targets(
        Path(args.llm_results), artifact
    )
    probabilities, student_summary, student_state = core.fit_structure_student(
        artifact["relation_features"], llm_indices, llm_targets,
        alpha=args.ridge_alpha, cv_folds=args.student_cv_folds, seed=args.seed,
    )
    proposed_weight, structure_summary = build_incidence_weights_bounded(
        artifact["candidate_v"], artifact["candidate_e"],
        artifact["candidate_original"], probabilities,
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
    if baseline_path.is_file():
        previous = json.loads(baseline_path.read_text(encoding="utf-8"))
    else:
        previous = {}
    reusable = (
        previous.get("artifact_id") == artifact["artifact_id"]
        and previous.get("method") == "HGNN_original_structure"
        and previous.get("training_parameters") == classifier_config
        and len(previous.get("splits", [])) == count
    )
    if reusable:
        baseline_rows = previous["splits"]
        print(f"Reusing paired HGNN baseline: {baseline_path.resolve()}")
    else:
        baseline_rows = _training_rows(
            artifact, artifact["candidate_original"].float(), config,
            device, args.checkpoint_dir, "baseline"
        )
    proposed_rows = _training_rows(
        artifact, proposed_weight, config, device, args.checkpoint_dir,
        "proposed", structure_summary
    )
    paired_rows = [
        {
            "split": int(proposed["split"]),
            "accuracy_delta": float(proposed["test_accuracy"]) - float(base["test_accuracy"]),
            "macro_f1_delta": float(proposed["test_macro_f1"]) - float(base["test_macro_f1"]),
        }
        for base, proposed in zip(baseline_rows, proposed_rows)
    ]
    payload = {
        "artifact_id": artifact["artifact_id"],
        "dataset": artifact["dataset"],
        "dataset_text_category": "no_raw_text",
        "input_contract": artifact["input_contract"],
        "split_protocol": artifact["split_protocol"],
        "training_protocol": {
            **training_protocol(count),
            "same_seed_and_training_config_for_baseline_and_proposed": True,
        },
        "preflight_test_evaluation": preflight_test_provenance(),
        "paired_baseline_reused": reusable,
        "paired_baseline_source": str(baseline_path.resolve()) if reusable else None,
        "parameter_protocol": artifact["parameter_protocol"],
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
            "splits": paired_rows,
            "aggregate": {
                "accuracy": core.aggregate(paired_rows, "accuracy_delta"),
                "macro_f1": core.aggregate(paired_rows, "macro_f1_delta"),
            },
        },
    }
    no_text.json_dump(Path(args.output), payload)
    print(json.dumps(payload["baseline"]["aggregate"], ensure_ascii=False, indent=2))
    print(json.dumps(payload["proposed"]["aggregate"], ensure_ascii=False, indent=2))
    print(json.dumps(payload["paired_delta_proposed_minus_baseline"]["aggregate"], ensure_ascii=False, indent=2))
    print(f"comparison_results={Path(args.output).resolve()}")


def add_common_files(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--artifact", default=str(DEFAULT_ARTIFACT))
    parser.add_argument("--tasks", default=str(DEFAULT_TASKS))
    parser.add_argument("--audit", default=str(DEFAULT_AUDIT))


def add_training_arguments(parser: argparse.ArgumentParser) -> None:
    core.add_training_arguments(parser)
    structural_keys = {
        "ridge_alpha", "addition_threshold", "addition_strength", "addition_topk",
        "addition_probability_power", "original_threshold", "original_strength",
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

    prepare_parser = subparsers.add_parser("prepare", help="Prepare DBLP numeric-only tasks; no API")
    prepare_parser.add_argument("--source-dir", default=str(DEFAULT_SOURCE_DIR))
    prepare_parser.add_argument("--artifact", default=str(DEFAULT_ARTIFACT))
    prepare_parser.add_argument("--tasks", default=str(DEFAULT_TASKS))
    prepare_parser.add_argument("--audit", default=str(DEFAULT_AUDIT))
    prepare_parser.add_argument("--candidate-topk", type=int, default=3)
    prepare_parser.add_argument("--candidate-dim", type=int, default=128)
    prepare_parser.add_argument("--retrieval-block-size", type=int, default=64)
    prepare_parser.add_argument("--retrieval-device", default="auto", help="auto, cpu, cuda, or cuda:N")
    prepare_parser.add_argument("--llm-budget", type=int, default=400)
    prepare_parser.add_argument("--num-splits", type=int, default=10)
    prepare_parser.add_argument("--seed", type=int, default=2026)
    prepare_parser.add_argument("--validation-seed", type=int, default=2026)
    prepare_parser.set_defaults(func=prepare)

    audit_parser = subparsers.add_parser("audit", help="Recheck source hashes and no-text contract")
    add_common_files(audit_parser)
    audit_parser.set_defaults(func=audit_command)

    query_parser = subparsers.add_parser("query", help="Manually call DashScope/OpenAI")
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

    baseline_parser = subparsers.add_parser("baseline", help="Run paired-protocol HGNN baseline")
    add_training_arguments(baseline_parser)
    baseline_parser.set_defaults(func=baseline, output=str(DEFAULT_BASELINE))

    compare_parser = subparsers.add_parser("compare", help="Run HGNN baseline and LLM/ridge/HGNN")
    add_training_arguments(compare_parser)
    compare_parser.add_argument("--llm-results", default=str(DEFAULT_LLM_RESULTS))
    compare_parser.add_argument("--baseline-results", default=str(DEFAULT_BASELINE))
    compare_parser.add_argument("--ridge-alpha", type=float, default=FROZEN_TRANSFER_CONFIG["ridge_alpha"])
    compare_parser.add_argument("--student-cv-folds", type=int, default=5)
    compare_parser.add_argument("--addition-topk", type=int, default=FROZEN_TRANSFER_CONFIG["addition_topk"])
    compare_parser.add_argument("--addition-threshold", type=float, default=FROZEN_TRANSFER_CONFIG["addition_threshold"])
    compare_parser.add_argument("--addition-strength", type=float, default=FROZEN_TRANSFER_CONFIG["addition_strength"])
    compare_parser.add_argument("--original-threshold", type=float, default=FROZEN_TRANSFER_CONFIG["original_threshold"])
    compare_parser.add_argument("--original-strength", type=float, default=FROZEN_TRANSFER_CONFIG["original_strength"])
    compare_parser.add_argument("--addition-probability-power", type=float, default=FROZEN_TRANSFER_CONFIG["addition_probability_power"])
    compare_parser.add_argument("--allow-partial-llm", action="store_true")
    compare_parser.set_defaults(func=compare, output=str(DEFAULT_COMPARISON))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
