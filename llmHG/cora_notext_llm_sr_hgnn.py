"""Original-paper Cora without raw text: numeric-evidence LLM + HGNN.

This entry point is intentionally separate from ``cora_text_llm_sr_hgnn.py``.
It reuses that file's tested structure-refinement and HGNN routines, but its
data protocol follows the Cora citation-network experiment in the original
HGNN paper and DeepHypergraph example: official Cora files, L1-normalized
1,433-dimensional features, official 140/500/1000 masks, and one hyperedge per
paper consisting of the paper and its one-hop citation neighbours.  Duplicate
neighbourhood hyperedges are merged exactly as DeepHypergraph does.

No title, abstract, raw-text field, vocabulary, or precomputed text embedding
is loaded.  The LLM sees only six anonymous numeric node-hyperedge statistics.
The standard Cora features are bag-of-words-derived numeric attributes, so the
precise claim is "no raw natural-language input", not "no text-derived signal".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parent.parent
LLMHG_ROOT = REPO_ROOT / "llmHG"
if str(LLMHG_ROOT) not in sys.path:
    sys.path.insert(0, str(LLMHG_ROOT))

import cora_text_llm_sr_hgnn as core  # noqa: E402


DEFAULT_SOURCE_DIR = Path.home() / ".dhg" / "datasets" / "cora"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "cora_paper_notext_llm_sr_hgnn"
DEFAULT_ARTIFACT = DEFAULT_OUTPUT_DIR / "cora_paper_notext_artifact.pt"
DEFAULT_TASKS = DEFAULT_OUTPUT_DIR / "cora_paper_notext_llm_tasks.jsonl"
DEFAULT_LLM_RESULTS = DEFAULT_OUTPUT_DIR / "cora_paper_notext_llm_results.jsonl"
DEFAULT_AUDIT = DEFAULT_OUTPUT_DIR / "cora_paper_notext_input_audit.json"
DEFAULT_BASELINE = DEFAULT_OUTPUT_DIR / "cora_paper_notext_hgnn_baseline.json"
DEFAULT_COMPARISON = DEFAULT_OUTPUT_DIR / "cora_paper_notext_comparison.json"
DEFAULT_CHECKPOINTS = DEFAULT_OUTPUT_DIR / "checkpoints"


RELATION_FEATURE_NAMES = (
    "leave_one_out_numeric_feature_cosine",
    "degree_compatibility",
    "node_degree_z",
    "hyperedge_size_z",
    "hyperedge_numeric_feature_compactness",
    "is_original_incidence",
)

STRUCTURE_ONLY_INSTRUCTIONS = """你是超图结构关系评审器。
输入只含候选节点与目标超边之间的数值属性和结构统计，不含名称、文本或类别标签。
请判断该候选节点是否适合属于目标超边。不得猜测类别，不得因为关系原本存在就自动给高分。
probability 在 0 到 1 之间：越接近 1 越适合属于，越接近 0 越不适合。
必须为每个 sample_id 输出且只输出一条结果，并原样返回 sample_id；reason 用一句简短中文。"""

# These were selected on the earlier raw-text Cora experiment's validation
# sets.  They are frozen here before observing this experiment's test results.
FROZEN_TRANSFER_CONFIG: Dict[str, Any] = {
    "hidden_channels": 64,
    "dropout": 0.4,
    "lr": 0.005,
    "weight_decay": 0.0001,
    "epochs": 150,
    "patience": 30,
    "normalization": "symmetric",
    "seed": 2026,
    "num_splits": 10,
    "ridge_alpha": 0.1,
    "addition_threshold": 0.45,
    "addition_strength": 1.0,
    "addition_topk": 2,
    "addition_probability_power": 1.0,
    "original_threshold": 0.0,
    "original_strength": 0.0,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle)


def dense_float_features(value: Any) -> torch.Tensor:
    """Convert the trusted Cora pickle matrix to a contiguous float tensor."""

    try:
        import scipy.sparse as sp  # type: ignore

        if sp.issparse(value):
            value = value.todense()
    except ImportError:
        pass
    return torch.as_tensor(np.asarray(value), dtype=torch.float32).contiguous()


def l1_normalize_rows(features: torch.Tensor) -> torch.Tensor:
    """Match ``dhg.data.Cora``: ``norm_ft(features, ord=1)`` row by row."""

    denominator = torch.linalg.vector_norm(features, ord=1, dim=1, keepdim=True)
    inverse = denominator.reciprocal()
    inverse[torch.isinf(inverse)] = 0.0
    return (features * inverse).contiguous()


def citation_graph_to_paper_hyperedges(
    edge_list: Sequence[Sequence[int]], num_nodes: int
) -> List[List[int]]:
    """Match DeepHypergraph ``Hypergraph.from_graph_kHop(G, k=1)``.

    ``Graph`` treats citation links as undirected and merges duplicate directed
    entries.  ``Hypergraph`` then creates ``{centre} union neighbours`` for
    every node and merges duplicate neighbourhood hyperedges.
    """

    neighbours = [set() for _ in range(num_nodes)]
    for raw_source, raw_target in edge_list:
        source, target = int(raw_source), int(raw_target)
        if not (0 <= source < num_nodes and 0 <= target < num_nodes):
            raise ValueError(f"Citation edge ({source}, {target}) is out of range.")
        if source == target:
            continue
        neighbours[source].add(target)
        neighbours[target].add(source)

    members: List[List[int]] = []
    seen = set()
    for node in range(num_nodes):
        edge = tuple(sorted({node}.union(neighbours[node])))
        if edge not in seen:
            seen.add(edge)
            members.append(list(edge))
    return members


def load_official_masks(
    source_dir: Path, labels: torch.Tensor, num_runs: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[Dict[str, Any]], List[Path]]:
    """Load the fixed Planetoid masks used by the HGNN paper and repeat by run."""

    if num_runs <= 0:
        raise ValueError("--num-runs must be positive.")
    mask_paths = [source_dir / name for name in ("train_mask.pkl", "val_mask.pkl", "test_mask.pkl")]
    masks = [torch.as_tensor(load_pickle(path), dtype=torch.bool).view(-1) for path in mask_paths]
    num_nodes = int(labels.numel())
    if any(mask.numel() != num_nodes for mask in masks):
        raise ValueError("Official Cora masks do not match the feature/label node count.")
    train_mask, val_mask, test_mask = masks
    overlap = (train_mask & val_mask) | (train_mask & test_mask) | (val_mask & test_mask)
    if bool(overlap.any()):
        raise ValueError("Official Cora train/validation/test masks overlap.")
    expected = (140, 500, 1000)
    observed = tuple(int(mask.sum()) for mask in masks)
    if observed != expected:
        raise ValueError(f"Expected original-paper masks {expected}, found {observed}.")
    train_counts = torch.bincount(labels[train_mask], minlength=int(labels.max()) + 1)
    if train_counts.tolist() != [20] * int(train_counts.numel()):
        raise ValueError(f"Expected 20 training nodes per class, found {train_counts.tolist()}.")

    summary = {
        "official_split_reused_for_each_random_initialization": True,
        "train": observed[0],
        "validation": observed[1],
        "test": observed[2],
        "unused": num_nodes - sum(observed),
        "train_class_counts": train_counts.tolist(),
        "validation_class_counts": torch.bincount(
            labels[val_mask], minlength=int(labels.max()) + 1
        ).tolist(),
        "test_class_counts": torch.bincount(
            labels[test_mask], minlength=int(labels.max()) + 1
        ).tolist(),
        "num_random_initialization_runs": num_runs,
    }
    return (
        train_mask.unsqueeze(0).repeat(num_runs, 1),
        val_mask.unsqueeze(0).repeat(num_runs, 1),
        test_mask.unsqueeze(0).repeat(num_runs, 1),
        [dict(summary, run=run) for run in range(num_runs)],
        mask_paths,
    )


def build_numeric_evidence(raw_metrics: torch.Tensor, candidate_index: int) -> str:
    metric = raw_metrics[candidate_index]
    relation = "原结构中已存在" if float(metric[5]) > 0.5 else "待评估的新增候选"
    return "\n".join(
        (
            f"当前关系状态：{relation}",
            f"候选节点与目标超边其余成员的数值属性余弦相似度：{float(metric[0]):.4f}",
            f"候选节点度与超边成员平均度的兼容度：{float(metric[1]):.4f}",
            f"候选节点当前参与超边数：{int(round(float(metric[2])))}",
            f"目标超边当前节点数：{int(round(float(metric[3])))}",
            f"目标超边内部数值属性紧密度：{float(metric[4]):.4f}",
        )
    )


def task_audit(tasks: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    forbidden = (
        "候选论文文本",
        "代表性成员文本",
        "标题：",
        "摘要：",
        "raw_text",
        "raw_texts",
        "title.npy",
        "abstract.npy",
    )
    violations: List[Dict[str, Any]] = []
    for row in tasks:
        evidence = str(row.get("evidence", ""))
        for token in forbidden:
            if token.lower() in evidence.lower():
                violations.append({"sample_id": row.get("sample_id"), "token": token})
    return {
        "task_count": len(tasks),
        "forbidden_evidence_tokens": list(forbidden),
        "violations": violations,
        "passed": not violations,
        "evidence_character_count": int(sum(len(str(row.get("evidence", ""))) for row in tasks)),
    }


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
            "Missing original-paper Cora files. DeepHypergraph normally caches them under "
            f"%USERPROFILE%\\.dhg\\datasets\\cora. Missing: {missing}"
        )

    raw_features = dense_float_features(load_pickle(required_paths["features.pkl"]))
    features = l1_normalize_rows(raw_features)
    labels = torch.as_tensor(load_pickle(required_paths["labels.pkl"]), dtype=torch.long).view(-1)
    edge_list = load_pickle(required_paths["edge_list.pkl"])
    if features.shape != (2708, 1433) or labels.numel() != 2708:
        raise ValueError(
            f"Expected original Cora shape (2708, 1433) and 2708 labels; "
            f"found {tuple(features.shape)} and {labels.numel()}."
        )
    members = citation_graph_to_paper_hyperedges(edge_list, int(features.shape[0]))
    if len(members) != 2590:
        raise ValueError(
            "The DeepHypergraph Cora one-hop construction is expected to produce "
            f"2590 unique hyperedges; found {len(members)}."
        )
    covered_nodes = {node for edge in members for node in edge}
    if len(covered_nodes) != int(features.shape[0]):
        raise ValueError("Original-paper one-hop hypergraph must cover every Cora node.")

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
        str(path.resolve()): sha256_file(path)
        for path in required_paths.values()
    }
    identity = {
        "source_hashes": source_hashes,
        "candidate_topk": args.candidate_topk,
        "candidate_dim": args.candidate_dim,
        "llm_budget": args.llm_budget,
        "num_runs": args.num_runs,
        "seed": args.seed,
        "input_protocol": "original_hgnn_paper_cora_without_raw_natural_language",
        "feature_normalization": "row_l1",
        "hypergraph_construction": "one_hop_citation_neighbourhood_with_centroid",
    }
    artifact_id = hashlib.sha256(
        json.dumps(identity, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:20]
    artifact = {
        "version": 1,
        "artifact_id": artifact_id,
        "dataset": "cora_original_hgnn_paper_no_raw_text",
        "source_path": str(source_dir),
        "source_hashes": source_hashes,
        "features": features,
        "labels": labels,
        "train_masks": train_masks,
        "val_masks": val_masks,
        "test_masks": test_masks,
        "num_classes": int(labels.max()) + 1,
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
            "numeric_feature_provenance": "official Cora 1433-dimensional bag-of-words matrix",
            "feature_normalization": "row-wise L1, matching dhg.data.Cora",
            "hypergraph_source": "official citation graph one-hop neighbourhoods, matching HGNN paper",
            "llm_evidence": "six anonymous numeric node-hyperedge statistics",
        },
        "split_protocol": {
            "source": "official Planetoid split stored by DeepHypergraph dhg.data.Cora",
            "train": 140,
            "validation": 500,
            "test": 1000,
            "unused": 1068,
            "random_initializations": args.num_runs,
            "runs": split_summary,
        },
        "paper_protocol": {
            "paper": "Hypergraph Neural Networks (AAAI 2019)",
            "nodes": 2708,
            "raw_citation_entries": len(edge_list),
            "unique_one_hop_hyperedges_after_DeepHypergraph_merge": len(members),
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
                "evidence": build_numeric_evidence(raw, candidate_index),
            }
        )
    audit_tasks = task_audit(tasks)
    if not audit_tasks["passed"]:
        raise RuntimeError(f"No-text task audit failed: {audit_tasks['violations'][:5]}")
    core.write_jsonl(Path(args.tasks), tasks)

    audit = {
        "artifact_id": artifact_id,
        "status": "passed",
        "protocol": "original HGNN-paper Cora with no raw natural-language input",
        "allowed_files_read_by_prepare": list(source_hashes),
        "explicitly_excluded_inputs": [
            str((REPO_ROOT / "llmHG" / "data" / "dataset" / "cora" / "cora.pt").resolve()),
            str((source_dir / "title.npy").resolve()),
            str((source_dir / "abstract.npy").resolve()),
            str((REPO_ROOT / "llmHG" / "data" / "text_emb" / "cora").resolve()),
            str((REPO_ROOT / "data" / "trad_data" / "cocitation" / "cora").resolve()),
        ],
        "input_contract": artifact["input_contract"],
        "task_audit": audit_tasks,
        "shape": {
            "nodes": int(features.shape[0]),
            "numeric_features": int(features.shape[1]),
            "classes": int(artifact["num_classes"]),
            "hyperedges": len(members),
            "original_incidences": int(original_v.numel()),
            "candidate_additions": int((candidate_original <= 0.5).sum()),
        },
        "split_summary": split_summary,
    }
    json_dump(Path(args.audit), audit)

    print("Prepared original-HGNN-paper Cora without raw text")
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
    artifact = core.load_training_artifact(str(artifact_path))
    contract = artifact.get("input_contract", {})
    forbidden_flags = (
        "uses_title",
        "uses_abstract",
        "uses_raw_text",
        "uses_precomputed_text_embedding",
    )
    bad_flags = [name for name in forbidden_flags if bool(contract.get(name))]
    tasks = core.read_jsonl(tasks_path)
    checked = task_audit(tasks)
    if bad_flags or not checked["passed"] or artifact.get("text_source") is not None:
        raise RuntimeError(
            f"No-text audit failed: flags={bad_flags}, violations={checked['violations'][:5]}"
        )
    stored = json.loads(audit_path.read_text(encoding="utf-8"))
    if stored.get("artifact_id") != artifact.get("artifact_id"):
        raise ValueError("Audit artifact_id does not match the artifact.")
    for source, expected_hash in artifact.get("source_hashes", {}).items():
        if sha256_file(Path(source)) != expected_hash:
            raise ValueError(f"Source hash changed: {source}")
    return {"artifact": artifact, "tasks": tasks, "task_audit": checked, "stored": stored}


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
    payload["dataset"] = "cora_original_hgnn_paper_no_raw_text"
    payload["input_contract"] = artifact["input_contract"]
    payload["split_protocol"] = artifact["split_protocol"]
    payload["paper_protocol"] = artifact["paper_protocol"]
    payload["parameter_protocol"] = {
        "selection": "frozen transfer from prior Cora raw-text validation experiment",
        "no_tuning_on_this_experiment_test_set": True,
        "frozen_config": FROZEN_TRANSFER_CONFIG,
        "checkpoint_selection": "validation macro-F1; test read once after selection",
    }
    payload["result_kind"] = result_kind
    if result_kind == "comparison":
        payload["proposed"]["method"] = (
            "numeric_evidence_LLM_ridge_distilled_conservative_topk_HGNN"
        )
        # The reused ridge helper historically names its cosine/compactness
        # inputs "text" features.  In this experiment those tensors come from
        # the anonymous numeric feature matrix, so persist the truthful names.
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
    json_dump(path, payload)


def baseline(args: argparse.Namespace) -> None:
    verify_audit(Path(args.artifact), Path(args.tasks), Path(args.audit))
    core.baseline(args)
    patch_result_metadata(Path(args.output), Path(args.artifact), "baseline")


def ensure_complete_llm_results(tasks_path: Path, results_path: Path) -> None:
    tasks = core.read_jsonl(tasks_path)
    results = core.read_jsonl(results_path)
    expected = {int(row["sample_id"]) for row in tasks}
    observed = {int(row["sample_id"]) for row in results}
    if observed != expected:
        missing = sorted(expected - observed)
        extra = sorted(observed - expected)
        raise ValueError(
            f"LLM results are incomplete or misaligned: expected={len(expected)} "
            f"observed={len(observed)} missing={missing[:10]} extra={extra[:10]}"
        )


def compare(args: argparse.Namespace) -> None:
    verify_audit(Path(args.artifact), Path(args.tasks), Path(args.audit))
    if not args.allow_partial_llm:
        ensure_complete_llm_results(Path(args.tasks), Path(args.llm_results))
    core.RELATION_FEATURE_NAMES = RELATION_FEATURE_NAMES
    core.compare(args)
    patch_result_metadata(Path(args.output), Path(args.artifact), "comparison")


def add_common_files(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--artifact", default=str(DEFAULT_ARTIFACT))
    parser.add_argument("--tasks", default=str(DEFAULT_TASKS))
    parser.add_argument("--audit", default=str(DEFAULT_AUDIT))


def add_training_arguments(parser: argparse.ArgumentParser) -> None:
    core.add_training_arguments(parser)
    parser.set_defaults(
        artifact=str(DEFAULT_ARTIFACT),
        checkpoint_dir=str(DEFAULT_CHECKPOINTS),
        **{key: value for key, value in FROZEN_TRANSFER_CONFIG.items() if key not in {
            "ridge_alpha",
            "addition_threshold",
            "addition_strength",
            "addition_topk",
            "addition_probability_power",
            "original_threshold",
            "original_strength",
        }},
    )
    parser.add_argument("--tasks", default=str(DEFAULT_TASKS))
    parser.add_argument("--audit", default=str(DEFAULT_AUDIT))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser(
        "prepare", help="Prepare original-paper Cora numeric-only tasks; no API"
    )
    prepare_parser.add_argument("--source-dir", default=str(DEFAULT_SOURCE_DIR))
    prepare_parser.add_argument("--artifact", default=str(DEFAULT_ARTIFACT))
    prepare_parser.add_argument("--tasks", default=str(DEFAULT_TASKS))
    prepare_parser.add_argument("--audit", default=str(DEFAULT_AUDIT))
    prepare_parser.add_argument("--candidate-topk", type=int, default=3)
    prepare_parser.add_argument("--candidate-dim", type=int, default=128)
    prepare_parser.add_argument("--retrieval-block-size", type=int, default=128)
    prepare_parser.add_argument("--llm-budget", type=int, default=400)
    prepare_parser.add_argument(
        "--num-runs",
        type=int,
        default=FROZEN_TRANSFER_CONFIG["num_splits"],
        help="Repeat the one official 140/500/1000 split with different model seeds.",
    )
    prepare_parser.add_argument("--seed", type=int, default=2026)
    prepare_parser.set_defaults(func=prepare)

    audit_parser = subparsers.add_parser("audit", help="Recheck hashes and no-text contract")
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
    compare_parser.add_argument("--original-threshold", type=float, default=0.0)
    compare_parser.add_argument("--original-strength", type=float, default=0.0)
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
