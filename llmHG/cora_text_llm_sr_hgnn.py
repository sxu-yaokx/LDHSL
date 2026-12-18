"""Text-aware LLM structure refinement for Cora, compared with untouched HGNN.

This is a self-contained experiment entry point.  It deliberately uses
``llmHG/data/dataset/cora/cora.pt`` because that single PyG object stores
``x``, ``y``, the ten official masks, the citation graph, and ``raw_texts`` in
one node order.  The separate ``title.npy`` / ``abstract.npy`` files are not
used: this repository's own alignment checks show that their order cannot be
reliably matched to the DHG-Bench pickle order.

Pipeline
--------
1. ``prepare`` converts the citation graph to an ego hypergraph (one hyperedge
   per paper: the paper plus all one-hop neighbours), retrieves a few possible
   node-hyperedge additions, computes label-free relation features, and writes
   a fixed-budget JSONL file containing raw-text prompts.
2. ``query`` is the only command that calls an API.  It defaults to DashScope's
   OpenAI-compatible Chat API (and optionally supports the OpenAI Responses
   API), requests structured JSON, and caches every result.
3. ``baseline`` trains the repository's original ``HCHA`` implementation in
   its symmetric-normalisation HGNN branch on the original binary incidence.
4. ``compare`` distils the cached LLM scores once with a label-free ridge
   regressor, keeps every original incidence, conservatively adds at most one
   high-confidence node per hyperedge, freezes that structure, and compares a
   soft-incidence HGNN with the untouched baseline on identical Cora splits.

No class label or class name is put into an LLM prompt.  No existing source
file is modified or monkey-patched.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F


REPO_ROOT = Path(__file__).resolve().parent.parent
DHGBENCH_ROOT = REPO_ROOT / "dhgbench"
if str(DHGBENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(DHGBENCH_ROOT))

# This is the untouched repository implementation used by the baseline.
from lib_models.HNN.hgnn import HCHA  # noqa: E402


DEFAULT_SOURCE = REPO_ROOT / "llmHG" / "data" / "dataset" / "cora" / "cora.pt"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "cora_text_llm_sr_hgnn"
DEFAULT_ARTIFACT = DEFAULT_OUTPUT_DIR / "cora_text_artifact.pt"
DEFAULT_TASKS = DEFAULT_OUTPUT_DIR / "cora_text_llm_tasks.jsonl"
DEFAULT_LLM_RESULTS = DEFAULT_OUTPUT_DIR / "cora_text_llm_results.jsonl"
DEFAULT_BASELINE_RESULTS = DEFAULT_OUTPUT_DIR / "cora_text_hgnn_baseline.json"
DEFAULT_COMPARISON_RESULTS = DEFAULT_OUTPUT_DIR / "cora_text_comparison_ridge_top1.json"

DASHSCOPE_BASE_URL_CN = "https://dashscope.aliyuncs.com/compatible-mode/v1"
OPENAI_BASE_URL = "https://api.openai.com/v1"

RELATION_FEATURE_NAMES = (
    "leave_one_out_text_cosine",
    "degree_compatibility",
    "node_degree_z",
    "hyperedge_size_z",
    "hyperedge_text_compactness",
    "is_original_incidence",
)


@dataclass
class CoraTextBundle:
    features: torch.Tensor
    labels: torch.Tensor
    graph_edge_index: torch.Tensor
    raw_texts: List[str]
    train_masks: torch.Tensor
    val_masks: torch.Tensor
    test_masks: torch.Tensor
    num_classes: int


def torch_load(path: Path) -> Any:
    """Load trusted local experiment data on old and new PyTorch versions."""

    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]], mode: str = "w") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open(mode, encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_number}")
            rows.append(value)
    return rows


def as_mask_stack(values: Any, num_nodes: int, name: str) -> torch.Tensor:
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(f"cora.pt.{name} must be a non-empty list of masks.")
    masks = torch.stack([torch.as_tensor(mask).view(-1).bool().cpu() for mask in values])
    if masks.shape[1] != num_nodes:
        raise ValueError(f"{name} has {masks.shape[1]} nodes; expected {num_nodes}.")
    return masks


def load_cora_text(source: Path) -> CoraTextBundle:
    """Step 1: load internally aligned Cora text/features/labels/splits."""

    if not source.is_file():
        raise FileNotFoundError(f"Cora text dataset not found: {source}")
    data = torch_load(source)
    required = ("x", "y", "edge_index", "train_masks", "val_masks", "test_masks")
    missing = [name for name in required if not hasattr(data, name)]
    if missing:
        raise ValueError(f"cora.pt is missing attributes: {missing}")

    features = torch.as_tensor(data.x).float().cpu()
    labels = torch.as_tensor(data.y).long().view(-1).cpu()
    graph_edge_index = torch.as_tensor(data.edge_index).long().cpu()
    num_nodes = features.shape[0]
    if labels.numel() != num_nodes:
        raise ValueError(f"Feature rows ({num_nodes}) and labels ({labels.numel()}) differ.")
    if graph_edge_index.ndim != 2 or graph_edge_index.shape[0] != 2:
        raise ValueError("cora.pt.edge_index must have shape [2, num_graph_edges].")
    if graph_edge_index.numel() and (
        int(graph_edge_index.min()) < 0 or int(graph_edge_index.max()) >= num_nodes
    ):
        raise ValueError("cora.pt.edge_index contains an invalid node id.")

    raw = getattr(data, "raw_texts", None)
    if raw is None:
        raw = getattr(data, "raw_text", None)
    if not isinstance(raw, (list, tuple)) or len(raw) != num_nodes:
        raise ValueError(
            "cora.pt must contain raw_texts/raw_text with exactly one string per feature row."
        )
    raw_texts = [" ".join(str(text).split()) for text in raw]
    if sum(bool(text) for text in raw_texts) != num_nodes:
        raise ValueError("Every Cora node must have non-empty raw text for this experiment.")

    train_masks = as_mask_stack(data.train_masks, num_nodes, "train_masks")
    val_masks = as_mask_stack(data.val_masks, num_nodes, "val_masks")
    test_masks = as_mask_stack(data.test_masks, num_nodes, "test_masks")
    if not (train_masks.shape == val_masks.shape == test_masks.shape):
        raise ValueError("Train/validation/test mask counts do not match.")
    for split in range(train_masks.shape[0]):
        overlap = (
            (train_masks[split] & val_masks[split])
            | (train_masks[split] & test_masks[split])
            | (val_masks[split] & test_masks[split])
        )
        if bool(overlap.any()):
            raise ValueError(f"Split {split} contains overlapping masks.")
        covered = train_masks[split] | val_masks[split] | test_masks[split]
        if int(covered.sum()) != num_nodes:
            raise ValueError(f"Split {split} does not cover all nodes.")

    return CoraTextBundle(
        features=features,
        labels=labels,
        graph_edge_index=graph_edge_index,
        raw_texts=raw_texts,
        train_masks=train_masks,
        val_masks=val_masks,
        test_masks=test_masks,
        num_classes=int(labels.max()) + 1,
    )


def citation_graph_to_ego_hyperedges(
    graph_edge_index: torch.Tensor, num_nodes: int
) -> List[List[int]]:
    """Step 2: edge e_i contains paper i and all one-hop citation neighbours."""

    members = [{node} for node in range(num_nodes)]
    for source, target in graph_edge_index.t().tolist():
        source, target = int(source), int(target)
        members[source].add(target)
        members[target].add(source)
    return [sorted(edge) for edge in members]


def projection_for_retrieval(features: torch.Tensor, dim: int, seed: int) -> torch.Tensor:
    """Fixed label-free projection used for candidate retrieval and relation evidence."""

    x = features.float().cpu()
    if dim > 0 and x.shape[1] > dim:
        generator = torch.Generator().manual_seed(seed)
        projection = torch.randn(x.shape[1], dim, generator=generator) / math.sqrt(dim)
        x = x @ projection
    x = x - x.mean(dim=0, keepdim=True)
    x = x / x.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)
    return F.normalize(x, p=2, dim=1, eps=1e-12)


def flatten_members(members: Sequence[Sequence[int]]) -> Tuple[torch.Tensor, torch.Tensor]:
    vertices: List[int] = []
    edges: List[int] = []
    for edge_id, nodes in enumerate(members):
        vertices.extend(map(int, nodes))
        edges.extend([edge_id] * len(nodes))
    return torch.tensor(vertices, dtype=torch.long), torch.tensor(edges, dtype=torch.long)


def edge_statistics(
    embedding: torch.Tensor,
    members: Sequence[Sequence[int]],
    original_v: torch.Tensor,
    original_e: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    num_nodes = embedding.shape[0]
    num_edges = len(members)
    node_degree = torch.bincount(original_v, minlength=num_nodes).float()
    edge_size = torch.bincount(original_e, minlength=num_edges).float()

    edge_sum = torch.zeros(num_edges, embedding.shape[1], dtype=embedding.dtype)
    edge_sum.index_add_(0, original_e, embedding[original_v])
    centroid = F.normalize(edge_sum, p=2, dim=1, eps=1e-12)
    member_cosine = (embedding[original_v] * centroid[original_e]).sum(dim=1)
    compactness_sum = torch.zeros(num_edges, dtype=embedding.dtype)
    compactness_sum.index_add_(0, original_e, member_cosine)
    compactness = compactness_sum / edge_size.clamp_min(1.0)

    degree_sum = torch.zeros(num_edges, dtype=embedding.dtype)
    degree_sum.index_add_(0, original_e, node_degree[original_v])
    mean_member_degree = degree_sum / edge_size.clamp_min(1.0)
    return {
        "node_degree": node_degree,
        "edge_size": edge_size,
        "edge_sum": edge_sum,
        "centroid": centroid,
        "compactness": compactness,
        "mean_member_degree": mean_member_degree,
    }


def build_candidate_pairs(
    embedding: torch.Tensor,
    members: Sequence[Sequence[int]],
    centroids: torch.Tensor,
    topk: int,
    block_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep every original incidence and retrieve top-k additions per hyperedge."""

    if topk < 0:
        raise ValueError("--candidate-topk must be non-negative.")
    if block_size <= 0:
        raise ValueError("--retrieval-block-size must be positive.")
    num_nodes = embedding.shape[0]
    num_edges = len(members)
    additions: List[List[int]] = [[] for _ in range(num_edges)]
    retrieve_k = min(topk, num_nodes)
    if retrieve_k:
        for start in range(0, num_edges, block_size):
            stop = min(start + block_size, num_edges)
            scores = embedding @ centroids[start:stop].T
            for edge_id in range(start, stop):
                member_ids = torch.tensor(members[edge_id], dtype=torch.long)
                scores[member_ids, edge_id - start] = -float("inf")
            values, indices = torch.topk(scores, k=retrieve_k, dim=0)
            for offset, edge_id in enumerate(range(start, stop)):
                valid = torch.isfinite(values[:, offset])
                additions[edge_id] = indices[valid, offset].tolist()

    candidate_v: List[int] = []
    candidate_e: List[int] = []
    candidate_original: List[float] = []
    for edge_id, edge_members in enumerate(members):
        original_set = set(edge_members)
        for node in sorted(original_set.union(additions[edge_id])):
            candidate_v.append(node)
            candidate_e.append(edge_id)
            candidate_original.append(float(node in original_set))
    return (
        torch.tensor(candidate_v, dtype=torch.long),
        torch.tensor(candidate_e, dtype=torch.long),
        torch.tensor(candidate_original, dtype=torch.float32),
    )


def standardize(values: torch.Tensor) -> torch.Tensor:
    return (values - values.mean()) / values.std(unbiased=False).clamp_min(1e-6)


def relation_features(
    embedding: torch.Tensor,
    candidate_v: torch.Tensor,
    candidate_e: torch.Tensor,
    candidate_original: torch.Tensor,
    stats: Dict[str, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Step 3: label-free evidence, using leave-one-out similarity for deletions."""

    pair_centroid = stats["centroid"][candidate_e].clone()
    original_mask = candidate_original > 0.5
    non_singleton = original_mask & (stats["edge_size"][candidate_e] > 1)
    singleton = original_mask & ~non_singleton
    if bool(non_singleton.any()):
        loo_sum = (
            stats["edge_sum"][candidate_e[non_singleton]]
            - embedding[candidate_v[non_singleton]]
        )
        pair_centroid[non_singleton] = F.normalize(loo_sum, p=2, dim=1, eps=1e-12)
    if bool(singleton.any()):
        pair_centroid[singleton] = 0.0

    text_cosine = (embedding[candidate_v] * pair_centroid).sum(dim=1)
    mean_degree = stats["mean_member_degree"][candidate_e]
    degree_compatibility = torch.exp(
        -torch.abs(
            torch.log1p(stats["node_degree"][candidate_v]) - torch.log1p(mean_degree)
        )
    )
    node_degree_z = standardize(torch.log1p(stats["node_degree"]))[candidate_v]
    edge_size_z = standardize(torch.log1p(stats["edge_size"]))[candidate_e]
    compactness = stats["compactness"][candidate_e]

    learned = torch.stack(
        (
            text_cosine,
            degree_compatibility,
            node_degree_z,
            edge_size_z,
            compactness,
            candidate_original,
        ),
        dim=1,
    ).float()
    raw = torch.stack(
        (
            text_cosine,
            degree_compatibility,
            stats["node_degree"][candidate_v],
            stats["edge_size"][candidate_e],
            compactness,
            candidate_original,
        ),
        dim=1,
    ).float()
    return learned, raw, pair_centroid


def balanced_sample(original: torch.Tensor, budget: int, seed: int) -> torch.Tensor:
    """Step 4: fixed API budget, balanced between keep/delete and add decisions."""

    if budget <= 0:
        raise ValueError("--llm-budget must be positive.")
    generator = torch.Generator().manual_seed(seed)
    positives = (original > 0.5).nonzero(as_tuple=False).view(-1)
    negatives = (original <= 0.5).nonzero(as_tuple=False).view(-1)
    budget = min(int(budget), int(original.numel()))
    target_pos = min(int(positives.numel()), (budget + 1) // 2)
    target_neg = min(int(negatives.numel()), budget // 2)
    parts: List[torch.Tensor] = []
    if target_pos:
        parts.append(positives[torch.randperm(positives.numel(), generator=generator)[:target_pos]])
    if target_neg:
        parts.append(negatives[torch.randperm(negatives.numel(), generator=generator)[:target_neg]])
    selected = torch.cat(parts) if parts else torch.empty(0, dtype=torch.long)
    if selected.numel() < budget:
        selected_set = set(selected.tolist())
        remaining = torch.tensor(
            [idx for idx in range(original.numel()) if idx not in selected_set], dtype=torch.long
        )
        extra_count = budget - selected.numel()
        selected = torch.cat(
            (selected, remaining[torch.randperm(remaining.numel(), generator=generator)[:extra_count]])
        )
    return selected[torch.randperm(selected.numel(), generator=generator)]


def compact_text(text: str, max_chars: int) -> str:
    text = " ".join(str(text).split())
    if len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - 3)].rstrip() + "..."


def representative_members(
    edge_members: Sequence[int],
    excluded_node: int,
    embedding: torch.Tensor,
    centroid: torch.Tensor,
    limit: int,
) -> List[int]:
    candidates = [int(node) for node in edge_members if int(node) != excluded_node]
    candidates.sort(key=lambda node: float(embedding[node] @ centroid), reverse=True)
    return candidates[:limit]


def build_evidence(
    candidate_index: int,
    candidate_v: torch.Tensor,
    candidate_e: torch.Tensor,
    raw_metrics: torch.Tensor,
    pair_centroids: torch.Tensor,
    members: Sequence[Sequence[int]],
    embedding: torch.Tensor,
    raw_texts: Sequence[str],
    max_node_chars: int,
    max_member_chars: int,
    max_member_texts: int,
) -> str:
    node = int(candidate_v[candidate_index])
    edge = int(candidate_e[candidate_index])
    metric = raw_metrics[candidate_index]
    current = "当前属于" if float(metric[5]) > 0.5 else "当前不属于"
    lines = [
        f"候选论文文本：{compact_text(raw_texts[node], max_node_chars)}",
        f"该论文{current}目标超边。",
        f"候选论文与目标超边其余成员的文本特征余弦相似度：{float(metric[0]):.4f}",
        f"节点度兼容度：{float(metric[1]):.4f}",
        f"候选论文当前参与超边数：{int(round(float(metric[2])))}",
        f"目标超边当前论文数：{int(round(float(metric[3])))}",
        f"目标超边内部文本紧密度：{float(metric[4]):.4f}",
    ]
    reps = representative_members(
        members[edge], node, embedding, pair_centroids[candidate_index], max_member_texts
    )
    if reps:
        lines.append("目标超边代表性成员文本：")
        for rank, member in enumerate(reps, start=1):
            lines.append(f"成员{rank}：{compact_text(raw_texts[member], max_member_chars)}")
    return "\n".join(lines)


def prepare(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    source = Path(args.source).resolve()
    bundle = load_cora_text(source)
    members = citation_graph_to_ego_hyperedges(bundle.graph_edge_index, bundle.features.shape[0])
    embedding = projection_for_retrieval(bundle.features, args.candidate_dim, args.seed)
    original_v, original_e = flatten_members(members)
    stats = edge_statistics(embedding, members, original_v, original_e)
    candidate_v, candidate_e, candidate_original = build_candidate_pairs(
        embedding,
        members,
        stats["centroid"],
        topk=args.candidate_topk,
        block_size=args.retrieval_block_size,
    )
    learned, raw, pair_centroids = relation_features(
        embedding, candidate_v, candidate_e, candidate_original, stats
    )
    sampled = balanced_sample(candidate_original, args.llm_budget, args.seed)

    source_hash = sha256_file(source)
    identity_payload = {
        "source_sha256": source_hash,
        "candidate_topk": args.candidate_topk,
        "candidate_dim": args.candidate_dim,
        "llm_budget": args.llm_budget,
        "seed": args.seed,
    }
    artifact_id = hashlib.sha256(
        json.dumps(identity_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:20]
    artifact = {
        "version": 1,
        "artifact_id": artifact_id,
        "dataset": "cora_text",
        "source_path": str(source),
        "source_sha256": source_hash,
        "features": bundle.features,
        "labels": bundle.labels,
        "train_masks": bundle.train_masks,
        "val_masks": bundle.val_masks,
        "test_masks": bundle.test_masks,
        "num_classes": bundle.num_classes,
        "num_nodes": bundle.features.shape[0],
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
        "text_source": "cora.pt.raw_texts",
    }
    artifact_path = Path(args.artifact)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, artifact_path)

    tasks = []
    for sample_id, candidate_index in enumerate(sampled.tolist()):
        tasks.append(
            {
                "artifact_id": artifact_id,
                "sample_id": sample_id,
                "candidate_index": candidate_index,
                "node_id": int(candidate_v[candidate_index]),
                "hyperedge_id": int(candidate_e[candidate_index]),
                "is_original_incidence": bool(candidate_original[candidate_index] > 0.5),
                "evidence": build_evidence(
                    candidate_index,
                    candidate_v,
                    candidate_e,
                    raw,
                    pair_centroids,
                    members,
                    embedding,
                    bundle.raw_texts,
                    args.max_node_text_chars,
                    args.max_member_text_chars,
                    args.max_member_texts,
                ),
            }
        )
    write_jsonl(Path(args.tasks), tasks)

    num_original = int(candidate_original.sum())
    print("Prepared internally aligned text Cora")
    print(f"artifact_id={artifact_id}")
    print(
        f"nodes={bundle.features.shape[0]} hyperedges={len(members)} "
        f"original_incidence={num_original} candidate_additions={candidate_original.numel()-num_original}"
    )
    print(
        f"splits={bundle.train_masks.shape[0]} "
        f"split0(train/val/test)={int(bundle.train_masks[0].sum())}/"
        f"{int(bundle.val_masks[0].sum())}/{int(bundle.test_masks[0].sum())}"
    )
    print(f"llm_tasks={len(tasks)} text_source=cora.pt.raw_texts")
    print(f"artifact={artifact_path.resolve()}")
    print(f"tasks={Path(args.tasks).resolve()}")


LLM_INSTRUCTIONS = """你是超图结构评审器。目标超边是一组主题或语义相关的论文。
根据候选论文文本、目标超边代表性成员文本和数值结构证据，判断候选论文是否应该属于目标超边。
不得猜测或输出数据集类别标签，不得因为关系原本存在就自动保留。
probability在0到1之间：越接近1越应该属于，越接近0越不应该属于。
必须对输入的每个样本输出且只输出一条结果，并原样返回sample_id。reason使用一句简短中文。"""


def response_output_text(payload: Dict[str, Any]) -> str:
    if isinstance(payload.get("output_text"), str) and payload["output_text"]:
        return str(payload["output_text"])
    chunks: List[str] = []
    for item in payload.get("output", []):
        if item.get("type") != "message":
            continue
        for content in item.get("content", []):
            if content.get("type") == "output_text":
                chunks.append(str(content.get("text", "")))
    if not chunks:
        raise ValueError("API response contains no output_text.")
    return "".join(chunks)


def parse_json_object(text: str) -> Dict[str, Any]:
    """Parse an API JSON-object reply, tolerating an unnecessary code fence."""

    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].strip().lower() in {"```", "```json"}:
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("The API reply must be one JSON object.")
    return parsed


def validate_scores(
    parsed: Dict[str, Any], batch: Sequence[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Validate that the model returned exactly one valid score per sample."""

    scores = parsed.get("scores")
    if not isinstance(scores, list):
        raise ValueError("The API reply is missing the scores array.")
    try:
        expected = {int(row["sample_id"]) for row in batch}
        returned = {int(row["sample_id"]) for row in scores}
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Every score must contain an integer sample_id.") from exc
    if returned != expected or len(scores) != len(batch):
        raise ValueError(f"Expected sample ids {sorted(expected)}, got {sorted(returned)}")
    for score in scores:
        if "probability" not in score or "reason" not in score:
            raise ValueError("Every score must contain probability and reason.")
        probability = float(score["probability"])
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError(f"Invalid probability: {probability}")
    return scores


def call_responses_api(
    batch: Sequence[Dict[str, Any]],
    model: str,
    api_key: str,
    base_url: str,
    timeout: float,
    max_output_tokens: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], str]:
    """Step 5: the only network/API operation in this program."""

    input_text = "\n\n".join(
        f"[样本 {int(row['sample_id'])}]\n{row['evidence']}" for row in batch
    )
    schema = {
        "type": "object",
        "properties": {
            "scores": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "sample_id": {"type": "integer"},
                        "probability": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "reason": {"type": "string"},
                    },
                    "required": ["sample_id", "probability", "reason"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["scores"],
        "additionalProperties": False,
    }
    request_payload = {
        "model": model,
        "instructions": LLM_INSTRUCTIONS,
        "input": input_text,
        "text": {
            "format": {
                "type": "json_schema",
                "name": "hypergraph_membership_scores",
                "strict": True,
                "schema": schema,
            }
        },
        "max_output_tokens": max_output_tokens,
        "store": False,
    }
    response = requests.post(
        base_url.rstrip("/") + "/responses",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=request_payload,
        timeout=timeout,
    )
    if not response.ok:
        raise RuntimeError(f"API error {response.status_code}: {response.text[:1200]}")
    payload = response.json()
    parsed = parse_json_object(response_output_text(payload))
    scores = validate_scores(parsed, batch)
    return scores, payload.get("usage", {}), str(payload.get("id", ""))


def call_dashscope_chat_api(
    batch: Sequence[Dict[str, Any]],
    model: str,
    api_key: str,
    base_url: str,
    timeout: float,
    max_output_tokens: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], str]:
    """Call DashScope through its OpenAI-compatible Chat Completions endpoint."""

    input_text = "\n\n".join(
        f"[样本 {int(row['sample_id'])}]\n{row['evidence']}" for row in batch
    )
    json_contract = """请严格按照 JSON 格式输出一个对象，不要输出 Markdown 或额外文字：
{"scores":[{"sample_id":整数,"probability":0到1之间的小数,"reason":"一句简短中文"}]}
scores 必须覆盖输入的每个 sample_id，不能遗漏、重复或增加。"""
    request_payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": LLM_INSTRUCTIONS + "\n" + json_contract},
            {"role": "user", "content": input_text + "\n\n" + json_contract},
        ],
        "response_format": {"type": "json_object"},
        "max_completion_tokens": max_output_tokens,
        "enable_thinking": False,
        "stream": False,
    }
    response = requests.post(
        base_url.rstrip("/") + "/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=request_payload,
        timeout=timeout,
    )
    if not response.ok:
        raise RuntimeError(f"DashScope API error {response.status_code}: {response.text[:1200]}")
    payload = response.json()
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("DashScope response contains no choices[0].message.content.") from exc
    if not isinstance(content, str) or not content.strip():
        raise ValueError("DashScope response message content is empty.")
    scores = validate_scores(parse_json_object(content), batch)
    return scores, payload.get("usage", {}), str(payload.get("id", ""))


def query(args: argparse.Namespace) -> None:
    defaults = {
        "dashscope": {
            "api_key_env": "DASHSCOPE_API_KEY",
            "base_url": DASHSCOPE_BASE_URL_CN,
            "model": "qwen-plus",
        },
        "openai": {
            "api_key_env": "OPENAI_API_KEY",
            "base_url": OPENAI_BASE_URL,
            "model": "gpt-5-mini",
        },
    }
    provider_defaults = defaults[args.provider]
    api_key_env = args.api_key_env or provider_defaults["api_key_env"]
    base_url = args.base_url or provider_defaults["base_url"]
    model = args.model or provider_defaults["model"]
    api_key = os.environ.get(api_key_env, "").strip()
    if not api_key:
        raise EnvironmentError(f"Environment variable {api_key_env} is not set.")
    if args.batch_size <= 0 or args.max_retries <= 0:
        raise ValueError("--batch-size and --max-retries must be positive.")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive when provided.")
    tasks = read_jsonl(Path(args.tasks))
    if not tasks:
        raise ValueError("Task JSONL is empty.")
    artifact_ids = {str(row.get("artifact_id", "")) for row in tasks}
    if len(artifact_ids) != 1 or "" in artifact_ids:
        raise ValueError("All tasks must share one non-empty artifact_id.")
    artifact_id = next(iter(artifact_ids))
    all_task_by_id = {int(row["sample_id"]): row for row in tasks}
    if len(all_task_by_id) != len(tasks):
        raise ValueError("Task JSONL contains duplicate sample_id values.")
    selected_tasks = tasks[: args.limit] if args.limit is not None else tasks

    output_path = Path(args.results)
    if output_path.exists() and not args.resume:
        output_path.unlink()
    completed: Dict[int, Dict[str, Any]] = {}
    if output_path.exists():
        for row in read_jsonl(output_path):
            if str(row.get("artifact_id", "")) != artifact_id:
                raise ValueError("Existing result artifact_id does not match the current tasks.")
            sample_id = int(row["sample_id"])
            task = all_task_by_id.get(sample_id)
            if task is None or int(row["candidate_index"]) != int(task["candidate_index"]):
                raise ValueError(f"Existing result sample {sample_id} does not match the task file.")
            completed[sample_id] = row
    pending = [row for row in selected_tasks if int(row["sample_id"]) not in completed]

    total_input = total_output = total_tokens = 0
    print(
        f"provider={args.provider} model={model} endpoint={base_url.rstrip('/')} "
        f"selected={len(selected_tasks)} pending={len(pending)}"
    )
    for start in range(0, len(pending), args.batch_size):
        batch = pending[start : start + args.batch_size]
        last_error: Optional[Exception] = None
        for attempt in range(args.max_retries):
            try:
                api_call = (
                    call_dashscope_chat_api
                    if args.provider == "dashscope"
                    else call_responses_api
                )
                scores, usage, response_id = api_call(
                    batch=batch,
                    model=model,
                    api_key=api_key,
                    base_url=base_url,
                    timeout=args.timeout,
                    max_output_tokens=args.max_output_tokens,
                )
                task_by_id = {int(row["sample_id"]): row for row in batch}
                rows = []
                for score in scores:
                    sample_id = int(score["sample_id"])
                    task = task_by_id[sample_id]
                    rows.append(
                        {
                            "artifact_id": artifact_id,
                            "sample_id": sample_id,
                            "candidate_index": int(task["candidate_index"]),
                            "node_id": int(task["node_id"]),
                            "hyperedge_id": int(task["hyperedge_id"]),
                            "probability": float(score["probability"]),
                            "reason": str(score["reason"]),
                            "provider": args.provider,
                            "model": model,
                            "response_id": response_id,
                        }
                    )
                write_jsonl(output_path, rows, mode="a")
                total_input += int(
                    usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0
                )
                total_output += int(
                    usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0
                )
                total_tokens += int(usage.get("total_tokens", 0) or 0)
                print(f"Completed {min(start + len(batch), len(pending))}/{len(pending)} pending tasks")
                last_error = None
                break
            except requests.exceptions.SSLError as exc:
                raise RuntimeError(
                    "HTTPS certificate verification failed before the API returned a response. "
                    "Check whether a network login gateway or proxy is replacing the "
                    "DashScope certificate, then retry on a network with a valid "
                    "certificate. Do not disable certificate verification or lower "
                    "the OpenSSL security level."
                ) from exc
            except (requests.RequestException, RuntimeError, ValueError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt + 1 < args.max_retries:
                    delay = min(2**attempt, 30)
                    print(f"Batch failed ({exc}); retrying in {delay}s", file=sys.stderr)
                    time.sleep(delay)
        if last_error is not None:
            raise RuntimeError(f"API batch failed after {args.max_retries} attempts") from last_error
    print(f"results={output_path.resolve()}")
    print(f"new_usage input={total_input} output={total_output} total={total_tokens}")


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Return one-based average ranks, including deterministic tie handling."""

    values = np.asarray(values, dtype=float).reshape(-1)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(values.size, dtype=float)
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    return ranks


def correlation(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=float).reshape(-1)
    right = np.asarray(right, dtype=float).reshape(-1)
    if left.size != right.size or left.size < 2:
        return 0.0
    left_centered = left - left.mean()
    right_centered = right - right.mean()
    denominator = float(np.linalg.norm(left_centered) * np.linalg.norm(right_centered))
    if denominator <= 1e-12:
        return 0.0
    return float(np.dot(left_centered, right_centered) / denominator)


def fit_ridge_predict(
    train_features: torch.Tensor,
    train_targets: torch.Tensor,
    evaluation_features: torch.Tensor,
    alpha: float,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Closed-form standardized ridge regression with an unpenalized intercept."""

    if alpha < 0.0:
        raise ValueError("--ridge-alpha must be non-negative.")
    train_x = train_features.detach().cpu().double()
    train_y = train_targets.detach().cpu().double().view(-1)
    eval_x = evaluation_features.detach().cpu().double()
    if train_x.ndim != 2 or eval_x.ndim != 2 or train_x.shape[1] != eval_x.shape[1]:
        raise ValueError("Ridge feature matrices must be two-dimensional and aligned.")
    if train_x.shape[0] != train_y.numel() or train_y.numel() < 2:
        raise ValueError("Ridge training features and targets are invalid or too small.")

    feature_mean = train_x.mean(dim=0)
    feature_scale = train_x.std(dim=0, unbiased=False).clamp_min(1e-8)
    target_mean = train_y.mean()
    standardized_train = (train_x - feature_mean) / feature_scale
    standardized_eval = (eval_x - feature_mean) / feature_scale
    centered_target = train_y - target_mean
    identity = torch.eye(train_x.shape[1], dtype=torch.float64)
    gram = standardized_train.T @ standardized_train + float(alpha) * identity
    coefficients = torch.linalg.solve(gram, standardized_train.T @ centered_target)
    predictions = (standardized_eval @ coefficients + target_mean).clamp(0.0, 1.0)
    state = {
        "feature_mean": feature_mean.float(),
        "feature_scale": feature_scale.float(),
        "coefficients": coefficients.float(),
        "intercept": target_mean.float().view(1),
        "alpha": torch.tensor([float(alpha)], dtype=torch.float32),
    }
    return predictions.float(), state


def fit_structure_student(
    relation_features_tensor: torch.Tensor,
    llm_indices: torch.Tensor,
    llm_targets: torch.Tensor,
    alpha: float,
    cv_folds: int,
    seed: int,
) -> Tuple[torch.Tensor, Dict[str, Any], Dict[str, torch.Tensor]]:
    """Fit the label-free ridge student once, before any node-classification split."""

    relation = relation_features_tensor.detach().cpu().float()
    indices = llm_indices.detach().cpu().long().view(-1)
    targets = llm_targets.detach().cpu().float().view(-1)
    sampled_relation = relation[indices]
    all_predictions, state = fit_ridge_predict(sampled_relation, targets, relation, alpha)
    fitted = all_predictions[indices]

    folds = min(int(cv_folds), int(targets.numel()))
    if folds < 2:
        raise ValueError("--student-cv-folds must be at least 2.")
    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(targets.numel(), generator=generator)
    fold_assignments = torch.arange(targets.numel()) % folds
    out_of_fold = torch.empty_like(targets)
    for fold in range(folds):
        validation_positions = permutation[fold_assignments == fold]
        training_positions = permutation[fold_assignments != fold]
        predictions, _ = fit_ridge_predict(
            sampled_relation[training_positions],
            targets[training_positions],
            sampled_relation[validation_positions],
            alpha,
        )
        out_of_fold[validation_positions] = predictions

    target_np = targets.numpy()
    fitted_np = fitted.numpy()
    oof_np = out_of_fold.numpy()
    feature_coefficients = {
        str(name): float(value)
        for name, value in zip(RELATION_FEATURE_NAMES, state["coefficients"].tolist())
    }
    summary: Dict[str, Any] = {
        "method": "standardized_ridge_regression",
        "alpha": float(alpha),
        "num_teacher_scores": int(targets.numel()),
        "feature_coefficients_standardized": feature_coefficients,
        "in_sample": {
            "mae": float(np.mean(np.abs(target_np - fitted_np))),
            "rmse": float(np.sqrt(np.mean((target_np - fitted_np) ** 2))),
            "spearman": correlation(average_ranks(target_np), average_ranks(fitted_np)),
        },
        "cross_validation": {
            "folds": folds,
            "mae": float(np.mean(np.abs(target_np - oof_np))),
            "rmse": float(np.sqrt(np.mean((target_np - oof_np) ** 2))),
            "spearman": correlation(average_ranks(target_np), average_ranks(oof_np)),
        },
    }
    return all_predictions, summary, state


def build_conservative_incidence_weights(
    candidate_v: torch.Tensor,
    candidate_e: torch.Tensor,
    candidate_original: torch.Tensor,
    predicted_probability: torch.Tensor,
    num_edges: int,
    topk: int,
    threshold: float,
    strength: float,
    original_threshold: float = 0.0,
    original_strength: float = 0.0,
    addition_probability_power: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Add confident candidates and optionally soften low-confidence originals."""

    if topk <= 0:
        raise ValueError("--addition-topk must be positive.")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("--addition-threshold must lie in [0, 1].")
    if not 0.0 < strength <= 1.0:
        raise ValueError("--addition-strength must lie in (0, 1].")
    if not 0.0 <= original_threshold <= 1.0:
        raise ValueError("--original-threshold must lie in [0, 1].")
    if not 0.0 <= original_strength <= 1.0:
        raise ValueError("--original-strength must lie in [0, 1].")
    if addition_probability_power < 0.0:
        raise ValueError("--addition-probability-power must be non-negative.")
    node = candidate_v.detach().cpu().long()
    edge = candidate_e.detach().cpu().long()
    original = candidate_original.detach().cpu().float() > 0.5
    probability = predicted_probability.detach().cpu().float().clamp(0.0, 1.0)
    if not (node.numel() == edge.numel() == original.numel() == probability.numel()):
        raise ValueError("Candidate relation arrays must have identical lengths.")

    weights = original.float()
    downweighted_original = original & (probability < float(original_threshold))
    if original_threshold > 0.0 and original_strength > 0.0:
        # A score exactly at the threshold keeps weight 1.  A score of zero
        # receives weight 1-original_strength, so original incidences remain
        # present unless the user explicitly chooses strength=1.
        relative_gap = (
            (float(original_threshold) - probability) / float(original_threshold)
        ).clamp(0.0, 1.0)
        weights[downweighted_original] = (
            1.0 - float(original_strength) * relative_gap[downweighted_original]
        )
    eligible = (~original) & (probability >= threshold)
    selected_indices: List[int] = []
    for edge_id in range(int(num_edges)):
        edge_candidates = (eligible & (edge == edge_id)).nonzero(as_tuple=False).view(-1)
        if edge_candidates.numel() == 0:
            continue
        ordered = sorted(
            edge_candidates.tolist(),
            key=lambda index: (-float(probability[index]), int(node[index]), int(index)),
        )
        selected_indices.extend(ordered[:topk])
    if selected_indices:
        selected = torch.tensor(selected_indices, dtype=torch.long)
        weights[selected] = float(strength) * probability[selected].pow(
            float(addition_probability_power)
        )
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
        "downweighted_original": int(downweighted_original.sum()),
        "original_weight_mean": float(weights[original].mean()),
        "original_weight_min": float(weights[original].min()),
        "candidate_additions": int((~original).sum()),
        "eligible_additions": int(eligible.sum()),
        "selected_additions": len(selected_indices),
        "selected_probability_mean": (
            float(selected_probability.mean()) if selected_probability.numel() else 0.0
        ),
        "selected_weight_mean": float(selected_weight.mean()) if selected_weight.numel() else 0.0,
    }
    return weights, summary


def soft_hgnn_propagation(
    x: torch.Tensor,
    candidate_v: torch.Tensor,
    candidate_e: torch.Tensor,
    incidence_weight: torch.Tensor,
    num_nodes: int,
    num_edges: int,
    symmetric: bool,
) -> torch.Tensor:
    """Step 6: differentiable H propagation with learned H[v,e] probabilities.

    symmetric=True computes Dv^-1/2 H De^-1 H^T Dv^-1/2 X (HGNN).
    symmetric=False computes Dv^-1 H De^-1 H^T X (repository benchmark mode).
    """

    edge_degree = torch.zeros(num_edges, dtype=x.dtype, device=x.device)
    vertex_degree = torch.zeros(num_nodes, dtype=x.dtype, device=x.device)
    edge_degree.index_add_(0, candidate_e, incidence_weight)
    vertex_degree.index_add_(0, candidate_v, incidence_weight)
    edge_inv = edge_degree.clamp_min(1e-8).reciprocal()
    incidence = torch.sparse_coo_tensor(
        torch.stack((candidate_v, candidate_e)),
        incidence_weight,
        size=(num_nodes, num_edges),
        device=x.device,
    ).coalesce()
    if symmetric:
        vertex_scale = vertex_degree.clamp_min(1e-8).rsqrt()
        x = vertex_scale.unsqueeze(1) * x
    edge_message = torch.sparse.mm(incidence.transpose(0, 1), x)
    edge_message = edge_inv.unsqueeze(1) * edge_message
    out = torch.sparse.mm(incidence, edge_message)
    if symmetric:
        return vertex_scale.unsqueeze(1) * out
    return vertex_degree.clamp_min(1e-8).reciprocal().unsqueeze(1) * out


class SoftHGNNConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_channels, out_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(
        self,
        x: torch.Tensor,
        candidate_v: torch.Tensor,
        candidate_e: torch.Tensor,
        incidence_weight: torch.Tensor,
        num_edges: int,
        symmetric: bool,
    ) -> torch.Tensor:
        x = x @ self.weight
        x = soft_hgnn_propagation(
            x,
            candidate_v,
            candidate_e,
            incidence_weight,
            num_nodes=x.shape[0],
            num_edges=num_edges,
            symmetric=symmetric,
        )
        return x + self.bias


class FixedStructureHGNN(nn.Module):
    """Two-layer HGNN using one frozen, externally constructed soft incidence."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_classes: int,
        dropout: float,
        symmetric: bool,
    ):
        super().__init__()
        self.conv1 = SoftHGNNConv(in_channels, hidden_channels)
        self.conv2 = SoftHGNNConv(hidden_channels, num_classes)
        self.dropout = dropout
        self.symmetric = symmetric

    def forward(
        self,
        features: torch.Tensor,
        candidate_v: torch.Tensor,
        candidate_e: torch.Tensor,
        incidence_weight: torch.Tensor,
        num_edges: int,
    ) -> torch.Tensor:
        x = self.conv1(
            features, candidate_v, candidate_e, incidence_weight, num_edges, self.symmetric
        )
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(
            x, candidate_v, candidate_e, incidence_weight, num_edges, self.symmetric
        )


@torch.no_grad()
def classification_metrics(
    logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor, num_classes: int
) -> Dict[str, float]:
    prediction = logits[mask].argmax(dim=1)
    target = labels[mask]
    accuracy = float((prediction == target).float().mean().item())
    f1_values = []
    for class_id in range(num_classes):
        tp = ((prediction == class_id) & (target == class_id)).sum().float()
        fp = ((prediction == class_id) & (target != class_id)).sum().float()
        fn = ((prediction != class_id) & (target == class_id)).sum().float()
        denominator = 2 * tp + fp + fn
        f1_values.append(float((2 * tp / denominator).item()) if denominator > 0 else 0.0)
    return {"accuracy": accuracy, "macro_f1": float(np.mean(f1_values))}


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
    return device


def validate_artifact(artifact: Dict[str, Any]) -> None:
    required = {
        "artifact_id",
        "features",
        "labels",
        "train_masks",
        "val_masks",
        "test_masks",
        "num_classes",
        "num_nodes",
        "num_hyperedges",
        "original_v",
        "original_e",
        "candidate_v",
        "candidate_e",
        "candidate_original",
        "relation_features",
        "sampled_candidate_indices",
    }
    missing = required.difference(artifact)
    if missing:
        raise ValueError(f"Artifact is missing fields: {sorted(missing)}")


def load_llm_targets(
    path: Path, artifact: Dict[str, Any]
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    rows = read_jsonl(path)
    sampled_set = set(map(int, artifact["sampled_candidate_indices"].tolist()))
    by_candidate: Dict[int, List[float]] = {}
    for row in rows:
        if str(row.get("artifact_id", "")) != str(artifact["artifact_id"]):
            raise ValueError("LLM result artifact_id does not match the training artifact.")
        candidate = int(row["candidate_index"])
        if candidate not in sampled_set:
            raise ValueError(f"LLM result candidate {candidate} was not in the sampled task budget.")
        probability = float(row["probability"])
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"Invalid LLM probability: {probability}")
        by_candidate.setdefault(candidate, []).append(probability)
    if not by_candidate:
        raise ValueError("No valid LLM scores found. Run the query command first.")
    indices = torch.tensor(sorted(by_candidate), dtype=torch.long)
    targets = torch.tensor(
        [float(np.mean(by_candidate[index])) for index in indices.tolist()], dtype=torch.float32
    )
    return indices, targets, {
        "unique_scored_candidates": len(by_candidate),
        "planned_llm_tasks": int(artifact["sampled_candidate_indices"].numel()),
        "coverage": len(by_candidate) / int(artifact["sampled_candidate_indices"].numel()),
    }


def original_hyperedge_index(artifact: Dict[str, Any], device: torch.device) -> torch.Tensor:
    return torch.stack((artifact["original_v"], artifact["original_e"])).long().to(device)


def repository_hgnn(
    in_channels: int,
    hidden_channels: int,
    num_classes: int,
    dropout: float,
    symmetric: bool,
) -> nn.Module:
    args = SimpleNamespace(
        All_num_layers=2,
        dropout=dropout,
        HCHA_symdegnorm=symmetric,
        MLP_hidden=hidden_channels,
    )
    return HCHA(in_channels, num_classes, args)


def train_baseline_split(
    artifact: Dict[str, Any], split: int, args: argparse.Namespace, device: torch.device
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    set_seed(args.seed + split)
    features = artifact["features"].float().to(device)
    labels = artifact["labels"].long().to(device)
    train_mask = artifact["train_masks"][split].bool().to(device)
    val_mask = artifact["val_masks"][split].bool().to(device)
    test_mask = artifact["test_masks"][split].bool().to(device)
    edge_index = original_hyperedge_index(artifact, device)
    data = SimpleNamespace(x=features, hyperedge_index=edge_index)
    symmetric = args.normalization == "symmetric"
    model = repository_hgnn(
        features.shape[1], args.hidden_channels, int(artifact["num_classes"]), args.dropout, symmetric
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_val = -1.0
    best_epoch = -1
    stale = 0
    started = time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad()
        logits, _ = model(data)
        loss = F.cross_entropy(logits[train_mask], labels[train_mask])
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_logits, _ = model(data)
            val = classification_metrics(
                val_logits, labels, val_mask, int(artifact["num_classes"])
            )
        if val["macro_f1"] > best_val:
            best_val = val["macro_f1"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if args.log_every > 0 and (epoch == 0 or (epoch + 1) % args.log_every == 0):
            print(
                f"baseline split={split} epoch={epoch:03d} loss={float(loss):.4f} "
                f"val_f1={val['macro_f1']:.4f}"
            )
        if args.patience > 0 and stale >= args.patience:
            break
    if best_state is None:
        raise RuntimeError("Baseline training produced no checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_logits, _ = model(data)
        test = classification_metrics(test_logits, labels, test_mask, int(artifact["num_classes"]))
    metrics: Dict[str, Any] = {
        "split": split,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val,
        "test_accuracy": test["accuracy"],
        "test_macro_f1": test["macro_f1"],
        "seconds": time.perf_counter() - started,
    }
    return metrics, {key: value.detach().cpu() for key, value in best_state.items()}


def train_fixed_structure_split(
    artifact: Dict[str, Any],
    incidence_weight_cpu: torch.Tensor,
    structure_summary: Dict[str, Any],
    split: int,
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    """Train only the HGNN classifier; the LLM-derived structure stays frozen."""

    set_seed(args.seed + split)
    features = artifact["features"].float().to(device)
    labels = artifact["labels"].long().to(device)
    train_mask = artifact["train_masks"][split].bool().to(device)
    val_mask = artifact["val_masks"][split].bool().to(device)
    test_mask = artifact["test_masks"][split].bool().to(device)
    candidate_v = artifact["candidate_v"].long().to(device)
    candidate_e = artifact["candidate_e"].long().to(device)
    incidence_weight = incidence_weight_cpu.detach().float().to(device)

    model = FixedStructureHGNN(
        in_channels=features.shape[1],
        hidden_channels=args.hidden_channels,
        num_classes=int(artifact["num_classes"]),
        dropout=args.dropout,
        symmetric=args.normalization == "symmetric",
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_val = -1.0
    best_epoch = -1
    stale = 0
    started = time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(
            features,
            candidate_v,
            candidate_e,
            incidence_weight,
            int(artifact["num_hyperedges"]),
        )
        loss = F.cross_entropy(logits[train_mask], labels[train_mask])
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_logits = model(
                features,
                candidate_v,
                candidate_e,
                incidence_weight,
                int(artifact["num_hyperedges"]),
            )
            val = classification_metrics(
                val_logits, labels, val_mask, int(artifact["num_classes"])
            )
        if val["macro_f1"] > best_val:
            best_val = val["macro_f1"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if args.log_every > 0 and (epoch == 0 or (epoch + 1) % args.log_every == 0):
            print(
                f"proposed split={split} epoch={epoch:03d} "
                f"cls={float(loss):.4f} val_f1={val['macro_f1']:.4f}"
            )
        if args.patience > 0 and stale >= args.patience:
            break
    if best_state is None:
        raise RuntimeError("Proposed training produced no checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_logits = model(
            features,
            candidate_v,
            candidate_e,
            incidence_weight,
            int(artifact["num_hyperedges"]),
        )
        test = classification_metrics(test_logits, labels, test_mask, int(artifact["num_classes"]))
    metrics: Dict[str, Any] = {
        "split": split,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val,
        "test_accuracy": test["accuracy"],
        "test_macro_f1": test["macro_f1"],
        "seconds": time.perf_counter() - started,
        "kept_original": int(structure_summary["kept_original"]),
        "removed_original": int(structure_summary["removed_original"]),
        "added_incidence": int(structure_summary["selected_additions"]),
    }
    return metrics, {key: value.detach().cpu() for key, value in best_state.items()}


def selected_split_count(artifact: Dict[str, Any], requested: int) -> int:
    available = int(artifact["train_masks"].shape[0])
    if requested <= 0:
        raise ValueError("--num-splits must be positive.")
    if requested > available:
        raise ValueError(f"Requested {requested} splits, but artifact has {available}.")
    return requested


def aggregate(rows: Sequence[Dict[str, Any]], key: str) -> Dict[str, float]:
    values = np.asarray([float(row[key]) for row in rows], dtype=float)
    return {"mean": float(values.mean()), "std": float(values.std(ddof=0))}


def save_checkpoint(
    directory: Optional[str], name: str, state: Dict[str, torch.Tensor], extra: Dict[str, Any]
) -> None:
    if not directory:
        return
    path = Path(directory) / f"{name}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": state, **extra}, path)


def load_training_artifact(path: str) -> Dict[str, Any]:
    artifact = torch_load(Path(path))
    if not isinstance(artifact, dict):
        raise TypeError("Prepared artifact must be a dictionary.")
    validate_artifact(artifact)
    return artifact


def baseline(args: argparse.Namespace) -> None:
    artifact = load_training_artifact(args.artifact)
    device = resolve_device(args.device)
    count = selected_split_count(artifact, args.num_splits)
    rows = []
    for split in range(count):
        metrics, state = train_baseline_split(artifact, split, args, device)
        rows.append(metrics)
        save_checkpoint(
            args.checkpoint_dir,
            f"baseline_split{split}",
            state,
            {"artifact_id": artifact["artifact_id"], "metrics": metrics},
        )
    payload = {
        "artifact_id": artifact["artifact_id"],
        "method": "untouched_repository_HGNN",
        "normalization": args.normalization,
        "splits": rows,
        "aggregate": {
            "test_accuracy": aggregate(rows, "test_accuracy"),
            "test_macro_f1": aggregate(rows, "test_macro_f1"),
        },
    }
    json_dump(Path(args.output), payload)
    print(json.dumps(payload["aggregate"], ensure_ascii=False, indent=2))
    print(f"baseline_results={Path(args.output).resolve()}")


def compare(args: argparse.Namespace) -> None:
    artifact = load_training_artifact(args.artifact)
    llm_idx, llm_target, llm_summary = load_llm_targets(Path(args.llm_results), artifact)
    predicted_probability, student_summary, student_state = fit_structure_student(
        artifact["relation_features"],
        llm_idx,
        llm_target,
        alpha=args.ridge_alpha,
        cv_folds=args.student_cv_folds,
        seed=args.seed,
    )
    incidence_weight, structure_summary = build_conservative_incidence_weights(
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
    device = resolve_device(args.device)
    count = selected_split_count(artifact, args.num_splits)
    save_checkpoint(
        args.checkpoint_dir,
        "ridge_structure_student",
        student_state,
        {
            "artifact_id": artifact["artifact_id"],
            "student_summary": student_summary,
            "structure_summary": structure_summary,
            "predicted_probability": predicted_probability,
            "incidence_weight": incidence_weight,
        },
    )
    baseline_rows: List[Dict[str, Any]] = []
    proposed_rows: List[Dict[str, Any]] = []
    paired_rows: List[Dict[str, Any]] = []
    for split in range(count):
        baseline_metrics, baseline_state = train_baseline_split(artifact, split, args, device)
        proposed_metrics, proposed_state = train_fixed_structure_split(
            artifact, incidence_weight, structure_summary, split, args, device
        )
        baseline_rows.append(baseline_metrics)
        proposed_rows.append(proposed_metrics)
        paired_rows.append(
            {
                "split": split,
                "accuracy_delta": proposed_metrics["test_accuracy"]
                - baseline_metrics["test_accuracy"],
                "macro_f1_delta": proposed_metrics["test_macro_f1"]
                - baseline_metrics["test_macro_f1"],
            }
        )
        save_checkpoint(
            args.checkpoint_dir,
            f"baseline_split{split}",
            baseline_state,
            {"artifact_id": artifact["artifact_id"], "metrics": baseline_metrics},
        )
        save_checkpoint(
            args.checkpoint_dir,
            f"proposed_split{split}",
            proposed_state,
            {
                "artifact_id": artifact["artifact_id"],
                "metrics": proposed_metrics,
                "structure_summary": structure_summary,
            },
        )
    payload = {
        "artifact_id": artifact["artifact_id"],
        "dataset": artifact.get("dataset", "cora_text"),
        "text_source": artifact.get("text_source"),
        "normalization": args.normalization,
        "llm": llm_summary,
        "structure_student": student_summary,
        "structure_policy": structure_summary,
        "training_parameters": {
            "num_splits": count,
            "seed": args.seed,
            "epochs": args.epochs,
            "patience": args.patience,
            "hidden_channels": args.hidden_channels,
            "dropout": args.dropout,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
        },
        "baseline": {
            "method": "untouched_repository_HGNN",
            "splits": baseline_rows,
            "aggregate": {
                "test_accuracy": aggregate(baseline_rows, "test_accuracy"),
                "test_macro_f1": aggregate(baseline_rows, "test_macro_f1"),
            },
        },
        "proposed": {
            "method": "LLM_ridge_distilled_conservative_topk_HGNN",
            "splits": proposed_rows,
            "aggregate": {
                "test_accuracy": aggregate(proposed_rows, "test_accuracy"),
                "test_macro_f1": aggregate(proposed_rows, "test_macro_f1"),
            },
        },
        "paired_delta_proposed_minus_baseline": {
            "splits": paired_rows,
            "aggregate": {
                "accuracy": aggregate(paired_rows, "accuracy_delta"),
                "macro_f1": aggregate(paired_rows, "macro_f1_delta"),
            },
        },
    }
    json_dump(Path(args.output), payload)
    print(json.dumps(payload["baseline"]["aggregate"], ensure_ascii=False, indent=2))
    print(json.dumps(payload["proposed"]["aggregate"], ensure_ascii=False, indent=2))
    print(json.dumps(payload["paired_delta_proposed_minus_baseline"]["aggregate"], indent=2))
    print(json.dumps(payload["structure_policy"], ensure_ascii=False, indent=2))
    print(f"comparison_results={Path(args.output).resolve()}")


def add_training_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--artifact", default=str(DEFAULT_ARTIFACT))
    parser.add_argument("--output", required=False)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--normalization", choices=["symmetric", "benchmark"], default="symmetric")
    parser.add_argument("--num-splits", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--hidden-channels", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser("prepare", help="Prepare aligned text tasks; no API call")
    prepare_parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    prepare_parser.add_argument("--artifact", default=str(DEFAULT_ARTIFACT))
    prepare_parser.add_argument("--tasks", default=str(DEFAULT_TASKS))
    prepare_parser.add_argument("--candidate-topk", type=int, default=3)
    prepare_parser.add_argument("--candidate-dim", type=int, default=128)
    prepare_parser.add_argument("--retrieval-block-size", type=int, default=128)
    prepare_parser.add_argument("--llm-budget", type=int, default=400)
    prepare_parser.add_argument("--max-node-text-chars", type=int, default=700)
    prepare_parser.add_argument("--max-member-text-chars", type=int, default=220)
    prepare_parser.add_argument("--max-member-texts", type=int, default=3)
    prepare_parser.add_argument("--seed", type=int, default=2026)
    prepare_parser.set_defaults(func=prepare)

    query_parser = subparsers.add_parser(
        "query", help="Manually call DashScope (default) or OpenAI"
    )
    query_parser.add_argument("--tasks", default=str(DEFAULT_TASKS))
    query_parser.add_argument("--results", default=str(DEFAULT_LLM_RESULTS))
    query_parser.add_argument("--provider", choices=["dashscope", "openai"], default="dashscope")
    query_parser.add_argument(
        "--model", default=None, help="Default: qwen-plus for DashScope, gpt-5-mini for OpenAI"
    )
    query_parser.add_argument(
        "--api-key-env",
        default=None,
        help="Environment variable name; defaults to DASHSCOPE_API_KEY or OPENAI_API_KEY",
    )
    query_parser.add_argument(
        "--base-url",
        default=None,
        help="API base URL; defaults to the mainland-China DashScope URL",
    )
    query_parser.add_argument("--batch-size", type=int, default=8)
    query_parser.add_argument("--limit", type=int, default=None)
    query_parser.add_argument("--max-output-tokens", type=int, default=2000)
    query_parser.add_argument("--timeout", type=float, default=120.0)
    query_parser.add_argument("--max-retries", type=int, default=5)
    query_parser.add_argument("--resume", dest="resume", action="store_true", default=True)
    query_parser.add_argument("--no-resume", dest="resume", action="store_false")
    query_parser.set_defaults(func=query)

    baseline_parser = subparsers.add_parser("baseline", help="Train untouched HGNN baseline")
    add_training_arguments(baseline_parser)
    baseline_parser.set_defaults(func=baseline, output=str(DEFAULT_BASELINE_RESULTS))

    compare_parser = subparsers.add_parser("compare", help="Train baseline and proposed method")
    add_training_arguments(compare_parser)
    compare_parser.add_argument("--llm-results", default=str(DEFAULT_LLM_RESULTS))
    compare_parser.add_argument("--ridge-alpha", type=float, default=10.0)
    compare_parser.add_argument("--student-cv-folds", type=int, default=5)
    compare_parser.add_argument("--addition-topk", type=int, default=1)
    compare_parser.add_argument("--addition-threshold", type=float, default=0.5)
    compare_parser.add_argument("--addition-strength", type=float, default=0.5)
    compare_parser.add_argument("--original-threshold", type=float, default=0.0)
    compare_parser.add_argument("--original-strength", type=float, default=0.0)
    compare_parser.add_argument("--addition-probability-power", type=float, default=1.0)
    compare_parser.set_defaults(func=compare, output=str(DEFAULT_COMPARISON_RESULTS))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
