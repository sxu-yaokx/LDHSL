"""Offline, label-free teacher targets for the additional Cora ablations.

Only the aligned ``cora.pt.raw_texts`` field is used.  Separate title/abstract
arrays and embeddings containing generated LLM answers are deliberately not
used.  This module neither trains a classifier nor invokes a network client.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch


TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _quantiles(values: np.ndarray) -> dict[str, float]:
    levels = (0.0, 0.25, 0.5, 0.75, 1.0)
    return {
        str(level): float(value)
        for level, value in zip(levels, np.quantile(values, levels))
    }


def _bm25_sample_targets(
    texts: Sequence[str],
    members: Sequence[Sequence[int]],
    sampled_nodes: Sequence[int],
    sampled_edges: Sequence[int],
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Return targets in the given sample order, without inspecting any labels.

    Corpus IDF and average document length use complete original hyperedges.
    At scoring time the query node is removed from its document, if present;
    its token counts and length are subtracted, preventing direct self-match.
    """
    if not texts or not members or not sampled_nodes:
        raise ValueError("Texts, hyperedges, and sampled pairs must be non-empty.")
    if len(sampled_nodes) != len(sampled_edges):
        raise ValueError("Sampled node and edge arrays must have equal length.")
    token_counts = [Counter(TOKEN_PATTERN.findall(str(text).lower())) for text in texts]
    node_lengths = [sum(counts.values()) for counts in token_counts]
    edge_members = []
    documents = []
    document_frequency: Counter[str] = Counter()
    for edge in members:
        nodes = set(map(int, edge))
        if any(node < 0 or node >= len(texts) for node in nodes):
            raise ValueError("Hyperedge contains an invalid node index.")
        edge_members.append(nodes)
        document: Counter[str] = Counter()
        for node in sorted(nodes):
            document.update(token_counts[node])
        documents.append(document)
        document_frequency.update(document.keys())
    document_lengths = [sum(document.values()) for document in documents]
    average_document_length = float(np.mean(document_lengths))
    corpus_size = len(documents)
    idf = {
        term: math.log1p((corpus_size - frequency + 0.5) / (frequency + 0.5))
        for term, frequency in document_frequency.items()
    }
    k1, b = 1.2, 0.75
    raw_scores = np.zeros(len(sampled_nodes), dtype=np.float64)
    self_exclusions = 0
    for index, (node, edge) in enumerate(zip(sampled_nodes, sampled_edges)):
        node, edge = int(node), int(edge)
        if not (0 <= node < len(texts) and 0 <= edge < corpus_size):
            raise ValueError("Sample contains an invalid node or hyperedge index.")
        exclude_self = node in edge_members[edge]
        self_exclusions += int(exclude_self)
        length = document_lengths[edge] - (node_lengths[node] if exclude_self else 0)
        if length == 0 or average_document_length == 0.0:
            continue
        normalization = k1 * (1.0 - b + b * length / average_document_length)
        # Sorting gives deterministic accumulation independent of hash seeds.
        for term in sorted(token_counts[node]):
            frequency = documents[edge].get(term, 0)
            if exclude_self:
                frequency -= token_counts[node][term]
            if frequency > 0:
                raw_scores[index] += (
                    idf[term] * frequency * (k1 + 1.0) / (frequency + normalization)
                )
    positive = raw_scores[raw_scores > 0.0]
    scale = float(np.median(positive)) if positive.size else 1.0
    normalized = raw_scores / (raw_scores + scale)
    if not np.isfinite(normalized).all():
        raise ValueError("BM25 produced a non-finite target.")
    targets = torch.from_numpy(normalized.astype(np.float32))
    metadata = {
        "teacher": "bm25",
        "query": "unique tokens from candidate node raw text",
        "document": "concatenated raw texts of original hyperedge members, excluding query node",
        "corpus_for_idf_and_average_length": "all complete original hyperedges, before query self-exclusion",
        "tokenization": "lowercase followed by regex [a-z0-9]+; no stop-word list or stemming",
        "idf_formula": "log(1 + (N - df + 0.5) / (df + 0.5))",
        "score_formula": "sum_unique_query_terms idf(t) * tf(t,d) * (k1+1) / (tf(t,d) + k1*(1-b+b*len(d)/avgdl))",
        "normalization_formula": "score / (score + median_positive_sample_score); median fallback 1 if all scores zero",
        "normalization_fit_scope": "only the supplied sampled candidate pairs; no labels or downstream metrics",
        "k1": k1,
        "b": b,
        "corpus_size": corpus_size,
        "corpus_vocabulary_size": len(idf),
        "average_complete_document_length": average_document_length,
        "sample_count": len(sampled_nodes),
        "self_excluded_sample_count": self_exclusions,
        "positive_raw_sample_count": int(positive.size),
        "positive_sample_median": scale,
        "raw_score_quantiles": _quantiles(raw_scores),
        "normalized_score_quantiles": _quantiles(normalized),
        "zero_token_nodes": sum(length == 0 for length in node_lengths),
        "no_class_labels_used": True,
        "api_called": False,
    }
    return targets, metadata


def build_text_teachers(
    artifact: Mapping[str, Any], sampled_indices: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Build BM25 teacher targets, aligned exactly with ``sampled_indices``.

    Cora-N deliberately returns no text teachers.  There is no verified clean
    sentence-encoder provenance for the available 384-d feature matrix, and
    the separate Qwen/Jina files include LLM-generated answers, so they are
    not silently reused as independent sentence-vector teacher controls.
    """
    started = time.perf_counter()
    metadata: dict[str, Any] = {
        "artifact_id": str(artifact.get("artifact_id", "")),
        "api_called": False,
        "model_downloaded": False,
        "sentence_embedding_teacher": {
            "status": "skipped",
            "reason": "No verified clean aligned sentence-encoder provenance: cora.pt.x has no encoder metadata; existing separate Qwen/Jina embeddings include LLM answers and have unverified node order.",
        },
    }
    if artifact.get("dataset") != "cora_text" or artifact.get("text_source") != "cora.pt.raw_texts":
        metadata["bm25"] = {
            "status": "not_applicable",
            "reason": "The artifact is not the aligned raw-text Cora-T artifact; raw-text teachers must not be fabricated for Cora-N.",
        }
        metadata["elapsed_seconds"] = time.perf_counter() - started
        return {}, metadata

    if sampled_indices.ndim != 1 or sampled_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("Sample indices must be a one-dimensional integer tensor.")
    indices = sampled_indices.detach().cpu().long()
    if indices.numel() == 0 or torch.unique(indices).numel() != indices.numel():
        raise ValueError("Sample indices must be non-empty and unique.")
    candidate_v = artifact["candidate_v"].detach().cpu().long()
    candidate_e = artifact["candidate_e"].detach().cpu().long()
    if int(indices.min()) < 0 or int(indices.max()) >= candidate_v.numel():
        raise ValueError("A sampled candidate index is out of bounds.")
    source = Path(str(artifact["source_path"]))
    source_hash = _file_sha256(source)
    if not artifact.get("source_sha256") or source_hash != artifact["source_sha256"]:
        raise ValueError("Raw-text source hash does not match the frozen artifact.")
    from llmHG import cora_text_llm_sr_hgnn as core

    data = core.torch_load(source)
    raw_texts = getattr(data, "raw_texts", None)
    num_nodes = int(artifact["num_nodes"])
    if not isinstance(raw_texts, (list, tuple)) or len(raw_texts) != num_nodes:
        raise ValueError("Aligned source must have exactly one raw_texts entry per node.")
    texts = [" ".join(str(text).split()) for text in raw_texts]
    if not all(texts):
        raise ValueError("Every Cora-T raw text must be non-empty.")
    members: list[list[int]] = [[] for _ in range(int(artifact["num_hyperedges"]))]
    original_v = artifact["original_v"].detach().cpu().long()
    original_e = artifact["original_e"].detach().cpu().long()
    if original_v.numel() != original_e.numel():
        raise ValueError("Original incidence arrays have unequal lengths.")
    for node, edge in zip(original_v.tolist(), original_e.tolist()):
        if not (0 <= node < num_nodes and 0 <= edge < len(members)):
            raise ValueError("Original incidence contains an invalid index.")
        members[edge].append(node)
    targets, teacher_metadata = _bm25_sample_targets(
        texts, members, candidate_v[indices].tolist(), candidate_e[indices].tolist(),
    )
    teacher_metadata.update({
        "status": "ready",
        "text_source": str(source.resolve()),
        "text_field": "raw_texts",
        "source_sha256": source_hash,
        "sample_order": "exactly matches supplied sampled_indices, without sorting",
        "sampled_indices_sha256": hashlib.sha256(indices.numpy().tobytes()).hexdigest(),
        "targets_sha256": hashlib.sha256(targets.numpy().tobytes()).hexdigest(),
    })
    metadata["bm25"] = teacher_metadata
    metadata["elapsed_seconds"] = time.perf_counter() - started
    return {"bm25": targets}, metadata


def self_test() -> None:
    # A singleton cannot match itself; an additional node can match its tokens.
    texts = ["Alpha alpha beta", "alpha gamma", "zeta", "!!!"]
    members = [[0], [0, 1], [2]]
    targets, info = _bm25_sample_targets(texts, members, [0, 1, 0, 3], [0, 0, 1, 1])
    assert targets.shape == (4,) and targets.dtype == torch.float32
    assert targets[0] == 0 and targets[3] == 0
    assert targets[1] > 0 and targets[2] > 0
    assert info["self_excluded_sample_count"] == 2
    reverse, reverse_info = _bm25_sample_targets(texts, members, [3, 0, 1, 0], [1, 1, 0, 0])
    assert torch.equal(reverse, targets.flip(0))
    assert reverse_info["positive_sample_median"] == info["positive_sample_median"]
    zeros, zero_info = _bm25_sample_targets(["alpha", "beta"], [[0]], [1], [0])
    assert zeros.item() == 0 and zero_info["positive_sample_median"] == 1
    # Repeated query tokens do not multiply query-side term contribution.
    one, _ = _bm25_sample_targets(["alpha", "alpha alpha alpha", "alpha"], [[2]], [0, 1], [0, 0])
    assert torch.equal(one, torch.tensor([0.5, 0.5]))
    no_text, skipped = build_text_teachers({"dataset": "cora_notext"}, torch.tensor([0]))
    assert not no_text and skipped["bm25"]["status"] == "not_applicable"


if __name__ == "__main__":
    self_test()
    print("ablation_extra_teachers: synthetic tests passed; no dataset training or network calls")
