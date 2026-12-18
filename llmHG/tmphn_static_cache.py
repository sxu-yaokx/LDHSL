"""Cache TMPHN's deterministic first-layer neighbor features.

This applies only to the repository's one-layer TMPHN with a frozen input
embedding.  It leaves the original model source, parameters, and state dict
unchanged.  Build the cache once per instantiated model/split, after the
neighbor dictionary has been prepared and before training starts.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from types import MethodType
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class StaticAggregationCache:
    """CPU values and an exact-input fingerprint for reuse across splits."""

    values: torch.Tensor
    input_sha256: str


def _validated_aggregator(model: torch.nn.Module, num_nodes: int) -> Any:
    if int(model.num_layers) != 1 or len(model.Mlst) != 1:
        raise ValueError("Static TMPHN aggregation requires exactly one layer.")
    aggregator = model.enc.aggregator
    if type(aggregator).__name__ != "TMessagePassing":
        raise TypeError("Unexpected TMPHN aggregator type.")
    if getattr(aggregator, "_static_neigh_cache", None) is not None:
        raise RuntimeError("Static aggregation cache is already enabled.")
    if not isinstance(aggregator.features, torch.nn.Embedding):
        raise TypeError("Static aggregation requires the frozen input embedding.")
    if aggregator.features.weight.requires_grad:
        raise ValueError("Input embedding is trainable; caching would change gradients.")
    if any(parameter.requires_grad for parameter in aggregator.parameters()):
        raise ValueError("Aggregator has trainable parameters; caching is unsafe.")
    if num_nodes < 1:
        raise ValueError("num_nodes must be positive.")
    if int(aggregator.features.num_embeddings) != int(num_nodes):
        raise ValueError("Node count does not match the frozen input embedding.")
    return aggregator


def _input_sha256(aggregator: Any, num_nodes: int) -> str:
    """Include every input that can affect TMessagePassing's frozen output."""

    weight = aggregator.features.weight.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str((tuple(weight.shape), str(weight.dtype), aggregator.M,
                       str(aggregator.device))).encode("ascii"))
    digest.update(memoryview(weight.numpy()).cast("B"))
    structure = aggregator.structure
    digest.update(struct.pack("<q", len(structure)))
    for node in range(num_nodes):
        edges = structure[node]
        digest.update(struct.pack("<qq", node, len(edges)))
        for edge in edges:
            digest.update(struct.pack("<q", len(edge)))
            for member in edge:
                digest.update(struct.pack("<q", int(member)))
    return digest.hexdigest()


def _cached_forward(self: Any, target_nodes: Any) -> torch.Tensor:
    indices = torch.as_tensor(target_nodes, dtype=torch.long, device="cpu").reshape(-1)
    result = self._static_neigh_cache.index_select(0, indices)
    return result.to(self.device)


def install_static_aggregation_cache(
    model: torch.nn.Module,
    cache: StaticAggregationCache,
) -> None:
    """Reuse a cache only when frozen features and ordered neighbors match."""

    num_nodes = int(cache.values.shape[0])
    aggregator = _validated_aggregator(model, num_nodes)
    if cache.values.device.type != "cpu" or cache.values.ndim != 2:
        raise ValueError("Cached aggregation must be a CPU [nodes, features] tensor.")
    if cache.values.shape[1] != int(aggregator.features.embedding_dim):
        raise ValueError("Cached aggregation feature dimension does not match.")
    if cache.values.dtype != aggregator.features.weight.dtype:
        raise ValueError("Cached aggregation dtype does not match.")
    if cache.input_sha256 != _input_sha256(aggregator, num_nodes):
        raise ValueError("Frozen features or ordered neighbors differ from cache inputs.")
    aggregator._static_neigh_cache = cache.values
    aggregator.forward = MethodType(_cached_forward, aggregator)


def enable_static_aggregation_cache(
    model: torch.nn.Module,
    num_nodes: int,
    *,
    batch_size: int = 256,
) -> StaticAggregationCache:
    """Precompute exactly the values from ``aggregator.forward`` for each node.

    The cache is held on CPU so a full-graph validation pass does not keep a
    second copy of the numeric feature matrix on GPU.  It is not a registered
    buffer, so checkpoint keys and trainable parameters remain unchanged.
    """

    aggregator = _validated_aggregator(model, num_nodes)
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    signature = _input_sha256(aggregator, num_nodes)

    original_forward = aggregator.forward
    dimension = int(aggregator.features.embedding_dim)
    cache = torch.empty(
        (num_nodes, dimension),
        dtype=aggregator.features.weight.dtype,
        device="cpu",
    )
    with torch.no_grad():
        for start in range(0, num_nodes, batch_size):
            stop = min(start + batch_size, num_nodes)
            nodes = np.arange(start, stop, dtype=np.int64)
            cache[start:stop].copy_(original_forward(nodes).detach().cpu())

    completed = StaticAggregationCache(cache, signature)
    install_static_aggregation_cache(model, completed)
    return completed
