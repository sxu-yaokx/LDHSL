"""Pure, label-free controls for the cached-teacher mechanism experiment.

This module does not import a trainer, read data, call an API, or alter Full.
All returned tensors are detached CPU tensors and all inputs are left intact.
Run ``python -B llmHG/ablation_teacher_mechanism_helpers.py --self-test`` for
synthetic tests only; no real experiment or output file is created.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Mapping, Sequence

import numpy as np
import torch


DEFAULT_BUDGETS = (50, 100, 200, 400)
DEFAULT_SAMPLE_SEEDS = (612026, 612027, 612028)


def _vector(value, name):
    tensor = torch.as_tensor(value).detach().cpu().clone()
    if tensor.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")
    return tensor


def _indices(value, name):
    tensor = _vector(value, name)
    if tensor.dtype == torch.bool or tensor.is_floating_point() or tensor.is_complex():
        raise ValueError(f"{name} must contain integer indices.")
    return tensor.long()


def _original_mask(value):
    tensor = _vector(value, "candidate_original")
    if tensor.dtype != torch.bool:
        raise ValueError("candidate_original must be Boolean.")
    return tensor


def _validate_sample(sampled_indices, candidate_original):
    indices = _indices(sampled_indices, "sampled_indices")
    original = _original_mask(candidate_original)
    if indices.numel() == 0 or torch.unique(indices).numel() != indices.numel():
        raise ValueError("sampled_indices must be nonempty and unique.")
    if int(indices.min()) < 0 or int(indices.max()) >= original.numel():
        raise ValueError("sampled_indices contain an out-of-range candidate index.")
    flags = original[indices]
    if not bool(flags.any()) or not bool((~flags).any()):
        raise ValueError("The cache must contain original and non-original candidates.")
    return indices, original, flags


def _hash_tensor(value):
    tensor = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("ascii"))
    digest.update(json.dumps(list(tensor.shape)).encode("ascii"))
    digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def nested_stratified_budgets(
    sampled_indices,
    candidate_original,
    seed: int,
    budgets: Sequence[int] = DEFAULT_BUDGETS,
) -> dict[int, torch.Tensor]:
    """Select nested, proportional samples from the same cached candidate set.

    The two strata are original versus non-original candidate incidences, not
    class labels. Each stratum receives a seeded permutation; each budget takes
    a prefix of both permutations. Original counts use floor(B * n_original/N),
    clamped to feasible counts with at least one member from each stratum.
    For the 200/200 cache, budgets 50/100/200/400 contain 25/50/100/200 of each.

    Every returned subset follows the *input cache order*. At the full cache
    size the returned indices exactly equal sampled_indices, independently of
    seed. Budgets need not arrive sorted but must be distinct integers >= 2.
    """
    indices, _, flags = _validate_sample(sampled_indices, candidate_original)
    requested = list(budgets)
    if not requested or any(isinstance(b, bool) or not isinstance(b, (int, np.integer))
                            for b in requested):
        raise ValueError("budgets must be a nonempty sequence of integers.")
    requested = [int(b) for b in requested]
    total = indices.numel()
    if len(set(requested)) != len(requested):
        raise ValueError("budgets must not contain duplicates.")
    if any(b < 2 or b > total for b in requested):
        raise ValueError("Each budget must be between 2 and the cached sample size.")
    rng = np.random.default_rng(int(seed))
    original_positions = np.flatnonzero(flags.numpy())
    new_positions = np.flatnonzero((~flags).numpy())
    original_order = rng.permutation(original_positions)
    new_order = rng.permutation(new_positions)
    n_original, n_new = len(original_order), len(new_order)
    subsets = {}
    previous_positions: set[int] = set()
    for budget in sorted(requested):
        count_original = (budget * n_original) // total
        count_original = max(1, budget - n_new, count_original)
        count_original = min(n_original, budget - 1, count_original)
        count_new = budget - count_original
        chosen_positions = np.sort(np.concatenate((original_order[:count_original],
                                                    new_order[:count_new])))
        position_set = set(chosen_positions.tolist())
        if len(position_set) != budget or not previous_positions.issubset(position_set):
            raise AssertionError("Nested stratification invariant failed.")
        subsets[budget] = indices[torch.from_numpy(chosen_positions).long()].clone()
        previous_positions = position_set
    return {budget: subsets[budget] for budget in requested}


def stratified_shuffle_targets(indices, targets, candidate_original, seed: int):
    """Shuffle cached targets *within* original/non-original strata.

    Targets align with indices, not with all candidates. Each stratum's exact
    value multiset is preserved. This is an ordinary random permutation, not
    a derangement: unchanged positions and tied values are allowed.
    """
    indices, _, flags = _validate_sample(indices, candidate_original)
    targets = _vector(targets, "targets")
    if targets.is_complex() or not bool(torch.isfinite(targets).all()):
        raise ValueError("targets must be finite real values.")
    if targets.shape != indices.shape:
        raise ValueError("targets must align one-to-one with indices.")
    out = targets.clone()
    rng = np.random.default_rng(int(seed))
    for flag in (True, False):
        positions = torch.where(flags == flag)[0]
        permutation = torch.from_numpy(rng.permutation(positions.numel())).long()
        out[positions] = targets[positions[permutation]]
        if not torch.equal(torch.sort(out[positions]).values,
                           torch.sort(targets[positions]).values):
            raise AssertionError("A stratum's target multiset changed.")
    return out


def _candidate_layout(artifact: Mapping):
    edge = _indices(artifact["candidate_e"], "candidate_e")
    original = _original_mask(artifact["candidate_original"])
    count_value = artifact["num_hyperedges"]
    if isinstance(count_value, bool) or int(count_value) != count_value:
        raise ValueError("num_hyperedges must be an integer.")
    num_edges = int(count_value)
    if num_edges < 0 or edge.shape != original.shape:
        raise ValueError("Invalid hyperedge count or mismatched candidate tensors.")
    if edge.numel() and (int(edge.min()) < 0 or int(edge.max()) >= num_edges):
        raise ValueError("candidate_e contains an out-of-range hyperedge index.")
    # Stable sorting supports unsorted input, retaining ascending candidate-index
    # order within each edge for the score-ranking tie rule.
    order = torch.argsort(edge, stable=True)
    offsets = torch.cat((torch.zeros(1, dtype=torch.long),
                         torch.bincount(edge, minlength=num_edges).cumsum(0)))
    return edge, original, num_edges, order, offsets


def _weights(value, shape, name):
    tensor = _vector(value, name)
    if not tensor.is_floating_point() or tensor.shape != shape:
        raise ValueError(f"{name} must be a floating-point vector aligned with candidates.")
    if not bool(torch.isfinite(tensor).all()) or bool((tensor < 0).any()):
        raise ValueError(f"{name} must contain finite, nonnegative weights.")
    return tensor


def weight_diagnostics(artifact: Mapping, weights, reference_weights=None) -> dict:
    """Return JSON-safe counts, mass, selection hashes, and per-edge invariants.

    If reference_weights is supplied, compare original weights exactly and
    compare each edge's positive added-weight multiset exactly. The aggregate
    multiset hash is invariant to which candidate receives each weight, whereas
    selection_sha256 detects changes in chosen candidate positions.
    """
    edge, original, num_edges, order, offsets = _candidate_layout(artifact)
    weights = _weights(weights, edge.shape, "weights")
    reference = (None if reference_weights is None else
                 _weights(reference_weights, edge.shape, "reference_weights"))
    addition = (~original) & (weights > 0)
    per_edge = []
    for e in range(num_edges):
        all_indices = order[int(offsets[e]):int(offsets[e + 1])]
        candidates = all_indices[~original[all_indices]]
        selected = candidates[weights[candidates] > 0]
        sorted_values = torch.sort(weights[selected]).values
        row = {
            "hyperedge": e,
            "num_original_candidates": int(original[all_indices].sum()),
            "num_new_candidates": candidates.numel(),
            "num_additions": selected.numel(),
            "addition_weight_sum": float(sorted_values.double().sum()),
            "addition_weight_multiset_sha256": _hash_tensor(sorted_values),
            "selected_candidate_indices_sha256": _hash_tensor(selected),
        }
        if reference is not None:
            ref_selected = candidates[reference[candidates] > 0]
            ref_sorted = torch.sort(reference[ref_selected]).values
            row["reference_num_additions"] = ref_selected.numel()
            row["reference_weight_multiset_sha256"] = _hash_tensor(ref_sorted)
            row["count_exact_match"] = selected.numel() == ref_selected.numel()
            row["weight_multiset_exact_match"] = (
                weights.dtype == reference.dtype and torch.equal(sorted_values, ref_sorted))
        per_edge.append(row)
    invariant_rows = [(r["hyperedge"], r["num_additions"],
                       r["addition_weight_multiset_sha256"]) for r in per_edge]
    audit = {
        "num_candidates": edge.numel(),
        "num_hyperedges_checked": num_edges,
        "num_original_candidates": int(original.sum()),
        "num_new_candidates": int((~original).sum()),
        "active_original": int((original & (weights > 0)).sum()),
        "selected_additions": int(addition.sum()),
        "original_weight_sum": float(weights[original].double().sum()),
        "addition_weight_sum": math.fsum(r["addition_weight_sum"] for r in per_edge),
        "total_weight_sum": float(weights.double().sum()),
        "weights_sha256": _hash_tensor(weights),
        "original_weights_sha256": _hash_tensor(weights[original]),
        "selection_sha256": _hash_tensor(torch.where(addition)[0]),
        "per_edge_count_and_weight_multiset_sha256": hashlib.sha256(
            json.dumps(invariant_rows, separators=(",", ":")).encode("ascii")).hexdigest(),
        "per_edge": per_edge,
    }
    if reference is not None:
        ref_addition = (~original) & (reference > 0)
        overlap = int((addition & ref_addition).sum())
        union = int((addition | ref_addition).sum())
        audit.update({
            "original_weights_unchanged": (
                weights.dtype == reference.dtype and
                torch.equal(weights[original], reference[original])),
            "per_edge_count_exact_match": all(r["count_exact_match"] for r in per_edge),
            "per_edge_weight_multiset_exact_match": all(
                r["weight_multiset_exact_match"] for r in per_edge),
            "same_selected_as_reference": overlap,
            "different_selected_from_reference": int(addition.sum()) - overlap,
            "selection_jaccard": overlap / union if union else 1.0,
        })
    return audit


def matched_rank_weights(artifact: Mapping, full_weights, scores):
    """Choose additions by score while exactly retaining Full's per-edge budget.

    Preserve every original incidence weight. For each hyperedge, take exactly
    as many non-original candidates as Full has positive added weights. Choose
    descending scores, break ties by ascending global candidate-array index,
    and assign Full's descending positive added weights to that ranked choice.
    Return (weights, diagnostics). This control inherits Full's weight/count
    template and is not an independently tuned LLM-free method.
    """
    edge, original, num_edges, order, offsets = _candidate_layout(artifact)
    full_weights = _weights(full_weights, edge.shape, "full_weights")
    scores = _vector(scores, "scores")
    if (scores.shape != edge.shape or scores.is_complex() or
            not bool(torch.isfinite(scores).all())):
        raise ValueError("scores must be finite real values aligned with all candidates.")
    out = torch.where(original, full_weights, torch.zeros_like(full_weights))
    for e in range(num_edges):
        all_indices = order[int(offsets[e]):int(offsets[e + 1])]
        candidates = all_indices[~original[all_indices]]
        full_selected = candidates[full_weights[candidates] > 0]
        if full_selected.numel() == 0:
            continue
        ranked = torch.argsort(scores[candidates], descending=True, stable=True)
        selected = candidates[ranked[:full_selected.numel()]]
        out[selected] = torch.sort(full_weights[full_selected], descending=True).values
    audit = weight_diagnostics(artifact, out, full_weights)
    if not all(audit[key] for key in (
            "original_weights_unchanged", "per_edge_count_exact_match",
            "per_edge_weight_multiset_exact_match")):
        raise AssertionError("Matched rank weights violated the Full template.")
    audit["scores_sha256"] = _hash_tensor(scores)
    audit["selection_rule"] = "descending score; ties ascending candidate-array index"
    audit["inherits_full_count_and_weight_template"] = True
    return out, audit


def self_test() -> dict:
    """Synthetic checks only: no files, labels, API calls, or model training."""
    original = torch.tensor([True, False] * 240)
    indices = torch.arange(400)
    targets = torch.arange(400, dtype=torch.float64) / 400
    snapshots = (indices.clone(), original.clone(), targets.clone())
    for seed in DEFAULT_SAMPLE_SEEDS:
        budgets = nested_stratified_budgets(indices, original, seed)
        previous = set()
        for budget, subset in sorted(budgets.items()):
            assert len(subset) == budget and int(original[subset].sum()) == budget // 2
            assert previous.issubset(set(subset.tolist()))
            assert torch.equal(subset, nested_stratified_budgets(indices, original, seed)[budget])
            previous = set(subset.tolist())
        assert torch.equal(budgets[400], indices)
    # Validate all budgets for imbalanced caches, including singleton strata.
    for n_original in (1, 2, 4, 9):
        mask = torch.tensor([True] * n_original + [False] * (10 - n_original))
        subsets = nested_stratified_budgets(torch.arange(10), mask, 17, tuple(range(2, 11)))
        assert all(bool(mask[s].any()) and bool((~mask[s]).any()) for s in subsets.values())
    shuffled = stratified_shuffle_targets(indices, targets, original, 27)
    assert not torch.equal(shuffled, targets)
    assert torch.equal(shuffled, stratified_shuffle_targets(indices, targets, original, 27))
    for flag in (True, False):
        positions = torch.where(original[indices] == flag)[0]
        assert torch.equal(torch.sort(shuffled[positions]).values,
                           torch.sort(targets[positions]).values)
    artifact = {
        "candidate_e": torch.tensor([0, 0, 0, 0, 1, 1, 1, 2]),
        "candidate_original": torch.tensor([True, False, False, False, True, False, False, True]),
        "num_hyperedges": 4,
    }
    full = torch.tensor([.8, .2, 0., .6, 1., 0., .4, 0.], dtype=torch.float64)
    scores = torch.tensor([0., .1, .9, .7, 0., .5, .5, 0.])
    expected = torch.tensor([.8, 0., .6, .2, 1., .4, 0., 0.], dtype=torch.float64)
    actual, audit = matched_rank_weights(artifact, full, scores)
    assert torch.equal(actual, expected)
    assert audit["selected_additions"] == 3 and audit["num_hyperedges_checked"] == 4
    ref_audit = weight_diagnostics(artifact, full)
    assert (audit["per_edge_count_and_weight_multiset_sha256"] ==
            ref_audit["per_edge_count_and_weight_multiset_sha256"])
    assert audit["selection_sha256"] != ref_audit["selection_sha256"]
    # Arbitrary edge order is supported; rank ties use the *current* array index.
    permutation = torch.tensor([4, 0, 1, 2, 3, 5, 6, 7])
    unsorted_artifact = {"candidate_e": artifact["candidate_e"][permutation],
                         "candidate_original": artifact["candidate_original"][permutation],
                         "num_hyperedges": 4}
    unsorted, _ = matched_rank_weights(unsorted_artifact, full[permutation], scores[permutation])
    assert torch.equal(unsorted, expected[permutation])
    assert all(torch.equal(a, b) for a, b in zip((indices, original, targets), snapshots))
    negative_cases = [
        lambda: nested_stratified_budgets(indices, original, 0, (401,)),
        lambda: nested_stratified_budgets(indices, original, 0, (1,)),
        lambda: nested_stratified_budgets(indices, original, 0, (50, 50)),
        lambda: nested_stratified_budgets(torch.tensor([0, 0]), original, 0, (2,)),
        lambda: nested_stratified_budgets(torch.tensor([0, 2]), original, 0, (2,)),
        lambda: stratified_shuffle_targets(indices, torch.full((400,), float("nan")), original, 0),
        lambda: matched_rank_weights(artifact, -full, scores),
        lambda: matched_rank_weights(artifact, full, torch.full_like(scores, float("nan"))),
    ]
    for operation in negative_cases:
        try:
            operation()
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid input was accepted.")
    return {"status": "passed", "sample_seeds": list(DEFAULT_SAMPLE_SEEDS),
            "budgets": list(DEFAULT_BUDGETS), "negative_cases": len(negative_cases),
            "checks": ["nested balanced budgets", "reproducible sampling", "full-cache order",
                       "imbalanced strata", "within-stratum shuffle multisets", "stable rank ties",
                       "exact original weights", "per-edge counts and weight multisets",
                       "empty edges", "zero-weight originals", "unsorted edges", "input immutability"],
            "api_called": False, "training_run": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run synthetic checks only.")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), ensure_ascii=False, indent=2))
    else:
        parser.print_help()
