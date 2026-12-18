"""Offline performance-only benchmark, to run AFTER the extended Cora audit.

This creates no accuracy result and does not change any frozen method/source.
Only the original training subset's labels are indexed; validation and test
labels/masks are not used.  No API calls or model downloads are possible.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from llmHG import run_cora_strict_ablation as base

OUT = ROOT / "outputs/cora_extended_validation_ablation_20261015"
PREVIOUS = ROOT / "outputs/cora_component_ablation_verified_20261015"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_hash(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def ridge_fit_double(train_features, train_targets, alpha):
    """Exact double-precision fit part of core.fit_ridge_predict.

    Double state is retained so the separated prediction does not introduce
    the rounding in core's optional float32 serialization state.
    """
    if alpha < 0:
        raise ValueError("alpha must be non-negative")
    train_x = train_features.detach().cpu().double()
    train_y = train_targets.detach().cpu().double().view(-1)
    if train_x.ndim != 2 or train_x.shape[0] != train_y.numel() or train_y.numel() < 2:
        raise ValueError("Invalid ridge training arrays")
    feature_mean = train_x.mean(dim=0)
    feature_scale = train_x.std(dim=0, unbiased=False).clamp_min(1e-8)
    target_mean = train_y.mean()
    standardized_train = (train_x - feature_mean) / feature_scale
    centered_target = train_y - target_mean
    identity = torch.eye(train_x.shape[1], dtype=torch.float64)
    gram = standardized_train.T @ standardized_train + float(alpha) * identity
    coefficients = torch.linalg.solve(gram, standardized_train.T @ centered_target)
    return dict(feature_mean=feature_mean, feature_scale=feature_scale,
                coefficients=coefficients, target_mean=target_mean)


def ridge_predict_double(state, evaluation_features):
    evaluation = evaluation_features.detach().cpu().double()
    if evaluation.ndim != 2 or evaluation.shape[1] != state["coefficients"].numel():
        raise ValueError("Invalid ridge evaluation matrix")
    standardized = (evaluation - state["feature_mean"]) / state["feature_scale"]
    return (standardized @ state["coefficients"] + state["target_mean"]).clamp(0.0, 1.0).float()


def describe_times(values):
    values = np.asarray(values, dtype=np.float64)
    return dict(unit="seconds", count=len(values), values=values.tolist(),
                median=float(np.median(values)), mean=float(values.mean()),
                std_population=float(values.std(ddof=0)), minimum=float(values.min()),
                maximum=float(values.max()))


def cpu_time(function, warmups=1, repeats=7):
    for _ in range(warmups):
        function()
    durations = []
    result = None
    for _ in range(repeats):
        started = time.perf_counter()
        result = function()
        durations.append(time.perf_counter() - started)
    return result, describe_times(durations)


def load_inputs(name):
    manifest_path = PREVIOUS / name / "manifest.json"
    manifest = read_json(manifest_path)
    spec = base.first_ablation.DATASETS[name]
    if file_hash(spec["artifact"]) != manifest["artifact_file_sha256"]:
        raise ValueError("Frozen artifact file hash changed")
    if file_hash(spec["llm_results"]) != manifest["teacher_cache_sha256"]:
        raise ValueError("Frozen teacher cache hash changed")
    # torch deserialization loads the packed artifact.  Only the original
    # train subset is indexed from labels; no validation/test label is read.
    artifact = base.core.torch_load(Path(spec["artifact"]))
    train_mask = artifact["train_masks"][0].cpu().bool()
    train_indices = train_mask.nonzero().flatten()
    train_labels = artifact["labels"][train_indices].detach().cpu().long()
    if train_indices.numel() != 140:
        raise ValueError("Expected 140 original split-0 training nodes")
    artifact = {key: value for key, value in artifact.items()
                if key not in ("labels", "train_masks", "val_masks", "test_masks")}
    if artifact["artifact_id"] != manifest["artifact_id"]:
        raise ValueError("Artifact identity mismatch")
    indices, targets, _ = base.core.load_llm_targets(Path(spec["llm_results"]), artifact)
    if indices.numel() != 400 or not torch.equal(indices, torch.sort(artifact["sampled_candidate_indices"]).values):
        raise ValueError("Expected the complete frozen 400-sample teacher cache")
    frozen_weights_path = PREVIOUS / name / "frozen_weights.pt"
    weights = base.core.torch_load(frozen_weights_path)["full"].cpu().float()
    if tensor_hash(weights) != manifest["weights_sha256"]["full"]:
        raise ValueError("Frozen Full weights mismatch")
    previous_structure = read_json(PREVIOUS / name / "structure_audit.json")
    frozen_prediction_hash = previous_structure["full"]["scores_sha256"]
    preparation_path = OUT / name / "preparation.json"
    preparation = read_json(preparation_path)
    if preparation["config"] != manifest["complete_method_config"]:
        raise ValueError("Extended-audit configuration differs from frozen Full")
    metadata = dict(dataset=name, artifact_id=artifact["artifact_id"],
                    artifact_path=str(spec["artifact"]), artifact_sha256=manifest["artifact_file_sha256"],
                    teacher_cache_sha256=manifest["teacher_cache_sha256"],
                    frozen_weights_path=str(frozen_weights_path), frozen_full_weights_sha256=tensor_hash(weights),
                    frozen_full_prediction_sha256=frozen_prediction_hash,
                    preparation_sha256=file_hash(preparation_path), source_manifest_sha256=file_hash(manifest_path),
                    train_indices_sha256=tensor_hash(train_indices), original_training_nodes=140,
                    feature_shape=list(artifact["features"].shape),
                    candidate_relations=int(artifact["candidate_v"].numel()),
                    active_original_relations=int(artifact["candidate_original"].sum()),
                    active_full_relations=int((weights > 0).sum()), teacher_scores=400,
                    text_teacher_preparation=preparation.get("text_teachers"))
    return artifact, indices, targets, weights, manifest["complete_method_config"], train_indices, train_labels, metadata


def cpu_benchmark(artifact, indices, targets, weights, config, frozen_prediction_hash):
    relation = artifact["relation_features"].cpu().float()
    train_relation = relation[indices]
    alpha = float(config["ridge_alpha"])
    state = ridge_fit_double(train_relation, targets, alpha)
    predictions = ridge_predict_double(state, relation)
    expected, _ = base.core.fit_ridge_predict(train_relation, targets, relation, alpha)
    if not torch.equal(predictions, expected):
        raise ValueError("Separated ridge does not match core predictions bit-for-bit")
    if tensor_hash(predictions) != frozen_prediction_hash:
        raise ValueError("Separated ridge predictions do not match frozen Full score hash")
    reconstructed, _ = base.policy_builder(artifact, predictions, config)
    if not torch.equal(reconstructed, weights):
        raise ValueError("Separated ridge policy does not match frozen Full weights bit-for-bit")
    state, fitting = cpu_time(lambda: ridge_fit_double(train_relation, targets, alpha))
    prediction, predicting = cpu_time(lambda: ridge_predict_double(state, relation))
    rebuilt, policy = cpu_time(lambda: base.policy_builder(artifact, prediction, config))
    assert tensor_hash(prediction) == tensor_hash(expected)
    assert tensor_hash(rebuilt[0]) == tensor_hash(weights)
    return dict(warmups_per_stage=1, repeats_per_stage=7, ridge_fit=fitting,
                all_candidate_predict=predicting, incidence_policy=policy,
                ridge_predictions_sha256=tensor_hash(prediction),
                frozen_full_weights_sha256=tensor_hash(weights),
                exact_core_prediction_match=True, exact_frozen_full_prediction_match=True,
                exact_frozen_full_weight_match=True,
                boundaries={
                    "ridge_fit": "400x6 input CPU float32->float64 conversion, train standardization, centered target, regularized 6x6 solve; retain double fit state",
                    "predict": "all candidate features CPU float32->float64 conversion, training-statistic standardization, matrix-vector prediction, clipping, float32 output",
                    "policy": "complete existing frozen conservative policy builder including its returned diagnostics",
                    "excluded": "disk/cache loading, sample indexing, candidate retrieval and relation-feature creation, API generation, five-fold fidelity diagnostics, classifier training",
                    "bm25": "reuse previously recorded preparation elapsed time; do not recompute",
                })


def gpu_one(artifact, weights_cpu, config, train_indices_cpu, train_labels_cpu, device, seed):
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    features = artifact["features"].float().to(device)
    vertex = artifact["candidate_v"].long().to(device)
    edge = artifact["candidate_e"].long().to(device)
    weights = weights_cpu.float().to(device)
    train_indices = train_indices_cpu.to(device)
    train_labels = train_labels_cpu.to(device)
    model = base.core.FixedStructureHGNN(
        features.shape[1], int(config["hidden_channels"]), int(artifact["num_classes"]),
        float(config["dropout"]), config["normalization"] == "symmetric",
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["lr"]),
                                 weight_decay=float(config["weight_decay"]))
    edge_count = int(artifact["num_hyperedges"])

    def train_step():
        optimizer.zero_grad(set_to_none=True)
        logits = model(features, vertex, edge, weights, edge_count)
        loss = F.cross_entropy(logits[train_indices], train_labels)
        loss.backward()
        optimizer.step()

    model.train()
    for _ in range(5):
        train_step()
    torch.cuda.synchronize(device)
    train_resident = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    train_times = []
    for _ in range(20):
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        train_step()
        torch.cuda.synchronize(device)
        train_times.append(time.perf_counter() - started)
    train_peak = torch.cuda.max_memory_allocated(device)
    # Remove training-only state before measuring label-free inference.
    optimizer.zero_grad(set_to_none=True)
    del optimizer, train_indices, train_labels
    model.eval()
    with torch.no_grad():
        for _ in range(5):
            model(features, vertex, edge, weights, edge_count)
        torch.cuda.synchronize(device)
        inference_resident = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        inference_times = []
        for _ in range(20):
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            model(features, vertex, edge, weights, edge_count)
            torch.cuda.synchronize(device)
            inference_times.append(time.perf_counter() - started)
        inference_peak = torch.cuda.max_memory_allocated(device)
    return dict(seed=seed, training_steps=describe_times(train_times),
                inference_forward=describe_times(inference_times),
                peak_allocated_training_bytes=train_peak,
                training_resident_before_measured_steps_bytes=train_resident,
                training_peak_minus_resident_bytes=train_peak-train_resident,
                peak_allocated_inference_bytes=inference_peak,
                inference_resident_before_measured_forward_bytes=inference_resident,
                inference_peak_minus_resident_bytes=inference_peak-inference_resident)


def gpu_benchmark(artifact, full_weights, config, train_indices, train_labels, device):
    weights = {"full": full_weights, "hgnn_binary": artifact["candidate_original"].cpu().float()}
    records = {key: [] for key in weights}
    # Alternate order across repeated, identically initialized model pairs.
    for repetition in range(3):
        order = ("full", "hgnn_binary") if repetition % 2 == 0 else ("hgnn_binary", "full")
        for method in order:
            records[method].append(gpu_one(artifact, weights[method], config,
                                           train_indices, train_labels, device, 912026 + repetition))
    result = {}
    for method, repeats in records.items():
        result[method] = dict(
            repeats=repeats,
            training_steps=describe_times([value for repeat in repeats for value in repeat["training_steps"]["values"]]),
            inference_forward=describe_times([value for repeat in repeats for value in repeat["inference_forward"]["values"]]),
            maximum_peak_allocated_training_bytes=max(row["peak_allocated_training_bytes"] for row in repeats),
            maximum_peak_allocated_inference_bytes=max(row["peak_allocated_inference_bytes"] for row in repeats),
        )
    result["full_over_binary_median_time_ratio"] = {
        "training_step": result["full"]["training_steps"]["median"] / result["hgnn_binary"]["training_steps"]["median"],
        "inference_forward": result["full"]["inference_forward"]["median"] / result["hgnn_binary"]["inference_forward"]["median"],
    }
    result["protocol"] = {
        "implementation": "same FixedStructureHGNN for both; binary HGNN uses original incidence weights and is the ablation baseline, not a separate repository-kernel timing comparison",
        "shared_candidate_arrays": "retain all candidate positions including zero-weight entries, exactly as in the ablation trainer; sparse zero entries are not pruned",
        "training_labels": "only original split-0 training 140 nodes, identical for both methods; differs from the 112-node inner-fit audit",
        "model_config": config,
        "repetitions": 3, "warmup_training_steps": 5, "measured_training_steps_per_repeat": 20,
        "warmup_inference_forwards": 5, "measured_inference_forwards_per_repeat": 20,
        "train_boundary": "zero_grad(set_to_none), whole-graph forward, training-subset cross entropy, backward, Adam.step; synchronization immediately before/after each measured step",
        "inference_boundary": "model.eval/no_grad whole-graph forward; no labels or metrics; synchronization immediately before/after each measured forward",
        "excluded": "model initialization, optimizer creation, host-to-device transfer, checkpoint selection/evaluation, data loading, teacher generation and graph preparation",
        "memory": "PyTorch CUDA peak allocated (not reserved/total physical GPU memory); training after warmup with Adam state; inference after optimizer and gradients deleted",
        "interpretation": "fixed-work performance benchmark, no accuracy evaluation or hyperparameter selection; not end-to-end convergence time",
    }
    return result


def run(device):
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("This paired GPU benchmark requires CUDA")
    state = read_json(OUT / "run_state.json")
    if state.get("stage") != "complete":
        raise RuntimeError("Wait until the extended validation audit completes before benchmarking")
    destination = OUT / "cost_benchmark.json"
    if destination.exists():
        raise FileExistsError("A cost report already exists; do not silently overwrite it")
    lock = OUT / "cost_benchmark.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(fd)
    started = time.perf_counter()
    try:
        report = {
            "status": "complete", "purpose": "performance_only_no_classification_metrics",
            "api_calls_this_round": 0, "historical_api_tokens": None,
            "historical_api_money": None, "historical_api_latency_seconds": None,
            "historical_api_note": "Not established from this frozen score cache; unknown is not zero",
            "no_validation_or_test_labels_indexed": True, "classification_metrics_computed": False,
            "runtime": {
                "python": sys.version, "platform": platform.platform(), "processor": platform.processor(),
                "logical_cpu_count": os.cpu_count(), "torch": torch.__version__, "numpy": np.__version__,
                "cpu_threads": torch.get_num_threads(), "cpu_interop_threads": torch.get_num_interop_threads(),
                "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                "gpu": torch.cuda.get_device_name(device), "device": str(device),
                "gpu_total_memory_bytes": torch.cuda.get_device_properties(device).total_memory,
                "cudnn_benchmark": torch.backends.cudnn.benchmark,
                "cudnn_deterministic": torch.backends.cudnn.deterministic,
                "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            },
            "script_sha256": file_hash(__file__), "datasets": [],
        }
        with patch("requests.sessions.Session.request", side_effect=RuntimeError("Network requests forbidden")):
            for name in ("cora_text", "cora_notext"):
                artifact, indices, targets, weights, config, train_indices, train_labels, metadata = load_inputs(name)
                cpu = cpu_benchmark(artifact, indices, targets, weights, config,
                                    metadata["frozen_full_prediction_sha256"])
                gpu = gpu_benchmark(artifact, weights, config, train_indices, train_labels, device)
                report["datasets"].append(dict(**metadata, cpu=cpu, gpu=gpu))
                print(f"[cost benchmark] {name} completed; no classification metrics computed", flush=True)
        report["total_benchmark_wall_seconds"] = time.perf_counter() - started
        base.atomic_json(destination, report)
    finally:
        lock.unlink()
    print(str(destination), flush=True)


def self_test():
    generator = torch.Generator().manual_seed(19)
    train = torch.randn(24, 6, generator=generator)
    train[:, -1] = 1.0
    targets = torch.rand(24, generator=generator)
    evaluate = torch.randn(37, 6, generator=generator)
    evaluate[:, -1] = 1.0
    for alpha in (0.1, 3.0):
        state = ridge_fit_double(train, targets, alpha)
        actual = ridge_predict_double(state, evaluate)
        expected, _ = base.core.fit_ridge_predict(train, targets, evaluate, alpha)
        assert torch.equal(actual, expected), "Separated ridge changed prediction arithmetic"
        assert actual.dtype == torch.float32 and torch.isfinite(actual).all()
    times = describe_times([1., 2., 3.])
    assert times["median"] == 2. and times["count"] == 3
    print("Cost benchmark self-test passed (synthetic CPU only; no dataset or CUDA benchmark).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("self-test", "run"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.command == "self-test":
        self_test()
    else:
        run(torch.device(args.device))
