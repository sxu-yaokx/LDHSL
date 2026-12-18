r"""Run the 23 DHG-Bench node baselines on DBLP without raw node text.

All runs consume the artifact built by coauthor_dblp_notext_llm_sr_hgnn.py:
the original 22,363 hyperedges, numeric node features, labels, and ten official
train/test splits. A stratified 20% validation holdout is already frozen in the
artifact, so every model uses exactly the same masks. No baseline model source
code is changed. Checkpoints use validation Accuracy, then Macro-F1, and each
test mask is read only after checkpoint selection.

Examples:
  python llmHG/run_coauthor_dblp_all_baselines.py list
  python llmHG/run_coauthor_dblp_all_baselines.py run --method HCHA --device cuda:1
  python llmHG/run_coauthor_dblp_all_baselines.py run-all --device cuda:1 --skip-report
  python llmHG/run_coauthor_dblp_all_baselines.py report
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any, Dict, Mapping, Optional, Tuple

import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmHG import run_cora_all_baselines as base  # noqa: E402
from llmHG import run_citeseer_all_baselines as citeseer  # noqa: E402
from llmHG.tmphn_static_cache import (  # noqa: E402
    enable_static_aggregation_cache,
    install_static_aggregation_cache,
)


DATASET_NAME = "coauthor_dblp_official_no_raw_text"
DATASET_CLASS = "without_raw_node_text"
DEFAULT_ARTIFACT = (
    ROOT / "outputs/coauthor_dblp_notext_llm_sr_hgnn/coauthor_dblp_notext_artifact.pt"
)
DEFAULT_PROPOSED = (
    ROOT / "outputs/coauthor_dblp_notext_llm_sr_hgnn/coauthor_dblp_notext_comparison.json"
)
DEFAULT_HGNN = (
    ROOT / "outputs/coauthor_dblp_notext_llm_sr_hgnn/coauthor_dblp_notext_hgnn_baseline.json"
)
DEFAULT_OUTPUT_DIR = ROOT / "outputs/coauthor_dblp_notext_all_baselines_reset"
CLASSIFICATION = (
    ROOT / "outputs/coauthor_dblp_notext_llm_sr_hgnn/dataset_classification.json"
)
METHODS = base.METHODS
DISPLAY_NAMES = base.DISPLAY_NAMES
BASE_MAKE_ARGS = base.make_args
BASE_PREPARE_MODEL = base.prepare_model
_TMPHN_CACHE_SECONDS = 0.0


def verify_dataset_classification() -> Dict[str, Any]:
    if not CLASSIFICATION.is_file():
        raise FileNotFoundError(
            "DBLP text classification must be recorded before training: "
            f"{CLASSIFICATION}"
        )
    record = json.loads(CLASSIFICATION.read_text(encoding="utf-8"))
    if record.get("dataset") != "coauthor_dblp" or record.get("classification") != DATASET_CLASS:
        raise ValueError(f"Unexpected DBLP text classification in {CLASSIFICATION}")
    return record


def load_method_config(method: str) -> Tuple[Dict[str, Any], str]:
    """Use the DBLP YAML section when present, otherwise the public default."""

    config_path = base.DHGBENCH / "lib_yamls/node_yamls" / f"config_{method.lower()}.yaml"
    if not config_path.exists():
        if method in {"CEGCN", "CEGAT"}:
            return dict(base.CEG_FALLBACK), "explicit_fallback_no_repository_yaml"
        raise FileNotFoundError(f"No repository YAML for {method}: {config_path}")
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("default"), dict):
        raise ValueError(f"Malformed method configuration: {config_path}")
    if "coauthor_dblp" in payload:
        selected = payload["coauthor_dblp"]
        if not isinstance(selected, dict):
            raise ValueError(f"Malformed coauthor_dblp configuration: {config_path}")
        return dict(selected), "repository_coauthor_dblp_yaml"
    return dict(payload["default"]), "repository_default_yaml_no_dblp_section"


def make_args(
    method: str, config: Mapping[str, Any], device: torch.device, epochs: int
) -> SimpleNamespace:
    args = BASE_MAKE_ARGS(method, config, device, epochs)
    args.dname = "coauthor_dblp"
    return args


def configure_base() -> None:
    shared_tmphn_cache = None

    def prepare_model_with_static_cache(data: Any, args: SimpleNamespace,
                                        device: torch.device) -> torch.nn.Module:
        nonlocal shared_tmphn_cache
        global _TMPHN_CACHE_SECONDS
        model = BASE_PREPARE_MODEL(data, args, device)
        # DHG-Bench's official semi_node_cls_training resets each fresh model
        # before constructing the optimizer. Preserve that initialization rule
        # for all 23 methods and all ten frozen splits.
        model.reset_parameters()
        if args.method == "TMPHN":
            started = time.perf_counter()
            if shared_tmphn_cache is None:
                print("TMPHN static aggregation cache: computing original frozen "
                      "first-layer output for all nodes", flush=True)
                shared_tmphn_cache = enable_static_aggregation_cache(
                    model, int(data.x.shape[0]))
                print("TMPHN static aggregation cache: ready", flush=True)
            else:
                install_static_aggregation_cache(model, shared_tmphn_cache)
            _TMPHN_CACHE_SECONDS += time.perf_counter() - started
        elif args.method == "DPHGNN":
            # DPHGNN discards both global attention weight matrices. Asking
            # PyTorch not to materialize them keeps the original attention
            # output/gradients while enabling memory-efficient SDPA kernels.
            for layer in (
                model.taa_layer.taa_spatial_layer,
                model.taa_layer.taa_spectral_layer,
            ):
                attention = layer.MHA
                original_forward = attention.forward

                def forward_without_weights(self: torch.nn.MultiheadAttention,
                                            query: torch.Tensor, key: torch.Tensor,
                                            value: torch.Tensor, *,
                                            _original=original_forward, **kwargs: Any):
                    if kwargs.get("need_weights") is True:
                        raise ValueError("DPHGNN does not consume attention weights")
                    kwargs["need_weights"] = False
                    return _original(query, key, value, **kwargs)

                attention.forward = MethodType(forward_without_weights, attention)
        return model

    base.load_method_config = load_method_config
    base.make_args = make_args
    base.prepare_model = prepare_model_with_static_cache
    base.train_one_split = citeseer.train_one_split_accuracy


def run_method(args: argparse.Namespace) -> int:
    verify_dataset_classification()
    configure_base()
    method = base.validate_method(args.method)
    # This records the class before the first optimizer step in every result.
    print(f"dataset={DATASET_NAME} classification={DATASET_CLASS}", flush=True)
    result = int(base.run_method(args))
    output_path = Path(args.output_dir).resolve() / "methods" / f"{method}.json"
    if output_path.is_file():
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        payload["dataset"] = DATASET_NAME
        payload["dataset_classification"] = DATASET_CLASS
        payload["classification_record"] = str(CLASSIFICATION)
        try:
            artifact = base.load_artifact(Path(args.artifact).resolve())
            payload["artifact_id"] = artifact.get("artifact_id")
            payload["node_count"] = int(artifact["features"].shape[0])
            payload["hyperedge_count"] = int(artifact["num_hyperedges"])
            payload["incidence_count"] = int(artifact["original_v"].numel())
            payload["split_count_available"] = int(artifact["train_masks"].shape[0])
        except Exception:
            # Preserve the original failure record when loading the artifact failed.
            pass
        protocol = payload.get("training_protocol")
        if isinstance(protocol, dict):
            protocol["selection_metric"] = "validation_accuracy_then_macro_f1"
            protocol["model_reset_before_each_split"] = True
            protocol["validation_split"] = (
                "stratified_20_percent_from_each_official_train_seed_2026_plus_split"
            )
            protocol["test_usage"] = "once_after_checkpoint_selection"
            if method == "TMPHN":
                protocol["equivalent_static_cache"] = (
                    "one_layer_frozen_input_aggregation_computed_once_and_reused_"
                    "across_splits_after_full_input_sha256_match"
                )
            elif method == "DPHGNN":
                protocol["equivalent_attention_output_only"] = (
                    "PyTorch MultiheadAttention need_weights=False; discarded "
                    "weights are not materialized, with unchanged full-global attention"
                )
        if method == "TMPHN":
            payload["static_aggregation_cache_seconds"] = _TMPHN_CACHE_SECONDS
        base.json_dump(output_path, payload)
    return result


def run_all(args: argparse.Namespace) -> int:
    verify_dataset_classification()
    selected = METHODS if not args.methods else tuple(
        base.validate_method(item.strip())
        for item in args.methods.split(",")
        if item.strip()
    )
    output_dir = Path(args.output_dir).resolve()
    if not args.status_stem or Path(args.status_stem).name != args.status_stem:
        raise ValueError("--status-stem must be one plain filename stem")
    status_path = output_dir / f"{args.status_stem}{'_smoke' if args.smoke else ''}.json"
    artifact_path = Path(args.artifact).resolve()
    artifact = base.load_artifact(artifact_path)
    expected_artifact_id = artifact.get("artifact_id")
    del artifact
    statuses = []
    for index, method in enumerate(selected, start=1):
        print(f"\n===== [{index}/{len(selected)}] {method} =====", flush=True)
        result_path = output_dir / "methods" / f"{method}.json"
        if args.skip_existing_success and not args.smoke and result_path.is_file():
            try:
                existing = json.loads(result_path.read_text(encoding="utf-8"))
                expected_config, expected_source = load_method_config(method)
                complete_splits = sorted(int(row["split"]) for row in existing["splits"])
                valid = (
                    existing.get("status") == "success"
                    and existing.get("method") == method
                    and not existing.get("smoke")
                    and existing.get("dataset") == DATASET_NAME
                    and existing.get("dataset_classification") == DATASET_CLASS
                    and existing.get("artifact_id") == expected_artifact_id
                    and Path(existing["artifact"]).resolve() == artifact_path
                    and existing.get("repository_config") == expected_config
                    and existing.get("config_source") == expected_source
                    and complete_splits == list(range(int(args.num_splits)))
                    and existing.get("training_protocol", {}).get("selection_metric")
                    == "validation_accuracy_then_macro_f1"
                    and existing.get("training_protocol", {}).get(
                        "model_reset_before_each_split") is True
                    and int(existing.get("training_protocol", {}).get("max_epochs", -1))
                    == min(int(args.epochs), int(expected_config.get("epochs", args.epochs)))
                    and int(existing.get("training_protocol", {}).get("common_epoch_cap", -1))
                    == int(args.epochs)
                    and int(existing.get("training_protocol", {}).get("patience", -1))
                    == int(args.patience)
                    and "aggregate" in existing
                )
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                valid = False
            if valid:
                print(f"reused_valid_result={result_path}", flush=True)
                statuses.append({"method": method, "returncode": 0,
                                 "seconds": 0.0, "reused_existing_success": True})
                base.json_dump(status_path,
                               {"dataset": DATASET_NAME,
                                "dataset_classification": DATASET_CLASS,
                                "runs": statuses})
                continue
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "run",
            "--method",
            method,
            "--artifact",
            str(artifact_path),
            "--output-dir",
            str(output_dir),
            "--device",
            args.device,
            "--num-splits",
            str(args.num_splits),
            "--epochs",
            str(args.epochs),
            "--patience",
            str(args.patience),
            "--log-every",
            str(args.log_every),
        ]
        if args.smoke:
            command.append("--smoke")
        started = time.perf_counter()
        log_path = output_dir / "logs" / f"{method}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as log_handle:
            completed = subprocess.run(
                command, cwd=str(ROOT), check=False, stdout=log_handle,
                stderr=subprocess.STDOUT,
            )
        statuses.append(
            {"method": method, "returncode": completed.returncode,
             "seconds": time.perf_counter() - started, "log": str(log_path)}
        )
        print(f"{method}: exit={completed.returncode} log={log_path}", flush=True)
        base.json_dump(
            status_path,
            {"dataset": DATASET_NAME, "dataset_classification": DATASET_CLASS,
             "runs": statuses},
        )
    if not args.smoke and not args.skip_report:
        build_report(argparse.Namespace(output_dir=str(output_dir), proposed=args.proposed))
    failures = sum(row["returncode"] != 0 for row in statuses)
    print(f"completed={len(statuses)} failures={failures}")
    return 0 if failures == 0 else 2


def append_comparison(
    rows: list[Dict[str, Any]], proposed: Mapping[str, Any], name: str,
    result: Mapping[str, Any], source: str,
) -> None:
    accuracy = base.paired_comparison(proposed["splits"], result["splits"], "test_accuracy")
    macro_f1 = base.paired_comparison(proposed["splits"], result["splits"], "test_macro_f1")
    if len(accuracy["shared_splits"]) != 10 or len(macro_f1["shared_splits"]) != 10:
        raise ValueError(f"{name}: comparison needs all ten matching official splits")
    rows.append({
        "method": name,
        "source": source,
        "test_accuracy_mean": result["aggregate"]["test_accuracy"]["mean"],
        "test_accuracy_std": result["aggregate"]["test_accuracy"]["std"],
        "test_macro_f1_mean": result["aggregate"]["test_macro_f1"]["mean"],
        "test_macro_f1_std": result["aggregate"]["test_macro_f1"]["std"],
        "accuracy_delta_proposed_minus_method": accuracy["mean_delta_proposed_minus_baseline"],
        "macro_f1_delta_proposed_minus_method": macro_f1["mean_delta_proposed_minus_baseline"],
        "accuracy_wins": accuracy["proposed_wins"],
        "accuracy_ties": accuracy["ties"],
        "accuracy_losses": accuracy["baseline_wins"],
        "accuracy_paired_t_p": accuracy["paired_t_test_p_value"],
    })


def build_report(args: argparse.Namespace) -> int:
    verify_dataset_classification()
    output_dir = Path(args.output_dir).resolve()
    proposed_path = Path(args.proposed).resolve()
    if not proposed_path.is_file():
        raise FileNotFoundError(f"Proposed-method comparison is not ready: {proposed_path}")
    frozen = json.loads(proposed_path.read_text(encoding="utf-8"))
    proposed = frozen["proposed"]
    artifact_id = frozen.get("artifact_id")
    rows: list[Dict[str, Any]] = []
    failures: list[Dict[str, str]] = []
    append_comparison(rows, proposed, "HGNN", frozen["baseline"], "frozen_same_protocol")
    for method in METHODS:
        path = output_dir / "methods" / f"{method}.json"
        if not path.is_file():
            failures.append({"method": method, "reason": "not_run"})
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("status") != "success" or result.get("smoke"):
            failures.append({"method": method,
                             "reason": str(result.get("error", result.get("status")))})
            continue
        if result.get("training_protocol", {}).get(
            "model_reset_before_each_split") is not True:
            failures.append({"method": method,
                             "reason": "missing_official_model_reset_protocol"})
            continue
        if artifact_id and result.get("artifact_id") != artifact_id:
            failures.append({"method": method, "reason": "artifact_id_mismatch"})
            continue
        try:
            append_comparison(rows, proposed, DISPLAY_NAMES.get(method, method),
                              result, result["config_source"])
        except (KeyError, ValueError) as exc:
            failures.append({"method": method, "reason": str(exc)})

    rows.append({
        "method": proposed["method"],
        "source": "frozen_proposed_comparison",
        "test_accuracy_mean": proposed["aggregate"]["test_accuracy"]["mean"],
        "test_accuracy_std": proposed["aggregate"]["test_accuracy"]["std"],
        "test_macro_f1_mean": proposed["aggregate"]["test_macro_f1"]["mean"],
        "test_macro_f1_std": proposed["aggregate"]["test_macro_f1"]["std"],
        "accuracy_delta_proposed_minus_method": 0.0,
        "macro_f1_delta_proposed_minus_method": 0.0,
        "accuracy_wins": 0,
        "accuracy_ties": 10,
        "accuracy_losses": 0,
        "accuracy_paired_t_p": 1.0,
    })
    rows.sort(key=lambda row: float(row["test_accuracy_mean"]), reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["accuracy_rank"] = rank
    proposed_rank = next(row["accuracy_rank"] for row in rows
                         if row["method"] == proposed["method"])
    payload = {
        "dataset": DATASET_NAME,
        "dataset_classification": DATASET_CLASS,
        "classification_record": str(CLASSIFICATION),
        "artifact_id": artifact_id,
        "ranking_metric": "mean_test_accuracy",
        "comparison_protocol": {
            "same_features_structure_labels": True,
            "same_frozen_masks": True,
            "train_validation_test_counts_per_split": [1392, 348, 39562],
            "split_count": 10,
            "selection_metric": "validation_accuracy_then_macro_f1",
            "formal_run_test_usage": "once_after_checkpoint_selection_per_split",
            "preflight_test_evaluation": [
                "HGNN: one-epoch split-0 preflight evaluated test",
                "HCHA, HJRL, EHNN: two-epoch split-0 smoke runs evaluated test",
            ],
            "hyperparameter_selection": "CiteSeer validation transfer; no DBLP test-driven tuning",
            "baseline_config_rule": "repository DBLP YAML section if present, else repository default",
            "baseline_model_reset_before_each_split": True,
            "prior_pre_reset_audit": (
                "Earlier DBLP baseline runs evaluated test on 22 methods but were "
                "discarded because they omitted the repository's required "
                "model.reset_parameters() before training. Their outputs remain "
                "in outputs/coauthor_dblp_notext_all_baselines and were not used "
                "to choose the corrected configurations."
            ),
            "tmphn_default_config": {"M": 5, "Mlst": [3]},
            "tmphn_execution": (
                "Original repository neighbor-index preprocessing; exact frozen "
                "one-layer aggregation cached once per artifact and verified by "
                "full feature-and-neighbor SHA-256 before reuse across splits. "
                "Model source, parameters, and checkpoint state are unchanged."
            ),
        },
        "proposed_accuracy_rank": proposed_rank,
        "successful_methods_including_hgnn_and_proposed": len(rows),
        "failed_or_not_run": failures,
        "ranking": rows,
    }
    base.json_dump(output_dir / "comparison_summary.json", payload)
    lines = [
        "# DBLP coauthorship (no raw node text): baseline comparison",
        "",
        "The DBLP split-0 test set was evaluated in preflight runs (HGNN: one epoch; "
        "HCHA, HJRL and EHNN: two epochs). Formal checkpoint and hyperparameter "
        "selection used validation data or frozen CiteSeer settings; preflight test "
        "scores did not select configurations.",
        "",
        "An earlier pre-reset run evaluated DBLP test for 22 methods; those "
        "results were discarded after discovering that the repository resets "
        "model parameters before every training run. They did not choose the "
        "corrected configurations, and the old outputs remain available for audit.",
        "",
        "Baselines use the repository default YAML where no DBLP section exists; "
        "TMPHN uses its default M=5 and Mlst=[3].",
        "TMPHN reuses the exact frozen first-layer aggregation after an input "
        "checksum check; its model parameters and checkpoint state are unchanged.",
        "",
        "| Accuracy rank | Method | Accuracy | Macro-F1 | Proposed - method Acc | W/T/L | paired p |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['accuracy_rank']} | {row['method']} | "
            f"{row['test_accuracy_mean']:.6f} ± {row['test_accuracy_std']:.6f} | "
            f"{row['test_macro_f1_mean']:.6f} ± {row['test_macro_f1_std']:.6f} | "
            f"{row['accuracy_delta_proposed_minus_method']:+.6f} | "
            f"{row['accuracy_wins']}/{row['accuracy_ties']}/{row['accuracy_losses']} | "
            f"{row['accuracy_paired_t_p']:.4g} |"
        )
    if failures:
        lines.extend(["", "## Failed or not run", ""])
        lines.extend(f"- {item['method']}: {item['reason']}" for item in failures)
    markdown = output_dir / "comparison_summary.md"
    markdown.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"summary_json={output_dir / 'comparison_summary.json'}")
    print(f"summary_markdown={markdown}")
    return 0


def build_baseline_report(args: argparse.Namespace) -> int:
    """Rank measured baselines while proposed scores are still unavailable."""

    verify_dataset_classification()
    output_dir = Path(args.output_dir).resolve()
    artifact_path = Path(args.artifact).resolve()
    artifact_id = base.load_artifact(artifact_path).get("artifact_id")
    rows: list[Dict[str, Any]] = []
    failures: list[Dict[str, str]] = []

    def add_result(name: str, path: Path, is_hgnn: bool) -> None:
        if not path.is_file():
            failures.append({"method": name, "reason": "not_run"})
            return
        result = json.loads(path.read_text(encoding="utf-8"))
        if not is_hgnn and result.get("status") != "success":
            failures.append({"method": name,
                             "reason": str(result.get("error", result.get("status")))})
            return
        if result.get("smoke") or result.get("artifact_id") != artifact_id:
            failures.append({"method": name, "reason": "smoke_or_artifact_mismatch"})
            return
        if not is_hgnn and result.get("training_protocol", {}).get(
            "model_reset_before_each_split") is not True:
            failures.append({"method": name,
                             "reason": "missing_official_model_reset_protocol"})
            return
        try:
            split_ids = sorted(int(item["split"]) for item in result["splits"])
            aggregate = result["aggregate"]
            if split_ids != list(range(10)):
                raise ValueError(f"expected splits 0..9, found {split_ids}")
            accuracy = aggregate["test_accuracy"]
            macro_f1 = aggregate["test_macro_f1"]
            rows.append({
                "method": name,
                "test_accuracy_mean": float(accuracy["mean"]),
                "test_accuracy_std": float(accuracy["std"]),
                "test_macro_f1_mean": float(macro_f1["mean"]),
                "test_macro_f1_std": float(macro_f1["std"]),
                "split_count": len(split_ids),
                "source": str(path),
                "config_source": (
                    "CiteSeer_validation_frozen_transfer" if is_hgnn
                    else result["config_source"]
                ),
            })
        except (KeyError, TypeError, ValueError) as exc:
            failures.append({"method": name, "reason": f"invalid_result: {exc}"})

    add_result("HGNN", Path(args.hgnn).resolve(), True)
    for method in METHODS:
        add_result(DISPLAY_NAMES.get(method, method),
                   output_dir / "methods" / f"{method}.json", False)
    rows.sort(key=lambda row: row["test_accuracy_mean"], reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["accuracy_rank"] = rank
    payload = {
        "dataset": DATASET_NAME,
        "dataset_classification": DATASET_CLASS,
        "artifact_id": artifact_id,
        "status": "complete" if len(rows) == 24 else "partial",
        "scope": "baseline_only_no_proposed_result",
        "ranking_metric": "mean_test_accuracy",
        "split_count_required": 10,
        "validation_split": "stratified 20% of each official train, seed 2026+split",
        "preflight_test_evaluation": [
            "HGNN: one-epoch split-0 preflight evaluated test",
            "HCHA, HJRL, EHNN: two-epoch split-0 smoke runs evaluated test",
        ],
        "config_rule": "repository DBLP YAML section if present, else repository default",
        "baseline_model_reset_before_each_split": True,
        "prior_pre_reset_audit": {
            "directory": str(ROOT / "outputs/coauthor_dblp_notext_all_baselines"),
            "test_evaluated_methods": 22,
            "reason_discarded": "omitted official model.reset_parameters() before each split",
            "used_for_corrected_configuration_selection": False,
        },
        "tmphn_default_config": {"M": 5, "Mlst": [3]},
        "tmphn_execution": {
            "preprocessing": "original repository neighbor-index preprocessing",
            "aggregation": "exact frozen one-layer cache reused across splits after SHA-256 input match",
            "model_parameters_unchanged": True,
            "equivalence_test": "CPU and CUDA logits, all-node output, trainable gradients, state_dict, cross-split reuse",
            "native_attempt_log": str(
                ROOT / "outputs/coauthor_dblp_notext_all_baselines/logs/"
                "TMPHN.native_attempt.log"
            ),
        },
        "successful_baselines": len(rows),
        "failed_or_not_run": failures,
        "ranking": rows,
    }
    base.json_dump(output_dir / "baseline_only_summary.json", payload)
    lines = [
        "# DBLP coauthorship: baseline-only comparison",
        "",
        "Dataset class: no raw node text. Proposed-method result is not included.",
        "All rows use artifact ID " + str(artifact_id) + " and ten identical frozen splits.",
        "DBLP split-0 test was evaluated in preflight: HGNN one epoch; HCHA, HJRL,",
        "and EHNN two epochs. These preflight scores did not select configurations.",
        "An earlier pre-reset run evaluated DBLP test for 22 methods. Those",
        "results were discarded after finding that the official trainer resets",
        "model parameters before every run; they did not choose corrected settings.",
        "This summary contains only corrected reset-before-training results.",
        "Baselines use repository default YAML where no DBLP section exists;",
        "TMPHN uses default M=5 and Mlst=[3].",
        "TMPHN reuses its exact frozen first-layer aggregation after an input",
        "checksum check; the model parameters and checkpoint state are unchanged.",
        "",
        "| Rank | Method | Accuracy | Macro-F1 | Config source |",
        "|---:|---|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['accuracy_rank']} | {row['method']} | "
            f"{row['test_accuracy_mean']:.6f} ± {row['test_accuracy_std']:.6f} | "
            f"{row['test_macro_f1_mean']:.6f} ± {row['test_macro_f1_std']:.6f} | "
            f"{row['config_source']} |"
        )
    if failures:
        lines.extend(["", "## Failed or not run", ""])
        lines.extend(f"- {item['method']}: {item['reason']}" for item in failures)
    markdown = output_dir / "baseline_only_summary.md"
    markdown.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"summary_json={output_dir / 'baseline_only_summary.json'}")
    print(f"summary_markdown={markdown}")
    return 0


def list_methods(_: argparse.Namespace) -> int:
    for index, method in enumerate(METHODS, start=1):
        config, source = load_method_config(method)
        print(f"{index:2d}. {DISPLAY_NAMES.get(method, method):20s} "
              f"[{source}] epochs_in_yaml={config.get('epochs', 'n/a')}")
    print(f"total_other_baselines={len(METHODS)}")
    return 0


def add_run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--artifact", default=str(DEFAULT_ARTIFACT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--device", default="cuda:1" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-splits", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--log-every", type=int, default=30)
    parser.add_argument("--smoke", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("list", help="List all 23 non-HGNN baselines").set_defaults(
        func=list_methods)
    run_parser = subparsers.add_parser("run", help="Run one baseline")
    run_parser.add_argument("--method", required=True)
    add_run_arguments(run_parser)
    run_parser.set_defaults(func=run_method)
    all_parser = subparsers.add_parser("run-all", help="Run baselines in isolated subprocesses")
    add_run_arguments(all_parser)
    all_parser.add_argument("--methods", default=None, help="Comma-separated subset")
    all_parser.add_argument("--proposed", default=str(DEFAULT_PROPOSED))
    all_parser.add_argument("--skip-report", action="store_true")
    all_parser.add_argument("--status-stem", default="run_status",
                            help="Separate status filename when parallel method groups share an output directory")
    all_parser.add_argument(
        "--skip-existing-success", action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse a complete result with matching artifact, split count, epochs, and patience",
    )
    all_parser.set_defaults(func=run_all)
    report_parser = subparsers.add_parser("report", help="Write final paired comparison")
    report_parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    report_parser.add_argument("--proposed", default=str(DEFAULT_PROPOSED))
    report_parser.set_defaults(func=build_report)
    baseline_parser = subparsers.add_parser(
        "baseline-report", help="Rank completed baselines without inventing proposed scores")
    baseline_parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    baseline_parser.add_argument("--artifact", default=str(DEFAULT_ARTIFACT))
    baseline_parser.add_argument("--hgnn", default=str(DEFAULT_HGNN))
    baseline_parser.set_defaults(func=build_baseline_report)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
