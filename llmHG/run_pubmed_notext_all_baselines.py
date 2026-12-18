r"""Compare 23 DHG-Bench methods on official PubMed without raw node text.

The input is the frozen artifact from pubmed_notext_llm_sr_hgnn.py.  It has
the official 60/500/1000 train/validation/test masks, repeated unchanged for
ten random model initializations (seeds 2026..2035).  Baselines see only its
500-dimensional numeric node features and original hypergraph.  Every fresh
model is reset before training, checkpoints are selected by validation
Accuracy then Macro-F1, and the test mask is evaluated only afterward.

Examples:
  python llmHG/run_pubmed_notext_all_baselines.py list
  python llmHG/run_pubmed_notext_all_baselines.py run --method HCHA --smoke
  python llmHG/run_pubmed_notext_all_baselines.py run-all --skip-report
  python llmHG/run_pubmed_notext_all_baselines.py report
"""

from __future__ import annotations

import argparse
import json
import math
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


DATASET_NAME = "pubmed_official_no_raw_text"
DATASET_CLASS = "no_raw_text"
DEFAULT_ARTIFACT = ROOT / "outputs/pubmed_notext_llm_sr_hgnn/pubmed_notext_artifact.pt"
DEFAULT_PROPOSED = ROOT / "outputs/pubmed_notext_llm_sr_hgnn/pubmed_notext_comparison.json"
DEFAULT_OUTPUT_DIR = ROOT / "outputs/pubmed_notext_all_baselines"
METHODS = base.METHODS
DISPLAY_NAMES = base.DISPLAY_NAMES
BASE_MAKE_ARGS = base.make_args
BASE_LOAD_ARTIFACT = base.load_artifact
BASE_PREPARE_MODEL = base.prepare_model
BASE_PREPROCESS_DATA = base.preprocess_data
_STATIC_TMPHN_CACHE = None


def validate_artifact(path: Path) -> Dict[str, Any]:
    """Reject text artifacts and any divergence from the official masks."""

    artifact = BASE_LOAD_ARTIFACT(path)
    if artifact.get("dataset") != DATASET_NAME:
        raise ValueError(f"Expected {DATASET_NAME}, got {artifact.get('dataset')!r}")
    if artifact.get("dataset_text_category") != DATASET_CLASS:
        raise ValueError("The artifact must be explicitly classified as no raw text.")
    contract = artifact.get("input_contract") or {}
    if any(contract.get(key) is not False for key in (
        "uses_title", "uses_abstract", "uses_raw_text",
        "uses_precomputed_text_embedding",
    )):
        raise ValueError("The artifact contract must exclude titles, abstracts, raw text and text embeddings.")
    if contract.get("uses_standard_numeric_node_features") is not True:
        raise ValueError("Expected the official numeric PubMed node features.")
    if not artifact.get("artifact_id"):
        raise ValueError("The artifact needs a stable artifact_id for paired comparison.")
    features = artifact["features"]
    if not torch.is_tensor(features) or features.ndim != 2 or features.shape[1] != 500:
        raise ValueError("Expected the official [19717, 500] PubMed numeric feature matrix.")
    n = int(features.shape[0])
    if n != 19717:
        raise ValueError(f"Expected 19717 PubMed nodes, got {n}.")
    if not torch.isfinite(features).all():
        raise ValueError("Numeric features contain non-finite values.")
    masks = []
    for key, expected_count in (("train_masks", 60), ("val_masks", 500),
                                ("test_masks", 1000)):
        mask = artifact[key]
        if not torch.is_tensor(mask) or tuple(mask.shape) != (10, n):
            raise ValueError(f"{key} must be a [10, {n}] tensor.")
        mask = mask.bool()
        if not torch.equal(mask, mask[0].expand_as(mask)):
            raise ValueError(f"{key} changes across the ten official-mask repetitions.")
        if int(mask[0].sum()) != expected_count:
            raise ValueError(f"{key} must select exactly {expected_count} nodes.")
        masks.append(mask[0])
    if bool((masks[0] & masks[1]).any() or (masks[0] & masks[2]).any()
            or (masks[1] & masks[2]).any()):
        raise ValueError("Official train, validation and test masks must be disjoint.")
    if int(artifact["num_classes"]) != 3:
        raise ValueError("Official PubMed must have three node classes.")
    return artifact


def load_method_config(method: str) -> Tuple[Dict[str, Any], str]:
    """Use the repository's PubMed YAML section, or its default section."""

    path = base.DHGBENCH / "lib_yamls/node_yamls" / f"config_{method.lower()}.yaml"
    if not path.is_file():
        if method in {"CEGCN", "CEGAT"}:
            return dict(base.CEG_FALLBACK), "explicit_fallback_no_repository_yaml"
        raise FileNotFoundError(f"Missing repository YAML for {method}: {path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("default"), dict):
        raise ValueError(f"Malformed baseline YAML: {path}")
    if "pubmed" in payload:
        if not isinstance(payload["pubmed"], dict):
            raise ValueError(f"Malformed pubmed YAML section: {path}")
        return dict(payload["pubmed"]), "repository_pubmed_yaml"
    return dict(payload["default"]), "repository_default_yaml_no_pubmed_section"


def make_args(method: str, config: Mapping[str, Any], device: torch.device,
              epochs: int) -> SimpleNamespace:
    args = BASE_MAKE_ARGS(method, config, device, epochs)
    args.dname = "pubmed"
    return args


def prepare_model_reset(data: Any, args: SimpleNamespace,
                        device: torch.device) -> torch.nn.Module:
    """Match DHG-Bench's fresh reset-before-optimizer training protocol."""

    global _STATIC_TMPHN_CACHE
    model = BASE_PREPARE_MODEL(data, args, device)
    model.reset_parameters()
    if args.method == "TMPHN":
        if _STATIC_TMPHN_CACHE is None:
            _STATIC_TMPHN_CACHE = enable_static_aggregation_cache(model, int(data.x.shape[0]))
        else:
            install_static_aggregation_cache(model, _STATIC_TMPHN_CACHE)
    elif args.method == "DPHGNN":
        # The repository discards attention weights. Do not materialize their
        # quadratic tensor; PyTorch returns the same attention output/gradient.
        for layer in (model.taa_layer.taa_spatial_layer,
                      model.taa_layer.taa_spectral_layer):
            attention = layer.MHA
            original_forward = attention.forward

            def forward_without_weights(self: torch.nn.MultiheadAttention,
                                        query: torch.Tensor, key: torch.Tensor,
                                        value: torch.Tensor, *,
                                        _original=original_forward, **kwargs: Any):
                if kwargs.get("need_weights") is True:
                    raise ValueError("DPHGNN does not consume attention weights.")
                kwargs["need_weights"] = False
                return _original(query, key, value, **kwargs)

            attention.forward = MethodType(forward_without_weights, attention)
    return model


def configure_base(artifact_id: str) -> None:
    def preprocess_for_artifact(data: Any, args: SimpleNamespace,
                                output_dir: Path):
        # EHNN's repository cache is named only "pubmed.pt". Namespace it by
        # artifact ID so a later artifact cannot silently reuse stale tensors.
        cache_root = output_dir / "artifact_preprocess" / artifact_id
        return BASE_PREPROCESS_DATA(data, args, cache_root)

    base.load_artifact = validate_artifact
    base.load_method_config = load_method_config
    base.make_args = make_args
    base.prepare_model = prepare_model_reset
    base.preprocess_data = preprocess_for_artifact
    base.train_one_split = citeseer.train_one_split_accuracy


def run_method(args: argparse.Namespace) -> int:
    method = base.validate_method(args.method)
    artifact_path = Path(args.artifact).resolve()
    artifact = validate_artifact(artifact_path)
    print(f"dataset={DATASET_NAME} class={DATASET_CLASS} "
          f"artifact_id={artifact['artifact_id']}", flush=True)
    configure_base(str(artifact["artifact_id"]))
    result_code = int(base.run_method(args))
    output_path = Path(args.output_dir).resolve() / "methods" / f"{method}.json"
    if output_path.is_file():
        result = json.loads(output_path.read_text(encoding="utf-8"))
        result["dataset"] = DATASET_NAME
        result["dataset_text_category"] = DATASET_CLASS
        result["artifact_id"] = artifact["artifact_id"]
        result["node_count"] = int(artifact["features"].shape[0])
        result["hyperedge_count"] = int(artifact["num_hyperedges"])
        protocol = result.get("training_protocol")
        if isinstance(protocol, dict):
            protocol["selection_metric"] = "validation_accuracy_then_macro_f1"
            protocol["model_reset_before_each_split"] = True
            protocol["official_masks"] = "same_60_500_1000_masks_repeated_10_seeds"
            protocol["test_usage"] = "once_after_checkpoint_selection_per_seed"
            if method == "TMPHN":
                protocol["equivalent_static_cache"] = (
                    "frozen_first_layer_aggregation_reused_after_full_input_sha256_match"
                )
            if method == "DPHGNN":
                protocol["equivalent_attention_output_only"] = (
                    "MultiheadAttention_need_weights_false_weights_discarded"
                )
        base.json_dump(output_path, result)
    return result_code


def valid_complete_result(path: Path, method: str, artifact_path: Path,
                          artifact_id: str, args: argparse.Namespace) -> bool:
    if not path.is_file():
        return False
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
        config, source = load_method_config(method)
        protocol = result["training_protocol"]
        return bool(
            result.get("status") == "success"
            and result.get("method") == method
            and not result.get("smoke")
            and result.get("dataset") == DATASET_NAME
            and result.get("dataset_text_category") == DATASET_CLASS
            and result.get("artifact_id") == artifact_id
            and Path(result["artifact"]).resolve() == artifact_path
            and result.get("repository_config") == config
            and result.get("config_source") == source
            and sorted(int(row["split"]) for row in result["splits"]) == list(range(10))
            and protocol.get("model_reset_before_each_split") is True
            and protocol.get("selection_metric") == "validation_accuracy_then_macro_f1"
            and int(protocol.get("max_epochs", -1)) == min(
                int(args.epochs), int(config.get("epochs", args.epochs)))
            and int(protocol.get("common_epoch_cap", -1)) == int(args.epochs)
            and int(protocol.get("patience", -1)) == int(args.patience)
            and "aggregate" in result
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False


def run_all(args: argparse.Namespace) -> int:
    artifact_path = Path(args.artifact).resolve()
    artifact_id = str(validate_artifact(artifact_path)["artifact_id"])
    selected = METHODS if not args.methods else tuple(
        base.validate_method(part.strip()) for part in args.methods.split(",") if part.strip()
    )
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("--methods must contain distinct registered methods.")
    if not args.smoke and int(args.num_splits) != 10:
        raise ValueError("Formal PubMed comparison requires all ten random seeds.")
    if not args.status_stem or Path(args.status_stem).name != args.status_stem:
        raise ValueError("--status-stem must be one plain filename stem.")
    output_dir = Path(args.output_dir).resolve()
    status_path = output_dir / f"{args.status_stem}{'_smoke' if args.smoke else ''}.json"
    statuses = []
    for index, method in enumerate(selected, start=1):
        print(f"\n===== [{index}/{len(selected)}] {method} =====", flush=True)
        result_path = output_dir / "methods" / f"{method}.json"
        if args.skip_existing_success and not args.smoke and valid_complete_result(
                result_path, method, artifact_path, artifact_id, args):
            statuses.append({"method": method, "returncode": 0, "seconds": 0.0,
                             "reused_existing_success": True})
            base.json_dump(status_path, {"dataset": DATASET_NAME, "runs": statuses})
            print(f"reused_valid_result={result_path}", flush=True)
            continue
        command = [
            sys.executable, str(Path(__file__).resolve()), "run", "--method", method,
            "--artifact", str(artifact_path), "--output-dir", str(output_dir),
            "--device", args.device, "--num-splits", str(args.num_splits),
            "--epochs", str(args.epochs), "--patience", str(args.patience),
            "--log-every", str(args.log_every),
        ]
        if args.smoke:
            command.append("--smoke")
        log_path = output_dir / "logs" / f"{method}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        with log_path.open("w", encoding="utf-8") as handle:
            completed = subprocess.run(command, cwd=str(ROOT), check=False,
                                       stdout=handle, stderr=subprocess.STDOUT)
        statuses.append({"method": method, "returncode": completed.returncode,
                         "seconds": time.perf_counter() - started, "log": str(log_path)})
        base.json_dump(status_path, {"dataset": DATASET_NAME, "runs": statuses})
        print(f"{method}: exit={completed.returncode} log={log_path}", flush=True)
    failures = sum(row["returncode"] != 0 for row in statuses)
    if not args.smoke and not args.skip_report:
        if Path(args.proposed).resolve().is_file():
            build_report(argparse.Namespace(artifact=str(artifact_path),
                                            output_dir=str(output_dir), proposed=args.proposed))
        else:
            print(f"report_pending_proposed={Path(args.proposed).resolve()}", flush=True)
    print(f"completed={len(statuses)} failures={failures}")
    return 0 if failures == 0 else 2


def validate_result(result: Mapping[str, Any], name: str) -> None:
    split_rows = result.get("splits")
    if not isinstance(split_rows, list) or sorted(
            int(row["split"]) for row in split_rows) != list(range(10)):
        raise ValueError(f"{name}: expected exactly ten split rows 0..9.")
    for key in ("test_accuracy", "test_macro_f1"):
        values = [float(row[key]) for row in split_rows]
        if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in values):
            raise ValueError(f"{name}: invalid {key} values.")
        expected = sum(values) / len(values)
        reported = float(result["aggregate"][key]["mean"])
        if not math.isclose(expected, reported, rel_tol=0, abs_tol=1e-6):
            raise ValueError(f"{name}: {key} aggregate disagrees with split rows.")


def append_comparison(rows: list[Dict[str, Any]], proposed: Mapping[str, Any],
                      name: str, result: Mapping[str, Any], source: str) -> None:
    accuracy = base.paired_comparison(proposed["splits"], result["splits"], "test_accuracy")
    macro_f1 = base.paired_comparison(proposed["splits"], result["splits"], "test_macro_f1")
    if accuracy["shared_splits"] != list(range(10)) or macro_f1["shared_splits"] != list(range(10)):
        raise ValueError(f"{name}: expected ten matching official-mask repetitions.")
    rows.append({
        "method": name, "source": source,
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
    artifact_path = Path(args.artifact).resolve()
    artifact = validate_artifact(artifact_path)
    artifact_id = str(artifact["artifact_id"])
    frozen_path = Path(args.proposed).resolve()
    if not frozen_path.is_file():
        raise FileNotFoundError(f"Proposed-method comparison is not ready: {frozen_path}")
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    if frozen.get("artifact_id") != artifact_id:
        raise ValueError("Proposed comparison and baseline artifact IDs differ.")
    proposed = frozen["proposed"]
    hgnn = frozen["baseline"]
    for name, result in (("HGNN", hgnn), ("proposed", proposed)):
        if result.get("artifact_id", artifact_id) != artifact_id:
            raise ValueError(f"{name}: nested artifact ID differs from the frozen artifact.")
        validate_result(result, name)

    rows: list[Dict[str, Any]] = []
    failures: list[Dict[str, str]] = []
    append_comparison(rows, proposed, "HGNN", hgnn, "frozen_same_artifact_and_masks")
    output_dir = Path(args.output_dir).resolve()
    for method in METHODS:
        path = output_dir / "methods" / f"{method}.json"
        if not path.is_file():
            failures.append({"method": method, "reason": "not_run"})
            continue
        try:
            result = json.loads(path.read_text(encoding="utf-8"))
            if result.get("status") != "success" or result.get("smoke"):
                raise ValueError(str(result.get("error", result.get("status"))))
            if result.get("artifact_id") != artifact_id:
                raise ValueError("artifact_id_mismatch")
            if Path(result["artifact"]).resolve() != artifact_path:
                raise ValueError("artifact_path_mismatch")
            if result.get("dataset") != DATASET_NAME:
                raise ValueError("dataset_mismatch")
            if result.get("training_protocol", {}).get(
                    "model_reset_before_each_split") is not True:
                raise ValueError("missing_official_model_reset_protocol")
            if result.get("training_protocol", {}).get(
                    "selection_metric") != "validation_accuracy_then_macro_f1":
                raise ValueError("checkpoint_selection_mismatch")
            validate_result(result, method)
            append_comparison(rows, proposed, DISPLAY_NAMES.get(method, method),
                              result, result["config_source"])
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            failures.append({"method": method, "reason": str(exc)})

    proposed_name = str(proposed["method"])
    if proposed_name in {row["method"] for row in rows}:
        raise ValueError("Proposed-method name collides with a baseline name.")
    rows.append({
        "method": proposed_name, "source": "frozen_proposed_comparison",
        "test_accuracy_mean": proposed["aggregate"]["test_accuracy"]["mean"],
        "test_accuracy_std": proposed["aggregate"]["test_accuracy"]["std"],
        "test_macro_f1_mean": proposed["aggregate"]["test_macro_f1"]["mean"],
        "test_macro_f1_std": proposed["aggregate"]["test_macro_f1"]["std"],
        "accuracy_delta_proposed_minus_method": 0.0,
        "macro_f1_delta_proposed_minus_method": 0.0,
        "accuracy_wins": 0, "accuracy_ties": 10, "accuracy_losses": 0,
        "accuracy_paired_t_p": 1.0,
    })
    rows.sort(key=lambda row: float(row["test_accuracy_mean"]), reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["accuracy_rank"] = rank
    proposed_rank = next(row["accuracy_rank"] for row in rows if row["method"] == proposed_name)
    payload = {
        "dataset": DATASET_NAME,
        "dataset_text_category": DATASET_CLASS,
        "artifact_id": artifact_id,
        "artifact": str(artifact_path),
        "ranking_metric": "mean_test_accuracy",
        "comparison_protocol": {
            "same_numeric_features_original_hypergraph_labels_and_masks": True,
            "official_train_validation_test_counts": [60, 500, 1000],
            "identical_official_masks_for_ten_initialization_seeds": True,
            "seeds": list(range(2026, 2036)),
            "baseline_config_rule": "repository PubMed YAML if present, otherwise default",
            "baseline_model_reset_before_each_seed": True,
            "selection_metric": "validation_accuracy_then_macro_f1",
            "test_usage": "once_after_checkpoint_selection_per_seed",
        },
        "proposed_accuracy_rank": proposed_rank,
        "successful_methods_including_hgnn_and_proposed": len(rows),
        "failed_or_not_run": failures,
        "ranking": rows,
    }
    base.json_dump(output_dir / "comparison_summary.json", payload)
    lines = [
        "# Official PubMed without raw node text: baseline comparison", "",
        f"Artifact: `{artifact_id}`. The same official 60/500/1000 masks are reused",
        "for ten model seeds; node inputs are the 500-D numeric PubMed features,",
        "not titles, abstracts, raw text or precomputed text embeddings.", "",
        "| Rank | Method | Accuracy | Macro-F1 | Proposed - method Acc | W/T/L | paired p |",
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
    markdown_path = output_dir / "comparison_summary.md"
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"summary_json={output_dir / 'comparison_summary.json'}")
    print(f"summary_markdown={markdown_path}")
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
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-splits", type=int, default=10)
    # Match the frozen transferred HGNN budget (the public YAML may cap a
    # particular baseline at fewer epochs, as in the other baseline runners).
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--log-every", type=int, default=30)
    parser.add_argument("--smoke", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("list", help="List the 23 non-HGNN methods").set_defaults(
        func=list_methods)
    run_parser = subparsers.add_parser("run", help="Train one baseline")
    run_parser.add_argument("--method", required=True)
    add_run_arguments(run_parser)
    run_parser.set_defaults(func=run_method)
    all_parser = subparsers.add_parser("run-all", help="Train baselines in isolated subprocesses")
    add_run_arguments(all_parser)
    all_parser.add_argument("--methods", default=None, help="Comma-separated subset")
    all_parser.add_argument("--proposed", default=str(DEFAULT_PROPOSED))
    all_parser.add_argument("--skip-report", action="store_true")
    all_parser.add_argument("--status-stem", default="run_status")
    all_parser.add_argument("--skip-existing-success", action=argparse.BooleanOptionalAction,
                            default=True)
    all_parser.set_defaults(func=run_all)
    report_parser = subparsers.add_parser("report", help="Write the paired comparison")
    report_parser.add_argument("--artifact", default=str(DEFAULT_ARTIFACT))
    report_parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    report_parser.add_argument("--proposed", default=str(DEFAULT_PROPOSED))
    report_parser.set_defaults(func=build_report)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
