"""Leakage-free 96-hour CiteSeer tuner for numeric-LLM structure HGNN.

This module is a strict CiteSeer wrapper around
``tune_pubmed_text_accuracy.py``.  It deliberately keeps the repository HGNN
implementation unchanged.  Hyperparameters are ranked using the official
500-node validation mask only.  The test mask is evaluated only after the
validation champion has been frozen.

Important durability guarantees:

* the immutable run manifest and original wall-clock deadline are written
  before the first parameter trial;
* a crash and ``--resume`` cannot silently restart the 96-hour clock;
* the HGNN validation target is generated without test metrics and is reused
  only after strict provenance checks;
* final-test runs are committed atomically one split at a time, so a resumed
  finalization never recomputes a split that is already on disk.

The LLM has already been queried by the CiteSeer experiment.  This script does
not call an API and therefore consumes no additional tokens.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmHG import citeseer_notext_llm_sr_hgnn as citeseer  # noqa: E402
from llmHG import cora_text_llm_sr_hgnn as experiment  # noqa: E402
from llmHG import tune_cora_text_accuracy as accuracy_protocol  # noqa: E402
from llmHG import tune_pubmed_text_accuracy as tuner  # noqa: E402


DEFAULT_ARTIFACT = citeseer.DEFAULT_ARTIFACT
DEFAULT_LLM_RESULTS = citeseer.DEFAULT_LLM_RESULTS
DEFAULT_BASELINE_RESULT = citeseer.DEFAULT_COMPARISON
DEFAULT_VALIDATION_TARGET = (
    citeseer.DEFAULT_OUTPUT_DIR / "citeseer_hgnn_validation_target.json"
)
DEFAULT_OUTPUT_DIR = (
    citeseer.DEFAULT_OUTPUT_DIR / "tuning_validation_plus_2pp_96h"
)
EXPECTED_DATASET = "citeseer_official_no_raw_text"
SEARCH_SPACE_VERSION = "citeseer_notext_accuracy_v1"

# Seed, split count, and ridge-CV folds are intentionally fixed.  Selecting a
# favourable random seed would be evaluation leakage, and ridge-CV folds only
# affect the diagnostic CV report (the final ridge fit uses all 400 labels).
TUNABLE_PARAMETERS = (
    "hidden_channels",
    "dropout",
    "lr",
    "weight_decay",
    "epochs",
    "patience",
    "normalization",
    "ridge_alpha",
    "addition_threshold",
    "addition_strength",
    "addition_topk",
    "addition_probability_power",
    "original_threshold",
    "original_strength",
)

# This is the already-evaluated CiteSeer configuration.  It is the first trial
# and all keys are explicit, preventing inheritance of PubMed/Cora defaults.
SEARCH_CENTRE: Dict[str, Any] = dict(citeseer.FROZEN_TRANSFER_CONFIG)

_BASE_NORMALIZED_CONFIG = tuner.normalized_config
_BASE_RENDER_SUMMARY = tuner.render_summary


def atomic_json_dump(path: Path, payload: Any) -> None:
    """Write JSON with an atomic same-directory replacement on Windows."""

    tuner.atomic_json_dump(path, payload)


def atomic_torch_dump(path: Path, payload: Any) -> None:
    """Atomically persist a checkpoint plus its metrics as one commit unit."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    for attempt in range(20):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(min(0.05 * (attempt + 1), 0.5))


def normalized_config(
    config: Mapping[str, Any], num_splits: int, seed: int
) -> Dict[str, Any]:
    """Normalize CiteSeer configs and remove known semantic duplicates."""

    result = _BASE_NORMALIZED_CONFIG(
        {**SEARCH_CENTRE, **dict(config)}, num_splits, seed
    )
    # The prepared artifact retrieves at most three candidate hyperedges per
    # node.  top-k > 3 is exactly equivalent and would waste search time.
    if not 1 <= int(result["addition_topk"]) <= 3:
        raise ValueError("addition_topk must be in [1, 3] for this artifact.")
    if float(result["addition_strength"]) <= 0.0:
        raise ValueError(
            "addition_strength must remain positive; pure-HGNN trials are not "
            "eligible as the proposed method."
        )
    # original_threshold has no effect when pruning strength is zero.  This
    # canonicalization lets config-key de-duplication remove those duplicates.
    if float(result["original_strength"]) == 0.0:
        result["original_threshold"] = 0.0
    return result


def with_overrides(
    centre: Mapping[str, Any], num_splits: int, seed: int, **overrides: Any
) -> Dict[str, Any]:
    return normalized_config({**dict(centre), **overrides}, num_splits, seed)


def search_configs(num_splits: int, seed: int) -> Iterator[Dict[str, Any]]:
    """Deterministic high-value stream followed by seeded infinite sampling.

    The order is fixed before validation is observed.  Candidate retrieval has
    top-k=3, hence only 1/2/3 are searched.  Prior analysis also showed that
    ridge alphas 1--30 behave nearly identically, so 1/3/10 cover that axis
    without spending most of the 96-hour budget on duplicates.
    """

    centre = normalized_config({}, num_splits, seed)

    # 1. Reproduce the current method first.
    yield centre

    # 2. Try common HGNN optimiser configurations while retaining the current
    # non-zero LLM structure intervention.  These are training combinations,
    # not pure-HGNN structures.
    standard_training = (
        (64, 0.4, 0.005, 1e-4, 150, 30, "symmetric"),
        (64, 0.5, 0.010, 5e-4, 200, 50, "symmetric"),
        (128, 0.5, 0.010, 5e-4, 200, 50, "symmetric"),
        (256, 0.5, 0.010, 1e-4, 300, 60, "symmetric"),
        (384, 0.6, 0.010, 1e-5, 300, 60, "symmetric"),
        (384, 0.7, 0.015, 1e-5, 300, 60, "benchmark"),
    )
    for hidden, dropout, lr, decay, epochs, patience, normalization in standard_training:
        yield with_overrides(
            centre,
            num_splits,
            seed,
            hidden_channels=hidden,
            dropout=dropout,
            lr=lr,
            weight_decay=decay,
            epochs=epochs,
            patience=patience,
            normalization=normalization,
        )

    # 3. One-coordinate structure refinements.
    for value in (1.0, 10.0):
        yield with_overrides(centre, num_splits, seed, ridge_alpha=value)
    for value in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80):
        yield with_overrides(
            centre, num_splits, seed, addition_threshold=value
        )
    for value in (0.05, 0.20, 0.40, 0.80, 1.00):
        yield with_overrides(centre, num_splits, seed, addition_strength=value)
    for value in (1, 3):
        yield with_overrides(centre, num_splits, seed, addition_topk=value)
    for value in (0.0, 1.0, 3.0):
        yield with_overrides(
            centre, num_splits, seed, addition_probability_power=value
        )
    for threshold, strength in itertools.product(
        (0.20, 0.30, 0.40, 0.50), (0.10, 0.25, 0.50)
    ):
        yield with_overrides(
            centre,
            num_splits,
            seed,
            original_threshold=threshold,
            original_strength=strength,
        )

    # 4. One-coordinate optimiser refinements.  Epoch/patience are placed
    # after the faster, empirically more influential axes because the current
    # CiteSeer checkpoints usually peak within the first ten epochs.
    for value in (32, 64, 96, 128, 192, 256, 512):
        yield with_overrides(centre, num_splits, seed, hidden_channels=value)
    for value in (0.20, 0.30, 0.40, 0.50, 0.60, 0.80):
        yield with_overrides(centre, num_splits, seed, dropout=value)
    for value in (0.002, 0.005, 0.008, 0.010, 0.020, 0.030):
        yield with_overrides(centre, num_splits, seed, lr=value)
    for value in (0.0, 1e-4, 5e-4, 1e-3, 5e-3):
        yield with_overrides(centre, num_splits, seed, weight_decay=value)
    for value in (100, 150, 200, 400, 500):
        yield with_overrides(centre, num_splits, seed, epochs=value)
    for value in (15, 30, 45, 80, 100):
        yield with_overrides(centre, num_splits, seed, patience=value)
    yield with_overrides(centre, num_splits, seed, normalization="benchmark")

    # 5. Compact joint optimiser grid on the current non-zero structure.
    for hidden, dropout, lr, decay in itertools.product(
        (64, 128, 256, 384),
        (0.40, 0.50, 0.60, 0.70),
        (0.005, 0.010, 0.015, 0.020),
        (0.0, 1e-5, 1e-4, 5e-4),
    ):
        yield with_overrides(
            centre,
            num_splits,
            seed,
            hidden_channels=hidden,
            dropout=dropout,
            lr=lr,
            weight_decay=decay,
        )

    # 6. Joint structure grid around the useful addition-count range.  Even
    # threshold=.80 retained 101 additions in the audited artifact.
    for threshold, strength, topk, power in itertools.product(
        (0.40, 0.50, 0.60, 0.65, 0.70, 0.75, 0.80),
        (0.05, 0.10, 0.20, 0.40, 0.80, 1.00),
        (1, 2, 3),
        (0.0, 1.0, 2.0, 3.0),
    ):
        yield with_overrides(
            centre,
            num_splits,
            seed,
            addition_threshold=threshold,
            addition_strength=strength,
            addition_topk=topk,
            addition_probability_power=power,
        )

    # 7. Couple promising optimiser basins to structure choices instead of
    # assuming that their effects are separable.
    joint_training = (
        (64, 0.4, 0.005, 1e-4),
        (128, 0.5, 0.010, 5e-4),
        (256, 0.5, 0.010, 1e-4),
        (384, 0.6, 0.010, 1e-5),
        (384, 0.7, 0.015, 1e-5),
    )
    for training, threshold, strength, power in itertools.product(
        joint_training,
        (0.50, 0.60, 0.65, 0.70, 0.75),
        (0.05, 0.10, 0.20, 0.40),
        (0.0, 1.0, 2.0, 3.0),
    ):
        hidden, dropout, lr, decay = training
        yield with_overrides(
            centre,
            num_splits,
            seed,
            hidden_channels=hidden,
            dropout=dropout,
            lr=lr,
            weight_decay=decay,
            addition_threshold=threshold,
            addition_strength=strength,
            addition_probability_power=power,
        )

    # 8. Seeded infinite fallback.  Resume deterministically replays this
    # stream and the base tuner skips already committed config keys.
    generator = random.Random(seed + 3_327_096)
    while True:
        epochs = generator.choice((100, 150, 200, 300, 400, 500))
        patience = generator.choice((15, 30, 45, 60, 80, 100))
        original_strength = generator.choice(
            (0.0, 0.0, 0.0, 0.10, 0.25, 0.50)
        )
        original_threshold = (
            0.0
            if original_strength == 0.0
            else generator.choice((0.20, 0.30, 0.40, 0.50))
        )
        yield normalized_config(
            {
                "hidden_channels": generator.choice(
                    (32, 64, 96, 128, 192, 256, 384, 512)
                ),
                "dropout": generator.choice(
                    (0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80)
                ),
                "lr": generator.choice(
                    (0.002, 0.005, 0.008, 0.010, 0.015, 0.020, 0.030)
                ),
                "weight_decay": generator.choice(
                    (0.0, 1e-5, 1e-4, 5e-4, 1e-3, 5e-3)
                ),
                "epochs": epochs,
                "patience": patience,
                "normalization": generator.choice(
                    ("symmetric", "symmetric", "symmetric", "benchmark")
                ),
                "ridge_alpha": generator.choice((1.0, 3.0, 10.0)),
                "addition_threshold": generator.choice(
                    (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80)
                ),
                "addition_strength": generator.choice(
                    (0.05, 0.10, 0.20, 0.40, 0.80, 1.00)
                ),
                "addition_topk": generator.choice((1, 2, 2, 3)),
                "addition_probability_power": generator.choice(
                    (0.0, 1.0, 2.0, 3.0)
                ),
                "original_threshold": original_threshold,
                "original_strength": original_strength,
            },
            num_splits,
            seed,
        )


def _contains_test_metric(value: Any) -> bool:
    """Return whether a validation-target payload contains a test metric."""

    if isinstance(value, Mapping):
        for key, child in value.items():
            lowered = str(key).lower()
            if lowered.startswith("test_") and lowered != "test_fields_present":
                return True
            if _contains_test_metric(child):
                return True
    elif isinstance(value, (list, tuple)):
        return any(_contains_test_metric(child) for child in value)
    return False


def _baseline_config(num_splits: int, seed: int) -> Dict[str, Any]:
    return normalized_config(SEARCH_CENTRE, num_splits, seed)


def _validate_validation_target_payload(
    payload: Mapping[str, Any],
    artifact: Mapping[str, Any],
    config: Mapping[str, Any],
    num_splits: int,
) -> None:
    if payload.get("dataset") != EXPECTED_DATASET:
        raise ValueError(
            f"Expected {EXPECTED_DATASET} validation target, got "
            f"{payload.get('dataset')!r}."
        )
    if payload.get("artifact_id") != artifact.get("artifact_id"):
        raise ValueError("Validation target artifact_id does not match the artifact.")
    if payload.get("test_fields_present") is not False or _contains_test_metric(payload):
        raise ValueError("Validation target must contain no test metric fields.")
    if payload.get("checkpoint_selection") != "validation_accuracy_then_macro_f1":
        raise ValueError("Unexpected validation checkpoint-selection protocol.")
    if payload.get("training_config") != dict(config):
        raise ValueError("Validation target was generated with a different HGNN config.")
    rows = payload.get("baseline", {}).get("splits", [])
    if len(rows) != num_splits:
        raise ValueError(
            f"Validation target has {len(rows)} splits; expected {num_splits}."
        )
    expected_splits = list(range(num_splits))
    if [int(row.get("split", -1)) for row in rows] != expected_splits:
        raise ValueError("Validation target split identities are incomplete or reordered.")
    for row in rows:
        if "val_accuracy" not in row or "val_macro_f1" not in row:
            raise ValueError("Validation target is missing required validation metrics.")


def build_or_validate_hgnn_validation_target(
    artifact_path: Path,
    output_path: Path,
    num_splits: int,
    seed: int,
    device_name: str,
) -> Dict[str, Any]:
    """Create the no-test HGNN target once; strictly validate it thereafter."""

    artifact = experiment.load_training_artifact(str(artifact_path))
    if artifact.get("dataset") != EXPECTED_DATASET:
        raise ValueError(
            f"Expected {EXPECTED_DATASET} artifact, got {artifact.get('dataset')!r}."
        )
    experiment.selected_split_count(artifact, num_splits)
    config = _baseline_config(num_splits, seed)

    if output_path.is_file():
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        _validate_validation_target_payload(
            payload, artifact, config, num_splits
        )
        return dict(payload)

    # candidate_original is one exactly on original memberships and zero on
    # retrieved additions, i.e. the untouched original HGNN structure.
    weights = artifact["candidate_original"].float().clone()
    device = experiment.resolve_device(device_name)
    validation = accuracy_protocol.evaluate_validation(
        artifact, weights, config, device
    )
    rows = validation["splits"]
    if _contains_test_metric(rows):
        raise RuntimeError("Validation evaluator unexpectedly returned a test metric.")
    payload = {
        "dataset": EXPECTED_DATASET,
        "artifact_id": artifact["artifact_id"],
        "purpose": "validation-only early-stop target for CiteSeer search",
        "test_fields_present": False,
        "checkpoint_selection": "validation_accuracy_then_macro_f1",
        "evaluate_test": False,
        "structure": "artifact_candidate_original_only",
        "training_config": config,
        "baseline": {
            "method": "HGNN_original_structure",
            "splits": rows,
            "aggregate": {
                "validation_accuracy": tuner.aggregate(rows, "val_accuracy"),
                "validation_macro_f1": tuner.aggregate(rows, "val_macro_f1"),
            },
        },
        "created_at_unix": time.time(),
    }
    _validate_validation_target_payload(payload, artifact, config, num_splits)
    atomic_json_dump(output_path, payload)
    return payload


def load_validation_target(
    path: Path, num_splits: int, improvement: float
) -> Dict[str, Any]:
    """Read only validation metrics from the already-verified target file."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("dataset") != EXPECTED_DATASET:
        raise ValueError(f"Unexpected target dataset: {payload.get('dataset')!r}.")
    if payload.get("test_fields_present") is not False or _contains_test_metric(payload):
        raise ValueError("Validation target contains or may contain test metrics.")
    baseline = payload.get("baseline", {})
    rows = baseline.get("splits", [])
    if len(rows) < num_splits:
        raise ValueError(
            f"Validation target has {len(rows)} splits; {num_splits} requested."
        )
    validation_rows = [
        {
            "split": int(row["split"]),
            "val_accuracy": float(row["val_accuracy"]),
            "val_macro_f1": float(row["val_macro_f1"]),
        }
        for row in rows[:num_splits]
    ]
    baseline_accuracy = tuner.aggregate(validation_rows, "val_accuracy")
    return {
        "metric": "mean_validation_accuracy",
        "comparison": "absolute_percentage_points",
        "baseline_method": str(baseline.get("method", "HGNN_original_structure")),
        "baseline_mean_accuracy": baseline_accuracy["mean"],
        "baseline_std_accuracy": baseline_accuracy["std"],
        "requested_improvement": float(improvement),
        "target_mean_accuracy": baseline_accuracy["mean"] + float(improvement),
        "num_splits": num_splits,
        "baseline_validation_splits": validation_rows,
        "source": str(path.resolve()),
        "test_fields_read_during_search": False,
    }


def _load_checkpoint_package(path: Path) -> Dict[str, Any]:
    payload = experiment.torch_load(path)
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid final-test checkpoint package: {path}")
    return payload


def final_test(
    artifact: Mapping[str, Any],
    llm_indices: torch.Tensor,
    llm_targets: torch.Tensor,
    champion: Mapping[str, Any],
    target: Mapping[str, Any],
    baseline_result_path: Path,
    prediction_cache: Dict[float, Tuple[torch.Tensor, Dict[str, Any]]],
    student_cv_folds: int,
    device: torch.device,
    checkpoint_dir: Path,
) -> Dict[str, Any]:
    """Run/recover the one frozen final test, atomically split by split."""

    config = dict(champion["config"])
    config_key = str(champion["config_key"])
    artifact_id = str(artifact["artifact_id"])
    weights, structure, student = accuracy_protocol.structure_for_config(
        artifact,
        llm_indices,
        llm_targets,
        config,
        prediction_cache,
        student_cv_folds,
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    final_dir = checkpoint_dir.parent / "final_test_splits"
    final_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = checkpoint_dir.parent / "frozen_final_test_manifest.json"
    expected_manifest = {
        "version": 1,
        "dataset": EXPECTED_DATASET,
        "artifact_id": artifact_id,
        "config_key": config_key,
        "config": config,
        "num_splits": int(config["num_splits"]),
        "selection_rule": "highest_mean_validation_accuracy_then_macro_f1",
        "test_used_during_parameter_search": False,
    }
    if manifest_path.is_file():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing_manifest != expected_manifest:
            raise ValueError(
                "Frozen final-test manifest differs from the current champion; "
                "refusing to mix test evaluations."
            )
    else:
        atomic_json_dump(manifest_path, expected_manifest)

    rows: List[Dict[str, Any]] = []
    reused_splits: List[int] = []
    newly_evaluated_splits: List[int] = []
    for split in range(int(config["num_splits"])):
        checkpoint_path = checkpoint_dir / f"best_split{split}.pt"
        result_path = final_dir / f"split_{split:02d}.json"
        if checkpoint_path.is_file():
            package = _load_checkpoint_package(checkpoint_path)
            if (
                package.get("artifact_id") != artifact_id
                or package.get("config_key") != config_key
                or int(package.get("split", -1)) != split
                or package.get("selected_by")
                != "mean_validation_accuracy_then_macro_f1"
            ):
                raise ValueError(
                    f"Incompatible saved final-test split: {checkpoint_path}"
                )
            row = dict(package["metrics"])
            reused_splits.append(split)
        else:
            if result_path.is_file():
                raise RuntimeError(
                    f"{result_path} exists without its atomic checkpoint package; "
                    "refusing to recompute an already-recorded test split."
                )
            row, state = accuracy_protocol.train_split(
                artifact,
                weights,
                config,
                split,
                device,
                evaluate_test=True,
                save_checkpoint=True,
            )
            if state is None:
                raise RuntimeError(f"No final checkpoint returned for split {split}.")
            package = {
                "version": 1,
                "dataset": EXPECTED_DATASET,
                "artifact_id": artifact_id,
                "config_key": config_key,
                "split": split,
                "model_state": state,
                "config": config,
                "metrics": row,
                "selected_by": "mean_validation_accuracy_then_macro_f1",
                "test_evaluated_after_champion_frozen": True,
                "committed_at_unix": time.time(),
            }
            atomic_torch_dump(checkpoint_path, package)
            newly_evaluated_splits.append(split)

        if "test_accuracy" not in row or "test_macro_f1" not in row:
            raise ValueError(f"Final-test split {split} lacks test metrics.")
        result_payload = {
            "dataset": EXPECTED_DATASET,
            "artifact_id": artifact_id,
            "config_key": config_key,
            "split": split,
            "metrics": row,
            "checkpoint": str(checkpoint_path.resolve()),
        }
        if result_path.is_file():
            existing_result = json.loads(result_path.read_text(encoding="utf-8"))
            if existing_result != result_payload:
                raise ValueError(f"Final-test JSON mismatch: {result_path}")
        else:
            atomic_json_dump(result_path, result_payload)
        rows.append(row)

    # Reading the old baseline test metrics is allowed only here: search has
    # stopped and the validation champion is irreversibly frozen on disk.
    search_manifest_path = checkpoint_dir.parent / "search_manifest.json"
    if not search_manifest_path.is_file():
        raise FileNotFoundError(
            "Missing immutable search_manifest.json before final test."
        )
    search_manifest = json.loads(
        search_manifest_path.read_text(encoding="utf-8")
    )
    expected_baseline_hash = search_manifest.get("identity", {}).get(
        "baseline_result_sha256"
    )
    if not expected_baseline_hash or _sha256_file(
        baseline_result_path
    ) != expected_baseline_hash:
        raise ValueError(
            "Frozen HGNN comparison changed after the search began; refusing "
            "to mix final-test provenance."
        )
    baseline_payload = json.loads(
        baseline_result_path.read_text(encoding="utf-8")
    )
    if baseline_payload.get("artifact_id") != artifact_id:
        raise ValueError("Frozen HGNN comparison belongs to a different artifact.")
    baseline_rows = baseline_payload.get("baseline", {}).get("splits", [])[
        : int(config["num_splits"])
    ]
    if len(baseline_rows) != int(config["num_splits"]):
        raise ValueError("Frozen HGNN comparison does not contain every split.")
    baseline_by_split = {
        int(row["split"]): float(row["test_accuracy"]) for row in baseline_rows
    }
    deltas = np.asarray(
        [
            float(row["test_accuracy"])
            - baseline_by_split[int(row["split"])]
            for row in rows
        ],
        dtype=float,
    )
    if len(deltas) >= 2 and not np.allclose(deltas, deltas[0]):
        p_value = float(stats.ttest_1samp(deltas, popmean=0.0).pvalue)
    else:
        p_value = 1.0 if np.allclose(deltas, 0.0) else 0.0
    return {
        "selection": {
            "config_key": config_key,
            "rule": "highest_mean_validation_accuracy_then_macro_f1",
            "test_used_during_parameter_search": False,
        },
        "config": config,
        "validation": champion["validation"],
        "structure": structure,
        "student_cross_validation": student["cross_validation"],
        "splits": rows,
        "aggregate": {
            "test_accuracy": tuner.aggregate(rows, "test_accuracy"),
            "test_macro_f1": tuner.aggregate(rows, "test_macro_f1"),
        },
        "paired_test_accuracy_vs_frozen_hgnn": {
            "mean_delta": float(deltas.mean()),
            "std_delta": float(deltas.std(ddof=0)),
            "wins": int((deltas > 0).sum()),
            "ties": int((deltas == 0).sum()),
            "losses": int((deltas < 0).sum()),
            "paired_t_test_p_value": p_value,
        },
        "resume": {
            "atomic_unit": "one_split_checkpoint_plus_metrics",
            "reused_splits": reused_splits,
            "newly_evaluated_splits": newly_evaluated_splits,
            "manifest": str(manifest_path.resolve()),
        },
        "validation_target": dict(target),
        "completed_at_unix": time.time(),
    }


def render_summary(final_payload: Mapping[str, Any]) -> str:
    """Reuse the tested renderer without the recursive monkeypatch bug."""

    original = _BASE_RENDER_SUMMARY(final_payload)
    return original.replace(
        "# PubMed 新方法参数搜索最终结果",
        "# CiteSeer 无原始自然语言新方法参数搜索最终结果",
        1,
    )


def _canonical_hash(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        dict(payload), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def initialize_or_validate_search_run(
    args: argparse.Namespace,
    artifact: Mapping[str, Any],
    target: Mapping[str, Any],
    llm_summary: Mapping[str, Any],
) -> None:
    """Commit run identity/deadline before the first validation trial."""

    if args.restart_clock:
        raise ValueError(
            "--restart-clock is disabled for this strict 96-hour experiment; "
            "resume must retain the original deadline."
        )
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / "search_state.json"
    manifest_path = output_dir / "search_manifest.json"
    trials_path = output_dir / "trials.jsonl"
    now = time.time()

    identity = {
        "search_space_version": SEARCH_SPACE_VERSION,
        "dataset": EXPECTED_DATASET,
        "artifact_id": artifact["artifact_id"],
        "artifact": str(Path(args.artifact).resolve()),
        "llm_results": str(Path(args.llm_results).resolve()),
        "llm_results_sha256": _sha256_file(Path(args.llm_results).resolve()),
        "llm_completed": int(
            llm_summary.get(
                "unique_scored_candidates", llm_summary.get("completed", 0)
            )
        ),
        "validation_target_source": str(
            Path(args.validation_target_result).resolve()
        ),
        "validation_target_sha256": _sha256_file(
            Path(args.validation_target_result).resolve()
        ),
        "baseline_result": str(Path(args.baseline_result).resolve()),
        "baseline_result_sha256": _sha256_file(
            Path(args.baseline_result).resolve()
        ),
        "validation_baseline_mean_accuracy": float(
            target["baseline_mean_accuracy"]
        ),
        "target_mean_accuracy": float(target["target_mean_accuracy"]),
        "target_improvement": float(args.target_improvement),
        "num_splits": int(args.num_splits),
        "seed": int(args.seed),
        "student_cv_folds": int(args.student_cv_folds),
        "budget_mode": str(args.budget_mode),
        "time_limit_hours": float(args.time_limit_hours),
        "prior_test_evaluations": int(args.prior_test_evaluations),
        "tunable_parameters": list(TUNABLE_PARAMETERS),
        "fixed_parameters": ["seed", "num_splits", "student_cv_folds"],
        "addition_strength_strictly_positive": True,
    }
    identity_hash = _canonical_hash(identity)

    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("identity_hash") != identity_hash:
            raise ValueError(
                "Resume parameters differ from the immutable search manifest. "
                "Use a new output directory rather than mixing experiments."
            )
        if manifest.get("identity") != identity:
            raise ValueError("Search manifest identity payload is inconsistent.")
        started_at = float(manifest["started_at_unix"])
        deadline = float(manifest["deadline_unix"])
        expected_deadline = started_at + float(args.time_limit_hours) * 3600.0
        if abs(deadline - expected_deadline) > 1e-6:
            raise ValueError("Search manifest has an invalid wall-clock deadline.")
    else:
        if trials_path.is_file() or state_path.is_file():
            raise RuntimeError(
                "Search files exist without an immutable manifest; refusing to "
                "guess a start time or reset the 96-hour clock."
            )
        started_at = now
        deadline = started_at + float(args.time_limit_hours) * 3600.0
        manifest = {
            "version": 1,
            "identity_hash": identity_hash,
            "identity": identity,
            "started_at_unix": started_at,
            "deadline_unix": deadline,
            "created_before_first_trial": True,
        }
        atomic_json_dump(manifest_path, manifest)

    # The shared tuner reads started_at from search_state.  Recreate a missing
    # state from the immutable manifest without changing the deadline.
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if abs(float(state.get("started_at_unix", -1.0)) - started_at) > 1e-6:
            raise ValueError("search_state started_at differs from run manifest.")
        if "deadline_unix" in state and abs(
            float(state["deadline_unix"]) - deadline
        ) > 1e-6:
            raise ValueError("search_state deadline differs from run manifest.")
    else:
        existing_trials = tuner.read_jsonl(trials_path)
        active_seconds = sum(float(row.get("seconds", 0.0)) for row in existing_trials)
        state = {
            "status": "initialized_before_first_trial",
            "search_space_version": SEARCH_SPACE_VERSION,
            "run_identity_hash": identity_hash,
            "started_at_unix": started_at,
            "deadline_unix": deadline,
            "last_update_unix": now,
            "time_limit_hours": float(args.time_limit_hours),
            "budget_mode": args.budget_mode,
            "active_search_seconds": active_seconds,
            "active_search_hours": active_seconds / 3600.0,
            "completed_trials": len(existing_trials),
            "validation_target": dict(target),
            "artifact_id": artifact["artifact_id"],
            "test_evaluations_completed": 0,
            "prior_test_evaluations_completed": int(
                args.prior_test_evaluations
            ),
            "cumulative_test_evaluations_completed": int(
                args.prior_test_evaluations
            ),
            "manifest": str(manifest_path),
        }
        atomic_json_dump(state_path, state)


def configure_tuner() -> None:
    """Apply all dataset-specific hooks before building/parsing arguments."""

    tuner.DEFAULT_ARTIFACT = DEFAULT_ARTIFACT
    tuner.DEFAULT_LLM_RESULTS = DEFAULT_LLM_RESULTS
    tuner.DEFAULT_BASELINE_RESULT = DEFAULT_BASELINE_RESULT
    tuner.DEFAULT_OUTPUT_DIR = DEFAULT_OUTPUT_DIR
    tuner.EXPECTED_DATASET = EXPECTED_DATASET
    tuner.SEARCH_CENTRE = dict(SEARCH_CENTRE)
    tuner.normalized_config = normalized_config
    tuner.search_configs = search_configs
    tuner.load_validation_target = load_validation_target
    tuner.final_test = final_test
    tuner.render_summary = render_summary
    # The generic experiment code otherwise labels the six numeric features
    # with its legacy Cora text names in diagnostic coefficient summaries.
    experiment.RELATION_FEATURE_NAMES = citeseer.RELATION_FEATURE_NAMES


def build_parser() -> argparse.ArgumentParser:
    configure_tuner()
    parser = tuner.build_parser()
    parser.description = __doc__
    parser.set_defaults(
        artifact=str(DEFAULT_ARTIFACT),
        llm_results=str(DEFAULT_LLM_RESULTS),
        baseline_result=str(DEFAULT_BASELINE_RESULT),
        validation_target_result=str(DEFAULT_VALIDATION_TARGET),
        output_dir=str(DEFAULT_OUTPUT_DIR),
        device="cuda:1",
        num_splits=10,
        seed=2026,
        student_cv_folds=5,
        target_improvement=0.02,
        time_limit_hours=96.0,
        budget_mode="wall_clock",
        prior_test_evaluations=1,
        resume=True,
    )
    parser.add_argument(
        "--prepare-validation-baseline-only",
        action="store_true",
        help=(
            "Create or strictly validate the test-free HGNN validation target, "
            "then exit without starting the 96-hour clock."
        ),
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    artifact_path = Path(args.artifact).resolve()
    validation_path = Path(args.validation_target_result).resolve()
    payload = build_or_validate_hgnn_validation_target(
        artifact_path,
        validation_path,
        int(args.num_splits),
        int(args.seed),
        args.device,
    )
    print(
        json.dumps(
            {
                "validation_target": str(validation_path),
                "baseline_validation_accuracy": payload["baseline"]["aggregate"][
                    "validation_accuracy"
                ],
                "target_with_improvement": payload["baseline"]["aggregate"][
                    "validation_accuracy"
                ]["mean"]
                + float(args.target_improvement),
                "test_fields_present": payload["test_fields_present"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    if args.prepare_validation_baseline_only:
        return

    # Preflight every immutable input before committing the start/deadline.
    artifact = experiment.load_training_artifact(str(artifact_path))
    if artifact.get("dataset") != EXPECTED_DATASET:
        raise ValueError(
            f"Expected {EXPECTED_DATASET}, got {artifact.get('dataset')!r}."
        )
    experiment.selected_split_count(artifact, int(args.num_splits))
    _, _, llm_summary = experiment.load_llm_targets(
        Path(args.llm_results).resolve(), artifact
    )
    target = load_validation_target(
        validation_path,
        int(args.num_splits),
        float(args.target_improvement),
    )
    experiment.resolve_device(args.device)
    initialize_or_validate_search_run(args, artifact, target, llm_summary)
    # The strict wrapper is always resumable.  The shared tuner will read the
    # start time written above instead of creating a new clock.
    args.resume = True
    tuner.tune(args)


if __name__ == "__main__":
    main()
