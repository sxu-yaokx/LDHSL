"""Validation-only parameter search for the PubMed text LLM-structure HGNN.

The stopping rule is deliberately based on validation data only:

    target = mean HGNN validation Accuracy + requested absolute improvement

The search stops when the validation target is reached, when the configured
wall-clock or completed-trial compute budget expires, or when ``--max-trials``
is reached.  Only after the search has
stopped is the validation champion evaluated once on the ten test masks.

Every completed trial and every state transition is written to disk.  Passing
``--resume`` continues the same deterministic search stream and, unless
``--restart-clock`` is also passed, keeps the original wall-clock deadline.
This file reuses the existing experiment code and leaves the HGNN baseline
implementation unchanged.  It does not call an LLM API.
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

from llmHG import cora_text_llm_sr_hgnn as experiment  # noqa: E402
from llmHG import tune_cora_text_accuracy as protocol  # noqa: E402


DEFAULT_ARTIFACT = ROOT / "outputs/pubmed_text_llm_sr_hgnn/pubmed_text_artifact.pt"
DEFAULT_LLM_RESULTS = (
    ROOT / "outputs/pubmed_text_llm_sr_hgnn/pubmed_text_llm_results.jsonl"
)
DEFAULT_BASELINE_RESULT = (
    ROOT / "outputs/pubmed_text_llm_sr_hgnn/pubmed_text_accuracy_transfer.json"
)
DEFAULT_OUTPUT_DIR = (
    ROOT / "outputs/pubmed_text_llm_sr_hgnn/tuning_validation_plus_3pp_18h"
)
EXPECTED_DATASET = "pubmed_text"

# The already evaluated cross-dataset configuration is the centre of the
# search.  All keys are explicit, so protocol.normalized_config cannot silently
# inherit Cora-specific defaults.
SEARCH_CENTRE: Dict[str, Any] = {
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


def atomic_json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for attempt in range(20):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            # Windows virus scanners/indexers can briefly open the destination
            # without FILE_SHARE_DELETE.  Retrying preserves atomic replacement.
            time.sleep(min(0.05 * (attempt + 1), 0.5))


def atomic_text_dump(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    for attempt in range(20):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(min(0.05 * (attempt + 1), 0.5))


def append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(payload, ensure_ascii=False) + "\n")
        file.flush()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
    return rows


def aggregate(rows: Sequence[Mapping[str, Any]], key: str) -> Dict[str, float]:
    values = np.asarray([float(row[key]) for row in rows], dtype=float)
    return {"mean": float(values.mean()), "std": float(values.std(ddof=0))}


def normalized_config(
    config: Mapping[str, Any], num_splits: int, seed: int
) -> Dict[str, Any]:
    return protocol.normalized_config(
        {**SEARCH_CENTRE, **dict(config), "num_splits": num_splits, "seed": seed}
    )


def config_key(config: Mapping[str, Any]) -> str:
    canonical = json.dumps(dict(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:20]


def champion_key(row: Mapping[str, Any]) -> Tuple[float, float]:
    validation = row["validation"]
    return float(validation["mean_accuracy"]), float(validation["mean_macro_f1"])


def with_overrides(
    centre: Mapping[str, Any], num_splits: int, seed: int, **overrides: Any
) -> Dict[str, Any]:
    return normalized_config({**dict(centre), **overrides}, num_splits, seed)


def load_validation_target(
    path: Path, num_splits: int, improvement: float
) -> Dict[str, Any]:
    """Read only HGNN validation fields from the frozen comparison file."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("dataset") != "pubmed_text":
        raise ValueError(f"Expected PubMed result, got {payload.get('dataset')!r}.")
    baseline = payload.get("baseline", {})
    split_rows = baseline.get("splits", [])
    if len(split_rows) < num_splits:
        raise ValueError(
            f"Baseline has {len(split_rows)} splits, but {num_splits} were requested."
        )
    validation_rows = [
        {
            "split": int(row["split"]),
            "val_accuracy": float(row["val_accuracy"]),
            "val_macro_f1": float(row["val_macro_f1"]),
        }
        for row in split_rows[:num_splits]
    ]
    baseline_accuracy = aggregate(validation_rows, "val_accuracy")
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


def search_configs(num_splits: int, seed: int) -> Iterator[Dict[str, Any]]:
    """A deterministic, test-independent stream of increasingly joint trials."""

    centre = normalized_config({}, num_splits, seed)
    yield centre

    # Stage 1: change one structural quantity at a time.  This quickly reveals
    # whether PubMed wants more/fewer LLM-proposed memberships or softer weights.
    for value in (0.01, 0.03, 0.05, 0.2, 0.3, 0.5, 1.0, 3.0, 10.0):
        yield with_overrides(centre, num_splits, seed, ridge_alpha=value)
    for value in (0.30, 0.35, 0.40, 0.425, 0.475, 0.50, 0.55, 0.60, 0.65, 0.70):
        yield with_overrides(centre, num_splits, seed, addition_threshold=value)
    for value in (0.10, 0.15, 0.25, 0.40, 0.55, 0.70, 0.85):
        yield with_overrides(centre, num_splits, seed, addition_strength=value)
    for value in (1, 3, 4):
        yield with_overrides(centre, num_splits, seed, addition_topk=value)
    for value in (0.0, 0.25, 0.5, 0.75, 1.25, 1.5, 2.0, 3.0):
        yield with_overrides(
            centre, num_splits, seed, addition_probability_power=value
        )
    for threshold, strength in itertools.product(
        (0.30, 0.40, 0.50, 0.60, 0.70), (0.10, 0.25, 0.50, 0.75)
    ):
        yield with_overrides(
            centre,
            num_splits,
            seed,
            original_threshold=threshold,
            original_strength=strength,
        )

    # Stage 2: tune the HGNN optimiser around the same frozen structure.
    for value in (32, 48, 80, 96, 128, 192, 256):
        yield with_overrides(centre, num_splits, seed, hidden_channels=value)
    for value in (0.10, 0.20, 0.30, 0.35, 0.45, 0.50, 0.60, 0.70):
        yield with_overrides(centre, num_splits, seed, dropout=value)
    for value in (0.001, 0.002, 0.003, 0.004, 0.006, 0.008, 0.01, 0.015):
        yield with_overrides(centre, num_splits, seed, lr=value)
    for value in (0.0, 1e-5, 2.5e-5, 5e-5, 2e-4, 5e-4, 1e-3, 2e-3):
        yield with_overrides(centre, num_splits, seed, weight_decay=value)
    for epochs, patience in ((100, 20), (125, 25), (200, 40), (250, 50), (300, 60)):
        yield with_overrides(
            centre, num_splits, seed, epochs=epochs, patience=patience
        )
    yield with_overrides(centre, num_splits, seed, normalization="benchmark")

    # Stage 3: a compact joint grid around plausible PubMed regions.
    for threshold, strength, topk, power in itertools.product(
        (0.35, 0.40, 0.45, 0.50, 0.55),
        (0.25, 0.50, 0.75, 1.0),
        (1, 2, 3),
        (0.5, 1.0, 1.5),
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

    for hidden, dropout, lr, weight_decay in itertools.product(
        (48, 64, 96, 128, 192),
        (0.20, 0.30, 0.40, 0.50, 0.60),
        (0.002, 0.0035, 0.005, 0.0075, 0.01),
        (0.0, 5e-5, 1e-4, 5e-4),
    ):
        yield with_overrides(
            centre,
            num_splits,
            seed,
            hidden_channels=hidden,
            dropout=dropout,
            lr=lr,
            weight_decay=weight_decay,
        )

    # Stage 4: exploit the validation basin found by the first 775 PubMed
    # trials.  Earlier grids tuned training and structure mostly in isolation;
    # these configurations combine the strongest training basin with fine
    # structure adjustments.  The stream is fixed in advance and remains
    # independent of every test result.
    refined = with_overrides(
        centre,
        num_splits,
        seed,
        hidden_channels=48,
        dropout=0.50,
        lr=0.0075,
        weight_decay=5e-5,
        normalization="symmetric",
        ridge_alpha=0.1,
        addition_threshold=0.45,
        addition_strength=1.0,
        addition_topk=2,
        addition_probability_power=1.0,
        original_threshold=0.0,
        original_strength=0.0,
    )

    for value in (0.405, 0.415, 0.425, 0.435, 0.44, 0.445, 0.455, 0.46, 0.465, 0.475, 0.485, 0.495):
        yield with_overrides(
            refined, num_splits, seed, addition_threshold=value
        )
    for value in (0.80, 0.85, 0.90, 0.925, 0.95, 0.975):
        yield with_overrides(refined, num_splits, seed, addition_strength=value)
    for value in (0.60, 0.70, 0.80, 0.90, 1.10, 1.20, 1.30, 1.40):
        yield with_overrides(
            refined, num_splits, seed, addition_probability_power=value
        )
    for value in (0.01, 0.025, 0.05, 0.075, 0.15, 0.20, 0.30, 0.50, 1.0):
        yield with_overrides(refined, num_splits, seed, ridge_alpha=value)
    yield with_overrides(refined, num_splits, seed, addition_topk=3)

    local_hidden = (32, 40, 48, 56, 64, 72, 80)
    local_dropout = (0.40, 0.45, 0.50, 0.55, 0.60, 0.65)
    local_lr = (0.0055, 0.006, 0.0065, 0.007, 0.0075, 0.008, 0.0085, 0.009, 0.010)
    local_weight_decay = (0.0, 1e-5, 2.5e-5, 5e-5, 7.5e-5, 1e-4, 2e-4, 3e-4, 5e-4)
    for hidden, dropout in itertools.product(local_hidden, local_dropout):
        yield with_overrides(
            refined,
            num_splits,
            seed,
            hidden_channels=hidden,
            dropout=dropout,
        )
    for hidden, lr in itertools.product(local_hidden, local_lr):
        yield with_overrides(
            refined, num_splits, seed, hidden_channels=hidden, lr=lr
        )
    for dropout, lr in itertools.product(local_dropout, local_lr):
        yield with_overrides(
            refined, num_splits, seed, dropout=dropout, lr=lr
        )
    for lr, weight_decay in itertools.product(local_lr, local_weight_decay):
        yield with_overrides(
            refined,
            num_splits,
            seed,
            lr=lr,
            weight_decay=weight_decay,
        )

    for threshold, strength, power in itertools.product(
        (0.42, 0.43, 0.44, 0.45, 0.46, 0.47, 0.48),
        (0.85, 0.90, 0.95, 0.975, 1.0),
        (0.75, 0.875, 1.0, 1.125, 1.25),
    ):
        yield with_overrides(
            refined,
            num_splits,
            seed,
            addition_threshold=threshold,
            addition_strength=strength,
            addition_probability_power=power,
        )

    local_generator = random.Random(seed + 2_000_033)
    for _ in range(500):
        yield with_overrides(
            refined,
            num_splits,
            seed,
            hidden_channels=local_generator.choice(local_hidden),
            dropout=local_generator.choice(local_dropout),
            lr=local_generator.choice(local_lr),
            weight_decay=local_generator.choice(local_weight_decay),
            ridge_alpha=local_generator.choice((0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3)),
            addition_threshold=local_generator.choice((0.42, 0.43, 0.44, 0.45, 0.46, 0.47, 0.48)),
            addition_strength=local_generator.choice((0.85, 0.90, 0.95, 0.975, 1.0)),
            addition_topk=local_generator.choice((2, 2, 2, 3)),
            addition_probability_power=local_generator.choice((0.75, 0.875, 1.0, 1.125, 1.25)),
        )

    # Stage 5: broad deterministic joint sampling for any remaining budget.
    # Resume replays exactly the same stream and skips keys already on disk.
    generator = random.Random(seed + 1_000_003)
    while True:
        epochs, patience = generator.choice(
            ((100, 20), (125, 25), (150, 30), (200, 40), (250, 50), (300, 60))
        )
        yield normalized_config(
            {
                "hidden_channels": generator.choice(
                    (32, 48, 64, 80, 96, 128, 160, 192, 256, 384)
                ),
                "dropout": generator.choice(
                    (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70)
                ),
                "lr": generator.choice(
                    (0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.008, 0.01, 0.015)
                ),
                "weight_decay": generator.choice(
                    (0.0, 1e-5, 2.5e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3)
                ),
                "epochs": epochs,
                "patience": patience,
                "normalization": generator.choice(
                    ("symmetric", "symmetric", "symmetric", "benchmark")
                ),
                "ridge_alpha": generator.choice(
                    (0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 3.0, 10.0)
                ),
                "addition_threshold": generator.choice(
                    (0.30, 0.35, 0.40, 0.425, 0.45, 0.475, 0.50, 0.55, 0.60, 0.65, 0.70)
                ),
                "addition_strength": generator.choice(
                    (0.10, 0.15, 0.25, 0.40, 0.55, 0.70, 0.85, 1.0)
                ),
                "addition_topk": generator.choice((1, 2, 2, 2, 3, 4)),
                "addition_probability_power": generator.choice(
                    (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)
                ),
                "original_threshold": generator.choice(
                    (0.0, 0.0, 0.0, 0.30, 0.40, 0.50, 0.60, 0.70)
                ),
                "original_strength": generator.choice(
                    (0.0, 0.0, 0.0, 0.10, 0.25, 0.50, 0.75)
                ),
            },
            num_splits,
            seed,
        )


def priority_configs(
    path: Optional[str], num_splits: int, seed: int
) -> Iterator[Dict[str, Any]]:
    if not path:
        return
    for row in read_jsonl(Path(path).resolve()):
        config = row.get("config", row)
        yield normalized_config(config, num_splits, seed)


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
    """Evaluate the frozen validation champion on test exactly once."""

    config = champion["config"]
    weights, structure, student = protocol.structure_for_config(
        artifact,
        llm_indices,
        llm_targets,
        config,
        prediction_cache,
        student_cv_folds,
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    for split in range(int(config["num_splits"])):
        row, state = protocol.train_split(
            artifact,
            weights,
            config,
            split,
            device,
            evaluate_test=True,
            save_checkpoint=True,
        )
        assert state is not None
        rows.append(row)
        torch.save(
            {
                "model_state": state,
                "config": config,
                "metrics": row,
                "selected_by": "mean_validation_accuracy_then_macro_f1",
            },
            checkpoint_dir / f"best_split{split}.pt",
        )

    # Test fields are first read here, after the champion is irrevocably fixed.
    baseline_payload = json.loads(baseline_result_path.read_text(encoding="utf-8"))
    baseline_rows = baseline_payload["baseline"]["splits"][: int(config["num_splits"])]
    baseline_by_split = {
        int(row["split"]): float(row["test_accuracy"]) for row in baseline_rows
    }
    deltas = np.asarray(
        [
            float(row["test_accuracy"]) - baseline_by_split[int(row["split"])]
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
            "config_key": champion["config_key"],
            "rule": "highest_mean_validation_accuracy_then_macro_f1",
            "test_used_during_parameter_search": False,
        },
        "config": config,
        "validation": champion["validation"],
        "structure": structure,
        "student_cross_validation": student["cross_validation"],
        "splits": rows,
        "aggregate": {
            "test_accuracy": aggregate(rows, "test_accuracy"),
            "test_macro_f1": aggregate(rows, "test_macro_f1"),
        },
        "paired_test_accuracy_vs_frozen_hgnn": {
            "mean_delta": float(deltas.mean()),
            "std_delta": float(deltas.std(ddof=0)),
            "wins": int((deltas > 0).sum()),
            "ties": int((deltas == 0).sum()),
            "losses": int((deltas < 0).sum()),
            "paired_t_test_p_value": p_value,
        },
        "validation_target": dict(target),
        "completed_at_unix": time.time(),
    }


def render_summary(final_payload: Mapping[str, Any]) -> str:
    best = final_payload["best_validation"]
    target = final_payload["validation_target"]
    test = final_payload["final_test"]
    test_accuracy = test["aggregate"]["test_accuracy"]
    test_f1 = test["aggregate"]["test_macro_f1"]
    paired = test["paired_test_accuracy_vs_frozen_hgnn"]
    return "\n".join(
        [
            "# PubMed 新方法参数搜索最终结果",
            "",
            f"- 停止原因：`{final_payload['stop_reason']}`",
            f"- 墙钟时间：{final_payload['elapsed_hours']:.6f} 小时",
            f"- 有效 trial 计算时间：{final_payload['active_search_hours']:.6f} 小时",
            f"- 计时模式：`{final_payload['budget_mode']}`",
            f"- 完成试验数：{final_payload['completed_trials']}",
            f"- {target['baseline_method']} 平均验证 Accuracy：{target['baseline_mean_accuracy']:.6f}",
            f"- 目标（{target['baseline_method']} + {100.0 * target['requested_improvement']:.2f} 个百分点）：{target['target_mean_accuracy']:.6f}",
            f"- 最佳平均验证 Accuracy：{best['validation']['mean_accuracy']:.6f}",
            f"- 相对目标基线的验证提升：{final_payload['validation_improvement_over_target_baseline']:+.6f}",
            f"- 是否达到验证目标：{final_payload['validation_target_reached']}",
            "",
            "## 冻结参数后的一次性测试",
            "",
            f"- Test Accuracy：{test_accuracy['mean']:.6f} ± {test_accuracy['std']:.6f}",
            f"- Test Macro-F1：{test_f1['mean']:.6f} ± {test_f1['std']:.6f}",
            f"- 相对冻结 HGNN Test Accuracy：{paired['mean_delta']:+.6f}",
            f"- 配对 t 检验 p 值：{paired['paired_t_test_p_value']:.6g}",
            "",
            "## 最佳参数",
            "",
            "```json",
            json.dumps(best["config"], ensure_ascii=False, indent=2),
            "```",
            "",
            "搜索阶段只读取验证指标；测试指标只在搜索停止、最佳参数冻结后计算。",
            "",
        ]
    )


def tune(args: argparse.Namespace) -> None:
    if args.time_limit_hours <= 0 or args.time_limit_hours > 120:
        raise ValueError("--time-limit-hours must be in (0, 120].")
    if args.target_improvement <= 0:
        raise ValueError("--target-improvement must be positive.")
    if args.max_trials <= 0:
        raise ValueError("--max-trials must be positive.")

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    trials_path = output_dir / "trials.jsonl"
    state_path = output_dir / "search_state.json"
    best_path = output_dir / "best_validation.json"
    best_parameters_path = output_dir / "best_parameters.json"
    best_structure_path = output_dir / "best_structure.json"
    split_results_path = output_dir / "final_split_results.json"
    final_path = output_dir / "final_result.json"
    summary_path = output_dir / "final_summary.md"
    checkpoint_dir = output_dir / "checkpoints"

    if final_path.is_file() and args.resume and not args.restart_clock:
        payload = json.loads(final_path.read_text(encoding="utf-8"))
        print("SEARCH_ALREADY_FINISHED", flush=True)
        print(f"FINAL_RESULT={final_path}", flush=True)
        print(
            json.dumps(
                {
                    "stop_reason": payload["stop_reason"],
                    "completed_trials": payload["completed_trials"],
                    "best_validation_accuracy": payload["best_validation"][
                        "validation"
                    ]["mean_accuracy"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return

    artifact_path = Path(args.artifact).resolve()
    llm_results_path = Path(args.llm_results).resolve()
    baseline_path = Path(args.baseline_result).resolve()
    validation_target_path = (
        Path(args.validation_target_result).resolve()
        if args.validation_target_result
        else baseline_path
    )
    artifact = experiment.load_training_artifact(str(artifact_path))
    if artifact.get("dataset") != EXPECTED_DATASET:
        raise ValueError(
            f"Expected {EXPECTED_DATASET} artifact, got {artifact.get('dataset')!r}."
        )
    experiment.selected_split_count(artifact, int(args.num_splits))
    llm_indices, llm_targets, llm_summary = experiment.load_llm_targets(
        llm_results_path, artifact
    )
    target = load_validation_target(
        validation_target_path,
        int(args.num_splits),
        float(args.target_improvement),
    )
    device = experiment.resolve_device(args.device)

    existing = read_jsonl(trials_path) if args.resume else []
    if not args.resume and trials_path.exists():
        raise FileExistsError(
            f"Search output already exists at {trials_path}; pass --resume or choose another directory."
        )
    seen = {str(row["config_key"]) for row in existing}
    best: Optional[Dict[str, Any]] = max(existing, key=champion_key) if existing else None
    if best is not None:
        atomic_json_dump(best_path, best)
        atomic_json_dump(best_parameters_path, best["config"])

    initial_trial_count = (
        int(args.initial_trial_count)
        if args.initial_trial_count is not None
        else len(existing)
    )
    if initial_trial_count < 0 or initial_trial_count > len(existing):
        raise ValueError(
            "--initial-trial-count must lie between 0 and the number of saved trials."
        )
    completed_before_this_run = len(existing) - initial_trial_count
    if args.resume and state_path.is_file() and not args.restart_clock:
        old_state = json.loads(state_path.read_text(encoding="utf-8"))
        started_at = float(old_state.get("started_at_unix", time.time()))
        active_search_seconds = float(old_state.get("active_search_seconds", 0.0))
    else:
        started_at = time.time()
        active_search_seconds = 0.0
    deadline = started_at + float(args.time_limit_hours) * 3600.0
    budget_seconds = float(args.time_limit_hours) * 3600.0
    prediction_cache: Dict[float, Tuple[torch.Tensor, Dict[str, Any]]] = {}
    completed_this_run = 0
    stop_reason = "max_trials"

    def time_budget_exhausted() -> bool:
        if args.budget_mode == "active_compute":
            return active_search_seconds >= budget_seconds
        return time.time() >= deadline

    def time_limit_reason() -> str:
        return (
            "active_compute_time_limit"
            if args.budget_mode == "active_compute"
            else "wall_clock_time_limit"
        )

    # A resumed run may already have reached the requested validation target.
    if best is not None and float(best["validation"]["mean_accuracy"]) >= float(
        target["target_mean_accuracy"]
    ):
        stop_reason = "validation_target_reached"
    else:
        config_stream = itertools.chain(
            priority_configs(args.priority_configs, int(args.num_splits), int(args.seed)),
            search_configs(int(args.num_splits), int(args.seed)),
        )
        for config in config_stream:
            completed_total = len(existing) + completed_this_run
            if completed_total >= int(args.max_trials):
                stop_reason = "max_trials"
                break
            if time_budget_exhausted():
                stop_reason = time_limit_reason()
                break
            key = config_key(config)
            if key in seen:
                continue

            trial_started = time.perf_counter()
            weights, structure, student = protocol.structure_for_config(
                artifact,
                llm_indices,
                llm_targets,
                config,
                prediction_cache,
                int(args.student_cv_folds),
            )
            validation = protocol.evaluate_validation(artifact, weights, config, device)
            trial: Dict[str, Any] = {
                "trial": completed_total,
                "config_key": key,
                "config": config,
                "validation": validation,
                "structure": structure,
                "student_cross_validation": student["cross_validation"],
                "seconds": time.perf_counter() - trial_started,
                "completed_at_unix": time.time(),
            }
            append_jsonl(trials_path, trial)
            seen.add(key)
            completed_this_run += 1
            active_search_seconds += float(trial["seconds"])

            improved = best is None or champion_key(trial) > champion_key(best)
            if improved:
                best = trial
                atomic_json_dump(best_path, best)
                atomic_json_dump(best_parameters_path, best["config"])
                atomic_json_dump(best_structure_path, best["structure"])
            assert best is not None
            completed_total += 1
            reached = float(best["validation"]["mean_accuracy"]) >= float(
                target["target_mean_accuracy"]
            )
            state = {
                "status": "target_reached_pending_final_test" if reached else "searching",
                "started_at_unix": started_at,
                "deadline_unix": deadline,
                "last_update_unix": time.time(),
                "time_limit_hours": float(args.time_limit_hours),
                "budget_mode": args.budget_mode,
                "active_search_seconds": active_search_seconds,
                "active_search_hours": active_search_seconds / 3600.0,
                "remaining_budget_seconds": max(
                    0.0,
                    budget_seconds
                    - (
                        active_search_seconds
                        if args.budget_mode == "active_compute"
                        else time.time() - started_at
                    ),
                ),
                "initial_trial_count": initial_trial_count,
                "completed_trials_this_budget": completed_before_this_run
                + completed_this_run,
                "completed_trials": completed_total,
                "best_config_key": best["config_key"],
                "best_validation_accuracy": best["validation"]["mean_accuracy"],
                "best_validation_macro_f1": best["validation"]["mean_macro_f1"],
                "validation_improvement_over_hgnn": float(
                    best["validation"]["mean_accuracy"]
                )
                - float(target["baseline_mean_accuracy"]),
                "validation_improvement_over_target_baseline": float(
                    best["validation"]["mean_accuracy"]
                )
                - float(target["baseline_mean_accuracy"]),
                "validation_target_baseline_method": target["baseline_method"],
                "validation_target": target,
                "validation_target_reached": reached,
                "artifact_id": artifact["artifact_id"],
                "llm": llm_summary,
                "test_evaluations_completed": 0,
                "prior_test_evaluations_completed": int(
                    args.prior_test_evaluations
                ),
                "cumulative_test_evaluations_completed": int(
                    args.prior_test_evaluations
                ),
                "priority_configs": str(Path(args.priority_configs).resolve())
                if args.priority_configs
                else None,
            }
            atomic_json_dump(state_path, state)
            print(
                json.dumps(
                    {
                        "trial": trial["trial"],
                        "val_acc": round(float(validation["mean_accuracy"]), 6),
                        "val_f1": round(float(validation["mean_macro_f1"]), 6),
                        "best_val_acc": round(
                            float(best["validation"]["mean_accuracy"]), 6
                        ),
                        "target_val_acc": round(
                            float(target["target_mean_accuracy"]), 6
                        ),
                        "improved": improved,
                        "target_reached": reached,
                        "selected_additions": structure["selected_additions"],
                        "seconds": round(float(trial["seconds"]), 2),
                        "active_search_hours": round(
                            active_search_seconds / 3600.0, 6
                        ),
                        "config_key": key,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            if reached:
                stop_reason = "validation_target_reached"
                break

    if best is None:
        raise RuntimeError("No trial completed before the search stopped.")

    # Freeze the validation champion before this function is allowed to read or
    # calculate any test metric.
    atomic_json_dump(best_path, best)
    atomic_json_dump(best_parameters_path, best["config"])
    atomic_json_dump(best_structure_path, best["structure"])
    frozen_at = time.time()
    atomic_json_dump(
        state_path,
        {
            "status": "search_stopped_running_one_final_test",
            "stop_reason": stop_reason,
            "started_at_unix": started_at,
            "deadline_unix": deadline,
            "frozen_at_unix": frozen_at,
            "budget_mode": args.budget_mode,
            "active_search_seconds": active_search_seconds,
            "active_search_hours": active_search_seconds / 3600.0,
            "initial_trial_count": initial_trial_count,
            "completed_trials_this_budget": completed_before_this_run
            + completed_this_run,
            "completed_trials": len(existing) + completed_this_run,
            "best_config_key": best["config_key"],
            "best_validation_accuracy": best["validation"]["mean_accuracy"],
            "validation_target": target,
            "test_evaluations_completed": 0,
            "prior_test_evaluations_completed": int(args.prior_test_evaluations),
            "cumulative_test_evaluations_completed": int(
                args.prior_test_evaluations
            ),
        },
    )
    one_final_test = final_test(
        artifact,
        llm_indices,
        llm_targets,
        best,
        target,
        baseline_path,
        prediction_cache,
        int(args.student_cv_folds),
        device,
        checkpoint_dir,
    )
    atomic_json_dump(split_results_path, one_final_test["splits"])

    best_validation_accuracy = float(best["validation"]["mean_accuracy"])
    improvement = best_validation_accuracy - float(target["baseline_mean_accuracy"])
    reached = best_validation_accuracy >= float(target["target_mean_accuracy"])
    final_payload: Dict[str, Any] = {
        "status": "complete",
        "stop_reason": stop_reason,
        "started_at_unix": started_at,
        "search_stopped_at_unix": frozen_at,
        "finished_at_unix": time.time(),
        "elapsed_hours": (frozen_at - started_at) / 3600.0,
        "budget_mode": args.budget_mode,
        "active_search_seconds": active_search_seconds,
        "active_search_hours": active_search_seconds / 3600.0,
        "time_limit_hours": float(args.time_limit_hours),
        "initial_trial_count": initial_trial_count,
        "completed_trials_this_budget": completed_before_this_run
        + completed_this_run,
        "completed_trials": len(existing) + completed_this_run,
        "artifact_id": artifact["artifact_id"],
        "llm": llm_summary,
        "validation_target": target,
        "validation_improvement_over_hgnn": improvement,
        "validation_improvement_over_target_baseline": improvement,
        "validation_target_baseline_method": target["baseline_method"],
        "validation_target_reached": reached,
        "prior_test_evaluations_completed": int(args.prior_test_evaluations),
        "test_evaluations_completed": 1,
        "cumulative_test_evaluations_completed": int(
            args.prior_test_evaluations
        )
        + 1,
        "best_validation": best,
        "final_test": one_final_test,
        "saved_files": {
            "trials": str(trials_path),
            "best_validation": str(best_path),
            "best_parameters": str(best_parameters_path),
            "best_structure": str(best_structure_path),
            "final_split_results": str(split_results_path),
            "checkpoints": str(checkpoint_dir),
            "summary": str(summary_path),
        },
    }
    atomic_json_dump(final_path, final_payload)
    atomic_text_dump(summary_path, render_summary(final_payload))
    atomic_json_dump(
        state_path,
        {
            "status": "complete",
            "stop_reason": stop_reason,
            "started_at_unix": started_at,
            "search_stopped_at_unix": frozen_at,
            "finished_at_unix": final_payload["finished_at_unix"],
            "elapsed_hours": final_payload["elapsed_hours"],
            "budget_mode": args.budget_mode,
            "active_search_seconds": active_search_seconds,
            "active_search_hours": active_search_seconds / 3600.0,
            "time_limit_hours": float(args.time_limit_hours),
            "initial_trial_count": initial_trial_count,
            "completed_trials_this_budget": completed_before_this_run
            + completed_this_run,
            "completed_trials": final_payload["completed_trials"],
            "best_config_key": best["config_key"],
            "best_validation_accuracy": best_validation_accuracy,
            "validation_improvement_over_hgnn": improvement,
            "validation_improvement_over_target_baseline": improvement,
            "validation_target_baseline_method": target["baseline_method"],
            "validation_target_reached": reached,
            "final_test_accuracy": one_final_test["aggregate"]["test_accuracy"]["mean"],
            "test_evaluations_completed": 1,
            "prior_test_evaluations_completed": int(args.prior_test_evaluations),
            "cumulative_test_evaluations_completed": int(
                args.prior_test_evaluations
            )
            + 1,
            "final_result": str(final_path),
        },
    )
    print(f"SEARCH_STOP reason={stop_reason}", flush=True)
    print(
        json.dumps(
            {
                "completed_trials": final_payload["completed_trials"],
                "completed_trials_this_budget": completed_before_this_run
                + completed_this_run,
                "active_search_hours": active_search_seconds / 3600.0,
                "best_validation_accuracy": best_validation_accuracy,
                "validation_improvement_over_hgnn": improvement,
                "validation_improvement_over_target_baseline": improvement,
                "validation_target_baseline_method": target["baseline_method"],
                "validation_target_reached": reached,
                "test_accuracy": one_final_test["aggregate"]["test_accuracy"],
                "test_macro_f1": one_final_test["aggregate"]["test_macro_f1"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    print(f"FINAL_RESULT={final_path}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", default=str(DEFAULT_ARTIFACT))
    parser.add_argument("--llm-results", default=str(DEFAULT_LLM_RESULTS))
    parser.add_argument("--baseline-result", default=str(DEFAULT_BASELINE_RESULT))
    parser.add_argument(
        "--validation-target-result",
        default=None,
        help=(
            "Optional validation-only result used to define the early-stop "
            "baseline. The frozen HGNN --baseline-result remains the source "
            "for the one final paired test comparison."
        ),
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-splits", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--student-cv-folds", type=int, default=5)
    parser.add_argument("--target-improvement", type=float, default=0.03)
    parser.add_argument("--time-limit-hours", type=float, default=18.0)
    parser.add_argument(
        "--budget-mode",
        choices=["wall_clock", "active_compute"],
        default="wall_clock",
        help=(
            "wall_clock counts all elapsed time; active_compute counts only "
            "the duration of completed validation trials and survives downtime."
        ),
    )
    parser.add_argument("--max-trials", type=int, default=1_000_000)
    parser.add_argument(
        "--prior-test-evaluations",
        type=int,
        default=0,
        help="Number of final test evaluations completed before this extension.",
    )
    parser.add_argument(
        "--priority-configs",
        default=None,
        help="Optional JSONL configurations evaluated before the built-in stream.",
    )
    parser.add_argument(
        "--initial-trial-count",
        type=int,
        default=None,
        help=(
            "Number of imported history trials that should be excluded from "
            "the current budget's completed-trial count."
        ),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--restart-clock",
        action="store_true",
        help="On resume, start a new wall-clock budget from this invocation.",
    )
    return parser


def main() -> None:
    tune(build_parser().parse_args())


if __name__ == "__main__":
    main()
