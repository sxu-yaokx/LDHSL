"""Resumable validation-only tuner for the Cora LLM-ridge-HGNN experiment.

The search never uses test metrics to rank configurations.  It compares the
proposed fixed soft incidence with an HGNN baseline trained with the exact same
optimization hyperparameters.  Every completed trial is appended immediately
to JSONL.  Only after the stopping criterion is met (or the time/trial budget
expires) is the best validation configuration evaluated on the test masks.
No command in this module calls an LLM API.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from llmHG import cora_text_llm_sr_hgnn as experiment


DEFAULT_TUNING_DIR = experiment.DEFAULT_OUTPUT_DIR / "tuning_ridge_topk"

RIDGE_ALPHAS = (0.1, 1.0, 5.0, 10.0, 20.0, 50.0, 100.0)
ADDITION_THRESHOLDS = (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75)
ADDITION_STRENGTHS = (0.15, 0.25, 0.35, 0.50, 0.65, 0.80, 1.00)
ADDITION_TOPKS = (1, 2, 3)
ORIGINAL_THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6)
ORIGINAL_STRENGTHS = (0.10, 0.25, 0.50, 0.75)
HIDDEN_CHANNELS = (64, 128, 256)
DROPOUTS = (0.2, 0.3, 0.4, 0.5, 0.6)
LEARNING_RATES = (5e-4, 1e-3, 2e-3, 5e-3)
WEIGHT_DECAYS = (0.0, 1e-4, 5e-4)
EPOCH_PATIENCE = ((100, 20), (150, 30), (200, 40))


def atomic_json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
    temporary.replace(path)


def append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(payload, ensure_ascii=False) + "\n")
        file.flush()


def read_jsonl_if_present(path: Path) -> List[Dict[str, Any]]:
    return experiment.read_jsonl(path) if path.is_file() else []


def config_key(config: Dict[str, Any]) -> str:
    normalized = dict(config)
    # Preserve keys of trials written before optional original-incidence
    # downweighting was introduced.  A zero setting is exactly the old policy.
    if float(normalized.get("original_threshold", 0.0)) == 0.0:
        normalized.pop("original_threshold", None)
    if float(normalized.get("original_strength", 0.0)) == 0.0:
        normalized.pop("original_strength", None)
    if float(normalized.get("addition_probability_power", 1.0)) == 1.0:
        normalized.pop("addition_probability_power", None)
    canonical = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:20]


def training_key(config: Dict[str, Any]) -> str:
    fields = (
        "hidden_channels",
        "dropout",
        "lr",
        "weight_decay",
        "epochs",
        "patience",
        "normalization",
        "seed",
        "num_splits",
    )
    return config_key({field: config[field] for field in fields})


def warm_start_configs(num_splits: int, seed: int) -> Iterable[Dict[str, Any]]:
    """Try high-value structure and HGNN settings before the exhaustive stream."""

    base_training = {
        "hidden_channels": 128,
        "dropout": 0.5,
        "lr": 1e-3,
        "weight_decay": 0.0,
        "epochs": 100,
        "patience": 20,
        "normalization": "symmetric",
        "seed": seed,
        "num_splits": num_splits,
    }
    prioritized = [
        (10.0, 0.50, 0.50, 1),
        (10.0, 0.55, 0.50, 1),
        (10.0, 0.60, 0.50, 1),
        (10.0, 0.55, 0.25, 1),
        (10.0, 0.60, 0.25, 1),
        (10.0, 0.60, 0.50, 2),
    ]
    for alpha, threshold, strength, topk in prioritized:
        yield {
            **base_training,
            "ridge_alpha": alpha,
            "addition_threshold": threshold,
            "addition_strength": strength,
            "addition_topk": topk,
        }

    # The first formal trials showed that a conservative 0.55/0.25/top-1
    # structure is the strongest local setting.  Test one-factor HGNN changes
    # around it early instead of waiting for the full structure grid to finish.
    best_structure = {
        "ridge_alpha": 10.0,
        "addition_threshold": 0.55,
        "addition_strength": 0.25,
        "addition_topk": 1,
    }
    one_factor_training = [
        {"hidden_channels": 64},
        {"hidden_channels": 256},
        {"dropout": 0.2},
        {"dropout": 0.3},
        {"dropout": 0.4},
        {"dropout": 0.6},
        {"lr": 5e-4},
        {"lr": 2e-3},
        {"lr": 5e-3},
        {"weight_decay": 1e-4},
        {"weight_decay": 5e-4},
        {"epochs": 150, "patience": 30},
        {"epochs": 200, "patience": 40},
    ]
    for training_override in one_factor_training:
        yield {**base_training, **training_override, **best_structure}

    # Use the same LLM/student score to softly reduce only suspicious original
    # incidences.  This keeps all original relations and is much less brittle
    # than hard deletion.  Two centers cover the strongest validation regions
    # found by the first stage.
    downweight_centers = (
        {**base_training, **best_structure},
        {
            **base_training,
            "hidden_channels": 64,
            "dropout": 0.5,
            "lr": 2e-3,
            "ridge_alpha": 0.1,
            "addition_threshold": 0.45,
            "addition_strength": 0.25,
            "addition_topk": 2,
        },
    )
    for center in downweight_centers:
        for original_threshold, original_strength in itertools.product(
            ORIGINAL_THRESHOLDS, ORIGINAL_STRENGTHS
        ):
            yield {
                **center,
                "original_threshold": original_threshold,
                "original_strength": original_strength,
            }

    # A fine two-dimensional neighborhood is warranted after reaching within
    # one basis point of the target.
    micro_center = {
        **base_training,
        "ridge_alpha": 10.0,
        "addition_threshold": 0.55,
        "addition_strength": 1.0,
        "addition_topk": 1,
        "addition_probability_power": 0.0,
        "original_threshold": 0.45,
        "original_strength": 0.85,
    }
    for original_threshold, original_strength in itertools.product(
        (0.43, 0.435, 0.44, 0.445, 0.45, 0.455, 0.46, 0.465, 0.47),
        (0.78, 0.79, 0.80, 0.81, 0.82, 0.83, 0.84, 0.85, 0.86, 0.87, 0.88),
    ):
        yield {
            **micro_center,
            "original_threshold": original_threshold,
            "original_strength": original_strength,
        }
    for alpha, original_threshold in itertools.product(
        (0.1, 1.0, 5.0, 10.0, 20.0),
        (0.44, 0.445, 0.45, 0.455, 0.46),
    ):
        yield {
            **micro_center,
            "ridge_alpha": alpha,
            "original_threshold": original_threshold,
        }

    # Constant unit weight for an accepted top-1 addition nearly reached the
    # target.  Refine its interaction with original soft-downweighting first.
    constant_center = {
        **base_training,
        "ridge_alpha": 10.0,
        "addition_threshold": 0.55,
        "addition_strength": 1.0,
        "addition_topk": 1,
        "addition_probability_power": 0.0,
        "original_threshold": 0.5,
        "original_strength": 0.85,
    }
    constant_overrides = []
    constant_overrides.extend(
        {"addition_strength": value} for value in (0.825, 0.85, 0.875, 0.90, 0.925, 0.95, 0.975)
    )
    constant_overrides.extend(
        {"original_strength": value}
        for value in (0.75, 0.80, 0.825, 0.875, 0.90, 0.925, 0.95, 1.00)
    )
    constant_overrides.extend(
        {"original_threshold": value}
        for value in (0.425, 0.45, 0.475, 0.525, 0.55, 0.575, 0.60)
    )
    constant_overrides.extend(
        {"addition_threshold": value} for value in (0.50, 0.525, 0.575, 0.60, 0.625)
    )
    constant_overrides.extend(
        {"ridge_alpha": value} for value in (0.1, 1.0, 5.0, 20.0, 50.0)
    )
    constant_overrides.extend(
        (
            {"hidden_channels": 64},
            {"hidden_channels": 256},
            {"dropout": 0.3},
            {"dropout": 0.4},
            {"dropout": 0.6},
            {"lr": 5e-4},
            {"lr": 2e-3},
            {"lr": 5e-3},
            {"weight_decay": 1e-4},
            {"weight_decay": 5e-4},
            {"epochs": 150, "patience": 30},
            {"epochs": 200, "patience": 40},
            {"normalization": "benchmark"},
        )
    )
    for override in constant_overrides:
        yield {**constant_center, **override}
    for addition_threshold, original_threshold, original_strength in itertools.product(
        (0.525, 0.55, 0.575),
        (0.475, 0.5, 0.525),
        (0.80, 0.85, 0.90),
    ):
        yield {
            **constant_center,
            "addition_threshold": addition_threshold,
            "original_threshold": original_threshold,
            "original_strength": original_strength,
        }

    # Separate relation selection (probability ranking) from the magnitude of
    # an accepted addition.  Power=1 is the existing probability weight;
    # power=0 gives all selected additions the configured constant strength.
    probability_weight_center = {
        **base_training,
        "ridge_alpha": 10.0,
        "addition_threshold": 0.55,
        "addition_strength": 0.65,
        "addition_topk": 1,
        "original_threshold": 0.5,
        "original_strength": 0.85,
    }
    for probability_power, addition_strength in itertools.product(
        (0.0, 0.25, 0.50, 0.75, 1.25, 1.50, 2.0),
        (0.30, 0.40, 0.50, 0.60, 0.65, 0.70, 0.80, 1.00),
    ):
        yield {
            **probability_weight_center,
            "addition_probability_power": probability_power,
            "addition_strength": addition_strength,
        }

    # The best independent coordinates were addition strength ~=0.675 and
    # original strength ~=0.85.  Their interaction is evaluated explicitly.
    interaction_center = {
        **base_training,
        "ridge_alpha": 10.0,
        "addition_threshold": 0.55,
        "addition_strength": 0.675,
        "addition_topk": 1,
        "original_threshold": 0.5,
        "original_strength": 0.85,
    }
    for addition_strength, original_strength in itertools.product(
        (0.55, 0.575, 0.60, 0.625, 0.65, 0.675, 0.70, 0.725, 0.75),
        (0.75, 0.80, 0.825, 0.85, 0.875, 0.90, 0.95),
    ):
        yield {
            **interaction_center,
            "addition_strength": addition_strength,
            "original_strength": original_strength,
        }
    for alpha, addition_threshold, original_threshold in itertools.product(
        (1.0, 5.0, 10.0, 20.0),
        (0.525, 0.55, 0.575),
        (0.475, 0.5, 0.525),
    ):
        yield {
            **interaction_center,
            "ridge_alpha": alpha,
            "addition_threshold": addition_threshold,
            "original_threshold": original_threshold,
        }

    # Restricting the strong additions to top-1 produced the next improvement.
    # Refine this sparser center before the top-2 center below.
    top1_center = {
        **base_training,
        "ridge_alpha": 10.0,
        "addition_threshold": 0.55,
        "addition_strength": 0.65,
        "addition_topk": 1,
        "original_threshold": 0.5,
        "original_strength": 0.75,
    }
    top1_overrides = []
    top1_overrides.extend(
        {"addition_strength": value}
        for value in (0.50, 0.55, 0.575, 0.60, 0.625, 0.675, 0.70, 0.725, 0.75, 0.80, 0.90, 1.00)
    )
    top1_overrides.extend(
        {"addition_threshold": value} for value in (0.50, 0.525, 0.575, 0.60, 0.625)
    )
    top1_overrides.extend(
        {"ridge_alpha": value} for value in (0.1, 1.0, 5.0, 20.0, 50.0, 100.0)
    )
    top1_overrides.extend(
        {"original_threshold": value}
        for value in (0.40, 0.425, 0.45, 0.475, 0.525, 0.55, 0.575, 0.60)
    )
    top1_overrides.extend(
        {"original_strength": value}
        for value in (0.50, 0.60, 0.65, 0.70, 0.80, 0.85, 0.90, 1.00)
    )
    top1_overrides.extend(
        (
            {"hidden_channels": 64},
            {"hidden_channels": 256},
            {"dropout": 0.3},
            {"dropout": 0.4},
            {"dropout": 0.6},
            {"lr": 5e-4},
            {"lr": 2e-3},
            {"lr": 5e-3},
            {"weight_decay": 1e-4},
            {"weight_decay": 5e-4},
            {"epochs": 150, "patience": 30},
            {"epochs": 200, "patience": 40},
            {"normalization": "benchmark"},
        )
    )
    for override in top1_overrides:
        yield {**top1_center, **override}
    for hidden, dropout, lr, weight_decay, (epochs, patience) in itertools.product(
        (64, 128),
        (0.4, 0.5, 0.6),
        (1e-3, 2e-3, 5e-3),
        (0.0, 1e-4),
        ((100, 20), (150, 30)),
    ):
        yield {
            **top1_center,
            "hidden_channels": hidden,
            "dropout": dropout,
            "lr": lr,
            "weight_decay": weight_decay,
            "epochs": epochs,
            "patience": patience,
        }

    # A stronger addition weight produced the next large improvement.  Search
    # this local basin before returning to the broader grids.
    strong_center = {
        **base_training,
        "ridge_alpha": 10.0,
        "addition_threshold": 0.55,
        "addition_strength": 0.65,
        "addition_topk": 2,
        "original_threshold": 0.5,
        "original_strength": 0.75,
    }
    strong_overrides = []
    strong_overrides.extend(
        {"addition_strength": value}
        for value in (0.55, 0.575, 0.60, 0.625, 0.675, 0.70, 0.725, 0.75, 0.80, 0.90, 1.00)
    )
    strong_overrides.extend(
        {"addition_threshold": value} for value in (0.50, 0.525, 0.575, 0.60)
    )
    strong_overrides.extend({"addition_topk": value} for value in (1, 3))
    strong_overrides.extend(
        {"ridge_alpha": value} for value in (0.1, 1.0, 5.0, 20.0, 50.0, 100.0)
    )
    strong_overrides.extend(
        {"original_threshold": value} for value in (0.425, 0.45, 0.475, 0.525, 0.55, 0.60)
    )
    strong_overrides.extend(
        {"original_strength": value} for value in (0.50, 0.60, 0.65, 0.70, 0.80, 0.85, 0.90, 1.00)
    )
    strong_overrides.extend(
        (
            {"hidden_channels": 64},
            {"hidden_channels": 256},
            {"dropout": 0.3},
            {"dropout": 0.4},
            {"dropout": 0.6},
            {"lr": 5e-4},
            {"lr": 2e-3},
            {"lr": 5e-3},
            {"weight_decay": 1e-4},
            {"weight_decay": 5e-4},
            {"epochs": 150, "patience": 30},
            {"epochs": 200, "patience": 40},
            {"normalization": "benchmark"},
        )
    )
    for override in strong_overrides:
        yield {**strong_center, **override}
    for hidden, dropout, lr, weight_decay, (epochs, patience) in itertools.product(
        (64, 128),
        (0.4, 0.5, 0.6),
        (1e-3, 2e-3, 5e-3),
        (0.0, 1e-4),
        ((100, 20), (150, 30)),
    ):
        yield {
            **strong_center,
            "hidden_channels": hidden,
            "dropout": dropout,
            "lr": lr,
            "weight_decay": weight_decay,
            "epochs": epochs,
            "patience": patience,
        }

    # Coordinate refinement around the earlier best joint setting observed after the
    # coarse addition/downweight sweep.  Keep this block before the larger
    # grids so a resumed run evaluates it immediately.
    joint_center = {
        **base_training,
        "ridge_alpha": 10.0,
        "addition_threshold": 0.55,
        "addition_strength": 0.35,
        "addition_topk": 2,
        "original_threshold": 0.5,
        "original_strength": 0.75,
    }
    coordinate_overrides = []
    coordinate_overrides.extend({"ridge_alpha": value} for value in (0.1, 1.0, 5.0, 20.0, 50.0, 100.0))
    coordinate_overrides.extend(
        {"addition_threshold": value} for value in (0.50, 0.525, 0.575, 0.60)
    )
    coordinate_overrides.extend(
        {"addition_strength": value} for value in (0.15, 0.25, 0.30, 0.40, 0.45, 0.50, 0.65)
    )
    coordinate_overrides.extend({"addition_topk": value} for value in (1, 3))
    coordinate_overrides.extend(
        {"original_threshold": value} for value in (0.425, 0.45, 0.475, 0.525, 0.55, 0.60)
    )
    coordinate_overrides.extend(
        {"original_strength": value} for value in (0.50, 0.60, 0.65, 0.70, 0.80, 0.85, 0.90, 1.00)
    )
    coordinate_overrides.extend(
        override
        for override in (
            {"hidden_channels": 64},
            {"hidden_channels": 256},
            {"dropout": 0.3},
            {"dropout": 0.4},
            {"dropout": 0.6},
            {"lr": 5e-4},
            {"lr": 2e-3},
            {"lr": 5e-3},
            {"weight_decay": 1e-4},
            {"weight_decay": 5e-4},
            {"epochs": 150, "patience": 30},
            {"epochs": 200, "patience": 40},
            {"normalization": "benchmark"},
        )
    )
    for override in coordinate_overrides:
        yield {**joint_center, **override}
    for hidden, dropout, lr, weight_decay, (epochs, patience) in itertools.product(
        (64, 128),
        (0.4, 0.5),
        (1e-3, 2e-3),
        (0.0, 1e-4),
        ((100, 20), (150, 30)),
    ):
        yield {
            **joint_center,
            "hidden_channels": hidden,
            "dropout": dropout,
            "lr": lr,
            "weight_decay": weight_decay,
            "epochs": epochs,
            "patience": patience,
        }

    # Refine the neighborhood that improved the fair 10-split delta in the
    # coarse downweight sweep, then combine it with a small addition/training
    # grid.  These values are fixed in advance from validation observations;
    # test masks remain untouched.
    refined_center = {
        **base_training,
        **best_structure,
        "original_threshold": 0.5,
        "original_strength": 0.75,
    }
    for original_threshold, original_strength in itertools.product(
        (0.425, 0.45, 0.475, 0.5, 0.525, 0.55),
        (0.60, 0.70, 0.75, 0.80, 0.90, 1.00),
    ):
        yield {
            **refined_center,
            "original_threshold": original_threshold,
            "original_strength": original_strength,
        }
    for alpha, add_threshold, add_strength, add_topk in itertools.product(
        (1.0, 10.0, 100.0),
        (0.50, 0.55, 0.60, 1.00),
        (0.15, 0.25, 0.35),
        (1, 2),
    ):
        yield {
            **refined_center,
            "ridge_alpha": alpha,
            "addition_threshold": add_threshold,
            "addition_strength": add_strength,
            "addition_topk": add_topk,
        }
    for hidden, dropout, lr, weight_decay, (epochs, patience) in itertools.product(
        (64, 128),
        (0.4, 0.5, 0.6),
        (1e-3, 2e-3, 5e-3),
        (0.0, 1e-4),
        ((100, 20), (150, 30)),
    ):
        yield {
            **refined_center,
            "hidden_channels": hidden,
            "dropout": dropout,
            "lr": lr,
            "weight_decay": weight_decay,
            "epochs": epochs,
            "patience": patience,
        }

    # Then search a compact joint grid near the best structure.  Baseline and
    # proposed models always share every training parameter in a trial.
    promising_structures = (
        best_structure,
        {
            "ridge_alpha": 10.0,
            "addition_threshold": 0.55,
            "addition_strength": 0.35,
            "addition_topk": 1,
        },
        {
            "ridge_alpha": 0.1,
            "addition_threshold": 0.45,
            "addition_strength": 0.25,
            "addition_topk": 2,
        },
    )
    compact_training_grid = itertools.product(
        (64, 128, 256),
        (0.2, 0.3, 0.4, 0.5),
        (1e-3, 2e-3, 5e-3),
        (0.0, 1e-4),
        ((100, 20), (150, 30)),
    )
    for hidden, dropout, lr, weight_decay, (epochs, patience) in compact_training_grid:
        training = {
            **base_training,
            "hidden_channels": hidden,
            "dropout": dropout,
            "lr": lr,
            "weight_decay": weight_decay,
            "epochs": epochs,
            "patience": patience,
        }
        for structure in promising_structures:
            yield {**training, **structure}

    for alpha, threshold, strength, topk in itertools.product(
        RIDGE_ALPHAS, ADDITION_THRESHOLDS, ADDITION_STRENGTHS, ADDITION_TOPKS
    ):
        yield {
            **base_training,
            "ridge_alpha": alpha,
            "addition_threshold": threshold,
            "addition_strength": strength,
            "addition_topk": topk,
        }


def random_configs(num_splits: int, seed: int) -> Iterable[Dict[str, Any]]:
    """Deterministic infinite stream, so resume can skip already-seen keys."""

    generator = random.Random(seed + 982_451_653)
    while True:
        epochs, patience = generator.choice(EPOCH_PATIENCE)
        yield {
            "ridge_alpha": generator.choice(RIDGE_ALPHAS),
            "addition_threshold": generator.choice(ADDITION_THRESHOLDS),
            "addition_strength": generator.choice(ADDITION_STRENGTHS),
            "addition_topk": generator.choice(ADDITION_TOPKS),
            "addition_probability_power": generator.choice((0.0, 0.5, 1.0, 1.5, 2.0)),
            "original_threshold": generator.choice((0.0,) + ORIGINAL_THRESHOLDS),
            "original_strength": generator.choice((0.0,) + ORIGINAL_STRENGTHS),
            "hidden_channels": generator.choice(HIDDEN_CHANNELS),
            "dropout": generator.choice(DROPOUTS),
            "lr": generator.choice(LEARNING_RATES),
            "weight_decay": generator.choice(WEIGHT_DECAYS),
            "epochs": epochs,
            "patience": patience,
            "normalization": "symmetric",
            "seed": seed,
            "num_splits": num_splits,
        }


def train_baseline_validation_split(
    artifact: Dict[str, Any], split: int, config: Dict[str, Any], device: torch.device
) -> Dict[str, Any]:
    experiment.set_seed(int(config["seed"]) + split)
    features = artifact["features"].float().to(device)
    labels = artifact["labels"].long().to(device)
    train_mask = artifact["train_masks"][split].bool().to(device)
    val_mask = artifact["val_masks"][split].bool().to(device)
    data = SimpleNamespace(
        x=features,
        hyperedge_index=experiment.original_hyperedge_index(artifact, device),
    )
    model = experiment.repository_hgnn(
        features.shape[1],
        int(config["hidden_channels"]),
        int(artifact["num_classes"]),
        float(config["dropout"]),
        config["normalization"] == "symmetric",
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(config["lr"]), weight_decay=float(config["weight_decay"])
    )
    best_f1 = -1.0
    best_accuracy = -1.0
    best_epoch = -1
    stale = 0
    for epoch in range(int(config["epochs"])):
        model.train()
        optimizer.zero_grad()
        logits, _ = model(data)
        loss = F.cross_entropy(logits[train_mask], labels[train_mask])
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_logits, _ = model(data)
            metrics = experiment.classification_metrics(
                val_logits, labels, val_mask, int(artifact["num_classes"])
            )
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_accuracy = metrics["accuracy"]
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
        if int(config["patience"]) > 0 and stale >= int(config["patience"]):
            break
    return {"split": split, "best_epoch": best_epoch, "val_macro_f1": best_f1, "val_accuracy": best_accuracy}


def train_proposed_validation_split(
    artifact: Dict[str, Any],
    incidence_weight_cpu: torch.Tensor,
    split: int,
    config: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    experiment.set_seed(int(config["seed"]) + split)
    features = artifact["features"].float().to(device)
    labels = artifact["labels"].long().to(device)
    train_mask = artifact["train_masks"][split].bool().to(device)
    val_mask = artifact["val_masks"][split].bool().to(device)
    candidate_v = artifact["candidate_v"].long().to(device)
    candidate_e = artifact["candidate_e"].long().to(device)
    incidence_weight = incidence_weight_cpu.detach().float().to(device)
    model = experiment.FixedStructureHGNN(
        features.shape[1],
        int(config["hidden_channels"]),
        int(artifact["num_classes"]),
        float(config["dropout"]),
        config["normalization"] == "symmetric",
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(config["lr"]), weight_decay=float(config["weight_decay"])
    )
    best_f1 = -1.0
    best_accuracy = -1.0
    best_epoch = -1
    stale = 0
    for epoch in range(int(config["epochs"])):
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
            metrics = experiment.classification_metrics(
                val_logits, labels, val_mask, int(artifact["num_classes"])
            )
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_accuracy = metrics["accuracy"]
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
        if int(config["patience"]) > 0 and stale >= int(config["patience"]):
            break
    return {"split": split, "best_epoch": best_epoch, "val_macro_f1": best_f1, "val_accuracy": best_accuracy}


def mean_metric(rows: Sequence[Dict[str, Any]], key: str) -> float:
    return float(np.mean([float(row[key]) for row in rows]))


def evaluate_baseline_validation(
    artifact: Dict[str, Any], config: Dict[str, Any], device: torch.device
) -> Dict[str, Any]:
    rows = [
        train_baseline_validation_split(artifact, split, config, device)
        for split in range(int(config["num_splits"]))
    ]
    return {
        "splits": rows,
        "mean_val_macro_f1": mean_metric(rows, "val_macro_f1"),
        "mean_val_accuracy": mean_metric(rows, "val_accuracy"),
    }


def evaluate_proposed_validation(
    artifact: Dict[str, Any],
    incidence_weight: torch.Tensor,
    config: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    rows = [
        train_proposed_validation_split(artifact, incidence_weight, split, config, device)
        for split in range(int(config["num_splits"]))
    ]
    return {
        "splits": rows,
        "mean_val_macro_f1": mean_metric(rows, "val_macro_f1"),
        "mean_val_accuracy": mean_metric(rows, "val_accuracy"),
    }


def final_compare_namespace(
    args: argparse.Namespace, config: Dict[str, Any], output: Path, checkpoint_dir: Path
) -> argparse.Namespace:
    return argparse.Namespace(
        artifact=str(args.artifact),
        llm_results=str(args.llm_results),
        output=str(output),
        checkpoint_dir=str(checkpoint_dir),
        device=args.device,
        normalization=config["normalization"],
        num_splits=int(config["num_splits"]),
        seed=int(config["seed"]),
        epochs=int(config["epochs"]),
        patience=int(config["patience"]),
        log_every=0,
        hidden_channels=int(config["hidden_channels"]),
        dropout=float(config["dropout"]),
        lr=float(config["lr"]),
        weight_decay=float(config["weight_decay"]),
        ridge_alpha=float(config["ridge_alpha"]),
        student_cv_folds=args.student_cv_folds,
        addition_topk=int(config["addition_topk"]),
        addition_threshold=float(config["addition_threshold"]),
        addition_strength=float(config["addition_strength"]),
        original_threshold=float(config.get("original_threshold", 0.0)),
        original_strength=float(config.get("original_strength", 0.0)),
        addition_probability_power=float(config.get("addition_probability_power", 1.0)),
    )


def tune(args: argparse.Namespace) -> None:
    if args.time_limit_hours <= 0 or args.max_trials <= 0:
        raise ValueError("--time-limit-hours and --max-trials must be positive.")
    if args.target_delta <= 0:
        raise ValueError("--target-delta must be positive.")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    trials_path = output_dir / "trials.jsonl"
    state_path = output_dir / "state.json"
    best_path = output_dir / "best_validation.json"
    baseline_cache_path = output_dir / "baseline_cache.json"
    final_path = output_dir / "final_test_comparison.json"
    checkpoint_dir = output_dir / "checkpoints"

    artifact = experiment.load_training_artifact(str(args.artifact))
    count = experiment.selected_split_count(artifact, args.num_splits)
    llm_indices, llm_targets, llm_summary = experiment.load_llm_targets(
        Path(args.llm_results), artifact
    )
    device = experiment.resolve_device(args.device)

    existing_trials = read_jsonl_if_present(trials_path) if args.resume else []
    if not args.resume and trials_path.exists():
        raise FileExistsError(
            f"{trials_path} already exists. Use --resume or choose another --output-dir."
        )
    seen = {str(row["config_key"]) for row in existing_trials}
    baseline_cache: Dict[str, Any] = {}
    if args.resume and baseline_cache_path.is_file():
        baseline_cache = json.loads(baseline_cache_path.read_text(encoding="utf-8"))

    if state_path.is_file() and args.resume:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        started_at = float(state.get("started_at_unix", time.time()))
    else:
        started_at = time.time()
    deadline = started_at + float(args.time_limit_hours) * 3600.0
    best: Optional[Dict[str, Any]] = None
    if existing_trials:
        best = max(
            existing_trials,
            key=lambda row: (
                float(row["validation"]["macro_f1_delta"]),
                float(row["validation"]["proposed_macro_f1"]),
            ),
        )
        atomic_json_dump(best_path, best)

    ridge_cache: Dict[float, Tuple[torch.Tensor, Dict[str, Any]]] = {}
    streams = itertools.chain(
        warm_start_configs(count, args.seed), random_configs(count, args.seed)
    )
    stop_reason = "max_trials"
    completed_this_run = 0
    for config in streams:
        if len(existing_trials) + completed_this_run >= args.max_trials:
            stop_reason = "max_trials"
            break
        if time.time() >= deadline:
            stop_reason = "time_limit"
            break
        key = config_key(config)
        if key in seen:
            continue
        trial_started = time.perf_counter()
        alpha = float(config["ridge_alpha"])
        if alpha not in ridge_cache:
            predictions, student_summary, _ = experiment.fit_structure_student(
                artifact["relation_features"],
                llm_indices,
                llm_targets,
                alpha=alpha,
                cv_folds=args.student_cv_folds,
                seed=args.seed,
            )
            ridge_cache[alpha] = (predictions, student_summary)
        predictions, student_summary = ridge_cache[alpha]
        incidence_weight, structure_summary = experiment.build_conservative_incidence_weights(
            artifact["candidate_v"],
            artifact["candidate_e"],
            artifact["candidate_original"],
            predictions,
            int(artifact["num_hyperedges"]),
            topk=int(config["addition_topk"]),
            threshold=float(config["addition_threshold"]),
            strength=float(config["addition_strength"]),
            original_threshold=float(config.get("original_threshold", 0.0)),
            original_strength=float(config.get("original_strength", 0.0)),
            addition_probability_power=float(config.get("addition_probability_power", 1.0)),
        )

        base_key = training_key(config)
        if base_key not in baseline_cache:
            baseline_cache[base_key] = evaluate_baseline_validation(artifact, config, device)
            atomic_json_dump(baseline_cache_path, baseline_cache)
        baseline_validation = baseline_cache[base_key]
        proposed_validation = evaluate_proposed_validation(
            artifact, incidence_weight, config, device
        )
        validation = {
            "baseline_macro_f1": float(baseline_validation["mean_val_macro_f1"]),
            "proposed_macro_f1": float(proposed_validation["mean_val_macro_f1"]),
            "macro_f1_delta": float(
                proposed_validation["mean_val_macro_f1"]
                - baseline_validation["mean_val_macro_f1"]
            ),
            "baseline_accuracy": float(baseline_validation["mean_val_accuracy"]),
            "proposed_accuracy": float(proposed_validation["mean_val_accuracy"]),
            "accuracy_delta": float(
                proposed_validation["mean_val_accuracy"]
                - baseline_validation["mean_val_accuracy"]
            ),
            "baseline_splits": baseline_validation["splits"],
            "proposed_splits": proposed_validation["splits"],
        }
        trial = {
            "trial": len(existing_trials) + completed_this_run,
            "config_key": key,
            "config": config,
            "validation": validation,
            "student_cross_validation": student_summary["cross_validation"],
            "structure": structure_summary,
            "seconds": time.perf_counter() - trial_started,
            "completed_at_unix": time.time(),
        }
        append_jsonl(trials_path, trial)
        seen.add(key)
        completed_this_run += 1
        if best is None or (
            validation["macro_f1_delta"], validation["proposed_macro_f1"]
        ) > (
            float(best["validation"]["macro_f1_delta"]),
            float(best["validation"]["proposed_macro_f1"]),
        ):
            best = trial
            atomic_json_dump(best_path, best)
        state = {
            "status": "running",
            "started_at_unix": started_at,
            "deadline_unix": deadline,
            "time_limit_hours": args.time_limit_hours,
            "target_delta": args.target_delta,
            "completed_trials": len(existing_trials) + completed_this_run,
            "best_config_key": best["config_key"] if best else None,
            "best_validation_delta": best["validation"]["macro_f1_delta"] if best else None,
            "artifact_id": artifact["artifact_id"],
            "llm": llm_summary,
        }
        atomic_json_dump(state_path, state)
        print(
            json.dumps(
                {
                    "trial": trial["trial"],
                    "delta_f1": round(validation["macro_f1_delta"], 6),
                    "proposed_val_f1": round(validation["proposed_macro_f1"], 6),
                    "best_delta_f1": round(float(best["validation"]["macro_f1_delta"]), 6),
                    "added": structure_summary["selected_additions"],
                    "seconds": round(float(trial["seconds"]), 2),
                    "config": config,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        if float(best["validation"]["macro_f1_delta"]) >= float(args.target_delta):
            stop_reason = "target_reached"
            break

    if best is None:
        raise RuntimeError("No tuning trial completed.")
    state = {
        "status": "search_complete",
        "stop_reason": stop_reason,
        "started_at_unix": started_at,
        "finished_at_unix": time.time(),
        "elapsed_hours": (time.time() - started_at) / 3600.0,
        "time_limit_hours": args.time_limit_hours,
        "target_delta": args.target_delta,
        "completed_trials": len(existing_trials) + completed_this_run,
        "best_config_key": best["config_key"],
        "best_validation_delta": best["validation"]["macro_f1_delta"],
        "final_test_output": str(final_path.resolve()),
        "artifact_id": artifact["artifact_id"],
        "llm": llm_summary,
    }
    atomic_json_dump(state_path, state)
    atomic_json_dump(best_path, best)
    print(f"SEARCH_STOP reason={stop_reason} best_validation={best_path.resolve()}", flush=True)
    experiment.compare(
        final_compare_namespace(args, best["config"], final_path, checkpoint_dir)
    )
    state["status"] = "final_test_complete"
    state["final_test_completed_at_unix"] = time.time()
    atomic_json_dump(state_path, state)
    print(f"FINAL_TEST={final_path.resolve()}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", default=str(experiment.DEFAULT_ARTIFACT))
    parser.add_argument("--llm-results", default=str(experiment.DEFAULT_LLM_RESULTS))
    parser.add_argument("--output-dir", default=str(DEFAULT_TUNING_DIR))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-splits", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--student-cv-folds", type=int, default=5)
    parser.add_argument("--target-delta", type=float, default=0.02)
    parser.add_argument("--time-limit-hours", type=float, default=24.0)
    parser.add_argument("--max-trials", type=int, default=100000)
    parser.add_argument("--resume", action="store_true", default=False)
    parser.set_defaults(func=tune)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
