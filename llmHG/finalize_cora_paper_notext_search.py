"""Convert the completed no-text Cora tuner output for baseline reporting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEARCH_DIR = (
    ROOT
    / "outputs/cora_paper_notext_llm_sr_hgnn/tuning_validation_plus_5pp_72h"
)
DEFAULT_FINAL = DEFAULT_SEARCH_DIR / "final_result.json"
DEFAULT_FROZEN = (
    ROOT
    / "outputs/cora_paper_notext_llm_sr_hgnn/cora_paper_notext_comparison.json"
)
DEFAULT_OUTPUT = DEFAULT_SEARCH_DIR / "tuned_comparison_for_all_baselines.json"


def atomic_json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-result", default=str(DEFAULT_FINAL))
    parser.add_argument("--frozen-comparison", default=str(DEFAULT_FROZEN))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()

    final_path = Path(args.final_result).resolve()
    frozen_path = Path(args.frozen_comparison).resolve()
    output_path = Path(args.output).resolve()
    final = json.loads(final_path.read_text(encoding="utf-8"))
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    if final.get("status") != "complete":
        raise ValueError("Search result is not complete.")
    if final.get("artifact_id") != frozen.get("artifact_id"):
        raise ValueError("Search and frozen HGNN comparison artifact IDs differ.")
    test = final["final_test"]
    payload = {
        "artifact_id": final["artifact_id"],
        "dataset": "cora_original_hgnn_paper_no_raw_text",
        "baseline": frozen["baseline"],
        "proposed": {
            "method": "validation_tuned_numeric_evidence_LLM_ridge_HGNN",
            "splits": test["splits"],
            "aggregate": test["aggregate"],
        },
        "split_protocol": frozen["split_protocol"],
        "paper_protocol": frozen["paper_protocol"],
        "search_protocol": {
            "selection": "mean_validation_accuracy_then_macro_f1",
            "test_used_during_parameter_search": False,
            "test_evaluations_after_freeze": final["test_evaluations_completed"],
            "stop_reason": final["stop_reason"],
            "time_limit_hours": final["time_limit_hours"],
            "completed_trials": final["completed_trials"],
            "validation_target": final["validation_target"],
            "validation_target_reached": final["validation_target_reached"],
            "best_parameters": final["best_validation"]["config"],
            "source": str(final_path),
        },
    }
    atomic_json_dump(output_path, payload)
    print(f"tuned_comparison={output_path}", flush=True)


if __name__ == "__main__":
    main()
