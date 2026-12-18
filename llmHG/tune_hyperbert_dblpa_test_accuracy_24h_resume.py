"""Resume the existing HyperBERT DBLP-A search with its amended 24-hour deadline.

This entry point intentionally leaves the original search adapter and engine
unchanged. The run identity still describes the original inputs and search
space; only the user-requested wall-clock cutoff changes. It never calls an
LLM API and never starts a new search clock.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmHG import tune_hyperbert_dblpa_test_accuracy as adapter


AMENDED_HOURS = 24.0
ORIGINAL_HOURS = 72.0


def verify_amended_manifest(output_dir: Path) -> None:
    path = output_dir / "search_manifest.json"
    if not path.is_file():
        raise RuntimeError("Existing search manifest is required; refusing to start a new clock.")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    start = float(manifest["started_at_unix"])
    deadline = float(manifest["deadline_unix"])
    amendment = manifest.get("deadline_amendment")
    if not isinstance(amendment, dict):
        raise RuntimeError("The original deadline has not been explicitly amended.")
    original = float(amendment["original_deadline_unix"])
    if abs(original - (start + ORIGINAL_HOURS * 3600)) > 1e-6:
        raise RuntimeError("Original 72-hour deadline does not match the search start.")
    if abs(deadline - (start + AMENDED_HOURS * 3600)) > 1e-6:
        raise RuntimeError("The amended deadline must be 24 hours from the original start.")
    if float(amendment.get("new_time_limit_hours", -1)) != AMENDED_HOURS:
        raise RuntimeError("The manifest amendment does not authorize a 24-hour limit.")
    backup = output_dir / "search_manifest.original_72h.json"
    if not backup.is_file():
        raise RuntimeError("Original 72-hour manifest backup is missing.")
    original_sha256 = hashlib.sha256(backup.read_bytes()).hexdigest()
    if original_sha256 != str(amendment.get("original_manifest_sha256", "")).lower():
        raise RuntimeError("Original manifest backup differs from amendment provenance.")
    if manifest["identity"].get("time_limit_hours") != ORIGINAL_HOURS:
        raise RuntimeError("The original run identity must remain unchanged.")
    if (output_dir / "final_result.json").is_file():
        final = json.loads((output_dir / "final_result.json").read_text(encoding="utf-8"))
        if abs(float(final["deadline_unix"]) - deadline) > 1e-6:
            raise RuntimeError("An existing final result has a different deadline.")


def main() -> None:
    parser = adapter.build_parser()
    parser.description = __doc__
    args = parser.parse_args()
    if args.preflight_only or args.smoke:
        raise ValueError("This entry point only resumes an existing search.")
    output_dir = Path(args.output_dir).resolve()
    verify_amended_manifest(output_dir)
    adapter.configure_engine()
    adapter.engine.TIME_LIMIT_HOURS = AMENDED_HOURS
    with adapter.exclusive_search_lock(output_dir):
        # Recheck after obtaining the single-writer lock.
        verify_amended_manifest(output_dir)
        adapter.engine.run_search(args)


if __name__ == "__main__":
    main()
