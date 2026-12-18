r"""Run the strict 30-run ablation protocol on all additional eligible datasets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmHG import citeseer_notext_llm_sr_hgnn as citeseer
from llmHG import coauthor_dblp_notext_llm_sr_hgnn as dblp
from llmHG import cora_text_llm_sr_hgnn as core
from llmHG import pubmed_notext_llm_sr_hgnn as pubmed_notext
from llmHG import pubmed_text_llm_sr_hgnn as pubmed_text
from llmHG import run_ablation_study as catalog
from llmHG import run_cora_strict_ablation as protocol


OUTPUT_ROOT = ROOT / "outputs" / "additional_strict_ablation_30runs"
DATASET_NAMES = (
    "citeseer_notext",
    "pubmed_text",
    "pubmed_notext",
    "coauthor_dblp_notext",
)


def register_datasets() -> None:
    catalog.DATASETS.update({
        "citeseer_notext": {
            "display_name": "CiteSeer (official bag-of-words, no raw text)",
            "text_category": "no_raw_text",
            "artifact": citeseer.DEFAULT_ARTIFACT,
            "llm_results": citeseer.DEFAULT_LLM_RESULTS,
            "config_file": citeseer.DEFAULT_OUTPUT_DIR / "tuning_validation_plus_2pp_96h" / "final_result.json",
            "config_path": ("final_test", "config"),
            "relation_feature_names": citeseer.RELATION_FEATURE_NAMES,
        },
        "pubmed_text": {
            "display_name": "PubMed (title + abstract)",
            "text_category": "with_text",
            "artifact": pubmed_text.DEFAULT_ARTIFACT,
            "llm_results": pubmed_text.DEFAULT_LLM_RESULTS,
            "config_file": pubmed_text.DEFAULT_OUTPUT_DIR / "tuning_validation_plus_3pp_18h" / "final_result.json",
            "config_path": ("final_test", "config"),
            "relation_feature_names": core.RELATION_FEATURE_NAMES,
        },
        "pubmed_notext": {
            "display_name": "PubMed (official bag-of-words, no raw text)",
            "text_category": "no_raw_text",
            "artifact": pubmed_notext.ARTIFACT,
            "llm_results": pubmed_notext.LLM_RESULTS,
            "config": pubmed_notext.FROZEN_TRANSFER_CONFIG,
            "config_source": str(pubmed_notext.FROZEN_CONFIG_SOURCE.resolve()),
            "relation_feature_names": pubmed_notext.RELATION_FEATURE_NAMES,
        },
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-runs", type=int, default=30)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--datasets", nargs="+", choices=DATASET_NAMES, default=list(DATASET_NAMES))
    args = parser.parse_args()
    if args.num_runs < 2:
        raise ValueError("--num-runs must be at least 2")
    register_datasets()
    protocol.OUTPUT_ROOT = OUTPUT_ROOT
    device = core.resolve_device(args.device)
    print(f"device={device}; datasets={tuple(args.datasets)}; API calls disabled", flush=True)
    results = [
        protocol.run_dataset(name, device, args.num_runs, args.overwrite)
        for name in args.datasets
    ]
    payload = {
        "experiment": "additional_strict_component_ablation",
        "num_runs": args.num_runs,
        "api_called": False,
        "method_changed": False,
        "datasets": results,
    }
    protocol.atomic_json(OUTPUT_ROOT / "strict_ablation_summary.json", payload)
    markdown = protocol.render_markdown(results)
    (OUTPUT_ROOT / "strict_ablation_summary.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"summary={OUTPUT_ROOT.resolve()}")


if __name__ == "__main__":
    main()
