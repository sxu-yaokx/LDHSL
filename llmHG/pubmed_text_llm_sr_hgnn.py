"""Run the Cora LLM-structure HGNN method on aligned PubMed title+abstract text.

This entry point keeps the original HGNN implementation untouched and reuses
the same four-stage protocol as ``cora_text_llm_sr_hgnn.py``:

1. build one ego hyperedge per paper and retrieve label-free candidate links;
2. ask an LLM to score a fixed sample of candidate paper-hyperedge relations;
3. distil those scores to every candidate with the same ridge student;
4. freeze the weighted structure and train HGNN on the ten official splits.

The default training and structure parameters are the validation-selected Cora
configuration.  This makes the first PubMed run a transparent cross-dataset
transfer test; it does not tune on PubMed test labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llmHG import cora_text_llm_sr_hgnn as core  # noqa: E402


DEFAULT_SOURCE = REPO_ROOT / "llmHG/data/dataset/pubmed/pubmed.pt"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs/pubmed_text_llm_sr_hgnn"
DEFAULT_ARTIFACT = DEFAULT_OUTPUT_DIR / "pubmed_text_artifact.pt"
DEFAULT_TASKS = DEFAULT_OUTPUT_DIR / "pubmed_text_llm_tasks.jsonl"
DEFAULT_LLM_RESULTS = DEFAULT_OUTPUT_DIR / "pubmed_text_llm_results.jsonl"
DEFAULT_BASELINE_RESULTS = DEFAULT_OUTPUT_DIR / "pubmed_text_hgnn_baseline.json"
DEFAULT_COMPARISON_RESULTS = DEFAULT_OUTPUT_DIR / "pubmed_text_comparison_cora_transfer.json"


def prepare(args: argparse.Namespace) -> None:
    """Prepare aligned PubMed relation tasks without making an API call."""

    core.set_seed(args.seed)
    source = Path(args.source).resolve()
    bundle = core.load_cora_text(source)

    title_count = sum(text.lstrip().lower().startswith("title:") for text in bundle.raw_texts)
    abstract_count = sum("abstract:" in text.lower() for text in bundle.raw_texts)
    num_nodes = int(bundle.features.shape[0])
    if title_count != num_nodes or abstract_count != num_nodes:
        raise ValueError(
            "PubMed text is incomplete: every aligned node must contain both Title and Abstract. "
            f"title={title_count}/{num_nodes}, abstract={abstract_count}/{num_nodes}"
        )

    members = core.citation_graph_to_ego_hyperedges(bundle.graph_edge_index, num_nodes)
    embedding = core.projection_for_retrieval(bundle.features, args.candidate_dim, args.seed)
    original_v, original_e = core.flatten_members(members)
    statistics = core.edge_statistics(embedding, members, original_v, original_e)
    candidate_v, candidate_e, candidate_original = core.build_candidate_pairs(
        embedding,
        members,
        statistics["centroid"],
        topk=args.candidate_topk,
        block_size=args.retrieval_block_size,
    )
    learned, raw, pair_centroids = core.relation_features(
        embedding,
        candidate_v,
        candidate_e,
        candidate_original,
        statistics,
    )
    sampled = core.balanced_sample(candidate_original, args.llm_budget, args.seed)

    source_hash = core.sha256_file(source)
    identity_payload = {
        "dataset": "pubmed_text",
        "source_sha256": source_hash,
        "candidate_topk": int(args.candidate_topk),
        "candidate_dim": int(args.candidate_dim),
        "llm_budget": int(args.llm_budget),
        "seed": int(args.seed),
    }
    artifact_id = hashlib.sha256(
        json.dumps(identity_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:20]
    artifact: Dict[str, Any] = {
        "version": 1,
        "artifact_id": artifact_id,
        "dataset": "pubmed_text",
        "source_path": str(source),
        "source_sha256": source_hash,
        "features": bundle.features,
        "labels": bundle.labels,
        "train_masks": bundle.train_masks,
        "val_masks": bundle.val_masks,
        "test_masks": bundle.test_masks,
        "num_classes": bundle.num_classes,
        "num_nodes": num_nodes,
        "num_hyperedges": len(members),
        "original_v": original_v,
        "original_e": original_e,
        "candidate_v": candidate_v,
        "candidate_e": candidate_e,
        "candidate_original": candidate_original,
        "relation_features": learned,
        "sampled_candidate_indices": sampled,
        "relation_feature_names": core.RELATION_FEATURE_NAMES,
        "seed": int(args.seed),
        "candidate_topk": int(args.candidate_topk),
        "text_source": "pubmed.pt.raw_texts (Title + Abstract)",
        "text_coverage": {
            "nodes": num_nodes,
            "nonempty": sum(bool(text) for text in bundle.raw_texts),
            "with_title": title_count,
            "with_abstract": abstract_count,
        },
    }
    artifact_path = Path(args.artifact)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, artifact_path)

    tasks: List[Dict[str, Any]] = []
    for sample_id, candidate_index in enumerate(sampled.tolist()):
        tasks.append(
            {
                "artifact_id": artifact_id,
                "sample_id": sample_id,
                "candidate_index": candidate_index,
                "node_id": int(candidate_v[candidate_index]),
                "hyperedge_id": int(candidate_e[candidate_index]),
                "is_original_incidence": bool(candidate_original[candidate_index] > 0.5),
                "evidence": core.build_evidence(
                    candidate_index,
                    candidate_v,
                    candidate_e,
                    raw,
                    pair_centroids,
                    members,
                    embedding,
                    bundle.raw_texts,
                    args.max_node_text_chars,
                    args.max_member_text_chars,
                    args.max_member_texts,
                ),
            }
        )
    core.write_jsonl(Path(args.tasks), tasks)

    original_count = int(candidate_original.sum().item())
    print("Prepared internally aligned PubMed title+abstract data")
    print(f"artifact_id={artifact_id}")
    print(
        f"nodes={num_nodes} hyperedges={len(members)} "
        f"original_incidence={original_count} "
        f"candidate_additions={candidate_original.numel() - original_count}"
    )
    print(
        f"splits={bundle.train_masks.shape[0]} "
        f"split0(train/val/test)={int(bundle.train_masks[0].sum())}/"
        f"{int(bundle.val_masks[0].sum())}/{int(bundle.test_masks[0].sum())}"
    )
    print(f"llm_tasks={len(tasks)} text_source=pubmed.pt.raw_texts(Title+Abstract)")
    print(f"artifact={artifact_path.resolve()}")
    print(f"tasks={Path(args.tasks).resolve()}")


def compare(args: argparse.Namespace) -> None:
    """Run the unchanged HGNN and transferred Cora-selected structure method."""

    core.compare(args)
    output_path = Path(args.output)
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    payload["configuration_origin"] = {
        "type": "cross_dataset_transfer",
        "source": "Cora validation-selected 14-hour configuration",
        "pubmed_test_used_for_selection": False,
    }
    core.json_dump(output_path, payload)


def add_training_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--artifact", default=str(DEFAULT_ARTIFACT))
    parser.add_argument("--output", required=False)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--normalization", choices=["symmetric", "benchmark"], default="symmetric")
    parser.add_argument("--num-splits", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--weight-decay", type=float, default=0.0001)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser("prepare", help="Prepare PubMed tasks; no API call")
    prepare_parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    prepare_parser.add_argument("--artifact", default=str(DEFAULT_ARTIFACT))
    prepare_parser.add_argument("--tasks", default=str(DEFAULT_TASKS))
    prepare_parser.add_argument("--candidate-topk", type=int, default=3)
    prepare_parser.add_argument("--candidate-dim", type=int, default=128)
    prepare_parser.add_argument("--retrieval-block-size", type=int, default=128)
    prepare_parser.add_argument("--llm-budget", type=int, default=400)
    prepare_parser.add_argument("--max-node-text-chars", type=int, default=700)
    prepare_parser.add_argument("--max-member-text-chars", type=int, default=220)
    prepare_parser.add_argument("--max-member-texts", type=int, default=3)
    prepare_parser.add_argument("--seed", type=int, default=2026)
    prepare_parser.set_defaults(func=prepare)

    query_parser = subparsers.add_parser("query", help="Manually call DashScope or OpenAI")
    query_parser.add_argument("--tasks", default=str(DEFAULT_TASKS))
    query_parser.add_argument("--results", default=str(DEFAULT_LLM_RESULTS))
    query_parser.add_argument("--provider", choices=["dashscope", "openai"], default="dashscope")
    query_parser.add_argument("--model", default=None)
    query_parser.add_argument("--api-key-env", default=None)
    query_parser.add_argument("--base-url", default=None)
    query_parser.add_argument("--batch-size", type=int, default=8)
    query_parser.add_argument("--limit", type=int, default=None)
    query_parser.add_argument("--max-output-tokens", type=int, default=2000)
    query_parser.add_argument("--timeout", type=float, default=120.0)
    query_parser.add_argument("--max-retries", type=int, default=5)
    query_parser.add_argument("--resume", dest="resume", action="store_true", default=True)
    query_parser.add_argument("--no-resume", dest="resume", action="store_false")
    query_parser.set_defaults(func=core.query)

    baseline_parser = subparsers.add_parser("baseline", help="Train untouched HGNN baseline")
    add_training_arguments(baseline_parser)
    baseline_parser.set_defaults(func=core.baseline, output=str(DEFAULT_BASELINE_RESULTS))

    compare_parser = subparsers.add_parser("compare", help="Compare HGNN with LLM-structure HGNN")
    add_training_arguments(compare_parser)
    compare_parser.add_argument("--llm-results", default=str(DEFAULT_LLM_RESULTS))
    compare_parser.add_argument("--ridge-alpha", type=float, default=0.1)
    compare_parser.add_argument("--student-cv-folds", type=int, default=5)
    compare_parser.add_argument("--addition-topk", type=int, default=2)
    compare_parser.add_argument("--addition-threshold", type=float, default=0.45)
    compare_parser.add_argument("--addition-strength", type=float, default=1.0)
    compare_parser.add_argument("--original-threshold", type=float, default=0.0)
    compare_parser.add_argument("--original-strength", type=float, default=0.0)
    compare_parser.add_argument("--addition-probability-power", type=float, default=1.0)
    compare_parser.set_defaults(func=compare, output=str(DEFAULT_COMPARISON_RESULTS))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
