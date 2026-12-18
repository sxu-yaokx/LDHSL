"""Text-aware LLM/ridge structure refinement on HyperBERT's DBLP-A hypergraph.

Only this new entry point and its output artifacts are written. The repository
HGNN and the original HyperBERT source file are not changed. `query` is the
only stage that calls a paid API, and it must be run manually by the user.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import Normalizer


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmHG import cora_text_llm_sr_hgnn as core  # noqa: E402
from llmHG import tune_cora_text_accuracy as accuracy_protocol  # noqa: E402


SOURCE = ROOT / "data/hyperbert_dblpa/dblp_a_pyg.pkl"
OUT = ROOT / "outputs/hyperbert_dblpa_llm_sr_hgnn"
ARTIFACT = OUT / "prepared_dataset.pt"
TASKS = OUT / "llm_tasks.jsonl"
LLM_RESULTS = OUT / "llm_results.jsonl"
BASELINE = OUT / "hgnn_baseline.json"
COMPARISON = OUT / "comparison.json"
SOURCE_SHA256 = "ee54f8649b2cec726cbab1d327e8025223fd66a765380c0416d3009345d587c8"
LLM_INSTRUCTIONS = """你是超图结构质量评审器。每个超边由同一作者的论文组成。
请根据候选论文及超边其他论文的标题、摘要和无标签结构证据，评估这条论文—超边关联
对论文主题分类的信息传播是否有帮助。你无法核实真实作者身份，因此不要把回答解释为
对真实作者关系的事实判断。不得猜测或输出类别标签，也不得仅因关联原来存在就保留。
probability 为0到1：越高表示这条关联越适合用于分类传播。每个样本只输出一条结果，
原样返回 sample_id，reason 用一句简短中文。"""


def load_official_source(path: Path) -> Tuple[Any, str]:
    """Unpickle only the exact reviewed official file, never arbitrary input."""

    source_hash = core.sha256_file(path)
    if source_hash.lower() != SOURCE_SHA256:
        raise ValueError(
            f"Source SHA-256 differs from the reviewed HyperBERT DBLP-A file: {source_hash}. "
            "Do not unpickle an unverified replacement."
        )
    with path.open("rb") as stream:
        data = pickle.load(stream)
    required = ("x", "y", "title", "abstract", "hyperedge_index")
    if any(not hasattr(data, key) for key in required):
        raise ValueError(f"Official source lacks required fields: {required}")
    n = int(data.y.numel())
    if n != 2591 or len(data.title) != n or len(data.abstract) != n:
        raise ValueError("Unexpected DBLP-A node or text count; refusing to prepare a misaligned run.")
    if data.hyperedge_index.ndim != 2 or data.hyperedge_index.shape[0] != 2:
        raise ValueError("hyperedge_index must have shape [2, incidences].")
    return data, source_hash


def native_hyperedges(incidence: torch.Tensor, num_nodes: int) -> Tuple[List[List[int]], int]:
    """Keep every nonempty author hyperedge from the official PyG object."""

    incidence = incidence.long().cpu()
    if incidence.numel() == 0:
        raise ValueError("DBLP-A has no node-hyperedge incidences.")
    if int(incidence[0].min()) < 0 or int(incidence[0].max()) >= num_nodes:
        raise ValueError("Incidence contains an invalid paper ID.")
    old_ids = sorted(set(map(int, incidence[1].tolist())))
    remap = {old: new for new, old in enumerate(old_ids)}
    members: List[set[int]] = [set() for _ in old_ids]
    for node, edge in incidence.t().tolist():
        members[remap[int(edge)]].add(int(node))
    return [sorted(edge) for edge in members], len(old_ids)


def make_texts(titles: Sequence[Any], abstracts: Sequence[Any]) -> List[str]:
    texts = []
    for title, abstract in zip(titles, abstracts):
        title = " ".join(str(title).split())
        abstract = " ".join(str(abstract).split())
        if not title or not abstract:
            raise ValueError("Every DBLP-A node must have both title and abstract.")
        texts.append(f"Title: {title}\nAbstract: {abstract}")
    return texts


def text_features(
    texts: Sequence[str], max_terms: int, requested_dim: int, seed: int
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Label-free common input features for the proposed method and baselines."""

    if max_terms < 100 or requested_dim < 2:
        raise ValueError("--tfidf-max-features must be >=100 and --feature-dim >=2.")
    vectorizer = TfidfVectorizer(
        max_features=max_terms, min_df=2, sublinear_tf=True,
        stop_words="english", dtype=np.float32,
    )
    sparse = vectorizer.fit_transform(texts)
    dim = min(requested_dim, sparse.shape[0] - 1, sparse.shape[1] - 1)
    if dim < 2:
        raise ValueError("Text vocabulary is too small for SVD.")
    svd = TruncatedSVD(n_components=dim, n_iter=5, random_state=seed)
    dense = Normalizer().fit_transform(svd.fit_transform(sparse)).astype(np.float32)
    features = torch.from_numpy(np.ascontiguousarray(dense))
    if not bool(torch.isfinite(features).all()):
        raise FloatingPointError("Text features contain non-finite values.")
    return features, {
        "pipeline": "TF-IDF(title+abstract, min_df=2, English stopwords) -> TruncatedSVD -> L2",
        "max_terms": max_terms,
        "vocabulary_size": int(sparse.shape[1]),
        "feature_dim": dim,
        "seed": seed,
        "uses_labels": False,
        "fit_scope": "all_nodes_transductive_text_only",
    }


def fixed_stratified_masks(
    labels: torch.Tensor, num_splits: int, seed: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create ten explicit 60/20/20 splits, preserving every rare class."""

    if num_splits <= 0:
        raise ValueError("--num-splits must be positive.")
    y = labels.cpu().numpy()
    n = len(y)
    train = torch.zeros(num_splits, n, dtype=torch.bool)
    val = torch.zeros_like(train)
    test = torch.zeros_like(train)
    outer = StratifiedShuffleSplit(n_splits=num_splits, test_size=0.2, random_state=seed)
    dummy = np.zeros((n, 1), dtype=np.uint8)
    for split, (trainval_idx, test_idx) in enumerate(outer.split(dummy, y)):
        inner = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + split + 1)
        sub_train, sub_val = next(inner.split(dummy[trainval_idx], y[trainval_idx]))
        train[split, trainval_idx[sub_train]] = True
        val[split, trainval_idx[sub_val]] = True
        test[split, test_idx] = True
        if not bool((train[split] | val[split] | test[split]).all()):
            raise RuntimeError(f"Split {split} did not cover all nodes.")
        for mask in (train[split], val[split], test[split]):
            if len(set(y[mask.numpy()])) != len(set(y)):
                raise RuntimeError(f"Split {split} lost a minority class.")
    return train, val, test


def masks_sha256(*masks: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for mask in masks:
        digest.update(mask.to(torch.uint8).contiguous().numpy().tobytes())
    return digest.hexdigest()


def prepare(args: argparse.Namespace) -> None:
    source = Path(args.source).resolve()
    output = Path(args.artifact).resolve()
    tasks_path = Path(args.tasks).resolve()
    if (output.exists() or tasks_path.exists()) and not args.force:
        raise FileExistsError("Prepared outputs already exist. Use --force only for an intentional rebuild.")
    core.set_seed(args.seed)
    data, source_hash = load_official_source(source)
    labels = data.y.long().view(-1).cpu()
    num_classes = int(labels.max().item()) + 1
    if sorted(set(labels.tolist())) != list(range(num_classes)):
        raise ValueError("DBLP-A labels must use contiguous class IDs.")
    texts = make_texts(data.title, data.abstract)
    features, feature_config = text_features(
        texts, args.tfidf_max_features, args.feature_dim, args.seed
    )
    train, val, test = fixed_stratified_masks(labels, args.num_splits, args.seed)
    members, source_hyperedges = native_hyperedges(data.hyperedge_index, len(labels))
    connected_nodes = {node for edge in members for node in edge}
    isolated_nodes = [node for node in range(len(labels)) if node not in connected_nodes]
    # Several DHG-Bench preprocessors infer N from max(incidence_node)+1 and
    # otherwise omit trailing isolated nodes. A singleton self hyperedge for
    # each isolated node retains every official paper without inventing an
    # author relationship. These synthetic edges are never sent to the LLM.
    members.extend([[node] for node in isolated_nodes])
    num_hyperedges = len(members)
    embedding = core.projection_for_retrieval(features, args.candidate_dim, args.seed)
    original_v, original_e = core.flatten_members(members)
    statistics = core.edge_statistics(embedding, members, original_v, original_e)
    candidate_v, candidate_e, candidate_original = core.build_candidate_pairs(
        embedding, members, statistics["centroid"],
        topk=args.candidate_topk, block_size=args.retrieval_block_size,
    )
    keep_candidate = (candidate_e < source_hyperedges) | (candidate_original > 0.5)
    candidate_v = candidate_v[keep_candidate]
    candidate_e = candidate_e[keep_candidate]
    candidate_original = candidate_original[keep_candidate]
    learned, raw, pair_centroids = core.relation_features(
        embedding, candidate_v, candidate_e, candidate_original, statistics
    )
    real_candidate_indices = (candidate_e < source_hyperedges).nonzero(as_tuple=False).view(-1)
    sampled_relative = core.balanced_sample(
        candidate_original[real_candidate_indices], args.llm_budget, args.seed
    )
    sampled = real_candidate_indices[sampled_relative]
    split_hash = masks_sha256(train, val, test)
    identity = {
        "dataset": "hyperbert_dblpa", "source_sha256": source_hash,
        "feature_config": feature_config, "masks_sha256": split_hash,
        "candidate_topk": args.candidate_topk, "candidate_dim": args.candidate_dim,
        "llm_budget": args.llm_budget, "seed": args.seed,
        "max_node_text_chars": args.max_node_text_chars,
        "max_member_text_chars": args.max_member_text_chars,
        "max_member_texts": args.max_member_texts,
        "isolated_node_self_hyperedges": isolated_nodes,
    }
    artifact_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    artifact: Dict[str, Any] = {
        "version": 1, "artifact_id": artifact_id, "dataset": "hyperbert_dblpa",
        "source_path": str(source), "source_sha256": source_hash,
        "source_repository": "https://github.com/AdrianBZG/HyperBERT",
        "features": features, "feature_config": feature_config,
        "source_x_audit": {
            "shape": list(data.x.shape), "mean": float(data.x.float().mean()),
            "std": float(data.x.float().std()), "used_for_training": False,
        },
        "labels": labels, "train_masks": train, "val_masks": val, "test_masks": test,
        "masks_sha256": split_hash, "split_policy": "10 stratified 60/20/20 splits",
        "num_classes": num_classes, "num_nodes": len(labels),
        "num_hyperedges": num_hyperedges, "original_v": original_v,
        "source_nonempty_hyperedges": source_hyperedges,
        "isolated_node_self_hyperedges": isolated_nodes,
        "original_e": original_e, "candidate_v": candidate_v,
        "candidate_e": candidate_e, "candidate_original": candidate_original,
        "relation_features": learned, "sampled_candidate_indices": sampled,
        "relation_feature_names": core.RELATION_FEATURE_NAMES,
        "seed": args.seed, "candidate_topk": args.candidate_topk,
        "text_source": "official HyperBERT DBLP-A title + abstract",
        "text_coverage": {"nodes": len(texts), "with_title": len(texts), "with_abstract": len(texts)},
        "paper_reference_note": (
            "The paper reports 2690 author hyperedges; this official PyG file "
            f"contains {source_hyperedges} distinct nonempty author hyperedge IDs. "
            f"We added {len(isolated_nodes)} singleton self hyperedges for isolated nodes."
        ),
    }
    rows: List[Dict[str, Any]] = []
    for sample_id, candidate_index in enumerate(sampled.tolist()):
        rows.append({
            "artifact_id": artifact_id, "sample_id": sample_id,
            "candidate_index": candidate_index,
            "node_id": int(candidate_v[candidate_index]),
            "hyperedge_id": int(candidate_e[candidate_index]),
            "is_original_incidence": bool(candidate_original[candidate_index] > 0.5),
            "evidence": core.build_evidence(
                candidate_index, candidate_v, candidate_e, raw, pair_centroids,
                members, embedding, texts, args.max_node_text_chars,
                args.max_member_text_chars, args.max_member_texts,
            ),
        })
    output.parent.mkdir(parents=True, exist_ok=True)
    tasks_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, output)
    core.write_jsonl(tasks_path, rows)
    print(json.dumps({
        "artifact_id": artifact_id, "nodes": len(labels), "classes": num_classes,
        "class_counts": torch.bincount(labels).tolist(),
        "source_nonempty_hyperedges": source_hyperedges,
        "isolated_self_hyperedges": len(isolated_nodes),
        "total_hyperedges": num_hyperedges,
        "original_incidence": int(original_v.numel()),
        "candidate_additions": int((candidate_original == 0).sum()),
        "text_feature_dim": int(features.shape[1]), "split0_counts": [
            int(train[0].sum()), int(val[0].sum()), int(test[0].sum())
        ], "llm_tasks": len(rows), "artifact": str(output), "tasks": str(tasks_path),
    }, ensure_ascii=False, indent=2))


def query(args: argparse.Namespace) -> None:
    # Guard resumed paid calls against mixing scores from changed evidence or prompts.
    identity = {
        "tasks_sha256": core.sha256_file(Path(args.tasks)),
        "prompt_sha256": hashlib.sha256(LLM_INSTRUCTIONS.encode("utf-8")).hexdigest(),
    }
    manifest_path = Path(args.results).with_suffix(".manifest.json")
    if manifest_path.is_file():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous != identity:
            raise ValueError("LLM tasks or prompt changed since querying began; refusing to mix scores.")
    elif Path(args.results).exists():
        raise ValueError("LLM results exist without a query manifest; refusing an unsafe resume.")
    else:
        core.json_dump(manifest_path, identity)
    core.LLM_INSTRUCTIONS = LLM_INSTRUCTIONS
    core.query(args)


def training_config(args: argparse.Namespace, count: int) -> Dict[str, Any]:
    return {
        "hidden_channels": args.hidden_channels, "dropout": args.dropout,
        "lr": args.lr, "weight_decay": args.weight_decay,
        "epochs": args.epochs, "patience": args.patience,
        "normalization": args.normalization, "seed": args.seed, "num_splits": count,
    }


def train_hgnn_split(
    artifact: Mapping[str, Any], split: int, args: argparse.Namespace, device: torch.device
) -> Dict[str, Any]:
    """Train unchanged repository HCHA/HGNN, selecting only by validation."""

    core.set_seed(args.seed + split)
    features = artifact["features"].float().to(device)
    labels = artifact["labels"].long().to(device)
    train_mask = artifact["train_masks"][split].bool().to(device)
    val_mask = artifact["val_masks"][split].bool().to(device)
    test_mask = artifact["test_masks"][split].bool().to(device)
    graph = type("GraphData", (), {})()
    graph.x = features
    graph.hyperedge_index = core.original_hyperedge_index(dict(artifact), device)
    model = core.repository_hgnn(
        features.shape[1], args.hidden_channels, int(artifact["num_classes"]),
        args.dropout, args.normalization == "symmetric",
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best = (-float("inf"), -float("inf"))
    best_state = None
    best_epoch = -1
    stale = 0
    started = time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(graph)
        loss = F.cross_entropy(logits[train_mask], labels[train_mask])
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"HGNN split {split} epoch {epoch}: non-finite loss")
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_logits, _ = model(graph)
            metrics = core.classification_metrics(
                val_logits, labels, val_mask, int(artifact["num_classes"])
            )
        score = (metrics["accuracy"], metrics["macro_f1"])
        if score > best:
            best, best_epoch = score, epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if args.patience > 0 and stale >= args.patience:
            break
    if best_state is None:
        raise RuntimeError("HGNN did not produce a validation checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_logits, _ = model(graph)
        test_metrics = core.classification_metrics(
            test_logits, labels, test_mask, int(artifact["num_classes"])
        )
    return {
        "split": split, "seed": args.seed + split, "best_epoch": best_epoch,
        "epochs_ran": epoch + 1, "best_val_accuracy": best[0],
        "best_val_macro_f1": best[1], "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "seconds": time.perf_counter() - started,
    }


def metric_summary(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    return {
        "test_accuracy": core.aggregate(rows, "test_accuracy"),
        "test_macro_f1": core.aggregate(rows, "test_macro_f1"),
    }


def train_baseline(args: argparse.Namespace) -> None:
    artifact = core.load_training_artifact(args.artifact)
    count = core.selected_split_count(artifact, args.num_splits)
    device = core.resolve_device(args.device)
    rows = []
    for split in range(count):
        row = train_hgnn_split(artifact, split, args, device)
        rows.append(row)
        print(f"HGNN split={split} val_acc={row['best_val_accuracy']:.4f} "
              f"test_acc={row['test_accuracy']:.4f}", flush=True)
    payload = {
        "artifact_id": artifact["artifact_id"], "dataset": artifact["dataset"],
        "masks_sha256": artifact["masks_sha256"],
        "method": "untouched_repository_HGNN", "selection_metric": "validation_accuracy_then_macro_f1",
        "training_parameters": training_config(args, count),
        "splits": rows, "aggregate": metric_summary(rows),
    }
    core.json_dump(Path(args.output), payload)
    print(json.dumps(payload["aggregate"], indent=2))


def compare(args: argparse.Namespace) -> None:
    artifact = core.load_training_artifact(args.artifact)
    count = core.selected_split_count(artifact, args.num_splits)
    config = training_config(args, count)
    device = core.resolve_device(args.device)
    sampled, scores, llm = core.load_llm_targets(Path(args.llm_results), artifact)
    if llm["coverage"] < 1.0 and not args.allow_partial_llm:
        raise ValueError("LLM scores are incomplete; finish query or pass --allow-partial-llm explicitly.")
    predicted, student, _ = core.fit_structure_student(
        artifact["relation_features"], sampled, scores,
        alpha=args.ridge_alpha, cv_folds=args.student_cv_folds, seed=args.seed,
    )
    weight, structure = core.build_conservative_incidence_weights(
        artifact["candidate_v"], artifact["candidate_e"], artifact["candidate_original"],
        predicted, int(artifact["num_hyperedges"]),
        topk=args.addition_topk, threshold=args.addition_threshold,
        strength=args.addition_strength, original_threshold=args.original_threshold,
        original_strength=args.original_strength,
        addition_probability_power=args.addition_probability_power,
    )
    synthetic = artifact["candidate_e"] >= int(artifact["source_nonempty_hyperedges"])
    weight[synthetic] = artifact["candidate_original"][synthetic]
    structure["forced_isolated_node_self_hyperedges"] = int(synthetic.sum())
    baseline_path = Path(args.baseline_results)
    if baseline_path.is_file():
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        if (baseline.get("artifact_id") != artifact["artifact_id"]
                or baseline.get("masks_sha256") != artifact["masks_sha256"]
                or baseline.get("training_parameters") != config):
            raise ValueError("Saved HGNN baseline is from different artifact, masks, or training parameters.")
        baseline_rows = baseline["splits"]
    else:
        baseline_rows = [train_hgnn_split(artifact, split, args, device) for split in range(count)]
    proposed_rows = []
    for split in range(count):
        row, _ = accuracy_protocol.train_split(
            artifact, weight, config, split, device, evaluate_test=True, save_checkpoint=False,
        )
        proposed_rows.append(row)
        print(f"proposed split={split} val_acc={row['val_accuracy']:.4f} "
              f"test_acc={row['test_accuracy']:.4f}", flush=True)
    paired = [{
        "split": split,
        "accuracy_delta": proposed_rows[split]["test_accuracy"] - baseline_rows[split]["test_accuracy"],
        "macro_f1_delta": proposed_rows[split]["test_macro_f1"] - baseline_rows[split]["test_macro_f1"],
    } for split in range(count)]
    payload = {
        "artifact_id": artifact["artifact_id"], "dataset": artifact["dataset"],
        "masks_sha256": artifact["masks_sha256"], "text_source": artifact["text_source"],
        "feature_config": artifact["feature_config"],
        "training_protocol": {
            "splits": count, "split_policy": artifact["split_policy"],
            "checkpoint_selection": "validation_accuracy_then_macro_f1",
            "test_usage": "once_after_checkpoint_selection",
            "paper_82_3_percent_directly_comparable": False,
        },
        "training_parameters": config, "llm": llm, "structure_student": student,
        "structure_policy": structure,
        "baseline": {"method": "untouched_repository_HGNN", "splits": baseline_rows,
                     "aggregate": metric_summary(baseline_rows)},
        "proposed": {"method": "LLM_ridge_distilled_HGNN", "splits": proposed_rows,
                     "aggregate": metric_summary(proposed_rows)},
        "paired_delta_proposed_minus_baseline": {
            "splits": paired,
            "aggregate": {
                "accuracy": core.aggregate(paired, "accuracy_delta"),
                "macro_f1": core.aggregate(paired, "macro_f1_delta"),
            },
        },
    }
    core.json_dump(Path(args.output), payload)
    print(json.dumps({
        "baseline": payload["baseline"]["aggregate"],
        "proposed": payload["proposed"]["aggregate"],
        "paired_delta": payload["paired_delta_proposed_minus_baseline"]["aggregate"],
    }, indent=2))


def add_training_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--artifact", default=str(ARTIFACT))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--normalization", choices=("symmetric", "benchmark"), default="symmetric")
    parser.add_argument("--num-splits", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--weight-decay", type=float, default=0.0001)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="Prepare text features, splits, and LLM tasks; no API")
    prep.add_argument("--source", default=str(SOURCE))
    prep.add_argument("--artifact", default=str(ARTIFACT))
    prep.add_argument("--tasks", default=str(TASKS))
    prep.add_argument("--tfidf-max-features", type=int, default=20000)
    prep.add_argument("--feature-dim", type=int, default=256)
    prep.add_argument("--num-splits", type=int, default=10)
    prep.add_argument("--candidate-topk", type=int, default=3)
    prep.add_argument("--candidate-dim", type=int, default=128)
    prep.add_argument("--retrieval-block-size", type=int, default=128)
    prep.add_argument("--llm-budget", type=int, default=400)
    prep.add_argument("--max-node-text-chars", type=int, default=700)
    prep.add_argument("--max-member-text-chars", type=int, default=220)
    prep.add_argument("--max-member-texts", type=int, default=3)
    prep.add_argument("--seed", type=int, default=2026)
    prep.add_argument("--force", action="store_true")
    prep.set_defaults(func=prepare)

    api = sub.add_parser("query", help="Manually call DashScope; resumes completed tasks")
    api.add_argument("--tasks", default=str(TASKS))
    api.add_argument("--results", default=str(LLM_RESULTS))
    api.add_argument("--provider", choices=("dashscope", "openai"), default="dashscope")
    api.add_argument("--model", default=None)
    api.add_argument("--api-key-env", default=None)
    api.add_argument("--base-url", default=None)
    api.add_argument("--batch-size", type=int, default=8)
    api.add_argument("--limit", type=int, default=None)
    api.add_argument("--max-output-tokens", type=int, default=2000)
    api.add_argument("--timeout", type=float, default=120.0)
    api.add_argument("--max-retries", type=int, default=5)
    api.add_argument("--resume", dest="resume", action="store_true", default=True)
    api.add_argument("--no-resume", dest="resume", action="store_false")
    api.set_defaults(func=query)

    base = sub.add_parser("baseline", help="Train unchanged repository HGNN")
    add_training_args(base)
    base.add_argument("--output", default=str(BASELINE))
    base.set_defaults(func=train_baseline)

    comp = sub.add_parser("compare", help="Distil LLM scores, freeze structure, compare on same splits")
    add_training_args(comp)
    comp.add_argument("--output", default=str(COMPARISON))
    comp.add_argument("--baseline-results", default=str(BASELINE))
    comp.add_argument("--llm-results", default=str(LLM_RESULTS))
    comp.add_argument("--allow-partial-llm", action="store_true")
    comp.add_argument("--ridge-alpha", type=float, default=0.1)
    comp.add_argument("--student-cv-folds", type=int, default=5)
    comp.add_argument("--addition-topk", type=int, default=2)
    comp.add_argument("--addition-threshold", type=float, default=0.45)
    comp.add_argument("--addition-strength", type=float, default=1.0)
    comp.add_argument("--original-threshold", type=float, default=0.0)
    comp.add_argument("--original-strength", type=float, default=0.0)
    comp.add_argument("--addition-probability-power", type=float, default=1.0)
    comp.set_defaults(func=compare)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
