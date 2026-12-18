# -*- coding: utf-8 -*-
"""llmHG 统一数据路径与 embedding 文件名约定。"""
from __future__ import annotations

from pathlib import Path

LLMHG_DIR = Path(__file__).resolve().parent
DATA_DIR = LLMHG_DIR / "data"
DATASET_DIR = DATA_DIR / "dataset"
PROPERTY_DIR = DATA_DIR / "property"
RESPONSE_ROOT = DATA_DIR / "response"
TEXT_EMB_ROOT = DATA_DIR / "text_emb"

CITATION_DATASETS = frozenset({"cora", "pubmed"})

# 短别名 -> 写入文件名时使用的完整模型名（``/`` 替换为 ``-``）
ENC_MODEL_FILENAME_TAGS: dict[str, str] = {
    "albert": "paraphrase-albert-small-v2",
    "roberta": "all-distilroberta-v1",
    "minilm": "all-MiniLM-L12-v2",
    "mpnet": "all-mpnet-base-v2",
    "qwen3": "Qwen-Qwen3-Embedding-0.6B",
    "openai-3-large": "text-embedding-3-large",
    "jina-v3": "jinaai-jina-embeddings-v3",
}

SETTING_TEXT_PREFIX = {
    "text_limit": "title",
    "text_rich": "title_abstract",
    "text_free": "none",
}

TEXT_PREFIX_TO_SETTING = {v: k for k, v in SETTING_TEXT_PREFIX.items()}

TRAD_SUBDIR = {
    "cora": "cocitation/cora",
    "pubmed": "cocitation/pubmed",
}


def trad_subdir(dataset: str) -> str:
    if dataset not in TRAD_SUBDIR:
        raise ValueError(f"Unsupported dataset for trad hypergraph I/O: {dataset}")
    return TRAD_SUBDIR[dataset]


def dataset_text_dir(dataset: str) -> Path:
    return DATASET_DIR / dataset


def property_one_hop_path(dataset: str) -> Path:
    return PROPERTY_DIR / f"{dataset}_one_hop.npy"


def property_topo_path(dataset: str) -> Path:
    return PROPERTY_DIR / f"{dataset}_topo.npy"


def response_dir(setting: str, dataset: str) -> Path:
    return RESPONSE_ROOT / setting / dataset


def text_emb_dir(dataset: str) -> Path:
    return TEXT_EMB_ROOT / dataset


def enc_model_filename_tag(enc_model: str) -> str:
    """返回 embedding 文件名中的 encoder 段（完整模型名，文件名安全）。"""
    tag = ENC_MODEL_FILENAME_TAGS.get(enc_model, enc_model)
    return tag.replace("/", "-").replace("\\", "-")


def text_prefix_for_setting(setting: str) -> str:
    if setting not in SETTING_TEXT_PREFIX:
        raise ValueError(f"Unknown setting: {setting}")
    return SETTING_TEXT_PREFIX[setting]


def build_emb_filename(
    *,
    setting: str,
    llm_model: str,
    enc_model: str,
    dim: int,
    wo_neigh: bool = False,
) -> str:
    """
    构造 embedding 文件名::

        title[_abstract]_{llm}_{enc_full}_{dim}[_wo_neigh].pt
    """
    prefix = text_prefix_for_setting(setting)
    enc_tag = enc_model_filename_tag(enc_model)
    name = f"{prefix}_{llm_model}_{enc_tag}_{dim}"
    if wo_neigh:
        name += "_wo_neigh"
    return f"{name}.pt"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
