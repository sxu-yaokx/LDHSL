# -*- coding: utf-8 -*-
"""
加载 ``llmHG/data/text_emb`` 下由 ``encode_text.py`` 保存的节点嵌入张量。

文件名规则::

    title[_abstract]_{llm}_{enc_full}_{dim}[_wo_neigh].pt
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from llmHG.paths import (
    TEXT_EMB_ROOT,
    TEXT_PREFIX_TO_SETTING,
    text_emb_dir,
)


def parse_emb_filename(name: str) -> dict[str, Any]:
    """
    从 embedding 文件名解析元数据。

    格式 ``title[_abstract]_{llm}_{enc}_{dim}[_wo_neigh].pt``。
    """
    stem = Path(name).name
    if stem.endswith(".pt"):
        stem = stem[:-3]

    wo_neigh = False
    if stem.endswith("_wo_neigh"):
        wo_neigh = True
        stem = stem[: -len("_wo_neigh")]

    parts = stem.split("_")
    if len(parts) < 4:
        raise ValueError(
            f"Invalid embedding filename: {name!r}. "
            "Expected title[_abstract]_<llm>_<enc>_<dim>.pt"
        )

    dim_str = parts[-1]
    if not dim_str.isdigit():
        raise ValueError(f"Invalid embedding dim in filename: {name!r}")

    enc_model = parts[-2]
    llm_model = parts[-3]
    text_prefix = "_".join(parts[:-3])

    setting = TEXT_PREFIX_TO_SETTING.get(text_prefix)
    if setting is None:
        raise ValueError(f"Unknown text prefix {text_prefix!r} in {name!r}")

    return {
        "text_prefix": text_prefix,
        "setting": setting,
        "llm_model": llm_model,
        "enc_model": enc_model,
        "dim": int(dim_str),
        "wo_neigh": wo_neigh,
    }


def resolve_emb_data_path(
    use_emb_data: str,
    dataset: str | None = None,
    emb_root: str | Path | None = None,
) -> Path:
    """
    将 ``--use_emb_data`` 解析为 embedding 文件的绝对路径。

    查找顺序：绝对/相对已有路径 → ``llmHG/data/text_emb/{dataset}/`` → 扫描 ``text_emb/*/{filename}``。
    """
    path = Path(use_emb_data)
    if path.is_file():
        return path.resolve()

    filename = path.name
    roots: list[Path] = []
    if emb_root is not None:
        roots.append(Path(emb_root))
    if dataset is not None:
        roots.append(text_emb_dir(dataset))
    roots.append(TEXT_EMB_ROOT)

    seen: set[Path] = set()
    for root in roots:
        root = root.resolve()
        if root in seen:
            continue
        seen.add(root)
        candidate = root / filename
        if candidate.is_file():
            return candidate.resolve()
        if root.name == dataset or root == TEXT_EMB_ROOT.resolve():
            continue

    for sub in TEXT_EMB_ROOT.glob("*"):
        if sub.is_dir():
            candidate = sub / filename
            if candidate.is_file():
                return candidate.resolve()

    searched = ", ".join(str(r / filename) for r in roots)
    raise FileNotFoundError(f"Embedding file not found: {filename} (searched: {searched})")


def load_emb_data_file(path: str | Path) -> torch.Tensor:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Embedding file not found: {path}")
    x = torch.load(str(path), map_location="cpu")
    if not torch.is_tensor(x):
        raise TypeError(f"期望 torch.Tensor，实际为 {type(x)}")
    return x.to(torch.float32)


def load_text_emb(
    *,
    dataset: str,
    setting: str,
    llm_model: str,
    enc_model: str,
    dim: int,
    wo_neigh: bool = False,
) -> torch.Tensor:
    """按参数构造文件名并加载 embedding。"""
    from llmHG.paths import build_emb_filename

    fname = build_emb_filename(
        setting=setting,
        llm_model=llm_model,
        enc_model=enc_model,
        dim=dim,
        wo_neigh=wo_neigh,
    )
    path = text_emb_dir(dataset) / fname
    return load_emb_data_file(path)


# 向后兼容旧名
load_dhg_hypergraph_emb = load_text_emb
