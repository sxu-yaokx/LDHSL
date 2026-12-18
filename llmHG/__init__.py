# -*- coding: utf-8 -*-
"""
llmHG：DHG-Bench-LLM 中超图节点 LLM 预处理与嵌入产出。

数据目录（均在 ``llmHG/data/`` 下）::

    dataset/{cora,pubmed}/title.npy, abstract.npy
    property/{dataset}_one_hop.npy, {dataset}_topo.npy
    response/{setting}/{dataset}/question*.csv, answer_*.csv
    text_emb/{dataset}/title[_abstract]_{llm}_{enc}_{dim}.pt

超图结构仍由 DHG-Bench（``trad_data`` / ``pyg_data``）提供；本包负责文本增强流水线。
"""

from llmHG.loader import load_emb_data_file, load_text_emb, parse_emb_filename, resolve_emb_data_path

load_dhg_hypergraph_emb = load_text_emb

__all__ = [
    "load_emb_data_file",
    "load_text_emb",
    "load_dhg_hypergraph_emb",
    "parse_emb_filename",
    "resolve_emb_data_path",
]
