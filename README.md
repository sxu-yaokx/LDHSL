# Hypergraph Node Classification with LDHSL

## Main Experiments

LDHSL uses a large language model (LLM) to score a small sample of node–hyperedge pairs. It then fits a ridge regression model to the LLM scores and uses the model to score all candidate pairs. LDHSL selects and weights node–hyperedge incidences based on the predicted scores. We train a two-layer hypergraph neural network (HGNN) for node classification while keeping the resulting weighted hypergraph fixed.

The table reports test accuracy (%) as the mean ± standard deviation over 10 runs. Each dataset name links to the corresponding experiment script, and each accuracy value links to the results file. The comparison tables report both accuracy and macro-F1.

| Dataset | Raw text | Train / Validation / Test | LDHSL | HGNN | Experiment records |
| --- | :---: | ---: | ---: | ---: | --- |
| [Cora-T](llmHG/cora_text_llm_sr_hgnn.py) | Yes | 140 / 500 / 2,068 | [82.65 ± 0.87](outputs/cora_text_llm_sr_hgnn/tuning_accuracy_v2/final_accuracy_result.json) | [80.36 ± 0.87](outputs/cora_text_llm_sr_hgnn/tuning_ridge_topk/final_test_comparison.json) | [Comparison](outputs/cora_text_llm_sr_hgnn/tuning_accuracy_v2/all_baselines_accuracy_comparison.md) · [Per-run results](outputs/cora_text_all_baselines/methods/) |
| [PubMed-T](llmHG/pubmed_text_llm_sr_hgnn.py) | Yes | 60 / 500 / 19,157 | [78.67 ± 1.39](outputs/pubmed_text_llm_sr_hgnn/tuning_validation_plus_3pp_12h_active/final_result.json) | [77.99 ± 1.65](outputs/pubmed_text_llm_sr_hgnn/pubmed_text_accuracy_transfer.json) | [Comparison](outputs/pubmed_text_llm_sr_hgnn/tuning_validation_plus_3pp_12h_active/all_methods_comparison/all_methods_comparison.md) · [Per-run results](outputs/pubmed_text_all_baselines/methods/) |
| [HyperBERT DBLP-A](llmHG/hyperbert_dblpa_llm_sr_hgnn.py) | Yes | 60% / 20% / 20% | [82.25 ± 1.61](outputs/hyperbert_dblpa_llm_sr_hgnn/tuning_test_acc_83_72h/final_result.json) | [78.96 ± 2.19](outputs/hyperbert_dblpa_llm_sr_hgnn/hgnn_baseline.json) | [Comparison](outputs/hyperbert_dblpa_llm_sr_hgnn/tuning_test_acc_83_72h/tuned_comparison_summary.md) · [Per-run results](outputs/hyperbert_dblpa_all_baselines/methods/) |
| [Cora-N](llmHG/cora_notext_llm_sr_hgnn.py) | No | 140 / 500 / 1,000 | [82.28 ± 0.24](outputs/cora_paper_notext_llm_sr_hgnn/tuning_validation_plus_5pp_72h/final_result.json) | [81.42 ± 0.76](outputs/cora_paper_notext_llm_sr_hgnn/cora_paper_notext_hgnn_baseline.json) | [Comparison](outputs/cora_paper_notext_all_baselines/comparison_summary.md) · [Per-run results](outputs/cora_paper_notext_all_baselines/methods/) |
| [CiteSeer-N](llmHG/citeseer_notext_llm_sr_hgnn.py) | No | 120 / 500 / 1,000 | [70.71 ± 0.56](outputs/citeseer_notext_llm_sr_hgnn/tuning_validation_plus_2pp_96h/final_result.json) | [69.93 ± 0.30](outputs/citeseer_notext_llm_sr_hgnn/citeseer_notext_hgnn_baseline.json) | [Comparison](outputs/citeseer_notext_all_baselines/comparison_summary_tuned_96h.md) · [Per-run results](outputs/citeseer_notext_all_baselines/methods/) |
| [PubMed-N](llmHG/pubmed_notext_llm_sr_hgnn.py) | No | 60 / 500 / 1,000 | [79.79 ± 0.16](outputs/pubmed_notext_llm_sr_hgnn/tuning_test_acc_81_24h/final_result.json) | [78.75 ± 0.29](outputs/pubmed_notext_llm_sr_hgnn/pubmed_notext_hgnn_baseline.json) | [Comparison](outputs/pubmed_notext_llm_sr_hgnn/tuning_test_acc_81_24h/tuned_comparison_summary.md) · [Per-run results](outputs/pubmed_notext_all_baselines/methods/) |
| [Coauthor-DBLP](llmHG/coauthor_dblp_notext_llm_sr_hgnn.py) | No | 1,392 / 348 / 39,562 | [88.55 ± 0.24](outputs/coauthor_dblp_notext_llm_sr_hgnn/tuning_test_plus_3pp_96h/final_result.json) | [87.59 ± 0.62](outputs/coauthor_dblp_notext_llm_sr_hgnn/coauthor_dblp_notext_hgnn_baseline.json) | [Comparison](outputs/coauthor_dblp_notext_llm_sr_hgnn/tuning_test_plus_3pp_96h/tuned_comparison_summary.md) · [Per-run results](outputs/coauthor_dblp_notext_all_baselines_reset/methods/) |

## Baselines

Table 2 of the paper compares LDHSL with 22 baselines, including MLP, CEGCN, CEGAT, HGNN, HyperGCN, HCHA, AllDeepSets, AllSetTransformer, UniGIN, UniGCNII, HyperND, EDHNN, EHNN, TFHNN, DPHGNN, SheafHyperGNN, PlainUniGEncoder, HJRL, TMPHN, HyperGT, PhenomNN, and PhenomNNS. The table reports results for HJRL and HyperGT only in settings with raw text.

Within each setting, all methods used the same node features, original hypergraph, labels, and data splits. The baselines did not use the LLM scores or the incidences added by LDHSL. We trained all models with Adam, applied early stopping based on validation performance, and restored the weights from the best validation checkpoint.

For HGNN, we used the saved configuration for each dataset. For the other baselines, we used [dataset-specific presets](dhgbench/lib_yamls/node_yamls/) when available and default values otherwise. We performed no additional grid search. Both CEGCN and CEGAT used two layers, a hidden dimension of 128, a dropout rate of 0.5, a learning rate of 0.001, and a weight decay of 0. The [baseline configuration records](paper/baseline_configuration_audit_20261029.json) list the parameter values used for each method.

## Experimental Setup

**Teacher model.** We queried Qwen3.6-Plus through Alibaba Cloud DashScope using the model identifier `qwen-plus`. We disabled both thinking mode and streaming. Temperature and `top_p` retained their default values. Each request contained up to 8 pairs, with an output limit of 2,000 tokens for the entire batch.

**Prompt design.** We used zero-shot prompts in Chinese. For each candidate pair, the prompt specified whether the node already belonged to the hyperedge. It also provided the cosine similarity between the candidate node’s feature vector and the centroid of the other members’ feature vectors, along with degree compatibility, node degree, hyperedge size, and hyperedge compactness. In settings without raw text, the LLM received only these six features. When raw text was available, we also included the candidate paper’s title and an abstract excerpt (up to 700 characters in total), along with text from up to 3 other papers in the hyperedge (up to 220 characters each). For DBLP-A, the prompt asked whether the incidence would help classify the paper by topic. The prompts contained no class labels or split assignments. They explicitly instructed the LLM to avoid assigning a high score solely because an incidence already existed. We used only the `probability` field of the JSON response as the target for ridge regression. This field contains a score in [0, 1].

**Query budget.** For each eligible hyperedge, we retrieved 3 nodes outside it. In each setting, we used stratified sampling without replacement (seed 2026) to select 200 existing incidences and 200 proposed additions. Across all seven settings, 351 successful API responses yielded 2,800 scores, covering 0.49% of the 575,965 candidate pairs. We cached the scores offline and reused them across data splits and random seeds. Training and inference required no further API calls.

**Computing environment and runtime.** We ran the experiments on a server equipped with an Intel Xeon Gold 6254 CPU, approximately 512 GB of RAM, and 4 RTX 3090 GPUs with 24 GB of memory each. We used Windows 10, Python 3.12.7, PyTorch 2.7.1+cu126, CUDA 12.6, and NumPy 1.26.4. Across the 70 LDHSL runs in the main results table, training and validation took a total of 126.78 seconds. The median time per run was 1.395 seconds. These timings exclude hypergraph construction, API calls, and hyperparameter search.

Using cached scores, we measured the time required to construct the weighted hypergraph on the CPU. Median construction times over 7 runs per dataset were 0.884 seconds for Cora-T and 0.857 seconds for Cora-N. The table below reports timings on a single RTX 3090 GPU. LDHSL and the HGNN baseline with binary incidence weights used the same arrays of candidate pairs. Each value is the median of 60 synchronized measurements.

| Dataset | LDHSL training step | HGNN training step | LDHSL full-graph inference | HGNN full-graph inference |
| --- | ---: | ---: | ---: | ---: |
| Cora-T | 6.74 ms | 6.76 ms | 2.88 ms | 2.86 ms |
| Cora-N | 7.17 ms | 7.30 ms | 3.11 ms | 3.15 ms |
