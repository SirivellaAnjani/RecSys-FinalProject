# Conversational Movie Recommendation Systems Using the INSPIRED Dataset

A comparative study of four recommendation approaches — semantic retrieval, keyword-based RAG, hybrid LLM-RAG-Transformer, and fine-tuned BERT — for generating movie recommendations from multi-turn dialog context.

**Authors:** Anjani Sirivella, Aanisha Newaz

## Overview

This project explores how different retrieval and generation strategies perform when recommending movies based on natural conversation. Using the [INSPIRED](https://aclanthology.org/2020.emnlp-main.654/) (INteractive System for Personalized movie REcommendations through Dialog) dataset, we implement and evaluate four progressively complex pipelines and measure Hit@K, NDCG@K, MRR@K, and Recall@K on 94 test dialogs.

## Approaches

| # | Method | Key Idea |
|---|--------|----------|
| 1 | **Pure Semantic Retrieval** | SentenceTransformer (`all-MiniLM-L6-v2`) embeds conversations and movie metadata; Llama 3.2:1b selects from nearest neighbors |
| 2 | **Keyword-Based RAG Baseline** | Term overlap, bigram matching, and exact-phrase boosting over movie titles/genres — no neural embeddings |
| 3 | **Hybrid LLM-RAG-Transformer** | Retrieve top-50 candidates via sentence embeddings → Llama 3.2:1b re-ranks to top-10 |
| 4 | **Fine-Tuned BERT Classifier** | 118.5M-param BERT with a sigmoid head over all 16,764 movies, trained with negative sampling |

## Results

| Metric | Baseline LLM-RAG | Hybrid LLM-RAG-Transformer |
|--------|------------------:|----------------------------:|
| Hit@10 | 0.277 | **0.319** |
| NDCG@10 | **0.125** | 0.125 |
| MRR@10 | **0.167** | 0.162 |
| Recall@10 | 0.151 | **0.172** |
| Avg time / dialog | 73.3 s | **18.3 s** |

The hybrid approach improved Hit@10 by 15% and Recall@10 by 14% while running ~4× faster. The fine-tuned BERT model collapsed to popularity bias (Hit@10 = 0.0 throughout training), producing identical predictions regardless of input.

## Repository Structure

```
RecSys-FinalProject/
├── Final Project Report_Anjani_Aanisha.pdf   # Full academic report
└── Transformer-LLM/
    ├── data_loader.py                        # Dataset loading & preprocessing utilities
    ├── 0-1-Data_Exploration.ipynb            # EDA: schema, distributions, missing values
    ├── 0-2-Data_Preprocessing.ipynb          # Deduplication (17,869 → 16,764 movies), ID mappings
    ├── 1-Pure_Transformer.ipynb              # Semantic retrieval + LLM generation
    ├── 2-Baseline_LLM_RAG_Keyword.ipynb      # Keyword & semantic RAG baselines
    ├── 3-LLM_RAG_Transformer.ipynb           # Hybrid retrieval + LLM re-ranking
    ├── 4-Transformer_Training_Features.ipynb  # BERT classifier training & evaluation
    ├── final_figures/                        # Evaluation plots (metrics comparisons, distributions)
    └── final_results/                        # CSV/JSON/XLSX result files
```

## Dataset

**INSPIRED** — a conversational movie recommendation dataset containing multi-turn dialogs between a recommender and a seeker.

- **Movie database:** 16,764 unique titles (after deduplication) with 30 attributes including genre, plot, ratings, and YouTube trailer metadata
- **Dialog splits:** 759 training dialogs, 94 test dialogs
- **Temporal range:** 1888–2020 (concentrated in the 2010s)

The dataset is not included in this repository. See the [INSPIRED paper](https://aclanthology.org/2020.emnlp-main.654/) for access.

## Setup

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/) running locally with the `llama3.2:1b` model pulled

### Installation

```bash
git clone https://github.com/SirivellaAnjani/RecSys-FinalProject.git
cd RecSys-FinalProject
pip install pandas numpy matplotlib seaborn torch transformers sentence-transformers llama-index tqdm
```

```bash
ollama pull llama3.2:1b
```

### Running

Open the notebooks in order inside `Transformer-LLM/`:

1. `0-1-Data_Exploration.ipynb` — explore the raw dataset
2. `0-2-Data_Preprocessing.ipynb` — deduplicate and generate ID mappings
3. `1-Pure_Transformer.ipynb` — run pure semantic retrieval
4. `2-Baseline_LLM_RAG_Keyword.ipynb` — run keyword and semantic RAG baselines
5. `3-LLM_RAG_Transformer.ipynb` — run the hybrid pipeline
6. `4-Transformer_Training_Features.ipynb` — train and evaluate the BERT classifier

Place the INSPIRED dataset files under `Transformer-LLM/data/raw/` before running.

## Evaluation Metrics

- **Hit@K** — fraction of dialogs where at least one ground-truth movie appears in the top-K
- **NDCG@K** — normalized discounted cumulative gain measuring ranking quality
- **MRR@K** — mean reciprocal rank of the first correct recommendation
- **Recall@K** — fraction of ground-truth movies retrieved in the top-K

## License

This project was developed as an academic final project. See the repository for license details.
