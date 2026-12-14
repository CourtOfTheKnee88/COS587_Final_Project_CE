# COS587_Final_Project_CE

## Task 1

Our goal is to explore and evaluate legal document retrieval technologies that are both effective and reliable. The task investigates the performance of systems that search a set of case laws that support the unseen case law. The goal of the task is to return 'noticed cases' in the given collection to a query. We call a case is 'noticed' to a query if the case is referenced by the query case. In this task, the references are redacted from the query case contents, because our goal is to measure how accurately a machine can capture decision-supporting cases for a given case.

A corpus composed of Federal Court of Canada case laws will be provided. The process of executing the new query cases over the existing cases and generating the experimental runs should be entirely automatic. All query and noticed cases will be provided as a pool. In the training data, we will also disclose which are the noticed cases for each query case. In the test data, only the query cases will be given and the task is to predict which cases should be noticed with respect to each of the test query cases.

There should be no human intervention at any stage, including modifications to your retrieval system motivated by an inspection of the test queries. You won't have access to the test labels before you submit your runs. [Task 1](https://coliee.org/COLIEE2026/tasks/task1)

## Reproducing the Experiments

All commands below should be run from the root of the
repository unless otherwise specified.

### 1. Environment Setup

Our experiments were conducted on Ubuntu 24.04 using
Python 3.8, an Intel Core i7-11700 CPU, 31 GB of RAM,
and an NVIDIA RTX A5000 GPU with 24 GB of memory.

The required Python packages are listed in
`requirements.txt`.

To install the project environment:

```bash
bash scripts/install.sh
conda activate COS587-FINAL
```

If the shared Conda package directory is not writable,
set a user-owned package cache before running the
installation script:

```bash
mkdir -p ~/.conda/pkgs
export CONDA_PKGS_DIRS="$HOME/.conda/pkgs"
bash scripts/install.sh
```

Verify the installation:

```bash
python -m pip check

python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

The neural experiments use PyTorch 2.4.1 with CUDA 12.1.
A compatible NVIDIA GPU is recommended for reproducing
the cross-encoder and LLM experiments.

The pretrained models are downloaded from Hugging Face.
An alternative model cache directory can be configured
using the `HF_HOME` environment variable.

### 2. Dataset Setup

This project uses the COLIEE 2026 Task 1 dataset.

The dataset is not included in the repository and must
be obtained separately. The expected directory structure
is:

```text
data/
  raw/
    task1_train_files_2026/
      cases/
      clean_task1_train_labels_2026.json
    task1_test_files_2026/
    task1_test_no_labels_2026.json
```

The installation script may create a symbolic link to
a shared dataset on the university server. Verify that
`data/raw` points to the correct COLIEE 2026 Task 1
collection before proceeding.

Official test labels should only be made available for
evaluation after the final system settings and rankings
have been fixed.

### 3. Collection Building and Indexing

Build the training collection:

```bash
python scripts/build_collections.py \
    --splits train \
    --workers 8
```

This produces:

- `data/processed/coliee_corpus.jsonl`
- `data/processed/citation_contexts.jsonl`

The processed training collection contains 7,708 cases,
322,575 paragraphs, and 95,314 citation contexts.

The tokenizer can be tested independently:

```bash
python -m src.preprocessing.tokenize \
    "The Court reviewed subsection 72(1) of the Immigration Act."
```

Preprocessing settings are stored in
`config/preprocessing.yaml`.

Build the training paragraph index:

```bash
python -m src.index.index \
    --corpus data/processed/coliee_corpus.jsonl \
    --out data/processed/coliee_index.json
```

The index stores paragraph term frequencies, paragraph
lengths, and case identifiers for BM25 retrieval.

### 4. Query Splits

The original 2,001 labeled training queries are divided
into 1,600 training queries and 401 validation queries.

The training queries are further divided for the neural
experiments:

| Partition     | Queries | Purpose                             |
| ------------- | ------: | ----------------------------------- |
| B2 training   |   1,120 | Cross-encoder fine-tuning           |
| B4 training   |     480 | Fusion model training               |
| Validation    |     401 | Model comparison and early stopping |
| Official test |     400 | Final evaluation                    |

The fixed query IDs are stored in:

- `splits/train_qids.txt`
- `splits/val_qids.txt`
- `splits/b2_train_qids.txt`
- `splits/b4_train_qids.txt`

The neural training partitions are disjoint and use
random seed 59284107.

### 5. BM25 Retrieval and H1

The BM25 implementation supports four query modes:

- `full`: the entire query case.
- `contexts`: citation contexts combined into one query.
- `contexts_sum`: sum of the candidate scores obtained
  from individual citation contexts.
- `contexts_max`: maximum candidate score obtained
  from individual citation contexts.

Each candidate case is scored using paragraph-level
BM25 matching. The optional year filter removes cases
dated more than one year after the query case.

To reproduce parameter tuning on the training split:

```bash
python -m src.common.run \
    --queries train \
    --query-mode contexts_sum \
    --year-filter \
    --tune
```

Our neural experiments use the summed citation-context
BM25 ranking with year filtering as the first stage.

Generate the training and validation candidate rankings:

```bash
mkdir -p runs

for SPLIT in train val; do
    python -m src.common.run \
        --queries "$SPLIT" \
        --query-mode contexts_sum \
        --year-filter \
        --k1 1.5 \
        --b 0.75 \
        --depth 100 \
        --out "runs/bm25_contexts_sum_year_${SPLIT}.run"
done
```

Evaluate the validation baseline:

```bash
python scripts/eval.py \
    --run runs/bm25_contexts_sum_year_val.run \
    --queries val \
    --k 5 \
    --depth 100
```

The same command-line interface can be used to compare
whole-case and citation-context queries, with and
without year filtering.

### 6. Neural Data Preparation

Convert the paragraph-level collection into the
case-level format used by the neural rerankers:

```bash
python -m scripts.adapt_coliee_data \
    --corpus data/processed/coliee_corpus.jsonl \
    --contexts data/processed/citation_contexts.jsonl \
    --labels data/raw/task1_train_files_2026/clean_task1_train_labels_2026.json \
    --output-corpus data/processed/neural_corpus.jsonl \
    --output-qrels data/processed/train_qrels.txt
```

Extract citation placeholder counts from the original
case files:

```bash
python -m scripts.extract_placeholder_counts \
    --raw-dir data/raw/task1_train_files_2026/cases \
    --output data/processed/placeholder_counts.json
```

Create the output directories:

```bash
mkdir -p runs/neural data/training data/cache models/neural
```

### 7. B1: Pretrained Cross-Encoder

B1 uses the pretrained
`cross-encoder/ms-marco-MiniLM-L-6-v2` model.

To reduce computational cost, we select up to five
context-paragraph pairs per candidate using normalized
lexical overlap. The highest cross-encoder score is
used as the candidate's final score.

```bash
python -m scripts.rerank_cross_encoder \
    --corpus data/processed/neural_corpus.jsonl \
    --bm25-run runs/bm25_contexts_sum_year_val.run \
    --output runs/neural/b1_pretrained_val.run \
    --model cross-encoder/ms-marco-MiniLM-L-6-v2 \
    --tag b1_pretrained \
    --top-k 100 \
    --batch-size 32 \
    --max-pairs 5
```

### 8. B2: Fine-Tuned Cross-Encoder

Generate training pairs using the 1,120 B2 training
queries, noticed cases, and BM25 hard negatives:

```bash
python -m scripts.build_training_pairs \
    --corpus data/processed/neural_corpus.jsonl \
    --qrels data/processed/train_qrels.txt \
    --bm25-run runs/bm25_contexts_sum_year_train.run \
    --train-ids splits/b2_train_qids.txt \
    --val-ids splits/val_qids.txt \
    --output data/training/b2_training_pairs.jsonl \
    --num-negatives 4
```

This produced 107,947 training pairs in our experiments.

Fine-tune the pretrained cross-encoder:

```bash
python -m scripts.train_cross_encoder \
    --training-pairs data/training/b2_training_pairs.jsonl \
    --output models/neural/b2_finetuned \
    --model cross-encoder/ms-marco-MiniLM-L-6-v2 \
    --epochs 1 \
    --batch-size 32 \
    --learning-rate 2e-5 \
    --seed 59284107
```

Generate the validation rankings:

```bash
python -m scripts.rerank_cross_encoder \
    --corpus data/processed/neural_corpus.jsonl \
    --bm25-run runs/bm25_contexts_sum_year_val.run \
    --output runs/neural/b2_finetuned_val.run \
    --model models/neural/b2_finetuned \
    --tag b2_finetuned \
    --top-k 100 \
    --batch-size 32 \
    --max-pairs 5
```

### 9. B3: Zero-Shot LLM Judge

B3 uses `Qwen/Qwen2.5-3B-Instruct` to produce binary
relevance judgments for the top 20 BM25 candidates
per query.

The model is run locally without task-specific
fine-tuning or a paid API.

```bash
python -m scripts.rerank_llm \
    --corpus data/processed/neural_corpus.jsonl \
    --bm25-run runs/bm25_contexts_sum_year_val.run \
    --output runs/neural/b3_llm_val.run \
    --features runs/neural/b3_llm_val_features.jsonl \
    --cache data/cache/b3_llm_cache.jsonl \
    --stats runs/neural/b3_llm_val_stats.json \
    --model Qwen/Qwen2.5-3B-Instruct \
    --top-k 100 \
    --judge-top-k 20 \
    --max-query-tokens 1024 \
    --max-candidate-tokens 2048
```

The standalone LLM ranking contains only candidates
with valid judgments. The feature file retains all
BM25 candidates, including those not judged by the LLM.

The cache allows previously generated judgments to be
reused without repeating model inference.

### 10. Evaluating the Neural Rankings

Evaluate B1, B2, and B3 using the same cutoff:

```bash
for RUN in b1_pretrained_val b2_finetuned_val b3_llm_val; do
    python scripts/eval.py \
        --run "runs/neural/${RUN}.run" \
        --queries val \
        --k 5 \
        --depth 100 \
        --compare runs/bm25_contexts_sum_year_val.run \
        --trials 10000 \
        --seed 0
done
```

The evaluation script reports micro precision, recall,
F1, Recall@100, and paired significance tests when a
comparison ranking is supplied.

### 11. B4: Learning-to-Rank Fusion

B4 combines BM25 scores, cross-encoder scores, LLM
judgments, and document features using LightGBM
with the LambdaRank objective.

The fusion model is trained on 480 separate queries
that were not used to fine-tune the cross-encoder.

Extract the fusion training candidates:

    awk 'NR==FNR {ids[$1]=1; next} $1 in ids' splits/b4_train_qids.txt runs/bm25_contexts_sum_year_train.run > runs/neural/bm25_b4_train.run

After completing B2 and B3 validation inference, run:

    bash scripts/run_overnight_neural.sh

This generates the neural features for fusion training.

#### Fusion Features

| Feature                    | Description                      |
| -------------------------- | -------------------------------- |
| bm25_score                 | Original BM25 score              |
| bm25_rank                  | Original BM25 rank               |
| qld_score                  | Reserved feature, unused         |
| cross_encoder_score        | Fine-tuned cross-encoder score   |
| llm_score                  | Binary LLM relevance judgment    |
| llm_judged                 | Whether the candidate was judged |
| llm_valid                  | Whether the judgment was valid   |
| query_length               | Query length in words            |
| document_length            | Candidate length in words        |
| paragraph_count            | Number of candidate paragraphs   |
| query_placeholder_count    | Query citation placeholders      |
| document_placeholder_count | Candidate citation placeholders  |

Missing neural scores are represented as missing values
rather than zero. QLD was not implemented, so its
feature column contains only missing values.

### 12. B5: Feature Ablation

Four fusion configurations are evaluated:

| Configuration    | Cross-Encoder | LLM | Traditional |
| ---------------- | ------------- | --- | ----------- |
| full             | Yes           | Yes | Yes         |
| no_cross_encoder | No            | Yes | Yes         |
| no_llm           | Yes           | No  | Yes         |
| traditional_only | No            | No  | Yes         |

All configurations use the same candidate pools,
query splits, hyperparameters, and random seed.
Excluded features are masked as missing values.

After completing the neural experiments, run:

    bash scripts/run_overnight_fusion.sh

This script constructs features, trains all four
configurations, generates validation rankings,
evaluates results, and performs significance tests.

| LightGBM Parameter    | Value      |
| --------------------- | ---------- |
| Objective             | LambdaRank |
| Maximum iterations    | 200        |
| Learning rate         | 0.05       |
| Number of leaves      | 15         |
| Minimum child samples | 20         |
| Early stopping rounds | 20         |
| CPU threads           | 4          |
| Random seed           | 59284107   |

Early stopping uses validation NDCG@10.

Models are saved under models/fusion_overnight/.
Results are saved under runs/fusion_overnight/.

### 13. Validation Results

Results on 401 validation queries at cutoff five:

| Method                       |    P@5 |    R@5 |   F1@5 | Recall@100 |
| ---------------------------- | -----: | -----: | -----: | ---------: |
| B0: BM25                     | 0.1446 | 0.1729 | 0.1575 |     0.5575 |
| B1: Pretrained cross-encoder | 0.0873 | 0.1044 | 0.0951 |     0.5575 |
| B2: Fine-tuned cross-encoder | 0.0180 | 0.0215 | 0.0196 |     0.5575 |
| B3: Zero-shot LLM judge      | 0.1471 | 0.1759 | 0.1602 |     0.3411 |
| B4: Full fusion              | 0.1531 | 0.1831 | 0.1668 |     0.5575 |

B3 has lower Recall@100 because its standalone
ranking is restricted to valid judgments from the
top 20 BM25 candidates.

#### Ablation Results

| Configuration             |   F1@5 | Recall@100 | NDCG@10 |
| ------------------------- | -----: | ---------: | ------: |
| Full fusion               | 0.1668 |     0.5575 |  0.2705 |
| Without cross-encoder     | 0.1700 |     0.5575 |  0.2675 |
| Without LLM               | 0.1635 |     0.5575 |  0.2678 |
| Traditional features only | 0.1640 |     0.5575 |  0.2684 |

Full fusion improves F1 over BM25 at the nominal
significance threshold of 0.05 (p = 0.0325).

None of the differences between full fusion and the
ablation configurations are statistically significant.
The tests were not adjusted for multiple comparisons,
and validation was also used for fusion early stopping.

Detailed results are available in
runs/fusion_overnight/ablation_results.csv.

### 14. Official Test Evaluation

The official test collection contains 1,848 cases and 400 queries.

Build the test collection and index:

    python scripts/build_collections.py --splits test --workers 8
    python -m src.index.index --corpus data/processed/coliee_test_corpus.jsonl --out data/processed/coliee_test_index.json

Generate the BM25 candidates using frozen parameters:

    python -m src.common.run --queries test --query-mode contexts_sum --k1 1.5 --b 0.75 --depth 100 --year-filter --out runs/bm25_contexts_sum_year_test.run

Adapt the unlabeled test collection:

    python -m scripts.adapt_coliee_data --corpus data/processed/coliee_test_corpus.jsonl --contexts data/processed/citation_contexts_test.jsonl --query-ids data/raw/task1_test_no_labels_2026.json --output-corpus data/processed/neural_test_corpus.jsonl

Extract placeholder counts:

    python -m scripts.extract_placeholder_counts --raw-dir data/raw/task1_test_files_2026 --output data/processed/test_placeholder_counts.json

Generate neural scores and unlabeled fusion features:

    bash scripts/run_final_test_inference.sh

Test relevance judgments are not required for inference.
Final rankings must be frozen before evaluation.

Generate the final ranking using the frozen full fusion model:

```bash
mkdir -p runs/fusion_test

python -m scripts.rerank_fusion \
    --features runs/neural_test/test_fusion_features.jsonl \
    --model artifacts/models/fusion/full/fusion_model.txt \
    --output runs/fusion_test/full.run \
    --tag b4_full_test
```

Record the checksums of the final ranking, baseline ranking,
and fusion model before accessing the test relevance judgments:

```bash
sha256sum \
    runs/fusion_test/full.run \
    runs/bm25_contexts_sum_year_test.run \
    artifacts/models/fusion/full/fusion_model.txt \
    > runs/fusion_test/frozen_rankings.sha256
```

Place the official test relevance judgments at:

    data/raw/task1_test_labels_2026.json

Evaluate the frozen fusion ranking and compare it against
the citation-context BM25 baseline:

```bash
sha256sum -c runs/fusion_test/frozen_rankings.sha256

python scripts/eval.py \
    --run runs/fusion_test/full.run \
    --queries test \
    --k 5 \
    --depth 100 \
    --compare runs/bm25_contexts_sum_year_test.run \
    --trials 10000 \
    --seed 0
```

The cutoff, candidate retrieval parameters, neural models,
and fusion model are fixed before test evaluation.
No parameters are selected using the official test labels.

### 15. Reproducibility Notes

- Experiments used a university Linux server and NVIDIA RTX A5000 GPU.
- The dataset is not distributed with this repository.
- Set COLIEE_DATA_DIR to configure the dataset location.
- Existing data/raw symbolic links are preserved.
- Trained fusion models and metadata are stored in artifacts/models/.
- The cross-encoder checkpoint must be regenerated or transferred separately.
- A SHA-256 checksum identifies the original checkpoint.
- Candidate-level rankings and judgments are retained locally.
- Installation and launcher changes were syntax-checked but not tested end to end in a fresh environment.

## Task Distribution

The following outlines each team member's contributions to the project thus far.

### Courtney

- Developed the collection-building script (`scripts/build_collections.py`) to prepare the COLIEE legal case dataset for processing and retrieval.
- Organized and converted the original legal case documents into a structured collection for indexing.
- Reviewed the tokenizer and indexer implementations, identifying issues and recommending improvements.
- Provided feedback on the organization of paragraph and case identifiers to improve clarity and consistency throughout the indexer.
- Recommended adding case-level statistics to support Task 1's focus on retrieving entire legal cases.
- Identified unnecessary preprocessing functionality and suggested simplifying the tokenizer to better fit the COLIEE dataset.
- Helped improve code organization, maintainability, and consistency through GitHub pull request reviews.
- Researched related work on COLIEE legal case retrieval and contributed to the midpoint review paper.

- Implemented citation-context extraction, French filtering, and case year estimation.
- Implemented BM25 retrieval, citation-context query modes, and year filtering.
- Developed query splits, evaluation metrics, and statistical significance tests.
- Conducted the Hypothesis 1 experiments and official BM25 test evaluation.
- Contributed lexical retrieval methodology, results, figures, and discussion to the final paper.

### Esther

- Implemented and refined the tokenizer (`src/preprocessing/tokenize.py`) for processing legal documents and search queries.
- Created and updated the preprocessing configuration (`config/preprocessing.yaml`) to support configurable tokenization, stopword removal, and stemming.
- Implemented and refined the inverted index (`src/index/index.py`), including term frequencies, paragraph identifiers, and document length statistics.
- Added case-level indexing statistics, including case identifiers, case lengths, total case count, and average case length.
- Addressed code review feedback and updated the tokenizer and indexer to improve functionality and consistency.
- Tested and validated the tokenizer and indexer using sample text, a smaller test collection, and the full COLIEE dataset.
- Contributed to the midpoint review paper, including methodology, implementation details, and preliminary testing results.

- Implemented pretrained cross-encoder reranking and lexical pair selection.
- Developed the COLIEE data adapter and hard-negative training pair generation.
- Fine-tuned and evaluated the cross-encoder.
- Implemented the zero-shot LLM judge, caching, and computational cost tracking.
- Developed citation placeholder extraction and fusion feature construction.
- Implemented LightGBM training, inference, and feature ablation experiments.
- Developed automated experiment workflows and candidate coverage verification.
- Conducted the Hypothesis 2 experiments, error analysis, and statistical comparisons.
- Contributed neural retrieval methodology, results, and discussion to the final paper.

### Collaborative Work

- Discussed retrieval approaches and prioritized COLIEE Task 1 based on the project requirements.
- Collaborated through GitHub pull requests, code reviews, and implementation revisions.
- Worked on project documentation and midpoint review materials.

- Integrated the lexical and neural retrieval pipelines.
- Maintained consistent experimental settings and evaluation metrics.
- Collaborated on the final paper and reproducibility documentation.

## AI Usage Disclosure

### Esther Greene

**Tool used:** OpenAI ChatGPT

- Research planning and experimental design.
- Code generation (mostly for overnight run scripts), implementation, and debugging.
- Used for grammar and spell check for paper writing as well as format for tables and such.

AI-generated code was reviewed and tested. All reported results
were obtained through actual experiments.

### Courtney Jackson

**Tool used:** Claude Opus 5.5

- Helped research preprocesing pipeline
- Helped research model implementation
- Used to help modify code and create some scripts as well as debugging
- Was a review tool for spell checking, grammer, writing follow, formatting figures and tables.

The AI-generated code and modifications were all throughly reviewed and tested. No results were
Ai creations, data was all obtained through experiments.
