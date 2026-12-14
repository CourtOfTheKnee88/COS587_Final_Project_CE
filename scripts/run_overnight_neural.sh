#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

mkdir -p logs runs/neural data/cache

echo "========================================"
echo "OVERNIGHT NEURAL EXPERIMENTS"
date
echo "========================================"

echo "Checking prerequisite B3 validation outputs..."

python - <<'PY'
import json
from pathlib import Path

run = Path("runs/neural/b3_llm_val.run")
features = Path("runs/neural/b3_llm_val_features.jsonl")
stats = Path("runs/neural/b3_llm_val_stats.json")

for path in (run, features, stats):
    assert path.is_file(), f"Missing output: {path}"
    assert path.stat().st_size > 0, f"Empty output: {path}"

with features.open() as f:
    rows = [json.loads(line) for line in f if line.strip()]

pairs = {(row["qid"], row["docid"]) for row in rows}
queries = {row["qid"] for row in rows}
judged = sum(row["llm_judged"] is True for row in rows)

assert len(rows) == 40100
assert len(pairs) == 40100
assert len(queries) == 401
assert judged == 8020

print("Validation queries:", len(queries))
print("Candidate features:", len(rows))
print("Judged candidates:", judged)
print("B3 VALIDATION OUTPUT CHECK PASSED.")
PY

echo "========================================"
echo "STARTING B2 FUSION-TRAINING INFERENCE"
date
echo "========================================"

python -u -m scripts.rerank_cross_encoder \
    --corpus data/processed/neural_corpus.jsonl \
    --bm25-run runs/neural/bm25_b4_train.run \
    --output runs/neural/b2_finetuned_b4_train.run \
    --model models/neural/b2_finetuned \
    --tag b2_finetuned \
    --top-k 100 \
    --batch-size 32 \
    --max-pairs 5

echo "Verifying B2 fusion-training output..."

python - <<'PY'
def load_pairs(path):
    pairs = set()

    with open(path) as f:
        for line in f:
            qid, _, docid, rank, score, tag = line.split()

            assert (qid, docid) not in pairs
            pairs.add((qid, docid))

    return pairs

baseline = load_pairs("runs/neural/bm25_b4_train.run")
reranked = load_pairs("runs/neural/b2_finetuned_b4_train.run")

assert len(reranked) == 48000
assert baseline == reranked

print("B2 FUSION-TRAINING OUTPUT CHECK PASSED.")
PY

echo "========================================"
echo "STARTING B3 FUSION-TRAINING INFERENCE"
date
echo "========================================"

python -u -m scripts.rerank_llm \
    --corpus data/processed/neural_corpus.jsonl \
    --bm25-run runs/neural/bm25_b4_train.run \
    --output runs/neural/b3_llm_b4_train.run \
    --features runs/neural/b3_llm_b4_train_features.jsonl \
    --cache data/cache/b3_llm_cache.jsonl \
    --stats runs/neural/b3_llm_b4_train_stats.json \
    --model Qwen/Qwen2.5-3B-Instruct \
    --top-k 100 \
    --judge-top-k 20 \
    --max-query-tokens 1024 \
    --max-candidate-tokens 2048

echo "Verifying B3 fusion-training output..."

python - <<'PY'
import json

path = "runs/neural/b3_llm_b4_train_features.jsonl"

with open(path) as f:
    rows = [json.loads(line) for line in f if line.strip()]

pairs = {(row["qid"], row["docid"]) for row in rows}
queries = {row["qid"] for row in rows}
judged = sum(row["llm_judged"] is True for row in rows)

assert len(rows) == 48000
assert len(pairs) == 48000
assert len(queries) == 480
assert judged == 9600

print("Fusion-training queries:", len(queries))
print("Candidate features:", len(rows))
print("Judged candidates:", judged)
print("B3 FUSION-TRAINING OUTPUT CHECK PASSED.")
PY

echo "========================================"
echo "ALL OVERNIGHT NEURAL EXPERIMENTS COMPLETE"
date
echo "========================================"
