
#!/usr/bin/env bash

set -euo pipefail

cd "$HOME/COS587_Final_Project_CE"

export HF_HOME="$HOME/netstore1/huggingface"
export PYTHONUNBUFFERED=1

OUT="runs/neural_test"
CORPUS="data/processed/neural_test_corpus.jsonl"
BASELINE="runs/bm25_contexts_sum_year_test.run"

mkdir -p "$OUT" logs data/cache

echo "========================================"
echo "FINAL TEST NEURAL INFERENCE"
date
echo "========================================"

# Record frozen model and input checksums.

sha256sum \
    "$CORPUS" \
    "$BASELINE" \
    data/processed/test_placeholder_counts.json \
    models/neural/b2_finetuned/model.safetensors \
    models/fusion_overnight/full/fusion_model.txt \
    models/fusion_overnight/no_cross_encoder/fusion_model.txt \
    > "$OUT/frozen_inputs.sha256"

# ----------------------------------------
# 1. Frozen cross-encoder inference
# ----------------------------------------

echo "STARTING B2 TEST INFERENCE"
date

python -u -m scripts.rerank_cross_encoder \
    --corpus "$CORPUS" \
    --bm25-run "$BASELINE" \
    --output "$OUT/b2_finetuned_test.run" \
    --model models/neural/b2_finetuned \
    --tag b2_finetuned \
    --top-k 100 \
    --batch-size 32 \
    --max-pairs 5

# ----------------------------------------
# 2. Verify cross-encoder output
# ----------------------------------------

python - <<'PY'
import math

def load_pairs(path):
    pairs = set()

    with open(path) as f:
        for line in f:
            qid, _, docid, rank, score, tag = line.split()

            key = (qid, docid)

            assert key not in pairs
            assert math.isfinite(float(score))

            pairs.add(key)

    return pairs

baseline = load_pairs(
    "runs/bm25_contexts_sum_year_test.run"
)

reranked = load_pairs(
    "runs/neural_test/b2_finetuned_test.run"
)

assert len(baseline) == 39893
assert baseline == reranked

print("B2 TEST OUTPUT VERIFICATION PASSED")
PY

# ----------------------------------------
# 3. Frozen LLM inference
# ----------------------------------------

echo "STARTING B3 TEST INFERENCE"
date

python -u -m scripts.rerank_llm \
    --corpus "$CORPUS" \
    --bm25-run "$BASELINE" \
    --output "$OUT/b3_llm_test.run" \
    --features "$OUT/b3_llm_test_features.jsonl" \
    --cache data/cache/b3_llm_test_cache.jsonl \
    --stats "$OUT/b3_llm_test_stats.json" \
    --model Qwen/Qwen2.5-3B-Instruct \
    --top-k 100 \
    --judge-top-k 20 \
    --max-query-tokens 1024 \
    --max-candidate-tokens 2048

# ----------------------------------------
# 4. Verify LLM output
# ----------------------------------------

python - <<'PY'
import json
import math

baseline = {}

with open("runs/bm25_contexts_sum_year_test.run") as f:
    for line in f:
        qid, _, docid, rank, score, tag = line.split()
        baseline[(qid, docid)] = (int(rank), float(score))

with open("runs/neural_test/b3_llm_test_features.jsonl") as f:
    rows = [json.loads(line) for line in f if line.strip()]

pairs = {(r["qid"], r["docid"]) for r in rows}
queries = {r["qid"] for r in rows}

assert len(rows) == len(pairs) == 39893
assert pairs == set(baseline)
assert len(queries) == 400

valid_scores = {}

for row in rows:
    key = (row["qid"], row["docid"])
    rank, score = baseline[key]

    assert row["bm25_rank"] == rank
    assert math.isclose(row["bm25_score"], score)
    assert row["llm_judged"] == (rank <= 20)

    if row["llm_judged"] and row["llm_valid"]:
        assert row["llm_score"] in (0, 1)
        valid_scores[key] = row["llm_score"]
    else:
        assert row["llm_score"] is None

judged = sum(r["llm_judged"] is True for r in rows)

assert judged == 8000
assert valid_scores

run_scores = {}

with open("runs/neural_test/b3_llm_test.run") as f:
    for line in f:
        qid, _, docid, rank, score, tag = line.split()
        key = (qid, docid)

        assert key not in run_scores

        run_scores[key] = float(score)

assert run_scores == valid_scores

print("Test queries:", len(queries))
print("Candidate features:", len(rows))
print("Judged candidates:", judged)
print("Valid responses:", len(valid_scores))
print("Invalid responses:", judged - len(valid_scores))

print("B3 TEST OUTPUT VERIFICATION PASSED")
PY

# ----------------------------------------
# 5. Build unlabeled fusion features
# ----------------------------------------

echo "BUILDING TEST FUSION FEATURES"
date

python -u -m scripts.build_fusion_features \
    --corpus "$CORPUS" \
    --bm25-run "$BASELINE" \
    --cross-encoder-run "$OUT/b2_finetuned_test.run" \
    --llm-features "$OUT/b3_llm_test_features.jsonl" \
    --placeholder-counts data/processed/test_placeholder_counts.json \
    --output "$OUT/test_fusion_features.jsonl" \
    --top-k 100

# ----------------------------------------
# 6. Verify unlabeled fusion features
# ----------------------------------------

python - <<'PY'
import json
import math

from scripts.build_fusion_features import FEATURE_COLUMNS

with open("runs/neural_test/test_fusion_features.jsonl") as f:
    rows = [json.loads(line) for line in f if line.strip()]

pairs = {(r["qid"], r["docid"]) for r in rows}

baseline = set()

with open("runs/bm25_contexts_sum_year_test.run") as f:
    for line in f:
        qid, _, docid, rank, score, tag = line.split()
        baseline.add((qid, docid))

assert len(rows) == len(pairs) == 39893
assert pairs == baseline

for row in rows:
    assert "label" not in row
    assert row["cross_encoder_score"] is not None
    assert row["qld_score"] is None

    for feature in FEATURE_COLUMNS:
        assert feature in row

        if row[feature] is not None:
            assert math.isfinite(float(row[feature]))

print("Test feature rows:", len(rows))
print("Queries:", len({r["qid"] for r in rows}))
print("Relevance labels: NOT LOADED")

print("TEST FUSION FEATURE VERIFICATION PASSED")
PY

sha256sum -c "$OUT/frozen_inputs.sha256"

echo "========================================"
echo "ALL FINAL TEST INFERENCE COMPLETE"
date
echo "========================================"
