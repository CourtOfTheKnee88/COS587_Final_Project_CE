
#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4

OUT="runs/fusion_overnight"
DATA="data/fusion_overnight"
MODELS="models/fusion_overnight"

BASELINE="runs/bm25_contexts_sum_year_val.run"
QRELS="data/processed/train_qrels.txt"

mkdir -p "$OUT" "$DATA" "$MODELS" logs

echo "========================================"
echo "OVERNIGHT FUSION AND ABLATION EXPERIMENTS"
date
echo "========================================"

# ----------------------------------------
# 1. Check prerequisite experiment outputs
# ----------------------------------------

echo "Checking prerequisite neural experiment outputs..."
date

# ----------------------------------------
# 2. Verify neural outputs
# ----------------------------------------

echo "Verifying neural experiment outputs..."

python - <<'PY'
import json
import math
from collections import Counter
from pathlib import Path

def load_run(path):
    rows = {}

    with open(path) as f:
        for line in f:
            qid, _, docid, rank, score, tag = line.split()
            key = (qid, docid)

            assert key not in rows, f"Duplicate: {key}"
            assert math.isfinite(float(score)), path

            rows[key] = (int(rank), float(score))

    return rows

experiments = [
    (
        "val",
        "runs/bm25_contexts_sum_year_val.run",
        "runs/neural/b2_finetuned_val.run",
        401,
        40100
    ),
    (
        "b4_train",
        "runs/neural/bm25_b4_train.run",
        "runs/neural/b2_finetuned_b4_train.run",
        480,
        48000
    )
]

for split, baseline_path, ce_path, nq, nr in experiments:
    baseline = load_run(baseline_path)
    ce = load_run(ce_path)

    assert len(baseline) == nr
    assert set(baseline) == set(ce)

    counts = Counter(qid for qid, docid in baseline)

    assert len(counts) == nq
    assert set(counts.values()) == {100}

    feature_path = (
        f"runs/neural/b3_llm_{split}_features.jsonl"
    )

    with open(feature_path) as f:
        rows = [json.loads(line) for line in f if line.strip()]

    keys = {(r["qid"], r["docid"]) for r in rows}

    assert len(rows) == nr
    assert len(keys) == nr
    assert keys == set(baseline)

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
    valid = len(valid_scores)

    assert judged == nq * 20
    assert valid > 0

    llm_run = load_run(
        f"runs/neural/b3_llm_{split}.run"
    )

    assert set(llm_run) == set(valid_scores)

    for key, (_, score) in llm_run.items():
        assert score == valid_scores[key]

    stats_path = Path(
        f"runs/neural/b3_llm_{split}_stats.json"
    )

    stats = json.loads(stats_path.read_text())

    print(f"\n{split}: VERIFIED")
    print("Queries:", nq)
    print("Candidates:", nr)
    print("Judged:", judged)
    print("Valid:", valid)
    print("Invalid:", judged - valid)
    print("YES:", sum(valid_scores.values()))
    print("NO:", valid - sum(valid_scores.values()))
    print("LLM statistics:")
    print(json.dumps(stats, indent=2))

print("\nALL NEURAL OUTPUT CHECKS PASSED")
PY

# ----------------------------------------
# 3. Evaluate B3
# ----------------------------------------

echo "Evaluating standalone LLM judge..."

python scripts/eval.py \
    --run runs/neural/b3_llm_val.run \
    --queries val \
    --k 5 \
    --depth 100 \
    --compare "$BASELINE" \
    --trials 10000 \
    --seed 0 \
    | tee "$OUT/b3_top5_evaluation.txt"

awk '$5 == 1' runs/neural/b3_llm_val.run \
    > "$OUT/b3_yes_only_val.run"

python scripts/eval.py \
    --run "$OUT/b3_yes_only_val.run" \
    --queries val \
    --k 20 \
    --depth 100 \
    | tee "$OUT/b3_yes_only_evaluation.txt"

# ----------------------------------------
# 4. Build fusion features
# ----------------------------------------

echo "Building fusion training features..."

python -u -m scripts.build_fusion_features \
    --corpus data/processed/neural_corpus.jsonl \
    --bm25-run runs/neural/bm25_b4_train.run \
    --cross-encoder-run runs/neural/b2_finetuned_b4_train.run \
    --llm-features runs/neural/b3_llm_b4_train_features.jsonl \
    --placeholder-counts data/processed/placeholder_counts.json \
    --qrels "$QRELS" \
    --output "$DATA/train_features.jsonl" \
    --top-k 100

echo "Building fusion validation features..."

python -u -m scripts.build_fusion_features \
    --corpus data/processed/neural_corpus.jsonl \
    --bm25-run "$BASELINE" \
    --cross-encoder-run runs/neural/b2_finetuned_val.run \
    --llm-features runs/neural/b3_llm_val_features.jsonl \
    --placeholder-counts data/processed/placeholder_counts.json \
    --qrels "$QRELS" \
    --output "$DATA/val_features.jsonl" \
    --top-k 100

# ----------------------------------------
# 5. Verify and prepare ablation features
# ----------------------------------------

python - <<'PY'
import json
import math
from pathlib import Path
from collections import Counter

from scripts.ablation_config import ABLATION_CONFIGS
from scripts.build_fusion_features import FEATURE_COLUMNS

root = Path("data/fusion_overnight")

def load_rows(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]

train = load_rows(root / "train_features.jsonl")
val = load_rows(root / "val_features.jsonl")

assert len(train) == 48000
assert len(val) == 40100

train_ids = {r["qid"] for r in train}
val_ids = {r["qid"] for r in val}

expected_train = set(
    Path("splits/b4_train_qids.txt").read_text().split()
)
expected_val = set(
    Path("splits/val_qids.txt").read_text().split()
)

assert train_ids == expected_train
assert val_ids == expected_val
assert not train_ids & val_ids

for name, rows in [("train", train), ("val", val)]:
    keys = {(r["qid"], r["docid"]) for r in rows}
    assert len(keys) == len(rows)

    counts = Counter(r["qid"] for r in rows)
    assert set(counts.values()) == {100}

    for row in rows:
        assert row["label"] in (0, 1)

        for feature in FEATURE_COLUMNS:
            assert feature in row

            value = row[feature]
            if value is not None:
                assert math.isfinite(float(value))

        assert row["cross_encoder_score"] is not None
        assert row["qld_score"] is None

    print(f"\n{name}: {len(rows)} rows")
    print("Positive labels:", sum(r["label"] for r in rows))

    for feature in FEATURE_COLUMNS:
        missing = sum(r[feature] is None for r in rows)
        print(f"{feature}: {missing} missing")

for config, excluded in ABLATION_CONFIGS.items():
    folder = root / config
    folder.mkdir(parents=True, exist_ok=True)

    with (folder / "all_features.jsonl").open("w") as f:
        for row in train + val:
            record = dict(row)

            for feature in excluded:
                record[feature] = None

            f.write(json.dumps(record, allow_nan=False) + "\n")

    with (folder / "val_inference.jsonl").open("w") as f:
        for row in val:
            record = dict(row)
            record.pop("label", None)

            for feature in excluded:
                record[feature] = None

            f.write(json.dumps(record, allow_nan=False) + "\n")

    print(f"Prepared configuration: {config}")

print("\nALL FUSION FEATURE CHECKS PASSED")
PY

# ----------------------------------------
# 6. Train B4 and B5 models
# ----------------------------------------

for CONFIG in full no_cross_encoder no_llm traditional_only
do
    echo "========================================"
    echo "TRAINING CONFIGURATION: $CONFIG"
    date
    echo "========================================"

    python -u -m scripts.prepare_fusion_data \
        --features "$DATA/$CONFIG/all_features.jsonl" \
        --train-ids splits/b4_train_qids.txt \
        --val-ids splits/val_qids.txt \
        --output-dir "$DATA/$CONFIG/prepared"

    python -u -m scripts.train_fusion \
        --data-dir "$DATA/$CONFIG/prepared" \
        --output-dir "$MODELS/$CONFIG" \
        --n-estimators 200 \
        --learning-rate 0.05 \
        --num-leaves 15 \
        --min-child-samples 20 \
        --early-stopping-rounds 20 \
        --n-jobs 4 \
        --seed 59284107

    python -u -m scripts.rerank_fusion \
        --features "$DATA/$CONFIG/val_inference.jsonl" \
        --model "$MODELS/$CONFIG/fusion_model.txt" \
        --output "$OUT/$CONFIG.run" \
        --tag "b4_$CONFIG"

    python scripts/eval.py \
        --run "$OUT/$CONFIG.run" \
        --queries val \
        --k 5 \
        --depth 100 \
        | tee "$OUT/${CONFIG}_evaluation.txt"

done

# ----------------------------------------
# 7. Verify fused candidate pools
# ----------------------------------------

python - <<'PY'
import math

def pairs(path):
    result = set()

    with open(path) as f:
        for line in f:
            qid, _, docid, rank, score, tag = line.split()
            key = (qid, docid)

            assert key not in result
            assert math.isfinite(float(score))

            result.add(key)

    return result

baseline = pairs("runs/bm25_contexts_sum_year_val.run")

for config in [
    "full",
    "no_cross_encoder",
    "no_llm",
    "traditional_only"
]:
    result = pairs(f"runs/fusion_overnight/{config}.run")

    assert len(result) == 40100
    assert result == baseline

    print(f"VERIFIED: {config}")

print("ALL FUSION CANDIDATE POOLS MATCH")
PY

# ----------------------------------------
# 8. Evaluate ablations
# ----------------------------------------

python -u -m scripts.evaluate_ablation \
    --run-dir "$OUT" \
    --qrels "$QRELS" \
    --query-ids splits/val_qids.txt \
    --output "$OUT/ablation_results.csv" \
    --cutoff 5

# ----------------------------------------
# 9. Statistical significance tests
# ----------------------------------------

echo "Comparing full fusion against BM25..."

python scripts/eval.py \
    --run "$OUT/full.run" \
    --compare "$BASELINE" \
    --queries val \
    --k 5 \
    --depth 100 \
    --trials 10000 \
    --seed 0 \
    | tee "$OUT/fusion_vs_bm25.txt"

for CONFIG in no_cross_encoder no_llm traditional_only
do
    python scripts/eval.py \
        --run "$OUT/full.run" \
        --compare "$OUT/$CONFIG.run" \
        --queries val \
        --k 5 \
        --depth 100 \
        --trials 10000 \
        --seed 0 \
        | tee "$OUT/full_vs_${CONFIG}.txt"
done

# ----------------------------------------
# 10. Final results
# ----------------------------------------

echo "========================================"
echo "FINAL VALIDATION RESULTS"
echo "========================================"

for FILE in "$OUT"/*_evaluation.txt
do
    echo
    echo "===== $FILE ====="
    cat "$FILE"
done

echo
echo "===== ABLATION RESULTS ====="
cat "$OUT/ablation_results.csv"

echo
echo "========================================"
echo "ALL OVERNIGHT FUSION EXPERIMENTS COMPLETE"
date
echo "========================================"
