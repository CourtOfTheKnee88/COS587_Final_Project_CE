"""
rerank_fusion.py

Generates our fused legal document rankings
using a trained LightGBM LambdaRank model.
"""

import argparse
import json
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from scripts.build_fusion_features import FEATURE_COLUMNS
from scripts.rerank_cross_encoder import write_run

def load_inference_features(feature_path):
    """Loads candidate features without requiring relevance labels."""
    rows = []
    seen = set()

    with open(feature_path, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            row = json.loads(line)
            row["qid"] = str(row["qid"])
            row["docid"] = str(row["docid"])
            key = (row['qid'], row["docid"])

            if key in seen:
                raise ValueError(f"Duplicate candidate: {key}")

            seen.add(key)

            missing = [
                feature
                for feature in FEATURE_COLUMNS
                if feature not in row
            ]

            if missing:
                raise ValueError(f"Missing features for {key}: {missing}")

            rows.append(row)

    if not rows:
        raise ValueError("No candidate features found.")

    frame = pd.DataFrame(rows)
    frame = frame.sort_values(["qid", "bm25_rank", "docid"]).reset_index(drop=True)
    x = frame[FEATURE_COLUMNS].apply(pd.to_numeric, errors="raise").astype(float)

    if np.isinf(x.to_numpy()).any():
        raise ValueError("Infinite feature values detected.")

    identifiers = frame[["qid", "docid", "bm25_rank"]].copy()

    print(f"Loaded {len(frame)} candidate records.")
    print(f"Queries: {frame['qid'].nunique()}")
    print(f"Features: {len(x.columns)}")

    return x, identifiers

def load_fusion_model(model_path):
    """Load and validate the trained LightGBM checkpoint."""
    model_path = Path(model_path)

    model = lgb.Booster(model_file=str(model_path))

    if model.feature_name() != FEATURE_COLUMNS:
        raise ValueError("Model feature ordering does not match.")
    if model.num_feature() != len(FEATURE_COLUMNS):
        raise ValueError("Model feature count does not match.")

    print(f"\nLoaded fusion model: {model_path}")
    print(f"Model trees: {model.num_trees()}")

    return model

def generate_rankings(model, x, identifiers):
    """Predict fusion scores and rank candidates per query."""
    predictions = model.predict(x)

    if len(predictions) != len(identifiers):
        raise ValueError("Prediction count does not match candidates.")
    if not np.isfinite(predictions).all():
        raise ValueError("Nonfinite fusion scores detected.")

    ranked = identifiers.copy()
    ranked["fusion_score"] = predictions

    ranked = ranked.sort_values(["qid", "fusion_score", "bm25_rank", "docid"], ascending=[True, False, True, True])
    results = {}

    for qid, group in ranked.groupby("qid", sort=False):
        results[qid] = [{"docid": row.docid, "score": float(row.fusion_score)}
            for row in group.itertuples(index=False)
        ]

    total_candidates = sum(len(candidates)
        for candidates in results.values()
    )

    if total_candidates != len(identifiers):
        raise ValueError("Candidate count changed during reranking.")

    print("\nFusion ranking complete.")
    print(f"Ranked queries: {len(results)}")
    print(f"Ranked candidates: {total_candidates}")
    print(f"Minimum score: {predictions.min():.6f}")
    print(f"Maximum score: {predictions.max():.6f}")

    return results

def main():
    parser = argparse.ArgumentParser(description="Generate LightGBM LambdaRank fused rankings")

    parser.add_argument("--features", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tag", default="b4_fusion")

    args = parser.parse_args()
    x, identifiers = load_inference_features(args.features)
    model = load_fusion_model(args.model)
    results = generate_rankings(model, x, identifiers)

    write_run(results, args.output, tag=args.tag)

if __name__ == "__main__":
    main()
