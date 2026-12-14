"""
train_fusion.py

Train a LightGBM LambdaRank model for the 
legal document retrieval score fusion.
"""

import argparse
import json
import time
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from scripts.build_fusion_features import FEATURE_COLUMNS

SEED = 59284107

def load_prepared_dataset(data_dir, split):
    """Load a prepared ranking dataset."""

    data_dir = Path(data_dir)
    x = pd.read_csv(data_dir / f"{split}_features.csv")
    y = np.load(data_dir / f"{split}_labels.npy")
    identifiers = pd.read_csv(data_dir / f"{split}_identifiers.csv", dtype={"qid": str, "docid": str})

    with open(data_dir / f"{split}_groups.json", "r", encoding="utf-8") as file:
        groups = json.load(file)

    if list(x.columns) != FEATURE_COLUMNS:
        raise ValueError("Unexpected feature ordering.")
    if not len(x) == len(y) == len(identifiers):
        raise ValueError("Dataset dimensions do not match.")
    if sum(groups) != len(x):
        raise ValueError("invalid query group sizes.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must be binary.")
    if np.isinf(x.to_numpy()).any():
        raise ValueError("Infinite feature values detected.")
    if identifiers.duplicated(["qid", 'docid']).any():
        raise ValueError("Duplicate candidate documents.")
    if not groups or any(size <= 0 for size in groups):
        raise ValueError("Invalid or empty query groups.")

    offset = 0
    seen_queries = set()

    for size in groups:
        group_keys = identifiers.iloc[offset:offset + size]

        if group_keys["qid"].nunique() != 1:
            raise ValueError("Query groups are not contiguous.")

        qid = group_keys["qid"].iloc[0]

        if qid in seen_queries:
            raise ValueError("Query appears in multiple groups.")

        seen_queries.add(qid)
        offset += size

    print(f"\nLoaded {split} dataset:")
    print(f"Rows: {len(x)}")
    print(f"Queries: {len(groups)}")
    print(f"Features: {len(x.columns)}")

    return x, y, groups, identifiers

def train_model(x_train, y_train, train_groups, x_val, y_val, val_groups, args):
    """Train LambdaRank with validation monitoring."""

    model = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        num_leaves=args.num_leaves,
        min_child_samples=args.min_child_samples,
        random_state=args.seed,
        n_jobs=args.n_jobs,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1
    )

    evaluation_history = {}

    callbacks = [
        lgb.early_stopping(
            stopping_rounds=args.early_stopping_rounds,
            first_metric_only=True,
            verbose=True
        ),
        lgb.log_evaluation(period=10),
        lgb.record_evaluation(evaluation_history)
    ]

    print("\nTraining LightGBM LambdaRank...")

    start_time = time.perf_counter()

    model.fit(
        x_train,
        y_train,
        group=train_groups,
        eval_set=[(x_val, y_val)],
        eval_group=[val_groups],
        eval_names=["validation"],
        eval_at=[10, 20, 100],
        callbacks=callbacks
    )

    elapsed = time.perf_counter() - start_time

    print("\nTraining complete.")
    print(f"Training time: {elapsed:.4f} seconds")
    print(f"Best iteration: {model.best_iteration_}")

    return model, evaluation_history, elapsed

def save_model(model, evaluation_history, elapsed, x_train, train_groups, x_val, val_groups, args):
    """Save model checkpoint and training results."""
    output_dir = Path(args.output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / "fusion_model.txt"

    model.booster_.save_model(str(model_path), num_iteration=model.best_iteration_)

    importance = pd.DataFrame({
        "feature": list(x_train.columns),
        "split_importance": model.booster_.feature_importance(
            importance_type="split"
        ),
        "gain_importance": model.booster_.feature_importance(
            importance_type="gain"
        )
    })

    importance = importance.sort_values("gain_importance", ascending=False)
    importance.to_csv(output_dir / "feature_importance.csv", index=False)

    metadata = {
        "objective": "lambdarank",
        "feature_columns": list(x_train.columns),
        "num_features": len(x_train.columns),
        "train_rows": len(x_train),
        "validation_rows": len(x_val),
        "train_queries": len(train_groups),
        "validation_queries": len(val_groups),
        "best_iteration": int(model.best_iteration_),
        "best_scores": {
            dataset: {
                metric: float(value)
                for metric, value in metrics.items()
            }
            for dataset, metrics in model.best_score_.items()
        },
        "training_time_seconds": elapsed,
        "parameters": vars(args),
        "lightgbm_version": lgb.__version__
    }

    with open(output_dir / "training_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    with open(output_dir / "evaluation_history.json", "w", encoding="utf-8") as file:
        json.dump(evaluation_history, file, indent=2)

    print("\nBest validation scores:")

    for metric, value in model.best_score_["validation"].items():
        print(f"{metric}: {value:.6f}")

    print("\nFeature importance:")
    print(importance.to_string(index=False))
    print(f"\nModel saved to {model_path}")
    print(f"Training artifacts saved to {output_dir}")

def main():
    parser = argparse.ArgumentParser(description="Train LightGBM LambdaRank fusion model")

    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--num-leaves", type=int, default=15)
    parser.add_argument("--min-child-samples", type=int, default=20)
    parser.add_argument("--early-stopping-rounds", type=int, default=20)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=SEED)

    args = parser.parse_args()

    if min(args.n_estimators, args.min_child_samples, args.early_stopping_rounds, args.n_jobs) < 1:
        parser.error("Training parameters must be positive.")
    if args.num_leaves < 2:
        parser.error("num-leaves must be at least 2.")
    if args.learning_rate <= 0:
        parser.error("Learning rate must be positive.")

    x_train, y_train, train_groups, train_keys = (load_prepared_dataset(args.data_dir, "train"))
    x_val, y_val, val_groups, val_keys = (load_prepared_dataset(args.data_dir, "val"))

    if set(train_keys["qid"]) & set(val_keys["qid"]):
        raise ValueError("Training and validation overlap.")

    offset = 0
    informative_groups = 0

    for size in train_groups:
        labels = y_train[offset:offset + size]

        if len(np.unique(labels)) > 1:
            informative_groups += 1

        offset += size

    if informative_groups == 0:
        raise ValueError("No informative training query groups.")

    model, history, elapsed = train_model(x_train, y_train, train_groups, x_val, y_val, val_groups, args)

    save_model(model, history, elapsed, x_train, train_groups, x_val, val_groups, args)

if __name__ == "__main__":
    main()




