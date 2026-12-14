"""prepare_fusion_data.py

Prepare grouped training and validation datasets
for LightGBM LambdaRank.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.build_fusion_features import FEATURE_COLUMNS
from scripts.build_training_pairs import (normalize_id, load_ids)

def load_feature_rows(feature_path):
    """Loads merged fusion feature records."""
    rows = []
    seen = set()

    with open(feature_path, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            row = json.loads(line)
            row["qid"] = normalize_id(row["qid"])
            row["docid"] = normalize_id(row["docid"])
            key = (row["qid"], row["docid"])

            if key in seen:
                raise ValueError(f"Duplicate feature row: {key}")

            seen.add(key)

            for feature in FEATURE_COLUMNS:
                if feature not in row:
                    raise ValueError(f"Missing feature {feature}: {key}")

            rows.append(row)

    if not rows:
        raise ValueError("No feature rows loaded.")

    print(f"Loaded {len(rows)} feature rows.")

    return rows

def split_feature_rows(rows, train_ids, val_ids):
    """Separate feature rows by query ID."""
    overlap = train_ids & val_ids

    if overlap:
        raise ValueError(
            f"Training and validation overlap: "
            f"{len(overlap)} queries"
        )

    train_rows = []
    val_rows = []
    excluded_rows = 0

    for row in rows:
        qid = row["qid"]

        if qid in train_ids:
            train_rows.append(row)
        elif qid in val_ids:
            val_rows.append(row)
        else:
            excluded_rows += 1

    if not train_rows:
        raise ValueError("Training dataset is empty.")
    if not val_rows:
        raise ValueError("Validation dataset is empty.")

    print(f"Training rows: {len(train_rows)}")
    print(f"Validation rows: {len(val_rows)}")
    print(f"Excluded rows: {excluded_rows}")

    return train_rows, val_rows

def prepare_dataset(rows, require_labels=True):
    """Converts feature records into grouped matrices."""
    ordered_rows = sorted(
        rows,
        key=lambda row: (
            row["qid"],
            row["bm25_rank"],
            row["docid"]
        )
    )

    if not ordered_rows:
        raise ValueError("Cannot prepare an empty dataset.")

    frame = pd.DataFrame(ordered_rows)
    x = frame[FEATURE_COLUMNS].copy()

    for feature in FEATURE_COLUMNS:
        x[feature] = pd.to_numeric(x[feature], errors="raise").astype(float)

    if np.isinf(x.to_numpy()).any():
        raise ValueError("Infinite values found in feature matrix.")

    groups = (frame.groupby("qid", sort=False).size().tolist())

    if sum(groups) != len(x):
        raise ValueError("Invalid query group sizes.")

    y = None

    if require_labels:
        if "label" not in frame.columns:
            raise ValueError("Relevance labels are missing.")

        labels = pd.to_numeric(frame["label"], errors="raise")

        if not labels.isin([0,1]).all():
            raise ValueError("Relevance labels must be binary.")

        y = labels.to_numpy(dtype=np.int32)

    identifiers = frame[["qid", "docid", "bm25_rank"]].copy()

    return x, y, groups, identifiers

def summarize_dataset(name, x, y, groups):
    """Display dataset dimensions and statistics."""
    print(f"\n{name} dataset:")
    print(f"Rows: {len(x)}")
    print(f"Features: {len(x.columns)}")
    print(f"Queries: {len(groups)}")
    print(f"Minimum group size: {min(groups)}")
    print(f"Maximum group size: {max(groups)}")

    print(
        f"Average group size: "
        f"{np.mean(groups):.2f}"
    )

    print(
        f"Missing feature values: "
        f"{int(x.isna().sum().sum())}"
    )

    if y is not None:
        print(
            f"Positive labels: "
            f"{int(np.sum(y == 1))}"
        )

        print(
            f"Negative labels: "
            f"{int(np.sum(y == 0))}"
        )

        offset = 0
        informative_groups = 0

        for size in groups:
            group_labels = y[offset:offset + size]

            if len(np.unique(group_labels)) > 1:
                informative_groups += 1

            offset += size

        print(
            f"Groups with both label classes: "
            f"{informative_groups}/{len(groups)}"
        )

def save_dataset(output_dir, name, x, y, groups, identifiers):
    """Saves matrices, labels, identifiers, and groups."""
    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    x.to_csv(output_dir / f"{name}_features.csv", index=False)
    identifiers.to_csv(output_dir / f"{name}_identifiers.csv", index=False)

    if y is not None:
        np.save(output_dir / f"{name}_labels.npy", y)

    with open(output_dir / f"{name}_groups.json", "w", encoding="utf-8") as file:
        json.dump(groups, file, indent=2)

    print(f"\nSaved {name} dataset to {output_dir}")

def main():
    parser = argparse.ArgumentParser(
        description="Prepare LightGBM fusion datasets"
    )

    parser.add_argument("--features", required=True)
    parser.add_argument("--train-ids", required=True)
    parser.add_argument("--val-ids", required=True)
    parser.add_argument("--output-dir", required=True)

    args = parser.parse_args()

    rows = load_feature_rows(args.features)

    train_ids = load_ids(args.train_ids)
    val_ids = load_ids(args.val_ids)

    train_rows, val_rows = split_feature_rows(
        rows, train_ids, val_ids
    )

    x_train, y_train, train_groups, train_keys = (
        prepare_dataset(train_rows)
    )

    x_val, y_val, val_groups, val_keys = (
        prepare_dataset(val_rows)
    )

    if set(train_keys["qid"]) & set(val_keys["qid"]):
        raise ValueError("Query overlap detected.")

    summarize_dataset(
        "Training", x_train, y_train, train_groups
    )

    summarize_dataset(
        "Validation", x_val, y_val, val_groups
    )

    save_dataset(
        args.output_dir, "train",
        x_train, y_train, train_groups, train_keys
    )

    save_dataset(
        args.output_dir, "val",
        x_val, y_val, val_groups, val_keys
    )

    metadata = {
        "feature_columns": FEATURE_COLUMNS,
        "num_features": len(FEATURE_COLUMNS),
        "train_rows": len(x_train),
        "val_rows": len(x_val),
        "train_queries": len(train_groups),
        "val_queries": len(val_groups)
    }

    metadata_path = Path(args.output_dir) / "metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print("\nDataset preparation complete.")
    print(f"Metadata saved to {metadata_path}")


if __name__ == "__main__":
    main()
