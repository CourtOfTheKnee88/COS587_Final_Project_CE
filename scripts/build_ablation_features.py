"""
build_ablation_features.py

Creates masked feature datasets for controlled
LightBGM feature ablation experiments.
"""

import argparse
import json
from pathlib import Path
from scripts.build_fusion_features import FEATURE_COLUMNS
from scripts.ablation_config import (ABLATION_CONFIGS, get_excluded_features, get_active_features)

def load_features(feature_path):
    """Loads the original fusion feature dataset."""
    rows = []
    seen = set()

    with open(feature_path, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            row = json.loads(line)
            key = (row["qid"], row["docid"])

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
        raise ValueError("No feature records found.")

    return rows

def mask_features(rows, configuration):
    """Masks excluded features without modifying original rows."""
    excluded = get_excluded_features(configuration)
    masked_rows = []

    for row in rows:
        masked_row = row.copy()

        for feature in excluded:
            masked_row[feature] = None

        masked_rows.append(masked_row)

    return masked_rows 

def verify_masking(original_rows, masked_rows, configuration):
    """Verify that only excluded features have changed."""

    excluded = set(get_excluded_features(configuration))

    if len(original_rows) != len(masked_rows):
        raise ValueError("Candidate count changed.")

    for original, masked in zip(original_rows, masked_rows):
        if set(original) != set(masked):
            raise  ValueError("Feature schema changed.")

        for key in original:
            if key in excluded:
                if masked[key] is not None:
                    raise ValueError(f"Feature was not masked: {key}")
            elif original[key] != masked[key]:
                raise ValueError(f"Unexpected modification: {key}")

def write_features(rows, output_path):
    """Saves masked features as JSONL."""
    output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, allow_nan=False) + "\n")

def build_ablation_datasets(rows, output_dir):
    """Generate all ablation configurations."""
    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = {}

    for configuration in ABLATION_CONFIGS:
        masked_rows = mask_features(rows, configuration)

        verify_masking(rows, masked_rows, configuration)

        output_path = (output_dir / f"{configuration}.jsonl")

        write_features(masked_rows, output_path)

        active = get_active_features(configuration)
        excluded = get_excluded_features(configuration)

        metadata[configuration] = {
            "rows": len(masked_rows),
            "active_features": active,
            "excluded_features": excluded,
            "num_active_features": len(active),
            "num_excluded_features": len(excluded),
            "feature_file": output_path.name
        }

        print(f"\nConfiguration: {configuration}")
        print(f"Rows: {len(masked_rows)}")
        print(f"Active features: {len(active)}")
        print(f"Excluded features: {len(excluded)}")
        print(f"Saved to: {output_path}")
        print("Verification: PASSED")

    metadata_path = output_dir / "metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print(f"\nMetadata saved to: {metadata_path}")

def main():
    parser = argparse.ArgumentParser(description="Build feature ablation datasets")

    parser.add_argument("--features", required=True)
    parser.add_argument("--output-dir", required=True)

    args = parser.parse_args()
    rows = load_features(args.features)

    print(f"Loaded {len(rows)} candidate records.")

    build_ablation_datasets(rows, args.output_dir)

    print("\nAll ablation datasets generated successfully.")

if __name__ == "__main__":
    main()