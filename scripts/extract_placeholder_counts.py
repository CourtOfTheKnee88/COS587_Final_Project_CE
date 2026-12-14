import argparse
import json
import re
from pathlib import Path
from tqdm import tqdm

PLACEHOLDER_PATTERN = re.compile(
    r"FRAGMENT_SUPPRESSED|"
    r"REFERENCE_SUPPRESSED|"
    r"CITATION_SUPPRESSED"
)

def count_placeholders(text):
    """Count suppressed citation-related markers."""
    return len(PLACEHOLDER_PATTERN.findall(text))

def extract_counts(raw_dir):
    raw_dir = Path(raw_dir)

    files = sorted(raw_dir.glob("*.txt"))

    if not files:
        raise ValueError(f"No case files found in {raw_dir}")

    counts = {}

    for path in tqdm(files, desc="Counting placeholders"):
        text = path.read_text(encoding="utf-8", errors="replace")
        counts[path.name] = count_placeholders(text)

    return counts

def write_counts(counts, output_path):
    output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(counts, file, indent=2, sort_keys=True)

    print(f"\nPlaceholder counts saved to: {output_path}")

def summarize_counts(counts):
    values = list(counts.values())

    print("\n--- Placeholder Count Summary ---")
    print(f"Total cases: {len(values)}")
    print(f"Total placeholders: {sum(values)}")
    print(f"Cases with placeholders: {sum(v > 0 for v in values)}")
    print(f"Cases without placeholders: {sum(v == 0 for v in values)}")
    print(f"Minimum count: {min(values)}")
    print(f"Maximum count: {max(values)}")
    print(f"Mean count: {sum(values) / len(values):.2f}")

def main():
    parser = argparse.ArgumentParser(description="Extract suppressed citation placeholder counts.")

    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()
    counts = extract_counts(args.raw_dir)

    summarize_counts(counts)
    write_counts(counts, args.output)

    print("\nPLACEHOLDER EXTRACTION COMPLETE.")

if __name__ == "__main__":
    main()