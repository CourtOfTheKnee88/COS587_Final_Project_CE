"""
build_fusion_features.py

Combine lexical, neural, LLM, and document features
for LightGBM LambdaRank training and inference.
"""

import argparse
import json
import math
from pathlib import Path
from scripts.rerank_cross_encoder import (load_corpus, load_run)
from scripts.build_training_pairs import (normalize_id, load_qrels)

FEATURE_COLUMNS = [
    "bm25_score",
    "bm25_rank",
    "qld_score",
    "cross_encoder_score",
    "llm_score",
    "llm_judged",
    "llm_valid",
    "query_length",
    "document_length",
    "paragraph_count",
    "query_placeholder_count",
    "document_placeholder_count"
]

def load_score_lookup(run_path):
    """Loads scores indexed by query and document ID."""
    scores = {}

    if run_path is None:
        return scores

    with open(run_path, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            qid, _, docid, rank, score, tag = line.split()
            key = (qid, docid)

            if key in scores:
                raise ValueError(f"Duplicate run entry: {key}")

            score = float(score)

            if not math.isfinite(score):
                raise ValueError(f"Non-finite score: {key}")

            scores[key] = score

    print(f"Loaded {len(scores)} scores from {run_path}")

    return scores

def load_llm_features(feature_path):
    """Loads LLM judgments indexed by query and document."""
    features = {}

    if feature_path is None:
        return features

    with open(feature_path, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)
            key = (str(record["qid"]), str(record["docid"]))

            if key in features:
                raise ValueError(f"Duplicate LLM feature entry: {key}")

            features[key] = record

    print(f"Loaded {len(features)} LLM feature records.")

    return features

def get_text_length(case):
    """Calculate document length in words separated by whitespace."""
    return len(case.get("text", "").split())

def get_paragraph_count(case):
    """Count nonempty document paragraphs."""
    return sum(
        1
        for paragraph in case.get("paragraphs", [])
        if paragraph.strip()
    )

def get_placeholder_count(case):
    """Read placeholder count if preprocessing provides it."""
    return case.get("placeholder_count")


def attach_placeholder_counts(corpus, counts_path):
    """Attach verified placeholder counts to the in-memory corpus."""

    if counts_path is None:
        return

    with open(counts_path, "r", encoding="utf-8") as file:
        counts = json.load(file)

    missing = set(corpus) - set(counts)
    unexpected = set(counts) - set(corpus)

    if missing or unexpected:
        raise ValueError(
            f"Placeholder ID mismatch: "
            f"{len(missing)} missing, "
            f"{len(unexpected)} unexpected."
        )

    for case_id, count in counts.items():
        if type(count) is not int or count < 0:
            raise ValueError(
                f"Invalid placeholder count for {case_id}: {count}"
            )

        corpus[case_id]["placeholder_count"] = count

    print(f"Attached placeholder counts to {len(counts)} cases.")


def build_features(corpus, rankings, cross_encoder_scores, llm_features, qld_scores, qrels=None):
    """Build one feature row per Bm25 candidate."""
    rows = []

    for qid, candidates in rankings.items():
        if qid not in corpus:
            raise KeyError(f"Query not found in corpus: {qid}")

        query_case = corpus[qid]
        seen_documents = set()

        for candidate in candidates:
            docid = candidate["docid"]

            if docid in seen_documents:
                raise ValueError(f"Duplicate candidate: {qid}, {docid}")

            seen_documents.add(docid)

            if docid not in corpus:
                raise KeyError(f"Document not found in corpus: {docid}")

            document_case = corpus[docid]
            key = (qid, docid)
            llm = llm_features.get(key, {})

            row = {
                "qid": qid,
                "docid": docid,

                "bm25_score": candidate["score"],
                "bm25_rank": candidate["rank"],

                "qld_score": qld_scores.get(key),

                "cross_encoder_score":
                    cross_encoder_scores.get(key),

                "llm_score": llm.get("llm_score"),

                "llm_judged": llm.get("llm_judged"),

                "llm_valid": llm.get("llm_valid"),

                "query_length":
                    get_text_length(query_case),

                "document_length":
                    get_text_length(document_case),

                "paragraph_count":
                    get_paragraph_count(document_case),

                "query_placeholder_count":
                    get_placeholder_count(query_case),

                "document_placeholder_count":
                    get_placeholder_count(document_case)
            }

            if qrels is not None:
                normalized_qid = normalize_id(qid)
                normalized_docid = normalize_id(docid)

                if normalized_qid not in qrels:
                    raise ValueError(f"No relevance judgments for {qid}")

                relevant_docs = qrels[normalized_qid]
                row["label"] = int(normalized_docid in relevant_docs)

            rows.append(row)

    return rows

def summarize_features(rows):
    """Report features and label counts."""
    print("\nFeature dataset summary:")
    print(f"Total rows: {len(rows)}")

    print(
        f"Unique queries: "
        f"{len({row['qid'] for row in rows})}"
    )

    print("\nFeature coverage:")

    for feature in FEATURE_COLUMNS:
        available = sum(row.get(feature) is not None for row in rows)
        percentage = (100 * available / max(len(rows), 1))

        print(
            f"{feature}: "
            f"{available}/{len(rows)} "
            f"({percentage:.2f}%)"
        )

    if rows and "label" in rows[0]:
        positives = sum(
            row["label"] == 1
            for row in rows
        )

        negatives = sum(
            row["label"] == 0
            for row in rows
        )

        print(f"\nPositive labels: {positives}")
        print(f"Negative labels: {negatives}")

def write_features(rows, output_path):
    """Save the merged feature dataset."""
    output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, allow_nan=False) + "\n")

    print(f"\nFeatures saved to {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Build LightGBM fusion features")

    parser.add_argument("--corpus", required=True)
    parser.add_argument("--bm25-run", required=True)
    parser.add_argument("--cross-encoder-run", required=True)
    parser.add_argument("--llm-features", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--qld-run")
    parser.add_argument("--qrels")
    parser.add_argument("--placeholder-counts")
    parser.add_argument("--top-k", type=int, default=100)

    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("top-k must be positive")

    corpus = load_corpus(args.corpus)

    attach_placeholder_counts(corpus, args.placeholder_counts)

    rankings = load_run(args.bm25_run, top_k=args.top_k)
    cross_encoder_scores = load_score_lookup(args.cross_encoder_run)
    llm_features = load_llm_features(args.llm_features)
    qld_scores = load_score_lookup(args.qld_run)

    qrels = (
        load_qrels(args.qrels)
        if args.qrels
        else None
    )

    rows = build_features(corpus, rankings, cross_encoder_scores, llm_features, qld_scores, qrels)

    if not rows:
        raise ValueError("No fusion features generated.")

    summarize_features(rows)
    write_features(rows, args.output)

if __name__ == "__main__":
    main()

            