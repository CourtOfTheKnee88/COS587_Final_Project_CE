"""
evaluate_ablation.py

Compare ablation rankings using micro-averaged
precision, recall, F1, recall@100, and NDCG@10.
"""

import argparse
import csv
import math
from pathlib import Path
from scripts.ablation_config import ABLATION_CONFIGS
from scripts.build_training_pairs import (normalize_id, load_qrels, load_ids)

def load_rankings(run_path):
    """Loads rankings while keeping the explicit TREC ranks."""
    rankings = {}
    seen = set()

    with open(run_path, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            qid, _, docid, rank, score, tag = line.split()
            qid = normalize_id(qid)
            docid = normalize_id(docid)
            key = (qid, docid)

            if key in seen:
                raise ValueError(f"Duplicate candidate: {key}")

            seen.add(key)

            rank = int(rank)
            score = float(score)

            if not math.isfinite(score):
                raise ValueError(f"Nonfinite score: {key}")

            rankings.setdefault(qid, []).append((rank, docid, score))

    for qid, candidates in rankings.items():
        candidates.sort(key=lambda item: item[0])

        ranks = [item[0] for item in candidates]
        expected = list(range(1, len(candidates) + 1))

        if ranks != expected:
            raise ValueError(f"Invalid ranks for {qid}")

        rankings[qid] = [item[1] for item in candidates]

    return rankings

def safe_divide(numerator, denominator):
    return numerator / denominator if denominator else 0.0

def calculate_ndcg(ranked_docs, relevant_docs, k=10):
    dcg = sum(
        1.0 / math.log2(rank + 2)
        for rank, docid in enumerate(ranked_docs[:k])
        if docid in relevant_docs
    )

    ideal_count = min(len(relevant_docs), k)

    idcg = sum(
        1.0 / math.log2(rank + 2)
        for rank in range(ideal_count)
    )

    return safe_divide(dcg, idcg)

def evaluate(rankings, qrels, query_ids, cutoff):
    true_positives = 0
    total_retrieved = 0
    total_relevant = 0
    hits_at_100 = 0
    ndcg_scores = []

    for qid in sorted(query_ids):
        relevant = set(qrels.get(qid, set()))
        ranked = rankings.get(qid, [])
        retrieved = set(ranked[:cutoff])
        true_positives += len(retrieved & relevant)
        total_retrieved += len(retrieved)
        total_relevant += len(relevant)
        hits_at_100 += len(set(ranked[:100]) & relevant)

        ndcg_scores.append(calculate_ndcg(ranked, relevant, k=10))

    precision = safe_divide(true_positives, total_retrieved)
    recall = safe_divide(true_positives, total_relevant)
    f1 = safe_divide(2 * precision * recall, precision + recall)

    return {
        "queries": len(query_ids),
        "cutoff": cutoff,
        "true_positives": true_positives,
        "total_retrieved": total_retrieved,
        "total_relevant": total_relevant,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "recall_at_100": safe_divide(
            hits_at_100, total_relevant
        ),
        "ndcg_at_10": safe_divide(
            sum(ndcg_scores), len(ndcg_scores)
        )
    }

def compare_runs(run_dir, qrels, query_ids, cutoff):
    results = []
    reference_candidates = None

    for config in ABLATION_CONFIGS:
        run_path = Path(run_dir) / f"{config}.run"
        rankings = load_rankings(run_path)
        unexpected = set(rankings) - query_ids

        if unexpected:
            raise ValueError(f"Unexpected queries in {config}: {unexpected}")

        candidates = {
            (qid, docid)
            for qid, docs in rankings.items()
            for docid in docs
        }

        if reference_candidates is None:
            reference_candidates = candidates
        elif candidates != reference_candidates:
            raise ValueError(f"Candidate pool differs for {config}")

        metrics = evaluate(rankings, qrels, query_ids, cutoff)

        results.append({"configuration": config, **metrics})

        baseline = results[0]

        for row in results:
            row["delta_f1"] = row["f1"] - baseline["f1"]
            row["delta_ndcg_at_10"] = (row["ndcg_at_10"] - baseline["ndcg_at_10"])

    return results

def print_results(results):
    print("\nAblation evaluation results:")
    print(
        f"{'Configuration':<22}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'F1':>12}"
        f"{'R@100':>12}"
        f"{'NDCG@10':>12}"
        f"{'Delta F1':>12}"
    )

    for row in results:
        print(
            f"{row['configuration']:<22}"
            f"{row['precision']:>12.6f}"
            f"{row['recall']:>12.6f}"
            f"{row['f1']:>12.6f}"
            f"{row['recall_at_100']:>12.6f}"
            f"{row['ndcg_at_10']:>12.6f}"
            f"{row['delta_f1']:>12.6f}"
        )

def save_results(results, output_path):
    output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))

        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Compare feature ablation rankings")

    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--qrels", required=True)
    parser.add_argument("--query-ids", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cutoff", type=int, required=True)

    args = parser.parse_args()

    if args.cutoff < 1:
        parser.error("Cutoff must be positive.")

    qrels = load_qrels(args.qrels)
    query_ids = load_ids(args.query_ids)

    if not query_ids:
        raise ValueError("No evaluation queries found.")

    missing = query_ids - set(qrels)

    if missing:
        raise ValueError(f"Queries without positive qrels: {missing}")

    print(f"Evaluation queries: {len(query_ids)}")
    print(f"Retrieval cutoff: {args.cutoff}")

    results = compare_runs(args.run_dir, qrels, query_ids, args.cutoff)

    print_results(results)
    save_results(results, args.output)

if __name__ == "__main__":
    main()


