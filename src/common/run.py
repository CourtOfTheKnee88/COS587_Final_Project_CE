"""
Run BM25 for a set of COLIEE query cases and write a TREC run file.

Each query is a whole case. Candidates are the other cases in the same pool,
each scored by its best paragraph. The query case itself is never returned.

Query modes:
    full          the whole query case text as one query
    contexts      all citation contexts of the case joined into one query
    contexts_sum  one query per citation context; a candidate's score is the
                  sum of its scores over the contexts
    contexts_max  as contexts_sum, but the max over contexts

Cases with no citation contexts fall back to their full text.

To run from the repo root:
    python -m src.common.run --queries val --query-mode contexts
    python -m src.common.run --queries train --query-mode contexts --tune
    python -m src.common.run --queries val --query-mode full --year-filter --limit-queries 20

The run file is written to runs/bm25_<mode>[_year]_<queries>.run unless --out is given.
"""
import argparse
import time
from pathlib import Path

import numpy as np

from src.common.data import (PROCESSED_DIR, QUERY_SETS, RUNS_DIR, load_contexts, load_corpus,
                             load_labels, load_qids, pool_for)
from src.common.metrics import best_k, recall_at
from src.common.trec import write_run
from src.index.index import load_index
from src.models.bm25 import BM25Model
from src.preprocessing.tokenize import tokenize_text

QUERY_MODES = ("full", "contexts", "contexts_sum", "contexts_max")
YEAR_MARGIN = 1  # years are estimates, so allow candidates dated up to 1 year after the query

# Grid for --tune
K1_GRID = (0.6, 0.9, 1.2, 1.5)
B_GRID = (0.3, 0.5, 0.75)


def parse_args():
    parser = argparse.ArgumentParser(description="Run BM25 and write a TREC run file.",
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("--queries", choices=QUERY_SETS, required=True, help="Query set to run")
    parser.add_argument("--query-mode", choices=QUERY_MODES, default="contexts", help="How to build each query")
    parser.add_argument("--k1", type=float, default=0.9, help="BM25 k1 (default 0.9)")
    parser.add_argument("--b", type=float, default=0.4, help="BM25 b (default 0.4)")
    parser.add_argument("--depth", type=int, default=100, help="Results per query (default 100)")
    parser.add_argument("--year-filter", action="store_true",
                        help=f"Drop candidates dated more than {YEAR_MARGIN} year after the query")
    parser.add_argument("--limit-queries", type=int, default=None, help="Only run the first N queries (quick tests)")
    parser.add_argument("--tune", action="store_true",
                        help="Grid-search k1 and b on these queries and print the scores (writes no run file)")
    parser.add_argument("--out", type=Path, default=None, help="Run file path (default: runs/bm25_<mode>_<queries>.run)")
    return parser.parse_args()


def build_queries(qids, mode, case_text, contexts):
    """{query id: [token lists]}: one token list, or one per context for the per-context modes."""
    queries = {}
    fallbacks = 0
    for qid in qids:
        query_contexts = contexts.get(qid, [])
        if mode == "full" or not query_contexts:
            if mode != "full":
                fallbacks += 1
            queries[qid] = [tokenize_text(" ".join(case_text.get(qid, [])))]
        elif mode == "contexts":
            queries[qid] = [tokenize_text(" ".join(query_contexts))]
        else:
            queries[qid] = [tokenize_text(text) for text in query_contexts]
    if fallbacks:
        print(f"  {fallbacks} queries had no citation contexts and use their full text")
    return queries


def year_mask(model, case_year, qid):
    """Boolean array over model.case_names: True where the candidate may be cited by qid."""
    query_year = case_year.get(qid)
    if query_year is None:
        return None
    return np.array([case_year.get(c) is None or case_year[c] <= query_year + YEAR_MARGIN
                     for c in model.case_names])


def run_queries(model, queries, mode, depth, case_year=None):
    """{query id: [(case id, score), ...]} for every query."""
    results = {}
    for qid, token_lists in queries.items():
        if mode == "contexts_max":
            scores = np.zeros(len(model.case_names))
            for tokens in token_lists:
                np.maximum(scores, model.case_scores(tokens), out=scores)
        else:  # one token list, or contexts_sum
            scores = sum(model.case_scores(tokens) for tokens in token_lists)
        allowed = year_mask(model, case_year, qid) if case_year is not None else None
        results[qid] = model.top_cases(scores, k=depth, exclude=qid, allowed=allowed)
    return results


def tune(model, queries, args, case_year, labels, qids):
    """Score every (k1, b) pair on these queries; print Recall@100 and the best micro F1."""
    print(f"\n{'k1':>5} {'b':>5} {'R@' + str(args.depth):>8} {'best k':>7} {'P':>7} {'R':>7} {'F1':>7}")
    best = None
    for k1 in K1_GRID:
        for b in B_GRID:
            model.set_params(k1, b)
            results = run_queries(model, queries, args.query_mode, args.depth, case_year)
            ranked = {q: [d for d, _ in r] for q, r in results.items()}
            recall = recall_at(ranked, labels, qids, args.depth)
            k, p, r, f1 = best_k(ranked, labels, qids)
            print(f"{k1:>5} {b:>5} {recall:>8.4f} {k:>7} {p:>7.4f} {r:>7.4f} {f1:>7.4f}")
            if best is None or recall > best[2]:
                best = (k1, b, recall)
    print(f"\nBest by Recall@{args.depth}: k1={best[0]}, b={best[1]} ({best[2]:.4f}).")
    print("Re-run without --tune on val with these values for the numbers you report.")


def main():
    args = parse_args()
    pool = pool_for(args.queries)

    print("Loading index and corpus...")
    start = time.time()
    corpus_index = load_index(PROCESSED_DIR / pool["index"])
    model = BM25Model(corpus_index, k1=args.k1, b=args.b)
    case_text, case_year = load_corpus(PROCESSED_DIR / pool["corpus"])
    contexts = load_contexts(PROCESSED_DIR / pool["contexts"]) if args.query_mode != "full" else {}
    print(f"  {len(model.case_names)} cases, {corpus_index.num_docs} paragraphs ({time.time() - start:.0f}s)")

    qids = load_qids(args.queries)
    if args.limit_queries:
        qids = qids[:args.limit_queries]
    missing = [q for q in qids if q not in model.case_pos]
    if missing:
        print(f"  warning: {len(missing)} query cases are not in the index, e.g. {missing[:3]}")
    queries = build_queries(qids, args.query_mode, case_text, contexts)
    filter_years = case_year if args.year_filter else None

    if args.tune:
        if args.queries == "test":
            raise SystemExit("Do not tune on the test queries.")
        tune(model, queries, args, filter_years, load_labels(args.queries), qids)
        return

    print(f"Running BM25 (k1={args.k1}, b={args.b}, mode={args.query_mode}) on {len(qids)} {args.queries} queries...")
    start = time.time()
    results = run_queries(model, queries, args.query_mode, args.depth, filter_years)
    elapsed = time.time() - start

    tag = f"bm25_{args.query_mode}" + ("_year" if args.year_filter else "")
    out = args.out or RUNS_DIR / f"{tag}_{args.queries}.run"
    write_run(out, results, tag)
    print(f"  {elapsed / max(1, len(qids)):.2f}s per query; wrote {out}")
    if args.queries != "test":
        print(f"Evaluate with: python scripts/eval.py --run {out} --queries {args.queries}")


if __name__ == "__main__":
    main()
