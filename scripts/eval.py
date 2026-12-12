"""
Evaluate a TREC run file with the COLIEE Task 1 metrics (micro P/R/F1).

COLIEE scores the set of cases predicted per query, so the run is cut to the
top k of each query. It also prints Recall@depth, which measures how good a
first stage (BM25) is at bringing relevant cases in for the reranker.

Usage, from the repository root:
    python scripts/eval.py --run runs/bm25_contexts_val.run --queries val
    python scripts/eval.py --run runs/bm25_contexts_val.run --queries val --k 5
    python scripts/eval.py --run runs/bm25_contexts_train.run --queries train --sweep 20

Pick k on train (--sweep) and use that same k when you report val.

To test whether --run is significantly different from another run on the same
queries, add --compare (paired two-sided randomization test on micro F1@k and
micro Recall@depth, plus a paired t-test on per-query F1@k and Recall@depth):
    python scripts/eval.py --run runs/bm25_contexts_sum_year_val.run --queries val \
        --compare runs/bm25_full_year_val_k15.run
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so "src" imports work

from src.common.data import QUERY_SETS, load_labels, load_qids  # noqa: E402
from src.common.metrics import micro_prf, recall_at  # noqa: E402
from src.common.significance import (  # noqa: E402
    micro_f1, micro_recall, paired_t_test, per_query_counts, per_query_f1,
    per_query_recall, randomization_test)
from src.common.trec import read_run  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Micro P/R/F1 for a COLIEE Task 1 run file.")
    parser.add_argument("--run", type=Path, required=True, help="TREC run file")
    parser.add_argument("--queries", choices=QUERY_SETS, required=True, help="Which query ids and labels to use")
    parser.add_argument("--k", type=int, default=5, help="Cases predicted per query (default 5)")
    parser.add_argument("--sweep", type=int, default=None, help="Also print P/R/F1 for k = 1..N")
    parser.add_argument("--depth", type=int, default=100, help="Depth for the recall line (default 100)")
    parser.add_argument("--compare", type=Path, default=None,
                        help="Second run file: test whether --run differs significantly from it")
    parser.add_argument("--trials", type=int, default=10000, help="Randomization test permutations (default 10000)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for the randomization test (default 0)")
    return parser.parse_args()


def compare(run, other_path, labels, qids, args):
    """Paired significance tests of run (A) against the run in other_path (B)."""
    other = read_run(other_path)
    print(f"\nSignificance: A = {args.run.name}  vs  B = {other_path.name}  ({len(qids)} queries)")
    print(f"  {'metric':<14} {'A':>7} {'B':>7} {'A-B':>8} {'p (rand.)':>10} {'t':>7} {'p (t-test)':>10}")
    for name, cutoff, micro, per_query in (
            (f"F1@{args.k}", args.k, micro_f1, per_query_f1),
            (f"Recall@{args.depth}", args.depth, micro_recall, per_query_recall)):
        a = per_query_counts(run, labels, qids, cutoff)
        b = per_query_counts(other, labels, qids, cutoff)
        score_a, score_b = float(micro(a)), float(micro(b))
        p_rand = randomization_test(a, b, micro, args.trials, args.seed)
        t, p_t = paired_t_test(per_query(a), per_query(b))
        print(f"  {name:<14} {score_a:>7.4f} {score_b:>7.4f} {score_a - score_b:>+8.4f} "
              f"{p_rand:>10.4f} {t:>7.2f} {p_t:>10.4f}")
    print(f"  randomization: {args.trials} permutations, seed {args.seed}, on the micro metric; "
          "t-test: on per-query values")


def main():
    args = parse_args()
    labels = load_labels(args.queries)
    qids = load_qids(args.queries)
    run = read_run(args.run)

    missing = [q for q in qids if q not in run]
    if missing:
        print(f"warning: {len(missing)} of {len(qids)} queries have no results in the run")
    if args.queries == "test":
        print("note: test labels are for final reporting only, not for choosing settings")

    p, r, f1 = micro_prf(run, labels, qids, args.k)
    print(f"{args.run.name}  ({len(qids)} {args.queries} queries)")
    print(f"  k={args.k}:  P={p:.4f}  R={r:.4f}  F1={f1:.4f}")
    print(f"  Recall@{args.depth}: {recall_at(run, labels, qids, args.depth):.4f}")

    if args.compare:
        compare(run, args.compare, labels, qids, args)

    if args.sweep:
        print(f"\n{'k':>4} {'P':>7} {'R':>7} {'F1':>7}")
        for k in range(1, args.sweep + 1):
            p, r, f1 = micro_prf(run, labels, qids, k)
            print(f"{k:>4} {p:>7.4f} {r:>7.4f} {f1:>7.4f}")


if __name__ == "__main__":
    main()
