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
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so "src" imports work

from src.common.data import QUERY_SETS, load_labels, load_qids  # noqa: E402
from src.common.metrics import micro_prf, recall_at  # noqa: E402
from src.common.trec import read_run  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Micro P/R/F1 for a COLIEE Task 1 run file.")
    parser.add_argument("--run", type=Path, required=True, help="TREC run file")
    parser.add_argument("--queries", choices=QUERY_SETS, required=True, help="Which query ids and labels to use")
    parser.add_argument("--k", type=int, default=5, help="Cases predicted per query (default 5)")
    parser.add_argument("--sweep", type=int, default=None, help="Also print P/R/F1 for k = 1..N")
    parser.add_argument("--depth", type=int, default=100, help="Depth for the recall line (default 100)")
    return parser.parse_args()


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

    if args.sweep:
        print(f"\n{'k':>4} {'P':>7} {'R':>7} {'F1':>7}")
        for k in range(1, args.sweep + 1):
            p, r, f1 = micro_prf(run, labels, qids, k)
            print(f"{k:>4} {p:>7.4f} {r:>7.4f} {f1:>7.4f}")


if __name__ == "__main__":
    main()
