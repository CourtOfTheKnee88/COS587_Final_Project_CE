"""
Plot micro F1 against k (cases predicted per query) for two or more run files.
This makes Figure 2 of the paper: how F1 changes with the cutoff k, and where
the chosen k sits.

F1 is computed with the same code as scripts/eval.py (src.common.metrics), so
the numbers match the eval.py --sweep table.

Usage, from the repository root:
    python scripts/plot_f1_vs_k.py \
        --run runs/bm25_full_year_train_k15.run \
        --run runs/bm25_contexts_sum_year_train.run \
        --label "Full + year" --label "Contexts sum + year" \
        --queries train --max-k 20 --mark-k 6

The figure is saved to paper/figures/f1_vs_k.pdf unless --out is given.

With --metric recall it plots micro Recall@n instead (Figure 3), e.g.
    python scripts/plot_f1_vs_k.py \
        --run runs/bm25_full_year_val_k15.run \
        --run runs/bm25_contexts_sum_year_val.run \
        --label "Full + year" --label "Contexts sum + year" \
        --queries val --metric recall --min-k 10 --max-k 100 --step 10
which is saved to paper/figures/recall_at_n.pdf.
Choose k on train; do not make this plot from test labels.
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed on the server
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))  # so "src" imports work

from src.common.data import QUERY_SETS, load_labels, load_qids  # noqa: E402
from src.common.metrics import micro_prf  # noqa: E402
from src.common.trec import read_run  # noqa: E402

# Colour-blind-safe colours, one per run (Okabe-Ito).
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
MARKERS = ["o", "s", "^", "D", "v", "P"]


def parse_args():
    parser = argparse.ArgumentParser(description="Plot micro F1 vs. k for run files.")
    parser.add_argument("--run", type=Path, action="append", required=True,
                        help="TREC run file; give --run once per run (two or more)")
    parser.add_argument("--label", action="append", default=None,
                        help="Legend label for each --run, in the same order (default: file name)")
    parser.add_argument("--queries", choices=QUERY_SETS, required=True, help="Which query ids and labels to use")
    parser.add_argument("--metric", choices=("f1", "recall"), default="f1",
                        help="f1 = micro F1 at k (default); recall = micro Recall@n")
    parser.add_argument("--min-k", type=int, default=1, help="Smallest k to plot (default 1)")
    parser.add_argument("--max-k", type=int, default=20, help="Largest k to plot (default 20)")
    parser.add_argument("--step", type=int, default=1, help="Step between k values (default 1)")
    parser.add_argument("--mark-k", type=int, default=None, help="Draw a dashed line at the chosen k")
    parser.add_argument("--out", type=Path, default=None,
                        help="Output figure (default paper/figures/f1_vs_k.pdf, or recall_at_n.pdf)")
    args = parser.parse_args()
    if len(args.run) < 2:
        parser.error("give at least two --run files")
    if args.label and len(args.label) != len(args.run):
        parser.error("give one --label per --run, or none")
    if args.out is None:
        name = "f1_vs_k.pdf" if args.metric == "f1" else "recall_at_n.pdf"
        args.out = REPO_ROOT / "paper" / "figures" / name
    return args


def main():
    args = parse_args()
    if args.queries == "test":
        print("note: test labels are for final reporting only, not for choosing k")
    labels = load_labels(args.queries)
    qids = load_qids(args.queries)
    names = args.label or [path.stem for path in args.run]
    ks = list(range(args.min_k, args.max_k + 1, args.step))
    pick = 2 if args.metric == "f1" else 1  # index into micro_prf's (P, R, F1)
    metric_name = "F1" if args.metric == "f1" else "Recall"

    fig, ax = plt.subplots(figsize=(3.4, 2.4))  # one ACM column wide
    for i, (path, name) in enumerate(zip(args.run, names)):
        run = read_run(path)
        values = [micro_prf(run, labels, qids, k)[pick] for k in ks]
        print(f"{name}: " + ", ".join(f"{metric_name}@{k}={v:.4f}" for k, v in zip(ks, values)))
        ax.plot(ks, values, label=name, color=COLORS[i % len(COLORS)],
                marker=MARKERS[i % len(MARKERS)], markersize=3, linewidth=1.5)

    if args.mark_k:
        ax.axvline(args.mark_k, color="0.4", linestyle="--", linewidth=1)
        ax.annotate(f"k = {args.mark_k}", xy=(args.mark_k, 0), xycoords=("data", "axes fraction"),
                    xytext=(3, 4), textcoords="offset points", fontsize=7, color="0.3")

    if args.metric == "f1":
        ax.set_xlabel("k (cases predicted per query)", fontsize=8)
        ax.set_ylabel("Micro F1", fontsize=8)
        ax.set_xticks([k for k in ks if k == 1 or k % 5 == 0])
    else:
        ax.set_xlabel("n (candidates kept per query)", fontsize=8)
        ax.set_ylabel("Micro Recall@n", fontsize=8)
        ax.set_xticks(ks)
    ax.tick_params(labelsize=7)
    ax.grid(axis="y", color="0.9", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
