"""Read and write TREC run files: one line per result,

    query_id Q0 doc_id rank score tag

e.g. "008447.txt Q0 072495.txt 1 23.4123 bm25". Ids keep their ".txt" so they
match the label files.
"""
from collections import defaultdict
from pathlib import Path


def write_run(path, results, tag):
    """results: {query id: [(doc id, score), ...] in rank order}."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as out:
        for query_id, ranked in results.items():
            for rank, (doc_id, score) in enumerate(ranked, 1):
                out.write(f"{query_id} Q0 {doc_id} {rank} {score:.4f} {tag}\n")


def read_run(path):
    """{query id: [doc ids in rank order]}."""
    ranked = defaultdict(list)
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            query_id, _, doc_id, rank, score, *_ = line.split()
            ranked[query_id].append((int(rank), doc_id))
    return {q: [d for _, d in sorted(pairs)] for q, pairs in ranked.items()}
