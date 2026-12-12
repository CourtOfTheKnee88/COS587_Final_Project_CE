"""
Shared loaders for the COLIEE Task 1 files, so run.py, eval.py and the
reranker all read queries, labels and the corpus the same way.

Query sets:
    train, val  ids from splits/*_qids.txt; candidates = the train case pool
    test        ids from task1_test_no_labels_2026.json; candidates = the test pool
"""
import json
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
SPLITS_DIR = REPO_ROOT / "splits"
RUNS_DIR = REPO_ROOT / "runs"

TRAIN_LABELS = RAW_DIR / "task1_train_files_2026" / "clean_task1_train_labels_2026.json"
TEST_QUERIES = RAW_DIR / "task1_test_no_labels_2026.json"
TEST_LABELS = RAW_DIR / "task1_test_labels_2026.json"  # final scores only, never for tuning

# Which processed files belong to each query set's candidate pool.
POOLS = {
    "train": {"corpus": "coliee_corpus.jsonl", "contexts": "citation_contexts.jsonl",
              "index": "coliee_index.json"},
    "test": {"corpus": "coliee_test_corpus.jsonl", "contexts": "citation_contexts_test.jsonl",
             "index": "coliee_test_index.json"},
}
QUERY_SETS = ("train", "val", "test")


def pool_for(query_set):
    """'train' and 'val' queries search the train pool; 'test' searches the test pool."""
    return POOLS["test" if query_set == "test" else "train"]


def read_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_qids(query_set):
    """Query case ids (e.g. '008447.txt') in a fixed order."""
    if query_set == "test":
        return sorted(read_json(TEST_QUERIES))
    with open(SPLITS_DIR / f"{query_set}_qids.txt", "r", encoding="utf-8") as file:
        return [line.strip() for line in file if line.strip()]


def load_labels(query_set):
    """{query id: [relevant case ids]}."""
    return read_json(TEST_LABELS if query_set == "test" else TRAIN_LABELS)


def load_corpus(path):
    """Return ({case id: [paragraph texts]}, {case id: year or None}) from a corpus jsonl."""
    case_text = defaultdict(list)
    case_year = {}
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            case_text[record["doc_id"]].append(record["text"])
            case_year[record["doc_id"]] = record.get("year")
    return case_text, case_year


def load_contexts(path):
    """{case id: [citation context texts]} from a citation_contexts jsonl."""
    contexts = defaultdict(list)
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            contexts[record["doc_id"]].append(record["text"])
    return contexts
