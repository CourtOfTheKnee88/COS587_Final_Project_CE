from src.model.bm25 import BM25Model

REPO_ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = REPO_ROOT / "data" / "processed" 
DEFAULT_OUTPUT_DIR = REPO_ROOT / "splits"


def main():
    corpus_index = INDEX_DIR/"coliee_index.jsonl"
    model = BM25Model(corpus_index, k1=0.9, b=0.4)
    results = model.search(query_tokens, k=100)

if __name__ == "__main__":
    main()