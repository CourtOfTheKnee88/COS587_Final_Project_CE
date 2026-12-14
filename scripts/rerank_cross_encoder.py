"""
rerank_cross_encoder.py

Cross-encoder reranking pipline which reads the processed corpus
and BM25 candidate rankings, reranks candidates using a pretrained
cross-encoder, and writes the results in TREC format. 
"""

import argparse
import json
from pathlib import Path
from tqdm import tqdm
from src.rerank.cross_encoder import LegalCrossEncoder, MODEL_NAME

def load_corpus(corpus_path):
    """
    Load legal cases from JSONL corpus.
    """

    corpus = {}

    with open(corpus_path, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            case = json.loads(line)
            case_id = str(case["id"])

            if case_id in corpus:
                raise ValueError(f"Duplicate case ID: {case_id}")

            corpus[case_id] = case

    print(f"Loaded {len(corpus)} legal cases.")

    return corpus

def load_run(run_path, top_k=100):
    """
    Load candidate rankings from TREC run file.

    The format is:
    qid Q0 docid rank score tag
    """

    rankings = {}

    with open(run_path, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            qid, _, docid, rank, score, tag = line.split()

            rankings.setdefault(qid, []).append({"docid": docid, "rank": int(rank), "score": float(score)})

    for qid in rankings:
        rankings[qid].sort(key=lambda item: item["rank"])
        rankings[qid] = rankings[qid][:top_k]

    print(f"Loaded BM25 rankings for {len(rankings)} queries.")

    return rankings

def rerank_queries(corpus, rankings, reranker):
    """
    Rerank BM25 candidates using cross-encoder scores.
    """

    results = {}
    fallback_count = 0

    for qid, candidates in tqdm(rankings.items(), desc="Reranking queries"):
        if qid not in corpus:
            raise KeyError(f"Query not found in corpus: {qid}")

        query_case = corpus[qid]

        citation_passages = [
            text for text in query_case.get("citation_passages", [])
            if text.strip()
        ]

        # Fall back to the query text if citation passages aren't available
        if not citation_passages:
            citation_passages = [query_case["text"]]
            fallback_count += 1

        query_results = []

        for candidate in candidates:
            docid = candidate["docid"]

            if docid not in corpus:
                raise KeyError(f"Candidate not found in corpus: {docid}")

            candidate_case = corpus[docid]

            paragraphs = [
                text for text in candidate_case.get("paragraphs", [])
                if text.strip()
            ]

            if not paragraphs:
                paragraphs = [candidate_case["text"]]

            score = reranker.score_case(citation_passages, paragraphs)

            query_results.append({"docid": docid, "score": score})

        query_results.sort(key=lambda item: item["score"], reverse=True)

        results[qid] = query_results

    print(f"Queries requiring full-text fallback: {fallback_count}")

    return results

def write_run(results, output_path, tag="cross_encoder"):
    """
    Write reranked candidates in TREC.
    """

    output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        for qid, candidates in results.items():
            for rank, candidate in enumerate(candidates, start=1):
                docid = candidate["docid"]
                score = candidate["score"]

                file.write(
                    f"{qid} Q0 {docid} {rank} "
                    f"{score:.8f} {tag}\n"
                )

    print(f"Results saved to {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Cross-encoder reranking for COLIEE Task 1")

    parser.add_argument("--corpus", required=True, help="Path to the processed JSONL corpus")
    parser.add_argument("--bm25-run", required=True, help="Path to the BM25 candidate run")
    parser.add_argument("--output", required=True, help="Path to the output TREC run")
    parser.add_argument("--max-pairs", type=int, default=0, help="Maximum neural pairs per candidate; 0 means exhaustive")
    parser.add_argument("--top-k", type=int, default=100, help="Number of candidates to rerank per query")
    parser.add_argument("--batch-size", type=int, default=32, help="Cross-encoder prediction batch size")
    parser.add_argument("--model", default=MODEL_NAME, help="Pretrained model name or fine-tuned checkpoint path")
    parser.add_argument("--tag", default="cross_encoder", help="TREC run identifier")

    args = parser.parse_args()

    if args.top_k < 1 or args.batch_size < 1:
        parser.error("top-k and batch-size must be positive")

    if args.max_pairs < 0:
        parser.error("max-pairs cannot be negative")

    corpus = load_corpus(args.corpus)
    rankings = load_run(args.bm25_run, top_k=args.top_k)

    reranker = LegalCrossEncoder(
        model_name=args.model,
        batch_size=args.batch_size,
        max_pairs=args.max_pairs
    )

    results = rerank_queries(corpus, rankings, reranker)

    write_run(results, args.output, tag=args.tag)


if __name__ == "__main__":
    main()