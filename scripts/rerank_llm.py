"""
rerank_llm.py

Zero-shot LLM reranking to judge the top BM25 candidates,
cache LLM responses, export relevance features, and record
inference costs.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path
from tqdm import tqdm
from scripts.rerank_cross_encoder import (load_corpus, load_run, write_run)
from src.rerank.llm_judge import (LegalLLMJudge, MODEL_NAME, SYSTEM_PROMPT)

def get_query_text(case):
    """Use citation passages when we can."""

    passages = [
        text
        for text in case.get("citation_passages", [])
        if text.strip()
    ]

    if passages:
        return "\n\n".join(passages)

    return case ["text"]

def get_candidate_text(case):
    """Return candidate case text."""

    paragraphs = [
        text
        for text in case.get("paragraphs", [])
        if text.strip()
    ]

    if paragraphs:
        return "\n\n".join(paragraphs)

    return case["text"]

def make_cache_key(judge, query_text, candidate_text):
    """Identify a judgement by model + prompt"""

    payload = {
        "model": judge.model_name,
        "system_prompt": SYSTEM_PROMPT,
        "prompt": judge.build_prompt(
            query_text,
            candidate_text
        ),
        "max_query_tokens": judge.max_query_tokens,
        "max_candidate_tokens": judge.max_candidate_tokens,
        "max_new_tokens": 8,
        "do_sample": False,
        "cache_version": 1
    }

    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False)

    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

def load_cache(cache_path):
    """Load saved LLM judgements."""

    cache = {}

    if not cache_path.exists():
        return cache

    with open(cache_path, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)
            cache[record["key"]] = record["result"]

    print(f"Loaded {len(cache)} cached judgements.")

    return cache

def save_cache_entry(cache_path, key, result):
    """Save judgement."""

    record = {"key": key, "result": result}

    with open(cache_path, "a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")

def write_jsonl(records, output_path):
    """Write records to JSONL file."""
    output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")

    print(f"Saved records to {output_path}")


def rerank_queries(corpus, rankings, judge, cache_path, judge_top_k):
    """Judges BM25 candidates and collects LLM features."""

    cache_path = Path(cache_path)

    cache_path.parent.mkdir(parents=True, exist_ok=True)

    cache = load_cache(cache_path)

    results = {}
    features = []

    stats = {
        "queries": len(rankings),
        "candidates": 0,
        "judged_candidates": 0,
        "unjudged_candidates": 0,
        "valid_responses": 0,
        "invalid_responses": 0,
        "yes_responses": 0,
        "no_responses": 0,
        "cache_hits": 0,
        "cache_misses": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "inference_time_seconds": 0.0
    }

    start_time = time.perf_counter()

    for qid, candidates in tqdm(rankings.items(), desc="LLM reranking"):
        if qid not in corpus:
            raise KeyError(f"Query not found in corpus: {qid}")

        query_text = get_query_text(corpus[qid])

        query_results = []

        for position, candidate in enumerate(candidates, start=1):
            docid = candidate["docid"]

            if docid not in corpus:
                raise KeyError(f"Candidate not found in corpus: {docid}")

            stats["candidates"] += 1

            feature = {
                "qid": qid,
                "docid": docid,
                "bm25_rank": candidate["rank"],
                "bm25_score": candidate["score"],
                "llm_score": None,
                "llm_judged": False,
                "llm_valid": None,
                "llm_response": None
            }

            if position <= judge_top_k:
                candidate_text = get_candidate_text(corpus[docid])
                key = make_cache_key(judge, query_text, candidate_text)

                if key in cache:
                    judgment = cache[key]
                    stats["cache_hits"] += 1
                else:
                    judgment = judge.judge_case(query_text, candidate_text)

                    stats["cache_misses"] += 1
                    stats["input_tokens"] += (judgment["input_tokens"])
                    stats["output_tokens"] += (judgment["output_tokens"])
                    stats["inference_time_seconds"] += (judgment["inference_time_seconds"])
                    cache[key] = judgment

                    save_cache_entry(cache_path, key, judgment)

                feature["llm_score"] = judgment["score"]
                feature["llm_judged"] = True
                feature["llm_valid"] = judgment["valid"]
                feature["llm_response"] = judgment["response"]
                stats["judged_candidates"] += 1

                if judgment["valid"]:
                    stats["valid_responses"] += 1

                    if judgment["score"] == 1:
                        stats["yes_responses"] += 1
                    else:
                        stats["no_responses"] += 1

                    query_results.append({"docid": docid, "score": float(judgment["score"]), "bm25_rank": candidate["rank"]})
                else:
                    stats["invalid_responses"] += 1
            else:
                stats["unjudged_candidates"] += 1

            features.append(feature)

        # Rank YES before NO.
        # Use original BM25.
        query_results.sort(key=lambda item: (-item["score"], item["bm25_rank"]))

        results[qid] = query_results

    stats["wall_time_seconds"] = (time.perf_counter() - start_time)
    stats["average_inference_seconds_per_call"] = (stats["inference_time_seconds"] / max(stats["cache_misses"], 1))
    stats["average_wall_seconds_per_query"] = (stats["wall_time_seconds"] / max(stats["queries"], 1))

    return results, features, stats

def main():
    parser = argparse.ArgumentParser(description="Zero-shot LLM reranking for COLIEE")

    parser.add_argument("--corpus", required=True)
    parser.add_argument("--bm25-run", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--stats", required=True)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--judge-top-k", type=int, default=20)
    parser.add_argument("--max-query-tokens", type=int, default=1024)
    parser.add_argument("--max-candidate-tokens", type=int, default=2048)

    args = parser.parse_args()

    if not 1 <= args.judge_top_k <= args.top_k:
        parser.error("judge-top-k must be between 1 and top-k")

    if min(args.max_query_tokens, args.max_candidate_tokens) < 1:
        parser.error("Token limits must be positive")

    corpus = load_corpus(args.corpus)
    rankings = load_run(args.bm25_run, top_k=args.top_k)
    judge = LegalLLMJudge(model_name=args.model, max_query_tokens=args.max_query_tokens, max_candidate_tokens=args.max_candidate_tokens)
    results, features, stats = rerank_queries(corpus, rankings, judge, args.cache, args.judge_top_k)

    write_run(results, args.output, tag="b3_llm")
    write_jsonl(features, args.features)

    stats["model"] = args.model
    stats["top_k"] = args.top_k
    stats["judge_top_k"] = args.judge_top_k
    stats["max_query_tokens"] = args.max_query_tokens
    stats["max_candidate_tokens"] = args.max_candidate_tokens
    stats_path = Path(args.stats)

    stats_path.parent.mkdir(parents=True, exist_ok=True)

    with open(stats_path, "w", encoding="utf-8") as file:
        json.dump(stats, file, indent=2)

    print("\nLLM reranking summary:")
    print(json.dumps(stats, indent=2))
    print(f"\nStatistics saved to {stats_path}")

if __name__ == "__main__":
    main()



                

