import argparse
import json
import random
from pathlib import Path
from rank_bm25 import BM25Okapi
from tqdm import tqdm

SEED = 59284107

def normalize_id(case_id):
    """Normalizes case IDs but also preserves leading zeros."""
    case_id = str(case_id).strip()

    if case_id.endswith(".txt"):
        case_id = case_id[:-4]

    return case_id

def load_ids(path):
    """Loads query IDs from split file."""
    with open(path, "r", encoding="utf-8") as file:
        return {
            normalize_id(line)
            for line in file
            if line.strip()
        }

def load_corpus(path):
    """Load the processed legal case corpus."""
    corpus = {}

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            case = json.loads(line)
            case_id = normalize_id(case["id"])

            if case_id in corpus:
                raise ValueError(f"Duplicate case ID: {case_id}")

            corpus[case_id] = case

    print(f"Loaded {len(corpus)} cases.")
    return corpus

def load_qrels(path):
    """Load positive relevance judgements in TREC format."""
    qrels = {}

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            qid, _, docid, relevance = line.split()
            qid = normalize_id(qid)
            docid = normalize_id(docid)

            if float(relevance) > 0:
                qrels.setdefault(qid, set()).add(docid)

    print(f"Loaded relevance judgements for {len(qrels)} queries.")
    return qrels

def load_bm25_run(path):
    """Load ranked BM25 candidates."""
    rankings = {}

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            qid, _, docid, rank, score, tag = line.split()
            qid = normalize_id(qid)
            docid = normalize_id(docid)

            rankings.setdefault(qid, []).append({"docid": docid, "rank": int(rank), "score": float(score)})

    for qid in rankings:
        rankings[qid].sort(key=lambda item: item["rank"])

    print(f"Loaded BM25 rankings for {len(rankings)} queries.")
    return rankings

def get_query_passages(case):
    """Returns citation passages or fall back to full text."""
    passages = [
        text for text in case.get("citation_passages", [])
        if text.strip()
    ]

    if not passages:
        text = case.get("text", "").strip()

        if text:
            passages = [text]

    return passages

def get_candidate_paragraphs(case):
    """Return candidate paragraphs or fall back to full text."""
    paragraphs = [
        text for text in case.get("paragraphs", [])
        if text.strip()
    ]

    if not paragraphs:
        text = case.get("text", "").strip()

        if text:
            paragraphs = [text]

    return paragraphs

def select_best_paragraph(passage, paragraphs):
    """Selects the highest-scoring paragraph using BM25."""
    if not paragraphs:
        return None

    if len(paragraphs) == 1:
        return paragraphs[0]

    tokenized_paragraphs = [
        paragraph.lower().split()
        for paragraph in paragraphs
    ]

    bm25 = BM25Okapi(tokenized_paragraphs)
    scores = bm25.get_scores(passage.lower().split())
    best_index = max(range(len(scores)), key=lambda index: scores[index])

    return paragraphs[best_index]

def select_hard_negatives(qid, rankings, relevant_docs, corpus, num_negatives):
    """Selects highly ranked BM25 non-positive candidates."""
    negatives = []
    seen = set()

    for candidate in rankings.get(qid, []):
        docid = candidate["docid"]

        if docid == qid:
            continue
        if docid in relevant_docs:
            continue
        if docid in seen:
            continue
        if docid not in corpus:
            continue
        if not get_candidate_paragraphs(corpus[docid]):
            continue

        negatives.append(docid)
        seen.add(docid)

        if len(negatives) >= num_negatives:
            break

    return negatives

def build_training_pairs(corpus, qrels, rankings, train_ids, val_ids, num_negatives):
    """Generates labeled passage-paragraph training pairs."""
    overlap = train_ids & val_ids

    if overlap:
        raise ValueError(f"Training and validation overlap: {len(overlap)} IDs")

    eligible_queries = sorted(train_ids & set(qrels) & set(rankings) & set(corpus))

    print(f"Eligible training queries: {len(eligible_queries)}")

    if not eligible_queries:
        raise ValueError("No eligible training queries found.")

    examples = []
    positive_count = 0
    negative_count = 0
    skipped_queries = 0

    for qid in tqdm(eligible_queries, desc="Building training pairs"):
        passages = get_query_passages(corpus[qid])

        if not passages:
            skipped_queries += 1
            continue

        relevant_docs = qrels[qid]

        positive_docs = [
            docid for docid in sorted(relevant_docs)
            if docid in corpus
            and docid != qid
            and get_candidate_paragraphs(corpus[docid])
        ]

        if not positive_docs:
            skipped_queries += 1
            continue

        negative_docs = select_hard_negatives(qid, rankings, relevant_docs, corpus, num_negatives)

        if not negative_docs:
            skipped_queries += 1
            continue

        for passage in passages:
            # Positive 
            for docid in positive_docs:
                paragraphs = get_candidate_paragraphs(corpus[docid])
                paragraph = select_best_paragraph(passage, paragraphs)

                if paragraph is None:
                    continue

                examples.append({"qid": qid, "docid": docid, "query": passage, "document": paragraph, "label": 1})

                positive_count += 1

            # Negative
            for docid in negative_docs:
                paragraphs = get_candidate_paragraphs(corpus[docid])
                paragraph = select_best_paragraph(passage, paragraphs)

                if paragraph is None:
                    continue

                examples.append({"qid": qid, "docid": docid, "query": passage, "document": paragraph, "label": 0})

                negative_count += 1

    random.Random(SEED).shuffle(examples)

    print("\nTraining pair summary:")
    print(f"Positive examples: {positive_count}")
    print(f"Negative examples: {negative_count}")
    print(f"Total examples: {len(examples)}")
    print(f"Skipped queries: {skipped_queries}")

    if positive_count == 0 or negative_count == 0:
        raise ValueError(
            "Training data must contain both positive "
            "and negative examples."
        )

    return examples

def write_examples(examples, output_path):
    """Saves training examples in JSONL."""
    output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        for example in examples:
            file.write(json.dumps(example) + "\n")

    print(f"\nTraining examples saved to {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Generate COLIEE cross-encoder training pairs")

    parser.add_argument("--corpus", required=True)
    parser.add_argument("--qrels", required=True)
    parser.add_argument("--bm25-run", required=True)
    parser.add_argument("--train-ids", required=True)
    parser.add_argument("--val-ids", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-negatives", type=int, default=4)

    args = parser.parse_args()

    if args.num_negatives < 1:
        parser.error("num-negatives must be positive")

    corpus = load_corpus(args.corpus)
    qrels = load_qrels(args.qrels)
    rankings = load_bm25_run(args.bm25_run)

    train_ids = load_ids(args.train_ids)
    val_ids = load_ids(args.val_ids)

    examples = build_training_pairs(corpus, qrels, rankings, train_ids, val_ids, args.num_negatives)

    write_examples(examples, args.output)

if __name__ == "__main__":
    main()
    


