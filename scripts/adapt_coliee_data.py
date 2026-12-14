import argparse
import json
from pathlib import Path

def load_paragraphs(path):
    cases = {}

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)
            case_id = str(record["doc_id"])
            text = record["text"].strip()

            if case_id not in cases:
                cases[case_id] = {
                    "id": case_id,
                    "year": record.get("year"),
                    "is_query": False,
                    "text": "",
                    "paragraphs": [],
                    "citation_passages": [],
                }

            if text:
                cases[case_id]["paragraphs"].append(text)

    for case in cases.values():
        case["text"] = "\n\n".join(case["paragraphs"])

    print(f"Loaded {len(cases)} cases.")

    return cases

def load_citation_contexts(path, cases):
    context_count = 0

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)
            case_id = str(record["doc_id"])
            text = record["text"].strip()

            if case_id not in cases:
                raise ValueError(f"Context references unknown case: {case_id}")

            if text:
                cases[case_id]["citation_passages"].append(text)
                context_count += 1

    print(f"Loaded {context_count} citation contexts.")

def load_labels(path):
    with open(path, "r", encoding="utf-8") as file:
        labels = json.load(file)

    if not isinstance(labels, dict):
        raise ValueError("Expected a JSON dictionary of labels.")

    cleaned = {}

    for qid, relevant_docs in labels.items():
        if not isinstance(relevant_docs, list):
            raise ValueError(f"Invalid labels for query {qid}")

        cleaned[str(qid)] = sorted({
            str(docid)
            for docid in relevant_docs
            if str(docid) != str(qid)
        })

    print(f"Loaded labels for {len(cleaned)} queries.")

    return cleaned

def load_unlabeled_queries(path):
    with open(path, "r", encoding="utf-8") as file:
        queries = json.load(file)

    if not isinstance(queries, dict):
        raise ValueError("Expected a JSON dictionary of query IDs.")

    query_ids = {str(qid): [] for qid in queries}

    print(f"Loaded {len(query_ids)} unlabeled queries.")

    return query_ids

def mark_queries(cases, labels):
    missing_queries = set(labels) - set(cases)

    if missing_queries:
        raise ValueError(
            f"{len(missing_queries)} labeled queries are missing "
            f"from the corpus: {sorted(missing_queries)[:5]}"
        )

    for qid in labels:
        cases[qid]["is_query"] = True

    print(f"Marked {len(labels)} query cases.")

def write_corpus(cases, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        for case_id in sorted(cases):
            file.write(json.dumps(cases[case_id], ensure_ascii=False, allow_nan=False,) + "\n")

    print(f"Neural corpus saved to: {output_path}")

def write_qrels(labels, output_path):
    output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0

    with open(output_path, "w", encoding="utf-8") as file:
        for qid in sorted(labels):
            for docid in labels[qid]:
                file.write(f"{qid} 0 {docid} 1\n")
                count += 1

    print(f"Saved {count} positive relevance judgments.")
    print(f"Qrels saved to: {output_path}")

def summarize(cases, labels, labeled=True):
    paragraph_count = sum(len(case["paragraphs"])
        for case in cases.values()
    )

    context_count = sum(
        len(case["citation_passages"])
        for case in cases.values()
    )

    fallback_queries = sum(
        not cases[qid]["citation_passages"]
        for qid in labels
    )

    missing_relevant = {
        docid
        for relevant_docs in labels.values()
        for docid in relevant_docs
        if docid not in cases
    }

    print("\n--- Adapted Dataset Summary ---")
    print(f"Total cases: {len(cases)}")
    print(f"Total paragraphs: {paragraph_count}")
    print(f"Total citation contexts: {context_count}")
    print(f"Total queries: {len(labels)}")
    print(f"Queries requiring fallback: {fallback_queries}")

    if labeled:
        print(f"Missing relevant case IDs: {len(missing_relevant)}")
    else:
        print("Relevance judgments: not loaded")

    if missing_relevant:
        print(
            "WARNING: Some relevant cases are missing "
            "from the processed corpus."
        )
        print("Examples:", sorted(missing_relevant)[:5])

def main():
    parser = argparse.ArgumentParser(
        description="Adapt COLIEE data for neural reranking."
    )

    parser.add_argument("--corpus", required=True)
    parser.add_argument("--contexts", required=True)

    query_source = parser.add_mutually_exclusive_group(
        required=True
    )

    query_source.add_argument("--labels")
    query_source.add_argument("--query-ids")

    parser.add_argument("--output-corpus", required=True)
    parser.add_argument("--output-qrels")

    args = parser.parse_args()

    if args.labels and not args.output_qrels:
        parser.error("--labels requires --output-qrels")

    if args.query_ids and args.output_qrels:
        parser.error(
            "--output-qrels cannot be used with unlabeled queries"
        )

    cases = load_paragraphs(args.corpus)

    load_citation_contexts(args.contexts, cases)

    if args.labels:
        labels = load_labels(args.labels)
        labeled = True
    else:
        labels = load_unlabeled_queries(args.query_ids)
        labeled = False

    mark_queries(cases, labels)
    summarize(cases, labels, labeled=labeled)
    write_corpus(cases, args.output_corpus)

    if labeled:
        write_qrels(labels, args.output_qrels)

    print("\nDATA ADAPTATION COMPLETE.")


if __name__ == "__main__":
    main()

