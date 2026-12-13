"""
COLIEE Task 1 metrics. COLIEE scores the set of cases predicted for each
query with *micro* averaging: counts are summed over all queries first.

    TP = sum over queries of |predicted ∩ relevant|
    P  = TP / total predicted       R = TP / total relevant       F1 = 2PR / (P + R)
"""


def micro_prf(run, labels, qids, k):
    """Micro precision, recall, F1 when the top k of each query's ranking are predicted.

    run: {query id: [doc ids in rank order]}; labels: {query id: [relevant ids]}.
    A query missing from the run predicts nothing but its relevant cases still count.
    """
    tp = predicted = relevant = 0
    for qid in qids:
        gold = set(labels.get(qid, [])) - {qid}
        top = run.get(qid, [])[:k]
        tp += len(gold.intersection(top))
        predicted += len(top)
        relevant += len(gold)
    precision = tp / predicted if predicted else 0.0
    recall = tp / relevant if relevant else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def recall_at(run, labels, qids, k=100):
    """Micro recall of the top k: how many relevant cases the first stage finds."""
    return micro_prf(run, labels, qids, k)[1]


def best_k(run, labels, qids, max_k=20):
    """(k, precision, recall, f1) with the highest micro F1 for k = 1..max_k."""
    best = (0, 0.0, 0.0, 0.0)
    for k in range(1, max_k + 1):
        p, r, f = micro_prf(run, labels, qids, k)
        if f > best[3]:
            best = (k, p, r, f)
    return best
