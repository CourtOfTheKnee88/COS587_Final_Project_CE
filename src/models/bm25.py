"""
BM25 retrieval model.

Scores documents against a query using Okapi BM25 with a non-negative IDF
(the "Lucene accurate" variant in Kamphuis et al., ECIR 2020):

    score(q, d) = sum over terms t in q of
        idf(t) * tf(t, d) * (k1 + 1) / (tf(t, d) + k1 * (1 - b + b * len(d) / avg_len))

    idf(t) = log(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

The model works on tokens, not text. Callers tokenize queries with the same
saved preprocessing config that was used to build the index.

The index holds paragraphs, but COLIEE ranks whole cases, so a case's
score is the score of its best paragraph ("MaxP").

Usage:
    from src.models.bm25 import BM25Model

    model = BM25Model(corpus_index, k1=0.9, b=0.4)
    results = model.search_cases(query_tokens, k=100, exclude="000002.txt")
"""
import math
from collections import Counter

import numpy as np

class BM25Model:
    """
    BM25 ranking over a pre-built inverted index.

    Expected index interface (to confirm with the indexing code):
        num_docs            N, the number of documents in the collection
        avg_doc_length      average document length in tokens
        doc_lengths         length in tokens of each document
        vocabulary()        every term in the index
        df(term)            number of documents containing the term
        postings(term)      (paragraph_ids, term_frequencies) for documents containing the term

    IDF values are computed once, when the model is created. Length
    normalizations are recomputed whenever k1 or b change.
    """
    def __init__(self, corpus_index, k1=0.9, b=0.4):
        """
        Args:
            corpus_index: Inverted index for one collection (papers or paragraphs).
            k1 (float): Term frequency saturation. Higher values let repeated
                terms keep adding to the score for longer. Must be 0 or more.
            b (float): Document length normalization, from 0 (none) to 1 (full).
        """
        self.corpus_index = corpus_index
        self.idf = self._compute_idf()
        self._doc_lengths = np.asarray(corpus_index.doc_lengths, dtype=np.float64)
        self._postings_cache = {} # term -> (dock numbers, term frequencies) as arrays
        self.set_params(k1, b)

        case_ids = corpus_index._case_ids                      # one entry per paragraph
        self.case_names = sorted(set(case_ids))               # "000002.txt", ...
        self.case_pos = {c: i for i, c in enumerate(self.case_names)}
        self.para_case = np.array([self.case_pos[c] for c in case_ids], dtype=np.int32)

    def set_params(self, k1, b):
        """
        Change k1 and b, and recompute the length normalizations that depend on them.

        Cheaper than creating a new model during tuning, since IDF does not
        depend on k1 or b and is not recomputed.

        Args:
            k1 (float): Must be 0 or more.
            b (float): Must be between 0 and 1.

        Raises:
            ValueError: If k1 or b is out of range.
        """
        self._validate_params(k1, b)
        self.k1 = k1
        self.b = b
        self.length_norm = self._compute_length_norm()

    def case_scores(self, query_tokens):
        """Each case's score = its best paragraph's score (the 'MaxP' rule)."""
        para_scores = self.score_all(query_tokens)
        scores = np.zeros(len(self.case_names), dtype=np.float64)
        np.maximum.at(scores, self.para_case, para_scores)
        return scores

    def search_cases(self, query_tokens, k=100, exclude=None, allowed=None):
        """Top-k (case_id, score). exclude: a case id to drop (the query itself).
        allowed: optional boolean numpy array over self.case_names (e.g. year filter)."""
        return self.top_cases(self.case_scores(query_tokens), k, exclude, allowed)

    def top_cases(self, scores, k=100, exclude=None, allowed=None):
        """Top-k (case_id, score) from an array of case scores (one per
        self.case_names entry). Used directly when several queries' case
        scores are combined, e.g. one query per citation context."""
        scores = scores.copy()
        if allowed is not None:
            scores[~allowed] = 0.0
        if exclude is not None and exclude in self.case_pos:
            scores[self.case_pos[exclude]] = 0.0
        candidates = np.flatnonzero(scores)
        # Highest score first; ties broken by case order so runs are reproducible.
        order = candidates[np.lexsort((candidates, -scores[candidates]))][:k]
        return [(self.case_names[i], float(scores[i])) for i in order]
    
    def score_all(self, query_tokens):
        """BM25 score of every paragraph (numpy array, 0 where no query term matches)."""
        scores = np.zeros(self.corpus_index.num_docs, dtype=np.float64)
        k1_plus_1 = self.k1 + 1
        for term, query_count in Counter(query_tokens).items():
            idf = self.idf.get(term)
            if idf is None:
                continue
            doc_numbers, term_frequencies = self._postings_array(term)
            weight = query_count * idf * k1_plus_1
            scores[doc_numbers] += weight * term_frequencies / (term_frequencies + self.length_norm[doc_numbers])
        return scores
    
    def _term_score(self, idf, tf, paragraph_number):
        """
        BM25 contribution of one query term to one document.

        Args:
            idf (float): The term's IDF.
            tf (int): How many times the term appears in the document.
            paragraph_number (int): The document's internal number.
        
        Returns:
            float: idf * tf * (k1 + 1) / (tf + length normalization).
        """
        return idf * tf * (self.k1 + 1) / (tf + self.length_norm[paragraph_number])
    
    
    def _compute_idf(self):
        """
        Compute the IDF of every term in the index.

        Uses log(1 + (N - df + 0.5) / (df + 0.5)), which stays positive even for terms
        in more than half the documents.

        Returns:
            dict: term -> IDF.
        """
        num_docs = self.corpus_index.num_docs
        idf = {}
        for term in self.corpus_index.vocabulary():
            df = self.corpus_index.df(term)
            idf[term] = math.log(1 + (num_docs - df + 0.5) / (df + 0.5))
        return idf

    def _compute_length_norm(self):
        """
        Compute each document's length normalization for the current k1 and b.

        This is the document-only part of the BM25 denominator,
        k1 * (1 - b + b * len(d) / avg_len), computed once per document instead of
        once per document per query term.

        Returns:
            Numpy array of Per-document values, in the same order as the index's doc_lengths.
        """
        avg_length = self.corpus_index.avg_doc_length
        # return [
        #     self.k1 * (1 - self.b + self.b * length / avg_length)
        #     for length in self.corpus_index.doc_lengths
        # ]
        return self.k1 * (1 - self.b + self.b * self._doc_lengths / avg_length)
    
    def _postings_array(self, term):
        """
        Return a term's postings as numpy arrays, converting them on first use.

        The index stores postings as Python lists. Converting a long list takes
        a few ms, so the result is cached: during tuning, the same query terms are
        searched once per grid cell.
        """
        cached = self._postings_cache.get(term)
        if cached is None:
            paragraph_numbers, term_frequencies = self.corpus_index.postings(term)
            cached = (
                np.asarray(paragraph_numbers, dtype=np.int32),
                np.asarray(term_frequencies, dtype=np.float32),
            )
            self._postings_cache[term] = cached
        return cached
    
    @staticmethod
    def _validate_params(k1, b):
        """
        Check that k1 and b are in range.

        Raises:
            ValueError: If k1 is negative or b is outside [0, 1].
        """
        if k1 < 0 or not 0 <= b <= 1:
            raise ValueError(
                f"Invalid BM25 parameters: k1 must be 0 or more and b must be "
                f"between 0 and 1; got k1={k1}, b={b}."
            )