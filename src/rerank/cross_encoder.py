"""
cross_encoder.py

Pretrianed cross-encoder for COLIEE, scoring citation passages against candidate
case paragraphs, using the maximum relevance score for each candidate. 
"""

import torch
from sentence_transformers import CrossEncoder

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

class LegalCrossEncoder:

    def __init__(self, model_name=MODEL_NAME, batch_size=32):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.batch_size = batch_size

        print(f"Loading cross-encoder: {model_name}")
        print(f"Using device: {self.device}")

        self.model = CrossEncoder(model_name, device=self.device, max_length=512)

    def score_case(self, citation_passages, paragraphs):
        """
        This returns our max relevance score  for all
        citation passage and paragraph pairs.
        """

        citation_passages = [text for text in citation_passages if text.strip()]
        paragraphs = [text for text in paragraphs if text.strip()]

        if not citation_passages or not paragraphs:
            raise ValueError("Cannot score empty passages or paragraphs.")

        best_score = float("-inf")
        batch = []

        for passage in citation_passages:
            for paragraph in paragraphs:
                batch.append((passage, paragraph))

                if len(batch) >= self.batch_size:
                    scores = self.model.predict(batch, batch_size=self.batch_size, show_progress_bar=False)
                    best_score = max(best_score, float(max(scores)))
                    batch = []

        if batch:
            scores = self.model.predict(batch, batch_size=self.batch_size, show_progress_bar=False)
            best_score = max(best_score, float(max(scores)))

        return best_score

def main():
    reranker = LegalCrossEncoder()

    citation_passages = [
        "The court considered the standard of review "
        "for an immigration officer's decision."
    ]

    candidates = {
        "case_001": [
            "The application concerned judicial review "
            "of an immigration decision.",
            "The court examined whether the officer's "
            "decision was reasonable."
        ],
        "case_002": [
            "The dispute concerned the ownership "
            "of commercial property.",
            "The parties disagreed over the terms "
            "of the lease."
        ],
        "case_003": [
            "The Federal Court reviewed the legal "
            "standard of reasonableness.",
            "The immigration officer's findings "
            "were challenged by the applicant."
        ]
    }

    results = []

    for case_id, paragraphs in candidates.items():
        score = reranker.score_case(citation_passages, paragraphs)

        results.append((case_id, score))

    results.sort(key=lambda item: item[1], reverse=True)

    print("\nRe-ranked candidate cases:")

    for rank, (case_id, score) in enumerate(results, start=1):
        print(f"{rank}. {case_id}: {score:.4f}")

if __name__ == "__main__":
    main()