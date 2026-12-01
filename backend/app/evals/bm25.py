from collections import Counter, defaultdict
from math import log1p
from statistics import mean

from ..retrieval.bm25 import B, K1, tokens


class BM25:
    def __init__(self, chunks, questions):
        query_terms = {token for question in questions for token in tokens(question)}
        self.postings = defaultdict(dict)
        lengths = {}
        for row in chunks:
            counts = Counter(tokens(" ".join([*row["heading_path"], row["content"]])))
            chunk_id = row["chunk_id"]
            lengths[chunk_id] = counts.total()
            for term in query_terms.intersection(counts):
                self.postings[term][chunk_id] = counts[term]
        average = mean(lengths.values()) or 1
        self.penalties = {chunk_id: K1 * (1 - B + B * length / average) for chunk_id, length in lengths.items()}
        self.size = len(lengths)

    def search(self, question, limit):
        scores = defaultdict(float)
        for term in sorted(set(tokens(question))):
            matches = self.postings.get(term, {})
            if not matches:
                continue
            idf = log1p((self.size - len(matches) + 0.5) / (len(matches) + 0.5))
            for chunk_id, frequency in matches.items():
                scores[chunk_id] += idf * frequency * (K1 + 1) / (frequency + self.penalties[chunk_id])
        top = sorted(scores, key=lambda key: (-scores[key], key))[:limit]
        return [{"chunk_id": key, "score": scores[key]} for key in top]
