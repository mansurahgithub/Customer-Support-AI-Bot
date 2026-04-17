import json
import math
import re
import csv
from collections import Counter
from typing import List, Dict

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "has", "have", "he", "her", "his", "i", "if", "in", "into", "is", "it",
    "its", "me", "my", "not", "of", "on", "or", "our", "she", "that", "the",
    "their", "them", "they", "this", "to", "was", "we", "were", "what",
    "when", "where", "which", "who", "why", "with", "you", "your",
}


def tokenize(text: str) -> List[str]:
    """Lowercase, remove punctuation, split on whitespace."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return [t for t in text.split() if len(t) > 1 and t not in STOPWORDS]


class BM25Retriever:
    """
    BM25 retrieval over local policy documents.
    Uses rank_bm25-style scoring: k1=1.5, b=0.75.
    """

    K1 = 1.5
    B = 0.75

    def __init__(self, dataset_path: str):
        self.documents = self._load_documents(dataset_path)

        # Build corpus for BM25
        self.corpus: List[List[str]] = []
        for doc in self.documents:
            # Combine title + all issues + content for richer matching
            combined = doc["title"] + " " + doc["content"]
            # Also add individual issues for better matching
            if "issues" in doc:
                combined += " " + " ".join(doc["issues"])
            self.corpus.append(tokenize(combined))

        self._build_index()

    def _build_index(self):
        N = len(self.corpus)
        self.avgdl = sum(len(d) for d in self.corpus) / N if N > 0 else 1

        # Document frequency for each term
        df: Dict[str, int] = {}
        for doc_tokens in self.corpus:
            for term in set(doc_tokens):
                df[term] = df.get(term, 0) + 1

        # IDF: log((N - df + 0.5) / (df + 0.5) + 1)
        self.idf: Dict[str, float] = {}
        for term, freq in df.items():
            self.idf[term] = math.log((N - freq + 0.5) / (freq + 0.5) + 1)

        self.tf: List[Dict[str, int]] = [Counter(doc) for doc in self.corpus]

    @staticmethod
    def _dedupe_keep_order(items: List[str]) -> List[str]:
        seen = set()
        deduped = []
        for item in items:
            key = item.strip().lower()
            if not key or key in seen:
                continue
            seen.add(key)
            deduped.append(item.strip())
        return deduped

    def _load_documents(self, dataset_path: str) -> List[Dict]:
        if dataset_path.lower().endswith(".json"):
            with open(dataset_path, "r", encoding="utf-8") as f:
                return json.load(f)

        if dataset_path.lower().endswith(".csv"):
            return self._load_documents_from_csv(dataset_path)

        raise ValueError(f"Unsupported dataset format: {dataset_path}")

    def _load_documents_from_csv(self, dataset_path: str) -> List[Dict]:
        grouped: Dict[str, Dict[str, List[str]]] = {}

        with open(dataset_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                category = (row.get("Category") or "General").strip() or "General"
                trouble = (row.get("Trouble") or "").strip()
                solution = (row.get("Solution") or "").strip()
                alt_solution = (row.get("Alternate Solution") or "").strip()
                company_response = (row.get("Company Response") or "").strip()

                if category not in grouped:
                    grouped[category] = {
                        "issues": [],
                        "solutions": [],
                        "responses": [],
                    }

                if trouble:
                    grouped[category]["issues"].append(trouble)
                if solution:
                    grouped[category]["solutions"].append(solution)
                if alt_solution:
                    grouped[category]["solutions"].append(alt_solution)
                if company_response:
                    grouped[category]["responses"].append(company_response)

        documents: List[Dict] = []
        for category, payload in grouped.items():
            issues = self._dedupe_keep_order(payload["issues"])
            solutions = self._dedupe_keep_order(payload["solutions"])
            responses = self._dedupe_keep_order(payload["responses"])
            content = (
                f"{category} policy and support guidance. "
                f"Known issues: {' | '.join(issues[:25])}. "
                f"Suggested solutions: {' | '.join(solutions[:25])}."
            )
            documents.append({
                "title": f"{category} Policy",
                "category": category,
                "content": content,
                "issues": issues,
                "solutions": solutions,
                "responses": responses,
            })

        return documents

    def _score(self, doc_idx: int, query_tokens: List[str]) -> float:
        score = 0.0
        doc_len = len(self.corpus[doc_idx])
        tf_dict = self.tf[doc_idx]
        for term in query_tokens:
            if term not in self.idf:
                continue
            tf = tf_dict.get(term, 0)
            numerator = tf * (self.K1 + 1)
            denominator = tf + self.K1 * (1 - self.B + self.B * doc_len / self.avgdl)
            score += self.idf[term] * (numerator / denominator)
        return score

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = [(i, self._score(i, query_tokens)) for i in range(len(self.documents))]
        scores.sort(key=lambda x: x[1], reverse=True)

        results = []
        for idx, score in scores[:top_k]:
            doc = self.documents[idx].copy()
            doc["score"] = round(score, 4)
            # Return only fields needed for the prompt (not full raw data)
            results.append({
                "title": doc["title"],
                "category": doc["category"],
                "score": doc["score"],
                "relevant_issues": doc.get("issues", []),
                "relevant_solutions": doc.get("solutions", []),
                "sample_responses": doc.get("responses", [])[:3],  # top 3 sample responses
            })

        return results
