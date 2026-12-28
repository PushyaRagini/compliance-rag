"""Hybrid search: BM25 keywords + vectors, merged with reciprocal rank fusion, then reranked."""

import math
from collections import Counter
from functools import lru_cache
from typing import Protocol

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .models import Chunk, Hit
from .text import query_concepts, tokenize


class BM25:
    """Classic keyword ranking. Strong on exact terms such as '17a-4' or 'CET1'."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.counts = [Counter(d) for d in docs]
        self.lengths = np.array([len(d) for d in docs], dtype=float)
        self.avg = self.lengths.mean()
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.max_idf = math.log(1 + (n + 0.5) / 0.5)  # weight of a word we have never seen

    def scores(self, terms: list[str]) -> np.ndarray:
        out = np.zeros(len(self.counts))
        for term in set(terms):
            if term not in self.idf:
                continue
            tf = np.array([c[term] for c in self.counts], dtype=float)
            norm = self.k1 * (1 - self.b + self.b * self.lengths / self.avg)
            out += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
        return out


class Embedder(Protocol):
    def fit(self, texts: list[str]) -> np.ndarray: ...
    def query(self, text: str) -> np.ndarray: ...


class LocalEmbedder:
    """Latent semantic analysis (TF-IDF + SVD). Runs offline with no download."""

    def __init__(self, dims: int = 64):
        self.vectorizer = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, sublinear_tf=True)
        self.dims = dims

    def fit(self, texts: list[str]) -> np.ndarray:
        matrix = self.vectorizer.fit_transform(texts)
        dims = max(1, min(self.dims, min(matrix.shape) - 1))
        self.svd = TruncatedSVD(n_components=dims, random_state=0)
        return _unit(self.svd.fit_transform(matrix))

    def query(self, text: str) -> np.ndarray:
        return _unit(self.svd.transform(self.vectorizer.transform([text])))[0]


@lru_cache
def _load(kind: str, name: str):
    """Load each neural model once, even though every access scope has its own index."""
    import sentence_transformers

    return getattr(sentence_transformers, kind)(name)


class NeuralEmbedder:
    """Sentence-transformer model. Better at paraphrases; downloads a model once."""

    PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, name: str = "BAAI/bge-small-en-v1.5"):
        self.model = _load("SentenceTransformer", name)

    def fit(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True)

    def query(self, text: str) -> np.ndarray:
        return self.model.encode(self.PREFIX + text, normalize_embeddings=True)


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


class LocalReranker:
    """Scores question and passage together: weighted word coverage, extra for headings."""

    def __init__(self, bm25: BM25):
        self.bm25 = bm25

    def score(self, query: str, chunks: list[Chunk]) -> list[float]:
        concepts = query_concepts(query)
        return [
            coverage(concepts, tokenize(c.search_text), self.bm25)
            + 0.5 * coverage(concepts, tokenize(f"{c.citation} {c.heading}"), self.bm25)
            for c in chunks
        ]


class NeuralReranker:
    def __init__(self, name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = _load("CrossEncoder", name)

    def score(self, query: str, chunks: list[Chunk]) -> list[float]:
        return [float(s) for s in self.model.predict([(query, c.search_text) for c in chunks])]


def coverage(concepts: list[set[str]], tokens: list[str], bm25: BM25) -> float:
    """Share of the question's meaning found in the passage, from 0 to 1.

    Rare words weigh more, and a word that is nowhere in our documents weighs the most.
    That is what makes "What is the GDPR fine?" score low.
    """
    if not concepts:
        return 0.0
    have = set(tokens)
    total = matched = 0.0
    for options in concepts:
        weight = min(bm25.idf.get(t, bm25.max_idf) for t in options)
        total += weight
        if options & have:
            matched += weight
    return matched / total if total else 0.0


class Retriever:
    def __init__(self, chunks: list[Chunk], backend: str = "local", candidates: int = 20):
        if backend not in ("local", "neural"):
            raise ValueError(f"unknown backend: {backend}")
        self.chunks = chunks
        self.candidates = candidates
        texts = [c.search_text for c in chunks]
        self.tokens = [tokenize(t) for t in texts]
        self.bm25 = BM25(self.tokens)
        self.embedder: Embedder = LocalEmbedder() if backend == "local" else NeuralEmbedder()
        self.vectors = self.embedder.fit(texts)
        self.reranker = LocalReranker(self.bm25) if backend == "local" else NeuralReranker()

    def _top(self, scores: np.ndarray) -> list[int]:
        found = np.flatnonzero(scores > 0)
        return [int(i) for i in found[np.argsort(-scores[found], kind="stable")]][: self.candidates]

    def search(self, query: str, top_k: int, mode: str = "rerank") -> list[Hit]:
        """mode is one of keyword, vector, hybrid, rerank. The evals compare all four."""
        terms = [t for options in query_concepts(query) for t in options]
        rankings = []
        if mode != "vector":
            rankings.append(self._top(self.bm25.scores(terms)))
        if mode != "keyword":
            rankings.append(self._top(self.vectors @ self.embedder.query(query)))
        fused: dict[int, float] = {}
        for ranking in rankings:  # reciprocal rank fusion: no score scaling needed
            for rank, i in enumerate(ranking):
                fused[i] = fused.get(i, 0.0) + 1 / (60 + rank)
        order = sorted(fused, key=lambda i: -fused[i])[: self.candidates]
        scores = [fused[i] for i in order]
        if mode == "rerank" and order:
            scores = self.reranker.score(query, [self.chunks[i] for i in order])
        ranked = sorted(zip(order, scores, strict=True), key=lambda pair: -pair[1])
        hits, seen = [], set()
        for i, score in ranked:  # keep the best chunk of each section
            section = self.chunks[i].chunk_id.rsplit("/", 1)[0]
            if section not in seen:
                seen.add(section)
                hits.append(Hit(self.chunks[i], float(score)))
        return hits[:top_k]

    def confidence(self, query: str, hits: list[Hit]) -> float:
        """How well the best passage covers the question. Same scale for both backends."""
        concepts = query_concepts(query)
        return max(
            (coverage(concepts, tokenize(f"{h.chunk.search_text} {h.chunk.parent_text}"), self.bm25)
             for h in hits),
            default=0.0,
        )  # fmt: skip
