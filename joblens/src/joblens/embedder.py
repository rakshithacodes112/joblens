"""Text embedding providers for JobLens.

Supports:
1. `LexicalHashEmbedder`: Fast, deterministic 384-d L2-normalized feature-hashing
   embedder with tech-token preservation (`c++`, `c#`, `node.js`, `ci/cd`, `k8s`)
   and bigram + canonical skill weighting. Requires zero model downloads.
2. `SemanticEmbedder`: True dense semantic embeddings using SentenceTransformers
   or HuggingFace Transformers + PyTorch mean pooling (`all-MiniLM-L6-v2` / `bge-small-en`).
"""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from collections import Counter

import numpy as np

from joblens.skills import extract_skills

TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9\+\#\.\-/]{0,30}")

STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "will", "have", "has", "had", "you", "your", "our", "their", "about", "into",
        "over", "such", "more", "than", "also", "been", "being", "can", "could",
        "would", "should", "may", "might", "must", "shall", "not", "but", "all",
        "any", "each", "other", "some", "work", "working", "team", "role", "job",
        "company", "experience", "strong", "ability", "skills", "looking", "join",
        "responsibilities", "requirements", "qualifications", "preferred", "including",
    }
)


def tokenize_tech_text(text: str) -> list[str]:
    """Tokenize text while preserving programming tokens like C++, C#, Node.js, CI/CD."""
    lowered = text.lower()
    raw = TOKEN_PATTERN.findall(lowered)
    tokens: list[str] = []
    for tok in raw:
        cleaned = tok.strip(".-/")
        if len(cleaned) < 2 and cleaned not in {"c", "r"}:
            continue
        if cleaned in STOPWORDS:
            continue
        tokens.append(cleaned)
    return tokens


def _hash_bucket(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little")
    bucket = val % dim
    sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
    return bucket, sign


class BaseEmbedder(ABC):
    dim: int
    name: str

    @abstractmethod
    def embed(self, text: str) -> np.ndarray:
        """Return a 1D L2-normalized float32 vector of shape (dim,)."""

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self.embed(t) for t in texts]).astype(np.float32, copy=False)


class LexicalHashEmbedder(BaseEmbedder):
    """Deterministic, zero-dependency 384-d signed feature-hashing embedder."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.name = f"lexical-hash-{dim}d"

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize_tech_text(text)
        if not tokens:
            return vec

        counts = Counter(tokens)
        for tok, freq in counts.items():
            weight = 1.0 + float(np.log1p(freq))
            idx, sign = _hash_bucket(f"u:{tok}", self.dim)
            vec[idx] += sign * weight

        # Bigrams capture phrases like "distributed systems", "vector search", "rest api"
        for i in range(len(tokens) - 1):
            bg = f"b:{tokens[i]}_{tokens[i + 1]}"
            idx, sign = _hash_bucket(bg, self.dim)
            vec[idx] += sign * 1.35

        # Boost canonical extracted engineering skills so synonyms ("k8s" / "kubernetes") align
        canonical_skills = extract_skills(text)
        for skill in canonical_skills:
            idx, sign = _hash_bucket(f"s:{skill.lower()}", self.dim)
            vec[idx] += sign * 2.4

        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        return vec


class SemanticEmbedder(BaseEmbedder):
    """Dense semantic embedder via SentenceTransformers or HuggingFace Transformers."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self.name = f"semantic:{model_name}"
        self._st_model = None
        self._tokenizer = None
        self._hf_model = None
        self._torch = None

        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

            self._st_model = SentenceTransformer(model_name)
            self.dim = int(self._st_model.get_sentence_embedding_dimension())
            return
        except ImportError:
            pass

        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._hf_model = AutoModel.from_pretrained(model_name)
        self._hf_model.eval()
        self.dim = int(self._hf_model.config.hidden_size)

    def embed(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        if self._st_model is not None:
            arr = self._st_model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
            return np.asarray(arr, dtype=np.float32)

        assert self._torch is not None
        assert self._tokenizer is not None
        assert self._hf_model is not None

        encoded = self._tokenizer(
            texts, padding=True, truncation=True, max_length=512, return_tensors="pt"
        )
        with self._torch.no_grad():
            output = self._hf_model(**encoded)
            token_emb = output.last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).expand(token_emb.size()).float()
            pooled = (token_emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            normed = self._torch.nn.functional.normalize(pooled, p=2, dim=1)
        return normed.cpu().numpy().astype(np.float32, copy=False)


def create_embedder(
    backend: str = "lexical",
    dim: int = 384,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> BaseEmbedder:
    mode = backend.strip().lower()
    if mode in {"st", "semantic", "transformer"}:
        return SemanticEmbedder(model_name=model_name)
    if mode in {"lexical", "hash", "tfidf"}:
        return LexicalHashEmbedder(dim=dim)
    raise ValueError(f"Unsupported embedder backend: {backend!r} (expected 'lexical' or 'st')")
