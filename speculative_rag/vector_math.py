"""Vector operations, similarity metrics, and deterministic hash projection."""

import hashlib
import math
from typing import List


def l2_norm(vec: List[float]) -> float:
    """Calculate the L2 (Euclidean) norm of a vector."""
    return math.sqrt(sum(x * x for x in vec))


def normalize(vec: List[float]) -> List[float]:
    """Normalize a vector to unit length."""
    norm = l2_norm(vec)
    if norm == 0.0:
        return [0.0] * len(vec)
    return [x / norm for x in vec]


def dot_product(v1: List[float], v2: List[float]) -> float:
    """Calculate dot product between two vectors."""
    return sum(a * b for a, b in zip(v1, v2))


def cosine_similarity(v1: List[float], v2: List[float]) -> float:
    """Calculate cosine similarity in range [-1.0, 1.0]."""
    norm1 = l2_norm(v1)
    norm2 = l2_norm(v2)
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0
    return dot_product(v1, v2) / (norm1 * norm2)


def deterministic_embed(text: str, dimension: int = 128) -> List[float]:
    """Deterministic hash projection to generate normalized embeddings from text.
    
    Uses SHA256 character n-grams and token hashing to generate a repeatable,
    semantic-preserving projection without requiring external heavy model weights.
    """
    clean = text.lower().strip()
    words = clean.split()
    vector = [0.0] * dimension

    for word in words:
        h = int(hashlib.sha256(word.encode("utf-8")).hexdigest(), 16)
        for i in range(dimension):
            bit = (h >> (i % 64)) & 1
            weight = 1.0 if bit == 1 else -1.0
            vector[i] += weight

    # Add character 3-grams for typo & morphology tolerance
    for i in range(max(0, len(clean) - 2)):
        ngram = clean[i : i + 3]
        h = int(hashlib.sha256(ngram.encode("utf-8")).hexdigest(), 16)
        idx = h % dimension
        vector[idx] += 0.5

    return normalize(vector)


def hash_text(text: str) -> str:
    """Compute standard SHA256 hexadecimal hash."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
