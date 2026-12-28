"""Speculative RAG Cache: Deterministic semantic KV & speculative retrieval-augmented generation engine."""

__version__ = "0.1.0"
__author__ = "Ananthapadmanabhan DS"

from .config import CacheConfig, EvictionPolicy
from .engine import SpeculativeRAGEngine
from .kv_cache import SemanticKVCache
from .models import (
    CacheEntry,
    CacheStats,
    QueryRequest,
    RAGResponse,
    VerificationStatus,
)
from .vector_math import (
    cosine_similarity,
    deterministic_embed,
    dot_product,
    hash_text,
    l2_norm,
    normalize,
)

__all__ = [
    "SpeculativeRAGEngine",
    "SemanticKVCache",
    "CacheConfig",
    "EvictionPolicy",
    "CacheEntry",
    "CacheStats",
    "QueryRequest",
    "RAGResponse",
    "VerificationStatus",
    "cosine_similarity",
    "deterministic_embed",
    "dot_product",
    "hash_text",
    "l2_norm",
    "normalize",
]
