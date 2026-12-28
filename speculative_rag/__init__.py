"""Speculative RAG Cache: Deterministic semantic KV & speculative retrieval-augmented generation engine."""

__version__ = "0.1.0"
__author__ = "Ananthapadmanabhan DS"

from .config import CacheConfig, EvictionPolicy
from .models import (
    CacheEntry,
    CacheStats,
    QueryRequest,
    RAGResponse,
    VerificationStatus,
)

__all__ = [
    "CacheConfig",
    "EvictionPolicy",
    "CacheEntry",
    "CacheStats",
    "QueryRequest",
    "RAGResponse",
    "VerificationStatus",
]
