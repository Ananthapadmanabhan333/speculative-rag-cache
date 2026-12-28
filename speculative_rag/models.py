"""Domain models for speculative RAG and semantic KV caching."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class VerificationStatus(str, Enum):
    """Speculative branch resolution outcome."""
    EXACT_CACHE_HIT = "EXACT_CACHE_HIT"
    SPECULATIVE_VERIFIED = "SPECULATIVE_VERIFIED"
    SPECULATIVE_REJECTED = "SPECULATIVE_REJECTED"
    CACHE_MISS = "CACHE_MISS"


@dataclass
class CacheEntry:
    """Entry stored within the semantic KV cache."""
    key: str
    query_text: str
    embedding: List[float]
    response_text: str
    chunk_hashes: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at_epoch: float = 0.0
    last_accessed_epoch: float = 0.0
    access_count: int = 1


@dataclass(frozen=True)
class QueryRequest:
    """Incoming query request for retrieval and generation."""
    query: str
    embedding: Optional[List[float]] = None
    force_refresh: bool = False
    context_filters: Optional[Dict[str, Any]] = None


@dataclass
class RAGResponse:
    """Consolidated response returned by the speculative RAG engine."""
    query: str
    answer: str
    verification_status: VerificationStatus
    similarity_score: float
    retrieval_latency_ms: float
    total_latency_ms: float
    from_cache: bool
    source_chunk_hashes: List[str] = field(default_factory=list)


@dataclass
class CacheStats:
    """Runtime cache performance metrics."""
    total_queries: int = 0
    exact_hits: int = 0
    speculative_hits: int = 0
    cache_misses: int = 0
    evictions: int = 0
    current_size: int = 0
    max_capacity: int = 0

    @property
    def total_hits(self) -> int:
        return self.exact_hits + self.speculative_hits

    @property
    def hit_ratio(self) -> float:
        return (self.total_hits / self.total_queries) if self.total_queries > 0 else 0.0
