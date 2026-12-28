"""Configuration settings for semantic KV caching and speculative verification."""

from dataclasses import dataclass
from enum import Enum


class EvictionPolicy(str, Enum):
    """Eviction strategy when cache reaches capacity."""
    LRU = "LRU"  # Least Recently Used
    LFU = "LFU"  # Least Frequently Used
    FIFO = "FIFO"  # First In First Out


@dataclass
class CacheConfig:
    """Engine configuration."""
    max_capacity: int = 1000
    exact_match_enabled: bool = True
    semantic_similarity_threshold: float = 0.88  # Minimum cosine similarity for semantic hit
    speculative_verify_threshold: float = 0.78   # Lower bound triggering hash verification
    ttl_seconds: float = 86400.0                # 24 hour TTL
    eviction_policy: EvictionPolicy = EvictionPolicy.LRU
    embedding_dimension: int = 128
    simulated_vector_db_latency_ms: float = 12.0  # Cold miss vector retrieval penalty
    simulated_llm_gen_latency_ms: float = 35.0    # Cold generation penalty
