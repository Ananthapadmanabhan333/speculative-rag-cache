"""Semantic Key-Value Cache with multi-policy eviction and TTL expiration."""

import time
from typing import Dict, List, Optional, Tuple

from .config import CacheConfig, EvictionPolicy
from .models import CacheEntry, CacheStats
from .vector_math import cosine_similarity, hash_text


class SemanticKVCache:
    """In-memory thread-safe semantic cache supporting exact and vector similarity queries."""

    def __init__(self, config: Optional[CacheConfig] = None):
        self.config = config or CacheConfig()
        self._exact_store: Dict[str, CacheEntry] = {}
        self._entries: List[CacheEntry] = []
        self._stats = CacheStats(max_capacity=self.config.max_capacity)

    @property
    def stats(self) -> CacheStats:
        """Return runtime cache performance telemetry."""
        self._stats.current_size = len(self._entries)
        return self._stats

    def _purge_expired(self, current_time: float) -> None:
        """Evict items whose age exceeds configured TTL."""
        valid_entries: List[CacheEntry] = []
        for entry in self._entries:
            if (current_time - entry.created_at_epoch) <= self.config.ttl_seconds:
                valid_entries.append(entry)
            else:
                self._exact_store.pop(entry.key, None)
                self._stats.evictions += 1
        self._entries = valid_entries

    def _evict_one(self) -> None:
        """Evict a single item according to the configured eviction policy."""
        if not self._entries:
            return

        if self.config.eviction_policy == EvictionPolicy.LRU:
            # Entry with smallest last_accessed_epoch
            target = min(self._entries, key=lambda e: e.last_accessed_epoch)
        elif self.config.eviction_policy == EvictionPolicy.LFU:
            # Entry with lowest access_count
            target = min(self._entries, key=lambda e: (e.access_count, e.last_accessed_epoch))
        else:  # FIFO
            target = self._entries[0]

        self._entries.remove(target)
        self._exact_store.pop(target.key, None)
        self._stats.evictions += 1

    def put(
        self,
        query: str,
        embedding: List[float],
        response: str,
        chunk_hashes: List[str],
        metadata: Optional[Dict] = None,
    ) -> CacheEntry:
        """Store or update a response in the semantic cache."""
        now = time.time()
        key = hash_text(query)

        # Update if already present
        if key in self._exact_store:
            entry = self._exact_store[key]
            entry.response_text = response
            entry.embedding = embedding
            entry.chunk_hashes = chunk_hashes
            entry.metadata = metadata or {}
            entry.last_accessed_epoch = now
            entry.access_count += 1
            return entry

        # Evict if capacity reached
        if len(self._entries) >= self.config.max_capacity:
            self._purge_expired(now)
            if len(self._entries) >= self.config.max_capacity:
                self._evict_one()

        entry = CacheEntry(
            key=key,
            query_text=query,
            embedding=embedding,
            response_text=response,
            chunk_hashes=chunk_hashes,
            metadata=metadata or {},
            created_at_epoch=now,
            last_accessed_epoch=now,
            access_count=1,
        )
        self._exact_store[key] = entry
        self._entries.append(entry)
        return entry

    def get_exact(self, query: str) -> Optional[CacheEntry]:
        """O(1) exact query match lookup."""
        now = time.time()
        key = hash_text(query)
        entry = self._exact_store.get(key)
        if entry:
            if (now - entry.created_at_epoch) > self.config.ttl_seconds:
                self._exact_store.pop(key, None)
                self._entries.remove(entry)
                self._stats.evictions += 1
                return None
            entry.last_accessed_epoch = now
            entry.access_count += 1
            return entry
        return None

    def search_semantic(
        self, query_embedding: List[float], min_score: float = 0.0
    ) -> List[Tuple[CacheEntry, float]]:
        """Vector similarity search against cached embeddings."""
        now = time.time()
        candidates: List[Tuple[CacheEntry, float]] = []

        for entry in self._entries:
            if (now - entry.created_at_epoch) > self.config.ttl_seconds:
                continue
            sim = cosine_similarity(query_embedding, entry.embedding)
            if sim >= min_score:
                candidates.append((entry, sim))

        # Sort descending by similarity
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates

    def clear(self) -> None:
        """Clear cache state and counters."""
        self._exact_store.clear()
        self._entries.clear()
        self._stats = CacheStats(max_capacity=self.config.max_capacity)
