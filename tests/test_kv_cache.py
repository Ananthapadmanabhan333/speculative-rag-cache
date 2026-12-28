"""Unit tests for SemanticKVCache and eviction policies."""

import time
from speculative_rag.config import CacheConfig, EvictionPolicy
from speculative_rag.kv_cache import SemanticKVCache
from speculative_rag.vector_math import deterministic_embed


def test_exact_put_and_get():
    cache = SemanticKVCache()
    emb = deterministic_embed("test query")
    cache.put("test query", emb, "test response", ["hash1", "hash2"])

    entry = cache.get_exact("test query")
    assert entry is not None
    assert entry.response_text == "test response"
    assert entry.chunk_hashes == ["hash1", "hash2"]

    miss = cache.get_exact("non existent query")
    assert miss is None


def test_semantic_search():
    cache = SemanticKVCache()
    emb1 = deterministic_embed("PostgreSQL index optimization")
    emb2 = deterministic_embed("Fine-tuning PyTorch transformer models")

    cache.put("PostgreSQL index optimization", emb1, "Use B-Tree or BRIN indexes", ["h1"])
    cache.put("Fine-tuning PyTorch transformer models", emb2, "Use LoRA or QLoRA", ["h2"])

    query_emb = deterministic_embed("Optimizing PostgreSQL database queries")
    results = cache.search_semantic(query_emb, min_score=0.3)

    assert len(results) > 0
    best_entry, score = results[0]
    assert best_entry.query_text == "PostgreSQL index optimization"
    assert score > 0.3


def test_lru_eviction():
    config = CacheConfig(max_capacity=2, eviction_policy=EvictionPolicy.LRU)
    cache = SemanticKVCache(config)

    e1 = deterministic_embed("q1")
    e2 = deterministic_embed("q2")
    e3 = deterministic_embed("q3")

    cache.put("q1", e1, "r1", ["h1"])
    cache.put("q2", e2, "r2", ["h2"])

    # Touch q1 to make q2 the least recently used
    time.sleep(0.01)
    cache.get_exact("q1")

    # Add q3 -> q2 should be evicted
    time.sleep(0.01)
    cache.put("q3", e3, "r3", ["h3"])

    assert cache.get_exact("q1") is not None
    assert cache.get_exact("q2") is None  # Evicted
    assert cache.get_exact("q3") is not None
    assert cache.stats.evictions == 1


def test_ttl_expiration():
    config = CacheConfig(ttl_seconds=0.05)
    cache = SemanticKVCache(config)

    emb = deterministic_embed("quick ttl test")
    cache.put("quick ttl test", emb, "response", ["h1"])

    assert cache.get_exact("quick ttl test") is not None
    time.sleep(0.07)
    assert cache.get_exact("quick ttl test") is None
