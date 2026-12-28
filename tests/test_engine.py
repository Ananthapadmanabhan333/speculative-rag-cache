"""Integration tests for SpeculativeRAGEngine."""

from speculative_rag.config import CacheConfig
from speculative_rag.engine import SpeculativeRAGEngine
from speculative_rag.models import QueryRequest, VerificationStatus


def test_engine_cold_miss_and_subsequent_exact_hit():
    config = CacheConfig(simulated_vector_db_latency_ms=1.0, simulated_llm_gen_latency_ms=1.0)
    engine = SpeculativeRAGEngine(config)

    # First query -> Cache Miss
    req1 = QueryRequest(query="What is gradient checkpointing in deep learning?")
    res1 = engine.query(req1)
    assert res1.verification_status == VerificationStatus.CACHE_MISS
    assert res1.from_cache is False
    assert res1.total_latency_ms >= 2.0  # Cold simulation latency

    # Second identical query -> Exact Cache Hit
    req2 = QueryRequest(query="What is gradient checkpointing in deep learning?")
    res2 = engine.query(req2)
    assert res2.verification_status == VerificationStatus.EXACT_CACHE_HIT
    assert res2.from_cache is True
    assert res2.similarity_score == 1.0
    assert res2.total_latency_ms < res1.total_latency_ms


def test_engine_speculative_verification():
    config = CacheConfig(
        semantic_similarity_threshold=0.80,
        speculative_verify_threshold=0.60,
        simulated_vector_db_latency_ms=1.0,
        simulated_llm_gen_latency_ms=1.0,
    )
    engine = SpeculativeRAGEngine(config)

    # Populate cache
    engine.query(QueryRequest(query="How to optimize Redis memory usage"))

    # Similar query triggering speculative match
    sim_req = QueryRequest(query="How to optimize Redis memory usage effectively")
    sim_res = engine.query(sim_req)

    assert sim_res.verification_status == VerificationStatus.SPECULATIVE_VERIFIED
    assert sim_res.from_cache is True
    assert sim_res.similarity_score >= 0.60


def test_engine_force_refresh():
    config = CacheConfig(simulated_vector_db_latency_ms=1.0, simulated_llm_gen_latency_ms=1.0)
    engine = SpeculativeRAGEngine(config)

    req = QueryRequest(query="Cache refresh test query")
    engine.query(req)

    # Force refresh should bypass cache
    refreshed_res = engine.query(QueryRequest(query="Cache refresh test query", force_refresh=True))
    assert refreshed_res.verification_status == VerificationStatus.CACHE_MISS
    assert refreshed_res.from_cache is False
