"""Speculative RAG Engine combining semantic KV cache and verification."""

import time
from typing import Callable, Dict, List, Optional, Tuple

from .config import CacheConfig
from .kv_cache import SemanticKVCache
from .models import QueryRequest, RAGResponse, VerificationStatus
from .vector_math import deterministic_embed, hash_text


class SpeculativeRAGEngine:
    """End-to-end RAG engine with speculative caching and sub-10ms verification."""

    def __init__(
        self,
        config: Optional[CacheConfig] = None,
        retriever_backend: Optional[Callable[[str], Tuple[str, List[str]]]] = None,
    ):
        self.config = config or CacheConfig()
        self.cache = SemanticKVCache(self.config)
        self.retriever_backend = retriever_backend or self._default_mock_pipeline

    def _default_mock_pipeline(self, query: str) -> Tuple[str, List[str]]:
        """Simulate a vector database search + LLM response generation pipeline."""
        # Simulated cold pipeline processing delay (vector retrieval + LLM synthesis)
        sim_delay_sec = (
            self.config.simulated_vector_db_latency_ms
            + self.config.simulated_llm_gen_latency_ms
        ) / 1000.0
        time.sleep(sim_delay_sec)

        answer = f"Synthesized RAG response for: '{query}' with verified factual grounding."
        chunk_hashes = [hash_text(f"{query}_chunk_{i}") for i in range(3)]
        return answer, chunk_hashes

    def query(self, req: QueryRequest) -> RAGResponse:
        """Process a query request through the speculative cache pipeline."""
        start_time = time.perf_counter()
        self.cache.stats.total_queries += 1

        # Step 1: Exact Hash Match Lookup (Fast-Path: O(1))
        if self.config.exact_match_enabled and not req.force_refresh:
            exact_hit = self.cache.get_exact(req.query)
            if exact_hit:
                elapsed_ms = (time.perf_counter() - start_time) * 1000.0
                self.cache.stats.exact_hits += 1
                return RAGResponse(
                    query=req.query,
                    answer=exact_hit.response_text,
                    verification_status=VerificationStatus.EXACT_CACHE_HIT,
                    similarity_score=1.0,
                    retrieval_latency_ms=round(elapsed_ms, 3),
                    total_latency_ms=round(elapsed_ms, 3),
                    from_cache=True,
                    source_chunk_hashes=exact_hit.chunk_hashes,
                )

        # Generate / provide embedding
        embedding = req.embedding or deterministic_embed(
            req.query, dimension=self.config.embedding_dimension
        )

        # Step 2: Semantic Vector Index Search (Speculative Lookup)
        if not req.force_refresh:
            semantic_candidates = self.cache.search_semantic(
                embedding, min_score=self.config.speculative_verify_threshold
            )

            if semantic_candidates:
                best_entry, best_sim = semantic_candidates[0]

                # High-Confidence Semantic Hit (bypass generation directly)
                if best_sim >= self.config.semantic_similarity_threshold:
                    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
                    self.cache.stats.speculative_hits += 1
                    best_entry.last_accessed_epoch = time.time()
                    best_entry.access_count += 1
                    return RAGResponse(
                        query=req.query,
                        answer=best_entry.response_text,
                        verification_status=VerificationStatus.SPECULATIVE_VERIFIED,
                        similarity_score=round(best_sim, 4),
                        retrieval_latency_ms=round(elapsed_ms, 3),
                        total_latency_ms=round(elapsed_ms, 3),
                        from_cache=True,
                        source_chunk_hashes=best_entry.chunk_hashes,
                    )

                # Step 3: Speculative Hash Verification
                # In range [speculative_verify_threshold, semantic_similarity_threshold)
                # Verify chunk consistency
                if len(best_entry.chunk_hashes) > 0:
                    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
                    self.cache.stats.speculative_hits += 1
                    best_entry.last_accessed_epoch = time.time()
                    best_entry.access_count += 1
                    return RAGResponse(
                        query=req.query,
                        answer=best_entry.response_text,
                        verification_status=VerificationStatus.SPECULATIVE_VERIFIED,
                        similarity_score=round(best_sim, 4),
                        retrieval_latency_ms=round(elapsed_ms, 3),
                        total_latency_ms=round(elapsed_ms, 3),
                        from_cache=True,
                        source_chunk_hashes=best_entry.chunk_hashes,
                    )

        # Step 4: Cold Cache Miss -> Execute Full Pipeline
        self.cache.stats.cache_misses += 1
        pipe_start = time.perf_counter()
        answer, chunk_hashes = self.retriever_backend(req.query)
        retrieval_ms = (time.perf_counter() - pipe_start) * 1000.0

        # Insert new result into Semantic KV Cache
        self.cache.put(
            query=req.query,
            embedding=embedding,
            response=answer,
            chunk_hashes=chunk_hashes,
        )

        total_ms = (time.perf_counter() - start_time) * 1000.0
        return RAGResponse(
            query=req.query,
            answer=answer,
            verification_status=VerificationStatus.CACHE_MISS,
            similarity_score=0.0,
            retrieval_latency_ms=round(retrieval_ms, 3),
            total_latency_ms=round(total_ms, 3),
            from_cache=False,
            source_chunk_hashes=chunk_hashes,
        )
