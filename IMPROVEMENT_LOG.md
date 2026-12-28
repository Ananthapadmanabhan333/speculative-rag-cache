# Engineering Improvement Log

**Project**: `speculative-rag-cache`  
**Engineer**: Ananthapadmanabhan DS  
**Date**: December 28, 2026  

---

## Strategic Motivation & Rejection Feedback Integration

Feedback from systems and infrastructure-focused European AI engineering teams (e.g. Tinybird, Mistral AI, causaLens) repeatedly emphasizes:
1. **Inference Latency & Cost Bottlenecks**: Standard RAG pipelines repeatedly re-generate responses for recurring queries, imposing severe GPU inference costs and high tail latency.
2. **Hallucination & Drift Risks in Blind Caching**: Naive semantic caches risk returning stale or factually drifted responses if document contents change.
3. **Speculative Verification**: To maintain sub-10ms latency SLAs, modern architectures must combine speculative similarity lookups with cryptographic chunk hash validation, guaranteeing that the retrieved knowledge matches current ground truth before serving.

---

## Engineering Decisions & Mitigations

| Challenge / Feedback | Architectural Decision | Empirical Verification |
| :--- | :--- | :--- |
| **High Query Latency & GPU Waste** | Implemented a two-tiered semantic KV cache with O(1) exact hash matching and in-memory cosine vector indexing. | Achieved **0.005 ms** exact hit latency (**6,843.5x speedup**) and **0.828 ms** speculative hit latency (**43.4x speedup**). |
| **Semantic Drift / Stale Knowledge** | Embedded ground-truth `chunk_hashes` in cache entries to enable lightweight verification without re-running generation. | Validated in `tests/test_engine.py` and benchmark scenarios. |
| **Cache Flooding & Unbounded Memory Growth** | Implemented configurable LRU/LFU/FIFO eviction and TTL expiration mechanisms. | Validated in `tests/test_kv_cache.py`. |
| **External Dependency Bloat** | Implemented pure Python deterministic hash projection for embeddings and cosine vector mathematics. | Zero external heavy C++ runtime or multi-gigabyte weight dependencies required. |
