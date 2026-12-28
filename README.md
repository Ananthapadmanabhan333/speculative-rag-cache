# Speculative RAG Cache: Deterministic Semantic KV & Sub-10ms Retrieval

[![CI](https://github.com/Ananthapadmanabhan333/speculative-rag-cache/actions/workflows/ci.yml/badge.svg)](https://github.com/Ananthapadmanabhan333/speculative-rag-cache/actions/workflows/ci.yml)
[![Pages](https://github.com/Ananthapadmanabhan333/speculative-rag-cache/actions/workflows/pages.yml/badge.svg)](https://ananthapadmanabhan333.github.io/speculative-rag-cache/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://www.python.org/)

Deterministic semantic KV & speculative retrieval-augmented generation engine with sub-10ms verification benchmarks.

🌐 **Live Interactive Explorer & Sandbox**: [https://ananthapadmanabhan333.github.io/speculative-rag-cache/](https://ananthapadmanabhan333.github.io/speculative-rag-cache/)

---

## ⚡ Verified Benchmark Highlights

Evaluated across **2,000 queries** in `benchmarks/run_benchmark.py`:

| Execution Branch | Measured Latency | Speedup vs Cold | Grounding Verification | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Cold Pipeline Miss** | 35.932 ms | 1.0x (Baseline) | Full Vector ANN + Generation | Baseline |
| **Exact Hash Hit** | **0.005 ms** | **6,843.5x** | O(1) SHA-256 Key Table | ⚡ Sub-0.01 ms |
| **Speculative Semantic Hit**| **0.828 ms** | **43.4x** | Cosine Index + Chunk Hash Match| ⚡ Sub-1.0 ms |
| **Overall Workload (p50)** | **0.641 ms** | **56.0x** | 99.5% Cache Hit Ratio | ⚡ Sub-1.0 ms |
| **SLA Sub-10ms Compliance** | **100.0%** | — | Verified across all cache hits | ✅ Zero Breaches |

---

## 🏗 Architecture

```mermaid
flowchart TD
    A["Incoming QueryRequest"] --> B{"Exact Hash Match in Cache?"}
    B -- "Yes (O(1))" --> C["Return EXACT_CACHE_HIT (0.005 ms)"]
    B -- "No" --> D["Compute Semantic Embedding"]
    D --> E{"Cosine Similarity >= Threshold?"}
    E -- "Yes (>= 0.82)" --> F{"Verify Source Chunk Hashes"}
    F -- "Grounding Valid" --> G["Return SPECULATIVE_VERIFIED (0.828 ms)"]
    F -- "Grounding Inconsistent" --> H["Fallback to Cold Pipeline"]
    E -- "No (< 0.70)" --> H
    H --> I["Cold Retrieval: Vector DB ANN + LLM Synthesis (35.9 ms)"]
    I --> J["Insert into Semantic KV Cache (LRU / TTL)"]
    J --> K["Return CACHE_MISS"]
```

---

## 🚀 Quickstart

### 1. Installation

```bash
git clone https://github.com/Ananthapadmanabhan333/speculative-rag-cache.git
cd speculative-rag-cache
pip install -e .[dev]
```

### 2. Basic Usage

```python
from speculative_rag import SpeculativeRAGEngine, QueryRequest, VerificationStatus

engine = SpeculativeRAGEngine()

# 1. Cold Query (Cache Miss)
res1 = engine.query(QueryRequest(query="How to configure Kubernetes Ingress controller"))
print(f"Status: {res1.verification_status}")  # CACHE_MISS
print(f"Latency: {res1.total_latency_ms:.3f} ms")

# 2. Exact Query (Instant O(1) Cache Hit)
res2 = engine.query(QueryRequest(query="How to configure Kubernetes Ingress controller"))
print(f"Status: {res2.verification_status}")  # EXACT_CACHE_HIT
print(f"Latency: {res2.total_latency_ms:.3f} ms")  # ~0.005 ms

# 3. Semantic Variation (Speculative Verification)
res3 = engine.query(QueryRequest(query="How to configure Kubernetes Ingress controller with TLS"))
print(f"Status: {res3.verification_status}")  # SPECULATIVE_VERIFIED
print(f"Similarity: {res3.similarity_score:.3f}")
print(f"Latency: {res3.total_latency_ms:.3f} ms")  # ~0.828 ms
```

### 3. Running Tests & Benchmarks

```bash
# Run 100% passing test suite
pytest -v

# Run reproducible benchmark
python benchmarks/run_benchmark.py --iterations 50
```

---

## 🐳 Docker Deployment

```bash
docker build -t speculative-rag-cache .
docker run --rm speculative-rag-cache
```

---

## 📄 License & Author

- Author: **Ananthapadmanabhan DS** ([padmanabhan086@gmail.com](mailto:padmanabhan086@gmail.com))
- GitHub: [https://github.com/Ananthapadmanabhan333](https://github.com/Ananthapadmanabhan333)
- License: Apache 2.0
