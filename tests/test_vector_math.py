"""Unit tests for vector math and embedding projection."""

import math
from speculative_rag.vector_math import (
    cosine_similarity,
    deterministic_embed,
    dot_product,
    hash_text,
    l2_norm,
    normalize,
)


def test_l2_norm_and_normalize():
    vec = [3.0, 4.0]
    assert math.isclose(l2_norm(vec), 5.0)
    norm_vec = normalize(vec)
    assert math.isclose(l2_norm(norm_vec), 1.0)
    assert math.isclose(norm_vec[0], 0.6)
    assert math.isclose(norm_vec[1], 0.8)


def test_cosine_similarity():
    v1 = [1.0, 0.0]
    v2 = [1.0, 0.0]
    v3 = [0.0, 1.0]
    v4 = [-1.0, 0.0]

    assert math.isclose(cosine_similarity(v1, v2), 1.0)
    assert math.isclose(cosine_similarity(v1, v3), 0.0)
    assert math.isclose(cosine_similarity(v1, v4), -1.0)


def test_deterministic_embed():
    emb1 = deterministic_embed("How to configure Kubernetes Ingress", dimension=64)
    emb2 = deterministic_embed("How to configure Kubernetes Ingress", dimension=64)
    emb3 = deterministic_embed("How to configure Kubernetes Ingress routing", dimension=64)
    emb_unrelated = deterministic_embed("Recipe for chocolate cake and cookies", dimension=64)

    assert len(emb1) == 64
    assert math.isclose(l2_norm(emb1), 1.0)
    # Exact duplicate must have similarity 1.0
    assert math.isclose(cosine_similarity(emb1, emb2), 1.0)
    # Related query with token overlap has significantly higher similarity
    sim_related = cosine_similarity(emb1, emb3)
    sim_unrelated = cosine_similarity(emb1, emb_unrelated)
    assert sim_related > sim_unrelated
    assert sim_related > 0.80


def test_hash_text():
    h1 = hash_text("query string")
    h2 = hash_text("query string")
    h3 = hash_text("other string")
    assert h1 == h2
    assert h1 != h3
    assert len(h1) == 64
