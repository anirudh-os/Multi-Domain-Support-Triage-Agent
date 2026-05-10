"""Shared retrieval math helpers."""

from __future__ import annotations

import logging
from typing import List, Tuple

logger = logging.getLogger(__name__)


def reciprocal_rank_fusion(
    bm25_results: List[Tuple[int, float]],
    dense_results: List[Tuple[int, float]],
    bm25_weight: float = 0.4,
    dense_weight: float = 0.6,
    k: int = 60,
) -> List[Tuple[int, float]]:
    """Combine BM25 and dense retrieval results using weighted RRF."""
    scores = {}

    for rank, (idx, score) in enumerate(bm25_results):
        rrf_score = bm25_weight / (1 + rank)
        scores[idx] = scores.get(idx, 0) + rrf_score

    for rank, (idx, score) in enumerate(dense_results):
        rrf_score = dense_weight / (1 + rank)
        scores[idx] = scores.get(idx, 0) + rrf_score

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
    logger.debug("RRF combined %d unique documents from BM25 and dense retrieval", len(ranked))
    return ranked
