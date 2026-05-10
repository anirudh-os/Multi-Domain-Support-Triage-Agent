"""
Ranking module combining multiple retrieval signals.
"""

import logging
from typing import List, Tuple, Dict, Optional
import numpy as np

try:
    from sentence_transformers import CrossEncoder
    CROSS_ENCODER_AVAILABLE = True
except ImportError:
    CROSS_ENCODER_AVAILABLE = False

from retrieval_utils import reciprocal_rank_fusion

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """Reranks documents using a cross-encoder model."""
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", batch_size: int = 32):
        """
        Initialize cross-encoder reranker.
        
        Args:
            model_name: HuggingFace model name
            batch_size: Batch size for reranking
        """
        if not CROSS_ENCODER_AVAILABLE:
            raise ImportError("sentence-transformers not installed. Install with: pip install sentence-transformers")
        
        self.model_name = model_name
        self.batch_size = batch_size
        self.model = None
        self.device = "cpu"
        
        self._load_model()
    
    def _load_model(self) -> None:
        """Load the cross-encoder model and force it onto CPU to avoid MPS/CUDA instability."""
        try:
            # Force CPU usage regardless of environment
            self.device = "cpu"
            logger.info(f"Loading cross-encoder model: {self.model_name} on device={self.device}")
            try:
                self.model = CrossEncoder(self.model_name, device=self.device)
            except TypeError:
                # Older CrossEncoder may not accept device kwarg
                self.model = CrossEncoder(self.model_name)

            # Ensure model parameters are on CPU (defensive)
            try:
                import torch
                if hasattr(self.model, "to"):
                    self.model.to(torch.device("cpu"))
            except Exception:
                logger.debug("Could not explicitly move cross-encoder to CPU via torch; continuing")

            logger.info("Cross-encoder model loaded successfully (forced CPU)")
        except Exception as e:
            logger.error(f"Error loading cross-encoder model: {e}")
            raise
    
    def rerank(self, query: str, candidates: List[str], k: int = 5) -> List[Tuple[int, float]]:
        """
        Rerank candidates using cross-encoder.
        
        Args:
            query: Query text
            candidates: List of candidate documents
            k: Number of top results to return
        
        Returns:
            List of (original_index, score) for top-k reranked documents
        """
        if not self.model:
            raise RuntimeError("Model not loaded")
        
        if not candidates:
            return []
        
        logger.debug(f"Reranking {len(candidates)} candidates for query")
        
        # Truncate very long candidate texts to avoid encoder/model instability
        max_chars = 2000
        truncated = []
        trunc_count = 0
        for doc in candidates:
            if doc is None:
                truncated.append("")
                trunc_count += 1
            elif len(str(doc)) > max_chars:
                truncated.append(str(doc)[:max_chars])
                trunc_count += 1
            else:
                truncated.append(str(doc))

        if trunc_count:
            logger.debug(f"Truncated {trunc_count} candidate texts to {max_chars} chars for reranking")

        # Create query-document pairs (use truncated texts for scoring)
        pairs = [[query, doc] for doc in truncated]
        
        # Score with cross-encoder
        # Log basic diagnostics about candidate inputs
        try:
            empty_count = sum(1 for c in candidates if not c or not str(c).strip())
            logger.debug(f"Reranker diagnostics: {len(candidates)} candidates, {empty_count} empty")
        except Exception:
            logger.debug("Reranker diagnostics: failed to compute empty candidate count")

        scores = self.model.predict(pairs, batch_size=self.batch_size)

        # Defensive handling: replace NaNs in scores and log details when they occur
        try:
            import math
            nan_mask = np.isnan(scores)
            if np.any(nan_mask):
                logger.warning("Cross-encoder returned NaN scores for some candidates")
                # Log a small sample for debugging
                sample_info = [
                    {
                        "idx": int(i),
                        "text_len": len(str(candidates[i])) if i < len(candidates) else None,
                        "score": float(scores[i]) if not math.isnan(scores[i]) else None,
                    }
                    for i in range(min(5, len(candidates)))
                ]
                logger.warning(f"Candidate sample info: {sample_info}")
                # Replace NaN with a very low value so sorting is stable
                scores = np.array(scores, copy=True)
                scores[nan_mask] = -1e6
        except Exception:
            logger.exception("Failed while checking/handling NaN scores from reranker")
        
        # Get top-k by score
        top_k_indices = np.argsort(-scores)[:k]
        results = [(int(idx), float(scores[idx])) for idx in top_k_indices]
        
        logger.debug(f"Cross-encoder reranking complete, top-k: {len(results)}")
        return results
    
    def rerank_with_docs(
        self,
        query: str,
        doc_tuples: List[Tuple[int, str]],
        k: int = 5
    ) -> List[Dict]:
        """
        Rerank documents and return with metadata.
        
        Args:
            query: Query text
            doc_tuples: List of (original_index, doc_text) tuples
            k: Number of top results to return
        
        Returns:
            List of dicts with 'index', 'text', and 'score'
        """
        if not doc_tuples:
            return []
        
        # Extract texts
        texts = [doc for _, doc in doc_tuples]
        original_indices = [idx for idx, _ in doc_tuples]
        
        # Rerank
        reranked = self.rerank(query, texts, k)
        
        # Map back to original indices
        results = []
        for rerank_idx, score in reranked:
            original_idx = original_indices[rerank_idx]
            results.append({
                "index": original_idx,
                "text": texts[rerank_idx],
                "score": score
            })
        
        return results


class HybridRetriever:
    """Combines BM25, dense retrieval, and RRF fusion."""
    
    def __init__(
        self,
        bm25_retriever=None,
        dense_retriever=None,
        embedder=None,
        reranker: CrossEncoderReranker = None,
        domain_hub=None,
        bm25_weight: float = 0.4,
        dense_weight: float = 0.6,
        retrieval_k: int = 35,
        rerank_k: int = 5,
    ):
        """
        Initialize hybrid retriever.
        
        Args:
            bm25_retriever: BM25Retriever instance
            dense_retriever: DenseRetriever instance
            embedder: DenseEmbedder instance
            reranker: CrossEncoderReranker instance
            bm25_weight: Weight for BM25 in RRF
            dense_weight: Weight for dense in RRF
            retrieval_k: Number of documents to retrieve before reranking
            rerank_k: Number of documents after reranking
        """
        self.bm25_retriever = bm25_retriever
        self.dense_retriever = dense_retriever
        self.embedder = embedder
        self.reranker = reranker
        self.domain_hub = domain_hub
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.retrieval_k = retrieval_k
        self.rerank_k = rerank_k
        self.chunk_texts = None
        self.chunk_metadatas = None
    
    def retrieve(self, query: str, company: str = "") -> List[Dict]:
        """
        Full hybrid retrieval pipeline with RRF fusion.
        
        Args:
            query: Query text
            company: Optional company/domain hint used for domain-scoped retrieval
        
        Returns:
            List of top-k fused documents with metadata
        """
        logger.info(f"Starting hybrid retrieval for query: {query[:100]}...")

        if self.domain_hub is not None:
            return self.domain_hub.retrieve_with_rerank(
                query,
                company=company,
                retrieval_k=self.retrieval_k,
                rerank_k=self.rerank_k,
            )
        
        # Step 1: BM25 retrieval
        bm25_results = self.bm25_retriever.retrieve(query, k=self.retrieval_k)
        logger.debug(f"BM25 retrieved {len(bm25_results)} documents")
        
        # Step 2: Dense retrieval
        query_embedding = self.embedder.embed_single(query)
        dense_results = self.dense_retriever.retrieve(query_embedding, k=self.retrieval_k)
        logger.debug(f"Dense retriever found {len(dense_results)} documents")
        
        # Step 3: RRF fusion
        fused_results = reciprocal_rank_fusion(
            bm25_results,
            dense_results,
            bm25_weight=self.bm25_weight,
            dense_weight=self.dense_weight,
            k=self.retrieval_k,
        )
        logger.debug(f"RRF fusion produced {len(fused_results)} unique documents")
        
        # Step 4: Convert indices to documents and return the top fused results
        reranked = [
            {
                "index": idx,
                "text": self.chunk_texts[idx],
                "score": float(score),
            }
            for idx, score in fused_results[: self.rerank_k]
            if idx < len(self.chunk_texts)
        ]

        if self.chunk_metadatas is not None:
            for result in reranked:
                idx = result["index"]
                if 0 <= idx < len(self.chunk_metadatas):
                    result["metadata"] = self.chunk_metadatas[idx]
        
        logger.info(f"Hybrid retrieval complete: {len(reranked)} final documents")
        return reranked
