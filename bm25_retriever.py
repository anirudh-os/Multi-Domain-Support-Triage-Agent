"""
BM25 retriever for keyword-based document ranking.
"""

import logging
from typing import List, Tuple, Dict
import json
from pathlib import Path

try:
    from rank_bm25 import BM25Okapi
    BM25_AVAILABLE = True
except ImportError:
    BM25_AVAILABLE = False

logger = logging.getLogger(__name__)


class BM25Retriever:
    """BM25-based retriever for full-text search."""
    
    def __init__(self):
        """Initialize BM25 retriever."""
        if not BM25_AVAILABLE:
            raise ImportError("rank_bm25 not installed. Install with: pip install rank-bm25")
        
        self.bm25 = None
        self.documents = None
        self.tokenized_docs = None
    
    def build_index(self, documents: List[str]) -> None:
        """
        Build BM25 index from documents.
        
        Args:
            documents: List of document texts
        """
        logger.info(f"Building BM25 index for {len(documents)} documents")
        
        # Tokenize documents (simple whitespace tokenization)
        self.tokenized_docs = [doc.lower().split() for doc in documents]
        
        # Build BM25 index
        self.bm25 = BM25Okapi(self.tokenized_docs)
        self.documents = documents
        
        logger.info("BM25 index built successfully")
    
    def retrieve(self, query: str, k: int = 10) -> List[Tuple[int, float]]:
        """
        Retrieve top-k documents for a query.
        
        Args:
            query: Query text
            k: Number of documents to retrieve
        
        Returns:
            List of (document_index, score) tuples, sorted by score descending
        """
        if self.bm25 is None:
            raise RuntimeError("Index not built. Call build_index() first.")
        
        # Tokenize query
        query_tokens = query.lower().split()
        
        # Get scores
        scores = self.bm25.get_scores(query_tokens)
        
        # Get top-k indices
        top_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )[:k]
        
        # Return (index, score) pairs
        results = [(idx, scores[idx]) for idx in top_indices]
        
        logger.debug(f"BM25 retrieved {len(results)} documents for query")
        return results
    
    def retrieve_with_docs(self, query: str, k: int = 10) -> List[Dict]:
        """
        Retrieve top-k documents with their texts.
        
        Args:
            query: Query text
            k: Number of documents to retrieve
        
        Returns:
            List of dicts with 'index', 'text', and 'score'
        """
        results = self.retrieve(query, k)
        return [
            {
                "index": idx,
                "text": self.documents[idx],
                "score": score
            }
            for idx, score in results
        ]
    
    def get_index_size(self) -> int:
        """Get number of documents in index."""
        return len(self.documents) if self.documents else 0
