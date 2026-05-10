"""
Dense retriever using FAISS for efficient similarity search.
"""

import logging
from typing import List, Tuple, Dict
import numpy as np

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

logger = logging.getLogger(__name__)


class DenseRetriever:
    """FAISS-based dense vector retriever."""
    
    def __init__(self, embedding_dim: int, seed: int = 42):
        """
        Initialize dense retriever.
        
        Args:
            embedding_dim: Dimension of embeddings
            seed: Random seed for determinism
        """
        if not FAISS_AVAILABLE:
            raise ImportError("faiss not installed. Install with: pip install faiss-cpu (or faiss-gpu)")
        
        # Set seed for reproducibility
        np.random.seed(seed)
        
        self.embedding_dim = embedding_dim
        self.index = None
        self.documents = None
        self.embeddings = None
    
    def build_index(self, embeddings: np.ndarray, documents: List[str], normalize: bool = False) -> None:
        """
        Build FAISS index from embeddings.
        
        Args:
            embeddings: Embedding matrix of shape (n_docs, embedding_dim)
            documents: List of document texts
            normalize: Whether embeddings should be normalized before indexing
        """
        logger.info(f"Building FAISS index for {len(documents)} documents")
        
        if embeddings.shape[1] != self.embedding_dim:
            raise ValueError(f"Embedding dimension mismatch: {embeddings.shape[1]} vs {self.embedding_dim}")
        
        # Ensure embeddings are float32
        embeddings = embeddings.astype(np.float32)
        
        # Normalize only when the caller provides raw embeddings.
        if normalize:
            faiss.normalize_L2(embeddings)
        
        # Create index (using IndexFlatIP for normalized embeddings: inner product == cosine similarity)
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        self.index.add(embeddings)
        
        self.embeddings = embeddings
        self.documents = documents
        
        logger.info(f"FAISS index built with {self.index.ntotal} documents")
    
    def retrieve(self, query_embedding: np.ndarray, k: int = 10) -> List[Tuple[int, float]]:
        """
        Retrieve top-k documents for a query embedding.
        
        Args:
            query_embedding: Query embedding of shape (embedding_dim,) or (1, embedding_dim)
            k: Number of documents to retrieve
        
        Returns:
            List of (document_index, score) tuples, sorted by score descending
        """
        if self.index is None:
            raise RuntimeError("Index not built. Call build_index() first.")
        
        # Ensure query embedding is float32
        query_embedding = query_embedding.astype(np.float32)
        
        # Reshape if needed
        if len(query_embedding.shape) == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        # Search
        scores, indices = self.index.search(query_embedding, k)
        
        # Flatten results (scores/indices have shape (1, k))
        scores = scores[0]
        indices = indices[0]
        
        # Return (index, score) pairs, filtering out invalid indices (-1)
        results = [
            (int(idx), float(score))
            for idx, score in zip(indices, scores)
            if idx >= 0
        ]
        
        logger.debug(f"Dense retriever found {len(results)} documents for query")
        return results
    
    def retrieve_with_docs(self, query_embedding: np.ndarray, k: int = 10) -> List[Dict]:
        """
        Retrieve top-k documents with their texts.
        
        Args:
            query_embedding: Query embedding
            k: Number of documents to retrieve
        
        Returns:
            List of dicts with 'index', 'text', and 'score'
        """
        results = self.retrieve(query_embedding, k)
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
        return self.index.ntotal if self.index else 0
