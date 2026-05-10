"""
Embedding module using SentenceTransformers for dense vector representations.
"""

import logging
from typing import List
import numpy as np
from pathlib import Path

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.error("sentence-transformers not installed. Please run: pip install sentence-transformers")

logger = logging.getLogger(__name__)


class DenseEmbedder:
    """Generates dense embeddings for text chunks."""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", batch_size: int = 32, device: str = "cpu"):
        """
        Initialize embedder.
        
        Args:
            model_name: HuggingFace model name or path
            batch_size: Batch size for embedding
            device: Device to use (cpu or cuda)
        """
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError("sentence-transformers is required. Install with: pip install sentence-transformers")
        
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self.model = None
        self.embedding_dim = None
        
        self._load_model()
    
    def _load_model(self) -> None:
        """Load the embedding model."""
        try:
            logger.info(f"Loading embedding model: {self.model_name}")
            try:
                self.model = SentenceTransformer(self.model_name, device=self.device)
            except TypeError:
                self.model = SentenceTransformer(self.model_name)
                self.model = self.model.to(self.device)
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            logger.info(f"Model loaded. Embedding dimension: {self.embedding_dim}")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def embed(self, texts: List[str], normalize: bool = True) -> np.ndarray:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed
            normalize: Whether to normalize embeddings
        
        Returns:
            Numpy array of shape (len(texts), embedding_dim)
        """
        if not self.model:
            raise RuntimeError("Model not loaded. Call _load_model() first.")
        
        logger.debug(f"Generating embeddings for {len(texts)} texts")
        
        # Generate embeddings with batching
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        
        # Normalize if requested
        if normalize:
            embeddings = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-10)
        
        return embeddings
    
    def embed_single(self, text: str, normalize: bool = True) -> np.ndarray:
        """Embed a single text."""
        return self.embed([text], normalize=normalize)[0]
    
    def get_embedding_dimension(self) -> int:
        """Get the embedding dimension."""
        return self.embedding_dim
