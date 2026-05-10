"""
Chunking module for splitting documents into overlapping chunks with metadata.
"""

import logging
from typing import List, Dict
from dataclasses import dataclass

from utils import get_text_chunks, estimate_tokens, sanitize_text

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """Represents a single chunk of text with metadata."""
    
    text: str
    metadata: Dict[str, str]
    chunk_id: str = ""
    token_count: int = 0
    
    def __post_init__(self):
        """Calculate token count after initialization."""
        if not self.token_count:
            self.token_count = estimate_tokens(self.text)


class DocumentChunker:
    """Chunks documents into overlapping segments while preserving metadata."""
    
    def __init__(self, chunk_size: int = 400, overlap: int = 50, tokens_per_word: float = 0.75):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.tokens_per_word = tokens_per_word
        self.chunks: List[Chunk] = []
    
    def chunk_document(self, text: str, metadata: Dict[str, str], doc_id: str) -> List[Chunk]:
        """
        Chunk a single document.
        
        Args:
            text: Document text to chunk
            metadata: Document metadata
            doc_id: Unique document identifier
        
        Returns:
            List of Chunk objects
        """
        # Sanitize text
        text = sanitize_text(text)
        
        # Preserve document structure while avoiding tiny orphan tail chunks.
        # The chunking helper already skips final fragments smaller than the overlap,
        # but keep a single short document chunk if the document itself is tiny.
        
        # Get text chunks
        text_chunks = get_text_chunks(
            text,
            chunk_size=self.chunk_size,
            overlap=self.overlap,
            tokens_per_word=self.tokens_per_word
        )
        
        chunks = []
        for idx, chunk_text in enumerate(text_chunks):
            chunk_id = f"{doc_id}_{idx}"
            chunk = Chunk(
                text=chunk_text,
                metadata=metadata,
                chunk_id=chunk_id,
            )
            chunks.append(chunk)
        
        logger.debug(f"Chunked document {doc_id} into {len(chunks)} chunks")
        return chunks
    
    def chunk_documents(self, documents: list) -> List[Chunk]:
        """
        Chunk multiple documents.
        
        Args:
            documents: List of Document objects (from data_loader)
        
        Returns:
            List of all Chunk objects
        """
        all_chunks = []
        
        for doc_idx, doc in enumerate(documents):
            chunks = self.chunk_document(
                text=doc.content,
                metadata=doc.get_metadata(),
                doc_id=f"doc_{doc_idx}_{doc.title[:20]}"  # Truncate title
            )
            all_chunks.extend(chunks)
        
        self.chunks = all_chunks
        logger.info(f"Created {len(all_chunks)} chunks from {len(documents)} documents")
        return all_chunks
    
    def get_chunks(self) -> List[Chunk]:
        """Get all chunks that have been created."""
        return self.chunks
    
    def get_chunk_texts(self) -> List[str]:
        """Get all chunk texts."""
        return [chunk.text for chunk in self.chunks]
    
    def get_chunk_metadatas(self) -> List[Dict[str, str]]:
        """Get all chunk metadata."""
        return [chunk.metadata for chunk in self.chunks]
