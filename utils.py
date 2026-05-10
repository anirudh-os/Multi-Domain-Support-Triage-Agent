"""
Utility functions for the RAG pipeline.
Includes text processing, logging, and helper functions.
"""

import logging
import os
from typing import Optional
import hashlib
import json
from pathlib import Path


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    return logging.getLogger(__name__)


def estimate_tokens(text: str, tokens_per_word: float = 0.75) -> int:
    """Estimate token count for a text string."""
    word_count = len(text.split())
    return int(word_count * tokens_per_word)


def get_text_chunks(text: str, chunk_size: int = 400, overlap: int = 50, tokens_per_word: float = 0.75) -> list[str]:
    """
    Split text into chunks of approximately chunk_size tokens with overlap.
    
    Args:
        text: Input text to chunk
        chunk_size: Target tokens per chunk
        overlap: Token overlap between consecutive chunks
        tokens_per_word: Approximate tokens per word for size calculation
    
    Returns:
        List of text chunks
    """
    words = text.split()
    words_per_chunk = int(chunk_size / tokens_per_word)
    words_per_overlap = int(overlap / tokens_per_word)
    
    chunks = []
    step_size = words_per_chunk - words_per_overlap
    min_chunk_words = max(words_per_overlap, words_per_chunk // 2)
    
    for i in range(0, len(words), step_size):
        chunk_words = words[i : i + words_per_chunk]
        if chunk_words and (i == 0 or len(chunk_words) >= min_chunk_words):
            chunks.append(" ".join(chunk_words))
    
    return chunks


def sanitize_text(text: str) -> str:
    """Sanitize text by removing control characters while preserving structure."""
    # Preserve line breaks and tabs so document structure remains intact.
    # Remove other ASCII control characters only.
    return "".join(
        char for char in text
        if char in {"\n", "\r", "\t"} or ord(char) >= 32
    ).replace("\r\n", "\n").replace("\r", "\n")


def get_hash(text: str) -> str:
    """Get MD5 hash of text for caching."""
    return hashlib.md5(text.encode()).hexdigest()


def get_env_or_error(key: str) -> str:
    """Get environment variable or raise error if not set."""
    value = os.getenv(key)
    if not value:
        raise ValueError(f"Environment variable '{key}' not set. Please set it in .env or export it.")
    return value


def cache_get(cache_file: Path, key: str) -> Optional[dict]:
    """Retrieve cached item by key."""
    if not cache_file.exists():
        return None
    
    try:
        with open(cache_file, "r", encoding="utf-8") as f:
            cache = json.load(f)
        return cache.get(key)
    except Exception:
        return None


def cache_put(cache_file: Path, key: str, value: dict) -> None:
    """Store item in cache."""
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Load existing cache
    cache = {}
    if cache_file.exists():
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                cache = json.load(f)
        except Exception:
            cache = {}
    
    cache[key] = value
    
    # Write back
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)


def normalize_domain_name(domain: Optional[str]) -> Optional[str]:
    """Normalize domain name for consistent matching."""
    if not domain:
        return None
    return domain.lower().strip()
