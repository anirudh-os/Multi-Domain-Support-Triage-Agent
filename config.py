"""
Configuration and hyperparameters for the RAG-based support triage agent.
All tunable parameters are centralized here for easy experimentation.
"""

import os
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SUPPORT_ISSUES_DIR = PROJECT_ROOT / "support_tickets"
CACHE_DIR = PROJECT_ROOT / "code" / ".cache"

# Corpus paths
HACKERRANK_CORPUS = DATA_DIR / "hackerrank"
CLAUDE_CORPUS = DATA_DIR / "claude"
VISA_CORPUS = DATA_DIR / "visa"

# Output
OUTPUT_CSV = SUPPORT_ISSUES_DIR / "output.csv"

# Chunking parameters
CHUNK_SIZE = 400  # Target tokens per chunk
CHUNK_OVERLAP = 50  # Token overlap between chunks
APPROX_TOKENS_PER_WORD = 0.75  # Approximate tokens per word for size estimation

# Retrieval parameters
RETRIEVAL_K = 35  # Number of documents to retrieve before final ranking
RERANK_K = 5  # Final top-k documents after fusion

# Ranking toggles
ENABLE_CROSS_ENCODER_RERANKING = False  # Disabled on macOS due to PyTorch/LibreSSL incompatibility

# RRF (Reciprocal Rank Fusion) weighting
RRF_DENSE_WEIGHT = 0.6  # 60% weight to dense retrieval
RRF_BM25_WEIGHT = 0.4   # 40% weight to BM25

# Embedding model
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_BATCH_SIZE = 32

# Reranking model
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# LLM parameters
# Default model switched to Gemini 2.0 Flash
LLM_MODEL = "gemini-2.5-flash-lite"
LLM_TEMPERATURE = 0.0  # Deterministic output
LLM_MAX_TOKENS = 1500

# Retry behavior for LLM calls
LLM_MAX_RETRIES = 3
LLM_RETRY_WAIT_SECONDS = 60
LLM_RETRY_COOLDOWN_SECONDS = 600

# Random seed for reproducibility
RANDOM_SEED = 42

# Logging
LOG_LEVEL = "INFO"

# FAISS parameters (deterministic)
FAISS_SEED = 42
FAISS_NPROBE = 10  # Number of probes for FAISS search

# Metadata keys for chunks
METADATA_KEYS = ["source_domain", "document_title", "document_path", "document_category", "section_title"]

# Domain mapping
DOMAIN_TO_CORPUS = {
    "HackerRank": HACKERRANK_CORPUS,
    "Claude": CLAUDE_CORPUS,
    "Visa": VISA_CORPUS,
}

# Cache settings
CACHE_ENABLED = True
CACHE_EMBEDDINGS = True
CACHE_BM25_INDEX = True
CACHE_FAISS_INDEX = True

# Ensure cache directory exists
CACHE_DIR.mkdir(parents=True, exist_ok=True)
