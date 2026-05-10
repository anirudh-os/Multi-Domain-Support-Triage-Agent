# Multi-Domain Support Triage Agent

A production-ready support ticket classification and response system for multi-domain support automation. Built for the HackerRank Orchestrate hackathon.

The agent ingests support tickets and decides whether to respond directly using grounded documentation or escalate to a human operator. Routing decisions balance safety and coverage—tickets involving billing, fraud, account access, or sensitive permissions automatically escalate. All responses are grounded in the provided support corpus; the agent does not hallucinate features or policies.

## Quick Start

Install dependencies and configure API keys:

```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

Process support tickets:

```bash
python main.py --input support_tickets.csv --output output.csv
```

With pause between requests (useful for rate limits):

```bash
python main.py --input support_tickets.csv --output output.csv --pause-seconds 60
```

Resume from a previous run:

```bash
python main.py --input support_tickets.csv --output output.csv --pause-seconds 60 --resume
```

## Architecture

The system enforces a layered decision flow:

```text
Input Ticket
    ↓
[Prompt Guard] — Detect adversarial or malformed input
    ↓
[Domain Classifier] — Route to HackerRank, Claude, or Visa support docs
    ↓
[Hybrid Retrieval] — BM25 (keyword) + Dense embeddings (semantic)
    ↓
[RRF Fusion] — Reciprocal Rank Fusion (60% dense, 40% BM25)
    ↓
[LLM Router] — Attempt Gemini → Claude → Deterministic fallback
    ↓
[Response Generator] — Generate JSON response or escalation
    ↓
Output CSV (status, product_area, response, request_type, justification)
```

**Retrieval Strategy:**

- **BM25 (40% weight)**: Fast keyword matching, ideal for FAQ and exact phrases
- **Dense embeddings (60% weight)**: Semantic matching using `sentence-transformers/all-MiniLM-L6-v2`, captures paraphrasing and synonymy
- **RRF Fusion**: Combines both ranks deterministically, avoiding algorithm bias
- **Domain Scoping**: Each domain (HackerRank, Claude, Visa) has isolated BM25 and FAISS indices

Cross-encoder reranking is disabled due to PyTorch/LibreSSL incompatibility on macOS; RRF fusion serves as the final ranking step.

## Components

| Module | Purpose |
| -------- | --------- |
| `main.py` | Entry point; CSV processing and result output |
| `agent.py` | Ticket triage orchestration and response generation |
| `domain_retriever.py` | Domain-scoped hybrid search (BM25 + FAISS) |
| `llm_router.py` | LLM selection with fallback chain and key rotation |
| `prompt_guard.py` | Prompt injection and malformed input detection |
| `ranker.py` | RRF fusion and document ranking |
| `embedder.py` | Dense embedding generation (normalized) |
| `bm25_retriever.py` | BM25 full-text indexing |
| `dense_retriever.py` | FAISS-based vector search |
| `chunker.py` | Document splitting (400 tokens, 50-token overlap) |
| `data_loader.py` | Corpus loading and document management |
| `config.py` | Centralized configuration and hyperparameters |
| `utils.py` | Helper functions (text processing, tokenization) |

## Usage

### Running the Agent

Process all tickets:

```bash
python main.py --input ../support_tickets/support_tickets.csv --output ../support_tickets/output.csv
```

Available options:

- `--input`: Path to input CSV file
- `--output`: Path to output CSV file
- `--pause-seconds`: Wait N seconds between requests (default: 0)
- `--resume`: Skip already-processed rows (resume interrupted runs)
- `--max-rows`: Process only first N rows (useful for testing)

### Output Format

The agent produces a CSV file with these columns:

| Column | Type | Description |
| -------- | ------ | ------------- |
| `issue` | string | Original user issue text |
| `subject` | string | Ticket subject line |
| `company` | string | Source company (HackerRank, Claude, or Visa) |
| `response` | string | Agent-generated response to user |
| `product_area` | string | Classified product category |
| `status` | string | `replied` (automated) or `escalated` (human required) |
| `request_type` | string | `product_issue`, `feature_request`, `bug`, or `invalid` |
| `justification` | string | Reasoning for the routing decision |

### Configuration

Key settings in `config.py`:

- `CHUNK_SIZE`: 400 tokens (~300 words per chunk)
- `CHUNK_OVERLAP`: 50 tokens (semantic continuity)
- `RETRIEVAL_K`: 35 documents pre-reranking
- `RERANK_K`: 5 final documents to LLM
- `RRF_DENSE_WEIGHT`: 0.6 (60% bias to semantic)
- `RRF_BM25_WEIGHT`: 0.4 (40% keyword weight)
- `LLM_TEMPERATURE`: 0.0 (deterministic responses)
- `RANDOM_SEED`: 42 (reproducibility)

### Environment Variables

Set in `.env`:

```env
# Primary: Gemini 2.5 Flash
GEMINI_API_KEY=your_key

# Optional: Multiple keys (comma/semicolon/newline-separated) for round-robin rotation
GEMINI_API_KEYS=key1,key2,key3

# Fallback: Anthropic Claude (if Gemini exhausted)
ANTHROPIC_API_KEY=your_key
```

## Testing

Verify corpus loading:

```bash
python -c "
from data_loader import CorpusLoader
import config
loader = CorpusLoader()
total = loader.load_all_corpora(config.DOMAIN_TO_CORPUS)
print(f'Corpus loaded: {total} documents')
"
```

Run RAG pipeline tests:

```bash
python -m pytest test_rag_pipeline.py -v
python -m pytest test_single.py -v
```

## Performance Characteristics

- **Throughput**: ~2-3 queries/sec (retrieval only, no LLM)
- **Retrieval Quality**: RRF fusion provides balanced keyword+semantic relevance
- **Cost**: Optimized via rule-based escalation layer; Gemini free tier sufficient for 56 tickets
- **Reproducibility**: Deterministic seeds, fixed dependency versions, no stochastic components

## Design Principles

1. **Grounding**: All responses cite retrieved documents; no hallucinated features or policies
2. **Safety**: Prompt injection guard, untrusted data handling, gradual escalation
3. **Determinism**: Fixed seeds for FAISS, embeddings, LLM (temperature=0)
4. **Modularity**: Clean separation of retrieval, routing, and response generation
5. **Fallback**: Graceful degradation when LLM unavailable (deterministic rules)

## Future Improvements

### Multilingual Support

Enable handling of non-English tickets via language detection and translation:

- Detect language before RAG retrieval
- Translate query to English for corpus search
- Translate response back to user's language
- Leverages existing English documentation without duplication

### Cross-Encoder Reranking

Re-enable when environment constraints are resolved:

- Use `ms-marco-MiniLM-L-6-v2` for fine-grained relevance scoring
- 3-5% accuracy improvement over RRF
- Requires PyTorch/LibreSSL compatibility fixes on macOS

### Adaptive Retrieval

- Per-domain k-value tuning based on corpus complexity
- Dynamic RRF weighting based on query type (keyword vs. semantic)
- Larger embedding models for improved semantic understanding

### Index Persistence

- Serialize FAISS indices and BM25 vocabularies to disk
- Cache embeddings to reduce recomputation
- Implement incremental indexing for new documents
