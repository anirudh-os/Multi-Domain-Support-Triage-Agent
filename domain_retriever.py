"""Domain-scoped retrieval bundles for HackerRank, Claude, and Visa."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import config
from bm25_retriever import BM25Retriever
from chunker import DocumentChunker
from data_loader import CorpusLoader
from dense_retriever import DenseRetriever
from embedder import DenseEmbedder
from retrieval_utils import reciprocal_rank_fusion

logger = logging.getLogger(__name__)


@dataclass
class DomainRetrievalBundle:
    """Retrieval assets for a single support domain."""

    domain: str
    bm25: BM25Retriever
    chunk_texts: List[str]
    chunk_metadatas: List[Dict[str, str]]
    dense: Optional[DenseRetriever] = None
    embedder: Optional[DenseEmbedder] = None


class DomainRetrievalHub:
    """Builds and serves one retrieval index per support domain."""

    def __init__(self, enable_dense: bool = False):
        self.enable_dense = enable_dense
        self._bundles: Dict[str, DomainRetrievalBundle] = {}

    @staticmethod
    def _normalize_domain(domain: str) -> str:
        return (domain or "").strip().lower()

    def build(self) -> Dict[str, DomainRetrievalBundle]:
        """Build retrieval bundles for all configured domains."""
        if self._bundles:
            return self._bundles

        for domain, corpus_dir in config.DOMAIN_TO_CORPUS.items():
            logger.info("Building retrieval bundle for %s", domain)
            loader = CorpusLoader()
            loader.load_corpus(corpus_dir, domain)
            documents = loader.get_all_documents()

            chunker = DocumentChunker(
                chunk_size=config.CHUNK_SIZE,
                overlap=config.CHUNK_OVERLAP,
                tokens_per_word=config.APPROX_TOKENS_PER_WORD,
            )
            chunker.chunk_documents(documents)
            chunk_texts = chunker.get_chunk_texts()
            chunk_metadatas = chunker.get_chunk_metadatas()

            bm25 = BM25Retriever()
            bm25.build_index(chunk_texts)

            dense = None
            embedder = None
            if self.enable_dense:
                try:
                    embedder = DenseEmbedder(
                        model_name=config.EMBEDDING_MODEL,
                        batch_size=config.EMBEDDING_BATCH_SIZE,
                        device="cpu",
                    )
                    embeddings = embedder.embed(chunk_texts, normalize=True)
                    dense = DenseRetriever(
                        embedding_dim=embedder.get_embedding_dimension(),
                        seed=config.FAISS_SEED,
                    )
                    dense.build_index(embeddings, chunk_texts, normalize=False)
                except Exception as exc:
                    logger.warning("Dense retrieval disabled for %s after setup failure: %s", domain, exc)
                    dense = None
                    embedder = None

            self._bundles[self._normalize_domain(domain)] = DomainRetrievalBundle(
                domain=domain,
                bm25=bm25,
                chunk_texts=chunk_texts,
                chunk_metadatas=chunk_metadatas,
                dense=dense,
                embedder=embedder,
            )

        return self._bundles

    def infer_domain(self, company: str) -> Optional[str]:
        """Map a company field to a retrieval domain."""
        value = self._normalize_domain(company)
        if not value:
            return None
        if value == "hackerrank":
            return "hackerrank"
        if value in {"claude", "visa"}:
            return value
        return None

    def get_bundle(self, company: str) -> Optional[DomainRetrievalBundle]:
        domain = self.infer_domain(company)
        if not domain:
            return None
        self.build()
        return self._bundles.get(domain)

    def retrieve(self, query: str, company: str = "", k: int = 5) -> List[Dict[str, Any]]:
        """Retrieve support chunks from the most relevant domain bundle."""
        bundles = self.build()
        domain = self.infer_domain(company)

        if domain and domain in bundles:
            bundle = bundles[domain]
            return self._retrieve_from_bundle(bundle, query, k)

        # If no company is supplied, search all domains but stay domain-scoped per index.
        merged: List[Dict[str, Any]] = []
        for bundle in bundles.values():
            merged.extend(self._retrieve_from_bundle(bundle, query, max(1, k // max(len(bundles), 1))))

        merged.sort(key=lambda item: item.get("score", 0.0), reverse=True)
        return merged[:k]

    def retrieve_with_rerank(
        self,
        query: str,
        company: str = "",
        retrieval_k: int = 35,
        rerank_k: int = 5,
        reranker: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve candidates from the right domain and return the top RRF-ranked documents."""
        bundles = self.build()
        domain = self.infer_domain(company)

        if domain and domain in bundles:
            bundle = bundles[domain]
            candidates = self._retrieve_from_bundle(bundle, query, retrieval_k)
            return candidates[:rerank_k]

        merged: List[Dict[str, Any]] = []
        for bundle in bundles.values():
            merged.extend(self._retrieve_from_bundle(bundle, query, max(1, retrieval_k // max(len(bundles), 1))))

        merged.sort(key=lambda item: item.get("score", 0.0), reverse=True)
        merged = merged[:retrieval_k]
        return merged[:rerank_k]

    def _retrieve_from_bundle(self, bundle: DomainRetrievalBundle, query: str, k: int) -> List[Dict[str, Any]]:
        bm25_results = bundle.bm25.retrieve(query, k=max(k, config.RETRIEVAL_K))

        if bundle.dense is None or bundle.embedder is None:
            return [
                {
                    "index": idx,
                    "score": float(score),
                    "text": bundle.chunk_texts[idx],
                    "metadata": bundle.chunk_metadatas[idx],
                    "domain": bundle.domain,
                }
                for idx, score in bm25_results[:k]
            ]

        query_embedding = bundle.embedder.embed_single(query, normalize=True)
        dense_results = bundle.dense.retrieve(query_embedding, k=max(k, config.RETRIEVAL_K))

        fused = reciprocal_rank_fusion(
            bm25_results=bm25_results,
            dense_results=dense_results,
            bm25_weight=config.RRF_BM25_WEIGHT,
            dense_weight=config.RRF_DENSE_WEIGHT,
            k=k,
        )

        return [
            {
                "index": idx,
                "score": float(score),
                "text": bundle.chunk_texts[idx],
                "metadata": bundle.chunk_metadatas[idx],
                "domain": bundle.domain,
            }
            for idx, score in fused
            if idx < len(bundle.chunk_texts)
        ]

