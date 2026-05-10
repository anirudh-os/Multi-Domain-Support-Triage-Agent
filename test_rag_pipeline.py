"""
Test script for validating the RAG pipeline with sample data.
Measures performance, retrieval quality, and provides statistics.
"""

import sys
import time
import logging
from pathlib import Path
import csv
from collections import defaultdict

# Add code directory to path
sys.path.insert(0, str(Path(__file__).parent))

import config
from data_loader import CorpusLoader
from chunker import DocumentChunker
from embedder import DenseEmbedder
from bm25_retriever import BM25Retriever
from dense_retriever import DenseRetriever
from domain_retriever import DomainRetrievalHub
from ranker import HybridRetriever
from utils import setup_logging

logger = setup_logging("INFO")


class RAGPipelineTester:
    """Tests and profiles the RAG pipeline."""
    
    def __init__(self):
        self.loader = None
        self.chunker = None
        self.embedder = None
        self.bm25_ret = None
        self.dense_ret = None
        self.hybrid = None
        self.domain_hub = None
        self.chunks = None
        self.chunk_texts = None
        self.sample_issues = []
        self.performance_stats = {
            "loading_time": 0,
            "chunking_time": 0,
            "embedding_time": 0,
            "bm25_index_time": 0,
            "faiss_index_time": 0,
            "retrieval_times": [],
            "total_docs": 0,
            "total_chunks": 0,
        }
    
    def load_corpus(self) -> None:
        """Load the support corpus."""
        logger.info("=" * 60)
        logger.info("STAGE 1: Loading Corpus")
        logger.info("=" * 60)
        
        start_time = time.time()
        
        self.loader = CorpusLoader()
        total_docs = self.loader.load_all_corpora(config.DOMAIN_TO_CORPUS)
        
        load_time = time.time() - start_time
        self.performance_stats["loading_time"] = load_time
        self.performance_stats["total_docs"] = total_docs
        
        logger.info(f"✓ Loaded {total_docs} documents in {load_time:.2f}s")
    
    def chunk_corpus(self) -> None:
        """Chunk all documents."""
        logger.info("\n" + "=" * 60)
        logger.info("STAGE 2: Chunking Documents")
        logger.info("=" * 60)
        
        start_time = time.time()
        
        self.chunker = DocumentChunker(
            chunk_size=config.CHUNK_SIZE,
            overlap=config.CHUNK_OVERLAP
        )
        
        docs = self.loader.get_all_documents()
        self.chunks = self.chunker.chunk_documents(docs)
        self.chunk_texts = self.chunker.get_chunk_texts()
        
        chunk_time = time.time() - start_time
        self.performance_stats["chunking_time"] = chunk_time
        self.performance_stats["total_chunks"] = len(self.chunks)
        
        logger.info(f"✓ Created {len(self.chunks)} chunks in {chunk_time:.2f}s")
        logger.info(f"  - Average chunk size: {len(self.chunk_texts[0].split()) if self.chunk_texts else 0} words")
    
    def build_embeddings(self) -> None:
        """Generate embeddings for all chunks."""
        logger.info("\n" + "=" * 60)
        logger.info("STAGE 3: Generating Embeddings")
        logger.info("=" * 60)
        
        start_time = time.time()
        
        self.embedder = DenseEmbedder(
            model_name=config.EMBEDDING_MODEL,
            batch_size=config.EMBEDDING_BATCH_SIZE
        )
        
        logger.info(f"Embedding {len(self.chunk_texts)} chunks...")
        embeddings = self.embedder.embed(self.chunk_texts, normalize=True)
        
        embed_time = time.time() - start_time
        self.performance_stats["embedding_time"] = embed_time
        
        logger.info(f"✓ Generated embeddings in {embed_time:.2f}s")
        logger.info(f"  - Embedding dimension: {self.embedder.get_embedding_dimension()}")
        logger.info(f"  - Speed: {len(self.chunk_texts) / embed_time:.0f} chunks/sec")
        
        return embeddings
    
    def build_bm25_index(self) -> None:
        """Build BM25 index."""
        logger.info("\n" + "=" * 60)
        logger.info("STAGE 4: Building BM25 Index")
        logger.info("=" * 60)
        
        start_time = time.time()
        
        self.bm25_ret = BM25Retriever()
        self.bm25_ret.build_index(self.chunk_texts)
        
        bm25_time = time.time() - start_time
        self.performance_stats["bm25_index_time"] = bm25_time
        
        logger.info(f"✓ Built BM25 index in {bm25_time:.2f}s")
        logger.info(f"  - Index size: {self.bm25_ret.get_index_size()} documents")
    
    def build_faiss_index(self, embeddings) -> None:
        """Build FAISS index."""
        logger.info("\n" + "=" * 60)
        logger.info("STAGE 5: Building FAISS Index")
        logger.info("=" * 60)
        
        start_time = time.time()
        
        self.dense_ret = DenseRetriever(
            embedding_dim=self.embedder.get_embedding_dimension(),
            seed=config.FAISS_SEED
        )
        self.dense_ret.build_index(embeddings, self.chunk_texts, normalize=False)
        
        faiss_time = time.time() - start_time
        self.performance_stats["faiss_index_time"] = faiss_time
        
        logger.info(f"✓ Built FAISS index in {faiss_time:.2f}s")
        logger.info(f"  - Index size: {self.dense_ret.get_index_size()} documents")
    
    def setup_hybrid_retriever(self) -> None:
        """Setup hybrid retriever."""
        logger.info("\n" + "=" * 60)
        logger.info("STAGE 6: Setting up Hybrid Retriever")
        logger.info("=" * 60)
        
        self.domain_hub = DomainRetrievalHub(enable_dense=False)
        self.domain_hub.build()
        
        self.hybrid = HybridRetriever(
            bm25_retriever=self.bm25_ret,
            dense_retriever=self.dense_ret,
            embedder=self.embedder,
            domain_hub=self.domain_hub,
            bm25_weight=config.RRF_BM25_WEIGHT,
            dense_weight=config.RRF_DENSE_WEIGHT,
            retrieval_k=config.RETRIEVAL_K,
            rerank_k=config.RERANK_K,
        )
        self.hybrid.chunk_texts = self.chunk_texts
        self.hybrid.chunk_metadatas = self.chunker.get_chunk_metadatas()
        
        logger.info("✓ Hybrid retriever configured")
    
    def load_sample_issues(self) -> None:
        """Load sample issues from CSV."""
        sample_file = config.SUPPORT_ISSUES_DIR / "sample_support_tickets.csv"
        
        if not sample_file.exists():
            logger.error(f"Sample issues file not found: {sample_file}")
            return
        
        with open(sample_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            self.sample_issues = list(reader)
        
        logger.info(f"Loaded {len(self.sample_issues)} sample issues")
    
    def test_retrieval(self, limit: int = 10) -> None:
        """Test retrieval on sample issues."""
        logger.info("\n" + "=" * 60)
        logger.info("STAGE 7: Testing Retrieval")
        logger.info("=" * 60)
        
        if not self.sample_issues:
            logger.warning("No sample issues to test")
            return
        
        test_samples = self.sample_issues[:limit]
        results_summary = []
        
        for idx, issue in enumerate(test_samples, 1):
            issue_text = issue.get("Issue", "")[:500]  # Truncate for display
            expected_area = issue.get("Product Area", "Unknown")
            expected_status = issue.get("Status", "Unknown")
            
            # Run retrieval
            start_time = time.time()
            retrieved_docs = self.hybrid.retrieve(issue_text, company=issue.get("Company", ""))
            retrieval_time = time.time() - start_time
            
            self.performance_stats["retrieval_times"].append(retrieval_time)
            
            results_summary.append({
                "idx": idx,
                "issue": issue_text[:80],
                "expected_area": expected_area,
                "expected_status": expected_status,
                "retrieved_count": len(retrieved_docs),
                "retrieval_time": retrieval_time,
                "top_doc_score": retrieved_docs[0]["score"] if retrieved_docs else 0,
            })
            
            logger.info(f"\n[Test {idx}/{len(test_samples)}]")
            logger.info(f"Issue: {issue_text[:100]}...")
            logger.info(f"Expected: {expected_area} / {expected_status}")
            logger.info(f"Retrieved {len(retrieved_docs)} documents in {retrieval_time:.3f}s")
            
            if retrieved_docs:
                for rank, doc in enumerate(retrieved_docs, 1):
                    logger.info(f"  {rank}. [Score: {doc['score']:.4f}] {doc['text'][:100]}...")
        
        return results_summary
    
    def generate_report(self, retrieval_results=None) -> str:
        """Generate performance report."""
        logger.info("\n" + "=" * 60)
        logger.info("PERFORMANCE REPORT")
        logger.info("=" * 60)
        
        report = []
        report.append("\n" + "=" * 60)
        report.append("RAG PIPELINE PERFORMANCE METRICS")
        report.append("=" * 60)
        
        # Timeline
        report.append(f"\n[CORPUS LOADING]")
        report.append(f"  Time: {self.performance_stats['loading_time']:.2f}s")
        report.append(f"  Documents: {self.performance_stats['total_docs']}")
        
        report.append(f"\n[CHUNKING]")
        report.append(f"  Time: {self.performance_stats['chunking_time']:.2f}s")
        report.append(f"  Total chunks: {self.performance_stats['total_chunks']}")
        report.append(f"  Avg chunks per document: {self.performance_stats['total_chunks'] / max(1, self.performance_stats['total_docs']):.1f}")
        
        report.append(f"\n[EMBEDDING]")
        report.append(f"  Time: {self.performance_stats['embedding_time']:.2f}s")
        report.append(f"  Speed: {self.performance_stats['total_chunks'] / self.performance_stats['embedding_time']:.0f} chunks/sec")
        
        report.append(f"\n[INDEXING]")
        report.append(f"  BM25 time: {self.performance_stats['bm25_index_time']:.2f}s")
        report.append(f"  FAISS time: {self.performance_stats['faiss_index_time']:.2f}s")
        report.append(f"  Total index time: {self.performance_stats['bm25_index_time'] + self.performance_stats['faiss_index_time']:.2f}s")
        
        total_setup_time = (
            self.performance_stats['loading_time'] +
            self.performance_stats['chunking_time'] +
            self.performance_stats['embedding_time'] +
            self.performance_stats['bm25_index_time'] +
            self.performance_stats['faiss_index_time']
        )
        report.append(f"\n[TOTAL SETUP TIME]")
        report.append(f"  {total_setup_time:.2f}s")
        
        # Retrieval stats
        if self.performance_stats["retrieval_times"]:
            avg_time = sum(self.performance_stats["retrieval_times"]) / len(self.performance_stats["retrieval_times"])
            min_time = min(self.performance_stats["retrieval_times"])
            max_time = max(self.performance_stats["retrieval_times"])
            
            report.append(f"\n[RETRIEVAL]")
            report.append(f"  Queries tested: {len(self.performance_stats['retrieval_times'])}")
            report.append(f"  Avg time per query: {avg_time:.3f}s")
            report.append(f"  Min time: {min_time:.3f}s")
            report.append(f"  Max time: {max_time:.3f}s")
            report.append(f"  Throughput: {1 / avg_time:.1f} queries/sec")
        
        # Resource estimates
        report.append(f"\n[RESOURCE ESTIMATES]")
        report.append(f"  Documents indexed: {self.performance_stats['total_docs']}")
        report.append(f"  Chunks indexed: {self.performance_stats['total_chunks']}")
        report.append(f"  Embedding dimension: 384")
        report.append(f"  Approx. memory for embeddings: {self.performance_stats['total_chunks'] * 384 * 4 / 1024 / 1024:.1f} MB")
        
        # Retrieval quality
        if retrieval_results:
            report.append(f"\n[RETRIEVAL QUALITY]")
            avg_score = sum(r["top_doc_score"] for r in retrieval_results) / len(retrieval_results)
            report.append(f"  Avg top-document score: {avg_score:.4f}")
            report.append(f"  Avg retrieved documents: {sum(r['retrieved_count'] for r in retrieval_results) / len(retrieval_results):.1f}")
        
        report_text = "\n".join(report)
        logger.info(report_text)
        
        return report_text
    
    def run_full_test(self, test_limit: int = 10) -> None:
        """Run complete RAG pipeline test."""
        try:
            # Initialize
            self.load_corpus()
            self.chunk_corpus()
            embeddings = self.build_embeddings()
            self.build_bm25_index()
            self.build_faiss_index(embeddings)
            self.setup_hybrid_retriever()
            
            # Load and test
            self.load_sample_issues()
            retrieval_results = self.test_retrieval(limit=test_limit)
            
            # Generate report
            self.generate_report(retrieval_results)
            
            logger.info("\n" + "=" * 60)
            logger.info("✓ RAG PIPELINE TEST COMPLETE")
            logger.info("=" * 60)
            
        except Exception as e:
            logger.error(f"Error during pipeline test: {e}", exc_info=True)
            raise


def main():
    """Main test entry point."""
    logger.info("\nStarting RAG Pipeline Test Suite\n")
    
    tester = RAGPipelineTester()
    tester.run_full_test(test_limit=10)


if __name__ == "__main__":
    main()
