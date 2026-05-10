"""
Data loader for the support corpus.
Recursively loads markdown documents from the corpus directories.
"""

import logging
from pathlib import Path
from typing import Optional, Dict, List
import yaml

logger = logging.getLogger(__name__)


class Document:
    """Represents a single document from the corpus."""
    
    def __init__(self, path: Path, domain: str, category: str = "", section_title: str = ""):
        self.path = path
        self.domain = domain
        self.category = category
        self.section_title = section_title
        self.title = path.stem
        self.content = ""
        self.metadata = {}
    
    def load(self) -> None:
        """Load document content from file."""
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                content = f.read()
            
            # Parse YAML frontmatter if present
            if content.startswith("---"):
                parts = content.split("---", 2)
                if len(parts) >= 3:
                    try:
                        self.metadata = yaml.safe_load(parts[1]) or {}
                        self.content = parts[2].strip()
                    except yaml.YAMLError:
                        self.metadata = {}
                        self.content = content
                else:
                    self.content = content
            else:
                self.content = content
            
            logger.debug(f"Loaded document: {self.path}")
        except Exception as e:
            logger.error(f"Error loading document {self.path}: {e}")
            self.content = ""
    
    def get_metadata(self) -> Dict[str, str]:
        """Get document metadata."""
        return {
            "source_domain": self.domain,
            "document_title": self.title,
            "document_path": str(self.path.relative_to(self.path.parent.parent.parent.parent)),
            "document_category": self.category,
            "section_title": self.section_title,
        }


class CorpusLoader:
    """Loads and manages the entire support corpus."""
    
    def __init__(self):
        self.documents: List[Document] = []
    
    def load_corpus(self, corpus_dir: Path, domain: str) -> int:
        """
        Recursively load all markdown files from corpus directory.
        
        Args:
            corpus_dir: Path to the corpus directory
            domain: Domain name (HackerRank, Claude, Visa)
        
        Returns:
            Number of documents loaded
        """
        if not corpus_dir.exists():
            logger.warning(f"Corpus directory not found: {corpus_dir}")
            return 0
        
        loaded_count = 0
        
        # Recursively walk through directory
        for md_file in corpus_dir.glob("**/*.md"):
            # Get category from immediate parent directory
            relative_path = md_file.relative_to(corpus_dir)
            category = relative_path.parent.name if relative_path.parent.name else "root"
            
            doc = Document(
                path=md_file,
                domain=domain,
                category=category,
                section_title=md_file.stem
            )
            doc.load()
            
            if doc.content:  # Only add non-empty documents
                self.documents.append(doc)
                loaded_count += 1
        
        logger.info(f"Loaded {loaded_count} documents from {domain}")
        return loaded_count
    
    def load_all_corpora(self, domains_and_paths: Dict[str, Path]) -> int:
        """
        Load all corpus domains.
        
        Args:
            domains_and_paths: Dictionary mapping domain names to corpus paths
        
        Returns:
            Total number of documents loaded
        """
        total_count = 0
        for domain, corpus_path in domains_and_paths.items():
            count = self.load_corpus(corpus_path, domain)
            total_count += count
        
        logger.info(f"Total documents loaded: {total_count}")
        return total_count
    
    def get_documents_by_domain(self, domain: str) -> List[Document]:
        """Get all documents for a specific domain."""
        return [doc for doc in self.documents if doc.domain.lower() == domain.lower()]
    
    def get_all_documents(self) -> List[Document]:
        """Get all documents."""
        return self.documents
