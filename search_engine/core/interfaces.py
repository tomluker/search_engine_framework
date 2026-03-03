"""Abstract base classes defining the core interfaces for the search engine."""
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from search_engine.core.models import Chunk, Document, Query, SearchResult

class DocumentParser(ABC):
    """Base interface for parsing various document types into unstructured text and metadata."""
    
    @abstractmethod
    def parse(self, filepath: str) -> Document:
        """Parse a file into a Document object.
        
        Args:
            filepath: Path to the document.
            
        Returns:
            A parsed Document instance.
        """
        pass

class Chunker(ABC):
    """Base interface for splitting documents into semantic chunks."""
    
    @abstractmethod
    def chunk(self, document: Document) -> List[Chunk]:
        """Split a document into chunks.
        
        Args:
            document: The document to chunk.
            
        Returns:
            A list of semantic Chunks.
        """
        pass

class Index(ABC):
    """Base interface for a search index (e.g., Lexical, Vector, Facet)."""
    
    @abstractmethod
    def add_document(self, document: Document) -> None:
        """Add a document to the index.
        
        Args:
            document: The document to index (including chunks).
        """
        pass
        
    @abstractmethod
    def search(self, query: Query, top_k: int = 10) -> List[SearchResult]:
        """Search the index.
        
        Args:
            query: The parsed Query object.
            top_k: The number of results to return.
            
        Returns:
            A list of SearchResult objects.
        """
        pass
    
    @abstractmethod
    def build(self) -> None:
        """Finalize the index build process (e.g. committing changes)."""
        pass

class Searcher(ABC):
    """Base interface for the main retrieval coordinator."""
    
    @abstractmethod
    def search(self, raw_query: str, top_k: int = 10) -> List[SearchResult]:
        """Perform a full search pipeline (understanding -> retrieval -> ranking).
        
        Args:
            raw_query: The natural language query from the user.
            top_k: Number of final results to return.
            
        Returns:
            A list of ranked SearchResult objects.
        """
        pass
