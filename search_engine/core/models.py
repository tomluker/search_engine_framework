"""Core domain models for the search engine."""
from typing import Any, Dict, List, Optional
from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field

class Chunk(BaseModel):
    """A semantic segment of a document."""
    chunk_id: str
    text: str
    context: str = ""  # e.g., "Heading 1 > Heading 2" to preserve structural context
    metadata: Dict[str, Any] = Field(default_factory=dict)
    
class Document(BaseModel):
    """A single document consisting of raw content, metadata, and extracted chunks."""
    doc_id: str
    content: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    chunks: List[Chunk] = Field(default_factory=list)

class Query(BaseModel):
    """A structured search query decomposed from a user's natural language input."""
    raw_query: str
    search_terms: List[str] = Field(default_factory=list)
    filters: Dict[str, Any] = Field(default_factory=dict)  # e.g., {"file_type": "pdf"}
    entity_ids: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

class SearchResult(BaseModel):
    """A unified result from the hybrid search and retrieval pipeline."""
    doc_id: str
    score: float
    metadata: Dict[str, Any] = Field(default_factory=dict)
    snippets: List[str] = Field(default_factory=list)
