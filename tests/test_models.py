"""Unit tests for the core models."""
import pytest
from search_engine.core.models import Chunk, Document, Query, SearchResult

def test_chunk_creation():
    chunk = Chunk(chunk_id="c1", text="Hello world", context="H1")
    assert chunk.chunk_id == "c1"
    assert chunk.text == "Hello world"
    assert chunk.context == "H1"
    assert chunk.metadata == {}

def test_document_creation():
    chunk = Chunk(chunk_id="c1", text="Hello world")
    doc = Document(
        doc_id="d1", 
        content="# Hello\nHello world", 
        metadata={"author": "John"},
        chunks=[chunk]
    )
    assert doc.doc_id == "d1"
    assert doc.metadata["author"] == "John"
    assert len(doc.chunks) == 1
    assert doc.chunks[0].chunk_id == "c1"

def test_query_creation():
    query = Query(
        raw_query="pdf by john", 
        search_terms=["database"], 
        filters={"type": "pdf"}
    )
    assert query.raw_query == "pdf by john"
    assert query.search_terms == ["database"]
    assert query.filters == {"type": "pdf"}
    assert query.entity_ids == []

def test_search_result_creation():
    res = SearchResult(
        doc_id="d1", 
        score=0.95, 
        metadata={"title": "Test"}, 
        snippets=["Hello world"]
    )
    assert res.doc_id == "d1"
    assert res.score == 0.95
    assert res.metadata == {"title": "Test"}
    assert len(res.snippets) == 1
