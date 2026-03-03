"""Tests for abstract interfaces."""
import pytest
from typing import List
from search_engine.core.interfaces import DocumentParser, Chunker, Index, Searcher
from search_engine.core.models import Chunk, Document, Query, SearchResult

class DummyParser(DocumentParser):
    def parse(self, filepath: str) -> Document:
        return Document(doc_id="d1", content="test")

class DummyChunker(Chunker):
    def chunk(self, document: Document) -> List[Chunk]:
        return [Chunk(chunk_id=f"{document.doc_id}_c1", text=document.content)]

class DummyIndex(Index):
    def __init__(self):
        self.docs = []
        
    def add_document(self, document: Document) -> None:
        self.docs.append(document)
        
    def search(self, query: Query, top_k: int = 10) -> List[SearchResult]:
        return [SearchResult(doc_id=doc.doc_id, score=1.0) for doc in self.docs][:top_k]
        
    def build(self) -> None:
        pass

class DummySearcher(Searcher):
    def search(self, raw_query: str, top_k: int = 10) -> List[SearchResult]:
        return [SearchResult(doc_id="d1", score=1.0)]

def test_dummy_parser():
    parser = DummyParser()
    doc = parser.parse("dummy.txt")
    assert doc.doc_id == "d1"
    assert doc.content == "test"

def test_dummy_chunker():
    chunker = DummyChunker()
    doc = Document(doc_id="d1", content="test")
    chunks = chunker.chunk(doc)
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "d1_c1"
    assert chunks[0].text == "test"

def test_dummy_index():
    index = DummyIndex()
    doc = Document(doc_id="d1", content="test")
    index.add_document(doc)
    index.build()
    
    query = Query(raw_query="test")
    results = index.search(query, top_k=5)
    assert len(results) == 1
    assert results[0].doc_id == "d1"

def test_dummy_searcher():
    searcher = DummySearcher()
    results = searcher.search("test query")
    assert len(results) == 1
    assert results[0].doc_id == "d1"
