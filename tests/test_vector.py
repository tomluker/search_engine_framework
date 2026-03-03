"""Tests for VectorIndex."""
import pytest
from search_engine.core.models import Document, Chunk, Query
from search_engine.indices.vector import VectorIndex

@pytest.fixture
def temp_vector_index(tmp_path):
    # Use a specific temp path for DB
    db_path = str(tmp_path / "lancedb")
    # For speed in tests, use the smallest viable exact model or mock it
    # But since tests need to run fast, we will just use the default small model
    # (all-MiniLM-L6-v2) - it caches locally.
    index = VectorIndex(uri=db_path)
    return index

def test_vector_index_add_and_search(temp_vector_index):
    # Setup some dummy docs
    doc1 = Document(
        doc_id="d1",
        content="Optimization for relational databases is very important.",
        chunks=[
            Chunk(chunk_id="c1", text="Optimization for relational databases.", context="Intro"),
            Chunk(chunk_id="c2", text="Create B-tree indexes.", context="Indexing")
        ]
    )
    
    doc2 = Document(
        doc_id="d2",
        content="Kubernetes is a container orchestration platform.",
        chunks=[
            Chunk(chunk_id="c3", text="Kubernetes manages containers.", context="K8s")
        ]
    )
    
    # Add docs
    temp_vector_index.add_document(doc1)
    temp_vector_index.add_document(doc2)
    temp_vector_index.build()
    
    # Ensure table was created
    assert temp_vector_index.table is not None
    
    # Search for something related to databases
    query = Query(raw_query="how to optimize sql query")
    results = temp_vector_index.search(query, top_k=5)
    
    assert len(results) > 0
    # SQL optimization should match d1 closer than d2
    assert results[0].doc_id == "d1"
    
    # Search for containers
    query2 = Query(raw_query="docker containers")
    results2 = temp_vector_index.search(query2, top_k=5)
    assert len(results2) > 0
    assert results2[0].doc_id == "d2"
