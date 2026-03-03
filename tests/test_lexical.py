"""Tests for LexicalFacetIndex."""
import pytest
from search_engine.core.models import Document, Query
from search_engine.indices.lexical import LexicalFacetIndex

@pytest.fixture
def temp_lexical_index(tmp_path):
    index_path = str(tmp_path / "tantivy_idx")
    index = LexicalFacetIndex(index_path=index_path)
    return index

def test_lexical_facet_index(temp_lexical_index):
    # Setup documents
    doc1 = Document(
        doc_id="d1",
        content="The quick brown fox jumps over the lazy dog.",
        metadata={"file_type": "pdf", "author": "john"}
    )
    doc2 = Document(
        doc_id="d2",
        content="A fast brown fox leaps over a sleeping dog.",
        metadata={"file_type": "md", "author": "jane"}
    )
    
    # Add and build
    temp_lexical_index.add_document(doc1)
    temp_lexical_index.add_document(doc2)
    temp_lexical_index.build()
    
    # 1. Simple text search
    q1 = Query(raw_query="quick fox")
    res1 = temp_lexical_index.search(q1)
    assert len(res1) == 1
    assert res1[0].doc_id == "d1"
    
    # 2. Search both
    q2 = Query(raw_query="brown fox dog")
    res2 = temp_lexical_index.search(q2)
    assert len(res2) == 2
    
    # 3. Facet filtering
    q3 = Query(raw_query="brown fox", filters={"author": "jane"})
    res3 = temp_lexical_index.search(q3)
    assert len(res3) == 1
    assert res3[0].doc_id == "d2"
