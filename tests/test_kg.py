"""Tests for Entity Extraction and Knowledge Graph."""
import pytest
from search_engine.core.models import Document
from search_engine.graph.kg import EntityExtractor, KnowledgeGraph

@pytest.fixture(scope="module")
def extractor():
    # Use the small model for tests
    return EntityExtractor(model_name="en_core_web_sm")

@pytest.fixture
def temp_kg(tmp_path):
    db_path = str(tmp_path / "kuzu_test")
    return KnowledgeGraph(db_path=db_path)

def test_entity_extraction(extractor):
    content = "Apple Inc. announced a new product in California today. Tim Cook was there."
    doc = Document(doc_id="d1", content=content)
    
    extraction = extractor.extract(doc)
    
    assert len(extraction.entities) >= 3
    entity_names = [e.name for e in extraction.entities]
    
    # Check that key entities were found and lowercased
    assert "apple inc." in entity_names
    assert "california" in entity_names
    assert "tim cook" in entity_names
    
    # Check relations (co-occurrence in sentence)
    assert len(extraction.relations) >= 1
    # 'apple inc.' and 'california' are in the same sentence
    rel_subjects = [r[0] for r in extraction.relations]
    rel_objects = [r[2] for r in extraction.relations]
    assert "apple inc." in rel_subjects or "california" in rel_subjects

def test_knowledge_graph(extractor, temp_kg):
    content = "Google is located in Mountain View. Sundar Pichai works at Google."
    doc = Document(doc_id="d2", content=content)
    
    extraction = extractor.extract(doc)
    
    # Add to graph
    temp_kg.add_document(doc, extraction)
    
    # Query docs for entity
    docs_for_google = temp_kg.get_documents_for_entity("google")
    assert "d2" in docs_for_google
    
    # Query related entities (Sundar Pichai should be related to Google via co-occurrence)
    related = temp_kg.get_related_entities("sundar pichai")
    assert "google" in related
