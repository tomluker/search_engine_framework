import os
import pytest
from search_engine.engine import SearchEngine
from search_engine.ingestion.markdown import generate_id

@pytest.fixture(scope="module")
def temp_env(tmp_path_factory):
    # Create temp data dir and dummy files to ingest
    env_dir = tmp_path_factory.mktemp("e2e_env")
    data_dir = env_dir / "data"
    docs_dir = env_dir / "docs"
    docs_dir.mkdir()
    
    md_content = "# K8s Docs\nKubernetes is a container orchestration platform managed by CNCF."
    # Create a markdown file
    md_file = docs_dir / "test.md"
    md_file.write_text(md_content)
    
    py_content = 'def add(a, b):\n    """Adds two numbers."""\n    return a + b\n'
    # Create a python file
    py_file = docs_dir / "main.py"
    py_file.write_text(py_content)
    
    return {
        "data_dir": str(data_dir),
        "docs_dir": str(docs_dir),
        "md_file": str(md_file),
        "md_doc_id": generate_id(md_content),
        "py_file": str(py_file),
        "py_doc_id": generate_id(py_content)
    }

def test_end_to_end_search(temp_env):
    engine = SearchEngine(data_dir=temp_env["data_dir"])
    
    # Ingest entire directory
    num_ingested = engine.ingest_directory(temp_env["docs_dir"])
    assert num_ingested == 2
    
    # Search for markdown content concepts
    # 'Kubernetes' should match the markdown file via BM25/Vector and Entity extraction
    results = engine.search("kubernetes orchestration type:md")
    assert len(results) > 0
    # Should find the test.md file (by doc_id)
    assert results[0].doc_id == temp_env["md_doc_id"]
    
    # Verify metadata shows the source
    # Given we use hybrid, exact metadata format may vary based on fusion, but ID must match
    
    # Search for code concept
    # 'add numbers' -> python code snippet
    # Since VectorIndex is mocked right now, lexical fallback or exact word match handles this
    code_results = engine.search("add numbers type:py")
    assert len(code_results) > 0
    assert code_results[0].doc_id == temp_env["py_doc_id"]
