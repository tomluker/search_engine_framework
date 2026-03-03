"""Tests for Markdown parsing and chunking."""
import pytest
import os
from pathlib import Path
from search_engine.ingestion.markdown import MarkdownParser, StructureAwareChunker

@pytest.fixture
def sample_md_file(tmp_path):
    p = tmp_path / "test.md"
    content = """# Database Optimization
This is the intro.
## Query Analysis
When analyzing slow queries...
```sql
SELECT * FROM table;
```
## Index Strategies
Choose indexes based on...
"""
    p.write_text(content)
    return str(p)

def test_markdown_parser(sample_md_file):
    parser = MarkdownParser()
    doc = parser.parse(sample_md_file)
    
    assert doc.metadata["filename"] == "test.md"
    assert doc.metadata["file_type"] == "md"
    assert "Database Optimization" in doc.content

def test_structure_aware_chunking(sample_md_file):
    parser = MarkdownParser()
    chunker = StructureAwareChunker()
    
    doc = parser.parse(sample_md_file)
    chunks = chunker.chunk(doc)
    
    # Expect 3 chunks:
    # 1. H1 text
    # 2. H2 Query Analysis
    # 3. H2 Index Strategies
    assert len(chunks) == 3
    
    # Check H1 chunk
    assert chunks[0].context == "Database Optimization"
    assert "This is the intro." in chunks[0].text
    
    # Check H2 chunk 1
    assert chunks[1].context == "Database Optimization > Query Analysis"
    assert "When analyzing slow queries..." in chunks[1].text
    assert "SELECT" in chunks[1].text  # Should contain the code block
    
    # Check H2 chunk 2
    assert chunks[2].context == "Database Optimization > Index Strategies"
    assert "Choose indexes based on" in chunks[2].text
