"""Tests for code parsing and chunking."""
import pytest
from pathlib import Path
from search_engine.ingestion.code import CodeParser, PythonCodeChunker

@pytest.fixture
def sample_py_file(tmp_path):
    p = tmp_path / "sample.py"
    content = '''"""Module docstring."""

def hello_world():
    print("Hello")

class Greeter:
    def greet(self):
        return "Greetings!"
'''
    p.write_text(content)
    return str(p)

def test_code_parser(sample_py_file):
    parser = CodeParser()
    doc = parser.parse(sample_py_file)
    
    assert doc.metadata["filename"] == "sample.py"
    assert doc.metadata["file_type"] == "py"
    assert doc.metadata["language"] == "python"
    assert "class Greeter:" in doc.content

def test_python_code_chunker(sample_py_file):
    parser = CodeParser()
    chunker = PythonCodeChunker()
    
    doc = parser.parse(sample_py_file)
    chunks = chunker.chunk(doc)
    
    # Expect 3 chunks: module docstring, hello_world function, Greeter class
    assert len(chunks) == 3
    
    # Find chunks by context
    contexts = {c.context: c for c in chunks}
    
    assert "module_docstring" in contexts
    assert contexts["module_docstring"].text.startswith('"""Module docstring.')
    
    assert "hello_world" in contexts
    assert contexts["hello_world"].text.startswith("def hello_world():")
    
    assert "Greeter" in contexts
    assert contexts["Greeter"].text.startswith("class Greeter:")
    assert "def greet" in contexts["Greeter"].text  # Methods included in class chunk
