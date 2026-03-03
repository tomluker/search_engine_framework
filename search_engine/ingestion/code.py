"""Code structure-aware parser using tree-sitter."""
import hashlib
from typing import Any, Dict, List
from pathlib import Path
from pydantic import BaseModel
import tree_sitter
from tree_sitter_python import language as python_language

from search_engine.core.models import Document, Chunk
from search_engine.core.interfaces import DocumentParser, Chunker
from search_engine.ingestion.markdown import generate_id

class CodeParser(DocumentParser):
    """Parses source code into a Document with file metadata."""
    
    def parse(self, filepath: str) -> Document:
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {filepath}")
            
        with open(path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Try to infer language from extension
        ext = path.suffix.lower()
        language = "code"
        if ext == ".py":
            language = "python"
        elif ext in [".js", ".ts"]:
            language = "javascript"
            
        metadata: Dict[str, Any] = {
            "filename": path.name,
            "path": str(path.absolute()),
            "file_type": ext.lstrip('.'),
            "language": language,
            "modified": path.stat().st_mtime
        }
        
        doc_id = generate_id(content)
        return Document(doc_id=doc_id, content=content, metadata=metadata)

class PythonCodeChunker(Chunker):
    """Chunks Python code by functions and classes using tree-sitter."""
    
    def __init__(self):
        # Explicit initialization compatible with tree-sitter 0.22+
        self.language = tree_sitter.Language(python_language())
        self.parser = tree_sitter.Parser(self.language)
        
    def chunk(self, document: Document) -> List[Chunk]:
        """Parse Python code and chunk by function/class definitions."""
        if document.metadata.get("language") != "python":
            # Fallback for non-Python: whole file or naive split
            chunk_id = f"{document.doc_id}_naive"
            return [Chunk(chunk_id=chunk_id, text=document.content, context=document.metadata.get("filename", ""))]
            
        tree = self.parser.parse(document.content.encode('utf-8'))
        root_node = tree.root_node
        
        chunks = []
        source_lines = document.content.split('\n')
        
        # Traverse top-level nodes to find functions and classes
        # This can be made recursive to find nested functions/methods
        for node in root_node.children:
            if node.type in ['function_definition', 'class_definition']:
                # Extract the name node to use as context
                name_node = node.child_by_field_name('name')
                context = name_node.text.decode('utf-8') if name_node else node.type
                
                start_row = node.start_point.row
                end_row = node.end_point.row
                
                # Extract text for this node
                text = '\n'.join(source_lines[start_row:end_row+1])
                chunk_id = f"{document.doc_id}_{generate_id(text)}"
                
                chunks.append(Chunk(
                    chunk_id=chunk_id,
                    text=text,
                    context=context,
                    metadata={"source_doc": document.doc_id, "node_type": node.type}
                ))
            elif node.type == 'expression_statement' and getattr(node.children[0], 'type', None) == 'string':
                # Module level docstrings
                start_row = node.start_point.row
                end_row = node.end_point.row
                text = '\n'.join(source_lines[start_row:end_row+1])
                chunk_id = f"{document.doc_id}_{generate_id(text)}"
                chunks.append(Chunk(
                    chunk_id=chunk_id,
                    text=text,
                    context="module_docstring",
                    metadata={"source_doc": document.doc_id}
                ))
                
        # If no significant nodes found, add the whole document
        if not chunks:
            chunks.append(Chunk(
                chunk_id=f"{document.doc_id}_full",
                text=document.content,
                context=document.metadata.get("filename", ""),
                metadata={"source_doc": document.doc_id}
            ))
            
        return chunks
