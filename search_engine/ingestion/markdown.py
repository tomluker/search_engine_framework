"""Markdown structure-aware parser."""
import re
import hashlib
from typing import Any, Dict, List
from datetime import datetime
from pydantic import BaseModel, Field
from pathlib import Path

from search_engine.core.models import Document, Chunk
from search_engine.core.interfaces import DocumentParser, Chunker

def generate_id(content: str) -> str:
    """Generate a unique ID based on content."""
    return hashlib.sha256(content.encode()).hexdigest()[:16]

class MarkdownParser(DocumentParser):
    """Parses markdown files into a Document, preserving hierarchy context."""
    
    def parse(self, filepath: str) -> Document:
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {filepath}")
            
        with open(path, 'r', encoding='utf-8') as f:
            content = f.read()
            
        metadata: Dict[str, Any] = {
            "filename": path.name,
            "path": str(path.absolute()),
            "file_type": "md",
            "modified": datetime.fromtimestamp(path.stat().st_mtime).isoformat()
        }
        
        doc_id = generate_id(content)
        doc = Document(doc_id=doc_id, content=content, metadata=metadata)
        return doc

class StructureAwareChunker(Chunker):
    """Splits markdown text into chunks respecting header boundaries."""
    
    def chunk(self, document: Document) -> List[Chunk]:
        """
        Custom structure-aware chunking for Markdown.
        Splits by headers, keeping the header path as context.
        """
        lines = document.content.split('\n')
        chunks = []
        
        current_headers: List[str] = []
        current_text = []
        
        def commit_chunk():
            nonlocal current_text
            text = '\n'.join(current_text).strip()
            if text:
                context = " > ".join(current_headers) if current_headers else ""
                chunk_id = f"{document.doc_id}_{generate_id(text + context)}"
                chunks.append(Chunk(
                    chunk_id=chunk_id,
                    text=text,
                    context=context,
                    metadata={"source_doc": document.doc_id}
                ))
            current_text = []

        # Simple regex for markdown headers: ^#{1,6} Title
        header_re = re.compile(r'^(#{1,6})\s+(.*)')
        
        in_code_block = False
        
        for line in lines:
            if line.startswith('```'):
                in_code_block = not in_code_block
                current_text.append(line)
                continue
                
            if not in_code_block:
                match = header_re.match(line)
                if match:
                    commit_chunk() # Flush pending text
                    
                    level = len(match.group(1))
                    header_text = match.group(2).strip()
                    
                    # Update header hierarchy
                    # If current_headers has len >= level, we pop back to (level-1)
                    if len(current_headers) >= level:
                        current_headers = current_headers[:level-1]
                    # Note: this simple logic assumes headers are well-formed (h1 -> h2 -> h3)
                    # If we jump from h1 to h3, it will just append.
                    while len(current_headers) < level - 1:
                        current_headers.append(f"Missing H{len(current_headers)+1}")
                        
                    current_headers.append(header_text)
                    current_text.append(line)
                    continue
            
            current_text.append(line)
            
        commit_chunk() # Flush last segment
        return chunks
