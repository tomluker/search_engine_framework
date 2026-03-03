"""Main Search Engine Facade."""
from typing import List, Optional
import os
import pathlib

from search_engine.core.models import Document, SearchResult
from search_engine.core.interfaces import DocumentParser
from search_engine.ingestion.markdown import MarkdownParser
from search_engine.ingestion.code import CodeParser
from search_engine.indices.vector import VectorIndex
from search_engine.indices.lexical import LexicalFacetIndex
from search_engine.graph.kg import KnowledgeGraph, EntityExtractor
from search_engine.query.parser import QueryParser, QueryAnalyzer
from search_engine.retrieval import ReciprocalRankFusion, SearchEnginePipeline
from search_engine.ranking import CrossEncoderReRanker

class SearchEngine:
    """The main interface for the Google-quality local search engine."""
    
    def __init__(self, data_dir: str = "./data"):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        
        # 1. Initialize Parsers
        self.parsers: List[DocumentParser] = [
            MarkdownParser(),
            CodeParser()
        ]
        
        # 2. Initialize Indices
        self.vector_index = VectorIndex(uri=os.path.join(data_dir, "lancedb"))
        self.lexical_index = LexicalFacetIndex(index_path=os.path.join(data_dir, "tantivy"))
        
        # 3. Initialize Knowledge Graph & Entity Extraction
        self.kg = KnowledgeGraph(db_path=os.path.join(data_dir, "kuzu"))
        self.extractor = EntityExtractor()
        
        # 4. Initialize Query Understanding
        self.query_parser = QueryParser()
        self.query_analyzer = QueryAnalyzer(kg=self.kg)
        
        # 5. Initialize Retrieval & Ranking Pipeline
        self.fusion_retriever = ReciprocalRankFusion(
            indices=[self.vector_index, self.lexical_index], 
            k=60
        )
        self.pipeline = SearchEnginePipeline(
            parser=self.query_parser,
            analyzer=self.query_analyzer,
            searcher=self.fusion_retriever
        )
        
        # Lazy load re-ranker to save memory if not explicitly needed immediately
        self.reranker: Optional[CrossEncoderReRanker] = None
        
    def _get_parser_for_file(self, filepath: str) -> Optional[DocumentParser]:
        """Find the appropriate parser based on file extension."""
        ext = pathlib.Path(filepath).suffix.lower()
        if ext in [".md", ".markdown"]:
            return next(p for p in self.parsers if isinstance(p, MarkdownParser))
        elif ext in [".py", ".ts", ".js", ".jsgo", ".java", ".cpp", ".c", ".rs"]:
            return next(p for p in self.parsers if isinstance(p, CodeParser))
        return None

    def ingest_file(self, filepath: str) -> Optional[Document]:
        """Ingest a single file into the search engine."""
        parser = self._get_parser_for_file(filepath)
        if not parser:
            print(f"Skipping {filepath}: No suitable parser found.")
            return None
            
        try:
            # 1. Parse & Chunk
            doc = parser.parse(filepath)
            
            # 2. Extract Entities
            extraction = self.extractor.extract(doc)
            
            # 3. Add to Indices
            self.vector_index.add_document(doc)
            self.lexical_index.add_document(doc)
            
            # 4. Add to Knowledge Graph
            self.kg.add_document(doc, extraction)
            
            return doc
        except Exception as e:
            print(f"Error ingesting {filepath}: {e}")
            return None

    def ingest_directory(self, dir_path: str) -> int:
        """Recursively ingest all supported files in a directory."""
        path = pathlib.Path(dir_path)
        count = 0
        for current_path, _, files in os.walk(path):
            for file in files:
                filepath = os.path.join(current_path, file)
                # Skip hidden dirs (like .git or .venv)
                if any(p.startswith(".") for p in pathlib.Path(filepath).parts):
                    continue
                if self.ingest_file(filepath):
                    count += 1
                    
        # Build/commit indices after batch ingestion
        self.vector_index.build()
        self.lexical_index.build()
        
        return count

    def search(self, query: str, top_k: int = 10, use_reranker: bool = True) -> List[SearchResult]:
        """End-to-end search request."""
        # 1. First-stage retrieval (Hybrid RRF)
        # We fetch exactly what we need, or slightly more if we plan to re-rank
        fetch_k = top_k * 2 if use_reranker else top_k
        results = self.pipeline.search(query, top_k=fetch_k)
        
        # 2. Second-stage ranking (Cross-Encoder)
        if use_reranker and results:
            if not self.reranker:
                self.reranker = CrossEncoderReRanker()
            results = self.reranker.rerank(self.query_parser.parse(query), results, top_k=top_k)
            
        return results
