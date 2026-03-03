"""Lexical and Facet Index implementation using Tantivy."""
import os
import tantivy
from typing import Any, Dict, List
from search_engine.core.models import Document, Query, SearchResult
from search_engine.core.interfaces import Index

class LexicalFacetIndex(Index):
    """Combined Lexical and Facet Index using Tantivy."""
    
    def __init__(self, index_path: str = "./data/tantivy"):
        self.index_path = index_path
        os.makedirs(self.index_path, exist_ok=True)
        
        # Define Schema
        schema_builder = tantivy.SchemaBuilder()
        schema_builder.add_text_field("doc_id", stored=True)
        # Store full content for highlight snippets, text index for BM25
        schema_builder.add_text_field("body", stored=True, tokenizer_name="en_stem")
        # Facet fields (for drilling down)
        schema_builder.add_facet_field("file_type")
        schema_builder.add_facet_field("author")
        # Store textual representations of facets so we can retrieve them easily
        schema_builder.add_text_field("file_type_stored", stored=True)
        schema_builder.add_text_field("author_stored", stored=True)
        schema_builder.add_text_field("filename_stored", stored=True)
        
        self.schema = schema_builder.build()
        
        try:
            self.index = tantivy.Index(self.schema, path=self.index_path)
            self.writer = None
        except ValueError:
            # Create new index if it doesn't exist or is corrupted
             self.index = tantivy.Index(self.schema, path=self.index_path)
             self.writer = None
             
        self.writer = self.index.writer()
    
    def add_document(self, document: Document) -> None:
        """Add document to index. We index the whole document body for BM25."""
        
        # Extract facets
        file_type = document.metadata.get("file_type", "unknown")
        author = document.metadata.get("author", "unknown")
        filename = document.metadata.get("filename", "unknown")
        
        doc = tantivy.Document()
        doc.add_text("doc_id", document.doc_id)
        doc.add_text("body", document.content)
        doc.add_text("filename_stored", filename)
        
        # Tantivy facets look like /author/john
        # Need to handle potential empty strings gracefully
        if file_type:
            doc.add_facet("file_type", tantivy.Facet.from_string(f"/{file_type}"))
            doc.add_text("file_type_stored", file_type)
        if author:
             doc.add_facet("author", tantivy.Facet.from_string(f"/{author}"))
             doc.add_text("author_stored", author)
             
        self.writer.add_document(doc)
        
    def build(self) -> None:
        """Commit the changes to the index."""
        self.writer.commit()
        self.index.reload()
        
    def search(self, query: Query, top_k: int = 10) -> List[SearchResult]:
        """Search using BM25 with exact facet filtering."""
        
        self.index.reload()
        searcher = self.index.searcher()
        
        # Build query string
        # Combine search terms into a single string for parsing
        query_parts = []
        if query.search_terms:
            # Require all terms in tantivy syntax: +word1 +word2
            terms_str = " ".join([f"+{t}" for t in query.search_terms])
            query_parts.append(f"body:({terms_str})")
        elif query.raw_query:
            terms_str = " ".join([f"+{t}" for t in query.raw_query.split()])
            query_parts.append(f"body:({terms_str})")
            
        q_str = " AND ".join(query_parts)
        if not q_str:
            return []
            
        # Parse query
        t_query = self.index.parse_query(q_str, ["body"])
        
        # If we have filters, we need to construct a boolean query (intersection) manually
        # Note: tantivy-py doesn't fully expose complex BooleanQueries with facets easily in one string,
        # so for this prototype we fetch results and post-filter it (or we would use strict query syntax).
        
        # Run search
        results = searcher.search(t_query, top_k * 5) # Oversample for post-filtering
        
        final_results = []
        for score, doc_address in results.hits:
            doc = searcher.doc(doc_address)
            
            # Post-filtering for facets
            doc_id = doc["doc_id"][0]
            
            # Tantivy-py doc access can be a bit strict, convert to flat dict for safety
            doc_facets = []
            
            # Extract fields nicely from tantivy Document which acts like a dict where values are arrays
            # We must use doc.to_dict() to safely inspect fields in tantivy-py
            doc_data = doc.to_dict()
            if "file_type_stored" in doc_data:
                doc_facets.extend(doc_data["file_type_stored"])
            if "author_stored" in doc_data:
                doc_facets.extend(doc_data["author_stored"])
                
            print(f"DEBUG LEXICAL: doc_id={doc_id}, doc_facets={doc_facets}, query.filters={query.filters}", flush=True)
                
            match = True
            for filter_k, filter_v in query.filters.items():
                
                # Check if filter_k exists in doc_facets
                # doc_facets items are now regular strings because we used add_text
                has_match = False
                for df in doc_facets:
                    df_str = str(df)
                    # Support matching either exact facet path or just the text
                    if df_str == filter_v or df_str == f"/{filter_v}":
                        has_match = True
                        break
                        
                if not has_match and filter_k in ["file_type", "author"]:
                    match = False
                    break
                    
            if not match:
                continue
                
            # Create snippets
            snippet_generator = tantivy.SnippetGenerator.create(searcher, t_query, self.schema, "body")
            snippet = snippet_generator.snippet_from_doc(doc)
            snippet_text = snippet.to_html() if snippet else "No snippet available."
            
            # Create standard metadata from stored fields
            meta = {"source": "lexical"}
            if "filename_stored" in doc_data:
                meta["filename"] = doc_data["filename_stored"][0]
            if "file_type_stored" in doc_data:
                meta["file_type"] = doc_data["file_type_stored"][0]
                
            final_results.append(SearchResult(
                doc_id=doc_id,
                score=score,
                metadata=meta,
                snippets=[snippet_text]
            ))
            
            if len(final_results) >= top_k:
                break
                
        return final_results
