"""Retrieval and ranking implementations."""
from typing import Dict, List
from collections import defaultdict

from search_engine.core.models import Query, SearchResult
from search_engine.core.interfaces import Index, Searcher

class ReciprocalRankFusion(Searcher):
    """Fuses results from multiple indices using RRF."""
    
    def __init__(self, indices: List[Index], k: int = 60):
        self.indices = indices
        self.k = k
        
    def search(self, query: Query, top_k: int = 10) -> List[SearchResult]:
        """Perform search across all indices and fuse results."""
        all_results: List[List[SearchResult]] = []
        
        # 1. Retrieve from each index
        for index in self.indices:
            # We fetch more candidates than top_k for better fusion recall
            res = index.search(query, top_k=top_k * 2)
            all_results.append(res)
            
        # 2. Apply RRF scoring
        rrf_scores: Dict[str, float] = defaultdict(float)
        doc_metadata: Dict[str, dict] = {}
        doc_snippets: Dict[str, set] = defaultdict(set)
        
        for result_list in all_results:
            for rank, result in enumerate(result_list):
                # RRF Formula: 1 / (k + rank)
                # Note: rank is 0-indexed here
                score = 1.0 / (self.k + rank + 1)
                rrf_scores[result.doc_id] += score
                
                # Merge metadata/snippets
                if result.doc_id not in doc_metadata:
                    doc_metadata[result.doc_id] = result.metadata.copy()
                else:
                    doc_metadata[result.doc_id].update(result.metadata)
                    
                for snippet in result.snippets:
                    doc_snippets[result.doc_id].add(snippet)
                    
        # 3. Create final SearchResult objects
        fused_results = []
        for doc_id, score in rrf_scores.items():
            fused_results.append(SearchResult(
                doc_id=doc_id,
                score=score,
                metadata=doc_metadata[doc_id],
                snippets=list(doc_snippets[doc_id])
            ))
            
        # 4. Sort and return top_k
        fused_results.sort(key=lambda x: x.score, reverse=True)
        return fused_results[:top_k]

class SearchEnginePipeline(Searcher):
    """The main search engine facade orchestrating parsing, KG expansion, and fusion."""
    
    def __init__(self, parser, analyzer, searcher: Searcher):
        self.parser = parser
        self.analyzer = analyzer
        self.searcher = searcher
        
    def search(self, raw_query: str, top_k: int = 10) -> List[SearchResult]:
        """End-to-end search pipeline."""
        # 1. Parse raw string to structural Query (filters)
        query = self.parser.parse(raw_query)
        print(f"DEBUG: Parsed Query: {query}", flush=True)
        
        # 2. Analyze query (NER, KG expansion, intent)
        query = self.analyzer.analyze(query)
        print(f"DEBUG: Analyzed Query: {query}", flush=True)
        
        # 3. Execute hybrid search / fusion
        results = self.searcher.search(query, top_k=top_k)
        print(f"DEBUG: Final Results: {results}", flush=True)
        
        return results
