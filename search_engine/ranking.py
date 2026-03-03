"""Cross-Encoder Re-ranker."""
from typing import List
from rerankers import Reranker

from search_engine.core.models import Query, SearchResult

class CrossEncoderReRanker:
    """Re-ranks a list of SearchResults using a Cross-Encoder model."""
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        # The rerankers library abstracts huggingface cross-encoders nicely
        self.reranker = Reranker(model_name, model_type="cross-encoder")
        
    def rerank(self, query: Query, results: List[SearchResult], top_k: int = 10) -> List[SearchResult]:
        """Re-rank the documents based on their snippets vs the query."""
        if not results:
            return []
            
        # We need something textual from the document to re-rank.
        # We'll use the combined snippets found during the 1st stage retrieval.
        docs_text = []
        for res in results:
            text = " ".join(res.snippets) if res.snippets else "No content"
            # Strip simple HTML from tantivy snippets just for the cross-encoder
            text = text.replace("<b>", "").replace("</b>", "")
            docs_text.append(text)
            
        # Run cross-encoder
        # rerankers library returns a list of RankedDocument objects
        ranked_docs = self.reranker.rank(query=query.raw_query, docs=docs_text)
        
        # Merge new scores back into original SearchResult objects
        # The returned ranked_docs have a document property and score, and original index (doc_id in this context)
        # Note: ranked_docs has .doc_id integer which corresponds to the index in docs_text
        
        reranked_results = []
        for ranked_doc in ranked_docs:
            original_idx = ranked_doc.doc_id
            orig_result = results[original_idx]
            
            # Create a new result with the updated score
            reranked_results.append(SearchResult(
                doc_id=orig_result.doc_id,
                score=ranked_doc.score,
                metadata={**orig_result.metadata, "rrf_score": orig_result.score},
                snippets=orig_result.snippets
            ))
            
        return reranked_results[:top_k]
