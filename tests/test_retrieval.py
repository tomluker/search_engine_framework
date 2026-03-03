"""Tests for Retrieval and Ranking pipelines."""
import pytest
from search_engine.core.models import Query, SearchResult
from search_engine.retrieval import ReciprocalRankFusion, SearchEnginePipeline
from search_engine.ranking import CrossEncoderReRanker

def test_rrf_fusion():
    class DummyIndex:
        def __init__(self, prefix="i1"):
             self.prefix = prefix
        def search(self, query, top_k):
             if self.prefix == "i1":
                  return [
                      SearchResult(doc_id="d1", score=10.0, snippets=["doc1 match"]),
                      SearchResult(doc_id="d2", score=5.0, snippets=["doc2 match"])
                  ]
             else:
                 return [
                      SearchResult(doc_id="d3", score=0.9, snippets=["doc3 match"]),
                      SearchResult(doc_id="d1", score=0.5, snippets=["doc1 another match"])
                  ]

    index1 = DummyIndex("i1")
    index2 = DummyIndex("i2")
    
    rrf = ReciprocalRankFusion(indices=[index1, index2], k=60)
    
    q = Query(raw_query="test")
    results = rrf.search(q, top_k=5)
    
    # RRF favors documents that appear high in multiple indices
    # d1 is rank 0 in i1, and rank 1 in i2.
    # d3 is rank 0 in i2.
    # d2 is rank 1 in i1.
    
    assert len(results) == 3
    # d1 should be top since it's rank 0 + rank 1
    assert results[0].doc_id == "d1"
    # Merged snippets should exist
    assert len(results[0].snippets) == 2

def test_cross_encoder_reranker():
    # We use a dummy reranker logic for fast unit testing to avoid model download
    # but still test the class scaffolding
    class MockReranker:
         class RankedDoc:
             def __init__(self, doc_id, score):
                 self.doc_id = doc_id
                 self.score = score
                 
         def rank(self, query, docs):
             # Just reverse the order and assign scores
             results = []
             for i, d in enumerate(docs):
                 # docs[0] gets lower score than docs[1]
                 results.append(self.RankedDoc(doc_id=i, score=float(i)))
             # Return sorted
             results.sort(key=lambda x: x.score, reverse=True)
             return results
             
    reranker = CrossEncoderReRanker()
    reranker.reranker = MockReranker() # inject mock
    
    q = Query(raw_query="testing")
    initial_results = [
        SearchResult(doc_id="d1", score=1.0, snippets=["1"]),
        SearchResult(doc_id="d2", score=0.5, snippets=["2"])
    ]
    
    final_results = reranker.rerank(q, initial_results)
    
    assert len(final_results) == 2
    # The mock model reversed the order (d2 should score 1.0, d1 0.0)
    assert final_results[0].doc_id == "d2"
    assert final_results[0].score == 1.0
    assert final_results[1].doc_id == "d1"
    assert final_results[1].score == 0.0
    # verify original score kept in meta
    assert final_results[0].metadata["rrf_score"] == 0.5

def test_search_pipeline():
    class DummyParser:
        def parse(self, q): return Query(raw_query=q)
    class DummyAnalyzer:
        def analyze(self, q): 
            q.metadata["intent"] = "test"
            return q
    class DummySearcher:
        def search(self, q, top_k):
            return [SearchResult(doc_id="pipe_doc", score=1.0, snippets=[q.raw_query])]
            
    pipeline = SearchEnginePipeline(
         parser=DummyParser(), 
         analyzer=DummyAnalyzer(), 
         searcher=DummySearcher()
    )
    
    res = pipeline.search("test string", top_k=1)
    
    assert len(res) == 1
    assert res[0].doc_id == "pipe_doc"
    assert res[0].snippets[0] == "test string"
