import logging
import sys

# Reduce logging clutter for demo
logging.getLogger("tantivy").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)

from search_engine.engine import SearchEngine

def main():
    print("================================================")
    print("🚀 Initializing Google-Quality Search Engine...")
    print("================================================")
    
    # Instantiate the search engine
    # (Setting up indices, parser, entity extractor, & rankers)
    engine = SearchEngine(data_dir="./data")
    
    print("\n[+] Ingesting documents from './data/sample_docs/'...")
    count = engine.ingest_directory("./data/sample_docs")
    print(f"[+] Successfully ingested {count} documents into the indices and Knowledge Graph.")
    
    queries = [
        # Query 1: Factoid NLP + Lexical matching
        "Who developed SQL at IBM?",
        
        # Query 2: Concept with inline facet filter (Search only python files)
        "deep learning model configurations type:py",
        
        # Query 3: Entity + Concept
        "Google TensorFlow deep learning"
    ]
    
    print("\n================================================")
    print("🔍 Running Sample Queries")
    print("================================================")
    
    for q in queries:
        print(f"\n> QUERY: '{q}'")
        
        # search with cross-encoder reranking enabled
        results = engine.search(q, top_k=2, use_reranker=True)
        
        if not results:
            print("  No results found.")
            continue
            
        for i, res in enumerate(results):
            # Format simple snippet output
            snips = " ".join(res.snippets).replace("\n", " ").strip()
            # Truncate for display if long
            if len(snips) > 150: snips = snips[:147] + "..."
                
            print(f"  [{i+1}] Doc ID: {res.doc_id[:12]}... | Score: {res.score:.3f}")
            print(f"      File: {res.metadata.get('filename')} (Type: {res.metadata.get('file_type')})")
            print(f"      Snippet: {snips}")
            if "expanded_terms" in res.metadata:
                print(f"      [!] KG Accelerated: Expanded query with {res.metadata['expanded_terms']}")
                

if __name__ == "__main__":
    main()
