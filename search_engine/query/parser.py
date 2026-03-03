"""Query parser and analyzer."""
import re
from typing import Dict, List, Optional
import spacy

from search_engine.core.models import Query
from search_engine.graph.kg import KnowledgeGraph

class QueryParser:
    """Parses raw text queries to extract structured filters and core terms."""
    
    def __init__(self):
        # Matches patterns like type:pdf or author:"john doe"
        self.filter_pattern = re.compile(r'(\w+):(?:([^"\s]+)|"([^"]+)")')
        
    def parse(self, raw_query: str) -> Query:
        """Parse raw query into a Query object with extracted filters."""
        filters = {}
        search_terms = []
        
        # Extract filters
        for match in self.filter_pattern.finditer(raw_query):
            key = match.group(1)
            # Group 2 is unquoted value, Group 3 is quoted value
            val = match.group(2) if match.group(2) else match.group(3)
            # Map canonical keys (e.g., 'type' -> 'file_type')
            if key == "type":
                key = "file_type"
            filters[key] = val.lower()
            
        # Remove the filter strings to get core search terms
        clean_query = self.filter_pattern.sub('', raw_query).strip()
        
        # Create core terms
        if clean_query:
            search_terms = clean_query.split()
            
        return Query(
            raw_query=raw_query,
            search_terms=search_terms,
            filters=filters
        )

class QueryAnalyzer:
    """Analyzes a Query object to extract entities, expand them using KG, and infer intent."""
    
    def __init__(self, kg: KnowledgeGraph, model_name: str = "en_core_web_sm"):
        self.kg = kg
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            try:
                import spacy.cli as spacy_cli
                spacy_cli.download(model_name)
                self.nlp = spacy.load(model_name)
            except Exception:
                from spacy.lang.en import English
                self.nlp = English()
                self.nlp.add_pipe("entity_ruler")
                
        self.target_labels = {"PERSON", "ORG", "GPE", "PRODUCT", "LOC"}
        
    def analyze(self, query: Query) -> Query:
        """Enrich a Query by doing NER and Knowledge Graph expansion."""
        # Use only non-filter terms for NLP analysis
        clean_text = " ".join(query.search_terms) if query.search_terms else query.raw_query
        doc = self.nlp(clean_text)
        
        entities = []
        for ent in doc.ents:
            if ent.label_ in self.target_labels:
                name = ent.text.strip().lower()
                entities.append(name)
                
        # Update Query with parsed entities
        query.entity_ids = entities
        
        # Expand query: If an entity is found, we might want to boost docs containing related entities
        expanded_terms = []
        for e in entities:
             related = self.kg.get_related_entities(e, limit=3)
             expanded_terms.extend(related)
             
        # Add expanded terms to metadata for down-stream ranking tasks (e.g., hybrid fusion)
        if expanded_terms:
            query.metadata["expanded_terms"] = list(set(expanded_terms))
            
        # Simple intent guesser based on heuristics
        intent = "general"
        if any(w in clean_text.lower() for w in ["how to", "why", "explain", "what is"]):
            intent = "conceptual"
        elif any(w in clean_text.lower() for w in ["where is", "who", "when"]):
            intent = "factoid"
            
        query.metadata["intent"] = intent
            
        return query
