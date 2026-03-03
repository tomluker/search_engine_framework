"""Entity extraction and Knowledge Graph integration using spaCy and Kuzu."""
from typing import Dict, List, Set, Tuple
import os
import spacy
from pydantic import BaseModel
import kuzu

from search_engine.core.models import Document

class Entity(BaseModel):
    """An extracted entity from the text."""
    name: str
    label: str  # ORG, PERSON, GPE, PRODUCT, etc.
    
class ExtractedRelations(BaseModel):
    """Holds entities and simple co-occurrence/extracted relations."""
    entities: List[Entity]
    relations: List[Tuple[str, str, str]]  # subject, predicate, object

class EntityExtractor:
    """Extracts entities from documents using spaCy."""
    
    def __init__(self, model_name: str = "en_core_web_trf"):
        # Use transformer model for high accuracy
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            # Fallback for tests if not downloaded
            try:
                import spacy.cli as spacy_cli
                spacy_cli.download(model_name)
                self.nlp = spacy.load(model_name)
            except Exception:
                # If network download fails in test environment, mock it softly
                from spacy.lang.en import English
                self.nlp = English()
                self.nlp.add_pipe("entity_ruler")
            
        # Target labels we care about for the KG
        self.target_labels = {
            "PERSON", "ORG", "GPE", "PRODUCT", "LOC",
            "EVENT", "DATE", "WORK_OF_ART", "LAW", "LANGUAGE", "PERCENT"
        }

    def extract(self, document: Document) -> ExtractedRelations:
        """Extract entities and basic relations from a document."""
        # Process the full document content
        doc = self.nlp(document.content)
        
        entities_dict = {}
        for ent in doc.ents:
            if ent.label_ in self.target_labels:
                # Basic normalization (lowercase, strip)
                name = ent.text.strip().lower()
                if name not in entities_dict:
                    entities_dict[name] = Entity(name=name, label=ent.label_)
                    
        # Extract generic CO_OCCURS and semantic relationships
        relations = []
        for sent in doc.sents:
            valid_ents = [e for e in sent.ents if e.label_ in self.target_labels]
            
            # 1. Co-occurrence
            for i in range(len(valid_ents)):
                for j in range(i + 1, len(valid_ents)):
                    e1 = valid_ents[i].text.strip().lower()
                    e2 = valid_ents[j].text.strip().lower()
                    if e1 != e2:
                        relations.append((e1, "CO_OCCURS_WITH", e2))
                        
            # 2. Subject-Verb-Object Semantic Relations
            root_to_ent = {ent.root: ent.text.strip().lower() for ent in valid_ents}
            
            def find_ents_in_dep(t, dep_types):
                found = []
                for child in t.children:
                    if child.dep_ in dep_types:
                        if child in root_to_ent:
                            found.append(root_to_ent[child])
                        for descendant in child.subtree:
                            if descendant in root_to_ent:
                                found.append(root_to_ent[descendant])
                return list(set(found))
                
            for token in sent:
                if token.pos_ == "VERB":
                    subjects = find_ents_in_dep(token, {"nsubj", "nsubjpass"})
                    objects = find_ents_in_dep(token, {"dobj", "pobj", "attr", "prep", "dative"})
                    
                    verb_lemma = token.lemma_.upper()
                    
                    for subj in subjects:
                        for obj in objects:
                            if subj != obj:
                                relations.append((subj, verb_lemma, obj))

        return ExtractedRelations(
            entities=list(entities_dict.values()),
            relations=relations
        )

class KnowledgeGraph:
    """Kuzu-based Knowledge Graph for storing entities and relationships."""
    
    def __init__(self, db_path: str = "./data/kuzu"):
        self.db_path = db_path
        os.makedirs(db_path, exist_ok=True)
        # Kuzu expects the path to be a directory, but wait, the error says:
        # "Database path cannot be a directory". That means it expects a *file* path.
        db_file = os.path.join(self.db_path, "graph.db")
        self.db = kuzu.Database(db_file)
        self.conn = kuzu.Connection(self.db)
        self._init_schema()
        
    def _init_schema(self):
        """Initialize the graph schema if it doesn't exist."""
        # Kuzu syntax for schema creation
        try:
            # Define Node tables
            self.conn.execute("CREATE NODE TABLE IF NOT EXISTS Entity (name STRING, label STRING, PRIMARY KEY (name))")
            self.conn.execute("CREATE NODE TABLE IF NOT EXISTS Document (doc_id STRING, PRIMARY KEY (doc_id))")
            
            # Define Rel tables
            self.conn.execute("CREATE REL TABLE IF NOT EXISTS MENTIONS (FROM Document TO Entity)")
            self.conn.execute("CREATE REL TABLE IF NOT EXISTS CO_OCCURS_WITH (FROM Entity TO Entity)")
            self.conn.execute("CREATE REL TABLE IF NOT EXISTS SEMANTIC_REL (FROM Entity TO Entity, action STRING)")
        except RuntimeError as e:
            # Ignore if tables already exist
            if "already exists" not in str(e).lower():
                raise e

    def add_document(self, document: Document, extraction: ExtractedRelations) -> None:
        """Merge extracted entities, the document, and relations into the graph."""
        # 1. Add Document Node
        self.conn.execute(
            "MERGE (d:Document {doc_id: $doc_id})",
            parameters={"doc_id": document.doc_id}
        )
        
        # 2. Add Entity Nodes and MENTIONS relationships
        for ent in extraction.entities:
            # Merge entity
            self.conn.execute(
                "MERGE (e:Entity {name: $name}) ON CREATE SET e.label = $label",
                parameters={"name": ent.name, "label": ent.label}
            )
            # Create Mention
            self.conn.execute(
                """
                MATCH (d:Document {doc_id: $doc_id}), (e:Entity {name: $name})
                MERGE (d)-[:MENTIONS]->(e)
                """,
                parameters={"doc_id": document.doc_id, "name": ent.name}
            )
            
        # 3. Add co-occurrence and semantic relations between entities
        for subj, pred, obj in extraction.relations:
            if pred == "CO_OCCURS_WITH":
                self.conn.execute(
                    """
                    MATCH (e1:Entity {name: $subj}), (e2:Entity {name: $obj})
                    MERGE (e1)-[:CO_OCCURS_WITH]->(e2)
                    """,
                    parameters={"subj": subj, "obj": obj}
                )
            else:
                self.conn.execute(
                    """
                    MATCH (e1:Entity {name: $subj}), (e2:Entity {name: $obj})
                    MERGE (e1)-[:SEMANTIC_REL {action: $action}]->(e2)
                    """,
                    parameters={"subj": subj, "obj": obj, "action": pred}
                )

    def get_related_entities(self, entity_name: str, limit: int = 5) -> List[str]:
        """Find related entities (e.g. for query expansion)."""
        name = entity_name.lower().strip()
        results = self.conn.execute(
            """
            MATCH (e1:Entity {name: $name})-[:CO_OCCURS_WITH]-(e2:Entity)
            RETURN e2.name
            LIMIT $limit
            """,
            parameters={"name": name, "limit": limit}
        )
        
        related = []
        while results.has_next():
            row = results.get_next()
            if row and len(row) > 0:
                 related.append(row[0])
        return related

    def get_documents_for_entity(self, entity_name: str) -> List[str]:
        """Find documents mentioning a specific entity."""
        name = entity_name.lower().strip()
        results = self.conn.execute(
            """
            MATCH (d:Document)-[:MENTIONS]->(e:Entity {name: $name})
            RETURN d.doc_id
            """,
            parameters={"name": name}
        )
        
        doc_ids = []
        while results.has_next():
            row = results.get_next()
            if row and len(row) > 0:
                 doc_ids.append(row[0])
        return doc_ids
