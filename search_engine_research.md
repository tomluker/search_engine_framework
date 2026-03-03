# Building a Google-Quality Search Engine

## A Comprehensive Research Document

> **Scope**: Text documents (HTML, TXT, PDF, MD, DOCX, Excel, Code) at scale of thousands of documents.  
> **Goal**: Build a search engine that matches Google-quality relevance, avoiding the pitfalls of naive RAG implementations.

---

## Table of Contents

1. [Executive Summary](#executive-summary)
2. [Why RAG Implementations Fail](#why-rag-implementations-fail)
3. [Architecture Overview](#architecture-overview)
4. [Document Processing & Parsing](#document-processing--parsing)
5. [Index Types & Their Roles](#index-types--their-roles)
6. [Knowledge Graph Construction](#knowledge-graph-construction)
7. [Faceted Search](#faceted-search)
8. [Query Understanding](#query-understanding)
9. [Hybrid Retrieval](#hybrid-retrieval)
10. [Chunking Strategies](#chunking-strategies)
11. [Ranking & Re-ranking](#ranking--re-ranking)
12. [Feedback Loops](#feedback-loops)
13. [Recommended Technology Stack](#recommended-technology-stack)
14. [Complete Architecture Diagram](#complete-architecture-diagram)
15. [Implementation Roadmap](#implementation-roadmap)

---

## Executive Summary

Building a search engine that rivals Google's quality requires understanding that Google doesn't rely on a single technique—it orchestrates multiple specialized systems working together. The typical RAG (Retrieval-Augmented Generation) approach fails because it oversimplifies retrieval into a single-shot semantic similarity lookup, ignoring decades of search research.

### Key Differentiators of Quality Search

| Component | Naive RAG | Google-Quality Search |
|-----------|-----------|----------------------|
| **Retrieval** | Vector-only | Hybrid (Lexical + Vector + Entity) |
| **Indexing** | Embeddings only | Multiple specialized indices |
| **Query Processing** | Pass-through | Understanding, expansion, rewriting |
| **Ranking** | Cosine similarity | Multi-stage with learned signals |
| **Document Understanding** | Arbitrary chunks | Structure-aware parsing |
| **Context** | None | Knowledge Graph + Metadata |
| **Improvement** | Static | Feedback loops |

This document provides a complete blueprint for building such a system using open-source tools.

---

## Why RAG Implementations Fail

### The "RAG Scam" — Common Pitfalls

1. **Single-Index Syndrome**  
   RAG systems typically use only vector embeddings. This fails for:
   - Exact matches (error codes, IDs, specific phrases)
   - Rare terms that embedding models haven't seen enough
   - Queries where keyword presence matters more than semantic similarity

2. **Arbitrary Chunking**  
   Splitting documents at fixed token boundaries (e.g., every 512 tokens) destroys:
   - Semantic coherence (cuts mid-thought)
   - Structural context (loses that "this paragraph is under H2: Performance")
   - Document hierarchy

3. **No Query Understanding**  
   The user's query goes directly to retrieval without:
   - Intent detection (is this a question? a lookup? a command?)
   - Entity resolution ("john" → which John in your corpus?)
   - Filter extraction ("pdfs from last month" → type:pdf + date:last_30d)
   - Query expansion ("k8s" → also search "kubernetes")

4. **Top-K = Final Results**  
   RAG returns the top-K most similar chunks as final results. Google uses:
   - Multiple retrieval passes
   - Re-ranking with more expensive models
   - Aggregation at document level, not chunk level

5. **No Signals Beyond Similarity**  
   Real search engines use:
   - Document freshness
   - Authority signals (who wrote it, how often cited)
   - User feedback (clicks, dwell time)
   - Structural importance (title matches > body matches)

---

## Architecture Overview

A Google-quality search engine has three major phases:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              OFFLINE PHASE                                  │
│                           (Indexing Pipeline)                               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   Documents                                                                 │
│       │                                                                     │
│       ▼                                                                     │
│   ┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐               │
│   │  Parse  │───▶│ Analyze │───▶│ Extract │───▶│  Index  │               │
│   │         │    │         │    │Entities │    │         │               │
│   └─────────┘    └─────────┘    └─────────┘    └─────────┘               │
│       │              │              │               │                       │
│       │              │              │               ├──▶ Inverted Index    │
│       │              │              │               ├──▶ Vector Index      │
│       │              │              │               ├──▶ Facet Index       │
│       │              │              │               └──▶ Entity Index      │
│       │              │              │                                       │
│       │              │              └──────────────────▶ Knowledge Graph   │
│       │              │                                                      │
│       │              └─────────────────────────────────▶ Metadata Store    │
│       │                                                                     │
│       └────────────────────────────────────────────────▶ Document Store    │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                              ONLINE PHASE                                   │
│                            (Query Pipeline)                                 │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   User Query                                                                │
│       │                                                                     │
│       ▼                                                                     │
│   ┌────────────┐    ┌────────────┐    ┌────────────┐    ┌────────────┐   │
│   │ Understand │───▶│  Retrieve  │───▶│   Fuse &   │───▶│    Rank    │   │
│   │            │    │  (Multi)   │    │   Filter   │    │            │   │
│   └────────────┘    └────────────┘    └────────────┘    └────────────┘   │
│       │                   │                                      │         │
│       │                   ├──▶ Lexical (BM25)                   │         │
│       │                   ├──▶ Vector (Semantic)                │         │
│       │                   └──▶ Entity (from KG)                 │         │
│       │                                                          │         │
│       └───▶ Query expansion, entity resolution                   │         │
│            filter extraction via KG lookup                       │         │
│                                                                  ▼         │
│                                                            Results         │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                            FEEDBACK PHASE                                   │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   User interactions (clicks, time on result, explicit ratings)              │
│       │                                                                     │
│       ▼                                                                     │
│   Improve: ranking models, query understanding, entity resolution           │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### The Three Pillars

1. **Indexing**: Multiple index types, not just one. Each serves different query patterns.
2. **Query Processing**: Understand before searching. Parse intent, extract filters, resolve entities.
3. **Ranking**: Multiple stages with increasing precision. Fast recall first, expensive re-ranking last.

---

## Document Processing & Parsing

### What Gets Extracted

Every document must be parsed to extract multiple layers of information:

| Layer | What | Purpose |
|-------|------|---------|
| **Raw Text** | Full content, cleaned of formatting artifacts | Lexical index (BM25) |
| **Structure** | Headings, paragraphs, lists, tables, code blocks | Chunk boundaries, weighting |
| **Metadata** | Filename, path, dates (created/modified), author, file type | Filtering, freshness signals |
| **Entities** | People, organizations, technologies, dates, numbers | Knowledge Graph, faceted search |
| **Links/References** | Internal refs, citations, imports (in code) | Authority signals |
| **Language** | Detected language and encoding | Proper tokenization |
| **Chunks** | Semantic segments respecting structure | Vector embeddings |

### Structure-Aware Parsing

The critical insight is that **document structure is information**. A heading carries more weight than body text. A code block should not be split mid-function. A table should be kept together.

**Parsing strategy by document type:**

| Document Type | Structure Elements | Parsing Approach |
|--------------|-------------------|------------------|
| **Markdown** | Headings, code blocks, lists, tables | Parse AST, respect heading hierarchy |
| **HTML** | Semantic tags (h1-h6, p, pre, table) | DOM parsing, strip boilerplate |
| **PDF** | Font sizes, positions, columns | Layout analysis to detect headings vs body |
| **DOCX** | Styles, headings, tables | Parse document.xml structure |
| **Code** | Functions, classes, methods, imports | AST parsing (tree-sitter) |
| **Excel** | Sheets, tables, headers | Each table region as unit |

### Parsing Output

For each document, parsing produces:

```
Document Parse Output:
├── metadata
│   ├── filename: "database_optimization.md"
│   ├── path: "/docs/engineering/database_optimization.md"
│   ├── created: "2024-11-15T10:30:00Z"
│   ├── modified: "2025-01-20T14:22:00Z"
│   ├── file_type: "markdown"
│   └── inferred_author: "john.smith" (if detectable)
│
├── structure_tree
│   ├── Heading[1]: "Database Optimization Guide"
│   │   ├── Paragraph: "This guide covers..."
│   │   ├── Heading[2]: "Query Analysis"
│   │   │   ├── Paragraph: "To analyze queries..."
│   │   │   └── CodeBlock[sql]: "SELECT..."
│   │   └── Heading[2]: "Index Strategies"
│   │       ├── Paragraph: "Choose indexes based on..."
│   │       └── Table: [rows...]
│   └── ...
│
├── entities_extracted
│   ├── Person: ["John Smith", "Jane Doe"]
│   ├── Technology: ["PostgreSQL", "Redis", "Kubernetes"]
│   ├── Organization: ["Acme Corp"]
│   └── Date: ["2024-11", "Q1 2025"]
│
└── chunks[]  (ready for embedding)
    ├── chunk_001: {text: "...", context: "Database Optimization > Query Analysis", type: "text"}
    ├── chunk_002: {text: "SELECT...", context: "Database Optimization > Query Analysis", type: "code"}
    └── ...
```

---

## Index Types & Their Roles

A Google-quality search engine maintains **multiple indices**, each optimized for different access patterns:

### 1. Inverted Index (Lexical / BM25)

**What it stores**: Mapping from terms to documents containing them, with term frequencies and positions.

**Structure**:
```
term → [(doc_id, term_freq, [positions]), ...]

Example:
"database"   → [(d1, 5, [12,45,89,201,445]), (d3, 3, [7,23,156]), ...]
"optimize"   → [(d1, 2, [15,203]), (d7, 4, [1,34,67,123]), ...]
"kubernetes" → [(d5, 8, [...]), ...]
```

**Used for**:
- Exact keyword matching
- Phrase queries ("database optimization")
- BM25 scoring (term frequency, document frequency, document length normalization)
- Queries with rare/specific terms

**Why it matters**: Vector embeddings are poor at exact matches. If a user searches for error code `0x8007045D`, the inverted index finds it instantly. Embeddings might not.

### 2. Vector Index (Semantic)

**What it stores**: Dense vector embeddings for document chunks.

**Structure**:
```
chunk_id → [float_1, float_2, ..., float_768]  (or 1536, etc.)

Organized in HNSW graph or IVF clusters for fast approximate nearest neighbor search.
```

**Used for**:
- Semantic similarity matching
- Handling synonyms and paraphrases
- Understanding intent beyond keywords
- Finding conceptually related content

**Why it matters**: A user searching "how to make queries faster" should find documents about "database optimization" even if those exact words aren't present.

### 3. Facet Index

**What it stores**: Mapping from facet values to documents.

**Structure**:
```
(facet_name, facet_value) → [doc_ids]

Example:
("file_type", "pdf")        → [d1, d3, d17, d42]
("author", "john_smith")    → [d1, d8, d12]
("project", "phoenix")      → [d1, d2, d3, d5]
("year", "2024")           → [d1, d2, d3, d4, d5, d6, d7]
```

**Used for**:
- Filtering results (only PDFs, only from John)
- Faceted navigation UI (show counts per facet value)
- Combining with text search (search "database" within John's docs)

**Why it matters**: Without facets, users can't narrow down results. Google has filters for time, type, site, etc. Your search needs the same.

### 4. Entity Index

**What it stores**: Mapping from Knowledge Graph entities to documents mentioning/about them.

**Structure**:
```
entity_id → [doc_ids]

Example:
person_042 (John Smith)     → [d1, d8, d12]
tech_089 (Kubernetes)       → [d5, d6, d11, d15]
proj_007 (Phoenix Project)  → [d1, d2, d3]
```

**Used for**:
- Entity-centric search ("all docs about John")
- Query expansion via entity relationships
- Boosting docs directly related to query entities

**Why it matters**: When a user searches "john's kubernetes docs", you need to know which docs John authored AND which mention Kubernetes as an entity (not just the word).

### How Indices Work Together

At query time, results from multiple indices are retrieved and fused:

```
Query: "database optimization type:pdf by john"

1. Parse query:
   - search_terms: ["database", "optimization"]
   - filters: {file_type: "pdf", author: "john"}

2. Query each index:
   - Lexical: BM25("database optimization") → {d1:0.8, d3:0.7, d7:0.6, d12:0.5}
   - Vector: cosine_sim(embed(query)) → {d3:0.9, d7:0.85, d1:0.78, d5:0.72}
   - Facet: file_type:pdf AND author:john → {d1, d3}

3. Intersect with filters:
   - {d1, d3} ∩ {d1, d3, d7, d12} = {d1, d3}
   - {d1, d3} ∩ {d3, d7, d1, d5} = {d1, d3}

4. Fuse scores:
   - d1: lexical=0.8, vector=0.78 → fused
   - d3: lexical=0.7, vector=0.9 → fused

5. Rank and return
```

---

## Knowledge Graph Construction

### What is the Knowledge Graph?

A Knowledge Graph (KG) is a structured representation of **entities** (people, projects, technologies, organizations) and their **relationships**. It goes beyond simple metadata to capture how concepts in your corpus relate to each other.

```
Example KG fragment:

[Person: John Smith] ──authored──────▶ [Document: RFC-2024.pdf]
        │                                        │
    works_at                                 mentions
        ▼                                        ▼
[Org: Acme Corp] ◀────────────────────── [Project: Phoenix]
        │                                        │
    located_in                              uses_tech
        ▼                                        ▼
[Location: NYC]                          [Tech: PostgreSQL]
```

### The Core Challenge: Schema Discovery

**You don't know the entities and relationships beforehand.** This is the key insight. You don't pre-define "the KG will have Person, Project, Technology entities with authored, uses_tech relationships." Instead:

1. **Extract raw triples** from text (Open Information Extraction)
2. **Cluster entities** to resolve duplicates
3. **Cluster relationships** to find canonical relation types
4. **Schema emerges** from data patterns

### Open Information Extraction Pipeline

**Step 1: Raw Triple Extraction**

From each document, extract (subject, relation, object) triples without enforcing a schema.

```
Input text: "John Smith at Acme Corp authored the Phoenix RFC in March 2024."

Extracted triples:
- (John Smith, at, Acme Corp)
- (John Smith, authored, Phoenix RFC)
- (Phoenix RFC, in, March 2024)
```

**Methods**:
- **Dependency parsing**: Parse sentence structure, identify verb-subject-object patterns
- **Pattern matching**: Match known syntactic patterns (X authored Y, X works at Y)
- **LLM extraction**: Prompt an LLM to extract structured triples (more accurate, slower)

**Step 2: Entity Resolution**

The same entity appears with different names across documents:
- "Steve Jobs", "Jobs", "Steven P. Jobs", "the Apple founder"

These must be resolved to a single canonical entity.

**Methods**:
- **String similarity**: Levenshtein distance, Jaro-Winkler (catches typos)
- **Embedding similarity**: Embed names, cluster by cosine similarity
- **Context clustering**: Names that co-occur with same context words cluster together
- **External KB linking**: Match to Wikidata/Wikipedia entities (high precision when available)

**Step 3: Relation Canonicalization**

The same relationship is expressed differently:
- "founded", "started", "created", "established", "set up" → canonical: FOUNDED
- "works at", "employed by", "is at", "joined" → canonical: WORKS_AT

**Methods**:
- **Verb embedding clustering**: Embed relation phrases, cluster similar ones
- **Manual curation**: For top-frequency relations, manually define canonical mappings
- **Template mapping**: Map syntactic patterns to canonical relations

**Step 4: Confidence Scoring**

A fact seen in one document might be noise. Seen in 100 documents? Probably true.

- Count how many times each (subject, relation, object) triple is seen
- Weight by source authority (official docs > random notes)
- Only include triples above confidence threshold

### KG Storage Options

| Option | Type | Best For |
|--------|------|----------|
| **Neo4j** | Graph database | Complex graph queries, visualization |
| **NetworkX** | In-memory graph | Prototyping, small graphs |
| **Kuzu** | Embedded graph DB | Production use without server |
| **SQLite + join tables** | Relational | Simple triple storage, easy queries |

### What the KG Enables

1. **Query expansion**: User searches "John" → expand to docs where John is author OR mentioned as entity
2. **Disambiguation**: "Phoenix" could be project or city → KG context resolves
3. **Relationship navigation**: "Show docs about projects John worked on"
4. **Direct answers**: "Who authored the Phoenix RFC?" → answer from KG, no document search needed
5. **Ranking signals**: Docs directly linked to query entities rank higher

---

## Faceted Search

### Defining the Facet Schema

Facets are the filterable dimensions of your search. You decide which document attributes become clickable filters.

**Two facet types**:

| Type | Examples | Characteristics |
|------|----------|-----------------|
| **Discrete** | file_type, author, project, language | Finite set of values, exact match |
| **Range** | date, file_size, word_count | Continuous, requires bucketing |

**Schema design considerations**:

```
Facet Schema:

file_type:
  source: file extension + MIME detection
  values: [pdf, docx, md, html, xlsx, code, txt]
  
author:
  source: metadata extraction + NER
  cardinality: medium (~100s)
  note: may need entity resolution
  
project:
  source: folder path or extracted entity
  cardinality: low (~10s)
  
date:
  source: file modified date OR extracted dates
  type: range
  bucketing: by_month or by_year
  
technology:
  source: NER extraction
  cardinality: medium-high
  note: show top-N only in UI
  
entity_type:
  source: KG entity types
  values: [person, organization, technology, project]
```

### Indexing Facet Values

At index time, record which documents have which facet values:

```
Facet Inverted Index:

("file_type", "pdf")        → {d1, d3, d17, d42}
("file_type", "md")         → {d2, d8, d15}
("author", "john_smith")    → {d1, d8, d12}
("author", "jane_doe")      → {d2, d17}
("project", "phoenix")      → {d1, d2, d3, d5}
("date", "2024-01")         → {d1, d2}
("date", "2024-02")         → {d3, d5, d6}
```

### Query-Time Aggregation

When a user searches, the system must:
1. Find matching documents
2. Apply active filters (intersect with facet index)
3. Count remaining documents per facet value (for UI display)

```
User searches: "database"
Matching docs: {d1, d3, d5, d7, d12}

Facet counts (for these 5 docs):
  file_type:
    pdf: 3
    md: 1
    code: 1
  author:
    john_smith: 2
    jane_doe: 1
    bob: 2
  project:
    phoenix: 3
    atlas: 2
```

User clicks "author: john_smith" filter:
```
Filtered docs: {d1, d3, d5, d7, d12} ∩ {d1, d8, d12} = {d1, d12}

Updated facet counts (for these 2 docs):
  file_type:
    pdf: 2
  project:
    phoenix: 2
```

### Performance Considerations

For thousands of documents, simple set operations suffice. At larger scale:

- **Bitmap indices**: Store document sets as compressed bitmaps (Roaring Bitmaps). Intersection = bitwise AND.
- **Pre-aggregation**: Cache facet counts for common queries
- **Top-N limiting**: Don't count all facet values, just most frequent

---

## Query Understanding

### The Problem

Users type natural language queries that contain implicit structure:

```
"pdfs by john from last month about database optimization"

This contains:
- Filter: file_type=pdf
- Filter: author=john*
- Filter: date=last_30_days
- Search terms: "database optimization"
```

Without query understanding, this query would search for documents containing all those words literally.

### Query Understanding Pipeline

```
Raw Query
    │
    ▼
┌──────────────────────────────┐
│ 1. TOKENIZE & NORMALIZE      │
│    Lowercase, handle special │
│    characters, split tokens  │
└──────────────────────────────┘
    │
    ▼
┌──────────────────────────────┐
│ 2. DETECT FILTER EXPRESSIONS │
│    Pattern matching for:     │
│    - File types (pdf, docx)  │
│    - Date expressions        │
│    - Author patterns         │
│    - Explicit syntax (type:) │
└──────────────────────────────┘
    │
    ▼
┌──────────────────────────────┐
│ 3. ENTITY RESOLUTION         │
│    Match tokens to known     │
│    entities in Knowledge     │
│    Graph                     │
└──────────────────────────────┘
    │
    ▼
┌──────────────────────────────┐
│ 4. QUERY EXPANSION           │
│    Add synonyms, aliases,    │
│    related concepts from KG  │
└──────────────────────────────┘
    │
    ▼
Structured Query Object
```

### Filter Detection Methods

**Method 1: Rule/Pattern-Based (Fast, Predictable)**

Define regex patterns for common filter expressions:

| Pattern | Filter |
|---------|--------|
| `\b(pdfs?|pdf files?)\b` | file_type: pdf |
| `\bby\s+(\w+)\b` | author: captured_name |
| `\b(last week|last month|yesterday)\b` | date: computed_range |
| `\b(in|from)\s+(\w+)\s+project\b` | project: captured_name |

**Method 2: Entity Matching**

Check if tokens match known facet values from your index:

```
Known authors: {john_smith, jane_doe, bob_wilson}
Known projects: {phoenix, atlas, hermes}

Token "john" → matches john_smith → filter: author=john_smith
Token "phoenix" → matches phoenix → filter: project=phoenix
```

**Method 3: LLM-Based (Most Flexible)**

For complex or ambiguous queries, use an LLM to extract structure:

```
Prompt:
Extract structured filters from this search query.

Available filters:
- file_type: [pdf, docx, md, xlsx, code]
- author: string (person name)
- project: string
- date: {gte: ISO_DATE, lte: ISO_DATE}

Query: "pdfs by john from last month about databases"
Today: 2026-02-08

Return JSON: {search_query: "...", filters: {...}}
```

**Recommended: Hybrid Approach**

1. Rule-based extraction first (fast, handles 80% of cases)
2. Entity matching against known values
3. LLM fallback for ambiguous cases only (slower but flexible)

### Explicit Syntax Support

Allow power users to type structured queries directly:

```
type:pdf author:john date:>2024-01 database optimization

Parsed as:
  filters: {file_type: "pdf", author: "john", date: {gte: "2024-01-01"}}
  search_query: "database optimization"
```

### Query Expansion via Knowledge Graph

Once entities are identified, the KG can expand the query:

```
User: "john's kubernetes docs"

1. Resolve "john" → person_042 (John Smith)
2. KG lookup for person_042:
   - aliases: ["John", "J. Smith", "John S."]
   - authored: [d1, d8, d12]
   - works_on: [phoenix, atlas]

3. Expand query:
   - Add author filter: author:john_smith
   - Boost documents: d1, d8, d12
   - Optionally expand: also search related projects?
```

---

## Hybrid Retrieval

### Why Hybrid?

No single retrieval method is optimal for all queries:

| Query Type | Best Method |
|------------|-------------|
| Exact phrase: `"error code 0x8007"` | Lexical (BM25) |
| Conceptual: "how to make code faster" | Vector (semantic) |
| Entity-focused: "john's docs" | Entity index + KG |
| Mixed: "john's kubernetes optimization guide" | All three combined |

### Retrieval Architecture

```
                        Query
                          │
         ┌────────────────┼────────────────┐
         ▼                ▼                ▼
   ┌──────────┐    ┌──────────┐    ┌──────────┐
   │ LEXICAL  │    │  VECTOR  │    │  ENTITY  │
   │  (BM25)  │    │ (Cosine) │    │   (KG)   │
   └────┬─────┘    └────┬─────┘    └────┬─────┘
        │               │               │
        ▼               ▼               ▼
   [d1:0.8]       [d3:0.91]     [d1,d8,d12]
   [d3:0.7]       [d7:0.87]
   [d5:0.6]       [d1:0.82]
   [d7:0.5]       [d5:0.79]
        │               │               │
        └───────────────┼───────────────┘
                        ▼
                   ┌─────────┐
                   │  FUSION │
                   └────┬────┘
                        ▼
                 Unified Results
```

### Fusion Methods

**Method 1: Reciprocal Rank Fusion (RRF)**

Simple, effective, no tuning required. Score = sum of 1/(k + rank) across result lists.

```
d3: rank 1 in BM25, rank 1 in Vector → 1/61 + 1/61 = 0.033
d1: rank 1 in BM25, rank 3 in Vector → 1/61 + 1/63 = 0.032
d7: rank 4 in BM25, rank 2 in Vector → 1/64 + 1/62 = 0.031
```

**Method 2: Weighted Score Fusion**

Normalize scores to [0,1], then combine with weights:

```
final_score = α × bm25_score + (1-α) × vector_score

where α is tuned (typically 0.3-0.5)
```

**Method 3: Learned Fusion**

Train a model (e.g., XGBoost) on features from each retrieval method:
- BM25 score and rank
- Vector cosine similarity and rank
- Entity match count
- KG authority score

Target variable: click-through or relevance labels.

### Dynamic Weighting

Adjust fusion weights based on query characteristics:

| Query Signal | Adjustment |
|--------------|------------|
| Contains exact phrase (`"..."`) | Boost lexical weight |
| Contains code/error patterns | Boost lexical weight |
| Is a question (how, what, why) | Boost vector weight |
| Long query (5+ words) | Boost vector weight |
| Named entities detected | Boost entity weight |

---

## Chunking Strategies

### Why Chunking Matters

Embedding models have limited context (512-8192 tokens typically). A 500-page PDF as one vector = useless averaging. Arbitrary fixed-size splits = broken context.

### Strategy Comparison

| Strategy | Quality | When to Use |
|----------|---------|-------------|
| Fixed-size (every 512 tokens) | ❌ Poor | Never (breaks mid-thought) |
| Sentence-based | ⚠️ Medium | Short, unstructured docs |
| Paragraph-based | ✅ Good | Well-formatted text |
| Structure-aware | ✅✅ Best | Structured docs (code, MD, HTML) |
| Semantic | ✅✅ Best | Long-form unstructured content |

### Structure-Aware Chunking

Parse document structure first, then chunk at natural boundaries:

**Chunking rules by element type**:

| Element | Rule |
|---------|------|
| Heading | Always starts a new chunk |
| Paragraph | Merge paragraphs until max_tokens reached |
| Code block | Keep together; if too large, split by function |
| Table | Keep together as single chunk |
| List | Keep together; if too large, split by items |

**Critical: Context Preservation**

When a chunk is separated from its parent context, the embedding loses critical information:

```
Document:
# Database Optimization          ← H1
## Query Analysis                ← H2
When analyzing slow queries...   ← Paragraph

Chunk WITHOUT context:
"When analyzing slow queries..."
→ Embedding doesn't know this is about databases

Chunk WITH context:
"Database Optimization > Query Analysis

When analyzing slow queries..."
→ Embedding captures full context
```

**Always prepend parent headings to chunk text before embedding.**

### Chunking by Document Type

**Markdown/HTML**:
- Parse to AST
- Headings define chunk boundaries
- Code blocks and tables stay together
- Include heading path as context

**Code files**:
- Parse with tree-sitter to AST
- Each function/class/method is a chunk
- Include parent context (class name if method)

**PDFs**:
- Use layout analysis to detect headings (larger font, bold)
- Tables extracted separately
- Page boundaries are not chunk boundaries

**Excel**:
- Each table region is a chunk
- Include sheet name and header row as context

### Semantic Chunking (Fallback)

For unstructured text without clear structure:

1. Split into sentences
2. Embed each sentence
3. When cosine similarity between consecutive sentences drops below threshold → chunk boundary
4. This detects topic shifts

---

## Ranking & Re-ranking

### Multi-Stage Ranking

Google doesn't use a single ranking step. It uses a funnel:

```
Stage 1: Recall (Fast, Low Precision)
   Retrieve 1000s of candidates from indices
   BM25, approximate nearest neighbor
   Milliseconds

Stage 2: Initial Ranking (Medium Speed)
   Score top ~100 candidates
   Lightweight model or hybrid fusion
   Tens of milliseconds

Stage 3: Re-ranking (Slow, High Precision)
   Score top ~20-30 candidates
   Cross-encoder or LLM
   Hundreds of milliseconds
```

### Cross-Encoder Re-ranking

Unlike bi-encoders (embed query and doc separately, compute cosine), cross-encoders process (query, document) pairs together:

```
Bi-encoder (fast, less accurate):
  embed(query) → q_vec
  embed(doc) → d_vec
  score = cosine(q_vec, d_vec)

Cross-encoder (slow, more accurate):
  score = model(query + [SEP] + doc)
  
The cross-encoder sees both together, can model fine-grained interactions.
```

**When to use**: Only on final candidates (top 20-50) due to cost.

### Ranking Signals

Beyond text similarity, incorporate additional signals:

| Signal | Source | Impact |
|--------|--------|--------|
| Entity match | KG | Docs mentioning query entities rank higher |
| Freshness | Metadata | Recent docs may be preferred (configurable) |
| Authority | KG + citations | Docs by authoritative authors or frequently cited |
| Structure match | Parse | Query terms in title/heading > body |
| Document quality | Heuristics | Well-structured > poorly formatted |
| User feedback | Logs | Previously clicked docs for similar queries |

### LLM Re-ranking

For highest quality, use an LLM to judge relevance:

```
Prompt:
Given this query and document, rate relevance from 0-10.

Query: "how to optimize database queries"

Document: """
[document text]
"""

Relevance score:
```

**Trade-off**: Highest quality but slowest. Use only for top 10-20 candidates.

---

## Feedback Loops

### Why Feedback Matters

Static ranking can only go so far. Google continuously improves from:
- What users click
- How long they spend on results
- What they search next (indicates satisfaction or not)

### Feedback Signals

| Signal | What It Indicates | How to Collect |
|--------|-------------------|----------------|
| Click-through | Perceived relevance | Log clicks on results |
| Dwell time | Actual usefulness | Time from click to return |
| Query refinement | Dissatisfaction | User searches again immediately |
| Explicit rating | Ground truth | Thumbs up/down buttons |

### Using Feedback

1. **Ranking model training**: Clicks as positive labels, non-clicks as negative
2. **Query understanding improvement**: Common corrections indicate synonyms
3. **Entity resolution fixes**: User clicking "John Smith" when searching "john" confirms resolution
4. **Freshness tuning**: If recent docs get more clicks, increase freshness weight

### Cold Start

Without feedback, rely on:
- Heuristic rankings (freshness, structure quality)
- Manual relevance annotations (expensive but high quality)
- Synthetic feedback (simulate clicks based on assumed user behavior)

---

## Recommended Technology Stack

For a corpus of thousands of text documents, here is the recommended stack:

### Document Processing

| Purpose | Library | Notes |
|---------|---------|-------|
| All formats | **unstructured** or **docling** | Best all-in-one parsers |
| Code files | **tree-sitter** | Structure-aware AST parsing |
| PDF (fallback) | **pdfplumber**, **PyMuPDF** | If unstructured insufficient |

### Text Processing

| Purpose | Library | Notes |
|---------|---------|-------|
| Tokenization | **tiktoken** | Fast, OpenAI-compatible |
| Sentence splitting | **spacy** or **pysbd** | |

### Entity Extraction

| Purpose | Library | Notes |
|---------|---------|-------|
| Named entities | **spacy** (en_core_web_lg) | Good baseline |
| Complex extraction | **instructor** | LLM-based structured extraction |
| Relation extraction | **spacy** + custom or LLM | |

### Knowledge Graph

| Purpose | Library | Notes |
|---------|---------|-------|
| Storage | **kuzu** | Embedded, fast, production-ready |
| Prototyping | **networkx** | Simple, in-memory |
| Enterprise | **neo4j** | If you need distributed/visualization |

### Indexing

| Purpose | Library | Notes |
|---------|---------|-------|
| BM25 / Lexical | **tantivy** (via tantivy-py) | Rust-based, very fast |
| Vector index | **lancedb** | Embedded, simple API |
| Vector (more features) | **qdrant** | Full-featured, has hybrid |
| Facets | Built into tantivy or custom | |

### Embeddings

| Purpose | Library | Notes |
|---------|---------|-------|
| Embedding models | **sentence-transformers** | Wide model selection |
| Fast embeddings | **fastembed** | Optimized for speed |
| Model: General | BAAI/bge-base-en-v1.5 | Good quality/speed balance |
| Model: Fast | all-MiniLM-L6-v2 | Fastest, slightly lower quality |

### Chunking

| Purpose | Library | Notes |
|---------|---------|-------|
| Structure-aware | **docling** or **chonkie** | Best options |
| Semantic | **semantic-text-splitter** | Embedding-based boundaries |

### Re-ranking

| Purpose | Library | Notes |
|---------|---------|-------|
| Cross-encoder | **sentence-transformers** CrossEncoder | |
| Convenience | **rerankers** | Unified API |
| Model | BAAI/bge-reranker-base | Good quality |

### Optional: Full Frameworks

| Framework | Use Case |
|-----------|----------|
| **Haystack** | If you want pre-built pipelines, most modular |
| **txtai** | Lightweight, good for experimentation |
| **LlamaIndex** | If heavily LLM-focused |

### Quick Install

```bash
# Core parsing and processing
pip install "unstructured[all-docs]"
pip install sentence-transformers

# Indices
pip install tantivy
pip install lancedb

# Knowledge Graph
pip install kuzu

# NER
pip install spacy
python -m spacy download en_core_web_lg

# Chunking
pip install chonkie

# Re-ranking
pip install rerankers

# Code parsing
pip install tree-sitter tree-sitter-python tree-sitter-javascript
```

---

## Complete Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              COMPLETE ARCHITECTURE                              │
├─────────────────────────────────────────────────────────────────────────────────┤
│                                                                                 │
│  ╔═══════════════════════════════════════════════════════════════════════════╗ │
│  ║                         INDEXING PIPELINE                                 ║ │
│  ╠═══════════════════════════════════════════════════════════════════════════╣ │
│  ║                                                                           ║ │
│  ║   Documents (PDF, DOCX, MD, HTML, Code, Excel, TXT)                      ║ │
│  ║       │                                                                   ║ │
│  ║       ▼                                                                   ║ │
│  ║   ┌─────────────────────────────────────────────────────┐                ║ │
│  ║   │              DOCUMENT PROCESSOR                      │                ║ │
│  ║   │                                                      │                ║ │
│  ║   │   unstructured / docling                            │                ║ │
│  ║   │   ├── Parse structure (headings, paragraphs, etc)   │                ║ │
│  ║   │   ├── Extract metadata (dates, authors)             │                ║ │
│  ║   │   ├── Detect file type                              │                ║ │
│  ║   │   └── Clean text                                    │                ║ │
│  ║   │                                                      │                ║ │
│  ║   │   tree-sitter (for code files)                      │                ║ │
│  ║   │   └── Parse functions, classes, methods             │                ║ │
│  ║   └─────────────────────────────────────────────────────┘                ║ │
│  ║       │                                                                   ║ │
│  ║       ├──────────────────────┬───────────────────┐                       ║ │
│  ║       ▼                      ▼                   ▼                       ║ │
│  ║   ┌──────────┐        ┌──────────┐        ┌──────────┐                  ║ │
│  ║   │  CHUNK   │        │   NER    │        │ METADATA │                  ║ │
│  ║   │          │        │          │        │          │                  ║ │
│  ║   │ chonkie  │        │  spacy   │        │ extract  │                  ║ │
│  ║   │ /docling │        │          │        │          │                  ║ │
│  ║   └────┬─────┘        └────┬─────┘        └────┬─────┘                  ║ │
│  ║        │                   │                   │                         ║ │
│  ║        │                   ▼                   │                         ║ │
│  ║        │            ┌──────────────┐          │                         ║ │
│  ║        │            │   KNOWLEDGE  │          │                         ║ │
│  ║        │            │    GRAPH     │          │                         ║ │
│  ║        │            │              │          │                         ║ │
│  ║        │            │    kuzu      │          │                         ║ │
│  ║        │            │              │          │                         ║ │
│  ║        │            │ Entities:    │          │                         ║ │
│  ║        │            │ - Persons    │          │                         ║ │
│  ║        │            │ - Projects   │          │                         ║ │
│  ║        │            │ - Tech       │          │                         ║ │
│  ║        │            │ Relations:   │          │                         ║ │
│  ║        │            │ - authored   │          │                         ║ │
│  ║        │            │ - works_at   │          │                         ║ │
│  ║        │            │ - uses_tech  │          │                         ║ │
│  ║        │            └──────┬───────┘          │                         ║ │
│  ║        │                   │                   │                         ║ │
│  ║        ▼                   ▼                   ▼                         ║ │
│  ║   ┌─────────────────────────────────────────────────┐                   ║ │
│  ║   │                    INDICES                       │                   ║ │
│  ║   │                                                  │                   ║ │
│  ║   │  ┌───────────────┐  ┌───────────────┐           │                   ║ │
│  ║   │  │   LEXICAL     │  │    VECTOR     │           │                   ║ │
│  ║   │  │   (tantivy)   │  │   (lancedb)   │           │                   ║ │
│  ║   │  │               │  │               │           │                   ║ │
│  ║   │  │ term → docs   │  │ chunk → vec   │           │                   ║ │
│  ║   │  │ BM25 scoring  │  │ HNSW index    │           │                   ║ │
│  ║   │  └───────────────┘  └───────────────┘           │                   ║ │
│  ║   │                                                  │                   ║ │
│  ║   │  ┌───────────────┐  ┌───────────────┐           │                   ║ │
│  ║   │  │    FACET      │  │    ENTITY     │           │                   ║ │
│  ║   │  │   (tantivy)   │  │   (tantivy)   │           │                   ║ │
│  ║   │  │               │  │               │           │                   ║ │
│  ║   │  │ facet:val →   │  │ entity_id →   │           │                   ║ │
│  ║   │  │     docs      │  │     docs      │           │                   ║ │
│  ║   │  └───────────────┘  └───────────────┘           │                   ║ │
│  ║   └─────────────────────────────────────────────────┘                   ║ │
│  ║                                                                          ║ │
│  ╚══════════════════════════════════════════════════════════════════════════╝ │
│                                                                                 │
│  ╔══════════════════════════════════════════════════════════════════════════╗  │
│  ║                          QUERY PIPELINE                                  ║  │
│  ╠══════════════════════════════════════════════════════════════════════════╣  │
│  ║                                                                          ║  │
│  ║   User Query: "pdfs by john about kubernetes from last month"           ║  │
│  ║       │                                                                  ║  │
│  ║       ▼                                                                  ║  │
│  ║   ┌─────────────────────────────────────────────────────┐               ║  │
│  ║   │              QUERY UNDERSTANDING                     │               ║  │
│  ║   │                                                      │               ║  │
│  ║   │   1. Parse & Tokenize                               │               ║  │
│  ║   │   2. Filter Detection (rule-based)                  │               ║  │
│  ║   │      → file_type: pdf                               │               ║  │
│  ║   │      → date: last_30_days                           │               ║  │
│  ║   │   3. Entity Resolution (via KG)                     │               ║  │
│  ║   │      → "john" → person_042 (John Smith)             │               ║  │
│  ║   │      → "kubernetes" → tech_089                      │               ║  │
│  ║   │   4. Query Expansion (via KG)                       │               ║  │
│  ║   │      → add aliases: k8s, kube                       │               ║  │
│  ║   │      → add related: containers, orchestration       │               ║  │
│  ║   └─────────────────────────────────────────────────────┘               ║  │
│  ║       │                                                                  ║  │
│  ║       ▼                                                                  ║  │
│  ║   Structured Query:                                                      ║  │
│  ║   {                                                                      ║  │
│  ║     search_terms: ["kubernetes", "k8s", "containers"],                  ║  │
│  ║     entity_ids: [person_042, tech_089],                                 ║  │
│  ║     filters: {file_type: "pdf", date: ">2026-01-08"},                   ║  │
│  ║     boost_docs: [d1, d8, d12]  // John's authored docs                  ║  │
│  ║   }                                                                      ║  │
│  ║       │                                                                  ║  │
│  ║       ├──────────────────┬──────────────────┐                           ║  │
│  ║       ▼                  ▼                  ▼                           ║  │
│  ║   ┌─────────┐      ┌─────────┐      ┌─────────┐                        ║  │
│  ║   │ LEXICAL │      │ VECTOR  │      │ ENTITY  │                        ║  │
│  ║   │  BM25   │      │ Cosine  │      │  From   │                        ║  │
│  ║   │tantivy  │      │lancedb  │      │   KG    │                        ║  │
│  ║   └────┬────┘      └────┬────┘      └────┬────┘                        ║  │
│  ║        │                │                │                              ║  │
│  ║        ▼                ▼                ▼                              ║  │
│  ║   [d3:0.8]        [d7:0.91]        [d1,d8,d12]                         ║  │
│  ║   [d7:0.7]        [d3:0.87]                                            ║  │
│  ║   [d1:0.6]        [d1:0.82]                                            ║  │
│  ║        │                │                │                              ║  │
│  ║        └────────────────┼────────────────┘                              ║  │
│  ║                         ▼                                               ║  │
│  ║                   ┌──────────┐                                          ║  │
│  ║                   │  FILTER  │  Apply facet filters                     ║  │
│  ║                   └────┬─────┘  (type:pdf AND date:recent)              ║  │
│  ║                        ▼                                                ║  │
│  ║                   ┌──────────┐                                          ║  │
│  ║                   │  FUSION  │  Reciprocal Rank Fusion (RRF)            ║  │
│  ║                   └────┬─────┘                                          ║  │
│  ║                        ▼                                                ║  │
│  ║                   Top 30 candidates                                     ║  │
│  ║                        │                                                ║  │
│  ║                        ▼                                                ║  │
│  ║                   ┌──────────┐                                          ║  │
│  ║                   │ RE-RANK  │  Cross-encoder                           ║  │
│  ║                   │          │  (sentence-transformers)                 ║  │
│  ║                   │ + KG     │  + entity boost                          ║  │
│  ║                   │ signals  │  + freshness                             ║  │
│  ║                   └────┬─────┘                                          ║  │
│  ║                        ▼                                                ║  │
│  ║                   Final Results (top 10)                                ║  │
│  ║                   + Facet counts for UI                                 ║  │
│  ║                                                                          ║  │
│  ╚══════════════════════════════════════════════════════════════════════════╝ │
│                                                                                 │
│  ╔══════════════════════════════════════════════════════════════════════════╗  │
│  ║                         FEEDBACK LOOP                                    ║  │
│  ╠══════════════════════════════════════════════════════════════════════════╣  │
│  ║                                                                          ║  │
│  ║   User Actions                                                           ║  │
│  ║   ├── Clicks → positive signal for ranking model                        ║  │
│  ║   ├── Dwell time → quality signal                                       ║  │
│  ║   ├── Thumbs up/down → explicit relevance                               ║  │
│  ║   └── Query refinements → synonym/correction discovery                   ║  │
│  ║                                                                          ║  │
│  ║   Used to improve:                                                       ║  │
│  ║   ├── Ranking model weights                                             ║  │
│  ║   ├── Query understanding rules                                         ║  │
│  ║   ├── Entity resolution                                                 ║  │
│  ║   └── Fusion weights (lexical vs vector)                                ║  │
│  ║                                                                          ║  │
│  ╚══════════════════════════════════════════════════════════════════════════╝ │
│                                                                                 │
└─────────────────────────────────────────────────────────────────────────────────┘
```

---

## Implementation Roadmap

### Phase 1: Foundation (Week 1-2)

**Goal**: Basic hybrid search working end-to-end.

1. **Document ingestion**
   - Set up unstructured/docling for parsing
   - Extract text, metadata, basic structure
   - Store original documents

2. **Basic indexing**
   - tantivy for lexical index
   - lancedb for vector index
   - sentence-transformers for embeddings

3. **Simple search**
   - BM25 search
   - Vector search
   - Basic RRF fusion
   - Return results

### Phase 2: Structure & Quality (Week 3-4)

**Goal**: Structure-aware processing, better chunking.

1. **Improved parsing**
   - Heading extraction and hierarchy
   - Code parsing with tree-sitter
   - Table handling

2. **Structure-aware chunking**
   - Chunk at structural boundaries
   - Context preservation (include parent headings)
   - Semantic chunking fallback

3. **Faceted search**
   - Define facet schema
   - Index facet values
   - Query-time aggregation

### Phase 3: Knowledge Graph (Week 5-6)

**Goal**: Entity extraction and KG-enhanced search.

1. **Entity extraction**
   - NER with spacy
   - Entity resolution (deduplication)
   - Build entity index

2. **Knowledge Graph**
   - Set up kuzu
   - Store entities and relationships
   - Relation extraction (basic patterns + LLM)

3. **KG-enhanced query**
   - Entity resolution in queries
   - Query expansion via KG
   - Entity-based boosting

### Phase 4: Query Understanding (Week 7-8)

**Goal**: Intelligent query processing.

1. **Filter detection**
   - Rule-based patterns
   - Entity matching
   - LLM fallback for complex queries

2. **Query expansion**
   - Synonym expansion via KG
   - Related concept addition

3. **Explicit syntax support**
   - type:, author:, date: operators

### Phase 5: Ranking & Polish (Week 9-10)

**Goal**: Production-quality ranking.

1. **Re-ranking**
   - Cross-encoder on top candidates
   - Tune fusion weights

2. **Ranking signals**
   - Freshness
   - Structure match (title > body)
   - Entity authority from KG

3. **Feedback infrastructure**
   - Click logging
   - Basic feedback loop

### Phase 6: Production Hardening (Week 11-12)

**Goal**: Ready for real use.

1. **Performance optimization**
   - Index size monitoring
   - Query latency profiling
   - Caching for common queries

2. **Monitoring & observability**
   - Search quality metrics
   - Latency tracking
   - Error handling

3. **Documentation & API**
   - API design
   - User documentation
   - Admin tools

---

## Summary

Building a Google-quality search engine requires moving beyond the simplistic RAG paradigm to a multi-layered architecture:

1. **Multiple index types** working together (lexical, vector, entity, facet)
2. **Structure-aware document processing** that preserves context
3. **Knowledge Graph** for entity resolution, query expansion, and ranking signals
4. **Query understanding** that extracts intent, filters, and entities before retrieval
5. **Hybrid retrieval** that combines the strengths of different methods
6. **Multi-stage ranking** with re-ranking for precision
7. **Feedback loops** for continuous improvement

The key insight is that each component compensates for weaknesses in others. Vector search handles semantics but misses exact matches—lexical search covers that. Neither understands entities—the Knowledge Graph does. None of them understand user intent—query understanding handles that.

This architecture, implemented with the recommended open-source stack, can achieve search quality comparable to Google's for a corpus of thousands of documents.

---

> **Document Version**: 1.0  
> **Created**: 2026-02-08  
> **Based on**: Research discussion on building effective search engines
