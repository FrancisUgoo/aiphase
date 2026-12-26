# aiphase

**AI Engineering & Retrieval-Augmented Generation (RAG) Research**

`aiphase` is an evolving AI engineering project exploring how to build
reliable, evidence-grounded retrieval and generation systems. It brings
together document knowledge ingestion, OCR, embeddings, Azure Cosmos DB,
semantic vector search, BM25 full-text retrieval, candidate merging,
evidence preparation, and language-model generation.

> **Status:** Active development. This repository contains implemented
> foundations and components under experimentation. It is not presented
> as a finished production product.

## Project goals

-   Retrieve useful information from documents, pages, images, and other
    knowledge sources.
-   Combine semantic and lexical search to improve evidence discovery.
-   Preserve source identity, retrieval ranks, and provenance.
-   Prepare structured evidence for grounded language-model responses.
-   Validate response structure and support abstention when evidence is
    insufficient.
-   Evolve toward secure, workspace- and tenant-aware knowledge
    retrieval.

## Architecture

``` mermaid
flowchart TD
    A[Knowledge sources: OneNote, text, images] --> B[Ingestion and preparation]
    B --> C[OCR and text extraction]
    C --> D[Chunking and metadata]
    D --> E[Embedding generation]
    D --> F[Azure Cosmos DB]
    E --> F
    F --> G[Vector search: DiskANN]
    F --> H[Full-text search: BM25]
    G --> I[Candidate Union]
    H --> I
    I --> J[Evidence preparation and validation]
    J --> K[Generation service]
    K --> L[Structured, evidence-grounded response]
```

This is the intended end-to-end architecture. Not every stage is yet
connected as a complete automated production workflow.

## Technology

-   **Language:** Python
-   **Database:** Azure Cosmos DB for NoSQL
-   **Vector search:** Native Cosmos DB vector search with DiskANN
-   **Full-text search:** Cosmos DB full-text search and BM25
-   **Embeddings:** Qwen3-Embedding-0.6B (1,024 dimensions)
-   **Vision/OCR:** Qwen3-VL-based inference
-   **Model serving:** llama.cpp
-   **Inference API:** FastAPI services in the companion `onenoteai`
    project
-   **Development:** Git, Python, Azure tooling

## Repository structure

``` text
aiphase/
├── 01-foundation/
│   └── 02-rag/             # RAG foundations and experiments
├── cosmos-development/     # Cosmos DB, indexing and retrieval development
├── one-note-ai/            # OneNoteAI integration and operational work
├── src/
│   └── aiphase/             # Main Python package
├── README.md
├── pyproject.toml
└── uv.lock
```

The repository is evolving; modules and responsibilities may move as the
implementation matures.

## Implemented foundations

### RAG experiments and document preparation

The early work established a retrieval baseline and explored document
text and image-derived text. Work includes preparing OneNote page
content, metadata, image context and source references; OCR experiments;
a TF-IDF retrieval baseline; and tests where relevant information exists
only inside an image. These experiments also exposed false-positive
lexical matches as a retrieval-quality limitation.

### Azure Cosmos DB

The Cosmos DB foundation includes connectivity, CRUD operations,
deterministic identifiers for selected source and chunk records,
idempotent seed operations, and verification of container and index
configuration.

The database currently has six containers:

  Container              Partition key     Purpose
  ---------------------- ----------------- ----------------------------------
  `notebooks`            `/workspace_id`   Notebook metadata
  `source_connections`   `/workspace_id`   Source connection metadata
  `sections`             `/notebook_id`    Section metadata
  `pages`                `/notebook_id`    Page metadata and source records
  `ingestion_jobs`       `/notebook_id`    Ingestion job state
  `chunks_v1`            `/workspace_id`   Knowledge chunks and embeddings

`chunks_v1` is configured for native vector retrieval and full-text
search. The vector index uses DiskANN, and full-text indexing is
configured on the chunk text field.

### Vector and full-text retrieval

Vector retrieval uses Qwen3-Embedding-0.6B query embeddings and Cosmos
DB native vector search to find semantically similar chunks. Full-text
retrieval uses lexical matching and BM25 to find exact terms, names,
identifiers, and expressions. The two methods address different
retrieval needs and are being evaluated together.

### Candidate Union and hybrid retrieval

The current retrieval implementation combines vector and full-text
candidates. It is designed to:

-   Run embedding generation and retrieval operations concurrently.
-   Preserve vector and full-text ranks.
-   Merge candidates by chunk identity and remove duplicates.
-   Record which retrieval methods found each candidate.
-   Retain lexical candidates even when no vector similarity is
    available.
-   Apply a configurable similarity threshold to vector-only candidates.
-   Record result counts, duplicate counts, unique candidates, and
    elapsed time.

Current experimental defaults:

  Setting                                Value
  ------------------------------------ -------
  Maximum retained vector candidates        60
  Vector lookahead                           1
  Vector query limit                        61
  Minimum vector similarity               0.35
  Full-text candidate limit                  5

The vector lookahead helps assess whether the retained candidate limit
has been reached or exceeded. The similarity threshold is inclusive.
These are current experimental defaults, not universally optimal ranking
values.

### Evidence preparation and response validation

Work is underway on the stages between retrieval and generation:
preparing structured evidence, preserving source and retrieval metadata,
validating evidence and response structures, and testing generation
against prepared evidence. The objective is to make answers traceable to
retrieved information and avoid unsupported model assumptions.

## Companion project: OneNoteAI

`onenoteai` is the separate model-inference service used by the broader
project. It exposes:

-   `/embed` --- text embedding generation.
-   `/ocr` --- OCR and image-related extraction.
-   `/generate` --- language-model text generation.

It uses Python/FastAPI and self-hosted Qwen models served through
llama.cpp. Its deployment includes Azure Linux infrastructure, Nginx,
HTTPS, authentication, Key Vault integration, and CI/CD.

Repository:
[github.com/FrancisUgoo/onenoteai](https://github.com/FrancisUgoo/onenoteai)

## Security and data isolation

The architecture is being developed with protected knowledge retrieval
in mind. Design considerations include Entra ID authentication and
authorization, workspace and tenant identifiers, partition-aware data
organization, and retrieval filters that constrain results to authorized
workspaces and tenants.

Cosmos DB partitioning and query filters are not, by themselves, a
complete authorization system. Application-level identity validation and
permission enforcement must remain part of the request and retrieval
pipeline.

## Current development direction

1.  Complete and evaluate Candidate Union integration, including
    candidate limits, lookahead, threshold handling, and result-status
    reporting.
2.  Improve retrieval provenance, evidence ordering, and context
    budgeting.
3.  Evaluate temporal evidence, conflicting information, and
    grounded-answer quality.
4.  Connect retrieval and evidence preparation more completely to the
    OneNoteAI generation service.
5.  Expand OneNote ingestion and OCR workflows, including source
    synchronization and incremental updates.
6.  Develop scheduled ingestion and re-ingestion workflows.
7.  Extend authorization and permission enforcement for multi-workspace
    retrieval.
8.  Evaluate retrieval and generation quality with repeatable test cases
    and metrics.

These are development objectives, not claims that all capabilities are
complete.

## Engineering approach

-   Build and verify infrastructure before adding further capabilities.
-   Test database and retrieval components independently.
-   Preserve retrieval metadata for debugging and evaluation.
-   Compare retrieval approaches rather than assuming one method is
    sufficient.
-   Validate structured data at system boundaries.
-   Keep generation separate from retrieval so evidence quality can be
    evaluated independently.
-   Treat insufficient evidence as a valid outcome rather than forcing
    an answer.

## Project status

`aiphase` is an active personal AI engineering and research project
exploring practical RAG architecture, hybrid retrieval,
evidence-grounded generation, and secure knowledge systems. Components
will continue to evolve as they are tested, integrated, and evaluated.

**Author:** Ugochukwu Francis Ikwuanusi\
**GitHub:** [FrancisUgoo](https://github.com/FrancisUgoo)

