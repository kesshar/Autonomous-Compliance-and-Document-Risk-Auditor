# Autonomous Compliance & Document Risk Auditor

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Framework-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-4169E1?style=flat&logo=postgresql&logoColor=white)](https://github.com/pgvector/pgvector)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/Tests-Pytest%2049%20Passed-brightgreen.svg)]()

> **An enterprise-grade, explainable AI platform for automated legal contract compliance auditing, liability exposure analysis, cross-document contradiction detection, and evidence-backed risk reporting.**

---

## 1. Executive Summary & Design Philosophy

The **Autonomous Compliance & Document Risk Auditor** analyzes enterprise legal agreements (vendor MSAs, NDAs, SaaS contracts, statements of work, and court-adjudicated documents). It automatically extracts high-risk clauses, validates them against corporate governance policies and regional statutory frameworks, identifies hidden financial liabilities and contradictions, and generates audit reports where **every single finding is bound to verifiable, verbatim contract citations and exact page numbers**.

### Core Operational Principle
$$\Large\textbf{The AI Proposes} \quad\longrightarrow\quad \textbf{Code Verifies} \quad\longrightarrow\quad \textbf{A Human Decides}$$

* **The AI Proposes**: Swappable LLM engines (OpenAI, Anthropic Claude, Google Gemini, or private local Ollama models) analyze structured section context and propose extracted values, compliance verdicts, and quoted evidence.
* **Code Verifies**: Deterministic algorithms, schema validators, and fuzzy/exact substring verifiers programmatically confirm that quoted citations genuinely exist in the source document. If an LLM fabricates words, code flags the citation as `UNCERTAIN` and down-weights confidence.
* **A Human Decides**: The system operates as an explainable decision-support copilot for legal and procurement teams. Human auditors review, accept, reject, or escalate prioritized findings with zero black-box obscurity.

---

## 2. End-to-End 11-Stage Pipeline Architecture

The platform executes a deterministic, multi-stage processing pipeline ensuring end-to-end auditability and zero data leakage:

```mermaid
flowchart TD
    subgraph S01 ["Stage 0 & 1: File Safety, Fingerprinting & Ingestion"]
        Upload["Contract File Upload<br/>(PDF, DOCX, TXT)"] --> MagicCheck["Magic-Byte Validation<br/>& Size Limit Check"]
        MagicCheck --> Deduplicate["SHA-256 Fingerprinting<br/>(Idempotent Deduplication)"]
        Deduplicate --> Extractor["Dual-Path Text Extraction<br/>• Digital PDF: pdfplumber<br/>• Word: python-docx<br/>• Scanned Fallback: OCR"]
        Extractor --> PageMap["Page-Indexed Text Stream"]
    end

    subgraph S23 ["Stage 2 & 3: Structural Parsing & Hybrid Indexing"]
        PageMap --> Parser["Hierarchical Structural Parser<br/>(Articles, Numbered Sections 1.1, Headings)"]
        Parser --> Chunker["Clause-Preserving Chunker<br/>(1,200 chars / 150 overlap, page preservation)"]
        Chunker --> DBStore["PostgreSQL Storage"]
        Chunker --> HybridIndex["Hybrid Indexing Engine<br/>• Dense Cosine (pgvector)<br/>• Lexical BM25 (rank-bm25)"]
    end

    subgraph S45 ["Stage 4 & 5: Rules & Hybrid Retrieval"]
        Rules["Taxonomy Rules Engine<br/>(32+ Attributes across 5 Tiers)"] --> QueryGen["Search Query & Term Expander"]
        HybridIndex --> Retriever["Hybrid Retriever<br/>Reciprocal Rank Fusion (RRF)"]
        QueryGen --> Retriever
        Retriever --> ContextExp["Context Expansion<br/>(Preamble + Section Headings + Cross-References)"]
    end

    subgraph S67 ["Stage 6 & 7: LLM Judgment & Verbatim Verification"]
        ContextExp --> LLM["Structured Extraction LLM<br/>(Pydantic JSON Schema Mode)"]
        LLM --> Verifier["Verbatim Citation Verifier<br/>(Exact & Fuzzy Substring Gate)"]
        Verifier --> Findings["Validated Findings Store<br/>(Status: FOUND / NOT_FOUND / UNCERTAIN)"]
    end

    subgraph S811 ["Stage 8 to 11: Risk Scoring, Reporting & Audit Trail"]
        Findings --> RiskScorer["Deterministic Risk Scorer<br/>(YAML Severity Weights Formula)"]
        RiskScorer --> CrossDoc["Stage 9: Cross-Document Analysis<br/>(MSA vs. SOW Contradiction Detection)"]
        CrossDoc --> Reporter["Stage 10: Executive Audit Report<br/>(Evidence-backed, page-cited, PDF/JSON/CSV)"]
        Reporter --> HumanReview["Human Legal Reviewer Dashboard<br/>(Accept / Reject / Escalate)"]
        HumanReview --> AuditLog["Stage 11: Immutable Audit Trail<br/>(PostgreSQL Append-Only Ledger)"]
    end
```

### Pipeline Stage Details
* **Stage 0: Ingestion & Safety** — Validates true MIME types via magic bytes (blocking executable/spoofed payloads), verifies size limits (configurable via `MAX_UPLOAD_SIZE_MB`), and computes SHA-256 hashes to prevent redundant processing.
* **Stage 1: Text Extraction** — Employs `pdfplumber` for digital PDFs, `python-docx` for Word agreements (including table cells), and OCR fallback for scanned contracts, preserving exact page numbers.
* **Stage 2: Structuring & Chunking** — Replaces arbitrary token slicing with hierarchical section detection (`Article IV`, `Section 12.1`, capitalized headings), keeping clause titles bound to clause bodies.
* **Stage 3: Embedding & Indexing** — Computes dense semantic vectors alongside an inverted BM25 index, indexed inside PostgreSQL via `pgvector` HNSW.
* **Stage 4: Rules & Attribute Taxonomy** — Formulates compliance questions into versioned, structured rules (`configs/contract_rules.yaml`) with assigned severity ratings.
* **Stage 5: Hybrid Retrieval** — Retrieves the top candidate sections using Reciprocal Rank Fusion (RRF):
  $$RRF\_Score(d) = \sum_{m \in \{BM25, Dense\}} \frac{w_m}{60 + \text{rank}_m(d)}$$
  Preamble party definitions are preserved so definitions are never detached from operative provisions.
* **Stage 6: LLM Judgment** — Prompts the model with strict JSON schemas. The model extracts values, identifies clause presence, or returns `NOT_FOUND`. It is prohibited from guessing.
* **Stage 7: Anti-Hallucination Verification** — Programmatic Python code verifies that quoted text matches the contract verbatim. If a quote is hallucinated or altered, the status is downgraded to `UNCERTAIN` and flagged for manual review.
* **Stage 8: Deterministic Risk Scoring** — Computes objective financial and operational risk scores based on transparent YAML weights, avoiding arbitrary black-box scoring.
* **Stage 9: Cross-Document Contradiction Analysis** — Compares master agreements with statements of work (SOWs) to catch mismatched governing laws, conflicting payment terms, or divergent liability caps.
* **Stage 10: Audit Report & Review** — Exports executive summaries, full JSON diagnostics, and CSV tables with verbatim quotes, page numbers, and review workflows.
* **Stage 11: Immutable Audit Trail** — Appends every upload, extraction, rule modification, and human verdict change to an append-only PostgreSQL `audit_logs` table.

---

## 3. Comprehensive 32-Attribute Risk & Compliance Taxonomy

The auditor evaluates agreements across 32 contractual attributes organized into 5 legal risk tiers, supporting both international commercial standards and Indian regional law:

| Tier | Rule Code | Category Name | Output Type | Default Severity | Legal Purpose & Compliance Scope |
|---|---|---|---|---|---|
| **Tier 1: Identity & Term** | `ATTR-CORE-01` | **Parties** | `list[str]` | `MEDIUM` | Formal legal names of all signatory contracting entities. |
| | `ATTR-CORE-02` | **Agreement Date** | `date` | `LOW` | Contract execution date. |
| | `ATTR-CORE-03` | **Effective Date** | `date` | `MEDIUM` | Operative commencement date of contractual obligations. |
| | `ATTR-CORE-04` | **Expiration Date** | `date_or_duration`| `MEDIUM` | Initial term expiration date or perpetual status. |
| | `ATTR-CORE-05` | **Renewal Term** | `duration` | `MEDIUM` | Duration and mechanics of subsequent term renewals. |
| | `ATTR-CORE-06` | **Notice to Terminate Renewal** | `duration` | `HIGH` | Advance written notice required to prevent automatic renewal. |
| **Tier 2: Financial Exposure** | `ATTR-FIN-01` | **Cap on Liability** | `presence_or_value`| `CRITICAL` | Monetary ceiling or multiplier limiting damages for breach. |
| | `ATTR-FIN-02` | **Uncapped Liability** | `boolean` | `CRITICAL` | Express carve-outs creating unlimited liability exposure. |
| | `ATTR-FIN-03` | **Liquidated Damages & Penalties** | `presence_or_value`| `HIGH` | Pre-agreed sums or termination fees payable upon default. |
| | `ATTR-FIN-04` | **Indemnification Scope** | `presence_or_value`| `CRITICAL` | Obligation to defend and indemnify against third-party claims. |
| | `ATTR-FIN-05` | **Consequential Damages Waiver** | `boolean` | `HIGH` | Disclaimer of lost profits, indirect, special, or punitive damages. |
| | `ATTR-FIN-06` | **Payment Terms & Late Interest** | `value_extraction` | `MEDIUM` | Invoicing timelines (Net 30/60) and late payment interest rates. |
| | `ATTR-FIN-07` | **Price Escalation Restrictions**| `boolean` | `MEDIUM` | Restrictions on vendor fee increases or price locking. |
| | `ATTR-FIN-08` | **Most Favored Nation (MFN)** | `boolean` | `MEDIUM` | Obligation to guarantee pricing equal to the vendor's best terms. |
| **Tier 3: Operational Risks** | `ATTR-OPS-01` | **Termination for Convenience** | `boolean` | `HIGH` | Unilateral right to terminate agreement without cause. |
| | `ATTR-OPS-02` | **Termination for Cause & Cure** | `value_extraction` | `HIGH` | Notice period and cure window for contractual default. |
| | `ATTR-OPS-03` | **Insurance Obligations** | `boolean` | `HIGH` | Requirement to maintain commercial liability or cyber insurance. |
| | `ATTR-OPS-04` | **Audit Rights** | `boolean` | `MEDIUM` | Right to inspect counterparty books, records, and facilities. |
| | `ATTR-OPS-05` | **Anti-Assignment** | `boolean` | `CRITICAL` | Restriction on transferring contract without prior written consent. |
| | `ATTR-OPS-06` | **Change of Control** | `boolean` | `HIGH` | Rights triggered by merger, acquisition, or sale of assets. |
| | `ATTR-OPS-07` | **Non-Compete Restrictions** | `boolean` | `CRITICAL` | Restriction on operating in competing sectors or territories. |
| | `ATTR-OPS-08` | **No-Solicit of Employees** | `boolean` | `HIGH` | Prohibition on soliciting or hiring counterparty personnel. |
| | `ATTR-OPS-09` | **Exclusivity Commitments** | `boolean` | `HIGH` | Requirement to procure exclusively or bar working with competitors. |
| **Tier 4: IP & Data Privacy** | `ATTR-IP-01` | **License Grant** | `boolean` | `HIGH` | Scope, revocability, and exclusivity of intellectual property license. |
| | `ATTR-IP-02` | **IP Ownership Assignment** | `boolean` | `CRITICAL` | Whether newly created work product belongs to client or vendor. |
| | `ATTR-IP-03` | **Data Protection & Privacy** | `presence_or_value`| `CRITICAL` | Compliance with Indian DPDP Act 2023 / GDPR and breach notice SLAs. |
| | `ATTR-IP-04` | **Confidentiality & Survival** | `presence_or_value`| `HIGH` | Scope of confidential information and post-termination duration. |
| | `ATTR-IP-05` | **Source Code Escrow** | `boolean` | `MEDIUM` | Mandate to deposit source code with a third-party escrow agent. |
| **Tier 5: Dispute Resolution** | `ATTR-DISP-01` | **Governing Law** | `string` | `CRITICAL` | Jurisdiction governing contract interpretation and enforcement. |
| | `ATTR-DISP-02` | **Dispute Resolution & Arbitration**| `value_extraction` | `HIGH` | Arbitral seat (e.g. Mumbai, Singapore), rules (MCIA/SIAC/ICC). |
| | `ATTR-DISP-03` | **Force Majeure** | `boolean` | `MEDIUM` | Excused performance delays caused by extraordinary events. |
| | `ATTR-DISP-04` | **Stamp Duty & Enforceability** | `boolean` | `HIGH` | Allocation of stamp duty required under the Indian Stamp Act 1899. |

---

## 4. Multi-Dataset Harmonization Architecture

The platform trains, validates, and benchmarks against multiple distinct legal corpora using a **Canonical Dataset Adapter Architecture**:

```
                       ┌────────────────────────┐
                       │  Raw Datasets Sources   │
                       └───────────┬────────────┘
         ┌─────────────────┬───────┴────────┬──────────────────┐
         ▼                 ▼                ▼                  ▼
      CUAD v1         ContractNLI        ICAT v1          Custom Indian
    (510 US MSAs)     (607 NDAs)      (Indian Courts)     (20-30 MSAs)
         │                 │                │                  │
         ▼                 ▼                ▼                  ▼
   [CUADAdapter]   [ContractNLIAdapter] [ICATAdapter]  [CustomIndianAdapter]
         │                 │                │                  │
         └─────────────────┴───────┬────────┴──────────────────┘
                                   ▼
                   Canonical ContractDocument Schema
                   (Full text, jurisdiction, doc_type, annotations)
                                   │
                                   ▼
             Unified Evaluation Harness (scripts/evaluate_extraction.py)
```

1. **CUAD v1 (The Atticus Project)**: 510 commercial contracts from SEC EDGAR filings with 13,000+ annotations across 41 clause types. Primary benchmark for commercial clause span extraction.
2. **ContractNLI (Stanford NLP)**: 607 Non-Disclosure Agreements evaluated across 17 legal hypotheses with `Entailment`, `Contradiction`, and `NotMentioned` labels. Bridges entity extraction with policy compliance checking.
3. **ICAT (Indian Contracts in Adjudicated Texts)**: Contract clauses extracted from Indian Supreme Court and High Court judgments, reflecting Indian Contract Act 1872 disputes and judicial phrasing.
4. **Custom Indian Contract Benchmark**: Curated Indian commercial agreements (IT services MSAs, public tenders, consultancy agreements) for cross-jurisdictional validation.

---

## 5. Database & Storage Architecture (PostgreSQL + pgvector)

A single ACID-compliant PostgreSQL instance houses relational metadata, unstructured document segments, dense vector embeddings, and immutable compliance ledgers:

```mermaid
erDiagram
    DOCUMENTS ||--o{ DOCUMENT_SECTIONS : contains
    DOCUMENTS ||--o{ EXTRACTION_FINDINGS : produces
    DOCUMENTS ||--o{ RISK_ASSESSMENTS : receives
    DOCUMENTS ||--o{ AUDIT_LOGS : records
    DOCUMENT_SECTIONS ||--o{ EXTRACTION_FINDINGS : cites
    COMPLIANCE_RULES ||--o{ EXTRACTION_FINDINGS : evaluates

    DOCUMENTS {
        string id PK
        string org_id
        string file_hash_sha256 UK
        string filename
        int file_size_bytes
        string mime_type
        string storage_path
        string jurisdiction
        int page_count
        boolean ocr_applied
        string processing_status
    }

    DOCUMENT_SECTIONS {
        string id PK
        string document_id FK
        int section_index
        string section_number
        string heading
        string parent_heading
        int page_start
        int page_end
        int char_start
        int char_end
        string content
        vector embedding
    }

    COMPLIANCE_RULES {
        string id PK
        string rule_code UK
        string name
        string tier
        string severity
        string task_type
        json rule_definition_json
    }

    EXTRACTION_FINDINGS {
        string id PK
        string document_id FK
        string rule_code
        string status
        string extracted_value
        string clause_text
        json quoted_evidence_json
        string section_id FK
        int page_number
        float confidence
        boolean is_verified
        string review_status
    }

    RISK_ASSESSMENTS {
        string id PK
        string document_id FK
        float overall_score
        string risk_tier
        json breakdown_json
    }

    AUDIT_LOGS {
        string id PK
        string document_id FK
        string actor_id
        string event_type
        json payload_json
        datetime created_at
    }
```

* **Local Development**: Runs out of the box with embedded SQLite and JSON-serialized vector fallback.
* **Production Deployment**: Connects to PostgreSQL with native `CREATE EXTENSION IF NOT EXISTS vector`, storing embeddings in `vector(384)` or `vector(1536)` columns indexed with HNSW.
* **Raw Document Storage**: Uploaded PDFs and DOCX files reside in `data/uploads/` during local development, and in S3 / MinIO / Cloudflare R2 in production.

---

## 6. Repository Layout

```text
Autonomous-Compliance-and-Document-Risk-Auditor/
├── .gitignore                      # Excludes .env, raw data, virtualenvs, cache, and reports
├── .env.example                    # Safe environment template for version control
├── requirements.txt                # Pinned dependencies
├── README.md                       # Master product documentation
├── configs/
│   ├── contract_rules.yaml         # Complete 32-attribute 5-tier risk & compliance taxonomy
│   └── cuad_categories.yaml        # Core 15 CUAD baseline categories
├── data/
│   ├── raw/
│   │   └── cuad/                   # Downloaded datasets (git-ignored)
│   │       ├── CUAD_v1.zip         # Official Zenodo archive
│   │       ├── CUAD_v1.json        # SQuAD 2.0 format annotations
│   │       ├── master_clauses.csv  # Tabular matrix
│   │       └── manifest.json       # Provenance, SHA-256 checksums, and license
│   └── processed/
│       └── splits.json             # Deterministic document-level train/val/test splits
├── reports/
│   └── evaluation/                 # Machine-readable JSON and CSV benchmark reports
├── src/
│   ├── config.py                   # Centralized Pydantic Settings loaded from .env
│   ├── db/
│   │   ├── connection.py           # SQLAlchemy engine & pgvector initialization
│   │   ├── models.py               # ORM models (Document, Section, Rule, Finding, Risk, AuditLog)
│   │   └── repository.py           # Idempotent deduplication & audit trail operations
│   ├── ingestion/
│   │   ├── extractor.py            # Magic-byte check, SHA-256 hashing & PDF/DOCX extraction
│   │   └── parser.py               # Hierarchical Article/Section legal document parser
│   ├── data/
│   │   ├── adapters/               # Multi-dataset adapters (CUAD, ContractNLI, ICAT, Indian)
│   │   ├── downloader.py           # Verified dataset downloader with SHA-256 manifest
│   │   ├── loader.py               # Robust CUAD parser (SQuAD & CSV) with anti-leakage
│   │   ├── schema.py               # Canonical Pydantic schemas (Contracts, Annotations, Spans)
│   │   └── splits.py               # Document-level train/val/test partitioner (seed=42)
│   ├── extraction/
│   │   ├── interface.py            # BaseExtractor abstract contract
│   │   ├── baseline.py             # Rule-based / regex heuristic baseline extractor
│   │   ├── hybrid_retriever.py     # BM25 + Dense Cosine Retriever with RRF
│   │   ├── verifier.py             # Programmatic Verbatim Citation Verifier
│   │   ├── hybrid_extractor.py     # Hierarchical Hybrid + Verifying extraction engine
│   │   ├── llm.py                  # Configurable LLM extractor (reads .env settings)
│   │   ├── normalizer.py           # Normalizers for dates, entities, and booleans
│   │   └── schema.py               # ExtractionResult & ExtractionStatus models
│   └── evaluation/
│       ├── metrics.py              # Precision, Recall, F1, Exact Match, Jaccard IoU
│       ├── evaluator.py            # Multi-category benchmark runner
│       └── risk_scorer.py          # Deterministic YAML-weighted contract risk scorer
├── scripts/
│   ├── download_cuad.py            # CLI script to download and verify dataset
│   └── evaluate_extraction.py      # Multi-dataset evaluation benchmark CLI
└── tests/
    ├── conftest.py                 # Isolated test fixtures (mini SQuAD JSON & CSV)
    ├── test_adapters.py            # CUAD, ContractNLI, ICAT, and Indian adapter tests
    ├── test_categories.py          # Category YAML configuration and alias tests
    ├── test_config_and_rules.py    # .env.example alignment & 32-rule taxonomy tests
    ├── test_db_models.py           # SQLAlchemy + pgvector ORM & audit log tests
    ├── test_downloader.py          # Download integrity and checksum tests
    ├── test_evaluator.py           # End-to-end evaluation runner tests
    ├── test_extraction_schema.py   # Pydantic schema validation & NOT_FOUND tests
    ├── test_hybrid_and_verifier.py # Hybrid RRF, verbatim verification & risk scorer tests
    ├── test_ingestion.py           # File safety validation & hierarchical parser tests
    ├── test_loader.py              # Parsing, missing annotations, and leakage tests
    ├── test_metrics.py             # Precision, recall, F1, exact match, and Jaccard tests
    ├── test_normalizer.py          # Text, date, party, and boolean normalizer tests
    └── test_splits.py              # Document-level splitting and seed reproducibility tests
```

---

## 7. Setup & Installation

### Windows (PowerShell)
```powershell
# 1. Clone repository
git clone https://github.com/kesshar/Autonomous-Compliance-and-Document-Risk-Auditor.git
cd Autonomous-Compliance-and-Document-Risk-Auditor

# 2. Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
Copy-Item .env.example .env
```

### Linux / WSL Ubuntu
```bash
# 1. Clone repository
git clone https://github.com/kesshar/Autonomous-Compliance-and-Document-Risk-Auditor.git
cd Autonomous-Compliance-and-Document-Risk-Auditor

# 2. Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
```

---

## 8. Configuration & Environment Security

All runtime secrets, database connection strings, model providers, and dataset links are managed via `.env` (git-ignored) and validated at startup using `src/config.py`:

```ini
# --- Database & Persistence ---
# SQLite for local development:
DATABASE_URL=sqlite:///data/processed/auditor_dev.db
# PostgreSQL with pgvector for production:
# DATABASE_URL=postgresql+psycopg2://postgres:password@localhost:5432/compliance_auditor

# --- LLM Provider Selection ---
# Supported: openai, anthropic, gemini, ollama
LLM_PROVIDER=
LLM_MODEL=gpt-4o-mini
OPENAI_API_KEY=
ANTHROPIC_API_KEY=
GEMINI_API_KEY=
OLLAMA_BASE_URL=http://localhost:11434

# --- Ingestion, Chunking & Verification ---
CHUNK_MAX_CHARS=1200
CHUNK_OVERLAP_CHARS=150
RETRIEVAL_TOP_K=5
VERIFIER_FUZZY_THRESHOLD=85.0
EVAL_IOU_THRESHOLD=0.5
```

---

## 9. CLI Operations & Benchmark Execution

### 1. Download & Verify CUAD Dataset
Downloads the official 105MB archive from Zenodo, verifies SHA-256 hashes, extracts files, and writes `data/raw/cuad/manifest.json`:
```bash
python scripts/download_cuad.py --source zenodo
```

### 2. Generate Deterministic Document Splits
Partitions agreements into 70% train (357 docs), 10% validation (51 docs), and 20% test (102 docs) with zero clause leakage:
```bash
python -m src.data.splits --data-path data/raw/cuad/CUAD_v1/CUAD_v1.json --output-path data/processed/splits.json
```

### 3. Run Extraction Evaluation Benchmarks
Benchmark extraction accuracy against the official test split across different engines and datasets:

```bash
# Benchmark Hierarchical Hybrid Extractor on CUAD:
python scripts/evaluate_extraction.py --dataset cuad --extractor hybrid --split test

# Benchmark Baseline Rule-Based Extractor:
python scripts/evaluate_extraction.py --dataset cuad --extractor baseline --split test

# Benchmark against ContractNLI (NDA policy entailment):
python scripts/evaluate_extraction.py --dataset contract_nli --extractor hybrid

# Quick diagnostic run on 10 documents:
python scripts/evaluate_extraction.py --dataset cuad --extractor hybrid --max-docs 10
```

Reports are automatically archived in `reports/evaluation/<dataset>/` in machine-readable JSON, summary CSV, and categorized error analysis files.

#### Latest CUAD Test-Split Baseline Results (102 Documents, 15 Categories)
*(Measured with `RuleBasedBaselineExtractor` offline regex baseline; `hybrid` falls back to regex until an LLM provider is configured in `.env`.)*

| Metric | Baseline (Regex) | Notes |
|---|---|---|
| **Micro Precision** | `0.8641` | High precision when patterns match (`Governing Law` F1 `0.8000`, `Liquidated Damages` F1 `0.6667`, `Agreement Date` F1 `0.5816`) |
| **Micro Recall** | `0.2119` | Rigid regex misses varied legal phrasing (`Cap on Liability`, `Audit Rights`, `Anti-Assignment` = `0.0000`) |
| **Micro F1** | `0.3403` | Milestone 1 offline benchmark baseline |
| **Macro F1** | `0.2503` | Unweighted average across all 15 CUAD categories |

*(Initial 3-contract live diagnostic run with `HierarchicalHybridExtractor` + Gemini `gemini-3.5-flash-lite` reached **Micro Precision `0.8750`**, **Micro Recall `0.8235`**, **Micro F1 `0.8485`**, **Macro F1 `0.7333`**.)*

### 4. Run Automated Test Suite
Execute the comprehensive test suite covering ingestion, parsing, database models, multi-dataset adapters, hybrid retrieval, verification, and risk scoring:
```bash
python -m pytest tests/ -v
```
*(49 passed, 0 failed, 100% pass rate)*

---

## 10. Programmatic Python API Usage

### End-to-End Contract Audit Workflow
```python
from pathlib import Path
from src.ingestion.extractor import DocumentTextExtractor
from src.extraction.hybrid_extractor import HierarchicalHybridExtractor
from src.evaluation.risk_scorer import DeterministicRiskScorer

# 1. Validate file safety and extract page text
extractor = DocumentTextExtractor()
validation, pages = extractor.extract("path/to/commercial_contract.pdf")
full_text = "\n\n".join(p.text for p in pages)

# 2. Run Hierarchical Hybrid Extraction with Verbatim Verification
audit_extractor = HierarchicalHybridExtractor()
result = audit_extractor.extract(
    contract_text=full_text,
    category_name="Cap on Liability",
    category_description="Monetary ceiling limiting damages for breach",
    source_document_identifier=validation.file_hash_sha256[:12],
)

print(f"Status:      {result.status.value}")
print(f"Value:       {result.extracted_value}")
print(f"Verified:    {result.is_verified}")
print(f"Score:       {result.verification_score}/100")
print(f"Page Number: {result.page_number}")

# 3. Compute Deterministic Risk Score
scorer = DeterministicRiskScorer()
risk_assessment = scorer.score(validation.file_hash_sha256, [result])
print(f"Overall Risk Tier:  {risk_assessment.risk_tier}")
print(f"Overall Score:      {risk_assessment.overall_score}/100")
```

---

## 11. Ethical AI, Privacy & Regulatory Compliance

* **Indian Data Residency**: For customers requiring data localization under India's Digital Personal Data Protection Act (DPDP Act 2023), the architecture supports local database hosting (PostgreSQL on Indian cloud zones) and on-premise LLMs (Llama / Mistral via local Ollama).
* **Zero Untrusted Code Execution**: Contract texts are treated strictly as passive data. Content is sanitized before regex and model ingestion to prevent prompt injection.
* **Assistive AI Boundary**: This system provides automated compliance auditing, risk ranking, and issue spotting. It is an assistive software tool designed to augment legal professionals and does not constitute formal legal advice.

---

## 12. Attribution & Dataset Licenses

* **CUAD v1**: Curated by [The Atticus Project](https://www.atticusprojectai.org/cuad). Annotation labels released under **CC BY 4.0**. Underlying commercial contracts originate from public SEC EDGAR filings.
  * *Citation*: Hendrycks et al., *"CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review"*, NeurIPS 2021.
* **ContractNLI**: Curated by [Stanford NLP Group](https://stanfordnlp.github.io/contract-nli/). Released for non-disclosure agreement research.
  * *Citation*: Koreeda & Manning, *"ContractNLI: A Dataset for Document-level Natural Language Inference for Contracts"*, Findings of EMNLP 2021.
* **ICAT v1**: Curated by [Schematise](https://huggingface.co/datasets/schematise/ICAT-version1). Derived from public Indian court judgments. Annotations released under **CC BY-SA 4.0** (used for reference benchmarking).
