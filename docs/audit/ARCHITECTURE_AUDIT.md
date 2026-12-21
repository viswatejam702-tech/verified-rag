# VERIFIED RAG — Architecture Audit (Phase 0)

**Date:** 2026-12-21  
**Repository:** `VTR/verified-rag/`  
**Baseline Tests:** `python -m pytest eval -q` → **28 passed in 4.95s**

## Verified Existing Architecture
| Component | Implementation | Status |
| --- | --- | --- |
| Embedding Service (`:8001`) | `embed-service/app/main.py` (`all-MiniLM-L6-v2`, 384-dim) | **Implemented** (Docker/FastAPI) |
| Rerank Service (`:8002`) | `rerank-service/app/main.py` (`ms-marco-MiniLM-L-6-v2`) | **Implemented** (Docker/FastAPI) |
| Verification Service (`:8003`) | `verification-service/app/main.py` (`nli-deberta-v3-base`) | **Implemented** (Docker/FastAPI) |
| Core Ingestion & Chunking | `core/ingestion.py` | **Implemented & Tested** |
| Core Hybrid Retrieval (Dense + BM25 + RRF) | `core/retrieval.py` | **Implemented & Tested** |
| Core Claim Extractor | `core/claim_extractor.py` | **Implemented & Tested** |
| Core NLI Verifier (5-way) | `core/nli_verifier.py` | **Implemented & Tested** |
| Core Citation Verifier | `core/citation_verifier.py` | **Implemented & Tested** |
| Core RAG Security (RBAC + Injection Guard) | `core/rag_security.py` | **Implemented & Tested** |
| Lewis RAG (NeurIPS 2020) | `core/lewis_rag.py` | **Implemented & Tested** |
| Web App & API Gateway | `next-app/` (`api/{health,ingest,retrieve,generate,verify,eval,lewis-rag,models/compare}`) | **Implemented** |
| Evidence Registry | Missing formal module | **Adding `core/evidence_registry.py`** |
| Quantitative Claim Verifier | Missing dedicated unit/condition checker | **Adding `core/quantitative_verifier.py`** |
| Contradiction Analyzer | Missing dedicated cross-doc matrix | **Adding `core/contradiction_analyzer.py`** |
| Python SDK (`VerifiedRAG`) | Missing dedicated client SDK | **Adding `sdk/verified_rag_client.py`** |

## Key Epistemic Invariant
An NLI classifier estimates entailment/contradiction relative to retrieved passages — it does **not** prove real-world factual truth. Source credibility, methodological conditions, temporal freshness, and numerical units are tracked explicitly.
