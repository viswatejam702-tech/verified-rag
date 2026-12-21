# VERIFIED RAG — Feature Inventory (Phase 0)

| Feature | Status | Location | Verification |
| --- | --- | --- | --- |
| Document Ingestion & Chunking | **Implemented & Tested** | `core/ingestion.py` | `eval/test_verified_rag_advanced.py` |
| Hybrid Retrieval (Dense + BM25 + RRF + Rerank) | **Implemented & Tested** | `core/retrieval.py`, `core/retrieval_eval.py` | `eval/` baseline (`28 passed`) |
| Atomic Claim Decomposition | **Implemented & Tested** | `core/claim_extractor.py` | `eval/` baseline |
| 5-Way NLI Verification | **Implemented & Tested** | `core/nli_verifier.py` | `eval/` baseline |
| Citation Integrity Auditing | **Implemented & Tested** | `core/citation_verifier.py` | `eval/` baseline |
| Indirect Prompt-Injection & RBAC Guard | **Implemented & Tested** | `core/rag_security.py` | `eval/` baseline |
| Lewis RAG (MIPS + Marginalization) | **Implemented & Tested** | `core/lewis_rag.py` | `eval/test_lewis_rag.py` |
| Enterprise Model Gateway Compare | **Implemented & Tested** | `next-app/app/api/models/compare/route.ts` | `eval/test_model_gateway.py` |
| Formal Evidence Registry | **Planned → Implementing** | `core/evidence_registry.py` | New pytest suite |
| Quantitative Claim Verifier | **Planned → Implementing** | `core/quantitative_verifier.py` | New pytest suite |
| Contradiction Matrix Analyzer | **Planned → Implementing** | `core/contradiction_analyzer.py` | New pytest suite |
| Python SDK (`VerifiedRAG`) | **Planned → Implementing** | `sdk/verified_rag_client.py` | New pytest suite |
| Knowledge Graph (Postgres Relational) | **Planned** | Next milestone | Interface documented |
| External Enterprise Connectors (GDrive/Notion/Confluence) | **Planned** | Next milestone | Auth propagation design required |
