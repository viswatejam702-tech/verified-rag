# VERIFIED RAG — Implementation Roadmap

## Phase 0 — Audit & Baseline (COMPLETE)
- Audited `VTR/verified-rag/` (`core/`, `embed-service/`, `rerank-service/`, `verification-service/`, `next-app/`, `eval/`).
- Verified baseline tests: **28 passed in 4.95s**.
- Authored 5 audit docs under `docs/audit/`.

## Milestone 1 — Evidence, Quantitative Verification & Contradiction Intelligence (NOW)
- `core/evidence_registry.py`: Formal `EvidenceRecord`, tenant-scoped storage, exact offset & version validation, zero fabricated page numbers.
- `core/quantitative_verifier.py`: Numerical value + unit/percentage/currency extraction and condition-aware comparison.
- `core/contradiction_analyzer.py`: Cross-document disagreement classifier (`direct_contradiction`, `conditional_difference`, `scope_or_dataset_difference`, `historical_change`, `agreement`, `insufficient_evidence`) + evidence-linked contradiction matrix.
- `sdk/verified_rag_client.py`: Zero-dependency Python SDK (`VerifiedRAG`) aligned to live `next-app/app/api/*` endpoints.
- `eval/test_evidence_and_contradiction.py`: Full regression test coverage.

## Milestone 2 — Relational Knowledge Graph & Enterprise Connectors (PLANNED)
- Postgres relational entities/relationships with passage-level provenance.
- Incremental connectors (Google Drive, GitHub, Notion, Confluence) with ACL propagation and deletion sync.
