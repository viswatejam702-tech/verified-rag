# VERIFIED RAG — Retrieval Audit (Phase 0)

- `core/retrieval.py` implements four explicit modes: `DENSE`, `BM25` (Okapi BM25, `k1=1.5`, `b=0.75`), `HYBRID_RRF` (`rrf_k=60`), and `HYBRID_RERANKED`.
- **Gap identified:** No standalone Evidence Registry storing immutable character offsets (`start_offset`, `end_offset`), `document_version`, and retrieval provenance independently of LLM generation. Adding `core/evidence_registry.py` resolves this cleanly.
- **Note on similarity vs truth:** Vector similarity and BM25 scores measure lexical/semantic overlap, not factual validity.
