# VERIFIED RAG — Data Pipeline Audit (Phase 0)

- **Ingestion:** `core/ingestion.py` handles structured chunking and metadata tagging (`tenant_id`, `classification`, `page_number`).
- **Measured Baseline Benchmark (`eval/results/benchmark_report.json`):**
  - `total_queries`: `8`
  - `avg_faithfulness`: `0.8125`
  - `hallucination_detection_rate`: `0.875`
  - `avg_latency_ms`: `6075.86`
  - **Honest limitation:** Small 8-query smoke benchmark; larger human-annotated golden datasets are required before generalizing retrieval or verification precision.
- **Preservation:** All existing seed data (`seed-data/`), benchmark artifacts (`eval/results/benchmark_report.json`), and `schema.sql` remain intact.
