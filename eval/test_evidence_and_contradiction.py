"""Tests for Evidence Registry, Quantitative Verifier, Contradiction Analyzer & Python SDK."""

from __future__ import annotations

from core.contradiction_analyzer import SourceFinding, analyze_disagreement, build_contradiction_matrix
from core.evidence_registry import EvidenceRegistry
from core.knowledge_graph import ProvenanceKnowledgeGraph
from core.quantitative_verifier import verify_quantitative_claim
from sdk.verified_rag_client import VerifiedRAG


def test_evidence_registry_tenant_isolation_and_deletion():
    reg = EvidenceRegistry()
    rec = reg.register(
        document_id="doc_1",
        document_version="v2",
        tenant_id="tenant_a",
        text="The proposed architecture reduced latency by 35% on benchmark X.",
        page=12,
        section="Results",
        start_offset=10,
        end_offset=74,
        retrieval_method="hybrid_rrf",
        retrieval_rank=1,
        rerank_score=0.91,
    )

    assert reg.get(rec.evidence_id, tenant_id="tenant_a") is not None
    assert reg.get(rec.evidence_id, tenant_id="tenant_b") is None

    ok = reg.validate_citation(
        rec.evidence_id,
        tenant_id="tenant_a",
        expected_document_id="doc_1",
        expected_version="v2",
        snippet="reduced latency by 35%",
    )
    assert ok["valid"] is True
    assert ok["page_traceable"] is True
    assert ok["offset_traceable"] is True

    denied = reg.validate_citation(rec.evidence_id, tenant_id="tenant_b")
    assert denied["valid"] is False
    assert denied["reason"] == "tenant_access_denied"

    missing_snippet = reg.validate_citation(rec.evidence_id, tenant_id="tenant_a", snippet="reduced latency by 90%")
    assert missing_snippet["valid"] is False

    deleted = reg.delete_by_document("doc_1", tenant_id="tenant_a")
    assert deleted == 1
    assert reg.get(rec.evidence_id, tenant_id="tenant_a") is None


def test_quantitative_verifier_handles_match_conflict_and_conditions():
    assert verify_quantitative_claim("Latency fell by 35%.", "Measured latency dropped 35%.")["status"] == "verified_match"
    assert verify_quantitative_claim("Latency fell by 35%.", "Latency fell by 12%.")["status"] == "contradicted_value"
    assert verify_quantitative_claim("Cost was $100.", "Cost was ₹100.")["status"] == "inconclusive_different_units"
    assert (
        verify_quantitative_claim("Latency fell by 35%.", "Latency fell by 12%.", same_condition=False)["status"]
        == "conditional_not_comparable"
    )


def test_contradiction_analyzer_distinguishes_causes():
    # Different datasets -> scope_or_dataset_difference
    fa = SourceFinding("Paper A", "Accuracy improved by 15%", "Evidence A", dataset="MNIST", publication_year=2024)
    fb = SourceFinding("Paper B", "Accuracy improved by 2%", "Evidence B", dataset="ImageNet", publication_year=2024)
    assert analyze_disagreement(fa, fb)["relationship"] == "scope_or_dataset_difference"

    # Different conditions -> conditional_difference
    fc = SourceFinding("Paper C", "Latency fell by 35%", "Evidence C", condition="GPU", publication_year=2024)
    fd = SourceFinding("Paper D", "Latency fell by 5%", "Evidence D", condition="CPU", publication_year=2024)
    assert analyze_disagreement(fc, fd)["relationship"] == "conditional_difference"

    # Years apart -> historical_change
    fe = SourceFinding("Paper E", "Latency fell by 35%", "Evidence E", publication_year=2021)
    ff = SourceFinding("Paper F", "Latency fell by 10%", "Evidence F", publication_year=2025)
    assert analyze_disagreement(fe, ff)["relationship"] == "historical_change"

    # Same scope/year -> direct_contradiction
    fg = SourceFinding("Paper G", "Latency fell by 35%", "Evidence G", publication_year=2024)
    fh = SourceFinding("Paper H", "Latency fell by 10%", "Evidence H", publication_year=2024)
    matrix = build_contradiction_matrix([fg, fh])
    assert matrix["direct_contradiction_count"] == 1


def test_sdk_client_interface():
    client = VerifiedRAG(base_url="https://example.com", api_key="test")
    assert callable(client.health)
    assert callable(client.ingest)
    assert callable(client.retrieve)
    assert callable(client.ask)
    assert callable(client.verify)


def test_knowledge_graph_provenance_isolation_and_deletion():
    kg = ProvenanceKnowledgeGraph()
    paper = kg.add_entity(tenant_id="t1", entity_type="paper", label="Verified RAG 2026")
    method = kg.add_entity(tenant_id="t1", entity_type="method", label="Hybrid RRF")
    edge = kg.add_relation(
        tenant_id="t1",
        source_id=paper.node_id,
        target_id=method.node_id,
        relation="PAPER_USES_METHOD",
        document_id="doc_paper_1",
        evidence_id="ev_001",
        verified=False,
    )
    assert edge.verified is False
    assert len(kg.query_neighbors(paper.node_id, tenant_id="t1")) == 1
    assert len(kg.query_neighbors(paper.node_id, tenant_id="t1", verified_only=True)) == 0
    assert len(kg.query_neighbors(paper.node_id, tenant_id="t2")) == 0
    assert kg.delete_document_edges("doc_paper_1", tenant_id="t1") == 1
    assert len(kg.query_neighbors(paper.node_id, tenant_id="t1")) == 0
