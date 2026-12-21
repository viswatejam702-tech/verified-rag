"""
Verified RAG — Formal Evidence Registry & Citation Traceability Engine.

Guarantees:
1. Every evidence record preserves exact provenance (document_id, version, page, section, offsets).
2. Zero fabricated page numbers or missing source references (`page=None` if unknown).
3. Tenant-isolated access check at citation resolution time (prevents cross-tenant IDOR).
4. Deletion propagation removes derived evidence records cleanly.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


@dataclass
class EvidenceRecord:
    evidence_id: str
    document_id: str
    document_version: str
    tenant_id: str
    text: str
    page: Optional[int] = None
    section: Optional[str] = None
    start_offset: Optional[int] = None
    end_offset: Optional[int] = None
    retrieval_method: str = "hybrid"
    retrieval_rank: int = 0
    rerank_score: Optional[float] = None
    source_credibility: Optional[str] = None
    classification: str = "public"
    content_sha256: str = ""
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class EvidenceRegistry:
    """In-memory tenant-scoped Evidence Registry (interface compatible with Postgres backing)."""

    def __init__(self) -> None:
        self._records: Dict[str, EvidenceRecord] = {}

    def register(
        self,
        *,
        document_id: str,
        document_version: str,
        tenant_id: str,
        text: str,
        page: Optional[int] = None,
        section: Optional[str] = None,
        start_offset: Optional[int] = None,
        end_offset: Optional[int] = None,
        retrieval_method: str = "hybrid",
        retrieval_rank: int = 0,
        rerank_score: Optional[float] = None,
        source_credibility: Optional[str] = None,
        classification: str = "public",
    ) -> EvidenceRecord:
        if not document_id or not tenant_id:
            raise ValueError("document_id and tenant_id are required")
        if start_offset is not None and end_offset is not None and end_offset < start_offset:
            raise ValueError("end_offset cannot precede start_offset")

        ev_id = f"ev_{uuid.uuid4().hex[:12]}"
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        record = EvidenceRecord(
            evidence_id=ev_id,
            document_id=document_id,
            document_version=document_version,
            tenant_id=tenant_id,
            text=text,
            page=page,
            section=section,
            start_offset=start_offset,
            end_offset=end_offset,
            retrieval_method=retrieval_method,
            retrieval_rank=retrieval_rank,
            rerank_score=rerank_score,
            source_credibility=source_credibility,
            classification=classification.lower(),
            content_sha256=digest,
        )
        self._records[ev_id] = record
        return record

    def get(self, evidence_id: str, *, tenant_id: str) -> Optional[EvidenceRecord]:
        rec = self._records.get(evidence_id)
        if rec is None or rec.tenant_id != tenant_id:
            return None
        return rec

    def validate_citation(
        self,
        evidence_id: str,
        *,
        tenant_id: str,
        expected_document_id: Optional[str] = None,
        expected_version: Optional[str] = None,
        snippet: Optional[str] = None,
    ) -> Dict[str, Any]:
        rec = self._records.get(evidence_id)
        if rec is None:
            return {"valid": False, "reason": "evidence_not_found"}
        if rec.tenant_id != tenant_id:
            return {"valid": False, "reason": "tenant_access_denied"}
        if expected_document_id and rec.document_id != expected_document_id:
            return {"valid": False, "reason": "document_id_mismatch"}
        if expected_version and rec.document_version != expected_version:
            return {"valid": False, "reason": "document_version_mismatch"}
        if snippet and snippet.strip().lower() not in rec.text.lower():
            return {"valid": False, "reason": "supporting_text_not_found"}
        return {
            "valid": True,
            "evidence_id": rec.evidence_id,
            "document_id": rec.document_id,
            "document_version": rec.document_version,
            "page": rec.page,
            "page_traceable": rec.page is not None,
            "section": rec.section,
            "offset_traceable": rec.start_offset is not None and rec.end_offset is not None,
        }

    def delete_by_document(self, document_id: str, *, tenant_id: str) -> int:
        to_delete = [
            eid for eid, rec in self._records.items()
            if rec.document_id == document_id and rec.tenant_id == tenant_id
        ]
        for eid in to_delete:
            del self._records[eid]
        return len(to_delete)

    def list_for_tenant(self, tenant_id: str, *, document_id: Optional[str] = None) -> List[EvidenceRecord]:
        return [
            rec for rec in self._records.values()
            if rec.tenant_id == tenant_id and (document_id is None or rec.document_id == document_id)
        ]
