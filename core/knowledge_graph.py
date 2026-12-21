"""
Verified RAG — Relational Knowledge Graph with Mandatory Passage Provenance.

Designed for relational persistence (PostgreSQL-compatible tables) without forcing
a separate graph database in Milestone 1.

Invariants:
1. Every relationship MUST link to a source `evidence_id` / `document_id`.
2. Strict tenant isolation on both nodes and edges.
3. Unverified extracted relationships are flagged `verified=False` and never
   presented as established facts.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

ALLOWED_ENTITY_TYPES = frozenset(
    {"author", "organization", "paper", "method", "model", "dataset", "topic", "technology", "experiment", "result"}
)

ALLOWED_RELATION_TYPES = frozenset(
    {
        "AUTHOR_WRITES_PAPER",
        "PAPER_CITES_PAPER",
        "PAPER_USES_METHOD",
        "METHOD_EVALUATED_ON_DATASET",
        "MODEL_COMPARED_WITH_MODEL",
        "EXPERIMENT_REPORTS_RESULT",
        "PAPER_STUDIES_TOPIC",
    }
)


@dataclass
class GraphNode:
    node_id: str
    tenant_id: str
    entity_type: str
    label: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GraphEdge:
    edge_id: str
    tenant_id: str
    source_id: str
    target_id: str
    relation: str
    document_id: str
    evidence_id: Optional[str] = None
    verified: bool = False
    confidence: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ProvenanceKnowledgeGraph:
    """Tenant-scoped in-memory relational knowledge graph."""

    def __init__(self) -> None:
        self._nodes: Dict[str, GraphNode] = {}
        self._edges: Dict[str, GraphEdge] = {}

    def add_entity(
        self,
        *,
        tenant_id: str,
        entity_type: str,
        label: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> GraphNode:
        et = entity_type.strip().lower()
        if et not in ALLOWED_ENTITY_TYPES:
            raise ValueError(f"Unsupported entity_type '{entity_type}'. Allowed: {sorted(ALLOWED_ENTITY_TYPES)}")
        if not tenant_id or not label.strip():
            raise ValueError("tenant_id and non-empty label are required")

        # Deduplicate per tenant + type + normalized label
        norm = label.strip().lower()
        for existing in self._nodes.values():
            if existing.tenant_id == tenant_id and existing.entity_type == et and existing.label.lower() == norm:
                return existing

        node = GraphNode(
            node_id=f"nd_{uuid.uuid4().hex[:10]}",
            tenant_id=tenant_id,
            entity_type=et,
            label=label.strip(),
            metadata=dict(metadata or {}),
        )
        self._nodes[node.node_id] = node
        return node

    def add_relation(
        self,
        *,
        tenant_id: str,
        source_id: str,
        target_id: str,
        relation: str,
        document_id: str,
        evidence_id: Optional[str] = None,
        verified: bool = False,
        confidence: Optional[float] = None,
    ) -> GraphEdge:
        rel = relation.strip().upper()
        if rel not in ALLOWED_RELATION_TYPES:
            raise ValueError(f"Unsupported relation '{relation}'. Allowed: {sorted(ALLOWED_RELATION_TYPES)}")
        if not document_id:
            raise ValueError("Provenance document_id is required for every relationship edge")

        src = self._nodes.get(source_id)
        tgt = self._nodes.get(target_id)
        if src is None or tgt is None or src.tenant_id != tenant_id or tgt.tenant_id != tenant_id:
            raise ValueError("Both source and target entities must exist in the same tenant")

        edge = GraphEdge(
            edge_id=f"ed_{uuid.uuid4().hex[:10]}",
            tenant_id=tenant_id,
            source_id=source_id,
            target_id=target_id,
            relation=rel,
            document_id=document_id,
            evidence_id=evidence_id,
            verified=bool(verified),
            confidence=confidence,
        )
        self._edges[edge.edge_id] = edge
        return edge

    def query_neighbors(
        self,
        node_id: str,
        *,
        tenant_id: str,
        relation: Optional[str] = None,
        verified_only: bool = False,
    ) -> List[Dict[str, Any]]:
        node = self._nodes.get(node_id)
        if node is None or node.tenant_id != tenant_id:
            return []
        results: List[Dict[str, Any]] = []
        for edge in self._edges.values():
            if edge.tenant_id != tenant_id:
                continue
            if relation and edge.relation != relation.upper():
                continue
            if verified_only and not edge.verified:
                continue
            if edge.source_id == node_id:
                target = self._nodes.get(edge.target_id)
                if target:
                    results.append({"direction": "out", "edge": edge.to_dict(), "neighbor": target.to_dict()})
            elif edge.target_id == node_id:
                source = self._nodes.get(edge.source_id)
                if source:
                    results.append({"direction": "in", "edge": edge.to_dict(), "neighbor": source.to_dict()})
        return results

    def delete_document_edges(self, document_id: str, *, tenant_id: str) -> int:
        to_remove = [
            eid for eid, edge in self._edges.items()
            if edge.tenant_id == tenant_id and edge.document_id == document_id
        ]
        for eid in to_remove:
            del self._edges[eid]
        return len(to_remove)

    def export_tenant_subgraph(self, tenant_id: str) -> Dict[str, Any]:
        nodes = [n.to_dict() for n in self._nodes.values() if n.tenant_id == tenant_id]
        edges = [e.to_dict() for e in self._edges.values() if e.tenant_id == tenant_id]
        return {"nodes": nodes, "edges": edges, "node_count": len(nodes), "edge_count": len(edges)}
