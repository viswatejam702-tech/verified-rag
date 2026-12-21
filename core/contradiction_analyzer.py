"""
Verified RAG — Cross-Document Contradiction & Disagreement Analyzer.

Distinguishes:
  - direct_contradiction
  - conditional_difference
  - scope_or_dataset_difference
  - historical_change
  - agreement
  - insufficient_evidence
Never labels two findings contradictory without checking conditions, datasets, and dates.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from core.nli_verifier import evaluate_pair_nli
from core.quantitative_verifier import verify_quantitative_claim


@dataclass
class SourceFinding:
    source_id: str
    claim_text: str
    evidence_text: str
    evidence_id: Optional[str] = None
    dataset: Optional[str] = None
    condition: Optional[str] = None
    publication_year: Optional[int] = None


def analyze_disagreement(finding_a: SourceFinding, finding_b: SourceFinding) -> Dict[str, Any]:
    """Compares two source findings and classifies their epistemic relationship."""
    if not finding_a.evidence_text.strip() or not finding_b.evidence_text.strip():
        return {
            "relationship": "insufficient_evidence",
            "explanation": "One or both findings lack supporting evidence text.",
            "sources": [finding_a.source_id, finding_b.source_id],
        }

    # Check scope / dataset mismatch first
    if finding_a.dataset and finding_b.dataset and finding_a.dataset.lower() != finding_b.dataset.lower():
        return {
            "relationship": "scope_or_dataset_difference",
            "explanation": f"Findings evaluated on different datasets ({finding_a.dataset} vs {finding_b.dataset}).",
            "sources": [finding_a.source_id, finding_b.source_id],
        }

    # Check explicit condition difference
    if finding_a.condition and finding_b.condition and finding_a.condition.lower() != finding_b.condition.lower():
        return {
            "relationship": "conditional_difference",
            "explanation": f"Findings differ in experimental conditions ({finding_a.condition} vs {finding_b.condition}).",
            "sources": [finding_a.source_id, finding_b.source_id],
        }

    quant = verify_quantitative_claim(finding_a.claim_text, finding_b.claim_text)
    nli = evaluate_pair_nli(finding_a.claim_text, finding_b.claim_text)

    is_conflict = quant["status"] == "contradicted_value" or nli["contradiction"] >= 0.5
    if is_conflict:
        # Check historical progression (>1 year apart)
        if (
            finding_a.publication_year
            and finding_b.publication_year
            and abs(finding_a.publication_year - finding_b.publication_year) >= 2
        ):
            return {
                "relationship": "historical_change",
                "explanation": f"Conflicting findings span {finding_a.publication_year} vs {finding_b.publication_year}; may reflect updated research.",
                "sources": [finding_a.source_id, finding_b.source_id],
                "nli": nli,
                "quantitative": quant,
            }
        return {
            "relationship": "direct_contradiction",
            "explanation": "Claims directly conflict under comparable scope and conditions.",
            "sources": [finding_a.source_id, finding_b.source_id],
            "nli": nli,
            "quantitative": quant,
        }

    if nli["entailment"] >= 0.65 or quant["status"] == "verified_match":
        return {
            "relationship": "agreement",
            "explanation": "Findings are mutually consistent based on available text.",
            "sources": [finding_a.source_id, finding_b.source_id],
            "nli": nli,
            "quantitative": quant,
        }

    return {
        "relationship": "insufficient_evidence",
        "explanation": "Available text does not establish clear agreement or contradiction.",
        "sources": [finding_a.source_id, finding_b.source_id],
        "nli": nli,
        "quantitative": quant,
    }


def build_contradiction_matrix(findings: List[SourceFinding]) -> Dict[str, Any]:
    """Builds a pairwise evidence-linked contradiction matrix."""
    rows: List[Dict[str, Any]] = []
    comparisons: List[Dict[str, Any]] = []

    for f in findings:
        rows.append(
            {
                "source": f.source_id,
                "claim": f.claim_text,
                "evidence_id": f.evidence_id,
                "dataset": f.dataset,
                "condition": f.condition,
                "year": f.publication_year,
            }
        )

    for i in range(len(findings)):
        for j in range(i + 1, len(findings)):
            res = analyze_disagreement(findings[i], findings[j])
            comparisons.append(res)

    return {
        "note": "Distinguishes direct contradictions from dataset, condition, and temporal differences.",
        "sources": rows,
        "comparisons": comparisons,
        "direct_contradiction_count": sum(1 for c in comparisons if c["relationship"] == "direct_contradiction"),
    }
