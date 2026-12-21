"""
Verified RAG — Condition-Aware Quantitative Claim Verifier.

Extracts numbers, percentages, currencies, and units from claims and evidence.
Prevents false contradictions when values are measured under different units,
currencies, or explicitly stated conditions.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

_QUANTITY_RE = re.compile(
    r"(?P<currency>[$₹€£])?\s*(?P<value>-?\d+(?:,\d{3})*(?:\.\d+)?)\s*(?P<unit>%|percent|ms|s|sec|seconds|mb|gb|tb|tokens/s|k|m|b|x|c|°c|kelvin|mk|nm)?\b",
    re.IGNORECASE,
)


@dataclass
class Quantity:
    value: float
    unit: str
    currency: str
    raw: str


def extract_quantities(text: str) -> List[Quantity]:
    out: List[Quantity] = []
    for m in _QUANTITY_RE.finditer(text or ""):
        raw_val = m.group("value").replace(",", "")
        try:
            val = float(raw_val)
        except ValueError:
            continue
        unit = (m.group("unit") or "").lower()
        if unit == "percent":
            unit = "%"
        currency = m.group("currency") or ""
        out.append(Quantity(value=val, unit=unit, currency=currency, raw=m.group(0).strip()))
    return out


def verify_quantitative_claim(
    claim_text: str,
    evidence_text: str,
    *,
    relative_tolerance: float = 0.02,
    same_condition: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Compares numerical quantities in a claim against evidence.
    Returns explicit epistemic verdicts:
      - verified_match
      - contradicted_value
      - inconclusive_different_units
      - conditional_not_comparable
      - no_numeric_claim
      - insufficient_evidence
    """
    c_qs = extract_quantities(claim_text)
    e_qs = extract_quantities(evidence_text)

    if not c_qs:
        return {"status": "no_numeric_claim", "claim_quantities": [], "evidence_quantities": [asdict(q) for q in e_qs]}
    if not e_qs:
        return {"status": "insufficient_evidence", "claim_quantities": [asdict(q) for q in c_qs], "evidence_quantities": []}

    if same_condition is False:
        return {
            "status": "conditional_not_comparable",
            "reason": "Measurement conditions differ; values cannot be declared contradictory.",
            "claim_quantities": [asdict(q) for q in c_qs],
            "evidence_quantities": [asdict(q) for q in e_qs],
        }

    comparable_found = False
    for cq in c_qs:
        for eq in e_qs:
            if cq.unit == eq.unit and cq.currency == eq.currency:
                comparable_found = True
                denom = max(abs(eq.value), 1e-9)
                if abs(cq.value - eq.value) / denom <= relative_tolerance:
                    return {
                        "status": "verified_match",
                        "matched_claim": asdict(cq),
                        "matched_evidence": asdict(eq),
                    }

    if not comparable_found:
        return {
            "status": "inconclusive_different_units",
            "reason": "Claim and evidence use incompatible units or currencies.",
            "claim_quantities": [asdict(q) for q in c_qs],
            "evidence_quantities": [asdict(q) for q in e_qs],
        }

    return {
        "status": "contradicted_value",
        "claim_quantities": [asdict(q) for q in c_qs],
        "evidence_quantities": [asdict(q) for q in e_qs],
    }
