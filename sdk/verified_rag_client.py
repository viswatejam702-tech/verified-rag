"""
Verified RAG — Zero-Dependency Python SDK (`VerifiedRAG`).
Targets the real `next-app/app/api/*` endpoints with strict error normalization.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import httpx


class VerifiedRAGError(RuntimeError):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"VerifiedRAG HTTP {status_code}: {message}")
        self.status_code = status_code
        self.message = message


class VerifiedRAG:
    def __init__(
        self,
        base_url: str = "http://localhost:3000",
        api_key: Optional[str] = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._timeout = timeout_s

    def _headers(self) -> Dict[str, str]:
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _request(self, method: str, path: str, json_body: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        with httpx.Client(timeout=self._timeout) as client:
            resp = client.request(method, f"{self.base_url}{path}", headers=self._headers(), json=json_body)
            if resp.status_code >= 400:
                raise VerifiedRAGError(resp.status_code, resp.text[:300])
            return resp.json()

    def health(self) -> Dict[str, Any]:
        return self._request("GET", "/api/health")

    def ingest(self, *, title: str, content: str, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self._request("POST", "/api/ingest", {"title": title, "content": content, "metadata": metadata or {}})

    def retrieve(self, query: str, *, top_k: int = 5) -> Dict[str, Any]:
        return self._request("POST", "/api/retrieve", {"query": query, "top_k": top_k})

    def ask(self, question: str, *, mode: str = "verified") -> Dict[str, Any]:
        return self._request("POST", "/api/generate", {"query": question, "mode": mode})

    def verify(self, answer: str, evidence_passages: List[str]) -> Dict[str, Any]:
        return self._request("POST", "/api/verify", {"answer": answer, "passages": evidence_passages})

    def run_eval(self) -> Dict[str, Any]:
        return self._request("GET", "/api/eval")
