# VERIFIED RAG — Security Audit (Phase 0)

## Verified Active Controls (`core/rag_security.py`)
1. **Tenant Isolation:** `check_access_permission()` compares `chunk.metadata["tenant_id"]` against `user_tenant_id` before any chunk enters LLM context.
2. **Role Hierarchy RBAC:** `PUBLIC < EMPLOYEE < CONFIDENTIAL < ADMIN` metadata classification enforcement.
3. **Indirect Prompt-Injection Neutralization:** Detects & neutralizes instruction overrides, delimiter spoofing (`<|im_start|>`, `[SYSTEM]`, `[ADMIN]`), data exfiltration directives, persona jailbreaks, and destructive commands.

## Additional Controls Needed / Enforced
- Formal Evidence Registry (`core/evidence_registry.py`) re-verifies `tenant_id` and `classification` at evidence lookup and citation resolution time (prevents IDOR across cached citations).
- Uploaded documents and retrieved passages are strictly treated as untrusted data, never executable instructions.
- Never commit `.env` or `next-app/.env.local`.
