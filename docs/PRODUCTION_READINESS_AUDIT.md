# Verified RAG Production Readiness Audit

**Repository:** `verified-rag` (`VTR/verified-rag`)  
**Product boundary:** Independent open-source document & web research verification platform. Does not depend on VISHVION services.

## Confirmed Source-Backed Findings & Repairs

| # | Severity | File / Symbol | Finding | Fix Applied |
|---|----------|---------------|---------|-------------|
| 1 | **CRITICAL** | `next-app/app/lib/supabase.ts` line 5 | Service-role key fell back silently to `NEXT_PUBLIC_SUPABASE_ANON_KEY`, conflating privileged server access with anon access. | Split `supabasePublic` (anon-only) and `supabaseServer` (service-role-only, server-side check, returns `null` if missing — fails closed). |
| 2 | **HIGH** | Missing auth gate on Next.js app | Dashboard opened directly with no Sign In / Create Account / Google Sign-In authorization. | Added independent `next-app/app/lib/auth.ts` (PBKDF2-SHA256 + HMAC-SHA256 + verified Google ID token check), `/api/auth/*` routes, and global `AuthGateAndAutopilot` overlay in `layout.tsx`. |
| 3 | **HIGH** | Missing SSRF-safe web research route | No `/api/research/query` endpoint with private-IP/SSRF rejection and honest unconfigured SearXNG fallback. | Added `next-app/app/api/research/query/route.ts` blocking `file://`, `localhost`, loopback, private, and link-local IPs; queries `SEARXNG_BASE_URL` JSON when configured and returns zero fabricated citations otherwise. |
| 4 | **MEDIUM** | Missing Autopilot Agent drawer | Users had no single friendly entry point interconnecting web search, query planning, and verification status. | Added floating `Autopilot Agent` drawer in `AuthGateAndAutopilot.tsx` with 1-click example prompts and collapsible raw JSON details. |
