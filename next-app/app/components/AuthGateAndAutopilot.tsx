'use client';

import React, { useEffect, useRef, useState } from 'react';
import Link from 'next/link';
import { usePathname } from 'next/navigation';

interface AuthConfig {
  google_enabled: boolean;
  google_client_id: string | null;
  turnstile_enabled: boolean;
  turnstile_site_key: string | null;
  terms_version: string;
}

export default function AuthGateAndAutopilot() {
  const pathname = usePathname();
  const isLegalRoute = pathname === '/terms' || pathname === '/privacy';

  const [authed, setAuthed] = useState(false);
  const [checkingSession, setCheckingSession] = useState(true);
  const [mode, setMode] = useState<'login' | 'register'>('login');
  const [username, setUsername] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [consentAccepted, setConsentAccepted] = useState(false);
  const [err, setErr] = useState('');
  const [googleHint, setGoogleHint] = useState('');
  const [userLabel, setUserLabel] = useState('');
  const [userRole, setUserRole] = useState('researcher');
  const [authCfg, setAuthCfg] = useState<AuthConfig | null>(null);
  const [turnstileToken, setTurnstileToken] = useState('');
  const turnstileRef = useRef<HTMLDivElement | null>(null);

  const [openAP, setOpenAP] = useState(false);
  const [apQuery, setApQuery] = useState('');
  const [apSummary, setApSummary] = useState('');
  const [apJson, setApJson] = useState('');
  const [apBusy, setApBusy] = useState(false);

  useEffect(() => {
    let active = true;
    async function init() {
      try {
        const cfgRes = await fetch('/api/auth/config');
        if (cfgRes.ok && active) {
          const cfg = (await cfgRes.json()) as AuthConfig;
          setAuthCfg(cfg);
        }
      } catch {
        // leave cfg null
      }

      try {
        const tok = sessionStorage.getItem('vrag_auth_token') || '';
        const meRes = await fetch('/api/auth/me', {
          headers: tok ? { Authorization: `Bearer ${tok}` } : {},
        });
        if (meRes.ok && active) {
          const me = await meRes.json();
          setAuthed(true);
          setUserLabel(me.email || '');
          setUserRole(me.role || 'researcher');
        } else if (active) {
          sessionStorage.removeItem('vrag_auth_token');
          sessionStorage.removeItem('vrag_auth_user');
          setAuthed(false);
        }
      } catch {
        if (active) setAuthed(false);
      } finally {
        if (active) setCheckingSession(false);
      }
    }
    init();
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!authCfg?.turnstile_enabled || !authCfg.turnstile_site_key || authed || isLegalRoute) return;
    const win = window as any;
    const renderWidget = () => {
      if (win.turnstile && turnstileRef.current && turnstileRef.current.childElementCount === 0) {
        win.turnstile.render(turnstileRef.current, {
          sitekey: authCfg.turnstile_site_key,
          theme: 'dark',
          callback: (token: string) => setTurnstileToken(token),
          'expired-callback': () => setTurnstileToken(''),
        });
      }
    };
    if (win.turnstile) {
      renderWidget();
      return;
    }
    const existing = document.querySelector('script[data-turnstile]');
    if (existing) {
      existing.addEventListener('load', renderWidget);
      return;
    }
    const s = document.createElement('script');
    s.src = 'https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit';
    s.async = true;
    s.defer = true;
    s.dataset.turnstile = '1';
    s.onload = renderWidget;
    document.head.appendChild(s);
  }, [authCfg, authed, isLegalRoute]);

  async function submitAuth(e: React.FormEvent) {
    e.preventDefault();
    setErr('');
    if (mode === 'register' && !consentAccepted) {
      setErr('Please accept the Terms & Conditions and Privacy Policy to create an account.');
      return;
    }
    if (authCfg?.turnstile_enabled && !turnstileToken) {
      setErr('Please complete the human verification check.');
      return;
    }
    const url = mode === 'register' ? '/api/auth/register' : '/api/auth/login';
    const payload =
      mode === 'register'
        ? { username, email, password, consent_accepted: consentAccepted, turnstile_token: turnstileToken }
        : { account: email, password, turnstile_token: turnstileToken };
    try {
      const res = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || `Auth failed (${res.status})`);
      sessionStorage.setItem('vrag_auth_token', data.token || '');
      sessionStorage.setItem('vrag_auth_user', data.email || email);
      setUserLabel(data.email || email);
      setUserRole(data.role || 'researcher');
      setAuthed(true);
    } catch (ex: any) {
      setErr(ex?.message || 'Authentication error');
    }
  }

  async function triggerGoogle() {
    setGoogleHint('');
    setErr('');
    if (!consentAccepted) {
      setErr('Please check the Terms & Conditions and Privacy Policy box before continuing with Google.');
      return;
    }
    try {
      const cfg = authCfg ?? (await (await fetch('/api/auth/config')).json());
      if (!cfg.google_enabled || !cfg.google_client_id) {
        setGoogleHint(
          'Google Client ID missing: set VERIFIED_RAG_GOOGLE_CLIENT_ID in .env / hosting environment variables.'
        );
        return;
      }
      const win = window as any;
      if (!win.google?.accounts?.id) {
        const s = document.createElement('script');
        s.src = 'https://accounts.google.com/gsi/client';
        s.async = true;
        s.onload = () => triggerGoogle();
        document.head.appendChild(s);
        return;
      }
      win.google.accounts.id.initialize({
        client_id: cfg.google_client_id,
        callback: async (resp: any) => {
          const r = await fetch('/api/auth/google', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ id_token: resp.credential, consent_accepted: true }),
          });
          const d = await r.json();
          if (!r.ok) {
            setGoogleHint(d.detail || 'Google Sign-In failed');
            return;
          }
          sessionStorage.setItem('vrag_auth_token', d.token || '');
          sessionStorage.setItem('vrag_auth_user', d.email || '');
          setUserLabel(d.email || '');
          setUserRole(d.role || 'researcher');
          setAuthed(true);
        },
      });
      win.google.accounts.id.prompt();
    } catch (ex: any) {
      setGoogleHint(`Google Sign-In check failed: ${ex?.message || 'error'}`);
    }
  }

  async function logout() {
    try {
      await fetch('/api/auth/logout', { method: 'POST' });
    } catch {
      // still clear client state
    }
    sessionStorage.removeItem('vrag_auth_token');
    sessionStorage.removeItem('vrag_auth_user');
    setAuthed(false);
    setUserLabel('');
    setConsentAccepted(false);
  }

  async function runAutopilot(e: React.FormEvent) {
    e.preventDefault();
    if (!apQuery.trim()) return;
    setApBusy(true);
    setApSummary('Searching web evidence (SSRF-safe)...');
    try {
      const tok = sessionStorage.getItem('vrag_auth_token') || '';
      const res = await fetch('/api/research/query', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...(tok ? { Authorization: `Bearer ${tok}` } : {}),
        },
        body: JSON.stringify({ query: apQuery.trim(), max_results: 5 }),
      });
      const data = await res.json();
      setApSummary(
        `Status: ${data.evidence_status} • Sources: ${(data.citations || []).length} • ${data.limitations || ''}`
      );
      setApJson(JSON.stringify(data, null, 2));
    } catch (ex: any) {
      setApSummary(`Search failed: ${ex?.message || 'error'}`);
    } finally {
      setApBusy(false);
    }
  }

  if (isLegalRoute) return null;

  return (
    <>
      {!checkingSession && !authed && (
        <div
          style={{
            position: 'fixed',
            inset: 0,
            zIndex: 9999,
            background: 'rgba(7,9,14,0.97)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            padding: 16,
          }}
        >
          <div
            style={{
              width: '100%',
              maxWidth: 440,
              background: '#0F141E',
              border: '1px solid #1E293B',
              borderRadius: 14,
              padding: 24,
              display: 'grid',
              gap: 12,
              color: '#F1F5F9',
            }}
          >
            <div>
              <div
                style={{
                  fontSize: 10,
                  letterSpacing: '0.16em',
                  color: '#38BDF8',
                  fontFamily: 'monospace',
                  textTransform: 'uppercase',
                }}
              >
                Verified RAG · Security Gate
              </div>
              <div style={{ fontSize: 19, fontWeight: 700 }}>Sign In to Verified RAG</div>
              <div style={{ fontSize: 11, color: '#94A3B8' }}>
                PBKDF2-SHA256 · HMAC HttpOnly Session · Role-Based Access Control
              </div>
            </div>

            <div style={{ display: 'flex', gap: 8 }}>
              <button
                type="button"
                onClick={() => {
                  setMode('login');
                  setErr('');
                }}
                style={{
                  flex: 1,
                  padding: 8,
                  borderRadius: 8,
                  border: 'none',
                  fontWeight: 700,
                  cursor: 'pointer',
                  background: mode === 'login' ? '#38BDF8' : '#1E293B',
                  color: mode === 'login' ? '#07090E' : '#F1F5F9',
                }}
              >
                Sign In
              </button>
              <button
                type="button"
                onClick={() => {
                  setMode('register');
                  setErr('');
                }}
                style={{
                  flex: 1,
                  padding: 8,
                  borderRadius: 8,
                  border: 'none',
                  fontWeight: 700,
                  cursor: 'pointer',
                  background: mode === 'register' ? '#38BDF8' : '#1E293B',
                  color: mode === 'register' ? '#07090E' : '#F1F5F9',
                }}
              >
                Create Account
              </button>
            </div>

            {err && <div style={{ color: '#FCA5A5', fontSize: 12 }}>{err}</div>}

            <form onSubmit={submitAuth} style={{ display: 'grid', gap: 10 }}>
              {mode === 'register' && (
                <input
                  value={username}
                  onChange={(e) => setUsername(e.target.value)}
                  required
                  placeholder="Username (min 3 chars)"
                  style={{
                    background: '#07090E',
                    color: '#F1F5F9',
                    border: '1px solid #334155',
                    borderRadius: 8,
                    padding: 10,
                  }}
                />
              )}
              <input
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                required
                placeholder="Email or username"
                style={{
                  background: '#07090E',
                  color: '#F1F5F9',
                  border: '1px solid #334155',
                  borderRadius: 8,
                  padding: 10,
                }}
              />
              <input
                type="password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                required
                minLength={mode === 'register' ? 8 : 6}
                placeholder="Password (min 8 for signup)"
                style={{
                  background: '#07090E',
                  color: '#F1F5F9',
                  border: '1px solid #334155',
                  borderRadius: 8,
                  padding: 10,
                }}
              />

              {authCfg?.turnstile_enabled && (
                <div ref={turnstileRef} style={{ display: 'flex', justifyContent: 'center' }} />
              )}

              <label
                style={{
                  display: 'flex',
                  alignItems: 'flex-start',
                  gap: 8,
                  fontSize: 11,
                  color: '#CBD5E1',
                  lineHeight: 1.45,
                  cursor: 'pointer',
                }}
              >
                <input
                  type="checkbox"
                  checked={consentAccepted}
                  onChange={(e) => setConsentAccepted(e.target.checked)}
                  style={{ marginTop: 2, accentColor: '#38BDF8' }}
                />
                <span>
                  I agree to the{' '}
                  <Link href="/terms" style={{ color: '#38BDF8', textDecoration: 'underline' }}>
                    Terms &amp; Conditions
                  </Link>{' '}
                  and{' '}
                  <Link href="/privacy" style={{ color: '#38BDF8', textDecoration: 'underline' }}>
                    Privacy Policy
                  </Link>{' '}
                  (v{authCfg?.terms_version || '2027-01-01'}) and consent to session &amp; audit processing.
                </span>
              </label>

              <button
                type="submit"
                disabled={mode === 'register' && !consentAccepted}
                style={{
                  padding: 10,
                  borderRadius: 8,
                  border: 'none',
                  fontWeight: 800,
                  cursor: mode === 'register' && !consentAccepted ? 'not-allowed' : 'pointer',
                  background: mode === 'register' && !consentAccepted ? '#334155' : '#38BDF8',
                  color: mode === 'register' && !consentAccepted ? '#94A3B8' : '#07090E',
                }}
              >
                {mode === 'register' ? 'Create Account & Enter' : 'Sign In to Dashboard'}
              </button>
            </form>

            <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 11, color: '#64748B' }}>
              <div style={{ flex: 1, height: 1, background: '#1E293B' }} />
              OR
              <div style={{ flex: 1, height: 1, background: '#1E293B' }} />
            </div>

            <button
              type="button"
              onClick={triggerGoogle}
              style={{
                width: '100%',
                padding: 10,
                borderRadius: 8,
                border: '1px solid #D1D5DB',
                background: '#FFFFFF',
                color: '#1F2937',
                fontWeight: 700,
                cursor: 'pointer',
              }}
            >
              Continue with Google
            </button>

            {authCfg && !authCfg.google_enabled && (
              <div style={{ fontSize: 11, color: '#FBBF24', textAlign: 'center', lineHeight: 1.4 }}>
                Google Client ID not set yet. Add <code>VERIFIED_RAG_GOOGLE_CLIENT_ID</code> from{' '}
                <a
                  href="https://console.cloud.google.com/apis/credentials"
                  target="_blank"
                  rel="noreferrer"
                  style={{ color: '#38BDF8', textDecoration: 'underline' }}
                >
                  Google Cloud Credentials
                </a>
                .
              </div>
            )}
            {googleHint && (
              <div style={{ fontSize: 11, color: '#FCA5A5', textAlign: 'center' }}>{googleHint}</div>
            )}
          </div>
        </div>
      )}

      {authed && (
        <>
          <button
            type="button"
            onClick={() => setOpenAP((v) => !v)}
            style={{
              position: 'fixed',
              right: 20,
              bottom: 20,
              zIndex: 900,
              background: '#38BDF8',
              color: '#07090E',
              border: 'none',
              borderRadius: 999,
              padding: '12px 18px',
              fontWeight: 800,
              cursor: 'pointer',
            }}
          >
            Autopilot Agent
          </button>
          {openAP && (
            <div
              style={{
                position: 'fixed',
                right: 20,
                bottom: 76,
                zIndex: 900,
                width: 'min(420px, calc(100vw - 32px))',
                background: '#0F141E',
                border: '1px solid #1E293B',
                borderRadius: 14,
                padding: 16,
                color: '#F1F5F9',
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                <strong style={{ color: '#38BDF8', fontSize: 14 }}>Verified RAG Autopilot</strong>
                <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
                  <span style={{ fontSize: 11, color: '#94A3B8' }}>
                    {userLabel} ({userRole})
                  </span>
                  <button
                    type="button"
                    onClick={logout}
                    style={{
                      fontSize: 11,
                      background: '#1E293B',
                      color: '#FCA5A5',
                      border: 'none',
                      borderRadius: 6,
                      padding: '4px 8px',
                      cursor: 'pointer',
                    }}
                  >
                    Sign Out
                  </button>
                </div>
              </div>
              <form onSubmit={runAutopilot} style={{ display: 'flex', gap: 6 }}>
                <input
                  value={apQuery}
                  onChange={(e) => setApQuery(e.target.value)}
                  required
                  placeholder="Search live web sources (SSRF-safe)..."
                  style={{
                    flex: 1,
                    background: '#07090E',
                    color: '#F1F5F9',
                    border: '1px solid #334155',
                    borderRadius: 8,
                    padding: 8,
                    fontSize: 12,
                  }}
                />
                <button
                  disabled={apBusy}
                  type="submit"
                  style={{
                    background: '#38BDF8',
                    color: '#07090E',
                    border: 'none',
                    borderRadius: 8,
                    padding: '8px 12px',
                    fontWeight: 800,
                    fontSize: 12,
                    cursor: 'pointer',
                  }}
                >
                  Run
                </button>
              </form>
              {apSummary && <div style={{ marginTop: 8, fontSize: 12, color: '#E2E8F0' }}>{apSummary}</div>}
              {apJson && (
                <details style={{ marginTop: 8 }}>
                  <summary style={{ cursor: 'pointer', fontSize: 11, color: '#94A3B8' }}>
                    Technical Details (JSON)
                  </summary>
                  <pre
                    style={{
                      marginTop: 6,
                      maxHeight: 180,
                      overflow: 'auto',
                      background: '#05070B',
                      border: '1px solid #1E293B',
                      borderRadius: 8,
                      padding: 8,
                      fontSize: 11,
                      whiteSpace: 'pre-wrap',
                    }}
                  >
                    {apJson}
                  </pre>
                </details>
              )}
              <div style={{ marginTop: 10, display: 'flex', gap: 12, fontSize: 11, color: '#64748B' }}>
                <Link href="/terms" style={{ color: '#94A3B8' }}>
                  Terms
                </Link>
                <Link href="/privacy" style={{ color: '#94A3B8' }}>
                  Privacy
                </Link>
              </div>
            </div>
          )}
        </>
      )}
    </>
  );
}
