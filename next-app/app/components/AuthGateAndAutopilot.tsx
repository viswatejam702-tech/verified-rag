'use client';

import React, { useEffect, useState } from 'react';

export default function AuthGateAndAutopilot() {
  const [authed, setAuthed] = useState(false);
  const [mode, setMode] = useState<'login' | 'register'>('login');
  const [username, setUsername] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [err, setErr] = useState('');
  const [googleHint, setGoogleHint] = useState('');
  const [userLabel, setUserLabel] = useState('');

  const [openAP, setOpenAP] = useState(false);
  const [apQuery, setApQuery] = useState('');
  const [apSummary, setApSummary] = useState('');
  const [apJson, setApJson] = useState('');
  const [apBusy, setApBusy] = useState(false);

  useEffect(() => {
    const tok = sessionStorage.getItem('vrag_auth_token');
    const u = sessionStorage.getItem('vrag_auth_user') || '';
    setAuthed(Boolean(tok));
    setUserLabel(u);
  }, []);

  async function submitAuth(e: React.FormEvent) {
    e.preventDefault();
    setErr('');
    const url = mode === 'register' ? '/api/auth/register' : '/api/auth/login';
    const payload = mode === 'register' ? { username, email, password } : { account: email, password };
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
      setAuthed(true);
    } catch (ex: any) {
      setErr(ex?.message || 'Authentication error');
    }
  }

  async function triggerGoogle() {
    setGoogleHint('');
    try {
      const cfg = await (await fetch('/api/auth/config')).json();
      if (!cfg.google_enabled || !cfg.google_client_id) {
        setGoogleHint('Add VERIFIED_RAG_GOOGLE_CLIENT_ID to server env vars to enable live Google Sign-In.');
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
            body: JSON.stringify({ id_token: resp.credential }),
          });
          const d = await r.json();
          if (!r.ok) {
            setGoogleHint(d.detail || 'Google Sign-In failed');
            return;
          }
          sessionStorage.setItem('vrag_auth_token', d.token || '');
          sessionStorage.setItem('vrag_auth_user', d.email || '');
          setUserLabel(d.email || '');
          setAuthed(true);
        },
      });
      win.google.accounts.id.prompt();
    } catch (ex: any) {
      setGoogleHint(`Google Sign-In check failed: ${ex?.message || 'error'}`);
    }
  }

  function logout() {
    sessionStorage.removeItem('vrag_auth_token');
    sessionStorage.removeItem('vrag_auth_user');
    setAuthed(false);
    setUserLabel('');
  }

  async function runAutopilot(e: React.FormEvent) {
    e.preventDefault();
    if (!apQuery.trim()) return;
    setApBusy(true);
    setApSummary('Searching web evidence (SSRF-safe)...');
    try {
      const res = await fetch('/api/research/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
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

  return (
    <>
      {!authed && (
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
              maxWidth: 420,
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
              <div style={{ fontSize: 10, letterSpacing: '0.16em', color: '#38BDF8', fontFamily: 'monospace', textTransform: 'uppercase' }}>
                Verified RAG
              </div>
              <div style={{ fontSize: 19, fontWeight: 700 }}>Sign In to Verified RAG</div>
              <div style={{ fontSize: 11, color: '#94A3B8' }}>Evidence-grounded retrieval &amp; claim verification · PBKDF2-SHA256</div>
            </div>

            <div style={{ display: 'flex', gap: 8 }}>
              <button
                type="button"
                onClick={() => { setMode('login'); setErr(''); }}
                style={{
                  flex: 1, padding: 8, borderRadius: 8, border: 'none', fontWeight: 700, cursor: 'pointer',
                  background: mode === 'login' ? '#38BDF8' : '#1E293B',
                  color: mode === 'login' ? '#07090E' : '#F1F5F9',
                }}
              >
                Sign In
              </button>
              <button
                type="button"
                onClick={() => { setMode('register'); setErr(''); }}
                style={{
                  flex: 1, padding: 8, borderRadius: 8, border: 'none', fontWeight: 700, cursor: 'pointer',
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
                  placeholder="Username"
                  style={{ background: '#07090E', color: '#F1F5F9', border: '1px solid #334155', borderRadius: 8, padding: 10 }}
                />
              )}
              <input
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                required
                placeholder="Email or username"
                style={{ background: '#07090E', color: '#F1F5F9', border: '1px solid #334155', borderRadius: 8, padding: 10 }}
              />
              <input
                type="password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                required
                minLength={6}
                placeholder="Password (min 8 for signup)"
                style={{ background: '#07090E', color: '#F1F5F9', border: '1px solid #334155', borderRadius: 8, padding: 10 }}
              />
              <button
                type="submit"
                style={{ padding: 10, borderRadius: 8, border: 'none', fontWeight: 800, cursor: 'pointer', background: '#38BDF8', color: '#07090E' }}
              >
                {mode === 'register' ? 'Create Account & Enter' : 'Sign In to Dashboard'}
              </button>
            </form>

            <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 11, color: '#64748B' }}>
              <div style={{ flex: 1, height: 1, background: '#1E293B' }} />OR<div style={{ flex: 1, height: 1, background: '#1E293B' }} />
            </div>

            <button
              type="button"
              onClick={triggerGoogle}
              style={{
                width: '100%', padding: 10, borderRadius: 8, border: '1px solid #D1D5DB',
                background: '#FFFFFF', color: '#1F2937', fontWeight: 700, cursor: 'pointer',
              }}
            >
              Continue with Google
            </button>
            {googleHint && <div style={{ fontSize: 11, color: '#94A3B8', textAlign: 'center' }}>{googleHint}</div>}
          </div>
        </div>
      )}

      {authed && (
        <>
          <button
            type="button"
            onClick={() => setOpenAP((v) => !v)}
            style={{
              position: 'fixed', right: 20, bottom: 20, zIndex: 900,
              background: '#38BDF8', color: '#07090E', border: 'none', borderRadius: 999,
              padding: '12px 18px', fontWeight: 800, cursor: 'pointer',
            }}
          >
            Autopilot Agent
          </button>
          {openAP && (
            <div
              style={{
                position: 'fixed', right: 20, bottom: 76, zIndex: 900,
                width: 'min(420px, calc(100vw - 32px))', background: '#0F141E',
                border: '1px solid #1E293B', borderRadius: 14, padding: 16, color: '#F1F5F9',
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                <strong style={{ color: '#38BDF8', fontSize: 14 }}>Verified RAG Autopilot</strong>
                <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
                  <span style={{ fontSize: 11, color: '#94A3B8' }}>{userLabel}</span>
                  <button
                    type="button"
                    onClick={logout}
                    style={{ fontSize: 11, background: '#1E293B', color: '#FCA5A5', border: 'none', borderRadius: 6, padding: '4px 8px', cursor: 'pointer' }}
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
                  style={{ flex: 1, background: '#07090E', color: '#F1F5F9', border: '1px solid #334155', borderRadius: 8, padding: 8, fontSize: 12 }}
                />
                <button
                  disabled={apBusy}
                  type="submit"
                  style={{ background: '#38BDF8', color: '#07090E', border: 'none', borderRadius: 8, padding: '8px 12px', fontWeight: 800, fontSize: 12, cursor: 'pointer' }}
                >
                  Run
                </button>
              </form>
              {apSummary && <div style={{ marginTop: 8, fontSize: 12, color: '#E2E8F0' }}>{apSummary}</div>}
              {apJson && (
                <details style={{ marginTop: 8 }}>
                  <summary style={{ cursor: 'pointer', fontSize: 11, color: '#94A3B8' }}>Technical Details (JSON)</summary>
                  <pre style={{ marginTop: 6, maxHeight: 180, overflow: 'auto', background: '#05070B', border: '1px solid #1E293B', borderRadius: 8, padding: 8, fontSize: 11, whiteSpace: 'pre-wrap' }}>
                    {apJson}
                  </pre>
                </details>
              )}
            </div>
          )}
        </>
      )}
    </>
  );
}
