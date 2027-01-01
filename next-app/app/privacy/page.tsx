import Link from 'next/link';

export const metadata = {
  title: 'Privacy Policy | Verified RAG',
  description: 'Data collection, explicit consent, cookie security, and deletion rights for Verified RAG.',
};

export default function PrivacyPage() {
  return (
    <main
      style={{
        minHeight: '100vh',
        background: '#07090E',
        color: '#E2E8F0',
        padding: '48px 20px',
        fontFamily: 'system-ui, -apple-system, sans-serif',
      }}
    >
      <div style={{ maxWidth: 780, margin: '0 auto', display: 'grid', gap: 20 }}>
        <Link href="/" style={{ color: '#38BDF8', fontSize: 13, textDecoration: 'none' }}>
          ← Back to Verified RAG
        </Link>
        <h1 style={{ fontSize: 30, fontWeight: 800, color: '#F8FAFC', margin: 0 }}>
          Privacy Policy
        </h1>
        <p style={{ fontSize: 13, color: '#94A3B8', margin: 0 }}>
          Version: 2027-01-01 · Explicit consent &amp; DPDP-aligned data minimization.
        </p>

        <section style={{ display: 'grid', gap: 8, lineHeight: 1.65 }}>
          <h2 style={{ fontSize: 18, color: '#F1F5F9', margin: 0 }}>1. Data We Process</h2>
          <p style={{ margin: 0 }}>
            When you sign up or continue with Google, we process your email address, display name,
            password hash (PBKDF2-SHA256 with per-user salt, never plaintext), role, and the timestamp
            plus version of your explicit consent.
          </p>
        </section>

        <section style={{ display: 'grid', gap: 8, lineHeight: 1.65 }}>
          <h2 style={{ fontSize: 18, color: '#F1F5F9', margin: 0 }}>2. Explicit Consent</h2>
          <p style={{ margin: 0 }}>
            Consent checkboxes are always unchecked by default. Account creation and Google Sign-In
            requests without explicit consent are rejected on both client and server.
          </p>
        </section>

        <section style={{ display: 'grid', gap: 8, lineHeight: 1.65 }}>
          <h2 style={{ fontSize: 18, color: '#F1F5F9', margin: 0 }}>3. Cookies &amp; Session Tokens</h2>
          <p style={{ margin: 0 }}>
            Authenticated sessions use signed HMAC-SHA256 tokens stored in an{' '}
            <code>HttpOnly</code>, <code>SameSite=Lax</code> cookie (marked <code>Secure</code> in
            production). Signing out immediately clears your active session cookie.
          </p>
        </section>

        <section style={{ display: 'grid', gap: 8, lineHeight: 1.65 }}>
          <h2 style={{ fontSize: 18, color: '#F1F5F9', margin: 0 }}>4. Third-Party Services</h2>
          <p style={{ margin: 0 }}>
            Optional Google Sign-In verifies ID tokens via Google&apos;s OAuth endpoint. Optional
            Cloudflare Turnstile verifies human interaction tokens. Neither receives your passwords
            or private documents.
          </p>
        </section>

        <section style={{ display: 'grid', gap: 8, lineHeight: 1.65 }}>
          <h2 style={{ fontSize: 18, color: '#F1F5F9', margin: 0 }}>5. Back to Terms</h2>
          <p style={{ margin: 0 }}>
            Review the{' '}
            <Link href="/terms" style={{ color: '#38BDF8' }}>
              Terms &amp; Conditions
            </Link>{' '}
            at any time without signing in.
          </p>
        </section>
      </div>
    </main>
  );
}
