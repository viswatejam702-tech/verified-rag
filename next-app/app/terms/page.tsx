import Link from 'next/link';

export const metadata = {
  title: 'Terms & Conditions | Verified RAG',
  description: 'Terms of use, acceptable research conduct, and liability disclaimers for Verified RAG.',
};

export default function TermsPage() {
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
          Terms &amp; Conditions
        </h1>
        <p style={{ fontSize: 13, color: '#94A3B8', margin: 0 }}>
          Version: 2027-01-01 · Applies to all Verified RAG users and API clients.
        </p>

        <section style={{ display: 'grid', gap: 8, lineHeight: 1.65 }}>
          <h2 style={{ fontSize: 18, color: '#F1F5F9', margin: 0 }}>1. Purpose &amp; Scope</h2>
          <p style={{ margin: 0 }}>
            Verified RAG is an evidence-grounded retrieval and claim-verification research tool. Outputs
            include source citations and automated verification scores, but do not constitute legal,
            medical, financial, or regulatory advice.
          </p>
        </section>

        <section style={{ display: 'grid', gap: 8, lineHeight: 1.65 }}>
          <h2 style={{ fontSize: 18, color: '#F1F5F9', margin: 0 }}>2. Account Security &amp; Authorization</h2>
          <p style={{ margin: 0 }}>
            You are responsible for keeping your credentials and session tokens confidential. Accounts
            are issued scoped roles (<code>researcher</code> by default). Unauthorized access attempts,
            token sharing, or bypassing rate limits and human-verification checks are prohibited.
          </p>
        </section>

        <section style={{ display: 'grid', gap: 8, lineHeight: 1.65 }}>
          <h2 style={{ fontSize: 18, color: '#F1F5F9', margin: 0 }}>3. Acceptable Use &amp; Data Handling</h2>
          <p style={{ margin: 0 }}>
            Do not upload unlawful content, credentials, or sensitive personal data without legal
            authorization. Retrieved web documents are treated strictly as untrusted data and never
            as executable instructions.
          </p>
        </section>

        <section style={{ display: 'grid', gap: 8, lineHeight: 1.65 }}>
          <h2 style={{ fontSize: 18, color: '#F1F5F9', margin: 0 }}>4. Verification Limitations</h2>
          <p style={{ margin: 0 }}>
            Automated entailment checks and citation matching reduce unsupported claims but cannot
            guarantee 100% accuracy. Always verify critical facts directly against primary sources.
          </p>
        </section>

        <section style={{ display: 'grid', gap: 8, lineHeight: 1.65 }}>
          <h2 style={{ fontSize: 18, color: '#F1F5F9', margin: 0 }}>5. Contact &amp; Updates</h2>
          <p style={{ margin: 0 }}>
            Continued use after an updated terms version is published constitutes acceptance. See our{' '}
            <Link href="/privacy" style={{ color: '#38BDF8' }}>
              Privacy Policy
            </Link>{' '}
            for details on how account and consent records are processed.
          </p>
        </section>
      </div>
    </main>
  );
}
