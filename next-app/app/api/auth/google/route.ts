import { NextRequest, NextResponse } from 'next/server';
import { buildSessionCookie, getGoogleClientId, mintToken, TERMS_VERSION } from '@/app/lib/auth';

export async function POST(req: NextRequest) {
  const clientId = getGoogleClientId();
  if (!clientId) {
    return NextResponse.json(
      { detail: 'Google Sign-In is not configured yet. Add VERIFIED_RAG_GOOGLE_CLIENT_ID to server environment variables.' },
      { status: 503 }
    );
  }
  const body = await req.json();
  if (body.consent_accepted !== true) {
    return NextResponse.json(
      { detail: 'You must explicitly accept the Terms & Conditions and Privacy Policy before continuing with Google.' },
      { status: 400 }
    );
  }
  const idToken = (body.id_token || '').trim();
  if (!idToken) return NextResponse.json({ detail: 'Missing id_token.' }, { status: 400 });

  try {
    const r = await fetch(`https://oauth2.googleapis.com/tokeninfo?id_token=${encodeURIComponent(idToken)}`);
    const info = await r.json();
    if (!r.ok || info.aud !== clientId) {
      return NextResponse.json({ detail: 'Google token audience mismatch.' }, { status: 401 });
    }
    if (info.email_verified !== 'true' && info.email_verified !== true) {
      return NextResponse.json({ detail: 'Google email is not verified.' }, { status: 401 });
    }
    const email = String(info.email || '').toLowerCase();
    const token = mintToken(email, 'researcher', 86_400, 'google');
    const response = NextResponse.json({
      status: 'AUTHENTICATED',
      email,
      username: info.name || email.split('@')[0],
      role: 'researcher',
      provider: 'google',
      terms_version: TERMS_VERSION,
      consent_accepted_at: new Date().toISOString(),
      token,
    });
    response.cookies.set(buildSessionCookie(token));
    return response;
  } catch {
    return NextResponse.json({ detail: 'Google token verification failed.' }, { status: 401 });
  }
}
