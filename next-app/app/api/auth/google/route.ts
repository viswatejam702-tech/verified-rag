import { NextRequest, NextResponse } from 'next/server';
import { getGoogleClientId, mintToken } from '@/app/lib/auth';

export async function POST(req: NextRequest) {
  const clientId = getGoogleClientId();
  if (!clientId) {
    return NextResponse.json(
      { detail: 'Google Sign-In is not configured yet. Add VERIFIED_RAG_GOOGLE_CLIENT_ID to server environment variables.' },
      { status: 503 }
    );
  }
  const body = await req.json();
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
    return NextResponse.json({
      status: 'AUTHENTICATED',
      email,
      username: info.name || email.split('@')[0],
      role: 'researcher',
      provider: 'google',
      token: mintToken(email, 'researcher'),
    });
  } catch {
    return NextResponse.json({ detail: 'Google token verification failed.' }, { status: 401 });
  }
}
