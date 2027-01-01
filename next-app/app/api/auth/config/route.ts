import { NextResponse } from 'next/server';
import { getGoogleClientId, getTurnstileSiteKey, TERMS_VERSION } from '@/app/lib/auth';

export async function GET() {
  const clientId = getGoogleClientId();
  const turnstileSiteKey = getTurnstileSiteKey();
  const turnstileSecretSet = Boolean((process.env.TURNSTILE_SECRET_KEY || '').trim());
  return NextResponse.json({
    google_enabled: Boolean(clientId),
    google_client_id: clientId || null,
    turnstile_enabled: Boolean(turnstileSiteKey && turnstileSecretSet),
    turnstile_site_key: turnstileSiteKey && turnstileSecretSet ? turnstileSiteKey : null,
    terms_version: TERMS_VERSION,
    consent_required: true,
  });
}
