import { NextResponse } from 'next/server';
import { getGoogleClientId } from '@/app/lib/auth';

export async function GET() {
  const clientId = getGoogleClientId();
  return NextResponse.json({
    google_enabled: Boolean(clientId),
    google_client_id: clientId || null,
  });
}
