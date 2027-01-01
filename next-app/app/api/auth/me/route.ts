import { NextRequest, NextResponse } from 'next/server';
import { requireAuth } from '@/app/lib/auth';

export async function GET(req: NextRequest) {
  const check = requireAuth(req);
  if ('error' in check) {
    return NextResponse.json({ detail: check.error }, { status: check.status });
  }
  return NextResponse.json({
    authenticated: true,
    email: check.session.sub,
    role: check.session.role,
    provider: check.session.provider || 'password',
    exp: check.session.exp,
  });
}
