import { NextRequest, NextResponse } from 'next/server';
import { authenticateUser, buildSessionCookie, verifyTurnstileToken } from '@/app/lib/auth';

export async function POST(req: NextRequest) {
  const body = await req.json();
  const ip = req.headers.get('x-forwarded-for')?.split(',')[0]?.trim();
  const captcha = await verifyTurnstileToken(body.turnstile_token || '', ip);
  if (!captcha.ok) {
    return NextResponse.json({ detail: captcha.error || 'Human verification failed.' }, { status: 403 });
  }
  const res = authenticateUser(body.account || body.email || '', body.password || '');
  if (!res) {
    return NextResponse.json({ detail: 'Invalid credentials.' }, { status: 401 });
  }
  const response = NextResponse.json(res);
  response.cookies.set(buildSessionCookie(res.token));
  return response;
}
