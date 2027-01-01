import { NextRequest, NextResponse } from 'next/server';
import { buildSessionCookie, registerUser, verifyTurnstileToken } from '@/app/lib/auth';

export async function POST(req: NextRequest) {
  try {
    const body = await req.json();
    if (body.consent_accepted !== true) {
      return NextResponse.json(
        { detail: 'You must explicitly accept the Terms & Conditions and Privacy Policy to create an account.' },
        { status: 400 }
      );
    }
    const ip = req.headers.get('x-forwarded-for')?.split(',')[0]?.trim();
    const captcha = await verifyTurnstileToken(body.turnstile_token || '', ip);
    if (!captcha.ok) {
      return NextResponse.json({ detail: captcha.error || 'Human verification failed.' }, { status: 403 });
    }
    const res = registerUser(body.username || '', body.email || '', body.password || '', true);
    const response = NextResponse.json(res, { status: 201 });
    response.cookies.set(buildSessionCookie(res.token));
    return response;
  } catch (err: any) {
    if (err?.message === 'CONSENT_REQUIRED') {
      return NextResponse.json(
        { detail: 'Explicit Terms & Conditions consent is required.' },
        { status: 400 }
      );
    }
    if (err?.message === 'DUPLICATE_EMAIL') {
      return NextResponse.json({ detail: 'Account with this email already exists.' }, { status: 409 });
    }
    return NextResponse.json({ detail: err?.message || 'Registration failed.' }, { status: 400 });
  }
}
