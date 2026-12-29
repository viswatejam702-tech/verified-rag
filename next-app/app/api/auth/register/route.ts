import { NextRequest, NextResponse } from 'next/server';
import { registerUser } from '@/app/lib/auth';

export async function POST(req: NextRequest) {
  try {
    const body = await req.json();
    const res = registerUser(body.username || '', body.email || '', body.password || '');
    return NextResponse.json(res, { status: 201 });
  } catch (err: any) {
    if (err?.message === 'DUPLICATE_EMAIL') {
      return NextResponse.json({ detail: 'Account with this email already exists.' }, { status: 409 });
    }
    return NextResponse.json({ detail: err?.message || 'Registration failed.' }, { status: 400 });
  }
}
