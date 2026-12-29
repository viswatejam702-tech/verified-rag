import { NextRequest, NextResponse } from 'next/server';
import { authenticateUser } from '@/app/lib/auth';

export async function POST(req: NextRequest) {
  const body = await req.json();
  const res = authenticateUser(body.account || body.email || '', body.password || '');
  if (!res) {
    return NextResponse.json({ detail: 'Invalid credentials.' }, { status: 401 });
  }
  return NextResponse.json(res);
}
