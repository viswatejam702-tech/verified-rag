import { NextResponse } from 'next/server';
import { buildClearSessionCookie } from '@/app/lib/auth';

export async function POST() {
  const response = NextResponse.json({ status: 'SIGNED_OUT' });
  response.cookies.set(buildClearSessionCookie());
  return response;
}
