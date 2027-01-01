import crypto from 'crypto';
import type { NextRequest } from 'next/server';

export const TERMS_VERSION = (process.env.VERIFIED_RAG_TERMS_VERSION || '2027-01-01').trim();
export const SESSION_COOKIE_NAME = 'vrag_session';

export type UserRole = 'researcher' | 'admin' | 'viewer';

interface StoredUser {
  username: string;
  email: string;
  salt: string;
  passwordHash: string;
  role: UserRole;
  consentAcceptedAt: string;
  termsVersion: string;
  createdAt: string;
}

export interface SessionPayload {
  sub: string;
  role: UserRole;
  iat: number;
  exp: number;
  jti: string;
  provider?: string;
}

const g = globalThis as unknown as {
  __verifiedRagUsers?: Map<string, StoredUser>;
  __verifiedRagAuthSecret?: string;
};

const USERS = g.__verifiedRagUsers ?? (g.__verifiedRagUsers = new Map<string, StoredUser>());
const AUTH_SECRET =
  process.env.VERIFIED_RAG_AUTH_SECRET ||
  g.__verifiedRagAuthSecret ||
  (g.__verifiedRagAuthSecret = crypto.randomBytes(32).toString('base64url'));

function hashPassword(password: string, saltHex?: string): { salt: string; hash: string } {
  const salt = saltHex ? Buffer.from(saltHex, 'hex') : crypto.randomBytes(16);
  const hash = crypto.pbkdf2Sync(password, salt, 120_000, 32, 'sha256');
  return { salt: salt.toString('hex'), hash: hash.toString('hex') };
}

function verifyPassword(password: string, saltHex: string, expectedHex: string): boolean {
  const { hash } = hashPassword(password, saltHex);
  const a = Buffer.from(hash, 'hex');
  const b = Buffer.from(expectedHex, 'hex');
  return a.length === b.length && crypto.timingSafeEqual(a, b);
}

export function mintToken(
  subject: string,
  role: UserRole = 'researcher',
  ttlSec = 86_400,
  provider = 'password'
): string {
  const now = Math.floor(Date.now() / 1000);
  const payload = Buffer.from(
    JSON.stringify({
      sub: subject,
      role,
      provider,
      iat: now,
      exp: now + ttlSec,
      jti: crypto.randomBytes(8).toString('hex'),
    })
  ).toString('base64url');
  const sig = crypto.createHmac('sha256', AUTH_SECRET).update(payload).digest('base64url');
  return `vrag.${payload}.${sig}`;
}

export function verifyToken(token: string | null | undefined): SessionPayload | null {
  if (!token || typeof token !== 'string') return null;
  const parts = token.trim().split('.');
  if (parts.length !== 3 || parts[0] !== 'vrag') return null;
  const [, payloadB64, sigB64] = parts;
  const expectedSig = crypto.createHmac('sha256', AUTH_SECRET).update(payloadB64).digest('base64url');
  const a = Buffer.from(sigB64);
  const b = Buffer.from(expectedSig);
  if (a.length !== b.length || !crypto.timingSafeEqual(a, b)) return null;
  try {
    const decoded = JSON.parse(Buffer.from(payloadB64, 'base64url').toString('utf8')) as SessionPayload;
    const now = Math.floor(Date.now() / 1000);
    if (!decoded.sub || typeof decoded.exp !== 'number' || decoded.exp <= now) return null;
    return decoded;
  } catch {
    return null;
  }
}

export function getSessionFromRequest(req: NextRequest): SessionPayload | null {
  const authHeader = req.headers.get('authorization') || '';
  if (authHeader.toLowerCase().startsWith('bearer ')) {
    const session = verifyToken(authHeader.slice(7).trim());
    if (session) return session;
  }
  const cookieToken = req.cookies.get(SESSION_COOKIE_NAME)?.value;
  return verifyToken(cookieToken);
}

export function requireAuth(req: NextRequest): { session: SessionPayload } | { error: string; status: number } {
  const session = getSessionFromRequest(req);
  if (!session) {
    return { error: 'Authentication required. Please sign in.', status: 401 };
  }
  return { session };
}

export function requireRole(
  req: NextRequest,
  allowedRoles: UserRole[]
): { session: SessionPayload } | { error: string; status: number } {
  const check = requireAuth(req);
  if ('error' in check) return check;
  if (!allowedRoles.includes(check.session.role)) {
    return { error: 'Forbidden: insufficient permissions for this action.', status: 403 };
  }
  return check;
}

export function buildSessionCookie(token: string, maxAgeSec = 86_400) {
  return {
    name: SESSION_COOKIE_NAME,
    value: token,
    httpOnly: true,
    sameSite: 'lax' as const,
    secure: process.env.NODE_ENV === 'production',
    path: '/',
    maxAge: maxAgeSec,
  };
}

export function buildClearSessionCookie() {
  return {
    name: SESSION_COOKIE_NAME,
    value: '',
    httpOnly: true,
    sameSite: 'lax' as const,
    secure: process.env.NODE_ENV === 'production',
    path: '/',
    maxAge: 0,
  };
}

export function registerUser(
  username: string,
  email: string,
  password: string,
  consentAccepted = false
) {
  if (consentAccepted !== true) {
    throw new Error('CONSENT_REQUIRED');
  }
  const emailKey = email.trim().toLowerCase();
  const uname = username.trim();
  if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(emailKey)) {
    throw new Error('Please enter a valid email address.');
  }
  if (uname.length < 3) throw new Error('Username must be at least 3 characters.');
  if (password.length < 8) throw new Error('Password must be at least 8 characters.');
  if (USERS.has(emailKey)) throw new Error('DUPLICATE_EMAIL');
  const nowIso = new Date().toISOString();
  const { salt, hash } = hashPassword(password);
  USERS.set(emailKey, {
    username: uname,
    email: emailKey,
    salt,
    passwordHash: hash,
    role: 'researcher',
    consentAcceptedAt: nowIso,
    termsVersion: TERMS_VERSION,
    createdAt: nowIso,
  });
  return {
    status: 'REGISTERED',
    email: emailKey,
    username: uname,
    role: 'researcher' as UserRole,
    terms_version: TERMS_VERSION,
    consent_accepted_at: nowIso,
    token: mintToken(emailKey, 'researcher', 86_400, 'password'),
  };
}

export function authenticateUser(account: string, password: string) {
  const key = account.trim().toLowerCase();
  let rec = USERS.get(key);
  if (!rec) {
    for (const u of USERS.values()) {
      if (u.username.toLowerCase() === key) {
        rec = u;
        break;
      }
    }
  }
  if (!rec || !verifyPassword(password, rec.salt, rec.passwordHash)) return null;
  return {
    status: 'AUTHENTICATED',
    email: rec.email,
    username: rec.username,
    role: rec.role,
    terms_version: rec.termsVersion,
    token: mintToken(rec.email, rec.role, 86_400, 'password'),
  };
}

export function getGoogleClientId(): string {
  return (
    process.env.VERIFIED_RAG_GOOGLE_CLIENT_ID ||
    process.env.NEXT_PUBLIC_GOOGLE_CLIENT_ID ||
    process.env.GOOGLE_CLIENT_ID ||
    ''
  ).trim();
}

export function getTurnstileSiteKey(): string {
  return (process.env.NEXT_PUBLIC_TURNSTILE_SITE_KEY || process.env.TURNSTILE_SITE_KEY || '').trim();
}

export async function verifyTurnstileToken(token: string, remoteIp?: string): Promise<{ ok: boolean; error?: string }> {
  const secret = (process.env.TURNSTILE_SECRET_KEY || '').trim();
  if (!secret) {
    return { ok: true };
  }
  if (!token || !token.trim()) {
    return { ok: false, error: 'Human verification (Turnstile) token is required.' };
  }
  try {
    const body = new URLSearchParams({ secret, response: token.trim() });
    if (remoteIp) body.set('remoteip', remoteIp);
    const r = await fetch('https://challenges.cloudflare.com/turnstile/v0/siteverify', {
      method: 'POST',
      headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
      body: body.toString(),
    });
    const data = await r.json();
    if (!r.ok || !data.success) {
      return { ok: false, error: 'Turnstile verification failed. Please retry.' };
    }
    return { ok: true };
  } catch {
    return { ok: false, error: 'Could not reach Turnstile verification service.' };
  }
}

export function getAllowedOrigins(): string[] {
  const raw = (process.env.VERIFIED_RAG_ALLOWED_ORIGINS || 'http://localhost:3000').trim();
  return raw
    .split(',')
    .map((o) => o.trim())
    .filter(Boolean);
}
