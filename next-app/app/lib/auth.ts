import crypto from 'crypto';

interface StoredUser {
  username: string;
  email: string;
  salt: string;
  passwordHash: string;
  role: string;
  createdAt: string;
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

export function mintToken(subject: string, role = 'researcher', ttlSec = 86_400): string {
  const now = Math.floor(Date.now() / 1000);
  const payload = Buffer.from(
    JSON.stringify({ sub: subject, role, iat: now, exp: now + ttlSec, jti: crypto.randomBytes(8).toString('hex') })
  ).toString('base64url');
  const sig = crypto.createHmac('sha256', AUTH_SECRET).update(payload).digest('base64url');
  return `vrag.${payload}.${sig}`;
}

export function registerUser(username: string, email: string, password: string) {
  const emailKey = email.trim().toLowerCase();
  const uname = username.trim();
  if (uname.length < 3) throw new Error('Username must be at least 3 characters.');
  if (password.length < 8) throw new Error('Password must be at least 8 characters.');
  if (USERS.has(emailKey)) throw new Error('DUPLICATE_EMAIL');
  const { salt, hash } = hashPassword(password);
  USERS.set(emailKey, {
    username: uname,
    email: emailKey,
    salt,
    passwordHash: hash,
    role: 'researcher',
    createdAt: new Date().toISOString(),
  });
  return { status: 'REGISTERED', email: emailKey, username: uname, role: 'researcher', token: mintToken(emailKey) };
}

export function authenticateUser(account: string, password: string) {
  const key = account.trim().toLowerCase();
  let rec = USERS.get(key);
  if (!rec) {
    for (const u of USERS.values()) {
      if (u.username.toLowerCase() === key) { rec = u; break; }
    }
  }
  if (!rec || !verifyPassword(password, rec.salt, rec.passwordHash)) return null;
  return { status: 'AUTHENTICATED', email: rec.email, username: rec.username, role: rec.role, token: mintToken(rec.email, rec.role) };
}

export function getGoogleClientId(): string {
  return (process.env.VERIFIED_RAG_GOOGLE_CLIENT_ID || process.env.GOOGLE_CLIENT_ID || '').trim();
}
