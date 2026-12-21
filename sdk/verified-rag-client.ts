/**
 * Verified RAG — Strongly Typed TypeScript SDK
 * Targets the live Next.js API routes (`/api/{health,ingest,retrieve,generate,verify,eval}`).
 */

export interface VerifiedRAGOptions {
  baseUrl?: string;
  apiKey?: string;
  timeoutMs?: number;
}

export interface IngestPayload {
  title: string;
  content: string;
  metadata?: Record<string, unknown>;
}

export interface VerifyPayload {
  answer: string;
  passages: string[];
}

export class VerifiedRAGClient {
  private readonly baseUrl: string;
  private readonly apiKey?: string;
  private readonly timeoutMs: number;

  constructor(options: VerifiedRAGOptions = {}) {
    this.baseUrl = (options.baseUrl ?? 'http://localhost:3000').replace(/\/+$/, '');
    this.apiKey = options.apiKey;
    this.timeoutMs = options.timeoutMs ?? 30_000;
  }

  private async request<T = Record<string, unknown>>(
    method: string,
    path: string,
    body?: unknown
  ): Promise<T> {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.timeoutMs);
    const headers: Record<string, string> = { Accept: 'application/json' };
    if (body !== undefined) headers['Content-Type'] = 'application/json';
    if (this.apiKey) headers.Authorization = `Bearer ${this.apiKey}`;

    try {
      const res = await fetch(`${this.baseUrl}${path}`, {
        method,
        headers,
        body: body !== undefined ? JSON.stringify(body) : undefined,
        signal: controller.signal,
      });
      if (!res.ok) {
        const text = await res.text();
        throw new Error(`VerifiedRAG HTTP ${res.status}: ${text.slice(0, 300)}`);
      }
      return (await res.json()) as T;
    } finally {
      clearTimeout(timer);
    }
  }

  health() {
    return this.request('GET', '/api/health');
  }

  ingest(payload: IngestPayload) {
    return this.request('POST', '/api/ingest', payload);
  }

  retrieve(query: string, topK = 5) {
    return this.request('POST', '/api/retrieve', { query, top_k: topK });
  }

  ask(question: string, mode = 'verified') {
    return this.request('POST', '/api/generate', { query: question, mode });
  }

  verify(payload: VerifyPayload) {
    return this.request('POST', '/api/verify', payload);
  }

  runEval() {
    return this.request('GET', '/api/eval');
  }
}
