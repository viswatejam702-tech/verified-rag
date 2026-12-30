import { NextRequest, NextResponse } from 'next/server';
import { recordRunTrace } from '@/app/lib/observability';
import { ContextChunk, runSelfCorrectingLoop } from '@/app/lib/verificationLoop';

export async function POST(req: NextRequest) {
  const t0 = Date.now();
  const body = await req.json();
  const query = String(body.query || '').trim();
  const draftClaims: string[] = Array.isArray(body.draft_claims) ? body.draft_claims.map(String) : [];
  const corpus: ContextChunk[] = Array.isArray(body.corpus) ? body.corpus : [];
  const tokenBudget = Number(body.token_budget) || 240;

  if (!query || !draftClaims.length) {
    return NextResponse.json({ detail: 'Provide query and draft_claims array.' }, { status: 400 });
  }
  const result = runSelfCorrectingLoop(query, draftClaims, corpus, tokenBudget, 2);
  const trace = recordRunTrace({
    mode: 'verification_loop',
    provider: 'local_deterministic',
    model: 'deterministic-local',
    input_tokens: result.tokens_used,
    output_tokens: 0,
    latency_ms: Date.now() - t0,
    llm_calls: 0,
    tool_calls: result.timeline.length,
    retries: result.iterations,
    repairs: result.claims.filter((c) => c.status === 'fixed').length,
    status: 'completed',
  });
  return NextResponse.json({ ...result, run_card: trace });
}
