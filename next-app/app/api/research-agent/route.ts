import { NextRequest, NextResponse } from 'next/server';
import { recordRunTrace } from '@/app/lib/observability';
import { runLegalResearchAgent } from '@/app/lib/legalCorpus';

export async function POST(req: NextRequest) {
  const t0 = Date.now();
  const body = await req.json();
  const question = String(body.question || '').trim();
  if (question.length < 3) {
    return NextResponse.json({ detail: 'Question must be at least 3 characters.' }, { status: 400 });
  }
  const result = runLegalResearchAgent(question, body.memory);
  const trace = recordRunTrace({
    mode: 'legal_research_agent',
    provider: 'local_deterministic',
    model: 'deterministic-local',
    input_tokens: 0,
    output_tokens: 0,
    latency_ms: Date.now() - t0,
    llm_calls: 0,
    tool_calls: result.tool_calls.length,
    retries: 0,
    repairs: 0,
    status: 'completed',
  });
  return NextResponse.json({ ...result, run_card: trace });
}
