export const PRICING_LAST_UPDATED = '2026-12-30';

// USD per 1M tokens (input, output) — estimates only
const PRICING: Record<string, [number, number]> = {
  'gpt-4o': [2.5, 10.0],
  'gpt-4o-mini': [0.15, 0.6],
  'deepseek-chat': [0.27, 1.1],
  'claude-3-5-sonnet-20241022': [3.0, 15.0],
  'gemini-2.5-flash': [0.15, 0.6],
  'deterministic-local': [0.0, 0.0],
};

export interface RunTraceRecord {
  run_id: string;
  mode: string;
  provider: string;
  model: string;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  estimated_cost_usd: number;
  cost_is_estimate: true;
  pricing_last_updated: string;
  latency_ms: number;
  llm_calls: number;
  tool_calls: number;
  retries: number;
  repairs: number;
  status: string;
  created_at: string;
}

const g = globalThis as unknown as { __vragRunTraces?: RunTraceRecord[] };
const STORE = g.__vragRunTraces ?? (g.__vragRunTraces = []);

export function estimateCostUsd(model: string, inputTokens: number, outputTokens: number): number {
  const [inR, outR] = PRICING[(model || '').toLowerCase()] ?? [0, 0];
  return Number((((Math.max(0, inputTokens) * inR) + (Math.max(0, outputTokens) * outR)) / 1_000_000).toFixed(6));
}

export function recordRunTrace(input: Omit<RunTraceRecord, 'run_id' | 'total_tokens' | 'estimated_cost_usd' | 'cost_is_estimate' | 'pricing_last_updated' | 'created_at'>): RunTraceRecord {
  const rec: RunTraceRecord = {
    run_id: `vrag_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
    ...input,
    total_tokens: input.input_tokens + input.output_tokens,
    estimated_cost_usd: estimateCostUsd(input.model, input.input_tokens, input.output_tokens),
    cost_is_estimate: true,
    pricing_last_updated: PRICING_LAST_UPDATED,
    created_at: new Date().toISOString(),
  };
  STORE.unshift(rec);
  if (STORE.length > 50) STORE.length = 50;
  return rec;
}

export function listRunTraces(limit = 20, mode?: string, model?: string): RunTraceRecord[] {
  return STORE.filter((r) => (!mode || r.mode === mode) && (!model || r.model === model)).slice(0, Math.min(Math.max(limit, 1), 50));
}
