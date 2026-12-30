export interface ContextChunk {
  chunk_id: string;
  text: string;
  score: number;
}

export interface ContextLogEntry {
  chunk_id: string;
  action: 'kept' | 'compressed' | 'dropped_duplicate' | 'dropped_budget';
  tokens_before: number;
  tokens_after: number;
}

export interface VerifiedClaim {
  text: string;
  status: 'supported' | 'fixed' | 'removed' | 'not_supported';
  citations: string[];
  iteration_fixed?: number;
}

export interface IterationEvent {
  iteration: number;
  claim: string;
  initial_status: string;
  rewritten_query?: string;
  retrieved_chunk_ids: string[];
  new_status: string;
}

export function estTokens(text: string): number {
  return Math.max(1, Math.ceil((text || '').trim().split(/\s+/).filter(Boolean).length * 1.3));
}

function jaccard(a: string, b: string): number {
  const sa = new Set(a.toLowerCase().match(/[a-z0-9]+/g) || []);
  const sb = new Set(b.toLowerCase().match(/[a-z0-9]+/g) || []);
  if (!sa.size || !sb.size) return 0;
  let inter = 0;
  for (const x of sa) if (sb.has(x)) inter++;
  return inter / (sa.size + sb.size - inter);
}

export function manageContext(chunks: ContextChunk[], query: string, tokenBudget = 240) {
  const sorted = [...chunks].sort((a, b) => b.score - a.score);
  const kept: ContextChunk[] = [];
  const log: ContextLogEntry[] = [];
  let used = 0;
  let totalBefore = 0;
  const qToks = new Set((query.toLowerCase().match(/[a-z0-9]+/g) || []).filter((t) => t.length > 2));

  for (const ch of sorted) {
    const before = estTokens(ch.text);
    totalBefore += before;
    if (kept.some((k) => jaccard(k.text, ch.text) >= 0.8)) {
      log.push({ chunk_id: ch.chunk_id, action: 'dropped_duplicate', tokens_before: before, tokens_after: 0 });
      continue;
    }
    if (used + before <= tokenBudget) {
      kept.push(ch);
      used += before;
      log.push({ chunk_id: ch.chunk_id, action: 'kept', tokens_before: before, tokens_after: before });
      continue;
    }
    // Compress by extracting sentences overlapping the query
    const sents = ch.text.split(/(?<=[.!?])\s+/).filter(Boolean);
    const ranked = sents
      .map((s) => ({
        s,
        hits: (s.toLowerCase().match(/[a-z0-9]+/g) || []).filter((t) => qToks.has(t)).length,
      }))
      .sort((a, b) => b.hits - a.hits);
    const compressed = ranked.slice(0, 1).map((x) => x.s).join(' ').trim();
    const after = compressed ? estTokens(compressed) : 0;
    if (compressed && used + after <= tokenBudget) {
      kept.push({ ...ch, text: compressed });
      used += after;
      log.push({ chunk_id: ch.chunk_id, action: 'compressed', tokens_before: before, tokens_after: after });
    } else {
      log.push({ chunk_id: ch.chunk_id, action: 'dropped_budget', tokens_before: before, tokens_after: 0 });
    }
  }
  return { kept, log, tokens_before: totalBefore, tokens_after: used };
}

function lexicalSupport(claim: string, chunks: ContextChunk[]): string[] {
  const cToks = (claim.toLowerCase().match(/[a-z0-9]+/g) || []).filter((t) => t.length > 3);
  if (!cToks.length) return [];
  const hits: string[] = [];
  for (const ch of chunks) {
    const low = ch.text.toLowerCase();
    const matched = cToks.filter((t) => low.includes(t)).length;
    if (matched / cToks.length >= 0.45) hits.push(ch.chunk_id);
  }
  return hits;
}

export function runSelfCorrectingLoop(
  query: string,
  draftClaims: string[],
  corpus: ContextChunk[],
  tokenBudget = 240,
  maxIterations = 2
) {
  const ctx = manageContext(corpus, query, tokenBudget);
  const timeline: IterationEvent[] = [];
  const finalClaims: VerifiedClaim[] = [];
  let unsupportedBefore = 0;
  let unsupportedAfter = 0;

  for (const rawClaim of draftClaims) {
    let cites = lexicalSupport(rawClaim, ctx.kept);
    if (cites.length) {
      finalClaims.push({ text: rawClaim, status: 'supported', citations: cites });
      continue;
    }
    unsupportedBefore++;
    let fixed = false;
    for (let iter = 1; iter <= Math.min(maxIterations, 2); iter++) {
      const rewritten = `${rawClaim} ${query}`.trim();
      const extra = corpus.filter((c) => lexicalSupport(rawClaim, [c]).length > 0);
      const extraIds = extra.map((c) => c.chunk_id);
      if (extraIds.length) {
        timeline.push({
          iteration: iter,
          claim: rawClaim,
          initial_status: 'unsupported',
          rewritten_query: rewritten,
          retrieved_chunk_ids: extraIds,
          new_status: 'fixed',
        });
        finalClaims.push({ text: rawClaim, status: 'fixed', citations: extraIds, iteration_fixed: iter });
        fixed = true;
        break;
      }
      timeline.push({
        iteration: iter,
        claim: rawClaim,
        initial_status: 'unsupported',
        rewritten_query: rewritten,
        retrieved_chunk_ids: [],
        new_status: iter === maxIterations ? 'removed' : 'retry',
      });
    }
    if (!fixed) {
      unsupportedAfter++;
      finalClaims.push({ text: rawClaim, status: 'removed', citations: [] });
    }
  }

  const keptText = finalClaims.filter((c) => c.status === 'supported' || c.status === 'fixed').map((c) => c.text);
  return {
    answer: keptText.length ? keptText.join(' ') : 'No claims could be verified from the indexed sources.',
    claims: finalClaims,
    iterations: timeline.length ? Math.max(...timeline.map((t) => t.iteration)) : 0,
    tokens_used: ctx.tokens_after,
    unsupported_before: unsupportedBefore,
    unsupported_after: unsupportedAfter,
    context: {
      tokens_before: ctx.tokens_before,
      tokens_after: ctx.tokens_after,
      budget: tokenBudget,
      log: ctx.log,
    },
    timeline,
    verification_note: 'Lexical support check used in offline/serverless mode; enable DeBERTa NLI service for neural entailment.',
  };
}
