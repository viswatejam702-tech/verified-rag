import { NextRequest, NextResponse } from 'next/server';
import { listRunTraces, PRICING_LAST_UPDATED } from '@/app/lib/observability';

export async function GET(req: NextRequest) {
  const sp = req.nextUrl.searchParams;
  const limit = Number(sp.get('limit')) || 20;
  const mode = sp.get('mode') || undefined;
  const model = sp.get('model') || undefined;
  return NextResponse.json({
    pricing_last_updated: PRICING_LAST_UPDATED,
    cost_is_estimate: true,
    runs: listRunTraces(limit, mode, model),
  });
}
