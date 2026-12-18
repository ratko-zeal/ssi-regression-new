// POST /api/chat (spec §3). Plain module: both a Worker and a Pages Function can import it (§6).
// Step 2 scaffold: the request gate and the refusal shape. The protections (§3.7), grounding
// (§3.2) and the provider relay (§3.4) arrive in the assistant step.

export interface ChatEnv {
  /** Kill switch (§3.7.1): the assistant answers only when this is exactly "true". */
  ASSISTANT_ENABLED?: string;
  /** Provider key (§3.6): a secret set by the account owner, never in git. */
  ANTHROPIC_API_KEY?: string;
}

export type RefusalCode = 'bad_request' | 'bot_check_failed' | 'rate_limited' | 'budget_exhausted' | 'disabled' | 'unavailable';

/** Visitor-facing texts (§3.5, PC8). */
export const REFUSALS: Record<RefusalCode, { status: number; text: string }> = {
  bad_request: { status: 400, text: 'Your message could not be sent. Please shorten it and try again.' },
  bot_check_failed: { status: 403, text: "Please confirm you're human and try again." },
  rate_limited: { status: 429, text: "You're sending messages quickly. Please wait a minute and try again." },
  budget_exhausted: { status: 503, text: "The assistant has reached today's limit. Please try again tomorrow." },
  disabled: { status: 503, text: 'The assistant is temporarily unavailable.' },
  unavailable: { status: 503, text: 'The assistant is temporarily unavailable. Please try again later.' },
};

export function refuse(code: RefusalCode): Response {
  const { status, text } = REFUSALS[code];
  return Response.json({ error: { code, text } }, { status, headers: { 'Cache-Control': 'no-store' } });
}

export async function handleChat(request: Request, env: ChatEnv): Promise<Response> {
  if (request.method !== 'POST') {
    return new Response(null, { status: 405, headers: { Allow: 'POST' } });
  }
  if (env.ASSISTANT_ENABLED !== 'true' || !env.ANTHROPIC_API_KEY) return refuse('disabled');
  return refuse('unavailable');
}
