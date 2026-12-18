// Cloudflare Worker entry (Workers + static assets, spec §6). Static files are served by the
// assets binding without running this code; wrangler.jsonc routes only /api/* here.
import { type ChatEnv, handleChat } from './chat';

export interface Env extends ChatEnv {
  ASSETS: Fetcher;
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const { pathname } = new URL(request.url);
    if (pathname === '/api/chat') return handleChat(request, env);
    if (pathname.startsWith('/api/')) return Response.json({ error: { code: 'not_found' } }, { status: 404 });
    return env.ASSETS.fetch(request);
  },
} satisfies ExportedHandler<Env>;
