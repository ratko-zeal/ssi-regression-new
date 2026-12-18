import { describe, expect, it } from 'vitest';
import { handleChat, REFUSALS } from './chat';

const post = () => new Request('https://x/api/chat', { method: 'POST', body: '{}' });

describe('chat endpoint scaffold', () => {
  it('only accepts POST', async () => {
    const res = await handleChat(new Request('https://x/api/chat'), {});
    expect(res.status).toBe(405);
  });

  it('answers disabled when the kill switch is off or the key is missing', async () => {
    for (const env of [{}, { ASSISTANT_ENABLED: 'false', ANTHROPIC_API_KEY: 'k' }, { ASSISTANT_ENABLED: 'true' }]) {
      const res = await handleChat(post(), env);
      expect(res.status).toBe(503);
      expect(await res.json()).toEqual({ error: { code: 'disabled', text: REFUSALS.disabled.text } });
    }
  });
});
