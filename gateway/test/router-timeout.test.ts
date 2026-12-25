import { test } from 'node:test';
import assert from 'node:assert/strict';
import { setTimeout as wait } from 'node:timers/promises';
import { Router } from '../src/router.js';
import type { ModelAdapter, StreamChunk } from '../src/adapters/types.js';
import type { ModelResolver } from '../src/models.js';

function createMockRouter(adapter: ModelAdapter): Router {
  const resolver = {
    routingMode: 'priority-chain',
    defaultProvider: 'openai',
    defaultModel: undefined,
    getDefaultModel: () => undefined,
    getProvidersForModel: () => ['openai'],
    getFallbackModels: (model: string) => [model],
    resolve: (model: string) => model,
    getProviderMap: () => ({}),
  } as unknown as ModelResolver;
  const router = new Router([], resolver, { retries: 0, backoffMs: 1 });
  (router as unknown as { adapters: Map<string, ModelAdapter> }).adapters.set('openai', adapter);
  return router;
}

test('router aborts when upstream emits no output before requestTimeoutMs', async () => {
  const adapter: ModelAdapter = {
    id: 'openai',
    async *stream(_model, _messages, _tools, _config, signal) {
      await wait(500, undefined, { signal });
      yield { type: 'text', content: 'late' };
    },
  };
  const router = createMockRouter(adapter);
  const started = Date.now();
  await assert.rejects(async () => {
    for await (const _chunk of router.execute(['openai'], 'mock', [], undefined, { requestTimeoutMs: 80 })) {
      // consume stream
    }
  });
  const elapsed = Date.now() - started;
  assert.ok(elapsed >= 60 && elapsed < 350, `expected abort near 80ms, got ${elapsed}ms`);
});

test('router extends timeout while upstream keeps streaming chunks past requestTimeoutMs', async () => {
  const adapter: ModelAdapter = {
    id: 'openai',
    async *stream(_model, _messages, _tools, _config, signal): AsyncGenerator<StreamChunk> {
      for (let i = 1; i <= 6; i++) {
        await wait(25, undefined, { signal });
        yield { type: 'text', content: `part-${i}` };
      }
    },
  };
  const router = createMockRouter(adapter);
  const parts: string[] = [];
  for await (const chunk of router.execute(['openai'], 'mock', [], undefined, { requestTimeoutMs: 80 })) {
    if (chunk.type === 'text') parts.push(chunk.content);
  }
  assert.deepEqual(parts, ['part-1', 'part-2', 'part-3', 'part-4', 'part-5', 'part-6']);
});

test('router aborts when active stream stalls beyond requestTimeoutMs', async () => {
  const adapter: ModelAdapter = {
    id: 'openai',
    async *stream(_model, _messages, _tools, _config, signal): AsyncGenerator<StreamChunk> {
      yield { type: 'text', content: 'first' };
      await wait(500, undefined, { signal });
      yield { type: 'text', content: 'never' };
    },
  };
  const router = createMockRouter(adapter);
  const parts: string[] = [];
  const started = Date.now();
  await assert.rejects(async () => {
    for await (const chunk of router.execute(['openai'], 'mock', [], undefined, { requestTimeoutMs: 80 })) {
      if (chunk.type === 'text') parts.push(chunk.content);
    }
  });
  const elapsed = Date.now() - started;
  assert.deepEqual(parts, ['first']);
  assert.ok(elapsed >= 60 && elapsed < 350, `expected stall abort near 80ms, got ${elapsed}ms`);
});
