import { describe, it, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { reasoningStore, saveReasoning, injectReasoning, cleanupReasoningStore, computeAssistantFingerprint } from '../src/engine.js';
import * as db from '../src/db.js';
import { extractUsage, OpenAICompatAdapter } from '../src/adapters/openai.js';

describe('ReasoningStore TTL', () => {
  beforeEach(() => {
    // Clear the store before each test
    reasoningStore.clear();
  });

  it('should store and retrieve reasoning', () => {
    saveReasoning('conv1', 'thought1');
    saveReasoning('conv1', 'thought2');

    const entry = reasoningStore.get('conv1');
    assert.ok(entry);
    assert.equal(entry.data.length, 2);
    assert.equal(entry.data[0], 'thought1');
    assert.equal(entry.data[1], 'thought2');
  });

  it('should have timestamp on entries', () => {
    const before = Date.now();
    saveReasoning('conv1', 'thought1');
    const after = Date.now();

    const entry = reasoningStore.get('conv1');
    assert.ok(entry);
    assert.ok(entry.timestamp >= before);
    assert.ok(entry.timestamp <= after);
  });

  it('should cleanup expired entries', () => {
    saveReasoning('conv1', 'thought1');

    const entry = reasoningStore.get('conv1');
    assert.ok(entry);

    // Manually set timestamp to past (超过 24 小时 TTL)
    entry.timestamp = Date.now() - (25 * 60 * 60 * 1000); // 25 hours ago

    // Run cleanup
    cleanupReasoningStore();

    // Entry should be deleted
    assert.ok(!reasoningStore.has('conv1'));
  });

  it('should keep non-expired entries', () => {
    saveReasoning('conv1', 'thought1');

    const entry = reasoningStore.get('conv1');
    assert.ok(entry);

    // Entry is fresh, should not be cleaned up
    cleanupReasoningStore();

    assert.ok(reasoningStore.has('conv1'));
  });

  it('should enforce max size by deleting oldest entries', () => {
    // Add entries with varying timestamps
    for (let i = 0; i < 10; i++) {
      saveReasoning(`conv${i}`, `thought${i}`);
    }

    // Manually set some entries to be older
    const entry0 = reasoningStore.get('conv0');
    const entry1 = reasoningStore.get('conv1');
    if (entry0) entry0.timestamp = Date.now() - 1000;
    if (entry1) entry1.timestamp = Date.now() - 2000;

    // Run cleanup - should delete oldest entries
    cleanupReasoningStore();

    // Should still have entries (not all expired yet)
    assert.ok(reasoningStore.size > 0);
  });
});

describe('injectReasoning', () => {
  beforeEach(() => {
    reasoningStore.clear();
  });

  it('should inject reasoning into messages', () => {
    const messages = [
      { role: 'user', content: 'Hello' },
      { role: 'assistant', content: 'Hi there' },
    ];

    saveReasoning('conv1', 'thinking about greeting');

    injectReasoning(messages, 'conv1');

    assert.equal(messages[1].reasoning_content, 'thinking about greeting');
  });

  it('should handle no stored reasoning', () => {
    const messages = [
      { role: 'user', content: 'Hello' },
      { role: 'assistant', content: 'Hi there' },
    ];

    injectReasoning(messages, 'conv1');

    // Should set fallback reasoning
    assert.ok(messages[1].reasoning_content);
  });
});

describe('attention fingerprint stability', () => {
  beforeEach(() => {
    reasoningStore.clear();
  });

  const toolCalls = [{ name: 'read_file', args: { path: 'a.ts', limit: 20 } }];

  it('ignores key order and regenerated tool_call ids', () => {
    const plain = computeAssistantFingerprint({ content: '', toolCalls });
    const reordered = computeAssistantFingerprint({
      content: '',
      toolCalls: [
        {
          id: 'call_x_7',
          type: 'function',
          function: { name: 'read_file', arguments: JSON.stringify({ limit: 20, path: 'a.ts' }) },
        },
      ],
    });
    assert.ok(plain);
    assert.equal(plain, reordered);
  });

  it('never shifts historical reasoning when a later assistant turn has no thought', () => {
    const thoughtA = 'gateway thought A';
    saveReasoning('conv-drift', thoughtA, computeAssistantFingerprint({ content: '', toolCalls }));

    // The client replays the first turn, then a planner-style assistant turn
    // that never passed through the gateway (so it has no stored thought).
    const assistantA = {
      role: 'assistant' as const,
      content: null,
      tool_calls: [{ id: 'call_read_file_1', type: 'function' as const, function: { name: 'read_file', arguments: JSON.stringify({ path: 'a.ts', limit: 20 }) } }],
    };
    const assistantPlanner = { role: 'assistant' as const, content: 'planner reply' };
    const messages = [
      { role: 'user' as const, content: 'task' },
      assistantA,
      { role: 'tool' as const, tool_call_id: 'call_read_file_1', content: 'file body' },
      { role: 'user' as const, content: 'continue' },
      assistantPlanner,
      { role: 'user' as const, content: 'next' },
    ];

    injectReasoning(messages, 'conv-drift');

    assert.equal(assistantA.reasoning_content, thoughtA);
    assert.notEqual(assistantPlanner.reasoning_content, thoughtA);
  });

  it('anchors repeated identical assistant turns to distinct ordinals', () => {
    const fp = computeAssistantFingerprint({ content: '', toolCalls });
    saveReasoning('conv-ordinal', 'first read', fp, 0);
    saveReasoning('conv-ordinal', 'second read', fp, 1);

    const mk = () => ({
      role: 'assistant' as const,
      content: null,
      tool_calls: [{ id: `call_${Math.random()}`, type: 'function' as const, function: { name: 'read_file', arguments: JSON.stringify({ path: 'a.ts', limit: 20 }) } }],
    });
    const first = mk();
    const second = mk();
    const messages = [
      { role: 'user' as const, content: 'go' },
      first,
      { role: 'tool' as const, tool_call_id: 'x', content: 'body' },
      second,
      { role: 'tool' as const, tool_call_id: 'y', content: 'body' },
    ];

    injectReasoning(messages, 'conv-ordinal');

    assert.equal(first.reasoning_content, 'first read');
    assert.equal(second.reasoning_content, 'second read');
  });
});

describe('reasoning 缓存的生命周期清理', () => {
  it('pruneReasoningCache 删除过期记录并保留未过期记录', () => {
    const longAgo = Date.now() - 100 * 60 * 60 * 1000;
    db.upsertReasoningCache('conv-prune', 'fp#0', 'old', longAgo);
    db.upsertReasoningCache('conv-prune', 'fp#1', 'fresh');

    db.pruneReasoningCache(72 * 60 * 60 * 1000);

    const loaded = db.loadReasoningCache('conv-prune');
    assert.equal(loaded.has('fp#0'), false);
    assert.equal(loaded.get('fp#1'), 'fresh');
  });

  it('deleteSession 同时清掉该会话的 reasoning 缓存', () => {
    db.upsertReasoningCache('conv-del', 'fp#0', 'text');
    assert.equal(db.loadReasoningCache('conv-del').size, 1);

    db.deleteSession('conv-del');

    assert.equal(db.loadReasoningCache('conv-del').size, 0);
  });
});

describe('upstream usage reporting', () => {  it('parses cached token fields from all known shapes', () => {
    assert.deepEqual(extractUsage({ prompt_tokens: 100, completion_tokens: 5, prompt_tokens_details: { cached_tokens: 80 } }), {
      promptTokens: 100,
      completionTokens: 5,
      cachedTokens: 80,
    });
    assert.deepEqual(extractUsage({ prompt_tokens: 100, prompt_cache_hit_tokens: 60 }), {
      promptTokens: 100,
      completionTokens: undefined,
      cachedTokens: 60,
    });
    assert.equal(extractUsage(null), null);
    assert.equal(extractUsage({}), null);
  });

  it('requests include_usage and emits the usage-only chunk', async () => {
    let seenBody: any;
    const server = createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on('data', (chunk) => chunks.push(Buffer.from(chunk)));
      req.on('end', () => {
        seenBody = JSON.parse(Buffer.concat(chunks).toString('utf8'));
        res.writeHead(200, { 'content-type': 'text/event-stream' });
        res.write('data: {"choices":[{"delta":{"content":"hi"}}]}\n\n');
        res.write('data: {"choices":[],"usage":{"prompt_tokens":1200,"completion_tokens":15,"prompt_tokens_details":{"cached_tokens":1024}}}\n\n');
        res.end('data: [DONE]\n\n');
      });
    });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    const port = (server.address() as any).port;
    try {
      const adapter = new OpenAICompatAdapter('fixture', `http://127.0.0.1:${port}/v1`, 'fixture-key');
      const usage: any[] = [];
      for await (const chunk of adapter.stream('fixture-model', [{ role: 'user', content: 'Hi' }], undefined, {})) {
        if (chunk.type === 'usage') usage.push(chunk.usage);
      }
      assert.deepEqual(seenBody.stream_options, { include_usage: true });
      assert.deepEqual(usage, [{ promptTokens: 1200, completionTokens: 15, cachedTokens: 1024 }]);
    } finally {
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }
  });
});
