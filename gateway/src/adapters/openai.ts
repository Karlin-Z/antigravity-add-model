import type { OpenAIMessage } from '../mapper.js';
import type { StreamChunk, StreamUsage, ModelAdapter } from './types.js';
import { poolFetch } from '../http-pool.js';
import { resolveEffort } from '../reasoning-effort.js';
import { logger } from '../logger.js';
import { parseToolArgs } from '../utils/parse-tool-args.js';
import { openAIEndpoint, workersAIBaseUrl } from '../provider-endpoints.js';

/**
 * Known field names that providers use to emit reasoning/thinking content.
 * Checked at both the choice-level and delta-level in streaming responses,
 * and at the message-level in non-streaming responses.
 */
const REASONING_FIELD_NAMES = new Set([
  'reasoning_content',
  'reasoning',
  'reasoning_text',
  'thinking',
  'thinking_content',
  'reasoning_content_blocks',
  'reasoning_details',
]);

/**
 * Extract reasoning content from an object by checking all known field names.
 * Returns the first non-empty string found, or null.
 */
function extractReasoning(obj: Record<string, unknown> | null | undefined): string | null {
  if (!obj) return null;
  for (const field of REASONING_FIELD_NAMES) {
    const val = obj[field];
    if (typeof val === 'string' && val.length > 0) return val;
  }
  return null;
}

function finiteCount(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : undefined;
}

/**
 * Parse a provider usage object into the gateway's normalized shape.
 * OpenAI-compatible endpoints report cached prefix reads in several places:
 * `prompt_tokens_details.cached_tokens`, `prompt_cache_hit_tokens` (DeepSeek) or
 * `cache_read_input_tokens` (Anthropic-style proxies).
 */
export function extractUsage(raw: unknown): StreamUsage | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const usage = raw as Record<string, unknown>;
  const details =
    usage.prompt_tokens_details && typeof usage.prompt_tokens_details === 'object'
      ? (usage.prompt_tokens_details as Record<string, unknown>)
      : undefined;
  const promptTokens = finiteCount(usage.prompt_tokens);
  const completionTokens = finiteCount(usage.completion_tokens);
  const cachedTokens =
    finiteCount(details?.cached_tokens) ??
    finiteCount(usage.prompt_cache_hit_tokens) ??
    finiteCount(usage.cache_read_input_tokens) ??
    0;
  if (promptTokens === undefined && completionTokens === undefined && cachedTokens === 0) return null;
  return { promptTokens, completionTokens, cachedTokens };
}


export class OpenAICompatAdapter implements ModelAdapter {
  provider: string;
  protected baseUrl: string;
  protected apiKey: string;
  protected supportsImages: boolean;

  constructor(provider: string, baseUrl: string, apiKey: string) {
    if (provider === 'workers-ai') workersAIBaseUrl(baseUrl);
    this.provider = provider;
    // Validation and joining happen in one helper shared with model discovery.
    openAIEndpoint(baseUrl, 'chat/completions');
    this.baseUrl = baseUrl;
    this.apiKey = apiKey;
    this.supportsImages = true;
  }

  async *stream(
    model: string,
    messages: OpenAIMessage[],
    tools?: Record<string, unknown>,
    config?: Record<string, unknown>,
    signal?: AbortSignal,
    system?: string,
  ): AsyncGenerator<StreamChunk> {
    // If system instruction provided and no system message exists, prepend it
    const finalMessages = system && !messages.some(m => m.role === 'system')
      ? [{ role: 'system' as const, content: system }, ...messages]
      : messages;
    const body = this.buildRequest(model, finalMessages, tools, config);
    const response = await this.fetchWithRetry(body, signal, config);

    if (!this.isStreaming(response)) {
      const data = await response.json() as any;
      const usage = extractUsage(data?.usage);
      const choice = data.choices?.[0];
      // Universal reasoning extraction: check all known field names
      const reason = choice?.message ? extractReasoning(choice.message) : null;
      if (reason) {
        yield { type: 'thought', content: reason };
      }
      if (choice?.message?.content) {
        const text = choice.message.content;
        // Universal <think> tag parsing for any model
        const thinkMatch = text.match(/<think>([\s\S]*?)<\/think>([\s\S]*)/);
        if (thinkMatch) {
          if (thinkMatch[1].trim()) yield { type: 'thought', content: thinkMatch[1] };
          if (thinkMatch[2].trim()) yield { type: 'text', content: thinkMatch[2] };
        } else {
          yield { type: 'text', content: text };
        }
      }
      if (choice?.message?.tool_calls) {
        for (const tc of choice.message.tool_calls) {
          const args = this.parseToolArgs(tc.function.arguments);
          yield { type: 'tool-call', name: tc.function.name, args };
        }
      }
      if (usage) yield { type: 'usage', usage };
      return;
    }

    const reader = response.body!.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    const toolCallBuffers = new Map<number, { id?: string; name?: string; arguments: string }>();
    let thinkBuffer = '';
    let inThinkTag = false;
    let capturedSessionId: string | undefined;

    function* processContent(text: string): Generator<StreamChunk> {
      // Universal <think> tag parsing for any model
      if (inThinkTag) {
        const endIdx = text.indexOf('</think>');
        if (endIdx >= 0) {
          thinkBuffer += text.slice(0, endIdx);
          yield { type: 'thought', content: thinkBuffer, sessionId: capturedSessionId };
          thinkBuffer = '';
          inThinkTag = false;
          const after = text.slice(endIdx + 8);
          if (after) yield* processContent(after);
        } else {
          thinkBuffer += text;
        }
        return;
      }
      const startIdx = text.indexOf('<think>');
      if (startIdx >= 0) {
        if (startIdx > 0) yield { type: 'text', content: text.slice(0, startIdx), sessionId: capturedSessionId };
        inThinkTag = true;
        const rest = text.slice(startIdx + 7);
        const endIdx = rest.indexOf('</think>');
        if (endIdx >= 0) {
          yield { type: 'thought', content: rest.slice(0, endIdx), sessionId: capturedSessionId };
          inThinkTag = false;
          const after = rest.slice(endIdx + 8);
          if (after) yield* processContent(after);
        } else {
          thinkBuffer = rest;
        }
        return;
      }
      yield { type: 'text', content: text };
    }

    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() || '';
        for (const line of lines) {
          const trimmed = line.trim();
          if (!trimmed.startsWith('data: ')) continue;
          const data = trimmed.slice(6).trim();
          if (data === '[DONE]') {
            for (const [, pending] of toolCallBuffers) yield { type: 'tool-call', name: pending.name || 'unknown', args: this.parseToolArgs(pending.arguments) };
            toolCallBuffers.clear();
            if (thinkBuffer) yield { type: 'thought', content: thinkBuffer };
            return;
          }
          let chunk: any;
          try { chunk = JSON.parse(data); } catch { continue; }
          if (chunk.error || chunk.type === 'error') throw new Error(`[${this.provider}] Upstream reported a stream error`);
          // Capture session_id from OpenCode Go response (may appear on any chunk)
          if (chunk.session_id && !capturedSessionId) {
            capturedSessionId = chunk.session_id;
          }
          const choice = chunk.choices?.[0];
          // The final OpenAI usage chunk normally carries `choices: []`, so it
          // must be captured before the no-choice fast path below.
          const usage = extractUsage(chunk.usage);
          if (usage) yield { type: 'usage', usage };
          if (!choice) continue;
          const delta = choice.delta || {};
          // Universal reasoning extraction: check delta-level fields first
          const deltaReason = extractReasoning(delta);
          if (deltaReason) {
            yield { type: 'thought', content: deltaReason, sessionId: capturedSessionId };
          }
          // Some providers put reasoning at the choice level (not inside delta)
          if (!deltaReason) {
            const choiceReason = extractReasoning(choice);
            if (choiceReason) {
              yield { type: 'thought', content: choiceReason, sessionId: capturedSessionId };
            }
          }
          if (delta.content) {
            yield* processContent(delta.content);
          }
          if (delta.tool_calls) {
            for (const tc of delta.tool_calls) {
              const idx = tc.index;
              if (!toolCallBuffers.has(idx)) toolCallBuffers.set(idx, { arguments: '' });
              const buf = toolCallBuffers.get(idx)!;
              if (tc.id) buf.id = tc.id;
              if (tc.function?.name) buf.name = tc.function.name;
              if (tc.function?.arguments) buf.arguments += tc.function.arguments;
            }
          }
          if (choice.finish_reason === 'tool_calls') {
            for (const [, buf] of toolCallBuffers) {
              yield { type: 'tool-call', name: buf.name || 'unknown', args: this.parseToolArgs(buf.arguments) };
            }
            toolCallBuffers.clear();
          }
        }
      }
      // Flush any remaining think buffer on stream end
      if (thinkBuffer) {
        yield { type: 'thought', content: thinkBuffer, sessionId: capturedSessionId };
        thinkBuffer = '';
      }
      if (toolCallBuffers.size > 0) {
        for (const [, buf] of toolCallBuffers) {
          yield { type: 'tool-call', name: buf.name || 'unknown', args: this.parseToolArgs(buf.arguments) };
        }
        toolCallBuffers.clear();
      }
    } finally {
      reader.releaseLock();
    }
  }

  // Providers that support OpenAI-specific params like reasoning_effort
  // (kept for potential future per-provider guards; effort is now driven by model config)
  private static REASONING_PROVIDERS = new Set(['openai', 'zen', 'opencode-go', 'nvidia', 'openrouter', 'groq', 'minimax']);

  protected buildRequest(
    model: string,
    messages: OpenAIMessage[],
    tools?: Record<string, unknown>,
    config?: Record<string, unknown>,
  ): Record<string, unknown> {
    const body: Record<string, unknown> = {
      model,
      messages: this.serializeMessages(messages),
      stream: true,
      stream_options: { include_usage: true },
    };
    if (tools && Object.keys(tools).length > 0) {
      body.tools = Object.entries(tools).map(([name, tool]: [string, any]) => ({
        type: 'function',
        function: { name, description: tool.description || '', parameters: tool.parameters || {} },
      }));
    }
    if (config?.maxTokens) body.max_tokens = config.maxTokens;
    if (config?.temperature != null) body.temperature = config.temperature;
    if (config?.topP != null) body.top_p = config.topP;
    if ((config as any)?.stopSequences?.length) body.stop = (config as any).stopSequences;
    // Reasoning effort: 统一由 resolveEffort 决定（显式 > 解析名 > 别名 > includeThoughts 兜底）。
    const effort = resolveEffort(config, model, (config as any)?.aliasModel);
    if (effort && effort !== 'default') body.reasoning_effort = effort;
    if (config?.compactionEffort && this.provider === 'openrouter') {
      delete body.reasoning_effort;
      body.reasoning = config.compactionEffort === 'none'
        ? { effort: 'none', enabled: false }
        : { effort: config.compactionEffort, enabled: true };
    }
    // SiliconFlow's DeepSeek V3.1 endpoint requires thinking disabled with tools.
    if (this.provider === 'siliconflow' && body.tools && /deepseek-v3\.1(?:$|[-/])/i.test(model)) body.enable_thinking = false;
    return body;
  }

  protected serializeMessages(messages: OpenAIMessage[]): any[] {
    return messages.map(m => {
      const out: any = { role: m.role };
      if (Array.isArray(m.content)) {
        const cleaned = m.content.map((part: any) => {
          if (part && part.type === 'image_url' && part.image_url && part.image_url.url) {
            const u = part.image_url.url;
            if (!/^(https?:|data:|file:)/i.test(u)) return null;
          }
          if (part && part.type === 'text' && typeof part.text === 'string') {
            return { type: 'text', text: part.text };
          }
          return part;
        }).filter(Boolean);
        out.content = cleaned.length === 0 ? '' : cleaned;
      } else {
        // Null content (emitted by the mapper for tool-call-only assistant
        // turns) is spec-legal but rejected as "illegal" by strict gateways —
        // normalize to '' which is accepted everywhere null is.
        out.content = m.content ?? '';
      }
      if (m.tool_calls) out.tool_calls = m.tool_calls;
      if (m.tool_call_id) out.tool_call_id = m.tool_call_id;
      if (m.reasoning_content) out.reasoning_content = m.reasoning_content;
      return out;
    });
  }

  protected buildHeaders(config?: Record<string, unknown>): Record<string, string> {
    return {
      'Content-Type': 'application/json',
      'Authorization': `Bearer ${this.apiKey}`,
    };
  }

  protected async fetchWithRetry(body: Record<string, unknown>, signal?: AbortSignal, config?: Record<string, unknown>): Promise<Response> {
    const send = () => poolFetch(openAIEndpoint(this.baseUrl, 'chat/completions'), {
      method: 'POST',
      headers: this.buildHeaders(config),
      body: JSON.stringify(body),
      signal,
      redirect: 'error',
    });
    let response = await send();
    if (!response.ok) {
      const err = await response.text().catch(() => 'unknown');
      // Some OpenAI-compatible endpoints reject stream_options outright. Drop it
      // and retry once so usage reporting never breaks generation.
      if (response.status === 400 && body.stream_options && /stream_options|include_usage/i.test(err)) {
        delete body.stream_options;
        logger.warn(`[${this.provider}] endpoint rejected stream_options; retrying without usage reporting`);
        response = await send();
        if (response.ok) return response;
      }
      // 上游拒绝 effort 值时给出明确提示：否则用户只会看到“莫名 400”。
      if (response.status === 400 && body.reasoning_effort !== undefined && /reasoning[_-]?effort/i.test(err)) {
        logger.warn(`[${this.provider}] 上游拒绝 reasoning_effort=${String(body.reasoning_effort)}，请在 IDE 模型设置或 reasoning-effort.json 中改用受支持的档位`);
      }
      // Debug-level exact body: 400s like "[1214] messages illegal" are only
      // diagnosable with the precise payload. Never logged at default levels.
      logger.debug(`[${this.provider}] rejected body for ${body['model']}`, {
        body: JSON.stringify(body).substring(0, 4000),
      });
      const detail = response.ok ? err : await response.text().catch(() => err);
      throw new Error(`[${this.provider}] API error ${response.status}: ${detail}`);
    }
    return response;
  }

  protected isStreaming(res: Response): boolean {
    const ct = (res.headers.get('content-type') || '').toLowerCase();
    return ct.includes('text/event-stream') || ct.includes('application/x-ndjson');
  }

  protected parseToolArgs(raw: string): Record<string, unknown> {
    return parseToolArgs(raw);
  }
}
