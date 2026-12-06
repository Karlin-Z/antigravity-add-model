import { createHash } from 'node:crypto';
import { getEffortForModel } from './reasoning-effort.js';
import { config } from './config.js';
import { providerRegistry } from './provider-registry.js';
import { logger } from './logger.js';
import { Router } from './router.js';
import { modelResolver } from './models.js';
import { reload as reloadReasoningEffort } from './reasoning-effort.js';
import { ANTIGRAVITY_CONTEXT } from './antigravity-context.js';
import { registerBuiltinPlugins } from './plugins/builtin-plugins.js';
import { toolCapabilityRegistry, ToolCapabilityRegistry } from './tool-capabilities.js';
import { normalizeToolCall } from './tool-normalizer.js';
import type { MappedRequest } from './mapper.js';
import type { OpenAIMessage } from './mapper.js';

// Ensure built-in plugins are registered at module load time
registerBuiltinPlugins();

export function extractConvId(requestId: string): string {
  const parts = requestId?.split('/') || [];
  return parts.length >= 2 ? parts.slice(0, 2).join('/') : requestId;
}

interface ReasoningEntry {
  data: string[];
  /** 以 assistant 回合内容指纹为键的精确映射，避免按倒数下标注入导致历史前缀漂移。 */
  byFingerprint: Map<string, string>;
  timestamp: number;
}

const REASONING_MAX_FINGERPRINTS = 500;

const REASONING_TTL_MS = 30 * 60 * 1000; // 30 minutes
const REASONING_MAX_SIZE = 1000;

export const reasoningStore = new Map<string, ReasoningEntry>();

export function cleanupReasoningStore(): void {
  const now = Date.now();
  for (const [key, entry] of reasoningStore) {
    if (now - entry.timestamp > REASONING_TTL_MS) {
      reasoningStore.delete(key);
    }
  }

  // Enforce max size (delete oldest)
  if (reasoningStore.size > REASONING_MAX_SIZE) {
    const entries = Array.from(reasoningStore.entries())
      .sort((a, b) => a[1].timestamp - b[1].timestamp);
    const toDelete = entries.slice(0, entries.length - REASONING_MAX_SIZE);
    for (const [key] of toDelete) {
      reasoningStore.delete(key);
    }
  }
}

/** 稳定排序的 JSON 序列化：键序不同但语义相同的对象得到同一字符串。 */
function canonicalJson(value: unknown): string {
  if (value === null || value === undefined) return 'null';
  if (typeof value !== 'object') return JSON.stringify(value) ?? 'null';
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(',')}]`;
  const record = value as Record<string, unknown>;
  const keys = Object.keys(record)
    .filter((key) => record[key] !== undefined)
    .sort();
  return `{${keys.map((key) => `${JSON.stringify(key)}:${canonicalJson(record[key])}`).join(',')}}`;
}

function textOfContent(content: unknown): string {
  if (typeof content === 'string') return content;
  if (!Array.isArray(content)) return '';
  return content
    .map((part) =>
      part && typeof part === 'object' && (part as { type?: unknown }).type === 'text' && typeof (part as { text?: unknown }).text === 'string'
        ? (part as { text: string }).text
        : '',
    )
    .join('');
}

function fingerprintToolCalls(toolCalls: unknown): { name: string; args: unknown }[] {
  if (!Array.isArray(toolCalls)) return [];
  const calls: { name: string; args: unknown }[] = [];
  for (const raw of toolCalls) {
    if (!raw || typeof raw !== 'object') continue;
    const entry = raw as Record<string, unknown>;
    const fn = entry.function && typeof entry.function === 'object' ? (entry.function as Record<string, unknown>) : undefined;
    const name = typeof fn?.name === 'string' ? fn.name : typeof entry.name === 'string' ? entry.name : '';
    const rawArgs = fn ? fn.arguments : entry.args;
    let args: unknown = rawArgs ?? {};
    if (typeof rawArgs === 'string') {
      try {
        args = JSON.parse(rawArgs || '{}');
      } catch {
        args = rawArgs;
      }
    }
    calls.push({ name, args });
  }
  return calls;
}

/**
 * assistant 回合的内容指纹：优先用工具调用（名称 + 规范化参数，忽略会被重新编号的 id），
 * 其次用正文文本。指纹用于把 reasoning_content 精确挂回它原本所属的历史回合。
 */
export function computeAssistantFingerprint(input: { content?: unknown; toolCalls?: unknown }): string {
  const calls = fingerprintToolCalls(input.toolCalls);
  if (calls.length > 0) {
    try {
      return createHash('sha256').update(`calls:${canonicalJson(calls)}`).digest('hex');
    } catch {
      return '';
    }
  }
  const text = textOfContent(input.content).trim();
  if (!text) return '';
  return createHash('sha256').update(`text:${text}`).digest('hex');
}

function fallbackReasoning(msg: OpenAIMessage): string {
  const c = msg.content;
  return typeof c === 'string' && c ? c : ' ';
}

export function saveReasoning(convId: string, thoughtText: string, fingerprint?: string): void {
  cleanupReasoningStore();
  const existing = reasoningStore.get(convId);
  if (existing) {
    existing.data.push(thoughtText);
    existing.timestamp = Date.now();
    if (fingerprint) {
      existing.byFingerprint.delete(fingerprint);
      existing.byFingerprint.set(fingerprint, thoughtText);
      while (existing.byFingerprint.size > REASONING_MAX_FINGERPRINTS) {
        const oldest = existing.byFingerprint.keys().next().value;
        if (oldest === undefined) break;
        existing.byFingerprint.delete(oldest);
      }
    }
  } else {
    reasoningStore.set(convId, {
      data: [thoughtText],
      byFingerprint: fingerprint ? new Map([[fingerprint, thoughtText]]) : new Map(),
      timestamp: Date.now(),
    });
  }
}

export function injectReasoning(messages: OpenAIMessage[], convId: string): void {
  const entry = reasoningStore.get(convId);
  if (!entry) {
    // Ensure all assistant messages have reasoning_content even when no store
    for (const msg of messages) {
      if (msg.role === 'assistant' && !msg.reasoning_content) msg.reasoning_content = fallbackReasoning(msg);
    }
    return;
  }
  // 生产路径：按内容指纹精确回挂，绝不按倒数下标覆盖历史，从而保证前缀稳定、命中上游缓存。
  if (entry.byFingerprint.size > 0) {
    for (const msg of messages) {
      if (msg.role !== 'assistant' || msg.reasoning_content) continue;
      const fp = computeAssistantFingerprint({ content: msg.content, toolCalls: msg.tool_calls });
      const stored = fp ? entry.byFingerprint.get(fp) : undefined;
      msg.reasoning_content = stored ?? fallbackReasoning(msg);
    }
    return;
  }
  // 兼容路径：无指纹记录的旧数据仍按原有下标逻辑回填。
  // Collect assistant message indices in chronological order
  const asstIdxs: number[] = [];
  for (let i = 0; i < messages.length; i++) {
    if (messages[i].role === 'assistant') asstIdxs.push(i);
  }
  // Inject store entries into the LAST N assistant messages
  // The reasoning store grows in response order (oldest first).
  // Assistant messages in the request are also chronological.
  // Each response adds one assistant message, so store[N] corresponds
  // to the (asstCount - storeLen + N)-th assistant message from the end.
  const injectCount = Math.min(entry.data.length, asstIdxs.length);
  const msgOffset = asstIdxs.length - injectCount;
  const storeOffset = entry.data.length - injectCount;
  for (let i = 0; i < injectCount; i++) {
    const msg = messages[asstIdxs[msgOffset + i]];
    msg.reasoning_content = entry.data[storeOffset + i];
  }
  // Old assistant messages (before this session) need a fallback
  for (let i = 0; i < msgOffset; i++) {
    const msg = messages[asstIdxs[i]];
    if (!msg.reasoning_content) msg.reasoning_content = fallbackReasoning(msg);
  }
}

let router: Router;

export function getRouter(): Router {
  if (!router) {
    router = new Router(config.providers, modelResolver, { retries: config.retries, backoffMs: config.backoffMs });
  }
  return router;
}

export function reloadRouter(): void {
  config.reload();
  providerRegistry.clearAdapterCache();
  if (router) {
    router.updateProviders(config.providers, { retries: config.retries, backoffMs: config.backoffMs });
  }
  modelResolver.reload();
  reloadReasoningEffort();
  logger.info('[engine] Router, config, and model maps reloaded');
}

/**
 * Normalize a tool call from an external LLM.
 * Uses the ToolNormalizer to fix names, params, types, and defaults.
 * Falls back to simple internal-param stripping if normalizer doesn't apply.
 */
const ANTIGRAVITY_INTERNAL_ONLY = new Set([
  'toolAction', 'toolSummary', 'ToolAction', 'ToolSummary',
]);

/**
 * 仅剥离未在当前工具 Schema 中声明的 Antigravity 内部参数。
 * 若工具 Schema 显式声明了该参数（例如新版 run_command 的必填参数 toolSummary），则予以保留。
 */
export function stripUndeclaredInternalArgs(
  args: Record<string, unknown>,
  toolName: string,
  registry?: ToolCapabilityRegistry,
): Record<string, unknown> {
  const schema = registry?.getSchema(registry.resolveName(toolName));
  const declaredKeys = schema
    ? new Set(Object.keys(schema.params).map(k => k.toLowerCase()))
    : null;
  const cleaned: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(args)) {
    if (ANTIGRAVITY_INTERNAL_ONLY.has(key) && (!declaredKeys || !declaredKeys.has(key.toLowerCase()))) {
      continue;
    }
    cleaned[key] = value;
  }
  return cleaned;
}

function normalizeToolArgs(args: Record<string, unknown>, toolName: string): Record<string, unknown> {
  // First: strip Antigravity internal params unless declared by the tool schema
  const cleaned = stripUndeclaredInternalArgs(args, toolName);
  if (Object.keys(cleaned).length === 0) return args;

  // Second: run through the tool normalizer for schema-aware fixes
  const result = normalizeToolCall(toolName, cleaned);
  if (result.warnings) {
    logger.info(`[normalizer] ${result.warnings.join('; ')}`);
  }
  return result.args;
}

export interface TokenUsage {
  promptTokens?: number;
  completionTokens?: number;
  cachedTokens?: number;
}

export type StreamResponseChunk =
  | { type: 'text'; content: string; provider?: string; resolvedModel?: string; sessionId?: string }
  | { type: 'thought'; content: string; provider?: string; resolvedModel?: string; sessionId?: string }
  | { type: 'tool-call'; name: string; args: Record<string, unknown>; provider?: string; resolvedModel?: string }
  | { type: 'usage'; usage: TokenUsage; provider?: string; resolvedModel?: string }
  | { type: 'attempt'; provider: string; resolvedModel: string; attempt: number; status: string; fallback?: boolean };

export async function* streamResponse(
  mapped: MappedRequest,
  modelId?: string,
  abortSignal?: AbortSignal,
): AsyncGenerator<StreamResponseChunk> {
  const model = modelId || 'default';
  const r = getRouter();
  const providerIds = config.providers.filter(p => p.enabled).sort((a,b) => a.priority - b.priority).map(p => p.id);

    logger.info(`Intercept: ${model}`, {
      messageCount: mapped.messages.length,
      hasTools: !!mapped.tools && Object.keys(mapped.tools).length > 0,
      hasSystem: !!mapped.system,
      contextStripMode: config.contextStripMode,
    });

  try {
    // Sync per-request tools into the capability registry for normalization
    const requestTools = new ToolCapabilityRegistry();
    requestTools.setDynamicTools(mapped.tools);

    const gen = r.execute(providerIds, model, mapped.messages, mapped.tools as any, {
      maxTokens: mapped.maxTokens,
      compactionEffort: mapped.compactionEffort,
      requestTimeoutMs: config.requestTimeoutMs,
      temperature: mapped.temperature,
      topP: mapped.topP,
      stopSequences: mapped.stopSequences,
      providerOptions: { ...mapped.providerOptions, openai: { ...mapped.providerOptions?.openai, reasoningEffort: mapped.providerOptions?.openai?.reasoningEffort || (getEffortForModel(model) === 'default' ? undefined : getEffortForModel(model)) } },
    }, abortSignal, mapped.system);

    for await (const chunk of gen) {
      const prov = (chunk as any).provider;
      const rmodel = (chunk as any).resolvedModel;
      const sid = (chunk as any).sessionId as string | undefined;
      if (chunk.type === 'text') {
        yield { type: 'text', content: chunk.content || '', provider: prov, resolvedModel: rmodel, sessionId: sid };
      } else if (chunk.type === 'thought') {
        yield { type: 'thought', content: chunk.content || '', provider: prov, resolvedModel: rmodel, sessionId: sid };
      } else if (chunk.type === 'tool-call') {
        const toolName = chunk.name || 'unknown';
        const cleaned = stripUndeclaredInternalArgs(chunk.args || {}, toolName, requestTools);
        const normalized = normalizeToolCall(toolName, cleaned, requestTools);
        yield { type: 'tool-call', name: normalized.name, args: normalized.args, provider: prov, resolvedModel: rmodel };
      } else if (chunk.type === 'usage') {
        yield { type: 'usage', usage: (chunk as any).usage ?? {}, provider: prov, resolvedModel: rmodel };
      } else if (chunk.type === 'attempt') {
        // A4: surface router's attempt events to the dashboard so failover
        // telemetry is visible. The downstream consumer in index.ts already
        // handles 'attempt' chunks — it was just never receiving them.
        yield {
          type: 'attempt',
          provider: prov || '',
          resolvedModel: rmodel || '',
          attempt: (chunk as any).attempt ?? 1,
          status: (chunk as any).status || 'trying',
          fallback: (chunk as any).fallback,
        };
      } else if (chunk.type === 'error') {
        throw new Error(chunk.content || 'router error');
      }
    }
  } catch (err: any) {
    logger.error(`[engine] stream error`, { error: err.message });
    throw err;
  }
}

export async function generateResponse(
  mapped: MappedRequest,
  modelId?: string,
): Promise<{ text: string; finishReason: string | null }> {
  const model = modelId || 'default';
  const r = getRouter();
  const providerIds = config.providers.filter(p => p.enabled).sort((a,b) => a.priority - b.priority).map(p => p.id);

  try {
    const gen = r.execute(providerIds, model, mapped.messages, mapped.tools as any, {
      maxTokens: mapped.maxTokens,
      compactionEffort: mapped.compactionEffort,
      requestTimeoutMs: config.requestTimeoutMs,
      temperature: mapped.temperature,
      topP: mapped.topP,
      stopSequences: mapped.stopSequences,
      providerOptions: { ...mapped.providerOptions, openai: { ...mapped.providerOptions?.openai, reasoningEffort: mapped.providerOptions?.openai?.reasoningEffort || (getEffortForModel(model) === 'default' ? undefined : getEffortForModel(model)) } },
    }, undefined, mapped.system);

    let text = '';
    for await (const chunk of gen) {
      if (chunk.type === 'text') text += chunk.content || '';
      if (chunk.type === 'error') throw new Error(chunk.content);
    }
    return { text, finishReason: 'STOP' };
  } catch (err: any) {
    logger.error(`[engine] generate error`, { error: err.message });
    return { text: `Error: ${err.message}`, finishReason: 'ERROR' };
  }
}

// Auto-cleanup every 5 minutes
setInterval(cleanupReasoningStore, 5 * 60 * 1000).unref();
