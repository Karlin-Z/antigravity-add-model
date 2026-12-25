import { createHash } from 'node:crypto';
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
import * as db from './db.js';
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

/**
 * 24 小时：跨越一次网关重启或长时间挂起后仍能精确回填，避免整会话 reasoning 退化为
 * fallback 导致上游前缀缓存整体失效。持久化由 reasoning_cache 表兜底。
 */
const REASONING_TTL_MS = 24 * 60 * 60 * 1000; // 24 hours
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

/**
 * 统计同一内容指纹在历史中已出现过多少次（含已带 reasoning_content 的回合）。
 * 第 N 次出现即决定该回合的定锚键 `${fingerprint}#${N}`，从而在相同工具调用重复
 * 出现时也不会互相覆盖。
 */
export function countFingerprintOrdinal(messages: OpenAIMessage[], fp: string): number {
  if (!fp) return 0;
  let count = 0;
  for (const msg of messages) {
    if (msg.role !== 'assistant') continue;
    if (computeAssistantFingerprint({ content: msg.content, toolCalls: msg.tool_calls }) === fp) count++;
  }
  return count;
}

export function saveReasoning(
  convId: string,
  thoughtText: string,
  fingerprint?: string,
  ordinal = 0,
): void {
  cleanupReasoningStore();
  // 定锚键：同一指纹的第 N 次出现各自独立，绝不覆盖历史回合的 reasoning。
  const key = fingerprint ? `${fingerprint}#${ordinal}` : '';
  const existing = reasoningStore.get(convId);
  if (existing) {
    existing.data.push(thoughtText);
    existing.timestamp = Date.now();
    if (fingerprint) existing.byFingerprint.set(key, thoughtText);
  } else {
    reasoningStore.set(convId, {
      data: [thoughtText],
      byFingerprint: fingerprint ? new Map([[key, thoughtText]]) : new Map(),
      timestamp: Date.now(),
    });
  }
  if (fingerprint) {
    try {
      db.upsertReasoningCache(convId, key, thoughtText);
    } catch (error: any) {
      logger.warn(`[engine] 持久化 reasoning 失败: ${error?.message || error}`);
    }
  }
}

export function injectReasoning(messages: OpenAIMessage[], convId: string): void {
  let entry = reasoningStore.get(convId);
  if (!entry) {
    // 懒加载：优先用持久化的定锚记录恢复（跨重启 / 内存淘汰后依旧精确回填）。
    try {
      const persisted = db.loadReasoningCache(convId);
      if (persisted.size > 0) {
        entry = { data: [], byFingerprint: persisted, timestamp: Date.now() };
        reasoningStore.set(convId, entry);
      }
    } catch (error: any) {
      logger.warn(`[engine] 读取 reasoning 缓存失败: ${error?.message || error}`);
    }
  }
  if (!entry) {
    // Ensure all assistant messages have reasoning_content even when no store
    for (const msg of messages) {
      if (msg.role === 'assistant' && !msg.reasoning_content) msg.reasoning_content = fallbackReasoning(msg);
    }
    return;
  }
  // 生产路径：按内容指纹精确回挂，绝不按倒数下标覆盖历史，从而保证前缀稳定、命中上游缓存。
  if (entry.byFingerprint.size > 0) {
    // 按「指纹#序号」精确定位：第 N 次出现只取第 N 条记录，绝不越界借用后来的记录。
    const seen = new Map<string, number>();
    for (const msg of messages) {
      if (msg.role !== 'assistant') continue;
      const fp = computeAssistantFingerprint({ content: msg.content, toolCalls: msg.tool_calls });
      const ordinal = fp ? seen.get(fp) ?? 0 : 0;
      // 已有 reasoning_content 的回合同样要占位，保证后续序号不整体前移。
      if (fp) seen.set(fp, ordinal + 1);
      if (msg.reasoning_content) continue;
      const anchored = fp ? entry.byFingerprint.get(`${fp}#${ordinal}`) : undefined;
      // 兼容旧键（整键即指纹）与定稿前的历史数据。
      const legacy = fp ? entry.byFingerprint.get(fp) : undefined;
      msg.reasoning_content = anchored ?? legacy ?? fallbackReasoning(msg);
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

/**
 * 探测 read_file 的路径参数名。IDE 各版本命名不一致（Path / AbsolutePath / file_path …），
 * 优先命中动态 schema（本轮真实下发的那个），兵底回退到必填字符串参数。
 */
export function resolveReadFileParamKey(registry?: ToolCapabilityRegistry): string {
  const schema = registry?.getSchema(registry.resolveName('read_file'));
  const params = schema?.params || {};
  const keys = Object.keys(params);
  const preferred = ['path', 'absolutepath', 'file_path', 'filepath', 'targetfile'];
  for (const wanted of preferred) {
    const hit = keys.find((key) => key.toLowerCase() === wanted);
    if (hit) return hit;
  }
  const requiredString = keys.find((key) => params[key]?.required && params[key]?.type === 'string');
  return requiredString || 'Path';
}

/**
 * 把 read_files 的 paths 展开为多个标准 read_file 参数对象。
 * 兼容数组与 JSON 字符串；空结果兵底返回一个空路径调用，绝不吞轮。
 */
export function expandReadFiles(
  args: Record<string, unknown> | undefined,
  pathKey: string,
): Record<string, unknown>[] {
  const raw = args?.paths ?? args?.Paths ?? args?.path ?? args?.Path;
  let list: unknown[] = [];
  if (Array.isArray(raw)) {
    list = raw;
  } else if (typeof raw === 'string') {
    const trimmed = raw.trim();
    if (trimmed.startsWith('[')) {
      try {
        const parsed = JSON.parse(trimmed);
        list = Array.isArray(parsed) ? parsed : [trimmed];
      } catch {
        list = [trimmed];
      }
    } else if (trimmed) {
      list = [trimmed];
    }
  }
  const paths: string[] = [];
  for (const item of list) {
    const value = typeof item === 'string' ? item.trim() : '';
    if (!value || paths.includes(value)) continue;
    paths.push(value);
    if (paths.length >= 10) break;
  }
  if (paths.length === 0) return [{ [pathKey]: '' }];
  return paths.map((path) => ({ [pathKey]: path }));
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
      providerOptions: mapped.providerOptions,
      // 交给 adapter 用解析后的模型名 + 别名做最终档位解析（resolveEffort），
      // 此处绝不能用别名去覆盖显式值。
      aliasModel: model,
      thinkingHint: mapped.thinkingHint,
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
        // read_files 是网关虚拟工具：先展开为多个标准 read_file，再逐个走规范化。
        if (toolName.toLowerCase() === 'read_files') {
          const pathKey = resolveReadFileParamKey(requestTools);
          for (const raw of expandReadFiles(chunk.args, pathKey)) {
            const cleaned = stripUndeclaredInternalArgs(raw, 'read_file', requestTools);
            const normalized = normalizeToolCall('read_file', cleaned, requestTools);
            yield { type: 'tool-call', name: normalized.name, args: normalized.args, provider: prov, resolvedModel: rmodel };
          }
          continue;
        }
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
      providerOptions: mapped.providerOptions,
      aliasModel: model,
      thinkingHint: mapped.thinkingHint,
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

// reasoning_cache 磁盘清理每小时一次（不放在 cleanupReasoningStore 里，
// 否则 saveReasoning 每轮都会触发一次同步 DELETE）。
setInterval(() => {
  try { db.pruneReasoningCache(); } catch { /* 关闭期间忽略 */ }
}, 60 * 60 * 1000).unref();
