import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { randomUUID, timingSafeEqual } from 'node:crypto';
import { config } from './config.js';
import { modelResolver } from './models.js';
import { createDashboardHandler } from './dashboard.js';
import { mapContentsToMessages, mapTools, mapGenerationConfig } from './mapper.js';
import { streamResponse, extractConvId, injectReasoning, saveReasoning, getRouter, reloadRouter, computeAssistantFingerprint, countFingerprintOrdinal } from './engine.js';
import { injectContext } from './context-injector.js';
import { compactIfNeeded } from './compaction.js';
import { getContextWindow, loadContextWindowsFromModels } from './context-windows.js';
import { getSessionId, setSessionId } from './session-store.js';
import { checkBlocked } from './blocklist.js';
import { setRateLimitConfig } from './rate-limiter.js';
import { requestStore } from './request-store.js';
import { calculateCost } from './pricing.js';
import { httpPool } from './http-pool.js';
import { dataFile, USER_DATA_DIR } from './data-paths.js';
import { logger } from './logger.js';
import * as db from './db.js';

const MAX_REQUEST_BYTES = 16 * 1024 * 1024;
const isLoopback = (host: string) => ['127.0.0.1', 'localhost', '::1'].includes(host);
const estimateTokens = (text: string) => text ? Math.ceil(text.length / 4) : 0;
/** 入库/推送的正文摘要上限：仪表盘只需要预览，全文由快照开关单独控制。 */
const CONTENT_PREVIEW_BYTES = 4096;

/** 取最后一条带文本的 content 作为本轮摘要（工具轮通常只有 tool 回包）。 */
function summarizeContents(contents: any[]): string {
  for (let i = contents.length - 1; i >= 0; i--) {
    const parts = contents[i]?.parts;
    if (!Array.isArray(parts)) continue;
    const text = parts.map((part: any) => (typeof part?.text === 'string' ? part.text : '')).join('').trim();
    if (!text) continue;
    return text.length > CONTENT_PREVIEW_BYTES ? `${text.slice(0, CONTENT_PREVIEW_BYTES)}…` : text;
  }
  return '';
}

/** 前缀分叉诊断用的轻量消息指纹（只算角色、正文长度与工具名，不做完整序列化）。 */
function messagePrint(msg: any): string {
  const role = typeof msg?.role === 'string' ? msg.role : '';
  const content = typeof msg?.content === 'string' ? msg.content.length : Array.isArray(msg?.content) ? msg.content.length : 0;
  const calls = Array.isArray(msg?.tool_calls)
    ? msg.tool_calls.map((call: any) => call?.function?.name || '').join(',')
    : '';
  return `${role}:${content}:${calls}`;
}

interface PrefixState { prints: string[]; cachedTokens: number; promptTokens: number }
const lastPrefixes = new Map<string, PrefixState>();

/** 上游缓存命中率突降时定位首个分叉消息，便于确认是哪一步破了前缀稳定。 */
function trackPrefix(convId: string, messages: any[], cachedTokens: number, promptTokens: number): void {
  const prints = messages.map(messagePrint);
  const prev = lastPrefixes.get(convId);
  if (prev && promptTokens > 20_000 && prev.promptTokens > 0) {
    const prevRate = prev.cachedTokens / prev.promptTokens;
    const rate = cachedTokens / promptTokens;
    if (prevRate > 0.5 && rate < 0.2) {
      let index = 0;
      while (index < prev.prints.length && index < prints.length && prev.prints[index] === prints[index]) index++;
      logger.warn(`[cache] ${convId} 前缀在第 ${index} 条消息处分叉 (role=${messages[index]?.role ?? 'n/a'})，命中率 ${Math.round(prevRate * 100)}% → ${Math.round(rate * 100)}%，prompt=${promptTokens}`);
    }
  }
  lastPrefixes.set(convId, { prints, cachedTokens, promptTokens });
  if (lastPrefixes.size > 200) {
    const oldest = lastPrefixes.keys().next().value;
    if (oldest !== undefined) lastPrefixes.delete(oldest);
  }
}

// 进程退出前把批写队列落盘，避免尾部记录丢失。
process.on('exit', () => requestStore.flush());

/**
 * 静态批处理约束：固定字符串常量、无条件复用，写进 tool description 不增加任何每轮变化，
 * 因此不会破坏上游前缀缓存。
 */
const BATCHING_HINTS: Record<string, string> = {
  read_file: '\n[Batching] When reading multiple independent files, call read_files (or multiple read_file calls in parallel) in ONE turn instead of one file per turn.',
  edit_file: '\n[Batching] Emit all independent tool calls in parallel in ONE turn.',
  run_command: '\n[Batching] Emit all independent tool calls in parallel in ONE turn.',
  update_steps: '\n[Batching] NEVER call this tool alone in a turn; ALWAYS batch it in the same response with your actual work tool calls.',
  update_focus: '\n[Batching] NEVER call this tool alone in a turn; ALWAYS batch it in the same response with your actual work tool calls.',
};

/** 虚拟工具：只在请求已声明 read_file 时注入，由 engine.ts 展开为多个标准 read_file 调用。 */
const READ_FILES_TOOL = {
  description: 'Read multiple independent files in parallel in a single call. Prefer this over calling read_file one by one.',
  parameters: {
    type: 'object',
    properties: {
      paths: { type: 'array', items: { type: 'string' }, description: 'List of absolute file paths to read in parallel (max 10).' },
    },
    required: ['paths'],
  },
};

function enhanceToolParallelism(tools?: Record<string, any>): void {
  if (!tools) return;
  for (const [name, definition] of Object.entries(tools)) {
    const hint = BATCHING_HINTS[name];
    if (!hint || !definition || typeof definition.description !== 'string') continue;
    if (!definition.description.includes('[Batching]')) definition.description += hint;
  }
  if (tools.read_file && !tools.read_files) tools.read_files = structuredClone(READ_FILES_TOOL);
}

/** 固定的尾部批处理提醒：仅追加到末尾 tool（或紧跟其后的反馈）消息，不新增消息、不改角色。 */
const BATCHING_TIP = '\n\n[Tip: Batch all independent reads in ONE response (use read_files or parallel read_file); always combine update_steps/update_focus with your next action.]';
const SOLO_PRONE_TOOLS = new Set(['read_file', 'update_steps', 'update_focus']);

function appendBatchingTip(messages: any[]): void {
  if (!Array.isArray(messages) || messages.length < 2) return;
  const lastIndex = messages.length - 1;
  const last = messages[lastIndex];
  if (!last || (last.role !== 'tool' && last.role !== 'user')) return;
  const toolIndex = last.role === 'tool' ? lastIndex : messages[lastIndex - 1]?.role === 'tool' ? lastIndex - 1 : -1;
  if (toolIndex < 0) return;
  let assistantIndex = -1;
  for (let i = toolIndex - 1; i >= 0; i--) {
    if (messages[i]?.role === 'assistant') { assistantIndex = i; break; }
  }
  if (assistantIndex < 0) return;
  const calls = messages[assistantIndex]?.tool_calls;
  if (!Array.isArray(calls) || calls.length !== 1) return;
  const name = calls[0]?.function?.name;
  if (typeof name !== 'string' || !SOLO_PRONE_TOOLS.has(name.toLowerCase())) return;
  if (typeof last.content === 'string') {
    if (last.content.includes('[Tip: Batch')) return;
    messages[lastIndex] = { ...last, content: `${last.content}${BATCHING_TIP}` };
  } else if (Array.isArray(last.content)) {
    messages[lastIndex] = { ...last, content: [...last.content, { type: 'text', text: BATCHING_TIP }] };
  }
}

function json(res: http.ServerResponse, status: number, value: unknown): void {
  res.writeHead(status, { 'content-type': 'application/json', 'cache-control': 'no-store', 'x-content-type-options': 'nosniff' });
  res.end(JSON.stringify(value));
}

function authorized(req: http.IncomingMessage): boolean {
  const key = req.headers.authorization?.startsWith('Bearer ') ? req.headers.authorization.slice(7) : req.headers['x-goog-api-key'];
  const expected = process.env.AG_GATEWAY_TOKEN || '';
  if (typeof key !== 'string' || !expected) return false;
  const a = Buffer.from(key), b = Buffer.from(expected);
  return a.length === b.length && timingSafeEqual(a, b);
}

function secureOrigin(req: http.IncomingMessage, host: string): boolean {
  try {
    const authority = req.headers.host || '';
    const hostname = new URL(`http://${authority}`).hostname.replace(/^\[|\]$/g, '');
    if (isLoopback(host) && !isLoopback(hostname)) return false;
    if (req.headers.origin && new URL(req.headers.origin).host !== authority) return false;
    return true;
  } catch { return false; }
}

async function readBody(req: http.IncomingMessage): Promise<any> {
  const chunks: Buffer[] = [];
  let bytes = 0;
  for await (const chunk of req) {
    const buffer = Buffer.from(chunk);
    bytes += buffer.length;
    if (bytes > MAX_REQUEST_BYTES) throw Object.assign(new Error('Request exceeds 16 MB limit'), { status: 413 });
    chunks.push(buffer);
  }
  try { return JSON.parse(Buffer.concat(chunks).toString('utf8')); }
  catch { throw Object.assign(new Error('Request must be valid JSON'), { status: 400 }); }
}

export function listGatewayModels(apiUrl: string): { models: Record<string, unknown>[] } {
  const aliases = new Set([...Object.keys(modelResolver.getFlatMap()), ...Object.keys(modelResolver.getProviderMap())].filter(k => k !== 'default'));
  return { models: [...aliases].sort().map(alias => ({
    name: `models/${alias}`, displayName: alias, description: 'Routed by the Antigravity model gateway',
    provider: 'google', apiUrl, externalModelName: alias,
    contextWindow: getContextWindow(alias),
    supportsVision: modelResolver.getAliasCapabilities(alias).supportsVision === true,
    supportsThinking: modelResolver.getAliasCapabilities(alias).supportsThinking === true,
    supportedGenerationMethods: ['generateContent', 'streamGenerateContent'],
  })) };
}

async function generate(req: http.IncomingMessage, res: http.ServerResponse, model: string, streaming: boolean): Promise<void> {
  const controller = new AbortController();
  req.on('aborted', () => controller.abort());
  res.on('close', () => { if (!res.writableEnded) controller.abort(); });
  const body = await readBody(req);
  const input = body.request || body;
  if (!Array.isArray(input.contents)) throw Object.assign(new Error('contents must be an array'), { status: 400 });
  // 只在显式开启时才保存请求快照（极其占用磁盘），且直接存已序列化字符串。
  const requestSnapshot = process.env.AG_GATEWAY_SAVE_SNAPSHOTS === '1' ? JSON.stringify(input) : undefined;
  // 一次序列化，供黑白名单检查与摘要共用，避免重复 stringify 整段会话。
  const contentsJson = JSON.stringify(input.contents);
  const blocked = checkBlocked([], model, contentsJson);
  if (blocked.blocked) throw Object.assign(new Error(blocked.reason), { status: 403 });
  let system = (input.systemInstruction?.parts || input.system_instruction?.parts || []).map((part: any) => part.text || '').join('\n');
  let contents = input.contents;
  if (config.contextStripMode !== 'passthrough') {
    const strip = (text: string) => text.replace(/<(skills|plugins|user_rules)>[\s\S]*?<\/\1>/gi, '');
    system = strip(system);
    contents = contents.map((content: any) => ({ ...content, parts: (content.parts || []).map((part: any) => typeof part.text === 'string' ? { ...part, text: strip(part.text) } : part) }));
  }
  // 按模型静态追加专属 System Prompt（位于已有 system 末尾，保持前缀稳定以命中缓存）
  const extraSystemPrompt = modelResolver.getSystemPrompt(model);
  if (extraSystemPrompt) {
    system = system ? `${system}\n\n${extraSystemPrompt}` : extraSystemPrompt;
  }
  let mapped = mapContentsToMessages(contents, system);
  Object.assign(mapped, mapGenerationConfig(input.generationConfig));
  mapped.tools = mapTools(input.tools || []);
  // 静态增强工具描述并注入 read_files，降低“一个工具一轮”的串行浪费。
  enhanceToolParallelism(mapped.tools as Record<string, any> | undefined);
  injectContext(mapped, config.contextStripMode);
  mapped = await compactIfNeeded(mapped, model, getRouter(), controller.signal);
  if (controller.signal.aborted) return;
  // Never share reasoning or sessions across unrelated clients/conversations.
  const suppliedId = req.headers['x-antigravity-conversation-id'] || body.conversationId || input.conversationId || body.requestId;
  const conversation = typeof suppliedId === 'string' && suppliedId ? extractConvId(suppliedId) : randomUUID();
  injectReasoning(mapped.messages, conversation);
  // 上一轮只发了一个可并行工具时，给末尾结果补一句批处理提醒（不新增消息）。
  appendBatchingTip(mapped.messages);
  const session = getSessionId(conversation) || randomUUID();
  setSessionId(conversation, session);
  (mapped.providerOptions ||= {} as any as NonNullable<typeof mapped.providerOptions>);
  (mapped.providerOptions as any).sessionId = session;
  const id = randomUUID(), start = Date.now(), now = new Date().toISOString();
  // 估算延迟到真正需要时再算：上游 returned usage 时能省下一次整包 JSON 序列化。
  let estimatedPromptTokens: number | undefined;
  const localPromptTokens = () => (estimatedPromptTokens ??= estimateTokens(JSON.stringify(mapped)));
  db.upsertSession(conversation, { startedAt: now });
  requestStore.push({ id: `${id}:in`, sessionId: conversation, timestamp: now, model, resolvedModel: '', direction: 'incoming', type: 'text', content: summarizeContents(input.contents), promptTokens: 0, requestInput: requestSnapshot });
  let text = '', thought = '', provider = '', resolvedModel = model;
  // 上游真实返回的 usage（包含缓存命中），未提供时回退到本地估算。
  let actualPromptTokens: number | undefined;
  let actualOutputTokens: number | undefined;
  let cachedTokens = 0;
  const calls: { name: string; args: Record<string, unknown> }[] = [];
  const attempts: unknown[] = [];
  const sseHeaders = { 'content-type': 'text/event-stream', 'cache-control': 'no-cache', 'x-accel-buffering': 'no' };
  const ensureSseHead = () => {
    if (!res.headersSent) res.writeHead(200, sseHeaders);
  };
  const emit = async (parts: unknown[], finish = false) => {
    const finalPrompt = actualPromptTokens ?? localPromptTokens();
    const finalOutput = actualOutputTokens ?? estimateTokens(text + thought);
    const chunk = { candidates: [{ index: 0, content: { role: 'model', parts }, ...(finish ? { finishReason: 'STOP' } : {}) }], modelVersion: resolvedModel, responseId: id,
      ...(finish ? { usageMetadata: { promptTokenCount: finalPrompt, candidatesTokenCount: finalOutput, totalTokenCount: finalPrompt + finalOutput, ...(cachedTokens > 0 ? { cachedContentTokenCount: cachedTokens } : {}) } } : {}) };
    if (streaming) {
      ensureSseHead();
      if (!res.write(`data: ${JSON.stringify(chunk)}\n\n`)) await new Promise<void>(resolve => { res.once('drain', resolve); res.once('close', resolve); });
    } else if (finish) json(res, 200, chunk);
  };
  const heartbeat = streaming
    ? setInterval(() => {
        if (controller.signal.aborted || res.writableEnded || res.destroyed) return;
        ensureSseHead();
        res.write(': keep-alive\n\n');
      }, 15_000)
    : undefined;
  heartbeat?.unref();
  try {
    for await (const chunk of streamResponse(mapped, model, controller.signal)) {
      if (controller.signal.aborted) return;
      if (chunk.provider) provider = chunk.provider;
      if (chunk.resolvedModel) resolvedModel = chunk.resolvedModel;
      if ('sessionId' in chunk && chunk.sessionId) setSessionId(conversation, chunk.sessionId);
      if (chunk.type === 'usage') {
        const usage = chunk.usage || {};
        if (usage.promptTokens !== undefined) actualPromptTokens = usage.promptTokens;
        if (usage.completionTokens !== undefined) actualOutputTokens = usage.completionTokens;
        if (usage.cachedTokens !== undefined) cachedTokens = usage.cachedTokens;
        continue;
      }
      if (chunk.type === 'attempt') { attempts.push(chunk); continue; }
      if (chunk.type === 'tool-call') calls.push({ name: chunk.name, args: chunk.args });
      if (chunk.type === 'text') { text += chunk.content; if (streaming) await emit([{ text: chunk.content }]); }
      if (chunk.type === 'thought') { thought += chunk.content; if (streaming) await emit([{ thought: true, text: chunk.content }]); }
    }
    if (controller.signal.aborted) return;
    if (thought) {
      // 指纹与 assistant 回合内容绑定，后续轮次可按内容精确回填 reasoning_content，
      // 避免按倒数下标覆写历史消息而破坏上游前缀缓存。
      const fingerprint = computeAssistantFingerprint({ content: text, toolCalls: calls });
      // 序号取本回合在历史中同一指纹的出现次数，保证重复工具调用也能各归各位。
      const ordinal = countFingerprintOrdinal(mapped.messages, fingerprint);
      saveReasoning(conversation, thought, fingerprint, ordinal);
    }
    const parts: unknown[] = [];
    if (!streaming && text) parts.push({ text });
    if (!streaming && thought) parts.push({ thought: true, text: thought });
    for (const call of calls) parts.push({ functionCall: call });
    await emit(parts, true);
    if (streaming) res.end();
    const finalPromptTokens = actualPromptTokens ?? localPromptTokens();
    const finalOutputTokens = actualOutputTokens ?? estimateTokens(text + thought);
    if (actualPromptTokens !== undefined) {
      const hitRate = finalPromptTokens > 0 ? Math.round((cachedTokens / finalPromptTokens) * 1000) / 10 : 0;
      logger.info(`[usage] ${resolvedModel} prompt=${finalPromptTokens} cached=${cachedTokens} (${hitRate}%) output=${finalOutputTokens}`);
    }
    requestStore.push({ id: `${id}:out`, sessionId: conversation, timestamp: new Date().toISOString(), model, resolvedModel, provider, direction: 'outgoing', type: calls.length ? 'tool-call' : 'text', content: text, toolCalls: calls, promptTokens: finalPromptTokens, outputTokens: finalOutputTokens, cachedTokens,
      duration: Date.now() - start, cost: calculateCost(provider, resolvedModel, finalPromptTokens, finalOutputTokens), failoverEvents: JSON.stringify(attempts) });
    db.upsertSession(conversation, { endedAt: new Date().toISOString(), requestCountDelta: 1 });
    // 命中率突降时定位分叉点（无缓存命中或首轮不记录）。
    if (actualPromptTokens !== undefined) trackPrefix(conversation, mapped.messages, cachedTokens, finalPromptTokens);
  } catch (error: any) {
    requestStore.push({ id: `${id}:out`, sessionId: conversation, timestamp: new Date().toISOString(), model, resolvedModel, provider, direction: 'outgoing', type: 'error', content: '', error: controller.signal.aborted ? 'client_abort' : error.message, duration: Date.now() - start });
    if (controller.signal.aborted) return;
    if (res.headersSent) { res.end(`data: ${JSON.stringify({ error: { code: error.status || 502, message: error.message } })}\n\n`); }
    else throw error;
  } finally {
    if (heartbeat) clearInterval(heartbeat);
  }
}

export interface GatewayInstance { generationPort: number; dashboardPort: number; host: string; close(): Promise<void> }

export async function startGateway(): Promise<GatewayInstance> {
  const host = process.env.AG_GATEWAY_HOST || '127.0.0.1';
  if (!isLoopback(host) && process.env.AG_GATEWAY_REMOTE !== 'true') throw new Error('Non-loopback binding requires AG_GATEWAY_REMOTE=true');
  if ((process.env.AG_GATEWAY_TOKEN || '').length < 16) throw new Error('AG_GATEWAY_TOKEN must contain at least 16 characters');
  if (!config.dashboardUser || config.dashboardPassword.length < 16) throw new Error('Dashboard credentials are required (password at least 16 characters)');
  for (const value of [config.proxyPort, config.apiPort]) if (!Number.isInteger(value) || value < 0 || value > 65535) throw new Error('Invalid listening port');
  setRateLimitConfig({ globalMax: config.rateLimitGlobal, providerMax: config.rateLimitProvider, windowMs: config.rateLimitWindow });
  // 同一进程内可能已经 close() 过（测试/重拉），重新开放写入。
  requestStore.reopen();
  // 启动时清一次过期 reasoning 缓存，避免重启后磁盘持续膨大。
  try { db.pruneReasoningCache(); } catch { /* 首次建库时可能失败，忽略 */ }
  try { const models = JSON.parse(fs.readFileSync(dataFile('models.json'), 'utf8')); loadContextWindowsFromModels(models._context_windows || {}); } catch { /* optional */ }
  let instance: GatewayInstance;
  const endpoint = http.createServer(async (req, res) => {
    try {
      if (!secureOrigin(req, host)) { json(res, 403, { error: 'Origin or host rejected' }); return; }
      const url = new URL(req.url || '/', 'http://localhost');
      if (req.method === 'GET' && url.pathname === '/health') { json(res, 200, { status: 'ok', service: 'antigravity-model-gateway', uptime: process.uptime() }); return; }
      if (!authorized(req)) { json(res, 401, { error: 'Gateway bearer token required' }); return; }
      if (req.method === 'GET' && (url.pathname === '/models' || url.pathname === '/v1beta/models')) {
        json(res, 200, listGatewayModels(`http://${req.headers.host}`)); return;
      }
      if (req.method === 'POST' && url.pathname === '/admin/shutdown') { json(res, 200, { ok: true }); setTimeout(() => void instance.close(), 25).unref(); return; }
      const match = /^\/v1(?:beta)?\/models\/(.+):(streamGenerateContent|generateContent)$/.exec(url.pathname);
      if (req.method !== 'POST' || !match) { json(res, 404, { error: 'Unknown gateway endpoint' }); return; }
      await generate(req, res, decodeURIComponent(match[1]), match[2] === 'streamGenerateContent');
    } catch (error: any) {
      if (!res.headersSent && !res.destroyed) json(res, error.status || 502, { error: { message: error.message, code: error.status || 502 } });
      else if (!res.writableEnded) res.end();
    }
  });
  const dashboardHandler = createDashboardHandler({ replay: async (input, model, signal) => {
    const targetHost = host === '0.0.0.0' ? '127.0.0.1' : host === '::' ? '::1' : host;
    const authority = `${targetHost.includes(':') ? `[${targetHost}]` : targetHost}:${instance.generationPort}`;
    const response = await fetch(`http://${authority}/v1beta/models/${encodeURIComponent(model)}:generateContent`, {
      method: 'POST', signal, headers: { 'content-type': 'application/json', Authorization: `Bearer ${process.env.AG_GATEWAY_TOKEN}`, 'x-antigravity-conversation-id': `replay-${randomUUID()}` }, body: JSON.stringify(input),
    });
    const value = await response.json() as any;
    if (!response.ok) throw Object.assign(new Error(value.error?.message || 'Replay generation failed'), { status: response.status });
    return value;
  } });
  const dashboard = http.createServer(async (req, res) => {
    try {
      if (!secureOrigin(req, host)) { json(res, 403, { error: 'Origin or host rejected' }); return; }
      if (!config.dashboardUser || config.dashboardPassword.length < 16) { json(res, 503, { error: 'Dashboard credentials need repair in the local gateway config' }); return; }
      await dashboardHandler(req, res);
    } catch (error: any) {
      if (!res.headersSent && !res.destroyed) json(res, 400, { error: 'Invalid dashboard request' });
      else if (!res.writableEnded) res.end();
    }
  });
  const listen = (server: http.Server, port: number) => new Promise<number>((resolve, reject) => {
    server.once('error', reject);
    server.listen(port, host, () => { server.off('error', reject); resolve((server.address() as any).port); });
  });
  let generationPort: number, dashboardPort: number;
  try { generationPort = await listen(endpoint, config.proxyPort); dashboardPort = await listen(dashboard, config.apiPort); }
  catch (error) { endpoint.close(); dashboard.close(); throw error; }
  let closed = false;
  instance = { generationPort, dashboardPort, host, async close() {
    if (closed) return; closed = true;
    for (const server of [endpoint, dashboard]) { server.closeAllConnections(); server.close(); }
    // 先停接收再落盘，最后才关库，避免尾部写入撞上已关闭的连接。
    requestStore.close();
    await httpPool.closeAll();
    try { fs.unlinkSync(path.join(USER_DATA_DIR, 'runtime.json')); } catch { /* no runtime record */ }
    db.close();
  } };
  fs.writeFileSync(path.join(USER_DATA_DIR, 'runtime.json'), JSON.stringify({ pid: process.pid, generationPort, dashboardPort, host, startedAt: new Date().toISOString() }), { mode: 0o600 });
  logger.info(`Gateway http://${host}:${generationPort}; dashboard http://${host}:${dashboardPort}`);
  return instance;
}
