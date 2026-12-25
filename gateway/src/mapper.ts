import type { Content, Part, Tool, GenerationConfig } from './types.js';
import { logger } from './logger.js';
import { validateCompactionEffort } from './compaction-options.js';

export interface OpenAITextPart {
  type: 'text';
  text: string;
}

export interface OpenAIImagePart {
  type: 'image_url';
  image_url: { url: string; detail?: 'auto' | 'low' | 'high' };
}

export type OpenAIContentPart = OpenAITextPart | OpenAIImagePart;

export interface OpenAIMessage {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content: string | OpenAIContentPart[] | null;
  reasoning_content?: string;
  tool_calls?: Array<{
    id: string;
    type: 'function';
    function: { name: string; arguments: string };
  }>;
  tool_call_id?: string;
}

export interface CoreTool {
  description?: string;
  parameters?: Record<string, unknown>;
}

export interface MappedRequest {
  compactionEffort?: string;
  system?: string;
  messages: OpenAIMessage[];
  tools?: Record<string, CoreTool>;
  maxTokens?: number;
  temperature?: number;
  topP?: number;
  topK?: number;
  stopSequences?: string[];
  providerOptions?: { openai?: { reasoningEffort?: string } };
  /** includeThoughts 只代表“需要返回思考内容”，作为最后的 effort 兜底提示，不参与显式覆盖。 */
  thinkingHint?: string;
}

export interface MappedConfig {
  compactionEffort?: string;
  maxTokens?: number;
  temperature?: number;
  topP?: number;
  topK?: number;
  stopSequences?: string[];
  providerOptions?: { openai?: { reasoningEffort?: string } };
  /** 同上：includeThoughts 的兜底档位提示。 */
  thinkingHint?: string;
}

function callId(name: string, idx: number): string {
  const safeName = (name || 'tool')
    .replace(/[^A-Za-z0-9_-]/g, '_')
    .slice(0, 48);
  return `call_${safeName}_${idx}`;
}

const TEXT_APPLICATION_MIMES = new Set([
  'application/json',
  'application/xml',
  'application/javascript',
  'application/typescript',
  'application/yaml',
  'application/x-yaml',
  'application/toml',
  'application/sql',
  'application/x-sh',
  'application/x-www-form-urlencoded',
  'application/xhtml+xml',
]);

function normalizeMimeType(mime: string): string {
  return mime.split(';')[0].trim().toLowerCase();
}

function isImageMimeType(mime: string): boolean {
  return normalizeMimeType(mime).startsWith('image/');
}

function isTextMimeType(mime: string): boolean {
  const base = normalizeMimeType(mime);
  return (
    base.startsWith('text/') ||
    TEXT_APPLICATION_MIMES.has(base) ||
    base.endsWith('+json') ||
    base.endsWith('+xml')
  );
}

function partToOpenAIPart(p: any): string | OpenAIImagePart | null {
  if (!p) return null;
  if (p.text) return p.text;
  if (p.type === 'text' && p.text) return p.text;
  if (p.type === 'image' || p.type === 'image_url') {
    const url = p.image_url?.url || p.url;
    if (typeof url === 'string') return { type: 'image_url', image_url: { url } };
  }
  if (p.inlineData?.data && p.inlineData?.mimeType) {
    const mime = p.inlineData.mimeType || 'image/png';
    if (isImageMimeType(mime)) {
      return { type: 'image_url', image_url: { url: `data:${mime};base64,${p.inlineData.data}` } };
    }
    const normalized = normalizeMimeType(mime);
    if (isTextMimeType(mime)) {
      const decoded = Buffer.from(p.inlineData.data, 'base64').toString('utf8');
      return `\n[Attachment (${normalized})]\n${decoded}\n`;
    }
    return `\n[Unsupported attachment omitted: ${normalized}]\n`;
  }
  if (typeof p.image === 'string') {
    return { type: 'image_url', image_url: { url: p.image.startsWith('data:') ? p.image : `data:image/png;base64,${p.image}` } };
  }
  if (p.fileData?.fileUri && p.fileData?.mimeType) {
    const uri = p.fileData.fileUri;
    // Only forward as URL if the provider can actually fetch it (http/https/data/file).
    // Google-style `files/abc123` or `gs://` references are NOT fetchable by OpenAI-compat
    // providers — drop them to avoid 400 errors like "URL must be HTTP, data or file URL".
    if (isImageMimeType(p.fileData.mimeType) && /^(https?:|data:|file:)/i.test(uri)) {
      return { type: 'image_url', image_url: { url: uri } };
    }
    // Drop silently — Gemini/Antigravity-specific file references or non-image fileData don't translate
    return null;
  }
  return null;
}

export function mapContentsToMessages(contents: Content[], systemInstruction?: string): MappedRequest {
  const messages: OpenAIMessage[] = [];
  let callIndex = 0;
  const recentCallIds: Map<string, string[]> = new Map();
  const pendingToolFeedback: OpenAIMessage[] = [];
  const flushToolFeedback = () => {
    messages.push(...pendingToolFeedback);
    pendingToolFeedback.length = 0;
  };

  for (const content of contents) {
    const role = content.role === 'model' ? 'assistant' : content.role as OpenAIMessage['role'];
    const parts = content.parts || (Array.isArray(content.content) ? content.content : []);

    if (parts.length === 0 && content.content && typeof content.content === 'string') {
      flushToolFeedback();
      messages.push({ role, content: content.content });
      continue;
    }



    const thoughtParts = parts
      .filter((p: any) => p.thought && p.text)
      .map((p: any) => p.text)
      .join('');

    const textChunks: string[] = [];
    const imageParts: OpenAIImagePart[] = [];
    for (const p of parts) {
      if (!p || p.thought) continue;
      const mapped = partToOpenAIPart(p);
      if (typeof mapped === 'string') {
        textChunks.push(mapped);
      } else if (mapped && typeof mapped === 'object') {
        imageParts.push(mapped);
      }
    }
    const textParts = textChunks.join('');

    const googleToolCalls = parts.filter((p: any) => p.functionCall);
    const googleToolResults = parts.filter((p: any) => p.functionResponse);
    const sdkToolCalls = googleToolResults.length === 0 ? parts.filter((p: any) => p.type === 'tool-call') : [];
    const sdkToolResults = googleToolResults.length === 0 ? parts.filter((p: any) => p.type === 'tool-result') : [];
    if (googleToolResults.length === 0 && sdkToolResults.length === 0) flushToolFeedback();

    if (googleToolCalls.length > 0 || sdkToolCalls.length > 0) {
      const toolParts = googleToolCalls.length > 0 ? googleToolCalls : sdkToolCalls;
      const toolCalls = toolParts.map((p: any) => {
        const fc = p.functionCall || {};
        const name = fc.name || p.toolName || 'unknown';
        const args = parseJSONArgs(fc.args || p.args);
        const id = callId(name, callIndex++);
        const ids = recentCallIds.get(name) || [];
        ids.push(id);
        recentCallIds.set(name, ids);
        return { id, type: 'function' as const, function: { name, arguments: JSON.stringify(args) } };
      });
      messages.push({ role: 'assistant', content: textParts || null, reasoning_content: thoughtParts || undefined, tool_calls: toolCalls });
    } else if (googleToolResults.length > 0 || sdkToolResults.length > 0) {
      const results = googleToolResults.length > 0 ? googleToolResults : sdkToolResults;
      for (const p of results) {
        const fr = p.functionResponse || {};
        const name = fr.name || p.toolName || 'unknown';
        const resultObj = fr.response || p.result || {};
        const contentStr = typeof resultObj === 'string' ? resultObj : JSON.stringify(parseJSONArgs(resultObj));
        const ids = recentCallIds.get(name) || [];
        const id = ids.shift() || callId(name, callIndex++);
        messages.push({ role: 'tool', tool_call_id: id, content: contentStr });
      }
      // Antigravity can put validation failures beside an otherwise empty tool
      // response. Defer it until consecutive result messages finish so feedback
      // cannot interrupt the results of parallel calls.
      if (textParts) pendingToolFeedback.push({ role: 'user', content: textParts });
    } else if (imageParts.length > 0) {
      const content: OpenAIContentPart[] = [];
      if (textParts) {
        content.push({ type: 'text', text: textParts });
      }
      content.push(...imageParts);
      messages.push({ role, content: content.length === 1 && content[0].type === 'text' ? (content[0] as OpenAITextPart).text : content });
    } else {
      messages.push({ role, content: textParts, reasoning_content: thoughtParts || undefined });
    }
  }

  flushToolFeedback();
  return { system: systemInstruction, messages };
}

export function mapExternalMessagesToCore(messages: any[]): MappedRequest {
  const coreMessages: OpenAIMessage[] = [];

  for (const msg of messages) {
    const role = msg.role === 'assistant' ? 'assistant'
      : msg.role === 'system' ? 'system'
      : msg.role === 'tool' ? 'tool'
      : 'user';

    if (msg.parts && Array.isArray(msg.parts)) {
      const text = msg.parts.map((p: any) => p.text || '').join('');
      coreMessages.push({ role, content: text });
    } else if (msg.content) {
      coreMessages.push({ role, content: msg.content });
    }
  }

  return { messages: coreMessages };
}

export function mapTools(tools: Tool[] | undefined): Record<string, CoreTool> | undefined {
  if (!tools || tools.length === 0) return undefined;

  const result: Record<string, CoreTool> = {};
  for (const tool of tools) {
    if (tool.functionDeclarations) {
      for (const fd of tool.functionDeclarations) {
        const parameters = fd.parametersJsonSchema ?? fd.parameters;
        result[fd.name] = {
          description: fd.description || '',
          parameters: parameters == null ? undefined : mapSchema(parameters),
        };
      }
    }
  }
  return Object.keys(result).length > 0 ? result : undefined;
}

const TYPE_MAP: Record<string, string> = {
  STRING: 'string',
  INTEGER: 'integer',
  BOOLEAN: 'boolean',
  ARRAY: 'array',
  OBJECT: 'object',
  NUMBER: 'number',
  NULL: 'null',
};

function mapSchema(schema: Record<string, unknown>): Record<string, unknown> {
  const result = structuredClone(schema);
  normalizeSchemaTypes(result);
  return result;
}

const INTEGER_CONSTRAINTS = ['minLength', 'maxLength', 'minItems', 'maxItems', 'minProperties', 'maxProperties', 'minContains', 'maxContains'];

function normalizeSchemaTypes(schema: unknown): void {
  if (!schema || typeof schema !== 'object' || Array.isArray(schema)) return;
  const node = schema as Record<string, unknown>;
  // Gemini/protobuf encodes int64 constraints as decimal strings. Only convert
  // exact safe integers at schema nodes; defaults/examples remain user data.
  for (const key of INTEGER_CONSTRAINTS) {
    const value = node[key];
    if (typeof value === 'string' && /^(?:0|[1-9]\d*)$/.test(value) && Number.isSafeInteger(Number(value))) {
      node[key] = Number(value);
    }
  }
  if (typeof node.type === 'string') {
    node.type = TYPE_MAP[node.type] || node.type;
  } else if (Array.isArray(node.type)) {
    node.type = node.type.map(type => typeof type === 'string' ? TYPE_MAP[type] || type : type);
  }

  // Only visit schema-bearing keywords: values in const, enum, default and
  // examples are application data, even when they contain a property "type".
  for (const key of ['$defs', 'definitions', 'properties', 'patternProperties', 'dependentSchemas', 'dependencies']) {
    const children = node[key];
    if (children && typeof children === 'object' && !Array.isArray(children)) {
      for (const child of Object.values(children)) normalizeSchemaTypes(child);
    }
  }
  for (const key of ['additionalProperties', 'unevaluatedProperties', 'propertyNames', 'additionalItems', 'unevaluatedItems', 'contains', 'not', 'if', 'then', 'else', 'contentSchema']) {
    normalizeSchemaTypes(node[key]);
  }
  for (const key of ['items', 'prefixItems', 'allOf', 'anyOf', 'oneOf']) {
    const children = node[key];
    if (Array.isArray(children)) {
      for (const child of children) normalizeSchemaTypes(child);
    } else {
      normalizeSchemaTypes(children);
    }
  }
}

/**
 * IDE 模型设置允许选择的全部推理档位。
 * 刻意独立于 reasoning-effort.ts 的窄类型（那套只用于本地配置文件的模型匹配）。
 */
export const VALID_IDE_EFFORTS = new Set(['none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max']);

export function mapGenerationConfig(config: GenerationConfig | null | undefined): MappedConfig {
  if (!config) return {};
  const result: MappedConfig = {
    maxTokens: config.maxOutputTokens,
    temperature: config.temperature,
    topP: config.topP,
    topK: config.topK,
    stopSequences: config.stopSequences,
  };
  // IDE 模型设置里显式选择的档位优先。注意：这里用的是独立完整集合，
  // 不能复用 reasoning-effort.ts 的窄类型，否则 none/minimal/xhigh/max
  // 会被误判为非法而静默回落到默认值。
  const ideEffort = typeof config.reasoningEffort === 'string' ? config.reasoningEffort.trim().toLowerCase() : '';
  if (ideEffort && VALID_IDE_EFFORTS.has(ideEffort)) {
    result.providerOptions = { openai: { reasoningEffort: ideEffort } };
  } else if (ideEffort) {
    logger.warn(`[mapper] 忽略非法 reasoningEffort: ${config.reasoningEffort}`);
  }
  // includeThoughts 只表示“需要返回思考内容”，并不代表档位：
  // 记为最后的兜底提示，避免把用户在 IDE 里配置的 low 覆盖成 medium。
  if (config.thinkingConfig?.includeThoughts) {
    result.thinkingHint = 'medium';
  }
  if (config.compactionReasoningEffort !== undefined) {
    let effort;
    try { effort = validateCompactionEffort(config.compactionReasoningEffort); }
    catch { throw Object.assign(new Error('Invalid compaction reasoning effort'), { status: 400 }); }
    if (effort !== 'inherit') {
      result.compactionEffort = effort;
      result.providerOptions = { openai: { reasoningEffort: effort } };
      delete result.temperature;
      delete result.topP;
      delete result.topK;
    }
  }
  return result;
}

export function constructToolCallText(name: string, args: Record<string, unknown>): string {
  return `<function_calls><invoke name="${name}">${JSON.stringify(args)}</invoke></function_calls>`;
}

function parseJSONArgs(args: Buffer | string | Record<string, unknown> | undefined): Record<string, unknown> {
  if (!args) return {};
  if (typeof args === 'object' && !Buffer.isBuffer(args)) return args as Record<string, unknown>;
  try {
    const str = Buffer.isBuffer(args) ? args.toString('utf-8') : args;
    return JSON.parse(str);
  } catch {
    return {};
  }
}
