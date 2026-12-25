import { dataFile } from './data-paths.js';
/**
 * Reasoning Effort Configuration
 *
 * Tracks per-model reasoning effort settings. Some models (DeepSeek R-series,
 * NVIDIA stepfun, certain OpenAI o-series) support a reasoning_effort parameter
 * that controls how much "thinking" the model does before answering.
 *
 * Stored in proxy/reasoning-effort.json.
 * Applied in the OpenAI adapter when building the request body.
 */

import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { logger } from './logger.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const CONFIG_PATH = dataFile('reasoning-effort.json');

export type ReasoningEffort = 'default' | 'low' | 'medium' | 'high' | 'max';

export interface ReasoningEffortConfig {
  /** model id (resolved model name, not alias) → effort level */
  models: Record<string, ReasoningEffort>;
}

/**
 * Models known to support reasoning_effort.
 * Matched against BOTH the model alias AND the resolved model name (both lowercased).
 *
 * Design decision: we match on the ALIAS (what Antigravity sends) because that's
 * what you set reasoning effort for in the dashboard — the alias is stable across
 * provider changes. Resolved names are also checked as a fallback so direct
 * provider model names work too.
 *
 * Patterns are ordered most-specific first to get the best label.
 */
export const REASONING_EFFORT_PATTERNS: { pattern: RegExp; provider: string; label: string }[] = [
  // DeepSeek R-series (direct names and via gateways)
  { pattern: /deepseek[-/.]?r1/i,                     provider: 'deepseek',  label: 'DeepSeek R1' },
  { pattern: /deepseek[-/.]?r2/i,                     provider: 'deepseek',  label: 'DeepSeek R2' },
  { pattern: /deepseek[-/.]?r[0-9]/i,                 provider: 'deepseek',  label: 'DeepSeek R-series' },
  { pattern: /deepseek[-/.]?reasoner/i,               provider: 'deepseek',  label: 'DeepSeek Reasoner' },
  // OpenAI o-series (direct and via OpenRouter/Zen)
  { pattern: /^o[1-9][-\s]/i,                         provider: 'openai',    label: 'OpenAI o-series' },
  { pattern: /^o[1-9]$/i,                              provider: 'openai',    label: 'OpenAI o-series' },
  { pattern: /openai\/o[1-9]/i,                        provider: 'openai',    label: 'OpenAI o-series (OpenRouter)' },
  { pattern: /o4-mini/i,                               provider: 'openai',    label: 'OpenAI o4-mini' },
  { pattern: /o3-mini/i,                               provider: 'openai',    label: 'OpenAI o3-mini' },
  { pattern: /o1-mini/i,                               provider: 'openai',    label: 'OpenAI o1-mini' },
  // NVIDIA stepfun / step models
  { pattern: /stepfun/i,                              provider: 'nvidia',    label: 'NVIDIA stepfun' },
  { pattern: /step-[0-9]/i,                            provider: 'nvidia',    label: 'NVIDIA stepfun' },
  // Qwen thinking variants
  { pattern: /qwen.*think/i,                           provider: 'qwen',      label: 'Qwen Thinking' },
  { pattern: /qwq/i,                                   provider: 'qwen',      label: 'QwQ (Qwen reasoning)' },
  // GLM thinking
  { pattern: /glm.*think/i,                            provider: 'zhipu',     label: 'GLM Thinking' },
  // Kimi thinking
  { pattern: /kimi.*think/i,                           provider: 'moonshot',  label: 'Kimi Thinking' },
  // Generic thinking/reasoning suffix patterns
  { pattern: /-thinking$/i,                            provider: 'generic',   label: 'Thinking model' },
  { pattern: /[-/]thinking[-/]/i,                      provider: 'generic',   label: 'Thinking model' },
  { pattern: /[-/]reasoner/i,                          provider: 'generic',   label: 'Reasoning model' },
];

/** Returns true if a resolved model name is known to support reasoning_effort */
export function supportsReasoningEffort(resolvedModel: string): boolean {
  const lower = resolvedModel.toLowerCase();
  return REASONING_EFFORT_PATTERNS.some(p => p.pattern.test(lower));
}

/** Returns a human label for a model's reasoning support, or null */
export function getReasoningLabel(resolvedModel: string): string | null {
  const lower = resolvedModel.toLowerCase();
  const match = REASONING_EFFORT_PATTERNS.find(p => p.pattern.test(lower));
  return match ? match.label : null;
}

// ---- Persistence ----

let _config: ReasoningEffortConfig = { models: {} };

function loadFromDisk(): void {
  try {
    if (fs.existsSync(CONFIG_PATH)) {
      _config = JSON.parse(fs.readFileSync(CONFIG_PATH, 'utf-8')) as ReasoningEffortConfig;
      if (!_config.models) _config.models = {};
    }
  } catch (e: any) {
    logger.warn('[reasoning-effort] Failed to load config: ' + e.message);
    _config = { models: {} };
  }
}

function saveToDisk(): boolean {
  try {
    fs.writeFileSync(CONFIG_PATH, JSON.stringify(_config, null, 2), 'utf-8');
    return true;
  } catch (e: any) {
    logger.error('[reasoning-effort] Failed to save config: ' + e.message);
    return false;
  }
}

loadFromDisk();

export function getReasoningEffortConfig(): ReasoningEffortConfig {
  return _config;
}

export function setModelReasoningEffort(model: string, effort: ReasoningEffort | null): boolean {
  if (!effort || effort === 'default') {
    delete _config.models[model];
  } else {
    _config.models[model] = effort;
  }
  return saveToDisk();
}

export function getEffortForModel(resolvedModel: string): ReasoningEffort | null {
  return _config.models[resolvedModel] || null;
}

/**
 * 统一的最终 effort 解析——**唯一取值来源**。
 *
 * 优先级（高 → 低）：
 *  1. `providerOptions.openai.reasoningEffort`（已由 mapper 保证 compaction > IDE 显式）
 *  2. reasoning-effort.json 中解析后的模型名
 *  3. reasoning-effort.json 中别名（Antigravity 发给网关的名字）
 *  4. `thinkingHint`（includeThoughts 的兜底 medium）
 *
 * 关键约束：`compactionEffort` **不参与**优先级判断。它只用于决定参数形态
 * （openrouter 的 reasoning 对象、anthropic 的 disabled、google 的预算换算）。
 * 这样 `streamWithThinkingRetry` 改写 providerOptions 时不会被 compactionEffort
 * 覆盖，降级重试才能真正生效。
 */
export function resolveEffort(
  config: Record<string, unknown> | undefined,
  resolvedModel: string,
  aliasModel?: string,
): string | undefined {
  const explicit = (config as any)?.providerOptions?.openai?.reasoningEffort;
  if (typeof explicit === 'string' && explicit && explicit !== 'default') return explicit;

  for (const name of [resolvedModel, aliasModel]) {
    if (!name) continue;
    const effort = getEffortForModel(name);
    if (effort && effort !== 'default') return effort;
  }

  const hint = (config as any)?.thinkingHint;
  if (typeof hint === 'string' && hint) return hint;
  return undefined;
}

export function reload(): void {
  loadFromDisk();
}
