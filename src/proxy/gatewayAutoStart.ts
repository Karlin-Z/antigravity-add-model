import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { spawn } from 'node:child_process';

/**
 * 本地网关按需自启。
 *
 * 设计要点：
 * - 仅在目标地址为回环地址（127.0.0.1 / localhost / ::1）时生效，绝不尝试拉起远程网关。
 * - 调用方先正常发请求，只有拿到 ECONNREFUSED 才调用本模块，网关正常运行时零额外开销。
 * - 同一 origin 的并发拉起合并为一个 Promise，避免瞬时打出多个网关进程。
 * - 失败后进入冷却期，避免上游反复失败时形成重试风暴。
 * - 可通过 ANTIGRAVITY_GATEWAY_AUTOSTART=0 全局关闭。
 */

export const GATEWAY_HEALTH_SERVICE = 'antigravity-model-gateway';
const DEFAULT_TIMEOUT_MS = 8000;
const DEFAULT_POLL_INTERVAL_MS = 250;
const DEFAULT_COOLDOWN_MS = 15000;
const HEALTH_PROBE_TIMEOUT_MS = 1000;

export interface GatewayAutoStartOptions {
  /** 拉起后等待就绪的总超时（毫秒）。 */
  timeoutMs?: number;
  /** 就绪轮询间隔（毫秒）。 */
  pollIntervalMs?: number;
  /** 拉起失败后的冷却时间（毫秒）。 */
  cooldownMs?: number;
  /** 调用方取消信号。 */
  signal?: AbortSignal;
  /** 就绪探测实现，测试可注入。 */
  probe?: (origin: string, signal?: AbortSignal) => Promise<boolean>;
  /** 拉起实现，测试可注入；返回 false 表示找不到可用的启动方式。 */
  launch?: () => boolean;
}

interface AutoStartConfig {
  nodePath?: string;
  cliPath?: string;
  scheduledTaskName?: string;
}

const inFlightStarts = new Map<string, Promise<boolean>>();
const lastFailedAt = new Map<string, number>();

/** 单元测试用：清空自启状态（进行中的 Promise 与冷却时间）。 */
export function resetGatewayAutoStartState(): void {
  inFlightStarts.clear();
  lastFailedAt.clear();
}

/** 判断地址是否为 http 协议的回环地址。 */
export function isLoopbackUrl(input: string | URL): boolean {
  let url: URL;
  try {
    url = input instanceof URL ? input : new URL(String(input));
  } catch {
    return false;
  }
  if (url.protocol !== 'http:') return false;
  const host = url.hostname.replace(/^\[|\]$/g, '').toLowerCase();
  return host === '127.0.0.1' || host === 'localhost' || host === '::1' || host === '0:0:0:0:0:0:0:1';
}

/** 递归判断错误链中是否存在连接被拒（ECONNREFUSED）。 */
export function isConnectionRefusedError(error: unknown, depth = 0): boolean {
  if (!error || depth > 4) return false;
  if (typeof error === 'string') return /\bECONNREFUSED\b/.test(error);
  if (typeof error !== 'object') return false;
  const value = error as { code?: unknown; message?: unknown; cause?: unknown; errors?: unknown };
  if (value.code === 'ECONNREFUSED') return true;
  if (typeof value.message === 'string' && /\bECONNREFUSED\b/.test(value.message)) return true;
  if (Array.isArray(value.errors) && value.errors.some((item) => isConnectionRefusedError(item, depth + 1)))
    return true;
  return isConnectionRefusedError(value.cause, depth + 1);
}

function autostartDisabled(): boolean {
  const flag = process.env.ANTIGRAVITY_GATEWAY_AUTOSTART;
  if (!flag) return false;
  const normalized = flag.trim().toLowerCase();
  return normalized === '0' || normalized === 'false' || normalized === 'off' || normalized === 'no';
}

function readConfigFile(): AutoStartConfig {
  const filename = path.join(os.homedir(), '.gemini', 'antigravity', 'gateway', 'autostart.json');
  try {
    const parsed = JSON.parse(fs.readFileSync(filename, 'utf8')) as AutoStartConfig;
    return parsed && typeof parsed === 'object' ? parsed : {};
  } catch {
    return {};
  }
}

function exists(target?: string): boolean {
  if (!target) return false;
  try {
    return fs.statSync(target).isFile();
  } catch {
    return false;
  }
}

/** 从 dist/proxy 向上查找网关 CLI；打包进客户端后该路径通常不存在，此时依赖配置或计划任务。 */
function findBundledCli(): string | undefined {
  const candidates = [
    path.resolve(__dirname, '..', '..', 'gateway', 'dist', 'cli.js'),
    path.resolve(__dirname, '..', '..', '..', 'gateway', 'dist', 'cli.js'),
  ];
  return candidates.find((candidate) => exists(candidate));
}

function resolveNodePath(configured?: string): string {
  if (exists(configured)) return configured!;
  if (process.platform === 'win32') {
    const preferred = 'C:\\Program Files\\nodejs\\node.exe';
    // 网关使用原生 SQLite，必须由系统安装的 Node 运行，避免使用 Electron 内置运行时。
    if (exists(preferred)) return preferred;
  }
  return 'node';
}

function spawnDetached(command: string, args: string[], cwd?: string): boolean {
  try {
    const child = spawn(command, args, {
      cwd: cwd && fs.existsSync(cwd) ? cwd : undefined,
      detached: true,
      stdio: 'ignore',
      windowsHide: true,
      env: process.env,
    });
    // 未监听的 error 事件会变成未捕获异常并崩溃代理进程。
    child.on('error', () => undefined);
    child.unref();
    return true;
  } catch {
    return false;
  }
}

/** 默认拉起实现：优先直接执行网关 CLI，其次回退到 Windows 计划任务。 */
export function launchLocalGateway(): boolean {
  const config = readConfigFile();
  const cliPath =
    (exists(process.env.ANTIGRAVITY_GATEWAY_CLI) ? process.env.ANTIGRAVITY_GATEWAY_CLI : undefined) ||
    (exists(config.cliPath) ? config.cliPath : undefined) ||
    findBundledCli();
  if (cliPath) {
    const nodePath = resolveNodePath(process.env.ANTIGRAVITY_GATEWAY_NODE || config.nodePath);
    const cwd = path.resolve(path.dirname(cliPath), '..', '..');
    if (spawnDetached(nodePath, [cliPath, 'start'], cwd)) return true;
  }
  if (process.platform === 'win32' && config.scheduledTaskName)
    return spawnDetached('schtasks.exe', ['/run', '/tn', config.scheduledTaskName]);
  return false;
}

/** 向网关 /health 探测一次；只有服务标识匹配才认为就绪。 */
async function probeHealth(origin: string, signal?: AbortSignal): Promise<boolean> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), HEALTH_PROBE_TIMEOUT_MS);
  const onAbort = () => controller.abort();
  signal?.addEventListener('abort', onAbort, { once: true });
  try {
    const response = await fetch(`${origin}/health`, {
      method: 'GET',
      signal: controller.signal,
      headers: { Accept: 'application/json' },
    });
    if (!response.ok) return false;
    const value = (await response.json()) as { service?: string };
    return value?.service === GATEWAY_HEALTH_SERVICE;
  } catch {
    return false;
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener('abort', onAbort);
  }
}

function delay(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    if (signal?.aborted) return resolve();
    const timer = setTimeout(finish, ms);
    function finish() {
      clearTimeout(timer);
      signal?.removeEventListener('abort', finish);
      resolve();
    }
    signal?.addEventListener('abort', finish, { once: true });
  });
}

async function waitUntilReady(origin: string, options: Required<Pick<GatewayAutoStartOptions, 'timeoutMs' | 'pollIntervalMs'>>, probe: NonNullable<GatewayAutoStartOptions['probe']>, signal?: AbortSignal): Promise<boolean> {
  const deadline = Date.now() + options.timeoutMs;
  while (Date.now() < deadline) {
    if (signal?.aborted) return false;
    if (await probe(origin, signal)) return true;
    if (signal?.aborted) return false;
    await delay(Math.min(options.pollIntervalMs, Math.max(0, deadline - Date.now())), signal);
  }
  return probe(origin, signal).catch(() => false);
}

/**
 * 确保本地网关正在运行。
 * 返回 true 表示网关已就绪（原本就在运行，或本次成功拉起）。
 */
export async function ensureLocalGatewayRunning(
  targetUrl: string | URL,
  options: GatewayAutoStartOptions = {},
): Promise<boolean> {
  if (autostartDisabled()) return false;
  if (!isLoopbackUrl(targetUrl)) return false;

  const origin = new URL(targetUrl instanceof URL ? targetUrl.toString() : String(targetUrl)).origin;
  const probe = options.probe || probeHealth;
  const signal = options.signal;
  const { timeoutMs = DEFAULT_TIMEOUT_MS, pollIntervalMs = DEFAULT_POLL_INTERVAL_MS, cooldownMs = DEFAULT_COOLDOWN_MS } =
    options;

  if (signal?.aborted) return false;
  if (await probe(origin, signal)) return true;

  const existing = inFlightStarts.get(origin);
  if (existing) {
    if (!signal) return existing;
    // 复用同一次拉起，但尊重本次调用方的取消。
    return Promise.race([
      existing,
      new Promise<boolean>((resolve) => signal.addEventListener('abort', () => resolve(false), { once: true })),
    ]);
  }

  const failedAt = lastFailedAt.get(origin);
  if (failedAt !== undefined && Date.now() - failedAt < cooldownMs) return false;

  const start = (async () => {
    const launch = options.launch || launchLocalGateway;
    let launched = false;
    try {
      launched = launch();
    } catch {
      launched = false;
    }
    if (!launched) {
      lastFailedAt.set(origin, Date.now());
      return false;
    }
    const ready = await waitUntilReady(origin, { timeoutMs, pollIntervalMs }, probe, signal);
    if (ready) lastFailedAt.delete(origin);
    else if (!signal?.aborted) lastFailedAt.set(origin, Date.now());
    return ready;
  })();

  inFlightStarts.set(origin, start);
  try {
    if (!signal) return await start;
    return await Promise.race([
      start,
      new Promise<boolean>((resolve) => signal.addEventListener('abort', () => resolve(false), { once: true })),
    ]);
  } finally {
    if (inFlightStarts.get(origin) === start) inFlightStarts.delete(origin);
  }
}
