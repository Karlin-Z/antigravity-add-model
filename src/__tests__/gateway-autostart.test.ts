import { beforeEach, describe, expect, it, vi } from 'vitest';
import {
  ensureLocalGatewayRunning,
  isConnectionRefusedError,
  isLoopbackUrl,
  resetGatewayAutoStartState,
} from '../proxy/gatewayAutoStart';

const LOCAL_URL = 'http://127.0.0.1:51000/v1beta';

beforeEach(() => {
  resetGatewayAutoStartState();
  delete process.env.ANTIGRAVITY_GATEWAY_AUTOSTART;
});

describe('isLoopbackUrl', () => {
  it.each(['http://127.0.0.1:51000/v1beta', 'http://localhost:51000', 'http://[::1]:51000/health'])(
    'accepts %s 作为本地回环地址',
    (value) => {
      expect(isLoopbackUrl(value)).toBe(true);
    },
  );

  it.each([
    'https://127.0.0.1:51000/v1beta', // 只处理 http，避免误判 TLS 端点
    'http://192.168.1.10:51000',
    'http://gateway.example.com',
    'not a url',
  ])('拒绝 %s', (value) => {
    expect(isLoopbackUrl(value)).toBe(false);
  });
});

describe('isConnectionRefusedError', () => {
  it('识别顶层 code', () => {
    expect(isConnectionRefusedError(Object.assign(new Error('connect ECONNREFUSED'), { code: 'ECONNREFUSED' }))).toBe(
      true,
    );
  });

  it('识别 cause 链', () => {
    const error = new Error('fetch failed', { cause: { code: 'ECONNREFUSED' } });
    expect(isConnectionRefusedError(error)).toBe(true);
  });

  it('识别 AggregateError 的子错误', () => {
    const error = new AggregateError([new Error('connect refused'), { message: 'connect ECONNREFUSED ::1:51000' }]);
    expect(isConnectionRefusedError(error)).toBe(true);
  });

  it('拒绝其他错误', () => {
    expect(isConnectionRefusedError(new Error('Upstream idle timeout.'))).toBe(false);
    expect(isConnectionRefusedError({ code: 'ECONNRESET' })).toBe(false);
    expect(isConnectionRefusedError(undefined)).toBe(false);
  });
});

describe('ensureLocalGatewayRunning', () => {
  it('网关已就绪时不触发拉起', async () => {
    const probe = vi.fn().mockResolvedValue(true);
    const launch = vi.fn(() => true);

    await expect(
      ensureLocalGatewayRunning(LOCAL_URL, { probe, launch, pollIntervalMs: 5, timeoutMs: 200 }),
    ).resolves.toBe(true);
    expect(probe).toHaveBeenCalledTimes(1);
    expect(launch).not.toHaveBeenCalled();
  });

  it('网关未运行时拉起并等待就绪', async () => {
    let attempts = 0;
    const probe = vi.fn(async () => {
      attempts += 1;
      return attempts > 2;
    });
    const launch = vi.fn(() => true);

    await expect(
      ensureLocalGatewayRunning(LOCAL_URL, { probe, launch, pollIntervalMs: 5, timeoutMs: 500 }),
    ).resolves.toBe(true);
    expect(launch).toHaveBeenCalledTimes(1);
    expect(probe.mock.calls.length).toBeGreaterThanOrEqual(3);
  });

  it('并发调用只拉起一个网关进程', async () => {
    const probe = vi.fn().mockResolvedValue(false);
    let resolveLaunch: () => void = () => undefined;
    const launchStarted = new Promise<void>((resolve) => {
      resolveLaunch = resolve;
    });
    const launch = vi.fn(() => {
      void launchStarted;
      return true;
    });

    const first = ensureLocalGatewayRunning(LOCAL_URL, { probe, launch, pollIntervalMs: 5, timeoutMs: 100 });
    const second = ensureLocalGatewayRunning(LOCAL_URL, { probe, launch, pollIntervalMs: 5, timeoutMs: 100 });
    resolveLaunch();
    await Promise.all([first, second]);

    expect(launch).toHaveBeenCalledTimes(1);
  });

  it('拉起失败后进入冷却期，冷却期内不再重复拉起', async () => {
    const probe = vi.fn().mockResolvedValue(false);
    const launch = vi.fn(() => false);

    await expect(
      ensureLocalGatewayRunning(LOCAL_URL, { probe, launch, pollIntervalMs: 5, timeoutMs: 100, cooldownMs: 1000 }),
    ).resolves.toBe(false);
    await expect(
      ensureLocalGatewayRunning(LOCAL_URL, { probe, launch, pollIntervalMs: 5, timeoutMs: 100, cooldownMs: 1000 }),
    ).resolves.toBe(false);
    expect(launch).toHaveBeenCalledTimes(1);
  });

  it('拉起后迟迟未就绪时返回 false 并进入冷却期', async () => {
    const probe = vi.fn().mockResolvedValue(false);
    const launch = vi.fn(() => true);

    await expect(
      ensureLocalGatewayRunning(LOCAL_URL, { probe, launch, pollIntervalMs: 5, timeoutMs: 40, cooldownMs: 5000 }),
    ).resolves.toBe(false);
    const probeAfterTimeouts = probe.mock.calls.length;
    await expect(
      ensureLocalGatewayRunning(LOCAL_URL, { probe, launch, pollIntervalMs: 5, timeoutMs: 40, cooldownMs: 5000 }),
    ).resolves.toBe(false);
    expect(launch).toHaveBeenCalledTimes(1);
    // 冷却期内仍会先探测一次，但不会再拉起。
    expect(probe.mock.calls.length).toBe(probeAfterTimeouts + 1);
  });

  it('非回环地址既不探测也不拉起', async () => {
    const probe = vi.fn().mockResolvedValue(true);
    const launch = vi.fn(() => true);

    await expect(
      ensureLocalGatewayRunning('http://gateway.example.com/v1beta', { probe, launch }),
    ).resolves.toBe(false);
    expect(probe).not.toHaveBeenCalled();
    expect(launch).not.toHaveBeenCalled();
  });

  it('环境变量 ANTIGRAVITY_GATEWAY_AUTOSTART=0 时完全关闭', async () => {
    process.env.ANTIGRAVITY_GATEWAY_AUTOSTART = '0';
    const probe = vi.fn().mockResolvedValue(false);
    const launch = vi.fn(() => true);

    await expect(ensureLocalGatewayRunning(LOCAL_URL, { probe, launch })).resolves.toBe(false);
    expect(probe).not.toHaveBeenCalled();
    expect(launch).not.toHaveBeenCalled();
    delete process.env.ANTIGRAVITY_GATEWAY_AUTOSTART;
  });

  it('调用方已取消时立即返回 false', async () => {
    const controller = new AbortController();
    controller.abort();
    const probe = vi.fn().mockResolvedValue(false);
    const launch = vi.fn(() => true);

    await expect(
      ensureLocalGatewayRunning(LOCAL_URL, { probe, launch, signal: controller.signal }),
    ).resolves.toBe(false);
    expect(launch).not.toHaveBeenCalled();
  });

  it('拉起过程中取消时返回 false', async () => {
    const controller = new AbortController();
    const probe = vi.fn().mockResolvedValue(false);
    const launch = vi.fn(() => {
      setTimeout(() => controller.abort(), 5);
      return true;
    });

    await expect(
      ensureLocalGatewayRunning(LOCAL_URL, {
        probe,
        launch,
        signal: controller.signal,
        pollIntervalMs: 5,
        timeoutMs: 5000,
      }),
    ).resolves.toBe(false);
  });

  it('拉起实现抛异常时按失败处理', async () => {
    const probe = vi.fn().mockResolvedValue(false);
    const launch = vi.fn(() => {
      throw new Error('spawn failed');
    });

    await expect(ensureLocalGatewayRunning(LOCAL_URL, { probe, launch, pollIntervalMs: 5, timeoutMs: 100 })).resolves.toBe(
      false,
    );
  });
});
