import { EventEmitter } from 'events';
import * as db from './db.js';

export interface RequestRecord {
  id: string;
  timestamp: string;
  model: string;
  resolvedModel: string;
  direction: 'incoming' | 'outgoing';
  type: 'text' | 'tool-call' | 'error';
  content: string;
  toolCalls?: { name: string; args: any }[];
  promptTokens?: number;
  outputTokens?: number;
  duration?: number;
  status?: number;
  error?: string;
  sessionId?: string;
  provider?: string;
  cost?: number;
  attempts?: number;
  failoverEvents?: string;
  cachedTokens?: number;
  /** 已序列化的请求快照（仅在 AG_GATEWAY_SAVE_SNAPSHOTS=1 时提供）。 */
  requestInput?: Record<string, unknown> | string;
}

/** 单批最多积压条数；达到即立刻 flush，避免长事务与内存堆积。 */
const MAX_BATCH = 50;
/** 批写间隔：把一次请求的多条写合并成一次 fsync，显著降低同步写阻塞 TTFT 的时间。 */
const FLUSH_INTERVAL_MS = 200;
/** SSE 推送正文摘要长度：仪表盘只用来预览，不需要整段会话文本。 */
const PREVIEW_CHARS = 200;

class RequestStore extends EventEmitter {
  private queue: (() => void)[] = [];
  private timer: ReturnType<typeof setTimeout> | undefined;
  private closed = false;

  push(record: RequestRecord): void {
    if (this.closed) return;
    const toolCalls = record.toolCalls?.length ? JSON.stringify(record.toolCalls) : undefined;
    const snapshot = record.requestInput;
    // 写库动作延后到 flush，避免在首包前同步落盘拖慢 TTFT。
    this.queue.push(() => {
      db.insertRequest({
        id: record.id,
        sessionId: record.sessionId,
        timestamp: record.timestamp,
        model: record.model,
        resolvedModel: record.resolvedModel,
        provider: record.provider || '',
        direction: record.direction,
        type: record.type,
        content: record.content,
        promptTokens: record.promptTokens,
        outputTokens: record.outputTokens,
        toolCalls,
        error: record.error,
        durationMs: record.duration,
        attempts: record.attempts,
        cost: record.cost,
        failoverEvents: record.failoverEvents,
        cachedTokens: record.cachedTokens,
      });
      if (snapshot) db.saveRequestSnapshot(record.id, snapshot);
    });
    const { requestInput: _snapshot, content, ...publicRecord } = record;
    // 只推送正文摘要：整段会话文本在 SSE 上会被再序列化一遍，是纯浪费。
    this.emit('request', {
      ...publicRecord,
      contentPreview: content.length > PREVIEW_CHARS ? `${content.slice(0, PREVIEW_CHARS)}…` : content,
    });
    if (this.queue.length >= MAX_BATCH) this.flush();
    else this.schedule();
  }

  private schedule(): void {
    if (this.timer) return;
    this.timer = setTimeout(() => {
      this.timer = undefined;
      this.flush();
    }, FLUSH_INTERVAL_MS);
    this.timer.unref?.();
  }

  /** 立即把队列写入数据库（单事务），用于关闭、清理与读取前的一致性保障。 */
  flush(): void {
    if (this.timer) {
      clearTimeout(this.timer);
      this.timer = undefined;
    }
    if (!this.queue.length) return;
    const pending = this.queue;
    this.queue = [];
    try {
      db.runBatch(() => {
        for (const write of pending) write();
      });
    } catch {
      // 批量失败时逐条重试，避免因单条异常丢掉整批记录。
      for (const write of pending) {
        try { write(); } catch { /* 单条写入失败不影响其余记录 */ }
      }
    }
  }

  /** 先落盘再停止接收，保证进程退出时历史不丢。 */
  close(): void {
    this.flush();
    this.closed = true;
  }

  /** 同一进程内重复 startGateway() 时重新开放接收。 */
  reopen(): void {
    this.closed = false;
  }

  getAll(): RequestRecord[] {
    this.flush();
    return db.getAllRequests() as RequestRecord[];
  }

  getDates(): { date: string; count: number }[] {
    this.flush();
    return db.getRequestDates();
  }

  getByDate(date: string): RequestRecord[] {
    this.flush();
    return db.getRequestsByDate(date) as RequestRecord[];
  }

  search(q: string, page: number = 1, perPage: number = 50): { rows: RequestRecord[]; total: number } {
    this.flush();
    const offset = (page - 1) * perPage;
    return db.searchRequests(q, perPage, offset) as any;
  }

  searchAll(q: string, page: number = 1, perPage: number = 50): { requests: { rows: RequestRecord[]; total: number }; sessions: { rows: any[]; total: number }; logs: { rows: any[]; total: number } } {
    this.flush();
    const offset = (page - 1) * perPage;
    return {
      requests: db.searchRequests(q, perPage, offset) as any,
      sessions: db.searchSessions(q, perPage, offset) as any,
      logs: db.searchLogs(q, perPage, offset) as any,
    };
  }

  getStats(todayOnly?: boolean): { totalRequests: number; totalTokens: number; totalToolCalls: number; errors: number; total_cost: number; prompt_tokens: number; output_tokens: number; requests: number } {
    this.flush();
    return db.getStats(todayOnly);
  }

  clear(): void {
    this.flush();
    db.clearRequests();
    this.emit('cleared');
  }
}

export const requestStore = new RequestStore();
