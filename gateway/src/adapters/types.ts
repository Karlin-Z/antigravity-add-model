import type { OpenAIMessage } from '../mapper.js';

export interface StreamUsage {
  promptTokens?: number;
  completionTokens?: number;
  cachedTokens?: number;
}

export interface StreamChunk {
  type: 'text' | 'tool-call' | 'error' | 'done' | 'thought' | 'attempt' | 'session-id' | 'usage';
  content?: string;
  name?: string;
  args?: Record<string, unknown>;
  finishReason?: string;
  attempt?: number;
  status?: 'trying' | 'retrying' | 'failover' | 'failed';
  fallback?: boolean;
  sessionId?: string;
  usage?: StreamUsage;
}

export interface ModelAdapter {
  provider: string;
  stream(
    model: string,
    messages: OpenAIMessage[],
    tools?: Record<string, unknown>,
    config?: Record<string, unknown>,
    signal?: AbortSignal,
    system?: string,
  ): AsyncGenerator<StreamChunk>;
}
