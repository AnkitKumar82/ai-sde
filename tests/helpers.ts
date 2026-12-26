/**
 * Shared test helpers for the LLM provider abstraction test suite.
 *
 * The suite runs on Node's built-in `node:test` runner via the existing `tsx` devDependency,
 * so no new test framework dependency is introduced. All provider tests use mocked transports
 * (stubbed global fetch or injected fake providers); no network access or real credentials are required.
 */
import type { AppConfig, LlmConfig } from '../src/types.js';
import type { ChatMessage, ChatRequest, LlmProvider, ProviderCapabilities } from '../src/llm/provider.js';

/** Builds a minimal valid `AppConfig` for tests, with overridable sections. */
export function makeAppConfig(overrides: Partial<AppConfig['agent']> & { llm?: AppConfig['llm'] } = {}): AppConfig {
  const { llm, ...agentOverrides } = overrides;
  return {
    version: 1,
    agent: {
      temperature: 0.1,
      numCtx: 32768,
      humanCheckpointEveryToolCalls: 100,
      requestTimeoutMs: 180000,
      maxCommandTimeoutMs: 600000,
      maxContextChars: 100000,
      ignoredPaths: ['.git', 'node_modules', '.env', '.env.*', 'secrets'],
      ...agentOverrides
    },
    workflow: {
      stages: ['design', 'implementation', 'tests', 'github-push', 'review'],
      requireApprovalBeforePush: true,
      requireApprovalBeforePullRequest: true,
      maxChangedFiles: 100,
      maxDiffLines: 10000
    },
    ...(llm === undefined ? {} : { llm })
  };
}

/** Builds a fully populated `LlmConfig` for tests, with overridable provider settings. */
export function makeLlmConfig(overrides: {
  provider?: LlmConfig['provider'];
  ollama?: Partial<LlmConfig['providers']['ollama']>;
  openai?: Partial<LlmConfig['providers']['openai']>;
} = {}): LlmConfig {
  return {
    provider: overrides.provider ?? 'ollama',
    providers: {
      ollama: { baseUrl: 'http://127.0.0.1:11434', model: 'qwen3-coder:30b', timeoutMs: 180000, ...overrides.ollama },
      openai: { apiKeyEnv: 'OPENAI_API_KEY', model: 'gpt-4.1', timeoutMs: 120000, ...overrides.openai }
    }
  };
}

/** A scripted `LlmProvider` that records every request and replays canned assistant messages or errors. */
export class FakeProvider implements LlmProvider {
  readonly name = 'fake';
  readonly capabilities: ProviderCapabilities = { toolCalling: true, supportsTemperature: true, contextLimitParam: 'numCtx', streaming: false };
  /** Every chat request the agent sent, in order. */
  readonly requests: ChatRequest[] = [];
  /** Canned responses: an assistant message to return, or an Error to throw. */
  private readonly script: Array<ChatMessage | Error>;

  constructor(script: Array<ChatMessage | Error>) {
    this.script = [...script];
  }

  async chat(request: ChatRequest): Promise<{ message: ChatMessage }> {
    this.requests.push(structuredClone(request));
    const next = this.script.shift();
    if (next === undefined) throw new Error('FakeProvider exhausted its scripted responses.');
    if (next instanceof Error) throw next;
    return { message: next };
  }
}

/** Saves, then restores, a set of environment variables around a test. */
export function withEnv(vars: Record<string, string | undefined>, run: () => void | Promise<void>): Promise<void> {
  const previous = new Map<string, string | undefined>();
  for (const key of Object.keys(vars)) previous.set(key, process.env[key]);
  for (const [key, value] of Object.entries(vars)) {
    if (value === undefined) delete process.env[key];
    else process.env[key] = value;
  }
  const restore = (): void => {
    for (const [key, value] of previous) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  };
  return Promise.resolve(run()).finally(restore);
}

/** Captures console.warn calls made during `run` and returns them as strings. */
export async function captureWarnings(run: () => void | Promise<void>): Promise<string[]> {
  const original = console.warn;
  const warnings: string[] = [];
  console.warn = (...args: unknown[]): void => { warnings.push(args.map(String).join(' ')); };
  try {
    await run();
  } finally {
    console.warn = original;
  }
  return warnings;
}

/** Captures console.log calls made during `run` and returns them as strings. */
export async function captureLogs(run: () => void | Promise<void>): Promise<string[]> {
  const original = console.log;
  const logs: string[] = [];
  console.log = (...args: unknown[]): void => { logs.push(args.map(String).join(' ')); };
  try {
    await run();
  } finally {
    console.log = original;
  }
  return logs;
}