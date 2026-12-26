/**
 * Tests for the OpenAI provider adapter (`src/llm/openai.ts`) using a stubbed global fetch.
 * The official `openai` SDK captures the global fetch at client construction time, so the stub
 * is installed before each provider is constructed. No network access or real credentials are required.
 *
 * Issue #22 validation requirements covered here:
 * - Test basic text generation through the OpenAI provider.
 * - Test tool calling and multiple tool calls in a single assistant response.
 * - Test tool result correlation using tool call IDs (request wire format).
 * - Test provider-specific error handling (authentication, rate limits, connection failures).
 * - Test request timeout handling.
 * - API keys are never exposed in error messages.
 */
import { test, describe, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { OpenAiProvider } from '../src/llm/openai.js';
import type { ChatMessage, ChatRequest, ToolDefinition } from '../src/llm/provider.js';

const TEST_API_KEY = 'sk-test-secret-key-abc123';
const originalFetch = globalThis.fetch;
afterEach(() => { globalThis.fetch = originalFetch; });

type CapturedRequest = { url: string; body: Record<string, unknown>; headers: Headers; signal?: AbortSignal };

/** Installs a fetch stub that records requests and replies via the handler. */
function stubFetch(handler: (request: CapturedRequest, attempt: number) => Promise<Response> | Response): CapturedRequest[] {
  const captured: CapturedRequest[] = [];
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const url = String(input);
    const body = init?.body ? JSON.parse(String(init.body)) as Record<string, unknown> : {};
    const headers = new Headers(init?.headers ?? undefined);
    captured.push({ url, body, headers, signal: init?.signal ?? undefined });
    return handler({ url, body, headers, signal: init?.signal ?? undefined }, captured.length);
  }) as typeof fetch;
  return captured;
}

/** Builds a successful Chat Completions response body. */
function completionBody(message: Record<string, unknown>): unknown {
  return {
    id: 'chatcmpl-test',
    object: 'chat.completion',
    created: 1700000000,
    model: 'gpt-4.1',
    choices: [{ index: 0, message: { role: 'assistant', ...message }, finish_reason: 'stop' }],
    usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 }
  };
}

/** Builds an OpenAI-style error response. */
function errorResponse(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
}

const sampleTools: ToolDefinition[] = [{
  type: 'function',
  function: { name: 'read_file', description: 'Read a file.', parameters: { type: 'object', properties: { path: { type: 'string' } }, required: ['path'], additionalProperties: false } }
}];

function baseRequest(overrides: Partial<ChatRequest> = {}): ChatRequest {
  return {
    messages: [
      { role: 'system', content: 'system prompt' },
      { role: 'user', content: 'do the thing' }
    ],
    tools: sampleTools,
    temperature: 0.1,
    timeoutMs: 5000,
    ...overrides
  };
}

describe('OpenAiProvider', () => {
  test('performs basic text generation and normalizes the assistant message', async () => {
    stubFetch(() => new Response(JSON.stringify(completionBody({ content: 'hello world' })), { status: 200, headers: { 'content-type': 'application/json' } }));
    const provider = new OpenAiProvider('gpt-4.1', TEST_API_KEY, 5000);
    const response = await provider.chat(baseRequest());
    assert.equal(response.message.role, 'assistant');
    assert.equal(response.message.content, 'hello world');
    assert.equal(response.message.tool_calls, undefined);
  });

  test('sends the expected Chat Completions request (model, temperature, stream:false, tools, bearer auth)', async () => {
    const captured = stubFetch(() => new Response(JSON.stringify(completionBody({ content: 'ok' })), { status: 200, headers: { 'content-type': 'application/json' } }));
    const provider = new OpenAiProvider('gpt-4.1', TEST_API_KEY, 5000);
    await provider.chat(baseRequest());
    assert.equal(captured.length, 1);
    assert.match(captured[0]!.url, /chat\/completions$/);
    const body = captured[0]!.body;
    assert.equal(body.model, 'gpt-4.1');
    assert.equal(body.temperature, 0.1);
    assert.equal(body.stream, false);
    assert.equal((body.tools as unknown[]).length, 1);
    assert.equal(captured[0]!.headers.get('authorization'), `Bearer ${TEST_API_KEY}`);
  });

  test('correlates tool results by tool_call_id in the request wire format', async () => {
    const captured = stubFetch(() => new Response(JSON.stringify(completionBody({ content: 'ok' })), { status: 200, headers: { 'content-type': 'application/json' } }));
    const provider = new OpenAiProvider('gpt-4.1', TEST_API_KEY, 5000);
    const messages: ChatMessage[] = [
      { role: 'user', content: 'run it' },
      { role: 'assistant', tool_calls: [{ id: 'call_abc', name: 'read_file', arguments: '{"path":"a.txt"}' }] },
      { role: 'tool', tool_name: 'read_file', tool_call_id: 'call_abc', content: 'file contents' }
    ];
    await provider.chat(baseRequest({ messages }));
    const wireMessages = captured[0]!.body.messages as Array<Record<string, unknown>>;
    const toolResult = wireMessages.find((message) => message.role === 'tool');
    assert.ok(toolResult, 'tool result message must be present');
    assert.equal(toolResult!.tool_call_id, 'call_abc');
    // The assistant tool call keeps its real ID and JSON-string arguments.
    const assistant = wireMessages.find((message) => message.role === 'assistant');
    const wireCalls = assistant!.tool_calls as Array<Record<string, unknown>>;
    assert.equal(wireCalls[0]!.id, 'call_abc');
    assert.equal(typeof wireCalls[0]!.function, 'object');
  });

  test('normalizes multiple tool calls in a single assistant response, preserving real IDs and JSON-string arguments', async () => {
    stubFetch(() => new Response(JSON.stringify(completionBody({
      content: null,
      tool_calls: [
        { id: 'call_one', type: 'function', function: { name: 'read_file', arguments: '{"path":"a.txt"}' } },
        { id: 'call_two', type: 'function', function: { name: 'get_environment', arguments: '{}' } }
      ]
    })), { status: 200, headers: { 'content-type': 'application/json' } }));
    const provider = new OpenAiProvider('gpt-4.1', TEST_API_KEY, 5000);
    const response = await provider.chat(baseRequest());
    const calls = response.message.tool_calls!;
    assert.equal(calls.length, 2);
    assert.deepEqual(calls.map((call) => call.id), ['call_one', 'call_two']);
    assert.deepEqual(calls.map((call) => call.name), ['read_file', 'get_environment']);
    // OpenAI delivers arguments as JSON strings; the adapter keeps them for the agent's parser.
    assert.equal(typeof calls[0]!.arguments, 'string');
    assert.deepEqual(JSON.parse(calls[0]!.arguments as string), { path: 'a.txt' });
  });

  test('maps authentication failures to a sanitized error that never contains the API key', async () => {
    stubFetch(() => errorResponse(401, { error: { message: 'Incorrect API key provided', type: 'invalid_request_error', code: 'invalid_api_key' } }));
    const provider = new OpenAiProvider('gpt-4.1', TEST_API_KEY, 5000);
    await assert.rejects(() => provider.chat(baseRequest()), (error: Error) => {
      assert.match(error.message, /authentication failed/i);
      assert.ok(!error.message.includes(TEST_API_KEY), 'error must not contain the API key');
      return true;
    });
  });

  test('maps rate-limit responses to a sanitized error after the SDK retry budget is exhausted', async () => {
    const captured = stubFetch(() => errorResponse(429, { error: { message: 'Rate limit reached', type: 'requests', code: 'rate_limit_exceeded' } }));
    const provider = new OpenAiProvider('gpt-4.1', TEST_API_KEY, 5000);
    await assert.rejects(() => provider.chat(baseRequest()), (error: Error) => {
      assert.match(error.message, /rate limit/i);
      assert.ok(!error.message.includes(TEST_API_KEY), 'error must not contain the API key');
      return true;
    });
    // The SDK retries 429s (maxRetries: 2), so the stub must have been called 3 times.
    assert.equal(captured.length, 3);
  });

  test('maps connection failures to a sanitized error', async () => {
    stubFetch(() => Promise.reject(new TypeError('fetch failed')));
    const provider = new OpenAiProvider('gpt-4.1', TEST_API_KEY, 5000);
    await assert.rejects(() => provider.chat(baseRequest()), (error: Error) => {
      assert.match(error.message, /Could not reach the OpenAI API/);
      assert.ok(!error.message.includes(TEST_API_KEY), 'error must not contain the API key');
      return true;
    });
  });

  test('maps request timeouts to a sanitized error', async () => {
    const captured = stubFetch((request) => new Promise<Response>((_resolve, reject) => {
      // Never resolves on its own; the SDK's timeout aborts the signal, which rejects this promise.
      const onAbort = (): void => {
        const abortError = new Error('This operation was aborted');
        abortError.name = 'AbortError';
        reject(abortError);
      };
      if (request.signal) {
        if (request.signal.aborted) onAbort();
        else request.signal.addEventListener('abort', onAbort, { once: true });
      }
    }));
    const provider = new OpenAiProvider('gpt-4.1', TEST_API_KEY, 5000);
    await assert.rejects(() => provider.chat(baseRequest({ timeoutMs: 100 })), (error: Error) => {
      assert.ok(!error.message.includes(TEST_API_KEY), 'error must not contain the API key');
      assert.match(error.message, /gpt-4\.1/);
      return true;
    });
    assert.ok(captured.length >= 1);
  });

  test('rejects malformed responses that lack a valid assistant message', async () => {
    stubFetch(() => new Response(JSON.stringify({ id: 'x', object: 'chat.completion', created: 1, model: 'gpt-4.1', choices: [] }), { status: 200, headers: { 'content-type': 'application/json' } }));
    const provider = new OpenAiProvider('gpt-4.1', TEST_API_KEY, 5000);
    await assert.rejects(() => provider.chat(baseRequest()), (error: Error) => {
      assert.match(error.message, /valid assistant message/);
      return true;
    });
  });
});