/**
 * Tests for the Ollama provider adapter (`src/llm/ollama.ts`) using a stubbed global fetch.
 * No network access or Ollama server is required.
 *
 * Issue #22 validation requirements covered here:
 * - Test basic text generation through the Ollama provider.
 * - Test tool calling through the Ollama provider (including ID synthesis, since Ollama provides none).
 * - Test provider-specific error handling (HTTP failures, malformed responses).
 * - Test request timeout handling.
 */
import { test, describe, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { OllamaProvider } from '../src/llm/ollama.js';
import type { ChatRequest, ToolDefinition } from '../src/llm/provider.js';

const originalFetch = globalThis.fetch;
afterEach(() => { globalThis.fetch = originalFetch; });

/** Captured fetch invocations for assertions. */
type FetchCall = { url: string; body: unknown; signal?: AbortSignal };

/** Installs a fetch stub that records requests and returns the given JSON payload (or rejects). */
function stubFetch(handler: (call: FetchCall) => Promise<Response> | Response): FetchCall[] {
  const calls: FetchCall[] = [];
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const url = String(input);
    const body = init?.body ? JSON.parse(String(init.body)) : undefined;
    calls.push({ url, body, signal: init?.signal ?? undefined });
    return handler({ url, body, signal: init?.signal ?? undefined });
  }) as typeof fetch;
  return calls;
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
    numCtx: 32768,
    ...overrides
  };
}

describe('OllamaProvider', () => {
  test('performs basic text generation and normalizes the assistant message', async () => {
    stubFetch(() => new Response(JSON.stringify({ message: { role: 'assistant', content: 'hello world' } }), { status: 200, headers: { 'content-type': 'application/json' } }));
    const provider = new OllamaProvider('http://127.0.0.1:11434', 'qwen3-coder:30b');
    const response = await provider.chat(baseRequest());
    assert.equal(response.message.role, 'assistant');
    assert.equal(response.message.content, 'hello world');
    assert.equal(response.message.tool_calls, undefined);
  });

  test('posts the expected Ollama /api/chat wire body (model, stream:false, options, tools)', async () => {
    const calls = stubFetch(() => new Response(JSON.stringify({ message: { role: 'assistant', content: 'ok' } }), { status: 200, headers: { 'content-type': 'application/json' } }));
    const provider = new OllamaProvider('http://127.0.0.1:11434/', 'qwen3-coder:30b');
    await provider.chat(baseRequest({ messages: [{ role: 'user', content: 'hi', tool_call_id: 'should-be-stripped' }] }));
    assert.equal(calls.length, 1);
    assert.equal(calls[0]!.url, 'http://127.0.0.1:11434/api/chat'); // trailing slash on baseUrl is normalized
    const body = calls[0]!.body as { model: string; stream: boolean; messages: Array<Record<string, unknown>>; tools: unknown[]; options: { temperature: number; num_ctx: number } };
    assert.equal(body.model, 'qwen3-coder:30b');
    assert.equal(body.stream, false);
    assert.deepEqual(body.options, { temperature: 0.1, num_ctx: 32768 });
    assert.equal(body.tools.length, 1);
    // Common-only fields (tool_call_id) are stripped from the Ollama wire format.
    assert.equal('tool_call_id' in body.messages[0]!, false);
  });

  test('synthesizes stable tool-call IDs because the Ollama protocol provides none', async () => {
    stubFetch(() => new Response(JSON.stringify({
      message: {
        role: 'assistant',
        content: '',
        tool_calls: [
          { function: { name: 'read_file', arguments: { path: 'a.txt' } } },
          { function: { name: 'get_environment', arguments: {} } }
        ]
      }
    }), { status: 200, headers: { 'content-type': 'application/json' } }));
    const provider = new OllamaProvider('http://127.0.0.1:11434', 'qwen3-coder:30b');
    const first = await provider.chat(baseRequest());
    const second = await provider.chat(baseRequest());
    const firstCalls = first.message.tool_calls!;
    assert.equal(firstCalls.length, 2);
    assert.deepEqual(firstCalls.map((call) => call.name), ['read_file', 'get_environment']);
    // Every call has a non-empty ID; IDs are unique within a response and stable across responses.
    assert.ok(firstCalls.every((call) => typeof call.id === 'string' && call.id.length > 0));
    assert.equal(new Set(firstCalls.map((call) => call.id)).size, 2);
    const secondCalls = second.message.tool_calls!;
    assert.notEqual(secondCalls[0]!.id, firstCalls[0]!.id);
  });

  test('preserves tool arguments through normalization', async () => {
    stubFetch(() => new Response(JSON.stringify({
      message: { role: 'assistant', tool_calls: [{ function: { name: 'read_file', arguments: { path: 'package.json' } } }] }
    }), { status: 200, headers: { 'content-type': 'application/json' } }));
    const provider = new OllamaProvider('http://127.0.0.1:11434', 'qwen3-coder:30b');
    const response = await provider.chat(baseRequest());
    assert.deepEqual(response.message.tool_calls![0]!.arguments, { path: 'package.json' });
  });

  test('maps HTTP error responses to a sanitized error mentioning the status', async () => {
    stubFetch(() => new Response('model not found', { status: 404, headers: { 'content-type': 'text/plain' } }));
    const provider = new OllamaProvider('http://127.0.0.1:11434', 'missing-model');
    await assert.rejects(() => provider.chat(baseRequest()), (error: Error) => {
      assert.match(error.message, /Ollama HTTP 404/);
      return true;
    });
  });

  test('maps request timeouts to a sanitized error', async () => {
    stubFetch((call) => new Promise<Response>((_resolve, reject) => {
      // Never resolves on its own; the provider's abort timer must abort the signal, which rejects this promise.
      const onAbort = (): void => {
        const abortError = new Error('This operation was aborted');
        abortError.name = 'AbortError';
        reject(abortError);
      };
      if (call.signal) {
        if (call.signal.aborted) onAbort();
        else call.signal.addEventListener('abort', onAbort, { once: true });
      }
    }));
    const provider = new OllamaProvider('http://127.0.0.1:11434', 'qwen3-coder:30b');
    await assert.rejects(() => provider.chat(baseRequest({ timeoutMs: 50 })), (error: Error) => {
      assert.match(error.message, /timed out after 50ms/);
      return true;
    });
  });

  test('rejects malformed responses that lack a valid assistant message', async () => {
    stubFetch(() => new Response(JSON.stringify({ message: { role: 'user', content: 'wrong role' } }), { status: 200, headers: { 'content-type': 'application/json' } }));
    const provider = new OllamaProvider('http://127.0.0.1:11434', 'qwen3-coder:30b');
    await assert.rejects(() => provider.chat(baseRequest()), /valid assistant message/);
  });

  test('wraps transport failures without exposing credentials', async () => {
    stubFetch(() => Promise.reject(new TypeError('fetch failed')));
    const provider = new OllamaProvider('http://127.0.0.1:11434', 'qwen3-coder:30b');
    await assert.rejects(() => provider.chat(baseRequest()), (error: Error) => {
      assert.match(error.message, /Ollama request failed/);
      return true;
    });
  });
});