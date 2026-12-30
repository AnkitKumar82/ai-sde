/**
 * Tests for the embedding provider factory (`src/context-manager/embeddings.ts`):
 * provider selection through configuration, default resolution for absent settings,
 * unknown-provider errors, and forwarding of timeout/dimension options.
 *
 * Issue #9 validation requirements covered here:
 * - Test provider initialization for Ollama.
 * - Test default configuration when the embeddings block is absent.
 * - Test invalid provider configuration (unknown provider name).
 * - Test that configurable base URL, model, timeout, and expected dimensions reach the provider.
 *
 * The suite runs on Node's built-in `node:test` runner via the existing `tsx` devDependency,
 * matching the conventions of the other test files; no new dependencies are introduced.
 */
import { test, describe, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { createEmbeddingProvider } from '../src/context-manager/embeddings.js';
import { OllamaEmbeddingProvider } from '../src/context-manager/ollama-embeddings.js';
import type { ContextConfig } from '../src/types.js';

const originalFetch = globalThis.fetch;
afterEach(() => { globalThis.fetch = originalFetch; });

/** Captured fetch invocations for assertions. */
type FetchCall = { url: string; body: unknown };

/** Installs a fetch stub that records requests and returns 3-dimensional vectors for the request. */
function stubFetch(): FetchCall[] {
  const calls: FetchCall[] = [];
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const body = init?.body ? JSON.parse(String(init.body)) : undefined;
    calls.push({ url: String(input), body });
    const { input: texts } = body as { input: string[] };
    return new Response(
      JSON.stringify({ model: 'stub', embeddings: texts.map(() => [0.1, 0.2, 0.3]) }),
      { status: 200, headers: { 'content-type': 'application/json' } }
    );
  }) as typeof fetch;
  return calls;
}

describe('createEmbeddingProvider factory', () => {
  test('initializes the Ollama embedding provider when selected', () => {
    const provider = createEmbeddingProvider({ provider: 'ollama', model: 'nomic-embed-text', baseUrl: 'http://127.0.0.1:11434' });
    assert.equal(provider.name, 'ollama');
    assert.ok(provider instanceof OllamaEmbeddingProvider);
  });

  test('resolves full defaults when the embeddings configuration is absent', async () => {
    const calls = stubFetch();
    const provider = createEmbeddingProvider(undefined);
    assert.equal(provider.name, 'ollama');
    assert.ok(provider instanceof OllamaEmbeddingProvider);
    await provider.embed(['hello']);
    assert.equal(calls.length, 1);
    assert.equal(calls[0]!.url, 'http://127.0.0.1:11434/api/embed');
    assert.equal((calls[0]!.body as { model: string }).model, 'nomic-embed-text');
  });

  test('resolves full defaults for an empty embeddings object', async () => {
    const calls = stubFetch();
    const provider = createEmbeddingProvider({});
    await provider.embed(['hello']);
    assert.equal(calls[0]!.url, 'http://127.0.0.1:11434/api/embed');
    assert.equal((calls[0]!.body as { model: string }).model, 'nomic-embed-text');
  });

  test('honors a custom base URL and model from configuration', async () => {
    const calls = stubFetch();
    const provider = createEmbeddingProvider({ provider: 'ollama', model: 'mxbai-embed-large', baseUrl: 'http://ollama.internal:11434/' });
    await provider.embed(['hello']);
    assert.equal(calls[0]!.url, 'http://ollama.internal:11434/api/embed'); // trailing slash normalized
    assert.equal((calls[0]!.body as { model: string }).model, 'mxbai-embed-large');
  });

  test('fails with a clear error listing supported providers for an unknown provider name', () => {
    const config: ContextConfig['embeddings'] = { provider: 'openai-embeddings' };
    assert.throws(
      () => createEmbeddingProvider(config),
      (error: Error) => {
        assert.match(error.message, /Unsupported embedding provider/i);
        assert.match(error.message, /openai-embeddings/);
        assert.match(error.message, /ollama/);
        return true;
      }
    );
  });

  test('forwards configured dimensions as the expected-dimension check', async () => {
    stubFetch(); // returns 3-dimensional vectors
    const provider = createEmbeddingProvider({ provider: 'ollama', dimensions: 768 });
    await assert.rejects(() => provider.embed(['hello']), (error: Error) => {
      assert.match(error.message, /produced 3-dimensional vectors, but 768 dimensions were expected/);
      return true;
    });
  });

  test('forwards configured timeoutMs to the provider', async () => {
    globalThis.fetch = (async (_input: RequestInfo | URL, init?: RequestInit): Promise<Response> =>
      new Promise<Response>((_resolve, reject) => {
        // Never resolves on its own; the provider's abort timer must abort the signal.
        const onAbort = (): void => {
          const abortError = new Error('This operation was aborted');
          abortError.name = 'AbortError';
          reject(abortError);
        };
        const signal = init?.signal;
        if (signal) {
          if (signal.aborted) onAbort();
          else signal.addEventListener('abort', onAbort, { once: true });
        }
      })) as typeof fetch;
    const provider = createEmbeddingProvider({ provider: 'ollama', timeoutMs: 1000 });
    await assert.rejects(() => provider.embed(['hello']), /timed out after 1000ms/);
  });
});