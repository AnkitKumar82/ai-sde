/**
 * Tests for the Ollama embedding provider adapter (`src/context-manager/ollama-embeddings.ts`)
 * using a stubbed global fetch. No network access or Ollama server is required.
 *
 * Issue #9 validation requirements covered here:
 * - Test successful embedding generation.
 * - Test batch embedding (order/count preservation and request splitting).
 * - Test unavailable Ollama instance.
 * - Test malformed responses.
 * - Test empty inputs.
 * - Test embedding dimension validation.
 * - Test timeout handling and provider replaceability behind the EmbeddingProvider interface.
 */
import { test, describe, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { OllamaEmbeddingProvider } from '../src/context-manager/ollama-embeddings.js';
import { createContextManager } from '../src/context-manager/index.js';
import { FakeIndexer, InMemoryVectorStore, PipelineRetriever, FakeBuilder, makeChunk } from './context-manager-mocks.js';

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

/** Builds a successful `/api/embed` JSON response for the given request body. */
function embedResponse(body: unknown): Response {
  const { input } = body as { input: string[] };
  return new Response(
    JSON.stringify({ model: 'nomic-embed-text', embeddings: input.map((_, i) => [i + 0.1, i + 0.2, i + 0.3]) }),
    { status: 200, headers: { 'content-type': 'application/json' } }
  );
}

describe('OllamaEmbeddingProvider', () => {
  test('generates an embedding for a single text and posts the expected /api/embed wire body', async () => {
    const calls = stubFetch((call) => embedResponse(call.body));
    const provider = new OllamaEmbeddingProvider('http://127.0.0.1:11434/', 'nomic-embed-text');
    const embeddings = await provider.embed(['hello world']);
    assert.equal(calls.length, 1);
    assert.equal(calls[0]!.url, 'http://127.0.0.1:11434/api/embed'); // trailing slash on baseUrl is normalized
    const body = calls[0]!.body as { model: string; input: string[]; stream: boolean };
    assert.equal(body.model, 'nomic-embed-text');
    assert.deepEqual(body.input, ['hello world']);
    assert.equal(body.stream, false);
    assert.equal(embeddings.length, 1);
    assert.deepEqual(embeddings[0]!.vector, [0.1, 0.2, 0.3]);
    assert.equal(embeddings[0]!.dimensions, 3);
    assert.equal(embeddings[0]!.model, 'nomic-embed-text');
    assert.equal(provider.name, 'ollama');
  });

  test('supports a configurable model such as mxbai-embed-large', async () => {
    const calls = stubFetch((call) => embedResponse(call.body));
    const provider = new OllamaEmbeddingProvider('http://127.0.0.1:11434', 'mxbai-embed-large');
    const embeddings = await provider.embed(['query text']);
    const body = calls[0]!.body as { model: string };
    assert.equal(body.model, 'mxbai-embed-large');
    assert.equal(embeddings[0]!.model, 'mxbai-embed-large');
  });

  test('preserves order and count for batch embedding within a single request', async () => {
    const calls = stubFetch((call) => embedResponse(call.body));
    const provider = new OllamaEmbeddingProvider('http://127.0.0.1:11434', 'nomic-embed-text');
    const texts = ['alpha', 'beta', 'gamma'];
    const embeddings = await provider.embed(texts);
    assert.equal(calls.length, 1);
    const body = calls[0]!.body as { input: string[] };
    assert.deepEqual(body.input, texts);
    assert.equal(embeddings.length, 3);
    // Each vector is derived from its input index, proving order preservation.
    assert.deepEqual(embeddings.map((e) => e.vector[0]), [0.1, 1.1, 2.1]);
  });

  test('splits inputs larger than batchSize into sequential requests and concatenates in order', async () => {
    const calls = stubFetch((call) => embedResponse(call.body));
    const provider = new OllamaEmbeddingProvider('http://127.0.0.1:11434', 'nomic-embed-text', { batchSize: 2 });
    const texts = ['t0', 't1', 't2', 't3', 't4'];
    const embeddings = await provider.embed(texts);
    assert.equal(calls.length, 3); // 2 + 2 + 1
    assert.deepEqual((calls[0]!.body as { input: string[] }).input, ['t0', 't1']);
    assert.deepEqual((calls[1]!.body as { input: string[] }).input, ['t2', 't3']);
    assert.deepEqual((calls[2]!.body as { input: string[] }).input, ['t4']);
    assert.equal(embeddings.length, 5);
    assert.deepEqual(embeddings.map((e) => e.vector[0]), [0.1, 1.1, 0.1, 1.1, 0.1]);
  });

  test('handles empty input safely without performing any request', async () => {
    const calls = stubFetch(() => embedResponse({ input: [] }));
    const provider = new OllamaEmbeddingProvider('http://127.0.0.1:11434', 'nomic-embed-text');
    const embeddings = await provider.embed([]);
    assert.deepEqual(embeddings, []);
    assert.equal(calls.length, 0); // no fetch, no timer
  });

  test('provides a meaningful error when the Ollama server is unreachable', async () => {
    stubFetch(() => Promise.reject(new TypeError('fetch failed')));
    const provider = new OllamaEmbeddingProvider('http://127.0.0.1:11434', 'nomic-embed-text');
    await assert.rejects(() => provider.embed(['hello']), (error: Error) => {
      assert.match(error.message, /Could not reach the Ollama server at http:\/\/127\.0\.0\.1:11434/);
      assert.match(error.message, /ollama serve/);
      assert.match(error.message, /nomic-embed-text/);
      return true;
    });
  });

  test('maps HTTP error responses to a sanitized error mentioning the status', async () => {
    stubFetch(() => new Response('model not found', { status: 404, headers: { 'content-type': 'text/plain' } }));
    const provider = new OllamaEmbeddingProvider('http://127.0.0.1:11434', 'missing-model');
    await assert.rejects(() => provider.embed(['hello']), (error: Error) => {
      assert.match(error.message, /Ollama embedding HTTP 404/);
      assert.match(error.message, /model not found/);
      // 404 additionally hints that the endpoint may be unsupported by the installed Ollama version.
      assert.match(error.message, /\/api\/embed endpoint may not be supported/);
      return true;
    });
  });

  test('maps a 500 HTTP error without the 404 version hint', async () => {
    stubFetch(() => new Response('internal server error', { status: 500, headers: { 'content-type': 'text/plain' } }));
    const provider = new OllamaEmbeddingProvider('http://127.0.0.1:11434', 'nomic-embed-text');
    await assert.rejects(() => provider.embed(['hello']), (error: Error) => {
      assert.match(error.message, /Ollama embedding HTTP 500/);
      assert.doesNotMatch(error.message, /may not be supported/);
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
    const provider = new OllamaEmbeddingProvider('http://127.0.0.1:11434', 'nomic-embed-text', { timeoutMs: 50 });
    await assert.rejects(() => provider.embed(['hello']), (error: Error) => {
      assert.match(error.message, /timed out after 50ms/);
      return true;
    });
  });

  test('rejects malformed responses that lack an embeddings array', async () => {
    stubFetch(() => new Response(JSON.stringify({ model: 'nomic-embed-text' }), { status: 200, headers: { 'content-type': 'application/json' } }));
    const provider = new OllamaEmbeddingProvider('http://127.0.0.1:11434', 'nomic-embed-text');
    await assert.rejects(() => provider.embed(['hello']), (error: Error) => {
      assert.match(error.message, /malformed response/);
      assert.match(error.message, /"embeddings" array/);
      return true;
    });
  });

  test('rejects responses whose embeddings field is not an array', async () => {
    stubFetch(() => new Response(JSON.stringify({ embeddings: 'not-an-array' }), { status: 200, headers: { 'content-type': 'application/json' } }));
    const provider = new OllamaEmbeddingProvider('http://127.0.0.1:11434', 'nomic-embed-text');
    await assert.rejects(() => provider.embed(['hello']), /malformed response/);
  });

  test('rejects responses with a vector count that does not match the input count', async () => {
    stubFetch(() => new Response(JSON.stringify({ embeddings: [[0.1, 0.2]] }), { status: 200, headers: { 'content-type': 'application/json' } }));
    const provider = new OllamaEmbeddingProvider('http://127.0.0.1:11434', 'nomic-embed-text');
    await assert.rejects(() => provider.embed(['a', 'b']), /returned 1 embeddings for 2 input texts/);
  });

  test('rejects vectors containing non-numeric, null, or NaN components', async () => {
    const badVectors = [
      [[0.1, 'two', 0.3]], // string component
      [[0.1, null, 0.3]], // null component
      [[0.1, NaN, 0.3]] // NaN component (serialized as null in JSON, still rejected)
    ];
    for (const embeddings of badVectors) {
      stubFetch(() => new Response(JSON.stringify({ embeddings }), { status: 200, headers: { 'content-type': 'application/json' } }));
      const provider = new OllamaEmbeddingProvider('http://127.0.0.1:11434', 'nomic-embed-text');
      await assert.rejects(() => provider.embed(['hello']), /malformed embedding.*finite numbers/);
    }
  });

  test('rejects empty vectors', async () => {
    stubFetch(() => new Response(JSON.stringify({ embeddings: [[]] }), { status: 200, headers: { 'content-type': 'application/json' } }));
    const provider = new OllamaEmbeddingProvider('http://127.0.0.1:11434', 'nomic-embed-text');
    await assert.rejects(() => provider.embed(['hello']), /malformed embedding/);
  });

  test('validates embedding dimensions: inconsistent vector lengths are rejected', async () => {
    stubFetch(() => new Response(JSON.stringify({ embeddings: [[0.1, 0.2, 0.3], [0.4, 0.5]] }), { status: 200, headers: { 'content-type': 'application/json' } }));
    const provider = new OllamaEmbeddingProvider('http://127.0.0.1:11434', 'nomic-embed-text');
    await assert.rejects(() => provider.embed(['a', 'b']), /inconsistent embedding dimensions: 3 and 2/);
  });

  test('validates embedding dimensions: expectedDimensions mismatch is rejected', async () => {
    stubFetch((call) => embedResponse(call.body)); // returns 3-dimensional vectors
    const provider = new OllamaEmbeddingProvider('http://127.0.0.1:11434', 'nomic-embed-text', { expectedDimensions: 768 });
    await assert.rejects(() => provider.embed(['hello']), (error: Error) => {
      assert.match(error.message, /produced 3-dimensional vectors, but 768 dimensions were expected/);
      return true;
    });
  });

  test('accepts vectors matching the configured expectedDimensions', async () => {
    stubFetch((call) => embedResponse(call.body));
    const provider = new OllamaEmbeddingProvider('http://127.0.0.1:11434', 'nomic-embed-text', { expectedDimensions: 3 });
    const embeddings = await provider.embed(['hello']);
    assert.equal(embeddings[0]!.dimensions, 3);
  });

  test('works unchanged as the embedding provider inside DefaultContextManager (provider replaceability)', async () => {
    const calls = stubFetch((call) => embedResponse(call.body));
    const provider = new OllamaEmbeddingProvider('http://127.0.0.1:11434', 'nomic-embed-text');
    const store = new InMemoryVectorStore();
    const indexer = new FakeIndexer([
      makeChunk({ id: 'doc1-chunk0', documentId: 'doc1', text: 'first chunk' }),
      makeChunk({ id: 'doc1-chunk1', documentId: 'doc1', text: 'second chunk' }),
      makeChunk({ id: 'doc2-chunk0', documentId: 'doc2', text: 'another document' })
    ]);
    const manager = createContextManager({
      embeddingProvider: provider,
      vectorStore: store,
      indexer,
      retriever: new PipelineRetriever(provider, store),
      builder: new FakeBuilder()
    });
    const status = await manager.indexRepository('/fake/repo');
    assert.equal(status.state, 'ready');
    assert.equal(status.documentCount, 2);
    assert.equal(status.chunkCount, 3);
    assert.equal(store.upserted.length, 3);
    assert.equal(calls.length, 1); // all three chunks fit in one default batch
    // Retrieval through the same provider/store pipeline works with the real provider.
    const results = await manager.search({ query: 'first chunk', topK: 2 });
    assert.equal(results.length, 2);
  });
});