/**
 * Tests for the SearXNG web search provider adapter (`src/search/searxng.ts`) using a stubbed global fetch.
 * No network access or SearXNG server is required.
 *
 * Issue #23 validation requirements covered here:
 * - Test successful searches and result normalization (title, URL, snippet, domain, publication date).
 * - Test empty results handling.
 * - Test maximum result limits (request override, configured default, hard ceiling).
 * - Test timeout and provider failure handling (HTTP errors, transport failures, malformed responses).
 * - Test malformed search queries and provider responses.
 * - Test URL validation/normalization (non-http schemes rejected, fragments stripped).
 * - Test that API credentials are sent as a bearer header but never appear in error messages.
 */
import { test, describe, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { SearxngProvider } from '../src/search/searxng.js';
import type { SearchRequest } from '../src/search/provider.js';

const originalFetch = globalThis.fetch;
afterEach(() => { globalThis.fetch = originalFetch; });

/** Captured fetch invocations for assertions. */
type FetchCall = { url: string; init?: RequestInit };

/** Installs a fetch stub that records requests and returns the given response (or rejects). */
function stubFetch(handler: (call: FetchCall) => Promise<Response> | Response): FetchCall[] {
  const calls: FetchCall[] = [];
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    calls.push({ url: String(input), init });
    return handler({ url: String(input), init });
  }) as typeof fetch;
  return calls;
}

/** Builds a SearXNG JSON search payload with the given raw result entries. */
function searxngPayload(results: unknown[]): string {
  return JSON.stringify({ query: 'test', results });
}

function jsonResponse(body: string, status = 200): Response {
  return new Response(body, { status, headers: { 'content-type': 'application/json' } });
}

function baseRequest(overrides: Partial<SearchRequest> = {}): SearchRequest {
  return { query: 'typescript generics', ...overrides };
}

describe('SearxngProvider', () => {
  test('performs a successful search and normalizes results into the common structured format', async () => {
    const calls = stubFetch(() => jsonResponse(searxngPayload([
      {
        title: '  TypeScript Handbook  ',
        url: 'https://www.typescriptlang.org/docs/handbook/#section',
        content: '  The TypeScript handbook explains generics.  ',
        publishedDate: ' 2024-05-01T00:00:00Z '
      },
      { title: 'No date entry', url: 'https://example.test/page', content: 'snippet' }
    ])));
    const provider = new SearxngProvider('http://127.0.0.1:8080', 5000, 5);
    const response = await provider.search(baseRequest());
    assert.equal(response.provider, 'searxng');
    assert.equal(response.query, 'typescript generics');
    assert.equal(response.results.length, 2);
    const first = response.results[0]!;
    assert.equal(first.title, 'TypeScript Handbook');
    // Fragment is stripped from the normalized URL.
    assert.equal(first.url, 'https://www.typescriptlang.org/docs/handbook/');
    assert.equal(first.snippet, 'The TypeScript handbook explains generics.');
    assert.equal(first.domain, 'www.typescriptlang.org');
    assert.equal(first.publishedDate, '2024-05-01T00:00:00Z');
    // Optional publication date is absent (not empty-string) when the provider omits it.
    assert.equal('publishedDate' in response.results[1]!, false);
    // The request targets the SearXNG /search endpoint with format=json and the query.
    assert.equal(calls.length, 1);
    const url = new URL(calls[0]!.url);
    assert.equal(url.origin + url.pathname, 'http://127.0.0.1:8080/search');
    assert.equal(url.searchParams.get('q'), 'typescript generics');
    assert.equal(url.searchParams.get('format'), 'json');
  });

  test('normalizes a trailing slash on the base URL and forwards categories and time_range', async () => {
    const calls = stubFetch(() => jsonResponse(searxngPayload([])));
    const provider = new SearxngProvider('http://127.0.0.1:8080/', 5000, 5);
    await provider.search(baseRequest({ categories: ['news', 'it'], timeRange: 'week' }));
    const url = new URL(calls[0]!.url);
    assert.equal(url.origin + url.pathname, 'http://127.0.0.1:8080/search');
    assert.equal(url.searchParams.get('categories'), 'news,it');
    assert.equal(url.searchParams.get('time_range'), 'week');
  });

  test('handles empty results gracefully', async () => {
    stubFetch(() => jsonResponse(searxngPayload([])));
    const provider = new SearxngProvider('http://127.0.0.1:8080', 5000, 5);
    const response = await provider.search(baseRequest());
    assert.deepEqual(response.results, []);
  });

  test('enforces the request maxResults limit', async () => {
    stubFetch(() => jsonResponse(searxngPayload([
      { title: 'a', url: 'https://a.test/1', content: '' },
      { title: 'b', url: 'https://b.test/2', content: '' },
      { title: 'c', url: 'https://c.test/3', content: '' }
    ])));
    const provider = new SearxngProvider('http://127.0.0.1:8080', 5000, 5);
    const response = await provider.search(baseRequest({ maxResults: 2 }));
    assert.equal(response.results.length, 2);
    assert.deepEqual(response.results.map((r) => r.domain), ['a.test', 'b.test']);
  });

  test('uses the configured defaultMaxResults when the request omits maxResults', async () => {
    stubFetch(() => jsonResponse(searxngPayload([
      { title: 'a', url: 'https://a.test/1', content: '' },
      { title: 'b', url: 'https://b.test/2', content: '' },
      { title: 'c', url: 'https://c.test/3', content: '' }
    ])));
    const provider = new SearxngProvider('http://127.0.0.1:8080', 5000, 1);
    const response = await provider.search(baseRequest());
    assert.equal(response.results.length, 1);
  });

  test('caps results at the hard ceiling of 20 regardless of the requested count', async () => {
    const many = Array.from({ length: 30 }, (_, i) => ({ title: `t${i}`, url: `https://site${i}.test/`, content: '' }));
    stubFetch(() => jsonResponse(searxngPayload(many)));
    const provider = new SearxngProvider('http://127.0.0.1:8080', 5000, 20);
    const response = await provider.search(baseRequest({ maxResults: 100 }));
    assert.equal(response.results.length, 20);
  });

  test('maps request timeouts to a sanitized error', async () => {
    stubFetch((call) => new Promise<Response>((_resolve, reject) => {
      // Never resolves on its own; the provider's abort timer must abort the signal, which rejects this promise.
      const onAbort = (): void => {
        const abortError = new Error('This operation was aborted');
        abortError.name = 'AbortError';
        reject(abortError);
      };
      if (call.init?.signal) {
        if (call.init.signal.aborted) onAbort();
        else call.init.signal.addEventListener('abort', onAbort, { once: true });
      }
    }));
    const provider = new SearxngProvider('http://127.0.0.1:8080', 50, 5);
    await assert.rejects(() => provider.search(baseRequest()), (error: Error) => {
      assert.match(error.message, /timed out after 50ms/);
      return true;
    });
  });

  test('maps HTTP error responses to a sanitized error mentioning the status', async () => {
    stubFetch(() => new Response('rate limited', { status: 429, headers: { 'content-type': 'text/plain' } }));
    const provider = new SearxngProvider('http://127.0.0.1:8080', 5000, 5);
    await assert.rejects(() => provider.search(baseRequest()), (error: Error) => {
      assert.match(error.message, /Searxng HTTP 429/);
      return true;
    });
  });

  test('maps transport failures to a sanitized error', async () => {
    stubFetch(() => Promise.reject(new TypeError('fetch failed')));
    const provider = new SearxngProvider('http://127.0.0.1:8080', 5000, 5);
    await assert.rejects(() => provider.search(baseRequest()), (error: Error) => {
      assert.match(error.message, /Searxng search failed/);
      return true;
    });
  });

  test('rejects malformed provider responses that lack a results array', async () => {
    stubFetch(() => jsonResponse(JSON.stringify({ error: 'format not enabled' })));
    const provider = new SearxngProvider('http://127.0.0.1:8080', 5000, 5);
    await assert.rejects(() => provider.search(baseRequest()), (error: Error) => {
      assert.match(error.message, /malformed response/i);
      assert.match(error.message, /format=json/);
      return true;
    });
  });

  test('rejects non-http result URLs and strips fragments during normalization', async () => {
    stubFetch(() => jsonResponse(searxngPayload([
      { title: 'file scheme', url: 'file:///etc/passwd', content: '' },
      { title: 'javascript scheme', url: 'javascript:alert(1)', content: '' },
      { title: 'not a url', url: 'not a url', content: '' },
      { title: 'missing url', content: '' },
      { title: 'ok', url: 'https://ok.test/page#section', content: '' }
    ])));
    const provider = new SearxngProvider('http://127.0.0.1:8080', 5000, 5);
    const response = await provider.search(baseRequest());
    // Only the http(s) entry survives; non-web schemes and invalid URLs are dropped.
    assert.equal(response.results.length, 1);
    assert.equal(response.results[0]!.url, 'https://ok.test/page');
    assert.equal(response.results[0]!.domain, 'ok.test');
  });

  test('truncates oversized snippets to bound context consumption', async () => {
    const longContent = 'x'.repeat(2000);
    stubFetch(() => jsonResponse(searxngPayload([{ title: 'long', url: 'https://long.test/', content: longContent }])));
    const provider = new SearxngProvider('http://127.0.0.1:8080', 5000, 5);
    const response = await provider.search(baseRequest());
    assert.equal(response.results[0]!.snippet.length, 500);
  });

  test('sends a configured API key as a bearer header and never exposes it in errors', async () => {
    const calls = stubFetch(() => new Response('unauthorized', { status: 401, headers: { 'content-type': 'text/plain' } }));
    const provider = new SearxngProvider('http://127.0.0.1:8080', 5000, 5, 'super-secret-key');
    await assert.rejects(() => provider.search(baseRequest()), (error: Error) => {
      assert.match(error.message, /Searxng HTTP 401/);
      assert.doesNotMatch(error.message, /super-secret-key/);
      return true;
    });
    const headers = calls[0]!.init?.headers as Record<string, string>;
    assert.equal(headers.authorization, 'Bearer super-secret-key');
  });

  test('does not send an authorization header when no API key is configured', async () => {
    const calls = stubFetch(() => jsonResponse(searxngPayload([])));
    const provider = new SearxngProvider('http://127.0.0.1:8080', 5000, 5);
    await provider.search(baseRequest());
    const headers = calls[0]!.init?.headers as Record<string, string>;
    assert.equal(headers.authorization, undefined);
  });
});
