import type { SearchRequest, SearchResponse, SearchResult, WebSearchProvider } from './provider.js';

/** Maximum characters retained per result snippet to bound LLM context consumption. */
const SNIPPET_LIMIT = 500;
/** Hard upper bound on the number of results returned, regardless of configuration. */
const MAX_RESULTS_CEILING = 20;

/**
 * Normalizes and validates a result URL returned by a search engine.
 * @param value Raw `url` field from the provider response.
 * @returns The normalized absolute URL, or `null` when it is missing or not an `http:`/`https:` URL.
 * Processing: parses the URL, rejects non-web schemes (e.g. `file:`, `javascript:`), and strips the fragment.
 */
function normalizeUrl(value: unknown): string | null {
  if (typeof value !== 'string' || !value.trim()) return null;
  try {
    const parsed = new URL(value.trim());
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return null;
    parsed.hash = '';
    return parsed.toString();
  } catch {
    return null;
  }
}

/**
 * Derives the source domain (hostname) of a normalized result URL.
 * @param url Normalized absolute URL.
 * @returns The hostname, or an empty string when it cannot be determined.
 * Processing: parses the URL defensively; invalid URLs yield an empty domain rather than throwing.
 */
function domainOf(url: string): string {
  try {
    return new URL(url).hostname;
  } catch {
    return '';
  }
}

/**
 * SearXNG web search provider backed by the `/search` JSON API.
 * This adapter owns the SearXNG-specific request parameters, response parsing, and
 * error mapping; the agent layer never sees SearXNG wire details. The instance requires
 * the server to have `format: json` enabled in its SearXNG configuration.
 */
export class SearxngProvider implements WebSearchProvider {
  /** Stable provider identifier. */
  readonly name = 'searxng';

  /**
   * Creates a SearXNG provider.
   * @param baseUrl Base URL of the SearXNG instance, e.g. `http://127.0.0.1:8080`.
   * @param timeoutMs Per-request timeout in milliseconds; enforced with an abort controller.
   * @param defaultMaxResults Default number of results when the request omits `maxResults`.
   * @param apiKey Optional API key read from the environment; sent as a bearer token and never logged.
   */
  constructor(
    private readonly baseUrl: string,
    private readonly timeoutMs: number,
    private readonly defaultMaxResults: number,
    private readonly apiKey?: string
  ) {}

  /**
   * Performs one web search against the SearXNG `/search` endpoint.
   * @param request Common search request.
   * @returns The normalized search response with validated, capped results.
   * @throws With a sanitized error describing HTTP failures, timeouts, or malformed responses; never contains credentials.
   * Processing: builds the query string, fetches JSON with an abort timer, validates each result URL,
   * truncates snippets, and enforces the maximum result count.
   */
  async search(request: SearchRequest): Promise<SearchResponse> {
    const requested = Number.isFinite(request.maxResults) ? (request.maxResults as number) : this.defaultMaxResults;
    const maxResults = Math.max(1, Math.min(MAX_RESULTS_CEILING, Math.trunc(requested) || 1));
    const params = new URLSearchParams({ q: request.query, format: 'json' });
    if (request.categories?.length) params.set('categories', request.categories.join(','));
    if (request.timeRange) params.set('time_range', request.timeRange);
    const endpoint = `${this.baseUrl.replace(/\/$/, '')}/search?${params.toString()}`;

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.timeoutMs);
    try {
      const headers: Record<string, string> = { accept: 'application/json' };
      if (this.apiKey) headers.authorization = `Bearer ${this.apiKey}`;
      const response = await fetch(endpoint, { headers, signal: controller.signal });
      if (!response.ok) throw new Error(`Searxng HTTP ${response.status}: ${(await response.text()).slice(0, 500)}`);
      const data = await response.json() as { results?: unknown };
      if (!data || typeof data !== 'object' || !Array.isArray(data.results)) {
        throw new Error('Searxng returned a malformed response: expected a JSON object with a "results" array. Check that the instance has format=json enabled.');
      }
      const results: SearchResult[] = [];
      for (const entry of data.results as unknown[]) {
        if (results.length >= maxResults) break;
        const normalized = this.normalizeResult(entry);
        if (normalized) results.push(normalized);
      }
      return { provider: this.name, query: request.query, results };
    } catch (error) {
      throw this.describeError(error);
    } finally {
      clearTimeout(timer);
    }
  }

  /**
   * Converts one raw SearXNG result entry into the common structured format.
   * @param entry Raw entry from the provider's `results` array.
   * @returns The normalized result, or `null` when its URL is missing or not an `http:`/`https:` URL.
   * Processing: validates the URL, truncates the snippet, and retains the publication date when present.
   */
  private normalizeResult(entry: unknown): SearchResult | null {
    if (!entry || typeof entry !== 'object') return null;
    const raw = entry as Record<string, unknown>;
    const url = normalizeUrl(raw.url);
    if (!url) return null;
    const result: SearchResult = {
      title: typeof raw.title === 'string' ? raw.title.trim() : '',
      url,
      snippet: typeof raw.content === 'string' ? raw.content.trim().slice(0, SNIPPET_LIMIT) : '',
      domain: domainOf(url)
    };
    if (typeof raw.publishedDate === 'string' && raw.publishedDate.trim()) result.publishedDate = raw.publishedDate.trim();
    return result;
  }

  /**
   * Maps transport/HTTP failures to a concise, credential-free error message.
   * @param error Unknown value thrown by fetch or response parsing.
   * @returns An Error suitable for the agent's `TOOL_ERROR` path.
   * Processing: detects aborts (timeout) and otherwise preserves the underlying message; never echoes request headers.
   */
  private describeError(error: unknown): Error {
    if (error instanceof Error && error.name === 'AbortError') {
      return new Error(`Searxng search timed out after ${this.timeoutMs}ms.`);
    }
    const detail = error instanceof Error ? error.message : String(error);
    return new Error(`Searxng search failed: ${detail}`);
  }
}
