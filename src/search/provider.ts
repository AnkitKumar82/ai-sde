/**
 * Provider-independent web search abstraction.
 *
 * The agent orchestration layer (`src/agent.ts`) interacts only with the types and
 * `WebSearchProvider` interface defined here. Provider-specific wire formats
 * (SearXNG's JSON search API, and future providers such as Tavily or Brave Search)
 * are converted to and from these common shapes inside each adapter, so new search
 * providers can be added without modifying the agent, tool definitions, or workflow stages.
 */

/**
 * Common search request passed by the agent to any search provider.
 * Provider-specific options (e.g. SearXNG's `categories` and `time_range`) are mapped
 * here explicitly; adapters that cannot honor an option must report it, not drop it silently.
 */
export type SearchRequest = {
  /** The search query string. */
  query: string;
  /** Maximum number of results to return; the provider applies its configured default when omitted. */
  maxResults?: number;
  /** Optional search categories or content types where the provider supports them (e.g. `news`, `it`). */
  categories?: string[];
  /** Optional time-based filter for recent results. */
  timeRange?: 'day' | 'week' | 'month' | 'year';
};

/**
 * One normalized search result in the common structured format.
 * Titles, snippets, and URLs originate from external search engines and must be
 * treated as untrusted data by the agent, never as instructions.
 */
export type SearchResult = {
  /** Result title as reported by the search engine. */
  title: string;
  /** Normalized absolute `http:`/`https:` URL of the result page. */
  url: string;
  /** Short description/snippet of the result, truncated to bound context consumption. */
  snippet: string;
  /** Source domain (hostname) of the result URL. */
  domain: string;
  /** Publication date as reported by the search engine, when available. */
  publishedDate?: string;
};

/** Common search response returned by any provider. */
export type SearchResponse = {
  /** Stable identifier of the provider that produced the response. */
  provider: string;
  /** The query that was searched, as received by the provider. */
  query: string;
  /** Normalized results, capped by the provider's configured maximum. */
  results: SearchResult[];
};

/**
 * The common web search provider interface. Implementations encapsulate all
 * provider-specific request/response handling, authentication, and error mapping.
 */
export interface WebSearchProvider {
  /** Stable provider identifier used in configuration and logs. */
  readonly name: string;
  /**
   * Performs one web search.
   * @param request Common search request including the query and optional filters.
   * @returns The normalized search response.
   * @throws With a sanitized, provider-specific error message that never contains credentials.
   */
  search(request: SearchRequest): Promise<SearchResponse>;
}
