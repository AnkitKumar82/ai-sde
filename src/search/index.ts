import type { WebSearchConfig } from '../types.js';
import { SearxngProvider } from './searxng.js';
import type { WebSearchProvider } from './provider.js';

/** Provider names supported by the factory registry. */
const supportedProviders = ['searxng'] as const;

/**
 * Creates and validates the configured web search provider at application startup.
 * Only the selected provider is initialized; credentials for unselected providers
 * are never read or required.
 * @param cfg Resolved web search configuration from `sde.config.yaml` and the environment, or `undefined` when web search is disabled.
 * @returns An initialized provider implementing the common `WebSearchProvider` interface, or `undefined` when disabled.
 * @throws If the provider is unsupported or its configuration is invalid.
 * Processing: selects the provider by name, reads any API key from the named environment variable, and constructs only that adapter.
 */
export function createSearchProvider(cfg: WebSearchConfig | undefined): WebSearchProvider | undefined {
  if (!cfg) return undefined;
  switch (cfg.provider) {
    case 'searxng': {
      const searxng = cfg.providers.searxng;
      const apiKey = searxng.apiKeyEnv ? process.env[searxng.apiKeyEnv] : undefined;
      return new SearxngProvider(searxng.baseUrl, searxng.timeoutMs, searxng.defaultMaxResults, apiKey);
    }
    default: {
      throw new Error(`Unsupported web search provider: ${String((cfg as { provider?: unknown }).provider)}. Supported providers: ${supportedProviders.join(', ')}.`);
    }
  }
}

export { SearxngProvider } from './searxng.js';
export type { SearchRequest, SearchResponse, SearchResult, WebSearchProvider } from './provider.js';
