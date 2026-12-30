import type { ContextConfig } from '../types.js';
import { DEFAULT_EMBEDDING_BASE_URL, DEFAULT_EMBEDDING_MODEL, DEFAULT_EMBEDDING_PROVIDER } from '../context-config.js';
import { OllamaEmbeddingProvider } from './ollama-embeddings.js';
import type { OllamaEmbeddingOptions } from './ollama-embeddings.js';
import type { EmbeddingProvider } from './interfaces.js';

/** Provider names supported by the embedding factory registry. */
const supportedEmbeddingProviders = ['ollama'] as const;

/**
 * Creates and validates the configured embedding provider at application startup.
 * Only the selected provider is initialized; settings for unselected providers are never used.
 * @param config Resolved embedding configuration from `.lclSDE/config.json`, or `undefined` when the
 *   block is absent; absent settings fall back to the same defaults the zod schema applies
 *   (`ollama` / `nomic-embed-text` / `http://127.0.0.1:11434`), so a missing configuration file still works.
 * @returns An initialized provider implementing the common `EmbeddingProvider` interface.
 * @throws If the provider is unsupported; the error lists every supported provider by name.
 * Processing: selects the provider by name, resolves defaults for omitted settings, and constructs only
 * that adapter — mirroring `createProvider` (`src/llm/index.ts`) and `createSearchProvider` (`src/search/index.ts`).
 */
export function createEmbeddingProvider(config: ContextConfig['embeddings'] | undefined): EmbeddingProvider {
  const provider = config?.provider ?? DEFAULT_EMBEDDING_PROVIDER;
  switch (provider) {
    case 'ollama': {
      const options: OllamaEmbeddingOptions = {};
      if (config?.timeoutMs !== undefined) options.timeoutMs = config.timeoutMs;
      if (config?.dimensions !== undefined) options.expectedDimensions = config.dimensions;
      return new OllamaEmbeddingProvider(
        config?.baseUrl ?? DEFAULT_EMBEDDING_BASE_URL,
        config?.model ?? DEFAULT_EMBEDDING_MODEL,
        options
      );
    }
    default: {
      throw new Error(`Unsupported embedding provider: ${String(provider)}. Supported providers: ${supportedEmbeddingProviders.join(', ')}.`);
    }
  }
}

export { OllamaEmbeddingProvider } from './ollama-embeddings.js';
export type { OllamaEmbeddingOptions } from './ollama-embeddings.js';