/**
 * Vector store factory: selects the configured storage backend by name and applies the same
 * defaults as the configuration schema, mirroring `createEmbeddingProvider`
 * (`src/context-manager/embeddings.ts`) and `createProvider` (`src/llm/index.ts`).
 *
 * Only the selected backend is constructed; settings for unselected providers are never used.
 * The factory never touches the disk itself — the selected adapter opens the database lazily
 * on first use — so an unsupported provider fails fast at startup with an actionable error.
 */
import path from 'node:path';
import { resolveInside } from '../context.js';
import { DEFAULT_STORAGE_PATH, DEFAULT_VECTOR_STORE_PROVIDER } from '../context-config.js';
import type { ContextConfig } from '../types.js';
import { LanceDBVectorStore } from './lancedb-store.js';
import type { VectorStore } from './interfaces.js';

/** Provider names supported by the vector store factory registry. */
const supportedVectorStoreProviders = ['lancedb'] as const;

/**
 * Creates and validates the configured vector store at application startup.
 * @param config Resolved storage configuration from `.lclSDE/config.json`, or `undefined` when
 *   the block is absent; absent settings fall back to the same defaults the zod schema applies
 *   (`lancedb` / `.lclSDE/vectors`), so a missing configuration file still works.
 * @param repoPath Path to the target repository root; used to resolve the repository-relative
 *   storage location and to enforce that it stays inside the repository. Defaults to the current
 *   working directory.
 * @returns A vector store implementing the common `VectorStore` interface.
 * @throws If the provider is unsupported; the error lists every supported provider by name.
 * Processing: selects the backend by name, resolves the storage location against the repository
 * root, enforces repository containment (the same lexical check as `loadContextConfig`), and
 * constructs only that adapter.
 */
export function createVectorStore(config: ContextConfig['storage'] | undefined, repoPath: string = process.cwd()): VectorStore {
  const provider = config?.provider ?? DEFAULT_VECTOR_STORE_PROVIDER;
  switch (provider) {
    case 'lancedb': {
      // Enforce repository containment for the configured storage location; normalize Windows
      // separators first because the repository's canonical path separator is `/`.
      const storagePath = resolveInside(path.resolve(repoPath), (config?.path ?? DEFAULT_STORAGE_PATH).replaceAll('\\', '/'));
      return new LanceDBVectorStore({ path: storagePath });
    }
    default: {
      throw new Error(`Unsupported vector store provider: ${String(provider)}. Supported providers: ${supportedVectorStoreProviders.join(', ')}.`);
    }
  }
}

export { LanceDBVectorStore, DOCUMENT_CHUNKS_TABLE, SCHEMA_META_TABLE, VECTOR_SCHEMA_VERSION } from './lancedb-store.js';
export type { LanceDBVectorStoreOptions } from './lancedb-store.js';