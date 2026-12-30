/**
 * Context Manager factory and public surface.
 *
 * `createContextManager` validates that every required collaborator is present before
 * constructing the manager, failing fast with a setup-oriented error that lists exactly
 * what is missing — matching the eager-validation style of `createProvider`
 * (`src/llm/index.ts`) and `createSearchProvider` (`src/search/index.ts`).
 * All types and interfaces are re-exported here so consumers import from one module.
 */
import { DefaultContextManager } from './manager.js';
import type { ContextManagerDependencies } from './manager.js';
import type { ContextManager } from './interfaces.js';

/** Names of the collaborators required by `createContextManager`, in validation order. */
const requiredCollaborators: Array<keyof ContextManagerDependencies> = [
  'embeddingProvider',
  'vectorStore',
  'indexer',
  'retriever',
  'builder'
];

/**
 * Creates and validates a `ContextManager` from injected collaborators.
 * @param deps The five collaborators implementing the Context Manager interfaces.
 * @returns An initialized manager communicating with its components only through the defined interfaces.
 * @throws If any required collaborator is missing; the error lists every missing component by name.
 * Processing: checks each required collaborator for presence, then constructs the
 * `DefaultContextManager` with the validated dependency set.
 */
export function createContextManager(deps: ContextManagerDependencies): ContextManager {
  const missing = requiredCollaborators.filter((name) => deps[name] === undefined || deps[name] === null);
  if (missing.length > 0) {
    throw new Error(`Cannot create ContextManager: missing required collaborator(s): ${missing.join(', ')}.`);
  }
  return new DefaultContextManager(deps);
}

export { DefaultContextManager } from './manager.js';
export type { ContextManagerDependencies } from './manager.js';
export { createEmbeddingProvider, OllamaEmbeddingProvider } from './embeddings.js';
export type { OllamaEmbeddingOptions } from './embeddings.js';
export { createVectorStore, LanceDBVectorStore, DOCUMENT_CHUNKS_TABLE, SCHEMA_META_TABLE, VECTOR_SCHEMA_VERSION } from './vector-store.js';
export type { LanceDBVectorStoreOptions } from './vector-store.js';
export { scanRepository } from './scanner.js';
export type { ScanOptions, ScannedFile } from './scanner.js';
export {
  computeFileHash,
  createEmptyIndexState,
  createFileIndexRecord,
  diffScan,
  loadIndexState,
  parseIndexState,
  resolveIndexStateDirectory,
  saveIndexState,
  FileIndexStateStore,
  INDEX_STATE_FILE_NAME,
  INDEX_STATE_VERSION
} from './index-state.js';
export type { ScannedFileWithHash } from './index-state.js';
export { IncrementalIndexer, checkCancelled } from './incremental.js';
export {
  TextChunker,
  DEFAULT_CHUNK_MAX_CHARS,
  DEFAULT_CHUNK_OVERLAP_CHARS,
  documentTypeForPath,
  languageForPath
} from './chunker.js';
export type { ChunkingOptions, DocumentType } from './chunker.js';
export type { ChunkFileFn, IncrementalIndexerOptions } from './incremental.js';
export { createGitignoreMatcher, parseGitignore } from './gitignore.js';
export type { GitignoreMatcher, GitignoreRule } from './gitignore.js';
export type {
  ContextBuilder,
  ContextManager,
  ContextRetriever,
  EmbeddingProvider,
  IndexStateStore,
  IncrementalRepositoryIndexer,
  RepositoryIndexer,
  VectorStore,
  VectorStoreDeleter,
  FilterableVectorStore,
  VectorStoreFilter
} from './interfaces.js';
export type {
  Chunk,
  Document,
  Embedding,
  FileIndexRecord,
  IndexDiff,
  IndexFileFailure,
  IndexProgressEvent,
  IndexProgressPhase,
  IndexRunOptions,
  IndexRunSummary,
  IndexState,
  IncrementalIndexResult,
  IndexStatus,
  SearchQuery,
  SearchResult
} from './types.js';
export { createContextPipeline, indexRepositoryPipeline } from './pipeline.js';
export type { ContextPipeline } from './pipeline.js';
export type { ContextConfig } from '../types.js';