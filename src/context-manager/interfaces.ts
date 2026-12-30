/**
 * Provider-, store-, and backend-independent interfaces for the Context Manager subsystem.
 *
 * The orchestration layer interacts only with these interfaces and the shared types in
 * `./types.ts`. Concrete components (a particular vector database, embedding model,
 * chunking strategy, or retrieval pipeline) are injected as dependencies, so any component
 * can be replaced — including with mocks in tests — without changing the others.
 * This mirrors the `LlmProvider` (`src/llm/provider.ts`) and `WebSearchProvider`
 * (`src/search/provider.ts`) abstractions already used by the agent.
 */
import type { Chunk, Embedding, IndexState, IncrementalIndexResult, IndexStatus, SearchQuery, SearchResult } from './types.js';

/**
 * Converts texts into embedding vectors. Implementations encapsulate all provider-specific
 * request/response handling (local models, hosted APIs) and error mapping; the embedding
 * provider is independent of indexing and retrieval logic, which communicate only through
 * the common `Embedding` shape.
 */
export interface EmbeddingProvider {
  /** Stable provider identifier used in configuration and logs. */
  readonly name: string;
  /**
   * Embeds a batch of texts in one call so providers can batch efficiently.
   * @param texts Texts to embed; order is preserved.
   * @returns One `Embedding` per input text, in the same order as `texts`.
   * @throws With a sanitized, provider-specific error message that never contains credentials.
   */
  embed(texts: string[]): Promise<Embedding[]>;
}

/**
 * Stores chunk embeddings and answers nearest-neighbor queries. Implementations encapsulate
 * the concrete vector database (or in-memory structure); no vendor client type leaks past
 * this boundary, keeping storage independent of retrieval and indexing logic.
 */
export interface VectorStore {
  /**
   * Inserts or replaces the given chunks and their embeddings.
   * @param entries Chunk/embedding pairs to store; chunks are identified by `chunk.id`.
   * @returns Resolves when all entries are durable in the store.
   * @throws If the backing store rejects the write (e.g. connection failure, dimension mismatch).
   */
  upsert(entries: Array<{ chunk: Chunk; embedding: Embedding }>): Promise<void>;
  /**
   * Returns the `topK` most similar stored chunks to the query embedding.
   * @param embedding Query embedding produced by an `EmbeddingProvider`.
   * @param topK Maximum number of results to return; must be positive.
   * @returns Ranked results ordered by descending score; may be empty when nothing matches.
   * @throws If the backing store cannot execute the query.
   */
  query(embedding: Embedding, topK: number): Promise<SearchResult[]>;
  /**
   * Removes every stored chunk belonging to one document.
   * @param documentId Identifier of the `Document` whose chunks should be deleted.
   * @returns Resolves when the deletion is durable; deleting an unknown document is a no-op.
   * @throws If the backing store rejects the deletion.
   */
  delete(documentId: string): Promise<void>;
  /**
   * Reports how many chunks are currently stored.
   * @returns The total number of stored chunks.
   * @throws If the backing store cannot report its size.
   */
  count(): Promise<number>;
}

/**
 * Turns repository files into chunks. Implementations own file discovery, ignore rules, and
 * the chunking strategy; they are independent of storage and embedding, returning only the
 * common `Chunk` shape.
 */
export interface RepositoryIndexer {
  /**
   * Scans the repository and produces the chunks to be indexed.
   * @param repoPath Path to the repository root to scan.
   * @param options Optional indexer settings; `ignoredPaths` lists repository-relative
   *   patterns (globs or path prefixes) that must be excluded from scanning.
   * @returns The chunks in document order; empty when the repository has no indexable files.
   * @throws If the repository path is unreadable or the scan fails.
   */
  index(repoPath: string, options?: { ignoredPaths?: string[] }): Promise<Chunk[]>;
}

/**
 * Owns the embed → query pipeline for retrieval. Implementations combine an embedding
 * provider and a vector store (or any other retrieval mechanism) behind the common
 * `SearchQuery`/`SearchResult` shapes, keeping retrieval logic independent of any
 * concrete store or provider.
 */
export interface ContextRetriever {
  /**
   * Retrieves the most relevant stored chunks for the query.
   * @param request Retrieval request including the query text, optional result cap, and optional filters.
   * @returns Ranked results ordered by descending score; may be empty when nothing matches.
   * @throws If embedding or retrieval fails; the error message must not contain credentials.
   */
  retrieve(request: SearchQuery): Promise<SearchResult[]>;
}

/**
 * Assembles prompt-ready context text from retrieval results. Implementations own the
 * formatting, ordering, and truncation strategy; they are independent of how results
 * were retrieved.
 */
export interface ContextBuilder {
  /**
   * Builds a single context string from ranked retrieval results.
   * @param results Ranked retrieval results, most relevant first.
   * @param budgetChars Approximate maximum number of characters the assembled context may contain;
   *   implementations must truncate or drop lower-ranked results to honor it.
   * @returns The assembled context text; empty string when `results` is empty.
   */
  build(results: SearchResult[], budgetChars: number): string;
}

/**
 * The top-level Context Manager facade. Consumers (e.g. the agent orchestration layer)
 * interact only with this interface; all five collaborators are injected via the
 * constructor, so the manager has no direct dependency on any vector database,
 * embedding provider, or indexing implementation.
 */
export interface ContextManager {
  /**
   * Marks the manager as initialized and ready for use. Idempotent; safe to call repeatedly.
   * @returns Resolves when the manager is ready.
   * @throws If a collaborator reports a fatal initialization failure.
   */
  initialize(): Promise<void>;
  /**
   * Indexes the repository: scans files into chunks, embeds them, and stores them.
   * Failures are reported through the returned status (`state: 'error'`) rather than thrown,
   * so callers can always inspect the lifecycle state.
   * @param repoPath Path to the repository root to index.
   * @param options Optional indexing settings; `ignoredPaths` lists repository-relative patterns to exclude.
   * @returns The resulting `IndexStatus`: `state: 'ready'` with counts on success, or `state: 'error'` with a sanitized message on failure.
   */
  indexRepository(repoPath: string, options?: { ignoredPaths?: string[] }): Promise<IndexStatus>;
  /**
   * Retrieves the most relevant stored chunks for the query.
   * @param query Retrieval request including the query text, optional result cap, and optional filters.
   * @returns Ranked results ordered by descending score; may be empty.
   * @throws If the underlying retriever fails; the error message must not contain credentials.
   */
  search(query: SearchQuery): Promise<SearchResult[]>;
  /**
   * Reports the current indexing lifecycle snapshot.
   * @returns A copy of the current `IndexStatus`; never a mutable internal reference.
   */
  getStatus(): Promise<IndexStatus>;
  /**
   * Assembles prompt-ready context text from retrieval results.
   * @param results Ranked retrieval results, most relevant first.
   * @param budgetChars Approximate maximum number of characters the assembled context may contain.
   * @returns The assembled context text; empty string when `results` is empty.
   */
  buildContext(results: SearchResult[], budgetChars: number): string;
}

/**
 * Persistence boundary for incremental indexing state. Implementations own where and how
 * the `IndexState` is stored (a JSON file under `.lclSDE/index/` by default); the manager
 * and indexer communicate only through this interface, so the state backend is replaceable
 * (including with an in-memory fake in tests) without changing either component.
 */
export interface IndexStateStore {
  /**
   * Loads the persisted state, or an empty state when none exists yet.
   * Implementations must recover safely from a corrupt or schema-invalid persisted file
   * (e.g. back it up and start from empty state) rather than failing the indexing run.
   * @returns The persisted state, or a fresh empty state when nothing valid is stored.
   * @throws Only on unrecoverable storage failures (e.g. the directory is unwritable).
   */
  load(): Promise<IndexState>;
  /**
   * Persists the state durably. Implementations should write atomically so an interrupted
   * write can never leave a partially-written state file behind.
   * @param state The state to persist.
   * @returns Resolves when the state is durable.
   * @throws If the backing storage rejects the write.
   */
  save(state: IndexState): Promise<void>;
}

/**
 * Optional capability interface for indexers that support incremental indexing. An indexer
 * implementing this interface can diff a fresh scan against the persisted index state and
 * return only the chunks of added and modified files, so unchanged files are never
 * re-embedded. `DefaultContextManager` detects the capability at runtime and falls back to
 * the full-scan flow for plain `RepositoryIndexer` implementations, keeping the interface
 * backward compatible.
 */
export interface IncrementalRepositoryIndexer extends RepositoryIndexer {
  /**
   * Scans the repository and returns only the chunks that changed since the last indexed run.
   * @param repoPath Path to the repository root to scan.
   * @param options Optional indexer settings; `ignoredPaths` lists repository-relative
   *   patterns (globs or path prefixes) that must be excluded from scanning.
   * @returns The changed chunks plus the file-level diff and the state to persist after
   *   the chunks have been stored; empty chunk list when nothing changed.
   * @throws If the repository path is unreadable or the scan fails.
   */
  indexIncremental(repoPath: string, options?: { ignoredPaths?: string[] }): Promise<IncrementalIndexResult>;
}
/**
 * Provider-neutral metadata filter for vector store queries. Filters are expressed in
 * common terms; store implementations translate them to whatever the backing database
 * supports (e.g. SQL-like predicates in LanceDB) and must report unsupported filters
 * explicitly rather than silently ignoring them.
 */
export type VectorStoreFilter = {
  /** When set, only chunks whose `filePath` starts with this prefix are eligible. */
  pathPrefix?: string;
  /** When set, only chunks of this document are eligible. */
  documentId?: string;
  /** When set, only chunks with this document type (e.g. `source`, `markdown`) are eligible. */
  type?: string;
};

/**
 * Optional capability interface for vector stores that support deletion by chunk ID and by
 * source file path, in addition to the document-wide `delete(documentId)` required by
 * `VectorStore`. Stores implementing this interface let callers remove exactly the chunks
 * that belong to one chunk identifier or one source file. Consumers detect the capability
 * at runtime (`typeof store.deleteByChunkId === 'function'`) and fall back to the base
 * interface otherwise, keeping `VectorStore` backward compatible — the same pattern as
 * `IncrementalRepositoryIndexer`.
 */
export interface VectorStoreDeleter extends VectorStore {
  /**
   * Removes the stored chunk with the given identifier.
   * @param chunkId Identifier of the chunk to delete (the chunker's stable content-hash ID).
   * @returns Resolves when the deletion is durable; deleting an unknown chunk is a no-op.
   * @throws If the backing store rejects the deletion.
   */
  deleteByChunkId(chunkId: string): Promise<void>;
  /**
   * Removes every stored chunk whose source file path matches.
   * @param filePath Repository-relative path of the source file (forward slashes), as stored
   *   in the chunk's `filePath` field.
   * @returns Resolves when the deletion is durable; deleting an unknown path is a no-op.
   * @throws If the backing store rejects the deletion.
   */
  deleteByFilePath(filePath: string): Promise<void>;
}

/**
 * Optional capability interface for vector stores that support metadata-filtered similarity
 * search. Stores implementing this interface restrict nearest-neighbor search to chunks
 * matching the provider-neutral `VectorStoreFilter`; consumers detect the capability at
 * runtime and fall back to unfiltered `query` otherwise, keeping `VectorStore` backward
 * compatible — the same pattern as `IncrementalRepositoryIndexer`.
 */
export interface FilterableVectorStore extends VectorStore {
  /**
   * Returns the `topK` most similar stored chunks to the query embedding, restricted to
   * chunks matching the filter. Only the filter fields present are applied.
   * @param embedding Query embedding produced by an `EmbeddingProvider`.
   * @param topK Maximum number of results to return; must be positive.
   * @param filter Metadata filter; an empty filter behaves like `query`.
   * @returns Ranked results ordered by descending score; may be empty when nothing matches.
   * @throws If the backing store cannot execute the filtered query.
   */
  queryFiltered(embedding: Embedding, topK: number, filter: VectorStoreFilter): Promise<SearchResult[]>;
}