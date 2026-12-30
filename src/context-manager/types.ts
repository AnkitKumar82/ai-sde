/**
 * Shared, provider- and store-independent data types for the Context Manager subsystem.
 *
 * Every Context Manager component (`EmbeddingProvider`, `VectorStore`, `RepositoryIndexer`,
 * `ContextRetriever`, `ContextBuilder`) communicates exclusively through these shapes, so no
 * vendor type (vector database client, embedding SDK) leaks into the orchestration layer or
 * into workflow stages. Adding a new backend only requires a new adapter that converts to and
 * from these common types, mirroring the `src/llm` and `src/search` abstractions.
 */

/**
 * One repository file selected for indexing.
 * Produced by a `RepositoryIndexer` implementation and consumed by chunking/embedding logic.
 */
export type Document = {
  /** Stable identifier for the document within the index; implementations must keep it consistent across re-indexing. */
  id: string;
  /** Repository-relative path of the source file, using forward slashes as the canonical separator. */
  path: string;
  /** Full text content of the file as read by the indexer. */
  content: string;
  /** Optional indexer-supplied metadata (e.g. language, size, last-modified); never interpreted by the manager itself. */
  metadata?: Record<string, unknown>;
};

/**
 * One indexed unit of a document: the atomic piece stored in the vector store and returned by retrieval.
 * Chunking strategy (size, overlap, line boundaries) is entirely the `RepositoryIndexer`'s decision.
 */
export type Chunk = {
  /** Stable identifier for the chunk within the index; implementations must keep it consistent across re-indexing. */
  id: string;
  /** Identifier of the `Document` this chunk was derived from. */
  documentId: string;
  /** The chunk text that was embedded and stored. */
  text: string;
  /** Zero-based position of this chunk within its document; orders chunks of the same document. */
  order: number;
  /** Optional first line of the source range this chunk covers (1-based, inclusive). */
  startLine?: number;
  /** Optional last line of the source range this chunk covers (1-based, inclusive). */
  endLine?: number;
  /** Optional repository-relative path of the source file (forward slashes); set by chunkers that preserve source traceability. */
  filePath?: string;
  /** Optional language identifier derived from the file extension (e.g. `typescript`); set by chunkers that classify source files. */
  language?: string;
  /** Optional broad document classification (e.g. `source`, `markdown`, `data`, `text`); set by chunkers that classify documents. */
  type?: string;
};

/**
 * One embedding vector produced by an `EmbeddingProvider` for a single input text.
 * Provider-specific extras (model name, normalization details) are carried in `model`
 * so no vendor type leaks past the provider boundary.
 */
export type Embedding = {
  /** The embedding vector values, in the provider's fixed component order. */
  vector: number[];
  /** Number of components in `vector`; providers must keep it consistent with `vector.length`. */
  dimensions: number;
  /** Optional identifier of the model that produced the vector (e.g. `text-embedding-3-small`). */
  model?: string;
};

/**
 * One retrieval request passed to a `ContextRetriever`.
 * Filters are expressed in provider-neutral terms; retriever implementations translate them
 * to whatever the underlying store supports and must report unsupported filters explicitly.
 */
export type SearchQuery = {
  /** The natural-language query text to embed and search for. */
  query: string;
  /** Maximum number of results to return; the retriever applies its own default when omitted. */
  topK?: number;
  /** Optional retrieval filters; only the fields present are applied. */
  filter?: {
    /** When set, only chunks whose document path starts with this prefix are eligible. */
    pathPrefix?: string;
  };
};

/**
 * One ranked retrieval hit: a stored chunk plus its similarity score.
 * Note: this is module-scoped and distinct from the web-search `SearchResult` in
 * `src/search/provider.ts`; imports are always explicit, so there is no ambiguity.
 */
export type SearchResult = {
  /** The stored chunk that matched the query. */
  chunk: Chunk;
  /** Similarity/relevance score reported by the store; higher means more relevant. */
  score: number;
};

/**
 * Snapshot of the indexing lifecycle, returned by `ContextManager.indexRepository()`
 * and `ContextManager.getStatus()`.
 */
export type IndexStatus = {
  /** Lifecycle state: `idle` before first use, `indexing` during a run, `ready` after success, `error` after a failure. */
  state: 'idle' | 'indexing' | 'ready' | 'error';
  /** Number of distinct documents covered by the most recent indexing run (0 before the first run). */
  documentCount: number;
  /** Number of chunks produced by the most recent indexing run (0 before the first run). */
  chunkCount: number;
  /** ISO-8601 timestamp of the most recent successful indexing run; absent until the first success. */
  lastIndexedAt?: string;
  /** Sanitized error message from the most recent failed run; absent while the last run succeeded or none has run. */
  error?: string;
};

/**
 * Persistent metadata for one indexed file, stored in `.lclSDE/index/state.json`.
 * The record is keyed by the file's repository-relative path (the key of the
 * `IndexState.files` map) and carries the content hash used to detect modifications,
 * so unchanged files are never re-embedded and modification timestamps are never
 * relied upon exclusively.
 */
export type FileIndexRecord = {
  /** Repository-relative path using forward slashes as the canonical separator. */
  path: string;
  /** Content hash of the file at index time, in `sha256:<hex>` form. */
  hash: string;
  /** ISO-8601 timestamp of the run that last indexed this file's current content. */
  lastIndexedAt: string;
  /** Identifiers of the chunks currently stored for this file; replaced when the file changes. */
  chunkIds: string[];
  /** File size in bytes at index time; optional, used only as a cheap fast-path hint. */
  sizeBytes?: number;
};

/**
 * Persistent incremental-indexing state, loaded from and saved to
 * `.lclSDE/index/state.json`. Survives application restarts; a corrupt or
 * schema-invalid file is detected on load, backed up, and replaced by an empty
 * state so indexing recovers safely (content hashing means uncommitted work is
 * simply reprocessed on the next run).
 */
export type IndexState = {
  /** State schema version; currently `1`. */
  version: number;
  /** Indexed files keyed by repository-relative path (forward slashes). */
  files: Record<string, FileIndexRecord>;
};

/**
 * File-level diff between the persisted index state and a fresh scan, produced by
 * `diffScan` (`src/context-manager/index-state.ts`). All path lists use forward-slash
 * repository-relative paths.
 */
export type IndexDiff = {
  /** Paths present in the scan but not in the state: new files to index. */
  added: string[];
  /** Paths present in both but whose content hash differs: files to re-index. */
  modified: string[];
  /** Paths present in the state but not in the scan: files whose stored chunks must be removed. */
  deleted: string[];
  /** Best-effort rename/move matches (identical content hash) between deleted and added paths. */
  renamed: Array<{ from: string; to: string }>;
  /** Paths present in both with an identical content hash: files skipped entirely. */
  unchanged: string[];
};

/**
 * Result of one incremental indexing run, produced by an `IncrementalRepositoryIndexer`
 * (`src/context-manager/interfaces.ts`). `chunks` contains only the chunks of added and
 * modified files — unchanged files are never re-embedded — and `nextState` is the state
 * the caller should persist *after* the chunks have been durably stored, so an
 * interrupted run recovers by recomputing the same diff on the next run.
 */
export type IncrementalIndexResult = {
  /** Chunks of added and modified files only, in document order; empty when nothing changed. */
  chunks: Chunk[];
  /** Repository-relative paths of new files (not matched as renames). */
  added: string[];
  /** Repository-relative paths whose content changed since the last indexed run. */
  modified: string[];
  /** Repository-relative paths no longer present in the repository (not matched as renames). */
  deleted: string[];
  /** Best-effort rename/move matches between deleted and added paths. */
  renamed: Array<{ from: string; to: string }>;
  /** Repository-relative paths skipped because their content hash is unchanged. */
  unchanged: string[];
  /**
   * Document identifiers whose stored chunks must be removed from the vector store before
   * the new chunks are upserted: one per deleted file, plus the pre-rename identifier of
   * each renamed file (a safe no-op when the indexer's identifiers are content-based).
   * The indexer owns the documentId convention, so it reports the identifiers explicitly
   * rather than leaking it to callers.
   */
  deletedDocumentIds: string[];
  /**
   * Document identifiers whose stored chunks must be replaced (one per modified file);
   * removing them before upsert guarantees no orphan chunks remain when a file shrinks.
   */
  modifiedDocumentIds: string[];
  /** The state to persist after the result's chunks have been stored successfully. */
  nextState: IndexState;
};