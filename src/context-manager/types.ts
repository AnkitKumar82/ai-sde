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