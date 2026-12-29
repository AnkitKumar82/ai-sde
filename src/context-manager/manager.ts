/**
 * Default `ContextManager` implementation: pure orchestration over injected collaborators.
 *
 * `DefaultContextManager` owns no storage, embedding, chunking, or retrieval logic of its own;
 * every operation delegates to the five injected interfaces (`EmbeddingProvider`, `VectorStore`,
 * `RepositoryIndexer`, `ContextRetriever`, `ContextBuilder`). This mirrors the constructor
 * injection used by the agent (`src/agent.ts` receives `LlmProvider`/`WebSearchProvider`),
 * so the manager can be exercised end-to-end with mocks and never depends on a real vector
 * database or embedding service.
 */
import type { Chunk, IndexState, IndexStatus, SearchQuery, SearchResult } from './types.js';
import type {
  ContextBuilder,
  ContextManager,
  ContextRetriever,
  EmbeddingProvider,
  IndexStateStore,
  IncrementalRepositoryIndexer,
  RepositoryIndexer,
  VectorStore
} from './interfaces.js';

/**
 * The five collaborators required to assemble a `ContextManager`. All are interfaces, so any
 * component can be replaced (including with test mocks) without touching the others.
 */
export type ContextManagerDependencies = {
  /** Converts chunk texts into embedding vectors. */
  embeddingProvider: EmbeddingProvider;
  /** Stores chunk embeddings and answers nearest-neighbor queries. */
  vectorStore: VectorStore;
  /** Scans repository files into chunks. */
  indexer: RepositoryIndexer;
  /** Owns the embed → query retrieval pipeline. */
  retriever: ContextRetriever;
  /** Assembles prompt-ready context text from retrieval results. */
  builder: ContextBuilder;
  /**
   * Optional persistence boundary for incremental indexing state. When present and the
   * injected indexer supports incremental indexing (`indexIncremental`), the manager
   * persists the updated state only after the changed chunks are durably stored, so an
   * interrupted run recovers by recomputing the same diff on the next run.
   */
  indexStateStore?: IndexStateStore;
};

/**
 * The default `ContextManager` implementation. Tracks the indexing lifecycle
 * (`idle` → `indexing` → `ready`/`error`) and delegates all substantive work to the
 * injected collaborators.
 */
export class DefaultContextManager implements ContextManager {
  private readonly embeddingProvider: EmbeddingProvider;
  private readonly vectorStore: VectorStore;
  private readonly indexer: RepositoryIndexer;
  private readonly retriever: ContextRetriever;
  private readonly builder: ContextBuilder;
  private readonly indexStateStore: IndexStateStore | undefined;
  private status: IndexStatus = { state: 'idle', documentCount: 0, chunkCount: 0 };

  /**
   * @param deps The five injected collaborators; presence of each is validated by
   *   `createContextManager` before construction.
   */
  constructor(deps: ContextManagerDependencies) {
    this.embeddingProvider = deps.embeddingProvider;
    this.vectorStore = deps.vectorStore;
    this.indexer = deps.indexer;
    this.retriever = deps.retriever;
    this.builder = deps.builder;
    this.indexStateStore = deps.indexStateStore;
  }

  /**
   * Marks the manager as initialized and ready for use. Idempotent; safe to call repeatedly.
   * @returns Resolves when the manager is ready.
   * @throws If a collaborator reports a fatal initialization failure.
   * Processing: transitions the tracked status to `ready`, preserving any counts from a
   * previous indexing run; no collaborator work is required for initialization itself.
   */
  async initialize(): Promise<void> {
    this.status = { ...this.status, state: 'ready', error: undefined };
  }

  /**
   * Indexes the repository: scans files into chunks, embeds them, and stores them.
   * @param repoPath Path to the repository root to index.
   * @param options Optional indexing settings; `ignoredPaths` lists repository-relative patterns to exclude.
   * @returns The resulting `IndexStatus`: `state: 'ready'` with counts on success, or `state: 'error'` with a sanitized message on failure. Failures are reported through the status rather than thrown, so callers can always inspect the lifecycle state.
   * When the injected indexer supports incremental indexing (`indexIncremental`), only the chunks of
   * added and modified files are embedded; deleted and modified documents are removed from the vector
   * store first, and the updated index state is persisted only after the chunks are durable.
   * Processing: transitions to `indexing`, then runs indexer → embedding provider → vector store in order;
   * on success records distinct-document and chunk counts plus an ISO-8601 timestamp, and on failure
   * records the error message and transitions to `error`.
   */
  async indexRepository(repoPath: string, options?: { ignoredPaths?: string[] }): Promise<IndexStatus> {
    this.status = { ...this.status, state: 'indexing', error: undefined };
    try {
      let chunks: Chunk[];
      let nextState: IndexState | undefined;
      const incrementalIndexer = this.indexer as IncrementalRepositoryIndexer;
      if (typeof incrementalIndexer.indexIncremental === 'function') {
        // Incremental path: the indexer diffs the scan against the persisted state and
        // returns only the chunks of added and modified files; unchanged files are skipped.
        const result = await incrementalIndexer.indexIncremental(repoPath, options);
        // Remove stale chunks for deleted and modified files before storing new ones, so
        // modified files can have their old chunks replaced and deleted files leave no orphans.
        for (const documentId of result.deletedDocumentIds) await this.vectorStore.delete(documentId);
        for (const documentId of result.modifiedDocumentIds) await this.vectorStore.delete(documentId);
        chunks = result.chunks;
        nextState = result.nextState;
      } else {
        chunks = await this.indexer.index(repoPath, options);
      }
      const embeddings = await this.embeddingProvider.embed(chunks.map((chunk) => chunk.text));
      if (embeddings.length !== chunks.length) {
        throw new Error(`EmbeddingProvider "${this.embeddingProvider.name}" returned ${embeddings.length} embeddings for ${chunks.length} chunks.`);
      }
      await this.vectorStore.upsert(chunks.map((chunk, index) => ({ chunk, embedding: embeddings[index] })));
      // Persist the incremental index state only after the chunks are durable: if the run
      // is interrupted before this point, the next run recomputes the same diff and simply
      // reprocesses the changed files (safe recovery from interrupted indexing).
      if (nextState !== undefined && this.indexStateStore !== undefined) {
        await this.indexStateStore.save(nextState);
      }
      this.status = {
        state: 'ready',
        documentCount: new Set(chunks.map((chunk) => chunk.documentId)).size,
        chunkCount: chunks.length,
        lastIndexedAt: new Date().toISOString()
      };
    } catch (error) {
      this.status = {
        ...this.status,
        state: 'error',
        error: error instanceof Error ? error.message : String(error)
      };
    }
    return this.status;
  }

  /**
   * Retrieves the most relevant stored chunks for the query.
   * @param query Retrieval request including the query text, optional result cap, and optional filters.
   * @returns Ranked results ordered by descending score; may be empty.
   * @throws If the underlying retriever fails; the error message must not contain credentials.
   * Processing: delegates directly to the injected `ContextRetriever`, which owns the
   * embed → query pipeline; the manager applies no retrieval logic of its own.
   */
  async search(query: SearchQuery): Promise<SearchResult[]> {
    return this.retriever.retrieve(query);
  }

  /**
   * Reports the current indexing lifecycle snapshot.
   * @returns A copy of the current `IndexStatus`; never a mutable internal reference.
   */
  async getStatus(): Promise<IndexStatus> {
    return { ...this.status };
  }

  /**
   * Assembles prompt-ready context text from retrieval results.
   * @param results Ranked retrieval results, most relevant first.
   * @param budgetChars Approximate maximum number of characters the assembled context may contain.
   * @returns The assembled context text; empty string when `results` is empty.
   * Processing: delegates directly to the injected `ContextBuilder`, which owns the
   * formatting and truncation strategy.
   */
  buildContext(results: SearchResult[], budgetChars: number): string {
    return this.builder.build(results, budgetChars);
  }
}