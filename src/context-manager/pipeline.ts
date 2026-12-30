/**
 * Assembled indexing pipeline: the "one operation" that indexes a repository end to end.
 *
 * `createContextPipeline` reads the project-local `.lclSDE/config.json` (via `loadContextConfig`)
 * and wires the complete pipeline required by the issue:
 *
 *   Repository -> File Discovery -> File Filtering -> Hash Comparison -> Document Chunking
 *     -> Embedding Generation -> LanceDB Storage -> Index State Update
 *
 * Every stage is an existing, independently tested component; this module only assembles them:
 *  - `scanRepository` (discovery + filtering) inside `IncrementalIndexer`,
 *  - SHA-256 content hashing and `diffScan` (hash comparison) inside `IncrementalIndexer`,
 *  - `TextChunker` (document chunking),
 *  - `createEmbeddingProvider` (embedding generation),
 *  - `createVectorStore` (LanceDB storage),
 *  - one shared `FileIndexStateStore` passed to both the indexer and the manager, so the
 *    persisted state is updated only after the chunks are durable.
 *
 * The minimal `ContextRetriever`/`ContextBuilder` below satisfy the manager's five-collaborator
 * contract with straightforward implementations (embed the query → nearest-neighbor search; join
 * chunk texts and truncate to the character budget). Retrieval quality tuning is out of scope
 * for the indexing pipeline and belongs to a separate retrieval issue.
 */
import path from 'node:path';
import { loadContextConfig } from '../context-config.js';
import { CONTEXT_DIR_NAME } from '../context.js';
import type { ContextConfig } from '../types.js';
import { createEmbeddingProvider } from './embeddings.js';
import { createVectorStore } from './vector-store.js';
import { TextChunker } from './chunker.js';
import { IncrementalIndexer } from './incremental.js';
import { FileIndexStateStore, resolveIndexStateDirectory } from './index-state.js';
import { createContextManager } from './index.js';
import type { ContextBuilder, ContextManager, ContextRetriever, EmbeddingProvider, IndexStateStore, VectorStore } from './interfaces.js';
import type { IndexRunOptions, IndexRunSummary, SearchQuery, SearchResult } from './types.js';

/** The fully assembled indexing pipeline for one repository. */
export type ContextPipeline = {
  /** Absolute path to the indexed repository root. */
  repoPath: string;
  /** The resolved `.lclSDE/config.json` configuration used to assemble the pipeline. */
  config: ContextConfig;
  /** The validated `ContextManager` facade; `indexRepository` is the one-operation entry point. */
  manager: ContextManager;
  /** The embedding provider selected by the configuration. */
  embeddingProvider: EmbeddingProvider;
  /** The vector store selected by the configuration. */
  vectorStore: VectorStore;
  /** The incremental indexer (discovery, filtering, hashing, diffing, chunking). */
  indexer: IncrementalIndexer;
  /** The shared persistence boundary for the incremental index state. */
  stateStore: IndexStateStore;
};

/**
 * Minimal `ContextRetriever`: embeds the query text and asks the vector store for the
 * nearest neighbors. When the request carries a `pathPrefix` filter and the store does not
 * support filtered queries, results are post-filtered by chunk source path. Retrieval tuning
 * (reranking, hybrid search) is out of scope for the indexing pipeline.
 */
class PipelineContextRetriever implements ContextRetriever {
  private readonly embeddingProvider: EmbeddingProvider;
  private readonly vectorStore: VectorStore;
  private readonly defaultTopK: number;

  /**
   * @param embeddingProvider Embeds the query text.
   * @param vectorStore Answers nearest-neighbor queries.
   * @param defaultTopK Result cap used when the request omits `topK`.
   */
  constructor(embeddingProvider: EmbeddingProvider, vectorStore: VectorStore, defaultTopK: number) {
    this.embeddingProvider = embeddingProvider;
    this.vectorStore = vectorStore;
    this.defaultTopK = defaultTopK;
  }

  /**
   * Retrieves the most relevant stored chunks for the query.
   * @param request Retrieval request including the query text, optional result cap, and optional filters.
   * @returns Ranked results ordered by descending score; may be empty.
   * @throws If embedding or retrieval fails; the error message must not contain credentials.
   */
  async retrieve(request: SearchQuery): Promise<SearchResult[]> {
    const [embedding] = await this.embeddingProvider.embed([request.query]);
    if (embedding === undefined) return [];
    const results = await this.vectorStore.query(embedding, request.topK ?? this.defaultTopK);
    const pathPrefix = request.filter?.pathPrefix;
    if (pathPrefix === undefined) return results;
    return results.filter((result) => result.chunk.filePath?.startsWith(pathPrefix) ?? false);
  }
}

/**
 * Minimal `ContextBuilder`: joins the retrieved chunk texts with source-traceable separators
 * and truncates the result to the requested character budget. Formatting and ranking strategy
 * are deliberately simple; retrieval tuning belongs to a separate issue.
 */
class PipelineContextBuilder implements ContextBuilder {
  /**
   * Builds a single context string from ranked retrieval results.
   * @param results Ranked retrieval results, most relevant first.
   * @param budgetChars Approximate maximum number of characters the assembled context may contain.
   * @returns The assembled context text; empty string when `results` is empty.
   */
  build(results: SearchResult[], budgetChars: number): string {
    if (results.length === 0) return '';
    const text = results
      .map((result) => `--- ${result.chunk.filePath ?? result.chunk.documentId} ---\n${result.chunk.text}`)
      .join('\n\n');
    return text.slice(0, Math.max(0, budgetChars));
  }
}

/**
 * Assembles the complete indexing pipeline for one repository from its `.lclSDE/config.json`.
 * @param repoPath Path to the repository root; resolved to an absolute path.
 * @returns The assembled pipeline: validated manager plus every underlying component.
 * @throws If the configuration is invalid, the embedding provider or vector store is
 *   unsupported, indexing is disabled (`enabled: false`), or a required collaborator is missing.
 * Processing: loads and validates the configuration, constructs the embedding provider and
 * vector store through the existing factories, builds the chunker and incremental indexer with
 * the configured scan/chunking settings, shares one `FileIndexStateStore` between the indexer
 * and the manager, and validates the five-collaborator dependency set via `createContextManager`.
 */
export async function createContextPipeline(repoPath: string): Promise<ContextPipeline> {
  const root = path.resolve(repoPath);
  const config = await loadContextConfig(root);
  if (config.enabled === false) {
    throw new Error(`Context indexing is disabled in ${path.join(root, CONTEXT_DIR_NAME, 'config.json')} (enabled: false).`);
  }
  const embeddingProvider = createEmbeddingProvider(config.embeddings);
  const vectorStore = createVectorStore(config.storage, root);
  const chunker = new TextChunker({
    maxChars: config.chunking?.maxChars,
    overlapChars: config.chunking?.overlapChars
  });
  const stateStore = new FileIndexStateStore(resolveIndexStateDirectory(root));
  const indexer = new IncrementalIndexer({
    chunkFile: chunker.chunkFile,
    scanOptions: {
      include: config.indexing?.include,
      exclude: config.indexing?.exclude,
      maxFileSizeBytes: config.indexing?.maxFileSizeBytes
    },
    stateStore
  });
  const retriever = new PipelineContextRetriever(embeddingProvider, vectorStore, config.retrieval?.topK ?? 10);
  const builder = new PipelineContextBuilder();
  const manager = createContextManager({
    embeddingProvider,
    vectorStore,
    indexer,
    retriever,
    builder,
    indexStateStore: stateStore
  });
  return { repoPath: root, config, manager, embeddingProvider, vectorStore, indexer, stateStore };
}

/**
 * Indexes a repository with one operation: assembles the pipeline from the repository's
 * `.lclSDE/config.json`, runs the incremental indexing flow, and returns the run summary.
 * @param repoPath Path to the repository root; resolved to an absolute path.
 * @param options Optional run settings: `ignoredPaths`, `onProgress` (progress events), and
 *   `signal` (cancellation at safe boundaries).
 * @returns The `IndexRunSummary` of the completed run: added/modified/deleted/renamed/unchanged
 *   counts, per-file failures, chunk and document counts, and the wall-clock duration.
 * @throws If the configuration is invalid, indexing is disabled, or the run fails as a whole
 *   (e.g. the embedding provider or vector store is unreachable); per-file failures are reported
 *   in the summary rather than thrown.
 * Processing: delegates to `createContextPipeline` and then to `ContextManager.indexRepository`;
 * a failed run is surfaced by throwing the manager's sanitized error message so CLI callers can
 * report it, while the persisted index state remains consistent (state is saved only after the
 * chunks are durable, so the next run recomputes the same diff).
 */
export async function indexRepositoryPipeline(repoPath: string, options?: IndexRunOptions): Promise<IndexRunSummary> {
  const pipeline = await createContextPipeline(repoPath);
  const status = await pipeline.manager.indexRepository(pipeline.repoPath, options);
  if (status.state === 'error') throw new Error(status.error ?? 'Indexing failed.');
  if (status.summary === undefined) throw new Error('Indexing completed without a run summary.');
  return status.summary;
}