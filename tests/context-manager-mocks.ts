/**
 * Mock implementations of the Context Manager interfaces (`src/context-manager/interfaces.ts`).
 *
 * These mocks follow the `FakeProvider` convention in `tests/helpers.ts`: they are scripted,
 * deterministic, and record every call so tests can assert on interactions. They exist only in
 * the test suite — no production mock module is added, per the issue's "avoid unnecessary
 * abstractions" requirement. The suite runs on Node's built-in `node:test` runner via the
 * existing `tsx` devDependency; no new dependencies are introduced.
 */
import type {
  ContextBuilder,
  ContextRetriever,
  EmbeddingProvider,
  RepositoryIndexer,
  VectorStore
} from '../src/context-manager/interfaces.js';
import type { Chunk, Embedding, SearchQuery, SearchResult } from '../src/context-manager/types.js';

/**
 * A deterministic, scriptable `EmbeddingProvider` mock.
 *
 * The vector produced for a text is decided entirely by the injected `vectorFor` strategy, so
 * tests can construct two structurally different providers (e.g. hash-based vs. length-based)
 * and prove the embedding provider is replaceable without changing retrieval logic.
 */
export class FakeEmbeddingProvider implements EmbeddingProvider {
  readonly name: string;
  /** Every batch of texts passed to `embed`, in order. */
  readonly calls: string[][] = [];
  private readonly vectorFor: (text: string) => number[];
  private failure: Error | undefined;

  constructor(name = 'fake-embedder', vectorFor: (text: string) => number[] = defaultHashVector) {
    this.name = name;
    this.vectorFor = vectorFor;
  }

  /** Makes the next (and all subsequent) `embed` calls reject with the given error. */
  failWith(error: Error): void {
    this.failure = error;
  }

  async embed(texts: string[]): Promise<Embedding[]> {
    this.calls.push([...texts]);
    if (this.failure !== undefined) throw this.failure;
    return texts.map((text) => {
      const vector = this.vectorFor(text);
      return { vector, dimensions: vector.length, model: this.name };
    });
  }
}

/**
 * A deterministic hash-based embedding strategy: each component mixes the text's character-code
 * sum with the component index, so identical texts always produce identical vectors and
 * different texts usually differ.
 */
export function defaultHashVector(text: string): number[] {
  const sum = [...text].reduce((acc, ch) => acc + ch.charCodeAt(0), 0);
  return Array.from({ length: 8 }, (_, i) => ((sum * (i + 1)) % 11) / 11);
}

/**
 * An alternative embedding strategy (text-length based) used to prove provider replaceability:
 * retrieval logic must work unchanged when the embedding provider is swapped for this one.
 */
export function lengthBasedVector(text: string): number[] {
  return [text.length, text.length % 5, text.length % 3, 1];
}

/**
 * An in-memory `VectorStore` mock: stores chunk/embedding pairs in an array and answers
 * nearest-neighbor queries with cosine similarity. No external database is involved.
 */
export class InMemoryVectorStore implements VectorStore {
  /** Every entry passed to `upsert`, in order (including replaced ones). */
  readonly upserted: Array<{ chunk: Chunk; embedding: Embedding }> = [];
  private entries: Array<{ chunk: Chunk; embedding: Embedding }> = [];
  private upsertFailure: Error | undefined;
  private queryFailure: Error | undefined;

  /** Makes subsequent `upsert` calls reject with the given error. */
  failUpsertWith(error: Error): void {
    this.upsertFailure = error;
  }

  /** Makes subsequent `query` calls reject with the given error. */
  failQueryWith(error: Error): void {
    this.queryFailure = error;
  }

  async upsert(entries: Array<{ chunk: Chunk; embedding: Embedding }>): Promise<void> {
    this.upserted.push(...entries.map((entry) => ({ chunk: entry.chunk, embedding: entry.embedding })));
    if (this.upsertFailure !== undefined) throw this.upsertFailure;
    for (const entry of entries) {
      const index = this.entries.findIndex((existing) => existing.chunk.id === entry.chunk.id);
      if (index >= 0) this.entries[index] = entry;
      else this.entries.push(entry);
    }
  }

  async query(embedding: Embedding, topK: number): Promise<SearchResult[]> {
    if (this.queryFailure !== undefined) throw this.queryFailure;
    return this.entries
      .map((entry) => ({ chunk: entry.chunk, score: cosineSimilarity(embedding.vector, entry.embedding.vector) }))
      .sort((a, b) => b.score - a.score)
      .slice(0, topK);
  }

  async delete(documentId: string): Promise<void> {
    this.entries = this.entries.filter((entry) => entry.chunk.documentId !== documentId);
  }

  async count(): Promise<number> {
    return this.entries.length;
  }
}

/** Cosine similarity between two vectors; returns 0 when either vector has zero magnitude. */
function cosineSimilarity(a: number[], b: number[]): number {
  let dot = 0;
  let magA = 0;
  let magB = 0;
  const length = Math.min(a.length, b.length);
  for (let i = 0; i < length; i++) {
    dot += a[i]! * b[i]!;
    magA += a[i]! * a[i]!;
    magB += b[i]! * b[i]!;
  }
  if (magA === 0 || magB === 0) return 0;
  return dot / (Math.sqrt(magA) * Math.sqrt(magB));
}

/**
 * A scripted `RepositoryIndexer` mock: replays canned chunks and records the scan arguments.
 */
export class FakeIndexer implements RepositoryIndexer {
  /** Every `index` call as `[repoPath, options]`, in order. */
  readonly calls: Array<[string, { ignoredPaths?: string[] } | undefined]> = [];
  private chunks: Chunk[];
  private failure: Error | undefined;

  constructor(chunks: Chunk[] = []) {
    this.chunks = chunks;
  }

  /** Replaces the chunks returned by subsequent `index` calls. */
  setChunks(chunks: Chunk[]): void {
    this.chunks = chunks;
  }

  /** Makes subsequent `index` calls reject with the given error. */
  failWith(error: Error): void {
    this.failure = error;
  }

  /** Clears any scripted failure so subsequent `index` calls succeed again. */
  clearFailure(): void {
    this.failure = undefined;
  }

  async index(repoPath: string, options?: { ignoredPaths?: string[] }): Promise<Chunk[]> {
    this.calls.push([repoPath, options]);
    if (this.failure !== undefined) throw this.failure;
    return this.chunks.map((chunk) => ({ ...chunk }));
  }
}

/**
 * A `ContextRetriever` implementation that owns the embed → query pipeline over an injected
 * `EmbeddingProvider` and `VectorStore`. It is the retrieval logic that must keep working
 * unchanged when the embedding provider is swapped.
 */
export class PipelineRetriever implements ContextRetriever {
  /** Every retrieval request received, in order. */
  readonly requests: SearchQuery[] = [];
  private readonly embedder: EmbeddingProvider;
  private readonly store: VectorStore;
  private readonly defaultTopK: number;

  constructor(embedder: EmbeddingProvider, store: VectorStore, defaultTopK = 5) {
    this.embedder = embedder;
    this.store = store;
    this.defaultTopK = defaultTopK;
  }

  async retrieve(request: SearchQuery): Promise<SearchResult[]> {
    this.requests.push({ ...request });
    const [embedding] = await this.embedder.embed([request.query]);
    if (embedding === undefined) return [];
    return this.store.query(embedding, request.topK ?? this.defaultTopK);
  }
}

/**
 * A simple `ContextBuilder` mock: joins chunk texts with blank lines and truncates the result
 * to the requested character budget.
 */
export class FakeBuilder implements ContextBuilder {
  /** Every `build` call as `[resultCount, budgetChars]`, in order. */
  readonly calls: Array<[number, number]> = [];

  build(results: SearchResult[], budgetChars: number): string {
    this.calls.push([results.length, budgetChars]);
    if (results.length === 0) return '';
    const text = results.map((result) => result.chunk.text).join('\n\n');
    return text.slice(0, Math.max(0, budgetChars));
  }
}

/** Builds a `Chunk` with sensible defaults for tests. */
export function makeChunk(overrides: Partial<Chunk> & { id: string; text: string }): Chunk {
  return { documentId: overrides.id, order: 0, ...overrides };
}