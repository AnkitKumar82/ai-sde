/**
 * Tests for the Context Manager architecture (`src/context-manager/`).
 *
 * Issue #4 validation requirements covered here:
 * - Unit tests using mock implementations (tests/context-manager-mocks.ts).
 * - The Context Manager operates end-to-end without a real vector database.
 * - The embedding provider can be replaced without changing retrieval logic.
 * - Dependency injection: components communicate only through the defined interfaces.
 * - Lifecycle status transitions (idle → ready via initialize; indexing → ready/error via indexRepository).
 * - Factory validation of missing collaborators with a clear, setup-oriented error.
 *
 * The suite runs on Node's built-in `node:test` runner via the existing `tsx` devDependency,
 * matching the conventions of the other test files; no new dependencies are introduced.
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { createContextManager } from '../src/context-manager/index.js';
import { DefaultContextManager } from '../src/context-manager/manager.js';
import type { ContextManagerDependencies } from '../src/context-manager/manager.js';
import type { Chunk, Embedding, IndexStatus, SearchResult } from '../src/context-manager/types.js';
import {
  FakeEmbeddingProvider,
  FakeIndexer,
  FakeBuilder,
  InMemoryVectorStore,
  PipelineRetriever,
  defaultHashVector,
  lengthBasedVector,
  makeChunk
} from './context-manager-mocks.js';

/** A small scripted corpus used across the end-to-end tests. */
function sampleChunks(): Chunk[] {
  return [
    makeChunk({ id: 'doc-a#0', documentId: 'doc-a', text: 'typescript generics enable polymorphic functions', order: 0, startLine: 1, endLine: 10 }),
    makeChunk({ id: 'doc-a#1', documentId: 'doc-a', text: 'the vector store indexes chunk embeddings', order: 1, startLine: 11, endLine: 20 }),
    makeChunk({ id: 'doc-b#0', documentId: 'doc-b', text: 'the embedding provider converts text into vectors', order: 0 })
  ];
}

/** Assembles a complete, mock-backed dependency set for the manager. */
function makeDeps(overrides: Partial<{
  embeddingProvider: FakeEmbeddingProvider;
  vectorStore: InMemoryVectorStore;
  indexer: FakeIndexer;
  retriever: PipelineRetriever;
  builder: FakeBuilder;
}> = {}) {
  const embeddingProvider = overrides.embeddingProvider ?? new FakeEmbeddingProvider();
  const vectorStore = overrides.vectorStore ?? new InMemoryVectorStore();
  const indexer = overrides.indexer ?? new FakeIndexer(sampleChunks());
  const retriever = overrides.retriever ?? new PipelineRetriever(embeddingProvider, vectorStore);
  const builder = overrides.builder ?? new FakeBuilder();
  return { embeddingProvider, vectorStore, indexer, retriever, builder };
}

describe('createContextManager factory', () => {
  test('throws a setup error listing every missing collaborator when none are provided', () => {
    assert.throws(
      () => createContextManager({} as ContextManagerDependencies),
      (error: Error) => {
        assert.match(error.message, /Cannot create ContextManager/i);
        assert.match(error.message, /embeddingProvider/);
        assert.match(error.message, /vectorStore/);
        assert.match(error.message, /indexer/);
        assert.match(error.message, /retriever/);
        assert.match(error.message, /builder/);
        return true;
      }
    );
  });

  test('throws a setup error naming exactly the missing collaborator', () => {
    const deps = makeDeps();
    delete (deps as unknown as Record<string, unknown>).vectorStore;
    assert.throws(
      () => createContextManager(deps),
      (error: Error) => {
        assert.match(error.message, /vectorStore/);
        // The error must not blame the collaborators that are present.
        assert.doesNotMatch(error.message, /embeddingProvider/);
        assert.doesNotMatch(error.message, /retriever/);
        return true;
      }
    );
  });

  test('accepts a complete dependency set and returns a working manager', async () => {
    const manager = createContextManager(makeDeps());
    assert.ok(manager instanceof DefaultContextManager);
    const status = await manager.indexRepository('/repo');
    assert.equal(status.state, 'ready');
    assert.equal(status.chunkCount, 3);
  });
});

describe('DefaultContextManager end-to-end with mocks only (no real vector database)', () => {
  test('initialize marks the manager ready and is idempotent', async () => {
    const manager = createContextManager(makeDeps());

    // Before first use the lifecycle is idle with zero counts.
    assert.deepEqual(await manager.getStatus(), { state: 'idle', documentCount: 0, chunkCount: 0 });

    await manager.initialize();
    const afterInit = await manager.getStatus();
    assert.equal(afterInit.state, 'ready');
    assert.equal(afterInit.documentCount, 0);
    assert.equal(afterInit.chunkCount, 0);

    // Repeated initialization is safe and does not corrupt the status.
    await manager.initialize();
    assert.deepEqual(await manager.getStatus(), afterInit);
  });

  test('indexRepository scans, embeds, and stores chunks, reporting accurate counts', async () => {
    const deps = makeDeps();
    const manager = createContextManager(deps);

    const status = await manager.indexRepository('/repo', { ignoredPaths: ['node_modules'] });

    assert.equal(status.state, 'ready');
    assert.equal(status.documentCount, 2); // doc-a and doc-b
    assert.equal(status.chunkCount, 3);
    assert.ok(status.lastIndexedAt !== undefined);
    // The timestamp is a valid ISO-8601 string.
    assert.ok(!Number.isNaN(new Date(status.lastIndexedAt!).getTime()));
    assert.equal(status.error, undefined);

    // The indexer received the repository path and ignore rules unchanged.
    assert.deepEqual(deps.indexer.calls, [['/repo', { ignoredPaths: ['node_modules'] }]]);

    // The embedding provider received every chunk text, in chunk order.
    assert.deepEqual(deps.embeddingProvider.calls, [sampleChunks().map((chunk) => chunk.text)]);

    // The store holds exactly the indexed chunks, paired with their embeddings.
    assert.equal(await deps.vectorStore.count(), 3);
    assert.deepEqual(deps.vectorStore.upserted.map((entry) => entry.chunk.id), ['doc-a#0', 'doc-a#1', 'doc-b#0']);
    for (const entry of deps.vectorStore.upserted) {
      assert.equal(entry.embedding.dimensions, entry.embedding.vector.length);
    }
  });

  test('search retrieves ranked results through the injected retriever and store', async () => {
    const deps = makeDeps();
    const manager = createContextManager(deps);
    await manager.indexRepository('/repo');

    const results = await manager.search({ query: 'vector embeddings', topK: 2 });

    // The retriever received the query unchanged.
    assert.deepEqual(deps.retriever.requests, [{ query: 'vector embeddings', topK: 2 }]);

    // Results are ranked by descending score and capped at topK.
    assert.ok(results.length <= 2);
    for (let i = 1; i < results.length; i++) {
      assert.ok(results[i - 1]!.score >= results[i]!.score);
    }
    // Every result carries a stored chunk with the common shape.
    for (const result of results) {
      assert.equal(typeof result.chunk.id, 'string');
      assert.equal(typeof result.chunk.text, 'string');
      assert.equal(typeof result.score, 'number');
    }
  });

  test('search returns an empty list when nothing matches the topK of an empty store', async () => {
    const manager = createContextManager(makeDeps());
    const results = await manager.search({ query: 'anything' });
    assert.deepEqual(results, []);
  });

  test('buildContext delegates to the injected builder', async () => {
    const deps = makeDeps();
    const manager = createContextManager(deps);
    await manager.indexRepository('/repo');
    const results = await manager.search({ query: 'embeddings' });

    const context = manager.buildContext(results, 1000);
    assert.deepEqual(deps.builder.calls, [[results.length, 1000]]);
    if (results.length > 0) {
      assert.ok(context.length > 0);
      assert.ok(context.length <= 1000);
    } else {
      assert.equal(context, '');
    }
  });

  test('getStatus returns a copy, not a mutable internal reference', async () => {
    const manager = createContextManager(makeDeps());
    await manager.indexRepository('/repo');

    const first = await manager.getStatus();
    first.state = 'error';
    first.chunkCount = 999;

    // Mutating the returned snapshot must not affect the manager's tracked status.
    const second = await manager.getStatus();
    assert.equal(second.state, 'ready');
    assert.equal(second.chunkCount, 3);
    assert.notEqual(first, second);
  });
});

describe('embedding provider replaceability', () => {
  test('swapping the embedding provider requires no change to retrieval logic', async () => {
    // Two structurally different embedding strategies (hash-based vs. length-based) drive the
    // same retrieval pipeline and manager code.
    const hashEmbedder = new FakeEmbeddingProvider('hash-embedder', defaultHashVector);
    const lengthEmbedder = new FakeEmbeddingProvider('length-embedder', lengthBasedVector);

    const hashManager = createContextManager(makeDeps({ embeddingProvider: hashEmbedder }));
    const lengthManager = createContextManager(makeDeps({ embeddingProvider: lengthEmbedder }));

    const hashStatus = await hashManager.indexRepository('/repo');
    const lengthStatus = await lengthManager.indexRepository('/repo');
    assert.equal(hashStatus.state, 'ready');
    assert.equal(lengthStatus.state, 'ready');

    // Both managers retrieve through the identical PipelineRetriever implementation.
    const hashResults = await hashManager.search({ query: 'vector embeddings', topK: 2 });
    const lengthResults = await lengthManager.search({ query: 'vector embeddings', topK: 2 });
    assert.ok(hashResults.length > 0);
    assert.ok(lengthResults.length > 0);
    for (let i = 1; i < hashResults.length; i++) {
      assert.ok(hashResults[i - 1]!.score >= hashResults[i]!.score);
    }
    for (let i = 1; i < lengthResults.length; i++) {
      assert.ok(lengthResults[i - 1]!.score >= lengthResults[i]!.score);
    }

    // Each manager only ever talked to its own embedding provider.
    assert.equal(hashEmbedder.calls.length, 2); // one batch for indexing, one for the query
    assert.equal(lengthEmbedder.calls.length, 2);
    assert.deepEqual(hashEmbedder.calls[1], ['vector embeddings']);
    assert.deepEqual(lengthEmbedder.calls[1], ['vector embeddings']);
  });

  test('identical texts always produce identical embeddings within one provider', async () => {
    const embedder = new FakeEmbeddingProvider();
    const [first, second] = await embedder.embed(['same text', 'same text']);
    assert.deepEqual(first!.vector, second!.vector);
    assert.equal(first!.dimensions, first!.vector.length);
    assert.equal(first!.model, 'fake-embedder');
  });
});

describe('indexing lifecycle and error handling', () => {
  test('reports an error status when the indexer fails, without throwing', async () => {
    const deps = makeDeps();
    deps.indexer.failWith(new Error('repository path is unreadable'));
    const manager = createContextManager(deps);

    const status = await manager.indexRepository('/repo');
    assert.equal(status.state, 'error');
    assert.match(status.error!, /repository path is unreadable/);
    assert.equal(status.chunkCount, 0);
  });

  test('reports an error status when the embedding provider fails', async () => {
    const deps = makeDeps();
    deps.embeddingProvider.failWith(new Error('embedding service unavailable'));
    const manager = createContextManager(deps);

    const status = await manager.indexRepository('/repo');
    assert.equal(status.state, 'error');
    assert.match(status.error!, /embedding service unavailable/);
    // Nothing was stored because embedding failed before the store write.
    assert.equal(await deps.vectorStore.count(), 0);
  });

  test('reports an error status when the vector store rejects the write', async () => {
    const deps = makeDeps();
    deps.vectorStore.failUpsertWith(new Error('connection refused'));
    const manager = createContextManager(deps);

    const status = await manager.indexRepository('/repo');
    assert.equal(status.state, 'error');
    assert.match(status.error!, /connection refused/);
  });

  test('reports an error status when the embedding provider returns a mismatched count', async () => {
    // A misbehaving provider that drops embeddings must be caught by the manager's guard.
    class TruncatingEmbeddingProvider extends FakeEmbeddingProvider {
      constructor() {
        super('broken-embedder');
      }
      override async embed(texts: string[]): Promise<Embedding[]> {
        const all = await super.embed(texts);
        return all.slice(0, 1);
      }
    }
    const manager = createContextManager(makeDeps({ embeddingProvider: new TruncatingEmbeddingProvider() }));

    const status = await manager.indexRepository('/repo');
    assert.equal(status.state, 'error');
    assert.match(status.error!, /broken-embedder/);
    assert.match(status.error!, /1 embeddings for 3 chunks/);
  });

  test('recovers from an error state: a subsequent successful run transitions back to ready', async () => {
    const deps = makeDeps();
    const manager = createContextManager(deps);

    deps.indexer.failWith(new Error('transient scan failure'));
    const failed = await manager.indexRepository('/repo');
    assert.equal(failed.state, 'error');

    deps.indexer.clearFailure();
    deps.indexer.setChunks(sampleChunks());
    const recovered = await manager.indexRepository('/repo');
    assert.equal(recovered.state, 'ready');
    assert.equal(recovered.chunkCount, 3);
    assert.equal(recovered.error, undefined);
    assert.ok(recovered.lastIndexedAt !== undefined);
  });

  test('handles an empty repository: ready with zero counts', async () => {
    const deps = makeDeps({ indexer: new FakeIndexer([]) });
    const manager = createContextManager(deps);

    const status = await manager.indexRepository('/empty-repo');
    assert.equal(status.state, 'ready');
    assert.equal(status.documentCount, 0);
    assert.equal(status.chunkCount, 0);
    assert.equal(await deps.vectorStore.count(), 0);
  });

  test('search propagates retriever failures to the caller', async () => {
    const deps = makeDeps();
    deps.vectorStore.failQueryWith(new Error('query execution failed'));
    const manager = createContextManager(deps);

    await assert.rejects(() => manager.search({ query: 'anything' }), /query execution failed/);
  });
});

describe('interface conformance', () => {
  test('all five collaborators satisfy their interfaces and the manager satisfies ContextManager', () => {
    // Structural conformance is enforced by TypeScript at compile time; these assertions
    // additionally verify the runtime wiring accepts the mock set without coercion.
    const deps: ContextManagerDependencies = {
      embeddingProvider: new FakeEmbeddingProvider(),
      vectorStore: new InMemoryVectorStore(),
      indexer: new FakeIndexer(),
      retriever: new PipelineRetriever(new FakeEmbeddingProvider(), new InMemoryVectorStore()),
      builder: new FakeBuilder()
    };
    const manager: import('../src/context-manager/interfaces.js').ContextManager = createContextManager(deps);
    assert.equal(typeof manager.initialize, 'function');
    assert.equal(typeof manager.indexRepository, 'function');
    assert.equal(typeof manager.search, 'function');
    assert.equal(typeof manager.getStatus, 'function');
    assert.equal(typeof manager.buildContext, 'function');
  });

  test('the vector store delete operation removes only the targeted document', async () => {
    const store = new InMemoryVectorStore();
    const chunks = sampleChunks();
    await store.upsert(chunks.map((chunk) => ({ chunk, embedding: { vector: defaultHashVector(chunk.text), dimensions: 8 } })));
    assert.equal(await store.count(), 3);

    await store.delete('doc-a');
    assert.equal(await store.count(), 1);
    const remaining = await store.query({ vector: defaultHashVector('anything'), dimensions: 8 }, 10);
    assert.deepEqual(remaining.map((result: SearchResult) => result.chunk.documentId), ['doc-b']);
  });
});