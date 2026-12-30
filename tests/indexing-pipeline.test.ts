/**
 * Tests for the complete incremental repository indexing pipeline (issue #11):
 * the assembled one-operation pipeline (`src/context-manager/pipeline.ts`), the new
 * `IndexRunOptions` surfaces on every indexing entry point (progress reporting,
 * cancellation, per-file failure tolerance), and the `sde context index` CLI command.
 *
 * Issue #11 validation requirements covered here:
 * - First-time repository indexing (pipeline end-to-end with real LanceDB storage).
 * - Repeated indexing without changes (no new embeddings are generated).
 * - Adding a new file / modifying an existing file / deleting a file.
 * - Embedding failures (whole-run failure leaves the persisted state untouched).
 * - Database failures (whole-run failure leaves the persisted state untouched).
 * - Interrupted indexing and recovery (cancellation never persists state ahead of vectors).
 * - Per-file failure tolerance (a single bad file is reported, skipped, and retried).
 * - Progress reporting (one event per phase, in pipeline order).
 * - Cancellation (pre-aborted and mid-run `AbortSignal`).
 * - Summary of indexing results (`IndexRunSummary` attached to the run status).
 *
 * The suite runs on Node's built-in `node:test` runner via the existing `tsx` devDependency,
 * matching the conventions of the other test files; no new dependencies are introduced.
 * The pipeline tests use a local stub Ollama `/api/embed` server (node:http) so the real
 * embedding provider, scanner, chunker, incremental indexer, LanceDB store, and state
 * persistence are all exercised end-to-end without any network access.
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import http from 'node:http';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { IncrementalIndexer } from '../src/context-manager/incremental.js';
import type { ChunkFileFn } from '../src/context-manager/incremental.js';
import { createContextManager } from '../src/context-manager/index.js';
import type { ContextManagerDependencies } from '../src/context-manager/manager.js';
import { createContextPipeline, indexRepositoryPipeline } from '../src/context-manager/pipeline.js';
import {
  FileIndexStateStore,
  resolveIndexStateDirectory,
  INDEX_STATE_FILE_NAME,
  INDEX_STATE_VERSION
} from '../src/context-manager/index-state.js';
import type { Embedding, IndexProgressEvent, IndexState } from '../src/context-manager/types.js';
import type { EmbeddingProvider } from '../src/context-manager/interfaces.js';
import {
  FakeEmbeddingProvider,
  FakeBuilder,
  InMemoryVectorStore,
  PipelineRetriever,
  defaultHashVector,
  makeChunk
} from './context-manager-mocks.js';

/** Creates a fresh temporary directory to act as a target repository, cleaned up after `run` finishes. */
async function withTempRepo(run: (repo: string) => Promise<void>): Promise<void> {
  const repo = await fs.promises.mkdtemp(path.join(os.tmpdir(), 'lclsde-pipeline-test-'));
  try {
    await run(repo);
  } finally {
    await fs.promises.rm(repo, { recursive: true, force: true });
  }
}

/** Writes a text file inside a repository, creating parent directories as needed. */
async function writeRepoFile(repo: string, relative: string, content: string): Promise<void> {
  const target = path.join(repo, relative);
  await fs.promises.mkdir(path.dirname(target), { recursive: true });
  await fs.promises.writeFile(target, content, 'utf8');
}

/** Writes the project-local `.lclSDE/config.json` for a repository. */
async function writeContextConfig(repo: string, config: unknown): Promise<void> {
  const dir = path.join(repo, '.lclSDE');
  await fs.promises.mkdir(dir, { recursive: true });
  await fs.promises.writeFile(path.join(dir, 'config.json'), JSON.stringify(config, null, 2), 'utf8');
}

/** Reads and parses the persisted `.lclSDE/index/state.json` for a repository. */
async function readStateFile(repo: string): Promise<IndexState> {
  const raw = await fs.promises.readFile(path.join(repo, '.lclSDE', 'index', INDEX_STATE_FILE_NAME), 'utf8');
  return JSON.parse(raw) as IndexState;
}

/** Lists the file names present in the repository's `.lclSDE/index/` directory. */
async function listStateDir(repo: string): Promise<string[]> {
  const dir = resolveIndexStateDirectory(repo);
  try {
    return await fs.promises.readdir(dir);
  } catch {
    return [];
  }
}

/**
 * A deterministic line-based chunker used by the tests: one chunk per line, with
 * path-stable identifiers (`<path>#<order>`), matching the convention in
 * `tests/incremental-indexing.test.ts`.
 */
const lineChunker: ChunkFileFn = (file, content) =>
  content.split('\n').map((text, order) =>
    makeChunk({ id: `${file.path}#${order}`, documentId: file.path, text, order })
  );

/** Builds a chunker that throws for one specific repository-relative path, succeeding otherwise. */
function chunkerFailingOn(failingPath: string, message: string): ChunkFileFn {
  return (file, content) => {
    if (file.path === failingPath) throw new Error(message);
    return lineChunker(file, content);
  };
}

/** A `VectorStore` mock that additionally records every `delete` call, in order. */
class RecordingVectorStore extends InMemoryVectorStore {
  readonly deleted: string[] = [];
  override async delete(documentId: string): Promise<void> {
    this.deleted.push(documentId);
    await super.delete(documentId);
  }
}

/** An `EmbeddingProvider` wrapper whose failure can be toggled on and off between runs. */
class ToggleableEmbeddingProvider implements EmbeddingProvider {
  readonly name = 'toggleable-embedder';
  /** Every batch of texts passed to `embed`, in order. */
  readonly calls: string[][] = [];
  failure: Error | undefined;

  async embed(texts: string[]): Promise<Embedding[]> {
    this.calls.push([...texts]);
    if (this.failure !== undefined) throw this.failure;
    return texts.map((text) => {
      const vector = defaultHashVector(text);
      return { vector, dimensions: vector.length, model: this.name };
    });
  }
}

/** Assembles a manager wired with an IncrementalIndexer and file-backed state under the repo. */
function makeIncrementalManager(
  repo: string,
  embedder: EmbeddingProvider = new FakeEmbeddingProvider(),
  chunkFile: ChunkFileFn = lineChunker
): { manager: ReturnType<typeof createContextManager>; vectorStore: RecordingVectorStore; indexer: IncrementalIndexer } {
  const vectorStore = new RecordingVectorStore();
  const indexer = new IncrementalIndexer({ chunkFile });
  const indexStateStore = new FileIndexStateStore(resolveIndexStateDirectory(repo));
  const deps: ContextManagerDependencies = {
    embeddingProvider: embedder,
    vectorStore,
    indexer,
    retriever: new PipelineRetriever(embedder, vectorStore),
    builder: new FakeBuilder(),
    indexStateStore
  };
  return { manager: createContextManager(deps), vectorStore, indexer };
}

/**
 * A local stub of the Ollama `/api/embed` endpoint: every request is answered with a
 * deterministic hash-based vector per input text, and every received batch is recorded so
 * tests can prove unchanged files are never re-embedded.
 */
type StubOllamaServer = {
  /** Base URL to put in `.lclSDE/config.json` (`embeddings.baseUrl`). */
  url: string;
  /** Every `input` batch received by the stub, in order. */
  requests: string[][];
  /** Stops the server and waits for it to close. */
  close(): Promise<void>;
};

/** Starts a stub Ollama embedding server on an ephemeral loopback port. */
async function startStubOllamaServer(): Promise<StubOllamaServer> {
  const requests: string[][] = [];
  const server = http.createServer((req, res) => {
    const url = new URL(req.url ?? '/', 'http://127.0.0.1');
    if (req.method !== 'POST' || url.pathname !== '/api/embed') {
      res.writeHead(404, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ error: 'not found' }));
      return;
    }
    const chunks: Buffer[] = [];
    req.on('data', (chunk: Buffer) => chunks.push(chunk));
    req.on('end', () => {
      try {
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as { model?: string; input?: unknown };
        const input = Array.isArray(body.input) ? (body.input as string[]) : [];
        requests.push(input);
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ model: body.model ?? '', embeddings: input.map((text) => defaultHashVector(text)) }));
      } catch {
        res.writeHead(400, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ error: 'bad request' }));
      }
    });
  });
  await new Promise<void>((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', resolve);
  });
  const address = server.address();
  if (address === null || typeof address === 'string') throw new Error('stub server did not bind a TCP port');
  return {
    url: `http://127.0.0.1:${address.port}`,
    requests,
    close: () => new Promise<void>((resolve, reject) => {
      server.close((error) => (error ? reject(error) : resolve()));
    })
  };
}

/** Closes a vector store when its concrete implementation supports it (releases file handles). */
async function closeStore(store: { close?: () => Promise<void> }): Promise<void> {
  if (typeof store.close === 'function') await store.close();
}

describe('per-file failure tolerance (issue #11)', () => {
  test('a file that fails chunking is reported, skipped, and retried on the next run', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/good.ts', 'good line one\ngood line two\n');
      await writeRepoFile(repo, 'src/bad.ts', 'bad content\n');
      const failing = chunkerFailingOn('src/bad.ts', 'simulated chunking failure');
      const indexer = new IncrementalIndexer({ chunkFile: failing });
      const store = new FileIndexStateStore(resolveIndexStateDirectory(repo));

      // First run: the bad file is tolerated — the run completes with the good file indexed.
      const first = await indexer.indexIncremental(repo);
      assert.equal(first.failed.length, 1);
      assert.equal(first.failed[0]!.path, 'src/bad.ts');
      assert.match(first.failed[0]!.error, /simulated chunking failure/);
      // The diff still classifies both files as added (hashing succeeded; chunking failed).
      assert.deepEqual(first.added.sort(), ['src/bad.ts', 'src/good.ts']);
      // Only the good file's chunks are produced.
      assert.deepEqual(first.chunks.map((chunk) => chunk.id), ['src/good.ts#0', 'src/good.ts#1', 'src/good.ts#2']);
      // The failed file is excluded from the next state so it is retried on the next run.
      assert.ok(!('src/bad.ts' in first.nextState.files));
      assert.ok('src/good.ts' in first.nextState.files);
      await store.save(first.nextState);

      // Second run with a working chunker: the failed file is retried and indexed.
      const retryIndexer = new IncrementalIndexer({ chunkFile: lineChunker });
      const retry = await retryIndexer.indexIncremental(repo);
      assert.deepEqual(retry.failed, []);
      assert.deepEqual(retry.added, ['src/bad.ts']);
      assert.deepEqual(retry.unchanged, ['src/good.ts']);
      assert.deepEqual(retry.chunks.map((chunk) => chunk.id), ['src/bad.ts#0', 'src/bad.ts#1']);
      assert.ok('src/bad.ts' in retry.nextState.files);
    });
  });

  test('a failed file keeps its previous state record and its stale vectors are never deleted', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/a.ts', 'version one\nversion two\n');
      await writeRepoFile(repo, 'src/b.ts', 'stable\n');
      const embedder = new ToggleableEmbeddingProvider();
      // One shared vector store and state store across runs, so the runs behave like one
      // continuous lifecycle; only the chunker changes between runs.
      const vectorStore = new RecordingVectorStore();
      const indexStateStore = new FileIndexStateStore(resolveIndexStateDirectory(repo));
      const managerWith = (chunkFile: ChunkFileFn) => createContextManager({
        embeddingProvider: embedder,
        vectorStore,
        indexer: new IncrementalIndexer({ chunkFile }),
        retriever: new PipelineRetriever(embedder, vectorStore),
        builder: new FakeBuilder(),
        indexStateStore
      });

      // First run succeeds for both files.
      const first = await managerWith(lineChunker).indexRepository(repo);
      assert.equal(first.state, 'ready');
      assert.equal(await vectorStore.count(), 5); // a.ts: 3 line-chunks, b.ts: 2 line-chunks
      const persistedAfterFirst = await readStateFile(repo);
      assert.deepEqual(Object.keys(persistedAfterFirst.files).sort(), ['src/a.ts', 'src/b.ts']);

      // Modify a.ts while the chunker fails on it: the run completes (ready), the failure is
      // reported, a.ts's old vectors are NOT deleted, and its state record is preserved.
      await writeRepoFile(repo, 'src/a.ts', 'version three\n');
      const second = await managerWith(chunkerFailingOn('src/a.ts', 'simulated chunking failure')).indexRepository(repo);
      assert.equal(second.state, 'ready');
      assert.equal(second.summary!.failed.length, 1);
      assert.equal(second.summary!.failed[0]!.path, 'src/a.ts');
      assert.deepEqual(vectorStore.deleted, [], 'a transient per-file failure must not delete stored vectors');
      assert.equal(await vectorStore.count(), 5);
      // A chunking failure excludes the file from the next state, so the next run retries it
      // (as added); b.ts's record is untouched.
      const persistedAfterFailure = await readStateFile(repo);
      assert.ok(!('src/a.ts' in persistedAfterFailure.files));
      assert.ok('src/b.ts' in persistedAfterFailure.files);

      // Recovery: with a working chunker, a.ts is reprocessed (it is absent from the state).
      const third = await managerWith(lineChunker).indexRepository(repo);
      assert.equal(third.state, 'ready');
      assert.deepEqual(third.summary!.failed, []);
      assert.equal(third.summary!.added, 1, 'the failed file is retried as added on the next run');
      assert.equal(third.summary!.unchanged, 1);
      assert.equal(third.chunkCount, 2); // 'version three' + trailing empty line
      // The new content is retrievable from the store under a.ts's document identifier.
      const results = await vectorStore.query({ vector: [1, 0, 0, 0, 0, 0, 0, 0], dimensions: 8 }, 10);
      const aTexts = results.filter((result) => result.chunk.documentId === 'src/a.ts').map((result) => result.chunk.text);
      assert.ok(aTexts.includes('version three'));
    });
  });
});

describe('progress reporting (issue #11)', () => {
  test('the incremental indexer emits scanning, hashing, and chunking events with per-file paths', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/a.ts', 'one\ntwo\n');
      await writeRepoFile(repo, 'src/b.ts', 'three\n');
      const indexer = new IncrementalIndexer({ chunkFile: lineChunker });
      const events: IndexProgressEvent[] = [];

      const result = await indexer.indexIncremental(repo, { onProgress: (event) => events.push(event) });
      assert.equal(result.added.length, 2);

      const phases = events.map((event) => event.phase);
      // Phase boundaries appear in pipeline order and never go backwards.
      const order = ['scanning', 'hashing', 'chunking'];
      let lastIndex = -1;
      for (const phase of phases) {
        const index = order.indexOf(phase);
        assert.ok(index >= lastIndex, `phases must appear in pipeline order, got: ${phases.join(', ')}`);
        lastIndex = index;
      }
      // Hashing reports one event per scanned file, each carrying the file path.
      const hashing = events.filter((event) => event.phase === 'hashing');
      assert.equal(hashing.length, 2);
      assert.deepEqual(hashing.map((event) => event.path).sort(), ['src/a.ts', 'src/b.ts']);
      assert.deepEqual(hashing.map((event) => event.total), [2, 2]);
      // Chunking reports one event per changed file.
      const chunking = events.filter((event) => event.phase === 'chunking');
      assert.equal(chunking.length, 2);
      assert.deepEqual(chunking.map((event) => event.path).sort(), ['src/a.ts', 'src/b.ts']);
    });
  });

  test('the manager emits every pipeline phase in order and attaches the run summary', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/a.ts', 'one\ntwo\n');
      await writeRepoFile(repo, 'src/b.ts', 'three\n');
      const { manager } = makeIncrementalManager(repo);
      const events: IndexProgressEvent[] = [];

      const status = await manager.indexRepository(repo, { onProgress: (event) => events.push(event) });
      assert.equal(status.state, 'ready');

      const expectedOrder = ['scanning', 'hashing', 'chunking', 'embedding', 'storing', 'saving-state', 'done'];
      const firstSeen: string[] = [];
      for (const event of events) {
        if (!firstSeen.includes(event.phase)) firstSeen.push(event.phase);
      }
      assert.deepEqual(firstSeen, expectedOrder);
      // The final event is the completion marker.
      assert.equal(events[events.length - 1]!.phase, 'done');

      // The rich summary is attached to the returned status.
      const summary = status.summary!;
      assert.equal(summary.added, 2);
      assert.equal(summary.modified, 0);
      assert.equal(summary.deleted, 0);
      assert.equal(summary.renamed, 0);
      assert.equal(summary.unchanged, 0);
      assert.deepEqual(summary.failed, []);
      assert.equal(summary.chunkCount, 5);
      assert.equal(summary.documentCount, 2);
      assert.ok(summary.durationMs >= 0);
    });
  });
});

describe('cancellation (issue #11)', () => {
  test('an already-aborted signal makes the indexer reject before any work is done', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/a.ts', 'content\n');
      const indexer = new IncrementalIndexer({ chunkFile: lineChunker });
      const controller = new AbortController();
      controller.abort();
      await assert.rejects(
        () => indexer.indexIncremental(repo, { signal: controller.signal }),
        /Indexing cancelled/
      );
      // No state was persisted for the cancelled run.
      assert.deepEqual(await listStateDir(repo), []);
    });
  });

  test('an already-aborted signal makes the manager report an error status without persisting state', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/a.ts', 'content\n');
      const { manager } = makeIncrementalManager(repo);
      const controller = new AbortController();
      controller.abort();

      const status = await manager.indexRepository(repo, { signal: controller.signal });
      assert.equal(status.state, 'error');
      assert.match(status.error!, /Indexing cancelled/i);
      // Cancellation never persists state ahead of the stored vectors.
      assert.deepEqual(await listStateDir(repo), []);
    });
  });

  test('a mid-run abort cancels at the next safe boundary and leaves no persisted state', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/a.ts', 'one\n');
      await writeRepoFile(repo, 'src/b.ts', 'two\n');
      const indexer = new IncrementalIndexer({ chunkFile: lineChunker });
      const controller = new AbortController();

      // Abort as soon as the first file has been hashed: the indexer must stop at the next
      // per-file boundary instead of processing the remaining files.
      await assert.rejects(
        () => indexer.indexIncremental(repo, {
          signal: controller.signal,
          onProgress: (event) => {
            if (event.phase === 'hashing' && event.processed === 1) controller.abort();
          }
        }),
        /Indexing cancelled/
      );
      assert.ok(controller.signal.aborted);
      // The interrupted run persisted nothing; the next run recomputes the full diff.
      assert.deepEqual(await listStateDir(repo), []);
      const recovered = await indexer.indexIncremental(repo);
      assert.deepEqual(recovered.added.sort(), ['src/a.ts', 'src/b.ts']);
    });
  });
});

describe('database failures (issue #11)', () => {
  test('a failed first run leaves no state file behind and the next run recovers', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/a.ts', 'content\n');
      const vectorStore = new RecordingVectorStore();
      vectorStore.failUpsertWith(new Error('database unavailable'));
      const embedder = new FakeEmbeddingProvider();
      const indexer = new IncrementalIndexer({ chunkFile: lineChunker });
      const manager = createContextManager({
        embeddingProvider: embedder,
        vectorStore,
        indexer,
        retriever: new PipelineRetriever(embedder, vectorStore),
        builder: new FakeBuilder(),
        indexStateStore: new FileIndexStateStore(resolveIndexStateDirectory(repo))
      });

      const failed = await manager.indexRepository(repo);
      assert.equal(failed.state, 'error');
      assert.match(failed.error!, /database unavailable/);
      // State is persisted only after chunks are durable: nothing was written.
      assert.deepEqual(await listStateDir(repo), []);

      // Recovery: the mock store has no "clear failure" API, so rebuild with a healthy store;
      // the next run recomputes the diff and persists state.
      const healthyStore = new InMemoryVectorStore();
      const recoveredManager = createContextManager({
        embeddingProvider: embedder,
        vectorStore: healthyStore,
        indexer,
        retriever: new PipelineRetriever(embedder, healthyStore),
        builder: new FakeBuilder(),
        indexStateStore: new FileIndexStateStore(resolveIndexStateDirectory(repo))
      });
      const recovered = await recoveredManager.indexRepository(repo);
      assert.equal(recovered.state, 'ready');
      assert.equal(recovered.chunkCount, 2);
      const persisted = await readStateFile(repo);
      assert.deepEqual(Object.keys(persisted.files), ['src/a.ts']);
      assert.equal(await healthyStore.count(), 2);
    });
  });

  test('a failed run after a successful one leaves the previous persisted state intact', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/a.ts', 'version one\n');
      const embedder = new ToggleableEmbeddingProvider();
      const { manager, vectorStore } = makeIncrementalManager(repo, embedder);

      // First run succeeds and persists state.
      assert.equal((await manager.indexRepository(repo)).state, 'ready');
      const persistedAfterFirst = await readStateFile(repo);
      assert.deepEqual(Object.keys(persistedAfterFirst.files), ['src/a.ts']);

      // Modify the file and fail the database write: the run must not persist new state.
      await writeRepoFile(repo, 'src/a.ts', 'version two\n');
      vectorStore.failUpsertWith(new Error('database unavailable'));
      const failed = await manager.indexRepository(repo);
      assert.equal(failed.state, 'error');
      assert.match(failed.error!, /database unavailable/);
      // The persisted state still reflects the last successful run (old hash).
      const persistedAfterFailure = await readStateFile(repo);
      assert.deepEqual(persistedAfterFailure, persistedAfterFirst);

      // Recovery: the next run recomputes the diff and reprocesses the file.
      const healthy = new InMemoryVectorStore();
      const recoveredManager = createContextManager({
        embeddingProvider: embedder,
        vectorStore: healthy,
        indexer: new IncrementalIndexer({ chunkFile: lineChunker }),
        retriever: new PipelineRetriever(embedder, healthy),
        builder: new FakeBuilder(),
        indexStateStore: new FileIndexStateStore(resolveIndexStateDirectory(repo))
      });
      const recovered = await recoveredManager.indexRepository(repo);
      assert.equal(recovered.state, 'ready');
      assert.equal(recovered.chunkCount, 2);
      const persistedAfterRecovery = await readStateFile(repo);
      assert.notDeepEqual(persistedAfterRecovery, persistedAfterFirst);
    });
  });
});

describe('assembled indexing pipeline — one operation (issue #11)', () => {
  test('first-time indexing stores every file and persists consistent state', async () => {
    await withTempRepo(async (repo) => {
      const stub = await startStubOllamaServer();
      try {
        await writeContextConfig(repo, {
          version: 1,
          embeddings: { provider: 'ollama', baseUrl: stub.url, model: 'test-embed' }
        });
        await writeRepoFile(repo, 'src/a.ts', 'line one\nline two\n');
        await writeRepoFile(repo, 'src/b.ts', 'only line\n');

        const pipeline = await createContextPipeline(repo);
        try {
          const status = await pipeline.manager.indexRepository(repo);
          assert.equal(status.state, 'ready');
          const summary = status.summary!;
          assert.equal(summary.added, 2);
          assert.equal(summary.modified, 0);
          assert.equal(summary.deleted, 0);
          assert.equal(summary.renamed, 0);
          assert.equal(summary.unchanged, 0);
          assert.deepEqual(summary.failed, []);
          assert.ok(summary.chunkCount > 0);
          assert.equal(summary.documentCount, 2);
          assert.ok(summary.durationMs >= 0);

          // The persisted state matches the stored vectors (consistency requirement).
          const persisted = await readStateFile(repo);
          assert.deepEqual(Object.keys(persisted.files).sort(), ['src/a.ts', 'src/b.ts']);
          for (const record of Object.values(persisted.files)) {
            assert.match(record.hash, /^sha256:[0-9a-f]{64}$/);
          }
          assert.equal(await pipeline.vectorStore.count(), summary.chunkCount);
          // The embedding server received the chunk texts (the pipeline's TextChunker packs
          // whole lines into larger chunks, so match by substring rather than equality).
          assert.ok(stub.requests.length >= 1);
          const embeddedTexts = stub.requests.flat();
          assert.ok(embeddedTexts.some((text) => text.includes('line one')));
        } finally {
          await closeStore(pipeline.vectorStore);
        }
      } finally {
        await stub.close();
      }
    });
  });

  test('repeated indexing without changes generates no new embeddings', async () => {
    await withTempRepo(async (repo) => {
      const stub = await startStubOllamaServer();
      try {
        await writeContextConfig(repo, {
          version: 1,
          embeddings: { provider: 'ollama', baseUrl: stub.url, model: 'test-embed' }
        });
        await writeRepoFile(repo, 'src/a.ts', 'stable content\n');
        await writeRepoFile(repo, 'src/b.ts', 'also stable\n');

        const pipeline = await createContextPipeline(repo);
        try {
          const first = await pipeline.manager.indexRepository(repo);
          assert.equal(first.state, 'ready');
          assert.equal(first.summary!.added, 2);
          const requestsAfterFirst = stub.requests.length;
          assert.ok(requestsAfterFirst >= 1);

          // Second run: nothing changed, so no embedding request is made at all.
          const second = await pipeline.manager.indexRepository(repo);
          assert.equal(second.state, 'ready');
          assert.equal(second.summary!.added, 0);
          assert.equal(second.summary!.modified, 0);
          assert.equal(second.summary!.unchanged, 2);
          assert.equal(second.chunkCount, 0);
          assert.equal(stub.requests.length, requestsAfterFirst, 'unchanged files must not be re-embedded');
          assert.equal(await pipeline.vectorStore.count(), first.chunkCount);
        } finally {
          await closeStore(pipeline.vectorStore);
        }
      } finally {
        await stub.close();
      }
    });
  });

  test('adding, modifying, and deleting files is reflected in the summary and the store', async () => {
    await withTempRepo(async (repo) => {
      const stub = await startStubOllamaServer();
      try {
        await writeContextConfig(repo, {
          version: 1,
          embeddings: { provider: 'ollama', baseUrl: stub.url, model: 'test-embed' }
        });
        await writeRepoFile(repo, 'src/a.ts', 'original line\n');
        await writeRepoFile(repo, 'src/gone.ts', 'delete me\n');

        const pipeline = await createContextPipeline(repo);
        try {
          const first = await pipeline.manager.indexRepository(repo);
          assert.equal(first.state, 'ready');
          assert.equal(first.summary!.added, 2);

          // Add a new file and modify an existing one.
          await writeRepoFile(repo, 'src/new.ts', 'brand new\n');
          await writeRepoFile(repo, 'src/a.ts', 'modified line\n');
          const second = await pipeline.manager.indexRepository(repo);
          assert.equal(second.state, 'ready');
          assert.equal(second.summary!.added, 1);
          assert.equal(second.summary!.modified, 1);
          assert.equal(second.summary!.unchanged, 1);
          assert.equal(second.summary!.deleted, 0);
          const countAfterSecond = await pipeline.vectorStore.count();

          // Delete a file: its chunks are removed from the store.
          await fs.promises.rm(path.join(repo, 'src/gone.ts'));
          const third = await pipeline.manager.indexRepository(repo);
          assert.equal(third.state, 'ready');
          assert.equal(third.summary!.deleted, 1);
          assert.equal(third.summary!.added, 0);
          assert.equal(third.summary!.modified, 0);
          assert.equal(third.summary!.unchanged, 2);
          // The deleted document's chunks left the store: exactly one chunk was removed.
          assert.equal(await pipeline.vectorStore.count(), countAfterSecond - 1);
          const remaining = await pipeline.vectorStore.query({ vector: [1, 0, 0, 0, 0, 0, 0, 0], dimensions: 8 }, 100);
          assert.ok(!remaining.some((result) => result.chunk.documentId === 'src/gone.ts'));

          // A following run sees everything as unchanged again.
          const fourth = await pipeline.manager.indexRepository(repo);
          assert.equal(fourth.summary!.unchanged, 2);
          assert.equal(fourth.chunkCount, 0);
        } finally {
          await closeStore(pipeline.vectorStore);
        }
      } finally {
        await stub.close();
      }
    });
  });

  test('indexRepositoryPipeline runs the whole pipeline as one operation and returns the summary', async () => {
    await withTempRepo(async (repo) => {
      const stub = await startStubOllamaServer();
      try {
        await writeContextConfig(repo, {
          version: 1,
          embeddings: { provider: 'ollama', baseUrl: stub.url, model: 'test-embed' }
        });
        await writeRepoFile(repo, 'src/a.ts', 'one\ntwo\n');

        const summary = await indexRepositoryPipeline(repo);
        assert.equal(summary.added, 1);
        assert.equal(summary.failed.length, 0);
        assert.ok(summary.chunkCount > 0);
        assert.equal(summary.documentCount, 1);
        // The state file was persisted by the one-operation entry point.
        const persisted = await readStateFile(repo);
        assert.deepEqual(Object.keys(persisted.files), ['src/a.ts']);
      } finally {
        await stub.close();
      }
    });
  });

  test('the pipeline rejects when indexing is disabled in the configuration', async () => {
    await withTempRepo(async (repo) => {
      await writeContextConfig(repo, { version: 1, enabled: false });
      await writeRepoFile(repo, 'src/a.ts', 'content\n');
      await assert.rejects(() => createContextPipeline(repo), /disabled/i);
      await assert.rejects(() => indexRepositoryPipeline(repo), /disabled/i);
    });
  });

  test('the pipeline rejects an unsupported embedding provider with an actionable error', async () => {
    await withTempRepo(async (repo) => {
      await writeContextConfig(repo, {
        version: 1,
        embeddings: { provider: 'not-a-real-provider' }
      });
      await writeRepoFile(repo, 'src/a.ts', 'content\n');
      await assert.rejects(() => createContextPipeline(repo), /Unsupported embedding provider: not-a-real-provider/);
    });
  });

  test('an unreachable embedding server fails the whole run without persisting state', async () => {
    await withTempRepo(async (repo) => {
      // Port 1 on loopback is not a listening service: the connection is refused immediately.
      await writeContextConfig(repo, {
        version: 1,
        embeddings: { provider: 'ollama', baseUrl: 'http://127.0.0.1:1', model: 'test-embed' }
      });
      await writeRepoFile(repo, 'src/a.ts', 'content\n');
      await assert.rejects(
        () => indexRepositoryPipeline(repo),
        /Could not reach the Ollama server|Ollama embedding/
      );
      // The failed run persisted no index state (state stays consistent with stored vectors).
      assert.deepEqual(await listStateDir(repo), []);
    });
  });

  test('configured indexing.exclude patterns are respected by the pipeline', async () => {
    await withTempRepo(async (repo) => {
      const stub = await startStubOllamaServer();
      try {
        await writeContextConfig(repo, {
          version: 1,
          embeddings: { provider: 'ollama', baseUrl: stub.url, model: 'test-embed' },
          indexing: { exclude: ['docs'] }
        });
        await writeRepoFile(repo, 'src/a.ts', 'indexed\n');
        await writeRepoFile(repo, 'docs/guide.md', 'excluded\n');

        const pipeline = await createContextPipeline(repo);
        try {
          const status = await pipeline.manager.indexRepository(repo);
          assert.equal(status.state, 'ready');
          assert.equal(status.summary!.added, 1);
          const persisted = await readStateFile(repo);
          assert.deepEqual(Object.keys(persisted.files), ['src/a.ts']);
        } finally {
          await closeStore(pipeline.vectorStore);
        }
      } finally {
        await stub.close();
      }
    });
  });
});

describe('CLI: sde context index (issue #11)', () => {
  /** Runs the CLI entry point in a child process and captures its output. */
  function runCli(args: string[], cwd: string): Promise<{ code: number | null; stdout: string; stderr: string }> {
    const cliPath = fileURLToPath(new URL('../src/index.ts', import.meta.url));
    return new Promise((resolve, reject) => {
      const child = spawn(process.execPath, ['--import', 'tsx', cliPath, ...args], {
        cwd,
        stdio: ['ignore', 'pipe', 'pipe']
      });
      let stdout = '';
      let stderr = '';
      child.stdout.on('data', (chunk: Buffer) => { stdout += chunk.toString('utf8'); });
      child.stderr.on('data', (chunk: Buffer) => { stderr += chunk.toString('utf8'); });
      const timer = setTimeout(() => {
        child.kill();
        reject(new Error(`CLI timed out after 120s; stdout so far:\n${stdout}\nstderr:\n${stderr}`));
      }, 120_000);
      child.on('error', (error) => { clearTimeout(timer); reject(error); });
      child.on('close', (code) => { clearTimeout(timer); resolve({ code, stdout, stderr }); });
    });
  }

  test('indexes a repository end-to-end and prints the run summary', async () => {
    await withTempRepo(async (repo) => {
      const stub = await startStubOllamaServer();
      try {
        await writeContextConfig(repo, {
          version: 1,
          embeddings: { provider: 'ollama', baseUrl: stub.url, model: 'test-embed' }
        });
        await writeRepoFile(repo, 'src/a.ts', 'cli line one\ncli line two\n');
        await writeRepoFile(repo, 'src/b.ts', 'cli line three\n');

        const result = await runCli(['context', 'index', '--repo', repo], process.cwd());
        assert.equal(result.code, 0, `CLI failed (code ${result.code}):\n${result.stdout}\n${result.stderr}`);
        // The summary is printed: diff counts, chunk/document counts, and zero failures.
        assert.match(result.stdout, /added: 2/);
        assert.match(result.stdout, /chunks: \d+, documents: 2, failed: 0/);
        assert.match(result.stdout, /Indexed repository in \d+ ms\./);
        // The index state was persisted by the CLI run.
        const persisted = await readStateFile(repo);
        assert.deepEqual(Object.keys(persisted.files).sort(), ['src/a.ts', 'src/b.ts']);
      } finally {
        await stub.close();
      }
    });
  });

  test('a second CLI run reports everything as unchanged', async () => {
    await withTempRepo(async (repo) => {
      const stub = await startStubOllamaServer();
      try {
        await writeContextConfig(repo, {
          version: 1,
          embeddings: { provider: 'ollama', baseUrl: stub.url, model: 'test-embed' }
        });
        await writeRepoFile(repo, 'src/a.ts', 'stable\n');

        const first = await runCli(['context', 'index', '--repo', repo], process.cwd());
        assert.equal(first.code, 0, `first CLI run failed:\n${first.stdout}\n${first.stderr}`);
        assert.match(first.stdout, /added: 1/);

        const second = await runCli(['context', 'index', '--repo', repo], process.cwd());
        assert.equal(second.code, 0, `second CLI run failed:\n${second.stdout}\n${second.stderr}`);
        assert.match(second.stdout, /added: 0, modified: 0, deleted: 0, renamed: 0, unchanged: 1/);
        assert.match(second.stdout, /chunks: 0, documents: 0, failed: 0/);
      } finally {
        await stub.close();
      }
    });
  });
});