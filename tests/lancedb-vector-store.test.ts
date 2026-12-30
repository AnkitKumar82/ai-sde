/**
 * Tests for the LanceDB-backed vector store (`src/context-manager/lancedb-store.ts`) and the
 * vector store factory (`src/context-manager/vector-store.ts`).
 *
 * Issue #10 validation requirements covered here:
 * - Test database initialization (lazy creation, idempotent re-open, schema versioning).
 * - Test data insertion and retrieval (count, similarity search, metadata preservation).
 * - Test upsert behavior (repeated indexing never duplicates chunks).
 * - Test deletion (by document ID, chunk ID, and file path; unknown IDs are no-ops).
 * - Test persistence after restart (close, then a fresh instance reads the same data).
 * - Test vector dimension mismatch (configured expectation and first-batch establishment).
 * - Test metadata filtering (pathPrefix, documentId, type).
 * - Test database error handling (unsupported schema version, factory provider/path validation).
 *
 * The suite runs on Node's built-in `node:test` runner via the existing `tsx` devDependency,
 * matching the conventions of the other test files; no new dependencies are introduced.
 * Every test uses a fresh temporary directory (cleaned up afterwards), so the real LanceDB
 * bindings are exercised end-to-end without touching the repository working tree.
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import * as lancedb from '@lancedb/lancedb';
import {
  LanceDBVectorStore,
  DOCUMENT_CHUNKS_TABLE,
  SCHEMA_META_TABLE,
  VECTOR_SCHEMA_VERSION
} from '../src/context-manager/lancedb-store.js';
import { createVectorStore } from '../src/context-manager/vector-store.js';
import type { VectorStore, VectorStoreDeleter, FilterableVectorStore } from '../src/context-manager/interfaces.js';
import type { Chunk, Embedding } from '../src/context-manager/types.js';
import { makeChunk } from './context-manager-mocks.js';

/** Creates a fresh temporary directory to act as the storage location, cleaned up after `run` finishes. */
async function withTempDir(run: (dir: string) => Promise<void>): Promise<void> {
  const dir = await fs.promises.mkdtemp(path.join(os.tmpdir(), 'lclsde-lancedb-'));
  try {
    await run(dir);
  } finally {
    await fs.promises.rm(dir, { recursive: true, force: true });
  }
}

/** Builds an `Embedding` around the given vector, matching the common `Embedding` shape. */
function embeddingOf(vector: number[]): Embedding {
  return { vector, dimensions: vector.length, model: 'test' };
}

/** Builds a deterministic unit-ish vector of the given length with a single 1.0 at `hotIndex`. */
function vectorWith(length: number, hotIndex: number): number[] {
  return Array.from({ length }, (_, i) => (i === hotIndex ? 1 : 0));
}

/** Builds a chunk with source-traceability metadata, using the shared `makeChunk` helper. */
function sourceChunk(overrides: Partial<Chunk> & { id: string; text: string }): Chunk {
  return makeChunk({
    documentId: overrides.id,
    order: 0,
    filePath: 'src/example.ts',
    language: 'typescript',
    type: 'source',
    startLine: 1,
    endLine: 10,
    ...overrides
  });
}

describe('LanceDBVectorStore — database initialization', () => {
  test('construction does not touch disk; the first operation creates the database directory', async () => {
    await withTempDir(async (dir) => {
      const storePath = path.join(dir, 'vectors');
      const store = new LanceDBVectorStore({ path: storePath });
      // Constructing the store must never perform I/O (lazy connection).
      assert.equal(fs.existsSync(storePath), false);

      assert.equal(await store.count(), 0);
      // The first operation opens the embedded database and creates the directory.
      assert.equal(fs.existsSync(storePath), true);
      await store.close();
    });
  });

  test('operations after close() transparently re-open the database (idempotent initialization)', async () => {
    await withTempDir(async (dir) => {
      const store = new LanceDBVectorStore({ path: dir });
      await store.upsert([{ chunk: sourceChunk({ id: 'chunk_a', text: 'alpha' }), embedding: embeddingOf(vectorWith(4, 0)) }]);
      assert.equal(await store.count(), 1);

      await store.close();
      // The same instance must recover transparently after close.
      assert.equal(await store.count(), 1);
      const results = await store.query(embeddingOf(vectorWith(4, 0)), 1);
      assert.equal(results.length, 1);
      assert.equal(results[0]!.chunk.id, 'chunk_a');
      await store.close();
    });
  });

  test('a database written by a newer, unsupported schema version is rejected with an actionable error', async () => {
    await withTempDir(async (dir) => {
      // Simulate a future version of the CLI having written the schema-version marker.
      const connection = await lancedb.connect(dir);
      await connection.createTable(SCHEMA_META_TABLE, [{ version: VECTOR_SCHEMA_VERSION + 99 }]);

      const store = new LanceDBVectorStore({ path: dir });
      await assert.rejects(() => store.count(), /Unsupported vector schema version/);
      await store.close();
    });
  });
});

describe('LanceDBVectorStore — insertion and retrieval', () => {
  test('upserted chunks are counted and returned by similarity search with metadata preserved', async () => {
    await withTempDir(async (dir) => {
      const store = new LanceDBVectorStore({ path: dir });
      const entries = [
        { chunk: sourceChunk({ id: 'chunk_x', text: 'exact match', order: 0 }), embedding: embeddingOf(vectorWith(4, 0)) },
        { chunk: sourceChunk({ id: 'chunk_y', text: 'orthogonal', order: 1, filePath: 'docs/guide.md', language: 'markdown', type: 'markdown' }), embedding: embeddingOf(vectorWith(4, 1)) },
        { chunk: sourceChunk({ id: 'chunk_z', text: 'another', order: 2, filePath: 'docs/guide.md', language: 'markdown', type: 'markdown' }), embedding: embeddingOf(vectorWith(4, 2)) }
      ];
      await store.upsert(entries);
      assert.equal(await store.count(), 3);

      const results = await store.query(embeddingOf(vectorWith(4, 0)), 3);
      assert.equal(results.length, 3);
      // Scores must be ordered by descending relevance (higher = more relevant).
      for (let i = 1; i < results.length; i++) {
        assert.ok(results[i - 1]!.score >= results[i]!.score, 'scores must be non-increasing');
      }
      // The exact-match chunk ranks first with the maximum score (L2 distance 0 → score 1).
      assert.equal(results[0]!.chunk.id, 'chunk_x');
      assert.ok(Math.abs(results[0]!.score - 1) < 1e-6);

      // The full chunk shape (IDs, content, source paths, line numbers, document types) is preserved.
      const stored = results[0]!.chunk;
      assert.equal(stored.id, 'chunk_x');
      assert.equal(stored.documentId, 'chunk_x');
      assert.equal(stored.text, 'exact match');
      assert.equal(stored.order, 0);
      assert.equal(stored.startLine, 1);
      assert.equal(stored.endLine, 10);
      assert.equal(stored.filePath, 'src/example.ts');
      assert.equal(stored.language, 'typescript');
      assert.equal(stored.type, 'source');
      await store.close();
    });
  });

  test('querying an empty store or with topK below 1 returns no results', async () => {
    await withTempDir(async (dir) => {
      const store = new LanceDBVectorStore({ path: dir });
      assert.deepEqual(await store.query(embeddingOf(vectorWith(4, 0)), 5), []);
      await store.upsert([{ chunk: sourceChunk({ id: 'chunk_a', text: 'alpha' }), embedding: embeddingOf(vectorWith(4, 0)) }]);
      assert.deepEqual(await store.query(embeddingOf(vectorWith(4, 0)), 0), []);
      await store.close();
    });
  });
});

describe('LanceDBVectorStore — upsert behavior', () => {
  test('repeated indexing of the same chunk IDs never creates duplicate chunks', async () => {
    await withTempDir(async (dir) => {
      const store = new LanceDBVectorStore({ path: dir });
      const entry = { chunk: sourceChunk({ id: 'chunk_stable', text: 'first version' }), embedding: embeddingOf(vectorWith(4, 0)) };
      await store.upsert([entry]);
      await store.upsert([entry]);
      await store.upsert([entry]);
      assert.equal(await store.count(), 1);

      // An upsert with the same ID but new content replaces the stored row in place.
      await store.upsert([{ chunk: sourceChunk({ id: 'chunk_stable', text: 'second version' }), embedding: embeddingOf(vectorWith(4, 0)) }]);
      assert.equal(await store.count(), 1);
      const results = await store.query(embeddingOf(vectorWith(4, 0)), 1);
      assert.equal(results.length, 1);
      assert.equal(results[0]!.chunk.text, 'second version');
      await store.close();
    });
  });

  test('upserting an empty batch is a no-op that does not create the database', async () => {
    await withTempDir(async (dir) => {
      const storePath = path.join(dir, 'vectors');
      const store = new LanceDBVectorStore({ path: storePath });
      await store.upsert([]);
      assert.equal(fs.existsSync(storePath), false);
      assert.equal(await store.count(), 0);
      await store.close();
    });
  });
});

describe('LanceDBVectorStore — deletion', () => {
  test('delete(documentId) removes exactly that document\u2019s chunks', async () => {
    await withTempDir(async (dir) => {
      const store = new LanceDBVectorStore({ path: dir });
      await store.upsert([
        { chunk: sourceChunk({ id: 'chunk_a1', text: 'a1', documentId: 'doc_a' }), embedding: embeddingOf(vectorWith(4, 0)) },
        { chunk: sourceChunk({ id: 'chunk_a2', text: 'a2', documentId: 'doc_a' }), embedding: embeddingOf(vectorWith(4, 1)) },
        { chunk: sourceChunk({ id: 'chunk_b1', text: 'b1', documentId: 'doc_b' }), embedding: embeddingOf(vectorWith(4, 2)) }
      ]);
      await store.delete('doc_a');
      assert.equal(await store.count(), 1);
      const results = await store.query(embeddingOf(vectorWith(4, 2)), 5);
      assert.deepEqual(results.map((r) => r.chunk.id), ['chunk_b1']);
      await store.close();
    });
  });

  test('deleteByChunkId removes exactly the targeted chunk', async () => {
    await withTempDir(async (dir) => {
      const store = new LanceDBVectorStore({ path: dir });
      await store.upsert([
        { chunk: sourceChunk({ id: 'chunk_a1', text: 'a1' }), embedding: embeddingOf(vectorWith(4, 0)) },
        { chunk: sourceChunk({ id: 'chunk_a2', text: 'a2' }), embedding: embeddingOf(vectorWith(4, 1)) }
      ]);
      await store.deleteByChunkId('chunk_a1');
      assert.equal(await store.count(), 1);
      const results = await store.query(embeddingOf(vectorWith(4, 1)), 5);
      assert.deepEqual(results.map((r) => r.chunk.id), ['chunk_a2']);
      await store.close();
    });
  });

  test('deleteByFilePath removes exactly the chunks of that source file', async () => {
    await withTempDir(async (dir) => {
      const store = new LanceDBVectorStore({ path: dir });
      await store.upsert([
        { chunk: sourceChunk({ id: 'chunk_1', text: 't1', filePath: 'src/keep.ts' }), embedding: embeddingOf(vectorWith(4, 0)) },
        { chunk: sourceChunk({ id: 'chunk_2', text: 't2', filePath: 'src/remove.ts' }), embedding: embeddingOf(vectorWith(4, 1)) },
        { chunk: sourceChunk({ id: 'chunk_3', text: 't3', filePath: 'src/remove.ts' }), embedding: embeddingOf(vectorWith(4, 2)) }
      ]);
      await store.deleteByFilePath('src/remove.ts');
      assert.equal(await store.count(), 1);
      const results = await store.query(embeddingOf(vectorWith(4, 0)), 5);
      assert.deepEqual(results.map((r) => r.chunk.id), ['chunk_1']);
      await store.close();
    });
  });

  test('deleting unknown IDs is a safe no-op, including before the table exists', async () => {
    await withTempDir(async (dir) => {
      const store = new LanceDBVectorStore({ path: dir });
      // No table exists yet: every deletion must be a silent no-op.
      await store.delete('unknown-doc');
      await store.deleteByChunkId('unknown-chunk');
      await store.deleteByFilePath('unknown/path.ts');
      assert.equal(await store.count(), 0);

      await store.upsert([{ chunk: sourceChunk({ id: 'chunk_a', text: 'alpha' }), embedding: embeddingOf(vectorWith(4, 0)) }]);
      await store.delete('unknown-doc');
      await store.deleteByChunkId('unknown-chunk');
      await store.deleteByFilePath('unknown/path.ts');
      assert.equal(await store.count(), 1);
      await store.close();
    });
  });
});

describe('LanceDBVectorStore — persistence after restart', () => {
  test('data written by one instance is readable by a fresh instance over the same path', async () => {
    await withTempDir(async (dir) => {
      const first = new LanceDBVectorStore({ path: dir });
      await first.upsert([
        { chunk: sourceChunk({ id: 'chunk_p1', text: 'persisted one' }), embedding: embeddingOf(vectorWith(4, 0)) },
        { chunk: sourceChunk({ id: 'chunk_p2', text: 'persisted two', filePath: 'docs/other.md', type: 'markdown' }), embedding: embeddingOf(vectorWith(4, 3)) }
      ]);
      assert.equal(await first.count(), 2);
      await first.close();

      // Simulate an application restart: a brand-new instance over the same directory.
      const second = new LanceDBVectorStore({ path: dir });
      assert.equal(await second.count(), 2);
      const results = await second.query(embeddingOf(vectorWith(4, 0)), 5);
      assert.equal(results.length, 2);
      assert.equal(results[0]!.chunk.id, 'chunk_p1');
      assert.equal(results[0]!.chunk.text, 'persisted one');
      // Deletions also survive the restart.
      await second.deleteByFilePath('docs/other.md');
      assert.equal(await second.count(), 1);
      await second.close();
    });
  });
});

describe('LanceDBVectorStore — vector dimension validation', () => {
  test('a configured dimension expectation rejects mismatched vectors on write and query', async () => {
    await withTempDir(async (dir) => {
      const store = new LanceDBVectorStore({ path: dir, dimensions: 4 });
      await assert.rejects(
        () => store.upsert([{ chunk: sourceChunk({ id: 'chunk_bad', text: 'bad' }), embedding: embeddingOf(vectorWith(3, 0)) }]),
        /3 dimensions, but 4 dimensions are expected/
      );
      await assert.rejects(() => store.query(embeddingOf(vectorWith(3, 0)), 1), /3 dimensions, but 4 dimensions are expected/);
      // A correctly sized vector still works after the rejected operations.
      await store.upsert([{ chunk: sourceChunk({ id: 'chunk_ok', text: 'ok' }), embedding: embeddingOf(vectorWith(4, 0)) }]);
      assert.equal(await store.count(), 1);
      await store.close();
    });
  });

  test('the first stored batch establishes the dimension when none is configured', async () => {
    await withTempDir(async (dir) => {
      const store = new LanceDBVectorStore({ path: dir });
      await store.upsert([{ chunk: sourceChunk({ id: 'chunk_a', text: 'alpha' }), embedding: embeddingOf(vectorWith(4, 0)) }]);
      await assert.rejects(
        () => store.upsert([{ chunk: sourceChunk({ id: 'chunk_bad', text: 'bad' }), embedding: embeddingOf(vectorWith(5, 0)) }]),
        /5 dimensions, but 4 dimensions are expected/
      );
      await assert.rejects(() => store.query(embeddingOf(vectorWith(2, 0)), 1), /2 dimensions, but 4 dimensions are expected/);
      await store.close();
    });
  });

  test('malformed vectors (empty or non-finite components) are rejected', async () => {
    await withTempDir(async (dir) => {
      const store = new LanceDBVectorStore({ path: dir });
      await assert.rejects(
        () => store.upsert([{ chunk: sourceChunk({ id: 'chunk_empty', text: 'empty' }), embedding: embeddingOf([]) }]),
        /non-empty array of finite numbers/
      );
      await assert.rejects(
        () => store.upsert([{ chunk: sourceChunk({ id: 'chunk_nan', text: 'nan' }), embedding: embeddingOf([1, Number.NaN, 3]) }]),
        /non-empty array of finite numbers/
      );
      await store.close();
    });
  });
});

describe('LanceDBVectorStore — metadata filtering', () => {
  test('queryFiltered restricts results by pathPrefix, documentId, and type', async () => {
    await withTempDir(async (dir) => {
      const store = new LanceDBVectorStore({ path: dir });
      await store.upsert([
        { chunk: sourceChunk({ id: 'chunk_src_1', text: 'src one', filePath: 'src/one.ts', type: 'source' }), embedding: embeddingOf(vectorWith(4, 0)) },
        { chunk: sourceChunk({ id: 'chunk_src_2', text: 'src two', filePath: 'src/two.ts', type: 'source' }), embedding: embeddingOf(vectorWith(4, 1)) },
        { chunk: sourceChunk({ id: 'chunk_doc', text: 'docs', filePath: 'docs/readme.md', type: 'markdown' }), embedding: embeddingOf(vectorWith(4, 2)) }
      ]);

      // pathPrefix restricts to chunks whose filePath starts with the prefix.
      const byPrefix = await store.queryFiltered(embeddingOf(vectorWith(4, 0)), 10, { pathPrefix: 'src/' });
      assert.deepEqual(byPrefix.map((r) => r.chunk.id).sort(), ['chunk_src_1', 'chunk_src_2']);

      // type restricts to chunks of that document type.
      const byType = await store.queryFiltered(embeddingOf(vectorWith(4, 0)), 10, { type: 'markdown' });
      assert.deepEqual(byType.map((r) => r.chunk.id), ['chunk_doc']);

      // documentId restricts to chunks of one document.
      const byDocument = await store.queryFiltered(embeddingOf(vectorWith(4, 0)), 10, { documentId: 'chunk_src_1' });
      assert.deepEqual(byDocument.map((r) => r.chunk.id), ['chunk_src_1']);

      // An empty filter behaves like the unfiltered query.
      const unfiltered = await store.queryFiltered(embeddingOf(vectorWith(4, 0)), 10, {});
      assert.equal(unfiltered.length, 3);

      // A filter matching nothing returns no results.
      const none = await store.queryFiltered(embeddingOf(vectorWith(4, 0)), 10, { pathPrefix: 'nonexistent/' });
      assert.deepEqual(none, []);
      await store.close();
    });
  });
});

describe('createVectorStore — factory', () => {
  test('defaults to the lancedb provider at .lclSDE/vectors inside the repository', async () => {
    await withTempDir(async (repo) => {
      const store = createVectorStore(undefined, repo);
      // The default storage location must live inside the repository (.lclSDE/vectors).
      assert.equal(await store.count(), 0);
      assert.equal(fs.existsSync(path.join(repo, '.lclSDE', 'vectors')), true);
      await store.close();
    });
  });

  test('honors an explicit provider and repository-relative storage path', async () => {
    await withTempDir(async (repo) => {
      const store = createVectorStore({ provider: 'lancedb', path: 'custom/vectors' }, repo);
      assert.equal(await store.count(), 0);
      assert.equal(fs.existsSync(path.join(repo, 'custom', 'vectors')), true);
      await store.close();
    });
  });

  test('rejects an unsupported provider with an error listing the supported providers', () => {
    assert.throws(
      () => createVectorStore({ provider: 'postgres', path: '.lclSDE/vectors' }, process.cwd()),
      /Unsupported vector store provider: postgres\. Supported providers: lancedb\./
    );
  });

  test('rejects a storage path that escapes the repository root', () => {
    assert.throws(
      () => createVectorStore({ provider: 'lancedb', path: '../outside' }, process.cwd()),
      /Path escapes repository root/
    );
  });

  test('the LanceDB store satisfies the common VectorStore and capability interfaces', async () => {
    await withTempDir(async (dir) => {
      // Compile-time interface compatibility is enforced by `npm run typecheck`; these runtime
      // capability checks mirror how consumers detect optional capabilities.
      const store: VectorStore = new LanceDBVectorStore({ path: dir });
      assert.equal(typeof (store as VectorStoreDeleter).deleteByChunkId, 'function');
      assert.equal(typeof (store as VectorStoreDeleter).deleteByFilePath, 'function');
      assert.equal(typeof (store as FilterableVectorStore).queryFiltered, 'function');
      await store.close();
    });
  });
});