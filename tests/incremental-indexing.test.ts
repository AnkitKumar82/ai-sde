/**
 * Tests for file hashing and incremental indexing state management
 * (`src/context-manager/index-state.ts`, `src/context-manager/incremental.ts`,
 * and the incremental wiring in `src/context-manager/manager.ts`).
 *
 * Issue #7 validation requirements covered here:
 * - New file detection.
 * - Modified file detection (content-based; never timestamp-only).
 * - Deleted file detection (chunks removed from the vector store).
 * - Unchanged file skipping (unchanged files are never re-embedded).
 * - File rename and move behavior (unambiguous identical-hash matching; ambiguous
 *   duplicates fall back to delete+add).
 * - Restart and state persistence (a fresh indexer/manager over the same directory
 *   reloads `.lclSDE/index/state.json` and skips unchanged files).
 * - Interrupted indexing recovery (corrupt/truncated state file is quarantined and
 *   indexing recovers; state is persisted only after chunks are durable).
 * - Hash format is `sha256:<64 hex>` (verified against known SHA-256 test vectors).
 *
 * The suite runs on Node's built-in `node:test` runner via the existing `tsx` devDependency,
 * matching the conventions of the other test files; no new dependencies are introduced.
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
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
} from '../src/context-manager/index-state.js';
import type { ScannedFileWithHash } from '../src/context-manager/index-state.js';
import { IncrementalIndexer } from '../src/context-manager/incremental.js';
import type { ChunkFileFn } from '../src/context-manager/incremental.js';
import { createContextManager } from '../src/context-manager/index.js';
import type { ContextManagerDependencies } from '../src/context-manager/manager.js';
import type { Chunk, Embedding, IndexState } from '../src/context-manager/types.js';
import type { ScannedFile } from '../src/context-manager/scanner.js';
import type { EmbeddingProvider } from '../src/context-manager/interfaces.js';
import {
  FakeEmbeddingProvider,
  FakeBuilder,
  InMemoryVectorStore,
  PipelineRetriever,
  makeChunk
} from './context-manager-mocks.js';

/** Creates a fresh temporary directory to act as a target repository, cleaned up after `run` finishes. */
async function withTempRepo(run: (repo: string) => Promise<void>): Promise<void> {
  const repo = await fs.promises.mkdtemp(path.join(os.tmpdir(), 'lclsde-incremental-test-'));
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
 * path-stable identifiers (`<path>#<order>`) so document identifiers are stable per file.
 */
const lineChunker: ChunkFileFn = (file, content) =>
  content.split('\n').map((text, order) =>
    makeChunk({ id: `${file.path}#${order}`, documentId: file.path, text, order })
  );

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
    const vectors = texts.map((text) => {
      const vector = [text.length, text.length % 5, text.length % 3, 1];
      return { vector, dimensions: vector.length, model: this.name };
    });
    return vectors;
  }
}

/** Builds a `ScannedFileWithHash` entry for `diffScan` unit tests. */
function scanned(path: string, hash: string, sizeBytes = 10): ScannedFileWithHash {
  return { path, hash, sizeBytes };
}

/** Builds a persisted `IndexState` with one record per `[path, hash]` pair. */
function stateFrom(entries: Array<[string, string]>): IndexState {
  const files: IndexState['files'] = {};
  for (const [filePath, hash] of entries) {
    files[filePath] = { path: filePath, hash, lastIndexedAt: '2026-01-01T00:00:00.000Z', chunkIds: [] };
  }
  return { version: INDEX_STATE_VERSION, files };
}

describe('computeFileHash', () => {
  test('produces the known SHA-256 digest for known content (sha256:<hex> form)', async () => {
    await withTempRepo(async (repo) => {
      const abc = path.join(repo, 'abc.txt');
      await fs.promises.writeFile(abc, 'abc', 'utf8');
      // Well-known SHA-256 test vector for the ASCII string "abc".
      assert.equal(
        await computeFileHash(abc),
        'sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
      );

      const empty = path.join(repo, 'empty.txt');
      await fs.promises.writeFile(empty, '', 'utf8');
      // Well-known SHA-256 digest of the empty input.
      assert.equal(
        await computeFileHash(empty),
        'sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'
      );
    });
  });

  test('is deterministic, content-based, and format-conforming', async () => {
    await withTempRepo(async (repo) => {
      const a = path.join(repo, 'a.txt');
      const b = path.join(repo, 'b.txt');
      const c = path.join(repo, 'c.txt');
      await fs.promises.writeFile(a, 'identical content\n', 'utf8');
      await fs.promises.writeFile(b, 'identical content\n', 'utf8');
      await fs.promises.writeFile(c, 'different content\n', 'utf8');

      const hashA = await computeFileHash(a);
      assert.match(hashA, /^sha256:[0-9a-f]{64}$/);
      // Identical content in different files hashes identically (content-based, not path-based).
      assert.equal(hashA, await computeFileHash(b));
      assert.equal(hashA, await computeFileHash(a));
      // Different content produces a different hash.
      assert.notEqual(hashA, await computeFileHash(c));
    });
  });

  test('rejects when the file cannot be read', async () => {
    await withTempRepo(async (repo) => {
      await assert.rejects(() => computeFileHash(path.join(repo, 'missing.txt')), /ENOENT|no such file/i);
    });
  });
});

describe('parseIndexState', () => {
  test('accepts a valid state and rejects an unsupported version', () => {
    const valid = stateFrom([['src/a.ts', 'sha256:abc']]);
    assert.deepEqual(parseIndexState(valid), valid);

    assert.throws(
      () => parseIndexState({ version: 999, files: {} }),
      (error: Error) => {
        assert.match(error.message, /Unsupported index state version: 999/i);
        return true;
      }
    );
  });

  test('rejects schema-invalid records with an actionable message', () => {
    // Missing required `hash` field on a record.
    assert.throws(
      () => parseIndexState({ version: 1, files: { 'a.ts': { path: 'a.ts', lastIndexedAt: 'x', chunkIds: [] } } }),
      (error: Error) => {
        assert.match(error.message, /Invalid index state/i);
        assert.match(error.message, /hash/i);
        return true;
      }
    );
    // Unknown top-level key (strict schema).
    assert.throws(
      () => parseIndexState({ version: 1, files: {}, extra: true }),
      /Invalid index state/i
    );
    // chunkIds must be an array of strings.
    assert.throws(
      () => parseIndexState({ version: 1, files: { 'a.ts': { path: 'a.ts', hash: 'h', lastIndexedAt: 'x', chunkIds: 'not-an-array' } } }),
      /Invalid index state/i
    );
  });
});

describe('loadIndexState / saveIndexState persistence', () => {
  test('a missing state file resolves to a fresh empty state', async () => {
    await withTempRepo(async (repo) => {
      const dir = resolveIndexStateDirectory(repo);
      const state = await loadIndexState(dir);
      assert.deepEqual(state, createEmptyIndexState());
      assert.equal(state.version, INDEX_STATE_VERSION);
      assert.deepEqual(state.files, {});
    });
  });

  test('save/load round-trips the state and leaves no temp file behind', async () => {
    await withTempRepo(async (repo) => {
      const dir = resolveIndexStateDirectory(repo);
      const state: IndexState = {
        version: INDEX_STATE_VERSION,
        files: {
          'src/a.ts': {
            path: 'src/a.ts',
            hash: 'sha256:aaa',
            lastIndexedAt: '2026-01-01T00:00:00.000Z',
            chunkIds: ['src/a.ts#0', 'src/a.ts#1'],
            sizeBytes: 42
          }
        }
      };
      await saveIndexState(dir, state);

      // The state file exists at the documented location and parses back identically.
      const reloaded = await loadIndexState(dir);
      assert.deepEqual(reloaded, state);
      const raw = await fs.promises.readFile(path.join(dir, INDEX_STATE_FILE_NAME), 'utf8');
      assert.deepEqual(JSON.parse(raw), state);

      // The atomic write leaves no `state.json.tmp` artifact.
      const files = await listStateDir(repo);
      assert.deepEqual(files, [INDEX_STATE_FILE_NAME]);
    });
  });

  test('a corrupt (unparseable) state file is quarantined and recovery starts from empty state', async () => {
    await withTempRepo(async (repo) => {
      const dir = resolveIndexStateDirectory(repo);
      await fs.promises.mkdir(dir, { recursive: true });
      await fs.promises.writeFile(path.join(dir, INDEX_STATE_FILE_NAME), '{ this is not valid json', 'utf8');

      const state = await loadIndexState(dir);
      assert.deepEqual(state, createEmptyIndexState());

      // The damaged file was renamed to a corrupt backup, preserving evidence.
      const files = await listStateDir(repo);
      const backups = files.filter((name) => name.startsWith(`${INDEX_STATE_FILE_NAME}.corrupt-`));
      assert.equal(backups.length, 1, `expected one corrupt backup, found: ${files.join(', ')}`);
      assert.ok(!files.includes(INDEX_STATE_FILE_NAME), 'the corrupt state.json must be moved away');
    });
  });

  test('a schema-invalid state file is quarantined and recovery starts from empty state', async () => {
    await withTempRepo(async (repo) => {
      const dir = resolveIndexStateDirectory(repo);
      await fs.promises.mkdir(dir, { recursive: true });
      // Valid JSON but not a valid IndexState (wrong version and malformed records).
      await fs.promises.writeFile(
        path.join(dir, INDEX_STATE_FILE_NAME),
        JSON.stringify({ version: 2, files: { 'a.ts': { path: 'a.ts' } } }),
        'utf8'
      );

      const state = await loadIndexState(dir);
      assert.deepEqual(state, createEmptyIndexState());

      const files = await listStateDir(repo);
      assert.equal(files.filter((name) => name.startsWith(`${INDEX_STATE_FILE_NAME}.corrupt-`)).length, 1);
    });
  });

  test('FileIndexStateStore load/save delegates to the same persistence boundary', async () => {
    await withTempRepo(async (repo) => {
      const store = new FileIndexStateStore(resolveIndexStateDirectory(repo));
      assert.deepEqual(await store.load(), createEmptyIndexState());

      const state = stateFrom([['a.ts', 'sha256:bbb']]);
      await store.save(state);
      assert.deepEqual(await store.load(), state);
    });
  });
});

describe('diffScan', () => {
  test('classifies added, modified, deleted, and unchanged files', () => {
    const state = stateFrom([
      ['keep.ts', 'sha256:keep'],
      ['change.ts', 'sha256:old'],
      ['remove.ts', 'sha256:gone']
    ]);
    const diff = diffScan(state, [
      scanned('keep.ts', 'sha256:keep'),
      scanned('change.ts', 'sha256:new'),
      scanned('brand-new.ts', 'sha256:fresh')
    ]);

    assert.deepEqual(diff.added, ['brand-new.ts']);
    assert.deepEqual(diff.modified, ['change.ts']);
    assert.deepEqual(diff.deleted, ['remove.ts']);
    assert.deepEqual(diff.unchanged, ['keep.ts']);
    assert.deepEqual(diff.renamed, []);
  });

  test('detects an unambiguous rename/move and keeps added/deleted disjoint', () => {
    const state = stateFrom([['src/old-name.ts', 'sha256:same']]);
    const diff = diffScan(state, [scanned('src/new-name.ts', 'sha256:same')]);

    assert.deepEqual(diff.renamed, [{ from: 'src/old-name.ts', to: 'src/new-name.ts' }]);
    // Matched pairs are removed from added/deleted so the lists are disjoint.
    assert.deepEqual(diff.added, []);
    assert.deepEqual(diff.deleted, []);
    assert.deepEqual(diff.modified, []);
    assert.deepEqual(diff.unchanged, []);
  });

  test('ambiguous duplicates on the deleted side fall back to delete+add', () => {
    // Two state entries share a hash; one added file shares it too — ambiguous, no rename guess.
    const state = stateFrom([
      ['dup-a.ts', 'sha256:shared'],
      ['dup-b.ts', 'sha256:shared']
    ]);
    const diff = diffScan(state, [scanned('dup-c.ts', 'sha256:shared')]);

    assert.deepEqual(diff.renamed, []);
    assert.deepEqual(diff.added, ['dup-c.ts']);
    assert.deepEqual(diff.deleted, ['dup-a.ts', 'dup-b.ts']);
  });

  test('ambiguous duplicates on the added side fall back to delete+add', () => {
    const state = stateFrom([['original.ts', 'sha256:shared']]);
    const diff = diffScan(state, [
      scanned('copy-1.ts', 'sha256:shared'),
      scanned('copy-2.ts', 'sha256:shared')
    ]);

    assert.deepEqual(diff.renamed, []);
    assert.deepEqual(diff.added, ['copy-1.ts', 'copy-2.ts']);
    assert.deepEqual(diff.deleted, ['original.ts']);
  });

  test('never mutates the input state', () => {
    const state = stateFrom([['a.ts', 'sha256:a'], ['b.ts', 'sha256:b']]);
    const snapshot = JSON.parse(JSON.stringify(state));
    diffScan(state, [scanned('a.ts', 'sha256:a'), scanned('c.ts', 'sha256:c')]);
    assert.deepEqual(state, snapshot);
  });
});

describe('createFileIndexRecord', () => {
  test('records path, hash, chunk ids, timestamp, and optional size', () => {
    const record = createFileIndexRecord(
      { path: 'src/a.ts', hash: 'sha256:abc', sizeBytes: 12 },
      ['src/a.ts#0', 'src/a.ts#1'],
      '2026-01-01T00:00:00.000Z'
    );
    assert.deepEqual(record, {
      path: 'src/a.ts',
      hash: 'sha256:abc',
      lastIndexedAt: '2026-01-01T00:00:00.000Z',
      chunkIds: ['src/a.ts#0', 'src/a.ts#1'],
      sizeBytes: 12
    });

    // sizeBytes is omitted when the scanned entry does not carry one.
    const noSize = createFileIndexRecord({ path: 'a.ts', hash: 'sha256:abc' }, [], '2026-01-01T00:00:00.000Z');
    assert.ok(!('sizeBytes' in noSize));
  });
});

describe('IncrementalIndexer end-to-end (tmpdir repository)', () => {
  test('first run indexes every file and persists state with the documented metadata shape', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/a.ts', 'line one\nline two\n');
      await writeRepoFile(repo, 'src/b.ts', 'only line\n');
      const indexer = new IncrementalIndexer({ chunkFile: lineChunker });

      const result = await indexer.indexIncremental(repo);
      assert.deepEqual(result.added, ['src/a.ts', 'src/b.ts']);
      assert.deepEqual(result.modified, []);
      assert.deepEqual(result.deleted, []);
      assert.deepEqual(result.renamed, []);
      assert.deepEqual(result.unchanged, []);
      // Chunks carry path-stable document identifiers (one per line; trailing newline yields
      // a final empty line chunk, matching the line-splitting chunker's semantics).
      assert.deepEqual(result.chunks.map((chunk) => chunk.id), ['src/a.ts#0', 'src/a.ts#1', 'src/a.ts#2', 'src/b.ts#0', 'src/b.ts#1']);
      for (const chunk of result.chunks) assert.equal(chunk.documentId, chunk.id.split('#')[0]);

      // The caller persists the returned state; verify the on-disk metadata shape.
      await new FileIndexStateStore(resolveIndexStateDirectory(repo)).save(result.nextState);
      const persisted = await readStateFile(repo);
      assert.equal(persisted.version, INDEX_STATE_VERSION);
      assert.deepEqual(Object.keys(persisted.files).sort(), ['src/a.ts', 'src/b.ts']);
      for (const record of Object.values(persisted.files)) {
        assert.match(record.hash, /^sha256:[0-9a-f]{64}$/);
        assert.ok(!Number.isNaN(new Date(record.lastIndexedAt).getTime()));
        assert.ok(Array.isArray(record.chunkIds));
        assert.equal(record.path, Object.keys(persisted.files).find((key) => persisted.files[key] === record));
      }
      assert.deepEqual(persisted.files['src/a.ts']!.chunkIds, ['src/a.ts#0', 'src/a.ts#1', 'src/a.ts#2']);
    });
  });

  test('unchanged files are skipped on subsequent runs', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/a.ts', 'stable content\n');
      await writeRepoFile(repo, 'src/b.ts', 'also stable\n');
      const indexer = new IncrementalIndexer({ chunkFile: lineChunker });
      const store = new FileIndexStateStore(resolveIndexStateDirectory(repo));

      const first = await indexer.indexIncremental(repo);
      await store.save(first.nextState);

      // Second run with no changes: nothing is re-chunked, everything is unchanged.
      const second = await indexer.indexIncremental(repo);
      assert.deepEqual(second.chunks, []);
      assert.deepEqual(second.added, []);
      assert.deepEqual(second.modified, []);
      assert.deepEqual(second.deleted, []);
      assert.deepEqual(second.renamed, []);
      assert.deepEqual(second.unchanged, ['src/a.ts', 'src/b.ts']);
      assert.deepEqual(second.deletedDocumentIds, []);
      assert.deepEqual(second.modifiedDocumentIds, []);
    });
  });

  test('detects new files added after the first run', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/a.ts', 'original\n');
      const indexer = new IncrementalIndexer({ chunkFile: lineChunker });
      const store = new FileIndexStateStore(resolveIndexStateDirectory(repo));
      await store.save((await indexer.indexIncremental(repo)).nextState);

      await writeRepoFile(repo, 'src/new-file.ts', 'brand new\n');
      const result = await indexer.indexIncremental(repo);
      assert.deepEqual(result.added, ['src/new-file.ts']);
      assert.deepEqual(result.unchanged, ['src/a.ts']);
      assert.deepEqual(result.chunks.map((chunk) => chunk.id), ['src/new-file.ts#0', 'src/new-file.ts#1']);
    });
  });

  test('detects modified files by content hash, independent of timestamps', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/a.ts', 'version one\n');
      const indexer = new IncrementalIndexer({ chunkFile: lineChunker });
      const store = new FileIndexStateStore(resolveIndexStateDirectory(repo));
      await store.save((await indexer.indexIncremental(repo)).nextState);

      // Change the content but restore an older mtime: a timestamp-only check would miss this.
      await writeRepoFile(repo, 'src/a.ts', 'version two\n');
      const older = new Date(Date.now() - 24 * 60 * 60 * 1000);
      await fs.promises.utimes(path.join(repo, 'src/a.ts'), older, older);

      const result = await indexer.indexIncremental(repo);
      assert.deepEqual(result.modified, ['src/a.ts']);
      assert.deepEqual(result.modifiedDocumentIds, ['src/a.ts']);
      assert.deepEqual(result.added, []);
      assert.deepEqual(result.chunks.map((chunk) => chunk.id), ['src/a.ts#0', 'src/a.ts#1']);
      assert.equal(result.chunks[0]!.text, 'version two');
    });
  });

  test('detects deleted files and reports their document identifiers for removal', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/a.ts', 'keep me\n');
      await writeRepoFile(repo, 'src/gone.ts', 'delete me\n');
      const indexer = new IncrementalIndexer({ chunkFile: lineChunker });
      const store = new FileIndexStateStore(resolveIndexStateDirectory(repo));
      await store.save((await indexer.indexIncremental(repo)).nextState);

      await fs.promises.rm(path.join(repo, 'src/gone.ts'));
      const result = await indexer.indexIncremental(repo);
      assert.deepEqual(result.deleted, ['src/gone.ts']);
      assert.deepEqual(result.deletedDocumentIds, ['src/gone.ts']);
      assert.deepEqual(result.unchanged, ['src/a.ts']);
      assert.deepEqual(result.chunks, []);
      // The deleted file's record is dropped from the next state.
      assert.ok(!( 'src/gone.ts' in result.nextState.files));
      assert.ok('src/a.ts' in result.nextState.files);
    });
  });

  test('handles file renames and moves: state is re-keyed under the new path', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/old-name.ts', 'moved content\n');
      await writeRepoFile(repo, 'src/stay.ts', 'untouched\n');
      const indexer = new IncrementalIndexer({ chunkFile: lineChunker });
      const store = new FileIndexStateStore(resolveIndexStateDirectory(repo));
      await store.save((await indexer.indexIncremental(repo)).nextState);

      // Move the file (rename) without changing its content.
      await fs.promises.rename(path.join(repo, 'src/old-name.ts'), path.join(repo, 'src/new-name.ts'));
      const result = await indexer.indexIncremental(repo);
      assert.deepEqual(result.renamed, [{ from: 'src/old-name.ts', to: 'src/new-name.ts' }]);
      assert.deepEqual(result.added, []);
      assert.deepEqual(result.deleted, []);
      assert.deepEqual(result.unchanged, ['src/stay.ts']);
      // The pre-rename document identifier is reported for stale-chunk cleanup.
      assert.deepEqual(result.deletedDocumentIds, ['src/old-name.ts']);
      // The state is re-keyed: old path gone, new path recorded with the same hash.
      assert.ok(!('src/old-name.ts' in result.nextState.files));
      assert.ok('src/new-name.ts' in result.nextState.files);
      assert.deepEqual(result.nextState.files['src/new-name.ts']!.chunkIds, ['src/new-name.ts#0', 'src/new-name.ts#1']);
    });
  });

  test('state survives application restarts: a fresh indexer skips unchanged files', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/a.ts', 'persistent\n');
      await writeRepoFile(repo, 'src/b.ts', 'also persistent\n');

      // "First process": index and persist.
      const firstProcess = new IncrementalIndexer({ chunkFile: lineChunker });
      const store = new FileIndexStateStore(resolveIndexStateDirectory(repo));
      await store.save((await firstProcess.indexIncremental(repo)).nextState);

      // "Second process": brand-new indexer instance over the same repository.
      const secondProcess = new IncrementalIndexer({ chunkFile: lineChunker });
      const afterRestart = await secondProcess.indexIncremental(repo);
      assert.deepEqual(afterRestart.chunks, []);
      assert.deepEqual(afterRestart.unchanged, ['src/a.ts', 'src/b.ts']);

      // The persisted state file is the single source of truth across restarts.
      const persisted = await readStateFile(repo);
      assert.deepEqual(Object.keys(persisted.files).sort(), ['src/a.ts', 'src/b.ts']);
    });
  });

  test('recovers from interrupted indexing: a corrupt state file is quarantined and everything is reprocessed', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/a.ts', 'content\n');
      const indexer = new IncrementalIndexer({ chunkFile: lineChunker });
      const store = new FileIndexStateStore(resolveIndexStateDirectory(repo));
      await store.save((await indexer.indexIncremental(repo)).nextState);

      // Simulate an interrupted/damaged write: replace the state file with garbage.
      await fs.promises.writeFile(path.join(resolveIndexStateDirectory(repo), INDEX_STATE_FILE_NAME), 'trunc', 'utf8');

      const recovered = await indexer.indexIncremental(repo);
      // Recovery starts from empty state, so every file is treated as added and reprocessed.
      assert.deepEqual(recovered.added, ['src/a.ts']);
      assert.deepEqual(recovered.unchanged, []);
      assert.equal(recovered.chunks.length, 2);

      // The damaged file was quarantined, and the run's state is valid going forward.
      const files = await listStateDir(repo);
      assert.equal(files.filter((name) => name.startsWith(`${INDEX_STATE_FILE_NAME}.corrupt-`)).length, 1);
      await store.save(recovered.nextState);
      assert.deepEqual(Object.keys((await store.load()).files), ['src/a.ts']);
    });
  });

  test('full-scan index() path returns every chunk and does not touch the state', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/a.ts', 'x\n');
      const indexer = new IncrementalIndexer({ chunkFile: lineChunker });
      const chunks = await indexer.index(repo);
      assert.deepEqual(chunks.map((chunk) => chunk.id), ['src/a.ts#0', 'src/a.ts#1']);
      // The full-scan path never reads or writes the persisted state.
      assert.deepEqual(await listStateDir(repo), []);
    });
  });
});

describe('DefaultContextManager incremental wiring', () => {
  /** Assembles a manager wired with an IncrementalIndexer and file-backed state under the repo. */
  function makeIncrementalManager(repo: string, embedder: EmbeddingProvider = new FakeEmbeddingProvider()) {
    const vectorStore = new RecordingVectorStore();
    const indexer = new IncrementalIndexer({ chunkFile: lineChunker });
    const indexStateStore = new FileIndexStateStore(resolveIndexStateDirectory(repo));
    const deps: ContextManagerDependencies = {
      embeddingProvider: embedder,
      vectorStore,
      indexer,
      retriever: new PipelineRetriever(embedder, vectorStore),
      builder: new FakeBuilder(),
      indexStateStore
    };
    return { manager: createContextManager(deps), vectorStore, indexer, indexStateStore, embedder };
  }

  test('unchanged files are not re-embedded on subsequent runs', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/a.ts', 'one\n');
      await writeRepoFile(repo, 'src/b.ts', 'two\n');
      const { manager, embedder, vectorStore } = makeIncrementalManager(repo);

      const first = await manager.indexRepository(repo);
      assert.equal(first.state, 'ready');
      assert.equal(first.chunkCount, 4); // two files, two line-chunks each
      assert.equal(await vectorStore.count(), 4);
      const firstBatchSize = (embedder.calls[0] ?? []).length;
      assert.equal(firstBatchSize, 4);

      // Second run: no file changed, so the embedder receives an empty batch and the
      // vector store is untouched.
      const second = await manager.indexRepository(repo);
      assert.equal(second.state, 'ready');
      assert.equal(second.chunkCount, 0);
      assert.deepEqual(embedder.calls[1], []);
      assert.equal(await vectorStore.count(), 4);
      assert.deepEqual(vectorStore.deleted, []);
    });
  });

  test('deleted files are removed from the vector store', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/a.ts', 'keep\n');
      await writeRepoFile(repo, 'src/gone.ts', 'remove\n');
      const { manager, vectorStore } = makeIncrementalManager(repo);

      assert.equal((await manager.indexRepository(repo)).chunkCount, 4);
      await fs.promises.rm(path.join(repo, 'src/gone.ts'));

      const status = await manager.indexRepository(repo);
      assert.equal(status.state, 'ready');
      assert.equal(status.chunkCount, 0);
      // The deleted document's chunks were removed from the store.
      assert.deepEqual(vectorStore.deleted, ['src/gone.ts']);
      assert.equal(await vectorStore.count(), 2);
    });
  });

  test('modified files have their old chunks replaced', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/a.ts', 'old line 1\nold line 2\nold line 3\n');
      const { manager, vectorStore } = makeIncrementalManager(repo);

      assert.equal((await manager.indexRepository(repo)).chunkCount, 4);
      // The file shrinks: without replacing the old document, orphan chunks would remain.
      await writeRepoFile(repo, 'src/a.ts', 'new line\n');

      const status = await manager.indexRepository(repo);
      assert.equal(status.state, 'ready');
      assert.equal(status.chunkCount, 2);
      assert.deepEqual(vectorStore.deleted, ['src/a.ts']);
      assert.equal(await vectorStore.count(), 2);
      const results = await vectorStore.query({ vector: [1, 0, 0, 0], dimensions: 4 }, 10);
      assert.deepEqual(results.map((result) => result.chunk.text), ['new line', '']);
    });
  });

  test('state is persisted only after chunks are durable: a failed run leaves the previous state intact', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/a.ts', 'version one\n');
      const embedder = new ToggleableEmbeddingProvider();
      const { manager, indexStateStore } = makeIncrementalManager(repo, embedder);

      // First run succeeds and persists state.
      assert.equal((await manager.indexRepository(repo)).state, 'ready');
      const persistedAfterFirst = await readStateFile(repo);
      assert.deepEqual(Object.keys(persistedAfterFirst.files), ['src/a.ts']);

      // Modify the file and fail the embedding step: the run must not persist new state.
      await writeRepoFile(repo, 'src/a.ts', 'version two\n');
      embedder.failure = new Error('embedding service unavailable');
      const failed = await manager.indexRepository(repo);
      assert.equal(failed.state, 'error');
      assert.match(failed.error!, /embedding service unavailable/);
      // The persisted state still reflects the last successful run (old hash).
      const persistedAfterFailure = await readStateFile(repo);
      assert.deepEqual(persistedAfterFailure, persistedAfterFirst);

      // Recovery: clear the failure; the next run recomputes the diff and reprocesses the file.
      embedder.failure = undefined;
      const recovered = await manager.indexRepository(repo);
      assert.equal(recovered.state, 'ready');
      assert.equal(recovered.chunkCount, 2);
      const persistedAfterRecovery = await readStateFile(repo);
      assert.notDeepEqual(persistedAfterRecovery, persistedAfterFirst);
      // And a following run sees the file as unchanged again.
      assert.equal((await manager.indexRepository(repo)).chunkCount, 0);
    });
  });

  test('a failed first run leaves no state file behind', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/a.ts', 'content\n');
      const embedder = new ToggleableEmbeddingProvider();
      embedder.failure = new Error('embedding service unavailable');
      const { manager } = makeIncrementalManager(repo, embedder);

      const status = await manager.indexRepository(repo);
      assert.equal(status.state, 'error');
      // No state was persisted because no chunks became durable.
      assert.deepEqual(await listStateDir(repo), []);
    });
  });

  test('recovers from a corrupt persisted state file mid-lifecycle', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/a.ts', 'content\n');
      await writeRepoFile(repo, 'src/b.ts', 'other\n');
      const { manager, vectorStore } = makeIncrementalManager(repo);

      assert.equal((await manager.indexRepository(repo)).chunkCount, 4);
      // Damage the state file (simulating an interrupted write from another process).
      await fs.promises.writeFile(path.join(resolveIndexStateDirectory(repo), INDEX_STATE_FILE_NAME), '<<<corrupt', 'utf8');

      // The run recovers: the corrupt file is quarantined and every file is reprocessed.
      const status = await manager.indexRepository(repo);
      assert.equal(status.state, 'ready');
      assert.equal(status.chunkCount, 4);
      const files = await listStateDir(repo);
      assert.equal(files.filter((name) => name.startsWith(`${INDEX_STATE_FILE_NAME}.corrupt-`)).length, 1);
      // The store still holds exactly the indexed documents (upsert replaces by chunk id).
      assert.equal(await vectorStore.count(), 4);
    });
  });

  test('a plain (non-incremental) indexer still takes the full-scan path', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/a.ts', 'content\n');
      const { FakeIndexer } = await import('./context-manager-mocks.js');
      const plainIndexer = new FakeIndexer([makeChunk({ id: 'doc#0', text: 'canned chunk', documentId: 'doc' })]);
      const vectorStore = new RecordingVectorStore();
      const manager = createContextManager({
        embeddingProvider: new FakeEmbeddingProvider(),
        vectorStore,
        indexer: plainIndexer,
        retriever: new PipelineRetriever(new FakeEmbeddingProvider(), vectorStore),
        builder: new FakeBuilder()
      });

      const status = await manager.indexRepository(repo);
      assert.equal(status.state, 'ready');
      assert.equal(status.chunkCount, 1);
      assert.deepEqual(plainIndexer.calls, [[repo, undefined]]);
      // No state file is written for a plain indexer.
      assert.deepEqual(await listStateDir(repo), []);
    });
  });
});