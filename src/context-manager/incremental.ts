/**
 * Incremental repository indexer: wraps file discovery, content hashing, index-state
 * diffing, and chunking so that only added and modified files are re-embedded.
 *
 * `IncrementalIndexer` implements both `RepositoryIndexer` (full scan) and the optional
 * `IncrementalRepositoryIndexer` capability (`indexIncremental`). The incremental flow:
 *
 *  1. Discovers eligible files with `scanRepository` (same filtering pipeline as full scans).
 *  2. Computes a SHA-256 content hash per file (`sha256:<hex>`) — modification detection
 *     never relies exclusively on timestamps.
 *  3. Loads the persisted `IndexState` and diffs it against the scan (`diffScan`),
 *     classifying every file as added, modified, deleted, renamed, or unchanged.
 *  4. Chunks only added and modified files; unchanged files are never read or embedded.
 *  5. Returns the changed chunks plus the state to persist. The caller (the manager)
 *     persists that state only *after* the chunks are durably stored, so an interrupted
 *     run recovers by recomputing the same diff on the next run.
 *
 * Rename/move handling is best-effort: a deleted path is matched to an added path with an
 * identical content hash only when the match is unambiguous on both sides; the state entry
 * is re-keyed and the renamed file's chunks are re-stored under the new path's document
 * identifier (the pre-rename identifier is reported for deletion, which is a safe no-op
 * when the chunker's identifiers are content-based). Ambiguous duplicates fall back to
 * plain delete+add.
 */
import fs from 'node:fs/promises';
import type { Chunk, IncrementalIndexResult, IndexState } from './types.js';
import type { IncrementalRepositoryIndexer, IndexStateStore } from './interfaces.js';
import {
  computeFileHash,
  createFileIndexRecord,
  diffScan,
  resolveIndexStateDirectory,
  FileIndexStateStore
} from './index-state.js';
import type { ScannedFileWithHash } from './index-state.js';
import { scanRepository } from './scanner.js';
import type { ScanOptions, ScannedFile } from './scanner.js';

/**
 * Converts one scanned file into the chunks to be indexed. The indexer owns no chunking
 * strategy of its own; it is injected, matching the subsystem's dependency-injection style.
 */
export type ChunkFileFn = (file: ScannedFile, content: string) => Chunk[];

/** Constructor options for `IncrementalIndexer`. */
export type IncrementalIndexerOptions = {
  /** Chunking strategy applied to every added or modified file. */
  chunkFile: ChunkFileFn;
  /** Base scan settings (include/exclude patterns, size cap) applied to every scan. */
  scanOptions?: ScanOptions;
  /**
   * Directory holding the persisted `state.json`. Defaults to `<repoPath>/.lclSDE/index`,
   * resolved per call from the repository path being indexed.
   */
  stateDir?: string;
  /**
   * Persistence boundary for the index state. Defaults to a `FileIndexStateStore` over
   * `stateDir` (or the default `.lclSDE/index` directory); supply an in-memory store in
   * tests or an alternative backend in production.
   */
  stateStore?: IndexStateStore;
};

/**
 * An incremental `RepositoryIndexer` that skips unchanged files, replaces modified files,
 * and removes deleted files from the index. See the module documentation for the flow.
 */
export class IncrementalIndexer implements IncrementalRepositoryIndexer {
  private readonly chunkFile: ChunkFileFn;
  private readonly scanOptions: ScanOptions;
  private readonly stateDir: string | undefined;
  private readonly stateStore: IndexStateStore | undefined;

  /**
   * @param options Chunking strategy plus optional scan settings and state location.
   */
  constructor(options: IncrementalIndexerOptions) {
    this.chunkFile = options.chunkFile;
    this.scanOptions = options.scanOptions ?? {};
    this.stateDir = options.stateDir;
    this.stateStore = options.stateStore;
  }

  /**
   * Resolves the state store for one repository path: the injected store when present,
   * otherwise a file-backed store over `stateDir` or the default `.lclSDE/index` directory.
   * @param repoPath Path to the repository root being indexed.
   * @returns The store to load and save index state through.
   */
  private resolveStore(repoPath: string): IndexStateStore {
    if (this.stateStore !== undefined) return this.stateStore;
    const directory = this.stateDir ?? resolveIndexStateDirectory(repoPath);
    return new FileIndexStateStore(directory);
  }

  /**
   * Scans the repository and produces the chunks to be indexed (full scan).
   * @param repoPath Path to the repository root to scan.
   * @param options Optional indexer settings; `ignoredPaths` lists repository-relative patterns to exclude.
   * @returns The chunks in document order; empty when the repository has no indexable files.
   * @throws If the repository path is unreadable or the scan fails.
   * Processing: performs a full scan and chunks every eligible file. This method does not
   * read or modify the persisted index state — use `indexIncremental` for state-managed
   * incremental runs; a subsequent incremental run simply reprocesses any file whose hash
   * is not yet recorded, which is always safe.
   */
  async index(repoPath: string, options?: { ignoredPaths?: string[] }): Promise<Chunk[]> {
    const scanned = await scanRepository(repoPath, this.mergeOptions(options));
    const chunks: Chunk[] = [];
    for (const file of scanned) {
      const content = await fs.readFile(file.absolutePath, 'utf8');
      chunks.push(...this.chunkFile(file, content));
    }
    return chunks;
  }

  /**
   * Scans the repository and returns only the chunks that changed since the last indexed run.
   * @param repoPath Path to the repository root to scan.
   * @param options Optional indexer settings; `ignoredPaths` lists repository-relative patterns to exclude.
   * @returns The changed chunks plus the file-level diff and the state to persist after the
   *   chunks have been stored; the chunk list is empty when nothing changed.
   * @throws If the repository path is unreadable or the scan fails.
   * Processing: scans, hashes every eligible file, loads the persisted state, diffs, chunks
   * only added and modified files, re-keys renamed state entries, and returns the next state
   * without persisting it — the caller persists it only after the chunks are durable, so an
   * interrupted run recovers by recomputing the same diff.
   */
  async indexIncremental(repoPath: string, options?: { ignoredPaths?: string[] }): Promise<IncrementalIndexResult> {
    const scanned = await scanRepository(repoPath, this.mergeOptions(options));
    const store = this.resolveStore(repoPath);

    // Hash every scanned file sequentially: files are capped by the scanner's size limit,
    // and sequential hashing keeps the open-file-descriptor count at one.
    const withHashes: ScannedFileWithHash[] = [];
    const hashByPath = new Map<string, ScannedFileWithHash>();
    for (const file of scanned) {
      const hash = await computeFileHash(file.absolutePath);
      const entry: ScannedFileWithHash = { path: file.path, hash, sizeBytes: file.sizeBytes };
      withHashes.push(entry);
      hashByPath.set(file.path, entry);
    }

    const state = await store.load();
    const diff = diffScan(state, withHashes);
    const nextState: IndexState = { version: state.version, files: { ...state.files } };
    const lastIndexedAt = new Date().toISOString();

    // Deleted files: drop their state records; the caller removes their chunks from the store.
    for (const deletedPath of diff.deleted) {
      delete nextState.files[deletedPath];
    }

    // Renamed/moved files: drop the old state entry; the new entry is recorded below when
    // the renamed file is re-chunked under its new path. The pre-rename document identifier
    // is reported in `deletedDocumentIds` so the caller removes any stale chunks from the
    // vector store (a no-op when the chunker's identifiers are content-based), keeping
    // path-based retrieval filters correct after a move.
    for (const { from } of diff.renamed) {
      delete nextState.files[from];
    }

    // Added, modified, and renamed-to files: read content, chunk, and record the new chunk
    // identifiers. Renamed files are re-chunked so their chunks carry the new document
    // identifier; the content hash is unchanged, so this is cheap relative to embedding.
    const chunks: Chunk[] = [];
    const changedPaths = new Set([...diff.added, ...diff.modified, ...diff.renamed.map((rename) => rename.to)]);
    for (const file of scanned) {
      if (!changedPaths.has(file.path)) continue;
      const content = await fs.readFile(file.absolutePath, 'utf8');
      const fileChunks = this.chunkFile(file, content);
      chunks.push(...fileChunks);
      const hashEntry = hashByPath.get(file.path);
      nextState.files[file.path] = createFileIndexRecord(
        hashEntry ?? { path: file.path, hash: '' },
        fileChunks.map((chunk) => chunk.id),
        lastIndexedAt
      );
    }

    return {
      chunks,
      added: diff.added,
      modified: diff.modified,
      deleted: diff.deleted,
      renamed: diff.renamed,
      unchanged: diff.unchanged,
      deletedDocumentIds: [...diff.deleted, ...diff.renamed.map((rename) => rename.from)],
      modifiedDocumentIds: diff.modified,
      nextState
    };
  }

  /**
   * Merges constructor scan options with per-call ignored paths.
   * @param options Per-call indexer options; may be undefined.
   * @returns The merged scan options for `scanRepository`.
   * Processing: per-call `ignoredPaths` are appended to any constructor-supplied ones;
   * all other settings pass through unchanged.
   */
  private mergeOptions(options?: { ignoredPaths?: string[] }): ScanOptions {
    if (options?.ignoredPaths === undefined) return { ...this.scanOptions };
    return { ...this.scanOptions, ignoredPaths: [...(this.scanOptions.ignoredPaths ?? []), ...options.ignoredPaths] };
  }
}