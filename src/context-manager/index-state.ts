/**
 * File hashing, incremental index state persistence, and scan diffing.
 *
 * This module owns the persistent metadata that makes indexing incremental:
 *  - `computeFileHash` produces a SHA-256 content hash (`sha256:<hex>`) for one file,
 *    so modification detection never relies exclusively on timestamps.
 *  - `loadIndexState` / `saveIndexState` persist the `IndexState` under
 *    `.lclSDE/index/state.json` atomically (write `state.json.tmp`, then rename),
 *    with safe recovery from a corrupt or schema-invalid file (back it up, start empty).
 *  - `diffScan` compares the persisted state against a fresh scan and classifies every
 *    file as added, modified, deleted, unchanged, or renamed (best-effort, by identical
 *    content hash).
 *
 * No new dependencies are introduced: hashing uses `node:crypto` and validation uses the
 * existing `zod` dependency, mirroring the strict-schema style of `src/context-config.ts`.
 */
import fs from 'node:fs/promises';
import path from 'node:path';
import { createHash } from 'node:crypto';
import { z } from 'zod';
import type { FileIndexRecord, IndexDiff, IndexState } from './types.js';

/** Name of the persisted state file inside the `.lclSDE/index/` directory. */
export const INDEX_STATE_FILE_NAME = 'state.json';

/** Current state schema version written by `saveIndexState`. */
export const INDEX_STATE_VERSION = 1;

/**
 * Zod schema for one persisted `FileIndexRecord`. The object is strict so unknown keys are
 * rejected with an actionable error naming the offending path, matching the strict-metadata
 * style of `loadContextConfig` (`src/context-config.ts`).
 */
const fileIndexRecordSchema = z.object({
  path: z.string().min(1),
  hash: z.string().min(1),
  lastIndexedAt: z.string().min(1),
  chunkIds: z.array(z.string()),
  sizeBytes: z.number().int().nonnegative().optional()
}).strict();

/**
 * Zod schema for the persisted `.lclSDE/index/state.json` file. The top-level object is
 * strict so unknown keys are rejected; `version` must be the current schema version so a
 * future incompatible state file is detected and recovered from rather than misread.
 */
const indexStateSchema = z.object({
  version: z.number().int().positive(),
  files: z.record(z.string().min(1), fileIndexRecordSchema)
}).strict();

/**
 * Computes the SHA-256 content hash of one file.
 * @param absolutePath Absolute path to the file on disk.
 * @returns The hash in `sha256:<hex>` form (64 lowercase hex characters).
 * @throws If the file cannot be read (e.g. it vanished between scan and hashing).
 * Processing: streams the file through `node:crypto`'s SHA-256 hash so large files are not
 * buffered entirely in memory; the full read is safe because the scanner caps indexable
 * files at 1 MiB by default.
 */
export async function computeFileHash(absolutePath: string): Promise<string> {
  const hash = createHash('sha256');
  const handle = await fs.open(absolutePath, 'r');
  try {
    const stream = handle.createReadStream();
    for await (const chunk of stream) {
      hash.update(chunk as Buffer);
    }
  } finally {
    await handle.close();
  }
  return `sha256:${hash.digest('hex')}`;
}

/**
 * Creates a fresh, empty index state.
 * @returns A state with the current schema version and no indexed files.
 */
export function createEmptyIndexState(): IndexState {
  return { version: INDEX_STATE_VERSION, files: {} };
}

/**
 * Validates an untrusted parsed JSON value as an `IndexState`.
 * @param value The parsed JSON value to validate.
 * @returns The validated state.
 * @throws If the value does not conform to the state schema or declares an unsupported version.
 * Processing: checks the declared version first (so an unsupported schema produces a
 * dedicated error), then validates the shape with the strict zod schema.
 */
export function parseIndexState(value: unknown): IndexState {
  if (typeof value === 'object' && value !== null && 'version' in value) {
    const version = (value as { version: unknown }).version;
    if (version !== INDEX_STATE_VERSION) {
      throw new Error(`Unsupported index state version: ${String(version)}; supported version: ${INDEX_STATE_VERSION}.`);
    }
  }
  const result = indexStateSchema.safeParse(value);
  if (!result.success) {
    const details = result.error.issues
      .map((issue: { path: (string | number)[]; message: string }) => `${issue.path.join('.') || '(root)'}: ${issue.message}`)
      .join('; ');
    throw new Error(`Invalid index state: ${details}`);
  }
  return result.data;
}

/**
 * Resolves the directory that holds the persisted index state for a repository.
 * @param repoPath Path to the repository root; resolved to an absolute path.
 * @returns Absolute path to the `<repo>/.lclSDE/index/` directory.
 */
export function resolveIndexStateDirectory(repoPath: string): string {
  return path.join(path.resolve(repoPath), '.lclSDE', 'index');
}

/**
 * Loads the persisted index state from `<indexDir>/state.json`.
 * @param indexDir Absolute path to the directory holding `state.json` (e.g. `.lclSDE/index/`).
 * @returns The persisted state, or a fresh empty state when the file is absent.
 * @throws If the file exists but cannot be read for a reason other than corruption
 *   (e.g. a permissions error), or if the directory itself is unreadable.
 * Processing: reads and parses the file; a missing file resolves to an empty state. A
 * corrupt, truncated, or schema-invalid file is renamed to `state.json.corrupt-<timestamp>`
 * (preserving evidence for diagnosis) and an empty state is returned, so an interrupted or
 * damaged write never blocks indexing — content hashing means every file is simply
 * reprocessed on the next run.
 */
export async function loadIndexState(indexDir: string): Promise<IndexState> {
  const statePath = path.join(indexDir, INDEX_STATE_FILE_NAME);
  let raw: string;
  try {
    raw = await fs.readFile(statePath, 'utf8');
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return createEmptyIndexState();
    throw error;
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    parsed = undefined;
  }

  try {
    if (parsed === undefined) throw new Error('unparseable JSON');
    return parseIndexState(parsed);
  } catch {
    // Safe recovery: quarantine the damaged file and start from empty state.
    const backupPath = `${statePath}.corrupt-${Date.now()}`;
    try {
      await fs.rename(statePath, backupPath);
    } catch {
      // If the backup rename fails (e.g. read-only directory), remove the file so the
      // next run starts clean; losing a corrupt state file is always safe.
      try {
        await fs.unlink(statePath);
      } catch {
        // Nothing more can be done; the caller will see an empty state either way.
      }
    }
    return createEmptyIndexState();
  }
}

/**
 * Persists the index state atomically to `<indexDir>/state.json`.
 * @param indexDir Absolute path to the directory holding `state.json`; created if missing.
 * @param state The state to persist.
 * @returns Resolves when the state is durable.
 * @throws If the directory cannot be created or the write fails.
 * Processing: serializes the state, writes it to `state.json.tmp`, then renames the temp
 * file over the target. The rename is atomic within the same directory, so an interrupted
 * write can never leave a partially-written `state.json` behind.
 */
export async function saveIndexState(indexDir: string, state: IndexState): Promise<void> {
  await fs.mkdir(indexDir, { recursive: true });
  const statePath = path.join(indexDir, INDEX_STATE_FILE_NAME);
  const tempPath = `${statePath}.tmp`;
  await fs.writeFile(tempPath, `${JSON.stringify(state, null, 2)}\n`, 'utf8');
  await fs.rename(tempPath, statePath);
}

/**
 * One scanned file with its content hash, as consumed by `diffScan`.
 */
export type ScannedFileWithHash = {
  /** Repository-relative path using forward slashes as the canonical separator. */
  path: string;
  /** Content hash in `sha256:<hex>` form. */
  hash: string;
  /** File size in bytes; optional, recorded in the state when present. */
  sizeBytes?: number;
};

/**
 * Compares the persisted index state against a fresh scan and classifies every file.
 * @param state The previously persisted state; this function never mutates it or persists
 *   anything — it is a pure comparison producing the diff.
 * @param scanned The freshly scanned files with their content hashes.
 * @returns The file-level diff: added, modified, deleted, renamed, and unchanged paths.
 * Processing: a path present in both sides is unchanged when its hash matches and modified
 * otherwise (content-based, never timestamp-based); state paths missing from the scan are
 * deleted and scan paths missing from the state are added. As a best-effort rename/move
 * heuristic, each deleted path is matched to an added path with an identical hash only when
 * the match is unambiguous on both sides; ambiguous duplicates fall back to delete+add.
 */
export function diffScan(state: IndexState, scanned: ReadonlyArray<ScannedFileWithHash>): IndexDiff {
  const scannedPaths = new Set(scanned.map((file) => file.path));
  const added: string[] = [];
  const modified: string[] = [];
  const deleted: string[] = [];
  const unchanged: string[] = [];

  for (const file of scanned) {
    const record = state.files[file.path];
    if (record === undefined) {
      added.push(file.path);
    } else if (record.hash !== file.hash) {
      modified.push(file.path);
    } else {
      unchanged.push(file.path);
    }
  }
  for (const recordedPath of Object.keys(state.files)) {
    if (!scannedPaths.has(recordedPath)) deleted.push(recordedPath);
  }

  added.sort();
  modified.sort();
  deleted.sort();
  unchanged.sort();

  // Best-effort rename/move detection: match deleted paths to added paths with identical
  // content hashes, but only when the match is unambiguous on both sides. A hash shared by
  // multiple deleted or multiple added paths is ambiguous (e.g. duplicated content), so
  // those fall back to plain delete+add rather than guessing. Matched pairs are removed
  // from `added`/`deleted` so the returned lists are disjoint.
  const deletedByHash = new Map<string, string[]>();
  for (const deletedPath of deleted) {
    const record = state.files[deletedPath];
    if (record === undefined) continue;
    const bucket = deletedByHash.get(record.hash) ?? [];
    bucket.push(deletedPath);
    deletedByHash.set(record.hash, bucket);
  }
  const addedSet = new Set(added);
  const addedByHash = new Map<string, string[]>();
  for (const file of scanned) {
    if (!addedSet.has(file.path)) continue;
    const bucket = addedByHash.get(file.hash) ?? [];
    bucket.push(file.path);
    addedByHash.set(file.hash, bucket);
  }

  const renamed: Array<{ from: string; to: string }> = [];
  const consumedAdded = new Set<string>();
  const consumedDeleted = new Set<string>();
  for (const [hash, deletedCandidates] of deletedByHash) {
    const addedCandidates = addedByHash.get(hash);
    if (addedCandidates === undefined || deletedCandidates.length !== 1 || addedCandidates.length !== 1) continue;
    const from = deletedCandidates[0]!;
    const to = addedCandidates[0]!;
    renamed.push({ from, to });
    consumedAdded.add(to);
    consumedDeleted.add(from);
  }
  renamed.sort((a, b) => (a.from < b.from ? -1 : a.from > b.from ? 1 : 0));

  return {
    added: added.filter((p) => !consumedAdded.has(p)),
    modified,
    deleted: deleted.filter((p) => !consumedDeleted.has(p)),
    renamed,
    unchanged
  };
}

/**
 * Builds the `FileIndexRecord` for one freshly indexed file.
 * @param file The scanned file with its content hash.
 * @param chunkIds Identifiers of the chunks stored for this file.
 * @param lastIndexedAt ISO-8601 timestamp of the indexing run.
 * @returns The record to store in the state, keyed by the file's path.
 */
export function createFileIndexRecord(
  file: ScannedFileWithHash,
  chunkIds: string[],
  lastIndexedAt: string
): FileIndexRecord {
  const record: FileIndexRecord = {
    path: file.path,
    hash: file.hash,
    lastIndexedAt,
    chunkIds: [...chunkIds]
  };
  if (file.sizeBytes !== undefined) record.sizeBytes = file.sizeBytes;
  return record;
}
/**
 * File-backed `IndexStateStore` implementation: persists the state as JSON under
 * `.lclSDE/index/state.json` with atomic writes and corrupt-state recovery.
 *
 * This is the default persistence boundary for incremental indexing; tests (and any
 * alternative backend) can supply their own `IndexStateStore` implementation instead.
 */
export class FileIndexStateStore {
  private readonly directory: string;

  /**
   * @param directory Absolute path to the directory holding `state.json`
   *   (e.g. `<repo>/.lclSDE/index`); created on first save if missing.
   */
  constructor(directory: string) {
    this.directory = directory;
  }

  /**
   * Loads the persisted state, recovering safely from a corrupt or invalid file.
   * @returns The persisted state, or a fresh empty state when nothing valid is stored.
   */
  async load(): Promise<IndexState> {
    return loadIndexState(this.directory);
  }

  /**
   * Persists the state atomically (temp file + rename).
   * @param state The state to persist.
   */
  async save(state: IndexState): Promise<void> {
    await saveIndexState(this.directory, state);
  }
}