import fs from 'node:fs/promises';
import path from 'node:path';
import type { ContextConfig } from './types.js';

/**
 * Name of the project-local AI SDE context directory created inside the target repository.
 * The name is fixed so repeated initialization and other tooling can locate it reliably.
 */
export const CONTEXT_DIR_NAME = '.lclSDE';

/**
 * Repository-relative subdirectories of the context directory, using forward slashes
 * as the canonical separator; they are joined with platform separators at use time.
 */
const CONTEXT_SUBDIRECTORIES: string[] = ['index', 'vectors', 'knowledge', 'tasks/history', 'cache'];

/**
 * Deterministic default content written to `.lclSDE/config.json` on first initialization.
 * Existing user configuration is never overwritten. The values mirror the schema defaults
 * in `src/context-config.ts`, so a freshly initialized project loads without validation errors.
 */
const DEFAULT_CONTEXT_CONFIG: ContextConfig = {
  version: 1,
  enabled: true,
  storage: {
    provider: 'lancedb',
    path: '.lclSDE/vectors'
  },
  embeddings: {
    provider: 'ollama',
    model: 'nomic-embed-text',
    baseUrl: 'http://127.0.0.1:11434'
  },
  indexing: {
    include: [],
    exclude: ['node_modules', '.git', 'dist', 'build', 'coverage'],
    maxFileSizeBytes: 1048576
  },
  chunking: {
    maxChars: 1200,
    overlapChars: 200
  },
  retrieval: {
    topK: 10,
    minScore: 0.3
  },
  directories: {
    index: 'index',
    vectors: 'vectors',
    knowledge: 'knowledge',
    tasks: 'tasks',
    tasksHistory: 'tasks/history',
    cache: 'cache'
  }
};

/**
 * Outcome of one context initialization run against a target repository.
 */
export interface ContextInitResult {
  /** Absolute path to the initialized `<repository>/.lclSDE` directory. */
  root: string;
  /** Repository-relative subdirectories that did not exist before this run and were created by it. */
  createdDirectories: string[];
  /** `true` only when `.lclSDE/config.json` was newly written by this run. */
  configCreated: boolean;
  /** `true` only when the repository `.gitignore` was created or appended with the context entry. */
  gitignoreUpdated: boolean;
}

/**
 * Determines whether a resolved path is equal to or nested under a root directory.
 * @param root Absolute root directory.
 * @param candidate Absolute candidate path.
 * @returns `true` when the candidate is contained by the root.
 * Processing: uses `path.relative` and rejects parent traversal or absolute relative results; mirrors the containment check used by the agent file tools.
 */
function isWithin(root: string, candidate: string): boolean {
  const relative = path.relative(root, candidate);
  return relative === '' || (!relative.startsWith(`..${path.sep}`) && relative !== '..' && !path.isAbsolute(relative));
}

/**
 * Resolves a candidate path and enforces containment inside the repository root.
 * @param root Absolute repository root.
 * @param candidate Candidate path, absolute or root-relative.
 * @returns Absolute path guaranteed to be inside the root.
 * @throws If the candidate escapes the repository root.
 * Processing: resolves the candidate against the root, then applies the lexical containment check.
 */
export function resolveInside(root: string, candidate: string): string {
  const full = path.resolve(root, candidate);
  if (!isWithin(root, full)) throw new Error(`Path escapes repository root: ${candidate}`);
  return full;
}

/**
 * Writes the default context configuration when none exists yet.
 * @param contextRoot Absolute path to the `.lclSDE` directory.
 * @returns `true` when the file was newly created by this call; `false` when it already existed.
 * Processing: writes with the exclusive-create flag so pre-existing user configuration is never overwritten.
 */
async function writeDefaultConfig(contextRoot: string): Promise<boolean> {
  const configPath = path.join(contextRoot, 'config.json');
  try {
    await fs.writeFile(configPath, `${JSON.stringify(DEFAULT_CONTEXT_CONFIG, null, 2)}\n`, { flag: 'wx' });
    return true;
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'EEXIST') return false;
    throw error;
  }
}

/**
 * Ensures the repository `.gitignore` contains an entry for the context directory.
 * @param root Absolute repository root.
 * @returns `true` when the file was created or appended; `false` when an equivalent entry already existed.
 * Processing: reads the existing file when present, compares trimmed lines with separators normalized to `/`,
 * and appends the entry only when missing; existing lines are never rewritten or reordered.
 */
async function ensureGitignoreEntry(root: string): Promise<boolean> {
  const gitignorePath = path.join(root, '.gitignore');
  const entry = `${CONTEXT_DIR_NAME}/`;
  let existing = '';
  try {
    existing = await fs.readFile(gitignorePath, 'utf8');
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error;
    await fs.writeFile(gitignorePath, `${entry}\n`, { flag: 'wx' });
    return true;
  }
  const hasEntry = existing
    .split(/\r?\n/)
    .map((line) => line.trim().replaceAll('\\', '/'))
    .some((line) => line === entry || line === CONTEXT_DIR_NAME);
  if (hasEntry) return false;
  const needsLeadingNewline = existing.length > 0 && !existing.endsWith('\n');
  await fs.appendFile(gitignorePath, `${needsLeadingNewline ? '\n' : ''}${entry}\n`);
  return true;
}

/**
 * Initializes the project-local AI SDE context directory inside a target repository.
 * @param repoPath Path to the target repository; resolved to an absolute path.
 * @returns The context root path, the subdirectories newly created by this run, and whether the default config or `.gitignore` were touched.
 * @throws If the repository path does not exist, is not a directory, or a resolved path would escape the repository root.
 * Processing: verifies the repository directory, creates the required subdirectories idempotently,
 * writes the default `config.json` only when absent, and appends the context entry to `.gitignore` only when missing.
 */
export async function initializeContext(repoPath: string): Promise<ContextInitResult> {
  const root = path.resolve(repoPath);
  let stats;
  try {
    stats = await fs.stat(root);
  } catch {
    throw new Error(`Repository path does not exist: ${root}`);
  }
  if (!stats.isDirectory()) throw new Error(`Repository path is not a directory: ${root}`);

  const contextRoot = resolveInside(root, path.join(root, CONTEXT_DIR_NAME));
  const createdDirectories: string[] = [];
  for (const relative of CONTEXT_SUBDIRECTORIES) {
    const directory = resolveInside(root, path.join(contextRoot, ...relative.split('/')));
    let exists = true;
    try {
      const directoryStats = await fs.stat(directory);
      exists = directoryStats.isDirectory();
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error;
      exists = false;
    }
    await fs.mkdir(directory, { recursive: true });
    if (!exists) createdDirectories.push(relative);
  }

  const configCreated = await writeDefaultConfig(contextRoot);
  const gitignoreUpdated = await ensureGitignoreEntry(root);
  return { root: contextRoot, createdDirectories, configCreated, gitignoreUpdated };
}
