/**
 * Repository file discovery and filtering for context indexing.
 *
 * `scanRepository` performs a single recursive walk of a repository and returns only the files
 * eligible for indexing. It is the discovery layer beneath the `RepositoryIndexer` interface
 * (`src/context-manager/interfaces.ts`): chunking/embedding implementations consume its
 * `ScannedFile` results, while all filtering rules live here so they are applied consistently.
 *
 * Filtering pipeline (cheap checks first; file contents are never read during discovery except
 * for the final NUL-byte sniff of otherwise-eligible files):
 *  1. Symbolic links are never followed or traversed (files or directories).
 *  2. The `.lclSDE` context directory is always excluded.
 *  3. Default excluded directories (`node_modules`, `.git`, `dist`, `build`, `coverage`),
 *     configured `exclude` patterns, and caller-supplied `ignoredPaths` prune directories and
 *     exclude matching files (exclude always wins, even when an include pattern would match).
 *  4. Root `.gitignore` rules prune directories and filter files (see `./gitignore.ts`).
 *  5. Sensitive files (`.env*`, private keys, credential files) are always excluded.
 *  6. Known-binary extensions are excluded without reading.
 *  7. Files larger than `maxFileSizeBytes` are excluded (stat only, no content read).
 *  8. When configured `include` patterns are non-empty, only matching files are eligible.
 *  9. A NUL-byte sniff of the first 8 KiB excludes remaining binary files.
 *
 * Config include/exclude patterns use the same semantics as the agent's ignored-path matching
 * (`src/agent.ts` `isIgnored`: case-insensitive, exact path, directory prefix, `.*` suffix),
 * extended with per-segment `*` globbing so patterns like `*.test.ts` work. Gitignore matching
 * stays case-sensitive, per git's default behavior — an intentional, documented divergence.
 */
import fs from 'node:fs/promises';
import path from 'node:path';
import { CONTEXT_DIR_NAME } from '../context.js';
import { createGitignoreMatcher, parseGitignore } from './gitignore.js';
import type { GitignoreMatcher } from './gitignore.js';

/** One repository file selected for indexing by the scanner. */
export type ScannedFile = {
  /** Repository-relative path using forward slashes as the canonical separator. */
  path: string;
  /** Absolute path to the file on disk. */
  absolutePath: string;
  /** File size in bytes, as reported by the filesystem at scan time. */
  sizeBytes: number;
};

/**
 * Pre-resolved scanner settings. Callers compose these with `loadContextConfig`
 * (`src/context-config.ts`); the scanner never reads configuration files itself.
 */
export type ScanOptions = {
  /** Include patterns; when non-empty, only matching files are eligible. Defaults to `[]` (all eligible). */
  include?: string[];
  /** Exclude patterns applied on top of the defaults. Defaults to the standard default excludes. */
  exclude?: string[];
  /** Maximum indexable file size in bytes. Defaults to 1 MiB (1048576). */
  maxFileSizeBytes?: number;
  /** Additional repository-relative patterns to exclude; mirrors the `RepositoryIndexer` option shape. */
  ignoredPaths?: string[];
};

/** Directories excluded by default, mirroring the `indexing.exclude` config defaults. */
const DEFAULT_EXCLUDED_DIRECTORIES: readonly string[] = ['node_modules', '.git', 'dist', 'build', 'coverage'];

/** Default maximum indexable file size in bytes (1 MiB), mirroring the config default. */
const DEFAULT_MAX_FILE_SIZE_BYTES = 1048576;

/**
 * Basename patterns for files that must never be indexed, regardless of configuration.
 * Matched case-insensitively against the file basename with `*` globbing.
 */
const SENSITIVE_FILE_PATTERNS: readonly string[] = [
  '.env',
  '.env.*',
  '*.pem',
  '*.key',
  'id_rsa*',
  '*.p12',
  '*.pfx',
  'credentials',
  '.npmrc',
  '.netrc'
];

/** Extensions known to be binary; files with these extensions are excluded without reading. */
const BINARY_EXTENSIONS: ReadonlySet<string> = new Set([
  '.png', '.jpg', '.jpeg', '.gif', '.bmp', '.ico', '.webp', '.tiff', '.tif',
  '.exe', '.dll', '.so', '.dylib', '.bin', '.obj', '.o', '.a', '.lib', '.class', '.jar', '.pyc', '.wasm', '.node',
  '.zip', '.gz', '.tar', '.7z', '.rar', '.bz2',
  '.pdf', '.mp3', '.mp4', '.avi', '.mov', '.wav', '.flac', '.ogg', '.webm',
  '.woff', '.woff2', '.ttf', '.eot', '.otf',
  '.db', '.sqlite', '.sqlite3'
]);

/** Number of leading bytes read to sniff for NUL bytes in otherwise-eligible files. */
const SNIFF_BYTE_LIMIT = 8192;

/** Internal context threaded through the recursive walk. */
type ScanContext = {
  root: string;
  include: string[];
  exclude: string[];
  maxFileSizeBytes: number;
  gitignore: GitignoreMatcher;
  results: ScannedFile[];
};

/**
 * Normalizes a config pattern to forward slashes, lower case, without a leading `./`.
 * @param pattern Raw pattern as supplied by the caller or configuration.
 * @returns Normalized pattern ready for matching.
 */
function normalizePattern(pattern: string): string {
  return pattern.replaceAll('\\', '/').replace(/^\.\//, '').toLowerCase();
}

/**
 * Builds a case-insensitive regex for one normalized config pattern.
 * @param pattern Normalized pattern (forward slashes, lower case).
 * @returns Regex matching the pattern's path and everything nested beneath it.
 * Processing: escapes regex metacharacters per segment, then treats `*` as a segment-local
 * wildcard; bare patterns (no embedded slash) match at any depth, and an arbitrary nested
 * suffix is allowed so directory patterns also cover their contents.
 */
function configPatternToRegex(pattern: string): RegExp {
  const segments = pattern.split('/');
  const anchored = segments.length > 1;
  const source = segments
    .map((segment) => segment.replace(/[.+^${}()|[\]\\]/g, '\\$&').replaceAll('*', '[^/]*'))
    .join('/');
  return new RegExp(`^(?:${anchored ? '' : '(?:.*/)?'}${source})(?:/.*)?$`);
}

/**
 * Checks a repository-relative path against configured patterns using the agent's
 * ignored-path semantics (`src/agent.ts` `isIgnored`) extended with per-segment `*` globbing.
 * @param relativePath Repository-relative path using forward slashes.
 * @param patterns Configured patterns; empty means nothing matches.
 * @returns `true` when the path matches any pattern.
 * Processing: lowercases both sides; preserves the agent's `.*`-suffix rule (matches the bare
 * name and everything beneath it), then falls back to segment globbing with directory-prefix semantics.
 */
function matchesConfigPattern(relativePath: string, patterns: readonly string[]): boolean {
  if (patterns.length === 0) return false;
  const rel = relativePath.replaceAll('\\', '/').replace(/^\.\//, '').toLowerCase();
  return patterns.some((raw) => {
    const pattern = normalizePattern(raw);
    if (pattern === '') return false;
    if (pattern.endsWith('.*')) return rel === pattern.slice(0, -2) || rel.startsWith(pattern.slice(0, -1));
    return configPatternToRegex(pattern).test(rel);
  });
}

/**
 * Builds a case-insensitive regex for one sensitive-file basename pattern.
 * @param pattern Pattern from `SENSITIVE_FILE_PATTERNS` (lower case).
 * @returns Regex matching the full basename; `*` matches any run of non-slash characters.
 * Processing: escapes regex metacharacters, then replaces `*` with `[^/]*` so patterns like
 * `.env.*` and `id_rsa*` match the bare name and any suffixed variant.
 */
function sensitivePatternToRegex(pattern: string): RegExp {
  const source = pattern.replace(/[.+^${}()|[\]\\]/g, '\\$&').replaceAll('*', '[^/]*');
  return new RegExp(`^(?:${source})$`);
}

/**
 * Determines whether a file basename is sensitive (environment secrets, private keys, credentials).
 * @param basename File name without any directory component.
 * @returns `true` when the file must never be indexed.
 * Processing: matches the lower-cased basename against the conservative `SENSITIVE_FILE_PATTERNS` list.
 */
function isSensitiveFile(basename: string): boolean {
  const name = basename.toLowerCase();
  return SENSITIVE_FILE_PATTERNS.some((pattern) => sensitivePatternToRegex(pattern).test(name));
}

/**
 * Determines whether a file extension is known to be binary.
 * @param basename File name without any directory component.
 * @returns `true` when the extension is in the known-binary set.
 * Processing: compares the lower-cased extension against `BINARY_EXTENSIONS`.
 */
function isBinaryExtension(basename: string): boolean {
  const extension = path.extname(basename).toLowerCase();
  return extension !== '' && BINARY_EXTENSIONS.has(extension);
}

/**
 * Loads the repository root `.gitignore` and builds a matcher.
 * @param root Absolute repository root.
 * @returns Matcher function; always returns `false` when no `.gitignore` exists.
 * Processing: reads the root `.gitignore` (read-only); a missing file is not an error.
 * Nested `.gitignore` files are a documented follow-up; the matcher is structured so that is additive.
 */
async function loadGitignoreMatcher(root: string): Promise<GitignoreMatcher> {
  const gitignorePath = path.join(root, '.gitignore');
  let content = '';
  try {
    content = await fs.readFile(gitignorePath, 'utf8');
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') {
      return createGitignoreMatcher([]);
    }
    throw error;
  }
  return createGitignoreMatcher(parseGitignore(content));
}

/**
 * Reads the first bytes of a file and detects a NUL byte (binary content marker).
 * @param absolutePath Absolute path to the file.
 * @returns `true` when the leading bytes contain a NUL byte.
 * Processing: opens the file, reads at most `SNIFF_BYTE_LIMIT` bytes, and checks for `0x00`;
 * this is the only content read performed during discovery, and only for otherwise-eligible files.
 */
async function hasNulByte(absolutePath: string): Promise<boolean> {
  const handle = await fs.open(absolutePath, 'r');
  try {
    const buffer = Buffer.alloc(SNIFF_BYTE_LIMIT);
    const { bytesRead } = await handle.read(buffer, 0, SNIFF_BYTE_LIMIT, 0);
    return buffer.subarray(0, bytesRead).includes(0);
  } finally {
    await handle.close();
  }
}

/**
 * Determines whether a directory should be pruned from the walk.
 * @param relativePath Repository-relative directory path using forward slashes.
 * @param context Active scan context.
 * @returns `true` when the directory and its contents must be skipped.
 * Processing: always prunes `.lclSDE`; otherwise applies config exclude patterns, caller
 * `ignoredPaths`, and gitignore directory rules.
 */
function shouldSkipDirectory(relativePath: string, context: ScanContext): boolean {
  const name = path.posix.basename(relativePath);
  if (name === CONTEXT_DIR_NAME) return true;
  if (matchesConfigPattern(relativePath, context.exclude)) return true;
  return context.gitignore(relativePath, true);
}

/**
 * Determines whether a file is eligible for indexing.
 * @param absolutePath Absolute path to the file.
 * @param relativePath Repository-relative path using forward slashes.
 * @param context Active scan context.
 * @returns The file size in bytes when the file passes every filter; `null` when it must be skipped.
 * Processing: applies the cheap checks first (configured exclude patterns, sensitive names, binary
 * extensions, size, include patterns, gitignore) and only reads the leading bytes for the NUL sniff
 * when everything else passes.
 */
async function eligibleFileSize(absolutePath: string, relativePath: string, context: ScanContext): Promise<number | null> {
  // Defense in depth: never stat a path that escapes the repository root.
  if (relativePath === '' || relativePath === '..' || relativePath.startsWith(`..${path.sep}`) || path.isAbsolute(relativePath)) {
    return null;
  }
  // Configured exclude patterns (including caller `ignoredPaths`) apply to files as well as
  // directories: exclude always wins, even when an include pattern would match the file.
  if (matchesConfigPattern(relativePath, context.exclude)) return null;
  const basename = path.posix.basename(relativePath);
  if (isSensitiveFile(basename)) return null;
  if (isBinaryExtension(basename)) return null;

  let stats;
  try {
    stats = await fs.stat(absolutePath);
  } catch (error) {
    // A file that vanished mid-scan (or is unreadable) is skipped, not fatal.
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return null;
    throw error;
  }
  if (!stats.isFile()) return null;
  if (stats.size > context.maxFileSizeBytes) return null;

  // Configured include patterns narrow the eligible set; exclude rules still apply on top.
  if (context.include.length > 0 && !matchesConfigPattern(relativePath, context.include)) return null;
  if (context.gitignore(relativePath, false)) return null;

  if (await hasNulByte(absolutePath)) return null;
  return stats.size;
}

/**
 * Recursively walks one directory, collecting eligible files.
 * @param context Active scan context.
 * @param directory Absolute directory to inspect.
 * Processing: skips symbolic links entirely (never followed, never traversed), prunes ignored
 * directories before descending, and sorts entries for deterministic traversal order.
 */
async function walkDirectory(context: ScanContext, directory: string): Promise<void> {
  let entries;
  try {
    entries = await fs.readdir(directory, { withFileTypes: true });
  } catch (error) {
    // A directory removed mid-scan is skipped, not fatal.
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return;
    throw error;
  }
  entries.sort((a, b) => a.name.localeCompare(b.name));
  for (const entry of entries) {
    // Symbolic links are never followed or traversed; this also blocks symlink-based
    // traversal outside the repository root.
    if (entry.isSymbolicLink()) continue;
    const absolute = path.join(directory, entry.name);
    const relative = path.relative(context.root, absolute).replaceAll('\\', '/');
    if (entry.isDirectory()) {
      if (shouldSkipDirectory(relative, context)) continue;
      await walkDirectory(context, absolute);
      continue;
    }
    if (!entry.isFile()) continue; // Skip sockets, FIFOs, and other special files.
    const sizeBytes = await eligibleFileSize(absolute, relative, context);
    if (sizeBytes !== null) {
      context.results.push({ path: relative, absolutePath: absolute, sizeBytes });
    }
  }
}

/**
 * Discovers eligible repository files for context indexing.
 * @param repoPath Path to the repository root; resolved to an absolute path.
 * @param options Pre-resolved scan settings; see `ScanOptions`.
 * @returns Eligible files sorted by forward-slash relative path for determinism; empty when nothing matches.
 * @throws If the repository path does not exist or is not a directory.
 * Processing: validates the root, loads the root `.gitignore`, performs one recursive walk with
 * directory pruning, applies the documented filtering pipeline, and sorts the results by path.
 */
export async function scanRepository(repoPath: string, options: ScanOptions = {}): Promise<ScannedFile[]> {
  const root = path.resolve(repoPath);
  let stats;
  try {
    stats = await fs.stat(root);
  } catch {
    throw new Error(`Repository path does not exist: ${root}`);
  }
  if (!stats.isDirectory()) throw new Error(`Repository path is not a directory: ${root}`);

  const context: ScanContext = {
    root,
    include: options.include ?? [],
    exclude: [...DEFAULT_EXCLUDED_DIRECTORIES, ...(options.exclude ?? []), ...(options.ignoredPaths ?? [])],
    maxFileSizeBytes: options.maxFileSizeBytes ?? DEFAULT_MAX_FILE_SIZE_BYTES,
    gitignore: await loadGitignoreMatcher(root),
    results: []
  };

  await walkDirectory(context, root);
  context.results.sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));
  return context.results;
}
