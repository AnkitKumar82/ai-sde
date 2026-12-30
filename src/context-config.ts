import fs from 'node:fs/promises';
import path from 'node:path';
import { z } from 'zod';
import { CONTEXT_DIR_NAME, resolveInside } from './context.js';
import type { ContextConfig } from './types.js';

/**
 * Configuration schema versions this CLI can load from `.lclSDE/config.json`.
 * The list is data-driven: a future schema version adds a new entry here (and a matching
 * schema if its shape changes), so version support is extended without rewriting the loader.
 */
export const SUPPORTED_CONTEXT_CONFIG_VERSIONS: readonly number[] = [1];

/** Default embedding provider identifier used when `.lclSDE/config.json` omits `embeddings.provider`. */
export const DEFAULT_EMBEDDING_PROVIDER = 'ollama';
/** Default embedding model name/tag used when `.lclSDE/config.json` omits `embeddings.model`. */
export const DEFAULT_EMBEDDING_MODEL = 'nomic-embed-text';
/** Default Ollama server base URL used when `.lclSDE/config.json` omits `embeddings.baseUrl`. */
export const DEFAULT_EMBEDDING_BASE_URL = 'http://127.0.0.1:11434';
/** Default vector storage backend identifier used when `.lclSDE/config.json` omits `storage.provider`. */
export const DEFAULT_VECTOR_STORE_PROVIDER = 'lancedb';
/** Default repository-relative location of the vector store database files. */
export const DEFAULT_STORAGE_PATH = '.lclSDE/vectors';

/**
 * Zod schema for the project-local `.lclSDE/config.json` file. Every optional setting has a
 * built-in default, so a minimal file (or no file at all) resolves to a complete configuration.
 * The top-level object is strict so unknown keys are rejected with an actionable error naming
 * the offending path, matching the strict-metadata style of `loadStagePrompt` (`src/config.ts`).
 */
const contextConfigSchema = z.object({
  version: z.number().int().positive(),
  enabled: z.boolean().default(true),
  storage: z.object({
    provider: z.string().min(1).default(DEFAULT_VECTOR_STORE_PROVIDER),
    path: z.string().min(1).default(DEFAULT_STORAGE_PATH)
  }).default({}),
  embeddings: z.object({
    provider: z.string().min(1).default(DEFAULT_EMBEDDING_PROVIDER),
    model: z.string().min(1).default(DEFAULT_EMBEDDING_MODEL),
    baseUrl: z.string().url().default(DEFAULT_EMBEDDING_BASE_URL),
    /** Optional per-request timeout in milliseconds; validated here so invalid values fail fast at load time. */
    timeoutMs: z.number().int().min(1000).optional(),
    /** Optional expected vector length; when set, vectors with a different length are rejected. */
    dimensions: z.number().int().positive().optional()
  }).default({}),
  indexing: z.object({
    include: z.array(z.string()).default([]),
    exclude: z.array(z.string()).default(['node_modules', '.git', 'dist', 'build', 'coverage']),
    maxFileSizeBytes: z.number().int().positive().default(1048576)
  }).default({}),
  chunking: z.object({
    maxChars: z.number().int().positive().default(1200),
    overlapChars: z.number().int().nonnegative().default(200)
  }).refine((chunking) => chunking.overlapChars < chunking.maxChars, {
    message: 'chunking.overlapChars must be less than chunking.maxChars'
  }).default({}),
  retrieval: z.object({
    topK: z.number().int().positive().default(10),
    minScore: z.number().min(0).max(1).default(0.3)
  }).default({}),
  /** Legacy layout block written by `initializeContext`; optional so user files without it remain valid. */
  directories: z.object({
    index: z.string().min(1),
    vectors: z.string().min(1),
    knowledge: z.string().min(1),
    tasks: z.string().min(1),
    tasksHistory: z.string().min(1),
    cache: z.string().min(1)
  }).optional()
}).strict();

/**
 * Loads and validates the project-local context configuration from `<repo>/.lclSDE/config.json`.
 * @param repoPath Path to the target repository root; resolved to an absolute path.
 * @returns The fully resolved configuration with defaults applied to every omitted setting.
 * @throws If the file contains malformed JSON, fails schema validation, declares an unsupported
 *   configuration version, or points `storage.path` outside the repository root.
 * Processing: reads the file (read-only — it never writes or modifies anything on disk), returns
 * the fully defaulted configuration when the file is absent, checks the declared version against
 * `SUPPORTED_CONTEXT_CONFIG_VERSIONS` before field validation, validates with the zod schema, and
 * enforces repository containment for `storage.path` using the same lexical check as the context
 * initializer. Invalid input always produces an error naming the file and the offending value/path.
 */
export async function loadContextConfig(repoPath: string): Promise<ContextConfig> {
  const root = path.resolve(repoPath);
  const configPath = path.join(root, CONTEXT_DIR_NAME, 'config.json');

  let raw: string;
  try {
    raw = await fs.readFile(configPath, 'utf8');
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') {
      // A missing file is not an error: resolve the complete default configuration without writing anything.
      return contextConfigSchema.parse({ version: 1 }) as ContextConfig;
    }
    throw error;
  }

  let parsedJson: unknown;
  try {
    parsedJson = JSON.parse(raw);
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    throw new Error(`Invalid JSON in context configuration ${configPath}: ${detail}`);
  }

  // Check the declared version before field validation so an unsupported schema version produces
  // a dedicated, actionable error instead of a cascade of field-level failures.
  if (typeof parsedJson === 'object' && parsedJson !== null && 'version' in parsedJson) {
    const version = (parsedJson as { version: unknown }).version;
    if (typeof version === 'number' && !SUPPORTED_CONTEXT_CONFIG_VERSIONS.includes(version)) {
      throw new Error(
        `Unsupported context configuration version: ${version}; supported versions: ${SUPPORTED_CONTEXT_CONFIG_VERSIONS.join(', ')}.`
      );
    }
  }

  const result = contextConfigSchema.safeParse(parsedJson);
  if (!result.success) {
    const details = result.error.issues
      .map((issue: { path: (string | number)[]; message: string }) => `${issue.path.join('.') || '(root)'}: ${issue.message}`)
      .join('; ');
    throw new Error(`Invalid context configuration in ${configPath}: ${details}`);
  }
  // The schema output type has every defaulted section populated; access it through this
  // binding before widening to the public `ContextConfig` type (whose sections are optional).
  const resolved = result.data;

  // Enforce repository containment for the configured storage location; normalize Windows
  // separators first because the repository's canonical path separator is `/`.
  const storagePath = resolved.storage.path.replaceAll('\\', '/');
  try {
    resolveInside(root, storagePath);
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    throw new Error(`Invalid context configuration in ${configPath}: storage.path: ${detail}`);
  }

  return resolved as ContextConfig;
}
