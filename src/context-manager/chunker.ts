/**
 * Text-based document chunker: converts one scanned repository file into the chunks that
 * are embedded and stored by the Context Manager.
 *
 * `TextChunker` implements the `ChunkFileFn` injection point of `IncrementalIndexer`
 * (`src/context-manager/incremental.ts`), so it plugs into the incremental indexer with no
 * changes there. Chunking is deliberately independent of embedding generation: the chunker
 * never imports an embedding provider, and the indexer never imports a chunker — both
 * communicate only through the shared `Chunk` shape (`src/context-manager/types.ts`).
 *
 * Strategy (text-based; AST-based chunking is a separate follow-up):
 *  - Content is split on line boundaries (`/\r?\n/`, so CRLF files keep accurate line
 *    numbers); whole lines are packed into a chunk until `maxChars` would be exceeded.
 *  - Lines longer than `maxChars` are hard-split so the configured size limit is always
 *    respected; hard-split pieces never carry overlap.
 *  - Consecutive chunks overlap by repeating the trailing lines of the previous chunk
 *    (line-granular, capped by `overlapChars`). Overlap is best-effort: when the carried
 *    lines plus the next line would exceed `maxChars`, the carry is dropped so the size
 *    limit always wins.
 *  - Markdown ATX headings (`#` through `######`) act as soft section boundaries: a heading
 *    starts a new chunk once the current chunk is at least half full.
 *  - Empty or whitespace-only files produce zero chunks.
 *
 * Chunk metadata:
 *  - `id`: `chunk_<sha256-hex(16)>` derived from the file path, line range, in-document
 *    order, and text — deterministic across runs and machines, changing only when the
 *    chunk's content or position changes.
 *  - `documentId`: the file's forward-slash repository-relative path, which is the
 *    identifier `DefaultContextManager` deletes stale chunks by
 *    (`IncrementalIndexResult.deletedDocumentIds`).
 *  - `filePath`, `language`, `type`: source-traceability metadata; `language` and `type`
 *    are derived from the file extension (unknown extensions fall back to `text`).
 */
import { createHash } from 'node:crypto';
import path from 'node:path';
import type { Chunk } from './types.js';
import type { ScannedFile } from './scanner.js';
import type { ChunkFileFn } from './incremental.js';

/** Default maximum number of characters per chunk; mirrors the `chunking.maxChars` config default. */
export const DEFAULT_CHUNK_MAX_CHARS = 1200;

/** Default maximum number of overlap characters repeated between consecutive chunks; mirrors the `chunking.overlapChars` config default. */
export const DEFAULT_CHUNK_OVERLAP_CHARS = 200;

/** Tunable chunking settings; every field has a built-in default. */
export type ChunkingOptions = {
  /** Maximum number of characters in one chunk; must be a positive integer. Defaults to 1200. */
  maxChars?: number;
  /** Maximum number of characters repeated from the previous chunk at the head of the next one; must be a non-negative integer less than `maxChars`. Defaults to 200. */
  overlapChars?: number;
};

/** Broad document classification derived from the file extension. */
export type DocumentType = 'source' | 'markdown' | 'data' | 'text';

/** Extension-derived metadata for one file: the language identifier and the broad document type. */
type ExtensionMetadata = { language: string; type: DocumentType };

/**
 * Extension → metadata table covering the file types the issue requires (TypeScript,
 * JavaScript, Markdown, JSON, YAML) plus common source, data, and markup formats.
 * Unknown extensions fall back to `{ language: 'text', type: 'text' }`.
 */
const EXTENSION_METADATA: Readonly<Record<string, ExtensionMetadata>> = {
  '.ts': { language: 'typescript', type: 'source' },
  '.tsx': { language: 'typescript', type: 'source' },
  '.mts': { language: 'typescript', type: 'source' },
  '.cts': { language: 'typescript', type: 'source' },
  '.js': { language: 'javascript', type: 'source' },
  '.jsx': { language: 'javascript', type: 'source' },
  '.mjs': { language: 'javascript', type: 'source' },
  '.cjs': { language: 'javascript', type: 'source' },
  '.md': { language: 'markdown', type: 'markdown' },
  '.markdown': { language: 'markdown', type: 'markdown' },
  '.json': { language: 'json', type: 'data' },
  '.jsonc': { language: 'json', type: 'data' },
  '.yaml': { language: 'yaml', type: 'data' },
  '.yml': { language: 'yaml', type: 'data' },
  '.py': { language: 'python', type: 'source' },
  '.go': { language: 'go', type: 'source' },
  '.rs': { language: 'rust', type: 'source' },
  '.java': { language: 'java', type: 'source' },
  '.rb': { language: 'ruby', type: 'source' },
  '.php': { language: 'php', type: 'source' },
  '.c': { language: 'c', type: 'source' },
  '.h': { language: 'c', type: 'source' },
  '.cpp': { language: 'cpp', type: 'source' },
  '.cc': { language: 'cpp', type: 'source' },
  '.cxx': { language: 'cpp', type: 'source' },
  '.cs': { language: 'csharp', type: 'source' },
  '.sh': { language: 'shell', type: 'source' },
  '.bash': { language: 'shell', type: 'source' },
  '.zsh': { language: 'shell', type: 'source' },
  '.sql': { language: 'sql', type: 'source' },
  '.toml': { language: 'toml', type: 'data' },
  '.xml': { language: 'xml', type: 'data' },
  '.html': { language: 'html', type: 'source' },
  '.css': { language: 'css', type: 'source' },
  '.scss': { language: 'scss', type: 'source' },
  '.txt': { language: 'text', type: 'text' }
};

/** Fallback metadata for extensions that are not in the table (unsupported file types). */
const FALLBACK_METADATA: ExtensionMetadata = { language: 'text', type: 'text' };

/** Matches an ATX Markdown heading line (`#` through `######`, followed by whitespace or end of line). */
const ATX_HEADING_PATTERN = /^#{1,6}(?:\s|$)/;

/**
 * Resolves the language identifier for a file path.
 * @param filePath Repository-relative or absolute file path.
 * @returns The language identifier for the extension (e.g. `typescript`), or `text` for unknown extensions.
 */
export function languageForPath(filePath: string): string {
  return metadataForPath(filePath).language;
}

/**
 * Resolves the broad document type for a file path.
 * @param filePath Repository-relative or absolute file path.
 * @returns `source`, `markdown`, `data`, or `text` for unknown extensions.
 */
export function documentTypeForPath(filePath: string): DocumentType {
  return metadataForPath(filePath).type;
}

/**
 * Looks up the extension-derived metadata for one file path.
 * @param filePath Repository-relative or absolute file path.
 * @returns The metadata record for the lower-cased extension, or the `text` fallback.
 */
function metadataForPath(filePath: string): ExtensionMetadata {
  const extension = path.extname(filePath).toLowerCase();
  return EXTENSION_METADATA[extension] ?? FALLBACK_METADATA;
}

/**
 * Text-based document chunker with configurable size and overlap.
 *
 * The chunker is stateless with respect to files: every call to `chunkFile` produces the
 * complete, ordered chunk list for one file, so it can be used with any `ChunkFileFn`
 * consumer (including `IncrementalIndexer`) without side effects.
 */
export class TextChunker {
  private readonly maxChars: number;
  private readonly overlapChars: number;

  /**
   * @param options Chunk size and overlap settings; see `ChunkingOptions`.
   * @throws If `maxChars` is not a positive integer, `overlapChars` is not a non-negative
   *   integer, or `overlapChars >= maxChars`; the error names the offending value.
   */
  constructor(options: ChunkingOptions = {}) {
    const maxChars = options.maxChars ?? DEFAULT_CHUNK_MAX_CHARS;
    const overlapChars = options.overlapChars ?? DEFAULT_CHUNK_OVERLAP_CHARS;
    if (!Number.isInteger(maxChars) || maxChars <= 0) {
      throw new Error(`Invalid chunking setting maxChars: ${String(options.maxChars)}; expected a positive integer.`);
    }
    if (!Number.isInteger(overlapChars) || overlapChars < 0) {
      throw new Error(`Invalid chunking setting overlapChars: ${String(options.overlapChars)}; expected a non-negative integer.`);
    }
    if (overlapChars >= maxChars) {
      throw new Error(`Invalid chunking settings: overlapChars (${overlapChars}) must be less than maxChars (${maxChars}).`);
    }
    this.maxChars = maxChars;
    this.overlapChars = overlapChars;
  }

  /**
   * Chunking entry point matching `ChunkFileFn`; bound so it can be passed directly to
   * `IncrementalIndexer` (`new IncrementalIndexer({ chunkFile: chunker.chunkFile })`).
   */
  readonly chunkFile: ChunkFileFn = (file, content) => this.chunkContent(file, content);

  /**
   * Splits one file's content into chunks.
   * @param file The scanned file being chunked; its forward-slash path becomes every
   *   chunk's `documentId` and `filePath`.
   * @param content The file's full text content.
   * @returns The file's chunks in document order; empty for empty or whitespace-only content.
   * Processing: splits on line boundaries, packs whole lines up to `maxChars`, hard-splits
   * over-long lines, starts a new chunk at Markdown ATX headings once the current chunk is
   * at least half full, and repeats trailing lines of each chunk as the next chunk's overlap.
   */
  private chunkContent(file: ScannedFile, content: string): Chunk[] {
    // Empty or whitespace-only files produce zero chunks (documented behavior).
    if (content.trim() === '') return [];

    const lines = content.split(/\r?\n/);
    // A trailing newline produces a final empty element that is not a real line.
    if (lines.length > 0 && lines[lines.length - 1] === '') lines.pop();

    const metadata = metadataForPath(file.path);
    const isMarkdown = metadata.type === 'markdown';
    const chunks: Chunk[] = [];

    // Lines of the chunk currently being assembled, plus its 1-based first line number and
    // joined-text character count (used for the size limit and the heading boundary).
    let current: string[] = [];
    let currentChars = 0;
    let currentStartLine = 1;

    /** Emits the assembled chunk and carries its trailing lines over as the next chunk's overlap. */
    const flush = (): void => {
      if (current.length === 0) return;
      const startLine = currentStartLine;
      chunks.push(this.makeChunk(file, current.join('\n'), startLine, startLine + current.length - 1, metadata, chunks.length));
      const overlapCount = this.overlapLineCount(current);
      const firstOverlap = current.length - overlapCount;
      current = current.slice(firstOverlap);
      currentStartLine = startLine + firstOverlap;
      currentChars = current.reduce((sum, line) => sum + line.length, 0) + Math.max(0, current.length - 1);
    };

    for (let index = 0; index < lines.length; index++) {
      const line = lines[index]!;
      const lineNumber = index + 1;

      // Lines longer than the size limit are hard-split so every chunk respects `maxChars`.
      if (line.length > this.maxChars) {
        flush();
        // Hard-split pieces are not line-granular, so they never carry overlap.
        current = [];
        currentChars = 0;
        currentStartLine = lineNumber;
        for (let start = 0; start < line.length; start += this.maxChars) {
          const piece = line.slice(start, start + this.maxChars);
          chunks.push(this.makeChunk(file, piece, lineNumber, lineNumber, metadata, chunks.length));
        }
        continue;
      }

      // Markdown ATX headings are soft section boundaries: a heading starts a new chunk once
      // the current chunk is at least half full.
      const headingBoundary = isMarkdown && current.length > 0 && currentChars >= this.maxChars / 2 && ATX_HEADING_PATTERN.test(line);
      const wouldOverflow = currentChars + line.length + (current.length > 0 ? 1 : 0) > this.maxChars;
      if (headingBoundary || wouldOverflow) {
        flush();
        // Overlap is best-effort: when the carried lines plus this line would exceed the size
        // limit, drop the carry so the configured limit always wins.
        if (currentChars + line.length + 1 > this.maxChars) {
          current = [];
          currentChars = 0;
          currentStartLine = lineNumber;
        }
      }

      current.push(line);
      currentChars += line.length + (current.length > 1 ? 1 : 0);
    }
    flush();

    return chunks;
  }

  /**
   * Builds one `Chunk` with stable, content-derived metadata.
   * @param file The scanned file the chunk was derived from.
   * @param text The chunk text.
   * @param startLine 1-based inclusive first source line of the chunk.
   * @param endLine 1-based inclusive last source line of the chunk.
   * @param metadata Extension-derived language and document type for the file.
   * @param order Zero-based position of the chunk within its document.
   * @returns The assembled chunk; `documentId` and `filePath` are the file's forward-slash path.
   */
  private makeChunk(file: ScannedFile, text: string, startLine: number, endLine: number, metadata: ExtensionMetadata, order: number): Chunk {
    return {
      id: this.chunkId(file.path, startLine, endLine, order, text),
      documentId: file.path,
      text,
      order,
      startLine,
      endLine,
      filePath: file.path,
      language: metadata.language,
      type: metadata.type
    };
  }

  /**
   * Computes a chunk's stable identifier: `chunk_<sha256-hex(16)>` over the file path,
   * line range, in-document order, and text. Deterministic across runs and machines;
   * changes only when the chunk's content or position changes.
   * @param filePath Repository-relative path using forward slashes.
   * @param startLine 1-based inclusive first source line.
   * @param endLine 1-based inclusive last source line.
   * @param order Zero-based position of the chunk within its document.
   * @param text The chunk text.
   * @returns The stable chunk identifier.
   */
  private chunkId(filePath: string, startLine: number, endLine: number, order: number, text: string): string {
    const digest = createHash('sha256').update(`${filePath}:${startLine}:${endLine}:${order}:${text}`).digest('hex');
    return `chunk_${digest.slice(0, 16)}`;
  }

  /**
   * Counts the trailing lines of a flushed chunk that fit within the overlap budget.
   * @param lines The lines of the chunk that was just flushed.
   * @returns The number of trailing lines to repeat at the head of the next chunk; 0 when
   *   overlap is disabled or the first trailing line alone exceeds the budget.
   * Processing: walks the lines backwards, accumulating the joined-text length (lines plus
   * the newline separators between them) until the budget would be exceeded.
   */
  private overlapLineCount(lines: readonly string[]): number {
    if (this.overlapChars === 0 || lines.length === 0) return 0;
    let count = 0;
    let chars = 0; // Length of the joined overlap text so far.
    for (let index = lines.length - 1; index >= 0; index--) {
      const next = chars === 0 ? lines[index]!.length : chars + 1 + lines[index]!.length;
      if (next > this.overlapChars) break;
      chars = next;
      count++;
    }
    return count;
  }
}