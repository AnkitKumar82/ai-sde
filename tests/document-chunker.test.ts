/**
 * Tests for text-based repository document parsing and chunking
 * (`src/context-manager/chunker.ts`, plus the `chunking` config block in
 * `src/context-config.ts` and the incremental wiring in `src/context-manager/incremental.ts`).
 *
 * Issue #8 validation requirements covered here:
 * - Small files (single chunk; source references preserved).
 * - Large files (split into multiple chunks; every chunk respects the configured size limit).
 * - Empty files (zero chunks; whitespace-only files likewise).
 * - Markdown documents (ATX headings act as logical section boundaries).
 * - Source code files (TypeScript, JavaScript, JSON, YAML, and common source extensions
 *   carry the right `language`/`type` metadata; unknown extensions fall back to `text`).
 * - Chunk boundaries (over-long lines are hard-split so the size limit always wins).
 * - Overlapping chunks (consecutive chunks share trailing lines; overlap can be disabled).
 * - Line number accuracy (`startLine`/`endLine` match the actual source lines).
 * - Stable chunk identifiers (deterministic across instances; change only when content or
 *   position changes).
 * - Configurable chunk size and overlap (constructor validation with actionable errors).
 * - Chunking is independent of embedding generation (chunk identifiers do not depend on the
 *   embedding provider; the chunker plugs into `IncrementalIndexer` unchanged).
 * - Integration: `TextChunker` → `IncrementalIndexer` → `DefaultContextManager`, including the
 *   delete-by-`documentId` flow (`chunk.documentId === file.path`).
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
  TextChunker,
  DEFAULT_CHUNK_MAX_CHARS,
  DEFAULT_CHUNK_OVERLAP_CHARS,
  languageForPath,
  documentTypeForPath
} from '../src/context-manager/chunker.js';
import type { ChunkingOptions } from '../src/context-manager/chunker.js';
import { IncrementalIndexer } from '../src/context-manager/incremental.js';
import { FileIndexStateStore, resolveIndexStateDirectory } from '../src/context-manager/index-state.js';
import { createContextManager } from '../src/context-manager/index.js';
import type { ContextManagerDependencies } from '../src/context-manager/manager.js';
import type { Chunk } from '../src/context-manager/types.js';
import type { ScannedFile } from '../src/context-manager/scanner.js';
import type { EmbeddingProvider } from '../src/context-manager/interfaces.js';
import {
  FakeEmbeddingProvider,
  FakeBuilder,
  InMemoryVectorStore,
  PipelineRetriever,
  defaultHashVector,
  lengthBasedVector
} from './context-manager-mocks.js';

/** Creates a fresh temporary directory to act as a target repository, cleaned up after `run` finishes. */
async function withTempRepo(run: (repo: string) => Promise<void>): Promise<void> {
  const repo = await fs.promises.mkdtemp(path.join(os.tmpdir(), 'lclsde-chunker-test-'));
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

/** Builds a `ScannedFile` descriptor for the chunker's unit tests (path uses forward slashes). */
function scannedFile(relativePath: string, content: string): ScannedFile {
  return {
    path: relativePath,
    absolutePath: path.resolve(relativePath),
    sizeBytes: content.length
  };
}

/** Generates `count` distinct lines of the form `line-000`, `line-001`, ... (zero-padded to `width`). */
function makeLines(count: number, width = 3): string[] {
  return Array.from({ length: count }, (_, i) => `line-${String(i).padStart(width, '0')}`);
}

/** Joins lines with `\n` and appends a trailing newline (the common file shape). */
function fileContent(lines: readonly string[]): string {
  return lines.join('\n') + '\n';
}

/** A `VectorStore` mock that additionally records every `delete` call, in order. */
class RecordingVectorStore extends InMemoryVectorStore {
  readonly deleted: string[] = [];
  override async delete(documentId: string): Promise<void> {
    this.deleted.push(documentId);
    await super.delete(documentId);
  }
}

describe('TextChunker — small files', () => {
  test('a small TypeScript file becomes a single chunk with full source references', () => {
    const content = 'export const answer = 42;\nexport const question = 6;\n';
    const chunks = new TextChunker().chunkFile(scannedFile('src/app.ts', content), content);

    assert.equal(chunks.length, 1);
    const chunk = chunks[0]!;
    // Source traceability: documentId and filePath are the file's forward-slash path.
    assert.equal(chunk.documentId, 'src/app.ts');
    assert.equal(chunk.filePath, 'src/app.ts');
    // Language/type metadata derived from the extension.
    assert.equal(chunk.language, 'typescript');
    assert.equal(chunk.type, 'source');
    // Position metadata: order 0, full-file line range.
    assert.equal(chunk.order, 0);
    assert.equal(chunk.startLine, 1);
    assert.equal(chunk.endLine, 2);
    // The chunk text is the file content (trailing newline is not a real line).
    assert.equal(chunk.text, 'export const answer = 42;\nexport const question = 6;');
    // Stable identifier format: chunk_<16 hex chars>.
    assert.match(chunk.id, /^chunk_[0-9a-f]{16}$/);
  });

  test('a small file without a trailing newline produces the same single chunk', () => {
    const content = 'export const answer = 42;\nexport const question = 6;';
    const chunks = new TextChunker().chunkFile(scannedFile('src/app.ts', content), content);

    assert.equal(chunks.length, 1);
    assert.equal(chunks[0]!.endLine, 2);
    assert.equal(chunks[0]!.text, content);
  });

  test('CRLF line endings produce the same line numbers as LF', () => {
    const lf = 'one\ntwo\nthree\n';
    const crlf = 'one\r\ntwo\r\nthree\r\n';
    const lfChunks = new TextChunker().chunkFile(scannedFile('src/a.txt', lf), lf);
    const crlfChunks = new TextChunker().chunkFile(scannedFile('src/a.txt', crlf), crlf);

    assert.equal(crlfChunks.length, lfChunks.length);
    assert.deepEqual(
      crlfChunks.map((chunk) => [chunk.startLine, chunk.endLine]),
      lfChunks.map((chunk) => [chunk.startLine, chunk.endLine])
    );
    // The chunk text uses normalized `\n` separators (no stray carriage returns).
    assert.equal(crlfChunks[0]!.text, 'one\ntwo\nthree');
  });
});

describe('TextChunker — large files', () => {
  test('a large file is split into multiple chunks that each respect the size limit', () => {
    const lines = makeLines(200);
    const content = fileContent(lines);
    const maxChars = 200;
    const chunks = new TextChunker({ maxChars, overlapChars: 0 }).chunkFile(
      scannedFile('src/big.ts', content),
      content
    );

    assert.ok(chunks.length > 1, 'expected the large file to be split into multiple chunks');
    // Every chunk respects the configured character limit.
    for (const chunk of chunks) {
      assert.ok(chunk.text.length <= maxChars, `chunk ${chunk.order} exceeds maxChars`);
    }
    // Orders are sequential from 0.
    assert.deepEqual(chunks.map((chunk) => chunk.order), chunks.map((_, index) => index));
    // With overlap disabled, line ranges are contiguous and cover the whole file exactly.
    assert.equal(chunks[0]!.startLine, 1);
    assert.equal(chunks[chunks.length - 1]!.endLine, lines.length);
    for (let i = 1; i < chunks.length; i++) {
      assert.equal(chunks[i]!.startLine, chunks[i - 1]!.endLine! + 1);
    }
    // Line-granular chunks reproduce their source line range exactly.
    const sourceLines = content.split('\n');
    for (const chunk of chunks) {
      assert.equal(chunk.text, sourceLines.slice(chunk.startLine! - 1, chunk.endLine!).join('\n'));
    }
  });

  test('a single over-long line is hard-split so every chunk respects maxChars', () => {
    const longLine = Array.from({ length: 250 }, (_, i) => String.fromCharCode(97 + (i % 26))).join('');
    assert.equal(longLine.length, 250);
    const maxChars = 100;
    const chunks = new TextChunker({ maxChars, overlapChars: 50 }).chunkFile(
      scannedFile('src/long.ts', longLine),
      longLine
    );

    // ceil(250 / 100) = 3 pieces; hard-split pieces never carry overlap, so the count is exact.
    assert.equal(chunks.length, 3);
    assert.deepEqual(chunks.map((chunk) => chunk.text.length), [100, 100, 50]);
    // All pieces belong to source line 1.
    for (const chunk of chunks) {
      assert.equal(chunk.startLine, 1);
      assert.equal(chunk.endLine, 1);
    }
    // The pieces reassemble into the original line.
    assert.equal(chunks.map((chunk) => chunk.text).join(''), longLine);
  });
});

describe('TextChunker — empty files', () => {
  test('an empty file produces zero chunks', () => {
    const chunks = new TextChunker().chunkFile(scannedFile('src/empty.ts', ''), '');
    assert.deepEqual(chunks, []);
  });

  test('a whitespace-only file produces zero chunks', () => {
    const content = '   \n\t\n  \n';
    const chunks = new TextChunker().chunkFile(scannedFile('src/empty.ts', content), content);
    assert.deepEqual(chunks, []);
  });

  test('a file containing only newlines produces zero chunks', () => {
    const content = '\n\n\n';
    const chunks = new TextChunker().chunkFile(scannedFile('src/empty.ts', content), content);
    assert.deepEqual(chunks, []);
  });
});

describe('TextChunker — markdown documents', () => {
  test('markdown files carry markdown language/type metadata', () => {
    const content = '# Title\n\nSome text.\n';
    const chunks = new TextChunker().chunkFile(scannedFile('docs/readme.md', content), content);

    assert.equal(chunks.length, 1);
    assert.equal(chunks[0]!.language, 'markdown');
    assert.equal(chunks[0]!.type, 'markdown');
  });

  test('ATX headings start new chunks once the current chunk is at least half full', () => {
    const content = [
      '# Title',
      'filler line one',
      'filler line two',
      '## Section A',
      'filler line three',
      'filler line four',
      '## Section B',
      'filler line five'
    ].join('\n') + '\n';
    const chunks = new TextChunker({ maxChars: 60, overlapChars: 0 }).chunkFile(
      scannedFile('docs/readme.md', content),
      content
    );

    // Every chunk respects the configured limit.
    for (const chunk of chunks) {
      assert.ok(chunk.text.length <= 60, `chunk ${chunk.order} exceeds maxChars`);
    }
    // Logical sections are preserved: each H2 heading starts its own chunk.
    const startsWithSectionA = chunks.some((chunk) => chunk.text.startsWith('## Section A'));
    const startsWithSectionB = chunks.some((chunk) => chunk.text.startsWith('## Section B'));
    assert.ok(startsWithSectionA, 'expected a chunk to start at the "## Section A" heading');
    assert.ok(startsWithSectionB, 'expected a chunk to start at the "## Section B" heading');
    // The document title chunk starts at line 1.
    assert.equal(chunks[0]!.startLine, 1);
    assert.ok(chunks[0]!.text.startsWith('# Title'));
  });
});

describe('TextChunker — source code files and metadata', () => {
  test('supported extensions map to the expected language and document type', () => {
    const expectations: Array<[string, string, string]> = [
      ['src/a.ts', 'typescript', 'source'],
      ['src/a.tsx', 'typescript', 'source'],
      ['src/a.mts', 'typescript', 'source'],
      ['src/a.js', 'javascript', 'source'],
      ['src/a.jsx', 'javascript', 'source'],
      ['src/a.mjs', 'javascript', 'source'],
      ['src/a.cjs', 'javascript', 'source'],
      ['docs/a.md', 'markdown', 'markdown'],
      ['docs/a.markdown', 'markdown', 'markdown'],
      ['data/a.json', 'json', 'data'],
      ['data/a.yaml', 'yaml', 'data'],
      ['data/a.yml', 'yaml', 'data'],
      ['src/a.py', 'python', 'source'],
      ['src/a.go', 'go', 'source'],
      ['src/a.rs', 'rust', 'source'],
      ['src/a.java', 'java', 'source'],
      ['src/a.rb', 'ruby', 'source'],
      ['src/a.php', 'php', 'source'],
      ['src/a.c', 'c', 'source'],
      ['src/a.cpp', 'cpp', 'source'],
      ['src/a.cs', 'csharp', 'source'],
      ['src/a.sh', 'shell', 'source'],
      ['src/a.sql', 'sql', 'source'],
      ['data/a.toml', 'toml', 'data'],
      ['web/a.xml', 'xml', 'data'],
      ['web/a.html', 'html', 'source'],
      ['web/a.css', 'css', 'source'],
      ['notes/a.txt', 'text', 'text']
    ];
    for (const [filePath, language, type] of expectations) {
      assert.equal(languageForPath(filePath), language, `languageForPath(${filePath})`);
      assert.equal(documentTypeForPath(filePath), type, `documentTypeForPath(${filePath})`);
    }
  });

  test('extension lookup is case-insensitive', () => {
    assert.equal(languageForPath('src/A.TS'), 'typescript');
    assert.equal(documentTypeForPath('src/A.TS'), 'source');
  });

  test('chunks carry the extension-derived language and type', () => {
    const cases: Array<[string, string, string]> = [
      ['src/a.ts', 'typescript', 'source'],
      ['src/a.js', 'javascript', 'source'],
      ['data/a.json', 'json', 'data'],
      ['data/a.yaml', 'yaml', 'data']
    ];
    for (const [filePath, language, type] of cases) {
      const content = 'first line\nsecond line\n';
      const chunks = new TextChunker().chunkFile(scannedFile(filePath, content), content);
      assert.equal(chunks.length, 1);
      assert.equal(chunks[0]!.language, language);
      assert.equal(chunks[0]!.type, type);
      assert.equal(chunks[0]!.documentId, filePath);
    }
  });
});

describe('TextChunker — unsupported file types', () => {
  test('unknown extensions fall back to text metadata without failing', () => {
    const content = 'some opaque content\nwith two lines\n';
    const chunks = new TextChunker().chunkFile(scannedFile('misc/notes.weird', content), content);

    assert.equal(chunks.length, 1);
    assert.equal(chunks[0]!.language, 'text');
    assert.equal(chunks[0]!.type, 'text');
    assert.equal(chunks[0]!.documentId, 'misc/notes.weird');
    assert.equal(chunks[0]!.text, content.trimEnd());
  });

  test('files without an extension fall back to text metadata', () => {
    const content = 'MAKEFILE-ish content\n';
    const chunks = new TextChunker().chunkFile(scannedFile('Makefile', content), content);

    assert.equal(chunks.length, 1);
    assert.equal(chunks[0]!.language, 'text');
    assert.equal(chunks[0]!.type, 'text');
  });
});

describe('TextChunker — chunk boundaries and overlapping chunks', () => {
  test('consecutive chunks overlap by repeating trailing lines of the previous chunk', () => {
    const lines = makeLines(20);
    const content = fileContent(lines);
    const chunks = new TextChunker({ maxChars: 50, overlapChars: 20 }).chunkFile(
      scannedFile('src/a.txt', content),
      content
    );

    assert.ok(chunks.length > 1, 'expected multiple chunks');
    // Every chunk respects the configured limit even with overlap enabled.
    for (const chunk of chunks) {
      assert.ok(chunk.text.length <= 50, `chunk ${chunk.order} exceeds maxChars`);
    }
    // Overlap: the first line of each subsequent chunk is a trailing line of the previous one.
    for (let i = 1; i < chunks.length; i++) {
      const previousLines = chunks[i - 1]!.text.split('\n');
      const firstLineOfNext = chunks[i]!.text.split('\n')[0]!;
      assert.ok(
        previousLines.includes(firstLineOfNext),
        `chunk ${i} does not overlap with chunk ${i - 1}`
      );
      // Line ranges overlap accordingly: the next chunk starts at or before the previous end.
      assert.ok(chunks[i]!.startLine! <= chunks[i - 1]!.endLine!);
    }
    // The whole file is covered: the first chunk starts at line 1 and the last ends at the final line.
    assert.equal(chunks[0]!.startLine, 1);
    assert.equal(chunks[chunks.length - 1]!.endLine, lines.length);
  });

  test('overlapChars: 0 disables overlap entirely', () => {
    const lines = makeLines(20);
    const content = fileContent(lines);
    const chunks = new TextChunker({ maxChars: 50, overlapChars: 0 }).chunkFile(
      scannedFile('src/a.txt', content),
      content
    );

    assert.ok(chunks.length > 1);
    for (let i = 1; i < chunks.length; i++) {
      const previousLines = chunks[i - 1]!.text.split('\n');
      const firstLineOfNext = chunks[i]!.text.split('\n')[0]!;
      assert.ok(!previousLines.includes(firstLineOfNext), 'expected no overlap between chunks');
      // Without overlap, line ranges are exactly contiguous.
      assert.equal(chunks[i]!.startLine, chunks[i - 1]!.endLine! + 1);
    }
  });

  test('overlap never pushes a chunk past maxChars', () => {
    const lines = makeLines(50);
    const content = fileContent(lines);
    const maxChars = 40;
    const chunks = new TextChunker({ maxChars, overlapChars: 30 }).chunkFile(
      scannedFile('src/a.txt', content),
      content
    );

    assert.ok(chunks.length > 1);
    for (const chunk of chunks) {
      assert.ok(chunk.text.length <= maxChars, `chunk ${chunk.order} exceeds maxChars`);
    }
  });
});

describe('TextChunker — line number accuracy', () => {
  test('startLine/endLine match the actual source lines of every chunk', () => {
    const lines = makeLines(30);
    const content = fileContent(lines);
    const sourceLines = content.split('\n');
    const chunks = new TextChunker({ maxChars: 50, overlapChars: 20 }).chunkFile(
      scannedFile('src/a.txt', content),
      content
    );

    assert.ok(chunks.length > 1);
    for (const chunk of chunks) {
      assert.ok(chunk.startLine !== undefined && chunk.endLine !== undefined);
      // The line count implied by the range matches the chunk text.
      assert.equal(chunk.endLine! - chunk.startLine! + 1, chunk.text.split('\n').length);
      // The chunk text is exactly the source lines in its declared range.
      assert.equal(chunk.text, sourceLines.slice(chunk.startLine! - 1, chunk.endLine!).join('\n'));
      // Ranges are within the file and ordered.
      assert.ok(chunk.startLine! >= 1);
      assert.ok(chunk.endLine! <= lines.length);
      assert.ok(chunk.startLine! <= chunk.endLine!);
    }
  });
});

describe('TextChunker — stable chunk identifiers', () => {
  test('identical input produces identical identifiers across chunker instances', () => {
    const content = fileContent(makeLines(10));
    const file = scannedFile('src/a.ts', content);
    const first = new TextChunker().chunkFile(file, content);
    const second = new TextChunker().chunkFile(file, content);

    assert.deepEqual(second.map((chunk) => chunk.id), first.map((chunk) => chunk.id));
    for (const chunk of first) {
      assert.match(chunk.id, /^chunk_[0-9a-f]{16}$/);
    }
  });

  test('identifiers change when the chunk content changes', () => {
    const before = new TextChunker().chunkFile(scannedFile('src/a.ts', 'original line\n'), 'original line\n');
    const after = new TextChunker().chunkFile(scannedFile('src/a.ts', 'modified line\n'), 'modified line\n');

    assert.equal(before.length, 1);
    assert.equal(after.length, 1);
    assert.notEqual(before[0]!.id, after[0]!.id);
  });

  test('identifiers change when the source path changes', () => {
    const content = 'same content\n';
    const a = new TextChunker().chunkFile(scannedFile('src/a.ts', content), content);
    const b = new TextChunker().chunkFile(scannedFile('src/b.ts', content), content);

    assert.notEqual(a[0]!.id, b[0]!.id);
  });

  test('identifiers change when a chunk moves to a different position in its document', () => {
    // The same text appears at a different position (line range and order) in the second
    // document, so its identifier differs.
    const chunker = new TextChunker({ maxChars: 4, overlapChars: 0 });
    const first = chunker.chunkFile(scannedFile('src/a.ts', 'aaa\n'), 'aaa\n');
    const second = chunker.chunkFile(scannedFile('src/a.ts', 'zzz\naaa\n'), 'zzz\naaa\n');

    assert.equal(first.length, 1);
    assert.equal(second.length, 2);
    assert.equal(first[0]!.text, 'aaa');
    assert.equal(second[1]!.text, 'aaa');
    assert.notEqual(first[0]!.id, second[1]!.id);
  });
});

describe('TextChunker — configurable chunk size and overlap validation', () => {
  test('default constants match the documented defaults', () => {
    assert.equal(DEFAULT_CHUNK_MAX_CHARS, 1200);
    assert.equal(DEFAULT_CHUNK_OVERLAP_CHARS, 200);
  });

  test('the default configuration chunks with the documented limits', () => {
    // 200 lines of 8 characters plus separators exceed the 1200-character default, so the
    // file must be split into multiple chunks.
    const lines = makeLines(200);
    const content = fileContent(lines);
    const chunks = new TextChunker().chunkFile(scannedFile('src/a.txt', content), content);

    assert.ok(chunks.length > 1);
    for (const chunk of chunks) {
      assert.ok(chunk.text.length <= DEFAULT_CHUNK_MAX_CHARS);
    }
  });

  test('rejects an invalid maxChars with an error naming the offending value', () => {
    for (const maxChars of [0, -5, 1.5]) {
      assert.throws(
        () => new TextChunker({ maxChars }),
        (error: Error) => {
          assert.match(error.message, /maxChars/);
          assert.ok(error.message.includes(String(maxChars)));
          return true;
        },
        `expected maxChars=${String(maxChars)} to be rejected`
      );
    }
  });

  test('rejects an invalid overlapChars with an error naming the offending value', () => {
    for (const overlapChars of [-1, 1.5]) {
      assert.throws(
        () => new TextChunker({ overlapChars }),
        (error: Error) => {
          assert.match(error.message, /overlapChars/);
          assert.ok(error.message.includes(String(overlapChars)));
          return true;
        },
        `expected overlapChars=${String(overlapChars)} to be rejected`
      );
    }
  });

  test('rejects overlapChars greater than or equal to maxChars', () => {
    assert.throws(() => new TextChunker({ maxChars: 100, overlapChars: 100 }), /overlapChars/);
    assert.throws(() => new TextChunker({ maxChars: 100, overlapChars: 150 }), /overlapChars/);
  });

  test('accepts boundary-valid options (overlapChars: 0 and overlapChars: maxChars - 1)', () => {
    assert.doesNotThrow(() => new TextChunker({ maxChars: 10, overlapChars: 0 }));
    assert.doesNotThrow(() => new TextChunker({ maxChars: 10, overlapChars: 9 }));
  });
});

describe('TextChunker — integration with IncrementalIndexer and DefaultContextManager', () => {
  /** Assembles a manager wired with a TextChunker-backed IncrementalIndexer and file-backed state. */
  function makeChunkedManager(repo: string, embedder: EmbeddingProvider, chunking?: ChunkingOptions) {
    const vectorStore = new RecordingVectorStore();
    const indexer = new IncrementalIndexer({ chunkFile: new TextChunker(chunking).chunkFile });
    const deps: ContextManagerDependencies = {
      embeddingProvider: embedder,
      vectorStore,
      indexer,
      retriever: new PipelineRetriever(embedder, vectorStore),
      builder: new FakeBuilder(),
      // The manager persists the incremental state only through an injected store; without it,
      // every run would see an empty state and reprocess all files.
      indexStateStore: new FileIndexStateStore(resolveIndexStateDirectory(repo))
    };
    return { manager: createContextManager(deps), vectorStore, indexer, embedder };
  }

  test('eligible files are indexed as chunks whose documentId is the file path', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/app.ts', 'export const a = 1;\nexport const b = 2;\n');
      await writeRepoFile(repo, 'docs/readme.md', '# Title\n\nBody text.\n');
      await writeRepoFile(repo, 'data/config.json', '{ "key": "value" }\n');
      await writeRepoFile(repo, 'empty.txt', '');

      const { manager, vectorStore } = makeChunkedManager(repo, new FakeEmbeddingProvider());
      const status = await manager.indexRepository(repo);

      assert.equal(status.state, 'ready');
      // Three non-empty files produce chunks; the empty file produces none.
      assert.ok(status.chunkCount >= 3);
      assert.equal(await vectorStore.count(), status.chunkCount);

      // Every stored chunk preserves its source path as the document identifier.
      const documentIds = new Set(vectorStore.upserted.map((entry) => entry.chunk.documentId));
      assert.ok(documentIds.has('src/app.ts'));
      assert.ok(documentIds.has('docs/readme.md'));
      assert.ok(documentIds.has('data/config.json'));
      // The empty file contributes no chunks under any document identifier.
      assert.ok(!documentIds.has('empty.txt'));
      for (const entry of vectorStore.upserted) {
        assert.equal(entry.chunk.filePath, entry.chunk.documentId);
        assert.match(entry.chunk.id, /^chunk_[0-9a-f]{16}$/);
      }
    });
  });

  test('unchanged files are not re-embedded on subsequent runs', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/a.ts', 'one\n');
      await writeRepoFile(repo, 'src/b.ts', 'two\n');
      const { manager, vectorStore, embedder } = makeChunkedManager(repo, new FakeEmbeddingProvider());

      const first = await manager.indexRepository(repo);
      assert.equal(first.state, 'ready');
      assert.equal(first.chunkCount, 2);
      assert.equal(await vectorStore.count(), 2);

      const second = await manager.indexRepository(repo);
      assert.equal(second.state, 'ready');
      assert.equal(second.chunkCount, 0);
      assert.deepEqual(embedder.calls[1], []);
      assert.equal(await vectorStore.count(), 2);
      assert.deepEqual(vectorStore.deleted, []);
    });
  });

  test('deleted files are removed from the vector store via documentId', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/keep.ts', 'keep\n');
      await writeRepoFile(repo, 'src/gone.ts', 'remove\n');
      const { manager, vectorStore } = makeChunkedManager(repo, new FakeEmbeddingProvider());

      assert.equal((await manager.indexRepository(repo)).chunkCount, 2);
      await fs.promises.rm(path.join(repo, 'src/gone.ts'));

      const status = await manager.indexRepository(repo);
      assert.equal(status.state, 'ready');
      assert.equal(status.chunkCount, 0);
      // The delete-by-documentId flow works because chunk.documentId === file.path.
      assert.deepEqual(vectorStore.deleted, ['src/gone.ts']);
      assert.equal(await vectorStore.count(), 1);
    });
  });

  test('modified files have their old chunks replaced without orphans', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/a.ts', 'old line 1\nold line 2\nold line 3\n');
      const { manager, vectorStore } = makeChunkedManager(repo, new FakeEmbeddingProvider());

      assert.equal((await manager.indexRepository(repo)).chunkCount, 1);
      // The file grows beyond one chunk's worth of content.
      await writeRepoFile(repo, 'src/a.ts', fileContent(makeLines(100)));

      const status = await manager.indexRepository(repo);
      assert.equal(status.state, 'ready');
      // The old document was deleted by documentId before the new chunks were stored.
      assert.deepEqual(vectorStore.deleted, ['src/a.ts']);
      const stored = vectorStore.upserted.filter((entry) => entry.chunk.documentId === 'src/a.ts');
      assert.ok(stored.length >= 1);
      // No orphan chunks from the old version remain: the store holds exactly the new chunks.
      assert.equal(await vectorStore.count(), status.chunkCount);
    });
  });

  test('chunking is independent of the embedding provider', async () => {
    const content = fileContent(makeLines(10));
    let hashIds: string[] = [];
    let lengthIds: string[] = [];

    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/a.ts', content);
      const hashEmbedder = new FakeEmbeddingProvider('hash-embedder', defaultHashVector);
      const { manager } = makeChunkedManager(repo, hashEmbedder);
      assert.equal((await manager.indexRepository(repo)).state, 'ready');
      hashIds = hashEmbedder.calls[0]!.map((text) => text);
    });
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/a.ts', content);
      const lengthEmbedder = new FakeEmbeddingProvider('length-embedder', lengthBasedVector);
      const { manager } = makeChunkedManager(repo, lengthEmbedder);
      assert.equal((await manager.indexRepository(repo)).state, 'ready');
      lengthIds = lengthEmbedder.calls[0]!.map((text) => text);
    });

    // The chunk texts (and therefore the chunk identifiers derived from them) are identical
    // regardless of which embedding provider is configured.
    assert.deepEqual(lengthIds, hashIds);
    assert.ok(hashIds.length >= 1);
  });
});