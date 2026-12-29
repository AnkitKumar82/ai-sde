/**
 * Tests for repository file discovery and filtering (`src/context-manager/scanner.ts`).
 *
 * Issue #6 validation requirements covered here:
 * - Nested directories.
 * - Git ignored files (including negation, directory-only, and anchored patterns).
 * - Configured exclusion patterns.
 * - Configured inclusion patterns (empty include = all eligible).
 * - Binary files (NUL-byte content and known-binary extensions).
 * - Oversized files (configured `maxFileSizeBytes`).
 * - Sensitive files (`.env*`, private keys, credential files).
 * - Symbolic links (never followed, never traversed; skipped gracefully where the OS forbids them).
 * - Path traversal attempts (no returned path escapes the repository root).
 *
 * The suite runs on Node's built-in `node:test` runner via the existing `tsx` devDependency,
 * matching the conventions of the other test files; no new dependencies are introduced.
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { scanRepository } from '../src/context-manager/scanner.js';
import { parseGitignore, createGitignoreMatcher } from '../src/context-manager/gitignore.js';
import { CONTEXT_DIR_NAME } from '../src/context.js';

/** Creates a fresh temporary directory to act as a target repository, cleaned up after `run` finishes. */
async function withTempRepo(run: (repo: string) => Promise<void>): Promise<void> {
  const repo = await fs.promises.mkdtemp(path.join(os.tmpdir(), 'lclsde-scanner-test-'));
  try {
    await run(repo);
  } finally {
    await fs.promises.rm(repo, { recursive: true, force: true });
  }
}

/** Writes a text file inside a repository, creating parent directories as needed. */
async function writeRepoFile(repo: string, relative: string, content = 'content\n'): Promise<void> {
  const target = path.join(repo, relative);
  await fs.promises.mkdir(path.dirname(target), { recursive: true });
  await fs.promises.writeFile(target, content, 'utf8');
}

/** Returns the sorted list of scanner-reported relative paths (forward-slash normalized). */
function pathsOf(results: Array<{ path: string }>): string[] {
  return results.map((file) => file.path).sort();
}

describe('scanRepository', () => {
  test('discovers files in nested directories with correct relative paths and sizes', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'README.md', '# project\n');
      await writeRepoFile(repo, 'src/main.ts', 'export const main = 1;\n');
      await writeRepoFile(repo, 'src/deep/nested/module.ts', 'export const x = 2;\n');
      await writeRepoFile(repo, 'src/deep/nested/deeper/other.ts', 'const y = 3;\n');

      const results = await scanRepository(repo);
      const paths = pathsOf(results);

      // Every nested file is discovered, reported with forward-slash relative paths.
      assert.deepEqual(paths, [
        'README.md',
        'src/deep/nested/deeper/other.ts',
        'src/deep/nested/module.ts',
        'src/main.ts'
      ]);

      // Reported sizes match the bytes actually written on disk.
      for (const file of results) {
        const stats = await fs.promises.stat(file.absolutePath);
        assert.equal(file.sizeBytes, stats.size, `size mismatch for ${file.path}`);
        assert.ok(path.isAbsolute(file.absolutePath));
      }
    });
  });

  test('returns an empty list for an empty repository', async () => {
    await withTempRepo(async (repo) => {
      const results = await scanRepository(repo);
      assert.deepEqual(results, []);
    });
  });

  test('excludes default directories: node_modules, .git, dist, build, coverage', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/index.ts', 'export const x = 1;\n');
      await writeRepoFile(repo, 'node_modules/pkg/index.js', 'module.exports = {};\n');
      await writeRepoFile(repo, '.git/config', '[core]\n');
      await writeRepoFile(repo, 'dist/bundle.js', 'console.log(1);\n');
      await writeRepoFile(repo, 'build/output.js', 'console.log(2);\n');
      await writeRepoFile(repo, 'coverage/lcov.info', 'TN:\n');

      const paths = pathsOf(await scanRepository(repo));
      assert.deepEqual(paths, ['src/index.ts']);
    });
  });

  test('always excludes the .lclSDE context directory', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/app.ts', 'export const x = 1;\n');
      await writeRepoFile(repo, `${CONTEXT_DIR_NAME}/config.json`, '{"version":1}\n');
      await writeRepoFile(repo, `${CONTEXT_DIR_NAME}/index/embeddings.bin`, 'data');
      await writeRepoFile(repo, `${CONTEXT_DIR_NAME}/knowledge/notes.md`, '# notes\n');

      const paths = pathsOf(await scanRepository(repo));
      assert.deepEqual(paths, ['src/app.ts']);
    });
  });

  test('respects root .gitignore rules including negation, directory-only, and anchored patterns', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, '.gitignore', [
        '# comment line',
        '*.log',
        '!keep.log',
        'tmp/',
        '/root-only.txt',
        ''
      ].join('\n'));
      await writeRepoFile(repo, 'debug.log', 'log line\n');
      await writeRepoFile(repo, 'keep.log', 'kept log\n');
      await writeRepoFile(repo, 'src/debug.log', 'nested log\n');
      await writeRepoFile(repo, 'tmp/scratch.txt', 'scratch\n');
      await writeRepoFile(repo, 'tmp/nested/scratch.txt', 'scratch\n');
      await writeRepoFile(repo, 'root-only.txt', 'root file\n');
      await writeRepoFile(repo, 'src/root-only.txt', 'nested file with same name\n');
      await writeRepoFile(repo, 'src/app.ts', 'export const x = 1;\n');

      const paths = pathsOf(await scanRepository(repo));
      // `/root-only.txt` is anchored: it ignores only the root-level file, not src/root-only.txt.
      assert.deepEqual(paths, [
        '.gitignore',
        'keep.log',
        'src/app.ts',
        'src/root-only.txt'
      ]);
    });
  });

  test('applies configured exclusion patterns on top of the defaults', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/app.ts', 'export const x = 1;\n');
      await writeRepoFile(repo, 'docs/guide.md', '# guide\n');
      await writeRepoFile(repo, 'docs/nested/deep.md', '# deep\n');
      await writeRepoFile(repo, 'legacy/old.ts', 'export const old = 1;\n');
      await writeRepoFile(repo, 'src/notes.md', '# notes\n');

      const results = await scanRepository(repo, { exclude: ['docs', '*.md'] });
      const paths = pathsOf(results);

      // The directory pattern prunes docs/ entirely; the glob pattern removes every .md file.
      assert.deepEqual(paths, ['legacy/old.ts', 'src/app.ts']);
    });
  });

  test('configured exclusion patterns are case-insensitive', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/app.ts', 'export const x = 1;\n');
      await writeRepoFile(repo, 'Docs/Guide.md', '# guide\n');

      const paths = pathsOf(await scanRepository(repo, { exclude: ['DOCS'] }));
      assert.deepEqual(paths, ['src/app.ts']);
    });
  });

  test('configured inclusion patterns narrow the eligible set; empty include keeps everything', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/app.ts', 'export const x = 1;\n');
      await writeRepoFile(repo, 'src/app.test.ts', 'test("x", () => {});\n');
      await writeRepoFile(repo, 'tests/other.test.ts', 'test("y", () => {});\n');
      await writeRepoFile(repo, 'README.md', '# project\n');

      // Empty include (the default) makes every eligible file discoverable.
      assert.deepEqual(pathsOf(await scanRepository(repo)), ['README.md', 'src/app.test.ts', 'src/app.ts', 'tests/other.test.ts']);

      // A non-empty include narrows to matching files only.
      const narrowed = pathsOf(await scanRepository(repo, { include: ['*.test.ts'] }));
      assert.deepEqual(narrowed, ['src/app.test.ts', 'tests/other.test.ts']);

      // Include narrows but exclude still applies on top.
      const narrowedAndExcluded = pathsOf(await scanRepository(repo, { include: ['*.test.ts'], exclude: ['tests'] }));
      assert.deepEqual(narrowedAndExcluded, ['src/app.test.ts']);
    });
  });

  test('caller-supplied ignoredPaths behave like configured excludes', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/app.ts', 'export const x = 1;\n');
      await writeRepoFile(repo, 'secrets/token.ts', 'export const token = 1;\n');

      const paths = pathsOf(await scanRepository(repo, { ignoredPaths: ['secrets'] }));
      assert.deepEqual(paths, ['src/app.ts']);
    });
  });

  test('excludes binary files by content (NUL bytes) and by known-binary extension', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/app.ts', 'export const x = 1;\n');

      // A text file with NUL bytes embedded in its first 8 KiB is binary content.
      const nulPath = path.join(repo, 'src', 'embedded-nul.ts');
      await fs.promises.writeFile(nulPath, Buffer.concat([Buffer.from('export const a = 1;\n'), Buffer.from([0x00]), Buffer.from('more\n')]));

      // Known-binary extensions are excluded without any content read.
      await writeRepoFile(repo, 'assets/logo.png', 'not really a png');
      await writeRepoFile(repo, 'assets/archive.zip', 'not really a zip');
      await writeRepoFile(repo, 'bin/tool.exe', 'not really an exe');

      const paths = pathsOf(await scanRepository(repo));
      assert.deepEqual(paths, ['src/app.ts']);
    });
  });

  test('NUL sniff reads only the leading bytes: NUL beyond the sniff window does not exclude a file', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/app.ts', 'export const x = 1;\n');

      // A file whose first 8 KiB are clean text is eligible even if NUL bytes appear later;
      // this proves discovery avoids reading files unnecessarily.
      const cleanPrefix = Buffer.from('x'.repeat(8192));
      const tail = Buffer.concat([Buffer.from([0x00]), Buffer.from('tail\n')]);
      await fs.promises.writeFile(path.join(repo, 'src', 'late-nul.ts'), Buffer.concat([cleanPrefix, tail]));

      const paths = pathsOf(await scanRepository(repo));
      assert.deepEqual(paths, ['src/app.ts', 'src/late-nul.ts']);
    });
  });

  test('excludes files exceeding the configured size limit but keeps files at exactly the limit', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/small.ts', 'a'.repeat(100));
      await writeRepoFile(repo, 'src/exact.ts', 'b'.repeat(200));
      await writeRepoFile(repo, 'src/too-big.ts', 'c'.repeat(201));

      const paths = pathsOf(await scanRepository(repo, { maxFileSizeBytes: 200 }));
      assert.deepEqual(paths, ['src/exact.ts', 'src/small.ts']);
    });
  });

  test('never indexes sensitive files regardless of configuration', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/app.ts', 'export const x = 1;\n');
      await writeRepoFile(repo, '.env', 'SECRET=1\n');
      await writeRepoFile(repo, '.env.local', 'SECRET=2\n');
      await writeRepoFile(repo, 'keys/id_rsa', 'PRIVATE KEY\n');
      await writeRepoFile(repo, 'keys/id_rsa.pub', 'PUBLIC KEY\n');
      await writeRepoFile(repo, 'certs/server.pem', 'CERT\n');
      await writeRepoFile(repo, 'certs/private.key', 'KEY\n');
      await writeRepoFile(repo, 'certs/identity.p12', 'P12');
      await writeRepoFile(repo, 'certs/identity.pfx', 'PFX');
      await writeRepoFile(repo, 'credentials', 'user:pass\n');
      await writeRepoFile(repo, '.npmrc', '//registry/:_authToken=x\n');
      await writeRepoFile(repo, '.netrc', 'machine x login y\n');

      // Sensitive files are excluded even when an include pattern would otherwise match them.
      const paths = pathsOf(await scanRepository(repo, { include: ['*'] }));
      assert.deepEqual(paths, ['src/app.ts']);
    });
  });

  test('skips symlinked files and never traverses symlinked directories', async (t) => {
    await withTempRepo(async (repo) => {
      const outside = await fs.promises.mkdtemp(path.join(os.tmpdir(), 'lclsde-scanner-outside-'));
      try {
        await fs.promises.writeFile(path.join(outside, 'secret.txt'), 'outside content\n', 'utf8');
        await fs.promises.mkdir(path.join(outside, 'nested'), { recursive: true });
        await fs.promises.writeFile(path.join(outside, 'nested', 'deep.txt'), 'deep\n', 'utf8');

        // Create a symlinked file inside the repository.
        let fileLinked = false;
        try {
          await fs.promises.symlink(path.join(outside, 'secret.txt'), path.join(repo, 'linked-file.txt'));
          fileLinked = true;
        } catch (error) {
          const code = (error as NodeJS.ErrnoException).code ?? '';
          if (['EPERM', 'EACCES', 'EINVAL', 'ENOTSAMP'].includes(code)) {
            t.skip(`symlink creation not permitted on this platform (${code})`);
            return;
          }
          throw error;
        }

        // Create a symlinked directory inside the repository pointing outside the root.
        try {
          await fs.promises.symlink(path.join(outside, 'nested'), path.join(repo, 'linked-dir'));
        } catch (error) {
          const code = (error as NodeJS.ErrnoException).code ?? '';
          if (!['EPERM', 'EACCES', 'EINVAL', 'ENOTSAMP'].includes(code)) throw error;
        }

        // A regular file so the repository is not empty.
        await writeRepoFile(repo, 'src/app.ts', 'export const x = 1;\n');

        const paths = pathsOf(await scanRepository(repo));
        // The symlinked file is skipped and the symlinked directory is never traversed.
        assert.deepEqual(paths, ['src/app.ts']);
        assert.ok(fileLinked, 'symlinked file should have been created for this assertion to be meaningful');
      } finally {
        await fs.promises.rm(outside, { recursive: true, force: true });
      }
    });
  });

  test('never returns a path that escapes the repository root', async () => {
    await withTempRepo(async (parent) => {
      const repo = path.join(parent, 'target-repo');
      await fs.promises.mkdir(repo);
      await writeRepoFile(repo, 'src/app.ts', 'export const x = 1;\n');
      await writeRepoFile(repo, 'src/deep/file.ts', 'export const y = 2;\n');

      const results = await scanRepository(repo);
      assert.ok(results.length > 0);
      for (const file of results) {
        // Relative paths are never absolute and never traverse upward.
        assert.ok(!path.isAbsolute(file.path), `absolute relative path: ${file.path}`);
        assert.ok(!file.path.startsWith('..'), `escaping relative path: ${file.path}`);
        // Absolute paths resolve strictly inside the repository root.
        const resolved = path.resolve(file.absolutePath);
        assert.ok(resolved.startsWith(path.resolve(repo) + path.sep), `path escapes root: ${resolved}`);
      }
    });
  });

  test('returns results sorted deterministically by relative path', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'zebra.ts', 'export const z = 1;\n');
      await writeRepoFile(repo, 'src/b.ts', 'export const b = 1;\n');
      await writeRepoFile(repo, 'src/a.ts', 'export const a = 1;\n');
      await writeRepoFile(repo, 'alpha/deep/z.ts', 'export const z2 = 1;\n');
      await writeRepoFile(repo, 'alpha/a.ts', 'export const a2 = 1;\n');

      const first = await scanRepository(repo);
      const second = await scanRepository(repo);
      const paths = first.map((file) => file.path);

      // Output is sorted and identical across repeated scans.
      assert.deepEqual(paths, [...paths].sort());
      assert.deepEqual(paths, second.map((file) => file.path));
    });
  });

  test('throws a clear error when the repository path does not exist', async () => {
    await withTempRepo(async (repo) => {
      const missing = path.join(repo, 'does-not-exist');
      await assert.rejects(() => scanRepository(missing), /does not exist/i);
    });
  });

  test('throws a clear error when the repository path is a file, not a directory', async () => {
    await withTempRepo(async (repo) => {
      const filePath = path.join(repo, 'not-a-repo.txt');
      await fs.promises.writeFile(filePath, 'content', 'utf8');
      await assert.rejects(() => scanRepository(filePath), /not a directory/i);
    });
  });

  test('accepts a relative repository path and resolves it against the working directory', async () => {
    await withTempRepo(async (repo) => {
      await writeRepoFile(repo, 'src/app.ts', 'export const x = 1;\n');
      const relative = path.relative(process.cwd(), repo);
      const results = await scanRepository(relative);
      assert.deepEqual(pathsOf(results), ['src/app.ts']);
    });
  });
});

describe('parseGitignore / createGitignoreMatcher', () => {
  test('parses comments, blanks, negation, directory-only, and anchored patterns', () => {
    const rules = parseGitignore(['# comment', '', 'build/', '!keep.txt', '/root.txt', 'src/*.tmp'].join('\n'));
    assert.equal(rules.length, 4);
    assert.equal(rules[0].directoryOnly, true);
    assert.equal(rules[0].negated, false);
    assert.equal(rules[1].negated, true);
  });

  test('implements git last-match-wins semantics', () => {
    const matcher = createGitignoreMatcher(parseGitignore('*.log\n!keep.log\n'));
    assert.equal(matcher('debug.log', false), true);
    assert.equal(matcher('src/debug.log', false), true);
    assert.equal(matcher('keep.log', false), false);
    assert.equal(matcher('other.txt', false), false);
  });

  test('directory-only patterns do not match files', () => {
    const matcher = createGitignoreMatcher(parseGitignore('tmp/\n'));
    assert.equal(matcher('tmp', true), true);
    assert.equal(matcher('tmp/file.txt', true), true);
    // A file literally named "tmp" is not matched by a directory-only pattern.
    assert.equal(matcher('tmp', false), false);
  });

  test('anchored patterns match only at the repository root', () => {
    const matcher = createGitignoreMatcher(parseGitignore('/root-only.txt\n'));
    assert.equal(matcher('root-only.txt', false), true);
    assert.equal(matcher('src/root-only.txt', false), false);
  });

  test('an empty rule list never ignores anything', () => {
    const matcher = createGitignoreMatcher([]);
    assert.equal(matcher('anything.txt', false), false);
    assert.equal(matcher('node_modules', true), false);
  });
});