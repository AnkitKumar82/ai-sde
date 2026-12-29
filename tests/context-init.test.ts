/**
 * Tests for project-local AI SDE context initialization (`src/context.ts`).
 *
 * Issue #3 validation requirements covered here:
 * - Test initialization in an empty repository.
 * - Test initialization in an existing repository (user files preserved).
 * - Test repeated initialization (idempotent: no duplicate or invalid state).
 * - Test behavior when config.json already exists (never overwritten).
 * - Path containment: all writes stay inside the repository root.
 *
 * The suite runs on Node's built-in `node:test` runner via the existing `tsx` devDependency,
 * matching the conventions of the other test files; no new dependencies are introduced.
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { initializeContext, CONTEXT_DIR_NAME } from '../src/context.js';

/** Creates a fresh temporary directory to act as a target repository, cleaned up after `run` finishes. */
async function withTempRepo(run: (repo: string) => Promise<void>): Promise<void> {
  const repo = await fs.promises.mkdtemp(path.join(os.tmpdir(), 'lclsde-test-'));
  try {
    await run(repo);
  } finally {
    await fs.promises.rm(repo, { recursive: true, force: true });
  }
}

/** Reads a file inside a repository and returns its content as UTF-8 text. */
async function readRepoFile(repo: string, relative: string): Promise<string> {
  return fs.promises.readFile(path.join(repo, relative), 'utf8');
}

/** Returns the sorted list of directory names directly inside a directory. */
async function listDirs(dir: string): Promise<string[]> {
  const entries = await fs.promises.readdir(dir, { withFileTypes: true });
  return entries.filter((entry) => entry.isDirectory()).map((entry) => entry.name).sort();
}

describe('initializeContext', () => {
  test('creates the full context structure in an empty repository', async () => {
    await withTempRepo(async (repo) => {
      const result = await initializeContext(repo);

      // The context root is <repo>/.lclSDE and is reported as an absolute path.
      assert.equal(result.root, path.join(repo, CONTEXT_DIR_NAME));
      assert.ok(path.isAbsolute(result.root));

      // All required subdirectories exist, including the nested tasks/history.
      assert.deepEqual(await listDirs(result.root), ['cache', 'index', 'knowledge', 'tasks', 'vectors']);
      assert.deepEqual(await listDirs(path.join(result.root, 'tasks')), ['history']);
      assert.deepEqual(await listDirs(path.join(result.root, 'index')), []);
      assert.deepEqual(await listDirs(path.join(result.root, 'vectors')), []);
      assert.deepEqual(await listDirs(path.join(result.root, 'knowledge')), []);
      assert.deepEqual(await listDirs(path.join(result.root, 'cache')), []);

      // The default config.json is valid JSON with the documented layout.
      assert.equal(result.configCreated, true);
      const config = JSON.parse(await readRepoFile(result.root, 'config.json')) as {
        version: number;
        directories: Record<string, string>;
      };
      assert.equal(config.version, 1);
      assert.equal(config.directories.index, 'index');
      assert.equal(config.directories.vectors, 'vectors');
      assert.equal(config.directories.knowledge, 'knowledge');
      assert.equal(config.directories.tasks, 'tasks');
      assert.equal(config.directories.tasksHistory, 'tasks/history');
      assert.equal(config.directories.cache, 'cache');

      // The repository .gitignore was created with the context entry.
      assert.equal(result.gitignoreUpdated, true);
      const gitignore = await readRepoFile(repo, '.gitignore');
      assert.deepEqual(gitignore.split(/\r?\n/).filter((line) => line.length > 0), [`${CONTEXT_DIR_NAME}/`]);

      // All five subdirectories are reported as newly created.
      assert.deepEqual(result.createdDirectories, ['index', 'vectors', 'knowledge', 'tasks/history', 'cache']);
    });
  });

  test('preserves existing user files and appends to an existing .gitignore', async () => {
    await withTempRepo(async (repo) => {
      // Simulate an existing repository with user content.
      await fs.promises.writeFile(path.join(repo, 'README.md'), '# My project\n', 'utf8');
      await fs.promises.writeFile(path.join(repo, '.gitignore'), 'node_modules/\ndist/\n', 'utf8');
      await fs.promises.mkdir(path.join(repo, 'src'));
      await fs.promises.writeFile(path.join(repo, 'src', 'main.ts'), 'export const x = 1;\n', 'utf8');

      const result = await initializeContext(repo);

      // User files are preserved byte-for-byte.
      assert.equal(await readRepoFile(repo, 'README.md'), '# My project\n');
      assert.equal(await readRepoFile(repo, 'src/main.ts'), 'export const x = 1;\n');

      // The original .gitignore lines are preserved in order, with the entry appended.
      const gitignore = await readRepoFile(repo, '.gitignore');
      const lines = gitignore.split(/\r?\n/).filter((line) => line.length > 0);
      assert.deepEqual(lines, ['node_modules/', 'dist/', `${CONTEXT_DIR_NAME}/`]);
      assert.equal(result.gitignoreUpdated, true);
    });
  });

  test('repeated initialization is idempotent and creates no duplicate state', async () => {
    await withTempRepo(async (repo) => {
      const first = await initializeContext(repo);
      const configAfterFirst = await readRepoFile(first.root, 'config.json');
      const gitignoreAfterFirst = await readRepoFile(repo, '.gitignore');
      const dirsAfterFirst = (await listDirs(first.root)).join(',');

      const second = await initializeContext(repo);

      // Nothing new was created on the second run.
      assert.deepEqual(second.createdDirectories, []);
      assert.equal(second.configCreated, false);
      assert.equal(second.gitignoreUpdated, false);

      // config.json and .gitignore are byte-identical after the second run.
      assert.equal(await readRepoFile(second.root, 'config.json'), configAfterFirst);
      assert.equal(await readRepoFile(repo, '.gitignore'), gitignoreAfterFirst);
      assert.equal((await listDirs(second.root)).join(','), dirsAfterFirst);

      // The gitignore entry appears exactly once.
      const gitignore = await readRepoFile(repo, '.gitignore');
      const occurrences = gitignore.split(/\r?\n/).filter((line) => line.trim() === `${CONTEXT_DIR_NAME}/`).length;
      assert.equal(occurrences, 1);
    });
  });

  test('never overwrites a pre-existing config.json', async () => {
    await withTempRepo(async (repo) => {
      const contextRoot = path.join(repo, CONTEXT_DIR_NAME);
      await fs.promises.mkdir(contextRoot, { recursive: true });
      const customConfig = '{ "version": 99, "custom": true }\n';
      await fs.promises.writeFile(path.join(contextRoot, 'config.json'), customConfig, 'utf8');

      const result = await initializeContext(repo);

      // The user's config is preserved exactly and reported as not created.
      assert.equal(result.configCreated, false);
      assert.equal(await readRepoFile(result.root, 'config.json'), customConfig);

      // The rest of the structure is still initialized.
      assert.deepEqual(await listDirs(result.root), ['cache', 'index', 'knowledge', 'tasks', 'vectors']);
    });
  });

  test('appends the gitignore entry when the existing file lacks a trailing newline', async () => {
    await withTempRepo(async (repo) => {
      await fs.promises.writeFile(path.join(repo, '.gitignore'), 'node_modules/', 'utf8');

      const result = await initializeContext(repo);
      assert.equal(result.gitignoreUpdated, true);

      const lines = (await readRepoFile(repo, '.gitignore')).split(/\r?\n/).filter((line) => line.length > 0);
      assert.deepEqual(lines, ['node_modules/', `${CONTEXT_DIR_NAME}/`]);
    });
  });

  test('does not duplicate the entry when .gitignore already lists the directory without a trailing slash', async () => {
    await withTempRepo(async (repo) => {
      await fs.promises.writeFile(path.join(repo, '.gitignore'), `${CONTEXT_DIR_NAME}\n`, 'utf8');

      const result = await initializeContext(repo);
      assert.equal(result.gitignoreUpdated, false);

      const gitignore = await readRepoFile(repo, '.gitignore');
      // The pre-existing entry (`.lclSDE`, no trailing slash) is recognized as equivalent,
      // so no duplicate line is appended; exactly one equivalent entry remains.
      const occurrences = gitignore
        .split(/\r?\n/)
        .map((line) => line.trim().replaceAll('\\', '/'))
        .filter((line) => line === CONTEXT_DIR_NAME || line === `${CONTEXT_DIR_NAME}/`).length;
      assert.equal(occurrences, 1);
    });
  });

  test('throws a setup error when the repository path does not exist', async () => {
    await withTempRepo(async (repo) => {
      const missing = path.join(repo, 'does-not-exist');
      await assert.rejects(() => initializeContext(missing), /does not exist/i);
    });
  });

  test('throws a setup error when the repository path is a file, not a directory', async () => {
    await withTempRepo(async (repo) => {
      const filePath = path.join(repo, 'not-a-repo.txt');
      await fs.promises.writeFile(filePath, 'content', 'utf8');
      await assert.rejects(() => initializeContext(filePath), /not a directory/i);
    });
  });

  test('writes nothing outside the repository root', async () => {
    await withTempRepo(async (parent) => {
      const repo = path.join(parent, 'target-repo');
      await fs.promises.mkdir(repo);

      const result = await initializeContext(repo);

      // The context root is contained inside the repository.
      assert.ok(result.root.startsWith(repo + path.sep));

      // The parent directory gained only the repository itself; nothing leaked beside it.
      assert.deepEqual((await fs.promises.readdir(parent)).sort(), ['target-repo']);

      // The repository gained only the context directory and the gitignore entry.
      assert.deepEqual((await fs.promises.readdir(repo)).sort(), ['.gitignore', CONTEXT_DIR_NAME]);
    });
  });
});