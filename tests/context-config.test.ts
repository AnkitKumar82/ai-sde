/**
 * Tests for project-local context configuration loading and validation (`src/context-config.ts`).
 *
 * Issue #5 validation requirements covered here:
 * - Test default configuration (missing file resolves to fully defaulted settings).
 * - Test partially specified configuration (specified values honored, the rest defaulted).
 * - Test invalid configuration values (actionable errors naming the offending path).
 * - Test missing configuration file (defaults returned; nothing written to disk).
 * - Test unsupported configuration versions (dedicated, actionable error).
 *
 * The suite runs on Node's built-in `node:test` runner via the existing `tsx` devDependency,
 * matching the conventions of the other test files; no new dependencies are introduced.
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { loadContextConfig, SUPPORTED_CONTEXT_CONFIG_VERSIONS } from '../src/context-config.js';
import { initializeContext, CONTEXT_DIR_NAME } from '../src/context.js';
import type { ContextConfig } from '../src/types.js';

/** Creates a fresh temporary directory to act as a target repository, cleaned up after `run` finishes. */
async function withTempRepo(run: (repo: string) => Promise<void>): Promise<void> {
  const repo = await fs.promises.mkdtemp(path.join(os.tmpdir(), 'lclsde-test-'));
  try {
    await run(repo);
  } finally {
    await fs.promises.rm(repo, { recursive: true, force: true });
  }
}

/** Writes a `.lclSDE/config.json` file inside a repository and returns its absolute path. */
async function writeConfig(repo: string, content: string): Promise<string> {
  const contextRoot = path.join(repo, CONTEXT_DIR_NAME);
  await fs.promises.mkdir(contextRoot, { recursive: true });
  const configPath = path.join(contextRoot, 'config.json');
  await fs.promises.writeFile(configPath, content, 'utf8');
  return configPath;
}

/** Returns the sorted list of all entry names directly inside a directory. */
async function listEntries(dir: string): Promise<string[]> {
  return (await fs.promises.readdir(dir)).sort();
}

describe('loadContextConfig — default configuration', () => {
  test('missing file resolves to the fully defaulted configuration without writing anything', async () => {
    await withTempRepo(async (repo) => {
      const config = await loadContextConfig(repo);

      assert.equal(config.version, 1);
      assert.equal(config.enabled, true);

      assert.equal(config.storage?.provider, 'lancedb');
      assert.equal(config.storage?.path, '.lclSDE/vectors');

      assert.equal(config.embeddings?.provider, 'ollama');
      assert.equal(config.embeddings?.model, 'nomic-embed-text');
      assert.equal(config.embeddings?.baseUrl, 'http://127.0.0.1:11434');

      assert.deepEqual(config.indexing?.include, []);
      assert.deepEqual(config.indexing?.exclude, ['node_modules', '.git', 'dist', 'build', 'coverage']);
      assert.equal(config.indexing?.maxFileSizeBytes, 1048576);

      assert.equal(config.chunking?.maxChars, 1200);
      assert.equal(config.chunking?.overlapChars, 200);

      assert.equal(config.retrieval?.topK, 10);
      assert.equal(config.retrieval?.minScore, 0.3);

      // The loader is read-only: no `.lclSDE` directory was created beside the repository content.
      assert.deepEqual(await listEntries(repo), []);
    });
  });

  test('the default configuration written by initializeContext loads back without errors', async () => {
    await withTempRepo(async (repo) => {
      const init = await initializeContext(repo);
      const config = await loadContextConfig(repo);

      // The freshly initialized project loads as a complete, valid configuration.
      assert.equal(config.version, 1);
      assert.equal(config.enabled, true);
      assert.equal(config.storage?.provider, 'lancedb');
      assert.equal(config.storage?.path, '.lclSDE/vectors');
      assert.equal(config.embeddings?.provider, 'ollama');
      assert.equal(config.embeddings?.model, 'nomic-embed-text');
      assert.equal(config.embeddings?.baseUrl, 'http://127.0.0.1:11434');
      assert.deepEqual(config.indexing?.exclude, ['node_modules', '.git', 'dist', 'build', 'coverage']);
      assert.equal(config.indexing?.maxFileSizeBytes, 1048576);
      assert.equal(config.retrieval?.topK, 10);
      assert.equal(config.retrieval?.minScore, 0.3);

      // The legacy directories block written by the initializer is preserved and valid.
      assert.equal(config.directories?.index, 'index');
      assert.equal(config.directories?.tasksHistory, 'tasks/history');
      assert.ok(init.configCreated);
    });
  });
});

describe('loadContextConfig — partially specified configuration', () => {
  test('honors specified values and defaults everything else', async () => {
    await withTempRepo(async (repo) => {
      await writeConfig(repo, JSON.stringify({
        version: 1,
        retrieval: { topK: 25 }
      }));

      const config = await loadContextConfig(repo);

      // The specified value is honored.
      assert.equal(config.retrieval?.topK, 25);

      // Everything else falls back to the documented defaults.
      assert.equal(config.version, 1);
      assert.equal(config.enabled, true);
      assert.equal(config.storage?.provider, 'lancedb');
      assert.equal(config.storage?.path, '.lclSDE/vectors');
      assert.equal(config.embeddings?.provider, 'ollama');
      assert.equal(config.embeddings?.model, 'nomic-embed-text');
      assert.equal(config.embeddings?.baseUrl, 'http://127.0.0.1:11434');
      assert.deepEqual(config.indexing?.include, []);
      assert.deepEqual(config.indexing?.exclude, ['node_modules', '.git', 'dist', 'build', 'coverage']);
      assert.equal(config.indexing?.maxFileSizeBytes, 1048576);
      assert.equal(config.retrieval?.minScore, 0.3);
    });
  });

  test('accepts the full configuration shape from the issue example', async () => {
    await withTempRepo(async (repo) => {
      const fullConfig = {
        version: 1,
        enabled: true,
        storage: { provider: 'lancedb', path: '.lclSDE/vectors' },
        embeddings: { provider: 'ollama', model: 'nomic-embed-text', baseUrl: 'http://127.0.0.1:11434' },
        indexing: { include: [], exclude: ['node_modules', '.git', 'dist', 'build', 'coverage'], maxFileSizeBytes: 1048576 },
        chunking: { maxChars: 1200, overlapChars: 200 },
        retrieval: { topK: 10, minScore: 0.3 }
      };
      await writeConfig(repo, JSON.stringify(fullConfig));

      const config = await loadContextConfig(repo);
      assert.deepEqual(config, fullConfig);
      assert.deepEqual(config.chunking, { maxChars: 1200, overlapChars: 200 });
    });
  });

  test('supports user-defined include and exclude patterns', async () => {
    await withTempRepo(async (repo) => {
      await writeConfig(repo, JSON.stringify({
        version: 1,
        indexing: { include: ['src/**/*.ts'], exclude: ['vendor', 'tmp'] }
      }));

      const config = await loadContextConfig(repo);
      assert.deepEqual(config.indexing?.include, ['src/**/*.ts']);
      assert.deepEqual(config.indexing?.exclude, ['vendor', 'tmp']);
      // Unspecified sibling settings still default.
      assert.equal(config.indexing?.maxFileSizeBytes, 1048576);
    });
  });

  test('supports configurable embedding provider, model, and storage location', async () => {
    await withTempRepo(async (repo) => {
      await writeConfig(repo, JSON.stringify({
        version: 1,
        storage: { provider: 'chroma', path: 'custom-vectors' },
        embeddings: { provider: 'openai', model: 'text-embedding-3-small', baseUrl: 'https://api.example.com:8443' }
      }));

      const config = await loadContextConfig(repo);
      assert.equal(config.storage?.provider, 'chroma');
      assert.equal(config.storage?.path, 'custom-vectors');
      assert.equal(config.embeddings?.provider, 'openai');
      assert.equal(config.embeddings?.model, 'text-embedding-3-small');
      assert.equal(config.embeddings?.baseUrl, 'https://api.example.com:8443');
    });
  });

  test('accepts optional embeddings.timeoutMs and embeddings.dimensions when present', async () => {
    await withTempRepo(async (repo) => {
      await writeConfig(repo, JSON.stringify({
        version: 1,
        embeddings: { provider: 'ollama', model: 'nomic-embed-text', timeoutMs: 5000, dimensions: 768 }
      }));

      const config = await loadContextConfig(repo);
      assert.equal(config.embeddings?.timeoutMs, 5000);
      assert.equal(config.embeddings?.dimensions, 768);
    });
  });

  test('leaves embeddings.timeoutMs and embeddings.dimensions absent by default', async () => {
    await withTempRepo(async (repo) => {
      const config = await loadContextConfig(repo);
      assert.equal(config.embeddings?.timeoutMs, undefined);
      assert.equal(config.embeddings?.dimensions, undefined);
    });
  });

  test('accepts a legacy configuration containing only version and directories', async () => {
    await withTempRepo(async (repo) => {
      await writeConfig(repo, JSON.stringify({
        version: 1,
        directories: {
          index: 'index',
          vectors: 'vectors',
          knowledge: 'knowledge',
          tasks: 'tasks',
          tasksHistory: 'tasks/history',
          cache: 'cache'
        }
      }));

      const config = await loadContextConfig(repo);
      assert.equal(config.version, 1);
      assert.equal(config.directories?.tasksHistory, 'tasks/history');
      // New sections are defaulted for legacy files.
      assert.equal(config.retrieval?.topK, 10);
      assert.equal(config.enabled, true);
    });
  });
});

describe('loadContextConfig — invalid configuration values', () => {
  test('rejects a non-positive retrieval.topK with an error naming the offending path', async () => {
    await withTempRepo(async (repo) => {
      await writeConfig(repo, JSON.stringify({ version: 1, retrieval: { topK: 0 } }));
      await assert.rejects(() => loadContextConfig(repo), /retrieval\.topK/);
    });
  });

  test('rejects a retrieval.minScore outside the inclusive range [0, 1]', async () => {
    await withTempRepo(async (repo) => {
      await writeConfig(repo, JSON.stringify({ version: 1, retrieval: { minScore: 1.5 } }));
      await assert.rejects(() => loadContextConfig(repo), /retrieval\.minScore/);

      await writeConfig(repo, JSON.stringify({ version: 1, retrieval: { minScore: -0.1 } }));
      await assert.rejects(() => loadContextConfig(repo), /retrieval\.minScore/);
    });
  });

  test('rejects wrong types with an error naming the offending path', async () => {
    await withTempRepo(async (repo) => {
      await writeConfig(repo, JSON.stringify({ version: 1, retrieval: { topK: 'ten' } }));
      await assert.rejects(() => loadContextConfig(repo), /retrieval\.topK/);

      await writeConfig(repo, JSON.stringify({ version: 1, enabled: 'yes' }));
      await assert.rejects(() => loadContextConfig(repo), /enabled/);

      await writeConfig(repo, JSON.stringify({ version: 1, indexing: { maxFileSizeBytes: -1 } }));
      await assert.rejects(() => loadContextConfig(repo), /indexing\.maxFileSizeBytes/);
    });
  });

  test('rejects invalid embeddings.timeoutMs and embeddings.dimensions values', async () => {
    await withTempRepo(async (repo) => {
      // timeoutMs must be an integer of at least 1000.
      await writeConfig(repo, JSON.stringify({ version: 1, embeddings: { timeoutMs: 10 } }));
      await assert.rejects(() => loadContextConfig(repo), /embeddings\.timeoutMs/);

      await writeConfig(repo, JSON.stringify({ version: 1, embeddings: { timeoutMs: 1500.5 } }));
      await assert.rejects(() => loadContextConfig(repo), /embeddings\.timeoutMs/);

      // dimensions must be a positive integer.
      await writeConfig(repo, JSON.stringify({ version: 1, embeddings: { dimensions: 0 } }));
      await assert.rejects(() => loadContextConfig(repo), /embeddings\.dimensions/);

      await writeConfig(repo, JSON.stringify({ version: 1, embeddings: { dimensions: -1 } }));
      await assert.rejects(() => loadContextConfig(repo), /embeddings\.dimensions/);
    });
  });

  test('rejects unknown top-level keys with an actionable error', async () => {
    await withTempRepo(async (repo) => {
      await writeConfig(repo, JSON.stringify({ version: 1, typoSection: { a: 1 } }));
      await assert.rejects(() => loadContextConfig(repo), /typoSection/);
    });
  });

  test('rejects malformed JSON with an error naming the configuration file', async () => {
    await withTempRepo(async (repo) => {
      const configPath = await writeConfig(repo, '{ "version": 1, broken');
      await assert.rejects(() => loadContextConfig(repo), (error: Error) => {
        assert.match(error.message, /Invalid JSON in context configuration/);
        assert.ok(error.message.includes(configPath));
        return true;
      });
    });
  });

  test('rejects a missing version field', async () => {
    await withTempRepo(async (repo) => {
      await writeConfig(repo, JSON.stringify({ enabled: true }));
      await assert.rejects(() => loadContextConfig(repo), /version/);
    });
  });

  test('rejects an invalid embeddings.baseUrl with an error naming the path', async () => {
    await withTempRepo(async (repo) => {
      await writeConfig(repo, JSON.stringify({ version: 1, embeddings: { baseUrl: 'not-a-url' } }));
      await assert.rejects(() => loadContextConfig(repo), /embeddings\.baseUrl/);
    });
  });
});

describe('loadContextConfig — unsupported configuration versions', () => {
  test('rejects a future version with an error listing the supported versions', async () => {
    await withTempRepo(async (repo) => {
      await writeConfig(repo, JSON.stringify({ version: 2 }));
      await assert.rejects(() => loadContextConfig(repo), (error: Error) => {
        assert.match(error.message, /Unsupported context configuration version: 2/);
        assert.match(error.message, /supported versions: 1/);
        return true;
      });
    });
  });

  test('rejects a non-positive version', async () => {
    await withTempRepo(async (repo) => {
      await writeConfig(repo, JSON.stringify({ version: 0 }));
      await assert.rejects(() => loadContextConfig(repo), /Unsupported context configuration version: 0/);

      await writeConfig(repo, JSON.stringify({ version: -1 }));
      await assert.rejects(() => loadContextConfig(repo), /Unsupported context configuration version: -1/);
    });
  });

  test('the supported version list contains exactly the versions the loader accepts', async () => {
    assert.deepEqual([...SUPPORTED_CONTEXT_CONFIG_VERSIONS], [1]);
    await withTempRepo(async (repo) => {
      for (const version of SUPPORTED_CONTEXT_CONFIG_VERSIONS) {
        await writeConfig(repo, JSON.stringify({ version }));
        const config = await loadContextConfig(repo);
        assert.equal(config.version, version);
      }
    });
  });
});

describe('loadContextConfig — never overwrites existing user configuration', () => {
  test('repeated loads leave a user configuration file byte-identical', async () => {
    await withTempRepo(async (repo) => {
      const custom = '{ "version": 1, "enabled": false, "retrieval": { "topK": 5, "minScore": 0.9 } }\n';
      const configPath = await writeConfig(repo, custom);

      const first = await loadContextConfig(repo);
      const second = await loadContextConfig(repo);
      const third = await loadContextConfig(repo);

      assert.equal(first.enabled, false);
      assert.equal(first.retrieval?.topK, 5);
      assert.equal(first.retrieval?.minScore, 0.9);
      assert.deepEqual(second, first);
      assert.deepEqual(third, first);

      // The file on disk is untouched by loading.
      assert.equal(await fs.promises.readFile(configPath, 'utf8'), custom);
    });
  });

  test('initializeContext preserves a pre-existing user config that the loader accepts', async () => {
    await withTempRepo(async (repo) => {
      const custom = JSON.stringify({ version: 1, enabled: false, retrieval: { topK: 3, minScore: 0.5 } });
      const configPath = await writeConfig(repo, custom);

      const init = await initializeContext(repo);
      assert.equal(init.configCreated, false);
      assert.equal(await fs.promises.readFile(configPath, 'utf8'), custom);

      // The user's file still loads with their values intact.
      const config = await loadContextConfig(repo);
      assert.equal(config.enabled, false);
      assert.equal(config.retrieval?.topK, 3);
      assert.equal(config.retrieval?.minScore, 0.5);
    });
  });
});

describe('loadContextConfig — storage path containment', () => {
  test('rejects a storage.path that escapes the repository root', async () => {
    await withTempRepo(async (repo) => {
      await writeConfig(repo, JSON.stringify({ version: 1, storage: { path: '../outside' } }));
      await assert.rejects(() => loadContextConfig(repo), (error: Error) => {
        assert.match(error.message, /storage\.path/);
        assert.match(error.message, /escapes repository root/i);
        return true;
      });
    });
  });

  test('rejects an absolute storage.path outside the repository root', async () => {
    await withTempRepo(async (repo) => {
      const outside = path.join(os.tmpdir(), 'lclsde-outside-vectors');
      await writeConfig(repo, JSON.stringify({ version: 1, storage: { path: outside } }));
      await assert.rejects(() => loadContextConfig(repo), /storage\.path/);
    });
  });

  test('accepts a storage.path contained inside the repository root', async () => {
    await withTempRepo(async (repo) => {
      await writeConfig(repo, JSON.stringify({ version: 1, storage: { path: 'custom/vectors' } }));
      const config = await loadContextConfig(repo);
      assert.equal(config.storage?.path, 'custom/vectors');
    });
  });
});

describe('loadContextConfig — type reuse', () => {
  test('the loaded configuration satisfies the shared ContextConfig type', async () => {
    await withTempRepo(async (repo) => {
      // Compile-time check: the loader's return type is the reusable ContextConfig type.
      const config: ContextConfig = await loadContextConfig(repo);
      assert.equal(config.version, 1);
    });
  });
});

describe('loadContextConfig — chunking configuration', () => {
  test('defaults maxChars to 1200 and overlapChars to 200 when unspecified', async () => {
    await withTempRepo(async (repo) => {
      const config = await loadContextConfig(repo);
      assert.equal(config.chunking?.maxChars, 1200);
      assert.equal(config.chunking?.overlapChars, 200);
    });
  });

  test('honors explicitly specified chunking values', async () => {
    await withTempRepo(async (repo) => {
      await writeConfig(repo, JSON.stringify({ version: 1, chunking: { maxChars: 500, overlapChars: 100 } }));
      const config = await loadContextConfig(repo);
      assert.equal(config.chunking?.maxChars, 500);
      assert.equal(config.chunking?.overlapChars, 100);
    });
  });

  test('rejects overlapChars greater than or equal to maxChars', async () => {
    await withTempRepo(async (repo) => {
      await writeConfig(repo, JSON.stringify({ version: 1, chunking: { maxChars: 100, overlapChars: 100 } }));
      await assert.rejects(() => loadContextConfig(repo), /overlapChars/);

      await writeConfig(repo, JSON.stringify({ version: 1, chunking: { maxChars: 100, overlapChars: 150 } }));
      await assert.rejects(() => loadContextConfig(repo), /overlapChars/);

      // The constraint is enforced even when the violation arises from the default overlap (200).
      await writeConfig(repo, JSON.stringify({ version: 1, chunking: { maxChars: 100 } }));
      await assert.rejects(() => loadContextConfig(repo), /overlapChars/);
    });
  });

  test('rejects a non-positive chunking.maxChars', async () => {
    await withTempRepo(async (repo) => {
      await writeConfig(repo, JSON.stringify({ version: 1, chunking: { maxChars: 0 } }));
      await assert.rejects(() => loadContextConfig(repo), /chunking\.maxChars/);

      await writeConfig(repo, JSON.stringify({ version: 1, chunking: { maxChars: -1 } }));
      await assert.rejects(() => loadContextConfig(repo), /chunking\.maxChars/);
    });
  });

  test('rejects a negative chunking.overlapChars', async () => {
    await withTempRepo(async (repo) => {
      await writeConfig(repo, JSON.stringify({ version: 1, chunking: { overlapChars: -1 } }));
      await assert.rejects(() => loadContextConfig(repo), /chunking\.overlapChars/);
    });
  });
});
