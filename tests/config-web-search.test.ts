/**
 * Tests for web search configuration resolution (`src/config.ts`) and the search provider
 * factory (`src/search/index.ts`).
 *
 * Issue #23 validation requirements covered here:
 * - Test search provider initialization and configuration.
 * - Test backward compatibility with existing configs that have no `webSearch` block.
 * - Test provider selection and provider-specific settings through YAML configuration.
 * - Test the YAML → environment → default resolution order.
 * - Test invalid provider configuration (unsupported provider, invalid settings).
 * - Credentials are referenced by environment variable name only, never stored in YAML.
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { loadConfig, resolveWebSearchConfig } from '../src/config.js';
import { createSearchProvider } from '../src/search/index.js';
import { SearxngProvider } from '../src/search/searxng.js';
import type { WebSearchConfig } from '../src/types.js';
import { makeAppConfig, withEnv } from './helpers.js';

/** Builds an AppConfig with a webSearch block for resolution tests. */
function appWithWebSearch(webSearch: NonNullable<ReturnType<typeof makeAppConfig>['webSearch']>): ReturnType<typeof makeAppConfig> {
  const app = makeAppConfig();
  app.webSearch = webSearch;
  return app;
}

describe('resolveWebSearchConfig', () => {
  test('returns undefined when no webSearch block exists (backward compatibility)', () => {
    withEnv({ SEARXNG_BASE_URL: undefined }, () => {
      assert.equal(resolveWebSearchConfig(makeAppConfig()), undefined);
    });
  });

  test('returns undefined when web search is explicitly disabled', () => {
    withEnv({ SEARXNG_BASE_URL: undefined }, () => {
      assert.equal(resolveWebSearchConfig(appWithWebSearch({ enabled: false })), undefined);
    });
  });

  test('applies built-in defaults when enabled with no provider settings', () => {
    withEnv({ SEARXNG_BASE_URL: undefined }, () => {
      const resolved = resolveWebSearchConfig(appWithWebSearch({ enabled: true }));
      assert.ok(resolved);
      assert.equal(resolved.provider, 'searxng');
      assert.equal(resolved.providers.searxng.baseUrl, 'http://127.0.0.1:8080');
      assert.equal(resolved.providers.searxng.apiKeyEnv, 'SEARXNG_API_KEY');
      assert.equal(resolved.providers.searxng.timeoutMs, 180000); // falls back to agent.requestTimeoutMs
      assert.equal(resolved.providers.searxng.defaultMaxResults, 5);
    });
  });

  test('preserves the SEARXNG_BASE_URL environment fallback', () => {
    withEnv({ SEARXNG_BASE_URL: 'http://searxng.internal:8080' }, () => {
      const resolved = resolveWebSearchConfig(appWithWebSearch({ enabled: true }));
      assert.equal(resolved?.providers.searxng.baseUrl, 'http://searxng.internal:8080');
    });
  });

  test('YAML provider settings take precedence over environment fallbacks', () => {
    withEnv({ SEARXNG_BASE_URL: 'http://env-host:8080' }, () => {
      const resolved = resolveWebSearchConfig(appWithWebSearch({
        enabled: true,
        provider: 'searxng',
        providers: { searxng: { baseUrl: 'http://yaml-host:8080', timeoutMs: 45000, defaultMaxResults: 10 } }
      }));
      assert.equal(resolved?.providers.searxng.baseUrl, 'http://yaml-host:8080');
      assert.equal(resolved?.providers.searxng.timeoutMs, 45000);
      assert.equal(resolved?.providers.searxng.defaultMaxResults, 10);
    });
  });

  test('fails eagerly when an unsupported provider is selected', () => {
    withEnv({ SEARXNG_BASE_URL: undefined }, () => {
      assert.throws(() => resolveWebSearchConfig(appWithWebSearch({ enabled: true, provider: 'tavily' })), (error: Error) => {
        assert.match(error.message, /Unsupported web search provider: tavily/i);
        assert.match(error.message, /searxng/);
        return true;
      });
    });
  });

  test('does not validate the provider when web search is disabled', () => {
    // A disabled block must never fail validation, even with an unsupported provider name,
    // so disabling web search cannot affect other agent functionality.
    assert.equal(resolveWebSearchConfig(appWithWebSearch({ enabled: false, provider: 'tavily' })), undefined);
  });
});

describe('createSearchProvider factory', () => {
  test('returns undefined when web search is disabled (no config)', () => {
    assert.equal(createSearchProvider(undefined), undefined);
  });

  test('initializes the SearXNG provider when selected', () => {
    withEnv({ SEARXNG_BASE_URL: undefined }, () => {
      const provider = createSearchProvider(resolveWebSearchConfig(appWithWebSearch({ enabled: true })));
      assert.ok(provider);
      assert.equal(provider.name, 'searxng');
      assert.ok(provider instanceof SearxngProvider);
    });
  });

  test('fails with a clear error listing supported providers for an unknown provider name', () => {
    const config = { provider: 'tavily', providers: { searxng: { baseUrl: 'http://127.0.0.1:8080', apiKeyEnv: 'SEARXNG_API_KEY', timeoutMs: 5000, defaultMaxResults: 5 } } } as unknown as WebSearchConfig;
    assert.throws(() => createSearchProvider(config), (error: Error) => {
      assert.match(error.message, /Unsupported web search provider/i);
      assert.match(error.message, /searxng/);
      return true;
    });
  });
});

describe('loadConfig web search validation', () => {
  /** Writes a temporary YAML config outside the repository and returns its path. */
  function writeTempConfig(contents: string): string {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'sde-config-test-'));
    const file = path.join(dir, 'sde.config.yaml');
    fs.writeFileSync(file, contents, 'utf8');
    return file;
  }

  const baseEnv = () => ({
    LOCAL_REPO_PATH: process.cwd(),
    GITHUB_TOKEN: 'test-token',
    GITHUB_OWNER: 'test-owner',
    GITHUB_REPO: 'test-repo',
    SEARXNG_BASE_URL: undefined as string | undefined
  });

  test('loads a legacy config without a webSearch block and leaves web search disabled (backward compatibility)', () => {
    const file = writeTempConfig([
      'version: 1',
      'agent:',
      '  temperature: 0.2',
      'workflow:',
      '  stages: [design, implementation, tests]',
      ''
    ].join('\n'));
    withEnv(baseEnv(), () => {
      const cfg = loadConfig(file);
      assert.equal(cfg.webSearch, undefined);
      assert.equal(cfg.llm.provider, 'ollama');
    });
  });

  test('resolves the webSearch block from YAML when enabled', () => {
    const file = writeTempConfig([
      'version: 1',
      'agent:',
      '  requestTimeoutMs: 60000',
      'webSearch:',
      '  enabled: true',
      '  provider: searxng',
      '  providers:',
      '    searxng:',
      '      baseUrl: http://yaml-host:8080',
      '      apiKeyEnv: SEARXNG_API_KEY',
      '      timeoutMs: 15000',
      '      defaultMaxResults: 8',
      'workflow:',
      '  stages: [design]',
      ''
    ].join('\n'));
    withEnv(baseEnv(), () => {
      const cfg = loadConfig(file);
      assert.ok(cfg.webSearch);
      assert.equal(cfg.webSearch.provider, 'searxng');
      assert.equal(cfg.webSearch.providers.searxng.baseUrl, 'http://yaml-host:8080');
      assert.equal(cfg.webSearch.providers.searxng.timeoutMs, 15000);
      assert.equal(cfg.webSearch.providers.searxng.defaultMaxResults, 8);
    });
  });

  test('leaves web search disabled when the YAML block sets enabled: false', () => {
    const file = writeTempConfig([
      'version: 1',
      'agent: {}',
      'webSearch:',
      '  enabled: false',
      'workflow:',
      '  stages: [design]',
      ''
    ].join('\n'));
    withEnv(baseEnv(), () => {
      const cfg = loadConfig(file);
      assert.equal(cfg.webSearch, undefined);
    });
  });

  test('rejects an unsupported provider name in YAML with a validation error', () => {
    const file = writeTempConfig([
      'version: 1',
      'agent: {}',
      'webSearch:',
      '  enabled: true',
      '  provider: brave',
      'workflow:',
      '  stages: [design]',
      ''
    ].join('\n'));
    withEnv(baseEnv(), () => {
      assert.throws(() => loadConfig(file), (error: Error) => {
        assert.match(error.message, /Unsupported web search provider/i);
        return true;
      });
    });
  });

  test('rejects an out-of-range defaultMaxResults in YAML via schema validation', () => {
    const file = writeTempConfig([
      'version: 1',
      'agent: {}',
      'webSearch:',
      '  enabled: true',
      '  providers:',
      '    searxng:',
      '      defaultMaxResults: 21',
      'workflow:',
      '  stages: [design]',
      ''
    ].join('\n'));
    withEnv(baseEnv(), () => {
      assert.throws(() => loadConfig(file), (error: Error) => {
        assert.match(error.message, /defaultMaxResults/i);
        return true;
      });
    });
  });

  test('rejects a malformed baseUrl in YAML via schema validation', () => {
    const file = writeTempConfig([
      'version: 1',
      'agent: {}',
      'webSearch:',
      '  enabled: true',
      '  providers:',
      '    searxng:',
      '      baseUrl: not-a-url',
      'workflow:',
      '  stages: [design]',
      ''
    ].join('\n'));
    withEnv(baseEnv(), () => {
      assert.throws(() => loadConfig(file), (error: Error) => {
        assert.match(error.message, /baseUrl/i);
        return true;
      });
    });
  });
});
