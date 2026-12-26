/**
 * Tests for LLM provider configuration resolution (`src/config.ts`).
 *
 * Issue #22 validation requirements covered here:
 * - Test provider selection through YAML configuration.
 * - Test backward compatibility with existing Ollama configuration (no `llm` block).
 * - Test invalid provider configuration.
 * - Secrets are read from environment variables, never from YAML.
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { loadConfig, resolveLlmConfig } from '../src/config.js';
import { makeAppConfig, withEnv } from './helpers.js';

describe('resolveLlmConfig', () => {
  test('defaults to the Ollama provider with built-in defaults when no llm block exists (backward compatibility)', () => {
    withEnv({ OLLAMA_BASE_URL: undefined, OLLAMA_MODEL: undefined }, () => {
      const llm = resolveLlmConfig(makeAppConfig());
      assert.equal(llm.provider, 'ollama');
      assert.equal(llm.providers.ollama.baseUrl, 'http://127.0.0.1:11434');
      assert.equal(llm.providers.ollama.model, 'qwen3-coder:30b');
      assert.equal(llm.providers.ollama.timeoutMs, 180000); // falls back to agent.requestTimeoutMs
      assert.equal(llm.providers.openai.apiKeyEnv, 'OPENAI_API_KEY');
      assert.equal(llm.providers.openai.model, 'gpt-4.1');
      assert.equal(llm.providers.openai.timeoutMs, 120000);
    });
  });

  test('preserves OLLAMA_BASE_URL and OLLAMA_MODEL environment fallbacks', () => {
    withEnv({ OLLAMA_BASE_URL: 'http://ollama.internal:11434', OLLAMA_MODEL: 'llama3' }, () => {
      const llm = resolveLlmConfig(makeAppConfig());
      assert.equal(llm.providers.ollama.baseUrl, 'http://ollama.internal:11434');
      assert.equal(llm.providers.ollama.model, 'llama3');
    });
  });

  test('YAML provider settings take precedence over environment fallbacks', () => {
    withEnv({ OLLAMA_BASE_URL: 'http://env-host:11434', OLLAMA_MODEL: 'env-model' }, () => {
      const app = makeAppConfig({ llm: { provider: 'ollama', providers: { ollama: { baseUrl: 'http://yaml-host:11434', model: 'yaml-model' } } } });
      const llm = resolveLlmConfig(app);
      assert.equal(llm.providers.ollama.baseUrl, 'http://yaml-host:11434');
      assert.equal(llm.providers.ollama.model, 'yaml-model');
    });
  });

  test('selects the OpenAI provider from YAML and does not require Ollama settings to be reachable', () => {
    withEnv({ OPENAI_API_KEY: 'sk-test-key-not-real', OLLAMA_BASE_URL: undefined, OLLAMA_MODEL: undefined }, () => {
      const app = makeAppConfig({ llm: { provider: 'openai', providers: { openai: { model: 'gpt-4.1-mini', timeoutMs: 45000 } } } });
      const llm = resolveLlmConfig(app);
      assert.equal(llm.provider, 'openai');
      assert.equal(llm.providers.openai.model, 'gpt-4.1-mini');
      assert.equal(llm.providers.openai.timeoutMs, 45000);
    });
  });

  test('fails eagerly when the OpenAI provider is selected but its API key environment variable is unset', () => {
    withEnv({ OPENAI_API_KEY: undefined }, () => {
      const app = makeAppConfig({ llm: { provider: 'openai' } });
      assert.throws(() => resolveLlmConfig(app), (error: Error) => {
        assert.match(error.message, /OPENAI_API_KEY/);
        return true;
      });
    });
  });

  test('fails eagerly when the OpenAI API key environment variable is empty', () => {
    withEnv({ OPENAI_API_KEY: '' }, () => {
      const app = makeAppConfig({ llm: { provider: 'openai' } });
      assert.throws(() => resolveLlmConfig(app), /OPENAI_API_KEY/);
    });
  });

  test('does not require an OpenAI key when Ollama is selected', () => {
    withEnv({ OPENAI_API_KEY: undefined }, () => {
      const llm = resolveLlmConfig(makeAppConfig({ llm: { provider: 'ollama' } }));
      assert.equal(llm.provider, 'ollama');
    });
  });
});

describe('loadConfig provider validation', () => {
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
    OPENAI_API_KEY: undefined as string | undefined,
    OLLAMA_BASE_URL: undefined as string | undefined,
    OLLAMA_MODEL: undefined as string | undefined
  });

  test('loads a legacy config without an llm block and defaults to Ollama (backward compatibility)', () => {
    const file = writeTempConfig([
      'version: 1',
      'agent:',
      '  temperature: 0.2',
      '  numCtx: 8192',
      'workflow:',
      '  stages: [design, implementation, tests]',
      ''
    ].join('\n'));
    withEnv(baseEnv(), () => {
      const cfg = loadConfig(file);
      assert.equal(cfg.llm.provider, 'ollama');
      assert.equal(cfg.llm.providers.ollama.baseUrl, 'http://127.0.0.1:11434');
      assert.equal(cfg.llm.providers.ollama.model, 'qwen3-coder:30b');
      assert.equal(cfg.app.agent.temperature, 0.2);
    });
  });

  test('loads an OpenAI provider selection from YAML when the key environment variable is set', () => {
    const file = writeTempConfig([
      'version: 1',
      'agent:',
      '  temperature: 0.2',
      'llm:',
      '  provider: openai',
      '  providers:',
      '    openai:',
      '      apiKeyEnv: OPENAI_API_KEY',
      '      model: gpt-4.1',
      '      timeoutMs: 120000',
      'workflow:',
      '  stages: [design]',
      ''
    ].join('\n'));
    withEnv({ ...baseEnv(), OPENAI_API_KEY: 'sk-test-key-not-real' }, () => {
      const cfg = loadConfig(file);
      assert.equal(cfg.llm.provider, 'openai');
      assert.equal(cfg.llm.providers.openai.model, 'gpt-4.1');
    });
  });

  test('rejects an unsupported provider name in YAML with a validation error', () => {
    const file = writeTempConfig([
      'version: 1',
      'agent: {}',
      'llm:',
      '  provider: anthropic',
      'workflow:',
      '  stages: [design]',
      ''
    ].join('\n'));
    withEnv(baseEnv(), () => {
      assert.throws(() => loadConfig(file), (error: Error) => {
        // zod reports the enum violation for the provider field.
        assert.match(error.message, /provider/i);
        return true;
      });
    });
  });

  test('rejects an OpenAI selection in YAML when the API key environment variable is missing', () => {
    const file = writeTempConfig([
      'version: 1',
      'agent: {}',
      'llm:',
      '  provider: openai',
      'workflow:',
      '  stages: [design]',
      ''
    ].join('\n'));
    withEnv(baseEnv(), () => {
      assert.throws(() => loadConfig(file), /OPENAI_API_KEY/);
    });
  });
});