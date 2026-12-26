/**
 * Tests for the provider factory (`src/llm/index.ts`): provider selection through configuration,
 * eager validation of the selected provider, unknown-provider errors, and capability descriptions.
 *
 * Issue #22 validation requirements covered here:
 * - Test provider initialization for Ollama.
 * - Test provider initialization for OpenAI.
 * - Test provider selection through YAML configuration (via resolved `LlmConfig`).
 * - Test missing and invalid API key handling.
 * - Test invalid provider configuration.
 * - Streaming handling is asserted to be explicitly described (non-streaming adapters) rather than silently assumed.
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { createProvider } from '../src/llm/index.js';
import { OllamaProvider } from '../src/llm/ollama.js';
import { OpenAiProvider } from '../src/llm/openai.js';
import { makeLlmConfig, withEnv, captureWarnings } from './helpers.js';

describe('createProvider factory', () => {
  test('initializes the Ollama provider when selected', () => {
    const provider = createProvider(makeLlmConfig({ provider: 'ollama' }));
    assert.equal(provider.name, 'ollama');
    assert.ok(provider instanceof OllamaProvider);
    assert.deepEqual(provider.capabilities, { toolCalling: true, supportsTemperature: true, contextLimitParam: 'numCtx', streaming: false });
  });

  test('initializes the OpenAI provider when its API key environment variable is set', () => {
    withEnv({ OPENAI_API_KEY: 'sk-test-key-not-real' }, () => {
      const provider = createProvider(makeLlmConfig({ provider: 'openai' }));
      assert.equal(provider.name, 'openai');
      assert.ok(provider instanceof OpenAiProvider);
      assert.deepEqual(provider.capabilities, { toolCalling: true, supportsTemperature: true, contextLimitParam: 'none', streaming: false });
    });
  });

  test('fails with a clear error when the OpenAI API key environment variable is missing', () => {
    withEnv({ OPENAI_API_KEY: undefined }, () => {
      assert.throws(
        () => createProvider(makeLlmConfig({ provider: 'openai' })),
        (error: Error) => {
          // The error must name the environment variable to set, and must never contain a key value.
          assert.match(error.message, /OPENAI_API_KEY/);
          assert.match(error.message, /environment/i);
          return true;
        }
      );
    });
  });

  test('fails with a clear error when the OpenAI API key environment variable is empty', () => {
    withEnv({ OPENAI_API_KEY: '' }, () => {
      assert.throws(
        () => createProvider(makeLlmConfig({ provider: 'openai' })),
        /OPENAI_API_KEY/
      );
    });
  });

  test('honors a custom apiKeyEnv variable name from configuration', () => {
    withEnv({ MY_CUSTOM_KEY: 'sk-custom', OPENAI_API_KEY: undefined }, () => {
      const provider = createProvider(makeLlmConfig({ provider: 'openai', openai: { apiKeyEnv: 'MY_CUSTOM_KEY' } }));
      assert.equal(provider.name, 'openai');
    });
    withEnv({ MY_CUSTOM_KEY: undefined, OPENAI_API_KEY: undefined }, () => {
      assert.throws(
        () => createProvider(makeLlmConfig({ provider: 'openai', openai: { apiKeyEnv: 'MY_CUSTOM_KEY' } })),
        /MY_CUSTOM_KEY/
      );
    });
  });

  test('fails with a clear error listing supported providers for an unknown provider name', () => {
    const config = makeLlmConfig({ provider: 'ollama' });
    (config as { provider: string }).provider = 'anthropic';
    assert.throws(
      () => createProvider(config),
      (error: Error) => {
        assert.match(error.message, /Unsupported LLM provider/i);
        assert.match(error.message, /ollama/);
        assert.match(error.message, /openai/);
        return true;
      }
    );
  });

  test('does not require OpenAI credentials when Ollama is the selected provider', () => {
    withEnv({ OPENAI_API_KEY: undefined }, () => {
      // Must not throw even though no OpenAI key exists: unselected providers are never initialized.
      const provider = createProvider(makeLlmConfig({ provider: 'ollama' }));
      assert.equal(provider.name, 'ollama');
    });
  });

  test('reports numCtx explicitly as unsupported for the OpenAI provider instead of dropping it silently', async () => {
    const warnings = await captureWarnings(() => {
      withEnv({ OPENAI_API_KEY: 'sk-test-key-not-real' }, () => {
        createProvider(makeLlmConfig({ provider: 'openai' }), { numCtx: 32768 });
      });
    });
    assert.equal(warnings.length, 1);
    assert.match(warnings[0]!, /numCtx/);
    assert.match(warnings[0]!, /openai/i);
  });

  test('does not warn about numCtx for the Ollama provider, which supports it', async () => {
    const warnings = await captureWarnings(() => {
      createProvider(makeLlmConfig({ provider: 'ollama' }), { numCtx: 32768 });
    });
    assert.equal(warnings.length, 0);
  });
});