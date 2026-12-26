import type { LlmConfig } from '../types.js';
import { OllamaProvider } from './ollama.js';
import { OpenAiProvider } from './openai.js';
import type { LlmProvider } from './provider.js';

/** Provider names supported by the factory registry. */
const supportedProviders = ['ollama', 'openai'] as const;

/**
 * Creates and validates the configured LLM provider at application startup.
 * Only the selected provider is initialized; credentials for unselected providers
 * are never read or required.
 * @param llm Resolved provider-selection configuration from `sde.config.yaml` and the environment.
 * @param agent Optional agent settings used to report unsupported options explicitly (e.g. `numCtx` for OpenAI).
 * @returns An initialized provider implementing the common `LlmProvider` interface.
 * @throws If the provider is unsupported or its configuration (e.g. a missing API key) is invalid.
 * Processing: selects the provider by name, validates its configuration eagerly, and constructs only that adapter.
 */
export function createProvider(llm: LlmConfig, agent?: { numCtx?: number }): LlmProvider {
  switch (llm.provider) {
    case 'ollama': {
      const ollama = llm.providers.ollama;
      return new OllamaProvider(ollama.baseUrl, ollama.model);
    }
    case 'openai': {
      const openai = llm.providers.openai;
      const apiKey = process.env[openai.apiKeyEnv];
      if (!apiKey) {
        throw new Error(`Missing ${openai.apiKeyEnv}; set the OpenAI API key in the environment (API keys are never read from sde.config.yaml).`);
      }
      if (agent?.numCtx !== undefined) {
        console.warn(`[llm] agent.numCtx (${agent.numCtx}) has no OpenAI equivalent; OpenAI models use their own fixed context window. The value is ignored for the openai provider.`);
      }
      return new OpenAiProvider(openai.model, apiKey, openai.timeoutMs);
    }
    default: {
      throw new Error(`Unsupported LLM provider: ${String((llm as { provider?: unknown }).provider)}. Supported providers: ${supportedProviders.join(', ')}.`);
    }
  }
}

export { OllamaProvider } from './ollama.js';
export { OpenAiProvider } from './openai.js';
export type { ChatMessage, ChatRequest, ChatResponse, LlmProvider, ProviderCapabilities, ToolCall, ToolDefinition } from './provider.js';