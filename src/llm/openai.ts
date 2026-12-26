import OpenAI from 'openai';
import type { ChatMessage, ChatRequest, ChatResponse, LlmProvider, ProviderCapabilities, ToolCall, ToolDefinition } from './provider.js';

/** OpenAI Chat Completions wire-format tool call. */
type OpenAiWireToolCall = {
  id: string;
  type: 'function';
  function: { name: string; arguments: string };
};
/** OpenAI Chat Completions wire-format message. */
type OpenAiWireMessage = {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content?: string | null;
  tool_calls?: OpenAiWireToolCall[];
  tool_call_id?: string;
};

/**
 * Converts common conversation messages into the OpenAI Chat Completions wire format.
 * @param messages Common chat history.
 * @returns Wire-format messages; tool results are keyed by `tool_call_id` as OpenAI requires.
 * Processing: maps each message, re-wrapping normalized tool calls with JSON-string arguments.
 */
function toOpenAiMessages(messages: ChatMessage[]): OpenAiWireMessage[] {
  return messages.map((message) => {
    const wire: OpenAiWireMessage = { role: message.role };
    if (message.content !== undefined) wire.content = message.content;
    if (message.tool_calls?.length) {
      wire.tool_calls = message.tool_calls.map((call) => ({
        id: call.id,
        type: 'function',
        function: { name: call.name, arguments: typeof call.arguments === 'string' ? call.arguments : JSON.stringify(call.arguments ?? {}) }
      }));
    }
    if (message.role === 'tool' && message.tool_call_id !== undefined) wire.tool_call_id = message.tool_call_id;
    return wire;
  });
}

/**
 * Converts provider-neutral tool definitions into the OpenAI tools request format.
 * @param tools Common tool definitions.
 * @returns OpenAI-format tool wrappers; the inner function schema is already OpenAI-compatible.
 * Processing: wraps each definition in the `{ type: 'function', function: ... }` envelope.
 */
function toOpenAiTools(tools: ToolDefinition[]): OpenAI.Chat.Completions.ChatCompletionTool[] {
  return tools.map((definition) => ({
    type: 'function',
    function: {
      name: definition.function.name,
      description: definition.function.description,
      parameters: definition.function.parameters
    }
  }));
}

/**
 * Maps OpenAI SDK failures to concise, credential-free error messages.
 * @param error Unknown value thrown by the SDK or fetch layer.
 * @param model Model name for context.
 * @returns An Error suitable for the agent's `protocol_error` path.
 * Processing: classifies authentication, rate-limit, connection, timeout, and API errors
 * without echoing request headers, API keys, or full response bodies.
 */
function describeOpenAiError(error: unknown, model: string): Error {
  if (error instanceof OpenAI.AuthenticationError) {
    return new Error('OpenAI authentication failed. Check that the configured API key environment variable is set to a valid key.');
  }
  if (error instanceof OpenAI.RateLimitError) {
    return new Error(`OpenAI rate limit reached for model "${model}". The SDK retry budget was exhausted; retry later or reduce request volume.`);
  }
  if (error instanceof OpenAI.APIConnectionError) {
    return new Error(`Could not reach the OpenAI API for model "${model}". Check network connectivity and the base URL configuration.`);
  }
  if (error instanceof OpenAI.APIError) {
    const status = error.status ?? 'unknown';
    return new Error(`OpenAI API error (HTTP ${status}) for model "${model}": ${error.message}`);
  }
  if (error instanceof Error && error.name === 'AbortError') {
    return new Error(`OpenAI request timed out for model "${model}".`);
  }
  const detail = error instanceof Error ? error.message : String(error);
  return new Error(`OpenAI request failed for model "${model}": ${detail}`);
}

/**
 * OpenAI chat provider backed by the official `openai` TypeScript SDK.
 * The API key is read from an environment variable named by configuration and is
 * never stored in YAML, logged, or included in error messages.
 */
export class OpenAiProvider implements LlmProvider {
  /** Stable provider identifier. */
  readonly name = 'openai';
  /** OpenAI supports tool calling and temperature; `numCtx` has no direct equivalent (context is model-defined). */
  readonly capabilities: ProviderCapabilities = { toolCalling: true, supportsTemperature: true, contextLimitParam: 'none', streaming: false };
  /** Shared SDK client; per-request timeouts are passed to each `create` call. */
  private readonly client: OpenAI;

  /**
   * Creates an OpenAI provider.
   * @param model Chat model name, e.g. `gpt-4.1`.
   * @param apiKey API key read from the environment; never logged.
   * @param timeoutMs Default per-request timeout in milliseconds.
   */
  constructor(private readonly model: string, apiKey: string, timeoutMs: number) {
    this.client = new OpenAI({ apiKey, timeout: timeoutMs, maxRetries: 2 });
  }

  /**
   * Performs one non-streaming chat completion with tool calling.
   * @param request Common chat request.
   * @returns The normalized assistant message preserving OpenAI tool-call IDs.
   * @throws With a sanitized error that never contains the API key or request headers.
   * Processing: converts messages/tools to the OpenAI wire format, calls Chat Completions,
   * and normalizes `choices[0].message` (including multiple tool calls) into the common format.
   */
  async chat(request: ChatRequest): Promise<ChatResponse> {
    try {
      const completion = await this.client.chat.completions.create(
        {
          model: this.model,
          messages: toOpenAiMessages(request.messages) as OpenAI.Chat.Completions.ChatCompletionMessageParam[],
          tools: toOpenAiTools(request.tools),
          temperature: request.temperature,
          stream: false
        },
        { timeout: request.timeoutMs }
      );
      const choice = completion.choices?.[0];
      const message = choice?.message;
      if (!message) throw new Error('OpenAI returned a response without a valid assistant message.');
      return { message: this.normalizeAssistantMessage(message) };
    } catch (error) {
      throw describeOpenAiError(error, this.model);
    }
  }

  /**
   * Converts an OpenAI assistant message into the common chat message format.
   * @param message Raw assistant message from Chat Completions.
   * @returns Common message with normalized tool calls preserving real call IDs.
   * Processing: OpenAI tool-call arguments arrive as JSON strings; they are kept as-is and
   * parsed by the agent's existing argument normalizer.
   */
  private normalizeAssistantMessage(message: OpenAI.Chat.Completions.ChatCompletionMessage): ChatMessage {
    const normalized: ChatMessage = { role: 'assistant' };
    if (typeof message.content === 'string') normalized.content = message.content;
    if (message.tool_calls?.length) {
      // In openai SDK v5, `ChatCompletionMessageToolCall` is a union of function and
      // custom tool calls; only the function variant carries a `function` payload.
      // The agent's tool dispatcher executes function tools only, so custom tool calls
      // are filtered out explicitly rather than accessed unsafely.
      normalized.tool_calls = message.tool_calls
        .filter((call) => call.type === 'function')
        .map((call): ToolCall => ({
          id: call.id,
          name: call.function.name,
          arguments: call.function.arguments
        }));
    }
    return normalized;
  }
}