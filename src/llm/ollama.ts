import type { ChatMessage, ChatRequest, ChatResponse, LlmProvider, ProviderCapabilities, ToolCall } from './provider.js';

/** Ollama `/api/chat` wire-format tool call; Ollama provides no call IDs. */
type OllamaWireToolCall = { function?: { name?: string; arguments?: unknown } };
/** Ollama `/api/chat` wire-format message. */
type OllamaWireMessage = {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content?: string;
  tool_calls?: OllamaWireToolCall[];
  tool_name?: string;
};

/**
 * Converts common conversation messages into the Ollama `/api/chat` wire format.
 * @param messages Common chat history.
 * @returns Wire-format messages; `tool_call_id` is stripped because Ollama correlates tool results by `tool_name`.
 * Processing: maps each message, dropping common-only fields and re-wrapping normalized tool calls.
 */
function toOllamaMessages(messages: ChatMessage[]): OllamaWireMessage[] {
  return messages.map((message) => {
    const wire: OllamaWireMessage = { role: message.role };
    if (message.content !== undefined) wire.content = message.content;
    if (message.tool_name !== undefined) wire.tool_name = message.tool_name;
    if (message.tool_calls?.length) {
      wire.tool_calls = message.tool_calls.map((call) => ({ function: { name: call.name, arguments: call.arguments } }));
    }
    return wire;
  });
}

/**
 * Ollama chat provider backed by the local `/api/chat` endpoint.
 * This adapter owns the Ollama-specific request body, response parsing, and
 * tool-call ID synthesis; the agent layer never sees Ollama wire details.
 */
export class OllamaProvider implements LlmProvider {
  /** Stable provider identifier. */
  readonly name = 'ollama';
  /** Ollama supports tool calling, temperature, and `num_ctx`; streaming is not aggregated here. */
  readonly capabilities: ProviderCapabilities = { toolCalling: true, supportsTemperature: true, contextLimitParam: 'numCtx', streaming: false };
  /** Monotonic counter used to synthesize stable tool-call IDs (Ollama provides none). */
  private synthesizedCallId = 0;

  /**
   * Creates an Ollama provider.
   * @param baseUrl Base URL of the Ollama server, e.g. `http://127.0.0.1:11434`.
   * @param model Model name/tag used for chat requests.
   */
  constructor(private readonly baseUrl: string, private readonly model: string) {}

  /**
   * Performs one non-streaming chat completion against `/api/chat`.
   * @param request Common chat request.
   * @returns The normalized assistant message with synthesized tool-call IDs.
   * @throws With a sanitized error describing HTTP failures, timeouts, or malformed responses; never contains credentials.
   * Processing: posts the wire-format body with an abort timer, parses the response, and normalizes tool calls.
   */
  async chat(request: ChatRequest): Promise<ChatResponse> {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), request.timeoutMs);
    try {
      const response = await fetch(`${this.baseUrl.replace(/\/$/, '')}/api/chat`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({
          model: this.model,
          stream: false,
          messages: toOllamaMessages(request.messages),
          tools: request.tools,
          options: { temperature: request.temperature, num_ctx: request.numCtx }
        })
      });
      if (!response.ok) throw new Error(`Ollama HTTP ${response.status}: ${await response.text()}`);
      const data = await response.json() as { message?: OllamaWireMessage };
      const message = data.message;
      if (!message || message.role !== 'assistant') {
        throw new Error('Ollama returned a response without a valid assistant message.');
      }
      return { message: this.normalizeAssistantMessage(message) };
    } catch (error) {
      throw this.describeError(error, request.timeoutMs);
    } finally {
      clearTimeout(timer);
    }
  }

  /**
   * Converts an Ollama assistant wire message into the common chat message format.
   * @param message Raw assistant message from `/api/chat`.
   * @returns Common message with normalized, ID-bearing tool calls.
   * Processing: Ollama tool calls carry no IDs, so each is assigned a stable synthesized ID
   * (`ollama-call-<counter>`) that the agent uses for tool-result correlation.
   */
  private normalizeAssistantMessage(message: OllamaWireMessage): ChatMessage {
    const normalized: ChatMessage = { role: 'assistant' };
    if (message.content !== undefined) normalized.content = message.content;
    if (message.tool_calls?.length) {
      normalized.tool_calls = message.tool_calls.map((call): ToolCall => ({
        id: `ollama-call-${++this.synthesizedCallId}`,
        name: call.function?.name ?? '',
        arguments: call.function?.arguments
      }));
    }
    return normalized;
  }

  /**
   * Maps transport/HTTP failures to a concise, credential-free error message.
   * @param error Unknown value thrown by fetch or response parsing.
   * @param timeoutMs Request timeout that was in force.
   * @returns An Error suitable for the agent's `protocol_error` path.
   * Processing: detects aborts (timeout) and otherwise preserves the underlying message.
   */
  private describeError(error: unknown, timeoutMs: number): Error {
    if (error instanceof Error && error.name === 'AbortError') {
      return new Error(`Ollama request timed out after ${timeoutMs}ms.`);
    }
    const detail = error instanceof Error ? error.message : String(error);
    return new Error(`Ollama request failed: ${detail}`);
  }
}