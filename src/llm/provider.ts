/**
 * Provider-independent LLM abstraction.
 *
 * The agent orchestration layer (`src/agent.ts`) interacts only with the types and
 * `LlmProvider` interface defined here. Provider-specific wire formats (Ollama's
 * `/api/chat` protocol, OpenAI's Chat Completions API) are converted to and from
 * these common shapes inside each adapter, so new providers can be added without
 * modifying the agent, tool definitions, or workflow stages.
 */

/** Generic JSON object used for tool schemas and decoded tool arguments. */
export type JsonObject = Record<string, unknown>;

/**
 * Describes a function tool in the provider-neutral JSON-schema format.
 * This is the common internal representation; adapters convert it to the
 * provider-specific request format (both Ollama and OpenAI already accept
 * this exact shape, so conversion is identity for both today).
 */
export type ToolDefinition = {
  type: 'function';
  function: {
    name: string;
    description: string;
    parameters: JsonObject;
  };
};

/**
 * One normalized model-generated function/tool invocation.
 * `id` is always present: OpenAI supplies real call IDs, and the Ollama adapter
 * synthesizes stable ones because its protocol carries none.
 */
export type ToolCall = {
  /** Correlation ID linking this call to its `role: 'tool'` result message. */
  id: string;
  /** Tool name as declared in the tool definition. */
  name: string;
  /** Raw arguments: an object or a serialized JSON string, parsed by the agent. */
  arguments: unknown;
};

/**
 * One message in the provider-neutral chat conversation.
 * It is a superset of both providers' wire formats:
 * - Ollama tool results use `tool_name`; OpenAI tool results use `tool_call_id`.
 * - Assistant tool calls use the normalized `ToolCall` shape.
 */
export type ChatMessage = {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content?: string;
  /** Present on assistant messages that request tool execution. */
  tool_calls?: ToolCall[];
  /** Present on tool-result messages; correlates with `ToolCall.id` (OpenAI requires it). */
  tool_call_id?: string;
  /** Present on tool-result messages; the tool name (Ollama correlates by name). */
  tool_name?: string;
};

/**
 * Describes what the selected provider/model supports so unsupported options are
 * handled explicitly rather than silently ignored.
 */
export type ProviderCapabilities = {
  /** Whether the provider supports function/tool calling. */
  toolCalling: boolean;
  /** Whether the provider accepts a sampling temperature. */
  supportsTemperature: boolean;
  /** How the provider consumes the configured context budget, if at all. */
  contextLimitParam: 'numCtx' | 'none';
  /** Whether the adapter currently implements streaming aggregation. */
  streaming: boolean;
};

/**
 * Common request passed by the agent to any provider.
 * Provider-specific options (e.g. Ollama's `num_ctx`) are mapped here explicitly;
 * adapters that cannot honor an option must report it, not drop it silently.
 */
export type ChatRequest = {
  /** Full conversation history in the common message format. */
  messages: ChatMessage[];
  /** Provider-neutral tool definitions offered to the model. */
  tools: ToolDefinition[];
  /** Sampling temperature from `agent.temperature`. */
  temperature: number;
  /** Per-request timeout in milliseconds; the adapter enforces it. */
  timeoutMs: number;
  /** Context-window budget from `agent.numCtx`; may be unsupported by some providers. */
  numCtx?: number;
};

/** Common response returned by any provider. */
export type ChatResponse = {
  /** The assistant message, with tool calls normalized to `ToolCall`. */
  message: ChatMessage;
};

/**
 * The common LLM provider interface. Implementations encapsulate all
 * provider-specific request/response handling, authentication, and error mapping.
 */
export interface LlmProvider {
  /** Stable provider identifier used in configuration and logs. */
  readonly name: string;
  /** Capability description for the selected provider. */
  readonly capabilities: ProviderCapabilities;
  /**
   * Performs one non-streaming chat completion round.
   * @param request Common chat request including messages, tools, and options.
   * @returns The normalized assistant message.
   * @throws With a sanitized, provider-specific error message that never contains credentials.
   */
  chat(request: ChatRequest): Promise<ChatResponse>;
}