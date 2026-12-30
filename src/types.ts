/**
 * Names a workflow stage loaded from `sde.config.yaml` and `config/stages/<name>.md`.
 * It remains an open string so projects can add stages without changing the CLI types.
 */
export type StageName = string;

/**
 * Resolved web search provider selection and provider-specific settings.
 * Present on `RuntimeConfig` only when web search is enabled; secrets such as API keys
 * are never stored here — only the name of the environment variable that holds them.
 */
export interface WebSearchConfig {
  /** Active web search provider identifier. */
  provider: string;
  /** Provider-specific settings; only the selected provider is initialized at startup. */
  providers: {
    /** SearXNG server settings. */
    searxng: {
      /** Base URL of the SearXNG instance. */
      baseUrl: string;
      /** Name of the environment variable holding the API key, if the deployment requires one; the key itself is never read from YAML. */
      apiKeyEnv: string;
      /** Per-request timeout in milliseconds. */
      timeoutMs: number;
      /** Default number of results returned when a search request omits `maxResults`. */
      defaultMaxResults: number;
    };
  };
}

/**
 * Represents the validated, language-agnostic application configuration.
 * `agent` contains generic runtime/resource settings; `workflow` controls stage order
 * and publishing approvals. No field encodes a language-specific file or test rule.
 */
export interface AppConfig {
  /** Configuration schema version. */
  version: number;
  /** Generic LLM execution and repository-tool settings. */
  agent: {
    /** Sampling temperature passed to the selected LLM provider. */
    temperature: number;
    /** Context-window size requested from the selected model; providers without an equivalent report it explicitly. */
    numCtx: number;
    /** Number of tool calls between human continuation checkpoints; the agent has no fixed round/tool-call ceiling. */
    humanCheckpointEveryToolCalls: number;
    /** Maximum duration of one LLM request in milliseconds. */
    requestTimeoutMs: number;
    /** Maximum duration of one local command in milliseconds. */
    maxCommandTimeoutMs: number;
    /** Approximate conversation character budget before context compaction. */
    maxContextChars: number;
    /** Repository-relative patterns excluded from agent file tools and final Git preview/commit staging. */
    ignoredPaths: string[];
  };
  /** Workflow sequencing, publishing approvals, and generic diff-size limits. */
  workflow: {
    /** Ordered stage names; each must have a corresponding Markdown instruction file. */
    stages: StageName[];
    /** Whether the user must approve pushing a local commit to GitHub. */
    requireApprovalBeforePush: boolean;
    /** Whether the user must approve creating a pull request. */
    requireApprovalBeforePullRequest: boolean;
    /** Maximum changed-file count accepted before publishing. */
    maxChangedFiles: number;
    /** Maximum diff-line count accepted before publishing. */
    maxDiffLines: number;
  };
  /**
   * Optional web search settings from `sde.config.yaml`. The block is optional and disabled
   * by default so existing configs keep validating and existing workflows are unaffected;
   * `loadConfig` resolves it (YAML → environment → built-in defaults) into `RuntimeConfig.webSearch`
   * only when `enabled: true`.
   */
  webSearch?: {
    /** Whether the `web_search` tool is available; defaults to `false` for backward compatibility. */
    enabled?: boolean;
    /** Active web search provider; defaults to `searxng`. */
    provider?: string;
    /** Provider-specific overrides; only the selected provider is initialized at startup. */
    providers?: {
      /** SearXNG overrides. */
      searxng?: { baseUrl?: string; apiKeyEnv?: string; timeoutMs?: number; defaultMaxResults?: number };
    };
  };
  /**
   * Optional provider-selection settings from `sde.config.yaml`. Values are optional so
   * existing configs without an `llm` block keep validating; `loadConfig` resolves them
   * (YAML → environment → built-in defaults) into the fully populated `RuntimeConfig.llm`.
   */
  llm?: {
    /** Active LLM provider; defaults to `ollama` for backward compatibility. */
    provider?: 'ollama' | 'openai';
    /** Provider-specific overrides; only the selected provider is initialized at startup. */
    providers?: {
      /** Local Ollama overrides. */
      ollama?: { baseUrl?: string; model?: string; timeoutMs?: number };
      /** Hosted OpenAI overrides. */
      openai?: { apiKeyEnv?: string; model?: string; timeoutMs?: number };
    };
  };
}

/**
 * Normalized GitHub issue data used by the workflow and injected into the LLM prompt.
 * The shape intentionally contains only fields relevant to issue selection and planning.
 */
export interface GitHubIssue {
  /** GitHub's repository-local issue number. */
  number: number;
  /** Issue title. */
  title: string;
  /** Issue Markdown body, or `null` when no description exists. */
  body: string | null;
  /** Browser URL for the issue. */
  html_url: string;
  /** Issue author's login, or `null` if GitHub did not provide an author. */
  user: { login: string } | null;
  /** Issue labels normalized to objects containing a label name. */
  labels: Array<{ name?: string }>;
}

/**
 * Resolved LLM provider selection and provider-specific settings.
 * The active provider is chosen through `sde.config.yaml` (`llm.provider`); secrets such as
 * API keys are never stored here — only the name of the environment variable that holds them.
 */
export interface LlmConfig {
  /** Active LLM provider identifier. */
  provider: 'ollama' | 'openai';
  /** Provider-specific settings; only the selected provider is initialized at startup. */
  providers: {
    /** Local Ollama server settings. */
    ollama: {
      /** Base URL of the Ollama server. */
      baseUrl: string;
      /** Model name/tag used for chat requests. */
      model: string;
      /** Per-request timeout in milliseconds. */
      timeoutMs: number;
    };
    /** Hosted OpenAI settings. */
    openai: {
      /** Name of the environment variable holding the API key; the key itself is never read from YAML. */
      apiKeyEnv: string;
      /** Chat model name, e.g. `gpt-4.1`. */
      model: string;
      /** Per-request timeout in milliseconds. */
      timeoutMs: number;
    };
  };
}

/**
 * Captures the outcome of one LLM-controlled workflow stage.
 * A stage is complete only when the model explicitly emits its completion protocol;
 * an explicit human stop and malformed completion protocol are distinct non-success states.
 */
export interface StageResult {
  /** Final stage outcome used by the orchestrator to decide whether to continue. */
  status: 'complete' | 'blocked' | 'user_stopped' | 'protocol_error';
  /** Final evidence-based model response or failure explanation. */
  text: string;
  /** Number of tool calls executed during this stage. */
  toolCalls: number;
  /** Number of LLM request/response rounds used by this stage. */
  rounds: number;
}

/**
 * Validated content of the project-local `.lclSDE/config.json` file. The shape is defined by the
 * zod schema in `src/context-config.ts`, which applies defaults for every omitted setting, so
 * `loadContextConfig` always returns a fully populated configuration. Context Manager components
 * import this single reusable type instead of declaring their own settings shapes.
 */
export interface ContextConfig {
  /** Configuration schema version; must be one of the versions listed in `SUPPORTED_CONTEXT_CONFIG_VERSIONS`. */
  version: number;
  /** Whether project context indexing and retrieval are active; defaults to `true`. */
  enabled?: boolean;
  /** Vector storage backend selection; defaults to the `lancedb` provider at `.lclSDE/vectors`. */
  storage?: {
    /** Storage backend identifier (e.g. `lancedb`); defaults to `lancedb`. */
    provider?: string;
    /** Repository-relative location of the vector store; must resolve inside the repository root. Defaults to `.lclSDE/vectors`. */
    path?: string;
  };
  /** Embedding provider selection; defaults to a local Ollama embedding server. */
  embeddings?: {
    /** Embedding provider identifier (e.g. `ollama`); defaults to `ollama`. */
    provider?: string;
    /** Embedding model name/tag (e.g. `nomic-embed-text`); defaults to `nomic-embed-text`. */
    model?: string;
    /** Base URL of the embedding server; defaults to `http://127.0.0.1:11434`. */
    baseUrl?: string;
    /** Per-request timeout in milliseconds for embedding requests; must be an integer of at least 1000; defaults to 120000. */
    timeoutMs?: number;
    /** Expected number of components per embedding vector; when set, vectors with a different length are rejected; must be a positive integer. */
    dimensions?: number;
  };
  /** Repository scanning settings for the indexer. */
  indexing?: {
    /** User-defined include patterns; when non-empty, only matching repository files are indexed. Defaults to `[]`. */
    include?: string[];
    /** User-defined exclude patterns skipped during indexing. Defaults to `['node_modules', '.git', 'dist', 'build', 'coverage']`. */
    exclude?: string[];
    /** Maximum size of an indexable file in bytes; defaults to 1048576 (1 MiB). */
    maxFileSizeBytes?: number;
  };
  /** Text chunking settings for the document chunker (`src/context-manager/chunker.ts`). */
  chunking?: {
    /** Maximum number of characters per chunk; must be a positive integer; defaults to 1200. */
    maxChars?: number;
    /** Maximum number of characters repeated from the previous chunk at the head of the next one; must be a non-negative integer less than `maxChars`; defaults to 200. */
    overlapChars?: number;
  };
  /** Retrieval tuning settings. */
  retrieval?: {
    /** Maximum number of results returned per retrieval query; defaults to 10. */
    topK?: number;
    /** Minimum similarity score for a result to be kept, in the inclusive range [0, 1]; defaults to 0.3. */
    minScore?: number;
  };
  /**
   * Legacy repository-relative directory names used by the context subsystem, relative to `.lclSDE`.
   * Optional: user configuration files that omit this block remain valid.
   */
  directories?: {
    /** Directory holding context indexing data. */
    index: string;
    /** Directory holding vector database files. */
    vectors: string;
    /** Directory holding generated knowledge artifacts. */
    knowledge: string;
    /** Directory holding task records. */
    tasks: string;
    /** Directory holding task history records. */
    tasksHistory: string;
    /** Directory holding disposable cache data. */
    cache: string;
  };
}
