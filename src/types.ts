/**
 * Names a workflow stage loaded from `sde.config.yaml` and `config/stages/<name>.md`.
 * It remains an open string so projects can add stages without changing the CLI types.
 */
export type StageName = string;

/**
 * Represents the validated, language-agnostic application configuration.
 * `agent` contains generic runtime/resource settings; `workflow` controls stage order
 * and publishing approvals. No field encodes a language-specific file or test rule.
 */
export interface AppConfig {
  /** Configuration schema version. */
  version: number;
  /** Generic Ollama execution and repository-tool settings. */
  agent: {
    /** Sampling temperature passed to the Ollama chat API. */
    temperature: number;
    /** Context-window size requested from the selected Ollama model. */
    numCtx: number;
    /** Number of tool calls between human continuation checkpoints; the agent has no fixed round/tool-call ceiling. */
    humanCheckpointEveryToolCalls: number;
    /** Maximum duration of one Ollama HTTP request in milliseconds. */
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
  /** Number of Ollama request/response rounds used by this stage. */
  rounds: number;
}
