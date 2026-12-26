import 'dotenv/config';
import fs from 'node:fs';
import path from 'node:path';
import YAML from 'yaml';
import { z } from 'zod';
import type { AppConfig, LlmConfig, WebSearchConfig } from './types.js';

const schema = z.object({
  version: z.number().int().positive(),
  agent: z.object({
    temperature: z.number().min(0).max(2).default(0.1),
    numCtx: z.number().int().min(2048).default(32768),
    humanCheckpointEveryToolCalls: z.number().int().min(1).max(10000000).default(100),
    requestTimeoutMs: z.number().int().min(1000).default(180000),
    maxCommandTimeoutMs: z.number().int().min(1000).default(600000),
    maxContextChars: z.number().int().min(12000).default(100000),
    ignoredPaths: z.array(z.string()).default(['.git', 'node_modules', '.env', '.env.*', 'secrets'])
  }),
  webSearch: z.object({
    enabled: z.boolean().default(false),
    provider: z.string().min(1).default('searxng'),
    providers: z.object({
      searxng: z.object({
        baseUrl: z.string().url().optional(),
        apiKeyEnv: z.string().min(1).optional(),
        timeoutMs: z.number().int().min(1000).optional(),
        defaultMaxResults: z.number().int().min(1).max(20).optional()
      }).optional()
    }).optional()
  }).optional(),
  llm: z.object({
    provider: z.enum(['ollama', 'openai']).optional(),
    providers: z.object({
      ollama: z.object({
        baseUrl: z.string().url().optional(),
        model: z.string().min(1).optional(),
        timeoutMs: z.number().int().min(1000).optional()
      }).optional(),
      openai: z.object({
        apiKeyEnv: z.string().min(1).optional(),
        model: z.string().min(1).optional(),
        timeoutMs: z.number().int().min(1000).optional()
      }).optional()
    }).optional()
  }).optional(),
  workflow: z.object({
    stages: z.array(z.string().regex(/^[a-zA-Z0-9_-]+$/, 'Stage names may contain only letters, numbers, underscores, and hyphens.')).min(1),
    requireApprovalBeforePush: z.boolean().default(true),
    requireApprovalBeforePullRequest: z.boolean().default(true),
    maxChangedFiles: z.number().int().positive().default(100),
    maxDiffLines: z.number().int().positive().default(10000)
  })
});

/**
 * Holds the Markdown objectives and enforced tool permissions for one workflow stage.
 */
export interface StageInstructions {
  /** Human-readable objectives and constraints passed to the model for this stage. */
  instructions: string;
  /** Tool names the CLI exposes and permits while this stage is running. */
  allowedTools: string[];
}

/**
 * Holds the fully resolved runtime settings needed by GitHub, Git, and LLM provider services.
 * Values are loaded from `.env` and the YAML file, with paths normalized to absolute paths.
 */
export interface RuntimeConfig {
  /** Validated YAML application settings. */
  app: AppConfig;
  /** GitHub personal access token used by REST calls and the temporary Git askpass helper. */
  token: string;
  /** GitHub user or organization that owns the repository. */
  owner: string;
  /** GitHub repository name. */
  repo: string;
  /** Absolute filesystem path to the local Git clone. */
  repoPath: string;
  /** Resolved LLM provider selection and provider-specific settings. */
  llm: LlmConfig;
  /** Resolved web search provider selection and provider-specific settings; present only when web search is enabled. */
  webSearch?: WebSearchConfig;
  /** Prefix applied to locally created issue branches. */
  branchPrefix: string;
}

/**
 * Loads and validates application configuration and required environment variables.
 * @param configPath Path to the YAML configuration file, relative to the current directory by default.
 * @returns Runtime configuration with an absolute repository path and resolved service settings.
 * @throws If the YAML is invalid, a required environment variable is absent, or the repo path is not a Git worktree.
 * Processing: parses YAML, validates it with the schema, resolves environment settings, and verifies `.git` exists.
 */
export function loadConfig(configPath = 'sde.config.yaml'): RuntimeConfig {
  const raw = YAML.parse(fs.readFileSync(configPath, 'utf8'));
  const app = schema.parse(raw) as AppConfig;
  /**
   * Reads one mandatory environment variable.
   * @param key Environment variable name.
   * @returns The non-empty variable value.
   * @throws If the variable is unset or empty.
   * Processing: reads `process.env` and raises a setup-oriented error when missing.
   */
  const required = (key: string): string => {
    const value = process.env[key];
    if (!value) throw new Error(`Missing ${key}; copy .env.example to .env and configure it.`);
    return value;
  };
  const repoPath = path.resolve(required('LOCAL_REPO_PATH'));
  if (!fs.existsSync(path.join(repoPath, '.git'))) {
    throw new Error(`LOCAL_REPO_PATH is not a Git working tree: ${repoPath}`);
  }
  const llm = resolveLlmConfig(app);
  const webSearch = resolveWebSearchConfig(app);
  return {
    app,
    token: required('GITHUB_TOKEN'),
    owner: required('GITHUB_OWNER'),
    repo: required('GITHUB_REPO'),
    repoPath,
    llm,
    ...(webSearch ? { webSearch } : {}),
    branchPrefix: process.env.BRANCH_PREFIX ?? 'ai'
  };
}

/**
 * Resolves the active LLM provider selection and provider-specific settings.
 * @param app Validated YAML application settings, including the optional `llm` block.
 * @returns Fully populated provider configuration with defaults applied.
 * @throws If the selected provider is `openai` and its API key environment variable is unset or empty.
 * Processing: applies the resolution order YAML → environment → built-in default for Ollama
 * settings (preserving existing `OLLAMA_BASE_URL`/`OLLAMA_MODEL` behavior), and validates the
 * selected provider eagerly so misconfiguration fails before any workflow stage starts.
 */
export function resolveLlmConfig(app: AppConfig): LlmConfig {
  const provider = app.llm?.provider ?? 'ollama';
  const llm: LlmConfig = {
    provider,
    providers: {
      ollama: {
        baseUrl: app.llm?.providers?.ollama?.baseUrl ?? process.env.OLLAMA_BASE_URL ?? 'http://127.0.0.1:11434',
        model: app.llm?.providers?.ollama?.model ?? process.env.OLLAMA_MODEL ?? 'qwen3-coder:30b',
        timeoutMs: app.llm?.providers?.ollama?.timeoutMs ?? app.agent.requestTimeoutMs
      },
      openai: {
        apiKeyEnv: app.llm?.providers?.openai?.apiKeyEnv ?? 'OPENAI_API_KEY',
        model: app.llm?.providers?.openai?.model ?? 'gpt-4.1',
        timeoutMs: app.llm?.providers?.openai?.timeoutMs ?? 120000
      }
    }
  };
  if (provider === 'openai' && !process.env[llm.providers.openai.apiKeyEnv]) {
    throw new Error(`Missing ${llm.providers.openai.apiKeyEnv}; set the OpenAI API key in the environment (API keys are never read from sde.config.yaml).`);
  }
  return llm;
}

/**
 * Loads the Markdown instructions and enforced tool allowlist for one workflow stage.
 * @param stage Stage name used in `config/stages/<stage>.md`.
 * @returns The Markdown body and the stage's allowed tool names.
 * @throws If the stage name is invalid, the file/front matter is missing, or its metadata is invalid.
 * Processing: reads the Markdown file, parses its YAML front matter, validates `allowed_tools`, and returns the remaining body.
 */
export function loadStagePrompt(stage: string): StageInstructions {
  if (!/^[a-zA-Z0-9_-]+$/.test(stage)) throw new Error(`Invalid workflow stage name: ${stage}`);
  const file = path.resolve('config', 'stages', `${stage}.md`);
  if (!fs.existsSync(file)) throw new Error(`Missing stage prompt: ${file}`);
  const content = fs.readFileSync(file, 'utf8');
  const match = content.match(/^---\r?\n([\s\S]*?)\r?\n---(?:\r?\n|$)/);
  if (!match) throw new Error(`Stage prompt ${file} must begin with YAML front matter containing allowed_tools.`);

  let metadata: unknown;
  try {
    metadata = YAML.parse(match[1]!);
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    throw new Error(`Invalid YAML front matter in ${file}: ${detail}`);
  }

  const metadataSchema = z.object({
    allowed_tools: z.array(z.string().min(1)).min(1).refine((items: string[]) => new Set(items).size === items.length, {
      message: 'allowed_tools must not contain duplicate tool names.'
    })
  }).strict();
  const parsed = metadataSchema.safeParse(metadata);
  if (!parsed.success) {
    throw new Error(`Invalid stage metadata in ${file}: ${parsed.error.issues.map((issue: { message: string }) => issue.message).join('; ')}`);
  }

  const instructions = content.slice(match[0].length).trim();
  if (!instructions) throw new Error(`Stage prompt ${file} has no Markdown instructions after its YAML front matter.`);
  return { instructions, allowedTools: parsed.data.allowed_tools };
}

/**
 * Resolves the active web search provider selection and provider-specific settings.
 * @param app Validated YAML application settings, including the optional `webSearch` block.
 * @returns Fully populated web search configuration, or `undefined` when web search is disabled or absent.
 * @throws If the selected provider is unsupported; validation is eager so misconfiguration fails before any workflow stage starts.
 * Processing: applies the resolution order YAML → environment → built-in default for SearXNG
 * settings (preserving `SEARXNG_BASE_URL` behavior), and returns `undefined` unless `enabled: true`,
 * so disabling web search never affects other agent functionality.
 */
export function resolveWebSearchConfig(app: AppConfig): WebSearchConfig | undefined {
  if (!app.webSearch?.enabled) return undefined;
  const provider = app.webSearch.provider ?? 'searxng';
  if (provider !== 'searxng') {
    throw new Error(`Unsupported web search provider: ${provider}. Supported providers: searxng.`);
  }
  return {
    provider,
    providers: {
      searxng: {
        baseUrl: app.webSearch.providers?.searxng?.baseUrl ?? process.env.SEARXNG_BASE_URL ?? 'http://127.0.0.1:8080',
        apiKeyEnv: app.webSearch.providers?.searxng?.apiKeyEnv ?? 'SEARXNG_API_KEY',
        timeoutMs: app.webSearch.providers?.searxng?.timeoutMs ?? app.agent.requestTimeoutMs,
        defaultMaxResults: app.webSearch.providers?.searxng?.defaultMaxResults ?? 5
      }
    }
  };
}
