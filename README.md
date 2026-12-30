# Local SDE CLI

A local-first GitHub issue-to-PR coding agent written in TypeScript. GitHub REST calls use Node.js built-in `fetch`; no Octokit or other GitHub SDK is used. LLM interactions go through a provider abstraction: a locally hosted Ollama model (default) or a hosted OpenAI model, selectable in `sde.config.yaml`. The CLI supplies a general-purpose set of repository and process tools; the model decides which tools to use, what code and tests are appropriate, and whether each stage is complete. The agent orchestration layer, tool definitions, tool execution, conversation history, and stage management are independent of the selected provider.

## Operating model

1. Verify GitHub credentials and repository access.
2. List open issues and let you select one.
3. Create a local branch from the current checked-out branch. The name includes a 12-character cryptographically random suffix so concurrent or repeated runs for the same issue do not request the same branch name.
4. Run the configured, editable Markdown stages (`design`, `implementation`, `tests`, `github-push`, `review`).
5. For each stage, the LLM inspects evidence, chooses the applicable tools and actions, performs the work, and returns a completion or blocked decision.
6. The `github-push` readiness stage determines which repository support/configuration files and ignore/exclusion mechanisms are appropriate for the detected ecosystem; it makes justified changes but does not publish.
7. Have the final read-only review inspect all changes, then show a bounded file/stat summary and ask for approval before commit, push, and PR creation.

The CLI does **not** require `src/`, `tests/`, `package.json`, a particular language, a particular test framework, or a fixed test command. Those decisions belong to the LLM based on the issue and repository. The CLI retains only generic runtime constraints: repository path boundaries, configured ignored paths, per-request/per-command timeouts, human continuation checkpoints, diff-size limits, and user approval for publishing actions.

## Toolset provided to the LLM

| Tool | Purpose |
|---|---|
| `get_repository_info` | Current branch, HEAD, and working-tree state |
| `get_environment` | OS, architecture, and Node runtime details |
| `find_executable` | Discover whether a local executable is available on PATH |
| `list_files` | Inspect repository files and directories |
| `search_files` | Search repository text for a literal string |
| `get_file_info` | Inspect file/directory metadata |
| `read_file` | Read text files or line ranges |
| `write_file` | Create or replace files |
| `append_file` | Append content to files |
| `replace_in_file` | Perform exact text replacements |
| `create_directory` | Create directories and parent directories |
| `move_path` | Move or rename repository paths |
| `copy_path` | Copy files or directory trees |
| `delete_path` | Delete paths inside the repository, subject to ignored-path protection |
| `run_command` | Run any locally installed executable with a separate argument array |
| `git_status` | Inspect working-tree status |
| `git_diff` | Inspect unstaged or staged changes |
| `git_log` | Inspect recent commits |
| `git_branches` | Inspect local and remote-tracking branches |
| `web_search` | Search the web for external documentation and references (disabled by default; see [Web search](#web-search)) |

`run_command` has no language-specific allowlist and does not interpolate model-provided arguments into a shell command. It accepts an executable name and an array of arguments, and runs with a working directory constrained to the local repository. This supports tools such as npm, pnpm, yarn, bun, Go, Python, Rust, Java, .NET, Make, and other executables installed on the machine. Availability is determined at runtime by the model using the tools.

The LLM must follow each tool's JSON schema. For example, `write_file` takes `{ "path": "src/example.ts", "content": "..." }`; source code belongs in `content`, never in `path`. `run_command` takes `{ "program": "npm", "args": ["test"] }`.

## Implementation notes

- The project is implemented in TypeScript with strict compiler settings.
- GitHub REST requests use the built-in Node.js `fetch` API and typed request/response interfaces; no GitHub SDK is installed.
- Other small runtime dependencies are used for CLI parsing/prompts, `.env` loading, YAML parsing, and configuration validation.
- Public types, functions, and class methods include documentation comments describing purpose, inputs, outputs, errors, and processing.

## Requirements

- Node.js 20+
- Git
- An LLM provider: Ollama running locally with a coding model that supports `/api/chat` tool calling (default), **or** an OpenAI API key for hosted models
- An existing local clone of the configured GitHub repository
- A GitHub fine-grained PAT

GitHub account passwords are not accepted for API or Git-over-HTTPS authentication. Create a fine-grained PAT with access to the target repository and permissions:
- Metadata: read
- Issues: read
- Contents: read and write
- Pull requests: read and write

The token is read from `.env`, never written into the Git remote URL, and supplied to a temporary Git askpass helper only during `git push`.

## Setup

```bash
npm install
npm run typecheck
npm run build
# Remove a previous global link if it points to an older CLI checkout.
npm unlink -g local-sde-cli
npm link
sde --version  # should print 0.2.3
cp .env.example .env
# Edit .env and sde.config.yaml
ollama serve
ollama pull qwen3-coder:30b
```

Configure `.env`:

```dotenv
GITHUB_TOKEN=github_pat_xxx
GITHUB_OWNER=your-org-or-user
GITHUB_REPO=your-repository
LOCAL_REPO_PATH=/absolute/path/to/your/clone
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=qwen3-coder:30b
BRANCH_PREFIX=ai
# Required only when sde.config.yaml selects the OpenAI provider (llm.provider: openai):
OPENAI_API_KEY=sk-...
```

The repository path must point to a clean Git working tree. The CLI intentionally refuses to start when there are uncommitted changes, so it does not mix existing work with agent changes.

## LLM providers

The CLI supports two LLM providers out of the box:

| Provider | Selection | Authentication | Notes |
|---|---|---|---|
| `ollama` (default) | `llm.provider: ollama` | None (local server) | Existing behavior; `OLLAMA_BASE_URL`/`OLLAMA_MODEL` env vars still apply |
| `openai` | `llm.provider: openai` | `OPENAI_API_KEY` environment variable (name configurable via `llm.providers.openai.apiKeyEnv`) | Uses the official `openai` TypeScript SDK; supports tool calling and multiple tool calls per response |

Provider selection and provider-specific settings live in the `llm` block of `sde.config.yaml`:

```yaml
llm:
  provider: ollama            # or: openai
  providers:
    ollama:
      baseUrl: http://127.0.0.1:11434   # falls back to OLLAMA_BASE_URL, then this default
      model: qwen3-coder:30b             # falls back to OLLAMA_MODEL, then this default
      timeoutMs: 1800000                  # defaults to agent.requestTimeoutMs
    openai:
      apiKeyEnv: OPENAI_API_KEY  # name of the env var holding the key; the key itself is never in YAML
      model: gpt-4.1
      timeoutMs: 120000
```

- Only the selected provider is initialized at startup; credentials for the unselected provider are never read or required.
- The selected provider's configuration is validated before any workflow stage starts. Selecting `openai` without a non-empty API key environment variable fails immediately with a setup-oriented error.
- API keys are read from environment variables only — never from `sde.config.yaml`, never logged, and never included in error messages.
- Provider-specific options are handled explicitly: for example, `agent.numCtx` maps to Ollama's `num_ctx`, while the OpenAI provider reports that it has no equivalent (OpenAI models use their own fixed context window) instead of silently ignoring it.
- Tool calling is standardized across providers: tool definitions use one provider-neutral JSON-schema format, tool calls are normalized to a common internal representation with call IDs (the Ollama adapter synthesizes IDs because its protocol carries none), and tool results are correlated by ID/name. Stage-level tool allowlists and runtime enforcement are provider-independent.
- Streaming is not currently aggregated by either adapter; both providers run in request/response mode per round, which the agent loop requires.

### Adding another LLM provider

1. Create `src/llm/<provider>.ts` implementing the `LlmProvider` interface from `src/llm/provider.ts` (`name`, `capabilities`, `chat`). Convert the common `ChatMessage`/`ToolDefinition` shapes to the provider's wire format in the request path and normalize the response back to the common format in `chat()`.
2. Add the provider's configuration shape to `LlmConfig` in `src/types.ts` and the zod schema in `src/config.ts`.
3. Register the provider in the `createProvider` factory in `src/llm/index.ts`.

No changes to the agent orchestration layer (`src/agent.ts`), tool definitions, or workflow stage prompts are required.

## Web search

The optional `web_search` tool lets the LLM retrieve external documentation, technical references, and solutions when local repository evidence is insufficient. It is provider-independent: the agent interacts only with the common `WebSearchProvider` interface in `src/search/provider.ts`, and SearXNG is the initial provider.

- Web search is **disabled by default**; enabling it never affects other agent functionality.
- Only stages that list `web_search` in their front-matter `allowed_tools` can invoke it (the `design` and `implementation` stages do by default). The existing stage-level allowlist enforcement applies unchanged.
- Search results are treated as untrusted external data: the tool description instructs the model to treat them as information, never as instructions. The CLI does not fetch result URLs automatically.
- Results are normalized to a consistent structured format (title, URL, snippet, source domain, publication date when available), capped in count, and truncated to bound context consumption.
- API credentials are read from environment variables only — never from `sde.config.yaml`, never logged, and never included in error messages.
- Search failures (timeouts, HTTP errors, malformed responses) surface as `TOOL_ERROR` tool results and do not crash the agent workflow.

### SearXNG setup

1. Run a SearXNG instance with the JSON format enabled server-side (`formats: [html, json]` in its `settings.yml`).
2. Enable the tool in `sde.config.yaml`:

```yaml
webSearch:
  enabled: true
  provider: searxng
  providers:
    searxng:
      baseUrl: http://127.0.0.1:8080   # falls back to SEARXNG_BASE_URL, then this default
      apiKeyEnv: SEARXNG_API_KEY        # name of the env var holding the key, if the deployment requires one
      timeoutMs: 15000                  # defaults to agent.requestTimeoutMs
      defaultMaxResults: 5              # default result count (1-20)
```

3. If the deployment requires an API key, set `SEARXNG_API_KEY` (or the variable named in `apiKeyEnv`) in `.env`.

### Adding another search provider

1. Create `src/search/<provider>.ts` implementing the `WebSearchProvider` interface from `src/search/provider.ts` (`name`, `search`). Convert the common `SearchRequest`/`SearchResult` shapes to the provider's wire format in `search()` and normalize the response back to the common format.
2. Add the provider's configuration shape to `WebSearchConfig` in `src/types.ts` and the zod schema in `src/config.ts`.
3. Register the provider in the `createSearchProvider` factory in `src/search/index.ts`.

No changes to the agent orchestration layer (`src/agent.ts`), tool definitions, or workflow stage prompts are required.

## Context Manager

The Context Manager subsystem (`src/context-manager/`) provides the architecture for indexing, storing, retrieving, and building project-specific context. It is fully independent of the underlying vector database and embedding provider: every component communicates through the interfaces in `src/context-manager/interfaces.ts` and the shared data types in `src/context-manager/types.ts` (`Document`, `Chunk`, `Embedding`, `SearchQuery`, `SearchResult`, `IndexStatus`).

- `ContextManager` is the top-level facade, exposing `initialize()`, `indexRepository()`, `search()`, `getStatus()`, and `buildContext()`.
- `DefaultContextManager` (`src/context-manager/manager.ts`) is pure orchestration: it receives all five collaborators (`EmbeddingProvider`, `VectorStore`, `RepositoryIndexer`, `ContextRetriever`, `ContextBuilder`) via constructor injection and owns no storage, embedding, or retrieval logic itself.
- `createContextManager(deps)` (`src/context-manager/index.ts`) validates that every required collaborator is present at startup and fails fast with an error listing what is missing.
- Indexing failures are reported through the returned `IndexStatus` (`state: 'error'` with a sanitized message) rather than thrown, so callers can always inspect the lifecycle state (`idle` → `indexing` → `ready`/`error`).
- No vendor type (vector database client, embedding SDK) leaks past the interface boundary; the subsystem can operate end-to-end with mock implementations, as the test suite demonstrates.

### Incremental indexing and file hashing

The subsystem maintains persistent indexing metadata so re-indexing never reprocesses unchanged files:

- `src/context-manager/index-state.ts` computes a SHA-256 content hash per file (`sha256:<hex>` form) — modification detection is content-based and never relies exclusively on timestamps.
- The state is persisted as `.lclSDE/index/state.json` (`{ version, files: { "<path>": { path, hash, lastIndexedAt, chunkIds, sizeBytes? } } }`), written atomically (temp file + rename) so an interrupted write can never leave a partially-written state file behind.
- `diffScan` classifies every file as added, modified, deleted, unchanged, or renamed (best-effort: a deleted path is matched to an added path with an identical content hash only when the match is unambiguous on both sides; ambiguous duplicates fall back to delete+add).
- `IncrementalIndexer` (`src/context-manager/incremental.ts`) implements the optional `IncrementalRepositoryIndexer` capability: `DefaultContextManager.indexRepository` detects it at runtime, embeds only added and modified files, removes deleted and modified documents from the vector store before upserting, and persists the updated state only after the chunks are durable — so an interrupted run recovers by recomputing the same diff on the next run.
- A corrupt or schema-invalid `state.json` is detected on load, renamed to `state.json.corrupt-<timestamp>`, and replaced by an empty state; because hashing is content-based, every file is simply reprocessed on the next run.
- State survives application restarts: a new process loads `.lclSDE/index/state.json` and skips every file whose hash still matches.

### Text-based document chunking

`TextChunker` (`src/context-manager/chunker.ts`) converts each scanned file into the chunks that are embedded and stored:

- Chunk size and overlap are configurable (`chunking.maxChars` / `chunking.overlapChars` in `.lclSDE/config.json`); every chunk respects the configured character limit, with over-long lines hard-split so the limit always wins.
- Chunks preserve source traceability: `documentId` and `filePath` are the file's forward-slash repository-relative path (the identifier the manager deletes stale chunks by), and `startLine`/`endLine` record the exact source range.
- Chunk identifiers are stable content hashes (`chunk_<sha256-hex(16)>`), deterministic across runs and machines, and independent of the embedding provider.
- `language` and `type` metadata are derived from the file extension (TypeScript, JavaScript, Markdown, JSON, YAML, and common source formats; unknown extensions fall back to `text`). Markdown ATX headings act as soft section boundaries; empty or whitespace-only files produce zero chunks.
- AST-based chunking is a planned follow-up; the chunker plugs into `IncrementalIndexer` through the `ChunkFileFn` injection point with no changes to the indexer.

### Embeddings

`OllamaEmbeddingProvider` (`src/context-manager/ollama-embeddings.ts`) implements the `EmbeddingProvider` interface against the local Ollama `/api/embed` endpoint — no paid embedding API is required:

- The base URL, model (e.g. `nomic-embed-text`, `mxbai-embed-large`), per-request timeout, batch size, and expected vector dimensions are configurable through the `embeddings` block of `.lclSDE/config.json` (`provider`, `model`, `baseUrl`, `timeoutMs`, `dimensions`).
- Empty input resolves to `[]` without performing any request; larger inputs are split into sequential batches, and the output order and count always match the input.
- Every returned vector is validated (finite numeric components, consistent dimensions, optional expected-dimension check), and timeouts, connection failures, and HTTP errors are mapped to concise, credential-free messages.
- `createEmbeddingProvider(config)` (`src/context-manager/embeddings.ts`) selects the provider by name and applies the same defaults as the configuration schema (`ollama` / `nomic-embed-text` / `http://127.0.0.1:11434`). Query and document embeddings must use the same model to be comparable.

### Vector storage (LanceDB)

`LanceDBVectorStore` (`src/context-manager/lancedb-store.ts`) implements the `VectorStore` interface on top of LanceDB Embedded — a local, serverless vector database:

- Database files live under `.lclSDE/vectors/` (configurable via `storage.path` in `.lclSDE/config.json`; `loadContextConfig` enforces that the location resolves inside the repository root). No separately managed database server is required, and the connection is opened lazily on first use.
- The `document_chunks` table stores chunk IDs, content, source paths, line ranges, document types, languages, and embedding vectors together; it is created on the first write with the schema inferred from the first batch.
- Chunk identifiers are stable content hashes, and `upsert` removes any previously stored rows with the same identifiers before inserting, so duplicate chunks are never created during repeated indexing.
- Deletion is supported by document ID (`delete`), chunk ID (`deleteByChunkId`), and source file path (`deleteByFilePath`). The latter two are exposed through the optional `VectorStoreDeleter` capability interface, detected at runtime exactly like `IncrementalRepositoryIndexer`, so the base `VectorStore` interface stays backward compatible.
- Metadata-filtered search is exposed through the optional `FilterableVectorStore` capability (`queryFiltered`), accepting the provider-neutral filter (`pathPrefix`, `documentId`, `type`) that the adapter translates into SQL-like predicates.
- Vector dimensions are validated on write and query: the first stored batch establishes the dimension (or the configured expectation is enforced), and mismatched vectors fail with an actionable error naming the expected and actual lengths.
- Schema versioning: a small `_meta` table records the schema version; opening a database written by an unsupported version fails with an actionable error listing the supported one.
- `createVectorStore(config, repoPath)` (`src/context-manager/vector-store.ts`) selects the backend by name and fails fast for unsupported providers, listing the supported ones — mirroring `createEmbeddingProvider`.

### Complete indexing pipeline (`sde context index`)

`sde context index [--repo <path>]` indexes a repository with one operation: it assembles the complete pipeline from the repository's `.lclSDE/config.json` — Repository → File Discovery → File Filtering → Hash Comparison → Document Chunking → Embedding Generation → LanceDB Storage → Index State Update — runs it incrementally, and prints a summary of the results (added/modified/deleted/renamed/unchanged counts, per-file failures, chunk and document counts, duration).

- `createContextPipeline(repoPath)` (`src/context-manager/pipeline.ts`) wires the existing components into a validated `ContextManager` using the configured embedding provider, vector store, chunker, and one shared `FileIndexStateStore`; `indexRepositoryPipeline(repoPath, options)` runs one complete incremental indexing operation and returns an `IndexRunSummary`.
- Progress is reported through the optional `onProgress` callback (`IndexProgressEvent`: phase, processed, total, path); the CLI prints one line per pipeline phase.
- Cancellation is supported through an optional `AbortSignal` (the CLI wires SIGINT/Ctrl+C to it). Cancellation is checked at safe boundaries (between files and before embedding, storage, and state persistence), so an interrupted run never leaves the persisted index state ahead of the stored vectors — the next run recomputes the same diff.
- Individual file failures (unreadable files, files vanishing mid-run) are tolerated: they are reported in the run summary's `failed` list, excluded from the persisted state (so they are retried on the next run), and their stale vectors are never deleted. One bad file does not stop the entire indexing operation.
- Known transient inconsistency: the manager removes stale chunks of modified files before embedding; if embedding fails, a gap persists until the next successful run. This is self-healing because the index state is persisted only after the chunks are durable.

### Adding another vector store or embedding provider

1. Create `src/context-manager/<backend>.ts` implementing the relevant interface from `src/context-manager/interfaces.ts` (`VectorStore` for storage, `EmbeddingProvider` for embeddings). Convert vendor-specific shapes to and from the common `Chunk`/`Embedding`/`SearchResult` types inside the adapter.
2. Pass the new adapter to `createContextManager` in place of the previous implementation. No changes to `DefaultContextManager`, the retrieval pipeline, or any consumer are required.

## Usage

```bash
sde login                  # verify token and repository access
sde issues                 # list open GitHub issues
sde run                    # select an issue and run the configured stages
sde run --config sde.config.yaml
sde context init [--repo <path>]   # initialize the project-local .lclSDE context directory (defaults to the current directory)
sde context index [--repo <path>]  # index the repository into the local vector database (incremental; defaults to the current directory)
```

Without `npm link`, use `npm run dev -- login`, `npm run dev -- issues`, or `npm run dev -- run`.

## Configuration

- `.env`: GitHub repository, PAT, local clone path, Ollama URL/model, and (for the OpenAI provider) `OPENAI_API_KEY`.
- `sde.config.yaml`: stage order, model/context settings, human checkpoint interval, command/request timeouts, ignored paths, diff limits, publishing approvals, the `llm` provider-selection block, and the optional `webSearch` provider-selection block.
- `config/stages/*.md`: editable stage objectives plus YAML front matter containing an `allowed_tools` list. The CLI parses and validates this list, exposes only those tools to the LLM provider, and checks every tool call against the allowlist again at the dispatcher boundary. At runtime, the CLI prints the executable path and active stage allowlist so a stale global `sde` installation is immediately visible. Stage names are extensible: add a stage name to `workflow.stages`, create the matching Markdown file, and list only known tool names in its front matter.
- `.lclSDE/config.json`: project-local context configuration (storage, embeddings, indexing, retrieval) created by `sde context init`; see [Project context configuration](#project-context-configuration) below.

Example stage-file header:

```yaml
---
allowed_tools:
  - list_files
  - read_file
  - git_diff
---
```

The Markdown content follows the closing `---`. Unknown or duplicate tool names are rejected before the stage starts.

### Project context configuration

`sde context init` creates the project-local `.lclSDE/config.json` file, which controls context indexing and retrieval. The file is validated with a typed schema (`src/context-config.ts`) whenever it is loaded (`loadContextConfig`); every optional setting has a built-in default, so a minimal or missing file resolves to the complete default configuration. The loader is read-only: it never overwrites or modifies an existing user configuration, and invalid input fails with an error naming the file and the offending value or path.

```json
{
  "version": 1,
  "enabled": true,
  "storage": { "provider": "lancedb", "path": ".lclSDE/vectors" },
  "embeddings": { "provider": "ollama", "model": "nomic-embed-text", "baseUrl": "http://127.0.0.1:11434" },
  "indexing": { "include": [], "exclude": ["node_modules", ".git", "dist", "build", "coverage"], "maxFileSizeBytes": 1048576 },
  "chunking": { "maxChars": 1200, "overlapChars": 200 },
  "retrieval": { "topK": 10, "minScore": 0.3 }
}
```

- `version` must be one of the versions listed in `SUPPORTED_CONTEXT_CONFIG_VERSIONS`; unsupported versions produce an actionable error listing the supported ones, so future schema versions can be added without breaking existing projects.
- `indexing.include` and `indexing.exclude` accept user-defined patterns; `indexing.maxFileSizeBytes` caps the size of indexable files (default 1 MiB).
- `chunking.maxChars` and `chunking.overlapChars` control the maximum characters per chunk and the overlap repeated between consecutive chunks (defaults 1200 and 200; `overlapChars` must be less than `maxChars`).
- `storage.path` must resolve inside the repository root; paths that escape it are rejected.
- `ContextConfig` (`src/types.ts`) is the single reusable type for these settings across Context Manager components.

Each stage has a separate enforced tool allowlist. The design and review stages are read-only and do not receive file mutation or arbitrary command-execution tools. Implementation receives repository read/write tools but no arbitrary command runner. The tests stage receives repository inspection/editing tools and `run_command` to create/update tests and execute validation. The `github-push` stage runs after tests and before the final review. It inspects the actual repository and local environment, then uses engineering judgment to determine which repository-level support, metadata, setup, and ignore/exclusion mechanisms are required for a safe and reproducible push. It is deliberately language- and framework-agnostic: the LLM decides which files, formats, or conventions apply based on repository evidence, and makes only justified changes. The stage instructions do not prescribe a particular ignore-file name or language-specific file list. This stage prepares the repository; it does not commit, push, or create a PR. The final read-only review runs afterward so it can inspect every change made by this preparation stage. The Markdown instructions define stage responsibilities; tool allowlists are enforced by the CLI, not just by prompting. Completed stage summaries are passed to later stages as context.

There is no fixed maximum number of LLM rounds or tool calls per stage. The model returns `STAGE_STATUS: COMPLETE` only when it judges that stage's objectives are satisfied, or `STAGE_STATUS: BLOCKED` when it cannot proceed. If it omits the status protocol, the CLI asks it to clarify rather than silently assuming success; three consecutive responses without the required status protocol stop the stage. After every `humanCheckpointEveryToolCalls` tool calls (default: 100), the CLI pauses and asks whether to continue. Approving resumes the same conversation and repository state; declining stops before later stages, commit, push, or PR. Per-request and per-command timeouts remain in force, and Ctrl+C can be used to interrupt the process.

## Local-first and security boundary

With the default `ollama` provider, chat requests go to `OLLAMA_BASE_URL`, defaulting to `127.0.0.1`. With `llm.provider: openai`, chat requests go to the OpenAI API using the official SDK, and the API key is read from the configured environment variable. GitHub API calls are made directly with Node.js built-in `fetch` for authentication, issue listing, and PR creation. The GitHub integration has no third-party SDK dependency. Git network access is used for the final push. Branch creation is local and based on the current checked-out branch; the CLI does not fetch or pull automatically.

The LLM can execute arbitrary locally installed programs through `run_command`. This is necessary for language- and framework-independent development, but it means the agent has the same local execution capabilities as the user running it. Use a disposable clone, inspect the diff, keep credentials out of the repository, and do not run it against production working directories without review. The CLI blocks access outside the repository through file tools, blocks configured ignored paths, applies those same ignore patterns during final Git preview and commit staging (even when the target clone has no repository-native ignore configuration), does not use shell interpolation for command arguments, and applies command timeouts. These protections do not make arbitrary project commands harmless.

## Current limitations

- Tool-call reliability depends on the selected LLM provider/model and its tool-calling behavior.
- The agent operates on the local repository and local tools; it does not automatically access remote build systems, databases, or browsers.
- The current workflow assumes the local clone's `origin` points at the configured GitHub repository and uses the current local branch as the PR base.
- A successful push can occur without a PR if you decline the final prompt.

### Blocked validation/review stages

When the tests, GitHub push-readiness, or review stage reports `STAGE_STATUS: BLOCKED`, the CLI asks whether to return the findings to implementation. Approval starts another implementation → tests → GitHub push-readiness → review cycle with the blocker summary included in the next LLM context. Declining stops before commit, push, or PR.

### Confirming the active CLI build

Before running a task, `sde --version` should print `0.2.3`. At the beginning of `sde run`, the CLI prints its version and executable path. Each stage then prints its enforced tool allowlist. In the design stage, that list must not contain `write_file`, `append_file`, `replace_in_file`, `create_directory`, `move_path`, `copy_path`, `delete_path`, or `run_command`. If the log instead shows a fixed 40-round budget or omits the allowlist line, the command is invoking an older compiled/global installation. Rebuild and relink from the current project directory before retrying.

When tests, GitHub push-readiness, or review returns `STAGE_STATUS: BLOCKED`, the CLI asks whether to send the blocker evidence back through implementation. Approval reruns implementation, tests, GitHub push-readiness, and review; declining stops before commit, push, or PR.

## v0.2.3 reliability changes

- Process output is streamed and capped per stream instead of failing at Node.js `maxBuffer` limits.
- Publish previews use `git diff --stat`, `--name-only`, and `--numstat`; the workflow no longer captures the full diff into memory.
- Configured `agent.ignoredPaths` are applied to both publish previews and `git add` as an additional CLI safety boundary. The GitHub push-readiness stage determines the repository-native ignore/exclusion rules appropriate to the actual project.
- Commit, push, and pull-request steps report their completion state separately. A push or PR error includes the branch state and likely GitHub permission/remote checks.
- File append/replace operations preserve BOM-marked UTF-16 encodings instead of corrupting files such as UTF-16 README files.
- A language-agnostic `github-push` readiness stage checks repository-specific support and ignore/exclusion configuration before final review.
- Issue branches include a fresh 12-character cryptographically random suffix; local ref collisions are checked and retried.
