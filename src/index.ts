#!/usr/bin/env node
import { Command } from 'commander';
import inquirer from 'inquirer';
import path from 'node:path';
import { loadConfig, loadStagePrompt } from './config.js';
import { initializeContext } from './context.js';
import { indexRepositoryPipeline } from './context-manager/index.js';
import type { IndexProgressEvent } from './context-manager/index.js';
import { GitHubService } from './github.js';
import { Agent, type StageCheckpoint } from './agent.js';
import { createProvider } from './llm/index.js';
import { createSearchProvider } from './search/index.js';
import { commitAll, createBranch, currentBranch, ensureClean, pushWithToken, summarizeChanges } from './git.js';
import type { GitHubIssue } from './types.js';
import { Agent as UndiciAgent, setGlobalDispatcher } from 'undici';

/**
 * Contains the GitHub issue fields passed into the LLM for one selected task.
 * This is deliberately smaller than the full GitHub API response.
 */
interface IssueTask {
  /** GitHub issue number. */
  number: number;
  /** Issue title. */
  title: string;
  /** Issue description in Markdown, or `null` when absent. */
  body: string | null;
  /** Browser URL of the issue. */
  url: string;
}

/** Root command definition for the `sde` executable. */
const cli = new Command();

/**
 * Converts an issue title into a branch-name-safe slug.
 * @param value Original issue title.
 * @returns Lowercase hyphen-separated slug, limited to 45 characters; falls back to `issue`.
 * Processing: lowercases, replaces non-alphanumeric runs, trims edge hyphens, and truncates.
 */
function slug(value: string): string {
  return value.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 45) || 'issue';
}

/**
 * Builds the normalized issue object consumed by the agent.
 * @param issue Issue selected from the GitHub open-issues response.
 * @returns The issue number, title, body, and URL required by the LLM prompt.
 * Processing: copies only the fields used by the agent, avoiding unnecessary API data.
 */
function toIssueTask(issue: GitHubIssue): IssueTask {
  return { number: issue.number, title: issue.title, body: issue.body, url: issue.html_url };
}

/**
 * Verifies GitHub authentication and access to the configured repository.
 * @returns Resolves after both identity and repository access checks succeed.
 * @throws If configuration is invalid or GitHub rejects authentication/access.
 * Processing: loads runtime configuration, calls the native-fetch GitHub service, and prints the repository identity.
 */
async function handleLogin(): Promise<void> {
  const cfg = loadConfig();
  const github = new GitHubService(cfg.token, cfg.owner, cfg.repo);
  await github.verify();
  console.log(`Authenticated. Repository access confirmed: ${cfg.owner}/${cfg.repo}`);
}

/**
 * Lists open GitHub issues in the configured repository.
 * @returns Resolves after printing each issue or a no-issues message.
 * @throws If configuration, authentication, or the GitHub API request fails.
 * Processing: verifies access, retrieves open issues, and prints issue number/title/URL.
 */
async function handleIssues(): Promise<void> {
  const cfg = loadConfig();
  const github = new GitHubService(cfg.token, cfg.owner, cfg.repo);
  await github.verify();
  const issues = await github.listIssues();
  if (!issues.length) {
    console.log('No open issues found.');
    return;
  }
  for (const issue of issues) console.log(`#${issue.number} ${issue.title} — ${issue.html_url}`);
}

/**
 * Runs the complete issue-to-pull-request workflow.
 * @param configPath Path to the YAML config file, normally `sde.config.yaml`.
 * @returns Resolves after PR creation or after the user intentionally stops at an approval boundary.
 * @throws If any stage is blocked or stopped by the user, Git operations fail, or GitHub rejects an operation.
 * Processing: verifies GitHub, selects an issue, creates a branch, runs configured LLM stages, displays the diff,
 * requests commit/push/PR approvals, and creates a pull request through the GitHub REST API.
 */
async function handleRun(configPath: string): Promise<void> {
  const cfg = loadConfig(configPath);
  const undiciAgent = new UndiciAgent({
      headersTimeout: 60 * 60 * 1000, // 60 minutes
      bodyTimeout: 60 * 60 * 1000,    // 60 minutes
      connectTimeout: 30 * 1000       // 30 seconds
  });

  setGlobalDispatcher(undiciAgent);
  
  console.log(`[sde] version 0.2.3 | executable: ${process.argv[1] ?? '(unknown)'}`);
  const github = new GitHubService(cfg.token, cfg.owner, cfg.repo);
  const provider = createProvider(cfg.llm, cfg.app.agent);
  console.log(`[sde] LLM provider: ${provider.name}`);
  const searchProvider = createSearchProvider(cfg.webSearch);
  console.log(`[sde] web search: ${searchProvider ? searchProvider.name : 'disabled'}`);
  const agent = new Agent(cfg, provider, searchProvider);
  await github.verify();

  const issues = await github.listIssues();
  if (!issues.length) throw new Error('No open issues found.');

  const { selected } = await inquirer.prompt<{ selected: number }>([{
    type: 'list',
    name: 'selected',
    message: 'Choose an issue to implement',
    choices: issues.map((issue) => ({ name: `#${issue.number} ${issue.title}`, value: issue.number }))
  }]);
  const selectedIssue = issues.find((issue) => issue.number === selected);
  if (!selectedIssue) throw new Error(`Selected issue #${selected} was not present in the issue list.`);
  const issue = toIssueTask(selectedIssue);

  await ensureClean(cfg.repoPath);
  const base = await createBranch(cfg.repoPath, `${cfg.branchPrefix}/issue-${issue.number}-${slug(issue.title)}`);
  const branch = await currentBranch(cfg.repoPath);
  console.log(`Created branch ${branch} from ${base}`);

  let reviewSummary = '';
  let pushPreparationSummary = '';
  const completedStageSummaries: Array<{ stage: string; text: string }> = [];
  const stages = cfg.app.workflow.stages;
  const implementationIndex = stages.indexOf('implementation');
  let stageIndex = 0;

  while (stageIndex < stages.length) {
    const stage = stages[stageIndex]!;
    console.log(`\n=== Stage: ${stage} ===`);
    const stageInstructions = loadStagePrompt(stage);
    const result = await agent.runStage(stage, stageInstructions, issue, requestStageContinuation, completedStageSummaries);
    console.log(result.text);
    console.log(`\n[${stage}] ${result.status.toUpperCase()} — ${result.toolCalls} tool calls across ${result.rounds} LLM rounds.`);

    if (result.status === 'complete') {
      completedStageSummaries.push({ stage, text: result.text });
      if (stage === 'review') reviewSummary = result.text;
      if (stage === 'github-push') pushPreparationSummary = result.text;
      if (stage === 'design') await requestDesignApproval();
      stageIndex++;
      continue;
    }

    // A blocked test, push-readiness, or review result can be fed back to implementation for a deliberate correction cycle.
    const canReturnToImplementation = result.status === 'blocked'
      && (stage === 'tests' || stage === 'github-push' || stage === 'review')
      && implementationIndex >= 0;
    if (canReturnToImplementation) {
      completedStageSummaries.push({ stage: `${stage} BLOCKED feedback`, text: result.text });
      const retry = await requestRemediation(stage);
      if (retry) {
        reviewSummary = '';
        console.log(`[workflow] Returning to implementation with ${stage} feedback. Tests, GitHub push-readiness, and review will run again afterward.`);
        stageIndex = implementationIndex;
        continue;
      }
    }

    throw new Error(`${stage} stage did not complete (${result.status}). Workflow stopped before commit/push/PR.\n${result.text}`);
  }

  console.log('\n[publish] Preparing a bounded change summary; configured ignored paths will be excluded.');
  const changeSummary = await summarizeChanges(cfg.repoPath, cfg.app.agent.ignoredPaths);
  if (!changeSummary.files.length) {
    throw new Error('Agent produced no publishable changes after applying ignored-path rules; refusing to create an empty PR.');
  }
  if (changeSummary.files.length > cfg.app.workflow.maxChangedFiles || changeSummary.changedLines > cfg.app.workflow.maxDiffLines) {
    throw new Error(`Publish limits exceeded (${changeSummary.files.length} files, ${changeSummary.changedLines} changed lines). No commit, push, or PR was created.`);
  }

  console.log('\n=== Proposed changes ===');
  console.log(changeSummary.stat || '(No text diff statistics available.)');
  console.log('\nChanged paths:');
  for (const file of changeSummary.files) console.log(`  ${file}`);
  console.log(`\nTotal changed text lines: ${changeSummary.changedLines}`);

  const { commit } = await inquirer.prompt<{ commit: boolean }>([{
    type: 'confirm', name: 'commit', message: 'Commit these changes on the new branch?', default: false
  }]);
  if (!commit) throw new Error(`Stopped before commit. Changes remain on local branch ${branch}.`);

  console.log('\n[publish] Creating local commit...');
  await commitAll(cfg.repoPath, `fix: address #${issue.number} ${issue.title}`, cfg.app.agent.ignoredPaths);
  console.log(`[publish] Commit created on ${branch}.`);

  if (cfg.app.workflow.requireApprovalBeforePush) {
    const { push } = await inquirer.prompt<{ push: boolean }>([{
      type: 'confirm', name: 'push', message: `Push ${branch} to GitHub?`, default: false
    }]);
    if (!push) throw new Error(`Commit exists locally on ${branch}; push was declined.`);
  }

  console.log(`[publish] Pushing branch ${branch} to origin...`);
  try {
    await pushWithToken(cfg.repoPath, branch, cfg.token);
  } catch (error) {
    throw new Error(`Local commit exists on ${branch}, but push failed. Check that origin is an HTTPS GitHub remote and the token has Contents: write permission. Details: ${formatError(error)}`);
  }
  console.log(`[publish] Branch ${branch} was pushed successfully.`);

  if (cfg.app.workflow.requireApprovalBeforePullRequest) {
    const { create } = await inquirer.prompt<{ create: boolean }>([{
      type: 'confirm', name: 'create', message: 'Create the pull request on GitHub?', default: false
    }]);
    if (!create) throw new Error(`Branch ${branch} was pushed successfully, but PR creation was declined. Create it manually from ${branch}.`);
  }

  const prBody = `## Summary\nAddresses #${issue.number}.\n\n## Repository push-readiness\n${pushPreparationSummary || 'See repository metadata and commit.'}\n\n## Agent review and validation\n${reviewSummary || 'See commit and repository diff.'}\n\n---\nGenerated locally with local-sde-cli + ${cfg.llm.provider}.`;
  console.log(`[publish] Creating pull request against ${base}...`);
  try {
    const url = await github.createPullRequest(branch, base, `Fix #${issue.number}: ${issue.title}`, prBody);
    console.log(`\nPull request created: ${url}`);
  } catch (error) {
    throw new Error(`Branch ${branch} was pushed successfully, but GitHub did not create the pull request. Check that the token has Pull requests: write permission and that no equivalent open PR already exists. Details: ${formatError(error)}`);
  }
}

/**
 * Requests human approval to continue an active stage after its configured tool-call checkpoint.
 * @param checkpoint Current stage name, cumulative tool-call count, and LLM round count.
 * @returns `true` when the user approves continuation; otherwise `false` to stop the workflow.
 * Processing: displays the progress totals and prompts the user without discarding the current model conversation.
 */
async function requestStageContinuation(checkpoint: StageCheckpoint): Promise<boolean> {
  console.log(`\n[agent checkpoint] Stage: ${checkpoint.stage}; tool calls: ${checkpoint.toolCalls}; LLM rounds: ${checkpoint.rounds}.`);
  const { proceed } = await inquirer.prompt<{ proceed: boolean }>([{
    type: 'confirm',
    name: 'proceed',
    message: `Continue ${checkpoint.stage} stage? The same agent conversation will resume.`,
    default: false
  }]);
  return proceed;
}

/**
 * Requests approval to send a blocked tests, GitHub push-readiness, or review result back through implementation.
 * @param blockedStage Stage whose evidence-based blocker must be addressed.
 * @returns `true` when the user approves another implementation-through-review cycle; otherwise `false`.
 * Processing: explains that the blocker summary will be added to model context, then asks for explicit approval
 * before resetting the workflow cursor to implementation. No source changes are made by this function.
 */
async function requestRemediation(blockedStage: string): Promise<boolean> {
  console.log(`\n[workflow] ${blockedStage} reported a blocker. Its findings will be passed to implementation as feedback.`);
  const { proceed } = await inquirer.prompt<{ proceed: boolean }>([{
    type: 'confirm',
    name: 'proceed',
    message: `Return to implementation and rerun implementation, tests, GitHub push-readiness, and review?`,
    default: true
  }]);
  return proceed;
}

/**
 * Requests human confirmation before moving from design to implementation.
 * @returns Resolves when the user approves continuation.
 * @throws If the user declines the design review.
 * Processing: displays the interactive confirmation prompt and stops the workflow on a negative answer.
 */
async function requestDesignApproval(): Promise<void> {
  const { proceed } = await inquirer.prompt<{ proceed: boolean }>([{
    type: 'confirm',
    name: 'proceed',
    message: 'Review the agent’s design summary. Continue to implementation?',
    default: true
  }]);
  if (!proceed) throw new Error('Stopped by user after design review.');
}

/**
 * Converts a rejected command execution into a concise user-facing error.
 * @param error Unknown value caught by the CLI command dispatcher.
 * @returns Error message suitable for stderr.
 * Processing: uses the Error message when available, otherwise stringifies the thrown value.
 */
function formatError(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/**
 * Handles the `run` command after Commander has parsed its options.
 * @param options Parsed run-command options containing the YAML config path.
 * @returns Resolves after the issue-to-PR workflow completes.
 * Processing: forwards the selected config path to the workflow handler.
 */
async function handleRunCommand(options: { config: string }): Promise<void> {
  await handleRun(options.config);
}

/**
 * Handles the `context init` command after Commander has parsed its options.
 * @param options Parsed context-command options containing the optional repository path.
 * @returns Resolves after the context directory is initialized and the summary is printed.
 * Processing: resolves the repository path (defaulting to the current working directory), delegates to `initializeContext`, and prints a concise summary.
 */
async function handleContextInit(options: { repo?: string }): Promise<void> {
  const repoPath = path.resolve(options.repo ?? process.cwd());
  const result = await initializeContext(repoPath);
  console.log(`Initialized context directory: ${result.root}`);
  console.log(`Directories created: ${result.createdDirectories.length ? result.createdDirectories.join(', ') : '(all already present)'}`);
  console.log(`config.json: ${result.configCreated ? 'created with default content' : 'preserved (already existed)'}`);
  console.log(`.gitignore: ${result.gitignoreUpdated ? 'updated with .lclSDE/' : 'unchanged (entry already present)'}`);
}

/**
 * Handles the `context index` command after Commander has parsed its options.
 * @param options Parsed context-command options containing the optional repository path.
 * @returns Resolves after the repository is indexed and the run summary is printed, or after a
 *   cancellation is reported.
 * @throws If the configuration is invalid, indexing is disabled, or the run fails as a whole.
 * Processing: resolves the repository path (defaulting to the current working directory), wires
 * SIGINT to an `AbortController` for practical cancellation, runs the assembled indexing
 * pipeline with a progress callback that prints one line per phase, and prints the run summary
 * (added/modified/deleted/renamed/unchanged counts, per-file failures, chunks, documents, duration).
 */
async function handleContextIndex(options: { repo?: string }): Promise<void> {
  const repoPath = path.resolve(options.repo ?? process.cwd());
  const controller = new AbortController();
  const onSigint = (): void => { controller.abort(); };
  process.once('SIGINT', onSigint);
  let lastPhase = '';
  try {
    const summary = await indexRepositoryPipeline(repoPath, {
      signal: controller.signal,
      onProgress: (event: IndexProgressEvent): void => {
        if (event.phase !== lastPhase) {
          lastPhase = event.phase;
          console.log(`[index] ${event.phase} (${event.processed}/${event.total})`);
        } else if (event.total > 0 && event.processed >= event.total) {
          console.log(`[index] ${event.phase} complete (${event.processed}/${event.total})`);
        }
      }
    });
    console.log(`Indexed repository in ${summary.durationMs} ms.`);
    console.log(`  added: ${summary.added}, modified: ${summary.modified}, deleted: ${summary.deleted}, renamed: ${summary.renamed}, unchanged: ${summary.unchanged}`);
    console.log(`  chunks: ${summary.chunkCount}, documents: ${summary.documentCount}, failed: ${summary.failed.length}`);
    for (const failure of summary.failed.slice(0, 20)) console.log(`  failed: ${failure.path} — ${failure.error}`);
    if (summary.failed.length > 20) console.log(`  ... and ${summary.failed.length - 20} more failed file(s)`);
  } catch (error) {
    if (controller.signal.aborted) {
      console.log('[index] Indexing cancelled.');
      return;
    }
    throw error;
  } finally {
    process.off('SIGINT', onSigint);
  }
}

/**
 * Registers the CLI commands, descriptions, version, options, and handlers.
 * @returns Configured Commander program.
 * Processing: attaches `login`, `issues`, `run`, `context init`, and `context index` handlers and leaves parsing to `main`.
 */
function createCli(): Command {
  cli.name('sde').description('Local-first GitHub issue-to-PR coding agent powered by a configurable LLM provider (Ollama or OpenAI)').version('0.2.3');
  cli.command('login').description('Verify GitHub credentials and repository access').action(handleLogin);
  cli.command('issues').description('List open GitHub issues').action(handleIssues);
  cli.command('run')
    .description('Select an issue, run the configured local agent stages, and create a PR')
    .option('-c, --config <path>', 'YAML config path', 'sde.config.yaml')
    .action(handleRunCommand);
  const contextCommand = cli.command('context')
    .description('Manage the project-local AI SDE context directory (.lclSDE)');
  contextCommand
    .command('init')
    .description('Initialize the .lclSDE context directory inside a repository')
    .option('-r, --repo <path>', 'Repository path to initialize (default: current working directory)')
    .action(handleContextInit);
  contextCommand
    .command('index')
    .description('Index the repository into the local vector database (incremental)')
    .option('-r, --repo <path>', 'Repository path to index (default: current working directory)')
    .action(handleContextIndex);
  return cli;
}

/**
 * Parses CLI arguments and executes the selected command.
 * @returns Resolves after the selected command completes; sets process exit code on failure.
 * Processing: builds the command tree, invokes Commander parsing, and prints a normalized error on rejection.
 */
async function main(): Promise<void> {
  try {
    await createCli().parseAsync(process.argv);
  } catch (error) {
    console.error(`\nError: ${formatError(error)}`);
    process.exitCode = 1;
  }
}

void main();