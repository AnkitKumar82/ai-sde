import { spawn } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';


/** Summary of candidate changes, calculated without loading the complete unified diff into memory. */
export interface GitChangeSummary {
  /** Human-readable one-line-per-file change statistics. */
  stat: string;
  /** Changed repository-relative paths. */
  files: string[];
  /** Total inserted plus deleted text lines; binary-file line counts are not included. */
  changedLines: number;
}

/**
 * Executes Git with an argument array, avoiding shell interpolation.
 * @param repoPath Local repository working directory.
 * @param args Git subcommand and arguments.
 * @param env Environment variables passed to the Git process.
 * @returns Trimmed standard output.
 * @throws If Git cannot start or exits unsuccessfully; output beyond the capture limit is truncated rather than failing.
 * Processing: invokes `git` through `spawn`, continuously drains output, and retains a bounded amount per stream.
 */
export async function git(repoPath: string, args: string[], env: NodeJS.ProcessEnv = process.env): Promise<string> {
  const captureLimitBytes = 2 * 1024 * 1024;
  return await new Promise((resolve, reject) => {
    const child = spawn('git', args, { cwd: repoPath, env, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
    const stdoutChunks: Buffer[] = [];
    const stderrChunks: Buffer[] = [];
    let stdoutBytes = 0;
    let stderrBytes = 0;
    let stdoutTotal = 0;
    let stderrTotal = 0;
    let settled = false;

    const collect = (chunks: Buffer[], chunk: Buffer | string, currentBytes: number, totalBytes: number) => {
      const data = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
      const nextTotal = totalBytes + data.length;
      const remaining = captureLimitBytes - currentBytes;
      if (remaining > 0) chunks.push(data.subarray(0, remaining));
      return { captured: currentBytes + Math.max(0, Math.min(remaining, data.length)), total: nextTotal };
    };

    child.stdout?.on('data', (chunk: Buffer) => {
      const result = collect(stdoutChunks, chunk, stdoutBytes, stdoutTotal);
      stdoutBytes = result.captured;
      stdoutTotal = result.total;
    });
    child.stderr?.on('data', (chunk: Buffer) => {
      const result = collect(stderrChunks, chunk, stderrBytes, stderrTotal);
      stderrBytes = result.captured;
      stderrTotal = result.total;
    });
    child.once('error', (error) => {
      if (settled) return;
      settled = true;
      reject(new Error(`Could not start Git (${args[0] ?? 'command'}): ${error.message}`));
    });
    child.once('close', (code) => {
      if (settled) return;
      settled = true;
      let stdout = Buffer.concat(stdoutChunks).toString('utf8');
      let stderr = Buffer.concat(stderrChunks).toString('utf8');
      if (stdoutTotal > stdoutBytes) stdout += `\n[stdout truncated: retained ${stdoutBytes} of ${stdoutTotal} bytes]`;
      if (stderrTotal > stderrBytes) stderr += `\n[stderr truncated: retained ${stderrBytes} of ${stderrTotal} bytes]`;
      if (code === 0) {
        resolve(stdout.trim());
        return;
      }
      reject(new Error(`git ${args.join(' ')} exited with code ${code ?? 1}.\n${stderr || stdout}`));
    });
  });
}

/**
 * Runs a callback with a temporary Git excludes file built from configured ignored paths.
 * @param repoPath Local repository path used to resolve the temporary exclude-file location context.
 * @param ignoredPaths Repository-relative ignore patterns from the CLI configuration.
 * @param operation Callback receiving the absolute excludes-file path.
 * @returns The callback result.
 * @throws If the temporary directory/file cannot be created or the callback fails.
 * Processing: writes the patterns into an OS temporary file and always removes it after the callback.
 */
async function withTemporaryExcludeFile<T>(
  repoPath: string,
  ignoredPaths: string[],
  operation: (excludeFile: string) => Promise<T>
): Promise<T> {
  // Resolve the repository path up front so invalid paths fail before creating temporary state.
  const absoluteRepoPath = path.resolve(repoPath);
  await fs.access(absoluteRepoPath);
  const directory = await fs.mkdtemp(path.join(os.tmpdir(), 'local-sde-git-excludes-'));
  const excludeFile = path.join(directory, 'exclude');
  const patterns = [...new Set(ignoredPaths
    .map((pattern) => pattern.trim().replaceAll('\\', '/'))
    .filter((pattern) => pattern.length > 0 && !pattern.includes('\n') && !pattern.includes('\r')))];
  try {
    await fs.writeFile(excludeFile, patterns.join('\n') + (patterns.length ? '\n' : ''), 'utf8');
    return await operation(excludeFile);
  } finally {
    await fs.rm(directory, { recursive: true, force: true });
  }
}

/**
 * Prepends a temporary `core.excludesFile` setting to a Git argument list.
 * @param excludeFile Absolute Git ignore-pattern file.
 * @param args Git subcommand and arguments.
 * @returns Arguments that cause Git to apply both repository ignores and configured CLI ignores.
 * Processing: adds Git's per-invocation configuration before the requested command.
 */
function withExcludeConfig(excludeFile: string, args: string[]): string[] {
  return ['-c', `core.excludesFile=${excludeFile}`, ...args];
}

/**
 * Reads the currently checked-out branch name.
 * @param repoPath Local repository path.
 * @returns Current branch name, or an empty string for a detached HEAD.
 * Processing: runs `git branch --show-current`.
 */
export async function currentBranch(repoPath: string): Promise<string> {
  return git(repoPath, ['branch', '--show-current']);
}

/**
 * Ensures the repository has no pre-existing staged or unstaged changes.
 * @param repoPath Local repository path.
 * @returns Resolves when the working tree is clean.
 * @throws If Git reports any pre-existing changes.
 * Processing: checks `git status --porcelain` and rejects non-empty output.
 */
export async function ensureClean(repoPath: string): Promise<void> {
  const status = await git(repoPath, ['status', '--porcelain']);
  if (status) throw new Error('Working tree is not clean. Commit, stash, or discard existing changes before starting.');
}

/**
 * Creates and checks out a uniquely named local issue branch.
 * @param repoPath Local repository path.
 * @param name Stable branch-name prefix derived from the issue number and title.
 * @returns The branch that was checked out before creation (the PR base); the new branch is the current branch.
 * @throws If the current branch cannot be determined, the prefix is invalid, or a unique branch cannot be created.
 * Processing: captures the base branch, appends a cryptographically random 12-character suffix, checks for an
 * existing local branch, validates the candidate with Git, and retries rare name collisions before checkout.
 */
export async function createBranch(repoPath: string, name: string): Promise<string> {
  const base = await currentBranch(repoPath);
  if (!base) throw new Error('Could not determine current branch.');

  const prefix = name.replace(/-+$/g, '');
  if (!prefix) throw new Error('Branch-name prefix cannot be empty.');

  for (let attempt = 0; attempt < 10; attempt++) {
    // Nine random bytes encode to exactly twelve Base64URL characters (72 bits of entropy).
    const suffix = randomBytes(9).toString('base64url');
    const candidate = `${prefix}-${suffix}`;
    await git(repoPath, ['check-ref-format', '--branch', candidate]);

    const existingBranches = await git(repoPath, ['branch', '--list', '--format=%(refname:short)']);
    if (existingBranches.split(/\r?\n/).includes(candidate)) continue;

    try {
      await git(repoPath, ['checkout', '-b', candidate]);
      return base;
    } catch (error) {
      // Another process could create the same ref between the existence check and checkout.
      const branchesAfterFailure = await git(repoPath, ['branch', '--list', '--format=%(refname:short)']);
      if (branchesAfterFailure.split(/\r?\n/).includes(candidate)) continue;
      throw error;
    }
  }

  throw new Error('Could not allocate a unique issue branch after 10 random-name attempts.');
}

/**
 * Produces a concise summary of publishable changes while excluding configured ignored paths.
 * @param repoPath Local repository path.
 * @param ignoredPaths CLI-configured repository-relative ignore patterns such as `node_modules` and `.env`.
 * @returns File list, diff stat, and inserted/deleted line count for non-ignored changes.
 * @throws If Git cannot inspect or prepare the candidate changes.
 * Processing: uses a temporary Git excludes file, marks eligible untracked files intent-to-add, then reads only
 * `--stat`, `--name-only`, and `--numstat` output. It never captures the full unified diff.
 */
export async function summarizeChanges(repoPath: string, ignoredPaths: string[]): Promise<GitChangeSummary> {
  return withTemporaryExcludeFile(repoPath, ignoredPaths, async (excludeFile) => {
    await git(repoPath, withExcludeConfig(excludeFile, ['add', '--intent-to-add', '--all']));
    const [stat, names, numstat] = await Promise.all([
      git(repoPath, ['diff', 'HEAD', '--stat']),
      git(repoPath, ['diff', 'HEAD', '--name-only', '-z']),
      git(repoPath, ['diff', 'HEAD', '--numstat'])
    ]);
    const files = names.split('\0').filter((entry) => entry.length > 0);
    let changedLines = 0;
    for (const line of numstat.split(/\r?\n/)) {
      if (!line) continue;
      const firstTab = line.indexOf('\t');
      const secondTab = line.indexOf('\t', firstTab + 1);
      if (firstTab < 0 || secondTab < 0) continue;
      const additions = line.slice(0, firstTab);
      const deletions = line.slice(firstTab + 1, secondTab);
      if (additions !== '-') changedLines += Number(additions) || 0;
      if (deletions !== '-') changedLines += Number(deletions) || 0;
    }
    return { stat, files, changedLines };
  });
}

/**
 * Stages all non-ignored repository changes and creates one commit.
 * @param repoPath Local repository path.
 * @param message Commit message.
 * @param ignoredPaths CLI-configured paths that must never be included in the commit.
 * @returns Resolves after Git successfully creates the commit.
 * @throws If staging or committing fails, including when Git identity is not configured.
 * Processing: applies a temporary excludes file for `git add -A`, commits the index, and removes the excludes file.
 */
export async function commitAll(repoPath: string, message: string, ignoredPaths: string[] = []): Promise<void> {
  await withTemporaryExcludeFile(repoPath, ignoredPaths, async (excludeFile) => {
    await git(repoPath, withExcludeConfig(excludeFile, ['add', '--all']));
    await git(repoPath, ['commit', '-m', message]);
  });
}

/**
 * Pushes a branch using a short-lived Git askpass helper without embedding the PAT in the remote URL.
 * @param repoPath Local repository path.
 * @param branch Local branch to push and set as upstream.
 * @param token GitHub personal access token used only by the child Git process.
 * @returns Resolves when `git push --set-upstream` succeeds.
 * @throws If Git push fails; the temporary helper directory is removed in all cases.
 * Processing: creates a temporary platform-specific askpass script, disables configured credential helpers for this
 * invocation, supplies the token via an environment variable, pushes, then deletes the helper.
 */
export async function pushWithToken(repoPath: string, branch: string, token: string): Promise<void> {
  let remoteUrl: string;
  try {
    remoteUrl = await git(repoPath, ['remote', 'get-url', 'origin']);
  } catch {
    throw new Error('Git remote "origin" is not configured. Add an HTTPS GitHub origin before pushing.');
  }
  if (!/^https:\/\/github\.com\//i.test(remoteUrl)) {
    throw new Error('Git remote "origin" must use an HTTPS GitHub URL for token-based push. SSH remotes cannot use the configured GitHub token; change origin to https://github.com/OWNER/REPO.git.');
  }

  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'sde-askpass-'));
  const script = path.join(dir, process.platform === 'win32' ? 'askpass.cmd' : 'askpass');
  if (process.platform === 'win32') {
    const nodeExecutable = process.execPath.replaceAll('"', '\\"');
    await fs.writeFile(script, `@echo off\r\n"${nodeExecutable}" -e "const p=process.argv[1]||'';process.stdout.write(/username/i.test(p)?'x-access-token':(process.env.SDE_GITHUB_TOKEN||''))" %*\r\n`);
  } else {
    await fs.writeFile(script, '#!/usr/bin/env node\nconst p=process.argv[2]||""; process.stdout.write(/username/i.test(p)?"x-access-token":(process.env.SDE_GITHUB_TOKEN||""));\n');
    await fs.chmod(script, 0o700);
  }
  try {
    await git(repoPath, ['-c', 'credential.helper=', 'push', '--set-upstream', 'origin', branch], {
      ...process.env,
      GIT_ASKPASS: script,
      GIT_TERMINAL_PROMPT: '0',
      GCM_INTERACTIVE: 'Never',
      SDE_GITHUB_TOKEN: token
    });
  } finally {
    await fs.rm(dir, { recursive: true, force: true });
  }
}
