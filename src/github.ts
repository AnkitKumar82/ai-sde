import type { GitHubIssue } from './types.js';

/**
 * Describes the minimal shape of a GitHub REST API error response.
 * `message` is the human-readable failure returned by GitHub; `documentation_url`
 * may point to the relevant API documentation.
 */
interface GitHubErrorResponse {
  message?: string;
  documentation_url?: string;
}

/**
 * Describes the authenticated GitHub account fields used by this CLI.
 * The API may return additional fields, which are intentionally ignored.
 */
interface GitHubUserResponse {
  login: string;
}

/**
 * Describes the subset of a GitHub issue response consumed by the workflow.
 * Pull requests also appear in the issues endpoint and are filtered separately.
 */
interface GitHubIssueResponse {
  number: number;
  title: string;
  body: string | null;
  html_url: string;
  user: { login: string } | null;
  labels: Array<string | { name?: string }>;
  pull_request?: { url: string };
}

/**
 * Describes the subset of a GitHub pull-request creation response needed by the CLI.
 * `html_url` is the browser URL printed after successful PR creation.
 */
interface GitHubPullRequestResponse {
  html_url: string;
}

/**
 * Provides GitHub REST operations without an SDK dependency.
 * The service uses Node.js's built-in `fetch`, attaches the PAT as a bearer token,
 * validates HTTP responses, and converts API payloads into the CLI's domain types.
 */
export class GitHubService {
  /**
   * Creates a GitHub API client for one repository.
   * @param token Fine-grained or classic GitHub personal access token.
   * @param owner Repository owner or organization login.
   * @param repo Repository name.
   * @returns A configured service instance; construction performs no network request.
   */
  constructor(
    private readonly token: string,
    private readonly owner: string,
    private readonly repo: string
  ) {}

  /**
   * Sends an authenticated request to the GitHub REST API.
   * @param endpoint API path beginning with `/`, for example `/user`.
   * @param init Optional fetch settings such as method and JSON body.
   * @returns Parsed JSON response typed as `T`.
   * @throws An error containing the HTTP status and GitHub's error message on failure.
   * Processing: adds GitHub headers and authorization, performs the request, reads the
   * response body once, and converts non-2xx responses into actionable errors.
   */
  private async request<T>(endpoint: string, init: RequestInit = {}): Promise<T> {
    const headers = new Headers(init.headers);
    headers.set('Accept', 'application/vnd.github+json');
    headers.set('Authorization', `Bearer ${this.token}`);
    headers.set('X-GitHub-Api-Version', '2022-11-28');
    headers.set('User-Agent', 'local-sde-cli');
    if (init.body && !headers.has('Content-Type')) headers.set('Content-Type', 'application/json');

    const response = await fetch(`https://api.github.com${endpoint}`, {
      ...init,
      headers
    });

    const responseText = await response.text();
    let payload: unknown = undefined;
    if (responseText) {
      try {
        payload = JSON.parse(responseText) as unknown;
      } catch {
        payload = responseText;
      }
    }

    if (!response.ok) {
      const errorPayload = payload && typeof payload === 'object'
        ? payload as GitHubErrorResponse
        : undefined;
      const message = errorPayload?.message ?? response.statusText ?? 'Unknown GitHub API error';
      const documentation = errorPayload?.documentation_url ? ` (${errorPayload.documentation_url})` : '';
      throw new Error(`GitHub API ${response.status} ${response.statusText}: ${message}${documentation}`);
    }

    return payload as T;
  }

  /**
   * Verifies the token and confirms access to the configured repository.
   * @returns Resolves when both `/user` and the repository endpoint succeed.
   * @throws If authentication is invalid or the token cannot access the repository.
   * Processing: calls the authenticated-user endpoint first, then checks repository access.
   */
  async verify(): Promise<void> {
    await this.request<GitHubUserResponse>('/user');
    await this.request<unknown>(`/repos/${encodeURIComponent(this.owner)}/${encodeURIComponent(this.repo)}`);
  }

  /**
   * Retrieves open issues for the configured repository.
   * @returns Up to 100 open issues mapped to `GitHubIssue`; pull requests are excluded.
   * @throws If GitHub rejects the request or the token lacks Issues read permission.
   * Processing: requests the newest open issues, filters objects containing `pull_request`,
   * and normalizes user and label fields for the rest of the application.
   */
  async listIssues(): Promise<GitHubIssue[]> {
    const endpoint = `/repos/${encodeURIComponent(this.owner)}/${encodeURIComponent(this.repo)}/issues?state=open&per_page=100&sort=created&direction=desc`;
    const data = await this.request<GitHubIssueResponse[]>(endpoint);
    return data
      .filter((issue) => !issue.pull_request)
      .map((issue) => ({
        number: issue.number,
        title: issue.title,
        body: issue.body,
        html_url: issue.html_url,
        user: issue.user ? { login: issue.user.login } : null,
        labels: issue.labels.map((label) => ({
          name: typeof label === 'string' ? label : label.name
        }))
      }));
  }

  /**
   * Creates a pull request for a branch already pushed to GitHub.
   * @param head Source branch name in the configured repository.
   * @param base Target branch name, normally the branch from which work began.
   * @param title Pull-request title.
   * @param body Markdown pull-request description.
   * @returns The browser URL of the newly created pull request.
   * @throws If the branch is missing, permissions are insufficient, or GitHub rejects the PR.
   * Processing: posts the standard GitHub pull-request payload and returns `html_url`.
   */
  async createPullRequest(head: string, base: string, title: string, body: string): Promise<string> {
    const endpoint = `/repos/${encodeURIComponent(this.owner)}/${encodeURIComponent(this.repo)}/pulls`;
    const response = await this.request<GitHubPullRequestResponse>(endpoint, {
      method: 'POST',
      body: JSON.stringify({ head, base, title, body })
    });
    return response.html_url;
  }
}
