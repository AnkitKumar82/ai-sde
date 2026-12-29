/**
 * Minimal, dependency-free `.gitignore` matcher for the Context Manager scanner.
 *
 * The repository convention (see `tests/context-manager-mocks.ts`) is that no new dependencies
 * are introduced, so this module implements the subset of gitignore semantics the scanner needs:
 * comments (`#`), negation (`!`), directory-only patterns (trailing `/`), root anchoring
 * (leading `/` or any embedded `/`), and `*`/`**`/`?` globs. Later rules override earlier ones,
 * matching git's "last match wins" evaluation order.
 *
 * Supported subset (documented limitation): character classes (`[abc]`), backslash escapes, and
 * nested `.gitignore` files are not handled. Unsupported syntax degrades toward *more* exclusion,
 * never toward leaking ignored files into the index.
 */

/** One parsed `.gitignore` rule. */
export type GitignoreRule = {
  /** Compiled matcher for the rule's glob, tested against forward-slash relative paths. */
  regex: RegExp;
  /** `true` when the rule only applies to directories (pattern ended with `/`). */
  directoryOnly: boolean;
  /** `true` when the rule was negated (`!` prefix) and re-includes matching paths. */
  negated: boolean;
};

/**
 * Tests a repository-relative path against the parsed rules.
 * @param relativePath Repository-relative path using forward slashes.
 * @param isDirectory Whether the path refers to a directory.
 * @returns `true` when the path is ignored (last matching rule wins, per git semantics).
 */
export type GitignoreMatcher = (relativePath: string, isDirectory: boolean) => boolean;

/**
 * Converts one gitignore glob segment into a regex source fragment.
 * @param segment Single path segment of the pattern (no `/`).
 * @returns Regex source matching one path segment; `*` becomes `[^/]*` and `?` becomes `[^/]`.
 * Processing: escapes regex metacharacters, then replaces `*` and `?` with segment-local wildcards.
 */
function segmentToRegex(segment: string): string {
  const escaped = segment.replace(/[.+^${}()|[\]\\]/g, '\\$&');
  return escaped.replaceAll('*', '[^/]*').replaceAll('?', '[^/]');
}

/**
 * Converts a gitignore pattern body (no leading `!`, no trailing `/`) into a regex.
 * @param pattern Normalized pattern using forward slashes; may contain `*`, `**`, and `?`.
 * @param anchored Whether the pattern is anchored to the repository root.
 * @returns Compiled regex matching full repository-relative paths.
 * Processing: splits on `/`, maps `**` to a cross-segment wildcard and other segments through
 * `segmentToRegex`, then allows any deeper nesting so directory patterns also cover their contents.
 * A leading double-star segment is made optional, so a pattern prefixed with `**` and a slash
 * also matches a root-level `foo.js`.
 */
function patternToRegex(pattern: string, anchored: boolean): RegExp {
  const segments = pattern.split('/');
  let prefix = '';
  if (segments[0] === '**') {
    segments.shift();
    prefix = '(?:.*/)?';
  }
  const source = segments
    .map((segment) => (segment === '**' ? '(?:.*)' : segmentToRegex(segment)))
    .join('/');
  // A pattern naming a directory must also match everything beneath it (git semantics),
  // so allow an arbitrary nested suffix after the match.
  return new RegExp(`^(?:${prefix}${anchored ? '' : '(?:.*/)?'}${source})(?:/.*)?$`);
}

/**
 * Parses `.gitignore` file content into an ordered rule list.
 * @param content Raw `.gitignore` text; line endings may be LF or CRLF.
 * @returns Rules in file order; empty when the content has no effective rules.
 * Processing: splits lines, trims, skips blanks and `#` comments, strips a leading `!` negation,
 * records directory-only patterns (trailing `/`), and anchors patterns containing an embedded `/`.
 */
export function parseGitignore(content: string): GitignoreRule[] {
  const rules: GitignoreRule[] = [];
  for (const rawLine of content.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (line === '' || line.startsWith('#')) continue;

    let body = line;
    let negated = false;
    if (body.startsWith('!')) {
      negated = true;
      body = body.slice(1);
      if (body === '') continue; // A bare "!" is not a valid rule.
    }

    let directoryOnly = false;
    if (body.endsWith('/')) {
      directoryOnly = true;
      body = body.slice(0, -1);
      if (body === '') continue;
    }

    // Git anchors a pattern to the repository root when it contains an embedded slash
    // (after stripping any leading slash); bare names match at any depth.
    const anchored = body.startsWith('/');
    const normalized = body.replace(/^\/+/, '').replace(/\/+$/, '');
    if (normalized === '') continue;

    rules.push({ regex: patternToRegex(normalized, anchored), directoryOnly, negated });
  }
  return rules;
}

/**
 * Builds a matcher from parsed rules implementing git's "last match wins" semantics.
 * @param rules Ordered rules produced by `parseGitignore`.
 * @returns Matcher function; always returns `false` when no rule matches.
 * Processing: evaluates every rule in order and keeps the outcome of the last match, so a
 * negation (`!pattern`) after a broader ignore re-includes the path.
 */
export function createGitignoreMatcher(rules: GitignoreRule[]): GitignoreMatcher {
  return (relativePath: string, isDirectory: boolean): boolean => {
    let ignored = false;
    for (const rule of rules) {
      if (rule.directoryOnly && !isDirectory) continue;
      if (rule.regex.test(relativePath)) ignored = !rule.negated;
    }
    return ignored;
  };
}
