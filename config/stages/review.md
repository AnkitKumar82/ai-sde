---
allowed_tools:
  - get_repository_info
  - get_environment
  - find_executable
  - list_files
  - search_files
  - get_file_info
  - read_file
  - git_status
  - git_diff
  - git_log
  - git_branches
---
# Stage: Review

Perform an independent, read-only, skeptical review of the actual changes before the workflow asks to commit or publish them.

- Read the design, implementation, tests, and GitHub push-readiness stage summaries, but independently inspect the actual Git diff, working-tree status, changed files, and relevant surrounding code.
- Re-evaluate the issue's requirements against the implementation. Do not rely only on earlier stage summaries.
- Check correctness, edge cases, regressions, test coverage, error handling, security/privacy, performance, compatibility, documentation, and scope as applicable to this repository and issue.
- Verify that tests and validation claims are supported by recorded command results. Distinguish passed, failed, skipped, and unverified checks.
- Look for misplaced, duplicate, empty, unintended, generated, or unrelated files. Inspect any repository metadata, setup, automation, and ignore/exclusion configuration added or changed by the GitHub push-readiness stage. Use the repository's conventions rather than imposing a predetermined directory layout.
- This stage is strictly read-only. Do not alter files or invoke arbitrary project commands. Git/repository inspection tools are permitted. If a defect is found, describe the evidence, impact, and recommended correction, then mark the review BLOCKED rather than silently modifying the implementation.
- Decide whether the result is genuinely ready for a human to approve for commit and PR creation. If material correctness or validation concerns remain, explain them and mark the stage blocked.

No fixed review artifact or language-specific checklist is required. The final review status must be supported by repository and execution evidence.
