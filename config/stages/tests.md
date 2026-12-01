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
  - write_file
  - append_file
  - replace_in_file
  - create_directory
  - delete_path
  - run_command
---
# Stage: Validation and Tests

Independently determine how this repository and this issue should be validated. This stage owns automated test creation/updates and test/build/static-analysis execution.

- Read the design and implementation summaries, then verify the actual changes and repository conventions.
- Discover the project's language, test framework, package manager, build system, and existing test conventions from repository files and available tooling.
- Do not assume a test directory, test framework, command, or ecosystem. Use the project's existing conventions. For a genuinely new repository, choose a proportionate standard approach and explain it.
- Add or update automated tests that meaningfully exercise changed behavior, including relevant edge cases and regressions. Base expected results on the issue requirements and existing documented behavior, not on what the current implementation happens to return. Never weaken or rewrite assertions merely to make a failing implementation pass.
- Prefer changes to test files and test configuration only. Do not rewrite production implementation as part of routine test setup. If testing exposes a production defect, document the exact failing input, expected result, actual result, and command output, then mark this stage BLOCKED so the implementation can be corrected deliberately.
- Run relevant tests and additional checks appropriate to the project (for example type checks, builds, static analysis, or focused integration tests).
- Use `run_command` with an executable and separate argument array. Discover available executables when needed. Do not invent command output or report success from inspection alone.
- If dependency installation or a command is blocked by network, missing tooling, permissions, or environment constraints, record the exact evidence and consider an offline alternative. Do not repeat an unchanged failing command.
- Avoid unnecessary dependency churn. Inspect existing manifests and lockfiles before installing a test framework; use the existing test stack whenever possible. If no test stack exists, choose one minimal option and explain why it is needed.
- Do not create ad hoc debug, trace, manual-validation, or duplicate test scripts in the repository when the actual test suite can validate the behavior. Prefer the project's test runner and focused commands. If a temporary diagnostic file is genuinely necessary, delete it before completion and verify it is absent from Git status.
- Once the relevant automated tests and justified checks have passed, stop. Do not keep creating extra validation scripts or repeat equivalent successful checks merely to consume more tool calls. If the test command passes but a separate required check remains unavailable, report that limitation explicitly rather than inventing more checks.
- Inspect test changes and results. Explain what was run, what passed or failed, and what could not be verified. Keep dependencies, generated files, caches, and temporary artifacts out of the final diff unless they are intentionally required by the project.

Use engineering judgment to decide whether validation is sufficient for this issue. Do not mark the stage complete when important validation remains unresolved without explaining why.
