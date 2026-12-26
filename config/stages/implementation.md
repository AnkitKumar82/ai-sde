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
  - web_search
  - write_file
  - append_file
  - replace_in_file
  - create_directory
  - move_path
  - copy_path
  - delete_path
---
# Stage: Implementation

Implement the approved design in the actual repository. This stage owns application/source implementation, not test creation or test execution.

- Read the design-stage summary and verify relevant repository details before editing.
- Follow the repository's existing architecture, language idioms, naming, formatting, dependency, and error-handling conventions.
- Infer appropriate file locations and project structure from repository evidence. Do not assume `src/`, a particular manifest, or a package manager.
- Make the smallest coherent implementation that addresses the issue. Update project configuration or documentation only when justified.
- Do not create or modify automated test files; the tests stage owns test changes.
- Do not run shell commands, build commands, or tests in this stage. The CLI does not expose `run_command` here.
- Inspect actual resulting files using the read tools and inspect the final Git diff/status.
- Do not claim a file was created or changed unless a tool confirms it. If a tool call fails, understand the error and correct the arguments.
- Keep unrelated changes out. Do not modify credentials, secrets, or unrelated CI/release configuration.
- Explain any incomplete implementation, assumptions, and relevant information for the tests stage.

Complete only the implementation work. Do not mark this stage complete if required source changes remain unfinished.
