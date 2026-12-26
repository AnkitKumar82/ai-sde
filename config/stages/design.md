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
---
# Stage: Design

Understand the issue in the context of the actual repository and produce an implementation plan. This stage is strictly read-only.

- Begin with repository metadata and a root-level file listing.
- Discover the language, architecture, package/build tools, conventions, relevant code, existing tests, and documentation from evidence. Do not assume any directory layout or ecosystem.
- Trace the behavior or feature described by the issue. Separate verified facts from hypotheses and note uncertainty.
- Consider compatibility, security, performance, migration, and regression risks where relevant.
- Identify the likely files/components to change and describe how the implementation should work.
- Identify tests and validation that the later tests stage should add/run.
- Do not create, edit, move, copy, or delete any repository files. Do not invoke arbitrary project commands, builds, or tests. Git/repository inspection tools are permitted; the CLI does not expose mutation or arbitrary command-execution tools during this stage, and any attempt to call them is rejected.
- Do not create a design document in the repository. Return the design plan in your final stage response so the implementation stage can use it as context.

Finish with an evidence-based design summary, assumptions, risks, suggested file changes, and validation plan. Do not implement the solution in this stage.
