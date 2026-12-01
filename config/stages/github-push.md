---
allowed_tools:
  - get_repository_info
  - get_environment
  - find_executable
  - list_files
  - search_files
  - get_file_info
  - read_file
  - write_file
  - append_file
  - replace_in_file
  - create_directory
  - move_path
  - copy_path
  - delete_path
  - git_status
  - git_diff
  - git_log
  - git_branches
---
# Stage: GitHub Push Readiness

Prepare the actual repository for a safe, maintainable, and reproducible GitHub push. This stage is repository-aware and language/framework agnostic. You must infer what is appropriate from the repository's contents, conventions, detected environment, issue changes, and earlier stage evidence. Do not follow a fixed list of filenames or assume a particular language, runtime, framework, package manager, or project layout.

- Inspect the complete relevant repository structure, current Git status/diff, implementation and tests, project metadata, local development conventions, and available environment/tooling.
- Determine whether the repository already contains the project/system support files and configuration that are genuinely required for this repository to be cloned, understood, developed, built, tested, and maintained consistently.
- Evaluate whether the repository has an appropriate native ignore/exclusion mechanism for its detected languages, frameworks, build tools, package managers, IDEs, generated outputs, caches, local environment data, and sensitive material. Infer the correct mechanism and file format from repository evidence; do not assume or hard-code a particular filename or format.
- Check that files required by the existing project conventions are present and internally consistent. Consider manifests, lock data, workspace/build configuration, developer instructions, licensing/contribution metadata, automation configuration, and other repository-level support only when the project context justifies them. Do not create these categories blindly.
- Make the smallest justified changes needed to close real readiness gaps. Prefer extending existing project conventions over introducing parallel or duplicate systems. Do not create a new project scaffold or duplicate configuration when an existing equivalent already serves the purpose.
- Do not change feature implementation or rewrite tests in this stage. If an application-code or test defect is discovered, report the evidence and mark this stage BLOCKED so the earlier stage can address it.
- Do not install dependencies or create temporary diagnostic scripts. Do not add credentials, tokens, local machine paths, generated binaries, dependency trees, caches, or other machine-specific/private content to version control.
- Preserve existing file encodings and line endings when editing files. Do not replace a repository file with a different encoding merely to make an edit easier.
- Do not run `git commit`, `git push`, GitHub CLI publishing commands, or create a pull request. The CLI orchestrator owns the final commit, remote push, and PR operations after the final review and human approvals.
- Inspect the final status and diff. Confirm that required source, test, build, and project metadata remain included while generated, private, and unrelated artifacts are excluded according to the repository-appropriate mechanisms and CLI safety exclusions.
- Explain which readiness checks you performed, which files you changed and why, what evidence supports the choices, and anything that remains unverified. Do not claim a file is present, valid, or safe unless you inspected it.

Mark this stage COMPLETE only when the repository is ready for the final read-only review and subsequent approved push. Mark it BLOCKED when a material readiness concern cannot be resolved safely, and identify the exact evidence and next action.
