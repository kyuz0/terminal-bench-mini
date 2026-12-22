# Provenance

The task definitions under `tasks/` are selected Terminal-Bench 2.1 tasks from
`harbor-framework/terminal-bench-2-1`, revision
`5c8eadf1f393183288fa08b8f73ca9a469cc5e00`. The verifier for
`configure-git-webserver` is locally hardened so invalid SSH configurations
fail promptly instead of waiting for the outer verifier timeout; its
agent-facing instruction and environment are unchanged. All other task content
is unmodified. Task authorship is retained in each `task.toml`; the upstream
Apache-2.0 license is included as `LICENSE`.

The result set under `results/` was produced locally with the model, endpoint,
agent, hardware, timing, and token metadata recorded in its JSON files. Raw
Harbor scratch jobs are not bundled; copied ATIF transcripts and normalized
per-task results are included.

## HARD-3

The Apache-2.0 task packages in `hard3/tasks/` retain the upstream authorship.
The [suite manifest](hard3/suite.json) records original repository paths,
revisions, Harbor checksums and packaged tree digests. Heap comes from
harbor-framework/terminal-bench-2-1. The measured archive omitted the upstream
.gitignore and stored solution/solve.sh without its executable bit. All retained
files match upstream bytes. GPT-2 comes from harbor-framework/terminal-bench-2
and Coq from harbor-framework/terminal-bench. Both match upstream bytes and modes.
The evaluation templates are separate from the packages. The public study
contains measurements and result hashes. Private sessions are excluded.
