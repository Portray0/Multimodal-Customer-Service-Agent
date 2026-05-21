# Agent Framework Phase 3 Task Plan

## Goal

Finish the remaining practical Agent framework reliability loop: human-review routing for high-risk requests and retry-only-failed batch evaluation.

## Current Phase

- Status: in_progress
- Branch: codex/agent-framework
- Scope: routing, trace/status preservation, eval retry filtering, CLI passthrough, tests, plan docs.

## Tasks

- [x] Phase 3 plan document
- [x] Human-review route tests and implementation
- [x] Retry-failed ID tests and implementation
- [x] CLI passthrough and docs plan update
- [x] Focused and full verification
- [x] Commit only Phase 3 files

## Guardrails

- Do not touch local config or data/images changes.
- Keep retrieval ranking, prompts, and answer formatting behavior unchanged except for high-risk human-review requests.
- Use TDD for production behavior.
