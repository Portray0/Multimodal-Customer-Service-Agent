# Findings

## 2026-05-20

- Existing Agent framework acceptance criteria are largely covered by prior commits.
- Remaining concrete design items suitable for implementation are retrying failed question IDs and surfacing human review for high-risk support requests.
- Local unrelated changes exist in configs and data/images; they must remain unstaged.

## 2026-05-21

- Phase 3 is committed as `3f4812a feat: add agent reliability controls`.
- Remaining design targets suitable for final implementation are `AgentOutput`, trace `llm_calls`, tool result trace records, batch `AgentState` snapshots, and richer summary aggregation.
- Cost accounting can be represented as nullable aggregate fields because current LangChain wrappers do not consistently expose API price metadata.
- Final-phase implementation can add observability as side-channel trace data without changing public answer behavior, retrieval ranking, prompt text, or submission formatting.
- `docs/` is ignored by `.gitignore`; local documentation files under that directory exist but require `git add -f` if they should be committed.
- Existing README is useful as a quick-start, but the new educational guide is better suited for explaining architecture, Agent design choices, observability, and extension workflow.
- Resume-oriented claims are now backed by an explicit guide section mapping each claim to implementation evidence, source files, trace artifacts, and interview talking points.
