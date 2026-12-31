# AGENTS.md — conventions for agents working in this repo

These instructions apply to all agents (human or AI) writing code or
notebooks in this repository.

## Notebook documentation convention (standing preference of the repo owner)

When writing or updating **any** Jupyter notebook in this repo, **before
every code cell** include an extensive markdown cell that covers:

1. **What the cell tries to achieve** — the goal of this step in the analysis.
2. **How** — the method, key parameters, and why they were chosen.
3. **How to interpret the result** — what the printed output / figures /
   numbers mean, what indicates success vs. a problem, and what to look at.

Rules:

- Do not leave code cells undocumented. A section header alone is not
  enough — each code cell needs its own goal/method/interpretation note
  directly above it.
- Keep the description next to the cell it documents (immediately above),
  so the reader can follow cell-by-cell.
- Prefer concrete interpretation guidance (what values/shapes/patterns to
  expect, what would look wrong) over generic statements.
- Execute notebooks top-to-bottom before committing and commit the outputs,
  so reviewers can read results without running anything.
