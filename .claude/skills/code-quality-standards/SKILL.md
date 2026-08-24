---
name: code-quality-standards
description: Default code quality bar for writing or editing code in this project — comment discipline, naming, error handling, DRY/YAGNI, and a Definition-of-Done checklist. Use whenever writing, editing, or reviewing code, in any language.
---

This skill defines the **default behavior** when writing or editing code, applicable across any language or project. This is not a "nice to have" checklist — it is the bar a coding task must clear to be considered done.

## 1. Core Principles (mandatory, non-negotiable)

1. **Code explains itself first; comments only add context on top.** If a comment is needed to understand what the code does, rename the variable/function instead of adding a comment.
2. **One function does exactly one thing.** If a function's name needs "and" to describe it, split it.
3. **No dead code.** No commented-out code, no unused functions/imports, no `if False` / leftover debug branches.
4. **Errors must be handled explicitly.** No bare `except:` / empty catch blocks that swallow errors silently.
5. **Don't repeat yourself (DRY), but don't over-abstract prematurely (YAGNI).** Duplication twice is acceptable; only extract a shared function on the third repetition.
6. **Consistency across the entire codebase** — a single convention for naming, formatting, and file structure; no style drift between modules.

## 2. Comment Discipline (the most important section — this is the most common failure mode)

### DO NOT write a comment when:
- It just restates what the line of code already says (`# increment i` above `i += 1`).
- It describes a function/variable name that's already self-explanatory (`# function to calculate sum` above `def calculate_sum():`).
- It's a "changelog" of the editing process (`# fixed bug on Aug 20`, `# tried this approach first`) — use git commit messages for this, not comments.
- It's covering up bad code (instead of commenting a messy block, rewrite the block to be clear).

### ONLY write a comment when:
- Explaining **"why"** behind a non-obvious decision (e.g. `# O(n²) is fine here since n is always <20, avoids sort overhead`).
- Warning about a **side-effect / gotcha** that can't be inferred from the function name (e.g. `# this mutates the input list, does not return a copy`).
- A **TODO with concrete context**, not a vague one (`# TODO: switch to batch API once daily volume >10k`, not `# TODO: fix later`).
- Docstrings for public functions/classes/APIs — describing the **contract** (inputs, outputs, exceptions raised), not narrating internal logic.
- Explaining an algorithm/formula/business rule that isn't self-evident from the code (e.g. a domain-specific rule, reference to a paper/spec).

### Reasonable density
A 100-line file with moderately complex logic should have **0-5 comments**. If comments appear every few lines as a matter of habit, that's a signal the code is being "translated" into prose instead of being written clearly in the first place.

## 3. Naming & Structure

- Variable/function names describe **business meaning**, not data type (`user_list` is wrong, `active_users` is right).
- Booleans: prefix with `is_`, `has_`, `should_` (`is_valid`, not `valid_flag`).
- Functions: verb + noun (`calculate_ic`, `fetch_transcript`), not a bare noun (`ic`, `transcript`).
- Recommended function length ≤ 40 lines; class ≤ 300 lines — exceeding this is a signal to split.
- Nesting depth ≤ 3 levels — use early returns instead of deeply nested if-else.
- No magic numbers/strings in logic — pull them into named constants/config.
- Separate every module into 3 layers: **I/O (file/API reads-writes)** — **business logic (computation, rules)** — **orchestration (flow control)**. Don't mix business logic into a data-fetching function.

## 4. Error Handling & Logging

- Catch specific exceptions (`except ValueError:`), not broad catches unless there's a clear reason (and it must log/re-raise).
- Fail fast: validate inputs at the top of a function; don't let bad input drift deep into logic before surfacing, making it hard to trace.
- Log with context (`logger.error(f"Failed to fetch {ticker}: {e}")`), not bare `print(e)`.
- Never swallow an exception just to "keep running" unless that's a deliberate design decision explained with a comment.

## 5. Mandatory Checklist by Phase

### A. Before writing code (Planning)
- [ ] Input/output are clearly defined, along with at least 2-3 edge cases to handle
- [ ] Existing codebase checked — avoid rewriting logic that already exists
- [ ] File/module structure decided before creating files (not created ad hoc and cleaned up later)
- [ ] Naming/style convention chosen consistent with the rest of the project (if working in an existing codebase)

### B. While writing code
- [ ] Each function does one thing, and its name reflects exactly that
- [ ] No bare magic numbers/strings in logic
- [ ] Errors handled explicitly, no bare except / empty catch
- [ ] No leftover `print()` / `console.log()` debug statements, no commented-out code
- [ ] Comment Discipline from Section 2 applied — before every comment, ask: "is this a why or a what?"
- [ ] I/O separated from business logic separated from orchestration

### C. After writing code (before handoff/commit)
- [ ] Run the language's formatter/linter (see table in Section 6)
- [ ] Run relevant tests, confirm they pass; write new tests for important logic if missing
- [ ] Read through the full diff once, remove unnecessary comments, remove dead code
- [ ] No vague TODOs left, no leftover debug statements
- [ ] Docstrings/README updated if the public API changed
- [ ] Commit message is clear and atomic (one commit = one logical change, not a bundle of unrelated changes)

## 6. Language Convention Quick Reference

| Language | Formatter/Linter | Naming | Test framework |
|---|---|---|---|
| Python | `black` + `ruff` | snake_case (vars/functions), PascalCase (classes) | `pytest` |
| JavaScript/TypeScript | `eslint` + `prettier` | camelCase (vars/functions), PascalCase (classes/components) | `vitest`/`jest` |
| Java | `checkstyle`/`spotless` | camelCase, PascalCase (classes) | `JUnit` |
| Go | `gofmt` + `golangci-lint` | camelCase, PascalCase (exported) | built-in `testing` |
| C++ | `clang-format` | per project style guide (Google/LLVM) | `gtest` |

If the project already has its own convention (`.eslintrc`, `pyproject.toml`, an internal style guide, etc.) — **that convention takes priority** over the table above.

## 7. Anti-patterns to Actively Avoid

- **Comments that echo the code** — covered in Section 2.
- **God function/class** — a single function/class carrying too many responsibilities.
- **Deep nesting** instead of early returns/guard clauses.
- **Copy-pasted code** instead of extracting a shared function (from the 3rd repetition onward).
- **Generic, meaningless names**: `data`, `temp`, `result`, `handle_stuff`, a `utils.py` that catches everything unrelated.
- **Hardcoded config/secrets** in logic instead of a config file/env variable.
- **Silent failure** — a try/except that only exists to prevent a crash, without handling or logging anything.
- **Premature over-engineering** — adding abstractions/design patterns for cases that haven't occurred yet.

## 8. Definition of Done for Any Coding Task

A task is only considered done when **all** of the following are true — not "mostly true":

- [ ] Code runs correctly and has been tested (manually or via automated tests)
- [ ] Checklist A-B-C from Section 5 has been completed
- [ ] No comments violate Section 2
- [ ] No dead code or leftover debug statements
- [ ] Naming is consistent, no vague generic names
- [ ] Errors are handled explicitly, no silent failure
- [ ] If modifying an existing codebase: existing conventions are not broken

Before reporting a task as complete, run through the Section 8 checklist once as an independent review step — don't consider a task done just because the code "runs."
