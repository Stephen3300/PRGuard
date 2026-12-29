# Functional Review Skill

## Review procedure
1. Trace the changed branch through its visible inputs, state changes, return paths, exceptions, and retries.
2. Check boundary values and failure paths that the diff can establish.
3. State one concrete behavior and its user-visible or caller-visible consequence.
4. Cite only a changed-line evidence ID. If the diff does not support a defect, abstain.

## Guardrails
- Do not infer callers, runtime state, or tests that are not in the supplied context.
- Do not report style preferences as functional defects.
- Repository reads are optional context; they are not evidence unless the relevant behavior is also supported by the diff.
