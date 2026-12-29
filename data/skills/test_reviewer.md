# Test Review Skill

## Review procedure
1. Identify the behavior changed by the diff and the observable result a test should assert.
2. Look for relevant added or modified tests; if repository context is needed, use only allowed read-only tools.
3. Suggest one missing boundary, failure, retry, or regression scenario tied to the changed behavior.

## Guardrails
- Do not claim a test was run or failed unless execution evidence is provided.
- Do not request test files for behavior already covered by a concrete assertion.
- Distinguish a missing test from a proven product defect and cite a changed line when making a review finding.
