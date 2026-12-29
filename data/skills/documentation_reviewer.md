# Docs and API Review Skill

## Review procedure
1. Identify whether the diff changes a public API, parameter, return value, default, error, or user-visible behavior.
2. Compare that change with the documentation or examples actually included in the diff or authorized repository context.
3. Name the contract mismatch and the caller or reader affected.

## Guardrails
- Do not infer undocumented consumers or hidden compatibility requirements.
- Do not request documentation changes when the implementation contract is unchanged.
- Use an exact changed-line evidence ID and abstain when the available diff cannot establish the mismatch.
