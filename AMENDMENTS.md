# Preregistration Amendments

`prereg-v1.0` (`49a45df`) remains immutable. All post-freeze engineering amendments detected during the estimand-masked pilot (Gate G3) or E2 screening (Gate G4) are logged here in accordance with `PREREGISTRATION.md` §9.

## Amendment 1 (`prereg-v1.1`) — Pilot schema syntax & cache-key delimiter

- **Trigger:** Gate G3 estimand-masked pilot (0% of estimands inspected; masked health metrics only).
- **Findings:**
  1. Anthropic's `output_config.format.schema` validator rejected `JUDGE_SCHEMA`'s `error_category` field with HTTP 400 (`Invalid schema: Enum value 'not_in_evidence' does not match declared type '['string', 'null']'`), causing 80/80 `sonnet55` judge calls to fail with `api_error`.
  2. `pipeline.py:classify` passed `seed_key` containing `|` into `cache_key(..., arm=...)`, which rejects `|` delimiters.
- **Changes (engineering only; zero change to prompt text, scoring rubrics, hypotheses, estimands, or corpus):**
  1. Replaced `{"type": ["string", "null"], "enum": [..., null]}` in `JUDGE_SCHEMA` (`src/sigma_val/prompts.py`) with semantically identical JSON Schema `{"anyOf": [{"type": "string", "enum": [...]}, {"type": "null"}]}` and added `anyOf` support to `validate_json_schema` (`src/sigma_val/llm_client.py`).
  2. Replaced `|` with `:` inside the `arm` parameter in `pipeline.py:classify`.
- **Disposition of prior pilot outputs:** Pilot judge outputs from `prereg-v1.0` are discarded; because `JUDGE_SCHEMA`'s hash changed, all pilot judge calls regenerate cleanly under `prereg-v1.1`.
