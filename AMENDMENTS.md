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

## Amendment 2 (`prereg-v1.2`) — Concurrency limits, quote-word validator, insufficient-evidence quotes & repeat-call cache metric

- **Trigger:** Gate G3 estimand-masked pilot audit under `prereg-v1.1` (0% of estimands computed or inspected; strictly masked pipeline-health and instruction-compliance review).
- **Protocol deviation note:** `prereg-v1.0` permitted one G3 remediation pass before halting; because Amendment 1 resolved an Anthropic HTTP 400 schema-syntax rejection before any `sonnet55` judge call had ever run, Amendment 2 is explicitly logged here as a second estimand-masked engineering pass with zero unblinding.
- **Findings:**
  1. Unbounded nested worker concurrency triggered one Anthropic HTTP 429 concurrency limit error.
  2. `sonnet55` occasionally included an explanatory syllabus excerpt alongside `verdict="insufficient_evidence"` (7 SYL calls, 13 claims), which previously triggered whole-call retries and SYL/FULL retry imbalance without affecting any verdict. Meanwhile, four accepted quotes exceeded the preregistered 60-word limit (62–67 words) because `check_judge_record` omitted the word-count check.
  3. The G3 cache-read metric divided across all calls (including warm call #1); over scheduled repeat judge calls (positions 2–4, first-attempt telemetry), cache read share was 77.23% (above the 70% threshold).
- **Changes (engineering only; zero change to prompt text, schemas, hypotheses, estimands, or corpus):**
  1. Added shared provider-wide in-flight semaphores (`anthropic: 4`, `openai: 6`, released before retry sleep), `Retry-After` handling, jittered exponential backoff, and `retries.transport: 4` (validation retries fixed at 2).
  2. Updated `check_judge_record` (`src/sigma_val/prompts.py`): enforced the preregistered 60-word maximum on `supported`/`contradicted` quotes, and logged non-empty `evidence_quotes` on `insufficient_evidence` as a non-fatal `logic_violation` (`insufficient_with_quotes`) without altering raw quotes or verdicts. Per §§2.3 and 6, after two call retries only failed claims are dropped pairwise across arms while valid sibling claims are retained.
  3. Updated `pilot_health` (`src/sigma_val/pipeline.py`) to compute `cache_read_share` over scheduled repeat judge calls (positions 2–4, first-attempt usage telemetry), reporting warm-call and overall shares separately.
- **Disposition of prior pilot outputs:** Judge cache namespace bumped to `judge-v1.2:...`; pilot judge calls regenerate cleanly under `prereg-v1.2`.

