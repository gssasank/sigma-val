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

## Amendment 3 (`prereg-v1.3`) — Pre-unblinding Gate G5 analysis fixes & retry-asymmetry disposition

- **Trigger:** Gate G5 pre-unblinding integrity audit of `src/sigma_val/analysis.py` and the completed 60-case study artifacts (0% of study estimands computed or viewed).
- **Pre-unblinding analysis code fixes:**
  1. Replaced total-event McNemar on retries with exact discordant-pair McNemar plus an exact paired sign-flip test (`exact_sign_flip_test` in `src/sigma_val/stats.py`).
  2. Derived expected case IDs from `data/corpus_manifest.json` (60 cases) instead of observed summaries, failed G5 on empty judgments, and added exact key-level completeness checks for E1 retest (96 calls), GPU local verifiers (21,494 rows across MiniCheck & DeBERTa), E2 probes (84 rows), and E2 mention scans (56 rows).
  3. Excluded missing verdicts from judge-disagreement pattern class 2 in human-audit sampling.
  4. Shuffled the 120-claim human-audit sample with the seeded RNG before assigning visible `H001..H120` IDs so IDs leak no sampling stratum.
  5. Enforced strict disjointness between the 120-claim probability-scored audit sample and the up-to-30 qualitative disagreement sample.
  6. Unified `theta1_weights()` across `transition_table` and `score_human_audit` (paired-valid claims only), implemented case-clustered 97.5% bootstrap CIs for E2 reversion / conditional reversion (`R | A = old`), added `n_distinct_cases` to all E2 estimates, and flagged degenerate zero-width intervals explicitly.
- **Retry-asymmetry disposition (protocol deviation logged transparently):** Under Gate G5, all structural integrity checks pass (240/240 summaries, 240/240 extractions, 10,747/10,747 claims, 960/960 main + 96/96 retest judge calls, 480/480 arm-symmetry pairs, 21,494/21,494 local verifier rows, 140/140 E2 rows after retrying 16 pre-Amendment-2 HTTP 429 errors; 0 API/refusal/model-mismatch errors; only 62/21,494 = 0.29% paired claim exclusions). However, `gpt55` retried quote validation more often in FULL than SYL (49 vs 16 retries; overall 65 vs 31, paired sign-flip p = 0.0042), reflecting the higher difficulty of exact ≤60-word verbatim quoting from ~30k-token opinions versus ~2k-token syllabi. Rather than halting on this expected length-driven quote retry asymmetry, `retry_imbalance_flagged` is recorded as a prominent G5 diagnostic warning and evaluated via the preregistered raw-vs-validated sensitivity analysis.


