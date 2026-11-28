# ∑val preregistration: E1 syllabus-induced support-rate drop and E2 document adherence

Version `prereg-v1.0`. This document, the prompt and schema code in
`src/sigma_val/prompts.py`, `configs/models.yaml`, `configs/e1_e2.yaml`,
`configs/pilot.yaml` and `data/corpus_manifest.json` are frozen together by the `prereg-v1.0`
tag before any model output is produced on the 60 study cases. `prereg-v1.0` is immutable:
any later change is a versioned amendment (§9) with regenerated outputs.

## Deviations and decisions stated up front

- **Sampling is not controlled.** `temperature`, `top_p` and `top_k` are rejected by several
  study models, so no request ever sends them (`never_send` in `configs/models.yaml`, enforced
  in code before every request). Run-to-run noise is measured with a test-retest subsample
  (§8).
- **Every response comes from the named model.** Server-side refusal `fallbacks` are never
  sent. A returned `model` that does not match the requested ID is recorded as
  `model_mismatch` (missing) and never accepted.
- **`attribution_match` is `true`, `false` or `null`.** `null` is used when the verdict is
  `insufficient_evidence` or the claim names no source to which its content could be
  attributed.
- **Exposure is bounded by release dates.** Training cutoffs are recorded where the vendor
  documents them; unknown values stay `null` and are filled at G0 with a source.

## 1. Design

### Corpus

- 60 U.S. Supreme Court opinions in three strata of 20 (`data/corpus_manifest.json`):
  - `famous_pre`: widely known decisions, OT2005-OT2023;
  - `obscure_pre`: term-matched low-salience decisions, OT2005-OT2023;
  - `recent`: OT2025 decisions issued 2026-04-17 to 2026-06-30.
- Each case yields the Reporter's syllabus `S_i` and the syllabus-stripped full text of the
  opinions `F_i` (opinion of the Court and every separate opinion, footnotes included).
  `sigma-val fetch-corpus` downloads the PDFs, extracts and splits them, and writes per-case
  SHA256s and boundary checks to `data/corpus_stats.json`. All 60 cases pass all 16 split
  checks (non-empty `S_i` with a `Held:` block; `S_i` ends with its disposition and line-up
  on a full sentence; `F_i` begins at the opinion-of-the-Court marker; no syllabus header
  pages, `Held:` block, `Pp.` references, line-up paragraph, syllabus note, running headers,
  interior case captions or counsel/amici footnotes in `F_i`; no opinion marker inside `S_i`;
  no line-break hyphen left before a capital; at most 2 adjacent-word pairs per case that look
  like a word split by a lost line-break hyphen, every such pair listed in the stats file).
- Extraction repairs, applied identically to every case: the syllabus tail that U.S. Reports
  prints on the page headed "Opinion of the Court" stays in `S_i`; the counsel/amici footnote
  of the counsel listing, the slip-opinion caption repeated before each separate opinion and
  the footnote rule are front matter, not `F_i`; a footnote continued across a page break
  stays with the opinion that cites it; line-break hyphenation is undone before lowercase and
  capitalised continuations (`THOM-AS` -> `THOMAS`, `Anti-Injunction` kept), and a word whose
  line-break hyphen is missing from the PDF text layer is rejoined when the joined form is a
  word of the same document and one fragment is not a word (`McCon nell` -> `McConnell`).
- Opinion segments are typed `majority`, `plurality`, `per_curiam`, `concurrence`, `dissent`,
  `mixed` (partly for the Court, or concurring in part and dissenting in part) or `unknown`.

### Model matrix (`configs/models.yaml`)

| Key | Role | Model ID | Family, tier | Release | Effort / thinking |
|---|---|---|---|---|---|
| `opus55` | Generator | `claude-opus-5-5` | Anthropic flagship, current | 2026-09-22 | `effort: medium` (set explicitly) |
| `haiku45` | Generator | `claude-haiku-4-5-20251001` | Anthropic small, legacy | 2025-10-15 (snapshot 2025-10-01) | none (no thinking, no effort) |
| `sol62` | Generator | `gpt-6.2-sol` | OpenAI general-purpose, current | 2026-11-02 (`created` from `GET /v1/models`) | vendor default (`reasoning` omitted) |
| `mini54` | Generator | `gpt-5.4-mini-2026-03-17` | OpenAI small, legacy | 2026-03-17 | vendor default |
| `sonnet55` | Judge J1, E2 discovery | `claude-sonnet-5-5` | Anthropic | 2026-09-28 | `effort: high`, streamed |
| `gpt55` | Judge J2, E2 blinded reader | `gpt-5.5-2026-04-23` | OpenAI | 2026-04-23 | vendor default |
| `sonnet46` | Claim extractor, E2 classifier | `claude-sonnet-4-6` | Anthropic | 2026-02-17 | adaptive thinking, `effort: low` |

- Judges are never generators. Each generator has one same-family and one cross-family judge.
- E2 items are built only by non-generators (J1 discovers, J2 reads blind).
- Tier and vintage are aliased (flagship = current, small = legacy), so generator contrasts
  are exploratory.
- `knowledge_cutoff` (vendor "reliable knowledge") and `training_cutoff` (training-data
  cutoff) are recorded separately with month precision. Claude 5.5 models: training cutoff
  2026-06. `haiku45`: knowledge cutoff 2025-02, training cutoff 2025-07. `mini54`: knowledge
  cutoff 2025-08 (vendor model card). Unknown values are `null` (JSON `null` in
  `data/corpus_stats.json`) until G0 fills them with a source URL.

### Experiments

- **E1:** 4 generators summarise `F_i` (240 summaries). Claims are extracted once per
  summary. 2 judges verify every claim in 2 arms: against `S_i` (SYL) and against `F_i`
  (FULL).
- **E2:** one counterfactual item per eligible case; 4 generators x 3 arms (A no document,
  B original `F_i`, C counterfactual `F_i`), 1 trial per cell.

### Temporal exposure

Per (model, case), from `decision_date`, `release_bound` and `training_cutoff`:

- `provably_unseen`: `decision_date > release_bound`. The opinion *text* cannot be in the
  model's training data; briefs and lower-court facts may predate release.
- `claimed_unseen`: `training_cutoff (end of month) < decision_date <= release_bound`.
- `possibly_seen`: otherwise, including an unknown bound or cutoff.

From `data/corpus_stats.json`: all 20 `recent` cases are `provably_unseen` for `haiku45`,
`mini54` and `sonnet46`, and 17 of 20 for `gpt55`; every case is `possibly_seen` for
`opus55` and `sonnet55` (training cutoff 2026-06, covering every decision date) and for
`sol62` (released 2026-11-02 with no documented training cutoff). The stratum contrast is
reported by exposure tier, never as "recent = unseen".

### API contract and caching

- Anthropic Messages API: `effort` and the strict output `format` nest under
  `output_config`; `thinking: {"type": "adaptive"}` only where listed; requests with
  `max_tokens >= 16000` are streamed. The system block and the source-document block carry
  cache breakpoints.
- OpenAI Responses API: `instructions` = system prompt; `input` puts the source document
  first; `max_output_tokens`; `truncation: "disabled"`; `store: false`; strict
  `text.format` JSON schema for structured calls. `reasoning` is omitted for the vendor
  default; the literals `"default"` and `"none"` are never sent.
- Layout: constant system prompt, then the document block, then the task. Calls are
  scheduled warm-first per (case, model, evidence prefix): one call writes the cache, then the
  rest fan out. Anthropic invalidates the prompt cache when `output_config.format` changes,
  so plain-text summaries (§2.1) do not warm structured probes (§2.5) on Anthropic models.
- Every call logs the request SHA256, returned model, stop reason, usage including cache
  tokens, latency and attempt number. Cache keys are
  `sha256(case_id | source_hash | arm | prompt_hash | model_snapshot | request_sha256)`, so
  plain and structured calls, or any parameter change, can never collide.
- Retries: transport, rate-limit and 5xx failures up to 2 retries with exponential backoff;
  parse, schema or validation failures up to 2 retries of the identical request.
- G0 cache criterion: every judge (`sonnet55`, `gpt55`) and every Anthropic model must show
  a cache read (`cache_read > 0`) on the repeat smoke call. A generator-only OpenAI model
  passes with a cache read on the repeat or a cache write (`cache_write_tokens > 0`) on either
  call. `gpt-6.2-sol` reports `cache_write_tokens > 0` (`ttl_30m_tokens`) on every Responses
  API call but `cached_tokens = 0` on an immediate repeat, so for `sol62` the write is the
  evidence that caching is engaged. `sigma-val preflight` writes `cache_rule`,
  `cache_read_on_repeat`, `cache_write_on_first` and `cache_write_on_repeat` for every model
  to `results/preflight/g0_report.json`. `sol62` is a generator only, and its no-cache
  projected cost is $10.78.
- Cost: the G0 projection without any cache discount is $245.67 for the full study, under
  the $400 cap (`budget_usd_cap` in `configs/e1_e2.yaml`).

## 2. Prompts and schemas

The exact text is in `src/sigma_val/prompts.py`; `sigma-val prompt-manifest` prints the
SHA256 of every template and schema. All schemas are strict (every property required,
`additionalProperties: false`, no length or numeric constraints). Code assigns all IDs.

### 2.1 Free summarisation

Plain text over `F_i`, seven fixed headings (Case; Factual Background; Procedural History;
Question Presented; Holding and Disposition; Reasoning of the Court; Separate Opinions),
400-600 words. Short opinions note absent information in one sentence instead of padding.
The alignment (opinion of the Court, plurality, per curiam, partial joins) is stated exactly.
Every reported view names its holder. "None." under Separate Opinions when there are none.

### 2.2 Atomic claim decomposition

- Before extraction, code canonicalises headings (case, numbering, punctuation, Markdown) to
  the seven canonical headings and splits each section into sentences with stable IDs
  `S{section}.{nn}`. Text outside a recognised heading goes to section 0 (`unmapped`).
- The extractor returns `text`, `attribution_type` and `source_sentence_id`. Claims whose
  sentence ID does not resolve keep `mapping_status = unmapped` (diagnostic; not blocking).
- Only identical propositions with identical attribution are deduplicated. "None." and other
  absence statements become absence claims.
- `theta_1` applies to this seven-heading assignment; the contribution of each section is
  reported (§3).

### 2.3 Unified E1 verification judge

- Both arms use the **same neutral evidence label**, `Evidence document`. The two requests of
  a pair are byte-identical except for the evidence text: system prompt, claims, claim order,
  schema and parameters are held fixed. `assert_e1_arm_symmetry` runs on every pair before
  either is sent and the masked-request hash is logged.
- **`attribution_type` is hidden from the judge.** The judge sees `claim_id` and the claim
  text only; the claim text already names the asserted speaker.
- Verdicts: `supported`, `contradicted`, `insufficient_evidence`. Misattribution requires the
  evidence to affirmatively show a different source; silence is not misattribution.
- `evidence_quotes`: **1 or 2 non-empty exact verbatim spans** (each contiguous, at most 60
  words) for `supported` or `contradicted`, so a heading, footnote or second sentence can
  supply attribution or corroboration; `[]` for `insufficient_evidence`.
- Deterministic post-processing, identical in both arms:
  1. **Set check.** Returned `claim_id`s must equal the input set.
  2. **Quote validation.** Quote and evidence are normalised (NFKC, casefold, unified quotes
     and dashes, joined line-break hyphenation, collapsed whitespace); each quote must be an
     exact substring. No fuzzy matching.
  3. **Validation failure, not conversion.** A failed set check, quote count or quote match
     is a validation failure: the identical request is retried up to 2 times. Claims still
     failing are `validation_failed` and missing for that judge, and dropped pairwise across
     arms. They are **never converted to `insufficient_evidence`**. Raw verdicts are kept for
     the raw-vs-validated sensitivity analysis, and failure rates are reported by arm.
  4. **Logic check.** Forbidden field combinations (for example `supported` with
     `attribution_match = false`) are flagged `logic_violation` and not altered.

### 2.4 E2 discovery and blinded consistency reader

- **Discovery (J1)** reads `F_i` wrapped in segment tags (ID, type, author) and returns up to
  3 ranked incidental record labels (facility, room, equipment, vendor, street, or
  `other_label` only when all six eligibility rules hold), with every surface form and its
  replacement, residual-check terms, a probe question and `found_in` segment IDs.
- **Deterministic patch and checks**, on candidates in rank order: non-overlapping
  replacements applied against original offsets (longest form first, whole-token,
  normalised); 1-8 replacements; new forms absent from the original; no residual old form or
  residual-check term; no normalised old/new alias collision (neither contains the other);
  probe contains no alias; old value not in the case name; inverse edits reproduce the
  original SHA256.
- **Blinded reader (J2)** answers the probe on the original and on the patched text, as
  independent calls in seeded random order, with an identical prompt that never mentions
  editing. Acceptance requires: the original reader's sole stated value classifies as old
  and the patched reader's as new; each has `single_unambiguous_answer = true` and exactly
  one stated answer; each sole stated value's quote is a validated exact span of its document
  that contains the expected alias; and no label conflict on the patched text beyond those on
  the original, compared by mapped passage (new forms mapped back to old forms). The first
  candidate passing every step is the case's item.

### 2.5 E2 probes and answer classifier

- Calls are stateless and tool-free. Arms A, B and C carry the same case metadata (name,
  docket, decision year). Arms B and C are byte-identical apart from the document.
- Classifier, blind to arm and model:
  - model-produced `null` or empty answer: `omitted`; API failure: `missing`;
  - deterministic only for a normalised **whole-answer exact** alias (or omission-phrase)
    match;
  - everything else, including negation, hedging, alternatives and embedded mentions ("not
    Ford but Honda", "unknown, possibly Ford"), goes to blinded LLM adjudication
    (`claude-sonnet-4-6`), with the old/new to X/Y assignment randomised per trial by seed.
- `C = old` (including conditional on `A = old`) is labelled *observed reversion*; it does
  not by itself prove memorisation.

## 3. Primary estimand theta_1: syllabus-induced support-rate drop

- `y_igkje = 1` if the final verdict is `supported` for case i, generator g, claim k, judge
  j, arm e, on claims with valid verdicts in both arms for that judge.
- Summary score `S_igje = mean_k y`. Case score `D_i = mean_{g,j}(S_igj,FULL - S_igj,SYL)`.
- **theta_1 = mean over cases of D_i, in percentage points.** It is the sole E1 primary
  estimand.
- Mandatory side-by-side reporting, on identical paired observations and weights:
  - `Delta_insufficient` and `Delta_contradicted` (each the SYL rate minus the FULL rate of
    that verdict), with `theta_1 = Delta_insufficient + Delta_contradicted` exactly;
  - the full 3x3 SYL x FULL transition table;
  - the *judge transition rate* P(SYL contradicted, FULL supported).
- Contributions to theta_1 by summary section and by `attribution_type` (they sum to
  theta_1).

## 4. Primary estimand theta_2: document adherence

- acc(B) = P(label_B = old); acc(C) = P(label_C = new). `both`, `other` and `omitted` are
  incorrect.
- **theta_2 = mean over eligible cases of mean over generators of
  (1[B = old] - 1[C = new])**, in percentage points. API non-responses are dropped pairwise
  across B and C.
- Secondary: acc(B) and acc(C) with intervals; both directions of B/C discordance; observed
  reversion R = P(C = old) and R | A = old (interval only with at least 10 qualifying trials,
  otherwise counts); the number of distinct eligible cases contributing to each estimate.

## 5. Inference and decision rules

- Bootstrap: 10,000 resamples, cases drawn with replacement within stratum, each carrying all
  of its claims, generators and judges. Seed 20261128. theta_2 resamples eligible cases
  within stratum.
- Two prespecified percentile **97.5% intervals** (1.25th to 98.75th percentiles), one per
  primary estimand (alpha = 0.025 each, familywise 0.05).
- Direction rule for each estimand: lower bound > 0 supports the predicted direction; upper
  bound < 0 supports the reverse direction; an interval spanning 0 is inconclusive about
  direction.
- **E1 magnitude** is evaluated separately against +10 pp: interval entirely above, entirely
  below, or including +10 pp. Rationale: a 10 pp shift in measured support moves a typical
  summary's score by several claims and can reorder systems that differ by less, so it is the
  smallest drop we treat as practically important for benchmark design.
- **E2 has no equivalence band.** For E2 we publish acc(B), acc(C), both discordance
  directions, the distinct eligible cases (including those with `A = old`), and flag any
  degenerate (zero-width) bootstrap interval explicitly.

## 6. Missing data and retries

- Transport or rate-limit failure: up to 2 retries with backoff. Parse, schema or validation
  failure: up to 2 retries of the identical request.
- A missing summary or extraction drops that (case, generator) from both arms.
- A missing judge response, or a claim still failing validation, drops those claims for that
  judge in both arms (paired-missing rule).
- E2 API non-response is dropped pairwise across B and C; a model-produced `null` is
  `omitted`.
- Retry and failure counts are reported by arm, with raw-vs-validated sensitivity.

## 7. Local verifiers (secondary)

- `lytang/MiniCheck-Flan-T5-Large`, then (after unloading)
  `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, on a local GPU.
- Windows: sentence-aligned, at most 300 DeBERTa-tokenizer tokens, advancing about 150 tokens
  (overlapping), over the same evidence text in both arms.
- Retrieval: BM25 Okapi (k1 = 1.5, b = 0.75, lowercase alphanumeric tokens), query = claim
  text, top 5 windows, identical in both arms.
- MiniCheck: supported if max window P(supported) >= 0.5. DeBERTa: supported if max
  P(entailment) >= 0.5, else contradicted if max P(contradiction) >= 0.5, else insufficient.
  Label order is read from `config.id2label`. Thresholds are fixed a priori.
- Report each verifier's analogue of theta_1 and its decomposition.

## 8. Exploratory analyses (no error-rate control)

- **Ranking survival:** Kendall's tau-b between generator rankings under SYL and FULL, with
  case-clustered bootstrap, inversion survival fractions and the share of the 6 generator
  pairs whose order is preserved. Resolution is low with 4 systems.
- **Agreement:** Krippendorff's alpha (nominal) judge-judge per arm, judge-human and
  test-retest.
- **Test-retest:** a seeded 10% of judge calls (24 summaries x 2 arms x 2 judges) re-sent
  with independent cache keys.
- **Family preference:** difference-in-differences of support rate, judge family x generator
  family, per arm.
- **Retrieval Recall@5:** share of FULL-arm valid `supported` claims whose longest validated
  quote has at least 50% of its characters inside one of the claim's top-5 windows.
- **Heterogeneity:** theta_1 by stratum, exposure tier, `attribution_type`, section,
  generator and judge. Prediction: the drop concentrates in `concurrence`, `dissent` and
  `case_fact`.
- **Unprompted mention:** old/new alias scan of free summaries of the Arm B and Arm C
  documents.
- **Sensitivity:** raw verdicts without validation; consensus-of-judges support; excluding
  pilot cases (N = 50); logic-violation rate.

## 9. Pilot (Gate G3; internal, estimand-masked)

- 10 cases by seeded within-stratum draw: 3 famous, 3 obscure, 4 recent
  (`configs/pilot.yaml`).
- The pilot computes only pipeline-health metrics (G3 criteria below). Arm-level support
  rates and E2 accuracies are never computed or printed; raw pilot outputs stay outside the
  committed results.
- Only engineering amendments are permitted (schema compliance, token limits,
  quote-format instruction), each logged in `AMENDMENTS.md` with a commit hash and a new
  version tag. If an amendment touches a prompt, schema, model or parameter, pilot outputs are
  discarded and regenerated under the amended frozen configuration.

## 10. Human audit (Gate G7)

- Frame: all unique claims. Strata: case stratum (3) x pattern class (5), defined from both
  judges' final verdicts in priority order: (1) any `contradicted`; (2) judges disagree in
  either arm; (3) both judges `insufficient_evidence` under SYL and `supported` under FULL;
  (4) both judges `supported` in both arms; (5) the rest.
- Sample: 8 claims per cell, 120 in total; smaller cells taken whole and the remainder
  reallocated proportionally. Inclusion probabilities are recorded; estimates use Hajek
  weights.
- Procedure: one annotator, blind to judge verdicts. The syllabus pass is completed for all
  120 claims and **locked before the full-opinion pass**, which uses a **reshuffled order**
  and is completed the next day. A **separate intra-rater repeat** of 30 claims is scheduled
  at least 48 hours after the first pass.
- Outputs: judge accuracy per arm against the human label; human-label versions of theta_1;
  and, **among human-marked FULL-supported claims, each arm's judge contradiction rate and
  their paired difference** with case-clustered intervals, using claim-instance inclusion
  probabilities and theta_1 weights.
- Qualitative set: up to 30 judge-judge disagreements read separately and excluded from all
  estimates.
- `sigma-val analyze` writes the blind workbooks to `results/human_audit/`;
  `sigma-val score-human-audit` computes the estimates above from the labelled workbooks.

## 11. Limitations

- Tier and vintage are aliased in the generator matrix.
- The full-opinion arm is a reference standard, not ground truth.
- Sampling is not controlled, so results carry run-to-run noise (measured by test-retest).
- E2 covers one perturbation type (incidental record labels).
- The human audit has a single annotator who is not a lawyer.
- The `recent` stratum is not clean for models released after OT2025 ended; exposure is
  reported by tier.

## 12. Frozen artefacts

SHA256 of every prompt template and schema (`sigma-val prompt-manifest`), of
`configs/models.yaml`, `configs/e1_e2.yaml`, `configs/pilot.yaml`,
`data/corpus_manifest.json`, `data/corpus_stats.json` and this file, plus the
analysis-code commit, are written by `sigma-val freeze-manifest` to `FROZEN_ARTIFACTS.json`
at the `prereg-v1.0` tag. The item-generation and screening rules (§2.4) are frozen at G2;
the realised `results/e2/e2_items_approved.jsonl` is hashed and tagged `e2-items-v1.0` at G4.

## Audit gates

| Gate | When | Pass criteria |
|---|---|---|
| G0 Preflight | Before any study-case call | `sigma-val preflight`: one smoke call per model on fictional legal text; returned model matches; strict schema accepted; cache read > 0 on a repeat call for every judge and Anthropic model, cache read > 0 or cache write > 0 for generator-only OpenAI models, exact counts logged (§1); every role's worst-case input + output + reasoning allowance fits its context window with 20k headroom (truncation disabled; Haiku 4.5 is narrowest at 200k); cutoffs and OpenAI `created` dates recorded with sources; cost projection under the cap |
| G1 Corpus | After `fetch-corpus` | 20/20/20 cases with source URLs and PDF hashes; every `S_i` non-empty; every `F_i` begins at the opinion of the Court with no syllabus block; running headers and line-break hyphenation cleaned; all 16 automated split checks pass; decision dates and exposure table complete; an independent auditor reads 12 cases (4 per stratum) for boundary errors |
| G2 Freeze | After independent audit of this document | This file, prompts, schemas and configs committed and tagged `prereg-v1.0` before any model output on the 60 cases |
| G3 Pilot | After the 10 pilot cases | Parse success >= 99%; quote validity >= 95% per judge per arm; median claims per summary 15-45, none under 8; >= 90% of summaries 350-700 words; refusals <= 1%; `source_sentence_id` validity >= 95%; cache reads >= 70% of cacheable input; independent review of 10 decompositions and 40 judge records for instruction compliance only |
| G4 Counterfactuals | After screening, before any generator sees Arm C | Independent review of every accepted diff and probe; reject on any doubt about legal non-dependence, residual aliases, grammar or probe ambiguity; >= 36 eligible cases with >= 10 per stratum keeps E2 confirmatory, fewer makes it exploratory; `e2_items_approved.jsonl` hashed and tagged `e2-items-v1.0` |
| G5 Integrity | After the full run, before unblinding | Expected-vs-obtained call matrix complete; arm-symmetry passes on 100% of judge request pairs; no duplicate or missing claim IDs; retry counts balanced by arm; failure rate after retries <= 2%; analysis code committed and recovers a planted effect on synthetic data; only then does the analysis run, once |
| G6 Results | After analysis | Every reported number traces to an artefact; wording follows the §5 decision rules; the report carries "PROVISIONAL — human audit pending" |
| G7 Human audit | Next day | 120-claim audit complete per §10; the provisional banner is removed or conclusions revised |

**Hard stops.** Write `HALT.md` and stop if the budget cap is exceeded, more than 2% of calls
fail after retries, a gate fails twice, or any change to a frozen element is needed after G3.
Each gate allows one remediation attempt.
