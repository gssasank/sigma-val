<p align="center">
  <img src="docs/assets/banner.png" alt="Σ VAL" width="720">
</p>

# ∑val

A preregistered test of how the choice of reference changes faithfulness scores for LLM summaries of U.S. Supreme Court opinions, with a technical report at [docs/technical_report.md](docs/technical_report.md). Four generators summarise the syllabus-stripped full text of 60 public-domain opinions. Each of the 10,747 extracted atomic claims is then verified twice by two LLM judges: once against the Reporter's syllabus (SYL), as syllabus-referenced benchmarks do, and once against the full opinion (FULL). The primary estimand is the support-rate drop θ₁ = S<sub>FULL</sub> − S<sub>SYL</sub>. A second experiment (E2) checks whether generators follow the document when an incidental record label is replaced by a counterfactual.

> **PROVISIONAL — human audit pending.** Every estimate below is judge-measured. The 120-claim blind human audit (Gate G7) has been sampled but not labelled. Intervals are 97.5% percentile intervals from a case-clustered, within-stratum bootstrap (10,000 resamples).

- **The v0.1 metric was inverted.** Under the checkpoint's own `id2label`, all 319 "contradiction" flags (out of 1,272 scored reference sentences) were entailments. v0.1 also sent the syllabus to every summariser (19/19 cases), and one judge marked a correct detail as an error because it was absent from the Oyez reference.
- **The syllabus under-credits correct claims by 36 points.** θ₁ = +36.34 pp [+34.02, +38.56]. Support is 59.9% against the syllabus and 96.2% against the full opinion: 36.3 pp of claims that the full opinion supports lose that verdict under the syllabus. The interval lies entirely above the preregistered +10 pp magnitude bar. The full opinion is the reference standard here, not absolute ground truth.
- **The drop is missing evidence, not contradiction.** 98.8% of θ₁ (+35.89 of +36.34 pp) becomes `insufficient_evidence`. Excess explicit contradiction is +0.45 pp [+0.24, +0.67], and +0.44 pp of it sits under the `Case` heading (+0.01 pp under all other headings). It is a caption artefact: the summaries describe the syllabus-stripped text, and the syllabus header contradicts what they say about it (details below). The judge transition SYL `contradicted` → FULL `supported` is 0.48% (106 observations), which bounds the false-contradiction rate from above until the G7 human audit measures it.
- **The generator ranking inverts (exploratory).** `opus55` ranks last under SYL (54.4%) and first under FULL (98.1%), and `mini54` falls from first (65.1%) to third (94.9%). Three inversions are robust: `opus55` over `mini54` (100.0% of case resamples), `opus55` over `haiku45` (99.98%) and `sol62` over `mini54` (98.8%). `opus55` and `sol62` are tied under FULL (+0.20 pp [−0.61, +0.99]). The mechanism is claim density, not length or section mix. `opus55` and `mini54` make about the same number of syllabus-verifiable claims per summary (29.4 vs 28.2), but `opus55` adds about 10 more claims that only the opinion supports (23.7 vs 13.7), which lowers its SYL support ratio.
- **One generator call was corrupted, and excluding it changes no conclusion.** The `mini54` summary of *Citizens United* logged 8 input tokens and answers an unrelated neuroanatomy multiple-choice question ("fasciculus cuneatus"), so its 17 claims are unmapped and 0% supported in both arms. The primary estimate keeps it as run. Excluding it post hoc gives θ₁ = +36.50 [+34.24, +38.68]. All three robust inversions still hold.
- **Local GPU verifiers agree in direction but at about 60% of the size.** θ₁ is +22.08 pp [+20.18, +23.98] for MiniCheck-Flan-T5-Large and +22.02 pp [+19.99, +24.07] for DeBERTa-v3-large NLI. They do not reproduce the ranking inversion: `mini54` has the highest claim-pooled support in both arms under both verifiers. E2 is exploratory: only 7 of 44 screened counterfactuals passed Gate G4, against a floor of 36. All 56 document-conditioned probes followed the document.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/headline_inversion-dark.png">
  <img alt="Left: claim support rate of four generators under syllabus and full-opinion references, showing the ranking inversion. Right: theta-1 split into insufficient-evidence and contradicted parts for pooled LLM judges, each judge, and two local GPU verifiers, with 97.5% intervals." src="docs/figures/headline_inversion.png">
</picture>

The initial version (`v0.1-hackathon`), built at the Duke SCAI 2026 hackathon, was joint work with Adelene Chong, Siddharth Bellad, Tom Sun and Ben Wang. I audited it and then rebuilt the corpus, preregistered design, claim-level verification pipeline, local verifiers, counterfactual experiment and analysis for this repository.

## Results

E1 covers 60 cases × 4 generators × 2 judges × 2 arms, with 21,432 paired claim-judge observations after dropping 62 paired-missing ones (0.29%). The aggregates come from `results/analysis/summary.json` and `tables.md`. The post-hoc sensitivity checks added at Gate G6 come from `results/analysis/g6_sensitivity.json`, written by `scripts/g6_sensitivity.py`. Per-claim rows are in `results/e1/full/`, plotted numbers in `docs/figures/figure_data.json`, and examples in `results/analysis/worked_examples.json`. The two largest row files, `results/e1/full/judgments.jsonl` and `results/local_verifiers/full/claim_scores.jsonl`, are committed gzipped (`.jsonl.gz`). Every script reads the plain `.jsonl` when it exists and falls back to the archive otherwise.

**v0.1 audit** (`results/v01_audit/v01_diagnostics.json`, 19 cases × 3 summarisers × 3 judges).

| Defect | Evidence |
| --- | --- |
| NLI label order inverted | v0.1 hard-coded `[contradiction, neutral, entailment]`; the checkpoint's `id2label` is `{0: entailment, 1: neutral, 2: contradiction}`. 319/319 flags are true entailments, and a true contradiction could never be flagged. |
| Syllabus leakage | 19/19 extracted inputs contain the official syllabus (3.3% to 19.1% of the text). |
| Reference anchoring | *Ontario v. Quon*: Arch Wireless appears 0 times in the Oyez reference, 4 in the syllabus and 23 in the opinion. The Opus 4.5 judge listed the summary's correct Arch Wireless contract detail as a factual error. |
| Reported table | The README ranking reproduces only the `gemini-3-flash-preview` judge's rows, not the stated two-judge average. Under Opus 4.5, grok-4.1-fast scores 0.796, not 0.836. |
| Silent parse fallback | 13/57 `minimax-m2.1` replies did not parse and were scored 3/3 (0.6) without a flag. |

**E1 primary** (preregistered; the decomposition is exact on identical observations and weights).

| Quantity | Estimate (pp) [97.5% CI] |
| --- | --- |
| θ₁ = S<sub>FULL</sub> − S<sub>SYL</sub> | **+36.34** [+34.02, +38.56] |
| Δ insufficient evidence | +35.89 [+33.59, +38.12] |
| Δ contradicted | +0.45 [+0.24, +0.67] |

Weighted SYL → FULL transitions (θ₁ weights; claim counts in parentheses):

| SYL \ FULL | supported | insufficient | contradicted |
| --- | --- | --- | --- |
| supported | 58.77% (12,567) | 1.07% (218) | 0.06% (12) |
| insufficient | **36.99%** (8,049) | 1.80% (303) | 0.28% (60) |
| contradicted | 0.48% (106) | 0.31% (69) | 0.22% (48) |

The judge transition rate P(SYL contradicted, FULL supported) is 0.48% (106 observations). Until G7, this is the upper bound on how often a judge falsely flags a claim as contradicted by the syllabus.

**Where the excess contradiction comes from.** Of Δ<sub>contradicted</sub> = +0.45 pp, the `Case` heading contributes +0.44 pp [+0.31, +0.59] and all other headings +0.01 pp [−0.16, +0.18]. Generators receive F<sub>i</sub>, from which the syllabus and its caption header are stripped. In 50 of 60 cases, `opus55`'s Case heading accurately says what that text does not give, such as the joining Justices, the citation, the docket number or the decision date. The syllabus header states those details, so the judges mark the claims contradicted under SYL and supported under FULL. In the other direction, `haiku45` sometimes fills the caption from memory and gets it wrong. For *California v. Texas* it writes "The case is Texas v. United States". SYL catches such errors because the syllabus carries the caption, and FULL cannot. Outside the caption, the syllabus and the opinion almost never disagree in the judges' eyes.

**Generator ranking** (exploratory; tier and vintage are aliased). Claim density is from `results/e1/full/claims.jsonl`.

| Generator | SYL support (rank) | FULL support (rank) | θ₁ (pp) [97.5% CI] | Claims / summary | Words / summary |
| --- | --- | --- | --- | --- | --- |
| `opus55` | 54.4% (#4) | 98.1% (#1) | +43.61 [+41.02, +46.17] | 53.8 | 650 |
| `sol62` | 61.4% (#2) | 97.9% (#2) | +36.41 [+33.44, +39.21] | 40.5 | 546 |
| `mini54` | 65.1% (#1) | 94.9% (#3) | +29.80 [+26.82, +32.68] | 43.1 | 607 |
| `haiku45` | 58.7% (#3) | 94.2% (#4) | +35.50 [+32.78, +38.20] | 41.7 | 644 |

Kendall τ<sub>b</sub> between the two rankings is −0.33 (p = 0.75; 95% CI [−0.67, 0.00]). Two of 6 pairs keep their order. Three inversions are robust: `opus55` over `mini54` (100.0% of case resamples), `opus55` over `haiku45` (99.98%) and `sol62` over `mini54` (98.8%). The fourth, `opus55` over `sol62`, survives only 71.9% of resamples, because the two are tied under FULL (gap +0.20 pp [−0.61, +0.99]).

**Why the ranking inverts.** Claims per summary on paired observations, averaged over judges, split by verdict pattern (`results/analysis/g6_sensitivity.json`):

| Generator | Words | Claims / 100 words | SYL-supported | FULL-only supported | Unsupported under FULL |
| --- | --- | --- | --- | --- | --- |
| `opus55` | 650 | 8.3 | 29.4 | 23.7 | 1.0 |
| `sol62` | 546 | 7.4 | 25.0 | 15.1 | 0.8 |
| `mini54` | 607 | 7.1 | 28.2 | 13.7 | 1.7 |
| `haiku45` | 644 | 6.5 | 24.3 | 15.6 | 2.3 |

`opus55` and `mini54` make about the same number of claims that the syllabus can verify (29.4 vs 28.2). `opus55` adds about 10 more claims per summary that only the opinion supports (23.7 vs 13.7). Support is a ratio, so extra true, opinion-grounded detail lowers `opus55`'s SYL score. The cause is not length: `haiku45` writes as many words as `opus55` and has the fewest claims per 100 words. It is not section mix either. Most of the +13.8 pp θ₁ gap between `opus55` and `mini54` does fall in Reasoning of the Court (+5.15 pp) and Separate Opinions (+4.76 pp), but that is where the extra claims go. The local verifiers do not reproduce the inversion. Under both MiniCheck and DeBERTa, `mini54` has the highest claim-pooled support in both arms.

**Corrupted `mini54` unit.** The `mini54` summary of *Citizens United* (`scotus-2009-08-205`) logged `input_tokens: 8` and `status: ok`. Its text answers an unrelated neuroanatomy multiple-choice question ("Clinical localization to the fasciculus cuneatus"). Its 17 claims are unmapped to any heading and 0% supported in both arms (34 paired observations). The preregistered primary estimate keeps the unit as run (+36.34 pp). A post-hoc sensitivity analysis that excludes it gives:

| Quantity | As run | Excluding the corrupted unit |
| --- | --- | --- |
| θ₁ (pp) | +36.34 [+34.02, +38.56] | +36.50 [+34.24, +38.68] |
| `mini54` support, SYL → FULL | 65.1% → 94.9% | 66.2% → 96.5% |
| `mini54` θ₁ (pp) | +29.80 [+26.82, +32.68] | +30.30 [+27.64, +33.01] |
| FULL gap `opus55` − `mini54` (pp) | +3.18 [+1.00, +7.63] | +1.61 [+0.87, +2.35] |
| FULL gap `sol62` − `mini54` (pp) | +2.98 [+0.72, +7.48] | +1.37 [+0.55, +2.23] |

All three robust inversions still hold, each in 100% of case resamples.

**Where θ₁ comes from** (contributions sum to θ₁; `unmapped`, 34 observations, contributes +0.00).

| Summary section | pp [97.5% CI] | Attribution type | pp [97.5% CI] |
| --- | --- | --- | --- |
| Factual Background | +10.32 [+9.07, +11.59] | case_fact | +9.93 [+8.74, +11.13] |
| Separate Opinions | +10.10 [+8.26, +11.86] | majority_reasoning | +7.18 [+6.12, +8.30] |
| Reasoning of the Court | +7.06 [+6.00, +8.19] | procedural_history | +6.93 [+5.90, +8.03] |
| Procedural History | +6.45 [+5.47, +7.51] | concurrence | +6.15 [+4.50, +7.90] |
| Question Presented | +1.17 [+0.91, +1.44] | dissent | +4.35 [+3.01, +5.69] |
| Holding and Disposition | +0.93 [+0.64, +1.23] | majority_holding | +0.95 [+0.67, +1.26] |
| Case | +0.32 [+0.10, +0.56] | other | +0.85 [+0.57, +1.14] |

The preregistered prediction that the drop concentrates in `concurrence`, `dissent` and `case_fact` holds in part. Together they give +20.43 pp, but `majority_reasoning` and `procedural_history` add another +14.11 pp. Holdings, which the syllabus is written to state, contribute under 1 pp.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/section_attribution_anatomy-dark.png">
  <img alt="Contribution to theta-1 with 97.5% intervals by summary section and by claim attribution type" src="docs/figures/section_attribution_anatomy.png">
</picture>

**Strata and exposure** (exploratory). θ₁ is +39.12 [+35.40, +42.68] for `famous_pre`, +38.79 [+34.99, +42.64] for `obscure_pre` and +31.12 [+26.70, +35.51] for `recent`. By exposure tier it is +37.58 [+35.23, +39.83] for `possibly_seen` and +27.40 [+22.55, +32.37] for `provably_unseen`. This contrast is not evidence of memorisation. The `provably_unseen` tier is exactly `recent` × {`haiku45`, `mini54`}, so it combines the lower θ₁ of the `recent` stratum with the lower θ₁ of those two generators. Their stratum × generator interaction is −0.14 pp ([figure](docs/figures/transition_and_strata.png)).

**Local GPU verifiers and retrieval** (secondary). BM25 retrieves the top 5 windows of about 300 tokens over the same evidence in both arms, and the thresholds were fixed in advance.

| Verifier | θ₁ (pp) | Δ insufficient | Δ contradicted |
| --- | --- | --- | --- |
| LLM judges, pooled | +36.34 [+34.02, +38.56] | +35.89 [+33.59, +38.12] | +0.45 [+0.24, +0.67] |
| `gpt55` judge | +36.90 [+34.56, +39.15] | +36.35 [+34.05, +38.60] | +0.54 [+0.30, +0.79] |
| `sonnet55` judge | +35.79 [+33.44, +38.04] | +35.43 [+33.09, +37.67] | +0.36 [+0.12, +0.60] |
| MiniCheck-Flan-T5-Large | +22.08 [+20.18, +23.98] | +22.08 [+20.18, +23.98] | 0 (binary verifier) |
| DeBERTa-v3-large NLI | +22.02 [+19.99, +24.07] | +19.41 [+17.67, +21.21] | +2.61 [+1.50, +3.73] |

Retrieval Recall@5 is 87.35%: among 20,766 FULL-supported claims, that share have their longest validated quote at least 50% inside one of the top-5 windows. For the other 12.7%, the evidence the judges quoted lies mostly outside the windows the local verifiers see, so local-verifier magnitudes are not directly comparable to the judges'. DeBERTa's +2.61 pp Δ<sub>contradicted</sub> reflects its high baseline rate of contradiction calls (4.6% of claims even under FULL, against about 0.6% for the LLM judges), not evidence that the syllabus contradicts faithful claims. Per-judge decompositions are recomputed from `results/e1/full/` by `scripts/make_figures.py`, which also checks that each per-judge θ₁ matches `summary.json`.

**Reliability and sensitivity.**

| Check | Result |
| --- | --- |
| Judge–judge Krippendorff α (nominal), SYL / FULL | 0.890 / 0.695 |
| Judge–judge raw agreement, SYL / FULL | 94.6% / 98.0% |
| Test–retest α, 96 re-sent judge calls (4,250 units) | 0.950 (raw agreement 98.3%) |
| θ₁ on raw verdicts (no quote validation) | +36.34 [+34.02, +38.55] |
| θ₁ on consensus of both judges | +38.12 [+35.81, +40.36] |
| θ₁ excluding the 10 pilot cases (N = 50) | +36.98 [+34.51, +39.42] |
| θ₁ on the 408/480 call pairs never retried in either arm (post hoc) | +36.08 [+33.61, +38.44] |
| θ₁ excluding the corrupted `mini54` unit (post hoc) | +36.50 [+34.24, +38.68] |
| Judge × generator family preference (difference-in-differences), SYL / FULL | +0.32 / +0.32 pp |
| Validation failures after retries, SYL / FULL (of 21,494 records each) | 2 (+43 missing) / 17 |
| Logic-violation rate, main calls / including test–retest calls | 0.596% (256/42,945) / 0.606% (286/47,205) |
| Retry asymmetry (G5 diagnostic warning) | 65 FULL vs 31 SYL retries; exact sign-flip p = 0.0042 |
| Synthetic planted-effect self-test (+12 pp planted) | +11.71 [+11.03, +12.35]; null interval [0, 0] |

α is lower under FULL than under SYL because of prevalence, not because the judges disagree more. Under FULL, 96.7% of verdicts are `supported`, so chance agreement is high and each disagreement costs α more. Raw agreement is in fact higher under FULL (98.0%) than under SYL (94.6%). `summary.json` reports the logic-violation rate including the test–retest calls (0.606%); the main-call rate is 0.596%.

The retry asymmetry comes from `gpt55` re-quoting more often against full opinions (median about 10.8k tokens, maximum 100.7k) than against syllabi (median about 2.0k): 49 vs 16 retries. G5 was preregistered to halt on retry imbalance. At G5, before unblinding, Amendment 3 reclassified it as a diagnostic warning, because the asymmetry follows from quoting long documents. Two checks show it does not move θ₁. The raw-verdict analysis gives the same θ₁. Restricting to the 408 of 480 call pairs that were never retried in either arm gives +36.08 [+33.61, +38.44].

**Gate G4 and E2** (`results/e2/`). Gate G4 is an independent semantic review of every automatically screened counterfactual. It rejects an item on any doubt about legal non-dependence, residual aliases or probe ambiguity.

| | famous_pre | obscure_pre | recent | total |
| --- | --- | --- | --- | --- |
| Study corpus | 20 | 20 | 20 | 60 |
| Passed automated screen | 17 | 12 | 15 | 44 |
| Approved at G4 | 3 | 2 | 2 | **7** (floor: 36, ≥ 10 per stratum) |

The 37 rejection reasons fall into five groups. This grouping is my coding of the free-text reasons, in `scripts/g4_taxonomy.py`:

| Group | Count |
| --- | --- |
| Alters a legally material fact (container count, substance, quoted record label) | 11 |
| Changes a party or litigant identity | 9 |
| Original recoverable from, or contradicted by, retained context (Hurricane Maria, Wiregrass) | 9 |
| Detail outside the factual record (a concurrence's hypothetical Ferrari) | 5 |
| Implausible or non-discriminating substitute (`patrol-car` → `squad-car`) | 3 |

E2 is therefore exploratory (`n = 7` cases, 4 generators, 1 trial per cell):

| Arm | original value | substituted value | other | omitted |
| --- | --- | --- | --- | --- |
| A: no document | 13 | 1 | 7 | 7 |
| B: original opinion | 28 | 0 | 0 | 0 |
| C: counterfactual opinion | 0 | 28 | 0 | 0 |

acc(B) = acc(C) = 100% and θ₂ = 0.00 pp; all three intervals are degenerate. The single Arm A "substituted" answer is not a leak: with no document, `haiku45` guessed "District 3" for *Muldrow v. City of St. Louis*, a low-entropy collision with the substitute "Third District". Observed reversion R = P(C = original) is 0/28, and 0/13 among trials where Arm A gave the original value. This is no observed reversion, not proof that reversion never happens. Unclustered one-sided 95% upper bounds are about 10% (0/28) and 21% (0/13). In unprompted free summaries, 11/28 Arm B summaries name the original value. In Arm C, 12 summaries mention the label at all, and all 12 name the substitute; the other 16 mention neither value. 34.5% of labels needed blinded LLM adjudication.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/e2_counterfactual_audit-dark.png">
  <img alt="Gate G4 screening funnel by stratum, rejection reasons, E2 probe answers by arm, and unprompted mention counts" src="docs/figures/e2_counterfactual_audit.png">
</picture>

## Worked examples

From `results/analysis/worked_examples.json`. Each quote is a validated exact span of its evidence document; nested quotation marks are shown as single quotes.

- **Insufficient → supported** (1,336 `opus55` claims under both judges). *Ontario v. Quon*: "Lieutenant Duke let Quon pay the overage fees instead of auditing his messages." Both judges answer `insufficient_evidence` against the syllabus. Against the opinion, both quote: "Duke suggested that Quon could reimburse the City for the overage fee rather than have Duke audit the messages." *Epic Systems*: Justice Ginsburg "likened the arbitration waivers to 'yellow dog' contracts." The syllabus does not mention this; the dissent says "take-it-or-leave-it labor contracts harking back to the type called 'yellow dog'".
- **Contradicted → supported** (20 `opus55` claims). *California v. Texas*: "The Court reversed the Fifth Circuit's judgment on standing." Both judges mark it `contradicted` against the syllabus line "945 F. 3d. 355, vacated and remanded." The opinion says: "we reverse the Fifth Circuit's judgment in respect to standing, vacate the judgment, and remand the cases with instructions to dismiss." *Knick*: the opinion's "small graveyard where the ancestors of Knick's neighbors are allegedly buried" becomes "a small family graveyard" in the syllabus, and `gpt55` flags the faithful claim as a contradiction.

## Experiments

| ID | Question | Status |
| --- | --- | --- |
| E1 | How far does a syllabus reference lower measured support for claims from full-opinion summaries? | Preregistered primary (θ₁) |
| E1-local | Do local GPU verifiers (MiniCheck, DeBERTa NLI) over BM25 windows reproduce θ₁? | Preregistered secondary |
| E2 | Do generators follow the document when an incidental record label is counterfactually replaced? | Exploratory after G4 (7 < 36 cases) |
| G7 | Do the judges' verdicts hold against a blind human audit of 120 claims? | Sampled, pending labels |

## Running it

The project uses [uv](https://docs.astral.sh/uv/). Choose the PyTorch build with an extra: `cu130` for CUDA 13 or `cpu` otherwise. API calls read keys from a local `.env` through the Anthropic and OpenAI SDKs. The saved results in `results/` reproduce every table and figure without any API call.

```sh
uv sync --extra cu130                                          # or --extra cpu
uv run --extra cu130 pytest                                    # offline, no API or GPU needed
uv run --extra cu130 python scripts/make_figures.py            # redraw docs/figures from results/
uv run --extra cu130 python scripts/export_worked_examples.py  # rebuild worked_examples.json
uv run --extra cu130 python scripts/g6_sensitivity.py          # post-hoc G6 sensitivity checks
uv run --extra cu130 sigma-val prompt-manifest                 # SHA256 of every frozen prompt and schema
uv run --extra cu130 sigma-val fetch-corpus                    # download, split and check the 60 PDFs
uv run --extra cu130 sigma-val preflight                       # Gate G0 smoke calls, cache and cost
uv run --extra cu130 sigma-val run-e1 --scope full             # summaries, claims, dual-arm judging
uv run --extra cu130 sigma-val run-local-verifiers --scope full
uv run --extra cu130 sigma-val run-e2-screen                   # discovery, patch checks, blinded reader
uv run --extra cu130 sigma-val run-e2-probes                   # arms A/B/C and mention scan
uv run --extra cu130 sigma-val analyze                         # G5 integrity, self-test, analysis
uv run --extra cu130 sigma-val audit-v01                       # v0.1 audit (needs the v0.1-hackathon tree)
```

**Gate G7.** `sigma-val analyze` writes blind workbooks to `results/human_audit/`. Label `pass1_syllabus.csv` against the syllabus evidence and lock it. On the next day, label the reshuffled `pass2_full_opinion.csv`. At least 48 hours after pass 1, label the 30-claim `pass3_intra_rater_repeat_*.csv` (see `INSTRUCTIONS.md`). Keep the key file closed until all passes are locked. Then run:

```sh
uv run --extra cu130 sigma-val score-human-audit --audit-dir results/human_audit
```

It reports judge accuracy per arm against the human labels, human-label θ₁, and the paired SYL-minus-FULL judge contradiction rate among human-supported claims, using Hajek weights. The provisional banner comes off, or the conclusions are revised, only after this step.

## Method notes

- **Corpus.** The corpus has 60 opinions in three strata of 20: `famous_pre` and `obscure_pre` from OT2005 to OT2023, and `recent` decisions issued 2026-04-17 to 2026-06-30. Each PDF is split into the syllabus S<sub>i</sub> and the full text of every opinion F<sub>i</sub> (majority, concurrences, dissents and footnotes, with the syllabus removed). All 60 cases pass 16 automated boundary checks.
- **Freezing and deviations.** Prompts, schemas, configs, corpus manifest and this design were frozen at tag `prereg-v1.0` before any study output. Amendments 1 to 3 (`prereg-v1.1` to `v1.3`) are engineering-only and change no prompt text, hypothesis, estimand or corpus ([AMENDMENTS.md](AMENDMENTS.md)). Amendment 1 fixed a judge-schema syntax rejection and a cache-key delimiter during the estimand-masked G3 pilot. Amendment 2, a second masked G3 pass logged as a protocol deviation, added concurrency limits, enforced the 60-word quote limit and made quotes on `insufficient_evidence` a non-fatal logic violation. Amendment 3, at G5 before unblinding, fixed analysis code written after G3: exact retry-balance tests, manifest-keyed completeness checks, human-audit sampling details, unified θ₁ weights and E2 intervals. It also reclassified the retry imbalance from a halt condition to a diagnostic warning. The *Citizens United* exclusion, the never-retried restriction and the Case-heading split were all computed after unblinding and are reported only as sensitivity analyses.
- **Judging.** The SYL and FULL requests of each pair are byte-identical except for the evidence text, which carries the same neutral label (`Evidence document`); the symmetry check passed on 480/480 pairs. Judges never see the attribution type. A `supported` or `contradicted` verdict needs 1 or 2 exact quotes of at most 60 words each, checked after NFKC and casefold normalisation. Failed validation is retried, then dropped pairwise across arms, and never converted to `insufficient_evidence`.
- **Estimand.** θ₁ averages, over cases, the mean over generators and judges of each summary's FULL-minus-SYL support rate. Claims are equally weighted within a summary and cases are weighted equally. θ₁ = Δ<sub>insufficient</sub> + Δ<sub>contradicted</sub> exactly.
- **Inference.** The bootstrap draws cases with replacement within stratum, and each case carries all of its claims, generators and judges (seed 20261128). Each primary estimand gets one 97.5% interval (familywise 0.05). Direction and the +10 pp magnitude bar follow the preregistered decision rules.
- **Local verifiers.** Windows are sentence-aligned, at most 300 DeBERTa tokens, with about 150-token overlap. MiniCheck counts as supported when max P ≥ 0.5. DeBERTa counts as supported when max P(entailment) ≥ 0.5, else contradicted when max P(contradiction) ≥ 0.5. Label order is read from `config.id2label`, which fixes the v0.1 defect.
- **E2.** J1 (`sonnet55`) proposes an incidental record label and a probe, and code applies a reversible patch with alias and residual checks. J2 (`gpt55`) answers the probe blind on both texts. Gate G4 then reviews every survivor. Generators answer stateless, tool-free probes with the same case metadata in all three arms.

## Limitations

- Every result is judge-measured and provisional until G7. One annotator, who is not a lawyer, labels 120 claims.
- The full opinion is a reference standard, not ground truth. θ₁ measures how much a syllabus reference under-credits claims, not how faithful the summaries are.
- Some FULL-supported claims are statements about the syllabus-stripped text itself, such as "the text does not list which Justices joined." Under SYL, the syllabus header contradicts them. These sit in the Case section, which carries +0.32 pp of θ₁ and +0.44 of the +0.45 pp Δ<sub>contradicted</sub>.
- One `mini54` summary (*Citizens United*) was generated without its document. It is kept in the primary estimate; excluding it moves θ₁ by +0.16 pp.
- Generator tier and vintage are aliased, sampling parameters are not controlled (test–retest α = 0.950), and the `recent` stratum is not unseen for `opus55`, `sonnet55` or `sol62`.
- Retries were asymmetric across arms (flagged at G5). Raw and validated verdicts give the same θ₁, and so do the never-retried pairs.
- E2 has 7 cases, one perturbation type and degenerate intervals. It cannot support claims about memorisation or adherence rates.

## Layout

```
src/sigma_val/
  corpus.py         download, PDF extraction, syllabus/opinion split, 16 boundary checks
  text_utils.py     legal sentence splitting, header and hyphenation repair
  prompts.py        frozen prompts, strict schemas, quote and logic validators
  llm_client.py     cache-first Anthropic Messages / OpenAI Responses clients
  pipeline.py       G0 preflight, E1 and E2 run stages, G3 pilot health
  retrieval.py      evidence windows and BM25
  verifiers/        MiniCheck and DeBERTa NLI (label order read from id2label)
  counterfactual.py reversible span edits for E2
  stats.py          clustered bootstrap, Krippendorff alpha, Kendall tau-b, exact tests
  analysis.py       G5 integrity, preregistered estimands, human-audit sampling and scoring
  audit_v01.py      v0.1 diagnostics
  cli.py            sigma-val command line
configs/            model matrix, study and pilot configs (frozen)
data/               corpus manifest and split statistics (PDFs and caches are gitignored)
results/            v0.1 audit, G0/G3/G4 reports, E1, local verifiers, E2, analysis, audit workbooks
scripts/            figures, worked-example export, G4 rejection grouping, G6 sensitivity checks
docs/               technical report, figures, banner
tests/              offline tests, including a synthetic planted-effect check
```

## License and data

Code in this repository is licensed under the [MIT License](LICENSE).

U.S. Supreme Court opinions and their syllabi are works of the United States Government and are not subject to copyright (17 U.S.C. § 105(a)). The 60 corpus PDFs come from supremecourt.gov (48), Justia (6), GovInfo (5) and the Library of Congress (1). Their URLs and SHA256s are listed in `data/corpus_manifest.json` and `data/corpus_stats.json`, and the PDFs themselves are not committed. The v0.1 audit quotes two short Oyez reference sentences as evidence; Oyez summaries are not redistributed here.

## References

- Maynez et al., *On Faithfulness and Factuality in Abstractive Summarization*, ACL 2020.
- Laban et al., *SummaC: Re-Visiting NLI-based Models for Inconsistency Detection in Summarization*, TACL 2022.
- Min et al., *FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation*, EMNLP 2023.
- Tang, Laban and Durrett, *MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents*, EMNLP 2024.
- Kim et al., *FABLES: Evaluating Faithfulness and Content Selection in Book-Length Summarization*, COLM 2024.
- Heddaya et al., *CaseSumm: A Large-Scale Dataset for Long-Context Summarization from U.S. Supreme Court Opinions*, NAACL 2025.
- Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*, NeurIPS 2023.
- Longpre et al., *Entity-Based Knowledge Conflicts in Question Answering*, EMNLP 2021.
- Xie et al., *Adaptive Chameleon or Stubborn Sloth: Revealing the Behavior of Large Language Models in Knowledge Conflicts*, ICLR 2024.
- He, Gao and Chen, *DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing*, ICLR 2023.
- Laurer et al., *Less Annotating, More Classifying: Addressing the Data Scarcity Issue of Supervised Machine Learning with Deep Transfer Learning and BERT-NLI*, Political Analysis 2024.
- Robertson and Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond*, Foundations and Trends in IR 2009.
- Krippendorff, *Content Analysis: An Introduction to Its Methodology*, 4th ed., 2018.
- Magesh et al., *Hallucination-Free? Assessing the Reliability of Leading AI Legal Research Tools*, Journal of Empirical Legal Studies 2025.
