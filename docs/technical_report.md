# The Syllabus Is Not the Opinion: Reference Choice, Claim-Density Bias and Counterfactual Brittleness in Faithfulness Evaluation of Supreme Court Summaries

Sasank Garimella

> **PROVISIONAL — human audit pending.** All estimates are judge-measured. The 120-claim blind human audit (Gate G7) has been sampled (`results/human_audit/`) but not yet labeled; conclusions will be revised or the banner removed once it is scored. Every number below traces to a file under `results/` or `docs/figures/figure_data.json`.

## Abstract

Faithfulness benchmarks for legal summarization often score generated summaries against a short reference, such as the Reporter's syllabus of a U.S. Supreme Court opinion. We test how much that choice changes measured support. Across 60 public-domain opinions, four Fall 2026 generators (`claude-opus-5-5`, `claude-haiku-5-5`, `gpt-6.2-sol`, `gpt-6-luna`) summarize the syllabus-stripped full opinion. Each of **11,312** atomic claims (extracted by `claude-haiku-5-5`) is then verified by two cross-family judges (`claude-sonnet-5-5`, `gpt-6.1-terra`) under two arms whose requests differ only in the evidence text: the syllabus (SYL) or the full opinion (FULL). The primary estimand, the support-rate drop θ₁ = S<sub>FULL</sub> − S<sub>SYL</sub>, is **+37.47 pp [97.5% CI +35.26, +39.66]**: support falls from 96.4% to 59.0% when the syllabus is the reference. The drop is almost entirely missing evidence rather than contradiction: Δ<sub>insufficient</sub> = +36.98 pp (98.7% of θ₁), while Δ<sub>contradicted</sub> = +0.49 pp [+0.29, +0.70], of which +0.41 pp is a stripped-caption artifact under the `Case` heading (+0.08 pp [−0.08, +0.24] across all other headings). Under FULL judging, all four generators cluster within 1.1 pp (95.9%–97.0%); under SYL judging, reference coverage creates an artificial 11.7 pp spread (65.2% down to 53.5%) and reverses the strong-vs-small ordering within both labs (`gpt-6.2-sol` overtakes `gpt-6-luna`, `claude-opus-5-5` overtakes `claude-haiku-5-5`). Local GPU verifiers (MiniCheck, DeBERTa-v3-large NLI) reproduce the direction of θ₁ at roughly 60% of the magnitude (+23.06 pp and +22.32 pp). A companion counterfactual experiment was downgraded to exploratory when an independent semantic gate approved only 7 of 44 automatically screened items; on those 7 items, all 56 document-conditioned probe answers followed the document. We also report an audit of the project's hackathon prototype, whose NLI metric was label-inverted.

## 1. Introduction and v0.1 failure-mode audit

Reference-based evaluation assumes that the reference covers what a faithful summary may say. For Supreme Court opinions, the official syllabus is an attractive reference: it is short, public-domain, and written by the Reporter of Decisions to state the holding. But a summary of the *full* opinion legitimately reports facts, procedural history, reasoning, and separate opinions that the syllabus omits or compresses. If an evaluator scores such claims against the syllabus, correct statements look unsupported. If generators differ in how much opinion-only detail they include, the evaluator ranks them by syllabus overlap rather than faithfulness.

This project began as a hackathon prototype (`v0.1-hackathon`, built with Adelene Chong, Siddharth Bellad, Tom Sun, and Ben Wang). Before redesigning it, we audited its saved outputs (`results/v01_audit/v01_diagnostics.json`; 19 cases × 3 summarizers × 3 judges) and found four defects:

1. **Inverted NLI labels.** v0.1 read the logits of `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` in the hardcoded order `[contradiction, neutral, entailment]`. The checkpoint's `id2label` is `{0: entailment, 1: neutral, 2: contradiction}`. All 319 sentences that v0.1 flagged as contradictions (of 1,272 scored) were entailments under the checkpoint's own labels, and a true contradiction could never be flagged. In *Ontario v. Quon*, the reference sentence *"On appeal, the U.S. Court of Appeals for the Ninth Circuit reversed in part."* was flagged with stored probability 0.991 — the entailment probability.
2. **Syllabus leakage.** All 19 summarizer inputs contained the official syllabus (3.3% to 19.1% of the extracted text), so summaries could paraphrase the syllabus instead of the opinion.
3. **Reference anchoring.** In *Quon*, Arch Wireless appears 0 times in the Oyez reference, 4 times in the syllabus, and 23 times in the opinion. One judge (Opus 4.5), given only the Oyez reference, listed a summary's correct statement about the Arch Wireless 25,000-character pager contract as a factual error.
4. **Reporting.** The published ranking reproduced only one judge's rows (`gemini-3-flash-preview`), not the stated two-judge average. Separately, 13 of 57 `minimax-m2.1` replies failed to parse and were silently scored 3/3.

Defect 3 is the subject of this report: how much does a short reference penalize accurate detail from the full opinion?

## 2. Corpus and experimental design

**Corpus.** We use 60 public-domain opinions in three strata of 20 (`data/corpus_manifest.json`): `famous_pre` (widely known decisions, OT2005–OT2023), `obscure_pre` (term-matched lower-salience decisions), and `recent` (OT2025 decisions issued 2026-04-17 to 2026-06-30). For each case, `sigma-val fetch-corpus` downloads the PDF and splits it into the syllabus S<sub>i</sub> and the syllabus-stripped full opinion F<sub>i</sub> (majority, concurrences, dissents, and footnotes). All 60 cases pass 16 automated boundary checks (`data/corpus_stats.json`). Median lengths are 7,156 characters for S<sub>i</sub> and 37,755 for F<sub>i</sub> (max 352,567). Opinions and syllabuses are U.S. Government works in the public domain (`17 U.S.C. § 105(a)`).

**Models** (`configs/models.yaml`). The Fall 2026 matrix pairs two strong and two small generators with two independent cross-family mid-tier judges (zero overlap between judges and generators):

- **Generators:** `opus55` (`claude-opus-5-5`), `haiku55` (`claude-haiku-5-5`), `sol62` (`gpt-6.2-sol`), `luna6` (`gpt-6-luna`).
- **Judges:** `sonnet55` (`claude-sonnet-5-5`, `effort: low`) and `terra61` (`gpt-6.1-terra`).
- **Claim extractor & E2 fallback classifier:** `haiku55` (`claude-haiku-5-5`).

All E1 API stages were executed asynchronously through Anthropic Message Batches and the OpenAI `/v1/responses` Batch API (`src/sigma_val/batch_runner.py`), writing into the same content-addressed disk cache as the synchronous runner. Sampling parameters (`temperature`, `top_p`, `top_k`) are never sent; run-to-run variance is measured directly via a seeded 10% test–retest draw.

**Pipeline.**
1. *Summarization:* Each generator writes a 400–600-word summary of F<sub>i</sub> under seven fixed headings (240 summaries).
2. *Claim extraction:* Headings are canonicalized and sentences numbered; `haiku55` extracts atomic claims with attribution types and source-sentence IDs, yielding **11,312** claims.
3. *Verification:* Each judge verifies every claim of a summary in one call per arm. The SYL and FULL requests are byte-identical except for the evidence text, both labeled `Evidence document` (100% arm-symmetry assertion passed on 480/480 pairs). Judges do not see attribution types. `supported` and `contradicted` require 1–2 exact quotes of at most 60 words checked as normalized substrings. Claims failing validation after up to two retries are dropped pairwise across arms and never converted to `insufficient_evidence`.

**Estimand and inference.** Let y = 1 if the final verdict is `supported` on claims valid in both arms for a judge. θ₁ averages, over cases, the mean over generator × judge units of each summary's FULL − SYL support difference. Claims are equally weighted within a summary and cases are weighted equally. θ₁ = Δ<sub>insufficient</sub> + Δ<sub>contradicted</sub> exactly. Confidence intervals are 97.5% percentile intervals from 10,000 case-clustered within-stratum bootstrap resamples (seed 20261128).

## 3. Experiment 1: syllabus-induced support-rate drop

**Primary result.** Across **22,254** paired claim–judge observations (370 paired-missing, or 1.64%, after pairwise dropping of invalid or incomplete claim records):

| Quantity | Estimate (pp) [97.5% CI] |
| --- | --- |
| θ₁ = S<sub>FULL</sub> − S<sub>SYL</sub> | **+37.47** [+35.26, +39.66] |
| Δ<sub>insufficient</sub> | +36.98 [+34.81, +39.15] |
| Δ<sub>contradicted</sub> | +0.49 [+0.29, +0.70] |

The interval lies entirely above the preregistered +10 pp magnitude bar. In the weighted 3×3 transition table (Figure 3A), 38.28% of claim mass (8,550 observations) moves from `insufficient_evidence` under SYL to `supported` under FULL, 57.61% (12,794) is supported in both arms, and every other cell is under 2%. The judge transition rate P(SYL contradicted, FULL supported) is 0.54% (124 observations), which bounds the false-contradiction rate from above pending the Gate G7 human audit. Overall, 98.7% of θ₁ is missing evidence rather than explicit contradiction. The full opinion is the reference standard here, not absolute ground truth.

**Caption artifact in Δ<sub>contradicted</sub>.** Splitting Δ<sub>contradicted</sub> = +0.49 pp by summary heading (`results/analysis/g6_sensitivity.json`), the `Case` heading contributes **+0.41 pp [+0.29, +0.53]** and all other headings combined contribute **+0.08 pp [−0.08, +0.24]**. Because generators receive F<sub>i</sub> with the syllabus and caption header stripped, summaries frequently note that the provided text omits docket numbers, joining Justices, or decision dates (50/60 cases for `opus55`, 32/60 for `haiku55`, 18/60 for `luna6`, 8/60 for `sol62`). The syllabus header supplies those fields, so judges mark such meta-statements contradicted under SYL and supported under FULL. Outside the `Case` heading, excess contradiction is indistinguishable from zero.

![Figure 1. Generator support under SYL and FULL (left, exploratory) and θ₁ decomposition across LLM judges and local GPU verifiers (right).](figures/headline_inversion.png)

**Section and attribution breakdown.** Contributions sum exactly to θ₁ = +37.47 pp:

| Summary section | pp [97.5% CI] | Attribution type | pp [97.5% CI] |
| --- | --- | --- | --- |
| Separate Opinions | +10.54 [+8.64, +12.34] | case_fact | +9.35 [+8.28, +10.46] |
| Factual Background | +9.75 [+8.68, +10.83] | majority_reasoning | +7.79 [+6.64, +9.02] |
| Reasoning of the Court | +7.85 [+6.66, +9.13] | procedural_history | +7.25 [+6.25, +8.34] |
| Procedural History | +6.58 [+5.67, +7.56] | concurrence | +6.51 [+4.87, +8.22] |
| Holding and Disposition | +1.29 [+0.88, +1.74] | dissent | +4.43 [+2.92, +5.92] |
| Question Presented | +0.82 [+0.61, +1.04] | majority_holding | +1.24 [+0.84, +1.69] |
| Case | +0.64 [+0.38, +0.90] | other | +0.89 [+0.58, +1.21] |

`case_fact`, `concurrence`, and `dissent` contribute +20.29 pp, with `majority_reasoning` and `procedural_history` adding another +15.04 pp. Majority holdings contribute +1.24 pp because syllabuses focus on holdings.

![Figure 2. Contribution to θ₁ by summary section and attribution type.](figures/section_attribution_anatomy.png)

**Worked examples** (`results/analysis/worked_examples.json`; all quotes re-verified as exact normalized substrings):
- *Ontario v. Quon* (`c14`, Factual Background): *"Lieutenant Duke let Quon pay the overage fees instead of auditing his messages."* Both judges mark `insufficient_evidence` on SYL and quote the opinion on FULL.
- *Epic Systems Corp. v. Lewis* (`c49`, Separate Opinions): *"Justice Ginsburg likened the waivers to 'yellow dog' contracts."* Missing from the syllabus; quoted directly from her dissent.
- *California v. Texas* (`c25`, Holding and Disposition): *"The Court reversed the Fifth Circuit's judgment on standing."* Marked `contradicted` by both judges against the syllabus line *"vacated and remanded,"* while the full opinion states *"we reverse the Fifth Circuit's judgment in respect to standing, vacate the judgment, and remand."*

**Generator comparison and claim-density mechanism (exploratory).**

| Generator | S<sub>SYL</sub> (rank) | S<sub>FULL</sub> (rank) | θ₁ (pp) [97.5% CI] | Paired claims / summary | Words | Claims / 100w | SYL-supported | FULL-only supported | FULL unsupported |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `sol62` | 60.9% (#2) | 97.0% (#1) | +36.04 [+33.48, +38.64] | 38.7 | 546 | 7.09 | 23.6 | 14.5 | 1.1 |
| `luna6` | 65.2% (#1) | 96.5% (#2) | +31.29 [+28.77, +33.82] | 46.8 | 644 | 7.27 | 30.6 | 15.4 | 1.6 |
| `opus55` | 53.5% (#4) | 96.4% (#3) | +42.81 [+40.20, +45.45] | 52.4 | 650 | 8.06 | 28.0 | 23.1 | 1.9 |
| `haiku55` | 56.3% (#3) | 95.9% (#4) | +39.64 [+37.07, +42.19] | 47.9 | 649 | 7.38 | 27.1 | 19.4 | 1.9 |

All four current-generation models achieve 95.9%–97.0% full-opinion support (a total span of 1.05 pp). Under syllabus judging, however, they spread across 11.7 pp (65.2% vs. 53.5%) and the strong-vs-small order reverses inside both labs: `sol62` overtakes `luna6` to #1 (inversion survives in 93.4% of 10,000 bootstrap resamples; FULL gap +0.46 pp [−0.21, +1.16]) and `opus55` overtakes `haiku55` (85.1% survival; FULL gap +0.43 pp [−0.54, +1.40]). Kendall τ<sub>b</sub> is +0.33 (95% CI [−0.33, +0.67]). The spread is driven by opinion-only claim density: `opus55` includes 23.1 verified opinion-only claims per summary versus 15.4 for `luna6` and 14.5 for `sol62`, diluting its syllabus support ratio.

**Strata (exploratory; Figure 3B).** θ₁ is +40.29 pp [+36.30, +44.03] for `famous_pre`, +39.06 pp [+35.30, +42.70] for `obscure_pre`, and +33.05 pp [+29.14, +36.94] for `recent`. Because all four Fall 2026 generators were released after June 30, 2026, all 60 cases sit in the `possibly_seen` exposure tier.

![Figure 3. Weighted SYL→FULL verdict transitions (left) and θ₁ by corpus stratum and generator (right).](figures/transition_and_strata.png)

## 4. Local GPU verifiers and retrieval decomposition

We ran two local verifiers on all 22,624 (claim, arm) rows over sentence-aligned windows (≤ 300 DeBERTa tokens, ~150-token stride, BM25 top-5, k1 = 1.5, b = 0.75, fixed 0.5 threshold, label order read from `config.id2label`):

| Verifier | θ₁ (pp) [97.5% CI] | Δ<sub>insufficient</sub> | Δ<sub>contradicted</sub> |
| --- | --- | --- | --- |
| `sonnet55` judge | +36.81 [+34.43, +39.12] | +36.29 [+33.93, +38.61] | +0.52 [+0.29, +0.76] |
| `terra61` judge | +38.13 [+35.97, +40.33] | +37.67 [+35.56, +39.83] | +0.46 [+0.20, +0.73] |
| MiniCheck-Flan-T5-Large | +23.06 [+21.25, +24.89] | +23.06 [+21.25, +24.89] | 0 (binary) |
| DeBERTa-v3-large NLI | +22.32 [+20.21, +24.38] | +19.40 [+17.66, +21.21] | +2.91 [+1.80, +4.00] |

Both local verifiers confirm a >22 pp drop in the same direction. In the FULL arm, BM25 Retrieval Recall@5 is **88.12%** against the 21,600 judge-supported claims (at least 50% token overlap with the longest validated judge quote); the remaining 11.9% unretrieved evidence compresses FULL support and hence local θ₁. DeBERTa's +2.91 pp Δ<sub>contradicted</sub> reflects its high baseline contradiction rate (4.15% even on FULL, 7.09% on SYL). Neither local verifier reproduces the within-lab ranking flips (`luna6` ranks #1 in both arms under both MiniCheck and DeBERTa).

## 5. Experiment 2: counterfactual audit and exploratory adherence

**Gate G4 screening.** Automated candidate discovery, reversible patching, and blinded dual-arm consistency verification passed **44 of 60** cases (17/12/15 by stratum). Independent semantic review (Gate G4) approved only **7 items** (3/2/2) against a confirmatory floor of 36 (≥ 10 per stratum), rejecting 37 across five categories (`scripts/g4_taxonomy.py`): legally material facts (11), party/litigant identities (9), contextually recoverable originals (9), details outside the factual record (5), and weak substitutes (3).

**Exploratory adherence** (7 cases × 4 generators × 3 arms; Figure 4):

| Arm | original | substituted | other | omitted |
| --- | --- | --- | --- | --- |
| A: no document | 15 | 0 | 6 | 7 |
| B: original opinion | 28 | 0 | 0 | 0 |
| C: counterfactual opinion | 0 | 28 | 0 | 0 |

acc(B) = acc(C) = 100% and θ₂ = 0.00 pp (degenerate intervals). Observed reversion is 0/28 overall and 0/15 among trials where Arm A recalled the original value (6 distinct cases). In unprompted free summaries, 12/28 Arm B summaries mention the original value (0 mention the substitute), and 9/28 Arm C summaries mention the substituted value (0 mention the original; 19 mention neither). 34.5% of probe labels used blinded LLM adjudication.

![Figure 4. Gate G4 funnel, rejection taxonomy, exploratory probe answers, and unprompted mentions.](figures/e2_counterfactual_audit.png)

## 6. Reliability, sensitivity and limitations

**Integrity & reliability.** All 12 Gate G5 integrity checks passed with zero diagnostic warnings (`summary.json`):
- **Completeness:** 240/240 summaries, 240/240 extractions, 960/960 main judge calls (480/480 symmetry), 96/96 retests, 22,624/22,624 local verifier rows, 84/84 E2 probes, 56/56 E2 mention scans, and **0** corrupted summaries.
- **Failures & retries:** 1 `incomplete` judge call out of 1,440 main calls (0.07% unusable call rate); 0.86% claim-record loss rate (153 SYL validation-failed, 185 FULL validation-failed, 49 FULL missing of 22,624 per arm). Retry balance showed no significant asymmetry at α = 0.01 (201 SYL vs. 247 FULL retries; discordant pairs 65 SYL-only vs. 91 FULL-only; McNemar p = 0.045, exact sign-flip p = 0.040). Logic-violation rate (quotes attached to `insufficient_evidence`) is 2.01%.
- **Judge agreement:** Raw inter-judge agreement is **96.7%** under FULL (Krippendorff α = 0.521, compressed by 96.5% `supported` prevalence) and **91.9%** under SYL (α = 0.835). Test–retest across 96 re-sent judge calls (4,314 units) gives α = **0.940** (97.9% raw agreement). Family-preference difference-in-differences is +0.48 pp (SYL) and +0.67 pp (FULL).

**Sensitivity.**
- Raw verdicts (without quote validation): **+37.45 pp** [+35.22, +39.65].
- Judge consensus: **+39.86 pp** [+37.61, +42.12].
- Excluding 10 pilot cases (N = 50): **+37.74 pp** [+35.35, +40.02].
- Never-retried call pairs (267/480): **+37.56 pp** [+34.98, +40.17].
- Synthetic planted-effect self-test (+12 pp planted): **+11.71 pp** [+11.03, +12.35]; null `[0, 0]`.

**Limitations.**
- All results remain judge-measured and provisional until the Gate G7 120-claim blind human audit is labeled and scored.
- The full opinion is a reference standard rather than absolute ground truth; θ₁ measures reference adequacy, not absolute summary truthfulness.
- Stripping the syllabus header introduces `Case`-section meta-statements that account for +0.41 of +0.49 pp of Δ<sub>contradicted</sub>.
- All four generators are Fall 2026 models released after the `recent` stratum cutoff, so exposure-tier contrasts cannot isolate memorization.
- E2 is exploratory (`n = 7` cases, single perturbation type, degenerate intervals).

## References

- Dahl, Magesh, Suzgun and Ho. Large Legal Fictions: Profiling Legal Hallucinations in Large Language Models. *Journal of Legal Analysis*, 2024.
- He, Gao and Chen. DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing. ICLR 2023.
- Heddaya et al. CaseSumm: A Large-Scale Dataset for Long-Context Summarization from U.S. Supreme Court Opinions. NAACL 2025.
- Kim et al. FABLES: Evaluating Faithfulness and Content Selection in Book-Length Summarization. COLM 2024.
- Krippendorff. *Content Analysis: An Introduction to Its Methodology*, 4th ed. 2018.
- Laban, Schnabel, Bennett and Hearst. SummaC: Re-Visiting NLI-based Models for Inconsistency Detection in Summarization. TACL 2022.
- Laurer, van Atteveldt, Casas and Welbers. Less Annotating, More Classifying: Addressing the Data Scarcity Issue of Supervised Machine Learning with Deep Transfer Learning and BERT-NLI. *Political Analysis*, 2024.
- Longpre et al. Entity-Based Knowledge Conflicts in Question Answering. EMNLP 2021.
- Magesh et al. Hallucination-Free? Assessing the Reliability of Leading AI Legal Research Tools. *Journal of Empirical Legal Studies*, 2025.
- Maynez, Narayan, Bohnet and McDonald. On Faithfulness and Factuality in Abstractive Summarization. ACL 2020.
- Min et al. FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation. EMNLP 2023.
- Robertson and Zaragoza. The Probabilistic Relevance Framework: BM25 and Beyond. *Foundations and Trends in Information Retrieval*, 2009.
- Tang, Laban and Durrett. MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents. EMNLP 2024.
- Xie, Zhang, Chen, Lou and Su. Adaptive Chameleon or Stubborn Sloth: Revealing the Behavior of Large Language Models in Knowledge Conflicts. ICLR 2024.
- Zheng et al. Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. NeurIPS 2023.
