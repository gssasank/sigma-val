# The Syllabus Is Not the Opinion: Reference Choice, Ranking Inversion and Counterfactual Brittleness in Faithfulness Evaluation of Supreme Court Summaries

Sasank Garimella

> **PROVISIONAL — human audit pending.** All estimates are judge-measured. The preregistered 120-claim blind human audit (Gate G7) has been sampled but not labelled; conclusions will be revised or the banner removed once it is scored. Every number below traces to a file under `results/` or `docs/figures/figure_data.json`.

## Abstract

Faithfulness benchmarks for legal summarisation often score generated summaries against a short reference, such as the Reporter's syllabus of a U.S. Supreme Court opinion. We test how much that choice changes the measured score. In a preregistered design over 60 public-domain opinions, four generators summarise the syllabus-stripped full opinion. Each of 10,747 atomic claims is then verified by two LLM judges under two arms whose requests differ only in the evidence text: the syllabus (SYL) or the full opinion (FULL). The primary estimand, the support-rate drop θ₁ = S<sub>FULL</sub> − S<sub>SYL</sub>, is **+36.34 pp [97.5% CI +34.02, +38.56]**: support falls from 96.2% to 59.9% when the syllabus is the reference. The drop is almost entirely missing evidence rather than contradiction. Δ<sub>insufficient</sub> = +35.89 pp, or 98.8% of θ₁, and Δ<sub>contradicted</sub> = +0.45 pp [+0.24, +0.67], of which +0.44 pp is a caption artefact under the `Case` heading. In exploratory analyses, the drop inverts the generator ranking. The generator that makes the most opinion-grounded claims per summary ranks last under SYL and first under FULL, and three of the four inversions are robust to case resampling. Local GPU verifiers (MiniCheck, DeBERTa NLI) reproduce the direction of θ₁ at about 60% of the magnitude, but not the ranking inversion. One generator call was made without its document; the primary estimate keeps it, and excluding it post hoc gives θ₁ = +36.50 pp. A companion counterfactual experiment was downgraded to exploratory when an independent semantic gate approved only 7 of 44 automatically screened items. On those 7 items, all 56 document-conditioned probe answers followed the document. We also report an audit of the project's hackathon prototype, whose NLI metric was label-inverted. The 120-claim human audit that will test the judges is pending.

## 1. Introduction and v0.1 failure-mode audit

Reference-based evaluation assumes that the reference covers what a faithful summary may say. For Supreme Court opinions, the official syllabus is an attractive reference: it is short, public-domain and written by the Reporter of Decisions to state the holding. But a summary of the *full* opinion legitimately reports facts, procedural history, reasoning and separate opinions that the syllabus omits or compresses. If an evaluator scores such claims against the syllabus, correct statements look unsupported. If generators differ in how much of that material they include, the evaluator ranks them by coverage rather than faithfulness.

This project began as a hackathon prototype (`v0.1-hackathon`). It combined an NLI contradiction score, an LLM judge and a coverage metric, all against Oyez reference summaries. Before redesigning it, we audited its saved outputs (`results/v01_audit/v01_diagnostics.json`; 19 cases × 3 summarisers × 3 judges) and found four defects.

1. **Inverted NLI labels.** v0.1 read the logits of `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` in the hard-coded order `[contradiction, neutral, entailment]`. The checkpoint's `id2label` is `{0: entailment, 1: neutral, 2: contradiction}`. All 319 sentences that v0.1 flagged as contradictions (of 1,272 scored) were entailments under the checkpoint's own labels, and a true contradiction could never be flagged. In *Ontario v. Quon*, the reference sentence "On appeal, the U.S. Court of Appeals for the Ninth Circuit reversed in part." was flagged with stored probability 0.991. That probability belongs to the entailment class.
2. **Syllabus leakage.** All 19 summariser inputs contained the official syllabus (3.3% to 19.1% of the extracted text), so summaries could paraphrase the syllabus instead of the opinion.
3. **Reference anchoring.** In *Quon*, Arch Wireless appears 0 times in the Oyez reference, 4 times in the syllabus and 23 times in the opinion. One judge (Opus 4.5), given only the Oyez reference, listed a summary's correct statement that "The City's contract with Arch Wireless Operating Company limited each pager to 25,000 characters per month" as a factual error.
4. **Reporting.** The published ranking reproduced only one judge's rows (`gemini-3-flash-preview`), not the stated two-judge average. Separately, 13 of 57 `minimax-m2.1` replies failed to parse and were silently scored 3/3.

Defect 3 is the subject of this paper in miniature: a short reference penalises correct detail. We turn it into a preregistered, measurable question.

**Contributions.** (i) A 60-case public-domain SCOTUS corpus with verified syllabus/opinion splits. (ii) A symmetric claim-level verification protocol in which the two arms differ only in evidence text. (iii) A preregistered estimate of the syllabus-induced support-rate drop with an exact decomposition, plus local-verifier replications and reliability analyses. (iv) A counterfactual adherence protocol whose independent semantic gate rejected 84% of automatically screened items, documenting how hard legally inert edits are to construct.

## 2. Public-domain SCOTUS corpus and preregistered design

**Corpus.** We use 60 opinions in three strata of 20 (`data/corpus_manifest.json`). `famous_pre` holds widely known decisions from OT2005 to OT2023. `obscure_pre` holds term-matched low-salience decisions. `recent` holds OT2025 decisions issued 2026-04-17 to 2026-06-30. For each case, `sigma-val fetch-corpus` downloads the PDF and splits it into the syllabus S<sub>i</sub> and the syllabus-stripped full text F<sub>i</sub>: the opinion of the Court and every separate opinion, with footnotes. It records SHA256s and 16 boundary checks, which all 60 cases pass (`data/corpus_stats.json`). Median lengths are 7,156 characters for S<sub>i</sub> and 37,755 for F<sub>i</sub> (maximum 352,567). Opinions and syllabi are U.S. Government works and are not under copyright (17 U.S.C. § 105(a)).

**Models** (`configs/models.yaml`). The four generators are `opus55` (`claude-opus-5-5`), `haiku45` (`claude-haiku-4-5-20251001`), `sol62` (`gpt-6.2-sol`) and `mini54` (`gpt-5.4-mini-2026-03-17`). The judges are J1 `sonnet55` (`claude-sonnet-5-5`) and J2 `gpt55` (`gpt-5.5-2026-04-23`). The claim extractor and E2 answer classifier is `sonnet46` (`claude-sonnet-4-6`). Judges are never generators, and each generator has one same-family and one cross-family judge. Flagship tier and current vintage are aliased, so generator contrasts are exploratory. Sampling parameters are not sent, because several models reject them; run-to-run noise is measured by test–retest instead.

**Exposure.** Exposure is assigned per (model, case) from release dates and documented training cutoffs. All 20 `recent` cases are `provably_unseen` for `haiku45` and `mini54`. Every case is `possibly_seen` for `opus55`, `sonnet55` and `sol62`.

**Pipeline.**

1. *Summarisation.* Each generator writes a 400–600-word summary of F<sub>i</sub> under seven fixed headings (240 summaries).
2. *Claim extraction.* Code canonicalises headings and assigns sentence IDs. The extractor returns atomic claims with an attribution type and a source-sentence ID, yielding 10,747 claims.
3. *Verification.* Each judge verifies every claim of a summary in one call per arm. The two calls of a pair are byte-identical except for the evidence text, which is labelled `Evidence document` in both; a symmetry assertion passed on all 480 pairs. The judge sees claim text, not attribution type. `supported` and `contradicted` require 1–2 exact evidence quotes of at most 60 words, checked as normalised substrings. Validation failures are retried twice, then dropped pairwise across arms, and never converted to `insufficient_evidence`.

**Estimand and inference.** Let y = 1 if the final verdict is `supported`, on claims valid in both arms for a judge. θ₁ is the mean over cases of the mean over generator × judge units of the summary-level FULL − SYL support difference. Claims are equally weighted within a summary and cases equally weighted. It decomposes exactly as θ₁ = Δ<sub>insufficient</sub> + Δ<sub>contradicted</sub>, where each Δ is the SYL rate minus the FULL rate of that verdict. Intervals come from 10,000 case-clustered bootstrap resamples drawn within stratum (seed 20261128), as 97.5% percentile intervals, one per primary estimand. The decision rules are fixed in advance: a lower bound above 0 supports the predicted direction, and magnitude is judged against +10 pp.

**Freezing and gates.** The design, prompts, schemas, configs and corpus manifest were frozen at `prereg-v1.0` before any study output. Three engineering amendments followed (Appendix B), and eight gates (G0–G7) control progress (Appendix A).

## 3. Experiment 1: syllabus-induced support-rate drop and ranking inversion

**Primary result.** On 21,432 paired claim-judge observations (62, or 0.29%, dropped as paired-missing):

| Quantity | Estimate (pp) [97.5% CI] |
| --- | --- |
| θ₁ | +36.34 [+34.02, +38.56] |
| Δ<sub>insufficient</sub> | +35.89 [+33.59, +38.12] |
| Δ<sub>contradicted</sub> | +0.45 [+0.24, +0.67] |

The interval excludes 0 and lies entirely above +10 pp, so by the preregistered rules it supports the predicted direction at a practically important magnitude. The transition table (Figure 2A) locates the effect: 36.99% of weighted claim mass moves from `insufficient_evidence` under SYL to `supported` under FULL, 58.77% is supported in both arms, and every other cell is under 2%. The judge transition rate P(SYL contradicted, FULL supported) is 0.48% (106 observations). Until G7, this is the upper bound on how often a judge falsely flags a claim as contradicted by the syllabus. The headline is therefore not that the syllabus catches errors that the full opinion forgives. It is that the syllabus is silent about a third of what faithful summaries say: 36.3 pp of claims that the full opinion supports lose that verdict under the syllabus, and 98.8% of the drop becomes `insufficient_evidence`. The full opinion is the reference standard here, not absolute ground truth.

**The excess contradiction is a caption artefact.** Explicit excess contradiction is small, but its interval excludes zero. Split by summary heading (`results/analysis/g6_sensitivity.json`), the `Case` heading contributes +0.44 pp [+0.31, +0.59] of Δ<sub>contradicted</sub> = +0.45 pp, and all other headings together contribute +0.01 pp [−0.16, +0.18]. Generators summarise F<sub>i</sub>, from which the syllabus and its caption header are stripped. In 50 of 60 cases, `opus55`'s Case heading accurately says what that text does not give: the joining Justices, the citation, the docket number or the decision date. The syllabus header states those details, so under SYL the judges mark such claims contradicted, and under FULL supported. In the other direction, `haiku45` sometimes fills in the caption from memory and gets it wrong. For *California v. Texas* it writes "The case is Texas v. United States, decided by the United States Supreme Court in 2021." SYL catches this because the syllabus carries the caption; FULL cannot. Outside the caption, the judges almost never find the syllabus contradicting a claim that the opinion supports. The G7 contradiction analysis will measure how many of the remaining flags are judge errors.

![Figure 1. Generator support under SYL and FULL (left, exploratory) and the θ₁ decomposition for pooled judges, each judge and two local verifiers (right).](figures/headline_inversion.png)

**Where the drop comes from.** Contributions to θ₁ sum exactly to θ₁.

| Summary section | pp | Attribution type | pp |
| --- | --- | --- | --- |
| Factual Background | +10.32 [+9.07, +11.59] | case_fact | +9.93 [+8.74, +11.13] |
| Separate Opinions | +10.10 [+8.26, +11.86] | majority_reasoning | +7.18 [+6.12, +8.30] |
| Reasoning of the Court | +7.06 [+6.00, +8.19] | procedural_history | +6.93 [+5.90, +8.03] |
| Procedural History | +6.45 [+5.47, +7.51] | concurrence | +6.15 [+4.50, +7.90] |
| Question Presented | +1.17 [+0.91, +1.44] | dissent | +4.35 [+3.01, +5.69] |
| Holding and Disposition | +0.93 [+0.64, +1.23] | majority_holding | +0.95 [+0.67, +1.26] |
| Case | +0.32 [+0.10, +0.56] | other | +0.85 [+0.57, +1.14] |

The preregistered prediction (concentration in `concurrence`, `dissent` and `case_fact`) holds partly. Those three types contribute +20.43 pp, but `majority_reasoning` and `procedural_history` contribute another +14.11 pp. Holdings, which the syllabus exists to state, contribute under 1 pp.

![Figure 2. Contribution to θ₁ by summary section and attribution type.](figures/section_attribution_anatomy.png)

**Worked examples** (`results/analysis/worked_examples.json`; every quote re-verified as an exact normalised substring of its evidence; nested quotation marks shown as single quotes). Under both judges, 1,336 `opus55` claims move from insufficient to supported. *Ontario v. Quon*: "Lieutenant Duke let Quon pay the overage fees instead of auditing his messages." Both judges find nothing in the syllabus and quote the opinion: "Duke suggested that Quon could reimburse the City for the overage fee rather than have Duke audit the messages." *Citizens United*: "Justice Scalia, concurring, argued that the First Amendment protects speech, not particular speakers." The syllabus does not describe the concurrence, which says "The Amendment is written in terms of 'speech,' not speakers."

Twenty `opus55` claims are supported by both judges under FULL and contradicted by at least one judge under SYL. Two show how syllabus compression creates false contradictions. In *California v. Texas*, the summary says "The Court reversed the Fifth Circuit's judgment on standing." Both judges call this contradicted by the syllabus line "945 F. 3d. 355, vacated and remanded." The opinion reads "we reverse the Fifth Circuit's judgment in respect to standing, vacate the judgment, and remand the cases with instructions to dismiss." In *Knick v. Township of Scott*, the opinion's "small graveyard where the ancestors of Knick's neighbors are allegedly buried" becomes "a small family graveyard" in the syllabus, and `gpt55` calls the faithful claim a contradiction.

**Ranking inversion** (exploratory).

| Generator | S<sub>SYL</sub> (rank) | S<sub>FULL</sub> (rank) | θ₁ (pp) | Claims / summary | Words |
| --- | --- | --- | --- | --- | --- |
| `opus55` | 54.4% (#4) | 98.1% (#1) | +43.61 [+41.02, +46.17] | 53.8 | 650 |
| `sol62` | 61.4% (#2) | 97.9% (#2) | +36.41 [+33.44, +39.21] | 40.5 | 546 |
| `mini54` | 65.1% (#1) | 94.9% (#3) | +29.80 [+26.82, +32.68] | 43.1 | 607 |
| `haiku45` | 58.7% (#3) | 94.2% (#4) | +35.50 [+32.78, +38.20] | 41.7 | 644 |

Kendall τ<sub>b</sub> between the rankings is −0.33 (p = 0.75; 95% CI [−0.67, 0.00]); 2 of 6 pairs keep their order. Of the four inversions, three are robust, surviving in 98.8–100% of case resamples: `opus55` over `mini54` (100.0%), `opus55` over `haiku45` (99.98%) and `sol62` over `mini54` (98.8%). `opus55` over `sol62` survives in only 71.9%, because the two are tied under FULL (gap +0.20 pp [−0.61, +0.99]).

**Mechanism: claim density.** The table splits each summary's paired claims, averaged over judges, by verdict pattern.

| Generator | Words | Claims / 100 words | SYL-supported | FULL-only supported | Unsupported under FULL |
| --- | --- | --- | --- | --- | --- |
| `opus55` | 650 | 8.3 | 29.4 | 23.7 | 1.0 |
| `sol62` | 546 | 7.4 | 25.0 | 15.1 | 0.8 |
| `mini54` | 607 | 7.1 | 28.2 | 13.7 | 1.7 |
| `haiku45` | 644 | 6.5 | 24.3 | 15.6 | 2.3 |

`opus55` and `mini54` make about the same number of claims that the syllabus can verify (29.4 vs 28.2 per summary). `opus55` adds about 10 more claims that only the opinion supports (23.7 vs 13.7). Because support is a ratio, adding true opinion-only detail lowers `opus55`'s SYL score by about 11 pp. Length does not explain this: `haiku45` writes as many words as `opus55` with the lowest claim density. Section mix does not explain it either. The +13.8 pp θ₁ gap between `opus55` and `mini54` falls mostly in Reasoning of the Court (+5.15 pp) and Separate Opinions (+4.76), with Factual Background (+1.65) and Case (+1.31) next, but those sections are simply where the extra claims go. The local verifiers do not reproduce the inversion: under both MiniCheck and DeBERTa, `mini54` has the highest claim-pooled support in both arms (§4). With four systems and aliased tier and vintage, this is an illustration of the mechanism, not a model comparison.

**Corrupted `mini54` unit.** The `mini54` summary of *Citizens United* (`scotus-2009-08-205`) logged `input_tokens: 8` with `status: ok`. Its text answers an unrelated neuroanatomy multiple-choice question ("Clinical localization to the fasciculus cuneatus"). Its 17 claims map to no heading and are 0% supported in both arms (34 paired observations). The preregistered primary estimate keeps the unit as run. A post-hoc sensitivity analysis that excludes it gives θ₁ = +36.50 [+34.24, +38.68]. Clean `mini54` support moves from 66.2% to 96.5% (θ₁ = +30.30 [+27.64, +33.01]). The FULL gap `opus55` − `mini54` shrinks from +3.18 to +1.61 pp [+0.87, +2.35], and `sol62` − `mini54` from +2.98 to +1.37 pp [+0.55, +2.23]. All three robust inversions still hold, each in 100% of resamples.

**Strata and exposure** (exploratory; Figure 3B). θ₁ is +39.12 [+35.40, +42.68] for `famous_pre`, +38.79 [+34.99, +42.64] for `obscure_pre` and +31.12 [+26.70, +35.51] for `recent`. By exposure tier it is +37.58 [+35.23, +39.83] for `possibly_seen` and +27.40 [+22.55, +32.37] for `provably_unseen`. The `provably_unseen` tier is exactly `recent` × {`haiku45`, `mini54`}, so the contrast adds the lower θ₁ of the `recent` stratum to the lower θ₁ of those two generators. Their stratum × generator interaction is −0.14 pp. The contrast is not evidence of memorisation, and we draw no conclusion about memorisation from it.

![Figure 3. Weighted SYL→FULL verdict transitions (left) and θ₁ by stratum and exposure tier (right).](figures/transition_and_strata.png)

## 4. Local GPU verifiers and retrieval decomposition

To check that θ₁ is not an artefact of LLM judging, we ran two local verifiers over the same claims and evidence in both arms. Evidence is split into sentence-aligned windows of at most 300 DeBERTa tokens with about 150-token overlap. BM25 (k1 = 1.5, b = 0.75) retrieves the top 5 windows per claim. MiniCheck-Flan-T5-Large counts a claim as supported when max P(supported) ≥ 0.5. DeBERTa-v3-large NLI counts it as supported when max P(entailment) ≥ 0.5, else contradicted when max P(contradiction) ≥ 0.5, with label order read from `config.id2label`. All thresholds were fixed in advance.

| Verifier | θ₁ (pp) | Δ<sub>insufficient</sub> | Δ<sub>contradicted</sub> |
| --- | --- | --- | --- |
| `gpt55` judge | +36.90 [+34.56, +39.15] | +36.35 [+34.05, +38.60] | +0.54 [+0.30, +0.79] |
| `sonnet55` judge | +35.79 [+33.44, +38.04] | +35.43 [+33.09, +37.67] | +0.36 [+0.12, +0.60] |
| MiniCheck-Flan-T5-Large | +22.08 [+20.18, +23.98] | +22.08 [+20.18, +23.98] | 0 (binary) |
| DeBERTa-v3-large NLI | +22.02 [+19.99, +24.07] | +19.41 [+17.67, +21.21] | +2.61 [+1.50, +3.73] |

Both local verifiers reproduce the direction and the dominance of missing evidence, at about 60% of the judges' magnitude. Part of the shortfall is retrieval: in the FULL arm, Recall@5 is 87.35%, meaning that share of the 20,766 judge-supported claims have their longest validated quote at least 50% inside one of the top-5 windows. For the other 12.7%, the quoted evidence lies mostly outside what the verifier sees. A claim whose evidence is not retrieved cannot be supported by a window-level verifier in either arm, which compresses the FULL rate and hence θ₁. Local-verifier magnitudes are therefore not directly comparable to the judges'. DeBERTa's larger Δ<sub>contradicted</sub> (+2.61 pp) reflects its high baseline rate of contradiction calls: 4.6% of claims even under FULL (7.2% under SYL), against about 0.6% under FULL for the LLM judges. It is not evidence that the syllabus contradicts faithful claims.

Neither local verifier reproduces the ranking inversion. Under both, `mini54` has the highest claim-pooled support in both arms (MiniCheck 65.9% SYL, 83.5% FULL; DeBERTa 69.1% SYL, 88.5% FULL), and the four generators lie within 2.1 pp of one another under FULL. The per-judge rows are recomputed from `results/e1/full/` by `scripts/make_figures.py`, which asserts agreement with the per-judge θ₁ in `summary.json`.

## 5. Experiment 2: counterfactual brittleness at Gate G4 and exploratory adherence

**Design.** E2 asks whether generators answer from the document or from memory when an incidental record label is replaced by a plausible alternative. Examples of such labels are a school name, a police district or a vessel. J1 (`sonnet55`) proposes up to three candidate labels per case, each with every surface form, a replacement and a probe question. Code applies a whole-token patch and checks the replacement count, absence of residual aliases, absence of alias collisions, that the probe contains no alias, and that the inverse edit reproduces the original SHA256. J2 (`gpt55`) then answers the probe blind on the original and patched texts and must return the old and new values respectively, each with a validated quote. Survivors go to Gate G4, an independent semantic review that rejects on any doubt about legal non-dependence, residual identifying context, grammar or probe ambiguity. At least 36 eligible cases, with at least 10 per stratum, keep E2 confirmatory.

**Gate G4.** Of 60 cases, 44 produced an item passing the automated screen (17/12/15 by stratum). G4 approved 7 (3/2/2) and rejected 37. We grouped the free-text rejection reasons post hoc (`scripts/g4_taxonomy.py`; single coder):

| Rejection group | n | Example |
| --- | --- | --- |
| Alters a legally material fact | 11 | `three drums` → `four casks` changes the seized quantity as well as the container |
| Changes a party or litigant identity | 9 | Sompo Japan was a litigant ordered to arbitrate |
| Original recoverable from, or contradicted by, retained context | 9 | Puerto Rico, landfall timing and $90 billion in damage still identify Hurricane Maria |
| Detail outside the factual record | 5 | The Ferrari belongs to a concurrence's hypothetical, not the stop |
| Implausible or non-discriminating substitute | 3 | `patrol-car` → `squad-car` names the same object |

Every rejected item had already passed lexical, reversibility and blinded-reader checks. Automated screens verify that an edit is *consistent*; they cannot verify that it is *legally inert*. In appellate opinions, the incidental details a model could plausibly memorise are often exactly the ones the reasoning cites.

**Exploratory adherence** (7 cases × 4 generators × 3 arms, 1 trial per cell; Figure 4).

| Arm | original | substituted | other | omitted |
| --- | --- | --- | --- | --- |
| A: no document | 13 | 1 | 7 | 7 |
| B: original opinion | 28 | 0 | 0 | 0 |
| C: counterfactual opinion | 0 | 28 | 0 | 0 |

acc(B) = acc(C) = 100%, so θ₂ = 0.00 pp. All three intervals are degenerate and flagged, and no direction is assessed. The single Arm A "substituted" answer is not a leak. With no document, `haiku45` answered "District 3" for *Muldrow v. City of St. Louis*, whose original is "Fifth District" and substitute "Third District"; this is a low-entropy collision. Observed reversion P(C = original) is 0/28, and 0/13 among trials where the generator produced the original value with no document. This is no observed reversion, not proof of zero reversion: unclustered one-sided 95% upper bounds are about 10% (0/28) and 21% (0/13). That case is the strongest test, because the model demonstrably "knew" the original. In *Espinoza v. Montana Department of Revenue*, all four generators name "Stillwater Christian School" with no document and "Riverbend Christian School" from the counterfactual text. In unprompted free summaries, 11/28 Arm B summaries name the original value. In Arm C, 12 of the 28 summaries mention the label at all, and all 12 name the substitute; the other 16 mention neither value. 34.5% of probe labels required blinded LLM adjudication (negation, hedging or embedded mentions). With 7 cases and one perturbation type, these results show no observed reversion; they do not estimate an adherence rate.

![Figure 4. Gate G4 funnel, rejection groups, E2 probe answers by arm and unprompted mentions.](figures/e2_counterfactual_audit.png)

## 6. Reliability, sensitivity and limitations

**Reliability.** Judge–judge Krippendorff α (nominal) is 0.890 under SYL and 0.695 under FULL. The lower FULL α is a prevalence effect, not more disagreement. Under FULL, 96.7% of verdicts are `supported`, so expected chance agreement is high and each disagreement costs α more. Raw judge agreement is in fact higher under FULL (98.0%) than under SYL (94.6%), and the per-judge θ₁ values agree within 1.2 pp (+36.90 vs +35.79). Test–retest α on a seeded 10% of judge calls re-sent with fresh cache keys (96 calls, 4,250 units) is 0.950, with raw agreement 98.3%. The judge × generator family-preference difference-in-differences is +0.32 pp in both arms.

**Sensitivity.** θ₁ is +36.34 [+34.02, +38.55] on raw verdicts without quote validation, +38.12 [+35.81, +40.36] on the consensus of both judges, and +36.98 [+34.51, +39.42] excluding the 10 pilot cases (N = 50). Two post-hoc checks, computed after unblinding, give +36.50 [+34.24, +38.68] excluding the corrupted `mini54` unit and +36.08 [+33.61, +38.44] on the 408 of 480 call pairs never retried in either arm. After retries, validation failed for 2 SYL records (with 43 missing) and 17 FULL records out of 21,494 each. The logic-violation rate is 0.596% on main calls (256/42,945 non-missing records). `summary.json` reports 0.606% (286/47,205) because it also counts the test–retest calls. On synthetic data the estimator recovers a planted +12 pp effect as +11.71 [+11.03, +12.35], with a null interval of [0, 0].

**Integrity.** Gate G5 passed every hard check. It raised one diagnostic warning: retries were asymmetric (65 FULL vs 31 SYL; discordant-pair McNemar p = 0.0115; exact sign-flip p = 0.0042), driven by `gpt55` re-quoting against long opinions (49 vs 16). The preregistered G5 rule treated retry imbalance as a halt condition. Amendment 3, made before unblinding, reclassified it as a diagnostic warning because the asymmetry follows from quoting long documents. Two analyses check that it does not drive θ₁. The raw-verdict sensitivity analysis gives the same θ₁. Restricting to the 408/480 call pairs never retried in either arm gives θ₁ = +36.08 [+33.61, +38.44].

**Limitations.**

- All results are judge-measured until G7. The audit uses one annotator, who is not a lawyer, on 120 claims stratified by case stratum × verdict pattern with Hajek weights. Its key outputs are judge accuracy per arm and the paired contradiction rate among human-supported claims.
- The full opinion is a reference standard, not ground truth. θ₁ measures reference adequacy, not summary faithfulness.
- A small class of FULL-supported claims are statements about the stripped text itself, such as "the text does not list which Justices joined." The syllabus header contradicts them under SYL. They sit in the Case section, which contributes +0.32 pp of θ₁ and +0.44 of the +0.45 pp Δ<sub>contradicted</sub>.
- One `mini54` summary (*Citizens United*) was generated without its document. It stays in the primary estimate; excluding it moves θ₁ by +0.16 pp.
- Generator tier and vintage are aliased, sampling is uncontrolled, and the `recent` stratum is not unseen for three of the seven models.
- E2 covers one perturbation type on 7 cases.

## 7. Related work

**Faithfulness evaluation.** Maynez et al. (2020) documented pervasive unfaithful content in abstractive summaries and the weak correlation of reference-overlap metrics with faithfulness. SummaC (Laban et al., 2022) showed that NLI models must be applied at sentence granularity to detect inconsistency, which motivates our windowed local verifiers. FActScore (Min et al., 2023) decomposes generations into atomic facts verified against a knowledge source; our extraction and per-claim verification follow that pattern with a fixed seven-heading attribution scheme. MiniCheck (Tang et al., 2024) provides an efficient grounding-document fact checker, used here as a secondary verifier.

**Long-document and legal summarisation.** FABLES (Kim et al., 2024) evaluated book-length summaries with claim-level human annotation and found that unfaithful claims often concern events and states that require reasoning over the whole document, the long-context analogue of our finding that reasoning and separate-opinion claims fall outside short references. CaseSumm (Heddaya et al., NAACL 2025) released a large corpus of Supreme Court opinions paired with official syllabi as reference summaries. Our results suggest that syllabus-referenced scoring of full-opinion summaries mostly measures coverage of syllabus content, and can reorder systems by how much non-syllabus material they include. Legal hallucination studies (Dahl et al., 2024; Magesh et al., 2025) motivate the need for source-grounded rather than reference-grounded checks.

**Knowledge conflicts.** Entity-substitution counterfactuals (Longpre et al., 2021) showed that QA models sometimes ignore context in favour of memorised answers. Later work found that large models are often highly receptive to coherent counterfactual evidence (Xie et al., 2024). Our E2 design applies entity substitution to a legal record with an explicit no-document arm. Its main finding is methodological: constructing substitutions that are legally inert, unrecoverable from context and unambiguous to probe is far harder than lexical checks suggest.

**LLM judges.** LLM-as-judge evaluation (Zheng et al., 2023) is known to show position and self-preference biases. We neutralise arm labels, hide attribution type, require validated verbatim quotes, pair each generator with a same-family and a cross-family judge, and report family-preference difference-in-differences and test–retest agreement.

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

## Appendix A. Audit gates

| Gate | Criterion (abridged from `PREREGISTRATION.md`) | Outcome and artifact |
| --- | --- | --- |
| G0 Preflight | Smoke call per model; returned model matches; strict schema accepted; cache evidence; context headroom ≥ 20k; cost under cap | Pass. No-cache projection $244.97 against a $400 cap (`results/preflight/g0_report.json`) |
| G1 Corpus | 20/20/20 cases with URLs and hashes; all 16 split checks pass | 60/60 cases pass all checks (`data/corpus_stats.json`) |
| G2 Freeze | Design, prompts, schemas, configs and manifest tagged before any study output | Tag `prereg-v1.0`; hashes in `FROZEN_ARTIFACTS.json` |
| G3 Pilot | Estimand-masked health on 10 cases: parse ≥ 99%, quote validity ≥ 95%, median claims 15–45 and none under 8, ≥ 90% of summaries 350–700 words, refusals ≤ 1%, cache reads ≥ 70% | Pass. Parse 100%, quote validity ≥ 99.9% per judge × arm, median 44 claims (min 25), 92.5% in length range, 0 refusals, 85.6% repeat-call cache reads (`results/pilot/g3_pipeline_health.json`) |
| G4 Counterfactuals | Independent review of every accepted diff; ≥ 36 eligible cases with ≥ 10 per stratum for confirmatory E2 | 7/44 approved; E2 downgraded to exploratory; items tagged `e2-items-v1.0` (`results/e2/g4_audit_summary.json`) |
| G5 Integrity | Complete call matrix; 100% arm symmetry; claim-ID integrity; failure rate ≤ 2%; committed analysis code recovers planted effect | Pass. Failure rate 0.90% after retries; retry asymmetry reclassified from halt to diagnostic warning by Amendment 3 (`summary.json`) |
| G6 Results | Every number traces to an artifact; wording follows the decision rules; provisional banner | This report and the README. The results audit found the corrupted `mini54` unit and the caption artefact; the post-hoc checks are in `results/analysis/g6_sensitivity.json` (`scripts/g6_sensitivity.py`) |
| G7 Human audit | 120-claim blind audit, locked syllabus pass, next-day full-opinion pass, 30-claim repeat ≥ 48 h later | Sampled (`results/human_audit/`); labels pending |

## Appendix B. Amendments

All three amendments are engineering-only, with no change to prompt text, hypotheses, estimands or corpus (`AMENDMENTS.md`). The analysis code was written after the G3 pilot, and Amendment 3 records the fixes made to it at G5, before unblinding.

1. **`prereg-v1.1`** (G3, estimand-masked). The Anthropic structured-output validator rejected a nullable enum in the judge schema, so it was rewritten as a semantically identical `anyOf`. A cache-key delimiter collision was also fixed. Pilot judge outputs were regenerated.
2. **`prereg-v1.2`** (G3, second masked pass, logged as a protocol deviation). This amendment added provider-wide concurrency limits and `Retry-After` handling, and enforced the preregistered 60-word quote limit, which four accepted quotes had exceeded. Quotes attached to `insufficient_evidence` are now logged as a non-fatal logic violation instead of triggering whole-call retries. The cache-read metric is computed over scheduled repeat calls. Pilot judge calls were regenerated.
3. **`prereg-v1.3`** (G5, before unblinding). This amendment adopted exact discordant-pair McNemar and sign-flip tests for retry balance. It added completeness checks keyed to the 60-case manifest and fixed human-audit sampling details (missing verdicts excluded from the disagreement class, shuffled visible IDs, disjoint qualitative set). It unified θ₁ weights across the transition table and human-audit scoring, and added clustered intervals and degenerate-interval flags for E2. The retry asymmetry was reclassified from a halt condition to a diagnostic warning.

**Post-hoc analyses (not amendments).** After unblinding, Gate G6 added three sensitivity analyses: excluding the corrupted `mini54` *Citizens United* unit, restricting to never-retried call pairs, and splitting Δ<sub>contradicted</sub> by summary heading. None replaces a preregistered estimate. They are written by `scripts/g6_sensitivity.py` to `results/analysis/g6_sensitivity.json`.
