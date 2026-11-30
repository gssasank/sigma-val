<p align="center">
  <img src="docs/assets/banner.png" alt="Σ VAL" width="720">
</p>

# ∑val

Does grading an LLM's legal summary against a short reference summary instead of the full opinion change which model looks best?

Legal summarization benchmarks (such as CaseSumm or Oyez-based evals) often score model outputs against short reference summaries — like the Supreme Court's official syllabus — rather than the full 50-page opinion. This repository tests what happens when you switch the judge's reference from the official syllabus to the full opinion across **60 U.S. Supreme Court cases** and **11,312 extracted claims**. Full statistical tables, confidence intervals, and sensitivity checks are in [docs/technical_report.md](docs/technical_report.md).

## Summary

- **Support drops by 37.5 percentage points under syllabus references.** Across 11,312 claims (22,254 paired claim–judge observations), judge-measured support is **96.4%** against the full opinion, compared to **59.0%** against the official syllabus.
- **Almost all of the drop is missing evidence, not contradictions.** **98.7%** of the drop comes from claims marked `insufficient_evidence` because the syllabus omits the detail. Explicit contradictions rise by only **+0.49 pp** — and **+0.41 pp** of that is from stripped case headers.
- **Syllabus grading manufactures an 11.7-point spread among nearly tied models.** Against the full opinion, all four Fall 2026 generators score within 1.1 percentage points of each other (`95.9%`–`97.0%`). Against the syllabus, they spread from `65.2%` (`gpt-6-luna`) down to `53.5%` (`claude-opus-5-5`), reversing the strong-vs-small ordering inside both labs.
- **Cause:** `claude-opus-5-5` extracts far more detail from the opinion body and separate opinions (**52.4** paired claims/summary: 28.0 syllabus-verifiable + **23.1** opinion-only) than `gpt-6-luna` (**46.8** paired claims/summary: 30.6 syllabus-verifiable + **15.4** opinion-only). Because support is a percentage, extra true opinion-only claims lower a model's syllabus score.
- **Local GPU verifiers show the same direction, not the rank flips.** `MiniCheck-Flan-T5-Large` and `DeBERTa-v3-large` both drop by **~22–23 pp** under syllabus references, though `gpt-6-luna` stays #1 in both arms under both local models.
- **Counterfactual legal edits rarely survive semantic review.** In a second experiment swapping minor record facts to test memorization, an automated pipeline passed 44 of 60 cases, but an independent semantic review rejected 37 for legal or contextual leaks, leaving **7 clean cases** (where models followed the edited text 28/28 times).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/headline_inversion-dark.png">
  <img alt="Left: claim support rate of four models under syllabus vs. full-opinion judging. Right: support-rate drop across LLM judges and local GPU verifiers." src="docs/figures/headline_inversion.png">
</picture>

## Background

The first version of this project (`v0.1-hackathon`) was a finalist at the Duke SCAI 2026 Hackathon, built with Adelene Chong, Siddharth Bellad, Tom Sun, and Ben Wang. An audit of that prototype found three issues:

1. **Inverted NLI labels:** The prototype hardcoded `[contradiction, neutral, entailment]`, whereas the DeBERTa checkpoint uses `{0: entailment, 1: neutral, 2: contradiction}`. All 319 flagged "contradictions" were actually entailments.
2. **Syllabus leakage:** All 19 input PDFs still included the official syllabus at the front (3.3%–19.1% of the input text).
3. **Reference-only judging:** In *Ontario v. Quon*, the judge penalized a summary for mentioning "Arch Wireless," which appears 23 times in the opinion, 4 times in the syllabus, and 0 times in the short Oyez reference summary.

This repository fixes the first two issues and directly measures the third.

## Method

1. **Corpus:** 60 public-domain U.S. Supreme Court opinions (20 famous pre-2024 cases, 20 lesser-known cases from the same terms, and 20 recent 2026 decisions). Each PDF is split into the official syllabus and the full opinion text (majority, concurrences, dissents, and footnotes), with the syllabus removed from the summarizer input.
2. **Summarization:** Four Fall 2026 generators — one strong and one small model per lab (`claude-opus-5-5`, `claude-haiku-5-5`, `gpt-6.2-sol`, `gpt-6-luna`) — summarize each full opinion in a 7-section brief format (240 summaries total).
3. **Claim extraction:** Summaries are decomposed into **11,312 atomic claims** (`claude-haiku-5-5`).
4. **Dual-reference judging:** Two separate mid-tier judges with zero generator overlap (`claude-sonnet-5-5` and `gpt-6.1-terra`) evaluate every claim twice with identical prompts via provider Batch APIs — once against the **official syllabus (SYL)** and once against the **full opinion (FULL)**. Every `supported` or `contradicted` verdict requires exact verbatim quotes from the provided text.
5. **Local GPU verification:** `MiniCheck-Flan-T5-Large` and `DeBERTa-v3-large` (with label order read from `config.id2label`) score all 22,624 claim–arm pairs against the top-5 BM25 passages of each evidence document.

## Results

### Generator comparison

| Generator | Syllabus support (rank) | Full-opinion support (rank) | FULL − SYL | Paired claims / summary | Words / summary |
| --- | --- | --- | --- | --- | --- |
| `gpt-6.2-sol` | 60.9% (#2) | 97.0% (#1) | +36.0 pp | 38.7 | 546 |
| `gpt-6-luna` | 65.2% (#1) | 96.5% (#2) | +31.3 pp | 46.8 | 644 |
| `claude-opus-5-5` | 53.5% (#4) | 96.4% (#3) | +42.8 pp | 52.4 | 650 |
| `claude-haiku-5-5` | 56.3% (#3) | 95.9% (#4) | +39.6 pp | 47.9 | 649 |

*Ranking comparisons are exploratory. Under FULL judging, all four models sit within 1.1 pp of each other. Within each lab, the ordering flips between SYL and FULL (`gpt-6.2-sol` over `gpt-6-luna` survives in 93.4% of 10,000 case-clustered bootstrap resamples; `claude-opus-5-5` over `claude-haiku-5-5` survives in 85.1%).*

Raw paired claim counts per summary show why syllabus support diverges so widely when full-opinion accuracy is nearly identical (note: ~0.6–0.7 claims/summary are supported only in SYL and not FULL, so SYL-supported + FULL-only slightly exceeds FULL-supported):

| Generator | Paired claims / summary | Supported in syllabus | Supported only in full opinion |
| --- | --- | --- | --- |
| `claude-opus-5-5` | 52.4 | 28.0 | **23.1** |
| `claude-haiku-5-5` | 47.9 | 27.1 | 19.4 |
| `gpt-6-luna` | 46.8 | 30.6 | 15.4 |
| `gpt-6.2-sol` | 38.7 | 23.6 | 14.5 |

### Breakdown by section

Holdings contribute only +1.29 pp of the 37.5 pp drop because syllabuses are written to cover holdings. Most of the gap comes from **Separate Opinions** (+10.54 pp), **Factual Background** (+9.75 pp), **Reasoning of the Court** (+7.85 pp), and **Procedural History** (+6.58 pp).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/section_attribution_anatomy-dark.png">
  <img alt="Contribution to the 37.5 pp support-rate drop by summary section and claim type" src="docs/figures/section_attribution_anatomy.png">
</picture>

Examples from `results/analysis/worked_examples.json`:
- ***Ontario v. Quon*:** *"Lieutenant Duke let Quon pay the overage fees instead of auditing his messages."* Both judges mark this `insufficient_evidence` against the syllabus and quote it directly from the opinion.
- ***Epic Systems*:** *"Justice Ginsburg likened the waivers to 'yellow dog' contracts."* Omitted from the syllabus; quoted directly from her dissent.
- ***California v. Texas*:** *"The Court reversed the Fifth Circuit's judgment on standing."* Marked `contradicted` against the syllabus line *"vacated and remanded,"* while the opinion text states *"we reverse the Fifth Circuit's judgment in respect to standing, vacate the judgment, and remand."*

### Local GPU verifiers

Both local verifiers show a large drop in the same direction, at roughly 60% of the LLM-judge magnitude (BM25 top-5 retrieval captures 88.1% of the passages quoted by the full-context judges). Neither local verifier reproduces the within-lab ranking flips (`gpt-6-luna` ranks #1 in both arms under both models):

| Verifier | FULL − SYL support drop |
| --- | --- |
| Pooled LLM judges (`sonnet-5-5` + `gpt-6.1-terra`) | +37.47 pp |
| `MiniCheck-Flan-T5-Large` (BM25 top-5) | +23.06 pp |
| `DeBERTa-v3-large` NLI (BM25 top-5, fixed labels) | +22.32 pp |

### Counterfactual check

To test whether models follow the input document or recite memorized case facts, an automated pipeline swapped one legally immaterial record detail per opinion and verified consistency across both versions.

The automated screen passed **44 of 60** cases, but an independent semantic review rejected **37**: 11 altered a legally material fact, 9 changed a party identity, 9 left contextual clues that revealed the original fact, 5 modified a hypothetical rather than record facts, and 3 used near-synonyms (e.g., `patrol-car` → `squad-car`).

Because only **7 cases** survived review, this experiment is exploratory. Across those 7 cases, all four generators followed the edited opinion **28/28 times (100%)** with zero observed reversions (including 0/15 on trials where the model named the original value with no document).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/e2_counterfactual_audit-dark.png">
  <img alt="Counterfactual screening funnel from 60 cases to 7 approved items, plus probe results" src="docs/figures/e2_counterfactual_audit.png">
</picture>

## Limitations

- **Automated verification & model overlap:** All verdicts come from automated verifiers (two cross-family LLM judges with exact verbatim quote validation plus two local GPU verifiers) rather than manual human annotation. The judges come from the same two labs as the generators, and `claude-haiku-5-5` served as both claim extractor and one of the four generators.
- **Header artifact in contradictions:** +0.41 pp of the +0.49 pp increase in `contradicted` verdicts comes from the `Case` section, where summaries noted missing caption metadata (docket number, joining Justices, dates) that had been stripped with the syllabus. Outside the `Case` heading, excess contradiction is +0.08 pp `[−0.08, +0.24]`.
- **Judge agreement & robustness:** Raw agreement between the two judges is **96.7%** on full opinions and **91.9%** on syllabuses, with **97.9%** test–retest agreement across 4,314 repeated claim–judge units. Sensitivity checks (dropping pilot cases, retried pairs, or quote validation) shift the main result by less than 0.3 pp.

Full methodology, exact confidence intervals, and sensitivity tables are in [docs/technical_report.md](docs/technical_report.md).

## Usage

Requires [uv](https://docs.astral.sh/uv/). Saved outputs in `results/` reproduce all tables and figures offline without API keys or a GPU.

```sh
# Install (--extra cu130 for CUDA 13 GPU, or --extra cpu)
uv sync --extra cu130

# Run offline tests (200 tests)
uv run --extra cu130 pytest

# Regenerate figures and sensitivity checks from results/
uv run --extra cu130 python scripts/make_figures.py
uv run --extra cu130 python scripts/g6_sensitivity.py
```

To re-run the pipeline from scratch (requires `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` in `.env`):

```sh
uv run --extra cu130 sigma-val fetch-corpus                    # download & split 60 SCOTUS PDFs
uv run --extra cu130 sigma-val run-e1-batch --scope full       # summaries, claims, judging via Batch API (50% off)
uv run --extra cu130 sigma-val run-local-verifiers --scope full # MiniCheck + DeBERTa on GPU
uv run --extra cu130 sigma-val run-e2-probes                   # counterfactual probes on 7 approved cases
uv run --extra cu130 sigma-val analyze                         # stats & analysis tables
```

## Repository layout

```
src/sigma_val/     corpus splitting, prompts, API & Batch clients, GPU verifiers, stats, CLI
configs/           model matrix and experiment configs
data/              60-case corpus manifest and split stats (PDFs downloaded on demand)
results/           saved outputs, v0.1 audit, and analysis tables
scripts/           figure generation, worked examples, sensitivity checks
docs/              technical report (docs/technical_report.md), figures, banner
tests/             offline unit and regression tests
```

## License and credits

Code is licensed under the [MIT License](LICENSE). U.S. Supreme Court opinions and syllabuses are public domain (`17 U.S.C. § 105(a)`).

Built from the Duke SCAI 2026 Hackathon finalist project (`v0.1-hackathon`) created with Adelene Chong, Siddharth Bellad, Tom Sun, and Ben Wang.
