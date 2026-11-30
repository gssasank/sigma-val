<p align="center">
  <img src="docs/assets/banner.png" alt="Σ VAL" width="720">
</p>

# ∑val

When people evaluate LLM summaries of Supreme Court opinions, they often grade them against a short reference summary, like the Court's official syllabus or an Oyez summary, instead of the full opinion.

That seems reasonable at first. Reading a 50-page opinion is slow and expensive, and the official syllabus is written by the Court itself. The problem is that a syllabus leaves a lot out. It states the holding, skips most of the background facts, compresses the reasoning, and barely touches concurrences or dissents. If a model reads the whole opinion and writes a thorough summary, grading it against the syllabus punishes it for being thorough.

To measure how big this effect actually is, I took 60 public-domain U.S. Supreme Court opinions, stripped off their official syllabuses, and had four models (`claude-opus-5-5`, `claude-haiku-5-5`, `gpt-6.2-sol`, and `gpt-6-luna`) summarize each full opinion. That produced 11,312 individual factual claims. Two separate judge models (`claude-sonnet-5-5` and `gpt-6.1-terra`) then graded every claim twice: once seeing only the short official syllabus, and once seeing the full opinion.

Across those 11,312 claims, judge-measured support drops from 96.4% against the full opinion to 59.0% against the syllabus, a 37.5-point gap. Almost all of that drop (98.7%) comes from claims marked `insufficient_evidence` because the syllabus didn't mention the detail, not actual contradictions. Explicit contradictions rise by only 0.49 points, and 0.41 of that comes from stripped case headers.

More interestingly, syllabus grading distorts how models compare to each other. Against the full opinion, all four models sit within 1.1 points of each other (95.9% to 97.0%). Against the syllabus, they spread across 11.7 points, from `gpt-6-luna` at 65.2% down to `claude-opus-5-5` at 53.5%. That happens because `claude-opus-5-5` includes roughly as many syllabus-level facts as `gpt-6-luna` (28.0 vs. 30.6 per summary), plus about 8 extra verified facts per summary from the opinion body and dissents (23.1 vs. 15.4). Because support is a percentage, those extra true details lower its syllabus score.

Two local GPU verifiers (`MiniCheck-Flan-T5-Large` and `DeBERTa-v3-large`) show the same drop in the same direction (22 to 23 points), though `gpt-6-luna` stays first in both arms under both local models. In a follow-up experiment swapping minor record details to test whether models recite memorized famous cases, 44 of 60 edits passed automated consistency checks, but an independent semantic review rejected 37 of them for legal or contextual leaks. On the 7 clean cases that survived, all four models followed the edited text 28 out of 28 times.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/headline_inversion-dark.png">
  <img alt="Left: claim support rate of four models under syllabus vs. full-opinion judging. Right: support-rate drop across LLM judges and local GPU verifiers." src="docs/figures/headline_inversion.png">
</picture>

## Background

The first version of this project (`v0.1-hackathon`) was a finalist at the Duke SCAI 2026 Hackathon, built with Adelene Chong, Siddharth Bellad, Tom Sun, and Ben Wang. When I audited that prototype afterward, three bugs stood out:

1. The NLI model's label order was backwards. The script hardcoded `[contradiction, neutral, entailment]`, while the DeBERTa checkpoint outputs `{0: entailment, 1: neutral, 2: contradiction}`. All 319 flagged "contradictions" were actually entailments.
2. All 19 input PDFs still had the official syllabus attached at the front (3.3% to 19.1% of the text), so models could paraphrase an existing summary instead of reading the opinion.
3. In *Ontario v. Quon*, the judge penalized a summary for mentioning "Arch Wireless," which appears 23 times in the opinion and 4 times in the syllabus, because it never appeared in the short Oyez reference summary.

This repository fixes the first two issues and measures the third.

## Setup

The corpus has 60 public-domain U.S. Supreme Court opinions: 20 famous pre-2024 cases, 20 lesser-known cases from the same terms, and 20 recent 2026 decisions. Each PDF is split into the official syllabus and the full opinion text (majority, concurrences, dissents, and footnotes), with the syllabus removed before any summarizer sees the input.

Four Fall 2026 models (`claude-opus-5-5`, `claude-haiku-5-5`, `gpt-6.2-sol`, and `gpt-6-luna`) summarize each full opinion in a fixed 7-section brief format, producing 240 summaries. `claude-haiku-5-5` then splits those summaries into 11,312 atomic claims.

Two separate mid-tier judges (`claude-sonnet-5-5` and `gpt-6.1-terra`) grade every claim twice with identical prompts through provider Batch APIs: once against the official syllabus (SYL) and once against the full opinion (FULL). Every `supported` or `contradicted` verdict requires exact verbatim quotes from the provided text. On GPU, `MiniCheck-Flan-T5-Large` and `DeBERTa-v3-large` (with label order read from `config.id2label`) score all 22,624 claim-arm pairs against the top-5 BM25 passages of each document.

## Results

### Models

| Generator | Syllabus support (rank) | Full-opinion support (rank) | FULL - SYL | Paired claims / summary | Words / summary |
| --- | --- | --- | --- | --- | --- |
| `gpt-6.2-sol` | 60.9% (#2) | 97.0% (#1) | +36.0 pp | 38.7 | 546 |
| `gpt-6-luna` | 65.2% (#1) | 96.5% (#2) | +31.3 pp | 46.8 | 644 |
| `claude-opus-5-5` | 53.5% (#4) | 96.4% (#3) | +42.8 pp | 52.4 | 650 |
| `claude-haiku-5-5` | 56.3% (#3) | 95.9% (#4) | +39.6 pp | 47.9 | 649 |

All four models sit within 1.1 pp of each other under FULL judging. Within each lab, the order flips between SYL and FULL (`gpt-6.2-sol` over `gpt-6-luna` holds in 93.4% of 10,000 case-clustered bootstrap resamples; `claude-opus-5-5` over `claude-haiku-5-5` holds in 85.1%).

Looking at paired claim counts per summary shows why syllabus support spreads out so much when full-opinion accuracy is nearly tied (about 0.6 to 0.7 claims per summary are supported only in SYL and not FULL):

| Generator | Paired claims / summary | Supported in syllabus | Supported only in full opinion |
| --- | --- | --- | --- |
| `claude-opus-5-5` | 52.4 | 28.0 | 23.1 |
| `claude-haiku-5-5` | 47.9 | 27.1 | 19.4 |
| `gpt-6-luna` | 46.8 | 30.6 | 15.4 |
| `gpt-6.2-sol` | 38.7 | 23.6 | 14.5 |

### Sections

Holdings contribute only +1.29 pp of the 37.5 pp drop because syllabuses are written to cover holdings. Most of the gap comes from Separate Opinions (+10.54 pp), Factual Background (+9.75 pp), Reasoning of the Court (+7.85 pp), and Procedural History (+6.58 pp).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/section_attribution_anatomy-dark.png">
  <img alt="Contribution to the 37.5 pp support-rate drop by summary section and claim type" src="docs/figures/section_attribution_anatomy.png">
</picture>

A few concrete examples from `results/analysis/worked_examples.json`:

- *Ontario v. Quon*: "Lieutenant Duke let Quon pay the overage fees instead of auditing his messages." Both judges mark this `insufficient_evidence` against the syllabus and quote it directly from the opinion.
- *Epic Systems*: "Justice Ginsburg likened the waivers to 'yellow dog' contracts." Omitted from the syllabus, quoted directly from her dissent.
- *California v. Texas*: "The Court reversed the Fifth Circuit's judgment on standing." Marked `contradicted` against the syllabus line "vacated and remanded," while the opinion text states "we reverse the Fifth Circuit's judgment in respect to standing, vacate the judgment, and remand."

### Local GPU verifiers

Both local verifiers show a large drop in the same direction, at roughly 60% of the LLM-judge magnitude (BM25 top-5 retrieval captures 88.1% of the passages quoted by the full-context judges). Neither reproduces the within-lab ranking flips (`gpt-6-luna` ranks #1 in both arms under both models).

| Verifier | FULL - SYL support drop |
| --- | --- |
| Pooled LLM judges (`sonnet-5-5` + `gpt-6.1-terra`) | +37.47 pp |
| `MiniCheck-Flan-T5-Large` (BM25 top-5) | +23.06 pp |
| `DeBERTa-v3-large` NLI (BM25 top-5, fixed labels) | +22.32 pp |

### Counterfactual check

To test whether models follow the input document or recite memorized case facts, an automated pipeline swapped one legally immaterial record detail per opinion and checked consistency across both versions.

The automated screen passed 44 of 60 cases, but an independent semantic review rejected 37: 11 altered a legally material fact, 9 changed a party identity, 9 left contextual clues that revealed the original fact, 5 modified a hypothetical rather than record facts, and 3 used near-synonyms (like `patrol-car` to `squad-car`).

Because only 7 cases survived review, this part is exploratory. Across those 7 cases, all four generators followed the edited opinion 28 out of 28 times (100%) with zero observed reversions, including 0 out of 15 on trials where the model named the original value with no document.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/e2_counterfactual_audit-dark.png">
  <img alt="Counterfactual screening funnel from 60 cases to 7 approved items, plus probe results" src="docs/figures/e2_counterfactual_audit.png">
</picture>

## Limitations

All verdicts come from automated verifiers (two LLM judges with verbatim quote validation plus two local GPU models) rather than manual human annotation. The judges come from the same two labs as the generators, and `claude-haiku-5-5` served as both claim extractor and one of the four generators.

Almost all of the +0.49 pp increase in `contradicted` verdicts (+0.41 pp) comes from the `Case` section, where summaries noted missing caption metadata (docket number, joining Justices, dates) that had been stripped with the syllabus. Outside the `Case` heading, excess contradiction is +0.08 pp.

Raw agreement between the two judges is 96.7% on full opinions and 91.9% on syllabuses, with 97.9% test-retest agreement across 4,314 repeated claim-judge units. Dropping pilot cases, retried pairs, or quote validation shifts the main 37.5 pp result by less than 0.3 pp.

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
docs/              figures, banner, and write-ups
tests/             offline unit and regression tests
```

## License and credits

Code is licensed under the [MIT License](LICENSE). U.S. Supreme Court opinions and syllabuses are public domain (`17 U.S.C. § 105(a)`).

Built from the Duke SCAI 2026 Hackathon finalist project (`v0.1-hackathon`) created with Adelene Chong, Siddharth Bellad, Tom Sun, and Ben Wang.
