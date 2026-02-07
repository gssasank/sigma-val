# AI Summarization Faithfulness Benchmark Report

**Generated**: 2026-02-07 02:20:35

---

## Executive Summary

- **Best Performing Model**: `x-ai/grok-4.1-fast`
- **Best Average Score**: 0.816 / 1.000
- **Cases Evaluated**: 5
- **Models Tested**: 3

---

## Model Rankings

| Rank | Model | Avg Score | NLI | Judge | Coverage |
|------|-------|-----------|-----|-------|----------|
| 1 | grok-4.1-fast | 0.816 | 0.797 | 0.800 | 0.869 |
| 2 | gemini-2.5-flash-lite | 0.717 | 0.700 | 0.680 | 0.801 |
| 3 | llama-4-maverick | 0.560 | 0.500 | 0.560 | 0.643 |

---

## Per-Case Results

### 1 Ontario v. Quon

| Model | Composite | NLI | Judge | Coverage |
|-------|-----------|-----|-------|----------|
| gemini-2.5-flash-lite | 0.852 | 0.714 | 1.000 | 0.810 |
| grok-4.1-fast | 0.931 | 0.905 | 1.000 | 0.857 |
| llama-4-maverick | 0.709 | 0.762 | 0.600 | 0.810 |

### 2 Allen v. Michigan

| Model | Composite | NLI | Judge | Coverage |
|-------|-----------|-----|-------|----------|
| gemini-2.5-flash-lite | 0.853 | 0.950 | 0.800 | 0.800 |
| grok-4.1-fast | 0.647 | 0.600 | 0.500 | 0.950 |
| llama-4-maverick | 0.255 | 0.500 | 0.200 | 0.000 |

### 3 Brown v. Board of Education of Topeka

| Model | Composite | NLI | Judge | Coverage |
|-------|-----------|-----|-------|----------|
| gemini-2.5-flash-lite | 0.632 | 0.583 | 0.600 | 0.750 |
| grok-4.1-fast | 0.820 | 0.833 | 0.800 | 0.833 |
| llama-4-maverick | 0.605 | 0.333 | 0.700 | 0.833 |

### 4 Muldrow v. City of St. Louis, Missouri

| Model | Composite | NLI | Judge | Coverage |
|-------|-----------|-----|-------|----------|
| gemini-2.5-flash-lite | 0.672 | 0.647 | 0.600 | 0.824 |
| grok-4.1-fast | 0.789 | 0.824 | 0.700 | 0.882 |
| llama-4-maverick | 0.527 | 0.118 | 0.700 | 0.824 |

### 5 Citizens United v. Federal Election Commission

| Model | Composite | NLI | Judge | Coverage |
|-------|-----------|-----|-------|----------|
| gemini-2.5-flash-lite | 0.578 | 0.607 | 0.400 | 0.821 |
| grok-4.1-fast | 0.893 | 0.821 | 1.000 | 0.821 |
| llama-4-maverick | 0.702 | 0.786 | 0.600 | 0.750 |

---

## Failure Mode Analysis

Across all 15 evaluations:

- **Total Contradictions Detected**: 93
- **Total Omissions Flagged**: 68
- **Hedging/Softening Instances**: 2

### Contradiction Examples

**1 Ontario v. Quon** (gemini-2.5-flash-lite):
> § 1983 claim in a California federal district court against the police department, city, chief of police, and an internal affairs officer....

**2 Allen v. Michigan** (grok-4.1-fast):
> Facts of the case
After the 2020 census, Alabama created a redistricting plan for its seven seats in the U.S. House of Representatives....

**2 Allen v. Michigan** (grok-4.1-fast):
> One of the districts in the plan is a majority-Black district....

### Omission Examples

**1 Ontario v. Quon** (gemini-2.5-flash-lite) - similarity: 0.47:
> § 1983 claim in a California federal district court against the police department, city, chief of police, and an internal affairs officer....

**1 Ontario v. Quon** (gemini-2.5-flash-lite) - similarity: 0.47:
> The district court entered judgment in favor of the defendants....

**1 Ontario v. Quon** (grok-4.1-fast) - similarity: 0.46:
> § 1983 claim in a California federal district court against the police department, city, chief of police, and an internal affairs officer....

### Hedging/Softening Examples

**2 Allen v. Michigan** (grok-4.1-fast):
> The generated summary hedges the legal question by using 'likely violated' in the question itself, whereas the reference presents the question as a di...

**2 Allen v. Michigan** (grok-4.1-fast):
> The generated summary uses 'affirmed the District Court's determination that plaintiffs demonstrated a reasonable likelihood of success' which is more...

**4 Muldrow v. City of St. Louis, Missouri** (gemini-2.5-flash-lite):
> While the language is similar, the generated summary omits the definitive statement that 'Nothing in Title VII's text requires a transferred employee ...

---

## Methodology

### Composite Score Formula

```
Faithfulness = 0.35 × NLI_Score + 0.40 × Judge_Score + 0.25 × Coverage_Score
```

- **NLI Score**: 1 - contradiction_rate (DeBERTa-v3-large-mnli)
- **Judge Score**: (factual_accuracy + completeness) / 10 (LLM-as-Judge)
- **Coverage Score**: % of ground truth sentences covered (embedding similarity)
