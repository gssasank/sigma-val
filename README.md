# AI Summarization Faithfulness Benchmark

A comprehensive pipeline for evaluating the **faithfulness** of LLM-generated summaries against human-written ground truth. Designed for benchmarking how accurately AI summarizes legal documents (Supreme Court cases).

## Latest Results (Live Benchmark)
 
*(Results updated automatically in `outputs/evaluation_log.csv`)*
 
| Rank | Model | Score | NLI (Strict) | Judge (Quality) | Coverage (Completeness) |
|------|-------|-------|-----|-------|----------|
| 1 | **grok-4.1-fast** | **0.836** | 0.664 | **0.953** | **0.892** |
| 2 | gemini-2.5-flash-lite | 0.773 | 0.752 | 0.758 | 0.828 |
| 3 | llama-4-maverick | 0.740 | **0.796** | 0.711 | 0.706 |
 
> **Note**: Judge scores reflect the **1-5 Bucket Scoring** system (normalized).
> **Insight**: Grok leads on Judge/Coverage but has lower NLI scores (more hallucinations?). Llama-4 has the best NLI (fewest contradictions) but scores lower overall.

### Benchmark Visualizations

#### Overall Model Performance
![Overall Comparison](outputs/visualizations/benchmark_comparison_overall.png)
*Composite and Judge scores across summarization models, compared by judge (Opus vs Gemini)*

#### Per-Case Performance Heatmaps
![Opus Heatmap](outputs/visualizations/heatmap_claude-opus-4.5.png)
*Claude Opus 4.5 judge scores across all 19 cases*

![Gemini Heatmap](outputs/visualizations/heatmap_gemini-3-flash-preview.png)
*Gemini 3 Flash Preview judge scores across all 19 cases*

#### Per-Case Comparisons
![Composite Comparison](outputs/visualizations/per_case_composite_comparison.png)
*Side-by-side composite scores for each case, showing where judges agree/disagree*

![Judge Comparison](outputs/visualizations/per_case_judge_comparison.png)
*Side-by-side judge scores for each case, highlighting evaluation differences*

#### Pillar Breakdown
![Pillar Breakdown](outputs/visualizations/pillar_breakdown.png)
*NLI, Judge, and Coverage score breakdown by judge model*

#### Model Rankings
![Rankings](outputs/visualizations/ranking_comparison.png)
*Final model rankings by composite score*
 
---

## What This Project Does

1. **Extracts** text from Supreme Court opinion PDFs
2. **Generates** summaries using multiple LLMs via OpenRouter
3. **Evaluates** faithfulness using a 3-pillar methodology
4. **Scores** and ranks models utilizing a "Bucket Scoring" severity rubric
5. **Logs** deeper insights into a persistent `evaluation_log.csv` with prompts and timestamps


---

## Three-Pillar Evaluation Methodology
 
We use three complementary approaches to assess how faithfully an LLM summary represents the source material.
 
### Pillar 1: NLI Contradiction Detection (35% weight)
 
> **Summary**: Detects factual contradictions between the generated summary and the ground truth using a specialized cross-encoder model.
 
**Technical Implementation**:
- **Model**: `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (runs locally via HuggingFace).
- **Process**: **Ground-Truth Anchored Scoring**. For each sentence in the *Ground Truth*, we check if **ANY** sentence in the LLM Summary contradicts it.
- **Scoring**: `Score = 1.0 - (Contradicted GT Sentences / Total GT Sentences)`.

**Why Ground-Truth Anchored?**

We switched from a "Pairwise Average" approach to prevent **score inflation**:

| Approach | Method | Problem |
|----------|--------|---------|
| **Old (Pairwise)** | Average all GT×Summary sentence pairs | A verbose summary with 100 fluff sentences dilutes contradictions |
| **New (GT-Anchored)** | Mark GT sentence as contradicted if ANY summary sentence contradicts it | Focuses on whether key facts are preserved |

**Example**:
- Ground Truth: "The Court ruled 5-4 in favor of the plaintiff."
- Bad Summary: "The Court ruled 4-5 against the plaintiff. The weather was nice. The building had nice architecture. [+97 more fluff sentences]"

**Old Score**: ~99% (1 contradiction / 100 pairs = 1% error)  
**New Score**: 0% (1/1 key facts contradicted)

The new approach correctly penalizes factual errors regardless of verbosity.
 
---
 
### Pillar 2: LLM-as-a-Judge (Bucket Scoring) (40% weight)
 
> **Summary**: Uses a high-intelligence LLM to audit summaries for legal accuracy, enforcing a strict 1-5 integer scale based on error severity.
 
**Technical Implementation**:
- **Model**: `google/gemini-3-flash-preview` (via OpenRouter).
- **Prompt Strategy**: "Pedantic Legal Scholar" persona with a **Severity Bucket** rubric.
  - **5 (Perfect)**: Flawless coverage.
  - **4 (Minor)**: Missed concurrence or trivial date error.
  - **3 (Major)**: Missed *Dissent* or substantial hallucination.
  - **2 (Critical)**: Missed *Holding* or reversed legal outcome.
  - **1 (Fail)**: Incoherent.
- **Scoring**: Integer scores are normalized (e.g., 3/5 → 0.6).
- **Why**: Captures nuance that embeddings miss (e.g., difference between "holding" and "dissent").
 
---
 
### Pillar 3: Embedding-Based Coverage (25% weight)
 
> **Summary**: Measures the semantic recall of the summary to ensure it covers all key information present in the ground truth.
 
**Technical Implementation**:
- **Model**: `sentence-transformers/all-MiniLM-L6-v2` (Local).
- **Process**: Embeds all sentences into vector space. For each ground truth sentence, we search for a corresponding summary sentence with Cosine Similarity > 0.5.
- **Scoring**: `Score = Matches / Total Ground Truth Sentences`.
- **Why**: Ensures *completeness*—the summary can be true (NLI pass) but useless if it skips 90% of the case.

---

## Composite Scoring Formula

```
Faithfulness = 0.35 * NLI_Score + 0.40 * Judge_Score + 0.25 * Coverage_Score
```

**Why these weights?**
- **Judge (40%)**: Highest weight because it captures nuanced quality
- **NLI (35%)**: Important for catching factual errors
- **Coverage (25%)**: Ensures completeness but doesn't penalize conciseness

---

## Models Used

### Summarization Models (via OpenRouter)
| Model | Provider | Purpose |
|-------|----------|---------|
| `google/gemini-2.5-flash-lite` | Google | Fast, capable summarization |
| `x-ai/grok-4.1-fast` | xAI | High-quality legal reasoning |
| `meta-llama/llama-4-maverick` | Meta | Open-source comparison |

### Evaluation Models
| Model | Provider | Purpose |
|-------|----------|---------|
| `minimax/minimax-m2.1` | MiniMax (via OpenRouter) | LLM-as-Judge evaluation |
| `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` | HuggingFace (local) | NLI contradiction detection |
| `sentence-transformers/all-MiniLM-L6-v2` | HuggingFace (local) | Sentence embeddings |

---

## Project Structure

```
SCAI-Hackathon-2026/
├── main.py                 # Pipeline orchestrator
├── config.py               # All configurable settings
├── .env                    # API keys (OPENROUTER_API_KEY)
├── oyez-data/              # Input: PDFs + human summaries
│   ├── 1 Ontario v. Quon full case.pdf
│   ├── 1 Ontario v. Quon summary.txt
│   └── ...
├── src/
│   ├── pdf_extractor.py    # PDF text extraction
│   ├── openrouter_client.py # API client with rate limiting
│   ├── summarizer.py       # LLM summarization
│   └── evaluators/
│       ├── nli_evaluator.py      # Pillar 1
│       ├── judge_evaluator.py    # Pillar 2
│       └── coverage_evaluator.py # Pillar 3
├── outputs/
│   ├── extracted_texts/    # Raw PDF text
│   ├── llm_summaries/      # Generated summaries
│   ├── nli_results/        # NLI evaluation JSON files
│   ├── judge_results/      # Judge evaluation JSON files
│   ├── coverage_results/   # Coverage analysis JSON files
│   ├── results.json        # Complete structured results
│   └── summary_report.md   # Human-readable report
```

---

## Quick Start

### 1. Setup

```bash
# Clone and enter project
cd SCAI-Hackathon-2026

# Install dependencies
uv sync

# Set API key
echo "OPENROUTER_API_KEY=your_key_here" > .env
```

### 2. Run Pipeline

```bash
uv run python main.py
```

### 3. View Results

- **Human-readable**: `outputs/summary_report.md`
- **Structured data**: `outputs/results.json`

---

## Configuration

Edit `config.py` to customize:

```python
# Add/remove summarization models
SUMMARIZATION_MODELS = [
    "google/gemini-2.5-flash-lite",
    "x-ai/grok-4.1-fast",
    "meta-llama/llama-4-maverick",
    # Add new models here
]

# Change judge model
JUDGE_MODEL = "minimax/minimax-m2.1"

# Adjust scoring weights
COMPOSITE_WEIGHTS = {
    "nli": 0.35,
    "judge": 0.40,
    "coverage": 0.25,
}

# Adjust coverage threshold
COVERAGE_THRESHOLD = 0.5  # Similarity cutoff for "covered"
```

---

## Resume Support

The pipeline **automatically resumes** if interrupted:
- Existing summaries are skipped
- Only new model/case combinations are generated
- Safe to add models and re-run

---

## Interpreting Results

### Score Ranges
| Score | Interpretation |
|-------|----------------|
| 0.90+ | Excellent faithfulness |
| 0.75-0.89 | Good, minor issues |
| 0.60-0.74 | Moderate issues |
| < 0.60 | Significant problems |

### Failure Modes Tracked
- **Contradictions**: Claims that conflict with source
- **Omissions**: Key information not covered
- **Hedging**: Vague or uncertain language

---

## Sample Output

From `summary_report.md`:

```markdown
## Model Rankings

| Rank | Model | Avg Score | NLI | Judge | Coverage |
|------|-------|-----------|-----|-------|----------|
| 1 | grok-4.1-fast | 0.816 | 0.797 | 0.800 | 0.869 |
| 2 | gemini-2.5-flash-lite | 0.717 | 0.700 | 0.680 | 0.801 |
| 3 | llama-4-maverick | 0.560 | 0.500 | 0.560 | 0.643 |

## Failure Mode Analysis

- **Total Contradictions Detected**: 93
- **Total Omissions Flagged**: 68
- **Hedging/Softening Instances**: 2
```

---

## Test Cases

The benchmark uses 5 Supreme Court cases:

1. **Ontario v. Quon** - Employee privacy and text messages
2. **Allen v. Michigan** - Voting rights and redistricting
3. **Brown v. Board of Education** - School segregation
4. **Muldrow v. City of St. Louis** - Employment discrimination
5. **Citizens United v. FEC** - Campaign finance and free speech

Ground truth summaries are from [Oyez](https://www.oyez.org/), a trusted legal resource.

---

## Extending the Benchmark

### Add New Models
1. Add model ID to `SUMMARIZATION_MODELS` in `config.py`
2. Run `uv run python main.py`
3. New summaries generated, existing ones preserved

### Add New Cases
1. Add PDF and summary to `oyez-data/`:
   - `{N} Case Name full case.pdf`
   - `{N} Case Name summary.txt`
2. Run pipeline

### Change Evaluation Weights
Edit `COMPOSITE_WEIGHTS` in `config.py`

---

## Technical Details

### Rate Limiting
- 10-second delay between OpenRouter requests
- Exponential backoff on 429 errors (10s -> 20s -> 40s -> 80s -> 160s)
- 180-second timeout for long responses

### Local Models
- NLI and embedding models run on CPU by default
- First run downloads models from HuggingFace (~500MB)

### Intermediate Results
All results are saved immediately after generation:
- Safe to interrupt and resume
- Each evaluation step saves its own JSON file

---

## License

MIT License

---

## Acknowledgments

- [HuggingFace](https://huggingface.co/) for NLI and embedding models

---

## Change Log

### 2026-02-07: NLI Scoring Methodology Overhaul
**Why**: The previous "Pairwise Average" approach allowed verbose summaries to inflate scores by diluting contradictions with fluff.

**What Changed**:
- **Old Method**: Averaged contradiction scores across all (Ground Truth sentence × Summary sentence) pairs
- **New Method**: "Ground-Truth Anchored" — marks a GT sentence as contradicted if ANY summary sentence contradicts it
- **Impact**: Scores became more rigorous and reflective of actual factual accuracy

**Other Changes**:
- Implemented "Bucket Scoring" (1-5 integer scale) for Judge evaluations with severity-based rubrics
- Added persistent `evaluation_log.csv` with full prompt logging for reproducibility
- Updated all documentation to reflect new methodology
