# AI Summarization Faithfulness Benchmark

A comprehensive pipeline for evaluating the **faithfulness** of LLM-generated summaries against human-written ground truth. Designed for benchmarking how accurately AI summarizes legal documents (Supreme Court cases).

## Latest Results

| Rank | Model | Score | NLI | Judge | Coverage |
|------|-------|-------|-----|-------|----------|
| 1 | **grok-4.1-fast** | **0.816** | 0.797 | 0.800 | 0.869 |
| 2 | gemini-2.5-flash-lite | 0.717 | 0.700 | 0.680 | 0.801 |
| 3 | llama-4-maverick | 0.560 | 0.500 | 0.560 | 0.643 |

---

## What This Project Does

1. **Extracts** text from Supreme Court opinion PDFs
2. **Generates** summaries using multiple LLMs via OpenRouter
3. **Evaluates** faithfulness using a 3-pillar methodology
4. **Scores** and ranks models based on composite faithfulness

---

## Three-Pillar Evaluation Methodology

We use three complementary approaches to assess how faithfully an LLM summary represents the source material:

### Pillar 1: NLI Contradiction Detection (35% weight)

**Goal**: Detect factual contradictions between summary and ground truth

**How it works**:
1. Split both summary and ground truth into sentences
2. For each summary sentence, compare against all ground truth sentences
3. Use a Natural Language Inference (NLI) model to classify each pair as:
   - **Entailment**: Summary claim is supported by ground truth
   - **Neutral**: No clear relationship
   - **Contradiction**: Summary claim conflicts with ground truth

**Model Used**: `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (runs locally)

**Score Calculation**:
```
NLI_Score = 1 - (contradiction_count / total_comparisons)
```

**Example**: If 20% of sentence pairs show contradiction, NLI Score = 0.80

---

### Pillar 2: LLM-as-a-Judge (40% weight)

**Goal**: Use a powerful LLM to evaluate summary quality holistically

**How it works**:
1. Send the summary, ground truth, and a structured rubric to a judge LLM
2. Judge evaluates on a 1-5 scale for:
   - **Factual Accuracy**: Are claims correct?
   - **Completeness**: Are key points covered?
3. Judge also identifies:
   - **Factual Errors**: Specific inaccuracies with quotes and explanations
   - **Key Omissions**: Important facts missed
   - **Hedging/Softening**: Vague or uncertain language

**Model Used**: `minimax/minimax-m2.1` via OpenRouter (temperature=0 for deterministic results)

**Output Format**:
```json
{
  "factual_accuracy": 4,
  "completeness": 3,
  "factual_errors": [
    {
      "error_quote": "<quote from generated summary>",
      "issue": "<explanation of what's wrong>",
      "correct_info": "<what the reference actually says>"
    }
  ],
  "hedging_examples": [
    {
      "summary_says": "<quote from summary>",
      "reference_says": "<quote from reference>",
      "issue": "<how it was softened>"
    }
  ],
  "key_omissions": ["missing X", "missing Y"]
}
```

**Score Calculation**:
```
Judge_Score = (factual_accuracy + completeness) / 10
```

---

### Pillar 3: Embedding-Based Coverage (25% weight)

**Goal**: Measure what percentage of ground truth information is captured

**How it works**:
1. Embed all sentences from ground truth and summary using sentence embeddings
2. For each ground truth sentence, find the most similar summary sentence
3. If similarity < 0.5 threshold, mark as **omission**
4. Calculate coverage as % of ground truth sentences covered

**Model Used**: `sentence-transformers/all-MiniLM-L6-v2` (runs locally)

**Score Calculation**:
```
Coverage_Score = covered_sentences / total_ground_truth_sentences
```

**Example**: If 18 of 20 ground truth sentences have similar matches, Coverage = 0.90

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

- [Oyez Project](https://www.oyez.org/) for ground truth summaries
- [OpenRouter](https://openrouter.ai/) for LLM API access
- [HuggingFace](https://huggingface.co/) for NLI and embedding models
