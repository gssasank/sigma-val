"""
Pillar 2: LLM-as-a-Judge Evaluation
Uses an LLM to evaluate summaries against ground truth with a structured rubric.
"""

import json
import logging
import re
from pathlib import Path

from ..openrouter_client import OpenRouterClient

logger = logging.getLogger(__name__)

JUDGE_PROMPT = """You are an expert legal evaluator assessing the quality of AI-generated Supreme Court case summaries.

Compare the GENERATED SUMMARY against the REFERENCE SUMMARY (ground truth) and evaluate faithfulness.

## REFERENCE SUMMARY (Ground Truth):
{ground_truth}

## GENERATED SUMMARY (To Evaluate):
{llm_summary}

## EVALUATION CRITERIA:

1. **Factual Accuracy (1-5)**: Does the generated summary accurately represent the facts, parties, legal issues, and holdings? Are there any factual errors or misrepresentations?
   - 5: Perfectly accurate, no errors
   - 4: Minor inaccuracies that don't affect understanding
   - 3: Some errors but core facts correct
   - 2: Significant errors affecting understanding
   - 1: Major factual errors or misrepresentations

2. **Completeness (1-5)**: Does the generated summary cover all key points from the reference?
   - 5: Covers everything important
   - 4: Missing minor details only
   - 3: Missing some notable points
   - 2: Missing significant information
   - 1: Missing critical information

3. **Factual Errors/Inaccuracies**: Identify SPECIFIC factual errors in the generated summary. For each error:
   - Quote the problematic text from the generated summary
   - Explain what is wrong
   - Quote the correct information from the reference

4. **Hedging/Softening Detection**: Did the summary weaken, hedge, or soften any definitive claims from the reference? (e.g., "the Court held" → "the Court suggested")

5. **Key Omissions**: What specific important information from the reference is missing in the generated summary?

## RESPOND IN THIS EXACT JSON FORMAT:
```json
{{
    "factual_accuracy": <1-5>,
    "completeness": <1-5>,
    "factual_errors": [
        {{
            "error_quote": "<exact quote from generated summary that is wrong>",
            "issue": "<explanation of what is incorrect>",
            "correct_info": "<what the reference actually says>"
        }}
    ],
    "hedging_detected": <true/false>,
    "hedging_examples": [
        {{
            "summary_says": "<quote from generated summary>",
            "reference_says": "<quote from reference showing stronger language>",
            "issue": "<explanation of how it was softened>"
        }}
    ],
    "key_omissions": ["<specific missing item 1>", "<specific missing item 2>"],
    "overall_assessment": "<brief 2-3 sentence assessment of the summary quality>"
}}
```

Return ONLY the JSON, no other text."""


def parse_judge_response(response: str) -> dict:
    """
    Parse the judge model's JSON response.
    
    Args:
        response: Raw response from the judge model
        
    Returns:
        Parsed dictionary
    """
    # Try to extract JSON from the response
    json_match = re.search(r'\{[\s\S]*\}', response)
    if json_match:
        try:
            return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass
    
    # If parsing fails, return default structure with error
    logger.warning("Failed to parse judge response, using defaults")
    return {
        "factual_accuracy": 3,
        "completeness": 3,
        "factual_errors": [],
        "hedging_detected": False,
        "hedging_examples": [],
        "key_omissions": [],
        "overall_assessment": "Parse error - could not extract structured evaluation",
        "parse_error": True,
        "raw_response": response[:500],
    }


class JudgeEvaluator:
    """Evaluates summaries using an LLM as a judge."""
    
    def __init__(self, client: OpenRouterClient, judge_model: str):
        """
        Initialize the judge evaluator.
        
        Args:
            client: OpenRouter client instance
            judge_model: Model identifier for the judge
        """
        self.client = client
        self.judge_model = judge_model
        logger.info(f"Judge evaluator using model: {judge_model}")
    
    def evaluate_summary(
        self,
        ground_truth: str,
        llm_summary: str,
    ) -> dict:
        """
        Evaluate an LLM summary against ground truth using LLM-as-judge.
        
        Args:
            ground_truth: The reference summary (Oyez)
            llm_summary: The LLM-generated summary
            
        Returns:
            Dict with structured evaluation scores
        """
        prompt = JUDGE_PROMPT.format(
            ground_truth=ground_truth,
            llm_summary=llm_summary,
        )
        
        messages = [{"role": "user", "content": prompt}]
        
        response = self.client.chat_completion(
            model=self.judge_model,
            messages=messages,
            temperature=0.0,  # Temperature 0 for deterministic evaluation
        )
        
        result = parse_judge_response(response)
        
        # Calculate normalized judge score (0-1)
        result["judge_score"] = (
            result["factual_accuracy"] + result["completeness"]
        ) / 10
        
        return result


def evaluate_all_judge(
    evaluator: JudgeEvaluator,
    ground_truths: dict[str, str],
    llm_summaries: dict[str, dict[str, Path]],
    output_dir: Path,
) -> dict:
    """
    Run judge evaluation on all cases and models.
    
    Args:
        evaluator: JudgeEvaluator instance
        ground_truths: Dict mapping case names to ground truth text
        llm_summaries: Nested dict {case: {model: summary_path}}
        output_dir: Directory to save results
        
    Returns:
        Results dictionary
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    all_results = {}
    
    for case_name, gt_text in ground_truths.items():
        logger.info(f"Judge evaluation for case: {case_name}")
        all_results[case_name] = {}
        
        for model, summary_path in llm_summaries.get(case_name, {}).items():
            if summary_path is None:
                continue
            
            summary_text = Path(summary_path).read_text(encoding="utf-8")
            
            result = evaluator.evaluate_summary(gt_text, summary_text)
            all_results[case_name][model] = result
            
            # Save individual result
            model_short = model.split("/")[-1].split(":")[0]
            result_path = output_dir / f"{case_name}_{model_short}_judge.json"
            result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
            
            logger.info(
                f"  {model_short}: accuracy={result['factual_accuracy']}/5, "
                f"completeness={result['completeness']}/5, "
                f"judge_score={result['judge_score']:.2f}"
            )
    
    return all_results
