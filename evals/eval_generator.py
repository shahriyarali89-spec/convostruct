import json
import os
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
)
from deepeval.models import OpenAIModel

# Only the prompt and chat model are used here, the retriever is never called
from generation.generator import chain, llm


load_dotenv()


# ============================================================
# Configuration
# ============================================================

GOLDEN_PATH = "evals/generator_golden_dataset.json"
RESULTS_PATH = "evals/results/generator_eval_results.json"

AICREDITS_BASE_URL = "https://api.aicredits.in/v1"
AICREDITS_API_KEY = os.getenv("AICREDITS_API_KEY")

if not AICREDITS_API_KEY:
    raise ValueError("AICREDITS_API_KEY is missing. Add it to your .env file.")

# Claude Haiku 5.5 on AICredits
JUDGE_MODEL = "anthropic/claude-haiku-5.5"

THRESHOLD = 0.7

# Number of questions per batch
BATCH_SIZE = 5

# Wait 10 seconds between batches
WAIT_SECONDS = 10

# Count claims the context neither supports nor contradicts
# as unfaithful, e.g. "Completed" when there is only a promise
PENALIZE_AMBIGUOUS_CLAIMS = False


# ============================================================
# Load the golden dataset (question, golden_context)
# ============================================================

with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
    goldens = json.load(f)


# ============================================================
# Initialize AICredits judge model (Claude Haiku 5.5)
# ============================================================

# Explicit token costs ($0.10 / $0.50 per 1M tokens) prevent DeepEval from
# prompting interactively when using a non-OpenAI model slug
judge_model = OpenAIModel(
    model=JUDGE_MODEL,
    api_key=AICREDITS_API_KEY,
    base_url=AICREDITS_BASE_URL,
    temperature=0,
    cost_per_input_token=0.0000001,
    cost_per_output_token=0.0000005,
)


# ============================================================
# Define two-pass generator evaluation metrics
#
# Pass 1 (fast_metrics): include_reason=False on all test cases
# to avoid spending judge output tokens on passing tests.
# Pass 2 (reason_metrics_by_name): include_reason=True runs ONLY
# on test cases/metrics that fail Pass 1.
# ============================================================

fast_metrics = [
    FaithfulnessMetric(
        threshold=THRESHOLD,
        model=judge_model,
        include_reason=False,
        penalize_ambiguous_claims=PENALIZE_AMBIGUOUS_CLAIMS,
    ),
    AnswerRelevancyMetric(
        threshold=THRESHOLD,
        model=judge_model,
        include_reason=False,
    ),
]

reason_metrics_by_name = {
    "Faithfulness": FaithfulnessMetric(
        threshold=THRESHOLD,
        model=judge_model,
        include_reason=True,
        penalize_ambiguous_claims=PENALIZE_AMBIGUOUS_CLAIMS,
    ),
    "Answer Relevancy": AnswerRelevancyMetric(
        threshold=THRESHOLD,
        model=judge_model,
        include_reason=True,
    ),
}


# ============================================================
# Split questions into batches
# ============================================================

batches = [
    goldens[i:i + BATCH_SIZE]
    for i in range(0, len(goldens), BATCH_SIZE)
]

generator_model_name = getattr(llm, "model_name", None)


print("\n========================================")
print("CONVO STRUCT GENERATOR EVALUATION")
print("========================================")
print(f"Total questions       : {len(goldens)}")
print(f"Batch size            : {BATCH_SIZE}")
print(f"Total batches         : {len(batches)}")
print(f"Provider              : AICredits ({AICREDITS_BASE_URL})")
print(f"Generator model       : {generator_model_name}")
print(f"Judge model           : {JUDGE_MODEL}")
print(f"Penalize ambiguous claims: {PENALIZE_AMBIGUOUS_CLAIMS}")
print("Reason mode              : failed tests only (include_reason=True on fail)")
print("Context               : golden context")
print(f"Wait between batches  : {WAIT_SECONDS} seconds")
print("========================================")


# ============================================================
# Prepare results for saving
# ============================================================

settings = {
    "evaluated": "generator only",
    "context": "golden context",
    "provider": "aicredits.in",
    "generator_model": generator_model_name,
    "golden_set": GOLDEN_PATH,
    "judge_model": JUDGE_MODEL,
}

results = {
    "evaluation": {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        **settings,
        "golden_questions": len(goldens),
        "threshold": THRESHOLD,
        "penalize_ambiguous_claims": PENALIZE_AMBIGUOUS_CLAIMS,
        "batch_size": BATCH_SIZE,
        "wait_between_batches": WAIT_SECONDS,
    },
    "metrics": [],
    "test_cases": [],
}


# ============================================================
# Generate answers and evaluate them batch by batch
# ============================================================

for batch_number, batch in enumerate(batches, start=1):

    print("\n========================================")
    print(f"Running batch {batch_number}/{len(batches)}")
    print(f"Questions in batch: {len(batch)}")
    print("========================================")

    try:

        test_cases = []

        for g in batch:

            # Same prompt and context format as answer_question(),
            # but the chunks come from the golden dataset
            answer = chain.invoke({
                "context": "\n\n".join(g["golden_context"]),
                "question": g["question"],
            })

            test_cases.append(
                LLMTestCase(
                    input=g["question"],
                    actual_output=answer,
                    # DeepEval reads the context from retrieval_context
                    retrieval_context=g["golden_context"],
                )
            )

        test_case_by_input = {
            test_case.input: test_case
            for test_case in test_cases
        }

        # Pass 1: Score all questions in the batch with include_reason=False
        evaluation_result = evaluate(
            test_cases=test_cases,
            metrics=fast_metrics,
            async_config=AsyncConfig(run_async=False),
            hyperparameters=settings,
        )

        for test_result in evaluation_result.test_results:

            failed_metric_names = [
                metric_result.name
                for metric_result in test_result.metrics_data
                if not metric_result.success
            ]

            failure_reasons = {}

            # Pass 2: Generate reasons ONLY if this test case failed at least one metric
            if failed_metric_names:
                print(
                    f"\n[Failure detected] Generating reason for: "
                    f"'{test_result.input}' ({', '.join(failed_metric_names)})"
                )
                failed_tc = test_case_by_input[test_result.input]
                metrics_to_explain = [
                    reason_metrics_by_name[name]
                    for name in failed_metric_names
                    if name in reason_metrics_by_name
                ]

                if metrics_to_explain:
                    reason_eval = evaluate(
                        test_cases=[failed_tc],
                        metrics=metrics_to_explain,
                        async_config=AsyncConfig(run_async=False),
                        hyperparameters=settings,
                    )
                    for r_test in reason_eval.test_results:
                        for r_metric in r_test.metrics_data:
                            failure_reasons[r_metric.name] = r_metric.reason

            case_result = {
                "question": test_result.input,
                "answer": test_case_by_input[test_result.input].actual_output,
                "metrics": [],
            }

            for metric_result in test_result.metrics_data:
                case_result["metrics"].append({
                    "name": metric_result.name,
                    "score": metric_result.score,
                    # Reason is populated only for failed metrics; None for passed ones
                    "reason": failure_reasons.get(metric_result.name),
                    "success": metric_result.success,
                })

            results["test_cases"].append(case_result)

    except Exception as e:

        print("\n----------------------------------------")
        print(f"Batch {batch_number} failed")
        print(f"{type(e).__name__}: {e}")
        print("----------------------------------------")

        # Record failed batch
        results["test_cases"].append({
            "batch": batch_number,
            "status": "error",
            "error": f"{type(e).__name__}: {e}",
            "questions": [g["question"] for g in batch],
        })

    # Wait even after a failure, so a rate limit
    # does not also fail the next batch
    if batch_number < len(batches):
        print(f"\nWaiting {WAIT_SECONDS} seconds before next batch...")
        time.sleep(WAIT_SECONDS)


# ============================================================
# Calculate average metric scores
# ============================================================

evaluated_cases = [
    case
    for case in results["test_cases"]
    if case.get("status") != "error"
]

failed_batches = [
    case["batch"]
    for case in results["test_cases"]
    if case.get("status") == "error"
]

scores = {}

for case in evaluated_cases:

    for metric in case["metrics"]:

        if metric["score"] is not None:
            scores.setdefault(metric["name"], []).append(metric["score"])

for name, values in scores.items():

    results["metrics"].append({
        "name": name,
        "average_score": round(sum(values) / len(values), 4),
        "evaluated_questions": len(values),
    })


# ============================================================
# Save evaluation results
# ============================================================

Path(RESULTS_PATH).parent.mkdir(parents=True, exist_ok=True)

with open(RESULTS_PATH, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)


# ============================================================
# Display evaluation results
# ============================================================

print("\n")
print("========================================")
print("GENERATOR EVALUATION COMPLETE")
print("========================================")
print(f"Questions evaluated: {len(evaluated_cases)}/{len(goldens)}")

if failed_batches:
    print(f"Failed batches: {failed_batches}")

print("\nAverage Evaluation Results:")
print("----------------------------------------")

for metric in results["metrics"]:

    print(
        f"{metric['name']}: "
        f"{metric['average_score']:.4f} "
        f"({metric['average_score'] * 100:.2f}%)"
    )

print("----------------------------------------")
print("\nEvaluation results saved to:")
print(RESULTS_PATH)
print("========================================")
