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
    ContextualRecallMetric,
    ContextualPrecisionMetric,
)
from deepeval.models import OpenAIModel

from retrieval.reranker import rerank


load_dotenv()


# ============================================================
# Configuration
# ============================================================

GOLDEN_PATH = "evals/retriever_golden_dataset.json"
RESULTS_PATH = "evals/results/retrieval_eval_results_k6.json"

AICREDITS_BASE_URL = "https://api.aicredits.in/v1"
AICREDITS_API_KEY = os.getenv("AICREDITS_API_KEY")

if not AICREDITS_API_KEY:
    raise ValueError("AICREDITS_API_KEY is missing. Add it to your .env file.")

# Ensure DeepEval's OpenAI client finds a key in the environment across all versions
os.environ.setdefault("OPENAI_API_KEY", AICREDITS_API_KEY)

# Same judge model used in eval_generator.py
JUDGE_MODEL = "anthropic/claude-haiku-5.5"

THRESHOLD = 0.7

# Number of questions per batch
BATCH_SIZE = 5

# Wait 3 seconds between batches
WAIT_SECONDS = 3

# BM25 Top 10 + Vector Top 10
# are passed into RRF, then the reranker.
RETRIEVAL_TOP_K = 10

# IMPORTANT:
# Only the reranker's Top 6 results are evaluated.
FINAL_TOP_K = 6


# ============================================================
# Load the golden dataset
# ============================================================

with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
    goldens = json.load(f)


# ============================================================
# Initialize AICredits judge model (Claude Haiku 5.5)
# ============================================================

judge_model = OpenAIModel(
    model=JUDGE_MODEL,
    api_key=AICREDITS_API_KEY,
    base_url=AICREDITS_BASE_URL,
    temperature=0,
    cost_per_input_token=0.0000001,
    cost_per_output_token=0.0000005,
)


# ============================================================
# Build DeepEval Test Cases
# ============================================================

test_cases = []

print("Starting test cases...")


for g in goldens:

    # --------------------------------------------------------
    # Run the reranker
    #
    # BM25 Top 10
    #       +
    # Vector Top 10
    #       ↓
    #      RRF
    #       ↓
    #    Reranker
    # --------------------------------------------------------

    retrieved = rerank(
        g["question"],
        retrieval_top_k=RETRIEVAL_TOP_K,
        top_k=FINAL_TOP_K,
    )

    # --------------------------------------------------------
    # Extract only the text from the reranker's Top 6
    # --------------------------------------------------------

    retrieval_context = [
        doc["text"]
        for doc in retrieved
    ]

    # --------------------------------------------------------
    # Create DeepEval test case
    # --------------------------------------------------------

    test_cases.append(
        LLMTestCase(
            input=g["question"],
            expected_output=g["ideal_answer"],
            retrieval_context=retrieval_context,
            actual_output="(generator not evaluated in this run)",
        )
    )


print(
    f"Test cases created: {len(test_cases)}"
)


# ============================================================
# Define retrieval evaluation metrics
# ============================================================

metrics = [

    # --------------------------------------------------------
    # Contextual Recall
    # --------------------------------------------------------

    ContextualRecallMetric(
        threshold=THRESHOLD,
        model=judge_model,
        include_reason=True,
    ),

    # --------------------------------------------------------
    # Contextual Precision
    # --------------------------------------------------------

    ContextualPrecisionMetric(
        threshold=THRESHOLD,
        model=judge_model,
        include_reason=True,
    ),
]


# ============================================================
# Split test cases into batches
# ============================================================

batches = [
    test_cases[i:i + BATCH_SIZE]
    for i in range(
        0,
        len(test_cases),
        BATCH_SIZE
    )
]

settings = {
    "retriever": "bm25+vector+rrf+reranker",
    "embedding_model": "gemini-embedding-2",
    "retrieval_top_k": RETRIEVAL_TOP_K,
    "reranker_top_k": FINAL_TOP_K,
    "golden_set": GOLDEN_PATH,
    "provider": "aicredits.in",
    "judge_model": JUDGE_MODEL,
}

print("\n========================================")
print("CONVO STRUCT RETRIEVAL EVALUATION")
print("========================================")
print(
    f"Total questions       : {len(test_cases)}"
)
print(
    f"Batch size            : {BATCH_SIZE}"
)
print(
    f"Total batches         : {len(batches)}"
)
print(f"Provider              : AICredits ({AICREDITS_BASE_URL})"
)
print(
    f"Judge model           : {JUDGE_MODEL}"
)
print(
    f"Retrieval Top K       : {RETRIEVAL_TOP_K}"
)
print(
    f"Reranker Top K        : {FINAL_TOP_K}"
)
print(
    f"Wait between batches  : {WAIT_SECONDS} seconds"
)
print("========================================")


# ============================================================
# Prepare results for saving
# ============================================================

results = {
    "evaluation": {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        **settings,
        "golden_questions": len(goldens),
        "threshold": THRESHOLD,
        "batch_size": BATCH_SIZE,
        "wait_between_batches": WAIT_SECONDS,
    },
    "metrics": [],
    "test_cases": [],
}


# ============================================================
# Run evaluation batch by batch
# ============================================================

for batch_number, batch in enumerate(
    batches,
    start=1
):

    print("\n========================================")
    print(
        f"Running batch "
        f"{batch_number}/{len(batches)}"
    )
    print(
        f"Questions in batch: {len(batch)}"
    )
    print("========================================")

    try:

        evaluation_result = evaluate(
            test_cases=batch,
            metrics=metrics,

            # Run sequentially so that
            # judge requests are not sent concurrently.
            async_config=AsyncConfig(
                run_async=False,
            ),

            hyperparameters=settings,
        )


        # ====================================================
        # Extract results from this batch
        # ====================================================

        for test_result in getattr(
            evaluation_result,
            "test_results",
            [],
        ):

            case_result = {
                "question": getattr(
                    test_result,
                    "input",
                    None,
                ),
                "metrics": [],
            }


            # DeepEval stores individual metric
            # results inside metrics_data.

            for metric_result in getattr(
                test_result,
                "metrics_data",
                [],
            ):

                case_result["metrics"].append({

                    "name": getattr(
                        metric_result,
                        "name",
                        None,
                    ),

                    "score": getattr(
                        metric_result,
                        "score",
                        None,
                    ),

                    "reason": getattr(
                        metric_result,
                        "reason",
                        None,
                    ),

                    "success": getattr(
                        metric_result,
                        "success",
                        None,
                    ),
                })


            results["test_cases"].append(
                case_result
            )


    except Exception as e:

        print("\n----------------------------------------")
        print(
            f"Batch {batch_number} failed"
        )
        print(
            f"{type(e).__name__}: {e}"
        )
        print("----------------------------------------")


        # Record failed batch

        results["test_cases"].append({
            "batch": batch_number,
            "status": "error",
            "error": (
                f"{type(e).__name__}: {e}"
            ),
            "questions": [
                test_case.input
                for test_case in batch
            ],
        })


        # Wait even after a failure, so a rate limit
        # does not also fail the next batch

        if batch_number < len(batches):
            time.sleep(WAIT_SECONDS)


        # Continue with the next batch

        continue


    # ========================================================
    # Wait 5 seconds before next batch
    # ========================================================

    if batch_number < len(batches):

        print(
            f"\nWaiting {WAIT_SECONDS} seconds "
            f"before next batch..."
        )

        time.sleep(WAIT_SECONDS)


# ============================================================
# Calculate average metric scores
# ============================================================

score_totals = {}
score_counts = {}


for case in results["test_cases"]:

    # Skip failed batches

    if case.get("status") == "error":
        continue


    for metric in case["metrics"]:

        name = metric["name"]
        score = metric["score"]

        if score is not None:

            score_totals[name] = (
                score_totals.get(name, 0)
                + score
            )

            score_counts[name] = (
                score_counts.get(name, 0)
                + 1
            )


# ============================================================
# Store overall average metrics
# ============================================================

for name in score_totals:

    results["metrics"].append({

        "name": name,

        "average_score": round(
            score_totals[name]
            / score_counts[name],
            4,
        ),

        "evaluated_questions":
            score_counts[name],
    })


# ============================================================
# Save evaluation results
# ============================================================

Path(RESULTS_PATH).parent.mkdir(
    parents=True,
    exist_ok=True,
)


with open(
    RESULTS_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        results,
        f,
        indent=2,
        ensure_ascii=False,
    )


# ============================================================
# Display ONLY evaluation results
# ============================================================

print("\n")
print("========================================")
print("RETRIEVAL EVALUATION COMPLETE")
print("========================================")

# Count only the questions from batches that did not fail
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

print(
    f"Questions evaluated: "
    f"{len(evaluated_cases)}/{len(test_cases)}"
)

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

print("\nPipeline evaluated:")
print(
    f"BM25 Top {RETRIEVAL_TOP_K} + Vector Top {RETRIEVAL_TOP_K}"
)
print(
    "        ↓"
)
print(
    "       RRF"
)
print(
    "        ↓"
)
print(
    "     Reranker"
)
print(
    "        ↓"
)
print(
    f"  Reranker Top {FINAL_TOP_K}"
)
print(
    "        ↓"
)
print(
    "Contextual Recall + Contextual Precision"
)

print("\nEvaluation results saved to:")
print(RESULTS_PATH)

print("========================================")