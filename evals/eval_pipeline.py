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
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    AnswerRelevancyMetric,
)
from deepeval.models import OpenAIModel

from retrieval.reranker import rerank
from generation.generator import answer_question, llm


load_dotenv()


# ============================================================
# Configuration
# ============================================================

GOLDEN_PATH = "evals/retriever_golden_dataset.json"
RESULTS_PATH = "evals/results/pipeline_eval_results.json"

AICREDITS_BASE_URL = "https://api.aicredits.in/v1"
AICREDITS_API_KEY = os.getenv("AICREDITS_API_KEY")

if not AICREDITS_API_KEY:
    raise ValueError("AICREDITS_API_KEY is missing. Add it to your .env file.")

# Safeguard for DeepEval versions that check OPENAI_API_KEY in os.environ
os.environ.setdefault("OPENAI_API_KEY", AICREDITS_API_KEY)

# Claude Haiku 5.5 on AICredits
JUDGE_MODEL = "anthropic/claude-haiku-5.5"

THRESHOLD = 0.7

# BM25 Top 10 + Vector Top 10 -> RRF -> Cross-Encoder Top 6
RETRIEVAL_TOP_K = 10
FINAL_TOP_K = 6

# Batch pacing & retry settings
BATCH_SIZE = 5
WAIT_SECONDS = 5
MAX_RETRIES = 2

generator_model_name = (
    getattr(llm, "model_name", None)
)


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
# Define RAG Triad evaluation metrics
# ============================================================

metrics = [
    # Query <-> Retrieved Top 6 Chunks
    ContextualRelevancyMetric(
        threshold=THRESHOLD,
        model=judge_model,
        include_reason=True,
    ),

    # Retrieved Top 6 Chunks <-> Generated Answer
    FaithfulnessMetric(
        threshold=THRESHOLD,
        model=judge_model,
        include_reason=True,
    ),

    # Query <-> Generated Answer
    AnswerRelevancyMetric(
        threshold=THRESHOLD,
        model=judge_model,
        include_reason=True,
    ),
]


# ============================================================
# Split questions into batches
# ============================================================

batches = [
    goldens[i:i + BATCH_SIZE]
    for i in range(0, len(goldens), BATCH_SIZE)
]


print("\n========================================")
print("CONVO STRUCT END-TO-END PIPELINE EVALUATION")
print("========================================")
print(f"Total questions       : {len(goldens)}")
print(f"Batch size            : {BATCH_SIZE}")
print(f"Total batches         : {len(batches)}")
print(f"Provider              : AICredits ({AICREDITS_BASE_URL})")
print(f"Retrieval Top K       : {RETRIEVAL_TOP_K}")
print(f"Reranker Top K        : {FINAL_TOP_K}")
print(f"Generator model       : {generator_model_name}")
print(f"Judge model           : {JUDGE_MODEL}")
print(f"Wait between batches  : {WAIT_SECONDS} seconds")
print("========================================")


# ============================================================
# Prepare results for saving
# ============================================================

settings = {
    "evaluated": "end-to-end rag pipeline",
    "retriever": "bm25+vector+rrf+reranker",
    "embedding_model": "gemini-embedding-2",
    "retrieval_top_k": RETRIEVAL_TOP_K,
    "reranker_top_k": FINAL_TOP_K,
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
        "batch_size": BATCH_SIZE,
        "wait_between_batches": WAIT_SECONDS,
    },
    "metrics": [],
    "test_cases": [],
}


# ============================================================
# Run full pipeline & evaluate batch by batch
# ============================================================

for batch_number, batch in enumerate(batches, start=1):

    print("\n========================================")
    print(f"Running batch {batch_number}/{len(batches)}")
    print(f"Questions in batch: {len(batch)}")
    print("========================================")

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            test_cases = []
            answers = {}
            retrieved_chunk_ids = {}

            for g in batch:
                question = g["question"]

                # Step 1: Retrieve Top 6 chunks from reranker.py
                retrieved = rerank(
                    question,
                    retrieval_top_k=RETRIEVAL_TOP_K,
                    top_k=FINAL_TOP_K,
                )

                # Step 2: Pass Top 6 chunks + question to generator.py
                answer = answer_question(
                    question,
                    retrieved_chunks=retrieved,
                )

                retrieval_context = [doc["text"] for doc in retrieved]
                answers[question] = answer
                retrieved_chunk_ids[question] = [
                    doc["chunk_id"] for doc in retrieved
                ]

                test_cases.append(
                    LLMTestCase(
                        input=question,
                        actual_output=answer,
                        retrieval_context=retrieval_context,
                    )
                )

            # Step 3: Evaluate RAG Triad with DeepEval
            evaluation_result = evaluate(
                test_cases=test_cases,
                metrics=metrics,
                async_config=AsyncConfig(run_async=False),
                hyperparameters=settings,
            )

            for test_result in evaluation_result.test_results:
                case_result = {
                    "question": test_result.input,
                    "retrieved_chunks": retrieved_chunk_ids.get(test_result.input),
                    "answer": answers.get(test_result.input),
                    "metrics": [],
                }

                for metric_result in test_result.metrics_data:
                    case_result["metrics"].append({
                        "name": metric_result.name,
                        "score": metric_result.score,
                        "reason": metric_result.reason,
                        "success": metric_result.success,
                    })

                results["test_cases"].append(case_result)

            break  # Batch succeeded; exit retry loop

        except Exception as e:
            print("\n----------------------------------------")
            print(f"[Attempt {attempt}/{MAX_RETRIES}] Batch {batch_number} failed")
            print(f"{type(e).__name__}: {e}")
            print("----------------------------------------")

            if attempt < MAX_RETRIES:
                print("Retrying batch in 10 seconds...")
                time.sleep(10)
            else:
                results["test_cases"].append({
                    "batch": batch_number,
                    "status": "error",
                    "error": f"{type(e).__name__}: {e}",
                    "questions": [g["question"] for g in batch],
                })

    if batch_number < len(batches) and WAIT_SECONDS > 0:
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
print("PIPELINE EVALUATION COMPLETE")
print("========================================")
print(f"Questions evaluated: {len(evaluated_cases)}/{len(goldens)}")

if failed_batches:
    print(f"Failed batches: {failed_batches}")

print("\nAverage RAG Triad Results:")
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