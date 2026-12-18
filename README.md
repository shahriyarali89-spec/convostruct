# ConvoStruct

<img align="right" src="static/convostruct-logo.png" width="110" alt="ConvoStruct logo">

**Find a decision, check who owns a task, or follow a fix from the first report to launch.**

ConvoStruct uses retrieval-augmented generation (RAG) to answer questions about a [synthetic project conversation](data/conversation_30_days.txt). The demo follows nine teammates through 30 days and 363 messages as they launch NovaCart, an e-commerce platform.

[Run locally](#run-locally) · [How it works](#how-it-works) · [Evaluation](#evaluation) · [API](#api)

## From benchmark to production

> **How much faster did the inventory query get, and did it stay fast after launch?**
>
> Average response time fell from about **2.8 seconds to 420 milliseconds**, a drop of roughly 2.38 seconds. Olivia later confirmed that performance remained stable in production.

The [recorded run](evals/results/pipeline_eval_results.json#L613) ranked these messages first and second, even though they were 27 days apart.

| Evidence | Source |
| --- | --- |
| “The benchmark shows the average response time dropped from about 2.8 seconds to 420 milliseconds.” | [Day 3 · October 7](data/conversation_30_days.txt#L89) · `day_03_chunk_01` |
| “production performance has remained stable.” | [Day 30 · November 3](data/conversation_30_days.txt#L759) · `day_30_chunk_01` |

## Run locally

Use Python 3.12 and run the commands from the repository root. The examples use Bash on Linux or macOS.

### 1. Install the dependencies

```bash
# Create and activate a virtual environment.
python3.12 -m venv .venv
source .venv/bin/activate

# Install the app, retrieval, and evaluation dependencies.
python -m pip install -r requirements.txt

# Create a local configuration file while preserving any existing keys.
cp -n .env.example .env
```

### 2. Configure the two API keys

Replace the placeholders in `.env` and keep that file out of Git.

| Variable | Purpose |
| --- | --- |
| `GOOGLE_API_KEY` | Embed questions with `gemini-embedding-2` and build document vectors if needed |
| `AICREDITS_API_KEY` | Generate answers with `openai/gpt-6-luna` and access the evaluation judge |

Qdrant and the reranker run locally. The reranker downloads its weights on first use. Each question goes to the embedding provider. The chat provider receives the question and retrieved passages. API calls may incur charges.

### 3. Check the index and start the server

If the repository includes `qdrant_data/collection/convostruct_v1/storage.sqlite`, skip the embedding step. If you have only `meta.json` or no index at all, run the [embedding script](ingestion/embed.py) once.

```bash
# Embed the transcript and store its 38 vectors in local Qdrant.
python -m ingestion.embed
```

Once the index is ready, start the server.

```bash
# Run FastAPI with one worker for the local Qdrant collection.
python -m uvicorn main:app
```

Open [ConvoStruct](http://127.0.0.1:8000/) and try **“Did the second deployment rehearsal have the same problem as the first?”** Compare the answer with [John’s report on Day 15](data/conversation_30_days.txt#L407) and [the readiness check on Day 22](data/conversation_30_days.txt#L573).

Use **Knowledge source → View contents** to read the transcript. Each question runs independently, so include the relevant person, event, or date in follow-ups.

## How it works

```mermaid
flowchart TD
    Q["Question"] --> B["BM25 keyword search · top 10"]
    Q --> V["Gemini + Qdrant vector search · top 10"]
    B --> F["Reciprocal Rank Fusion"]
    V --> F
    F --> R["Cross-encoder reranking"]
    R --> G["Question + top 6 passages"]
    G --> A["Generated answer with day and chunk citations"]
```

1. **Preserve the timeline.** The [parser](ingestion/day_parser.py) and [chunker](ingestion/chunker.py) keep whole messages together within each day. Chunks target 1,280 characters and overlap by two messages. Each includes dates, timestamps, speakers, and a stable chunk ID.
2. **Search by wording and meaning.** [BM25](retrieval/bm25.py) builds an in-memory index from the transcript. [Vector search](retrieval/vector_search.py) uses cosine similarity over 3,072-dimensional vectors in the local `convostruct_v1` collection.
3. **Choose the evidence.** [Reciprocal Rank Fusion](retrieval/rrf.py) merges duplicate chunk IDs and adds `1 / (60 + rank)` for each list in which a chunk appears. The [reranker](retrieval/reranker.py) scores every unique question–passage pair with `cross-encoder/ms-marco-MiniLM-L-6-v2` and keeps the top six.
4. **Write a grounded answer.** The [LangChain prompt](generation/generator.py) asks the model to quote supporting messages, prefer later updates, distinguish plans from completed tasks, and flag missing evidence.

## Evaluation

The [saved DeepEval reports](evals/results/) show mean scores over **20 questions per run**, judged by `anthropic/claude-haiku-5.5`. These scores describe the NovaCart test cases. Performance on other conversations is untested.

### What did reranking change?

Each configuration used the same [20 retrieval questions and reference answers](evals/retriever_golden_dataset.json). Both search methods contributed up to 10 candidates. The final *k* is the number of passages retained.

| Method and report | Final k | Contextual recall | Contextual precision |
| --- | ---: | ---: | ---: |
| [RRF](evals/results/rrf_eval_results_k6.json) | 6 | 88.33% | 90.56% |
| [RRF + reranker](evals/results/retrieval_eval_results_k6.json) | **6** | **100.00%** | **91.08%** |
| [RRF](evals/results/rrf_eval_results_k8.json) | 8 | 100.00% | 86.86% |
| [RRF + reranker](evals/results/retrieval_eval_results_k8.json) | 8 | 100.00% | 90.79% |

At six passages, reranking improved contextual recall by **11.67 percentage points**. With reranking, six passages matched the recall of eight and slightly improved precision. The app therefore sends two fewer passages to the generator.

### How well did the answers use the evidence?

| Run and report | Context | Faithfulness | Answer relevancy | Contextual relevancy |
| --- | --- | ---: | ---: | ---: |
| [Generator only](evals/results/generator_eval_results.json) | [Curated passages](evals/generator_golden_dataset.json) | 100.00% | 95.33% | Not measured |
| [End to end](evals/results/pipeline_eval_results.json) | Six retrieved passages | 100.00% | 100.00% | 31.67% |

Only 15 questions appear verbatim in both sets. The two runs also supply different evidence, so the difference in answer relevancy cannot be attributed to retrieval alone.

**Why was contextual relevancy lower?** A passage can rank highly because it contains a useful sentence alongside unrelated discussion. For the [QA backlog question](evals/results/pipeline_eval_results.json#L37), [one message from Ryan](data/conversation_30_days.txt#L23) supplied the answer. The six passages also covered deployment, scheduling, and monitoring. A useful next test is to retrieve fewer passages for simple questions and check recall on questions that span several days.

<details>
<summary>Run the checks and evaluations</summary>

The chunking check needs no API keys.

```bash
# Verify the 30 days, 363 messages, and 38 chunks and print the first chunk.
python -m ingestion.chunker
```

Stop the server before running evaluations against the same local collection. These scripts call external models and write to `evals/results/`. Change `RESULTS_PATH` before rerunning to preserve the original reports.

```bash
python -m evals.eval_rrf        # Score the fused ranking.
python -m evals.eval_retriever  # Score the reranked passages.
python -m evals.eval_generator  # Test generation with curated passages.
python -m evals.eval_pipeline   # Test the full question-to-answer flow.
```

To repeat the eight-passage comparison, set `FINAL_TOP_K = 8` in [eval_rrf.py](evals/eval_rrf.py) and [eval_retriever.py](evals/eval_retriever.py). Leave `RETRIEVAL_TOP_K = 10` in both.

</details>

## API

Open the [interactive API docs](http://127.0.0.1:8000/docs) or send a request from another terminal.

```bash
# Ask a question and print the JSON response.
curl -sS http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"How many test cases did QA have left at the start?"}'
```

The response contains `question` and `answer`. For this example, look for **23 test cases** and a Day 1 citation.

| Endpoint | Behavior |
| --- | --- |
| `POST /ask` | Accepts a nonblank question of up to 2,000 characters. Citations appear in the answer text. |
| `GET /api/source` | Returns the transcript, filename, and size in bytes. |
| `GET /health` | Returns `{"status":"healthy"}` when the server responds. |
| `GET /` | Serves the chat interface and source viewer. |

## Using a different transcript

The demo reads a single [text file](data/conversation_30_days.txt). The upload button is a placeholder. To replace the transcript, edit the file using the existing day headers and timestamp format. Stop the server, back up the old `qdrant_data/` directory outside the project, and run `python -m ingestion.embed` with a fresh directory. The [ingestion script](ingestion/embed.py) skips known chunk IDs, so reusing the old index after editing messages can leave outdated passages in search results.

Keep private conversations out of the demo. The source endpoint returns the full transcript, and the server logs questions.
