import os
import sys
from pathlib import Path

from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load .env before importing the reranker, so its variables are set when models load
load_dotenv()

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from retrieval.reranker import rerank


# ---------------------------------------------------------
# Initialize the chat model through AICredits
# ---------------------------------------------------------

AICREDITS_BASE_URL = "https://api.aicredits.in/v1"
AICREDITS_API_KEY = os.getenv("AICREDITS_API_KEY")

if not AICREDITS_API_KEY:
    raise ValueError("AICREDITS_API_KEY is missing. Add it to your .env file.")

llm = ChatOpenAI(
    model="openai/gpt-6-luna",
    api_key=AICREDITS_API_KEY,
    base_url=AICREDITS_BASE_URL,
    temperature=0,
    max_retries=3,
)


# Output parser converts the model response into a string
parser = StrOutputParser()

prompt = PromptTemplate.from_template("""
You are ConvoStruct, an enterprise conversation intelligence assistant.

Answer the user's question using ONLY the retrieved conversation context.
Each chunk is labelled with its Day and calendar Date. Chunks are not necessarily in day order.

Rules:
1. Do not use outside knowledge. Do not invent facts, dates, or statuses.
2. Include ONLY the specific facts or items directly needed to answer the user's question. Do not list unrelated status checks or extra details from the same chunk.
3. "I'll do X", "we need to do X", and "X is planned" show a commitment or plan. They do NOT show that X is completed.
4. Mark an item "Completed" only if a statement in the context says it was done, and quote that statement. Otherwise mark it "Not confirmed". If only part of a task is done, say which part.
5. Compare Day labels. If a later day updates an item, use the later statement.
6. If the question asks what is still required or pending, first remove every item that any chunk shows as done. Describe the rest as "no completion found in the retrieved context".
7. If the question treats an event as upcoming but the context shows it already happened—or assumes something happened that never did—refute that premise directly in your first sentence.
8. Name an Owner ONLY if that exact person is the speaker of the quoted line and owns or committed to the task. Never pair one person's name with another person's quote.
9. Take calendar dates only from the chunk labels or text. Do not work them out yourself.
10. If the context does not contain enough information, say so clearly.

### RESPONSE FORMATTING

- **For narrow, yes/no, single-fact, or false-premise questions:** Give a direct, complete answer in 1–2 sentences with one inline supporting quote and put the citation immediately after each quote. Do NOT add a multi-bullet checklist.
- **For multi-item, timeline, or status-list questions:** Start with a 1–2 sentence summary, then list only the directly relevant items as:
  * Item | Owner | Status | "exact supporting quote" (Day, Chunk)
  (Omit Owner if the speaker does not own the item; omit Status if the question only asks for dates or facts.)

---

Retrieved Context:
{context}

User Question:
{question}

Final Answer:
""")

# Build the generation chain
chain = prompt | llm | parser


def answer_question(
    question: str,
    retrieved_chunks: list[dict] | None = None,
) -> str:
    # Reject empty input
    question = question.strip()

    if not question:
        return "Please enter a question about the conversation."

    # Use pre-retrieved chunks if provided (e.g., during pipeline evaluation),
    # otherwise retrieve the Top 6 chunks from reranker.py
    results = (
        retrieved_chunks
        if retrieved_chunks is not None
        else rerank(question, retrieval_top_k=10, top_k=6)
    )

    if not results:
        return (
            "I couldn't retrieve sufficiently relevant passages "
            "to answer this question confidently. Try rephrasing "
            "your question or including a specific topic "
            "from the conversation."
        )

    # --------------------------------------------------
    # Build context from reranker results
    #
    # The reranker returns dictionaries rather than
    # LangChain Document objects.
    # --------------------------------------------------

    context_parts = []
    retrieved = []

    # Keep the reranker's order
    for result in results:

        # Extract text
        text = result.get("text", "")

        # Extract metadata
        metadata = result.get("metadata", {})

        # Extract day/chunk information
        day = metadata.get("day", "Unknown")
        chunk_id = metadata.get("chunk_id", "Unknown")

        chunk_date = metadata.get("date", "Unknown")

        retrieved.append((day, chunk_id))
        context_parts.append(
            f"--- Day: {day} | Date: {chunk_date} | Chunk: {chunk_id} ---\n{text}"
        )

    # Shows whether a missing fact was never retrieved or was dropped by the LLM
    print(f"RETRIEVED (day, chunk): {retrieved}")

    # Combine all retrieved chunks
    context = "\n\n".join(context_parts)

    # Generate the final answer using the LLM
    response = chain.invoke({
        "context": context,
        "question": question,
    })

    return response


if __name__ == "__main__":
# Below are some Questions where our chatmodel was giving weak responses, After updating the prompt we test this questions again
    test_questions = [
        "did the second deploy rehearsal hit the same problem as the first one?",

    ]

    for index, question in enumerate(test_questions, start=1):
        print("\n" + "=" * 80)
        print(f"TEST {index}/{len(test_questions)}")
        print(f"QUESTION: {question}")
        print("=" * 80)

        try:
            answer = answer_question(question)
            print(f"ANSWER:\n{answer}")

        except Exception as error:
            print(
                f"Could not generate an answer: "
                f"{type(error).__name__}: {error}"
            )

        print()