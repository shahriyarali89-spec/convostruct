"""
Purpose: Semantic vector retrieval using Gemini embeddings and local Qdrant.
"""

import os
import atexit
from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore


# ---------------------------------------------------------
# Configuration & Connection
# ---------------------------------------------------------

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
QDRANT_PATH = BASE_DIR / "qdrant_data"
COLLECTION_NAME = "convostruct_v1"

# task_type="retrieval_query" aligns query embeddings with the
# task_type="retrieval_document" vectors stored during ingestion.
embedding_model = GoogleGenerativeAIEmbeddings(
    api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
    model="gemini-embedding-2",
    task_type="retrieval_query",
    check_embedding_ctx_length=False,
)

vectorstore = QdrantVectorStore.from_existing_collection(
    collection_name=COLLECTION_NAME,
    embedding=embedding_model,
    path=str(QDRANT_PATH),
    content_payload_key="text",
    metadata_payload_key="metadata",
)
# To Avoid QdrantClient.__del__ error.
atexit.register(vectorstore.client.close)

# ---------------------------------------------------------
# Vector Similarity Search
# ---------------------------------------------------------

def vector_search(query: str, top_k: int = 10) -> list[dict]:
    """
    Retrieve the top-k semantically similar chunks from Qdrant.
    """
    results = vectorstore.similarity_search_with_score(query, k=top_k)

    formatted_results = []
    for rank, (document, score) in enumerate(results, start=1):
        formatted_results.append({
            "rank": rank,
            "chunk_id": document.metadata.get("chunk_id"),
            "text": document.page_content,
            "metadata": document.metadata,
            "score": float(score),
        })

    return formatted_results


# ---------------------------------------------------------
# Test Query
# ---------------------------------------------------------

if __name__ == "__main__":
    test_query = "At what time day 23 started?"
    results = vector_search(test_query, top_k=10)

    print(f"Vector Query: {test_query}\n")
    for res in results:
        print(f"--- Rank {res['rank']} | Score: {res['score']:.4f} | {res['chunk_id']} ---")
        print(res["text"], "\n")