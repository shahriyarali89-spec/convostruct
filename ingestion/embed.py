import os
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from ingestion.day_parser import parse_days
from ingestion.chunker import chunk_conversation


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

COLLECTION_NAME = "convostruct_v1"

# Initialize the Gemini embedding model.
# task_type="retrieval_document" optimizes the vectors specifically
# for document storage and retrieval against user queries.
embedding_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2",
    api_key=os.getenv("GOOGLE_API_KEY"),
    task_type="retrieval_document",
    check_embedding_ctx_length=False
)


# ---------------------------------------------------------
# Connect to local Qdrant
# ---------------------------------------------------------

qdrant_client = QdrantClient(
    path=str(BASE_DIR / "qdrant_data")
)

print("Connected to local Qdrant.")


# ---------------------------------------------------------
# Create collection if it does not exist
# ---------------------------------------------------------

if not qdrant_client.collection_exists(COLLECTION_NAME):

    qdrant_client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=3072,
            distance=Distance.COSINE
        )
    )

    print(f"Created collection: {COLLECTION_NAME}")

else:

    print(f"Collection already exists: {COLLECTION_NAME}")


# ---------------------------------------------------------
# Load and chunk conversation
# ---------------------------------------------------------

days = parse_days(
    str(BASE_DIR / "data" / "conversation_30_days.txt")
)

print(f"Total days: {len(days)}")

chunks = chunk_conversation(days)

print(f"Total chunks: {len(chunks)}")


# ---------------------------------------------------------
# Generate a collision-free Qdrant point ID from chunk_id
# ---------------------------------------------------------

def get_point_id(chunk_id: str) -> str:
    """
    Convert a string chunk_id (e.g., 'day_01_chunk_01') into a deterministic,
    collision-free UUID string supported natively by Qdrant.

    Because uuid5 is deterministic, running this script again on the same
    chunk_id always produces the exact same UUID—allowing us to skip already
    stored chunks when new days are added later.
    """
    return str(
        uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id)
    )


# ---------------------------------------------------------
# Check existing chunks (Incremental Ingestion)
# ---------------------------------------------------------

new_chunks = []

for chunk in chunks:

    chunk_id = chunk["metadata"]["chunk_id"]
    point_id = get_point_id(chunk_id)

    # Check if this deterministic point_id is already in Qdrant
    existing_point = qdrant_client.retrieve(
        collection_name=COLLECTION_NAME,
        ids=[point_id],
        with_payload=False,
        with_vectors=False
    )

    if existing_point:

        print(
            f"✓ Already exists, skipping: {chunk_id}"
        )

    else:

        new_chunks.append(chunk)


print(
    f"\nNew chunks requiring embeddings: "
    f"{len(new_chunks)}"
)

print(
    f"Existing chunks skipped: "
    f"{len(chunks) - len(new_chunks)}"
)


# ---------------------------------------------------------
# Generate embeddings only for new chunks (Batched)
# ---------------------------------------------------------

if new_chunks:

    # Extract all new chunk texts to embed in a single batch API call
    texts_to_embed = [
        chunk["text"]
        for chunk in new_chunks
    ]

    print(
        f"\nGenerating embeddings for "
        f"{len(new_chunks)} new chunks..."
    )

    embeddings = embedding_model.embed_documents(
        texts_to_embed
    )

    # Build Qdrant PointStruct objects pairing each UUID, vector, and payload
    points = []

    for chunk, embedding in zip(new_chunks, embeddings):

        chunk_id = chunk["metadata"]["chunk_id"]
        point_id = get_point_id(chunk_id)

        point = PointStruct(
            id=point_id,
            vector=embedding,
            payload={
                "text": chunk["text"],
                "metadata": chunk["metadata"]
            }
        )

        points.append(point)

        print(
            f"✓ Prepared: {chunk_id}"
        )

    # Upsert all new points into Qdrant in one operation
    qdrant_client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )

    print(
        f"\n✓ Stored {len(points)} new chunks in Qdrant."
    )


# ---------------------------------------------------------
# Final verification
# ---------------------------------------------------------

collection_info = qdrant_client.get_collection(
    COLLECTION_NAME
)

print("\n--- QDRANT VERIFICATION ---")

print(
    f"Collection: {COLLECTION_NAME}"
)

print(
    f"Stored vectors: "
    f"{collection_info.points_count}"
)

print(
    f"Vector dimension: "
    f"{collection_info.config.params.vectors.size}"
)

print("\n✓ Ingestion completed!")

qdrant_client.close()