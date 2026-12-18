from collections import defaultdict

from retrieval.bm25 import bm25_search
from retrieval.vector_search import vector_search


def reciprocal_rank_fusion(
    query,
    top_k=10,
    k=60,
):
    """
    Perform hybrid retrieval using BM25 and vector search,
    then combine the results using Reciprocal Rank Fusion (RRF).

    Parameters
    ----------
    query : str
        User's search query.

    top_k : int
        Number of results retrieved from BM25 and vector search.

    k : int
        RRF constant. Default is 60.

    Returns
    -------
    list
        Results ranked by RRF score.
    """

    # -------------------------
    # BM25 RETRIEVAL
    # -------------------------

    bm25_results = bm25_search(
        query,
        k=top_k
    )

    # -------------------------
    # VECTOR RETRIEVAL
    # -------------------------

    vector_results = vector_search(
        query,
        top_k=top_k
    )

    # -------------------------
    # RRF SCORES
    # -------------------------

    rrf_scores = defaultdict(float)
    documents = {}

    # BM25 results
    for rank, result in enumerate(bm25_results, start=1):

        chunk_id = result["metadata"]["chunk_id"]

        rrf_scores[chunk_id] += 1 / (k + rank)

        documents[chunk_id] = {
            "chunk_id": chunk_id,
            "text": result["text"],
            "metadata": result["metadata"],
            "bm25_rank": rank,
            "bm25_score": result["score"],
        }

    # Vector results
    for rank, result in enumerate(vector_results, start=1):

        chunk_id = result["chunk_id"]

        rrf_scores[chunk_id] += 1 / (k + rank)

        if chunk_id in documents:

            documents[chunk_id]["vector_rank"] = rank
            documents[chunk_id]["vector_score"] = result["score"]

        else:

            documents[chunk_id] = {
                "chunk_id": chunk_id,
                "text": result["text"],
                "metadata": result["metadata"],
                "vector_rank": rank,
                "vector_score": result["score"],
            }

    # -------------------------
    # BUILD FUSED RESULTS
    # -------------------------

    fused_results = []

    for chunk_id, rrf_score in rrf_scores.items():

        result = documents[chunk_id].copy()

        result["rrf_score"] = rrf_score

        # If a chunk appeared in only one
        # retrieval method
        result.setdefault("bm25_rank", None)
        result.setdefault("bm25_score", None)
        result.setdefault("vector_rank", None)
        result.setdefault("vector_score", None)

        fused_results.append(result)

    # -------------------------
    # SORT BY RRF SCORE
    # -------------------------

    fused_results.sort(
        key=lambda x: x["rrf_score"],
        reverse=True
    )

    # -------------------------
    # ASSIGN FINAL RANK
    # -------------------------

    for rank, result in enumerate(fused_results, start=1):
        result["rank"] = rank

    return fused_results


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    query = "What happened on october 24?"

    rrf_results = reciprocal_rank_fusion(
        query,
        top_k=10
    )

    print("\n========================================")
    print("RRF RESULTS")
    print("========================================")

    for result in rrf_results:

        print(f"\n--- Rank {result['rank']} ---")

        print(f"Chunk ID: {result['chunk_id']}")

        print(f"RRF Score: {result['rrf_score']:.6f}")

        print(f"BM25 Rank: {result['bm25_rank']}")
        print(f"BM25 Score: {result['bm25_score']}")

        print(f"Vector Rank: {result['vector_rank']}")
        print(f"Vector Score: {result['vector_score']}")

        print(f"Day: {result['metadata'].get('day')}")
        print(f"Date: {result['metadata'].get('date')}")

        print(f"Text:\n{result['text']}")

