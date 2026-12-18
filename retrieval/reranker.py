from sentence_transformers import CrossEncoder

from retrieval.rrf import reciprocal_rank_fusion


# ------------------------------------------------------------
# RERANKER MODEL
# ------------------------------------------------------------

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

reranker_model = CrossEncoder(
    MODEL_NAME,
    max_length=512
)


# ------------------------------------------------------------
# RERANK
# ------------------------------------------------------------

def rerank(
    query,
    retrieval_top_k=10,
    top_k=6,
):
    """
    Perform hybrid retrieval using RRF and then rerank
    the RRF results using a cross-encoder.

    Parameters
    ----------
    query : str
        User's search query.

    retrieval_top_k : int
    Number of results retrieved from each retrieval method
    (BM25 and vector search).
    top_k : int
        Number of final reranked results to return.

    Returns
    -------
    list
        Final reranked results.
    """

    # --------------------------------------------------------
    # Step 1: Get RRF results
    # --------------------------------------------------------

    rrf_results = reciprocal_rank_fusion(
        query,
        top_k=retrieval_top_k
    )

    if not rrf_results:
        return []

    # --------------------------------------------------------
    # Step 2: Create (query, document) pairs
    # --------------------------------------------------------

    pairs = [
        (query, document["text"])
        for document in rrf_results
    ]

    # --------------------------------------------------------
    # Step 3: Get relevance scores from cross-encoder
    # --------------------------------------------------------

    scores = reranker_model.predict(pairs)

    # --------------------------------------------------------
    # Step 4: Attach reranker score
    # --------------------------------------------------------

    reranked_results = []

    for document, score in zip(rrf_results, scores):

        result = document.copy()

        result["reranker_score"] = float(score)

        reranked_results.append(result)

    # --------------------------------------------------------
    # Step 5: Sort by reranker score
    # --------------------------------------------------------

    reranked_results.sort(
        key=lambda x: x["reranker_score"],
        reverse=True
    )

    # --------------------------------------------------------
    # Step 6: Keep only Top K
    # --------------------------------------------------------

    reranked_results = reranked_results[:top_k]

    # --------------------------------------------------------
    # Step 7: Assign final reranker rank
    # --------------------------------------------------------

    for rank, result in enumerate(
        reranked_results,
        start=1
    ):
        result["reranker_rank"] = rank

    return reranked_results


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    query = "What happened on 24 october and at what time this day starts?"

    # Complete retrieval + reranking pipeline
    final_results = rerank(
        query,
        retrieval_top_k=10,
        top_k=6
    )

    print("\n========================================")
    print("RERANKER RESULTS")
    print("========================================")

    for result in final_results:

        print(
            f"\n--- Reranker Rank "
            f"{result['reranker_rank']} ---"
        )

        print(
            f"Chunk ID: "
            f"{result['chunk_id']}"
        )

        print(
            f"Reranker Score: "
            f"{result['reranker_score']:.6f}"
        )

        print(
            f"RRF Rank: "
            f"{result['rank']}"
        )

        print(
            f"RRF Score: "
            f"{result['rrf_score']:.6f}"
        )

        print(
            f"BM25 Rank: "
            f"{result['bm25_rank']}"
        )

        print(
            f"Vector Rank: "
            f"{result['vector_rank']}"
        )

        print(
            f"Day: "
            f"{result['metadata'].get('day')}"
        )

        print(
            f"Date: "
            f"{result['metadata'].get('date')}"
        )

        print(
            f"Text:\n"
            f"{result['text']}"
        )
