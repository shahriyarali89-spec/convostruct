''' BM25 is a keyword-based retrieval method. It compares the words in the user's query with the words in
each conversation chunk and gives each chunk a relevance score.'''

import re
from pathlib import Path

from ingestion.day_parser import parse_days
from ingestion.chunker import chunk_conversation
from rank_bm25 import BM25Okapi


# LOAD AND CHUNK CONVERSATION

days = parse_days(
    str(Path(__file__).resolve().parent.parent / "data" / "conversation_30_days.txt")
)

chunks = chunk_conversation(days)

print(f"Total chunks: {len(chunks)}")

# STOPWORDS

# Stopwords are very common words that usually do not tell us much about the actual topic of a query.

# We remove these common words before BM25 retrieval.

STOPWORDS = {"a","an","and","are","as","at","be","by","for","from","had","has","have","how","i","in","is","it","of","on","or","that","the","this","to","was","what","when","where","which","who","with","why","will","would","you",
}

# TEXT TOKENIZATION

def tokenize(text):
    """
    Convert text into clean tokens for BM25.

    Example:

        "What happened with the inventory problem?"

    becomes:

        ["what", "happened", "with", "the", "inventory", "problem"]

    We use the SAME tokenizer for both:
        1. Documents
        2. User queries

    This is important because BM25 compares the terms
    in the query with the terms in the documents.
    """

    # Convert everything to lowercase.
    text = text.lower()

    # Remove punctuation.

    # \w keeps letters, numbers and underscores.
    # \s keeps whitespace.
    text = re.sub(r"[^\w\s]", "", text)

    # Split the cleaned text into individual words.
    tokens = text.split()

    # Remove common words that carry little information about the topic.
    tokens = [
        token
        for token in tokens
        if token not in STOPWORDS
    ]

    return tokens


# PREPARE DOCUMENTS FOR BM25

# BM25 needs a collection of documents to search through.

# In our project, each conversation chunk is one document.

# We already created 38 chunks during our chunking stage.
# So BM25 will search across these same 38 chunks.

# We only give BM25 the actual conversation text here.

documents = []

for chunk in chunks:
    documents.append(chunk["text"])


# TOKENIZE DOCUMENTS

# BM25 works with individual words (tokens), rather than complete strings.

tokenized_documents = [
    tokenize(document)
    for document in documents
]


# CREATE BM25 INDEX

# BM25Okapi builds the BM25 index from our 38 tokenized conversation chunks.
'''
# Internally, BM25 keeps track of things such as:
 1. Which words appear in each document
 2. How frequently a word appears in a document
 3. How common or rare a word is across all documents
 4. The length of each document
# This allows BM25 to calculate a relevance score when 
we later give it a query.'''

bm25 = BM25Okapi(tokenized_documents)


# BM25 RETRIEVAL FUNCTION

def bm25_search(query, k=10):

    # Convert the user's query into the same token format
    # that we used for the documents.
    ''' Example:
    
     "What happened with the inventory problem?" becomes approximately:    
      ["what", "happened", "with", "the", "inventory", "problem?"]    
     This is the same basic tokenization approach used for our documents.'''

    tokenized_query = tokenize(query)



    # CALCULATE BM25 SCORES

    # BM25 compares the query against ALL 38 documents.

    # It returns one score for every conversation chunk.

    # A higher score means BM25 considers that chunk more relevant to the query.

    scores = bm25.get_scores(tokenized_query)  # scores contains a score for every chunk.



    # RANK DOCUMENTS BY BM25 SCORE


    # We need to find which chunks have the highest BM25 scores.
    # We then sort those indexes according to their corresponding BM25 score.

    ranked_indices = sorted(
        range(len(scores)),          # range(len(scores)) gives us the indexes: [0, 1, 2, 3, ..., 37]
        key=lambda i: scores[i],
        reverse=True                 # reverse=True means highest score comes first.
    )[:k]                            # [:k] means we only keep the top k results.



    # BUILD RETRIEVAL RESULTS


    results = []

    for index in ranked_indices:

        # For each selected chunk, return:

        results.append({
            "score": scores[index],               # score    → BM25 relevance score
            "text": chunks[index]["text"],        # text     → actual conversation chunk
            "metadata": chunks[index]["metadata"] # metadata → day, date, chunk_id, etc.
        })                                        # We keep the metadata because later, when we implement RRF and reranking, we need to know exactly which conversation chunk was retrieved.

    return results


# TEST BM25


if __name__ == "__main__":

    query = "What happened on october 24?"

    results = bm25_search(query, k=10)

    print("\n========================================")
    print("BM25 QUERY")
    print("========================================")

    print(query)

    print("\n========================================")
    print("BM25 RESULTS")
    print("========================================")

    for i, result in enumerate(results, start=1):

        print(f"\n--- Result {i} ---")

        print(f"BM25 Score: {result['score']}")

        print("\nMetadata:")
        print(result["metadata"])

        print("\nChunk:")
        print(result["text"])

