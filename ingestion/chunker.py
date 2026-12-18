"""
Purpose: Convert parsed conversation days into smaller, context-enriched chunks.

Chunking rules:
    - Target size: approximately 1200 characters
    - Never split a message in the middle
    - Never cross from one day into another
    - Keep 2 messages of overlap between consecutive chunks
    - Prepend a day/date header ([Day XX | YYYY-MM-DD | Month DD, YYYY]) and keep
      message timestamps ([HH:MM]) so BM25, Vector Search, Reranker, and LLM
      all have full temporal awareness
    - Preserve day, date, and chunk_id as metadata
"""

from datetime import datetime
from pathlib import Path

from ingestion.day_parser import parse_days

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

# Target character limit per chunk. A chunk may be slightly shorter
# than this threshold because complete messages are never cut mid-line.
TARGET_CHUNK_SIZE = 1280

# Number of messages repeated at the start of the next chunk to preserve
# conversational continuity across chunk boundaries within the same day.
OVERLAP_MESSAGES = 2


# ---------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------

def format_human_date(iso_date: str) -> str:
    """
    Convert an ISO date string into a human-readable format.

    Example:
        "2026-10-05" -> "October 5, 2026"

    Including both ISO and human-readable dates in the chunk header allows
    exact keyword search (BM25) and semantic search to match queries like
    "October 5" as well as "2026-10-05".
    """
    dt = datetime.strptime(iso_date, "%Y-%m-%d")
    return dt.strftime("%B %d, %Y").replace(" 0", " ")


def format_message(message: dict) -> str:
    """
    Format a single parsed message dictionary into a timestamped line.

    Input:
        {
            "time": "09:00",
            "speaker": "Josh",
            "text": "Good morning everyone."
        }

    Output:
        "[09:00] Josh: Good morning everyone."
    """
    return f"[{message['time']}] {message['speaker']}: {message['text']}"


# ---------------------------------------------------------
# Chunk a Single Day
# ---------------------------------------------------------

def chunk_day(day: dict) -> list[dict]:
    """
    Split a single day's messages into overlapping chunks.

    Because this function operates on one day dictionary at a time, chunks
    are strictly isolated to a single day and never cross day boundaries.
    """
    day_number = day["day"]
    date = day["date"]
    human_date = format_human_date(date)
    messages = day["messages"]

    # Contextual header prepended to every chunk in this day
    header = f"[Day {day_number:02d} | {date} | {human_date}]"

    chunks = []
    start_index = 0
    chunk_number = 1

    while start_index < len(messages):
        current_messages = []
        # Account for the header length when tracking total chunk characters
        current_length = len(header)
        index = start_index

        # Greedily add complete messages until adding the next message would
        # exceed TARGET_CHUNK_SIZE
        while index < len(messages):
            formatted_message = format_message(messages[index])

            # +1 accounts for the newline separator before each message
            new_length = current_length + 1 + len(formatted_message)

            # Stop before exceeding the target size, provided at least one
            # message is already in the chunk
            if current_messages and new_length > TARGET_CHUNK_SIZE:
                break

            current_messages.append(formatted_message)
            current_length = new_length
            index += 1

        # Combine the day/date header with the formatted messages
        chunk_text = f"{header}\n" + "\n".join(current_messages)

        # Build a zero-padded unique identifier (e.g., "day_01_chunk_01")
        chunk_id = f"day_{day_number:02d}_chunk_{chunk_number:02d}"

        chunks.append({
            "text": chunk_text,
            "metadata": {
                "day": day_number,
                "date": date,
                "chunk_id": chunk_id,
            },
        })

        # Stop if we have consumed the last message of the day
        if index >= len(messages):
            break

        # Step backward by OVERLAP_MESSAGES so consecutive chunks share context.
        # max(start_index + 1, ...) guarantees forward progress even if a single
        # message exceeds TARGET_CHUNK_SIZE.
        start_index = max(start_index + 1, index - OVERLAP_MESSAGES)
        chunk_number += 1

    return chunks


# ---------------------------------------------------------
# Chunk the Complete Conversation
# ---------------------------------------------------------

def chunk_conversation(days: list[dict]) -> list[dict]:
    """
    Iterate through all parsed days and return a flat list of all chunks.
    """
    all_chunks = []

    for day in days:
        day_chunks = chunk_day(day)
        all_chunks.extend(day_chunks)

    return all_chunks


# ---------------------------------------------------------
# Print Chunk Statistics
# ---------------------------------------------------------

def print_chunk_statistics(chunks: list[dict]) -> None:
    """
    Print chunk count and character lengths for debugging and verification.
    """
    print(f"Total chunks: {len(chunks)}")
    print("\n--- CHUNK STATISTICS ---")

    for chunk in chunks:
        metadata = chunk["metadata"]
        print(
            f"{metadata['chunk_id']} | "
            f"Date: {metadata['date']} | "
            f"Characters: {len(chunk['text'])}"
        )


# ---------------------------------------------------------
# Verification & Inspection
# ---------------------------------------------------------

if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parent.parent
    file_path = BASE_DIR / "data" / "conversation_30_days.txt"

    # 1. Parse raw conversation into days
    days = parse_days(str(file_path))
    total_days = len(days)
    total_messages = sum(len(day["messages"]) for day in days)

    # 2. Generate chunks across all days
    chunks = chunk_conversation(days)
    total_chunks = len(chunks)

    # 3. Verify expected dataset counts
    print("--- DATASET & CHUNKING VERIFICATION ---")
    print(f"Total days     : {total_days} (Expected: 30)")
    print(f"Total messages : {total_messages} (Expected: 363)")
    print(f"Total chunks   : {total_chunks} (Expected: 38)")

    assert total_days == 30, f"Expected 30 days, got {total_days}"
    assert total_messages == 363, f"Expected 363 messages, got {total_messages}"
    assert total_chunks == 38, f"Expected 38 chunks, got {total_chunks}"
    print("✓ All counts verified successfully!")

    # 4. Display the first chunk for inspection
    print("\n--- FIRST CHUNK INSPECTION ---")
    print("Metadata:")
    print(chunks[0]["metadata"])
    print("\nText:")
    print(chunks[0]["text"])
