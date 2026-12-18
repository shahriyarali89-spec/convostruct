import re


DAY_PATTERN = re.compile(
    r"^=== DAY (\d+) — (\d{4}-\d{2}-\d{2}) ===$"
)

MESSAGE_PATTERN = re.compile(
    r"^\[(\d{2}:\d{2})\]\s+([^:]+):\s+(.*)$"
)


def parse_days(file_path: str):
    """
    Parse the conversation file into a list of days.

    Each day contains:
    - day number
    - date
    - messages

    Each message contains:
    - time
    - speaker
    - text
    """

    with open(file_path, "r", encoding="utf-8") as file:
        lines = file.readlines()

    days = []
    current_day = None

    for line in lines:
        line = line.strip()

        # Ignore empty lines
        if not line:
            continue

        # Check for a day header
        day_match = DAY_PATTERN.match(line)

        if day_match:
            day_number = int(day_match.group(1))
            date = day_match.group(2)

            current_day = {
                "day": day_number,
                "date": date,
                "messages": []
            }

            days.append(current_day)
            continue

        # Check for a message
        message_match = MESSAGE_PATTERN.match(line)

        if message_match and current_day is not None:
            time = message_match.group(1)
            speaker = message_match.group(2).strip()
            text = message_match.group(3).strip()

            current_day["messages"].append({
                "time": time,
                "speaker": speaker,
                "text": text
            })

    return days
