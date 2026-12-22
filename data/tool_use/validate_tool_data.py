import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "raw" / "vector_tool_use.jsonl"

TOOLS = {
    "inspect_project": set(),
    "read_file": {"path"},
    "search_files": {"query"},
    "write_file": {"path", "content"},
}

VALID_CATEGORIES = {
    "coding",
    "engineering",
    "instruction",
    "conversation",
}


def parse_tool_call(content):
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        return None

    if not isinstance(data, dict):
        return None

    if set(data) != {"tool", "arguments"}:
        return None

    if not isinstance(data["tool"], str):
        return None

    if not isinstance(data["arguments"], dict):
        return None

    return data


def validate_example(item, number):
    errors = []

    if item.get("category") not in VALID_CATEGORIES:
        errors.append("Invalid category")

    messages = item.get("messages")

    if not isinstance(messages, list) or len(messages) < 2:
        return ["Missing or invalid messages"]

    if any(
        not isinstance(message, dict)
        or message.get("role") not in {"user", "assistant"}
        or not isinstance(message.get("content"), str)
        for message in messages
    ):
        errors.append("Invalid message structure")
        return errors

    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue

        call = parse_tool_call(message["content"])

        if call is None:
            continue

        tool = call["tool"]
        arguments = call["arguments"]

        if tool not in TOOLS:
            errors.append(f"Message {index}: unknown tool {tool}")
            continue

        expected = TOOLS[tool]

        if set(arguments) != expected:
            errors.append(
                f"Message {index}: invalid arguments for {tool}"
            )
            continue

        if not all(isinstance(value, str) for value in arguments.values()):
            errors.append(
                f"Message {index}: tool arguments must be strings"
            )
            continue

        if index + 1 >= len(messages):
            errors.append(f"Message {index}: missing tool result")
        elif messages[index + 1]["role"] != "user":
            errors.append(f"Message {index}: expected tool result next")
        elif not messages[index + 1]["content"].startswith("Tool result:"):
            errors.append(f"Message {index}: malformed tool result")

    return errors


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)

    total = 0
    failed = 0
    tool_calls = 0

    with DATA_FILE.open(encoding="utf-8") as file:
        for number, line in enumerate(file, 1):
            if not line.strip():
                continue

            total += 1

            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                print(f"Example {number}: invalid JSON")
                failed += 1
                continue

            errors = validate_example(item, number)

            for message in item.get("messages", []):
                if (
                    message.get("role") == "assistant"
                    and parse_tool_call(message.get("content", ""))
                ):
                    tool_calls += 1

            if errors:
                failed += 1
                for error in errors:
                    print(f"Example {number}: {error}")

    print("\n===== DATASET REPORT =====")
    print(f"Examples: {total}")
    print(f"Tool calls: {tool_calls}")
    print(f"Failed examples: {failed}")
    print(f"Valid examples: {total - failed}")

    if failed:
        raise SystemExit(1)

    print("Dataset validation passed.")


if __name__ == "__main__":
    main()
