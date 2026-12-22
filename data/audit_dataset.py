import json
import hashlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

CATEGORIES = {
    "coding",
    "engineering",
    "instruction",
    "conversation",
}

TOOLS = {
    "inspect_project": set(),
    "read_file": {"path"},
    "search_files": {"query"},
    "write_file": {"path", "content"},
}

counts = Counter()
characters = Counter()
seen = set()
errors = []
tool_calls = Counter()
code_examples = 0
total = 0


def validate(item, filename, line_number):
    global code_examples

    location = f"{filename}:{line_number}"

    if not isinstance(item, dict):
        errors.append(f"{location}: record is not an object")
        return

    category = item.get("category")
    messages = item.get("messages")

    if category not in CATEGORIES:
        errors.append(f"{location}: invalid category {category!r}")
        return

    if not isinstance(messages, list) or not messages:
        errors.append(f"{location}: missing messages list")
        return

    roles = []
    content_list = []

    for message in messages:
        if not isinstance(message, dict):
            errors.append(f"{location}: invalid message object")
            return

        role = message.get("role")
        content = message.get("content")

        aliases = {
            "human": "user",
            "gpt": "assistant",
            "bot": "assistant",
        }
        role = aliases.get(role, role)

        if role not in {"user", "assistant", "system"}:
            errors.append(f"{location}: invalid role {role!r}")
            return

        if not isinstance(content, str) or not content.strip():
            errors.append(f"{location}: empty or invalid message")
            return

        roles.append(role)
        content_list.append(content)

    if "user" not in roles or "assistant" not in roles:
        errors.append(f"{location}: missing user or assistant message")
        return

    if roles[-1] != "assistant":
        errors.append(f"{location}: conversation does not end with assistant")
        return

    normalized = {
        "category": category,
        "messages": [
            {"role": role, "content": content}
            for role, content in zip(roles, content_list)
        ],
    }

    digest = hashlib.sha256(
        json.dumps(normalized, sort_keys=True).encode()
    ).hexdigest()

    if digest in seen:
        errors.append(f"{location}: duplicate conversation")
        return

    seen.add(digest)

    counts[category] += 1
    characters[category] += sum(map(len, content_list))

    if any("```" in content for content in content_list):
        code_examples += 1

    for i, (role, content) in enumerate(zip(roles, content_list)):
        if role != "assistant":
            continue

        try:
            request = json.loads(content)
        except (json.JSONDecodeError, ValueError):
            continue

        if not isinstance(request, dict) or "tool" not in request:
            continue

        name = request.get("tool")
        arguments = request.get("arguments")

        if name not in TOOLS:
            errors.append(f"{location}: unknown tool {name!r}")
            continue

        if not isinstance(arguments, dict):
            errors.append(f"{location}: tool arguments must be an object")
            continue

        if set(arguments) != TOOLS[name]:
            errors.append(f"{location}: invalid arguments for {name}")
            continue

        if i + 1 >= len(roles) or roles[i + 1] != "user":
            errors.append(f"{location}: tool call has no following result")
            continue

        if not content_list[i + 1].startswith("Tool result:"):
            errors.append(f"{location}: missing Tool result message")
            continue

        tool_calls[name] += 1


def main():
    global total

    files = sorted(RAW_DIR.glob("*.jsonl"))

    if not files:
        raise SystemExit("No raw JSONL datasets found.")

    for path in files:
        print(f"Auditing {path.name}")

        with path.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, 1):
                if not line.strip():
                    continue

                total += 1

                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    errors.append(
                        f"{path.name}:{line_number}: invalid JSON"
                    )
                    continue

                validate(item, path.name, line_number)

    print("\n===== DATASET AUDIT =====")
    print(f"Records inspected: {total}")
    print(f"Valid unique conversations: {sum(counts.values())}")

    for category in sorted(CATEGORIES):
        print(
            f"{category}: {counts[category]} conversations, "
            f"{characters[category]:,} characters"
        )

    print(f"\nCode-marked conversations: {code_examples}")
    print(f"Tool calls: {sum(tool_calls.values())}")

    for tool, count in sorted(tool_calls.items()):
        print(f"  {tool}: {count}")

    print(f"\nErrors: {len(errors)}")

    for error in errors[:30]:
        print("  ERROR:", error)

    if len(errors) > 30:
        print(f"  ... and {len(errors) - 30} more")

    if not sum(counts.values()) or errors:
        raise SystemExit("\nAudit failed.")

    print("\nAudit passed.")


if __name__ == "__main__":
    main()
