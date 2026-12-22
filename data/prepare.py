import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
ACQUIRED_DIR = ROOT / "data" / "acquired"
OUTPUT_DIR = ROOT / "data" / "filtered"

SEED = 42
VALIDATION_RATIO = 0.02
MIN_CHARS = 20
MAX_CHARS = 200_000

VALID_CATEGORIES = {
    "coding",
    "engineering",
    "instruction",
    "conversation",
}

ROLE_ALIASES = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "bot": "assistant",
    "assistant": "assistant",
    "system": "system",
}

VALID_LANGUAGES = {"Python", "JavaScript", "TypeScript"}
VALID_LICENSES = {"mit", "isc"}


def normalize_conversation(item):
    category = item.get("category", "conversation")

    if category not in VALID_CATEGORIES:
        return None

    messages = item.get("messages")

    if not isinstance(messages, list) or not messages:
        return None

    serialized = []

    for message in messages:
        if not isinstance(message, dict):
            return None

        role = ROLE_ALIASES.get(message.get("role"))
        content = message.get("content")

        if role is None or not isinstance(content, str):
            return None

        if not content.strip():
            continue

        serialized.append(
            f"<|{role}|>\n{content}\n<|end_turn|>"
        )

    if not any(x.startswith("<|user|>") for x in serialized):
        return None

    if not any(x.startswith("<|assistant|>") for x in serialized):
        return None

    text = "\n".join(serialized) + "\n<|end_conversation|>"

    if len(text) < MIN_CHARS or len(text) > MAX_CHARS:
        return None

    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()

    return {
        "category": category,
        "text": text,
        "hash": digest,
        "split_group": digest,
        "source_type": "conversation",
    }


def normalize_code(item):
    code = item.get("text")
    provenance = item.get("provenance")

    if not isinstance(code, str) or not isinstance(provenance, dict):
        return None

    language = provenance.get("language")
    license_name = provenance.get("license")

    if language not in VALID_LANGUAGES:
        return None

    if license_name not in VALID_LICENSES:
        return None

    if len(code) < MIN_CHARS or len(code) > MAX_CHARS:
        return None

    if "\x00" in code:
        return None

    # Code-only examples teach source-code continuation.
    # Preserve the original source formatting.
    text = (
        "<|assistant|>\n"
        + code
        + "\n<|end_turn|>\n<|end_conversation|>"
    )

    digest = hashlib.sha256(code.encode("utf-8")).hexdigest()

    repository = provenance.get("repository")

    return {
        "category": "coding",
        "text": text,
        "hash": digest,
        "split_group": (
            f"repository:{repository}"
            if repository
            else f"file:{digest}"
        ),
        "source_type": "code",
        "language": language,
    }


def load_examples():
    examples = []
    seen = set()
    rejected = Counter()

    sources = sorted(RAW_DIR.glob("*.jsonl"))

    acquired_file = ACQUIRED_DIR / "codeparrot_mit_isc.jsonl"

    if acquired_file.exists():
        sources.append(acquired_file)

    for source in sources:
        print(f"Reading {source.relative_to(ROOT)}")

        with source.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, 1):
                if not line.strip():
                    continue

                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    rejected["malformed_json"] += 1
                    continue

                if not isinstance(item, dict):
                    rejected["invalid_record"] += 1
                    continue

                if isinstance(item.get("messages"), list):
                    example = normalize_conversation(item)
                elif isinstance(item.get("text"), str):
                    example = normalize_code(item)
                else:
                    rejected["unsupported_format"] += 1
                    continue

                if example is None:
                    rejected["invalid_example"] += 1
                    continue

                if example["hash"] in seen:
                    rejected["duplicate"] += 1
                    continue

                seen.add(example["hash"])
                examples.append(example)

    return examples, rejected


def split_examples(examples):
    grouped = defaultdict(lambda: defaultdict(list))

    for example in examples:
        grouped[example["category"]][example["split_group"]].append(example)

    train = []
    validation = []
    rng = random.Random(SEED)

    for category, groups in sorted(grouped.items()):
        group_ids = list(groups)
        rng.shuffle(group_ids)

        if len(group_ids) >= 2:
            val_count = max(
                1,
                round(len(group_ids) * VALIDATION_RATIO),
            )
            val_count = min(val_count, len(group_ids) - 1)
        else:
            val_count = 0

        validation_groups = set(group_ids[:val_count])

        for group_id, items in groups.items():
            if group_id in validation_groups:
                validation.extend(items)
            else:
                train.extend(items)

    rng.shuffle(train)
    rng.shuffle(validation)

    return train, validation


def write_jsonl(path, examples):
    with path.open("w", encoding="utf-8") as file:
        for example in examples:
            file.write(
                json.dumps(
                    {
                        "category": example["category"],
                        "text": example["text"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def report(name, examples):
    print(f"\n{name}: {len(examples):,} examples")

    categories = Counter(x["category"] for x in examples)
    sources = Counter(x["source_type"] for x in examples)
    languages = Counter(
        x["language"]
        for x in examples
        if x.get("language")
    )

    for category, count in sorted(categories.items()):
        print(f"  {category}: {count:,}")

    print("  Sources:", dict(sources))

    if languages:
        print("  Languages:", dict(languages))


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading conversations and acquired code...")

    examples, rejected = load_examples()

    if len(examples) < 2:
        raise RuntimeError("Not enough valid training examples.")

    train, validation = split_examples(examples)

    if not train:
        raise RuntimeError("Training split is empty.")

    write_jsonl(OUTPUT_DIR / "train.jsonl", train)
    write_jsonl(OUTPUT_DIR / "validation.jsonl", validation)

    report("Training", train)
    report("Validation", validation)

    manifest = {
        "seed": SEED,
        "validation_ratio": VALIDATION_RATIO,
        "format": "mixed-code-conversation-v3",
        "code_format": "assistant-code-continuation",
        "grouped_repository_split": True,
        "train_examples": len(train),
        "validation_examples": len(validation),
        "train_categories": dict(
            Counter(x["category"] for x in train)
        ),
        "validation_categories": dict(
            Counter(x["category"] for x in validation)
        ),
        "train_sources": dict(
            Counter(x["source_type"] for x in train)
        ),
        "validation_sources": dict(
            Counter(x["source_type"] for x in validation)
        ),
        "rejected": dict(rejected),
    }

    (OUTPUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\n===== PREPARATION COMPLETE =====")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
