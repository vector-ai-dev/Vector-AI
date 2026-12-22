import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parents[1]

TOKENIZER_PATH = ROOT / "core" / "tokenizer" / "vector_tokenizer.json"
INPUT_DIR = ROOT / "data" / "filtered"
OUTPUT_DIR = ROOT / "data" / "processed"

SPLITS = ("train", "validation")

REQUIRED_TOKENS = [
    "<|unk|>",
    "<|pad|>",
    "<|user|>",
    "<|assistant|>",
    "<|end_turn|>",
    "<|end_conversation|>",
]


def encode_split(tokenizer, split):
    source = INPUT_DIR / f"{split}.jsonl"

    if not source.exists():
        raise FileNotFoundError(source)

    all_tokens = []
    index = []
    categories = {}

    position = 0

    with source.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue

            item = json.loads(line)
            text = item.get("text")
            category = item.get("category", "unknown")

            if not isinstance(text, str) or not text:
                raise ValueError(
                    f"Invalid text in {source.name}:{line_number}"
                )

            encoded = tokenizer.encode(text)
            ids = encoded.ids

            if not ids:
                raise ValueError(
                    f"Empty token sequence at line {line_number}"
                )

            index.append((position, len(ids)))
            all_tokens.extend(ids)
            position += len(ids)

            categories[category] = categories.get(category, 0) + 1

    if not index:
        raise RuntimeError(f"No examples found in {source}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    token_path = OUTPUT_DIR / f"{split}.bin"
    index_path = OUTPUT_DIR / f"{split}.idx"

    np.asarray(all_tokens, dtype=np.uint32).tofile(token_path)
    np.asarray(index, dtype=np.uint64).tofile(index_path)

    return {
        "tokens": len(all_tokens),
        "examples": len(index),
        "categories": categories,
        "token_file": token_path.name,
        "index_file": index_path.name,
    }


def main():
    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(
            "Tokenizer is missing. Train it first."
        )

    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))

    vocab_size = tokenizer.get_vocab_size()
    special_ids = {}

    for token in REQUIRED_TOKENS:
        token_id = tokenizer.token_to_id(token)

        if token_id is None:
            raise RuntimeError(f"Missing special token: {token}")

        special_ids[token] = token_id

    results = {}

    for split in SPLITS:
        results[split] = encode_split(tokenizer, split)

    manifest = {
        "format": "conversation-indexed-token-stream-v1",
        "vocab_size": vocab_size,
        "pad_token_id": special_ids["<|pad|>"],
        "special_token_ids": special_ids,
        "dtype": "uint32",
        "splits": results,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    (OUTPUT_DIR / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\n===== ENCODING REPORT =====")
    print(f"Vocabulary size: {vocab_size}")

    for split, result in results.items():
        print(f"\n{split}:")
        print(f"  Conversations: {result['examples']}")
        print(f"  Tokens: {result['tokens']:,}")
        print(f"  Categories: {result['categories']}")

    print("\nEncoded dataset successfully.")


if __name__ == "__main__":
    main()
