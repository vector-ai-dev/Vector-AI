import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


ROOT = Path(__file__).resolve().parents[2]

TRAIN_FILE = ROOT / "data" / "filtered" / "train.jsonl"
OUTPUT_DIR = ROOT / "core" / "tokenizer"
OUTPUT_FILE = OUTPUT_DIR / "vector_tokenizer.json"
MANIFEST_FILE = OUTPUT_DIR / "tokenizer_manifest.json"

VOCAB_SIZE = 8000

SPECIAL_TOKENS = [
    "<|unk|>",
    "<|pad|>",
    "<|user|>",
    "<|assistant|>",
    "<|system|>",
    "<|end_turn|>",
    "<|end_conversation|>",
    "<|tool_call|>",
    "<|tool_result|>",
]


def load_training_text():
    if not TRAIN_FILE.exists():
        raise FileNotFoundError(TRAIN_FILE)

    texts = []

    with TRAIN_FILE.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            item = json.loads(line)
            text = item.get("text")

            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"Invalid training text at line {line_number}"
                )

            texts.append(text)

    if not texts:
        raise RuntimeError("No training conversations found.")

    return texts


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    texts = load_training_text()

    tokenizer = Tokenizer(
        models.BPE(unk_token="<|unk|>")
    )

    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False
    )
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    tokenizer.train_from_iterator(texts, trainer=trainer)
    tokenizer.save(str(OUTPUT_FILE))

    actual_vocab_size = tokenizer.get_vocab_size()
    token_ids = {
        token: tokenizer.token_to_id(token)
        for token in SPECIAL_TOKENS
    }

    if any(value is None for value in token_ids.values()):
        raise RuntimeError("A required special token is missing.")

    manifest = {
        "requested_vocab_size": VOCAB_SIZE,
        "actual_vocab_size": actual_vocab_size,
        "training_file": str(TRAIN_FILE.relative_to(ROOT)),
        "validation_used": False,
        "special_token_ids": token_ids,
        "tokenizer_type": "byte-level-bpe",
    }

    MANIFEST_FILE.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print(f"Tokenizer saved: {OUTPUT_FILE}")
    print(f"Actual vocabulary size: {actual_vocab_size}")

    for token, token_id in token_ids.items():
        print(f"  {token}: {token_id}")

    # Verify special-token and code round trips.
    samples = [
        "<|user|>\nWrite a Python function.\n<|end_turn|>",
        "<|assistant|>\ndef add(a, b):\n    return a + b\n<|end_turn|>",
        "<|end_conversation|>",
    ]

    for sample in samples:
        encoded = tokenizer.encode(sample)
        decoded = tokenizer.decode(
            encoded.ids,
            skip_special_tokens=False,
        )

        if decoded != sample:
            raise RuntimeError(
                f"Tokenizer round-trip failed:\n{sample!r}\n{decoded!r}"
            )

    print("Tokenizer round-trip tests passed.")


if __name__ == "__main__":
    main()
