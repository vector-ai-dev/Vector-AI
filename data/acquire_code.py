import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_url, list_repo_files


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "acquired"

OUTPUT_FILE = OUTPUT_DIR / "codeparrot_mit_isc.jsonl"
MANIFEST_FILE = OUTPUT_DIR / "codeparrot_manifest.json"

MAX_FILES = int(os.environ.get("VECTOR_MAX_CODE_FILES", "100000"))
MIN_BYTES = 100
MAX_BYTES = 50_000

LANGUAGES = ["Python", "JavaScript", "TypeScript"]
ALLOWED_LICENSES = ["mit", "isc"]

DATASET_ID = "codeparrot/github-code"
DATASET_URL = "https://huggingface.co/datasets/codeparrot/github-code"

EXTENSIONS = {
    ".py": "Python",
    ".js": "JavaScript",
    ".ts": "TypeScript",
    ".tsx": "TypeScript",
}


def main():
    if MAX_FILES < 1:
        raise ValueError("VECTOR_MAX_CODE_FILES must be at least 1.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"{OUTPUT_FILE} already exists. "
            "Move or rename it before starting a new acquisition."
        )

    print("Finding Parquet shards on Hugging Face...")

    files = list_repo_files(
        repo_id=DATASET_ID,
        repo_type="dataset",
    )

    parquet_files = sorted(
        name for name in files
        if name.startswith("data/") and name.endswith(".parquet")
    )

    if not parquet_files:
        raise RuntimeError("No Parquet shards found.")

    parquet_urls = [
        hf_hub_url(
            repo_id=DATASET_ID,
            filename=name,
            repo_type="dataset",
        )
        for name in parquet_files
    ]

    print(f"Found {len(parquet_urls):,} Parquet shards.")
    print("Starting streaming acquisition...")
    print("Languages:", LANGUAGES)
    print("Allowed licenses:", ALLOWED_LICENSES)
    print(f"Maximum accepted files: {MAX_FILES:,}")

    dataset = load_dataset(
        "parquet",
        data_files={"train": parquet_urls},
        split="train",
        streaming=True,
    )

    seen = set()
    language_counts = Counter()
    license_counts = Counter()
    rejected = Counter()

    accepted = 0
    scanned = 0

    with OUTPUT_FILE.open("w", encoding="utf-8") as output:
        for record in dataset:
            if accepted >= MAX_FILES:
                break

            scanned += 1

            code = record.get("content", record.get("code"))
            path = record.get("path", "")
            license_name = record.get("license")
            language = next(
                (
                    lang for ext, lang in EXTENSIONS.items()
                    if path.endswith(ext)
                ),
                None,
            )

            if not isinstance(code, str):
                rejected["invalid_code"] += 1
                continue

            if language not in LANGUAGES:
                rejected["language"] += 1
                continue

            if license_name not in ALLOWED_LICENSES:
                rejected["license"] += 1
                continue

            encoded = code.encode("utf-8")

            if len(encoded) < MIN_BYTES or len(encoded) > MAX_BYTES:
                rejected["size"] += 1
                continue

            if "\x00" in code:
                rejected["binary"] += 1
                continue

            digest = hashlib.sha256(encoded).hexdigest()

            if digest in seen:
                rejected["duplicate"] += 1
                continue

            seen.add(digest)

            item = {
                "category": "coding",
                "text": code,
                "provenance": {
                    "dataset": DATASET_ID,
                    "dataset_url": DATASET_URL,
                    "repository": record.get("repo_name"),
                    "path": path,
                    "language": language,
                    "license": license_name,
                    "content_sha256": digest,
                    "retrieved_at": datetime.now(
                        timezone.utc
                    ).isoformat(),
                },
            }

            output.write(json.dumps(item, ensure_ascii=False) + "\n")
            output.flush()

            accepted += 1
            language_counts[language] += 1
            license_counts[license_name] += 1

            if accepted % 500 == 0:
                print(
                    f"Accepted {accepted:,}/{MAX_FILES:,} "
                    f"| Scanned {scanned:,}"
                )

    manifest = {
        "dataset": DATASET_ID,
        "dataset_url": DATASET_URL,
        "source_format": "parquet",
        "parquet_shards_available": len(parquet_urls),
        "license_filter": ALLOWED_LICENSES,
        "languages": LANGUAGES,
        "maximum_files": MAX_FILES,
        "accepted_files": accepted,
        "scanned_records": scanned,
        "language_counts": dict(language_counts),
        "license_counts": dict(license_counts),
        "rejected": dict(rejected),
        "output": str(OUTPUT_FILE.relative_to(ROOT)),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    MANIFEST_FILE.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\n===== ACQUISITION COMPLETE =====")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
