import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "vector_training_bundle.zip"

FILES = [
    "core/__init__.py",
    "core/config.py",
    "core/model.py",
    "core/tokenizer/__init__.py",
    "core/tokenizer/train_tokenizer.py",
    "core/training/__init__.py",
    "core/training/train.py",
    "data/encode_dataset.py",
    "data/filtered/train.jsonl",
    "data/filtered/validation.jsonl",
    "requirements.txt",
]

missing = [
    name for name in FILES
    if not (ROOT / name).is_file()
]

if missing:
    print("Cannot create bundle. Missing files:")
    for name in missing:
        print(" -", name)
    raise SystemExit(1)

with zipfile.ZipFile(OUTPUT, "w", zipfile.ZIP_DEFLATED) as archive:
    for name in FILES:
        archive.write(ROOT / name, name)

print(f"Training bundle created: {OUTPUT}")
print(f"Size: {OUTPUT.stat().st_size / 1024 / 1024:.2f} MB")
print("No Git history or checkpoints included.")
