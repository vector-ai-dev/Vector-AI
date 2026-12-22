import json
import math
import os
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from core.config import VECTORConfig
from core.model import VECTOR


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
CHECKPOINT_DIR = Path(os.environ.get("VECTOR_CHECKPOINT_DIR", ROOT / "checkpoints"))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42

EVAL_INTERVAL = 100
SAVE_INTERVAL = 500
EVAL_BATCHES = 30


class ConversationDataset(Dataset):
    def __init__(self, split, block_size, random_crop):
        token_path = DATA_DIR / f"{split}.bin"
        index_path = DATA_DIR / f"{split}.idx"

        if not token_path.exists() or not index_path.exists():
            raise FileNotFoundError(
                f"Missing encoded files for {split}."
            )

        self.tokens = np.memmap(
            token_path,
            dtype=np.uint32,
            mode="r",
        )

        self.index = np.fromfile(
            index_path,
            dtype=np.uint64,
        ).reshape(-1, 2)

        self.block_size = block_size
        self.random_crop = random_crop

        if len(self.index) == 0:
            raise ValueError(f"{split} dataset is empty.")

        if np.any(self.index[:, 0] + self.index[:, 1] > len(self.tokens)):
            raise ValueError(f"Invalid index boundaries in {split}.")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, item):
        start, length = map(int, self.index[item])

        if length < 2:
            raise ValueError("Conversation has fewer than two tokens.")

        if length > self.block_size + 1:
            maximum = length - self.block_size - 1

            if self.random_crop:
                offset = random.randint(0, maximum)
            else:
                offset = maximum // 2

            start += offset
            length = self.block_size + 1

        sequence = np.asarray(
            self.tokens[start:start + length],
            dtype=np.int64,
        ).copy()

        sequence = torch.from_numpy(sequence)

        return sequence[:-1], sequence[1:]


def make_collate(pad_id):
    def collate(batch):
        max_length = max(len(x) for x, _ in batch)

        inputs = torch.full(
            (len(batch), max_length),
            pad_id,
            dtype=torch.long,
        )

        targets = torch.full(
            (len(batch), max_length),
            -100,
            dtype=torch.long,
        )

        for i, (x, y) in enumerate(batch):
            inputs[i, :len(x)] = x
            targets[i, :len(y)] = y

        return inputs, targets

    return collate


def learning_rate(step, config):
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / max(
            1, config.warmup_steps
        )

    progress = min(
        1.0,
        (step - config.warmup_steps) /
        max(1, config.max_steps - config.warmup_steps),
    )

    coefficient = 0.5 * (1.0 + math.cos(math.pi * progress))

    return config.min_learning_rate + coefficient * (
        config.learning_rate - config.min_learning_rate
    )


def save_checkpoint(
    path,
    model,
    optimizer,
    scaler,
    step,
    best_val,
    config,
    data_manifest,
):
    temporary = path.with_suffix(path.suffix + ".tmp")

    checkpoint = {
        "step": step,
        "best_val": best_val,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "config": asdict(config),
        "data_manifest": data_manifest,
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
    }

    if DEVICE == "cuda":
        checkpoint["cuda_rng"] = torch.cuda.get_rng_state_all()

    torch.save(checkpoint, temporary)
    temporary.replace(path)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    losses = []

    for batch_number, (x, y) in enumerate(loader):
        if batch_number >= EVAL_BATCHES:
            break

        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)

        with torch.autocast(
            device_type=DEVICE,
            dtype=torch.bfloat16 if DEVICE == "cuda"
            and torch.cuda.is_bf16_supported()
            else torch.float16,
            enabled=DEVICE == "cuda",
        ):
            _, loss = model(x, y)

        if loss is not None and torch.isfinite(loss):
            losses.append(loss.item())

    model.train()

    if not losses:
        raise RuntimeError("Validation produced no valid losses.")

    return sum(losses) / len(losses)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if DEVICE == "cuda":
        torch.cuda.manual_seed_all(SEED)

    config = VECTORConfig()

    # The encoder writes dataset_manifest.json.
    manifest_path = DATA_DIR / "dataset_manifest.json"

    if not manifest_path.exists():
        raise FileNotFoundError(
            "Dataset manifest missing. Run data/encode_dataset.py first."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    vocab_size = int(manifest["vocab_size"])
    pad_id = int(manifest["pad_token_id"])

    # Use the tokenizer's actual vocabulary size.
    config.vocab_size = vocab_size

    if not 0 <= pad_id < vocab_size:
        raise ValueError("Invalid padding token ID.")

    print(f"Tokenizer vocabulary: {vocab_size:,}")
    print(f"Padding token ID: {pad_id}")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    train_data = ConversationDataset(
        "train",
        config.block_size,
        random_crop=True,
    )

    val_data = ConversationDataset(
        "validation",
        config.block_size,
        random_crop=False,
    )

    collate = make_collate(pad_id)

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_data,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate,
        pin_memory=DEVICE == "cuda",
        generator=generator,
    )

    val_loader = DataLoader(
        val_data,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
        pin_memory=DEVICE == "cuda",
    )

    model = VECTOR(config).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    use_amp = DEVICE == "cuda"

    amp_dtype = (
        torch.bfloat16
        if use_amp and torch.cuda.is_bf16_supported()
        else torch.float16
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp and amp_dtype == torch.float16,
    )

    step = 0
    best_val = float("inf")

    resume_path = CHECKPOINT_DIR / "latest.pt"

    if os.environ.get("RESUME") == "1":
        if not resume_path.exists():
            raise FileNotFoundError(resume_path)

        checkpoint = torch.load(
            resume_path,
            map_location=DEVICE,
            weights_only=False,
        )

        if checkpoint["config"] != asdict(config):
            raise ValueError(
                "Checkpoint configuration differs from current config."
            )

        if checkpoint.get("data_manifest") != manifest:
            raise ValueError(
                "Dataset manifest differs from the checkpoint."
            )

        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint.get("scaler", {}))

        step = checkpoint["step"]
        best_val = checkpoint.get("best_val", float("inf"))

        if "python_rng" in checkpoint:
            random.setstate(checkpoint["python_rng"])

        if "numpy_rng" in checkpoint:
            np.random.set_state(checkpoint["numpy_rng"])

        if "torch_rng" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng"].cpu())

        if DEVICE == "cuda" and "cuda_rng" in checkpoint:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])

        print(f"Resuming from step {step:,}")

    print("\n===== VECTOR TRAINING =====")
    print(f"Device: {DEVICE}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Training conversations: {len(train_data):,}")
    print(f"Validation conversations: {len(val_data):,}")
    print(f"Maximum steps: {config.max_steps:,}")
    print(f"Batch size: {config.batch_size}")
    print(f"Context length: {config.block_size}")
    print("===========================\n")

    model.train()
    iterator = iter(train_loader)

    while step < config.max_steps:
        try:
            x, y = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            x, y = next(iterator)

        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)

        lr = learning_rate(step, config)

        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=DEVICE,
            dtype=amp_dtype,
            enabled=use_amp,
        ):
            _, loss = model(x, y)

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite training loss at step {step + 1}."
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0,
        )

        scaler.step(optimizer)
        scaler.update()

        step += 1

        if step % EVAL_INTERVAL == 0:
            val_loss = evaluate(model, val_loader)

            print(
                f"Step {step:,}/{config.max_steps:,} | "
                f"Train: {loss.item():.4f} | "
                f"Validation: {val_loss:.4f} | "
                f"LR: {lr:.7g}"
            )

            if val_loss < best_val:
                best_val = val_loss

                save_checkpoint(
                    CHECKPOINT_DIR / "best.pt",
                    model,
                    optimizer,
                    scaler,
                    step,
                    best_val,
                    config,
                    manifest,
                )

                print("New best checkpoint saved.")

        if step % SAVE_INTERVAL == 0:
            save_checkpoint(
                CHECKPOINT_DIR / "latest.pt",
                model,
                optimizer,
                scaler,
                step,
                best_val,
                config,
                manifest,
            )

            print("Latest checkpoint saved.")

    save_checkpoint(
        CHECKPOINT_DIR / "latest.pt",
        model,
        optimizer,
        scaler,
        step,
        best_val,
        config,
        manifest,
    )

    print("\nTraining finished.")
    print(f"Final step: {step:,}")
    print(f"Best validation loss: {best_val:.4f}")


if __name__ == "__main__":
    main()
