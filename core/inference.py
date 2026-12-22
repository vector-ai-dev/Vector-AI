from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from core.config import VECTORConfig
from core.model import VECTOR


ROOT = Path(__file__).resolve().parents[1]

TOKENIZER_PATH = ROOT / "core/tokenizer/vector_tokenizer.json"
CHECKPOINT_DIR = ROOT / "checkpoints"


class VECTORInference:
    def __init__(
        self,
        checkpoint=None,
        device=None,
        max_new_tokens=256,
        temperature=0.8,
        top_k=40,
    ):
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_k = top_k

        if not TOKENIZER_PATH.exists():
            raise FileNotFoundError(
                f"Tokenizer not found: {TOKENIZER_PATH}"
            )

        if checkpoint is None:
            checkpoint = CHECKPOINT_DIR / "best.pt"

        checkpoint = Path(checkpoint)

        if not checkpoint.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found: {checkpoint}"
            )

        self.tokenizer = Tokenizer.from_file(
            str(TOKENIZER_PATH)
        )

        self.special = {
            token: self.tokenizer.token_to_id(token)
            for token in [
                "<|user|>",
                "<|assistant|>",
                "<|system|>",
                "<|end_turn|>",
                "<|end_conversation|>",
            ]
        }

        for token, token_id in self.special.items():
            if token_id is None:
                raise ValueError(
                    f"Tokenizer is missing {token}"
                )

        data = torch.load(
            checkpoint,
            map_location=self.device,
            weights_only=False,
        )

        config = VECTORConfig(**data["config"])

        if config.vocab_size != self.tokenizer.get_vocab_size():
            raise ValueError(
                "Checkpoint and tokenizer vocabulary sizes differ."
            )

        self.model = VECTOR(config).to(self.device)
        self.model.load_state_dict(data["model"])
        self.model.eval()

        self.step = data.get("step", 0)

        print(
            f"VECTOR loaded | step={self.step:,} | "
            f"device={self.device}"
        )

    def format_messages(self, messages):
        parts = []

        for message in messages:
            role = message.get("role")
            content = message.get("content")

            if role not in ("system", "user", "assistant"):
                raise ValueError(f"Unsupported role: {role}")

            if not isinstance(content, str):
                raise ValueError("Message content must be text.")

            parts.append(f"<|{role}|>{content}")

        if not messages or messages[-1].get("role") != "user":
            raise ValueError(
                "The final conversation message must be from the user."
            )

        parts.append("<|assistant|>")
        return "".join(parts)

    @torch.inference_mode()
    def generate(self, messages, max_new_tokens=None):
        prompt = self.format_messages(messages)

        input_ids = self.tokenizer.encode(prompt).ids

        if not input_ids:
            raise ValueError("The prompt produced no tokens.")

        block_size = self.model.config.block_size

        # Preserve the assistant prefix when truncating long histories.
        input_ids = input_ids[-(block_size - 1):]

        generated = torch.tensor(
            [input_ids],
            dtype=torch.long,
            device=self.device,
        )

        limit = max_new_tokens or self.max_new_tokens

        for _ in range(limit):
            context = generated[:, -block_size:]

            logits, _ = self.model(context)
            logits = logits[:, -1, :]

            logits = logits / max(self.temperature, 1e-5)

            if self.top_k and self.top_k > 0:
                k = min(self.top_k, logits.size(-1))
                threshold = torch.topk(logits, k).values[:, -1:]
                logits[logits < threshold] = float("-inf")

            probabilities = F.softmax(logits, dim=-1)

            if not torch.isfinite(probabilities).all():
                raise RuntimeError("Invalid generation probabilities.")

            next_token = torch.multinomial(
                probabilities, num_samples=1
            )

            token_id = next_token.item()

            if token_id in (
                self.special["<|end_turn|>"],
                self.special["<|end_conversation|>"],
            ):
                break

            generated = torch.cat(
                [generated, next_token], dim=1
            )

        new_tokens = generated[0, len(input_ids):].tolist()

        return self.tokenizer.decode(
            new_tokens,
            skip_special_tokens=True,
        ).strip()

    def chat(self, message, history=None):
        history = history or []

        messages = list(history)
        messages.append({
            "role": "user",
            "content": message,
        })

        response = self.generate(messages)

        return {
            "response": response,
            "model": "VECTOR",
            "step": self.step,
        }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Chat with a trained VECTOR model."
    )
    parser.add_argument(
        "--checkpoint",
        default=str(CHECKPOINT_DIR / "best.pt"),
    )
    parser.add_argument(
        "--message",
        required=True,
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
    )

    args = parser.parse_args()

    engine = VECTORInference(
        checkpoint=args.checkpoint,
        max_new_tokens=args.max_new_tokens,
    )

    result = engine.chat(args.message)
    print("\nVECTOR:")
    print(result["response"])
