from dataclasses import dataclass

@dataclass
class VECTORConfig:
    vocab_size: int = 8000
    block_size: int = 512
    n_layer: int = 8
    n_head: int = 8
    n_embd: int = 512
    dropout: float = 0.1

    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    weight_decay: float = 0.1

    batch_size: int = 4
    max_steps: int = 100_000
    warmup_steps: int = 500

    @property
    def head_size(self):
        return self.n_embd // self.n_head