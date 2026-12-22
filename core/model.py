
import torch
import torch.nn as nn
from torch.nn import functional as F

from core.config import VECTORConfig


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()

        assert config.n_embd % config.n_head == 0

        self.n_head = config.n_head
        self.head_size = config.n_embd // config.n_head

        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.dropout = config.dropout

    def forward(self, x):
        batch, seq_len, channels = x.shape

        q, k, v = self.qkv(x).split(channels, dim=2)

        q = q.view(batch, seq_len, self.n_head, self.head_size).transpose(1, 2)
        k = k.view(batch, seq_len, self.n_head, self.head_size).transpose(1, 2)
        v = v.view(batch, seq_len, self.n_head, self.head_size).transpose(1, 2)

        output = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0
        )

        output = output.transpose(1, 2).contiguous().view(
            batch, seq_len, channels
        )

        return self.proj(output)


class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        return self.network(x)


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attention = CausalSelfAttention(config)

        self.ln2 = nn.LayerNorm(config.n_embd)
        self.feed_forward = FeedForward(config)

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.feed_forward(self.ln2(x))
        return x


class VECTOR(nn.Module):
    def __init__(self, config=None):
        super().__init__()

        self.config = config or VECTORConfig()

        self.token_embedding = nn.Embedding(
            self.config.vocab_size, self.config.n_embd
        )
        self.position_embedding = nn.Embedding(
            self.config.block_size, self.config.n_embd
        )

        self.dropout = nn.Dropout(self.config.dropout)

        self.blocks = nn.Sequential(
            *[TransformerBlock(self.config)
              for _ in range(self.config.n_layer)]
        )

        self.final_norm = nn.LayerNorm(self.config.n_embd)
        self.lm_head = nn.Linear(
            self.config.n_embd, self.config.vocab_size, bias=False
        )

        # Tie input and output token embeddings.
        self.lm_head.weight = self.token_embedding.weight

        self.apply(self._initialize_weights)

    def _initialize_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, targets=None):
        batch, seq_len = input_ids.shape

        if seq_len > self.config.block_size:
            raise ValueError("Input exceeds the configured context length.")

        positions = torch.arange(
            seq_len, device=input_ids.device
        )

        x = self.token_embedding(input_ids)
        x = x + self.position_embedding(positions)
        x = self.dropout(x)

        x = self.blocks(x)
        x = self.final_norm(x)

        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1)
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=100, temperature=1.0):
        self.eval()

        for _ in range(max_new_tokens):
            context = input_ids[:, -self.config.block_size:]

            logits, _ = self(context)
            logits = logits[:, -1, :] / max(temperature, 1e-5)

            probabilities = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)

            input_ids = torch.cat((input_ids, next_token), dim=1)

        return input_ids
