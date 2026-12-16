"""LLM-Prop model architecture (Rubungo et al., 2025, §2 & Fig. 1b).

Uses ONLY the T5 encoder (discarding the decoder, cutting t5-small ~60M -> ~37M params),
pools the [CLS] token (or attention-masked mean) representation, applies dropout, and
maps through a single linear layer for regression or binary classification.
"""
import torch
from torch import nn
from transformers import T5Config, T5EncoderModel


class LLMPropModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        backbone: str = "t5-small",
        pretrained: bool = True,
        pooling: str = "cls",
        drop_rate: float = 0.2,
        tiny_hidden_size: int = 64,
        tiny_num_layers: int = 2,
        tiny_num_heads: int = 2,
        pad_token_id: int = 0,
        encoder_config: T5Config | None = None,
    ):
        super().__init__()
        if pooling not in ("cls", "mean"):
            raise ValueError(f"Unknown pooling='{pooling}'. Expected 'cls' or 'mean'.")
        self.pooling = pooling

        if encoder_config is not None:
            self.encoder = T5EncoderModel(encoder_config)
        elif pretrained:
            self.encoder = T5EncoderModel.from_pretrained(backbone)
            self.encoder.resize_token_embeddings(vocab_size)
        else:
            cfg = T5Config(
                vocab_size=vocab_size,
                d_model=tiny_hidden_size,
                d_kv=max(16, tiny_hidden_size // max(1, tiny_num_heads)),
                d_ff=tiny_hidden_size * 4,
                num_layers=tiny_num_layers,
                num_heads=tiny_num_heads,
                dropout_rate=0.1,
                pad_token_id=pad_token_id,
            )
            self.encoder = T5EncoderModel(cfg)

        hidden_size = self.encoder.config.d_model
        self.dropout = nn.Dropout(drop_rate)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.pooling == "cls":
            pooled = out[:, 0, :]
        else:
            mask = attention_mask.unsqueeze(-1).type_as(out)
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return self.head(self.dropout(pooled)).squeeze(-1)
