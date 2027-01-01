"""BiGRU Encoder + GRU Decoder + Vectorized Scaled Dot-Product Cross-Attention."""

import math
import random
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from recipeforge.models.bidirectional_seq2seq import BiGRUEncoder


class ScaledDotProductCrossAttention(nn.Module):
    """Batched scaled dot-product cross-attention with FP32-safe PAD masking."""

    def __init__(self, enc_dim: int, dec_dim: int, attn_dim: int) -> None:
        super().__init__()
        self.attn_dim = attn_dim
        self.W_q = nn.Linear(dec_dim, attn_dim, bias=False)
        self.W_k = nn.Linear(enc_dim, attn_dim, bias=False)
        self.W_v = nn.Linear(enc_dim, attn_dim, bias=False)

    def project_kv(self, encoder_outputs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pre-project encoder keys and values for cached autoregressive decoding."""
        return self.W_k(encoder_outputs), self.W_v(encoder_outputs)

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            queries: [B, T, dec_dim]
            keys: [B, S, attn_dim]
            values: [B, S, attn_dim]
            src_mask: [B, S] (1/True for valid tokens, 0/False for PAD)
        Returns:
            context: [B, T, attn_dim]
            attn_weights: [B, T, S]
        """
        q = self.W_q(queries)  # [B, T, attn_dim]
        scores = torch.bmm(q, keys.transpose(1, 2)).float() / math.sqrt(self.attn_dim)  # [B, T, S] in FP32

        if src_mask is not None:
            scores = scores.masked_fill(~src_mask.bool().unsqueeze(1), torch.finfo(torch.float32).min)

        attn_weights = F.softmax(scores, dim=-1)  # [B, T, S] in FP32
        context = torch.bmm(attn_weights.to(values.dtype), values)  # [B, T, attn_dim]
        return context, attn_weights


class BiGRUCrossAttentionSeq2Seq(nn.Module):
    """BiGRU Encoder + GRU Decoder + Vectorized Scaled Dot-Product Cross-Attention."""

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.2,
        pad_id: int = 0,
        sos_id: int = 2,
        eos_id: int = 3,
    ) -> None:
        super().__init__()
        self.tgt_vocab_size = tgt_vocab_size
        self.pad_id = pad_id
        self.sos_id = sos_id
        self.eos_id = eos_id

        self.encoder = BiGRUEncoder(src_vocab_size, embed_dim, hidden_dim, dropout, pad_id)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, embed_dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.dec_gru = nn.GRU(embed_dim, hidden_dim, num_layers=1, batch_first=True)
        self.cross_attn = ScaledDotProductCrossAttention(
            enc_dim=hidden_dim * 2, dec_dim=hidden_dim, attn_dim=hidden_dim
        )
        self.fc_out = nn.Linear(hidden_dim * 2, tgt_vocab_size)

    def forward(
        self,
        src_ids: torch.Tensor,
        src_lengths: torch.Tensor,
        tgt_ids: torch.Tensor,
        teacher_forcing_ratio: float = 1.0,
    ) -> torch.Tensor:
        batch_size, tgt_len = tgt_ids.shape
        outputs = torch.zeros(batch_size, tgt_len, self.tgt_vocab_size, device=src_ids.device)
        if tgt_len <= 1:
            return outputs

        src_mask = src_ids != self.pad_id
        enc_outputs, hidden = self.encoder(src_ids, src_lengths)
        keys, values = self.cross_attn.project_kv(enc_outputs)

        # Vectorized teacher-forced path (single GRU + single batched cross-attention call)
        if teacher_forcing_ratio == 1.0:
            embedded = self.dropout(self.tgt_embedding(tgt_ids[:, :-1]))  # [B, T-1, E]
            dec_out, _ = self.dec_gru(embedded, hidden)  # [B, T-1, H]
            context, _ = self.cross_attn(dec_out, keys, values, src_mask)  # [B, T-1, H]
            outputs[:, 1:, :] = self.fc_out(torch.cat((dec_out, context), dim=-1))
            return outputs

        # Sequential fallback for teacher_forcing_ratio < 1.0
        dec_input = tgt_ids[:, 0]
        for t in range(1, tgt_len):
            emb = self.dropout(self.tgt_embedding(dec_input)).unsqueeze(1)  # [B, 1, E]
            dec_out, hidden = self.dec_gru(emb, hidden)  # [B, 1, H]
            context, _ = self.cross_attn(dec_out, keys, values, src_mask)  # [B, 1, H]
            logits = self.fc_out(torch.cat((dec_out.squeeze(1), context.squeeze(1)), dim=-1))
            outputs[:, t, :] = logits
            use_tf = random.random() < teacher_forcing_ratio
            dec_input = tgt_ids[:, t] if use_tf else logits.argmax(dim=-1)

        return outputs

    @torch.no_grad()
    def generate(
        self,
        src_ids: torch.Tensor,
        src_lengths: torch.Tensor,
        max_len: int = 150,
        return_attention: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        self.eval()
        batch_size = src_ids.shape[0]
        src_mask = src_ids != self.pad_id
        enc_outputs, hidden = self.encoder(src_ids, src_lengths)
        keys, values = self.cross_attn.project_kv(enc_outputs)

        dec_input = torch.full((batch_size,), self.sos_id, dtype=torch.long, device=src_ids.device)
        generated = [dec_input.unsqueeze(1)]
        attentions = []
        finished = torch.zeros(batch_size, dtype=torch.bool, device=src_ids.device)

        for _ in range(1, max_len):
            emb = self.dropout(self.tgt_embedding(dec_input)).unsqueeze(1)
            dec_out, hidden = self.dec_gru(emb, hidden)
            context, attn_w = self.cross_attn(dec_out, keys, values, src_mask)
            logits = self.fc_out(torch.cat((dec_out.squeeze(1), context.squeeze(1)), dim=-1))
            next_tok = logits.argmax(dim=-1)
            next_tok = torch.where(finished, self.pad_id, next_tok)
            generated.append(next_tok.unsqueeze(1))
            attentions.append(attn_w)  # [B, 1, S]
            finished = finished | (next_tok == self.eos_id)
            if finished.all():
                break
            dec_input = next_tok

        gen_tensor = torch.cat(generated, dim=1)
        if return_attention:
            attn_tensor = torch.cat(attentions, dim=1) if attentions else torch.empty(batch_size, 0, src_ids.size(1))
            return gen_tensor, attn_tensor
        return gen_tensor
