"""BiLSTM Encoder + GRU Decoder + Bahdanau Additive Attention for RecipeForge."""

import random
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from recipeforge.models.bidirectional_seq2seq import BiLSTMEncoder


class BahdanauAttention(nn.Module):
    """Additive (Bahdanau) attention over bidirectional encoder outputs with PAD masking."""

    def __init__(self, enc_dim: int, dec_dim: int, attn_dim: int) -> None:
        super().__init__()
        self.W_encoder = nn.Linear(enc_dim, attn_dim, bias=False)
        self.W_decoder = nn.Linear(dec_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(
        self,
        decoder_hidden: torch.Tensor,
        encoder_outputs: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            decoder_hidden: [B, dec_dim]
            encoder_outputs: [B, S, enc_dim]
            src_mask: [B, S] boolean or 0/1 mask (1/True for valid tokens, 0/False for PAD)
        Returns:
            context: [B, enc_dim]
            attn_weights: [B, S]
        """
        # [B, 1, attn_dim] + [B, S, attn_dim] -> [B, S, attn_dim]
        energy = torch.tanh(
            self.W_decoder(decoder_hidden).unsqueeze(1) + self.W_encoder(encoder_outputs)
        )
        scores = self.v(energy).squeeze(-1).float()  # [B, S] in FP32 for safe masking & softmax

        if src_mask is not None:
            scores = scores.masked_fill(~src_mask.bool(), torch.finfo(torch.float32).min)

        attn_weights = F.softmax(scores, dim=-1)  # [B, S] in FP32
        context = torch.bmm(
            attn_weights.to(encoder_outputs.dtype).unsqueeze(1),
            encoder_outputs,
        ).squeeze(1)  # [B, enc_dim]
        return context, attn_weights


class AttentionGRUDecoder(nn.Module):
    """GRU decoder conditioned on Bahdanau attention context at every step."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        enc_dim: int,
        attn_dim: int,
        dropout: float = 0.2,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.attention = BahdanauAttention(enc_dim, hidden_dim, attn_dim)
        self.gru = nn.GRU(embed_dim + enc_dim, hidden_dim, num_layers=1, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim + enc_dim + embed_dim, vocab_size)

    def forward(
        self,
        input_token: torch.Tensor,
        hidden: torch.Tensor,
        encoder_outputs: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        embedded = self.dropout(self.embedding(input_token))  # [B, embed_dim]
        context, attn_weights = self.attention(hidden[-1], encoder_outputs, src_mask)  # [B, enc_dim], [B, S]

        gru_input = torch.cat((embedded, context), dim=-1).unsqueeze(1)  # [B, 1, embed_dim + enc_dim]
        output, hidden = self.gru(gru_input, hidden)  # output: [B, 1, hidden_dim]
        output = output.squeeze(1)

        logits = self.fc_out(torch.cat((output, context, embedded), dim=-1))  # [B, vocab_size]
        return logits, hidden, attn_weights


class BiLSTMAttentionSeq2Seq(nn.Module):
    """BiLSTM Encoder + GRU Decoder + Bahdanau Attention."""

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        attn_dim: Optional[int] = None,
        dropout: float = 0.2,
        pad_id: int = 0,
        sos_id: int = 2,
        eos_id: int = 3,
    ) -> None:
        super().__init__()
        attn_dim = attn_dim or hidden_dim
        enc_dim = hidden_dim * 2
        self.encoder = BiLSTMEncoder(src_vocab_size, embed_dim, hidden_dim, dropout, pad_id)
        self.decoder = AttentionGRUDecoder(
            tgt_vocab_size, embed_dim, hidden_dim, enc_dim, attn_dim, dropout, pad_id
        )
        self.tgt_vocab_size = tgt_vocab_size
        self.pad_id = pad_id
        self.sos_id = sos_id
        self.eos_id = eos_id

    def forward(
        self,
        src_ids: torch.Tensor,
        src_lengths: torch.Tensor,
        tgt_ids: torch.Tensor,
        teacher_forcing_ratio: float = 0.5,
    ) -> torch.Tensor:
        batch_size, tgt_len = tgt_ids.shape
        outputs = torch.zeros(batch_size, tgt_len, self.tgt_vocab_size, device=src_ids.device)

        src_mask = src_ids != self.pad_id
        encoder_outputs, hidden = self.encoder(src_ids, src_lengths)
        dec_input = tgt_ids[:, 0]

        for t in range(1, tgt_len):
            logits, hidden, _ = self.decoder(dec_input, hidden, encoder_outputs, src_mask)
            outputs[:, t, :] = logits
            use_tf = random.random() < teacher_forcing_ratio
            top1 = logits.argmax(dim=-1)
            dec_input = tgt_ids[:, t] if use_tf else top1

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
        encoder_outputs, hidden = self.encoder(src_ids, src_lengths)
        dec_input = torch.full((batch_size,), self.sos_id, dtype=torch.long, device=src_ids.device)
        generated = [dec_input.unsqueeze(1)]
        attentions = []

        finished = torch.zeros(batch_size, dtype=torch.bool, device=src_ids.device)
        for _ in range(1, max_len):
            logits, hidden, attn_w = self.decoder(dec_input, hidden, encoder_outputs, src_mask)
            next_tok = logits.argmax(dim=-1)
            next_tok = torch.where(finished, self.pad_id, next_tok)
            generated.append(next_tok.unsqueeze(1))
            attentions.append(attn_w.unsqueeze(1))
            finished = finished | (next_tok == self.eos_id)
            if finished.all():
                break
            dec_input = next_tok

        gen_tensor = torch.cat(generated, dim=1)
        if return_attention:
            attn_tensor = torch.cat(attentions, dim=1) if attentions else torch.empty(batch_size, 0, src_ids.size(1))
            return gen_tensor, attn_tensor
        return gen_tensor
