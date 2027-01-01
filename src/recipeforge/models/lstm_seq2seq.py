"""LSTM Encoder-Decoder baseline model for RecipeForge."""

import random
from typing import Tuple

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class LSTMEncoder(nn.Module):
    """Unidirectional LSTM encoder with packed sequence support."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_layers: int = 1,
        dropout: float = 0.2,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(
        self,
        src_ids: torch.Tensor,
        src_lengths: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        embedded = self.dropout(self.embedding(src_ids))
        packed = pack_padded_sequence(
            embedded,
            src_lengths.cpu().clamp(min=1),
            batch_first=True,
            enforce_sorted=False,
        )
        _, (hidden, cell) = self.lstm(packed)
        return hidden, cell


class LSTMDecoder(nn.Module):
    """LSTM decoder projecting hidden states to target vocabulary logits."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_layers: int = 1,
        dropout: float = 0.2,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc_out = nn.Linear(hidden_dim, vocab_size)

    def forward(
        self,
        input_token: torch.Tensor,
        hidden: torch.Tensor,
        cell: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        embedded = self.dropout(self.embedding(input_token.unsqueeze(1)))
        output, (hidden, cell) = self.lstm(embedded, (hidden, cell))
        logits = self.fc_out(output.squeeze(1))
        return logits, hidden, cell


class LSTMSeq2Seq(nn.Module):
    """LSTM Encoder-Decoder with teacher forcing and greedy decoding."""

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        embed_dim: int = 256,
        hidden_dim: int = 256,
        num_layers: int = 1,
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
        self.encoder = LSTMEncoder(src_vocab_size, embed_dim, hidden_dim, num_layers, dropout, pad_id)
        self.decoder = LSTMDecoder(tgt_vocab_size, embed_dim, hidden_dim, num_layers, dropout, pad_id)

    def forward(
        self,
        src_ids: torch.Tensor,
        src_lengths: torch.Tensor,
        tgt_ids: torch.Tensor,
        teacher_forcing_ratio: float = 0.5,
    ) -> torch.Tensor:
        batch_size, tgt_len = tgt_ids.shape
        outputs = torch.zeros(batch_size, tgt_len, self.tgt_vocab_size, device=src_ids.device)

        hidden, cell = self.encoder(src_ids, src_lengths)
        if teacher_forcing_ratio == 1.0 and tgt_len > 1:
            embedded = self.decoder.dropout(self.decoder.embedding(tgt_ids[:, :-1]))
            dec_out, _ = self.decoder.lstm(embedded, (hidden, cell))
            outputs[:, 1:, :] = self.decoder.fc_out(dec_out)
            return outputs

        dec_input = tgt_ids[:, 0]

        for t in range(1, tgt_len):
            logits, hidden, cell = self.decoder(dec_input, hidden, cell)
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
    ) -> torch.Tensor:
        """Greedy decoding for inference."""
        self.eval()
        batch_size = src_ids.shape[0]
        hidden, cell = self.encoder(src_ids, src_lengths)
        dec_input = torch.full((batch_size,), self.sos_id, dtype=torch.long, device=src_ids.device)
        generated = [dec_input.unsqueeze(1)]

        finished = torch.zeros(batch_size, dtype=torch.bool, device=src_ids.device)
        for _ in range(1, max_len):
            logits, hidden, cell = self.decoder(dec_input, hidden, cell)
            next_tok = logits.argmax(dim=-1)
            next_tok = torch.where(finished, self.pad_id, next_tok)
            generated.append(next_tok.unsqueeze(1))
            finished = finished | (next_tok == self.eos_id)
            if finished.all():
                break
            dec_input = next_tok

        return torch.cat(generated, dim=1)
