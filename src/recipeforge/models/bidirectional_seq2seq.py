"""Bidirectional GRU and BiLSTM encoders paired with unidirectional GRU decoder."""

import random
from typing import Tuple

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from recipeforge.models.gru_seq2seq import GRUDecoder


class BiGRUEncoder(nn.Module):
    """Bidirectional GRU encoder with packed sequences and linear state bridge."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        dropout: float = 0.2,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(
            embed_dim,
            hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        # Bridge [fwd_hidden; bwd_hidden] (2 * hidden_dim) -> decoder hidden_dim
        self.fc_bridge = nn.Linear(hidden_dim * 2, hidden_dim)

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
        packed_out, hidden = self.gru(packed)
        # enc_outputs: [B, S, 2 * hidden_dim] retained for future attention
        enc_outputs, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=src_ids.size(1))
        # hidden: [2, B, hidden_dim] -> combine forward (0) and backward (1)
        combined = torch.cat((hidden[-2], hidden[-1]), dim=-1)
        dec_hidden = torch.tanh(self.fc_bridge(combined)).unsqueeze(0)  # [1, B, hidden_dim]
        return enc_outputs, dec_hidden


class BiLSTMEncoder(nn.Module):
    """Bidirectional LSTM encoder with packed sequences and linear state bridge to GRU decoder."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        dropout: float = 0.2,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.fc_bridge = nn.Linear(hidden_dim * 2, hidden_dim)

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
        packed_out, (hidden, _cell) = self.lstm(packed)
        enc_outputs, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=src_ids.size(1))
        combined = torch.cat((hidden[-2], hidden[-1]), dim=-1)
        dec_hidden = torch.tanh(self.fc_bridge(combined)).unsqueeze(0)  # [1, B, hidden_dim]
        return enc_outputs, dec_hidden


class _BaseBiEncoderGRUSeq2Seq(nn.Module):
    """Shared Seq2Seq wrapper pairing a bidirectional encoder with GRUDecoder."""

    def __init__(
        self,
        encoder: nn.Module,
        tgt_vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.2,
        pad_id: int = 0,
        sos_id: int = 2,
        eos_id: int = 3,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = GRUDecoder(tgt_vocab_size, embed_dim, hidden_dim, num_layers=1, dropout=dropout, pad_id=pad_id)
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

        _, hidden = self.encoder(src_ids, src_lengths)
        if teacher_forcing_ratio == 1.0 and tgt_len > 1:
            embedded = self.decoder.dropout(self.decoder.embedding(tgt_ids[:, :-1]))
            dec_out, _ = self.decoder.gru(embedded, hidden)
            outputs[:, 1:, :] = self.decoder.fc_out(dec_out)
            return outputs

        dec_input = tgt_ids[:, 0]

        for t in range(1, tgt_len):
            logits, hidden = self.decoder(dec_input, hidden)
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
        self.eval()
        batch_size = src_ids.shape[0]
        _, hidden = self.encoder(src_ids, src_lengths)
        dec_input = torch.full((batch_size,), self.sos_id, dtype=torch.long, device=src_ids.device)
        generated = [dec_input.unsqueeze(1)]

        finished = torch.zeros(batch_size, dtype=torch.bool, device=src_ids.device)
        for _ in range(1, max_len):
            logits, hidden = self.decoder(dec_input, hidden)
            next_tok = logits.argmax(dim=-1)
            next_tok = torch.where(finished, self.pad_id, next_tok)
            generated.append(next_tok.unsqueeze(1))
            finished = finished | (next_tok == self.eos_id)
            if finished.all():
                break
            dec_input = next_tok

        return torch.cat(generated, dim=1)


class BiGRUSeq2Seq(_BaseBiEncoderGRUSeq2Seq):
    """BiGRU Encoder + Unidirectional GRU Decoder."""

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
        enc = BiGRUEncoder(src_vocab_size, embed_dim, hidden_dim, dropout, pad_id)
        super().__init__(enc, tgt_vocab_size, embed_dim, hidden_dim, dropout, pad_id, sos_id, eos_id)


class BiLSTMGRUSeq2Seq(_BaseBiEncoderGRUSeq2Seq):
    """BiLSTM Encoder + Unidirectional GRU Decoder."""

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
        enc = BiLSTMEncoder(src_vocab_size, embed_dim, hidden_dim, dropout, pad_id)
        super().__init__(enc, tgt_vocab_size, embed_dim, hidden_dim, dropout, pad_id, sos_id, eos_id)
