"""
models_bilstm.py
-----------------
Bidirectional LSTM with a temporal self-attention module for pose
sequence inpainting.

Input  : (B, T, J*D + 1)   -- coarse (spline+Gaussian) reconstruction
                               concatenated with a binary observed-mask
                               channel per frame.
Output : (B, T, J*D)       -- refined / inpainted pose sequence.

Architecture
------------
1. Linear input projection -> hidden_dim
2. Stacked BiLSTM (num_layers, bidirectional=True)
3. Additive (Bahdanau-style) temporal self-attention over the BiLSTM
   outputs, producing a context vector per timestep that lets each
   frame attend to informative frames elsewhere in the window
   (useful for bridging longer gaps than the LSTM's recurrent state
   alone reliably carries).
4. Residual fusion of BiLSTM output + attention context.
5. Linear output projection -> J*D.

The model is trained with a masked reconstruction loss (see train.py)
so it only receives gradient signal on frames that were actually
missing, which is what turns this into an inpainting objective rather
than plain autoencoding.
"""

import torch
import torch.nn as nn


class TemporalSelfAttention(nn.Module):
    """Additive self-attention over the time axis of BiLSTM outputs."""

    def __init__(self, hidden_dim: int, attn_dim: int = 128):
        super().__init__()
        self.query = nn.Linear(hidden_dim, attn_dim)
        self.key = nn.Linear(hidden_dim, attn_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.scale = attn_dim ** 0.5

    def forward(self, h: torch.Tensor, key_padding_mask: torch.Tensor = None):
        """
        h : (B, T, hidden_dim)
        key_padding_mask : optional (B, T) bool, True where PAD (ignore).
        returns context : (B, T, hidden_dim)
        """
        q = self.query(h)                      # (B, T, A)
        k = self.key(h)                         # (B, T, A)
        v = self.value(h)                       # (B, T, H)

        scores = torch.matmul(q, k.transpose(-1, -2)) / self.scale  # (B, T, T)

        if key_padding_mask is not None:
            scores = scores.masked_fill(
                key_padding_mask.unsqueeze(1), float("-inf")
            )

        attn = torch.softmax(scores, dim=-1)    # (B, T, T)
        context = torch.matmul(attn, v)         # (B, T, H)
        return context, attn


class BiLSTMAttentionInpainter(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        attn_dim: int = 128,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        self.bilstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        # BiLSTM output is 2*hidden_dim; project back down before attention
        self.post_lstm_proj = nn.Linear(2 * hidden_dim, hidden_dim)

        self.attention = TemporalSelfAttention(hidden_dim, attn_dim=attn_dim)

        self.fusion_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor, seq_padding_mask: torch.Tensor = None):
        """
        x : (B, T, input_dim)
        seq_padding_mask : optional (B, T) bool, True where PAD.
        returns : (B, T, output_dim)
        """
        h = self.input_proj(x)                      # (B, T, H)
        lstm_out, _ = self.bilstm(h)                 # (B, T, 2H)
        lstm_out = self.post_lstm_proj(lstm_out)      # (B, T, H)

        context, attn_weights = self.attention(lstm_out, key_padding_mask=seq_padding_mask)

        fused = self.fusion_norm(lstm_out + context)  # residual fusion
        fused = self.dropout(fused)

        out = self.output_proj(fused)                 # (B, T, output_dim)
        self.last_attn_weights = attn_weights.detach()
        return out


def build_model(num_joints: int, dim: int, hidden_dim: int = 256, num_layers: int = 2) -> BiLSTMAttentionInpainter:
    """Convenience factory matching the (T, J*D + 1) input convention used in dataset.py."""
    input_dim = num_joints * dim + 1  # +1 for the mask channel
    output_dim = num_joints * dim
    return BiLSTMAttentionInpainter(
        input_dim=input_dim,
        output_dim=output_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
    )


if __name__ == "__main__":
    # quick smoke test
    B, T, J, D = 4, 64, 17, 2
    model = build_model(J, D)
    x = torch.randn(B, T, J * D + 1)
    y = model(x)
    print("output shape:", y.shape)  # expect (4, 64, 34)
