"""Temporal-attention SNN (eq. 8-11), attention across the T time steps, no softmax.

Eq. 9 is a matrix product but eq. 11 writes an element-wise product; the shapes cannot satisfy
both, so scores (B, heads, T, T) are matrix-multiplied with V. 22 channels are not divisible by
4 heads, so Q/K/V use 24 maps and a 1x1 'scaling' convolution returns to 22."""
import math
import torch
from torch import nn
from models.lif_neuron import LIF, per_step


class SpikingAttention(nn.Module):
    def __init__(self, q_in, k_in, v_in, out, kernel, heads, dropout, lif_kw):
        super().__init__()
        self.heads = heads
        self.embed = math.ceil(out / heads) * heads

        def proj(c):
            return nn.Sequential(nn.Conv1d(c, self.embed, kernel, padding=kernel // 2),
                                 nn.BatchNorm1d(self.embed))
        self.q, self.k, self.v = proj(q_in), proj(k_in), proj(v_in)
        self.lq, self.lk, self.lv = LIF(**lif_kw), LIF(**lif_kw), LIF(**lif_kw)
        self.score_norm = nn.BatchNorm2d(heads)      # keeps spike-count products near threshold
        self.score_lif = LIF(**lif_kw)
        self.drop = nn.Dropout(dropout)
        self.scale = nn.Sequential(nn.Conv1d(self.embed, out, 1), nn.BatchNorm1d(out))

    def split_heads(self, s):
        b, t, e, l = s.shape
        return s.reshape(b, t, self.heads, e // self.heads * l).transpose(1, 2)    # B,h,T,d

    def forward(self, q_x, k_x, v_x):
        b, t, _, length = q_x.shape
        q = self.split_heads(self.lq(per_step(self.q, q_x)))
        k = self.split_heads(self.lk(per_step(self.k, k_x)))
        v = self.split_heads(self.lv(per_step(self.v, v_x)))
        raw = self.score_norm(q @ k.transpose(-1, -2))                              # B,h,T,T
        scores = self.drop(self.score_lif(raw.transpose(1, 2)).transpose(1, 2))
        out = (scores @ v).transpose(1, 2).reshape(b, t, self.embed, length)
        return per_step(self.scale, out)


class TemporalAttention(nn.Module):
    def __init__(self, channels, kernel, heads, dropout, lif_kw):
        super().__init__()
        self.attn = SpikingAttention(channels, channels, channels, channels, kernel, heads,
                                     dropout, lif_kw)

    def forward(self, x):
        return self.attn(x, x, x)
