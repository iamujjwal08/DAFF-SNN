"""DAFF-SNN. Input [B, T, C, L]; output one seizure logit per window.

  encoder            [B,T,22,80]
  CA / TA branches   [B,T,22,80] each
  fusion (ASFM)      [B,T,22,80]
  Conv-SNN 1, 2      [B,T,32,40] -> [B,T,64,20]
  dense              [B,T,200] -> [B,T,100] -> logit (mean over T)"""
import torch
from torch import nn
from models.asfm import ASFM, CatFusion, CrossFusion
from models.channel_attention import ChannelAttention
from models.conv_snn import ConvSNNBlock
from models.dense_block import DenseBlock
from models.ds_encoder import build_encoder
from models.lif_neuron import LIF
from models.temporal_attention import TemporalAttention


class DAFFSNN(nn.Module):
    def __init__(self, m: dict, channels: int = 22, step_len: int = 80):
        super().__init__()
        self.shape = (m["time_steps"], channels, step_len)
        kw = dict(threshold=m["threshold"], v_reset=m["v_reset"], beta=m["beta"],
                  alpha=m["surrogate_alpha"])
        att, fus = m["attention"], m["fusion"]
        if att not in ("none", "channel", "temporal", "dual"):
            raise ValueError(f"unknown attention {att}")
        self.encoder = build_encoder(m["encoder"], channels, kw)
        self.ca = ChannelAttention(channels, m["ca_kernel"], kw) if att in ("channel", "dual") else None
        self.ta = (TemporalAttention(channels, m["ta_kernel"], m["heads"], m["dropout"], kw)
                   if att in ("temporal", "dual") else None)
        self.fusion = None
        if att == "dual":
            if fus == "asfm":
                self.fusion = ASFM(channels, step_len, kw)
            elif fus == "cat":
                self.fusion = CatFusion(channels, step_len, kw)
            elif fus == "cross":
                self.fusion = CrossFusion(channels, m["ta_kernel"], m["heads"], m["dropout"], kw)
            else:
                raise ValueError(f"unknown fusion {fus}")
        c1, c2 = m["conv_channels"]
        self.conv1 = ConvSNNBlock(channels, c1, kw)
        self.conv2 = ConvSNNBlock(c1, c2, kw)
        self.dense = DenseBlock(c2 * (step_len // 4), m["dense_units"], m["dropout"], kw)

    def forward(self, x):
        if x.dim() != 4 or tuple(x.shape[1:]) != self.shape:
            raise ValueError(f"expected [B, {self.shape}], got {tuple(x.shape)}")
        s = self.encoder(x)
        fc = self.ca(s) if self.ca is not None else None
        ft = self.ta(s) if self.ta is not None else None
        if self.fusion is not None:
            z = self.fusion(fc, ft)
        else:
            z = fc if fc is not None else ft if ft is not None else s
        return self.dense(self.conv2(self.conv1(z)))

    def spike_probability(self) -> float:
        """Spikes / (neurons x T) over all LIF layers for the last forward pass (eq. 27)."""
        lifs = [m for m in self.modules() if isinstance(m, LIF)]
        return sum(m.spikes for m in lifs) / max(1, sum(m.neuron_steps for m in lifs))


def build_model(cfg: dict) -> DAFFSNN:
    d = cfg["data"]
    n = int(d["window_sec"] * d["sfreq"])
    return DAFFSNN(cfg["model"], len(d["channels"]), n // cfg["model"]["time_steps"])
