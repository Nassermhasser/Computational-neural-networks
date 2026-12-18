"""Controlled spatio-temporal model: one shared temporal backbone, swappable spatial layer.

Backbone: a DCRNN-style GRU encoder–decoder (default 2 layers, 12 steps in, 12 steps out,
scheduled sampling). Inside every GRU gate, node features are mixed across sensors by a set of
"supports" (N x N mixing matrices). Only how the supports are built changes between variants, so
accuracy differences can be attributed to how spatial relationships are represented:

  none      no mixing across sensors (temporal-only baseline: "does space matter at all?")
  fixed     diffusion convolution on the distance-based road graph, forward + backward random
            walks. This is exactly DCRNN's DCGRU cell.
  gat       attention restricted to physical road-graph neighbours. Like ASTGCN's spatial
            attention, it is computed once per sample from the observed hour, so the influence
            pattern changes with current conditions while still following the road graph.
  attn      the same attention over ALL sensor pairs, with no road graph (fully learned, dynamic).
  adaptive  one static learned adjacency from node embeddings, no road graph
            (Graph WaveNet / AGCRN-style).

Every variant except `none` produces 2 supports and uses K hops each, so the GRU gate layers
have identical shapes; only the support construction differs.
"""
from __future__ import annotations

import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SPATIAL_CHOICES = ["none", "fixed", "gat", "attn", "adaptive"]


def _random_walk(adj: np.ndarray) -> torch.Tensor:
    d = adj.sum(1)
    d[d == 0] = 1.0
    return torch.from_numpy((adj / d[:, None]).astype(np.float32))


def _apply(P: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    if P.dim() == 2:
        return torch.einsum("nm,bmf->bnf", P, x)
    return torch.einsum("bnm,bmf->bnf", P, x)


class NoSpatial(nn.Module):
    num_supports = 0

    def forward(self, x):
        return []


class FixedDiffusion(nn.Module):
    num_supports = 2

    def __init__(self, adj: np.ndarray):
        super().__init__()
        self.register_buffer("fwd", _random_walk(adj))
        self.register_buffer("bwd", _random_walk(adj.T.copy()))

    def forward(self, x):
        return [self.fwd, self.bwd]


class AdaptiveGraph(nn.Module):
    num_supports = 2

    def __init__(self, num_nodes: int, emb_dim: int = 10):
        super().__init__()
        self.e1 = nn.Parameter(torch.randn(num_nodes, emb_dim) * 0.1)
        self.e2 = nn.Parameter(torch.randn(num_nodes, emb_dim) * 0.1)

    def adjacency(self):
        return F.softmax(F.relu(self.e1 @ self.e2.T), dim=1)

    def forward(self, x):
        A = self.adjacency()
        return [A, A.T]


class SampleAttention(nn.Module):
    """Two-head scaled dot-product attention between sensors, computed once per sample.

    Each sensor is summarised by its observed hour (12 steps x features) plus a learned node
    embedding; queries/keys come from that summary. mask=None attends to every sensor; otherwise
    only to road-graph neighbours (either direction) and itself.
    When `record` is True the attention (B, 2, N, N) is kept in `last_attn` for analysis.
    """

    num_supports = 2

    def __init__(self, in_len: int, in_dim: int, num_nodes: int, mask: np.ndarray | None = None,
                 hidden: int = 32, key_dim: int = 16, node_emb: int = 8):
        super().__init__()
        self.node_emb = nn.Parameter(torch.randn(num_nodes, node_emb) * 0.1)
        self.summary = nn.Sequential(nn.Linear(in_len * in_dim + node_emb, hidden), nn.ReLU())
        self.q = nn.Linear(hidden, 2 * key_dim, bias=False)
        self.k = nn.Linear(hidden, 2 * key_dim, bias=False)
        self.key_dim = key_dim
        if mask is not None:
            m = (mask > 0) | (mask.T > 0) | np.eye(num_nodes, dtype=bool)
            self.register_buffer("mask", torch.from_numpy(m))
        else:
            self.mask = None
        self.record = False
        self.last_attn = None

    def forward(self, x):
        B, L, N, F_ = x.shape
        feats = x.permute(0, 2, 1, 3).reshape(B, N, L * F_)
        s = self.summary(torch.cat([feats, self.node_emb.unsqueeze(0).expand(B, -1, -1)], dim=-1))
        q = self.q(s).view(B, N, 2, self.key_dim).transpose(1, 2)     # (B,2,N,d)
        k = self.k(s).view(B, N, 2, self.key_dim).transpose(1, 2)
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.key_dim)    # (B,2,N,N)
        if self.mask is not None:
            scores = scores.masked_fill(~self.mask, float("-inf"))
        a = F.softmax(scores, dim=-1)
        if self.record:
            self.last_attn = a.detach()
        return [a[:, 0], a[:, 1]]


def build_spatial(kind: str, num_nodes: int, adj: np.ndarray, in_len=12, in_dim=2) -> nn.Module:
    if kind == "none":
        return NoSpatial()
    if kind == "fixed":
        return FixedDiffusion(adj)
    if kind == "gat":
        return SampleAttention(in_len, in_dim, num_nodes, mask=adj)
    if kind == "attn":
        return SampleAttention(in_len, in_dim, num_nodes, mask=None)
    if kind == "adaptive":
        return AdaptiveGraph(num_nodes)
    raise ValueError(kind)


class SpatialGRUCell(nn.Module):
    """GRU cell whose gates mix information across sensors (DCGRU when supports are diffusion)."""

    def __init__(self, in_dim, hidden, num_supports: int, K: int):
        super().__init__()
        self.hidden, self.K = hidden, K
        n_terms = 1 + num_supports * K
        self.gates = nn.Linear((in_dim + hidden) * n_terms, 2 * hidden)
        self.cand = nn.Linear((in_dim + hidden) * n_terms, hidden)
        nn.init.constant_(self.gates.bias, 1.0)

    def _mix(self, z, sup):
        terms = [z]
        for P in sup:
            t = z
            for _ in range(self.K):
                t = _apply(P, t)
                terms.append(t)
        return torch.cat(terms, dim=-1)

    def forward(self, x, h, sup):
        z = torch.cat([x, h], dim=-1)
        r, u = torch.sigmoid(self.gates(self._mix(z, sup))).chunk(2, dim=-1)
        c = torch.tanh(self.cand(self._mix(torch.cat([x, r * h], dim=-1), sup)))
        return u * h + (1 - u) * c


class Seq2Seq(nn.Module):
    def __init__(self, spatial_kind: str, num_nodes: int, adj: np.ndarray, hidden=64,
                 layers=2, K=2, in_dim=2, in_len=12, out_len=12):
        super().__init__()
        self.N, self.hidden, self.layers, self.out_len = num_nodes, hidden, layers, out_len
        self.spatial_kind = spatial_kind
        self.spatial = build_spatial(spatial_kind, num_nodes, adj, in_len, in_dim)
        ns = self.spatial.num_supports
        self.encoder = nn.ModuleList(
            [SpatialGRUCell(in_dim if i == 0 else hidden, hidden, ns, K) for i in range(layers)])
        self.decoder = nn.ModuleList(
            [SpatialGRUCell(in_dim if i == 0 else hidden, hidden, ns, K) for i in range(layers)])
        self.proj = nn.Linear(hidden, 1)

    def forward(self, x, ytod, y_scaled=None, teacher_p=0.0):
        """x: (B,12,N,2), ytod: (B,12), y_scaled: (B,12,N) or None. Returns (B,12,N) scaled."""
        B = x.shape[0]
        sup = self.spatial(x)
        h = [x.new_zeros(B, self.N, self.hidden) for _ in range(self.layers)]
        for t in range(x.shape[1]):
            inp = x[:, t]
            for l, cell in enumerate(self.encoder):
                h[l] = cell(inp, h[l], sup)
                inp = h[l]
        prev = x.new_zeros(B, self.N)       # "GO" symbol (= mean speed after scaling)
        outs = []
        for t in range(self.out_len):
            inp = torch.stack([prev, ytod[:, t, None].expand(-1, self.N)], dim=-1)
            for l, cell in enumerate(self.decoder):
                h[l] = cell(inp, h[l], sup)
                inp = h[l]
            out = self.proj(inp).squeeze(-1)
            outs.append(out)
            if y_scaled is not None and teacher_p > 0 and random.random() < teacher_p:
                prev = y_scaled[:, t]
            else:
                prev = out
        return torch.stack(outs, dim=1)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
