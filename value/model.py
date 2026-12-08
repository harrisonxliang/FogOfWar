"""Information-state value network for FoW chess (direction 1, Dec 7).

Input: the viewer-side features of belief/features.py (what we see now, what we
last saw on each square and how long ago, the enemy's remaining piece set, ply,
side to move) plus the rating gap between the two players. Output: win / draw /
loss logits for the viewer. Trained on game outcomes only, never on moves, so
it learns which information states win rather than imitating anyone.

The rating-gap token absorbs "who is playing" (a strong team's positions look
winning because a strong team plays them); at play time it is set to the
zero-gap bucket so the value judges the position, not the player.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

from belief.features import N_AGE, N_CUR, N_INV, N_LAST, N_PLY
from belief.model import Block

N_COUNT = 9            # enemy piece counts 0..8 per inventory slot
N_GAP = 21             # rating gap buckets of 50 Elo, clipped to +-500
GAP_ZERO = N_GAP // 2
N_R = 12               # absolute rating buckets of 100 Elo from 1200 (v2 rating conditioning)


def rating_bucket(elo):
    """Absolute rating (Elo) -> bucket 0..N_R-1 (tensor or array)."""
    return ((elo - 1200.0) / 100.0).round().clip(0, N_R - 1)


def gap_bucket(gap_elo):
    """Rating gap (viewer minus opponent, Elo) -> bucket index (tensor or array)."""
    b = (gap_elo / 50.0).round() + GAP_ZERO
    return b.clip(0, N_GAP - 1)


@dataclass
class ValueConfig:
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 512
    dropout: float = 0.1
    use_gap: bool = True
    n_aux: int = 0          # v1: auxiliary future-event heads (d4, d8, d16, drop2, king8)
    use_ratings: bool = False  # v2: own and opponent rating tokens (query as 'vs a strong opponent')


class ValueNet(nn.Module):
    def __init__(self, cfg: ValueConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.cur = nn.Embedding(N_CUR, d)
        self.last = nn.Embedding(N_LAST, d)
        self.age = nn.Embedding(N_AGE, d)
        self.pos = nn.Embedding(64, d)
        self.inv_type = nn.Embedding(N_INV, d)
        self.inv_count = nn.Embedding(N_COUNT, d)
        self.ply = nn.Embedding(N_PLY, d)
        self.to_move = nn.Embedding(2, d)
        self.gap = nn.Embedding(N_GAP, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.glob = nn.Embedding(3, d)          # marks the ply / to_move / gap tokens
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(d, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, 3)             # win, draw, loss (viewer)
        self.aux = nn.Linear(d, cfg.n_aux) if cfg.n_aux else None
        if cfg.use_ratings:
            self.own_r = nn.Embedding(N_R, d)
            self.opp_r = nn.Embedding(N_R, d)
            self.glob_r = nn.Embedding(2, d)
        self.register_buffer('sq_idx', torch.arange(64), persistent=False)
        self.register_buffer('inv_idx', torch.arange(N_INV), persistent=False)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, cur, last, age, inv, ply, to_move, gap, own_r=None, opp_r=None):
        return self.forward_all(cur, last, age, inv, ply, to_move, gap, own_r, opp_r)[0]

    def forward_all(self, cur, last, age, inv, ply, to_move, gap, own_r=None, opp_r=None):
        """(wdl logits, aux outputs or None)."""
        if not self.cfg.use_gap:
            gap = torch.full_like(gap, GAP_ZERO)
        B = cur.shape[0]
        sq = self.cur(cur) + self.last(last) + self.age(age) + self.pos(self.sq_idx)
        inv_tok = (self.inv_type(self.inv_idx) + self.inv_count(inv.clamp(0, N_COUNT - 1)))
        g = self.glob.weight
        extra = torch.stack([self.ply(ply) + g[0], self.to_move(to_move) + g[1], self.gap(gap) + g[2]], dim=1)
        parts = [self.cls.expand(B, -1, -1), sq, inv_tok, extra]
        if self.cfg.use_ratings:
            gr = self.glob_r.weight
            parts.append(torch.stack([self.own_r(own_r) + gr[0], self.opp_r(opp_r) + gr[1]], dim=1))
        x = torch.cat(parts, dim=1)   # [B, 1+64+7+3(+2), d]
        x = self.drop(x)
        for blk in self.blocks:
            x = blk(x)
        h = self.ln_f(x[:, 0])
        return self.head(h), (self.aux(h) if self.aux is not None else None)


def build(cfg: ValueConfig | dict) -> ValueNet:
    if isinstance(cfg, dict):
        cfg = ValueConfig(**cfg)
    return ValueNet(cfg)


def config_dict(cfg: ValueConfig) -> dict:
    return asdict(cfg)
