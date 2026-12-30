"""Mini LLM: a tiny transformer with modern (2025-2026) architecture tricks + the Muon optimizer.

Architecture (preset="modern"):
  * RMSNorm pre-norm (parameter-free), RoPE, QK-norm              -- Llama / Qwen3 / Gemma 3
  * sigmoid output gate on attention, per head                      -- Qwen3-Next / Qwen4 "gated attention"
  * ReLU^2 MLP (4x), no biases, no dropout                          -- modded-nanogpt / nanochat
  * zero-init attention-out and MLP-down projections                -- modded-nanogpt
  * x0 skip: every block mixes in the (normed) token embedding      -- modded-nanogpt / nanochat
  * "smear": gated 1-token look-back on the embedding               -- modded-nanogpt
  * tied input/output embedding + logit softcap 15                  -- Gemma 2 / modded-nanogpt
preset="gpt2" gives the classic GPT-2 / nanoGPT baseline (LayerNorm, GELU, learned positions, biases).
"""
import math
from dataclasses import dataclass, asdict
import torch, torch.nn as nn, torch.nn.functional as F


@dataclass
class Config:
    preset: str = 'modern'   # 'modern' | 'gpt2'
    V: int = 4096            # vocab size
    d: int = 256             # width
    L: int = 6               # layers
    H: int = 4               # heads
    T: int = 256             # context length
    qknorm: int = 1
    relu2: int = 1
    softcap: float = 15.0
    x0: int = 1
    gate: int = 1
    smear: int = 1
    bigram: int = 0          # hashed bigram embedding (did not help at this scale)

    def __post_init__(self):
        if self.preset == 'gpt2':
            self.qknorm = self.relu2 = self.x0 = self.gate = self.smear = self.bigram = 0
            self.softcap = 0

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


def rms(x):
    return F.rms_norm(x, (x.size(-1),))


class Rotary(nn.Module):
    def __init__(self, hd, T):
        super().__init__()
        f = 1.0 / (10000 ** (torch.arange(0, hd, 2).float() / hd))
        t = torch.outer(torch.arange(T).float(), f)
        self.register_buffer('cos', t.cos()[None, :, None, :], persistent=False)
        self.register_buffer('sin', t.sin()[None, :, None, :], persistent=False)

    def forward(self, x):  # x: B T H hd
        T = x.size(1)
        c, s = self.cos[:, :T].to(x.dtype), self.sin[:, :T].to(x.dtype)
        x1, x2 = x.chunk(2, -1)
        return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1)


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c; modern = c.preset == 'modern'
        d, self.H = c.d, c.H; self.hd = d // c.H
        self.qkv = nn.Linear(d, 3 * d, bias=not modern)
        self.o = nn.Linear(d, d, bias=not modern)
        self.up = nn.Linear(d, 4 * d, bias=not modern)
        self.down = nn.Linear(4 * d, d, bias=not modern)
        if not modern:
            self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        if c.gate:  # starts almost open: sigmoid(2) = 0.88
            self.g = nn.Linear(d, c.H, bias=True); nn.init.zeros_(self.g.weight); nn.init.constant_(self.g.bias, 2.0)
        if c.x0:
            self.lam = nn.Parameter(torch.tensor([1.0, 0.0]))
        self.rot = Rotary(self.hd, c.T) if modern else None

    def norm(self, x, i):
        if self.c.preset == 'modern': return rms(x)
        return (self.ln1 if i == 0 else self.ln2)(x)

    def forward(self, x, x0):
        c = self.c
        if c.x0: x = self.lam[0] * x + self.lam[1] * x0
        B, T, C = x.shape
        h = self.norm(x, 0)
        q, k, v = self.qkv(h).view(B, T, 3, self.H, self.hd).unbind(2)
        if c.qknorm: q, k = rms(q), rms(k)
        if self.rot is not None: q, k = self.rot(q), self.rot(k)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        y = y.transpose(1, 2)
        if c.gate: y = y * torch.sigmoid(self.g(h)).unsqueeze(-1)
        x = x + self.o(y.reshape(B, T, C))
        h = self.up(self.norm(x, 1))
        h = F.relu(h).square() if c.relu2 else F.gelu(h)
        return x + self.down(h)


class GPT(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c; modern = c.preset == 'modern'
        self.emb = nn.Embedding(c.V, c.d)
        if not modern:
            self.pos = nn.Embedding(c.T, c.d); self.lnf = nn.LayerNorm(c.d)
        if c.smear:  # gate computed from the first 12 dims of the embedding, starts mostly closed
            self.smear = nn.Linear(12, 1, bias=True); nn.init.zeros_(self.smear.weight); nn.init.constant_(self.smear.bias, -3.0)
        if c.bigram:
            self.big = nn.Embedding(c.V * 4, c.d); nn.init.zeros_(self.big.weight)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.L)])
        self.apply(self._init)
        for b in self.blocks:
            for w in (b.o.weight, b.down.weight):
                if modern: nn.init.zeros_(w)                              # zero-init residual projections
                else: nn.init.normal_(w, std=0.02 / math.sqrt(2 * c.L))   # GPT-2 scaled init

    def _init(self, m):
        modern = self.c.preset == 'modern'
        if isinstance(m, nn.Linear) and m.weight.shape[0] > 12:
            nn.init.normal_(m.weight, std=(1 / math.sqrt(m.in_features)) if modern else 0.02)
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=1.0 if modern else 0.02)

    def forward(self, idx, tgt=None):
        c = self.c; modern = c.preset == 'modern'
        x = self.emb(idx)
        if not modern: x = x + self.pos(torch.arange(idx.size(1)))
        if c.bigram:
            prev = F.pad(idx[:, :-1], (1, 0))
            x = x + self.big((prev * 1000003 + idx) % (c.V * 4))
        if c.smear:
            gate = torch.sigmoid(self.smear(x[:, 1:, :12]))
            x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], 1)
        if modern: x = rms(x)
        x0 = x
        for b in self.blocks: x = b(x, x0)
        x = rms(x) if modern else self.lnf(x)
        logits = F.linear(x, self.emb.weight)                      # tied head
        if modern: logits = logits / math.sqrt(c.d) * 4            # std-1 embeddings -> O(1) logits
        if c.softcap: logits = c.softcap * torch.tanh(logits / c.softcap)
        if tgt is None: return logits
        return F.cross_entropy(logits.float().view(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100)


# ---------------- Muon: momentum + Newton-Schulz orthogonalisation of each 2D update ----------------
def newton_schulz5(G, steps=5, bf16=True):
    a, b, c = 3.4445, -4.7750, 2.0315   # Keller Jordan's quintic coefficients
    X = G.bfloat16() if bf16 else G.float()
    tr = X.size(0) > X.size(1)
    if tr: X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return (X.T if tr else X).to(G.dtype)


class Muon(torch.optim.Optimizer):
    """Use for hidden 2D weight matrices only; embeddings, gains and scalars go to AdamW."""
    def __init__(self, params, lr=0.03, momentum=0.95, bf16=True):
        super().__init__(params, dict(lr=lr, momentum=momentum)); self.bf16 = bf16

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g['params']:
                if p.grad is None: continue
                st = self.state[p]
                if 'm' not in st: st['m'] = torch.zeros_like(p)
                m = st['m']; m.lerp_(p.grad, 1 - g['momentum'])
                u = p.grad.lerp(m, g['momentum'])                     # Nesterov
                if p.shape[0] == 3 * p.shape[1]:                      # fused qkv: orthogonalise q, k, v separately
                    u = torch.cat([newton_schulz5(x, bf16=self.bf16) for x in u.chunk(3, 0)]); scale = 1.0
                else:
                    u = newton_schulz5(u, bf16=self.bf16); scale = max(1, p.size(0) / p.size(1)) ** 0.5
                p.add_(u, alpha=-g['lr'] * scale)


def make_optimizers(model, muon=True, muon_lr=0.03, adam_lr=0.03, adamw_lr=3e-3, bf16=True):
    """Muon for hidden matrices + AdamW for the rest (modern), or plain AdamW (baseline)."""
    if muon:
        hidden = [p for n, p in model.named_parameters() if p.ndim == 2 and 'blocks' in n and p.shape[0] > 12]
        hid = {id(p) for p in hidden}
        emb = [model.emb.weight] + ([model.big.weight] if model.c.bigram else [])
        rest = [p for p in model.parameters() if id(p) not in hid and all(p is not e for e in emb)]
        opts = [Muon(hidden, lr=muon_lr, bf16=bf16),
                torch.optim.AdamW([dict(params=emb, lr=adam_lr), dict(params=rest, lr=adam_lr * 2)],
                                  betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0)]
    else:
        decay = [p for p in model.parameters() if p.ndim >= 2]
        nod = [p for p in model.parameters() if p.ndim < 2]
        opts = [torch.optim.AdamW([dict(params=decay, weight_decay=0.1), dict(params=nod, weight_decay=0.0)],
                                  lr=adamw_lr, betas=(0.9, 0.95))]
    for o in opts:
        for g in o.param_groups: g['base_lr'] = g['lr']
    return opts


def load(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = Config.from_dict(ck['args'] if 'args' in ck else ck['config'])
    m = GPT(cfg); m.load_state_dict(ck['model']); m.eval()
    return m, cfg
