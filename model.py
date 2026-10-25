import torch
import torch.nn.functional as F
from torch import nn

from layers import Block, CausalSelfAttention, Embedding, LayerNorm, Linear

# model architecture (shared by training and chat, so a saved model.pt always fits)
block_size = 512
n_embd = 384
n_head = 6
n_layer = 6
dropout = 0.2


class Model1(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.table = Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.table(idx)
        if targets is None:
            return logits, None
        B, T, V = logits.shape
        loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))
        return logits, loss


class Model2(nn.Module):
    def __init__(self, vocab_size, n_embd, block_size, n_head, n_layer, dropout):
        super().__init__()
        self.block_size = block_size
        self.token_emb = Embedding(vocab_size, n_embd)
        self.pos_emb = Embedding(block_size, n_embd)
        self.lm_head = Linear(n_embd, vocab_size)
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]
        )
        self.ln_f = LayerNorm(n_embd)

    def set_cache(self, on):
        for m in self.modules():
            if isinstance(m, CausalSelfAttention):
                m.use_cache = on
                m.cache_k = None
                m.cache_v = None

    def forward(self, idx, targets=None, start_pos=0):
        B, T = idx.shape
        tok = self.token_emb(idx)
        pos = self.pos_emb(torch.arange(start_pos, start_pos + T, device=idx.device))
        x = tok + pos
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        if targets is None:
            return logits, None
        B, T, V = logits.shape
        loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))
        return logits, loss


def create_model(vocab_size):
    """Model2 with the architecture settings above."""
    return Model2(vocab_size, n_embd, block_size, n_head, n_layer, dropout)


def sample_helper(logits, temperature, top_k):
    logits = logits[:, -1, :] / temperature
    if top_k is not None:
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[:, [-1]]] = float("-inf")
    probs = F.softmax(logits, dim=-1)
    nxt = torch.multinomial(probs, num_samples=1)
    return nxt


@torch.no_grad()
def generate(model, idx, n_new, temperature=1.0, top_k=None):
    model.eval()
    for _ in range(n_new):
        logits, _ = model(idx[:, -model.block_size :])
        nxt = sample_helper(logits, temperature, top_k)

        idx = torch.cat([idx, nxt], dim=-1)
    return idx


@torch.no_grad()
def generate_cached(model, idx, n_new, temperature=1.0, top_k=None):
    model.eval()
    model.set_cache(True)
    ctx = idx[:, -model.block_size :]
    logits, _ = model(ctx)
    pos = ctx.shape[1]
    for _ in range(n_new):
        nxt = sample_helper(logits, temperature, top_k)
        idx = torch.cat([idx, nxt], dim=1)
        if pos == model.block_size:
            model.set_cache(True)
            ctx = idx[:, -(model.block_size // 2) :]
            logits, _ = model(ctx)
            pos = ctx.shape[1]
        else:
            logits, _ = model(nxt, start_pos=pos)
            pos += 1

    model.set_cache(False)
    return idx
