import os

import torch
import torch.nn.functional as F
from torch import nn
from tqdm import tqdm

from layers import Block, CausalSelfAttention, Embedding, LayerNorm, Linear
from tokenizer import build_vocab, decode, encode, load_merges

# model
block_size = 512
n_embd = 384
n_head = 6
n_layer = 6
dropout = 0.2
temperature = 0.5
top_k = None
# training
batch_size = 16
lr = 3e-4
max_steps = 7000
eval_interval = 350

device = "cuda" if torch.cuda.is_available() else "cpu"

with open("data/input.txt", encoding="utf-8") as f:
    text = f.read()

"""
#Old tokenizer
chars = sorted(set(text))
vocab_size = len(chars)
string_to_int = {char: i for i, char in enumerate(chars)}
int_to_string = {i: char for i, char in enumerate(chars)}


def encode(s: str):
    return [string_to_int[char] for char in s]


def decode(l: list[int]):
    return "".join(int_to_string[i] for i in l)
"""

merges = load_merges("merges.txt")
vocab = build_vocab(merges)
vocab_size = len(vocab)  # 256 bytes + 768 merges = 1024

if os.path.exists("data/tokens.pt"):
    data = torch.load("data/tokens.pt")
else:
    data = torch.tensor(encode(text, merges), dtype=torch.long)
    torch.save(data, "data/tokens.pt")

n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]


def get_batch(type):
    d = train_data if type == "train" else val_data
    ix = torch.randint(0, len(d) - block_size, (batch_size,))
    x = torch.stack([d[i : i + block_size] for i in ix])
    y = torch.stack([d[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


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


@torch.no_grad()
def estimate_loss():
    model.eval()  # dropout off while measuring
    out = {}
    for split in ["train", "val"]:
        losses = [model(*get_batch(split))[1].item() for _ in range(50)]
        out[split] = sum(losses) / len(losses)
    model.train()  # dropout back on for training
    return out


model = Model2(vocab_size, n_embd, block_size, n_head, n_layer, dropout).to(device)
print(next(model.parameters()).device)

if os.path.exists("model.pt"):
    model.load_state_dict(torch.load("model.pt"))
    print("loaded model.pt")
else:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    best_val = float("inf")
    pbar = tqdm(range(max_steps))
    for step in pbar:
        xb, yb = get_batch("train")
        logits, loss = model(xb, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 10 == 0:  # loss.item() waits for the GPU, so not every step
            pbar.set_postfix(loss=f"{loss.item():.3f}")
        if step % eval_interval == 0 or step == max_steps - 1:
            losses = estimate_loss()
            tqdm.write(
                f"EVAL step {step}: {losses}"
            )  # prints above the bar without breaking it
            if (
                losses["val"] < best_val
            ):  # keep only the best model, so late overfitting can't overwrite it
                best_val = losses["val"]
                torch.save(model.state_dict(), "model.pt")
                tqdm.write(f"  saved model.pt (new best val {best_val:.4f})")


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
        logits, _ = model(idx[:, -block_size:])
        nxt = sample_helper(logits, temperature, top_k)

        idx = torch.cat([idx, nxt], dim=-1)
    return idx


@torch.no_grad()
def generate_cached(model, idx, n_new, temperature=1.0, top_k=None):
    model.eval()
    model.set_cache(True)
    ctx = idx[:, -block_size:]
    logits, _ = model(ctx)
    pos = ctx.shape[1]
    for _ in range(n_new):
        nxt = sample_helper(logits, temperature, top_k)
        idx = torch.cat([idx, nxt], dim=1)
        if pos == block_size:
            model.set_cache(True)
            ctx = idx[:, -(block_size // 2) :]
            logits, _ = model(ctx)
            pos = ctx.shape[1]
        else:
            logits, _ = model(nxt, start_pos=pos)
            pos += 1

    model.set_cache(False)
    return idx


start = torch.tensor([encode("\n", merges)], dtype=torch.long, device=device)
print(decode(generate(model, start, 300, temperature, top_k)[0].tolist(), vocab))
