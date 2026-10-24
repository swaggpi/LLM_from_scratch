import torch
import torch.nn.functional as F
from torch import nn


# Linear Layer Class
class Linear(nn.Module):
    def __init__(self, input_size, output_size, bias=True):
        super().__init__()
        k = 1 / (input_size ** (1 / 2))
        self.weight = nn.Parameter(torch.empty(output_size, input_size).uniform_(-k, k))
        if bias:
            self.bias = nn.Parameter(torch.empty(output_size).uniform_(-k, k))
        else:
            self.bias = None

    def forward(self, x):
        res = x @ self.weight.T
        if self.bias is not None:
            res = res + self.bias
        return res


# Embedding Layer Class
class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_embeddings, embedding_dim))

    def forward(self, idx):
        return self.weight[idx]


class LayerNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight + self.bias


class Dropout(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        mask = torch.rand_like(x) > self.p
        return x * mask / (1 - self.p)


class CausalSelfAttention(nn.Module):
    tril: torch.Tensor

    def __init__(self, n_embd, num_heads, block_size, dropout):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = n_embd // num_heads
        self.qkv = Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = Linear(n_embd, n_embd)
        self.attn_dropout = Dropout(dropout)
        self.resid_dropout = Dropout(dropout)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.use_cache = False
        self.cache_k = None
        self.cache_v = None

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        q = q.view(B, T, self.num_heads, self.head_size).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_size).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_size).transpose(1, 2)

        if self.use_cache:
            if self.cache_k is not None and self.cache_v is not None:
                k = torch.cat([self.cache_k, k], dim=2)
                v = torch.cat([self.cache_v, v], dim=2)
            self.cache_k, self.cache_v = k, v

        scores = q @ k.transpose(-2, -1) * self.head_size**-0.5
        T_total = k.shape[2]
        scores = scores.masked_fill(
            self.tril[T_total - T : T_total, :T_total] == 0, float("-inf")
        )
        w = F.softmax(scores, dim=-1)
        w = self.attn_dropout(w)

        out = (w @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.fc1 = Linear(n_embd, 4 * n_embd)
        self.fc2 = Linear(4 * n_embd, n_embd)
        self.dropout = Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = torch.relu(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    def __init__(self, n_embd, num_heads, block_size, dropout):
        super().__init__()
        self.sa = CausalSelfAttention(n_embd, num_heads, block_size, dropout)
        self.ffwd = FeedForward(n_embd, dropout)
        self.ln1 = LayerNorm(n_embd)
        self.ln2 = LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x
