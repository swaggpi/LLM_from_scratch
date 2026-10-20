import torch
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
