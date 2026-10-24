import torch
import torch.nn.functional as F

from layers import Linear

torch.manual_seed(0)
"""
B, T, C = 4, 8, 2
x = torch.randn(B, T, C)

out1 = torch.zeros(B, T, C)
for b in range(B):
    for t in range(T):
        out1[b, t] = x[b, : t + 1].mean(dim=0)

print(out1)

w = torch.tril(torch.ones(T, T))
w = w / w.sum(dim=1, keepdim=True)

print(w)

out2 = w @ x

print(out2)


tril = torch.tril(torch.ones(T, T))
scores = torch.zeros(T, T)
scores = scores.masked_fill(tril == 0, float("-inf"))
w2 = F.softmax(scores, dim=-1)
print(w2)
print(torch.allclose(w2, w))
"""


B, T, C = 4, 8, 32
head_size = 16
x = torch.randn(B, T, C)

query = Linear(C, head_size, bias=False)
key = Linear(C, head_size, bias=False)
value = Linear(C, head_size, bias=False)

q = query(x)
k = key(x)
v = value(x)
scores = q @ k.transpose(-2, -1) * head_size**-0.5

tril = torch.tril(torch.ones(T, T))
scores = scores.masked_fill(tril == 0, float("-inf"))
w = F.softmax(scores, dim=-1)

out = w @ v

print(out.shape)
