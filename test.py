import sys

import torch
from torch import nn

from layers import Embedding, LayerNorm, Linear

torch.manual_seed(0)  # same random numbers every run
failures = 0


def check(name, test):
    """Run test() (a function returning True/False); a crash counts as a failure."""
    global failures
    try:
        ok, error = bool(test()), ""
    except Exception as e:
        ok, error = False, f"  ({type(e).__name__}: {e})"
    print(f"{'PASS' if ok else 'FAIL'}  {name}{error}")
    if not ok:
        failures += 1


def compare(name, mine, ref, x):
    """Same weights + same input -> outputs and gradients must match."""
    # Weights start random, so copy theirs into yours. Both name them weight/bias,
    # so parameters() yields them in the same order.
    with torch.no_grad():
        for p_mine, p_ref in zip(mine.parameters(), ref.parameters()):
            p_mine.copy_(p_ref)

    def forward_and_backward():
        out_mine, out_ref = mine(x), ref(x)
        out_mine.sum().backward()
        out_ref.sum().backward()
        return out_mine.shape == out_ref.shape and torch.allclose(
            out_mine, out_ref, atol=1e-5
        )

    check(f"{name} forward", forward_and_backward)
    for (p_name, p_mine), p_ref in zip(mine.named_parameters(), ref.parameters()):
        check(
            f"{name} {p_name} grad",
            lambda: (
                p_mine.grad is not None
                and torch.allclose(p_mine.grad, p_ref.grad, atol=1e-5)
            ),
        )


# --- Linear ---
x = torch.randn(4, 8, 32)  # (B, T, C)
compare("Linear 32->16", Linear(32, 16), nn.Linear(32, 16), x)
compare(
    "Linear 32->32", Linear(32, 32), nn.Linear(32, 32), x
)  # equal sizes hide a missing .T
compare("Linear no bias", Linear(32, 16, bias=False), nn.Linear(32, 16, bias=False), x)


def linear_by_hand():
    lin = Linear(3, 2)
    with torch.no_grad():
        lin.weight.copy_(torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]))
        lin.bias.copy_(torch.tensor([0.5, -1.0]))
    return torch.allclose(lin(torch.tensor([1.0, 2.0, 3.0])), torch.tensor([4.5, 1.0]))


def linear_init():
    w = Linear(1000, 500).weight
    k = 1 / 1000**0.5
    return w.min() >= -k and w.max() <= k and w.max() > 0.9 * k


check("Linear by hand [4.5, 1.0]", linear_by_hand)
check("Linear init within ±1/sqrt(in)", linear_init)

# --- Embedding ---
idx = torch.randint(0, 10, (4, 8))  # (B, T) token IDs
compare("Embedding", Embedding(10, 32), nn.Embedding(10, 32), idx)


def embedding_init():
    e = Embedding(1000, 500).weight
    return abs(e.mean()) < 0.01 and abs(e.std() - 1) < 0.01


check("Embedding init mean≈0 std≈1", embedding_init)

# --- LayerNorm ---
ref = nn.LayerNorm(32)
with (
    torch.no_grad()
):  # non-default values, otherwise a missing "+ bias" or "* weight" goes unnoticed
    ref.weight.uniform_(0.5, 1.5)
    ref.bias.uniform_(-1, 1)
compare("LayerNorm", LayerNorm(32), ref, torch.randn(4, 8, 32))

check(
    "LayerNorm by hand [-1.225, 0, 1.225]",
    lambda: torch.allclose(
        LayerNorm(3)(torch.tensor([2.0, 4.0, 6.0])),
        torch.tensor([-1.2247, 0.0, 1.2247]),
        atol=1e-4,
    ),
)

print(f"\n{failures} failure(s)" if failures else "\nAll checks passed")
sys.exit(1 if failures else 0)
