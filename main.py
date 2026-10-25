import os
import random

import torch
from tqdm import tqdm

from model import block_size, create_model, generate
from tokenizer import SEPARATOR, build_vocab, decode, encode, load_merges, save_merges, train

# model architecture settings live in model.py (shared with chat.py)
# generation (sample printed after training)
temperature = 0.5
top_k = None
# data
data_files = ["data/arguments.txt", "data/conspiracy.txt"]
tokenizer_vocab_size = 1024
tokenizer_sample_chars = 2_000_000  # learn the merges on a sample: frequent pieces show up there too
# training
batch_size = 16
lr = 3e-4
max_steps = 7000
eval_interval = 350

device = "cuda" if torch.cuda.is_available() else "cpu"

# Mix the conversations of both files, so train and val each contain Troll AND Truther.
# Fixed seed: every run gets the same order, so data/tokens.pt stays valid.
conversations = []
for path in data_files:
    with open(path, encoding="utf-8") as f:
        conversations += [c.strip() for c in f.read().split(SEPARATOR) if c.strip()]
random.Random(0).shuffle(conversations)
text = "".join(c + "\n\n" + SEPARATOR + "\n\n" for c in conversations)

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

if os.path.exists("merges.txt"):
    merges = load_merges("merges.txt")
else:
    print(f"training tokenizer on the first {tokenizer_sample_chars:,} characters...")
    merges = train(text[:tokenizer_sample_chars], tokenizer_vocab_size)
    save_merges(merges, "merges.txt")
vocab = build_vocab(merges)
vocab_size = len(vocab)  # 256 bytes + 768 merges = 1024

if os.path.exists("data/tokens.pt"):
    data = torch.load("data/tokens.pt")
else:
    print("encoding all text (slow, only on the first run)...")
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


@torch.no_grad()
def estimate_loss():
    model.eval()  # dropout off while measuring
    out = {}
    for split in ["train", "val"]:
        losses = [model(*get_batch(split))[1].item() for _ in range(50)]
        out[split] = sum(losses) / len(losses)
    model.train()  # dropout back on for training
    return out


model = create_model(vocab_size).to(device)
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


start = torch.tensor([encode("\n", merges)], dtype=torch.long, device=device)
print(decode(generate(model, start, 300, temperature, top_k)[0].tolist(), vocab))
