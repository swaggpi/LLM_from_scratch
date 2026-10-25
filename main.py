import os
import time

import torch
from tqdm import tqdm

from data import load_data
from model import block_size, create_model, generate
from tokenizer import build_vocab, decode, encode

# generation (sample printed after training)
temperature = 0.5
top_k = None
on_kaggle = "KAGGLE_KERNEL_RUN_TYPE" in os.environ
batch_size = 32 if on_kaggle else 8
lr = 3e-4
max_steps = 40000
max_hours = 7
eval_interval = 500
use_amp = on_kaggle

device = "cuda" if torch.cuda.is_available() else "cpu"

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

merges, data = load_data()
vocab = build_vocab(merges)
vocab_size = len(vocab)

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
    model.eval()
    out = {}
    for split in ["train", "val"]:
        losses = [model(*get_batch(split))[1].item() for _ in range(50)]
        out[split] = sum(losses) / len(losses)
    model.train()
    return out


model = create_model(vocab_size).to(device)
print(f"{next(model.parameters()).device} | batch {batch_size} | amp {use_amp}")

if os.path.exists("model.pt"):
    model.load_state_dict(torch.load("model.pt"))
    print("loaded model.pt")
else:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_val = float("inf")
    start_time = time.time()
    pbar = tqdm(range(max_steps))
    for step in pbar:
        xb, yb = get_batch("train")
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits, loss = model(xb, yb)
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if step % 10 == 0:
            pbar.set_postfix(loss=f"{loss.item():.3f}")
        out_of_time = time.time() - start_time > max_hours * 3600
        if step % eval_interval == 0 or step == max_steps - 1 or out_of_time:
            losses = estimate_loss()
            tqdm.write(f"EVAL step {step}: {losses}")
            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save(model.state_dict(), "model.pt")
                tqdm.write(f"  saved model.pt (new best val {best_val:.4f})")
        if out_of_time:
            tqdm.write(f"time limit of {max_hours} h reached at step {step}")
            break


start = torch.tensor([encode("\n", merges)], dtype=torch.long, device=device)
print(decode(generate(model, start, 300, temperature, top_k)[0].tolist(), vocab))
