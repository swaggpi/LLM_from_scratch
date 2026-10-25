import os
from functools import partial
from multiprocessing import get_context

SEPARATOR = "<|endoftext|>"


def get_stats(ids):
    counts = {}
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge(ids, pair, new_id):
    out = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train(text, vocab_size):
    ids = list(text.encode("utf-8"))
    merges = {}
    for i in range(vocab_size - 256):
        stats = get_stats(ids)
        pair = max(stats, key=stats.get)
        new_id = 256 + i
        ids = merge(ids, pair, new_id)
        merges[pair] = new_id
    return merges


def build_vocab(merges):
    vocab = {i: bytes([i]) for i in range(256)}
    for (a, b), new_id in merges.items():
        vocab[new_id] = vocab[a] + vocab[b]
    vocab[separator_id(merges)] = SEPARATOR.encode("utf-8")
    return vocab


def separator_id(merges):
    return 256 + len(merges)


def decode(ids, vocab):
    data = b"".join(vocab[i] for i in ids)
    return data.decode("utf-8", errors="replace")


def encode(text, merges):
    ids = list(text.encode("utf-8"))
    for pair, new_id in merges.items():
        if len(ids) < 2:
            break
        ids = merge(ids, pair, new_id)
    return ids


def encode_corpus(text, merges):
    pieces = text.split(SEPARATOR)
    with get_context("fork").Pool() as pool:
        encoded = pool.map(partial(encode, merges=merges), pieces, chunksize=64)
    ids = []
    for i, piece in enumerate(encoded):
        if i > 0:
            ids.append(separator_id(merges))
        ids.extend(piece)
    return ids


def save_merges(merges, path):
    with open(path, "w") as f:
        for a, b in merges:
            f.write(f"{a} {b}\n")


def load_merges(path):
    merges = {}
    with open(path) as f:
        for i, line in enumerate(f):
            a, b = line.split()
            a, b = int(a), int(b)
            merges[(a, b)] = 256 + i
    return merges


if __name__ == "__main__":
    with open("data/arguments.txt", encoding="utf-8") as f:
        text = f.read()[:100_000]
    merges = train(text, 400)
    vocab = build_vocab(merges)
    for new_id in range(256, 266):
        print(new_id, repr(vocab[new_id].decode("utf-8", errors="replace")))
    ids = encode(text, merges)
    print("round trip:", decode(ids, vocab) == text)
    print(len(text.encode("utf-8")), "bytes ->", len(ids), "tokens")
