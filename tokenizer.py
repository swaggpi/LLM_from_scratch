import os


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
    return vocab


def decode(ids, vocab):
    data = b"".join(vocab[i] for i in ids)
    return data.decode("utf-8", errors="replace")


def encode(text, merges):
    ids = list(text.encode("utf-8"))
    while len(ids) >= 2:
        stats = get_stats(ids)
        pair = min(stats, key=lambda p: merges.get(p, float("inf")))
        if pair not in merges:
            break
        ids = merge(ids, pair, merges[pair])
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
    with open("data/input.txt", encoding="utf-8") as f:
        text = f.read()
    if os.path.exists("merges.txt"):
        merges = load_merges("merges.txt")
        print("loaded merges.txt")
    else:
        merges = train(text, 1024)
        save_merges(merges, "merges.txt")
        print("trained and saved merges.txt")
    print("save/load round trip:", load_merges("merges.txt") == merges)
    vocab = build_vocab(merges)
    for new_id in range(256, 266):
        print(new_id, repr(vocab[new_id].decode("utf-8", errors="replace")))

    ids = encode(text, merges)
    print(decode(ids, vocab) == text)
    print(len(text.encode("utf-8")), "bytes ->", len(ids), "tokens")
    print(decode(encode("hello world", merges), vocab))
