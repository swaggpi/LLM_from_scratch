import os
import random

import torch

from tokenizer import SEPARATOR, build_vocab, encode_corpus, load_merges, save_merges, train

data_files = ["data/arguments.txt", "data/conspiracy.txt"]
tokenizer_vocab_size = 1024
tokenizer_sample_chars = 2_000_000
merges_path = "merges.txt"
tokens_path = "data/tokens.pt"


def load_text():
    conversations = []
    for path in data_files:
        with open(path, encoding="utf-8") as f:
            conversations += [c.strip() for c in f.read().split(SEPARATOR) if c.strip()]
    random.Random(0).shuffle(conversations)
    return "".join(c + "\n\n" + SEPARATOR + "\n\n" for c in conversations)


def load_data():
    if os.path.exists(merges_path) and os.path.exists(tokens_path):
        return load_merges(merges_path), torch.load(tokens_path).long()
    text = load_text()
    if os.path.exists(merges_path):
        merges = load_merges(merges_path)
    else:
        print(f"training tokenizer on the first {tokenizer_sample_chars:,} characters...")
        merges = train(text[:tokenizer_sample_chars].replace(SEPARATOR, ""), tokenizer_vocab_size)
        save_merges(merges, merges_path)
    print("encoding all text...")
    data = torch.tensor(encode_corpus(text, merges), dtype=torch.int16)
    torch.save(data, tokens_path)
    return merges, data.long()


if __name__ == "__main__":
    merges, data = load_data()
    print(f"{len(data):,} tokens, vocab size {len(build_vocab(merges))}")
