import torch

from model import create_model, generate_cached
from tokenizer import build_vocab, decode, encode, load_merges

device = "cuda" if torch.cuda.is_available() else "cpu"
merges = load_merges("merges.txt")
vocab = build_vocab(merges)
vocab_size = len(vocab)
model = create_model(vocab_size).to(device)
model.load_state_dict(torch.load("model.pt"))

history = ""
while True:
    user = input("Romeo: ")
    if user == "quit" or user == "exit":
        break
    history += f"Romeo:\n{user}\n\nJuliet:\n"
    idx = torch.tensor([encode(history, merges)], dtype=torch.long, device=device)
    out = generate_cached(model, idx, 150, temperature=0.8, top_k=50)
    reply = decode(out[0, idx.shape[1] :].tolist(), vocab)
    reply = reply.split("\n\n")[0]
    print("\nJuliet: " + reply + "\n")
    history += reply + "\n\n"
