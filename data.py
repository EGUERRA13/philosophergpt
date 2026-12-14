"""Data loading for the tagged philosopher model.

Each training example comes from ONE passage:
  [tradition tag][author tag] text... <|end|>
  - with probability P_START the window starts at the passage start (tags + text),
  - otherwise it starts at a random offset inside the passage (no tags visible).
Examples are padded to block_size + 1 with <|pad|>; padded targets are ignored
in the loss (use ignore_index=-100 in cross_entropy).

Tag dropout (training only): both tags 50%, tradition only 20%, author only 20%,
none 10%.
"""
import json, random
import torch

P_START = 0.7
IGNORE = -100


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


class Vocab:
    def __init__(self, train_records):
        traditions = sorted({r["tradition"] for r in train_records if r["tradition"]})
        authors = sorted({r["author"] for r in train_records if r["author"]})
        self.specials = (["<|pad|>", "<|unk|>", "<|end|>"]
                         + [f"<|{t}|>" for t in traditions]
                         + [f"<|{a}|>" for a in authors])
        chars = sorted({c for r in train_records for c in r["text"]})  # train only
        self.stoi = {s: i for i, s in enumerate(self.specials)}
        self.stoi.update({c: i + len(self.specials) for i, c in enumerate(chars)})
        self.itos = {i: s for s, i in self.stoi.items()}
        self.pad, self.unk, self.end = (self.stoi[s] for s in ("<|pad|>", "<|unk|>", "<|end|>"))

    def __len__(self):
        return len(self.stoi)

    def encode_text(self, text):
        return [self.stoi.get(c, self.unk) for c in text]

    def tag_ids(self, tradition=None, author=None):
        ids = []
        if tradition: ids.append(self.stoi[f"<|{tradition}|>"])
        if author: ids.append(self.stoi[f"<|{author}|>"])
        return ids

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids if i != self.pad)


def sample_tags(rec, train=True):
    t, a = rec["tradition"], rec["author"]
    if not train:
        return t, a  # validation: always full tags
    r = random.random()
    if r < 0.50: return t, a
    if r < 0.70: return t, None
    if r < 0.90: return None, a
    return None, None


def make_example(rec, vocab, block_size, train=True):
    tags = vocab.tag_ids(*sample_tags(rec, train))
    body = vocab.encode_text(rec["text"]) + [vocab.end]
    if random.random() < P_START or not train:
        seq = tags + body
    else:
        seq = body[random.randrange(len(body)):]
    seq = seq[: block_size + 1]
    seq = seq + [vocab.pad] * (block_size + 1 - len(seq))
    x = torch.tensor(seq[:-1])
    y = torch.tensor([t if t != vocab.pad else IGNORE for t in seq[1:]])
    return x, y


def get_batch(records, vocab, block_size, batch_size, train=True, device="cpu"):
    pairs = [make_example(random.choice(records), vocab, block_size, train)
             for _ in range(batch_size)]
    x = torch.stack([p[0] for p in pairs]).to(device)
    y = torch.stack([p[1] for p in pairs]).to(device)
    return x, y


# loss = F.cross_entropy(logits.view(-1, V), y.view(-1), ignore_index=-100)

if __name__ == "__main__":  # smoke test
    train = load("data/train.jsonl")
    vocab = Vocab(train)
    x, y = get_batch(train, vocab, block_size=512, batch_size=4)
    print("vocab size:", len(vocab), "| batch:", tuple(x.shape))
    print(repr(vocab.decode(x[0].tolist())[:120]))