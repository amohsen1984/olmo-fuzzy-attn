"""WikiText-2 data loading for language modelling.

Builds a word-level vocabulary (consistent with the SST-2 experiments) and
returns fixed-length chunks as (input_ids, targets) pairs.
"""
from __future__ import annotations

from collections import Counter
from typing import Tuple

import torch
from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

class Vocab:
    PAD  = "<pad>"   # 0
    UNK  = "<unk>"   # 1
    BOS  = "<bos>"   # 2 — prepended to every chunk
    EOS  = "<eos>"   # 3 — appended to every chunk

    def __init__(self, min_freq: int = 3):
        self.w2i: dict[str, int] = {
            self.PAD: 0, self.UNK: 1, self.BOS: 2, self.EOS: 3,
        }
        self.i2w: list[str] = [self.PAD, self.UNK, self.BOS, self.EOS]
        self.min_freq = min_freq

    def build(self, texts: list[str]) -> "Vocab":
        counter: Counter = Counter()
        for text in texts:
            counter.update(text.lower().split())
        for word, freq in sorted(counter.items()):
            if freq >= self.min_freq:
                self.w2i[word] = len(self.i2w)
                self.i2w.append(word)
        return self

    def encode(self, text: str) -> list[int]:
        return [self.w2i.get(w, 1) for w in text.lower().split()]

    def __len__(self) -> int:
        return len(self.i2w)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class LMDataset(Dataset):
    """Flattens all text into one token stream, then yields overlapping chunks."""

    def __init__(self, texts: list[str], vocab: Vocab, seq_len: int):
        tokens: list[int] = []
        for text in texts:
            if text.strip():
                tokens.extend(vocab.encode(text))
        # Flatten into non-overlapping windows of exactly seq_len + 1
        # (input = [0:seq_len], target = [1:seq_len+1])
        self.chunks: list[torch.Tensor] = []
        step = seq_len
        for start in range(0, len(tokens) - seq_len, step):
            chunk = tokens[start : start + seq_len + 1]
            if len(chunk) == seq_len + 1:
                self.chunks.append(torch.tensor(chunk, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.chunks)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        chunk = self.chunks[idx]
        return chunk[:-1], chunk[1:]        # input, target (shift by 1)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_lm_dataloaders(
    batch_size: int,
    seq_len: int,
    min_freq: int = 3,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, Vocab]:
    raw = load_dataset("wikitext", "wikitext-2-raw-v1")

    train_texts = raw["train"]["text"]
    val_texts   = raw["validation"]["text"]

    vocab = Vocab(min_freq=min_freq).build(train_texts)

    train_ds = LMDataset(train_texts, vocab, seq_len)
    val_ds   = LMDataset(val_texts,   vocab, seq_len)

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        generator=g, num_workers=0, pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=False,
    )

    return train_loader, val_loader, vocab
