"""Contextual edit classification at the final WordPiece of each Arabic word."""

import torch
from torch import nn
from transformers import BertModel, BertTokenizerFast

from .download import base, medium
from .edits import aligned


class Tagger(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        larger = cfg.get("backbone") == "medium"
        (medium if larger else base)()
        path = "data/medium" if larger else "data/base"
        self.cfg = cfg
        self.tokenizer = BertTokenizerFast.from_pretrained(path)
        self.encoder = BertModel.from_pretrained(path, add_pooling_layer=False)
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(self.encoder.config.hidden_size, len(cfg["tags"]))

    def forward(self, ids):
        states = self.encoder(ids, attention_mask=ids.ne(0)).last_hidden_state
        return self.head(self.dropout(states))

    def features(self, rows):
        mapping = {tag: i for i, tag in enumerate(self.cfg["tags"])}
        batches = []
        for start in range(0, len(rows), 1024):
            chunk = rows[start : start + 1024]
            enc = self.tokenizer(
                [x for x, _ in chunk],
                truncation=True,
                max_length=self.cfg["length"],
                return_offsets_mapping=True,
            )
            for (text, target), tokens, offsets in zip(chunk, enc.input_ids, enc.offset_mapping):
                labels = {end: mapping.get(tag, -100) for end, tag in aligned(text, target)}
                batches.append((tokens, [labels.get(b, -100) for _, b in offsets]))
        batches.sort(key=lambda pair: len(pair[0]))
        size = self.cfg["batch"]
        for start in range(0, len(batches), size):
            chunk = batches[start : start + size]
            width = len(chunk[-1][0])
            yield tuple(
                torch.tensor([row[i] + [pad] * (width - len(row[i])) for row in chunk])
                for i, pad in enumerate([0, -100])
            )
