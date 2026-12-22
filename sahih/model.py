"""One masked context per editable word, with a low-rank MLM update."""
import json
import re
from pathlib import Path

import torch
from torch import nn
from transformers import BertForMaskedLM, BertTokenizerFast

from .download import base, medium


def read(path):
    return json.loads(Path(path).read_text("utf8"))


class Corrector(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        larger = cfg.get("backbone") == "medium"
        (medium if larger else base)()
        path = "data/medium" if larger else "data/base"
        self.cfg = cfg
        self.words = cfg["words"].split()
        self.ids = {w: i for i, w in enumerate(self.words)}
        self.tokenizer = BertTokenizerFast.from_pretrained(path)
        self.lm = BertForMaskedLM.from_pretrained(path).eval().requires_grad_(False)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.lm.to(self.device)
        pred = self.lm.cls.predictions
        # Average output rows for multi-piece candidates (e.g. فاء).
        pieces = [self.tokenizer.encode(w, add_special_tokens=False) for w in self.words]
        self.weight = torch.stack([pred.decoder.weight[p].mean(0) for p in pieces])
        self.bias = torch.stack([pred.bias[p].mean() for p in pieces])
        size, rank = self.weight.shape[1], cfg["rank"]
        self.adapter = nn.ModuleDict({
            "down": nn.Linear(size, rank, bias=False),
            "up": nn.Linear(rank, size, bias=False),
            "prior": nn.Embedding(len(self.words), len(self.words)),
        }).to(self.device)
        nn.init.zeros_(self.adapter.up.weight)
        nn.init.zeros_(self.adapter.prior.weight)

    def sites(self, text):
        tok = self.tokenizer
        width = self.cfg["window"]
        spans = list(re.finditer(r"\w+", text))
        matches = [(i, m) for i, m in enumerate(spans) if m[0] in self.ids]
        if not matches:
            return
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
        tokens = enc.input_ids
        starts = {a: i for i, (a, b) in enumerate(enc.offset_mapping)}
        ends = {b: i for i, (a, b) in enumerate(enc.offset_mapping)}
        for _, m in matches:
            a, b = m.span()
            if a not in starts or b not in ends:
                continue
            left, right = tokens[:starts[a]], tokens[ends[b] + 1:]
            room = width - 3
            n = min(len(left), max(room // 2, room - len(right)))
            seq = [tok.cls_token_id] + left[len(left) - n:] + [tok.mask_token_id]
            seq += right[:room - n] + [tok.sep_token_id]
            yield (a, b), self.ids[m[0]], n + 1, seq

    @torch.no_grad()
    def encode(self, sites):
        rows = []
        batch = self.cfg["batch"]
        for start in range(0, len(sites), batch):
            chunk = sites[start:start + batch]
            length = max(len(s[3]) for s in chunk)
            x = torch.tensor([s[3] + [0] * (length - len(s[3])) for s in chunk], device=self.device)
            h = self.lm.bert(x, attention_mask=x.ne(0)).last_hidden_state
            rows.append(h[range(len(chunk)), [s[2] for s in chunk]])
        return torch.cat(rows), torch.tensor([s[1] for s in sites], device=self.device)

    def forward(self, h, source, tuned=True):
        transform = self.lm.cls.predictions.transform
        z = transform.dense(h)
        if tuned:
            z = z + self.adapter.up(self.adapter.down(h))
        z = transform.LayerNorm(transform.transform_act_fn(z))
        logits = nn.functional.linear(z, self.weight, self.bias)
        return logits + self.adapter.prior(source) if tuned else logits

    @torch.no_grad()
    def rank(self, texts, tuned=True):
        all_sites = [list(self.sites(t)) for t in texts]
        flat = [s for row in all_sites for s in row]
        if not flat:
            return all_sites, None, None
        h, source = self.encode(flat)
        logits = self(h, source, tuned)
        return all_sites, logits, source

    def predict(self, texts, tuned=True, margin=0.0):
        return self.decode(texts, self.rank(texts, tuned), margin)

    def decode(self, texts, ranked, margin):
        all_sites, scores, source = ranked
        if scores is None:
            return list(texts)
        logits = scores.clone()
        logits[torch.arange(len(source), device=self.device), source] += margin
        choices = iter(logits.argmax(1).tolist())
        outputs = []
        for text, row in zip(texts, all_sites):
            edits = [(span, self.words[next(choices)]) for span, *_ in row]
            for (a, b), word in reversed(edits):
                text = text[:a] + word + text[b:]
            outputs.append(text)
        return outputs
