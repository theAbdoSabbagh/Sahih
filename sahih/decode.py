"""Decode edits against original spans, including overlapping long-text windows."""

from dataclasses import dataclass

import torch
from safetensors.torch import load_file

from .edits import WORD, apply
from .tagger import Tagger


@dataclass(frozen=True)
class Edit:
    start: int
    end: int
    word: str
    gain: float


def render(text, edits, margin):
    parts, cursor = [], 0
    for edit in edits:
        if edit.gain > margin:
            parts.extend([text[cursor : edit.start], edit.word])
            cursor = edit.end
    return "".join(parts) + text[cursor:]


class Predictor(Tagger):
    def forward(self, ids):
        logits = super().forward(ids)
        if hasattr(self, "auxiliary"):
            logits = torch.lerp(logits, self.auxiliary(ids), self.cfg["mini_share"])
        return logits

    @torch.inference_mode()
    def candidates(self, texts):
        results = []
        for i in range(0, len(texts), self.cfg["batch"]):
            results.extend(self._chunk(texts[i : i + self.cfg["batch"]]))
        return results

    def _chunk(self, texts):
        enc = self.tokenizer(
            list(texts),
            max_length=self.cfg["length"],
            truncation=True,
            stride=32,
            return_overflowing_tokens=True,
            padding=True,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        ids = enc.input_ids.to(self.head.weight.device)
        logits = self(ids)
        best, labels = logits[:, :, 1:].max(-1)
        gains = (best - logits[:, :, 0]).tolist()
        labels = (labels + 1).tolist()
        # Prefer the window with the most surrounding context at each word end.
        by_end = [{} for _ in texts]
        for i, sample in enumerate(enc.overflow_to_sample_mapping.tolist()):
            length = int(enc.attention_mask[i].sum())
            for j, (_, end) in enumerate(enc.offset_mapping[i].tolist()):
                depth = min(j, length - 1 - j)
                if end and depth > by_end[sample].get(end, (-1,))[0]:
                    by_end[sample][end] = (depth, labels[i][j], gains[i][j])
        result = []
        for text, positions in zip(texts, by_end):
            edits = []
            for match in WORD.finditer(text):
                if match.end() not in positions:
                    continue
                _, label, gain = positions[match.end()]
                word = apply(match[0], self.cfg["tags"][label])
                if word != match[0]:
                    edits.append(Edit(*match.span(), word, gain))
            result.append(edits)
        return result

    def predict(self, texts, margin=None):
        if margin is None:
            margin = self.cfg.get("margin", 0)
        return [render(t, e, margin) for t, e in zip(texts, self.candidates(texts))]


def load_tagger(folder, cfg, primary=None, auxiliary=None):
    model = Predictor(cfg)
    if cfg.get("delta"):
        restore(model, primary or folder / "primary.safetensors")
        if cfg.get("mini_share", 0):
            model.auxiliary = Tagger(dict(cfg, backbone="mini"))
            restore(model.auxiliary, auxiliary or folder / "mini.safetensors")
    else:
        model.load_state_dict(load_file(folder / "tagger.safetensors"))
    return model.to("cuda" if torch.cuda.is_available() else "cpu").eval()


def restore(model, path):
    """Apply stored changes to the pinned encoder. Classifier weights are absolute."""
    state = load_file(path)
    for key, value in model.state_dict().items():
        if key.startswith("encoder."):
            state[key] = value + state[key].float()
    model.load_state_dict(state)
