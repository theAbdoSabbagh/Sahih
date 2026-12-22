"""Induce a compact edit vocabulary from training pairs only."""

import re
from collections import Counter
from os.path import commonprefix

WORD = re.compile(r"[ء-غف-يً-ْٰ]+")
KEEP = "="


def script(src, dst):
    if src == dst:
        return KEEP
    stem = commonprefix([src, dst])
    if len(stem) >= 2 and max(len(src), len(dst)) - len(stem) <= 4:
        return src[len(stem) :] + ">" + dst[len(stem) :]
    return ":" + dst


def apply(word, tag):
    if tag == KEEP:
        return word
    if tag.startswith(":"):
        return tag[1:]
    old, new = tag.split(">")
    cut = len(word) - len(old)
    if cut < 2 or not word.endswith(old):
        return word
    return word[:cut] + new


def aligned(text, target):
    for x, y in zip(re.finditer(r"\S+", text), target.split()):
        if WORD.fullmatch(x[0]) and WORD.fullmatch(y):
            yield x.end(), script(x[0], y)


def vocabulary(rows, minimum):
    counts = Counter(tag for x, y in rows for _, tag in aligned(x, y) if tag != KEEP)
    return [KEEP] + [tag for tag, n in counts.most_common() if n >= minimum]
