"""Text helpers shared across owners: the word pattern of the readers, the cut of consecutive pieces into chunks.

Pure Python: the readers' processes and the encoder's import it alike. The validation grouping form of a text is the
preprocessing skill's (lib.text_rules.group_text), imported where needed, never copied here.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

WORD = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")  # a word in either language: surface, lexicon and word2vec read it


def chunks(pieces: Iterable[str], words: int) -> list[str]:
    """Consecutive pieces (sentences, lines) joined by a space into chunks of at least `words` words, the tail shorter."""
    out, current, count = [], [], 0
    for piece in pieces:
        current.append(piece)
        count += len(piece.split())
        if count >= words:
            out.append(" ".join(current))
            current, count = [], 0
    if current:
        out.append(" ".join(current))
    return out
