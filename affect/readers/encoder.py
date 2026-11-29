"""NF_V, NF_A (French) and NN_V, NN_A (English): one fine-tuned from-scratch encoder per language.

A speech scores the word-weighted mean of its passages of about 64 words, each distinct passage scored once
(encoder.model.scores). Today's NF was fine-tuned on the French blend's own scores (recipe pseudo), NN on English
human ratings (recipe human). A folder holds reader.json, config.json, tokenizer.json and weights.pt, a state dict
read with weights_only=True. The device is cuda, mps or cpu (bf16 on mps, as the legacy ran); AFFECT_DEVICE=cpu
gives the legacy CPU scores to float precision.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Self

import numpy as np
import pandas as pd
import torch
from tokenizers import Tokenizer

from affect.core import Language, read_json, write_json
from affect.encoder.model import PASSAGE_WORDS, Config, Regressor, default_device, read_tokenizer, scores
from affect.readers import one_language_scores, write_manifest

COLUMNS = {Language.FRENCH: ("NF_V", "NF_A"), Language.ENGLISH: ("NN_V", "NN_A")}
RunSettings = dict[str, str | int | float | bool]


@dataclass
class EncoderReader:
    """A language's fine-tuned Regressor and tokenizer; rows in the other language score NaN."""

    language: Language
    model: Regressor
    tokenizer: Tokenizer
    run: RunSettings  # the settings that trained it, kept beside the weights
    device: torch.device = field(default_factory=default_device)
    passage_words: int = PASSAGE_WORDS
    columns: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        self.columns = COLUMNS[self.language]
        self.model.to(self.device).eval()

    def score(self, speeches: pd.DataFrame) -> pd.DataFrame:
        """Raw V and A of the speeches (columns source, text_spoken) in the reader's language, NaN on the others."""

        def predictions(own: pd.DataFrame) -> np.ndarray:
            return scores(self.model, self.tokenizer, own["text_spoken"].tolist(), self.device, self.passage_words)

        return one_language_scores(speeches, self.language, self.columns, predictions)

    def save(self, folder: Path) -> None:
        """config.json (model shape, language, passage size, run settings), tokenizer.json, weights.pt, reader.json."""
        folder.mkdir(parents=True, exist_ok=True)
        meta = {
            "model": asdict(self.model.enc.config),
            "language": self.language,
            "passage_words": self.passage_words,
            "run": self.run,
        }
        write_json(folder / "config.json", meta)
        self.tokenizer.save(str(folder / "tokenizer.json"))
        torch.save({k: v.cpu() for k, v in self.model.state_dict().items()}, folder / "weights.pt")
        write_manifest(folder, self)

    @classmethod
    def load(cls, folder: Path) -> Self:
        """The reader saved in `folder`, on default_device()."""
        meta = read_json(folder / "config.json")
        model = Regressor(Config(**meta["model"]))
        model.load_state_dict(torch.load(folder / "weights.pt", map_location="cpu", weights_only=True))
        language = Language(meta["language"])
        return cls(language, model, read_tokenizer(folder), meta["run"], passage_words=meta["passage_words"])
