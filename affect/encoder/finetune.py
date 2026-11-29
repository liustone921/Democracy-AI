"""Fine-tunes a pretrained encoder (pretrain.py) into the Regressor a reader scores speeches with.

Recipes: human (English: EmoBank and Facebook-VA training rows, z within corpus; today's NN), pseudo (the blend's own
z scores of our speeches, each passage trained on its speech's targets; today's NF), french (Cochrane's French
originals, French tweets and French word norms, each set z-scored on its own rows). Every fit trains on at most `cap`
passages of a text with masked MSE and keeps the epoch a grouped 10 % holdout scores best.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from tokenizers import Tokenizer
from torch import Tensor

from affect import ratings
from affect.core import SEED, Axis, Language, languages, write_json
from affect.encoder.corpus import readable_speeches
from affect.encoder.model import (
    FINETUNING_BF16,
    Config,
    Regressor,
    collate,
    default_device,
    encode,
    mixed_precision,
    passages,
    read_config,
    read_tokenizer,
    scores,
)
from affect.paths import PUBLIC
from affect.readers.encoder import EncoderReader

# isort: split
from lib.text_rules import group_text  # the skill's package, on the import path once affect.paths is imported

COCHRANE = ratings.Corpus.COCHRANE


class Recipe(StrEnum):
    """What the regressor learns: human ratings in English, the blend's scores of our speeches, French ratings."""

    HUMAN = "human"
    PSEUDO = "pseudo"
    FRENCH = "french"


@dataclass(frozen=True)
class Settings:
    """A fine-tuning run: the legacy nn_finetune defaults, the recipe's options and the reports it writes."""

    recipe: Recipe
    epochs: int = 4
    batch: int = 32
    lr: float = 1e-4  # the head learns 10 times faster
    holdout: float = 0.1  # grouped share kept out to pick the best epoch
    cap: int = 4  # passages trained per text, 0 for all
    max_steps: int = 0  # optimizer steps per fit (a smoke run)
    seed_offset: int = 0  # 1 for a second seed
    cochrane: int = 0  # human, french: Cochrane's training snippets, repeated this many times (french: at least once)
    parlasent: bool = False  # human: ParlaSent EN's training sentences, valence only (the loss masks arousal)
    aligned: bool = False  # french: the English speakers' snippets in the official French Hansard too
    cv: bool = False  # report 5-fold out-of-fold r per axis and stratum
    speaker_cv: bool = False  # report the 5-fold CV over Cochrane's speakers that picks the Cochrane weight


SHIPPED = {  # today's NF and NN
    Language.FRENCH: Settings(Recipe.PSEUDO, epochs=1, cap=1),
    Language.ENGLISH: Settings(Recipe.HUMAN, cv=True),
}


@dataclass(frozen=True)
class Rows:
    """Training rows: texts, (n, 2) targets (NaN on an axis a set does not rate), groups and the strata r reads."""

    texts: np.ndarray
    targets: np.ndarray
    groups: np.ndarray  # rows of a group stay on one side of every split
    strata: np.ndarray  # the corpus or chamber r is reported by

    def take(self, index: np.ndarray) -> Rows:
        """The rows at a boolean mask or at integer positions."""
        return Rows(self.texts[index], self.targets[index], self.groups[index], self.strata[index])

    def join(self, other: Rows) -> Rows:
        """These rows followed by `other`."""
        return Rows(
            np.concatenate([self.texts, other.texts]),
            np.concatenate([self.targets, other.targets]),
            np.concatenate([self.groups, other.groups]),
            np.concatenate([self.strata, other.strata]),
        )

    @classmethod
    def of(cls, frame: pd.DataFrame) -> Rows:
        """Rows of a frame with text, V, A, corpus and, on Cochrane rows, speaker."""
        targets = frame[["V", "A"]].to_numpy(float)
        return cls(frame.text.to_numpy(object), targets, groups(frame), frame.corpus.to_numpy(object))


@dataclass(frozen=True)
class Pretrained:
    """A pretraining run's result: the model shape, its tokenizer and the encoder's weights."""

    config: Config
    tokenizer: Tokenizer
    weights: dict[str, Tensor]

    @classmethod
    def read(cls, folder: Path) -> Pretrained:
        """The encoder a pretraining folder holds (config.json, tokenizer.json, checkpoint.pt)."""
        state = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)
        return cls(read_config(folder), read_tokenizer(folder), state["model"])


def finetune(
    language: Language, encoder: Path, folder: Path, settings: Settings, labels: pd.DataFrame | None = None
) -> EncoderReader:
    """Fine-tunes the encoder pretrained in `encoder` on the recipe's rows, on default_device(), into `folder`.

    pseudo reads `labels` (id, target_V, target_A: the blend's z scores of our speeches). The reports asked for
    (settings.cv, settings.speaker_cv) go beside the reader as report.json.
    """
    device = default_device()
    torch.manual_seed(SEED + settings.seed_offset)
    data = training_rows(language, settings, labels)
    pretrained = Pretrained.read(encoder)
    print(f"[rows] {len(data.texts)} {settings.recipe} rows", flush=True)
    report: dict[str, object] = {"settings": asdict(settings)}
    if settings.cv:
        report["cv"] = cross_validate(pretrained, data, settings, device)
    if settings.speaker_cv:
        report["speaker_cv"] = speaker_cross_validate(pretrained, data, settings, language, device)
    model = fit(pretrained, data, settings, device)
    reader = EncoderReader(language, model, pretrained.tokenizer, asdict(settings), device)
    reader.save(folder)
    write_json(folder / "report.json", report)
    return reader


def fit(pretrained: Pretrained, rows: Rows, settings: Settings, device: torch.device) -> Regressor:
    """A fresh regressor on the pretrained weights, trained on capped passages; the holdout picks the best epoch."""
    model = Regressor(pretrained.config).to(device)
    model.enc.load_state_dict(pretrained.weights)
    rng = np.random.default_rng(SEED + settings.seed_offset)
    held = holdout(rows.groups, settings.holdout, rng)
    seqs, target = training_passages(pretrained, rows.take(~held), settings.cap, rng)
    head = list(model.head.parameters())
    opt = torch.optim.AdamW(
        [{"params": model.enc.parameters(), "lr": settings.lr}, {"params": head, "lr": settings.lr * 10}],
        weight_decay=0.01,
    )
    base = [group["lr"] for group in opt.param_groups]
    total = min(-(-len(seqs) // settings.batch) * settings.epochs, settings.max_steps or 10**9)
    best, best_r, step, loss = None, -np.inf, 0, torch.tensor(float("nan"))
    for epoch in range(settings.epochs):
        model.train()
        order = rng.permutation(len(seqs))
        for i in range(0, len(order), settings.batch):
            if step >= total:
                break
            factor = min((step + 1) / max(1, 0.06 * total), max(0.0, (total - step) / (0.94 * total)))
            for group, lr in zip(opt.param_groups, base):
                group["lr"] = lr * factor
            idx = order[i : i + settings.batch]
            loss = update(model, opt, [seqs[j] for j in idx], target[idx], device)
            step += 1
        r = holdout_r(model, pretrained.tokenizer, rows.take(held), device) if held.any() else np.nan
        print(f"  epoch {epoch + 1} step {step} loss {loss.item():.4f} holdout r {r:.4f}", flush=True)
        if not held.any() or r > best_r:
            best, best_r = copy.deepcopy(model.state_dict()), r
        if step >= total:
            break
    if best is None:
        raise ValueError("no epoch gave a finite holdout r")
    model.load_state_dict(best)
    return model


def update(model: Regressor, opt: torch.optim.AdamW, seqs: list[list[int]], y: Tensor, device: torch.device) -> Tensor:
    """One optimizer step of masked MSE, a row rated on one axis training that axis alone; returns the loss."""
    with mixed_precision(device, FINETUNING_BF16):
        pred = model(*collate(seqs, device)).float()
    y = y.to(device)
    rated = ~torch.isnan(y)
    loss = ((pred - torch.nan_to_num(y)) ** 2 * rated).sum() / rated.sum().clamp(min=1)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return loss.detach()


def holdout(groups: np.ndarray, share: float, rng: np.random.Generator) -> np.ndarray:
    """A random share of the groups, each whole, kept out of training to pick the best epoch."""
    if not share:
        return np.zeros(len(groups), bool)
    unique = np.unique(groups)
    return np.isin(groups, rng.choice(unique, int(len(unique) * share), replace=False))


def training_passages(
    pretrained: Pretrained, rows: Rows, cap: int, rng: np.random.Generator
) -> tuple[list[list[int]], Tensor]:
    """Token ids of at most `cap` random passages per text (all when cap is 0), each with its text's targets."""
    found, owner, _ = passages(list(rows.texts))
    perm = rng.permutation(len(found))
    perm = perm[np.argsort(owner[perm], kind="stable")]
    rank = np.arange(len(perm)) - np.searchsorted(owner[perm], owner[perm])
    keep = perm[rank < cap] if cap else perm
    seqs = encode(pretrained.tokenizer, [found[j] for j in keep], pretrained.config.max_len)
    return seqs, torch.tensor(rows.targets[owner[keep]], dtype=torch.float32)


def holdout_r(model: Regressor, tokenizer: Tokenizer, rows: Rows, device: torch.device) -> float:
    """Mean, over the axes rated on more than 10 held rows, of the correlation between scores and targets."""
    pred = scores(model, tokenizer, list(rows.texts), device)
    rs = []
    for k in range(2):
        rated = ~np.isnan(rows.targets[:, k])
        if rated.sum() > 10:
            rs.append(correlation(pred[rated, k], rows.targets[rated, k]))
    return float(np.mean(rs))


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson's r of two vectors."""
    return float(np.corrcoef(a, b)[0, 1])


def cross_validate(
    pretrained: Pretrained, rows: Rows, settings: Settings, device: torch.device
) -> dict[str, dict[str, float]]:
    """5-fold out-of-fold r per axis and stratum: random folds for human rows, folds by group otherwise."""
    human = settings.recipe == Recipe.HUMAN
    folds = np.random.default_rng(SEED).integers(0, 5, len(rows.texts)) if human else rows.groups
    oof = np.zeros_like(rows.targets, dtype=float)
    for f, (a, b) in enumerate(GroupKFold(5).split(rows.texts, groups=folds)):
        print(f"[cv] fold {f + 1}", flush=True)
        model = fit(pretrained, rows.take(a), settings, device)
        oof[b] = scores(model, pretrained.tokenizer, list(rows.texts[b]), device)
    strata = np.unique(rows.strata)
    result = {
        axis.value: {s: correlation(oof[rows.strata == s, k], rows.targets[rows.strata == s, k]) for s in strata}
        for k, axis in enumerate(Axis)
    }
    print(f"[cv] {result}", flush=True)
    return result


def speaker_cross_validate(
    pretrained: Pretrained, rows: Rows, settings: Settings, language: Language, device: torch.device
) -> dict[str, dict[str, float]]:
    """5-fold CV over Cochrane's speakers: r per axis on the native snippets (which choose the weight) and on all.

    Each fold trains on the non-Cochrane rows plus the other folds' snippets, repeated settings.cochrane times.
    """
    co = ratings.cochrane(PUBLIC, language, settings.aligned)
    speaker = co.speaker.astype(str).to_numpy()
    unique = np.unique(speaker)
    fold = dict(zip(unique, np.random.default_rng(SEED).permutation(len(unique)) % 5))
    fold_of = np.array([fold[s] for s in speaker])
    general = rows.take(rows.strata != COCHRANE)
    oof = np.full((len(co), 2), np.nan)
    for f in range(5):
        snippets = Rows.of(pd.concat([co[fold_of != f]] * max(settings.cochrane, 1), ignore_index=True))
        print(f"[speaker cv] fold {f + 1}: {int((fold_of == f).sum())} rows", flush=True)
        model = fit(pretrained, general.join(snippets), settings, device)
        oof[fold_of == f] = scores(model, pretrained.tokenizer, list(co.text.to_numpy()[fold_of == f]), device)
    native = co.native.to_numpy(bool)
    result = {
        name: {axis.value: correlation(oof[m, k], co[axis.value].to_numpy()[m]) for k, axis in enumerate(Axis)}
        for name, m in (("native", native), ("all", np.ones(len(co), bool)))
    }
    result["rows"] = {"native": int(native.sum()), "all": len(co)}
    print(f"[speaker cv] {result}", flush=True)
    return result


def training_rows(language: Language, settings: Settings, labels: pd.DataFrame | None) -> Rows:
    """The recipe's rows: human needs English, french needs French, pseudo needs the labels of our speeches."""
    if settings.recipe == Recipe.HUMAN and language == Language.ENGLISH:
        return human_rows(settings)
    if settings.recipe == Recipe.FRENCH and language == Language.FRENCH:
        return french_rows(settings)
    if settings.recipe == Recipe.PSEUDO and labels is not None:
        return pseudo_rows(language, labels)
    raise ValueError(f"recipe {settings.recipe} cannot train the {language} encoder (labels: {labels is not None})")


def human_rows(settings: Settings) -> Rows:
    """EmoBank train and dev and Facebook-VA's 70 %, z within corpus; ParlaSent and Cochrane's 80 % when asked."""
    frame = ratings.human_training(PUBLIC)
    if settings.parlasent:
        frame = pd.concat([frame, ratings.parlasent(PUBLIC)], ignore_index=True)
    if settings.cochrane:
        co = ratings.cochrane(PUBLIC, Language.ENGLISH)
        co = pd.concat([co[~co.held]] * settings.cochrane)
        frame = pd.concat([frame, co[["text", "V", "A", "corpus", "speaker"]]], ignore_index=True)
    return Rows.of(frame[frame.text.map(lambda t: isinstance(t, str))].reset_index(drop=True))


def pseudo_rows(language: Language, labels: pd.DataFrame) -> Rows:
    """Our speeches of the language outside dev_unseen with a label; folds group repeats of one spoken text."""
    speeches = readable_speeches()
    speeches = speeches[languages(speeches.source) == language]
    frame = labels[["id", "target_V", "target_A"]].merge(speeches, on="id").dropna(subset=["target_V", "target_A"])
    texts = frame.text_spoken.to_numpy(object)
    targets = frame[["target_V", "target_A"]].to_numpy(float)
    return Rows(texts, targets, np.array([group_text(t) for t in texts], dtype=object), frame.source.to_numpy(object))


def french_rows(settings: Settings) -> Rows:
    """Cochrane's French rows (all, chosen by the speaker CV), French tweets (valence, 5 times), French word norms."""
    co = ratings.cochrane(PUBLIC, Language.FRENCH, settings.aligned)
    parts = [co[["text", "V", "A", "corpus", "speaker"]]] * max(settings.cochrane, 1)
    parts += [ratings.french_tweets(PUBLIC)] * 5
    lex = ratings.french_norms(PUBLIC).reset_index()
    z = {axis: ratings.z_scores(lex[axis]).to_numpy() for axis in ("V", "A")}
    parts.append(pd.DataFrame({"text": lex.word.to_numpy(), "V": z["V"], "A": z["A"], "corpus": "norms"}))
    return Rows.of(pd.concat(parts, ignore_index=True))


def groups(frame: pd.DataFrame) -> np.ndarray:
    """One group per row, one per speaker on Cochrane's rows: its repeats and a speaker's snippets stay together."""
    speaker = frame["speaker"] if "speaker" in frame else pd.Series(np.nan, index=frame.index)
    cochrane = np.array([f"c:{s}" for s in speaker.to_numpy(object)], dtype=object)  # NaN keys as "c:nan", as legacy
    single = np.array([f"r:{i}" for i in range(len(frame))], dtype=object)
    return np.where(frame.corpus.to_numpy() == COCHRANE, cochrane, single).astype(object)
