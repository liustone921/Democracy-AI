"""Fine-tunes a pretrained encoder (pretrain.py) into the Regressor a reader scores speeches with.

Recipes: human (English: EmoBank and Facebook-VA training rows, z within corpus; today's NN), pseudo (the frozen
French pseudo labels of our speeches; today's NF and NFpbag), french (Cochrane's French originals, French tweets and
French word norms, each set z-scored on its own rows). The loss compares each passage to its text's targets (NF, NN:
legacy nn_finetune) or each speech's word-weighted mean passage score, as the reader scores it (NFpbag: legacy
nn_finetune_bag). Every fit runs masked MSE and keeps the epoch a grouped 10 % holdout scores best.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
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
from affect.encoder.recipes import Loss, Recipe, Settings, ShippedEncoder
from affect.paths import PUBLIC
from affect.readers.encoder import EncoderReader

# isort: split
from lib.text_rules import group_text  # the skill's package, on the import path once affect.paths is imported

COCHRANE = ratings.Corpus.COCHRANE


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


@dataclass(frozen=True, eq=False)
class Units:
    """What a fit trains on: token ids of passages, each with its word weight, grouped into units with targets.

    A unit is one passage (passage loss) or one speech's passages (speech loss); unit k holds the passages
    bounds[k] to bounds[k + 1]. A step draws at most `draw` passages of a unit at random, 0 for all.
    """

    seqs: list[list[int]]
    bounds: np.ndarray
    weight: np.ndarray
    targets: Tensor  # (units, 2)
    draw: int

    def __len__(self) -> int:
        return len(self.targets)

    def batch(self, units: np.ndarray, rng: np.random.Generator) -> Batch:
        """The passages of `units` (at most `draw` of each, sorted), each passage's unit and weight, their targets."""
        picked = []
        for k in units:
            own = np.arange(self.bounds[k], self.bounds[k + 1])
            picked.append(np.sort(rng.choice(own, self.draw, replace=False)) if 0 < self.draw < len(own) else own)
        flat = np.concatenate(picked)
        segment = np.repeat(np.arange(len(units)), [len(p) for p in picked])
        weight = torch.tensor(self.weight[flat], dtype=torch.float32)
        return Batch([self.seqs[j] for j in flat], torch.tensor(segment), weight, self.targets[units])


@dataclass(frozen=True, eq=False)
class Batch:
    """One step's passages, each passage's unit (0 to len(targets) - 1) and word weight, and the units' targets."""

    seqs: list[list[int]]
    segment: Tensor
    weight: Tensor
    targets: Tensor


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


def finetune(shipped: ShippedEncoder, encoder: Path, folder: Path, labels: pd.DataFrame | None = None) -> EncoderReader:
    """Fine-tunes the encoder pretrained in `encoder` on the recipe's rows, on default_device(), into `folder`.

    pseudo reads `labels` (id, target_V, target_A: pseudo_labels). The reports asked for (settings.cv,
    settings.speaker_cv) go beside the reader as report.json.
    """
    language, settings, device = shipped.language, shipped.settings, default_device()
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
    reader = EncoderReader(language, shipped.columns, model, pretrained.tokenizer, asdict(settings), device)
    reader.save(folder)
    write_json(folder / "report.json", report)
    return reader


def fit(pretrained: Pretrained, rows: Rows, settings: Settings, device: torch.device) -> Regressor:
    """A fresh regressor on the pretrained weights, trained on the loss's units; the holdout picks the best epoch."""
    model = Regressor(pretrained.config).to(device)
    model.enc.load_state_dict(pretrained.weights)
    rng = np.random.default_rng(SEED + settings.seed_offset)
    held = holdout(rows.groups, settings.holdout, rng)
    units = training_units(pretrained, rows.take(~held), settings, rng)
    head = list(model.head.parameters())
    opt = torch.optim.AdamW(
        [{"params": model.enc.parameters(), "lr": settings.lr}, {"params": head, "lr": settings.lr * 10}],
        weight_decay=0.01,
    )
    base = [group["lr"] for group in opt.param_groups]
    total = min(-(-len(units) // settings.batch) * settings.epochs, settings.max_steps or 10**9)
    best, best_r, step, loss = None, -np.inf, 0, torch.tensor(float("nan"))
    for epoch in range(settings.epochs):
        model.train()
        order = rng.permutation(len(units))
        for i in range(0, len(order), settings.batch):
            if step >= total:
                break
            factor = min((step + 1) / max(1, 0.06 * total), max(0.0, (total - step) / (0.94 * total)))
            for group, lr in zip(opt.param_groups, base):
                group["lr"] = lr * factor
            loss = update(model, opt, units.batch(order[i : i + settings.batch], rng), device)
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


def update(model: Regressor, opt: torch.optim.AdamW, batch: Batch, device: torch.device) -> Tensor:
    """One optimizer step of masked MSE on each unit's word-weighted mean passage score; returns the loss.

    A row rated on one axis trains that axis alone. A one-passage unit's mean is its passage's score, exactly.
    """
    with mixed_precision(device, FINETUNING_BF16):
        pred = model(*collate(batch.seqs, device)).float()
    y = batch.targets.to(device)
    segment, weight = batch.segment.to(device), batch.weight.to(device)
    summed = torch.zeros(len(y), 2, device=device).index_add_(0, segment, pred * weight[:, None])
    mean = summed / torch.zeros(len(y), device=device).index_add_(0, segment, weight)[:, None]
    rated = ~torch.isnan(y)
    loss = ((mean - torch.nan_to_num(y)) ** 2 * rated).sum() / rated.sum().clamp(min=1)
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


def training_units(pretrained: Pretrained, rows: Rows, settings: Settings, rng: np.random.Generator) -> Units:
    """The fit's units: every text's passages as one unit (speech loss), or `cap` random passages each (passage loss).

    The passage loss draws its passages once, here (all when cap is 0); the speech loss draws at every step.
    """
    found, owner, weight = passages(list(rows.texts))
    tokenizer, length = pretrained.tokenizer, pretrained.config.max_len
    if settings.loss == Loss.SPEECH:
        bounds = np.searchsorted(owner, np.arange(len(rows.texts) + 1))
        targets = torch.tensor(rows.targets, dtype=torch.float32)
        return Units(encode(tokenizer, found, length), bounds, weight, targets, settings.cap)
    perm = rng.permutation(len(found))
    perm = perm[np.argsort(owner[perm], kind="stable")]
    rank = np.arange(len(perm)) - np.searchsorted(owner[perm], owner[perm])
    keep = perm[rank < settings.cap] if settings.cap else perm
    seqs = encode(tokenizer, [found[j] for j in keep], length)
    targets = torch.tensor(rows.targets[owner[keep]], dtype=torch.float32)
    return Units(seqs, np.arange(len(keep) + 1), np.ones(len(keep)), targets, 0)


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
