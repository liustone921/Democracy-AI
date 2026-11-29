"""GPT-BERT pretraining of one language's encoder (Charpentier and Samuel 2024, "GPT or BERT: why not both?").

One set of weights, two objectives sharing the shifted head: masked next token (bidirectional attention, 15 % of
tokens corrupted 80/10/10, the token at i+1 predicted from position i) and, on 12.5 % of steps, causal LM (every
next token). A row packs several speeches: attention stays inside one speech and no target crosses a boundary.
The run folder holds config.json, tokenizer.json, ids.npy (the packed corpus) and checkpoint.pt, rewritten every
15 minutes so that a killed run resumes where it stopped.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from torch import Tensor

from affect.core import SEED, Language, write_json
from affect.encoder.corpus import Corpus, documents, pack, train_tokenizer
from affect.encoder.model import BOS, MASK, PRETRAINING_BF16, SPECIAL, Config, Encoder, default_device, mixed_precision

CHECKPOINT_SECONDS = 15 * 60


@dataclass(frozen=True)
class Settings:
    """A pretraining run; the defaults are today's encoders' (120M tokens, 7,324 steps of 128 rows of 128 tokens)."""

    corpus: Corpus = Corpus.FIT
    tokens: float = 120e6
    batch: int = 128
    lr: float = 1e-3
    mask_rate: float = 0.15
    causal_share: float = 0.125
    compile: bool = False  # today's encoders ran compiled: the same math, faster on a GPU
    log_every: int = 200
    max_steps: int = 0  # stop after this many steps (a smoke run)
    limit: int = 0  # the first N speeches only, no rated text (a smoke run)


@dataclass
class Run:
    """A pretraining run in progress: the model, the callable computing its loss (compiled or not), the optimizer."""

    model: Encoder
    loss: Callable[..., Tensor]
    opt: torch.optim.AdamW
    folder: Path
    step: int = 0

    def update(self, x: Tensor, causal: bool, settings: Settings, lr: float) -> Tensor:
        """One optimizer step on a batch of packed rows, gradients clipped at 1; returns its loss on the device."""
        inputs, targets, doc = prepare(x, causal, settings.mask_rate, self.model.config.vocab)
        for group in self.opt.param_groups:
            group["lr"] = lr
        with mixed_precision(x.device, PRETRAINING_BF16):
            loss = self.loss(inputs, targets, doc, causal)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt.step()
        self.step += 1
        return loss.detach()

    def save(self) -> None:
        """Model, optimizer and step to checkpoint.pt, through a temporary file so a kill never leaves half a file."""
        tmp = self.folder / "checkpoint.pt.tmp"
        torch.save({"model": self.model.state_dict(), "optimizer": self.opt.state_dict(), "step": self.step}, tmp)
        tmp.replace(self.folder / "checkpoint.pt")


def corrupt(x: Tensor, causal: bool, rate: float, vocab: int) -> tuple[Tensor, Tensor]:
    """Inputs and shifted targets: causal predicts every next token; masked predicts the masked token at i+1 from i.

    A masked token reads as <mask> 80 % of the time, a random ordinary token 10 %, itself 10 %.
    """
    targets = torch.full_like(x, -100)
    if causal:
        targets[:, :-1] = x[:, 1:]
        return x, targets
    m = torch.rand(x.shape, device=x.device) < rate
    m[:, 0] = False
    targets[:, :-1] = torch.where(m[:, 1:], x[:, 1:], -100)
    r = torch.rand(x.shape, device=x.device)
    x = torch.where(m & (r < 0.8), MASK, x)
    x = torch.where(m & (r >= 0.8) & (r < 0.9), torch.randint_like(x, len(SPECIAL), vocab), x)
    return x, targets


def prepare(x: Tensor, causal: bool, rate: float, vocab: int) -> tuple[Tensor, Tensor, Tensor]:
    """Corrupted inputs, targets that never cross a speech boundary, and each token's speech number in its row."""
    doc = torch.cumsum((x == BOS).long(), dim=1)
    inputs, targets = corrupt(x, causal, rate, vocab)
    return inputs, torch.where(torch.roll(doc, -1, 1) == doc, targets, -100), doc


def lr_factor(step: int, total: int, warmup: int) -> float:
    """Learning-rate factor: linear warmup, then a cosine from 1 down to a 0.1 floor at the last step."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


def optimizer(model: Encoder, lr: float) -> torch.optim.AdamW:
    """AdamW (0.9, 0.98), eps 1e-6, weight decay 0.1 on matrices and none on biases, norms and the LM bias."""
    decay = [p for p in model.parameters() if p.dim() >= 2]
    rest = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": 0.1}, {"params": rest, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.98), eps=1e-6)


def train(language: Language, folder: Path, settings: Settings = Settings()) -> None:
    """Pretrains today's encoder shape (Config) of `language` in `folder` on default_device(), resuming."""
    config, device = Config(), default_device()
    torch.manual_seed(SEED)
    folder.mkdir(parents=True, exist_ok=True)
    rows = packed_rows(language, folder, settings, config)
    model = Encoder(config).to(device)
    run = Run(model, torch.compile(model) if settings.compile else model, optimizer(model, settings.lr), folder)
    resume(run, device)
    write_json(folder / "config.json", {"model": asdict(config), "language": language, "run": asdict(settings)})
    total = int(settings.tokens // (settings.batch * config.max_len))
    end = min(total, run.step + settings.max_steps) if settings.max_steps else total
    print(f"[model] {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters, steps {run.step} to {end}")
    steps(run, rows, settings, total, end, device)
    run.save()
    print(f"[saved] {folder / 'checkpoint.pt'} at step {run.step}", flush=True)


def steps(run: Run, rows: np.ndarray, settings: Settings, total: int, end: int, device: torch.device) -> None:
    """The loop from run.step to `end`, one fixed permutation of the rows per epoch, a checkpoint every 15 minutes."""
    warmup = max(1, int(0.02 * total))
    per_epoch = len(rows) // settings.batch
    draw = np.random.default_rng(SEED + 1)
    order, order_epoch = np.empty(0, np.int64), -1
    losses: dict[bool, list[Tensor]] = {True: [], False: []}
    last_save = last_log = time.time()
    run.model.train()
    while run.step < end:
        epoch, k = divmod(run.step, per_epoch)
        if epoch != order_epoch:
            order, order_epoch = np.random.default_rng(SEED + epoch).permutation(len(rows)), epoch
        batch = rows[np.sort(order[k * settings.batch : (k + 1) * settings.batch])]
        x = torch.from_numpy(batch.astype(np.int64)).to(device)
        causal = bool(draw.random() < settings.causal_share)
        losses[causal].append(run.update(x, causal, settings, settings.lr * lr_factor(run.step, total, warmup)))
        if run.step % settings.log_every == 0 or run.step == end:
            log(run, losses, settings.batch, total, time.time() - last_log)
            losses, last_log = {True: [], False: []}, time.time()
        if time.time() - last_save > CHECKPOINT_SECONDS:
            run.save()
            last_save = time.time()


def log(run: Run, losses: dict[bool, list[Tensor]], batch: int, total: int, seconds: float) -> None:
    """Mean masked and causal loss since the last line, the learning rate, throughput and tokens seen."""
    per_step = batch * run.model.config.max_len
    mean = {causal: torch.stack(v).mean().item() if v else float("nan") for causal, v in losses.items()}
    done = sum(len(v) for v in losses.values()) * per_step
    print(
        f"[step {run.step}/{total}] masked {mean[False]:.3f} causal {mean[True]:.3f} "
        f"lr {run.opt.param_groups[0]['lr']:.2e} {done / seconds:,.0f} tok/s, {run.step * per_step / 1e6:.1f}M tokens",
        flush=True,
    )


def resume(run: Run, device: torch.device) -> None:
    """Loads the folder's checkpoint into the run when there is one."""
    path = run.folder / "checkpoint.pt"
    if not path.exists():
        return
    state = torch.load(path, map_location=device, weights_only=True)
    run.model.load_state_dict(state["model"])
    run.opt.load_state_dict(state["optimizer"])
    run.step = int(state["step"])
    print(f"[resume] step {run.step}", flush=True)


def packed_rows(language: Language, folder: Path, settings: Settings, config: Config) -> np.ndarray:
    """The corpus packed in rows of max_len tokens (ids.npy), built once.

    An existing tokenizer.json is kept, never retrained, so a checkpoint never meets another vocabulary.
    """
    ids, vocabulary = folder / "ids.npy", folder / "tokenizer.json"
    if ids.exists() and vocabulary.exists():
        return np.load(ids, mmap_mode="r")
    start = time.time()
    docs = documents(language, settings.corpus, settings.limit)
    tokenizer = Tokenizer.from_file(str(vocabulary)) if vocabulary.exists() else train_tokenizer(docs, config.vocab)
    tokenizer.save(str(vocabulary))
    rows = pack(docs, tokenizer, config.max_len)
    np.save(ids, rows)
    print(f"[corpus] {language} {len(docs)} docs, {rows.size / 1e6:.1f}M tokens, {time.time() - start:.0f}s")
    return rows

