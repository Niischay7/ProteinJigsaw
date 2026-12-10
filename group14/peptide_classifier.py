#!/usr/bin/env python3
"""Peptide classification for the MLBA Kaggle Competition 2026 (Group 14).

Task
----
Given a 17-residue peptide, predict the probability that it belongs to the
positive class.  The metric is ROC-AUC.

Approach (summary)
------------------
1. **Pretrained protein language models** (ESM-2 35M/150M/650M, Ankh-base,
   ProtT5-XL encoder) give per-residue representations of every peptide.
2. **Per-peptide base models** score each peptide from its own sequence only:
   logistic regressions, position-aware neural heads on frozen features, and
   end-to-end fine-tuned ESM-2.
3. **Segment models.**  Peptides in the data are 17-residue windows cut from
   longer proteins, so many of them overlap.  Peptides that share >= 9 residues
   at a consistent offset are linked (found by sequence matching only; row order
   is never used) and chained into protein *segments*.  ESM-2 is run once over
   each reconstructed segment and a small dilated-convolution network scores
   every residue; a window's score is a learned weighted sum over its residues.
4. **Stacker.**  A bagged gradient-boosted-tree model combines all base
   predictions, smoothed along the overlap graph (Gaussian kernels over residue
   offset, left/right means, segment min/max, segment size/position).
5. **Learned smoother.**  A second segment network takes every base prediction
   as additional per-residue input.  The final prediction is a rank-average:
   ``0.8 * stacker + 0.2 * smoother``.

Validation
----------
Strict 5-fold cross-validation over five *contiguous chunks* of ``train.csv``.
Segments are held out whole, so no window is validated against a model that saw
an overlapping window.  CV AUC of the final blend: 0.8462 (public leaderboard:
0.855).

Command line
------------
Every stage is a sub-command; run ``python peptide_classifier.py -h`` or
``python peptide_classifier.py <command> -h``.  Typical use::

    # Fast path (seconds): rebuild the submission from the shipped predictions
    python peptide_classifier.py reproduce --preds-dir preds --output submission.csv

    # Full pipeline from raw data (many hours on a laptop GPU)
    python peptide_classifier.py run-all --data-dir data --workdir work

    # A single stage
    python peptide_classifier.py embed --model esm35
    python peptide_classifier.py train-lr --model esm35
    python peptide_classifier.py finetune --model esm35 --seed 0 --epochs 2 --lr 5e-5

Files exchanged between stages live in ``--workdir``:
``L_<model>_<split>.npy`` (pooled features), ``P_<model>_<split>.npy``
(per-position features), ``seg_<model>_<split>_{R.npy,meta.npz}`` (segment
tables) and ``oof_<name>.npy`` / ``test_<name>.npy`` (out-of-fold and test
predictions of each model).
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

log = logging.getLogger("peptide")

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
WINDOW = 17  # every peptide has exactly this many residues
N_FOLDS = 5
MIN_SHARED_RESIDUES = 9  # overlap needed to link two peptides (shift <= 8)
MAX_SHIFT = WINDOW - MIN_SHARED_RESIDUES
SMOOTHER_WEIGHT = 0.2  # weight of the learned smoother in the final blend


@dataclass(frozen=True)
class ModelSpec:
    """A pretrained protein language model and how to run it."""

    hf_name: str
    family: str  # "esm" (encoder via AutoModel) or "t5" (T5 encoder)
    batch_size: int
    ft_lr: float = 5e-5  # default backbone learning rate for fine-tuning


MODELS: Dict[str, ModelSpec] = {
    "esm35": ModelSpec("facebook/esm2_t12_35M_UR50D", "esm", 128, 5e-5),
    "esm150": ModelSpec("facebook/esm2_t30_150M_UR50D", "esm", 128, 3e-5),
    "esm650": ModelSpec("facebook/esm2_t33_650M_UR50D", "esm", 128, 2e-5),
    "ankh": ModelSpec("ElnaggarLab/ankh-base", "t5", 64),
    "prott5": ModelSpec("Rostlab/prot_t5_xl_half_uniref50-enc", "t5", 32),
}

# Base models that feed the stacker, grouped.  Each group's members are averaged
# in logit space, giving one column of the base matrix per group (order matters).
BASE_GROUPS: Dict[str, List[str]] = {
    "ft": ["ft_esm35_s0", "ft_esm35_s1", "ft_esm150_s0"],
    "head": ["head_esm35", "head_esm150", "head_esm35+esm150"],
    "lr": ["lr_esm35", "lr_esm150", "lr_esm650"],
    "ankh": ["head_ankh", "lr_ankh"],
    "prott5": ["head_prott5", "lr_prott5"],
    "seg": ["seg_esm35_s0", "seg_esm35_s1", "seg_esm150_s0", "seg_esm150_s1"],
}

# Hyper-parameters of the bagged stacker (one gradient-boosted model per entry).
STACKER_CONFIGS: List[dict] = [
    dict(max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=1),
    dict(max_depth=4, learning_rate=0.04, max_iter=250, l2_regularization=3, max_features=0.5),
    dict(max_depth=2, learning_rate=0.06, max_iter=300, l2_regularization=1, max_features=0.7),
    dict(max_depth=5, learning_rate=0.03, max_iter=250, l2_regularization=5, max_features=0.4,
         min_samples_leaf=40),
    dict(max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=2, max_features=0.6),
]


# --------------------------------------------------------------------------- #
# Data, folds and small helpers
# --------------------------------------------------------------------------- #
class Workspace:
    """Resolves input data and intermediate-artifact paths."""

    def __init__(self, data_dir: str, workdir: str) -> None:
        self.data_dir = data_dir
        self.workdir = workdir
        os.makedirs(workdir, exist_ok=True)

    def work(self, name: str) -> str:
        """Path of an artifact inside the working directory."""
        return os.path.join(self.workdir, name)

    def load_predictions(self, name: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load the (out-of-fold, test) prediction arrays of a base model."""
        return (np.load(self.work(f"oof_{name}.npy")), np.load(self.work(f"test_{name}.npy")))

    def save_predictions(self, name: str, oof: np.ndarray, test: np.ndarray) -> None:
        """Persist a model's out-of-fold and test predictions."""
        np.save(self.work(f"oof_{name}.npy"), oof)
        np.save(self.work(f"test_{name}.npy"), test)


@dataclass
class Dataset:
    """Training and test peptides."""

    train_seqs: List[str]
    test_seqs: List[str]
    test_ids: np.ndarray
    y: np.ndarray  # integer labels, train only

    @property
    def n_train(self) -> int:
        return len(self.train_seqs)

    @property
    def n_test(self) -> int:
        return len(self.test_seqs)


def load_dataset(data_dir: str) -> Dataset:
    """Read ``train.csv`` (sequence,label) and ``test.csv`` (id,sequence)."""
    train = pd.read_csv(os.path.join(data_dir, "train.csv"))
    test = pd.read_csv(os.path.join(data_dir, "test.csv"))
    return Dataset(list(train.sequence.values), list(test.sequence.values),
                   test.id.values, train.label.values)


def chunk_ids(n: int) -> np.ndarray:
    """Assign each training row to one of ``N_FOLDS`` contiguous chunks."""
    return np.arange(n) * N_FOLDS // n


def cv_splits(n: int):
    """Strict CV splits: whole contiguous chunks of the training file are held out."""
    return list(GroupKFold(N_FOLDS).split(np.zeros(n), groups=chunk_ids(n)))


def logit(p: np.ndarray) -> np.ndarray:
    """Numerically safe log-odds."""
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def rank01(x: np.ndarray) -> np.ndarray:
    """Rank-transform to (0, 1]; AUC is invariant to this, blends become scale-free."""
    return rankdata(x) / len(x)


def one_hot(seqs: Sequence[str]) -> np.ndarray:
    """Flattened (position x amino-acid) one-hot encoding, shape (N, 17*20)."""
    out = np.zeros((len(seqs), WINDOW * len(AMINO_ACIDS)), np.float32)
    for i, s in enumerate(seqs):
        for j, c in enumerate(s):
            out[i, j * len(AMINO_ACIDS) + AMINO_ACIDS.index(c)] = 1
    return out


def pick_device(name: str) -> str:
    """Resolve ``--device`` (auto prefers Apple MPS, then CUDA, then CPU)."""
    import torch
    if name != "auto":
        return name
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int) -> None:
    """Seed numpy and torch."""
    import torch
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------------------------------- #
# Overlap graph and protein segments
# --------------------------------------------------------------------------- #
def window_shift(a: str, b: str) -> int:
    """Offset of window ``b`` relative to ``a`` if they overlap, else 0.

    Returns ``k`` (1..MAX_SHIFT) when ``a[k:] == b[:-k]`` (b starts k residues
    after a), ``-k`` when ``b[k:] == a[:-k]``, and 0 when the windows share
    fewer than ``MIN_SHARED_RESIDUES`` residues at any consistent offset.
    """
    for k in range(1, MAX_SHIFT + 1):
        if a[k:] == b[:-k]:
            return k
        if b[k:] == a[:-k]:
            return -k
    return 0


def build_overlap_graph(seqs: Sequence[str]) -> List[List[Tuple[int, int]]]:
    """Adjacency list ``adj[i] = [(j, shift_i_to_j), ...]`` over overlapping windows.

    Candidate pairs come from a 9-mer index (any two windows that overlap by at
    least 9 residues share a 9-mer), so the search is global and independent of
    row order.
    """
    k = MIN_SHARED_RESIDUES
    index: Dict[str, set] = {}
    for i, s in enumerate(seqs):
        for j in range(len(s) - k + 1):
            index.setdefault(s[j:j + k], set()).add(i)
    adj: List[List[Tuple[int, int]]] = [[] for _ in seqs]
    seen = set()
    for i, s in enumerate(seqs):
        candidates = set()
        for j in range(len(s) - k + 1):
            candidates |= index[s[j:j + k]]
        for j in candidates:
            if j <= i or (i, j) in seen:
                continue
            seen.add((i, j))
            shift = window_shift(seqs[i], seqs[j])
            if shift:
                adj[i].append((j, shift))
                adj[j].append((i, -shift))
    return adj


def layout_segments(adj: List[List[Tuple[int, int]]]) -> Tuple[np.ndarray, np.ndarray]:
    """Connected components of the overlap graph with a position for every window.

    Returns ``(component, position)``: ``position`` is the window's start offset
    (in residues) inside its component, relative to an arbitrary origin.
    """
    n = len(adj)
    comp = -np.ones(n, int)
    pos = np.zeros(n, int)
    c = 0
    for s in range(n):
        if comp[s] >= 0:
            continue
        comp[s] = c
        queue = deque([s])
        while queue:
            u = queue.popleft()
            for v, k in adj[u]:
                if comp[v] < 0:
                    comp[v] = c
                    pos[v] = pos[u] + k
                    queue.append(v)
        c += 1
    return comp, pos


@dataclass
class Segments:
    """Reconstructed protein segments of one split."""

    comp: np.ndarray  # window -> segment id
    start: np.ndarray  # window -> start offset inside its segment
    sequences: List[str]  # segment id -> reconstructed residue string
    members: List[List[int]]  # segment id -> window indices

    @property
    def lengths(self) -> np.ndarray:
        return np.array([len(s) for s in self.sequences])


def reconstruct_segments(seqs: Sequence[str]) -> Segments:
    """Chain overlapping windows into segments and spell out each segment's residues."""
    comp, pos = layout_segments(build_overlap_graph(seqs))
    n_seg = comp.max() + 1
    members: List[List[int]] = [[] for _ in range(n_seg)]
    for i, c in enumerate(comp):
        members[c].append(i)
    origin = np.array([pos[m].min() for m in members])
    start = pos - origin[comp]
    sequences = []
    for c in range(n_seg):
        length = int(max(start[i] for i in members[c])) + WINDOW
        chars: List[Optional[str]] = [None] * length
        for i in members[c]:  # first writer wins where overlapping windows disagree
            for t, a in enumerate(seqs[i]):
                if chars[start[i] + t] is None:
                    chars[start[i] + t] = a
        sequences.append("".join(a or "A" for a in chars))
    return Segments(comp, start, sequences, members)


# --------------------------------------------------------------------------- #
# Stage 1: pretrained-model features
# --------------------------------------------------------------------------- #
def _load_encoder(spec: ModelSpec, device: str):
    """Return ``(encode_fn, model, n_layers)``; ``encode_fn(seqs)`` -> batch dict."""
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModel, AutoTokenizer, T5EncoderModel

    if spec.family == "esm":
        tok = AutoTokenizer.from_pretrained(spec.hf_name)
        model = AutoModel.from_pretrained(spec.hf_name)
        encode = lambda seqs: tok(list(seqs), return_tensors="pt", padding=True)
        n_layers = model.config.num_hidden_layers
    else:
        # The T5 tokenizers are bypassed: build ids straight from the vocabulary
        # (residue ids + end-of-sequence id 1); all windows have equal length.
        if spec.hf_name.startswith("Rostlab"):
            import sentencepiece as spm
            sp = spm.SentencePieceProcessor(model_file=hf_hub_download(spec.hf_name, "spiece.model"))
            vocab = {c: sp.piece_to_id("▁" + c) for c in AMINO_ACIDS}
        else:
            full = AutoTokenizer.from_pretrained(spec.hf_name).get_vocab()
            vocab = {c: full[c] for c in AMINO_ACIDS}

        def encode(seqs):
            ids = torch.tensor([[vocab[c] for c in s] + [1] for s in seqs])
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

        model = T5EncoderModel.from_pretrained(spec.hf_name, torch_dtype=torch.float32)
        n_layers = model.config.num_layers
    return encode, model.eval().to(device), n_layers


def _residue_states(hidden: "torch.Tensor", family: str) -> "torch.Tensor":  # noqa: F821
    """Per-residue states of one layer, dropping special tokens: (B, 17, d)."""
    return hidden[:, 1:-1] if family == "esm" else hidden[:, :WINDOW]


def extract_features(spec: ModelSpec, seqs: Sequence[str], device: str) -> Tuple[np.ndarray, np.ndarray]:
    """Run a language model over peptides and return pooled and per-position features.

    Returns
    -------
    pooled : float32 ``(N, 2 * n_pool_layers, d)``
        For each of six layers (25, 40, 55, 70, 85, 100 % of depth): the mean over
        all 17 residues and the mean over the central 5 residues.
    positional : float16 ``(N, 17, 3, d)``
        Per-residue states at 25 %, 55 % and 100 % depth.  T5 states have huge
        activations (|h| ~ 1e5) that overflow float16, so they are standardised
        per residue vector first (the downstream head LayerNorms them anyway).
    """
    import torch
    encode, model, n_layers = _load_encoder(spec, device)
    pool_layers = sorted({max(1, round(n_layers * f)) for f in (.25, .4, .55, .7, .85, 1.0)})
    pos_layers = [max(1, round(n_layers * .25)), round(n_layers * .55), n_layers]
    pooled, positional = [], []
    for i in range(0, len(seqs), spec.batch_size):
        batch = {k: v.to(device) for k, v in encode(seqs[i:i + spec.batch_size]).items()}
        with torch.no_grad():
            hidden = model(**batch, output_hidden_states=True).hidden_states
        feats = []
        for layer in pool_layers:
            h = _residue_states(hidden[layer], spec.family)
            feats += [h.mean(1), h[:, 6:11].mean(1)]
        pooled.append(torch.stack(feats, 1).float().cpu().numpy())
        stacked = torch.stack([_residue_states(hidden[l], spec.family) for l in pos_layers], 2)
        if spec.family == "t5":
            stacked = (stacked - stacked.mean(-1, keepdim=True)) / (stacked.std(-1, keepdim=True) + 1e-6)
        positional.append(stacked.half().cpu().numpy())
    pooled_arr, pos_arr = np.concatenate(pooled), np.concatenate(positional)
    if not (np.isfinite(pooled_arr).all() and np.isfinite(pos_arr.astype(np.float32)).all()):
        raise FloatingPointError("non-finite embeddings produced")
    return pooled_arr, pos_arr


def cmd_embed(args, ws: Workspace, data: Dataset) -> None:
    """Extract pooled (``L_*``) and per-position (``P_*``) features for train and test."""
    spec, device = MODELS[args.model], pick_device(args.device)
    for split, seqs in (("train", data.train_seqs), ("test", data.test_seqs)):
        seqs = seqs[:args.limit] if args.limit else seqs
        pooled, positional = extract_features(spec, seqs, device)
        np.save(ws.work(f"L_{args.model}_{split}.npy"), pooled)
        np.save(ws.work(f"P_{args.model}_{split}.npy"), positional)
        log.info("%s/%s: pooled %s positional %s", args.model, split, pooled.shape, positional.shape)


# --------------------------------------------------------------------------- #
# Stage 2a: logistic regression on one-hot + pooled early-layer features
# --------------------------------------------------------------------------- #
# Columns of the pooled array used: [centre-5 @ layer0, mean @ layer0, centre-5 @ layer1].
LR_POOLED_COLUMNS = (1, 0, 3)
LR_C = 5e-4


def cmd_train_lr(args, ws: Workspace, data: Dataset) -> None:
    """Logistic regression on one-hot residues plus early-layer pooled embeddings."""
    for model_key in args.model.split(","):
        pooled = {s: np.load(ws.work(f"L_{model_key}_{s}.npy")).astype(np.float32) for s in ("train", "test")}
        x = np.hstack([one_hot(data.train_seqs)] + [pooled["train"][:, k] for k in LR_POOLED_COLUMNS])
        x_test = np.hstack([one_hot(data.test_seqs)] + [pooled["test"][:, k] for k in LR_POOLED_COLUMNS])
        make = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=LR_C, max_iter=1500))
        oof = np.zeros(data.n_train)
        for tr, va in cv_splits(data.n_train):
            oof[va] = make().fit(x[tr], data.y[tr]).predict_proba(x[va])[:, 1]
        log.info("lr_%s CV AUC %.4f", model_key, roc_auc_score(data.y, oof))
        ws.save_predictions(f"lr_{model_key}", oof, make().fit(x, data.y).predict_proba(x_test)[:, 1])


# --------------------------------------------------------------------------- #
# Stage 2b: position-aware neural head on frozen per-position features
# --------------------------------------------------------------------------- #
def build_position_head(dims: Sequence[int]):
    """Per-residue projection of each feature set -> conv -> MLP over the 17 positions."""
    import torch
    from torch import nn

    class PositionHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norms = nn.ModuleList([nn.LayerNorm(3 * d) for d in dims])
            self.proj = nn.ModuleList([nn.Linear(3 * d, 96) for d in dims])
            self.aa = nn.Embedding(20, 16)
            self.drop = nn.Dropout(.3)
            self.conv = nn.Conv1d(96 * len(dims) + 16, 128, 5, padding=2)
            self.mlp = nn.Sequential(nn.Dropout(.3), nn.Linear(WINDOW * 128, 256), nn.GELU(),
                                     nn.Dropout(.3), nn.Linear(256, 1))

        def forward(self, feats, residue_ids):
            z = [self.drop(torch.nn.functional.gelu(p(n(x.flatten(2).float()))))
                 for x, n, p in zip(feats, self.norms, self.proj)]
            h = torch.cat(z + [self.aa(residue_ids)], -1)
            h = torch.nn.functional.gelu(self.conv(h.transpose(1, 2)))
            return self.mlp(h.flatten(1)).squeeze(-1)

    return PositionHead()


def cmd_train_head(args, ws: Workspace, data: Dataset) -> None:
    """Train the position head with strict CV, then on all data for test predictions."""
    import torch
    from torch import nn
    device, epochs = pick_device(args.device), args.epochs
    keys = args.features.split(",")
    feats = {s: [torch.from_numpy(np.load(ws.work(f"P_{k}_{s}.npy"))) for k in keys] for s in ("train", "test")}
    ids = {s: torch.tensor([[AMINO_ACIDS.index(c) for c in q] for q in seqs])
           for s, seqs in (("train", data.train_seqs), ("test", data.test_seqs))}
    y = data.y.astype(np.float32)

    def fit_predict(train_idx: np.ndarray, split: str, eval_idx: np.ndarray) -> np.ndarray:
        set_seed(args.seed)
        model = build_position_head([f.shape[-1] for f in feats["train"]]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=.05)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, pct_start=.15,
                                                    total_steps=epochs * (len(train_idx) // 128))
        for _ in range(epochs):
            model.train()
            order = np.random.permutation(train_idx)
            for i in range(0, len(order) - 127, 128):
                b = torch.tensor(order[i:i + 128])
                logits = model([f[b].to(device) for f in feats["train"]], ids["train"][b].to(device))
                loss = nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor(y[b.numpy()]).to(device))
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(eval_idx), 512):
                b = torch.tensor(eval_idx[i:i + 512])
                batch = [f[b].to(device) for f in feats[split]]
                out.append(torch.sigmoid(model(batch, ids[split][b].to(device))).cpu().numpy())
        return np.concatenate(out)

    run_cv_and_fit(args, ws, data, f"head_{'+'.join(keys)}", fit_predict)


def run_cv_and_fit(args, ws: Workspace, data: Dataset, name: str,
                   fit_predict: Callable[[np.ndarray, str, np.ndarray], np.ndarray]) -> None:
    """Shared driver: strict-CV out-of-fold predictions, then a full fit for the test set.

    ``fit_predict(train_idx, split, eval_idx)`` trains on ``train_idx`` rows of the
    training set and returns probabilities for ``eval_idx`` rows of ``split``.
    ``--debug-folds N`` runs only the first N folds and skips the test fit.
    """
    oof = np.zeros(data.n_train)
    t0 = time.time()
    folds = cv_splits(data.n_train)
    if args.debug_folds:
        folds = folds[:args.debug_folds]
    for f, (tr, va) in enumerate(folds):
        oof[va] = fit_predict(tr, "train", va)
        log.info("%s fold %d AUC %.4f (%.0fs)", name, f, roc_auc_score(data.y[va], oof[va]), time.time() - t0)
    if args.debug_folds:
        return
    log.info("%s CV AUC %.4f", name, roc_auc_score(data.y, oof))
    test = fit_predict(np.arange(data.n_train), "test", np.arange(data.n_test))
    ws.save_predictions(name, oof, test)


# --------------------------------------------------------------------------- #
# Stage 2c: end-to-end fine-tuning of ESM-2 on single peptides
# --------------------------------------------------------------------------- #
def cmd_finetune(args, ws: Workspace, data: Dataset) -> None:
    """Fine-tune ESM-2 (backbone + small MLP head on the first 19 token states)."""
    import torch
    from torch import nn
    from transformers import AutoModel, AutoTokenizer
    spec, device = MODELS[args.model], pick_device(args.device)
    lr = args.lr or spec.ft_lr
    tok = AutoTokenizer.from_pretrained(spec.hf_name)
    ids = {"train": tok(data.train_seqs, return_tensors="pt", padding=True)["input_ids"],
           "test": tok(data.test_seqs, return_tensors="pt", padding=True)["input_ids"]}
    y = data.y.astype(np.float32)

    class Classifier(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = AutoModel.from_pretrained(spec.hf_name)
            d = self.backbone.config.hidden_size
            self.head = nn.Sequential(nn.Dropout(.2), nn.Linear((WINDOW + 2) * d, 256), nn.GELU(),
                                      nn.Dropout(.2), nn.Linear(256, 1))

        def forward(self, x):
            states = self.backbone(input_ids=x, attention_mask=(x != tok.pad_token_id).long()).last_hidden_state
            return self.head(states[:, :WINDOW + 2].flatten(1)).squeeze(-1)

    def fit_predict(train_idx: np.ndarray, split: str, eval_idx: np.ndarray) -> np.ndarray:
        set_seed(args.seed)
        model = Classifier().to(device)
        opt = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": lr},
                                 {"params": model.head.parameters(), "lr": 1e-3}], weight_decay=.01)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr, 1e-3], pct_start=.1,
                                                    total_steps=args.epochs * (len(train_idx) // 32))
        for _ in range(args.epochs):
            model.train()
            order = np.random.permutation(train_idx)
            for i in range(0, len(order) - 31, 32):
                b = order[i:i + 32]
                loss = nn.functional.binary_cross_entropy_with_logits(
                    model(ids["train"][b].to(device)), torch.tensor(y[b]).to(device))
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        model.eval()
        target = ids[split][eval_idx]
        with torch.no_grad():
            return np.concatenate([torch.sigmoid(model(target[i:i + 256].to(device))).cpu().numpy()
                                   for i in range(0, len(target), 256)])

    run_cv_and_fit(args, ws, data, f"ft_{args.model}_s{args.seed}", fit_predict)


# --------------------------------------------------------------------------- #
# Stage 3: segment models
# --------------------------------------------------------------------------- #
def cmd_segment_embed(args, ws: Workspace, data: Dataset) -> None:
    """Run ESM-2 over every reconstructed segment; store per-residue states.

    Stored states are the concatenation of the 25 %-depth and final layers.  The
    segment tables are saved as ``seg_<model>_<split>_R.npy`` (residues x features)
    and ``seg_<model>_<split>_meta.npz`` (window->segment map, offsets, sequences).
    """
    import torch
    from transformers import AutoModel, AutoTokenizer
    spec, device = MODELS[args.model], pick_device(args.device)
    assert spec.family == "esm", "segment embeddings are implemented for ESM-2 models"
    tok = AutoTokenizer.from_pretrained(spec.hf_name)
    model = AutoModel.from_pretrained(spec.hf_name).eval().to(device)
    n_layers = model.config.num_hidden_layers
    layers = [max(1, round(n_layers * .25)), n_layers]
    for split, seqs in (("train", data.train_seqs), ("test", data.test_seqs)):
        seg = reconstruct_segments(seqs)
        lengths = seg.lengths
        offsets = np.concatenate([[0], np.cumsum(lengths)])
        states = np.zeros((offsets[-1], len(layers) * model.config.hidden_size), np.float16)
        order = np.argsort(lengths)
        i = 0
        while i < len(order):  # similar-length segments per batch; smaller batches for long ones
            bs = 64 if lengths[order[i]] <= 60 else (16 if lengths[order[i]] <= 200 else 4)
            batch_ids = order[i:i + bs]
            i += bs
            enc = tok([seg.sequences[c] for c in batch_ids], return_tensors="pt", padding=True,
                      truncation=True, max_length=1022).to(device)
            with torch.no_grad():
                hidden = model(**enc, output_hidden_states=True).hidden_states
            h = torch.cat([hidden[l] for l in layers], -1).float().cpu().numpy()
            for k, c in enumerate(batch_ids):
                states[offsets[c]:offsets[c + 1]] = h[k, 1:1 + lengths[c]]
        np.save(ws.work(f"seg_{args.model}_{split}_R.npy"), states)
        np.savez(ws.work(f"seg_{args.model}_{split}_meta.npz"), comp=seg.comp, start=seg.start,
                 off=offsets, lens=lengths, seqs=np.array(seg.sequences))
        log.info("%s/%s: %d segments, %d residues, longest %d", args.model, split,
                 len(lengths), offsets[-1], lengths.max())


def build_segment_net(in_dim: int, n_base: int):
    """Dilated-conv residue scorer; a window's logit is a learned weighted sum over its residues.

    ``n_base`` > 0 adds ``2 * n_base + 1`` extra per-residue input channels carrying
    base-model predictions (used by the learned smoother).
    """
    import torch
    from torch import nn
    hidden = 128

    class SegmentNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm_in = nn.LayerNorm(in_dim)
            self.project = nn.Linear(in_dim, hidden)
            self.aa = nn.Embedding(len(AMINO_ACIDS) + 1, hidden)  # +1: padding token
            self.drop = nn.Dropout(.25)
            self.convs = nn.ModuleList([nn.Conv1d(hidden, hidden, 3, padding=d, dilation=d) for d in (1, 2, 4, 8)])
            self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(4)])
            self.extra = nn.Linear(2 * n_base + 1, hidden) if n_base else None
            self.out = nn.Linear(hidden, 1)
            self.pos_logits = nn.Parameter(torch.zeros(WINDOW))  # softmax -> weight of each window position
            self.bias = nn.Parameter(torch.zeros(1))

        def forward(self, x, residues, mask, seg_index, starts, extra=None):
            h = self.drop(torch.nn.functional.gelu(self.project(self.norm_in(x)))) + self.aa(residues)
            if self.extra is not None:
                h = h + self.extra(extra)
            for conv, norm in zip(self.convs, self.norms):
                update = norm(conv(h.transpose(1, 2)).transpose(1, 2))
                h = h + self.drop(torch.nn.functional.gelu(update)) * mask[..., None]
            z = self.out(h).squeeze(-1)  # (segments, residues)
            window = starts[:, None] + torch.arange(WINDOW, device=z.device)[None]
            return (z[seg_index[:, None], window] * torch.softmax(self.pos_logits, 0)[None]).sum(1) + self.bias

    return SegmentNet()


class SegmentData:
    """One split's segment tables plus the helpers to batch them."""

    def __init__(self, ws: Workspace, model_key: str, split: str, base_logits: Optional[np.ndarray]) -> None:
        meta = np.load(ws.work(f"seg_{model_key}_{split}_meta.npz"))
        import torch
        self.states = torch.from_numpy(np.load(ws.work(f"seg_{model_key}_{split}_R.npy")))
        self.comp, self.start, self.offsets = meta["comp"], meta["start"], meta["off"]
        self.lengths, self.sequences = meta["lens"], meta["seqs"]
        self.members: List[List[int]] = [[] for _ in range(len(self.lengths))]
        for i, c in enumerate(self.comp):
            self.members[c].append(i)
        self.base_logits = base_logits  # (n_windows, K) or None

    def batch(self, segments: Sequence[int], device: str):
        """Pad ``segments`` into tensors; also returns the window rows they contain."""
        import torch
        k_base = 0 if self.base_logits is None else self.base_logits.shape[1]
        max_len, bsz = int(max(self.lengths[c] for c in segments)), len(segments)
        x = torch.zeros(bsz, max_len, self.states.shape[1])
        residues = torch.full((bsz, max_len), len(AMINO_ACIDS), dtype=torch.long)
        mask = torch.zeros(bsz, max_len)
        extra = torch.zeros(bsz, max_len, 2 * k_base + 1) if k_base else None
        seg_index, starts, rows = [], [], []
        for k, c in enumerate(segments):
            length = int(self.lengths[c])
            x[k, :length] = self.states[self.offsets[c]:self.offsets[c + 1]].float()
            residues[k, :length] = torch.tensor([AMINO_ACIDS.index(ch) for ch in self.sequences[c]])
            mask[k, :length] = 1
            for r in self.members[c]:
                p = int(self.start[r])
                seg_index.append(k); starts.append(p); rows.append(r)
                if k_base:
                    logits = torch.from_numpy(self.base_logits[r])
                    extra[k, p:p + WINDOW, :k_base] += logits          # sum over covering windows
                    extra[k, p:p + WINDOW, 2 * k_base] += 1            # coverage count
                    extra[k, p + WINDOW // 2, k_base:2 * k_base] += logits  # window-centre marker
            if k_base:
                coverage = extra[k, :length, 2 * k_base:].clamp(min=1)
                extra[k, :length, :k_base] /= coverage                  # -> mean over covering windows
                extra[k, :length, 2 * k_base] = torch.log1p(extra[k, :length, 2 * k_base])
        tensors = [x.to(device), residues.to(device), mask.to(device),
                   torch.tensor(seg_index).to(device), torch.tensor(starts).to(device)]
        return tensors, (extra.to(device) if k_base else None), np.array(rows)


def segment_folds(train: SegmentData) -> np.ndarray:
    """Fold of each segment = contiguous chunk of its first window (segments held out whole)."""
    chunk = chunk_ids(len(train.comp))
    return np.array([chunk[min(m)] for m in train.members])


def _bucketed_batches(segments: np.ndarray, lengths: np.ndarray, size: int, rng: np.random.RandomState):
    """Shuffle segments, then group similar lengths together to limit padding."""
    segments = rng.permutation(segments)
    batches = []
    for i in range(0, len(segments), size * 8):
        chunk = sorted(segments[i:i + size * 8], key=lambda c: lengths[c])
        batches += [chunk[j:j + size] for j in range(0, len(chunk), size)]
    rng.shuffle(batches)
    return batches


def train_segment_model(args, ws: Workspace, data: Dataset, name: str,
                        base: Optional[Tuple[np.ndarray, np.ndarray]]) -> None:
    """Train a SegmentNet with segment-level CV and a final fit on all training segments."""
    import torch
    from torch import nn
    device = pick_device(args.device)
    train = SegmentData(ws, args.features, "train", None if base is None else base[0])
    test = SegmentData(ws, args.features, "test", None if base is None else base[1])
    n_base = 0 if base is None else base[0].shape[1]
    y = data.y.astype(np.float32)
    folds = segment_folds(train)
    row_fold = folds[train.comp]

    def fit_predict(train_segments: np.ndarray, target: SegmentData, target_segments: np.ndarray) -> np.ndarray:
        set_seed(args.seed)
        rng = np.random.RandomState(args.seed)
        model = build_segment_net(train.states.shape[1], n_base).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=.05)
        steps = args.epochs * len(_bucketed_batches(train_segments, train.lengths, 24, rng)) + 5
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=.15)
        for _ in range(args.epochs):
            model.train()
            for batch in _bucketed_batches(train_segments, train.lengths, 24, rng):
                tensors, extra, rows = train.batch(batch, device)
                loss = nn.functional.binary_cross_entropy_with_logits(
                    model(*tensors, extra), torch.tensor(y[rows]).to(device))
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        model.eval()
        out = np.zeros(len(target.comp))
        with torch.no_grad():
            for i in range(0, len(target_segments), 32):
                tensors, extra, rows = target.batch(target_segments[i:i + 32], device)
                out[rows] = torch.sigmoid(model(*tensors, extra)).cpu().numpy()
        return out

    oof = np.zeros(data.n_train)
    t0 = time.time()
    n_run = args.debug_folds or N_FOLDS
    for f in range(n_run):
        held_out = np.where(folds == f)[0]
        pred = fit_predict(np.where(folds != f)[0], train, held_out)
        mask = row_fold == f
        oof[mask] = pred[mask]
        log.info("%s fold %d AUC %.4f (%.0fs)", name, f, roc_auc_score(y[mask], oof[mask]), time.time() - t0)
    if args.debug_folds:
        return
    log.info("%s CV AUC %.4f", name, roc_auc_score(y, oof))
    test_pred = fit_predict(np.arange(len(train.lengths)), test, np.arange(len(test.lengths)))
    ws.save_predictions(name, oof, test_pred)


def cmd_train_segment_net(args, ws: Workspace, data: Dataset) -> None:
    """Segment network on frozen segment-level ESM-2 states."""
    train_segment_model(args, ws, data, f"seg_{args.features}_s{args.seed}", base=None)


# --------------------------------------------------------------------------- #
# Stage 4: stacker, smoother and final blend
# --------------------------------------------------------------------------- #
def build_base_matrix(ws: Workspace) -> Tuple[np.ndarray, np.ndarray]:
    """One logit column per ``BASE_GROUPS`` entry (mean over the group's models)."""
    oof_cols, test_cols = [], []
    for members in BASE_GROUPS.values():
        arrays = [ws.load_predictions(m) for m in members]
        oof_cols.append(np.mean([logit(a[0]) for a in arrays], 0))
        test_cols.append(np.mean([logit(a[1]) for a in arrays], 0))
    return np.column_stack(oof_cols), np.column_stack(test_cols)


def graph_features(p: np.ndarray, comp: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Stacker inputs: base predictions ``p`` smoothed along each overlap-graph segment.

    Per window: position/extent features of its segment; Gaussian-kernel means of
    ``p`` over neighbours by residue offset (bandwidths 1, 2, 4, 8); means over the
    6 residues to the left and right; segment-wide mean/max/min; and ``p`` itself.
    """
    n, d = p.shape
    grouped = pd.DataFrame({"c": comp, "p": pos}).groupby("c")["p"]
    seg_min, seg_max = grouped.transform("min").values, grouped.transform("max").values
    size = grouped.transform("size").values
    offset, span = pos - seg_min, seg_max - seg_min
    scalar = np.column_stack([offset, span, seg_max - pos, size,
                              np.where(span > 0, offset / np.maximum(span, 1), .5)])
    bandwidths = (1, 2, 4, 8)
    smooth = {b: np.zeros((n, d)) for b in bandwidths}
    left, right, seg_mean, seg_hi, seg_lo = (np.zeros((n, d)) for _ in range(5))
    for ids in pd.Series(range(n)).groupby(comp).apply(list):
        ids = np.array(ids)
        diff = pos[ids][:, None] - pos[ids][None, :]
        for b in bandwidths:
            w = np.exp(-.5 * (diff / b) ** 2)
            smooth[b][ids] = (w @ p[ids]) / w.sum(1, keepdims=True)
        for window, target in (((diff > 0) & (diff <= 6), left), ((diff < 0) & (diff >= -6), right)):
            w = window.astype(float)
            count = w.sum(1, keepdims=True)
            target[ids] = np.where(count > 0, (w @ p[ids]) / np.maximum(count, 1), p[ids])
        seg_mean[ids], seg_hi[ids], seg_lo[ids] = p[ids].mean(0), p[ids].max(0), p[ids].min(0)
    return np.hstack([scalar] + [smooth[b] for b in bandwidths] + [left, right, seg_mean, seg_hi, seg_lo, p])


def cmd_stack(args, ws: Workspace, data: Dataset) -> None:
    """Fit the bagged gradient-boosted stacker on graph-smoothed base predictions."""
    base_oof, base_test = build_base_matrix(ws)
    np.savez(ws.work("base_matrix.npz"), LO=base_oof, LT=base_test)
    log.info("base matrix %s, mean-logit AUC %.4f", base_oof.shape, roc_auc_score(data.y, base_oof.mean(1)))
    comp, pos = layout_segments(build_overlap_graph(data.train_seqs))
    comp_t, pos_t = layout_segments(build_overlap_graph(data.test_seqs))
    log.info("overlap segments: train %d, test %d", comp.max() + 1, comp_t.max() + 1)
    x, x_test = graph_features(base_oof, comp, pos), graph_features(base_test, comp_t, pos_t)
    oof, test = np.zeros(data.n_train), np.zeros(data.n_test)
    splits = cv_splits(data.n_train)
    for i, cfg in enumerate(STACKER_CONFIGS):
        member = np.zeros(data.n_train)
        for tr, va in splits:
            model = HistGradientBoostingClassifier(random_state=i, **cfg).fit(x[tr], data.y[tr])
            member[va] = model.predict_proba(x[va])[:, 1]
        log.info("stacker config %d CV AUC %.4f", i, roc_auc_score(data.y, member))
        oof += rank01(member) / len(STACKER_CONFIGS)
        full = HistGradientBoostingClassifier(random_state=i, **cfg).fit(x, data.y).predict_proba(x_test)[:, 1]
        test += rank01(full) / len(STACKER_CONFIGS)
    log.info("bagged stacker CV AUC %.4f", roc_auc_score(data.y, oof))
    ws.save_predictions("stack", oof, test)


def cmd_train_smoother(args, ws: Workspace, data: Dataset) -> None:
    """Segment network that also receives every base prediction as per-residue input."""
    matrix = np.load(ws.work("base_matrix.npz"))
    train_segment_model(args, ws, data, "smoother",
                        base=(matrix["LO"].astype(np.float32), matrix["LT"].astype(np.float32)))


def cmd_blend(args, ws: Workspace, data: Dataset) -> None:
    """Final rank blend of stacker and smoother; writes the Kaggle submission file."""
    stack_oof, stack_test = ws.load_predictions("stack")
    smooth_oof, smooth_test = ws.load_predictions("smoother")
    w = args.smoother_weight
    blend = lambda a, b: (1 - w) * rank01(a) + w * rank01(b)
    log.info("stacker CV AUC %.4f | smoother %.4f | blend %.4f",
             roc_auc_score(data.y, stack_oof), roc_auc_score(data.y, smooth_oof),
             roc_auc_score(data.y, blend(stack_oof, smooth_oof)))
    pd.DataFrame({"id": data.test_ids, "label": blend(stack_test, smooth_test)}).to_csv(args.output, index=False)
    log.info("wrote %s", args.output)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def cmd_reproduce(args, ws: Workspace, data: Dataset) -> None:
    """Rebuild the submission from the shipped predictions (no training, no GPU).

    ``--refit-stacker`` additionally refits the stacker from the shipped base
    predictions (about five minutes on CPU); otherwise the saved stacker and
    smoother outputs are blended directly.
    """
    for fname in os.listdir(args.preds_dir):  # work on copies; never modify the shipped files
        if fname.endswith(".npy") and not os.path.exists(ws.work(fname)):
            shutil.copy(os.path.join(args.preds_dir, fname), ws.work(fname))
    if args.refit_stacker:
        cmd_stack(args, ws, data)
    cmd_blend(args, ws, data)


def run_all(args, ws: Workspace, data: Dataset) -> None:
    """Execute the complete pipeline in dependency order (hours on a laptop GPU)."""
    ns = lambda **kw: argparse.Namespace(**{**vars(args), **kw})
    for key in MODELS:
        cmd_embed(ns(model=key, limit=None), ws, data)
    cmd_train_lr(ns(model=",".join(MODELS)), ws, data)
    for feats in ("esm35", "esm150", "esm35,esm150", "ankh", "prott5"):
        cmd_train_head(ns(features=feats, epochs=10, seed=0), ws, data)
    for key, seed, lr in (("esm35", 0, 5e-5), ("esm35", 1, 5e-5), ("esm150", 0, 3e-5)):
        cmd_finetune(ns(model=key, seed=seed, epochs=2, lr=lr), ws, data)
    for key in ("esm35", "esm150"):
        cmd_segment_embed(ns(model=key), ws, data)
        for seed in (0, 1):
            cmd_train_segment_net(ns(features=key, seed=seed, epochs=12), ws, data)
    cmd_stack(args, ws, data)
    cmd_train_smoother(ns(features="esm35", seed=0, epochs=12), ws, data)
    cmd_blend(args, ws, data)


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface: one sub-command per pipeline stage."""
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Run '<command> -h' for the options of each stage.")
    parser.add_argument("--data-dir", default="data", help="folder with train.csv and test.csv (default: data)")
    parser.add_argument("--workdir", default="work", help="folder for intermediate files (default: work)")
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"],
                        help="torch device (default: auto = mps > cuda > cpu)")
    parser.add_argument("--debug-folds", type=int, default=0, metavar="N",
                        help="train/evaluate only the first N CV folds and skip the test fit (smoke tests)")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name, fn, help_):
        p = sub.add_parser(name, help=help_, description=fn.__doc__)
        p.set_defaults(func=fn)
        return p

    p = add("embed", cmd_embed, "extract pooled and per-position language-model features")
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--limit", type=int, default=None, help="only the first N peptides per split (testing)")

    p = add("train-lr", cmd_train_lr, "logistic regression on one-hot + pooled features")
    p.add_argument("--model", required=True, help="model key, or comma-separated list")

    p = add("train-head", cmd_train_head, "position-aware neural head on frozen features")
    p.add_argument("--features", required=True, help="model key(s), comma-separated, e.g. esm35,esm150")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)

    p = add("finetune", cmd_finetune, "fine-tune ESM-2 end to end")
    p.add_argument("--model", required=True, choices=[k for k, v in MODELS.items() if v.family == "esm"])
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=None, help="backbone learning rate (default: per-model)")
    p.add_argument("--seed", type=int, default=0)

    p = add("segment-embed", cmd_segment_embed, "ESM-2 states over reconstructed protein segments")
    p.add_argument("--model", required=True, choices=[k for k, v in MODELS.items() if v.family == "esm"])

    p = add("train-segment-net", cmd_train_segment_net, "segment-level convolutional network")
    p.add_argument("--features", required=True, help="model key whose segment states to use")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)

    add("stack", cmd_stack, "bagged gradient-boosted stacker over graph-smoothed base predictions")

    p = add("train-smoother", cmd_train_smoother, "segment network fed with all base predictions")
    p.add_argument("--features", default="esm35")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)

    p = add("blend", cmd_blend, "blend stacker and smoother and write the submission")
    p.add_argument("--output", default="submission.csv")
    p.add_argument("--smoother-weight", type=float, default=SMOOTHER_WEIGHT)

    p = add("reproduce", cmd_reproduce, "rebuild the submission from shipped predictions")
    p.add_argument("--preds-dir", default="preds")
    p.add_argument("--output", default="submission.csv")
    p.add_argument("--smoother-weight", type=float, default=SMOOTHER_WEIGHT)
    p.add_argument("--refit-stacker", action="store_true", help="also refit the stacker (CPU, ~5 min)")

    p = add("run-all", run_all, "run the complete pipeline from raw data")
    p.add_argument("--output", default="submission.csv")
    p.add_argument("--smoother-weight", type=float, default=SMOOTHER_WEIGHT)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Entry point."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpx2", "httpcore", "huggingface_hub", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    ws = Workspace(args.data_dir, args.workdir)
    args.func(args, ws, load_dataset(args.data_dir))


if __name__ == "__main__":
    main()
